"""Task #101 of the RES_SUB_CORE=512 P(k)/r(k) comparison investigation: a plain PERIODIC,
non-chunked `driver.run_no_split` reference sourced from the SAME core-region 2LPT kernels
(cropped, no buffer -- the "2LPT-then-crop" convention, matching lightcone_512_crop_order_check.py)
that our real ghost-mesh-decoupled open-boundary chunk
(`lightcone_run_chunk_512_decoupled.run_chunk_512_decoupled`, buffer=100+inflow BC) evolves as its
own core. Same N_P=16, CS=1.0, TAU (tied to the chunk's own BOXSIZE_SUPER_PHYSICAL=1000 Mpc/h),
A_INI (z_init=49)->a_end=1.0 schedule.

Purpose: isolate the ARCHITECTURE-specific error (chunking + buffer + ghost-mesh decoupling +
particle-inflow BC) from the separate, already-well-characterized FD-vs-spectral discretization
systematic (`run_no_split` vs DISCO-DJ's own spectral reference, task #102) -- per this project's
own established "ablation" methodology (CLAUDE.md's non-lightcone multi-chunk work, e.g. the
oracle-ghosts/leave-one-chunk-oracle tests).

No `hyppm/` files touched -- pure `investigations/`-level comparison script.
"""
import gc
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter
from hyppm import hyperbolic, kernelsplit
from hyppm.driver import (
    bullfrog_schedule, subcycle_counts, initial_state, fft_poisson_solve, field_subcycle,
)
from run_no_split_chunked import short_range_acceleration_chunked

from lightcone_extract_512 import (
    build_and_cache_super_box_ic, RES_SUPER, OFFSET, RES_SUB_CORE, DX, A_INI, COSMO_KWARGS,
    CACHE_DIR,
)

BOXSIZE_CORE = 1000.0
RES_PM = 512
CS = 1.0
N_P = 16
K_F_CORE = 2 * onp.pi / BOXSIZE_CORE
TAU = float(hyperbolic.critical_damping(CS, K_F_CORE))
OUT_PATH = CACHE_DIR / "periodic_ablation_res512_b100match.npz"


def run_no_split_lowmem(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                        n_bullfrog_steps, cs=1.0, tau=None, safety=0.9, dtype_num=64, worder=2,
                        chunk_size=None, check_momentum=True):
    """Identical math to `run_no_split_chunked.run_no_split_chunked`, but with the 3 memory fixes
    RESULTS.md's 29th session already established as necessary at THIS scale (134M particles,
    res_pm=512) for `run_kernelsplit_matched_chunked.py`'s own analogous OOM -- applied here fresh
    since `run_no_split_chunked.py` itself (as it exists on disk) does not yet have them and
    reproducibly OOMs one line into the loop otherwise (measured this session): (1) explicit `del`
    of `q`/`grad_phi_ini`/`grad_inv_mu2` right after `initial_state` (dead weight for the rest of
    the function otherwise, ~9.66GB at this scale); (2) explicit `del` of per-step intermediates
    immediately after last use; (3) `gc.collect()` once per BullFrog step (cheap at N_P=16 total)."""
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    if tau is None:
        raise ValueError("tau must be supplied")

    schedule = bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    m_n, deta_n = subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    deta_n = [float(d) for d in deta_n]   # plain Python float, not numpy.float64 -- CLAUDE.md's
                                          # already-documented dtype-leakage bug at dtype_num=32:
                                          # a numpy scalar here forces float64 promotion mid-scan

    x, pi = initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)
    del q, grad_phi_ini, grad_inv_mu2
    gc.collect()

    shape = (res_pm,) * 3
    mesh0 = jnp.zeros(shape, dtype=dtype)
    delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder,
                     chunk_size=chunk_size)
    phi = fft_poisson_solve(delta0, boxsize).astype(dtype)
    phi_prev = phi
    del mesh0, delta0
    gc.collect()

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0_ = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0_, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num,
                               worder=worder, chunk_size=chunk_size)
        del mesh0_

        phi, phi_prev = field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n], cs, tau, m_n[n])
        del delta_actual

        A_mid = short_range_acceleration_chunked(phi, x_mid, dx, boxsize, res_pm,
                                                 dtype_num=dtype_num, worder=worder,
                                                 chunk_size=chunk_size)
        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, label="run_no_split_lowmem, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        del A_mid
        x1 = x_mid + ddrift2_n * pi1
        del x_mid, pi
        x, pi = x1, pi1
        gc.collect()
        print(f"        [diag] step {n+1}/{n_bullfrog_steps} done, m_n={m_n[n]}", flush=True)

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


def main(force=False):
    if OUT_PATH.exists() and not force:
        print(f"already cached at {OUT_PATH}")
        return OUT_PATH

    t0 = time.time()
    print(f"CS={CS}, N_P={N_P}, TAU={TAU:.6e}, A_INI={A_INI}, RES_PM={RES_PM}", flush=True)

    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    lo, hi = OFFSET, OFFSET + RES_SUB_CORE
    assert hi <= RES_SUPER

    q_core = q_grid[lo:hi, lo:hi, lo:hi, :].copy()
    q_core[..., 0] -= lo * DX
    q_core[..., 1] -= lo * DX
    q_core[..., 2] -= lo * DX
    q_core = q_core.reshape(-1, 3)
    gp_core = gp_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
    gm_core = gm_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
    del q_grid, gp_grid, gm_grid
    gc.collect()
    n_part = q_core.shape[0]
    print(f"... core kernels ready, n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_CORE, cosmo=COSMO_KWARGS,
                    precision="double").with_timetables().cosmo

    # float32 throughout (matches lightcone_run_chunk_512_decoupled.py's own dtype exactly, NOT
    # just a memory workaround -- the whole point of this ablation is isolating the chunking/
    # buffer/ghost-decoupling-specific error, so this reference must share the real chunk's own
    # numerical precision or a float64-vs-float32 gap would contaminate that measurement. Also
    # necessary for capacity: even after freeing q/gp/gm post-`initial_state`, float64's own
    # unchunked `comoving_to_grid_space` transient (~3GiB per call) still reproducibly OOM'd this
    # session at 134M particles -- float32 halves every particle-shaped array and this transient.
    # `driver.run_no_split`'s own dtype_num=32 path is independently validated in this project's
    # history (CLAUDE.md "Idea #5"), so this is a well-precedented choice, not a new risk.
    q_j = jnp.asarray(q_core, dtype=jnp.float32)
    gp_j = jnp.asarray(gp_core, dtype=jnp.float32)
    gm_j = jnp.asarray(gm_core, dtype=jnp.float32)
    del q_core, gp_core, gm_core
    gc.collect()

    chunk_size = n_part // 32   # matches bench_no_split_512.py's own already-validated matched-512
                                # chunk_size choice (this session's cluster, NOT the Sherlock-era
                                # matched-384 ceiling this project's own CLAUDE.md documents --
                                # different hardware; measure directly rather than assume the old
                                # limit still applies here).
    t1 = time.time()
    out = run_no_split_lowmem(cosmo, q_j, gp_j, gm_j, BOXSIZE_CORE, RES_PM, A_INI, 1.0, N_P,
                              cs=CS, tau=TAU, dtype_num=32, chunk_size=chunk_size,
                              check_momentum=False)   # default tol=1e-10 is float64-scoped; the
                                                       # real chunk driver doesn't check this either
    pos = onp.asarray(out["pos"])
    pos.block_until_ready if hasattr(pos, "block_until_ready") else None
    t_dyn = time.time() - t1
    print(f"... dynamics done in {t_dyn:.1f}s, final a={out['a']}, pos.shape={pos.shape}", flush=True)
    print(f"pos stats: min={pos.min():.3f}, max={pos.max():.3f}, nan={onp.isnan(pos).any()}", flush=True)

    onp.savez_compressed(OUT_PATH, pos=pos.astype(onp.float32), a_final=out["a"],
                         boxsize=BOXSIZE_CORE, res_pm=RES_PM, n_p=N_P, cs=CS, tau=TAU,
                         a_ini=A_INI, t_dyn=t_dyn, wall_total=time.time() - t0)
    print(f"... saved to {OUT_PATH}, wall_total={time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)
    return OUT_PATH


if __name__ == "__main__":
    main()
