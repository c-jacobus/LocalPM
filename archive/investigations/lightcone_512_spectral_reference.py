"""Task #102 of the RES_SUB_CORE=512 P(k)/r(k) comparison investigation: a phase-matched DISCO-DJ
SPECTRAL-gradient reference for our core-region kernels -- WITHOUT going through
`with_external_ics(phi=...)` + a fresh `with_lpt()` on a smaller periodic domain.

Task #100 (`lightcone_512_crop_order_check.py`) found that path is invalid for this purpose: cropping
`phi_super` to the core and re-injecting it into a res=512/boxsize=1000 DiscoDJ, then re-running
`with_lpt`, does NOT reproduce the "2LPT-then-crop" kernels -- it re-solves Poisson on a
DIFFERENT-boxsize (1000 vs the super-box's 1351.5625) periodic domain, a physically different
elliptic problem, not a crop-order rounding difference. Measured: max|diff gp|=772 against
max|gp_local_core|=35 (>20x the signal), k<=0.1 max(1-r)=0.41 -- catastrophic, not small.

This script sidesteps that entirely: DISCO-DJ's `DiscoDJ.evaluate_acceleration(psi, method="pm",
grad_kernel_order=4, ...)` (used internally by `dj.run_nbody`) is a PURE function of the particle
DISPLACEMENT field `psi` (psi = x - q_uniform, where q_uniform is reconstructed internally from
just `n_part`/`boxsize` -- verified by reading `discodj.nbody.acc.calc_acc_PM_or_Tree_PM`) -- it
needs no `dj._ics`/`dj._lpt` state at all, so there is no smaller-domain 2LPT re-solve anywhere in
this path. Since our OWN `q_core` (2LPT-then-crop convention, see
lightcone_512_periodic_ablation.py) IS exactly this same uniform grid, `psi = x - q_core` feeds
DISCO-DJ's own spectral force function the EXACT particle positions our own local-gradient force
uses -- giving a genuinely phase-matched "same trajectory family, spectral gradient instead of
local FD gradient" reference, reproducing this project's own established `e4_vs_spectral.py`-style
comparison but scoped to this specific realization.
"""
import gc
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter
from hyppm import hyperbolic
from hyppm.driver import bullfrog_schedule, initial_state, subcycle_counts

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
OUT_PATH = CACHE_DIR / "spectral_reference_res512_b100match.npz"


def run_spectral_reference(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                           n_bullfrog_steps, dtype_num=32, chunk_size=None,
                           grad_kernel_order=4, laplace_kernel_order=0, worder=2):
    """BullFrog loop identical in structure to `lightcone_512_periodic_ablation.
    run_no_split_lowmem`, but the force channel is DISCO-DJ's own spectral-gradient PM force
    (`DiscoDJ.evaluate_acceleration`) instead of `kernelsplit.short_range_acceleration` -- the
    SAME comparison `e4_vs_spectral.py` established (local FD gradient vs spectral gradient),
    now phase-matched to this specific core realization."""
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    schedule = bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    m_n, deta_n = subcycle_counts(cosmo, schedule["all_a"], boxsize / res_pm, CS, safety=0.9)
    del m_n, deta_n   # not needed here -- this loop has no field-solve substep loop at all;
                      # kept the call only for parity/logging if ever needed

    x, pi = initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)
    q_kept = q.astype(dtype)   # needed every step (psi = x_mid - q_kept) -- unlike run_no_split_
                              # lowmem, which never touches q again after initial_state
    del grad_phi_ini, grad_inv_mu2
    gc.collect()

    dj_min = DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=COSMO_KWARGS,
                     precision="single" if dtype_num == 32 else "double")

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        psi_mid = x_mid - q_kept
        A_mid = dj_min.evaluate_acceleration(psi_mid, method="pm", antialias=0,
                                             grad_kernel_order=grad_kernel_order,
                                             laplace_kernel_order=laplace_kernel_order,
                                             res_pm=res_pm, worder=worder, deconvolve=False,
                                             chunk_size=chunk_size)
        pi1 = alpha_n * pi + beta_n * A_mid
        del A_mid
        x1 = x_mid + ddrift2_n * pi1
        del x_mid, pi
        x, pi = x1, pi1
        gc.collect()
        print(f"        [diag] step {n+1}/{n_bullfrog_steps} done", flush=True)

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


def main(force=False):
    if OUT_PATH.exists() and not force:
        print(f"already cached at {OUT_PATH}")
        return OUT_PATH

    t0 = time.time()
    print(f"CS={CS}, N_P={N_P}, A_INI={A_INI}, RES_PM={RES_PM}", flush=True)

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

    q_j = jnp.asarray(q_core, dtype=jnp.float32)
    gp_j = jnp.asarray(gp_core, dtype=jnp.float32)
    gm_j = jnp.asarray(gm_core, dtype=jnp.float32)
    del q_core, gp_core, gm_core
    gc.collect()

    chunk_size = n_part // 64   # matches run_gpc_volume_v4.py's own precedent for the spectral
                                # (FFT-based) DISCO-DJ reference path specifically -- a different
                                # memory profile than run_no_split_lowmem's own scatter/gather.
    t1 = time.time()
    out = run_spectral_reference(cosmo, q_j, gp_j, gm_j, BOXSIZE_CORE, RES_PM, A_INI, 1.0, N_P,
                                 dtype_num=32, chunk_size=chunk_size)
    pos = onp.asarray(out["pos"])
    t_dyn = time.time() - t1
    print(f"... dynamics done in {t_dyn:.1f}s, final a={out['a']}, pos.shape={pos.shape}", flush=True)
    print(f"pos stats: min={pos.min():.3f}, max={pos.max():.3f}, nan={onp.isnan(pos).any()}", flush=True)

    onp.savez_compressed(OUT_PATH, pos=pos.astype(onp.float32), a_final=out["a"],
                         boxsize=BOXSIZE_CORE, res_pm=RES_PM, n_p=N_P, cs=CS,
                         a_ini=A_INI, t_dyn=t_dyn, wall_total=time.time() - t0)
    print(f"... saved to {OUT_PATH}, wall_total={time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)
    return OUT_PATH


if __name__ == "__main__":
    main()
