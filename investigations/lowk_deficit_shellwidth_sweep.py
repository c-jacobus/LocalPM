"""Per direct user request: investigate ways to reduce the spectral deficit at the LOWEST k-modes
in the production run with the aperiodic buffer -- i.e. push further on the mechanism CLAUDE.md's
lightcone-tiled-subchunk section already diagnosed (real particle outflow near a chunk's own
buffer edge, only partially offset by `hyppm.chunked.run_chunk`'s particle-inflow BC,
`shell_width`) and already improved once (shell_width 1->10, P_ratio deviation at k<0.1 cut
4.7x). This uses `hyppm.chunked.run_chunk` itself (the current, promoted production entry point),
not the superseded `buffer_width_test.run_open_buffered_subbox` duplicate, so any improvement
found here is directly usable in production.

Fast synthetic test harness, reusing `buffer_width_test.py`'s own already-validated
super-box/core-extraction conventions (RES_SUPER=256, BOXSIZE_SUPER=2000, Z_INIT=49, N_P=6,
CS=1) rather than real Abacus data, to allow a genuine sweep within one node's time budget. Ghost
mesh is SAME-RESOLUTION (ghost_factor=1, sourced from the whole super-box's own 2LPT fields,
dynamically updated every step via `run_chunk`'s own mechanism) -- the simplest, most direct
config, isolating the buffer/shell_width mechanism from any ghost-mesh-decoupling confound.

Sweeps `shell_width` from the current production default (10) up through the FULL buffer depth
(shell_width == buf_cells, i.e. every buffer particle reset to its 2LPT prediction every step) at
a fixed, established buffer width (~100 Mpc/h) -- a zero-new-code test of whether resupplying
MORE of the buffer (not just its outer few cells) continues to help, plateaus, or hurts.
"""
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ

from hyppm import driver, forcesplit, diagnostics, hyperbolic
from hyppm.chunked import run_chunk

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/lowk_deficit_shellwidth_sweep")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE_SUPER = 2000.0
RES_SUPER = 256
DX = BOXSIZE_SUPER / RES_SUPER  # 7.8125
RES_SUB_CORE = 128
LO_CORE = (RES_SUPER - RES_SUB_CORE) // 2  # 64
HI_CORE = LO_CORE + RES_SUB_CORE           # 192

Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
CS = 1.0

BUF_CELLS = 13  # ~101.6 Mpc/h, matching this project's own established "b=100" convention


def build_super_box():
    cache = CACHE_DIR / "super_box_ic.npz"
    if cache.exists():
        d = onp.load(cache)
        return (d["q"].reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3),
               d["gp"].reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3),
               d["gm"].reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3))
    t0 = time.time()
    dj = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    q_grid = onp.asarray(dj.q).reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
    gp_grid, gm_grid = forcesplit.extract_kernels(dj._lpt.psi)
    gp_grid = onp.asarray(gp_grid).reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
    gm_grid = onp.asarray(gm_grid).reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
    onp.savez(cache, q=q_grid.reshape(-1, 3), gp=gp_grid.reshape(-1, 3), gm=gm_grid.reshape(-1, 3))
    print(f"[super_box] built, {time.time()-t0:.1f}s", flush=True)
    return q_grid, gp_grid, gm_grid


def get_cosmo():
    return (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
           .with_timetables().cosmo)


def run_reference(q_grid, gp_grid, gm_grid):
    cache = CACHE_DIR / "reference_core_delta.npy"
    if cache.exists():
        return onp.load(cache)
    t0 = time.time()
    cosmo = get_cosmo()
    q = jnp.asarray(q_grid.reshape(-1, 3))
    gp = jnp.asarray(gp_grid.reshape(-1, 3))
    gm = jnp.asarray(gm_grid.reshape(-1, 3))
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    out = driver.run_no_split(cosmo, q, gp, gm, BOXSIZE_SUPER, RES_SUPER, A_INI, A_END, N_P,
                              cs=CS, tau=tau, check_momentum=False, apply_correction=True,
                              warm_start_predictor="growth_scaled")
    pos = onp.asarray(out["pos"]).reshape(-1, 3)
    print(f"[reference] full periodic super-box evolved, {time.time()-t0:.1f}s", flush=True)

    # LAGRANGIAN core mask (fixed INITIAL q-index range), matching run_chunk's own core_mask_3d
    # convention exactly -- NOT a Eulerian final-position filter. This matters: an Eulerian mask
    # here would compare a different SET of particles than the chunk's own Lagrangian-extracted
    # core, confounding any measured deficit with ordinary large-scale bulk-flow boundary-crossing
    # (which concentrates at low k) on top of whatever the open-boundary architecture itself does.
    boxsize_core = RES_SUB_CORE * DX
    core_lo_mpc = LO_CORE * DX
    core_mask_3d_super = onp.zeros((RES_SUPER,) * 3, dtype=bool)
    core_mask_3d_super[LO_CORE:HI_CORE, LO_CORE:HI_CORE, LO_CORE:HI_CORE] = True
    pos_core = pos[core_mask_3d_super.ravel()] - core_lo_mpc
    from discodj.core.scatter_and_gather import scatter
    mesh = jnp.zeros((RES_SUB_CORE,) * 3, dtype=jnp.float64)
    w = jnp.ones((pos_core.shape[0], 1), dtype=jnp.float64)
    mesh = scatter(mesh, jnp.asarray(pos_core), pos_core.shape[0], RES_SUB_CORE, boxsize_core,
                  dtype_num=64, worder=2, weight=w)
    rho_bar = pos_core.shape[0] / RES_SUB_CORE ** 3
    delta_ref = onp.asarray(mesh) / rho_bar - 1.0
    onp.save(cache, delta_ref.astype(onp.float32))
    print(f"[reference] core density built, n_core={pos_core.shape[0]} (expected "
         f"{RES_SUB_CORE**3}), {time.time()-t0:.1f}s", flush=True)
    return delta_ref.astype(onp.float32)


def run_open_chunk(q_grid, gp_grid, gm_grid, shell_width, buf_cells=BUF_CELLS, tag=None):
    tag = tag or f"sw{shell_width}_buf{buf_cells}"
    cache = CACHE_DIR / f"chunk_{tag}_core_delta.npy"
    if cache.exists():
        return onp.load(cache)

    t0 = time.time()
    lo, hi = LO_CORE - buf_cells, HI_CORE + buf_cells
    res_local = hi - lo
    boxsize_local = res_local * DX

    idx = onp.arange(lo, hi) % RES_SUPER
    q_local = jnp.asarray(q_grid[onp.ix_(idx, idx, idx)].reshape(-1, 3)) - jnp.asarray(
        [lo * DX, lo * DX, lo * DX])
    gp_local = jnp.asarray(gp_grid[onp.ix_(idx, idx, idx)].reshape(-1, 3))
    gm_local = jnp.asarray(gm_grid[onp.ix_(idx, idx, idx)].reshape(-1, 3))

    q_ghost = jnp.asarray(q_grid.reshape(-1, 3))
    gp_ghost = jnp.asarray(gp_grid.reshape(-1, 3))
    gm_ghost = jnp.asarray(gm_grid.reshape(-1, 3))

    cosmo = get_cosmo()
    pos_local, n_part_local, _, _ = run_chunk(
        cosmo, q_local, gp_local, gm_local, q_ghost, gp_ghost, gm_ghost,
        res_local=res_local, boxsize_local=boxsize_local, dx_local=DX,
        res_ghost=RES_SUPER, boxsize_ghost=BOXSIZE_SUPER, dx_ghost=DX,
        lo_x=lo, hi_x=hi, lo_y=lo, hi_y=hi, lo_z=lo, hi_z=hi,
        a_ini=A_INI, a_end=A_END, n_p=N_P, cs=CS, shell_width=shell_width,
        chunk_size_local=None, chunk_size_ghost=None, n_chunks_ghost=1,
        apply_correction=True, warm_start_predictor="growth_scaled",
        warmstart_step0=1000, warmstart_per_step=0, use_checkpoint=False)
    pos_local = onp.asarray(pos_local)
    print(f"[{tag}] run_chunk done, res_local={res_local}, {time.time()-t0:.1f}s", flush=True)

    core_mask_3d = onp.zeros((res_local,) * 3, dtype=bool)
    core_mask_3d[buf_cells:buf_cells + RES_SUB_CORE, buf_cells:buf_cells + RES_SUB_CORE,
                buf_cells:buf_cells + RES_SUB_CORE] = True
    pos_core = pos_local[core_mask_3d.ravel()] - buf_cells * DX

    boxsize_core = RES_SUB_CORE * DX
    from discodj.core.scatter_and_gather import scatter
    mesh = jnp.zeros((RES_SUB_CORE,) * 3, dtype=jnp.float64)
    w = jnp.ones((pos_core.shape[0], 1), dtype=jnp.float64)
    mesh = scatter(mesh, jnp.asarray(pos_core), pos_core.shape[0], RES_SUB_CORE, boxsize_core,
                  dtype_num=64, worder=2, weight=w)
    rho_bar = pos_core.shape[0] / RES_SUB_CORE ** 3
    delta_chunk = onp.asarray(mesh) / rho_bar - 1.0
    onp.save(cache, delta_chunk.astype(onp.float32))
    print(f"[{tag}] core density built, n_core={pos_core.shape[0]} (expected {RES_SUB_CORE**3}), "
         f"total {time.time()-t0:.1f}s", flush=True)
    return delta_chunk.astype(onp.float32)


def compare(delta_test, delta_ref, tag):
    boxsize_core = RES_SUB_CORE * DX
    k, p_test, _ = diagnostics.power_spectrum(delta_test.astype(onp.float64), boxsize_core, n_bins=16)
    _, p_ref, _ = diagnostics.power_spectrum(delta_ref.astype(onp.float64), boxsize_core, n_bins=16)
    _, r_k, _ = diagnostics.cross_correlation_coefficient(delta_test.astype(onp.float64),
                                                           delta_ref.astype(onp.float64),
                                                           boxsize_core, n_bins=16)
    p_ratio = p_test / p_ref
    mask = k <= 0.1
    max_1mr = float(onp.max(1 - r_k[mask]))
    max_pdev = float(onp.max(onp.abs(p_ratio[mask] - 1)))
    print(f"[{tag}] k<=0.1: max(1-r)={max_1mr:.5f}  max|P_ratio-1|={max_pdev:.5f}", flush=True)
    for i in onp.where(mask)[0]:
        print(f"    k={k[i]:.4f}  1-r={1-r_k[i]:.5f}  P_ratio={p_ratio[i]:.5f}", flush=True)
    return dict(tag=tag, k=k.tolist(), r_k=r_k.tolist(), p_ratio=p_ratio.tolist(),
               max_1mr=max_1mr, max_pdev=max_pdev)


if __name__ == "__main__":
    shell_width = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    q_grid, gp_grid, gm_grid = build_super_box()
    delta_ref = run_reference(q_grid, gp_grid, gm_grid)
    delta_chunk = run_open_chunk(q_grid, gp_grid, gm_grid, shell_width)
    result = compare(delta_chunk, delta_ref, f"shell_width={shell_width}")
    import json
    with open(RESULTS_DIR / f"lowk_deficit_sw{shell_width}.json", "w") as f:
        json.dump(result, f, indent=2)
    print("DONE", flush=True)
