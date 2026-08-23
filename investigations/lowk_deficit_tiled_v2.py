"""v2 of the tiled low-k deficit reproduction: `lowk_deficit_tiled_sweep.py` (RES_SUPER=256,
buf=101.6 Mpc/h, N_P=6) found NEAR-PERFECT agreement (max(1-r)=0.00004, max|P_ratio-1|=0.00366 at
k<=0.1) for a 2x2x2 tiling of a 1000 Mpc/h core inside a 2000 Mpc/h super-box -- NOT reproducing
the lightcone-tiled-subchunk track's own documented ~0.66-3.14% anomaly. Checked the ACTUAL
lightcone geometry (`lightcone_512_tiled_extract.py`): core=1000 Mpc/h, sub-chunk=500 Mpc/h,
PAD=500 Mpc/h beyond the core (matching v1's own geometry almost exactly) -- but at
dx=1.953125 Mpc/h (RES_SUPER=1024, 4x finer than v1's dx=7.8125), buffer=150 Mpc/h (not v1's
~101.6), and N_P=16 BullFrog steps (not v1's 6). This v2 closes most of that gap at a still-
tractable resolution: RES_SUPER=512 (dx=3.90625, 2x finer than v1, 8x more cells/particles),
buf_cells=38 (~148.4 Mpc/h, matching the lightcone default), N_P=16. Same-resolution ghost
(ghost_factor=1) as v1 -- ghost-mesh decoupling was already established as NOT changing accuracy
(only memory), so this isolates the buffer/shell_width/resolution/N_P variables cleanly.
"""
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, forcesplit, diagnostics, hyperbolic
from hyppm.chunked import run_chunk

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/lowk_deficit_tiled_v2")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE_SUPER = 2000.0
RES_SUPER = 384                 # dx=5.208, explicitly "close to production" (buffer_width_test.py)
DX = BOXSIZE_SUPER / RES_SUPER  # 5.208333
RES_SUB_CORE = 192              # 1000 Mpc/h total assembled core, exact at this dx
LO_CORE = (RES_SUPER - RES_SUB_CORE) // 2  # 96
HI_CORE = LO_CORE + RES_SUB_CORE           # 288
RES_SUB_CHUNK = RES_SUB_CORE // 2          # 96 (500 Mpc/h per sub-chunk, 2x2x2 tiling)

Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 16
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
CS = 1.0

BUF_CELLS = 29  # ~151.0 Mpc/h, matching lightcone_512_tiled_extract.py's BUFFER_MPC=150 default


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

    boxsize_core = RES_SUB_CORE * DX
    core_lo_mpc = LO_CORE * DX
    core_mask_3d_super = onp.zeros((RES_SUPER,) * 3, dtype=bool)
    core_mask_3d_super[LO_CORE:HI_CORE, LO_CORE:HI_CORE, LO_CORE:HI_CORE] = True
    pos_core = pos[core_mask_3d_super.ravel()] - core_lo_mpc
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


def run_sub_chunk(q_grid, gp_grid, gm_grid, ci, cj, ck, shell_width, buf_cells, tag):
    cache = CACHE_DIR / f"{tag}_{ci}{cj}{ck}_pos.npy"
    if cache.exists():
        return onp.load(cache)

    t0 = time.time()
    core_lo_x = LO_CORE + ci * RES_SUB_CHUNK
    core_lo_y = LO_CORE + cj * RES_SUB_CHUNK
    core_lo_z = LO_CORE + ck * RES_SUB_CHUNK
    lo_x, hi_x = core_lo_x - buf_cells, core_lo_x + RES_SUB_CHUNK + buf_cells
    lo_y, hi_y = core_lo_y - buf_cells, core_lo_y + RES_SUB_CHUNK + buf_cells
    lo_z, hi_z = core_lo_z - buf_cells, core_lo_z + RES_SUB_CHUNK + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX

    idx_x = onp.arange(lo_x, hi_x) % RES_SUPER
    idx_y = onp.arange(lo_y, hi_y) % RES_SUPER
    idx_z = onp.arange(lo_z, hi_z) % RES_SUPER
    q_local = jnp.asarray(q_grid[onp.ix_(idx_x, idx_y, idx_z)].reshape(-1, 3)) - jnp.asarray(
        [lo_x * DX, lo_y * DX, lo_z * DX])
    gp_local = jnp.asarray(gp_grid[onp.ix_(idx_x, idx_y, idx_z)].reshape(-1, 3))
    gm_local = jnp.asarray(gm_grid[onp.ix_(idx_x, idx_y, idx_z)].reshape(-1, 3))

    q_ghost = jnp.asarray(q_grid.reshape(-1, 3))
    gp_ghost = jnp.asarray(gp_grid.reshape(-1, 3))
    gm_ghost = jnp.asarray(gm_grid.reshape(-1, 3))

    cosmo = get_cosmo()
    pos_local, n_part_local, _, _ = run_chunk(
        cosmo, q_local, gp_local, gm_local, q_ghost, gp_ghost, gm_ghost,
        res_local=res_local, boxsize_local=boxsize_local, dx_local=DX,
        res_ghost=RES_SUPER, boxsize_ghost=BOXSIZE_SUPER, dx_ghost=DX,
        lo_x=lo_x, hi_x=hi_x, lo_y=lo_y, hi_y=hi_y, lo_z=lo_z, hi_z=hi_z,
        a_ini=A_INI, a_end=A_END, n_p=N_P, cs=CS, shell_width=shell_width,
        chunk_size_local=res_local ** 2 if res_local >= 300 else None,
        chunk_size_ghost=None, n_chunks_ghost=1,
        apply_correction=True, warm_start_predictor="growth_scaled",
        warmstart_step0=1000, warmstart_per_step=0, use_checkpoint=False)
    pos_local = onp.asarray(pos_local)

    core_mask_3d = onp.zeros((res_local,) * 3, dtype=bool)
    core_mask_3d[buf_cells:buf_cells + RES_SUB_CHUNK, buf_cells:buf_cells + RES_SUB_CHUNK,
                buf_cells:buf_cells + RES_SUB_CHUNK] = True
    pos_core_local = pos_local[core_mask_3d.ravel()] - buf_cells * DX
    pos_core_global = pos_core_local + onp.array([ci, cj, ck]) * RES_SUB_CHUNK * DX
    onp.save(cache, pos_core_global.astype(onp.float32))
    print(f"[{tag} ({ci},{cj},{ck})] done, n_core={pos_core_global.shape[0]} "
         f"(expected {RES_SUB_CHUNK**3}), {time.time()-t0:.1f}s", flush=True)
    return pos_core_global.astype(onp.float32)


def run_tiled(q_grid, gp_grid, gm_grid, shell_width, buf_cells, tag=None):
    tag = tag or f"tiled_sw{shell_width}_buf{buf_cells}"
    cache = CACHE_DIR / f"{tag}_assembled_delta.npy"
    if cache.exists():
        return onp.load(cache)

    all_pos = []
    for ci in range(2):
        for cj in range(2):
            for ck in range(2):
                pos = run_sub_chunk(q_grid, gp_grid, gm_grid, ci, cj, ck, shell_width, buf_cells, tag)
                all_pos.append(pos)
    pos_all = onp.concatenate(all_pos, axis=0).astype(onp.float64)
    n_part = pos_all.shape[0]
    print(f"[{tag}] all 8 sub-chunks assembled, n_part={n_part} (expected {RES_SUB_CORE**3})",
         flush=True)

    boxsize_core = RES_SUB_CORE * DX
    mesh = jnp.zeros((RES_SUB_CORE,) * 3, dtype=jnp.float64)
    w = jnp.ones((n_part, 1), dtype=jnp.float64)
    mesh = scatter(mesh, jnp.asarray(pos_all), n_part, RES_SUB_CORE, boxsize_core, dtype_num=64,
                  worder=2, weight=w)
    rho_bar = n_part / RES_SUB_CORE ** 3
    delta = onp.asarray(mesh) / rho_bar - 1.0
    onp.save(cache, delta.astype(onp.float32))
    return delta.astype(onp.float32)


def compare(delta_test, delta_ref, tag):
    boxsize_core = RES_SUB_CORE * DX
    k, p_test, _ = diagnostics.power_spectrum(delta_test.astype(onp.float64), boxsize_core, n_bins=24)
    _, p_ref, _ = diagnostics.power_spectrum(delta_ref.astype(onp.float64), boxsize_core, n_bins=24)
    _, r_k, _ = diagnostics.cross_correlation_coefficient(delta_test.astype(onp.float64),
                                                           delta_ref.astype(onp.float64),
                                                           boxsize_core, n_bins=24)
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
    buf_cells = int(sys.argv[2]) if len(sys.argv) > 2 else BUF_CELLS
    q_grid, gp_grid, gm_grid = build_super_box()
    delta_ref = run_reference(q_grid, gp_grid, gm_grid)
    delta_tiled = run_tiled(q_grid, gp_grid, gm_grid, shell_width, buf_cells)
    result = compare(delta_tiled, delta_ref, f"tiled_v2_sw{shell_width}_buf{buf_cells}")
    import json
    with open(RESULTS_DIR / f"lowk_deficit_tiled_v2_sw{shell_width}_buf{buf_cells}.json", "w") as f:
        json.dump(result, f, indent=2)
    print("DONE", flush=True)
