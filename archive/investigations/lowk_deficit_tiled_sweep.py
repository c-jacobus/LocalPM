"""Multi-chunk (2x2x2) version of `lowk_deficit_shellwidth_sweep.py`, per the finding that a
SINGLE chunk (buf=13 cells~101.6 Mpc/h, shell_width=10) already reproduces the Lagrangian-matched
reference to `max(1-r)=0.00003, max|P_ratio-1|=0.00227` at k<=0.1 -- essentially perfect, meaning
the documented "spectral deficit at the lowest k-modes" is specifically a MULTI-CHUNK tiling
phenomenon (CLAUDE.md: "N_CHUNKS_PER_AXIS=2 makes the box's fundamental mode EXACTLY the
compare-the-two-halves mode", the mechanism the lightcone-tiled-subchunk SHELL_WIDTH=10 fix
targeted), not something a single open-boundary chunk shows on its own. Tiles the SAME
128^3/1000 Mpc/h core (reusing the already-cached super-box IC and Lagrangian-consistent
reference from `lowk_deficit_shellwidth_sweep.py`) into a 2x2x2 grid of 64^3 sub-chunks, each
with its own buffer, assembled via LAGRANGIAN OWNERSHIP (each sub-chunk owns a fixed 64^3 index
range -- no Eulerian double-count/gap ambiguity), and compares the ASSEMBLED 128^3 density
against the SAME cached reference.
"""
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

from hyppm import diagnostics
from hyppm.chunked import run_chunk

from lowk_deficit_shellwidth_sweep import (
    build_super_box, run_reference, get_cosmo, RESULTS_DIR, CACHE_DIR,
    BOXSIZE_SUPER, RES_SUPER, DX, RES_SUB_CORE, LO_CORE, HI_CORE, A_INI, A_END, N_P, CS,
)

RES_SUB_CHUNK = RES_SUB_CORE // 2  # 64, one of 8 sub-chunks tiling the same 128^3/1000 Mpc core


def run_sub_chunk(q_grid, gp_grid, gm_grid, ci, cj, ck, shell_width, buf_cells, tag):
    cache = CACHE_DIR / f"tiled_{tag}_{ci}{cj}{ck}_pos.npy"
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
        chunk_size_local=None, chunk_size_ghost=None, n_chunks_ghost=1,
        apply_correction=True, warm_start_predictor="growth_scaled",
        warmstart_step0=1000, warmstart_per_step=0, use_checkpoint=False)
    pos_local = onp.asarray(pos_local)

    core_mask_3d = onp.zeros((res_local,) * 3, dtype=bool)
    core_mask_3d[buf_cells:buf_cells + RES_SUB_CHUNK, buf_cells:buf_cells + RES_SUB_CHUNK,
                buf_cells:buf_cells + RES_SUB_CHUNK] = True
    pos_core_local = pos_local[core_mask_3d.ravel()] - buf_cells * DX  # LOCAL to this sub-chunk
    # shift to LOCAL-to-the-full-128^3-core frame (matching the reference's own frame exactly)
    pos_core_global = pos_core_local + onp.array([ci, cj, ck]) * RES_SUB_CHUNK * DX
    onp.save(cache, pos_core_global.astype(onp.float32))
    print(f"[{tag} ({ci},{cj},{ck})] done, n_core={pos_core_global.shape[0]} "
         f"(expected {RES_SUB_CHUNK**3}), {time.time()-t0:.1f}s", flush=True)
    return pos_core_global.astype(onp.float32)


def run_tiled(shell_width, buf_cells, tag=None):
    tag = tag or f"tiled_sw{shell_width}_buf{buf_cells}"
    cache = CACHE_DIR / f"{tag}_assembled_delta.npy"
    if cache.exists():
        return onp.load(cache)

    q_grid, gp_grid, gm_grid = build_super_box()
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
    buf_cells = int(sys.argv[2]) if len(sys.argv) > 2 else 13
    q_grid, gp_grid, gm_grid = build_super_box()
    delta_ref = run_reference(q_grid, gp_grid, gm_grid)
    delta_tiled = run_tiled(shell_width, buf_cells)
    result = compare(delta_tiled, delta_ref, f"tiled_sw{shell_width}_buf{buf_cells}")
    import json
    with open(RESULTS_DIR / f"lowk_deficit_tiled_sw{shell_width}_buf{buf_cells}.json", "w") as f:
        json.dump(result, f, indent=2)
    print("DONE", flush=True)
