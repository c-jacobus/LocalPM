"""Compute ONE chunk's (mono, tiled) checkpointed gradients in a fresh process and save to disk --
avoids the same GPU-memory-accumulation-across-computations pattern this session already hit
(buffer_kband_convergence.py's per-b OOM). Usage: python3 multichunk_grad_one_chunk.py ix iy iz
"""
import gc
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from checkpointed_monolithic import run_no_split_checkpointed
from checkpointed_multi_chunk import run_open_buffered_subbox_general_checkpointed
from multi_chunk_tiling import chunk_bounds, BUF_CELLS

CACHE_DIR = Path("/scratch/users/jacobus/hyppm_runs/multichunk_grad_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def scalar_mono_chunk(gp, gm, cosmo, q_full, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z):
    out = run_no_split_checkpointed(cosmo, q_full, gp, gm, bwt.BOXSIZE_SUPER, bwt.RES_SUPER,
                                    bwt.A_INI, bwt.A_END, bwt.N_P, cs=bwt.CS, tau=bwt.TAU, use_checkpoint=True)
    pos = out["pos"].reshape(-1, 3)
    mesh = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta = scatter(mesh, pos, q_full.shape[0], bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    core = delta[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z]
    return 0.5 * jnp.sum(core ** 2)


def scalar_tiled_chunk(gp, gm, cosmo, q_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z):
    pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_general_checkpointed(
        cosmo, q_grid, gp, gm, lo_x - BUF_CELLS, hi_x + BUF_CELLS, lo_y - BUF_CELLS, hi_y + BUF_CELLS,
        lo_z - BUF_CELLS, hi_z + BUF_CELLS, use_checkpoint=True)
    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2)
    b = BUF_CELLS
    core = delta_c_full[b:b + bwt.RES_SUB_CORE, b:b + bwt.RES_SUB_CORE, b:b + bwt.RES_SUB_CORE]
    return 0.5 * jnp.sum(core ** 2)


def main():
    ix, iy, iz = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    q_full = q_grid.reshape(-1, 3)
    lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(ix, iy, iz)

    print(f"=== chunk ({ix},{iy},{iz}) tiled grad ===")
    g_tiled, _ = jax.grad(scalar_tiled_chunk, argnums=(0, 1))(
        grad_phi_ini_grid, grad_inv_mu2_grid, cosmo, q_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)
    onp.save(CACHE_DIR / f"g_tiled_{ix}{iy}{iz}.npy", onp.asarray(g_tiled))
    del g_tiled
    gc.collect(); jax.clear_caches()

    print(f"=== chunk ({ix},{iy},{iz}) mono grad ===")
    g_mono, _ = jax.grad(scalar_mono_chunk, argnums=(0, 1))(
        grad_phi_ini_grid.reshape(-1, 3), grad_inv_mu2_grid.reshape(-1, 3), cosmo, q_full,
        lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)
    g_mono = onp.asarray(g_mono).reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)
    onp.save(CACHE_DIR / f"g_mono_{ix}{iy}{iz}.npy", g_mono)

    print(f"chunk ({ix},{iy},{iz}) done.")


if __name__ == "__main__":
    main()
