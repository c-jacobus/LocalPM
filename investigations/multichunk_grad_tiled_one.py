"""Compute ONE chunk's tiled checkpointed gradient in its OWN fresh process (split from mono --
running both in one process still OOM'd on a 16GB P100 even with per-chunk process isolation).
Usage: python3 multichunk_grad_tiled_one.py ix iy iz"""
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from checkpointed_multi_chunk import run_open_buffered_subbox_general_checkpointed
from multi_chunk_tiling import chunk_bounds, BUF_CELLS

CACHE_DIR = Path("/scratch/users/jacobus/hyppm_runs/multichunk_grad_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def scalar_tiled_chunk(gp, gm, cosmo, q_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z):
    import jax.numpy as jnp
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
    out_path = CACHE_DIR / f"g_tiled_{ix}{iy}{iz}.npy"
    if out_path.exists():
        print(f"chunk ({ix},{iy},{iz}) tiled already cached, skipping.")
        return

    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(ix, iy, iz)

    print(f"=== chunk ({ix},{iy},{iz}) tiled grad ===")
    g_tiled, _ = jax.grad(scalar_tiled_chunk, argnums=(0, 1))(
        grad_phi_ini_grid, grad_inv_mu2_grid, cosmo, q_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)
    onp.save(out_path, onp.asarray(g_tiled))
    print(f"chunk ({ix},{iy},{iz}) tiled done.")


if __name__ == "__main__":
    main()
