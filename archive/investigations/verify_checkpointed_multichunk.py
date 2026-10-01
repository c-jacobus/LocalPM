"""Sanity check: run_open_buffered_subbox_general_checkpointed must match the already-validated
run_open_buffered_subbox_general (edge-chunk-vs-monolithic tested) for the edge-touching octant
(0,0,0), same discipline as every other checkpointed refactor this session."""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

import buffer_width_test as bwt
from multi_chunk_tiling import run_open_buffered_subbox_general, chunk_bounds, BUF_CELLS
from checkpointed_multi_chunk import run_open_buffered_subbox_general_checkpointed


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(0, 0, 0)
    lo_x, hi_x = lo_x - BUF_CELLS, hi_x + BUF_CELLS
    lo_y, hi_y = lo_y - BUF_CELLS, hi_y + BUF_CELLS
    lo_z, hi_z = lo_z - BUF_CELLS, hi_z + BUF_CELLS

    pos_orig, n_orig, boxsize_orig, res_orig = run_open_buffered_subbox_general(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)
    pos_orig = onp.asarray(pos_orig)

    pos_ckpt, n_ckpt, boxsize_ckpt, res_ckpt = run_open_buffered_subbox_general_checkpointed(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z,
        use_checkpoint=True)
    pos_ckpt = onp.asarray(pos_ckpt)

    max_diff = onp.max(onp.abs(pos_orig - pos_ckpt))
    rel = max_diff / onp.max(onp.abs(pos_orig))
    print(f"max|pos_orig - pos_ckpt| = {max_diff:.6e}  (relative: {rel:.6e})")


if __name__ == "__main__":
    main()
