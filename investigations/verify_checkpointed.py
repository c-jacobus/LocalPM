"""Sanity check: checkpointed_buffered_subbox.run_open_buffered_subbox_checkpointed must give
IDENTICAL forward output to buffer_width_test.run_open_buffered_subbox (same math, just a memory
refactor). Compares final positions directly."""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

import buffer_width_test as bwt
from checkpointed_buffered_subbox import run_open_buffered_subbox_checkpointed

B_MPC = 100.0

def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    buf_cells = int(round(B_MPC / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells

    pos_orig, n_orig, boxsize_orig, res_orig = bwt.run_open_buffered_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb)
    pos_orig = onp.asarray(pos_orig)

    pos_refactor_nockpt, *_ = run_open_buffered_subbox_checkpointed(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb, use_checkpoint=False)
    pos_refactor_nockpt = onp.asarray(pos_refactor_nockpt)
    max_diff_nockpt = onp.max(onp.abs(pos_orig - pos_refactor_nockpt))
    print(f"refactor WITHOUT checkpoint vs original: max|diff| = {max_diff_nockpt:.6e} "
          f"(relative: {max_diff_nockpt/onp.max(onp.abs(pos_orig)):.6e})")

    pos_ckpt, n_ckpt, boxsize_ckpt, res_ckpt = run_open_buffered_subbox_checkpointed(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb, use_checkpoint=True)
    pos_ckpt = onp.asarray(pos_ckpt)
    max_diff = onp.max(onp.abs(pos_orig - pos_ckpt))
    print(f"shapes: orig={pos_orig.shape} ckpt={pos_ckpt.shape}")
    print(f"n_part: orig={n_orig} ckpt={n_ckpt}  boxsize: orig={boxsize_orig} ckpt={boxsize_ckpt}  "
          f"res: orig={res_orig} ckpt={res_ckpt}")
    print(f"refactor WITH checkpoint vs original: max|pos_orig - pos_ckpt| = {max_diff:.6e} "
          f"(relative: {max_diff/onp.max(onp.abs(pos_orig)):.6e})")


if __name__ == "__main__":
    main()
