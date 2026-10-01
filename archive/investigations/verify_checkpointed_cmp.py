"""Sanity check: checkpointed_complementary_mask_pair must match complementary_mask_pair (same
math, memory refactor only)."""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

import buffer_width_test as bwt
from complementary_mask_pair import run_complementary_mask_pair_subbox
from checkpointed_complementary_mask_pair import run_complementary_mask_pair_subbox_checkpointed

B_MPC = 100.0

def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    buf_cells = int(round(B_MPC / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells

    pos_orig, *_ = run_complementary_mask_pair_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb)
    pos_orig = onp.asarray(pos_orig)

    pos_ckpt, *_ = run_complementary_mask_pair_subbox_checkpointed(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb, use_checkpoint=True)
    pos_ckpt = onp.asarray(pos_ckpt)

    max_diff = onp.max(onp.abs(pos_orig - pos_ckpt))
    rel = max_diff / onp.max(onp.abs(pos_orig))
    print(f"max|pos_orig - pos_ckpt| = {max_diff:.6e}  (relative: {rel:.6e})")


if __name__ == "__main__":
    main()
