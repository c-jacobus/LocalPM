"""Sanity check: checkpointed_monolithic.run_no_split_checkpointed must match driver.run_no_split
(same math, memory refactor only)."""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

import buffer_width_test as bwt
from hyppm import driver
from checkpointed_monolithic import run_no_split_checkpointed


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    q_full = q_grid.reshape(-1, 3)
    gp_full = grad_phi_ini_grid.reshape(-1, 3)
    gm_full = grad_inv_mu2_grid.reshape(-1, 3)

    out_orig = driver.run_no_split(cosmo, q_full, gp_full, gm_full, bwt.BOXSIZE_SUPER, bwt.RES_SUPER,
                                   bwt.A_INI, bwt.A_END, bwt.N_P, cs=bwt.CS, tau=bwt.TAU, check_momentum=False)
    pos_orig = onp.asarray(out_orig["pos"])

    out_ckpt = run_no_split_checkpointed(cosmo, q_full, gp_full, gm_full, bwt.BOXSIZE_SUPER, bwt.RES_SUPER,
                                         bwt.A_INI, bwt.A_END, bwt.N_P, cs=bwt.CS, tau=bwt.TAU, use_checkpoint=True)
    pos_ckpt = onp.asarray(out_ckpt["pos"])

    max_diff = onp.max(onp.abs(pos_orig - pos_ckpt))
    rel = max_diff / onp.max(onp.abs(pos_orig))
    print(f"max|pos_orig - pos_ckpt| = {max_diff:.6e}  (relative: {rel:.6e})")


if __name__ == "__main__":
    main()
