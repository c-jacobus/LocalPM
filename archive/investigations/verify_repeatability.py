"""Establish this GPU's own floating-point repeatability floor: run the ORIGINAL (unmodified)
run_open_buffered_subbox TWICE in the same process, same inputs. If this differs by a similar
magnitude to the orig-vs-checkpointed comparison, the checkpointed refactor's discrepancy is
benign floating-point reordering noise, not a logic bug."""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

import buffer_width_test as bwt

B_MPC = 100.0

def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    buf_cells = int(round(B_MPC / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells

    pos1, n1, b1, r1 = bwt.run_open_buffered_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb)
    pos2, n2, b2, r2 = bwt.run_open_buffered_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb)

    pos1 = onp.asarray(pos1); pos2 = onp.asarray(pos2)
    max_diff = onp.max(onp.abs(pos1 - pos2))
    rel_diff = max_diff / onp.max(onp.abs(pos1))
    print(f"max|pos1 - pos2| (same function, same process, called twice) = {max_diff:.6e}")
    print(f"relative to max|pos|: {rel_diff:.6e}")


if __name__ == "__main__":
    main()
