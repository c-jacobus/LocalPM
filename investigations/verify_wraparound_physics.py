"""Decisive test of the wraparound coordinate-shift fix: construct a chunk whose buffer genuinely
wraps around the box edge on all 3 axes (e.g. core [0:128), buffer=13 -> window [-13:141)), and
compare TWO equivalent ways of computing it:
  (a) roll the ENTIRE super-box grid by +13 cells on each axis (so the wrapped window becomes a
      plain non-wrapping [0:154) window), then call the ORIGINAL, already-validated
      run_open_buffered_subbox on the ROLLED grid with lo=0, hi=154.
  (b) call run_open_buffered_subbox_general directly on the UNROLLED (original) grid with the
      genuinely wrapping bounds lo=-13, hi=141.
Rolling the grid doesn't change the periodic physics (same universe, relabeled origin), so (a)
and (b) must agree to machine precision if the wraparound coordinate-shift fix is correct.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import buffer_width_test as bwt
from multi_chunk_tiling import run_open_buffered_subbox_general, BUF_CELLS


def roll_q_with_value_correction(q_grid, shift, boxsize):
    """jnp.roll only reorders ARRAY POSITIONS -- it does NOT adjust the stored coordinate VALUES.
    A cell moved from the high end of the box to the low end still holds its old large absolute
    q-value, not the wrapped (negative-in-the-new-frame) value it should represent. Correct this
    per axis: cells landing in the new range [0:shift) along an axis need `boxsize` subtracted
    from THAT axis's own component only."""
    q_rolled = jnp.roll(q_grid, shift, axis=(0, 1, 2))
    q_rolled = q_rolled.at[0:shift, :, :, 0].add(-boxsize)
    q_rolled = q_rolled.at[:, 0:shift, :, 1].add(-boxsize)
    q_rolled = q_rolled.at[:, :, 0:shift, 2].add(-boxsize)
    return q_rolled


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    lo, hi = -BUF_CELLS, bwt.RES_SUB_CORE + BUF_CELLS  # -13, 141: genuinely wraps on all 3 axes

    print("=== (a) rolled-grid + original function ===")
    q_grid_r = roll_q_with_value_correction(q_grid, BUF_CELLS, bwt.BOXSIZE_SUPER)
    gp_r = jnp.roll(grad_phi_ini_grid, BUF_CELLS, axis=(0, 1, 2))
    gm_r = jnp.roll(grad_inv_mu2_grid, BUF_CELLS, axis=(0, 1, 2))
    pos_a, n_a, boxsize_a, res_a = bwt.run_open_buffered_subbox(
        cosmo, q_grid_r, gp_r, gm_r, 0, hi - lo)
    pos_a = onp.asarray(pos_a)

    print("=== (b) unrolled grid + generalized wraparound function ===")
    pos_b, n_b, boxsize_b, res_b = run_open_buffered_subbox_general(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi, lo, hi, lo, hi)
    pos_b = onp.asarray(pos_b)

    max_diff = onp.max(onp.abs(pos_a - pos_b))
    rel = max_diff / onp.max(onp.abs(pos_a))
    print(f"shapes: a={pos_a.shape} b={pos_b.shape}")
    print(f"n_part: a={n_a} b={n_b}  boxsize: a={boxsize_a} b={boxsize_b}  res: a={res_a} b={res_b}")
    print(f"max|pos_a - pos_b| = {max_diff:.6e}  (relative: {rel:.6e})")


if __name__ == "__main__":
    main()
