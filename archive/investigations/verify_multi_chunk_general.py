"""Two-part sanity check for multi_chunk_tiling.py, before trusting it for the real 8-chunk
assembly test: (1) a cheap, pure-indexing check that wraparound extraction is correct; (2) a full
physics check that run_open_buffered_subbox_general matches the original run_open_buffered_subbox
exactly in a NON-wrapping window (where the generalization's only difference from the original is
the refactored indexing, not new physics)."""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import buffer_width_test as bwt
from multi_chunk_tiling import run_open_buffered_subbox_general, wrap_idx


def check_wraparound_indexing():
    rng = onp.random.default_rng(0)
    RS = 32
    arr = jnp.asarray(rng.normal(size=(RS, RS, RS)))
    # a window that wraps on all 3 axes: [-3:6) on each axis
    lo, hi = -3, 6
    idx = wrap_idx(lo, hi, RS)
    got = arr[idx][:, idx][:, :, idx]
    # reference: np.roll shifts the wrap point to the end, then plain slicing works
    ref_full = onp.roll(onp.roll(onp.roll(onp.asarray(arr), -lo, axis=0), -lo, axis=1), -lo, axis=2)
    ref = ref_full[0:hi - lo, 0:hi - lo, 0:hi - lo]
    max_diff = onp.max(onp.abs(onp.asarray(got) - ref))
    print(f"[wraparound indexing check] max|diff| = {max_diff:.6e} (expect exactly 0.0)")
    assert max_diff == 0.0, "wraparound indexing does not match np.roll reference"
    print("PASS: wraparound indexing is correct.")


def check_physics_nonwrapping():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    # a safely-interior, NON-wrapping window matching the b=200 config used elsewhere this session
    lo, hi = 38, 218
    pos_orig, n_orig, boxsize_orig, res_orig = bwt.run_open_buffered_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi)
    pos_orig = onp.asarray(pos_orig)

    pos_gen, n_gen, boxsize_gen, res_gen = run_open_buffered_subbox_general(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi, lo, hi, lo, hi)
    pos_gen = onp.asarray(pos_gen)

    max_diff = onp.max(onp.abs(pos_orig - pos_gen))
    rel = max_diff / onp.max(onp.abs(pos_orig))
    print(f"shapes: orig={pos_orig.shape} gen={pos_gen.shape}")
    print(f"n_part: orig={n_orig} gen={n_gen}  boxsize: orig={boxsize_orig} gen={boxsize_gen}  "
          f"res: orig={res_orig} gen={res_gen}")
    print(f"[physics check, non-wrapping window] max|pos_orig - pos_gen| = {max_diff:.6e}  "
          f"(relative: {rel:.6e})")


if __name__ == "__main__":
    check_wraparound_indexing()
    check_physics_nonwrapping()
