import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import buffer_width_test as bwt
from multi_chunk_tiling import extract_cube_general, BUF_CELLS

cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
lo, hi = -BUF_CELLS, bwt.RES_SUB_CORE + BUF_CELLS  # -13, 141

q_local_gen, gp_gen, gm_gen = extract_cube_general(
    q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi, lo, hi, lo, hi)

q_grid_r = jnp.roll(q_grid, BUF_CELLS, axis=(0, 1, 2))
q_grid_r = q_grid_r.at[0:BUF_CELLS, :, :, 0].add(-bwt.BOXSIZE_SUPER)
q_grid_r = q_grid_r.at[:, 0:BUF_CELLS, :, 1].add(-bwt.BOXSIZE_SUPER)
q_grid_r = q_grid_r.at[:, :, 0:BUF_CELLS, 2].add(-bwt.BOXSIZE_SUPER)
gp_r = jnp.roll(grad_phi_ini_grid, BUF_CELLS, axis=(0, 1, 2))
gm_r = jnp.roll(grad_inv_mu2_grid, BUF_CELLS, axis=(0, 1, 2))
q_local_orig, gp_orig, gm_orig = bwt.extract_cube(q_grid_r, gp_r, gm_r, 0, hi - lo)

print("q_local shapes:", onp.asarray(q_local_gen).shape, onp.asarray(q_local_orig).shape)
diff_q = onp.asarray(q_local_gen) - onp.asarray(q_local_orig)
print("q_local max|diff| =", onp.max(onp.abs(diff_q)))
print("q_local_gen[:5] =", onp.asarray(q_local_gen)[:5])
print("q_local_orig[:5] =", onp.asarray(q_local_orig)[:5])
print("q_local_gen min/max per axis:", onp.asarray(q_local_gen).min(axis=0), onp.asarray(q_local_gen).max(axis=0))
print("q_local_orig min/max per axis:", onp.asarray(q_local_orig).min(axis=0), onp.asarray(q_local_orig).max(axis=0))

diff_gp = onp.asarray(gp_gen) - onp.asarray(gp_orig)
print("grad_phi_ini_local max|diff| =", onp.max(onp.abs(diff_gp)))

# quick roll sanity: does jnp.roll with axis=(0,1,2) and scalar shift actually shift all 3 axes?
test = jnp.arange(4*4*4).reshape(4,4,4).astype(float)
rolled = jnp.roll(test, 1, axis=(0,1,2))
print("\nroll sanity: test[0,0,0]=", test[0,0,0], " rolled[1,1,1] should equal test[0,0,0]:", rolled[1,1,1])
print("rolled[0,0,0] should equal test[-1,-1,-1] =", test[-1,-1,-1], " got:", rolled[0,0,0])
