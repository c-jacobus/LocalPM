import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import buffer_width_test as bwt
from multi_chunk_tiling import extract_cube_general, BUF_CELLS

cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
lo, hi = -BUF_CELLS, bwt.RES_SUB_CORE + BUF_CELLS

# reference (a)'s internal IC extraction: roll then extract_cube(lo=0,hi=154)
def roll_q_with_value_correction(q_grid, shift, boxsize):
    q_rolled = jnp.roll(q_grid, shift, axis=(0, 1, 2))
    q_rolled = q_rolled.at[0:shift, :, :, 0].add(-boxsize)
    q_rolled = q_rolled.at[:, 0:shift, :, 1].add(-boxsize)
    q_rolled = q_rolled.at[:, :, 0:shift, 2].add(-boxsize)
    return q_rolled

q_grid_r = roll_q_with_value_correction(q_grid, BUF_CELLS, bwt.BOXSIZE_SUPER)
gp_r = jnp.roll(grad_phi_ini_grid, BUF_CELLS, axis=(0, 1, 2))
gm_r = jnp.roll(grad_inv_mu2_grid, BUF_CELLS, axis=(0, 1, 2))
q_local_a, gp_local_a, gm_local_a = bwt.extract_cube(q_grid_r, gp_r, gm_r, 0, hi - lo)

# reference (b)'s IC extraction: extract_cube_general(lo=-13,hi=141) on unrolled grid
q_local_b, gp_local_b, gm_local_b = extract_cube_general(
    q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi, lo, hi, lo, hi)

q_local_a, q_local_b = onp.asarray(q_local_a), onp.asarray(q_local_b)
gp_local_a, gp_local_b = onp.asarray(gp_local_a), onp.asarray(gp_local_b)
gm_local_a, gm_local_b = onp.asarray(gm_local_a), onp.asarray(gm_local_b)

print("q_local: max|diff| =", onp.max(onp.abs(q_local_a - q_local_b)))
print("q_local_a min/max:", q_local_a.min(axis=0), q_local_a.max(axis=0))
print("q_local_b min/max:", q_local_b.min(axis=0), q_local_b.max(axis=0))
print("gp_local: max|diff| =", onp.max(onp.abs(gp_local_a - gp_local_b)))
print("gm_local: max|diff| =", onp.max(onp.abs(gm_local_a - gm_local_b)))

# also check driver.initial_state output
from hyppm import driver
x_a, pi_a = driver.initial_state(cosmo, jnp.asarray(q_local_a), jnp.asarray(gp_local_a), jnp.asarray(gm_local_a), bwt.A_INI)
x_b, pi_b = driver.initial_state(cosmo, jnp.asarray(q_local_b), jnp.asarray(gp_local_b), jnp.asarray(gm_local_b), bwt.A_INI)
x_a, x_b = onp.asarray(x_a), onp.asarray(x_b)
pi_a, pi_b = onp.asarray(pi_a), onp.asarray(pi_b)
print("\nx0: max|diff| =", onp.max(onp.abs(x_a - x_b)))
print("pi0: max|diff| =", onp.max(onp.abs(pi_a - pi_b)))
