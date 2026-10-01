import numpy as onp
import jax.numpy as jnp

import buffer_width_test as bwt
from multi_chunk_tiling import extract_cube_general

RS = bwt.RES_SUPER
DX = bwt.DX
ax = onp.arange(RS) * DX
qx, qy, qz = onp.meshgrid(ax, ax, ax, indexing="ij")
q_grid = jnp.asarray(onp.stack([qx, qy, qz], axis=-1))
gp_grid = jnp.zeros_like(q_grid)
gm_grid = jnp.zeros_like(q_grid)

lo, hi = -13, 141
q_local, gp_local, gm_local = extract_cube_general(q_grid, gp_grid, gm_grid, lo, hi, lo, hi, lo, hi)
q_local = onp.asarray(q_local).reshape(hi - lo, hi - lo, hi - lo, 3)
print("q_local[...,0] min/max:", q_local[..., 0].min(), q_local[..., 0].max())
print("q_local[...,1] min/max:", q_local[..., 1].min(), q_local[..., 1].max())
print("q_local[...,2] min/max:", q_local[..., 2].min(), q_local[..., 2].max())
print("expect all three: 0.0 to", (hi - lo - 1) * DX)
