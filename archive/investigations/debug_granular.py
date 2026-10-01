import numpy as onp
import jax.numpy as jnp

import buffer_width_test as bwt
from multi_chunk_tiling import wrap_idx

RS = bwt.RES_SUPER
DX = bwt.DX
ax = onp.arange(RS) * DX
qx, qy, qz = onp.meshgrid(ax, ax, ax, indexing="ij")
q_grid = jnp.asarray(onp.stack([qx, qy, qz], axis=-1))

lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = -13, 141, -13, 141, -13, 141
idx_x, idx_y, idx_z = wrap_idx(lo_x, hi_x, RS), wrap_idx(lo_y, hi_y, RS), wrap_idx(lo_z, hi_z, RS)
print("idx_x[:15] =", onp.asarray(idx_x)[:15])
print("idx_y[:15] =", onp.asarray(idx_y)[:15])
print("idx_z[:15] =", onp.asarray(idx_z)[:15])
print("idx_x == idx_y?", onp.array_equal(onp.asarray(idx_x), onp.asarray(idx_y)))

sub = q_grid[idx_x][:, idx_y][:, :, idx_z]
print("sub shape:", sub.shape)
print("sub[...,0] at [_,0,0], first 15:", onp.asarray(sub[:15, 0, 0, 0]))
print("sub[...,1] at [0,_,0], first 15:", onp.asarray(sub[0, :15, 0, 1]))
print("sub[...,2] at [0,0,_], first 15:", onp.asarray(sub[0, 0, :15, 2]))

k_x = onp.arange(hi_x - lo_x)
k_y = onp.arange(hi_y - lo_y)
k_z = onp.arange(hi_z - lo_z)
shift_x_1d = jnp.asarray((onp.asarray(idx_x) - k_x) * DX)
shift_y_1d = jnp.asarray((onp.asarray(idx_y) - k_y) * DX)
shift_z_1d = jnp.asarray((onp.asarray(idx_z) - k_z) * DX)
print("shift_x_1d[:15] =", onp.asarray(shift_x_1d)[:15])
print("shift_y_1d[:15] =", onp.asarray(shift_y_1d)[:15])
print("shift_z_1d[:15] =", onp.asarray(shift_z_1d)[:15])

shape3 = sub.shape[:3]
shift = jnp.stack([
    jnp.broadcast_to(shift_x_1d[:, None, None], shape3),
    jnp.broadcast_to(shift_y_1d[None, :, None], shape3),
    jnp.broadcast_to(shift_z_1d[None, None, :], shape3),
], axis=-1)
print("shift[...,0] at [_,0,0], first 15:", onp.asarray(shift[:15, 0, 0, 0]))
print("shift[...,1] at [0,_,0], first 15:", onp.asarray(shift[0, :15, 0, 1]))
print("shift[...,2] at [0,0,_], first 15:", onp.asarray(shift[0, 0, :15, 2]))

q_local = sub - shift
print("q_local[...,0] at [_,0,0], first 15:", onp.asarray(q_local[:15, 0, 0, 0]))
print("q_local[...,1] at [0,_,0], first 15:", onp.asarray(q_local[0, :15, 0, 1]))
print("q_local[...,2] at [0,0,_], first 15:", onp.asarray(q_local[0, 0, :15, 2]))

print("\n=== flatten/reshape round-trip test ===")
q_local_flat = q_local.reshape(-1, 3)
q_local_back = q_local_flat.reshape(shape3 + (3,))
print("q_local_back[...,0] min/max:", onp.asarray(q_local_back[..., 0]).min(), onp.asarray(q_local_back[..., 0]).max())
print("q_local_back[...,1] min/max:", onp.asarray(q_local_back[..., 1]).min(), onp.asarray(q_local_back[..., 1]).max())
print("q_local_back[...,2] min/max:", onp.asarray(q_local_back[..., 2]).min(), onp.asarray(q_local_back[..., 2]).max())
