import numpy as onp
import jax.numpy as jnp

RS = 256
DX = 1.0
ax = onp.arange(RS) * DX
qx, qy, qz = onp.meshgrid(ax, ax, ax, indexing="ij")
q_grid = jnp.asarray(onp.stack([qx, qy, qz], axis=-1))

lo, hi = -13, 141
idx = jnp.asarray(onp.arange(lo, hi) % RS)
k = onp.arange(hi - lo)
shift_1d = jnp.asarray((onp.asarray(idx) - k) * DX)

print("=== attempt 1: jnp.take instead of chained __getitem__ ===")
sub1 = jnp.take(q_grid, idx, axis=0)
sub1 = jnp.take(sub1, idx, axis=1)
sub1 = jnp.take(sub1, idx, axis=2)
shape3 = sub1.shape[:3]
shift = jnp.stack([
    jnp.broadcast_to(shift_1d[:, None, None], shape3),
    jnp.broadcast_to(shift_1d[None, :, None], shape3),
    jnp.broadcast_to(shift_1d[None, None, :], shape3),
], axis=-1)
q_local1 = (sub1 - shift).reshape(-1, 3).reshape(shape3 + (3,))
print("take-based [...,0] min/max:", float(q_local1[..., 0].min()), float(q_local1[..., 0].max()))
print("take-based [...,1] min/max:", float(q_local1[..., 1].min()), float(q_local1[..., 1].max()))
print("take-based [...,2] min/max:", float(q_local1[..., 2].min()), float(q_local1[..., 2].max()))

print("\n=== attempt 2: jnp.stack shift with tile instead of broadcast_to ===")
sub2 = q_grid[idx][:, idx][:, :, idx]
shift_x = jnp.tile(shift_1d[:, None, None], (1, shape3[1], shape3[2]))
shift_y = jnp.tile(shift_1d[None, :, None], (shape3[0], 1, shape3[2]))
shift_z = jnp.tile(shift_1d[None, None, :], (shape3[0], shape3[1], 1))
shift2 = jnp.stack([shift_x, shift_y, shift_z], axis=-1)
q_local2 = (sub2 - shift2).reshape(-1, 3).reshape(shape3 + (3,))
print("tile-based [...,0] min/max:", float(q_local2[..., 0].min()), float(q_local2[..., 0].max()))
print("tile-based [...,1] min/max:", float(q_local2[..., 1].min()), float(q_local2[..., 1].max()))
print("tile-based [...,2] min/max:", float(q_local2[..., 2].min()), float(q_local2[..., 2].max()))

print("\n=== attempt 3: subtract per-component BEFORE stacking (no 4D shift array at all) ===")
sub3 = q_grid[idx][:, idx][:, :, idx]
local_x = sub3[..., 0] - shift_1d[:, None, None]
local_y = sub3[..., 1] - shift_1d[None, :, None]
local_z = sub3[..., 2] - shift_1d[None, None, :]
q_local3 = jnp.stack([local_x, local_y, local_z], axis=-1)
q_local3_flat_back = q_local3.reshape(-1, 3).reshape(shape3 + (3,))
print("per-component [...,0] min/max:", float(q_local3_flat_back[..., 0].min()), float(q_local3_flat_back[..., 0].max()))
print("per-component [...,1] min/max:", float(q_local3_flat_back[..., 1].min()), float(q_local3_flat_back[..., 1].max()))
print("per-component [...,2] min/max:", float(q_local3_flat_back[..., 2].min()), float(q_local3_flat_back[..., 2].max()))
