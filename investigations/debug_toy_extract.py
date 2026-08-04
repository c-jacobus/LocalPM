import numpy as onp
import jax.numpy as jnp

RS = 32
DX = 1.0
ax = onp.arange(RS) * DX
qx, qy, qz = onp.meshgrid(ax, ax, ax, indexing="ij")
q_grid = jnp.asarray(onp.stack([qx, qy, qz], axis=-1))  # (32,32,32,3), q_grid[i,j,k]=(i,j,k)*DX

def wrap_idx(lo, hi, res_super):
    return jnp.asarray(onp.arange(lo, hi) % res_super)

lo, hi = -3, 6  # wraps: window of 9 cells
idx_x = idx_y = idx_z = wrap_idx(lo, hi, RS)
print("idx:", onp.asarray(idx_x))

sub = q_grid[idx_x][:, idx_y][:, :, idx_z]
print("sub shape:", sub.shape)
print("sub[...,0] (X component) at [_,0,0]:", onp.asarray(sub[:, 0, 0, 0]))
print("sub[...,1] (Y component) at [0,_,0]:", onp.asarray(sub[0, :, 0, 1]))
print("sub[...,2] (Z component) at [0,0,_]:", onp.asarray(sub[0, 0, :, 2]))

k_x = onp.arange(hi - lo)
shift_1d = jnp.asarray((onp.asarray(idx_x) - k_x) * DX)
print("shift_1d:", onp.asarray(shift_1d))

shape3 = sub.shape[:3]
shift = jnp.stack([
    jnp.broadcast_to(shift_1d[:, None, None], shape3),
    jnp.broadcast_to(shift_1d[None, :, None], shape3),
    jnp.broadcast_to(shift_1d[None, None, :], shape3),
], axis=-1)

q_local = sub - shift
print("q_local[...,0] at [_,0,0]:", onp.asarray(q_local[:, 0, 0, 0]))
print("q_local[...,1] at [0,_,0]:", onp.asarray(q_local[0, :, 0, 1]))
print("q_local[...,2] at [0,0,_]:", onp.asarray(q_local[0, 0, :, 2]))
print("expect all three to be [0,1,2,...,8]")
