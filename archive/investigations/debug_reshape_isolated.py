import numpy as onp
import jax.numpy as jnp

N = 154
# a completely plain, "clean" array: value at [i,j,k,c] = i if c==0, j if c==1, k if c==2
ax = onp.arange(N).astype(float)
X, Y, Z = onp.meshgrid(ax, ax, ax, indexing="ij")
arr = jnp.asarray(onp.stack([X, Y, Z], axis=-1))  # (N,N,N,3), fully "clean", no fancy indexing
print("before reshape: [...,0] min/max:", onp.asarray(arr[..., 0]).min(), onp.asarray(arr[..., 0]).max())
print("before reshape: [...,1] min/max:", onp.asarray(arr[..., 1]).min(), onp.asarray(arr[..., 1]).max())
print("before reshape: [...,2] min/max:", onp.asarray(arr[..., 2]).min(), onp.asarray(arr[..., 2]).max())

flat = arr.reshape(-1, 3)
back = flat.reshape(N, N, N, 3)
print("\nafter round-trip: [...,0] min/max:", onp.asarray(back[..., 0]).min(), onp.asarray(back[..., 0]).max())
print("after round-trip: [...,1] min/max:", onp.asarray(back[..., 1]).min(), onp.asarray(back[..., 1]).max())
print("after round-trip: [...,2] min/max:", onp.asarray(back[..., 2]).min(), onp.asarray(back[..., 2]).max())

diff = onp.asarray(arr) - onp.asarray(back)
print("\nmax|arr - back| =", onp.max(onp.abs(diff)))
