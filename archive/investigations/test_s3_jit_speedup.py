import time
import numpy as onp
import jax
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp

from stencil_pm_driver_gated import compute_s3_flat, compute_s3_flat_jit

res_particle = 512
boxsize = 1000.0
dx_part = boxsize / res_particle
rng = onp.random.default_rng(0)
n = res_particle ** 3
x_flat = jnp.asarray((rng.uniform(0, boxsize, size=(n, 3))).astype(onp.float32))
q_flat = jnp.asarray((rng.uniform(0, boxsize, size=(n, 3))).astype(onp.float32))

s3_eager = compute_s3_flat(x_flat, q_flat, res_particle, dx_part, boxsize)
jax.block_until_ready(s3_eager)
s3_jit = compute_s3_flat_jit(x_flat, q_flat, res_particle, dx_part, boxsize)
jax.block_until_ready(s3_jit)
max_diff = float(jnp.max(jnp.abs(s3_eager - s3_jit)))
print(f"[check] max|eager - jit| = {max_diff:.3e}")
assert max_diff < 1e-6

t0 = time.time()
s3_eager = compute_s3_flat(x_flat, q_flat, res_particle, dx_part, boxsize)
jax.block_until_ready(s3_eager)
t_eager = time.time() - t0

t0 = time.time()
s3_jit = compute_s3_flat_jit(x_flat, q_flat, res_particle, dx_part, boxsize)
jax.block_until_ready(s3_jit)
t_jit = time.time() - t0

print(f"eager: {t_eager:.4f}s, jit (warm): {t_jit:.4f}s, speedup={t_eager/t_jit:.2f}x")
print("DONE")
