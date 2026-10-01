"""Session-2 critique: verify the AOT-compiled `short_range_force_gated` (1) reproduces the
eager call bit-identically, and (2) actually survives `jax.clear_caches()` (the whole point)."""
import time
import numpy as onp
import jax
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp

from gated_stencil import short_range_force_gated
from stencil_pm_driver_gated import short_range_force_gated_jit

res = 64
boxsize = 200.0
dx_mesh = boxsize / res
rng = onp.random.default_rng(0)
idx_grid = onp.arange(res) * dx_mesh
qx, qy, qz = onp.meshgrid(idx_grid, idx_grid, idx_grid, indexing="ij")
q = onp.stack([qx, qy, qz], axis=-1)
disp = rng.normal(scale=0.3, size=q.shape)
x_grid = jnp.asarray((q + disp) % boxsize, dtype=jnp.float32)

r_arr_ext = jnp.asarray(onp.linspace(0.001, 4 * dx_mesh, 200), dtype=jnp.float32)
delta_f_ext = jnp.asarray(-1.0 / (onp.asarray(r_arr_ext) + 0.1) ** 2, dtype=jnp.float32)
s3_flat = jnp.asarray(rng.uniform(0, 1, size=res ** 3), dtype=jnp.float32)
w, f, n_bins = 2, 0.2, 4000
eps = 0.05

F_eager, n_over_eager, cap_eager = short_range_force_gated(
    x_grid, boxsize, dx_mesh, w, r_arr_ext, delta_f_ext, s3_flat, f, eps=eps, n_bins=n_bins)
jax.block_until_ready(F_eager)

lowered = short_range_force_gated_jit.lower(
    x_grid, boxsize, dx_mesh, r_arr_ext, delta_f_ext, s3_flat, w=w, f=f, eps=eps, n_bins=n_bins)
compiled = lowered.compile()
F_aot, n_over_aot, cap_aot = compiled(x_grid, boxsize, dx_mesh, r_arr_ext, delta_f_ext, s3_flat,
                                     eps=eps)
jax.block_until_ready(F_aot)

max_diff = float(jnp.max(jnp.abs(F_eager - F_aot)))
print(f"[check] max|eager - aot| = {max_diff:.3e}, n_overflow eager={n_over_eager} aot={n_over_aot}, "
     f"capacity eager={cap_eager} aot={cap_aot}")
assert max_diff == 0.0, "AOT-compiled gated stencil diverges from the eager reference"
assert n_over_eager == n_over_aot and cap_eager == cap_aot

# Timing: eager call AFTER jax.clear_caches() (the production driver's own per-step pattern) vs
# the held AOT executable called the SAME way.
jax.clear_caches()
t0 = time.time()
F_e2, _, _ = short_range_force_gated(x_grid, boxsize, dx_mesh, w, r_arr_ext, delta_f_ext, s3_flat,
                                     f, eps=eps, n_bins=n_bins)
jax.block_until_ready(F_e2)
t_eager_postclear = time.time() - t0

jax.clear_caches()
t0 = time.time()
F_a2 = compiled(x_grid, boxsize, dx_mesh, r_arr_ext, delta_f_ext, s3_flat, eps=eps)
jax.block_until_ready(F_a2)
t_aot_postclear = time.time() - t0

print(f"post-clear_caches(): eager={t_eager_postclear:.4f}s, AOT-held={t_aot_postclear:.4f}s, "
     f"speedup={t_eager_postclear/t_aot_postclear:.2f}x")
print("DONE")
