"""Is the posterior well-behaved NEAR the true mode (s_true), even though it's chaotically badly
behaved far from it (already established by diagnose_hmc_gradient.py)? Checks |grad(log_post)|
AT s_true and at a few small perturbations around it, at the original a_end=0.833 (z=0.2)."""
import time
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hmc_chunked_no_bias import build_forward_model, RES_LOCAL, DX
from whitened_fourier_coords import build_whitening

m = build_forward_model()
forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]

gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)
t0 = time.time()
delta_final_obs = forward(gp_true, gm_true)
print(f"forward(true) done, {time.time()-t0:.1f}s", flush=True)
noise_std = float(0.05 * jnp.std(delta_final_obs[core_mask_3d]))
print(f"noise_std={noise_std:.4e}", flush=True)

s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, RES_LOCAL * DX)
s_true = delta_to_s(delta_ini_true_bare)


def log_likelihood(s):
    delta_bare = s_to_delta(s)
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
    return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2


def log_post(s):
    return log_prior_whitened(s) + log_likelihood(s)


t0 = time.time()
lp, g = jax.value_and_grad(log_post)(s_true)
print(f"AT s_true: log_post={float(lp):.4e} |grad|={float(jnp.linalg.norm(g)):.4e} "
     f"n_nonfinite={int(jnp.sum(~jnp.isfinite(g)))}  ({time.time()-t0:.1f}s)", flush=True)

key = jax.random.PRNGKey(2)
for eps in [0.3, 0.1, 0.03, 0.01]:
    key, k = jax.random.split(key)
    noise = jax.random.normal(k, s_true.shape, dtype=jnp.float64)
    s_pert = s_true + eps * noise
    t0 = time.time()
    lp, g = jax.value_and_grad(log_post)(s_pert)
    gnorm = float(jnp.linalg.norm(g))
    print(f"eps={eps:.3f}: log_post={float(lp):.4e} |grad|={gnorm:.4e} "
         f"n_nonfinite={int(jnp.sum(~jnp.isfinite(g)))}  ({time.time()-t0:.1f}s)", flush=True)

print("DONE", flush=True)
