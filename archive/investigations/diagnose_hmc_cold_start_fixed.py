"""Re-does the ORIGINAL "cold-start gradient explodes chaotically" experiment
(`diagnose_hmc_gradient.py`'s damp-scan, `diagnose_hmc_near_truth{,2}.py`'s eps-scan toward truth)
but from a genuinely FRESH, FULL random prior draw (uncorrelated with s_true, not a damped/eps-
scaled version of it) -- the actual "cold start" scenario -- now that `whitened_fourier_coords.py`'s
normalization bug is fixed. Checks log_post/|grad| at several such draws, plus a short
interpolation between s_true and one random draw, to see whether a genuine chaos wall exists
somewhere between them or whether (as the near-truth eps-scan already found) the landscape stays
smooth and tractable throughout."""
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hmc_chunked_no_bias import build_forward_model, RES_LOCAL, DX
from whitened_fourier_coords import build_whitening

m = build_forward_model()
forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]

gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)
delta_final_obs = forward(gp_true, gm_true)
noise_std = float(0.05 * jnp.std(delta_final_obs[core_mask_3d]))
print(f"noise_std={noise_std:.4e}", flush=True)

s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, RES_LOCAL * DX)
s_true = delta_to_s(delta_ini_true_bare)
d = RES_LOCAL ** 3
print(f"d={d} std(s_true)={float(jnp.std(s_true)):.6f}", flush=True)


def log_likelihood(s):
    delta_bare = s_to_delta(s)
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
    return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2


def log_post(s):
    return log_prior_whitened(s) + log_likelihood(s)


print("\n--- fresh, FULL random prior draws (genuine cold start, uncorrelated with s_true) ---",
     flush=True)
key = jax.random.PRNGKey(100)
for trial in range(3):
    key, k = jax.random.split(key)
    s_rand = jax.random.normal(k, s_true.shape, dtype=jnp.float64)
    t0 = time.time()
    lp, g = jax.value_and_grad(log_post)(s_rand)
    gnorm = float(jnp.linalg.norm(g))
    lp_prior = float(log_prior_whitened(s_rand))
    print(f"trial {trial}: log_post={float(lp):.4e}  log_prior={lp_prior:.4e}  |grad|={gnorm:.4e}  "
         f"n_nonfinite={int(jnp.sum(~jnp.isfinite(g)))}  ({time.time() - t0:.1f}s)", flush=True)

print("\n--- interpolation s_true -> one random draw, alpha in [0,1] ---", flush=True)
key, k = jax.random.split(key)
s_rand_fixed = jax.random.normal(k, s_true.shape, dtype=jnp.float64)
for alpha in [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]:
    s_interp = (1 - alpha) * s_true + alpha * s_rand_fixed
    t0 = time.time()
    lp, g = jax.value_and_grad(log_post)(s_interp)
    gnorm = float(jnp.linalg.norm(g))
    print(f"alpha={alpha:.2f}: log_post={float(lp):.4e}  |grad|={gnorm:.4e}  "
         f"n_nonfinite={int(jnp.sum(~jnp.isfinite(g)))}  ({time.time() - t0:.1f}s)", flush=True)

print("\nDONE", flush=True)
