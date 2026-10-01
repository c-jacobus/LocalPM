"""Follow-up: eps=0.01 was ALSO chaotic (1.3e10), non-monotonically worse than eps=0.03/0.1/0.3
-- the "tame" region right at s_true may be a narrow spike, not a smoothly-widening basin. Checks
much smaller eps to find where (if anywhere) the transition actually sits."""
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


def log_likelihood(s):
    delta_bare = s_to_delta(s)
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
    return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2


def log_post(s):
    return log_prior_whitened(s) + log_likelihood(s)


key = jax.random.PRNGKey(3)
for eps in [0.003, 0.001, 0.0003, 0.0001]:
    key, k = jax.random.split(key)
    noise = jax.random.normal(k, s_true.shape, dtype=jnp.float64)
    s_pert = s_true + eps * noise
    t0 = time.time()
    lp, g = jax.value_and_grad(log_post)(s_pert)
    gnorm = float(jnp.linalg.norm(g))
    print(f"eps={eps:.5f}: log_post={float(lp):.4e} |grad|={gnorm:.4e} "
         f"n_nonfinite={int(jnp.sum(~jnp.isfinite(g)))}  ({time.time()-t0:.1f}s)", flush=True)

print("DONE", flush=True)
