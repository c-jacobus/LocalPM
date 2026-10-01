"""Quick diagnostic: is the pilot search's own persistent 0%-acceptance a genuine (if extreme)
steep-likelihood issue, or actual NaN/Inf numerical blowup? Checks log_post AND its gradient norm
at several damping levels, and at a couple of small step sizes along one leapfrog trajectory."""
import time
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hmc_chunked_no_bias import build_forward_model, load_true_local_density, RES_LOCAL, DX, A_INI
from whitened_fourier_coords import build_whitening

m = build_forward_model()
forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]
D_i = m["D_i"]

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


key = jax.random.PRNGKey(0)
s0_full = jax.random.normal(key, s_true.shape, dtype=jnp.float64)

for damp in [0.03, 0.01, 0.003, 0.001]:
    s0 = damp * s0_full
    t0 = time.time()
    lp, g = jax.value_and_grad(log_post)(s0)
    lp = float(lp)
    gnorm = float(jnp.linalg.norm(g))
    n_nan = int(jnp.sum(~jnp.isfinite(g)))
    print(f"damp={damp:.4f}: log_post={lp:.4e} |grad|={gnorm:.4e} n_nonfinite_grad={n_nan} "
         f"({time.time()-t0:.1f}s)", flush=True)

print("\n--- single leapfrog trajectory at damp=0.01, checking intermediate energies ---",
     flush=True)
damp = 0.01
s0 = damp * s0_full
step_sizes = [1e-6, 1e-7, 1e-8, 1e-9]
for step in step_sizes:
    lp0, g0 = jax.value_and_grad(log_post)(s0)
    p0 = jax.random.normal(jax.random.PRNGKey(1), s0.shape, dtype=jnp.float64)
    H0 = -float(lp0) + 0.5 * float(jnp.sum(p0 ** 2))
    p_half = p0 + 0.5 * step * g0
    x1 = s0 + step * p_half
    lp1, g1 = jax.value_and_grad(log_post)(x1)
    finite1 = bool(jnp.all(jnp.isfinite(g1)))
    p1 = p_half + 0.5 * step * g1
    H1 = -float(lp1) + 0.5 * float(jnp.sum(p1 ** 2))
    print(f"step={step:.1e}: H0={H0:.4e} H1={H1:.4e} dH={H1-H0:.4e} "
         f"lp1={float(lp1):.4e} grad1_finite={finite1}", flush=True)

print("DONE", flush=True)
