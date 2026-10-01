"""Quick check: is the seed-42 chain's own frozen state (unchanged since iteration 17, resisting
9+ rejections across two step-size halvings) pathological in some way (NaN/huge gradient), or is
this ordinary HMC bad luck at a genuinely locally-stiff point?"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hmc_chunked_no_bias import build_forward_model, RES_LOCAL, DX
from whitened_fourier_coords import build_whitening

ckpt = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/hmc_chunked_no_bias_v4_random_movie_seed42/"
               "chain_checkpoint.npz")
x = jnp.asarray(ckpt["s"])
print(f"x: shape={x.shape} std={float(jnp.std(x)):.4e} min={float(jnp.min(x)):.4e} "
     f"max={float(jnp.max(x)):.4e} any_nan={bool(jnp.any(~jnp.isfinite(x)))}", flush=True)

m = build_forward_model()
forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]
gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)
delta_final_obs = forward(gp_true, gm_true)
noise_std = float(0.05 * jnp.std(delta_final_obs[core_mask_3d]))

boxsize_local = RES_LOCAL * DX
s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, boxsize_local)


def log_likelihood(s):
    delta_bare = s_to_delta(s)
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
    return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2


def log_post(s):
    return log_prior_whitened(s) + log_likelihood(s)


lp, g = jax.value_and_grad(log_post)(x)
print(f"log_post(x) = {float(lp):.6e}", flush=True)
print(f"|grad| = {float(jnp.linalg.norm(g)):.6e}  any_nan/inf in grad = "
     f"{bool(jnp.any(~jnp.isfinite(g)))}  max|grad| = {float(jnp.max(jnp.abs(g))):.6e}", flush=True)

# compare to the gradient magnitude AT s_true, for scale
s_true = delta_to_s(delta_ini_true_bare)
lp_true, g_true = jax.value_and_grad(log_post)(s_true)
print(f"[for scale] log_post(s_true)={float(lp_true):.6e}  |grad(s_true)|="
     f"{float(jnp.linalg.norm(g_true)):.6e}", flush=True)
print("DONE", flush=True)
