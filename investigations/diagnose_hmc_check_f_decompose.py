"""Decomposes check F's Delta log_post at s_true+1*u_low into its prior vs likelihood pieces
(cheap: the prior term needs no forward model at all, and the likelihood term needs only ONE
forward pass, not a gradient) -- answers whether the "well constrained" verdict comes from the
prior alone (this mode's own amplitude is tightly set by P_target(k) at the box fundamental) or
from the likelihood (the forward model itself resists this large-scale shift)."""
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

s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, RES_LOCAL * DX)
s_true = delta_to_s(delta_ini_true_bare)

boxsize_local = RES_LOCAL * DX
k_F = 2 * jnp.pi / boxsize_local
x_idx = jnp.arange(RES_LOCAL) * DX
prof = jnp.cos(k_F * x_idx).reshape(RES_LOCAL, 1, 1)
u_low = jnp.broadcast_to(prof, (RES_LOCAL,) * 3)
u_low = u_low / jnp.linalg.norm(u_low)


def log_likelihood(s):
    delta_bare = s_to_delta(s)
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
    return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2


lp_prior_0 = float(log_prior_whitened(s_true))
lp_prior_1 = float(log_prior_whitened(s_true + 1.0 * u_low))
lik_0 = float(log_likelihood(s_true))
lik_1 = float(log_likelihood(s_true + 1.0 * u_low))

print(f"prior:      {lp_prior_0:.6e} -> {lp_prior_1:.6e}   Delta_prior={lp_prior_1 - lp_prior_0:.6e}",
     flush=True)
print(f"likelihood: {lik_0:.6e} -> {lik_1:.6e}   Delta_lik={lik_1 - lik_0:.6e}", flush=True)
print(f"total Delta = {(lp_prior_1 + lik_1) - (lp_prior_0 + lik_0):.6e}", flush=True)
print("DONE", flush=True)
