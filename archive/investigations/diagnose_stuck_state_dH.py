"""Direct energy-error (dH) scan at the seed-42 chain's own frozen/stuck state, across several
step sizes, to find what step is ACTUALLY safe there -- rather than continuing to guess-and-check
via expensive ~2min full HMC iterations. Uses the SAME mass-matrix leapfrog machinery
(`fisher_mass_matrix_lib.py`) as the real chain."""
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hmc_chunked_no_bias import build_forward_model, RES_LOCAL, DX, N_LEAP
from whitened_fourier_coords import build_whitening
from hyppm.inference.fisher_mass_matrix_lib import measure_fisher_diagonal, build_mass_hat, make_mass_ops

ckpt = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/hmc_chunked_no_bias_v4_random_movie_seed42/"
               "chain_checkpoint.npz")
x0 = jnp.asarray(ckpt["s"])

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


fisher_cache = "/pscratch/sd/c/cjacobus/hyppm_runs/fisher_diagonal_calibration.npz"
s_true = delta_to_s(delta_ini_true_bare)
k_probe, fisher_vals = measure_fisher_diagonal(log_likelihood, s_true, RES_LOCAL, DX, n_k=10,
                                               eps_fd=1e-3, cache_path=fisher_cache)
mass_hat = build_mass_hat(k_probe, fisher_vals, RES_LOCAL, boxsize_local)
draw_momentum, kinetic_energy, velocity = make_mass_ops(mass_hat, RES_LOCAL)


def leapfrog_dH(key, x, step_size, n_leap):
    key_p, key_u = jax.random.split(key)
    p0 = draw_momentum(key_p)
    logp0, g0 = jax.value_and_grad(log_post)(x)
    H0 = -logp0 + kinetic_energy(p0)
    p = p0 + 0.5 * step_size * g0
    xn = x
    for i in range(n_leap):
        xn = xn + step_size * velocity(p)
        g = jax.grad(log_post)(xn)
        p = p + step_size * g * (1.0 if i < n_leap - 1 else 0.5)
    logpn = log_post(xn)
    Hn = -logpn + kinetic_energy(p)
    return float(H0), float(Hn), float(logpn), bool(jnp.isfinite(Hn))


key = jax.random.PRNGKey(0)
for step in (1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5, 1.0e-5, 3.0e-6, 1.0e-6):
    key, k_i = jax.random.split(key)
    t0 = time.time()
    H0, Hn, logpn, finite = leapfrog_dH(k_i, x0, step, N_LEAP)
    dH = Hn - H0
    print(f"step={step:.2e}  H0={H0:.6e}  Hn={Hn:.6e}  dH={dH:.6e}  logpn={logpn:.6e}  "
         f"finite={finite}  accept_prob~{min(1.0, onp.exp(-max(dH,0))) if finite else 0.0:.4f}  "
         f"({time.time()-t0:.1f}s)", flush=True)
print("DONE", flush=True)
