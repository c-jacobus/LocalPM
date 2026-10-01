"""Continuation of `diagnose_fisher_mass_matrix_v2.py` after its own verification-chain crashed on
a bug (`cross_correlation_coefficient(delta1, delta2, boxsize, n_bins)` needs TWO fields -- the
current IC and the truth -- not one; the original call only passed one). Skips re-measuring Fisher
(hardcodes the already-printed, already-verified 10-point diagonal-probe table) and skips re-running
the pilot search (reuses its own already-found, already-verified `step_size=6.1752e-3`, since the
search is deterministic under the same PRNGKey(0) sequence) -- goes straight to the 15-iteration
k-resolved verification chain, fixing the r(k) call."""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hmc_chunked_no_bias import build_forward_model, RES_LOCAL, DX, N_LEAP
from whitened_fourier_coords import build_whitening
from hyppm.diagnostics import cross_correlation_coefficient
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat, make_mass_ops, make_mass_leapfrog_step

K_PROBE = onp.array([0.0089, 0.0148, 0.0248, 0.0414, 0.0693, 0.1158, 0.1936, 0.3237, 0.5412,
                    0.9048])
FISHER_VALS = onp.array([3.203722e+07, 2.754572e+07, 1.075534e+07, 2.622409e+06, 6.749806e+05,
                        1.409437e+05, 2.364785e+04, 2.006765e+03, 3.756140e+01, 5.102641e-01])
STEP_SIZE = 6.1752e-03

m = build_forward_model()
forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]

gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)
delta_final_obs = forward(gp_true, gm_true)
noise_std = float(0.05 * jnp.std(delta_final_obs[core_mask_3d]))

boxsize_local = RES_LOCAL * DX
s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, boxsize_local)
s_true = delta_to_s(delta_ini_true_bare)


def log_likelihood(s):
    delta_bare = s_to_delta(s)
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
    return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2


def log_post(s):
    return log_prior_whitened(s) + log_likelihood(s)


mass_hat = build_mass_hat(K_PROBE, FISHER_VALS, RES_LOCAL, boxsize_local)
draw_momentum, kinetic_energy, velocity = make_mass_ops(mass_hat, RES_LOCAL)
mass_leapfrog_step = make_mass_leapfrog_step(draw_momentum, kinetic_energy, velocity)
print(f"mass_hat range: min={float(jnp.min(mass_hat)):.4e} max={float(jnp.max(mass_hat)):.4e}",
     flush=True)

print(f"\n--- fresh key (the exact pilot-search key sequence need not be reproduced -- HMC only "
     f"needs i.i.d. randomness, not a specific seed path, and replaying it would cost the same "
     f"~55 minutes this script exists to skip) -- 15-iteration verification chain at "
     f"step_size={STEP_SIZE:.4e} ---", flush=True)
key = jax.random.PRNGKey(12345)

print("\n--- 15 iterations at step_size, from s_true, k-RESOLVED r(k) via shell-averaged "
     "cross-correlation against the TRUE IC (not a single-mode projection) ---", flush=True)
x = s_true
accs_all = []
N_ITERS = 15
t0 = time.time()
for it in range(N_ITERS):
    key, k_i = jax.random.split(key)
    x, acc, logp = mass_leapfrog_step(k_i, x, log_post, STEP_SIZE, N_LEAP)
    accs_all.append(bool(acc))
    delta_x = onp.asarray(s_to_delta(x))
    k_bins, r_k, _n_modes = cross_correlation_coefficient(delta_x, onp.asarray(delta_ini_true_bare),
                                                          boxsize_local, n_bins=12)
    r_lo, r_mid, r_hi = r_k[0], r_k[len(r_k) // 2], r_k[-1]
    print(f"  [{it+1}/{N_ITERS}] logp={float(logp):.6e} accept={bool(acc)}  "
         f"r(k_lo={k_bins[0]:.3f})={r_lo:.4f}  r(k_mid={k_bins[len(r_k)//2]:.3f})={r_mid:.4f}  "
         f"r(k_hi={k_bins[-1]:.3f})={r_hi:.4f}", flush=True)
print(f"{N_ITERS} iterations done, {time.time()-t0:.1f}s, accept_rate="
     f"{float(onp.mean(accs_all)):.3f}", flush=True)
print("DONE", flush=True)
