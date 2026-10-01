"""The decisive fix + gate, per a domain-expert correction of the v2 k-weighted-likelihood
approach (ATLAS_WIENER_WARMSTART.md sec 13 follow-up): d=forward(delta_true) was NEVER given real
noise in this whole investigation (v1 or v2) -- `noise_std` was always an ASSUMED likelihood
scale, never actually injected into the data. That makes recovering delta_true a near-degenerate
"exact noiseless inversion" problem (log_likelihood(s)<=0=log_likelihood(s_true) for ANY
nonnegative per-mode weighting, so s_true is the unique global max of ANY correctly-built
likelihood by construction) -- NOT evidence the likelihood's own WEIGHTING was wrong. Confirmed
directly (`hmc_1gpc_diagnose_prior_arbitrage.py`): under v2's r_raw-calibrated likelihood,
log_prior(s0)-log_prior(s_true)=+1.36e7 (s0 is enormously cheaper as a smooth field) vs
log_likelihood(s_true)-log_likelihood(s0)=+1.31e5 (the ENTIRE likelihood penalty for s0's huge
residual is only ~1% the size of the prior gain) -- a real, quantitatively confirmed prior-
arbitrage failure, traced to circularity: P_err(k) was derived FROM r_raw(k), which reflects
genuine but DETERMINISTIC nonlinear mode-mixing, not stochastic noise -- installing it as a noise
budget makes the likelihood swallow exactly the residual it should penalize (per-k-bin table:
>70% of the raw residual power sits at k>0.4, contributing <2% of the total likelihood penalty,
because inv_var_err collapses toward zero there as r_raw->0).

THE FIX (this script): revert to v1's own i.i.d.-per-voxel, core-masked, DECLARED-noise_std
likelihood (never itself the problem) but, critically, actually ADD real N(0, noise_std^2) noise
to the cached observation first. This is the one missing piece: with real noise present, delta_
true is a "typical" high-probability point of a well-posed posterior (not a literal unique
zero-measure optimum), which is what HMC on a Bayesian inverse problem actually assumes. The
Fisher-diagonal mass matrix (finite-difference, `fisher_mass_matrix_lib.py`, unchanged) is
reused directly against this i.i.d. likelihood exactly as v1 already did -- no r_raw-based
recalibration needed at all once real noise is present.

GATE (per explicit critique instruction): do not launch any new chain until
log_post_noisy(s_true) > log_post_noisy(s0) is confirmed. Efficient by construction: forward(
s_true) IS delta_final_obs (cached, no new compute); only ONE new forward pass (at s0) is needed.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import abacus_1gpc_config as cfg
from whitened_fourier_coords import build_whitening
from hyppm.inference.fisher_mass_matrix_lib import measure_fisher_diagonal, build_mass_hat

OBS_PATH = "/pscratch/sd/c/cjacobus/hyppm_runs/observation_cache_res348.npz"
NOISY_OBS_PATH = "/pscratch/sd/c/cjacobus/hyppm_runs/observation_cache_noisy_res348.npz"
NOISE_SEED = 12345


def main():
    m = cfg.build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
    core_mask_3d = onp.asarray(m["core_mask_3d"])

    obs = onp.load(OBS_PATH)
    delta_final_obs = onp.asarray(obs["delta_final_obs"])
    noise_std = float(obs["noise_std"])
    print(f"declared noise_std (5% of true final-field core RMS, chosen not calibrated from "
         f"r_raw) = {noise_std:.4e}", flush=True)

    print("\n--- injecting REAL N(0, noise_std^2) noise into d (never done before this script "
         "in this whole investigation -- v1 and v2 both used a purely deterministic d, "
         "noise_std only as an ASSUMED likelihood scale) ---", flush=True)
    rng = onp.random.default_rng(NOISE_SEED)
    noise = rng.normal(0.0, noise_std, size=delta_final_obs.shape).astype(delta_final_obs.dtype)
    delta_final_obs_noisy = delta_final_obs + noise
    core_noise_rms = float(onp.std(noise[core_mask_3d]))
    print(f"injected noise core RMS = {core_noise_rms:.4e} (should ~= noise_std = {noise_std:.4e})",
         flush=True)
    onp.savez(NOISY_OBS_PATH, delta_final_obs_noisy=delta_final_obs_noisy, noise=noise,
             noise_std=noise_std, seed=NOISE_SEED)
    print(f"saved -> {NOISY_OBS_PATH}", flush=True)

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    s_true = jnp.asarray(obs["s_true"])
    s0 = jnp.asarray(obs["s0"])
    delta_final_obs_noisy_j = jnp.asarray(delta_final_obs_noisy)
    core_mask_j = jnp.asarray(core_mask_3d)

    def log_likelihood_noisy(s):
        delta_bare = s_to_delta(s)
        gp, gm = bare_delta_to_gp_gm(delta_bare)
        delta_final = forward(gp, gm)
        resid = jnp.where(core_mask_j, delta_final - delta_final_obs_noisy_j, 0.0)
        return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2

    def log_post_noisy(s):
        return log_prior_whitened(s) + log_likelihood_noisy(s)

    print("\n--- decisive gate: log_post_noisy(s_true) vs log_post_noisy(s0) ---", flush=True)
    # forward(s_true) == delta_final_obs exactly (cached, by construction) -- no new compute.
    resid_true = onp.where(core_mask_3d, delta_final_obs - delta_final_obs_noisy, 0.0)
    ll_true = -0.5 * float(onp.sum(resid_true ** 2)) / noise_std ** 2
    lp_true = float(log_prior_whitened(s_true))
    print(f"s_true:  log_prior={lp_true:.6e}  log_likelihood={ll_true:.6e}  "
         f"log_post={lp_true + ll_true:.6e}  "
         f"(likelihood term should be ~ -0.5*n_core, i.e. O(1) per core voxel, NOT ~0 anymore)",
         flush=True)

    gp0, gm0 = bare_delta_to_gp_gm(s_to_delta(s0))
    delta_final_0 = forward(gp0, gm0)
    resid_0 = onp.where(core_mask_3d, onp.asarray(delta_final_0) - delta_final_obs_noisy, 0.0)
    ll_0 = -0.5 * float(onp.sum(resid_0 ** 2)) / noise_std ** 2
    lp_0 = float(log_prior_whitened(s0))
    print(f"s0(WF): log_prior={lp_0:.6e}  log_likelihood={ll_0:.6e}  "
         f"log_post={lp_0 + ll_0:.6e}", flush=True)

    gap = (lp_true + ll_true) - (lp_0 + ll_0)
    print(f"\nlog_post_noisy(s_true) - log_post_noisy(s0) = {gap:.6e}  "
         f"{'PASS -- s_true now correctly scores higher' if gap > 0 else 'FAIL -- still inverted'}",
         flush=True)

    print("\n--- Fisher-diagonal mass matrix against the NEW noisy-data i.i.d. likelihood "
         "(same finite-difference machinery v1 already used, no r_raw involved at all) ---",
         flush=True)
    fisher_cache = ("/pscratch/sd/c/cjacobus/hyppm_runs/"
                    f"fisher_diagonal_calibration_noisy_res{cfg.RES_LOCAL}.npz")
    k_probe, fisher_vals = measure_fisher_diagonal(log_likelihood_noisy, s_true, cfg.RES_LOCAL,
                                                   cfg.DX, n_k=10, eps_fd=1e-3,
                                                   cache_path=fisher_cache)
    mass_hat = build_mass_hat(k_probe, fisher_vals, cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    print(f"mass_hat: min={float(jnp.min(mass_hat)):.4f} max={float(jnp.max(mass_hat)):.4f}",
         flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
