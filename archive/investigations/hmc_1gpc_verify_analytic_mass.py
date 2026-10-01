"""Spot-check the analytic mass_hat=1/(1-r_raw(k)^2) (k_weighted_likelihood.py's own derivation)
against a REAL finite-difference Fisher measurement under the NEW k-weighted likelihood, at 3 k
values spanning the range that matters -- per this project's own standing 'verify before
trusting' practice, before using the analytic mass matrix in a real chain."""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import abacus_1gpc_config as cfg
from whitened_fourier_coords import build_whitening
from k_weighted_likelihood import make_log_likelihood_k_weighted, verify_mass_matrix_analytic

CALIB_PATH = cfg.CACHE_DIR.parent / f"k_weighted_calibration_res{cfg.RES_LOCAL}.npz"
OBS_PATH = cfg.CACHE_DIR.parent / f"observation_cache_res{cfg.RES_LOCAL}.npz"


def main():
    m = cfg.build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]

    obs = onp.load(OBS_PATH)
    delta_final_obs = jnp.asarray(obs["delta_final_obs"])
    s_true = jnp.asarray(obs["s_true"])

    calib = onp.load(CALIB_PATH)
    q_grid = calib["q_grid"]
    inv_var_err = jnp.asarray(calib["inv_var_err"])

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    log_likelihood = make_log_likelihood_k_weighted(inv_var_err, cfg.RES_LOCAL, forward,
                                                    bare_delta_to_gp_gm, s_to_delta,
                                                    delta_final_obs)

    print("--- sanity: new log_likelihood(s_true) should be ~0 (resid~0 at s_true, regardless "
         "of weighting) ---", flush=True)
    ll_true = float(log_likelihood(s_true))
    lp_true = float(log_prior_whitened(s_true))
    print(f"log_likelihood(s_true)={ll_true:.6e}  log_prior(s_true)={lp_true:.6e}  "
         f"log_post(s_true)={ll_true+lp_true:.6e}", flush=True)

    print("\n--- Fisher spot-check: analytic 1/q-1 vs finite-difference, at 3 k values ---",
         flush=True)
    k_check = onp.array([0.03, 0.15, 0.5])
    fisher_cache = cfg.CACHE_DIR.parent / f"fisher_spotcheck_kweighted_res{cfg.RES_LOCAL}.npz"
    verify_mass_matrix_analytic(log_likelihood, s_true, cfg.RES_LOCAL, cfg.DX, q_grid, k_check,
                                cfg.BOXSIZE_LOCAL, eps_fd=1e-3, cache_path=fisher_cache)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
