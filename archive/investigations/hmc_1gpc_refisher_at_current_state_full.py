"""Full 10-probe Fisher-diagonal recalibration AT THE CHAIN'S OWN CURRENT (stalled) STATE, against
the noisy likelihood -- follow-up to the decisive 3-probe spot-check
(hmc_1gpc_refisher_at_current_state.py), which found the reused v1 (s_true-calibrated) mass matrix
is close (~1.2-1.25x) at low/mid k but off by ~69x at k=0.9048 (badly underestimating the current
state's own local stiffness there). Matches the original 10-probe convention (measure_fisher_
diagonal's own geomspace(k_F,k_Nyq,10)) so build_mass_hat's log-log interpolation has the same
resolution as every prior calibration in this project.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import abacus_1gpc_config as cfg
from whitened_fourier_coords import build_whitening
from hyppm.inference.fisher_mass_matrix_lib import measure_fisher_diagonal, build_mass_hat

PSCRATCH = "/pscratch/sd/c/cjacobus/hyppm_runs"
SNAPSHOT = f"{PSCRATCH}/hmc_1gpc_wf_warmstart_v3_seed1/x_state_snapshot_iter33.npz"
FISHER_CACHE_V1 = f"{PSCRATCH}/fisher_diagonal_calibration_1gpc_res{cfg.RES_LOCAL}.npz"
NOISY_OBS_PATH = f"{PSCRATCH}/observation_cache_noisy_res{cfg.RES_LOCAL}.npz"


def main():
    m = cfg.build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
    core_mask_3d = onp.asarray(m["core_mask_3d"])
    core_mask_j = jnp.asarray(core_mask_3d)

    noisy = onp.load(NOISY_OBS_PATH)
    noise_std = float(noisy["noise_std"])
    delta_final_obs_noisy = jnp.asarray(noisy["delta_final_obs_noisy"])

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)

    def log_likelihood(s):
        delta_bare = s_to_delta(s)
        gp, gm = bare_delta_to_gp_gm(delta_bare)
        delta_final = forward(gp, gm)
        resid = jnp.where(core_mask_j, delta_final - delta_final_obs_noisy, 0.0)
        return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2

    x_in = onp.load(SNAPSHOT)
    x_current = jnp.asarray(x_in["x"])

    print("--- FULL (10-probe) Fisher-diagonal recalibration at the current stalled state ---",
         flush=True)
    fisher_cache_full = f"{PSCRATCH}/fisher_diagonal_calibration_current_state_full_res{cfg.RES_LOCAL}.npz"
    k_probe, fisher_vals = measure_fisher_diagonal(
        log_likelihood, x_current, cfg.RES_LOCAL, cfg.DX, n_k=10, eps_fd=1e-3,
        cache_path=fisher_cache_full)

    mass_hat_new = build_mass_hat(k_probe, fisher_vals, cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    print(f"\nnew mass_hat (calibrated at current state): min={float(jnp.min(mass_hat_new)):.4f} "
         f"max={float(jnp.max(mass_hat_new)):.4f}", flush=True)

    fisher_v1 = onp.load(FISHER_CACHE_V1)
    k_probe_v1 = onp.asarray(fisher_v1["k_probe"])
    fisher_vals_v1 = onp.asarray(fisher_v1["fisher_vals"])
    print("\n--- full comparison table: reused (s_true) vs recalibrated (current state) ---",
         flush=True)
    print(f"{'k_probe':>10} {'fisher(s_true)':>16} {'fisher(current)':>16} {'ratio':>12}",
         flush=True)
    for kp, fv_cur in zip(onp.asarray(k_probe), onp.asarray(fisher_vals)):
        fv_true = onp.exp(onp.interp(onp.log(kp), onp.log(k_probe_v1),
                                     onp.log(onp.clip(fisher_vals_v1, 1e-300, None))))
        print(f"{kp:10.4f} {fv_true:16.4e} {fv_cur:16.4e} {fv_cur/fv_true:12.4e}", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
