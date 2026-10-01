"""Re-measure the Fisher-diagonal mass matrix AT THE CHAIN'S OWN CURRENT (stalled) STATE, against
the noisy likelihood -- not at s_true. Per a domain-expert hypothesis: the reused v1 mass matrix
(calibrated at s_true) may not reflect the local curvature where the chain is actually stalled,
since the forward model is highly nonlinear and the chain has moved ~40% of the total log-posterior
distance from s0 toward s_true. 3 probes (per their own request) -- cheap enough to be decisive
without a long GPU commitment on this contended node.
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

    print("--- measuring Fisher-diagonal AT THE CURRENT (stalled) STATE, 3 probes, against the "
         "SAME noisy likelihood ---", flush=True)
    fisher_cache_current = f"{PSCRATCH}/fisher_diagonal_calibration_current_state_res{cfg.RES_LOCAL}.npz"
    k_probe_cur, fisher_vals_cur = measure_fisher_diagonal(
        log_likelihood, x_current, cfg.RES_LOCAL, cfg.DX, n_k=3, eps_fd=1e-3,
        cache_path=fisher_cache_current)

    fisher_v1 = onp.load(FISHER_CACHE_V1)
    k_probe_v1 = onp.asarray(fisher_v1["k_probe"])
    fisher_vals_v1 = onp.asarray(fisher_v1["fisher_vals"])

    print("\n--- comparison: Fisher at s_true (reused, v1) vs Fisher at current stalled state ---",
         flush=True)
    print(f"{'k_probe(current)':>18} {'fisher(current state)':>22} {'fisher(s_true, interp)':>24} "
         f"{'ratio':>12}", flush=True)
    for kp, fv in zip(onp.asarray(k_probe_cur), onp.asarray(fisher_vals_cur)):
        # log-log interpolate the v1 s_true-calibrated curve onto this same k, for a fair comparison
        fv_true_interp = onp.exp(onp.interp(onp.log(kp), onp.log(k_probe_v1),
                                            onp.log(onp.clip(fisher_vals_v1, 1e-300, None))))
        ratio = fv / fv_true_interp
        print(f"{kp:18.4f} {fv:22.4e} {fv_true_interp:24.4e} {ratio:12.4e}", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
