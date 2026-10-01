"""Fresh-process Fisher-diagonal calibration against the noisy-data i.i.d. likelihood -- split out
from hmc_1gpc_noisy_data_gate.py because that script's own forward-only gate check (plain numpy,
no grad graph) left enough GPU memory pressure that the SUBSEQUENT jax.grad-based Fisher call
OOM'd in the same process (RESOURCE_EXHAUSTED, 7.55GiB). Matches this project's own established
fix for exactly this failure mode (ATLAS_WIENER_WARMSTART.md sec 9.5): give the grad-heavy stage
a clean process rather than chasing gc.collect() placements. Loads everything from disk -- no
need to redo the noise injection or the gate check, both already cached.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

import abacus_1gpc_config as cfg
from whitened_fourier_coords import build_whitening
from hyppm.inference.fisher_mass_matrix_lib import measure_fisher_diagonal, build_mass_hat

OBS_PATH = "/pscratch/sd/c/cjacobus/hyppm_runs/observation_cache_res348.npz"
NOISY_OBS_PATH = "/pscratch/sd/c/cjacobus/hyppm_runs/observation_cache_noisy_res348.npz"


def main():
    m = cfg.build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
    core_mask_3d = onp.asarray(m["core_mask_3d"])

    obs = onp.load(OBS_PATH)
    noisy = onp.load(NOISY_OBS_PATH)
    noise_std = float(noisy["noise_std"])
    delta_final_obs_noisy_j = jnp.asarray(noisy["delta_final_obs_noisy"])
    core_mask_j = jnp.asarray(core_mask_3d)

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    s_true = jnp.asarray(obs["s_true"])

    def log_likelihood_noisy(s):
        delta_bare = s_to_delta(s)
        gp, gm = bare_delta_to_gp_gm(delta_bare)
        delta_final = forward(gp, gm)
        resid = jnp.where(core_mask_j, delta_final - delta_final_obs_noisy_j, 0.0)
        return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2

    print("--- Fisher-diagonal mass matrix against the noisy-data i.i.d. likelihood ---",
         flush=True)
    fisher_cache = ("/pscratch/sd/c/cjacobus/hyppm_runs/"
                    f"fisher_diagonal_calibration_noisy_spotcheck_res{cfg.RES_LOCAL}.npz")
    k_probe, fisher_vals = measure_fisher_diagonal(log_likelihood_noisy, s_true, cfg.RES_LOCAL,
                                                   cfg.DX, n_k=2, eps_fd=1e-3,
                                                   cache_path=fisher_cache)
    mass_hat = build_mass_hat(k_probe, fisher_vals, cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    print(f"k_probe={onp.asarray(k_probe)}", flush=True)
    print(f"fisher_vals={onp.asarray(fisher_vals)}", flush=True)
    print(f"mass_hat: min={float(jnp.min(mass_hat)):.4f} max={float(jnp.max(mass_hat)):.4f}",
         flush=True)
    onp.savez("/pscratch/sd/c/cjacobus/hyppm_runs/mass_hat_noisy_res348.npz",
             mass_hat=onp.asarray(mass_hat), k_probe=onp.asarray(k_probe),
             fisher_vals=onp.asarray(fisher_vals))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
