"""Builds and caches the k-weighted-likelihood calibration data (r_raw(k), q(k)=1-r^2, the
analytic mass_hat, and inv_var_err) -- see k_weighted_likelihood.py's own module docstring for the
full derivation. Pure CPU/cheap-GPU computation from ALREADY-CACHED fields (delta_final_obs,
delta_ini_true_bare) -- no new BullFrog dynamics needed, since r_raw is measured directly between
two fields already on disk from the first WF-warmstart run.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import abacus_1gpc_config as cfg
from hyppm.inference.sampler_premise_posterior import build_p_target_grid
from hyppm import forcesplit
from hyppm.diagnostics import cross_correlation_coefficient
from k_weighted_likelihood import build_q_grid_from_r, build_mass_hat_from_q, \
    build_inv_var_err_from_q

CALIB_PATH = cfg.CACHE_DIR.parent / f"k_weighted_calibration_res{cfg.RES_LOCAL}.npz"


def main():
    m = cfg.build_forward_model()
    delta_ini_true_bare, cosmo = m["delta_ini_true_bare"], m["cosmo"]

    obs_cache_path = cfg.CACHE_DIR.parent / f"observation_cache_res{cfg.RES_LOCAL}.npz"
    obs = onp.load(obs_cache_path)
    delta_final_obs = onp.asarray(obs["delta_final_obs"])
    noise_std = float(obs["noise_std"])

    print("--- measuring r_raw(k) = corr(d, delta_ini_true_bare), full field, no WF ---",
         flush=True)
    k_raw, r_raw, nm_raw = cross_correlation_coefficient(
        delta_final_obs, onp.asarray(delta_ini_true_bare), cfg.BOXSIZE_LOCAL, n_bins=30)
    for i in range(len(k_raw)):
        if nm_raw[i] > 0:
            print(f"  k={k_raw[i]:.4f}  r_raw={r_raw[i]:.4f}  n_modes={int(nm_raw[i])}",
                 flush=True)

    S_grid, _ = build_p_target_grid(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    S_grid_np = onp.asarray(jnp.where(jnp.isfinite(S_grid), S_grid, 0.0))
    D_end = float(forcesplit.growth_D(cosmo, cfg.A_END_CHAIN))

    print("\n--- building q(k)=1-r_raw(k)^2, mass_hat=1/q, inv_var_err ---", flush=True)
    q_grid = build_q_grid_from_r(k_raw, r_raw, nm_raw, cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    mass_hat = build_mass_hat_from_q(q_grid)
    inv_var_err = build_inv_var_err_from_q(q_grid, S_grid_np, D_end, cfg.RES_LOCAL,
                                           cfg.BOXSIZE_LOCAL)
    print(f"mass_hat: min={float(jnp.min(mass_hat)):.4f} max={float(jnp.max(mass_hat)):.4f} "
         f"(at k->0 and k->k_Nyq respectively, roughly)", flush=True)
    print(f"inv_var_err: min={float(jnp.min(inv_var_err)):.4e} "
         f"max={float(jnp.max(inv_var_err)):.4e}", flush=True)

    onp.savez(CALIB_PATH, k_raw=k_raw, r_raw=r_raw, n_modes_raw=nm_raw,
             q_grid=onp.asarray(q_grid), mass_hat=onp.asarray(mass_hat),
             inv_var_err=onp.asarray(inv_var_err), D_end=D_end, noise_std=noise_std)
    print(f"\nsaved -> {CALIB_PATH}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
