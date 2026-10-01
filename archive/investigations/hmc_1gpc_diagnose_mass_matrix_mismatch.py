"""Direct check of a domain-expert hypothesis: the v3 chain's step-size collapse (~50x, 2.43e-2 ->
~5e-4) is the reused (v1-cached, calibrated-at-s_true) mass matrix being wrong for the region the
chain is ACTUALLY exploring, not just ordinary HMC roughness. Two arguments given: (1) Fisher
measured at s_true reflects that point's own local curvature, but the chain has moved ~40% of the
way to s_true in log-posterior terms -- the local Jacobian of a highly nonlinear forward model can
differ substantially along that path; (2) the resid_new=resid_old-noise argument only shows the
GAUSS-NEWTON term is noise-independent AT A GIVEN s -- it says nothing about whether s_true's own
Jacobian matches the Jacobian at whichever s the chain is stalled at.

Check (their "discriminator 1"): take ONE gradient of log_post at the chain's own current
(snapshotted, not live) state, band it by k the same way mass_hat is binned, and compare. If
mass_hat(k) is largest exactly where the ACTUAL local gradient/score is small (or vice versa), the
preconditioner is mismatched at the region that matters NOW, not just at s_true.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import abacus_1gpc_config as cfg
from whitened_fourier_coords import build_whitening
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat
from discodj.core.grids import get_fourier_grid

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

    def log_post(s):
        return log_prior_whitened(s) + log_likelihood(s)

    x_in = onp.load(SNAPSHOT)
    x = jnp.asarray(x_in["x"])

    print("--- computing ONE gradient of log_post at the chain's own current (stalled) state ---",
         flush=True)
    logp_val, grad_val = jax.value_and_grad(log_post)(x)
    print(f"log_post(current state) = {float(logp_val):.6e}", flush=True)
    grad_np = onp.asarray(grad_val)
    print(f"|grad| stats: mean={onp.mean(onp.abs(grad_np)):.4e} "
         f"max={onp.max(onp.abs(grad_np)):.4e} std={onp.std(grad_np):.4e}", flush=True)

    grad_hat = onp.fft.rfftn(grad_np)
    grad_power = onp.abs(grad_hat) ** 2

    fisher = onp.load(FISHER_CACHE_V1)
    mass_hat = onp.asarray(build_mass_hat(fisher["k_probe"], fisher["fisher_vals"], cfg.RES_LOCAL,
                                         cfg.BOXSIZE_LOCAL))

    k_vecs = get_fourier_grid((cfg.RES_LOCAL,) * 3, boxsize=cfg.BOXSIZE_LOCAL, sparse_k_vecs=True,
                             full=False, relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))

    print("\n--- banded comparison: local |grad(log_post)|^2 (this state) vs mass_hat(k) "
         "(reused, calibrated at s_true) ---", flush=True)
    k_edges = onp.array([0.0, 0.01, 0.02, 0.04, 0.08, 0.15, 0.25, 0.4, 0.6, 0.9, 2.0])
    print(f"{'k_lo':>7} {'k_hi':>7} {'n_modes':>9} {'mean|grad|^2':>14} {'mean(mass_hat)':>16} "
         f"{'grad^2/mass_hat':>16}", flush=True)
    for i in range(len(k_edges) - 1):
        lo, hi = k_edges[i], k_edges[i + 1]
        mask = (kmag >= lo) & (kmag < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        gpow = float(grad_power[mask].mean())
        mh = float(mass_hat[mask].mean())
        print(f"{lo:7.3f} {hi:7.3f} {n:9d} {gpow:14.4e} {mh:16.4e} {gpow/mh:16.4e}", flush=True)

    print("\n--- probe-point comparison (exact k_probe values mass_hat was calibrated at) ---",
         flush=True)
    for kp, fv in zip(onp.asarray(fisher["k_probe"]), onp.asarray(fisher["fisher_vals"])):
        near = onp.abs(kmag - kp) < 0.15 * kp
        if near.sum() == 0:
            continue
        gpow = float(grad_power[near].mean())
        print(f"k_probe={kp:.4f}  fisher_vals(s_true)={fv:.4e}  "
             f"mean|grad|^2(current state)={gpow:.4e}  ratio={gpow/fv:.4e}", flush=True)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
