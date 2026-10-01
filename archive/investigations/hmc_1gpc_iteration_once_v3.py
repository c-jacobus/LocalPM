"""v3 of the per-iteration subprocess: the corrected (real-noise, i.i.d.) likelihood +
v1's reused Fisher mass matrix -- see hmc_1gpc_wf_warmstart_v3.py's own docstring for the full
derivation. Same fresh-process-per-iteration design as v1/v2 (still needed regardless of
likelihood -- the underlying GPU-memory-accumulation risk is in `run_chunk` itself).
"""
import os
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import abacus_1gpc_config as cfg
from whitened_fourier_coords import build_whitening
from hyppm.diagnostics import cross_correlation_coefficient
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat, make_mass_ops, make_mass_leapfrog_step

SEED = int(os.environ["HMC_SEED"])
ITER_IDX = int(os.environ["ITER_IDX"])
STEP_SIZE = float(os.environ["STEP_SIZE"])
X_IN = Path(os.environ["X_IN"])
X_OUT = Path(os.environ["X_OUT"])
SAVE_FRAME = os.environ.get("SAVE_FRAME", "0") == "1"
FRAME_PATH = os.environ.get("FRAME_PATH", "")
ACCEPT_RATE_RUNNING = float(os.environ.get("ACCEPT_RATE_RUNNING", "0.0"))
WALL_S_SO_FAR = float(os.environ.get("WALL_S_SO_FAR", "0.0"))
K_TRACK_PRIMARY = 0.1
K_TRACK_LEGACY = 0.5

PSCRATCH = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
OBS_PATH = PSCRATCH / "observation_cache_res348.npz"
NOISY_OBS_PATH = PSCRATCH / "observation_cache_noisy_res348.npz"
# Recalibrated at the chain's own stalled state (iter=35), not s_true -- see
# hmc_1gpc_wf_warmstart_v3.py's own docstring/comments for why the v1 (s_true) calibration was
# found insufficient (~69x too soft at k=0.9048).
FISHER_CACHE_V1 = PSCRATCH / f"fisher_diagonal_calibration_current_state_full_res{348}.npz"


def k_index_nearest(k_centers, k_target):
    return int(onp.argmin(onp.abs(onp.asarray(k_centers) - k_target)))


def main():
    t0 = time.time()
    m = cfg.build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
    delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]

    obs = onp.load(OBS_PATH)
    noisy = onp.load(NOISY_OBS_PATH)
    noise_std = float(noisy["noise_std"])
    delta_final_obs_noisy = jnp.asarray(noisy["delta_final_obs_noisy"])
    core_mask_j = jnp.asarray(core_mask_3d)

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)

    def log_likelihood(s):
        delta_bare = s_to_delta(s)
        gp, gm = bare_delta_to_gp_gm(delta_bare)
        delta_final = forward(gp, gm)
        resid = jnp.where(core_mask_j, delta_final - delta_final_obs_noisy, 0.0)
        return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2

    def log_post(s):
        return log_prior_whitened(s) + log_likelihood(s)

    fisher = onp.load(FISHER_CACHE_V1)
    mass_hat = build_mass_hat(fisher["k_probe"], fisher["fisher_vals"], cfg.RES_LOCAL,
                              cfg.BOXSIZE_LOCAL)
    draw_momentum, kinetic_energy, velocity = make_mass_ops(mass_hat, cfg.RES_LOCAL)
    mass_leapfrog_step = make_mass_leapfrog_step(draw_momentum, kinetic_energy, velocity)

    x_in = onp.load(X_IN)
    x = jnp.asarray(x_in["x"])
    key = jax.random.fold_in(jax.random.PRNGKey(SEED), 1000 + ITER_IDX)

    x_new, acc, logp = mass_leapfrog_step(key, x, log_post, STEP_SIZE, cfg.N_LEAP)

    delta_x = s_to_delta(x_new)
    k_bins, r_k, _n_modes = cross_correlation_coefficient(
        onp.asarray(delta_x), onp.asarray(delta_ini_true_bare), cfg.BOXSIZE_LOCAL, n_bins=20)
    i05 = k_index_nearest(k_bins, K_TRACK_LEGACY)
    i01 = k_index_nearest(k_bins, K_TRACK_PRIMARY)
    r05 = float(r_k[i05])
    r01 = float(r_k[i01])
    r_ic = float(onp.corrcoef(onp.asarray(delta_x)[onp.asarray(core_mask_3d)].ravel(),
                              onp.asarray(delta_ini_true_bare)[onp.asarray(core_mask_3d)]
                              .ravel())[0, 1])

    if SAVE_FRAME:
        lo, hi = cfg.BUF_CELLS, cfg.BUF_CELLS + cfg.RES_CORE
        z_mid = cfg.BUF_CELLS + cfg.RES_CORE // 2
        true_slice = onp.asarray(delta_final_obs_noisy[lo:hi, lo:hi, z_mid])
        vmin, vmax = onp.percentile(true_slice, [1, 99])
        gp, gm = bare_delta_to_gp_gm(delta_x)
        delta_final = forward(gp, gm)
        rec_slice = onp.asarray(delta_final[lo:hi, lo:hi, z_mid])
        fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
        axes[0].imshow(true_slice, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
        axes[0].set_title("truth (forward(true IC) + noise)")
        axes[0].set_xticks([]); axes[0].set_yticks([])
        axes[1].imshow(rec_slice, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
        axes[1].set_title(f"chain iter {ITER_IDX}")
        axes[1].set_xticks([]); axes[1].set_yticks([])
        fig.suptitle(f"1 Gpc/h chunk, WF warm start, CORRECTED likelihood, seed={SEED}  "
                    f"it={ITER_IDX}  logp={float(logp):.3e}  accept_rate={ACCEPT_RATE_RUNNING:.2f}  "
                    f"step={STEP_SIZE:.2e}  r(k=0.1)={r01:.4f}  t={WALL_S_SO_FAR/60:.1f}min",
                    fontsize=9)
        fig.tight_layout()
        fig.savefig(FRAME_PATH, dpi=100)
        plt.close(fig)

    onp.savez(X_OUT, x=onp.asarray(x_new), accept=bool(acc), logp=float(logp), r05=r05, r01=r01,
             r_ic=r_ic)
    print(f"[hmc_1gpc_iteration_once_v3] iter={ITER_IDX} accept={bool(acc)} logp={float(logp):.6e} "
         f"r01={r01:.4f} r05={r05:.4f} r_ic={r_ic:.4f} ({time.time()-t0:.1f}s)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
