"""v2 of `hmc_1gpc_iteration_once.py`: uses the k-weighted, information-consistent likelihood +
analytic mass matrix (`k_weighted_likelihood.py`) instead of the i.i.d.-per-voxel real-space
Gaussian + expensive finite-difference Fisher calibration. See ATLAS_WIENER_WARMSTART.md sec 12
for the full derivation and the direct-measurement evidence (sigma_model~1e-13, i.e. genuinely
zero; r_wf==r_raw(k) exactly at every k, confirming the WF has no bug but is mathematically
capped at the raw-propagator ceiling; the old i.i.d. likelihood was demanding 5% precision on a
prediction that was, at the WF start, off by ~130% of the field's own RMS -- a genuine
over-informative-likelihood pathology, not irreducible model error, since d=forward(delta_true)
exactly).

Same per-iteration fresh-process design as v1 (still needed regardless of likelihood -- the
underlying GPU-memory-accumulation risk is in `run_chunk` itself, unrelated to which likelihood
wraps it).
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
from k_weighted_likelihood import make_log_likelihood_k_weighted
from hyppm.inference.fisher_mass_matrix_lib import measure_fisher_diagonal, build_mass_hat, make_mass_ops, \
    make_mass_leapfrog_step

SEED = int(os.environ["HMC_SEED"])
ITER_IDX = int(os.environ["ITER_IDX"])
STEP_SIZE = float(os.environ["STEP_SIZE"])
X_IN = Path(os.environ["X_IN"])
X_OUT = Path(os.environ["X_OUT"])
SAVE_FRAME = os.environ.get("SAVE_FRAME", "0") == "1"
FRAME_PATH = os.environ.get("FRAME_PATH", "")
ACCEPT_RATE_RUNNING = float(os.environ.get("ACCEPT_RATE_RUNNING", "0.0"))
WALL_S_SO_FAR = float(os.environ.get("WALL_S_SO_FAR", "0.0"))
K_TRACK = 0.5

PSCRATCH = Path("/pscratch/sd/c/cjacobus/hyppm_runs")


def k_index_nearest(k_centers, k_target):
    return int(onp.argmin(onp.abs(onp.asarray(k_centers) - k_target)))


def main():
    t0 = time.time()
    m = cfg.build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
    delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]

    obs = onp.load(PSCRATCH / f"observation_cache_res{cfg.RES_LOCAL}.npz")
    delta_final_obs = jnp.asarray(obs["delta_final_obs"])

    calib = onp.load(PSCRATCH / f"k_weighted_calibration_res{cfg.RES_LOCAL}.npz")
    inv_var_err = jnp.asarray(calib["inv_var_err"])

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    log_likelihood = make_log_likelihood_k_weighted(inv_var_err, cfg.RES_LOCAL, forward,
                                                    bare_delta_to_gp_gm, s_to_delta,
                                                    delta_final_obs)

    def log_post(s):
        return log_prior_whitened(s) + log_likelihood(s)

    # empirical Fisher-diagonal mass matrix (NOT the analytic 1/(1-r_raw^2) shortcut -- spot-
    # checked and found unreliable, esp. at the box fundamental; see hmc_1gpc_wf_warmstart_v2.py's
    # own comment for the numbers). Cache hit expected (built once by that driver before the main
    # chain loop starts).
    s_true = jnp.asarray(obs["s_true"])
    fisher_cache = PSCRATCH / f"fisher_diagonal_calibration_kweighted_res{cfg.RES_LOCAL}.npz"
    k_probe, fisher_vals = measure_fisher_diagonal(log_likelihood, s_true, cfg.RES_LOCAL, cfg.DX,
                                                   n_k=10, eps_fd=1e-3, cache_path=fisher_cache)
    mass_hat = build_mass_hat(k_probe, fisher_vals, cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    draw_momentum, kinetic_energy, velocity = make_mass_ops(mass_hat, cfg.RES_LOCAL)
    mass_leapfrog_step = make_mass_leapfrog_step(draw_momentum, kinetic_energy, velocity)

    x_in = onp.load(X_IN)
    x = jnp.asarray(x_in["x"])
    key = jax.random.fold_in(jax.random.PRNGKey(SEED), 1000 + ITER_IDX)

    x_new, acc, logp = mass_leapfrog_step(key, x, log_post, STEP_SIZE, cfg.N_LEAP)

    delta_x = s_to_delta(x_new)
    k_bins, r_k, _n_modes = cross_correlation_coefficient(
        onp.asarray(delta_x), onp.asarray(delta_ini_true_bare), cfg.BOXSIZE_LOCAL, n_bins=20)
    i05 = k_index_nearest(k_bins, K_TRACK)
    r05 = float(r_k[i05])
    r_ic = float(onp.corrcoef(onp.asarray(delta_x)[onp.asarray(core_mask_3d)].ravel(),
                              onp.asarray(delta_ini_true_bare)[onp.asarray(core_mask_3d)]
                              .ravel())[0, 1])

    if SAVE_FRAME:
        lo, hi = cfg.BUF_CELLS, cfg.BUF_CELLS + cfg.RES_CORE
        z_mid = cfg.BUF_CELLS + cfg.RES_CORE // 2
        true_slice = onp.asarray(delta_final_obs[lo:hi, lo:hi, z_mid])
        vmin, vmax = onp.percentile(true_slice, [1, 99])
        gp, gm = bare_delta_to_gp_gm(delta_x)
        delta_final = forward(gp, gm)
        rec_slice = onp.asarray(delta_final[lo:hi, lo:hi, z_mid])
        fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
        axes[0].imshow(true_slice, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
        axes[0].set_title("truth (forward(true IC))")
        axes[0].set_xticks([]); axes[0].set_yticks([])
        axes[1].imshow(rec_slice, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
        axes[1].set_title(f"chain iter {ITER_IDX}")
        axes[1].set_xticks([]); axes[1].set_yticks([])
        fig.suptitle(f"1 Gpc/h chunk, WF warm start, k-weighted, seed={SEED}  it={ITER_IDX}  "
                    f"logp={float(logp):.3e}  accept_rate={ACCEPT_RATE_RUNNING:.2f}  "
                    f"step={STEP_SIZE:.2e}  r(k=0.5)={r05:.4f}  "
                    f"t={WALL_S_SO_FAR/60:.1f}min", fontsize=9)
        fig.tight_layout()
        fig.savefig(FRAME_PATH, dpi=100)
        plt.close(fig)

    onp.savez(X_OUT, x=onp.asarray(x_new), accept=bool(acc), logp=float(logp), r05=r05, r_ic=r_ic)
    print(f"[hmc_1gpc_iteration_once_v2] iter={ITER_IDX} accept={bool(acc)} logp={float(logp):.6e} "
         f"r05={r05:.4f} r_ic={r_ic:.4f} ({time.time()-t0:.1f}s)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
