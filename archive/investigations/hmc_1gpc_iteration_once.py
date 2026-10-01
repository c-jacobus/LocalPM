"""Runs exactly ONE HMC (mass-matrix-preconditioned leapfrog) iteration in its own fresh process,
then exits -- the robust fix for a residual, slow GPU-memory leak observed in production (see
ATLAS_WIENER_WARMSTART.md sec 9.5): the `functools.lru_cache` fix on `kernelsplit.
refit_composite_ratio` cut the leak rate dramatically (from failing by call ~4 to surviving ~26+
calls across the pilot search + 1 main-chain iteration), but a full 300-iteration chain needs
~1500+ such calls, well past where even the reduced leak rate would eventually exhaust 40GB.
Rather than keep chasing the exact residual source, this gives EVERY iteration a clean process --
guaranteed correct regardless of the leak's exact mechanism, at the cost of one process-startup
tax (~10-20s: JAX import + cache-hit ghost-kernel/observation/Fisher loads) per iteration on top
of the ~200-300s/iteration compute this resolution needs -- a modest, acceptable overhead.

Reads `x` (whitened chain state) from `X_IN` (.npz), runs one `mass_leapfrog_step`, computes the
r(k=0.5)/real-space-core diagnostics, optionally saves a movie frame, writes `x`/`accept`/`logp`/
`r05`/`r_ic` to `X_OUT` (.npz). All env-var driven so the orchestrating driver
(`hmc_1gpc_wf_warmstart.py`) never needs to touch the GPU itself.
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


def k_index_nearest(k_centers, k_target):
    return int(onp.argmin(onp.abs(onp.asarray(k_centers) - k_target)))


def main():
    t0 = time.time()
    m = cfg.build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
    delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]

    obs_cache_path = Path("/pscratch/sd/c/cjacobus/hyppm_runs") / f"observation_cache_res{cfg.RES_LOCAL}.npz"
    obs = onp.load(obs_cache_path)
    delta_final_obs = jnp.asarray(obs["delta_final_obs"])
    noise_std = float(obs["noise_std"])

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)

    def log_likelihood(s):
        delta_bare = s_to_delta(s)
        gp, gm = bare_delta_to_gp_gm(delta_bare)
        delta_final = forward(gp, gm)
        resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
        return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2

    def log_post(s):
        return log_prior_whitened(s) + log_likelihood(s)

    fisher_cache = Path("/pscratch/sd/c/cjacobus/hyppm_runs") / \
        f"fisher_diagonal_calibration_1gpc_res{cfg.RES_LOCAL}.npz"
    s_true = jnp.asarray(obs["s_true"])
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
        fig.suptitle(f"1 Gpc/h chunk, WF warm start, seed={SEED}  it={ITER_IDX}  "
                    f"logp={float(logp):.3e}  accept_rate={ACCEPT_RATE_RUNNING:.2f}  "
                    f"step={STEP_SIZE:.2e}  r(k=0.5)={r05:.4f}  "
                    f"t={WALL_S_SO_FAR/60:.1f}min", fontsize=9)
        fig.tight_layout()
        fig.savefig(FRAME_PATH, dpi=100)
        plt.close(fig)

    onp.savez(X_OUT, x=onp.asarray(x_new), accept=bool(acc), logp=float(logp), r05=r05, r_ic=r_ic)
    print(f"[hmc_1gpc_iteration_once] iter={ITER_IDX} accept={bool(acc)} logp={float(logp):.6e} "
         f"r05={r05:.4f} r_ic={r_ic:.4f} ({time.time()-t0:.1f}s)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
