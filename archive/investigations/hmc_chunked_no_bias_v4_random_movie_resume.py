"""Resume a `hmc_chunked_no_bias_v4_random_movie.py` chain from its own `chain_checkpoint.npz`
after it got stuck (7 consecutive rejections at the same state under `HMC_STEP_INIT`'s own
pilot-found step -- a locally stiffer point than the cold start itself needed, seed-dependent:
the OTHER seed's chain never hit this at the identical step size/mass matrix). Continues frame
numbering from where the original run left off, with a caller-supplied (smaller, already-vetted)
step size and NO pilot search (the point of resuming is to skip re-deriving what already failed).
"""
import os
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hmc_chunked_no_bias import build_forward_model, RES_LOCAL, RES_CORE, BUF_CELLS, DX, N_P, \
    A_INI, A_END_CHAIN, N_LEAP
from whitened_fourier_coords import build_whitening
from hyppm.diagnostics import cross_correlation_coefficient
from hyppm.inference.fisher_mass_matrix_lib import measure_fisher_diagonal, build_mass_hat, make_mass_ops, \
    make_mass_leapfrog_step

SEED = int(os.environ.get("HMC_SEED", "7"))
STEP_SIZE = float(os.environ.get("HMC_RESUME_STEP", "6.1752e-3"))
MAX_WALL_HOURS = float(os.environ.get("HMC_MAX_WALL_HOURS", "3.0"))
MAX_ITERS = int(os.environ.get("HMC_MAX_ITERS", "200"))
CACHE_DIR = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/hmc_chunked_no_bias_v4_random_movie_seed{SEED}")
FRAMES_DIR = CACHE_DIR / "frames"
ckpt = onp.load(CACHE_DIR / "chain_checkpoint.npz")
IT_START = int(ckpt["it"])
print(f"resuming seed={SEED} from checkpoint it={IT_START}, new step_size={STEP_SIZE:.4e} "
     f"(was stuck 7/7 rejections at the pilot-found step)", flush=True)

t_start = time.time()
m = build_forward_model()
forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]

gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)
delta_final_obs = forward(gp_true, gm_true)
delta_final_obs.block_until_ready()
noise_std = float(0.05 * jnp.std(delta_final_obs[core_mask_3d]))

boxsize_local = RES_LOCAL * DX
s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, boxsize_local)


def log_likelihood(s):
    delta_bare = s_to_delta(s)
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
    return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2


def log_post(s):
    return log_prior_whitened(s) + log_likelihood(s)


fisher_cache = CACHE_DIR.parent / "fisher_diagonal_calibration.npz"
s_true = delta_to_s(delta_ini_true_bare)
k_probe, fisher_vals = measure_fisher_diagonal(log_likelihood, s_true, RES_LOCAL, DX, n_k=10,
                                               eps_fd=1e-3, cache_path=fisher_cache)
mass_hat = build_mass_hat(k_probe, fisher_vals, RES_LOCAL, boxsize_local)
draw_momentum, kinetic_energy, velocity = make_mass_ops(mass_hat, RES_LOCAL)
mass_leapfrog_step = make_mass_leapfrog_step(draw_momentum, kinetic_energy, velocity)

lo, hi = BUF_CELLS, BUF_CELLS + RES_CORE
z_mid = BUF_CELLS + RES_CORE // 2
true_slice = onp.asarray(delta_final_obs[lo:hi, lo:hi, z_mid])
vmin, vmax = onp.percentile(true_slice, [1, 99])


def save_frame(it, x, logp, r_lo, r_mid, r_hi, accept_rate_running, wall_s):
    delta_bare = s_to_delta(x)
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    rec_slice = onp.asarray(delta_final[lo:hi, lo:hi, z_mid])
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    axes[0].imshow(true_slice, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0].set_title("truth (forward(true IC))")
    axes[0].set_xticks([]); axes[0].set_yticks([])
    axes[1].imshow(rec_slice, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    axes[1].set_title(f"chain iter {it}")
    axes[1].set_xticks([]); axes[1].set_yticks([])
    fig.suptitle(f"seed={SEED}  it={it}  logp={logp:.3e}  accept_rate={accept_rate_running:.2f}  "
                f"r(k_lo)={r_lo:.3f} r(k_mid)={r_mid:.3f} r(k_hi)={r_hi:.3f}  t={wall_s/60:.1f}min",
                fontsize=9)
    fig.tight_layout()
    fig.savefig(FRAMES_DIR / f"frame_{it:04d}.png", dpi=100)
    plt.close(fig)
    return float(onp.corrcoef(rec_slice.ravel(), true_slice.ravel())[0, 1])


x = jnp.asarray(ckpt["s"])
logps = list(ckpt["logps"])
accs_all = list(ckpt["accs"])
r_ic_all = list(ckpt["r_ic_all"])
it = IT_START
key = jax.random.PRNGKey(SEED * 1000 + 1)  # fresh stream, distinct from the original run's own

print(f"\n--- resumed main chain, up to {MAX_ITERS} iterations or {MAX_WALL_HOURS}h wall time, "
     f"step_size={STEP_SIZE:.4e} ---", flush=True)
while it < MAX_ITERS and (time.time() - t_start) / 3600.0 < MAX_WALL_HOURS:
    key, k_i = jax.random.split(key)
    t0 = time.time()
    x, acc, logp = mass_leapfrog_step(k_i, x, log_post, STEP_SIZE, N_LEAP)
    dt = time.time() - t0
    logps.append(float(logp)); accs_all.append(bool(acc))
    accept_running = float(onp.mean(accs_all))
    delta_x = s_to_delta(x)
    k_bins, r_k, _n_modes = cross_correlation_coefficient(
        onp.asarray(delta_x), onp.asarray(delta_ini_true_bare), boxsize_local, n_bins=12)
    r_lo, r_mid, r_hi = float(r_k[0]), float(r_k[len(r_k) // 2]), float(r_k[-1])
    r_ic_all.append([r_lo, r_mid, r_hi])
    slice_corr = save_frame(it, x, float(logp), r_lo, r_mid, r_hi, accept_running,
                            time.time() - t_start)
    print(f"  [{it+1}/{MAX_ITERS}] logp={float(logp):.6e} accept={bool(acc)} "
         f"accept_rate={accept_running:.3f}  r(k_lo,mid,hi)=({r_lo:.4f},{r_mid:.4f},{r_hi:.4f})  "
         f"slice_corr={slice_corr:.4f}  wall={dt:.1f}s", flush=True)
    it += 1
    if it % 5 == 0:
        onp.savez(CACHE_DIR / "chain_checkpoint.npz", s=onp.asarray(x), it=it,
                 logps=onp.asarray(logps), accs=onp.asarray(accs_all),
                 r_ic_all=onp.asarray(r_ic_all), step_size=STEP_SIZE)

accept_rate = float(onp.mean(accs_all)) if accs_all else 0.0
total_wall = time.time() - t_start
print(f"\naccept_rate={accept_rate:.3f}  n_iters={it}  total wall={total_wall:.1f}s "
     f"({total_wall/3600:.2f}h)", flush=True)

onp.savez(CACHE_DIR / "chain_final.npz",
         s_final=onp.asarray(x), s_true=onp.asarray(s_true), s0=ckpt["s"],
         delta_ini_true_bare=onp.asarray(delta_ini_true_bare),
         delta_final_obs=onp.asarray(delta_final_obs), core_mask_3d=onp.asarray(core_mask_3d),
         logps=onp.asarray(logps), accs=onp.asarray(accs_all), r_ic_all=onp.asarray(r_ic_all),
         step_size=STEP_SIZE, noise_std=noise_std, D_i=m["D_i"],
         RES_LOCAL=RES_LOCAL, RES_CORE=RES_CORE, BUF_CELLS=BUF_CELLS, DX=DX, N_P=N_P,
         A_INI=A_INI, A_END_CHAIN=A_END_CHAIN, mass_hat=onp.asarray(mass_hat).astype(onp.float32))
with open(CACHE_DIR / "chain_meta.json", "w") as f:
    json.dump({"accept_rate": accept_rate, "step_size": STEP_SIZE, "noise_std": noise_std,
              "n_iters": it, "n_leap": N_LEAP, "n_p": N_P, "wall_s": total_wall,
              "cold_start": True, "seed": SEED, "mass_matrix": True, "resumed_from_it": IT_START},
             f, indent=2)
print("DONE", flush=True)
