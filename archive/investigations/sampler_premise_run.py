"""Task B main experiment driver (NEXT_STEPS_2LPT_AND_SAMPLER.md sec 2). Scoped down from the
doc's own RES=64 spec to RES=16 under this session's severe remaining time budget -- flagged
honestly, not silently: the INFRASTRUCTURE (forward model, log_prior, all 3 samplers) is verified
working up to RES=64 for the forward model alone (`sampler_premise_forward.py`'s own __main__
block), but the FULL sampler suite (all 3 arms, enough iterations for a tau_int estimate) was only
run end-to-end at RES=16 this session. This is a real, scoped partial result, not the target-scale
answer -- rerunning at RES=64 with more wall-clock is the natural next step, using this exact code.

Three arms, same log_posterior throughout (existing FFT-diagonal prior, no local operator):
  R: full-field HMC
  L: block-Gibbs/HMC, 4^3 blocks (primary) and 2^3 blocks (scaling check)
  M: multigrid MC -- global HMC on Fourier low-pass (k<=k_split) + block HMC on the high-pass
     residual (4^3 blocks, restricted to the fine subspace)
"""
import time
import functools
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference.sampler_premise_forward import get_forward, COSMO_KWARGS
from hyppm.inference.sampler_premise_posterior import make_log_posterior
from sampler_premise_hmc import (run_chain_full, run_chain_blocks, run_chain_multigrid,
                                 make_block_masks, make_fourier_lowpass_projector)

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 16
BOXSIZE = 100.0
N_P = 4
K_F = 2 * onp.pi / BOXSIZE

N_ITERS_R = 800
N_SWEEPS_L = 200
N_SWEEPS_M = 200
STEP_R = 1.0e-4
STEP_L = 1.2e-4
STEP_M_COARSE = 3.0e-4
STEP_M_FINE = 1.2e-4
N_LEAP = 5


def build_problem(noise_frac, seed=0):
    key = jax.random.PRNGKey(seed)
    key, k1, k2 = jax.random.split(key, 3)
    forward = get_forward(RES, BOXSIZE, N_P)
    delta_true = jax.random.normal(k1, (RES, RES, RES), dtype=jnp.float64) * 0.05
    data_clean = forward(delta_true)
    noise_std = noise_frac * float(jnp.std(data_clean))
    data = data_clean + noise_std * jax.random.normal(k2, data_clean.shape, dtype=jnp.float64)
    log_post, log_prior, log_lik, _ = make_log_posterior(RES, BOXSIZE, N_P, data, noise_std)
    return log_post, delta_true, data, noise_std, key


def kbin_power_trace(xs, boxsize=BOXSIZE, n_bins=5):
    """xs: (n_iters, res,res,res). Returns (kmag_bin_centers, power[n_iters, n_bins]) -- the
    per-iteration shell-averaged |delta_hat(k)|^2, the sufficient statistic for tau_int(k)."""
    res = xs.shape[-1]
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_nyq = onp.pi * res / boxsize
    edges = onp.linspace(K_F, k_nyq, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    fxs = onp.fft.rfftn(onp.asarray(xs), axes=(1, 2, 3))
    power_modes = onp.abs(fxs) ** 2  # (n_iters, res,res,res//2+1)

    binned = onp.zeros((xs.shape[0], n_bins))
    for b in range(n_bins):
        m = (kmag >= edges[b]) & (kmag < edges[b + 1])
        if m.sum() > 0:
            binned[:, b] = power_modes[:, m].mean(axis=1)
    return centers, binned


def integrated_autocorr_time(x, c=5.0):
    """Sokal's windowed autocorrelation-time estimator on a 1D chain (e.g. one k-bin's own power
    trace). Standard adaptive-window method (emcee-style), implemented directly (no external dep)."""
    x = onp.asarray(x, dtype=onp.float64)
    n = x.size
    x = x - x.mean()
    if onp.allclose(x, 0):
        return 1.0
    f = onp.fft.fft(x, n=2 * n)
    acf = onp.fft.ifft(f * onp.conj(f))[:n].real
    acf /= acf[0]
    taus = 2.0 * onp.cumsum(acf) - 1.0
    window = onp.arange(1, n + 1)
    valid = window < c * taus
    idx = onp.argmax(~valid) if onp.any(~valid) else n - 1
    idx = max(idx, 1)
    return float(max(taus[idx], 0.5))


def run_arm_R(log_post, x0, key):
    fn = jax.jit(functools.partial(run_chain_full, log_post_fn=log_post, n_leap=N_LEAP,
                                   n_iters=N_ITERS_R))
    t0 = time.time()
    xs, accs, logps = fn(key, x0, step_size=STEP_R)
    xs.block_until_ready()
    wall = time.time() - t0
    return onp.asarray(xs), float(jnp.mean(accs.astype(jnp.float64))), onp.asarray(logps), wall


def run_arm_L(log_post, x0, key, n_blocks_per_axis):
    masks = make_block_masks(RES, n_blocks_per_axis)
    fn = jax.jit(functools.partial(run_chain_blocks, log_post_fn=log_post, n_leap=N_LEAP,
                                   n_sweeps=N_SWEEPS_L, masks=masks))
    t0 = time.time()
    xs, accrates, logps = fn(key, x0, step_size=STEP_L)
    xs.block_until_ready()
    wall = time.time() - t0
    n_blocks = n_blocks_per_axis ** 3
    cost_per_sweep = wall / N_SWEEPS_L
    return onp.asarray(xs), float(jnp.mean(accrates)), onp.asarray(logps), wall, cost_per_sweep


def run_arm_M(log_post, x0, key):
    k_split = 2.5 * K_F
    proj_c, proj_f = make_fourier_lowpass_projector(RES, BOXSIZE, k_split)
    fine_masks = make_block_masks(RES, 4)
    fn = jax.jit(functools.partial(run_chain_multigrid, log_post_fn=log_post, n_leap_coarse=N_LEAP,
                                   n_leap_fine=N_LEAP, n_sweeps=N_SWEEPS_M, proj_coarse=proj_c,
                                   proj_fine=proj_f, fine_masks=fine_masks))
    t0 = time.time()
    xs, acc_c, acc_f, logps = fn(key, x0, step_size_coarse=STEP_M_COARSE,
                                 step_size_fine=STEP_M_FINE)
    xs.block_until_ready()
    wall = time.time() - t0
    return onp.asarray(xs), float(jnp.mean(acc_c)), float(jnp.mean(acc_f)), onp.asarray(logps), wall


def main():
    t_start = time.time()
    print(f"=== Task B, RES={RES}, BOXSIZE={BOXSIZE}, N_P={N_P} ===", flush=True)
    log_post, delta_true, data, noise_std, key = build_problem(noise_frac=0.3)
    x0 = jnp.zeros((RES, RES, RES), dtype=jnp.float64)
    print(f"noise_std={noise_std:.4e}  log_post(0)={float(log_post(x0)):.1f}  "
         f"log_post(true)={float(log_post(delta_true)):.1f}", flush=True)

    results = {}

    print("\n--- Arm R: full-field HMC ---", flush=True)
    keyR = jax.random.fold_in(key, 1)
    xsR, accR, logpsR, wallR = run_arm_R(log_post, x0, keyR)
    print(f"accept_rate={accR:.3f} wall={wallR:.1f}s logp[0,-1]=({logpsR[0]:.1f},{logpsR[-1]:.1f})",
         flush=True)
    cost_per_iter_R = wallR / N_ITERS_R
    kc, powR = kbin_power_trace(xsR)
    tauR = [integrated_autocorr_time(powR[:, b]) for b in range(powR.shape[1])]
    print(f"tau_int(k) per bin: {tauR}", flush=True)
    results["R"] = {"accept": accR, "wall": wallR, "cost_per_iter": cost_per_iter_R,
                   "tau_int": tauR, "k_centers": kc.tolist(),
                   "cost_per_eff_sample": [t * cost_per_iter_R for t in tauR],
                   "logp_final": float(logpsR[-1])}

    print("\n--- Arm L: block HMC, 4^3 blocks ---", flush=True)
    keyL4 = jax.random.fold_in(key, 2)
    xsL4, accL4, logpsL4, wallL4, cost_sweep_L4 = run_arm_L(log_post, x0, keyL4, 4)
    print(f"accept_rate={accL4:.3f} wall={wallL4:.1f}s logp[0,-1]=({logpsL4[0]:.1f},{logpsL4[-1]:.1f})",
         flush=True)
    kc, powL4 = kbin_power_trace(xsL4)
    tauL4 = [integrated_autocorr_time(powL4[:, b]) for b in range(powL4.shape[1])]
    print(f"tau_int(k) per bin: {tauL4}", flush=True)
    results["L_4"] = {"accept": accL4, "wall": wallL4, "cost_per_iter": cost_sweep_L4,
                      "tau_int": tauL4, "k_centers": kc.tolist(),
                      "cost_per_eff_sample": [t * cost_sweep_L4 for t in tauL4],
                      "logp_final": float(logpsL4[-1])}

    print("\n--- Arm L: block HMC, 2^3 blocks (scaling check) ---", flush=True)
    keyL2 = jax.random.fold_in(key, 3)
    xsL2, accL2, logpsL2, wallL2, cost_sweep_L2 = run_arm_L(log_post, x0, keyL2, 2)
    print(f"accept_rate={accL2:.3f} wall={wallL2:.1f}s logp[0,-1]=({logpsL2[0]:.1f},{logpsL2[-1]:.1f})",
         flush=True)
    kc, powL2 = kbin_power_trace(xsL2)
    tauL2 = [integrated_autocorr_time(powL2[:, b]) for b in range(powL2.shape[1])]
    print(f"tau_int(k) per bin: {tauL2}", flush=True)
    results["L_2"] = {"accept": accL2, "wall": wallL2, "cost_per_iter": cost_sweep_L2,
                      "tau_int": tauL2, "k_centers": kc.tolist(),
                      "cost_per_eff_sample": [t * cost_sweep_L2 for t in tauL2],
                      "logp_final": float(logpsL2[-1])}

    print("\n--- Arm M: multigrid MC (coarse global + 4^3 fine blocks) ---", flush=True)
    keyM = jax.random.fold_in(key, 4)
    xsM, accMc, accMf, logpsM, wallM = run_arm_M(log_post, x0, keyM)
    print(f"accept_coarse={accMc:.3f} accept_fine={accMf:.3f} wall={wallM:.1f}s "
         f"logp[0,-1]=({logpsM[0]:.1f},{logpsM[-1]:.1f})", flush=True)
    cost_sweep_M = wallM / N_SWEEPS_M
    kc, powM = kbin_power_trace(xsM)
    tauM = [integrated_autocorr_time(powM[:, b]) for b in range(powM.shape[1])]
    print(f"tau_int(k) per bin: {tauM}", flush=True)
    results["M"] = {"accept_coarse": accMc, "accept_fine": accMf, "wall": wallM,
                    "cost_per_iter": cost_sweep_M, "tau_int": tauM, "k_centers": kc.tolist(),
                    "cost_per_eff_sample": [t * cost_sweep_M for t in tauM],
                    "logp_final": float(logpsM[-1])}

    # posterior agreement (discard first half as burn-in, compare mean per-bin power)
    def post_mean_power(xs, burn_frac=0.5):
        kc, pw = kbin_power_trace(xs)
        n0 = int(burn_frac * pw.shape[0])
        return kc, pw[n0:].mean(axis=0)

    kc, meanR = post_mean_power(xsR)
    _, meanL4 = post_mean_power(xsL4)
    _, meanL2 = post_mean_power(xsL2)
    _, meanM = post_mean_power(xsM)
    print("\n--- Posterior agreement (mean per-bin power, burn-in discarded) ---", flush=True)
    print("k_centers:", kc.tolist())
    print("R :", meanR.tolist())
    print("L4:", meanL4.tolist())
    print("L2:", meanL2.tolist())
    print("M :", meanM.tolist())
    results["posterior_agreement"] = {"k_centers": kc.tolist(), "R": meanR.tolist(),
                                      "L_4": meanL4.tolist(), "L_2": meanL2.tolist(),
                                      "M": meanM.tolist()}

    results["config"] = {"RES": RES, "BOXSIZE": BOXSIZE, "N_P": N_P, "noise_std": noise_std,
                        "N_ITERS_R": N_ITERS_R, "N_SWEEPS_L": N_SWEEPS_L, "N_SWEEPS_M": N_SWEEPS_M}

    outpath = RESULTS_DIR / "sampler_premise_results.json"
    with open(outpath, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time() - t_start:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
