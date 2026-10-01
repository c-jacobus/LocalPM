"""Task B, critique item 3: "RES=64 with 4^3 and 8^3 blocks would give three points and a fitted
exponent -- that's the measurement that makes it transferable to 10 Gpc." Round-10's own RES=16
result (tau_int_ratio 0.257 at 4^3 blocks vs 0.248 at 2^3 -- nearly IDENTICAL) is flagged by the
critique as itself the tell that the box was too small for granularity to matter at all: the
(L_T/L_c)^2 mixing-penalty needs real dynamic range between block size and box size to show up.

This script reruns the critique's own fixes (a) init-at-truth and (c) genuine coarse-model arm M
are NOT the point here -- arm M is skipped entirely, per the critique's own framing ("RES=64 with
4^3 and 8^3 blocks... matter less than these three fixes" was about (a)/(b)/(c) at RES=16; THIS
run's whole job is the granularity/exponent measurement, so it isolates arm R (reference) and arm
L at TWO block granularities (n_blocks_per_axis in {4,8}, i.e. L_T/L_c in {4,8}) and fits the
tau_int(k) vs (L_T/L_c) exponent directly from those two points -- predicted exponent is 2.

Cost-scoped, not identical to the RES=16 config: N_LEAP=3 (not 5), N_ITERS_R=300 (not 800),
N_SWEEPS_L=25 for BOTH block configs (not 200) -- the 8^3-block config alone costs ~8x more
per-sweep than 4^3 (512 vs 64 blocks, each block-step costing a FULL-resolution gradient by this
toy harness's own already-documented convention), so equal sweep counts already means very
different wall-clock budgets; a short built-in step-size pilot (10 iters per candidate) replaces
guessing, since the RES=16 tuning does not necessarily transfer to RES=64's different curvature.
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
from sampler_premise_hmc import run_chain_full, run_chain_blocks, make_block_masks

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 64
BOXSIZE = 100.0
N_P = 4
K_F = 2 * onp.pi / BOXSIZE

N_ITERS_R = 300
N_SWEEPS_L = 25
BURN_FRAC = 0.2
N_LEAP = 3
BLOCK_CONFIGS = [4, 8]  # n_blocks_per_axis -- L_T/L_c in {4,8}, the fitted-exponent measurement

L_C_REAL = 500.0
BUFFER_CONFIGS = {"b=150 (current default)": 150.0, "b=50 (+inflow BC, idea #9)": 50.0}


def buffer_overhead_factor(l_c, b):
    return ((l_c + 2 * b) / l_c) ** 3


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
    res = xs.shape[-1]
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_nyq = onp.pi * res / boxsize
    edges = onp.linspace(K_F, k_nyq, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    fxs = onp.fft.rfftn(onp.asarray(xs), axes=(1, 2, 3))
    power_modes = onp.abs(fxs) ** 2
    binned = onp.zeros((xs.shape[0], n_bins))
    for b in range(n_bins):
        m = (kmag >= edges[b]) & (kmag < edges[b + 1])
        if m.sum() > 0:
            binned[:, b] = power_modes[:, m].mean(axis=1)
    return centers, binned


def integrated_autocorr_time(x, c=5.0):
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


def tau_int_post_burnin(xs, burn_frac=BURN_FRAC):
    n0 = int(burn_frac * xs.shape[0])
    kc, pw = kbin_power_trace(xs[n0:])
    tau = [integrated_autocorr_time(pw[:, b]) for b in range(pw.shape[1])]
    return kc, tau, pw


def pilot_step_size(run_fn, x0, key, candidates, target=(0.5, 0.9), n_pilot=10):
    """Quick step-size tuning: run n_pilot iterations at each candidate, pick the one whose
    acceptance rate lands closest to the target band's own midpoint (falls back to the closest
    candidate if none land inside the band)."""
    best = None
    for step in candidates:
        xs, accs, logps = run_fn(key, x0, step_size=step, n_iters_override=n_pilot)
        acc = float(jnp.mean(accs.astype(jnp.float64)))
        print(f"    pilot step={step:.2e} accept={acc:.3f}", flush=True)
        dist = 0.0 if target[0] <= acc <= target[1] else min(abs(acc - target[0]), abs(acc - target[1]))
        if best is None or dist < best[0]:
            best = (dist, step, acc)
    print(f"  pilot chose step={best[1]:.2e} (accept~{best[2]:.3f})", flush=True)
    return best[1]


def run_arm_R(log_post, x0, key, step, n_iters=N_ITERS_R):
    fn = jax.jit(functools.partial(run_chain_full, log_post_fn=log_post, n_leap=N_LEAP,
                                   n_iters=n_iters))
    t0 = time.time()
    xs, accs, logps = fn(key, x0, step_size=step)
    xs.block_until_ready()
    wall = time.time() - t0
    return onp.asarray(xs), float(jnp.mean(accs.astype(jnp.float64))), onp.asarray(logps), wall


def run_arm_L(log_post, x0, key, n_blocks_per_axis, step, n_sweeps=N_SWEEPS_L):
    masks = make_block_masks(RES, n_blocks_per_axis)
    fn = jax.jit(functools.partial(run_chain_blocks, log_post_fn=log_post, n_leap=N_LEAP,
                                   n_sweeps=n_sweeps, masks=masks))
    t0 = time.time()
    xs, accrates, logps = fn(key, x0, step_size=step)
    xs.block_until_ready()
    wall = time.time() - t0
    cost_per_sweep = wall / n_sweeps
    return onp.asarray(xs), float(jnp.mean(accrates)), onp.asarray(logps), wall, cost_per_sweep


def main():
    t_start = time.time()
    print(f"=== Task B, RES=64 granularity/exponent measurement (critique item 3) ===", flush=True)
    print(f"RES={RES} BOXSIZE={BOXSIZE} N_P={N_P} N_LEAP={N_LEAP} "
         f"N_ITERS_R={N_ITERS_R} N_SWEEPS_L={N_SWEEPS_L} blocks={BLOCK_CONFIGS}", flush=True)
    log_post, delta_true, data, noise_std, key = build_problem(noise_frac=0.3)
    x0 = delta_true
    print(f"noise_std={noise_std:.4e}  log_post(x0=true)={float(log_post(x0)):.1f}", flush=True)

    results = {}

    print("\n--- Arm R pilot (step-size tuning) ---", flush=True)
    keyR = jax.random.fold_in(key, 1)

    def _r_probe(key, x0, step_size, n_iters_override):
        xs, accs, logps = run_chain_full(key, x0, log_post, step_size, N_LEAP, n_iters_override)
        return xs, accs, logps

    step_R = pilot_step_size(_r_probe, x0, keyR, [3.0e-5, 1.0e-4, 3.0e-4, 1.0e-3])

    print("\n--- Arm R: full-field HMC (init at truth) ---", flush=True)
    xsR, accR, logpsR, wallR = run_arm_R(log_post, x0, keyR, step_R)
    print(f"accept_rate={accR:.3f} wall={wallR:.1f}s "
         f"logp[0,burn,-1]=({logpsR[0]:.1f},{logpsR[int(BURN_FRAC * N_ITERS_R)]:.1f},"
         f"{logpsR[-1]:.1f})", flush=True)
    cost_per_iter_R = wallR / N_ITERS_R
    kc, tauR, powR = tau_int_post_burnin(xsR)
    print(f"tau_int(k) per bin (post-burnin): {tauR}", flush=True)
    results["R"] = {"accept": accR, "wall": wallR, "cost_per_iter": cost_per_iter_R,
                   "tau_int": tauR, "k_centers": kc.tolist(), "step": step_R,
                   "logp_final": float(logpsR[-1])}

    # Reuse arm R's own tuned step size for arm L: HMC step size is governed by the target's
    # local curvature in the subspace actually being updated, which a spatial mask does not
    # change much -- a per-block-config pilot at n_blocks_per_axis=8 (512 blocks/sweep) would cost
    # as much as the real measurement itself, so this is a deliberate simplification, not an
    # oversight. Flagged via the real run's own accept rate below if it turns out badly calibrated.
    step_L = step_R
    print(f"\n(reusing arm R's step={step_L:.2e} for all arm L configs -- see script docstring)",
         flush=True)

    tau_by_nblocks = {}
    for n_blocks_per_axis in BLOCK_CONFIGS:
        label = f"L_{n_blocks_per_axis}"
        keyL = jax.random.fold_in(key, 10 + n_blocks_per_axis)
        print(f"\n--- Arm L: block HMC, {n_blocks_per_axis}^3 blocks (init at truth) ---",
             flush=True)
        xsL, accL, logpsL, wallL, cost_sweep_L = run_arm_L(log_post, x0, keyL, n_blocks_per_axis,
                                                           step_L)
        print(f"accept_rate={accL:.3f} wall={wallL:.1f}s logp[0,-1]=({logpsL[0]:.1f},"
             f"{logpsL[-1]:.1f})", flush=True)
        kc, tauL, powL = tau_int_post_burnin(xsL)
        print(f"tau_int(k) per bin (post-burnin): {tauL}", flush=True)
        results[label] = {"accept": accL, "wall": wallL, "cost_per_iter": cost_sweep_L,
                         "tau_int": tauL, "k_centers": kc.tolist(), "step": step_L,
                         "n_blocks_per_axis": n_blocks_per_axis,
                         "logp_final": float(logpsL[-1])}
        tau_by_nblocks[n_blocks_per_axis] = tauL

    print("\n--- Fitted (L_T/L_c) exponent for tau_int_ratio (predicted: 2) ---", flush=True)
    import statistics as st
    tauR_avg = st.mean(tauR)
    n_lo, n_hi = BLOCK_CONFIGS
    ratio_lo = st.mean(tau_by_nblocks[n_lo]) / tauR_avg
    ratio_hi = st.mean(tau_by_nblocks[n_hi]) / tauR_avg
    exponent = (onp.log(ratio_hi) - onp.log(ratio_lo)) / (onp.log(n_hi) - onp.log(n_lo))
    print(f"tau_int_ratio(L_T/L_c={n_lo})={ratio_lo:.4f}", flush=True)
    print(f"tau_int_ratio(L_T/L_c={n_hi})={ratio_hi:.4f}", flush=True)
    print(f"fitted exponent = {exponent:.3f} (predicted 2.0)", flush=True)
    results["fitted_exponent"] = {"n_lo": n_lo, "n_hi": n_hi, "ratio_lo": ratio_lo,
                                  "ratio_hi": ratio_hi, "exponent": float(exponent)}

    print("\n--- Architectural cost/eff-sample at the fitted (not flat-RES=16) tau ratio ---",
         flush=True)
    for label, ratio in [(f"L_{n_lo}", ratio_lo), (f"L_{n_hi}", ratio_hi)]:
        print(f"{label}: measured tau_int_ratio(vs R)={ratio:.3f}", flush=True)
        for blabel, b in BUFFER_CONFIGS.items():
            factor = buffer_overhead_factor(L_C_REAL, b)
            arch_ratio = factor * ratio
            print(f"    at {blabel}: {factor:.2f}x (buffer) x {ratio:.3f}x (tau) = "
                 f"{arch_ratio:.3f}x vs full-field HMC", flush=True)

    results["config"] = {"RES": RES, "BOXSIZE": BOXSIZE, "N_P": N_P, "N_LEAP": N_LEAP,
                        "noise_std": noise_std, "N_ITERS_R": N_ITERS_R,
                        "N_SWEEPS_L": N_SWEEPS_L, "BURN_FRAC": BURN_FRAC,
                        "BLOCK_CONFIGS": BLOCK_CONFIGS, "L_C_REAL": L_C_REAL,
                        "BUFFER_CONFIGS": BUFFER_CONFIGS}

    outpath = RESULTS_DIR / "sampler_premise_results_v3_res64.json"
    with open(outpath, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time() - t_start:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
