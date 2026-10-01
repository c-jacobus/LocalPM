"""Task B rerun, round-10 critique's three fixes (in the critique's own stated priority order):

(a) Initialize every chain at the KNOWN TRUE ICs, discard a short burn-in, measure tau_int in the
    (approximately) stationary regime -- the original run's own internal inconsistency (arm R
    travelled furthest toward the true log_post yet reported the LARGEST tau_int) is exactly the
    signature of measuring a drifting, non-stationary chain: tau_int on a trending series measures
    the trend, not genuine autocorrelation, so the fastest-moving chain looks "worst."

(b) Report cost/effective-sample under the ANALYTIC architectural cost model
    `((L_c+2b)/L_c)^3` (box-size-independent -- the buffer-overhead factor) at this project's own
    established `(L_c,b)` conventions, ALONGSIDE the measured (as-implemented) number -- this
    project's actual per-chunk architecture, not my own RES=16 toy grid's specific block geometry,
    is what the real deployment's cost depends on.

(c) Arm M's coarse step now uses a genuinely cheap COARSE-RESOLUTION forward model
    (`sampler_premise_posterior.make_coarse_surrogate_log_posterior`) via delayed-acceptance HMC
    (`sampler_premise_hmc.surrogate_leapfrog_step`) instead of a Fourier projector wrapped around
    the full-cost gradient -- the actual fix for round 9's null result, where M's own coarse step
    secretly cost as much as a full-field step.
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
from hyppm.inference.sampler_premise_posterior import make_log_posterior, make_coarse_surrogate_log_posterior
from sampler_premise_hmc import (run_chain_full, run_chain_blocks, run_chain_multigrid_v2,
                                 make_block_masks, make_fourier_lowpass_projector)

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 16
RES_COARSE = 8
BOXSIZE = 100.0
N_P = 4
K_F = 2 * onp.pi / BOXSIZE

N_ITERS_R = 800
N_SWEEPS_L = 200
N_SWEEPS_M = 200
BURN_FRAC = 0.2  # short burn-in, since chains start AT truth (not at zero) -- (a)
STEP_R = 1.0e-4
STEP_L = 1.2e-4
STEP_M_COARSE = 5.0e-5  # tuned directly (1e-3: 0% accept: 1e-5: 100% accept -- too conservative;
                        # 5e-5: 4/5 accept in a quick trial), not reused blindly from arm M v1
STEP_M_FINE = 1.2e-4
N_LEAP = 5

# (b) this project's own established per-chunk core/buffer convention (twenty-fifth session /
# CLAUDE.md), NOT this toy experiment's own RES=16 block geometry -- the architectural cost model
# is a property of the REAL deployment's own (L_c, b), independent of what was easiest to run here.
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
    cost_per_sweep = wall / N_SWEEPS_L
    return onp.asarray(xs), float(jnp.mean(accrates)), onp.asarray(logps), wall, cost_per_sweep


def run_arm_M_v2(log_post_full, delta_true, data, noise_std, x0, key):
    k_split = 2.5 * K_F
    proj_c, proj_f = make_fourier_lowpass_projector(RES, BOXSIZE, k_split)
    fine_masks = make_block_masks(RES, 4)
    log_post_coarse_surrogate = make_coarse_surrogate_log_posterior(
        RES, RES_COARSE, BOXSIZE, N_P, data, noise_std, proj_c)

    fn = jax.jit(functools.partial(
        run_chain_multigrid_v2, log_post_full_fn=log_post_full,
        log_post_coarse_surrogate_fn=log_post_coarse_surrogate, proj_coarse=proj_c,
        proj_fine=proj_f, n_leap_coarse=N_LEAP, n_leap_fine=N_LEAP, n_sweeps=N_SWEEPS_M,
        fine_masks=fine_masks))
    t0 = time.time()
    xs, acc_c, acc_f, logps = fn(key, x0, step_size_coarse=STEP_M_COARSE,
                                 step_size_fine=STEP_M_FINE)
    xs.block_until_ready()
    wall = time.time() - t0
    return onp.asarray(xs), float(jnp.mean(acc_c)), float(jnp.mean(acc_f)), onp.asarray(logps), wall


def main():
    t_start = time.time()
    print(f"=== Task B rerun (v2), RES={RES}, BOXSIZE={BOXSIZE}, N_P={N_P} ===", flush=True)
    log_post, delta_true, data, noise_std, key = build_problem(noise_frac=0.3)
    x0 = delta_true  # (a) init at truth, not zero
    print(f"noise_std={noise_std:.4e}  log_post(x0=true)={float(log_post(x0)):.1f}", flush=True)

    results = {}

    print("\n--- Arm R: full-field HMC (init at truth) ---", flush=True)
    keyR = jax.random.fold_in(key, 1)
    xsR, accR, logpsR, wallR = run_arm_R(log_post, x0, keyR)
    print(f"accept_rate={accR:.3f} wall={wallR:.1f}s "
         f"logp[0,burn,-1]=({logpsR[0]:.1f},{logpsR[int(BURN_FRAC * N_ITERS_R)]:.1f},"
         f"{logpsR[-1]:.1f})", flush=True)
    cost_per_iter_R = wallR / N_ITERS_R
    kc, tauR, powR = tau_int_post_burnin(xsR)
    print(f"tau_int(k) per bin (post-burnin): {tauR}", flush=True)
    results["R"] = {"accept": accR, "wall": wallR, "cost_per_iter": cost_per_iter_R,
                   "tau_int": tauR, "k_centers": kc.tolist(),
                   "cost_per_eff_sample_measured": [t * cost_per_iter_R for t in tauR],
                   "logp_final": float(logpsR[-1])}

    print("\n--- Arm L: block HMC, 4^3 blocks (init at truth) ---", flush=True)
    keyL4 = jax.random.fold_in(key, 2)
    xsL4, accL4, logpsL4, wallL4, cost_sweep_L4 = run_arm_L(log_post, x0, keyL4, 4)
    print(f"accept_rate={accL4:.3f} wall={wallL4:.1f}s logp[0,-1]=({logpsL4[0]:.1f},"
         f"{logpsL4[-1]:.1f})", flush=True)
    kc, tauL4, powL4 = tau_int_post_burnin(xsL4)
    print(f"tau_int(k) per bin (post-burnin): {tauL4}", flush=True)
    results["L_4"] = {"accept": accL4, "wall": wallL4, "cost_per_iter": cost_sweep_L4,
                      "tau_int": tauL4, "k_centers": kc.tolist(),
                      "cost_per_eff_sample_measured": [t * cost_sweep_L4 for t in tauL4],
                      "logp_final": float(logpsL4[-1])}

    print("\n--- Arm L: block HMC, 2^3 blocks (scaling check, init at truth) ---", flush=True)
    keyL2 = jax.random.fold_in(key, 3)
    xsL2, accL2, logpsL2, wallL2, cost_sweep_L2 = run_arm_L(log_post, x0, keyL2, 2)
    print(f"accept_rate={accL2:.3f} wall={wallL2:.1f}s logp[0,-1]=({logpsL2[0]:.1f},"
         f"{logpsL2[-1]:.1f})", flush=True)
    kc, tauL2, powL2 = tau_int_post_burnin(xsL2)
    print(f"tau_int(k) per bin (post-burnin): {tauL2}", flush=True)
    results["L_2"] = {"accept": accL2, "wall": wallL2, "cost_per_iter": cost_sweep_L2,
                      "tau_int": tauL2, "k_centers": kc.tolist(),
                      "cost_per_eff_sample_measured": [t * cost_sweep_L2 for t in tauL2],
                      "logp_final": float(logpsL2[-1])}

    print("\n--- Arm M v2: multigrid MC, GENUINE coarse forward model (delayed acceptance) ---",
         flush=True)
    keyM = jax.random.fold_in(key, 4)
    xsM, accMc, accMf, logpsM, wallM = run_arm_M_v2(log_post, delta_true, data, noise_std, x0, keyM)
    print(f"accept_coarse={accMc:.3f} accept_fine={accMf:.3f} wall={wallM:.1f}s "
         f"logp[0,-1]=({logpsM[0]:.1f},{logpsM[-1]:.1f})", flush=True)
    cost_sweep_M = wallM / N_SWEEPS_M
    kc, tauM, powM = tau_int_post_burnin(xsM)
    print(f"tau_int(k) per bin (post-burnin): {tauM}", flush=True)
    results["M"] = {"accept_coarse": accMc, "accept_fine": accMf, "wall": wallM,
                    "cost_per_iter": cost_sweep_M, "tau_int": tauM, "k_centers": kc.tolist(),
                    "cost_per_eff_sample_measured": [t * cost_sweep_M for t in tauM],
                    "logp_final": float(logpsM[-1])}

    # (b) architectural cost model -- analytic, using THIS PROJECT's own (L_c, b), not this toy
    # experiment's own RES=16 block geometry.
    print("\n--- (b) Architectural cost/eff-sample, analytic buffer-overhead model ---", flush=True)
    import statistics as st
    tauR_avg = st.mean(tauR)
    for name, arm_tau in [("L_4", tauL4), ("L_2", tauL2), ("M", tauM)]:
        tau_ratio = st.mean(arm_tau) / tauR_avg
        print(f"{name}: measured tau_int_ratio(vs R)={tau_ratio:.3f}", flush=True)
        for label, b in BUFFER_CONFIGS.items():
            factor = buffer_overhead_factor(L_C_REAL, b)
            arch_ratio = factor * tau_ratio
            print(f"    architectural cost/eff-sample ratio at {label}: "
                 f"{factor:.2f}x (buffer overhead) x {tau_ratio:.3f}x (tau ratio) = "
                 f"{arch_ratio:.3f}x vs full-field HMC", flush=True)
        results[name]["tau_ratio_vs_R"] = tau_ratio

    # posterior agreement (short burn-in now, chains started at truth)
    def post_mean_power(xs, burn_frac=BURN_FRAC):
        kc, pw = kbin_power_trace(xs)
        n0 = int(burn_frac * pw.shape[0])
        return kc, pw[n0:].mean(axis=0)

    kc, meanR = post_mean_power(xsR)
    _, meanL4 = post_mean_power(xsL4)
    _, meanL2 = post_mean_power(xsL2)
    _, meanM = post_mean_power(xsM)
    print("\n--- Posterior agreement (mean per-bin power, short burn-in, init at truth) ---",
         flush=True)
    print("k_centers:", kc.tolist())
    print("R :", meanR.tolist())
    print("L4:", meanL4.tolist())
    print("L2:", meanL2.tolist())
    print("M :", meanM.tolist())
    results["posterior_agreement"] = {"k_centers": kc.tolist(), "R": meanR.tolist(),
                                      "L_4": meanL4.tolist(), "L_2": meanL2.tolist(),
                                      "M": meanM.tolist()}

    results["config"] = {"RES": RES, "RES_COARSE": RES_COARSE, "BOXSIZE": BOXSIZE, "N_P": N_P,
                        "noise_std": noise_std, "N_ITERS_R": N_ITERS_R, "N_SWEEPS_L": N_SWEEPS_L,
                        "N_SWEEPS_M": N_SWEEPS_M, "BURN_FRAC": BURN_FRAC, "L_C_REAL": L_C_REAL,
                        "BUFFER_CONFIGS": BUFFER_CONFIGS}

    outpath = RESULTS_DIR / "sampler_premise_results_v2.json"
    with open(outpath, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time() - t_start:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
