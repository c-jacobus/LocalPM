"""v2: the k-weighted, information-consistent-likelihood successor to `hmc_1gpc_wf_warmstart.py`.

Per a direct, quantitative domain-expert critique of the v1 chain (ATLAS_WIENER_WARMSTART.md sec
12): the v1 i.i.d.-per-voxel real-space Gaussian likelihood (`noise_std`=5% of the field RMS,
UNIFORM across all of k) was demanding 5% precision on a prediction that was, even at the
Wiener-filter starting point, off by ~130% of the field's own RMS -- an over-informative
likelihood, not evidence of an irreducible forward-model floor (verified directly:
`sigma_model = RMS(forward(delta_true) - d) ~ 1e-13`, i.e. exactly zero, since `d` was built as
EXACTLY `forward(delta_true)` with no injected noise -- the model CAN match `d` exactly, at
delta_ini=delta_true; the v1 chain's own flat-logp plateau after iteration ~8 reflects that it
had not found delta_true, not that it structurally could not). This uniform over-precision is
exactly what forced the v1 chain's step size to collapse (2.43e-2 -> 8.39e-4, 29x) and froze
exploration in the poorly-constrained high-k directions along with the well-constrained low-k
ones.

Fix: `k_weighted_likelihood.py`'s Fourier-diagonal likelihood + analytic mass matrix, both derived
directly from r_raw(k) = corr(d, delta_true) (the raw, unfiltered propagator -- also used to
confirm the WF itself has no bug: r_wf(k) == r_raw(k) EXACTLY at every k, as it mathematically
must for a purely linear, phase-preserving per-k-mode filter). See that module's own docstring
for the full derivation (`P_err(k) = gain^2*S(k)*(1-r^2)/r^2`, `mass_hat(k) = 1/(1-r(k)^2)`), and
`hmc_1gpc_verify_analytic_mass.py` for the finite-difference spot-check that validated it before
this script trusted it.

Same per-iteration fresh-process design as v1 for the main chain loop (`hmc_1gpc_iteration_once_
v2.py`) -- the underlying GPU-memory-accumulation risk lives in `run_chunk` itself, independent
of which likelihood wraps it.
"""
import os
import time
import json
import subprocess
import sys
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

SEED = int(os.environ.get("HMC_SEED", "1"))
STEP_INIT = float(os.environ.get("HMC_STEP_INIT", "3.0e-2"))
STEP_FLOOR = float(os.environ.get("HMC_STEP_FLOOR", "1.0e-6"))
STEP_CEILING = float(os.environ.get("HMC_STEP_CEILING", "3.0e-1"))
MAX_ITERS = int(os.environ.get("HMC_MAX_ITERS", "300"))
MAX_WALL_HOURS = float(os.environ.get("HMC_MAX_WALL_HOURS", "10.0"))
K_TRACK = 0.5
CACHE_DIR = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/hmc_1gpc_wf_warmstart_v2_seed{SEED}")
FRAMES_DIR = CACHE_DIR / "frames"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)
PSCRATCH = Path("/pscratch/sd/c/cjacobus/hyppm_runs")


def k_index_nearest(k_centers, k_target):
    return int(onp.argmin(onp.abs(onp.asarray(k_centers) - k_target)))


def main():
    t_start = time.time()
    print(f"=== HMC on 1 Gpc/h Abacus chunk, k-weighted likelihood, seed={SEED} ===", flush=True)
    m = cfg.build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
    delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]
    print(f"setup done, {time.time()-t_start:.1f}s", flush=True)

    obs = onp.load(PSCRATCH / f"observation_cache_res{cfg.RES_LOCAL}.npz")
    delta_final_obs = jnp.asarray(obs["delta_final_obs"])
    delta_wf = obs["delta_wf"]
    r_ic0_real = float(obs["r_ic0_wf"])

    calib = onp.load(PSCRATCH / f"k_weighted_calibration_res{cfg.RES_LOCAL}.npz")
    inv_var_err = jnp.asarray(calib["inv_var_err"])
    print("k-weighted likelihood loaded (P_err(k)/inv_var_err from r_raw(k))", flush=True)

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    s_true = jnp.asarray(obs["s_true"])
    s0 = jnp.asarray(obs["s0"])

    log_likelihood = make_log_likelihood_k_weighted(inv_var_err, cfg.RES_LOCAL, forward,
                                                    bare_delta_to_gp_gm, s_to_delta,
                                                    delta_final_obs)

    def log_post(s):
        return log_prior_whitened(s) + log_likelihood(s)

    print("\n--- sanity: new log_post at s_true / s0(WF) ---", flush=True)
    lp_true = float(log_post(s_true))
    lp0 = float(log_post(s0))
    print(f"log_post(s_true)={lp_true:.6e}  log_post(s0_wf)={lp0:.6e}  "
         f"(v1, old likelihood, had log_post(s0)=-7.99e9 -- expect a MUCH smaller gap now)",
         flush=True)

    print("\n--- Fisher-diagonal mass matrix (empirical finite-difference, AGAINST THE NEW "
         "k-weighted likelihood) ---", flush=True)
    # NOTE: the analytic mass_hat=1/(1-r_raw(k)^2) shortcut (k_weighted_likelihood.py's own
    # derivation) was spot-checked first (hmc_1gpc_verify_analytic_mass.py) and found to be
    # unreliable specifically at the box fundamental (23x low: empirical Fisher=714 vs analytic
    # ~31, since r_raw(k) was never measured that low and the flat log-log extrapolation badly
    # underestimates how much stiffer the single lowest mode really is) -- real, ~60% even within
    # the measured range (k=0.069: empirical 17.9 vs analytic ~11.1). This project's own
    # established, validated empirical approach (measure_fisher_diagonal, unchanged from v1) is
    # used instead -- more expensive (~18min for 10 probes) but not vulnerable to this
    # extrapolation failure mode.
    fisher_cache = CACHE_DIR.parent / f"fisher_diagonal_calibration_kweighted_res{cfg.RES_LOCAL}.npz"
    k_probe, fisher_vals = measure_fisher_diagonal(log_likelihood, s_true, cfg.RES_LOCAL, cfg.DX,
                                                   n_k=10, eps_fd=1e-3, cache_path=fisher_cache)
    mass_hat = build_mass_hat(k_probe, fisher_vals, cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    draw_momentum, kinetic_energy, velocity = make_mass_ops(mass_hat, cfg.RES_LOCAL)
    mass_leapfrog_step = make_mass_leapfrog_step(draw_momentum, kinetic_energy, velocity)

    pilot_cache_path = CACHE_DIR / f"pilot_step_size_seed{SEED}.json"
    if pilot_cache_path.exists():
        with open(pilot_cache_path) as f:
            step_size = json.load(f)["step_size"]
        print(f"\n[pilot search cache hit] step_size={step_size:.3e}", flush=True)
    else:
        print("\n--- pilot step-size search from s0 (bidirectional) ---", flush=True)
        n_pilot, max_trials, factor = 3, 10, 3.0
        key = jax.random.PRNGKey(SEED)
        key, subkey = jax.random.split(key)
        accs = []
        x = s0
        for i in range(n_pilot):
            subkey, k_i = jax.random.split(subkey)
            x, acc, _ = mass_leapfrog_step(k_i, x, log_post, STEP_INIT, cfg.N_LEAP)
            accs.append(bool(acc))
        acc0 = float(onp.mean(accs))
        print(f"  pilot step={STEP_INIT:.3e} accept={acc0:.3f} (n={n_pilot})", flush=True)
        history = [(STEP_INIT, acc0)]
        direction = factor if acc0 >= 0.5 else (1.0 / factor)
        step = STEP_INIT * direction
        for _ in range(max_trials - 1):
            key, subkey = jax.random.split(key)
            accs = []
            x = s0
            for i in range(n_pilot):
                subkey, k_i = jax.random.split(subkey)
                x, acc, _ = mass_leapfrog_step(k_i, x, log_post, step, cfg.N_LEAP)
                accs.append(bool(acc))
            acc_rate = float(onp.mean(accs))
            history.append((step, acc_rate))
            print(f"  pilot step={step:.3e} accept={acc_rate:.3f} (n={n_pilot})", flush=True)
            if direction > 1.0 and acc_rate < 0.5:
                break
            if direction < 1.0 and acc_rate >= 0.5:
                break
            step *= direction
        good = [s_ for s_, a in history if a >= 0.5]
        step_size = max(good) if good else min(h[0] for h in history)
        print(f"chosen initial step_size = {step_size:.3e}", flush=True)
        with open(pilot_cache_path, "w") as f:
            json.dump({"step_size": step_size, "history": history}, f, indent=2)

    print(f"\n--- adaptive-step main chain (k-weighted likelihood), up to {MAX_ITERS} iterations "
         f"or {MAX_WALL_HOURS}h wall time ---", flush=True)
    x_state_path = CACHE_DIR / "x_state.npz"
    onp.savez(x_state_path, x=onp.asarray(s0))
    x = s0
    logps, accs_all, r05_trace, r_ic_trace = [], [], [], []
    GROW, SHRINK = 1.02, 0.85
    for it in range(MAX_ITERS):
        if (time.time() - t_start) / 3600.0 >= MAX_WALL_HOURS:
            print(f"[stop] wall-time budget ({MAX_WALL_HOURS}h) reached at iter {it}", flush=True)
            break
        t0 = time.time()
        accept_running_so_far = float(onp.mean(accs_all[-20:])) if accs_all else 0.0
        x_out_path = CACHE_DIR / "x_state_next.npz"
        frame_path = FRAMES_DIR / f"frame_{it:04d}.png"
        env = dict(os.environ, HMC_SEED=str(SEED), ITER_IDX=str(it), STEP_SIZE=f"{step_size!r}",
                  X_IN=str(x_state_path), X_OUT=str(x_out_path), SAVE_FRAME="1",
                  FRAME_PATH=str(frame_path), ACCEPT_RATE_RUNNING=f"{accept_running_so_far!r}",
                  WALL_S_SO_FAR=f"{time.time()-t_start!r}")
        result = subprocess.run(
            [sys.executable, str(Path(__file__).parent / "hmc_1gpc_iteration_once_v2.py")],
            env=env, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[iteration {it} FAILED, returncode={result.returncode}]", flush=True)
            print(result.stdout[-3000:], flush=True)
            print(result.stderr[-3000:], flush=True)
            break
        for line in result.stdout.splitlines():
            if line.startswith("[hmc_1gpc_iteration_once_v2]"):
                print(f"  {line}", flush=True)
        out = onp.load(x_out_path)
        x = jnp.asarray(out["x"])
        acc = bool(out["accept"]); logp = float(out["logp"])
        r05 = float(out["r05"]); r_ic = float(out["r_ic"])
        dt = time.time() - t0
        logps.append(logp); accs_all.append(acc)
        step_size = float(onp.clip(step_size * (GROW if acc else SHRINK), STEP_FLOOR, STEP_CEILING))
        accept_running = float(onp.mean(accs_all[-20:]))
        r05_trace.append(r05); r_ic_trace.append(r_ic)
        onp.savez(x_state_path, x=onp.asarray(x))
        print(f"  [{it+1}/{MAX_ITERS}] logp={logp:.6e} accept={acc} "
             f"accept_rate_last20={accept_running:.3f}  next_step={step_size:.3e}  "
             f"r(k=0.5)={r05:.4f}  r(real-space,core)={r_ic:.4f}  wall={dt:.1f}s", flush=True)

        if (it + 1) % 5 == 0:
            onp.savez(CACHE_DIR / "chain_checkpoint.npz", s=onp.asarray(x), it=it + 1,
                     logps=onp.asarray(logps), accs=onp.asarray(accs_all),
                     r05_trace=onp.asarray(r05_trace), r_ic_trace=onp.asarray(r_ic_trace),
                     step_size=step_size)

    accept_rate = float(onp.mean(accs_all)) if accs_all else 0.0
    total_wall = time.time() - t_start
    print(f"\naccept_rate={accept_rate:.3f}  n_iters={len(accs_all)}  final_step={step_size:.3e}  "
         f"total wall={total_wall:.1f}s ({total_wall/3600:.2f}h)", flush=True)

    onp.savez(CACHE_DIR / "chain_final.npz",
             s_final=onp.asarray(x), s_true=onp.asarray(s_true), s0=onp.asarray(s0),
             delta_wf=onp.asarray(delta_wf), delta_ini_true_bare=onp.asarray(delta_ini_true_bare),
             delta_final_obs=onp.asarray(delta_final_obs), core_mask_3d=onp.asarray(core_mask_3d),
             logps=onp.asarray(logps), accs=onp.asarray(accs_all),
             r05_trace=onp.asarray(r05_trace), r_ic_trace=onp.asarray(r_ic_trace),
             step_size=step_size, RES_LOCAL=cfg.RES_LOCAL, RES_CORE=cfg.RES_CORE,
             BUF_CELLS=cfg.BUF_CELLS, DX=cfg.DX, N_P=cfg.N_P, A_INI=cfg.A_INI,
             A_END_CHAIN=cfg.A_END_CHAIN, mass_hat=onp.asarray(mass_hat).astype(onp.float32),
             r_ic0_wf=r_ic0_real)
    with open(CACHE_DIR / "chain_meta.json", "w") as f:
        json.dump({"accept_rate": accept_rate, "final_step_size": step_size,
                  "n_iters": len(accs_all), "n_leap": cfg.N_LEAP, "n_p": cfg.N_P,
                  "wall_s": total_wall, "seed": SEED, "warm_start": "wiener_filter",
                  "likelihood": "k_weighted", "r_ic0_wf": r_ic0_real}, f, indent=2)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, len(r05_trace) + 1), r05_trace, "-o", ms=3, color="#2a6f97")
    ax.axhline(1.0, color="black", lw=0.8, ls=":")
    ax.axhline(r_ic0_real, color="gray", lw=0.8, ls="--",
              label=f"WF start, real-space r={r_ic0_real:.3f}")
    ax.set_xlabel("HMC iteration"); ax.set_ylabel(f"r(k={K_TRACK})")
    ax.set_title(f"1 Gpc/h chunk, k-weighted likelihood, WF warm start (seed={SEED})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(CACHE_DIR / "r_k05_vs_iteration.png", dpi=140)
    print(f"saved {CACHE_DIR / 'r_k05_vs_iteration.png'}", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
