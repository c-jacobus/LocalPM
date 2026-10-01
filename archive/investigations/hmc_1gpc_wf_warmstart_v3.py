"""v3: the corrected, well-posed chain, per a domain-expert correction of both v1 and v2
(ATLAS_WIENER_WARMSTART.md sec 13 follow-up). Root finding: `d=forward(delta_true)` was NEVER
given real noise in this whole investigation (v1 or v2) -- `noise_std` was always an ASSUMED
likelihood scale, never actually injected into the data. That makes exact recovery from a
literally noiseless observation a near-degenerate target (log_likelihood(s)<=0=log_likelihood(
s_true) for ANY nonnegative per-mode weighting -- s_true is the unique global max of ANY
correctly-built likelihood, by construction, so the ONLY way a smoother point like s0 could beat
it is via prior arbitrage, exactly what v2's r_raw-calibrated k-weighting introduced: modes with
low r_raw(k) got near-zero likelihood weight, letting the WF's smoothness win the posterior while
its own (large) residual there went essentially unpunished -- confirmed quantitatively,
`hmc_1gpc_diagnose_prior_arbitrage.py`: log_prior(s0)-log_prior(s_true)=+1.36e7 vs
log_likelihood(s_true)-log_likelihood(s0)=+1.31e5, a ~100x gap, with >70% of the raw residual
power sitting at k>0.4 where inv_var_err collapses toward 0.

THE FIX: revert to v1's own i.i.d.-per-voxel, core-masked, DECLARED-noise_std likelihood
(`hmc_1gpc_wf_warmstart.py`'s own construction, never itself the problem) but point it at data
that ACTUALLY has real N(0, noise_std^2) noise injected (`hmc_1gpc_noisy_data_gate.py`,
`observation_cache_noisy_res348.npz`) -- the one missing piece. Verified before building this
chain (the decisive gate, per explicit critique instruction): log_post_noisy(s_true) -
log_post_noisy(s0) = +7.97e9 -- PASS, decisively, now correctly dominated by the (correctly-
weighted) likelihood term, not prior arbitrage.

Mass matrix: REUSES v1's own already-cached Fisher-diagonal calibration
(`fisher_diagonal_calibration_1gpc_res348.npz`) rather than re-measuring against the noisy
likelihood -- a deliberate, justified choice, not laziness: since resid_new(s) = resid_old(s) -
noise with `noise` a CONSTANT (not a function of s), the dominant (Gauss-Newton) Fisher term
(d(forward)/ds)^2/noise_std^2 is IDENTICAL between the old and new likelihoods; only a strictly
second-order term (proportional to noise * Hessian(forward)) differs -- exactly the term this
project's own "Fisher(k) at linear order" convention already discounts. A direct re-measurement
was attempted (`hmc_1gpc_noisy_fisher_calib.py`/`_spotcheck.py`) but hit repeated OOM on this
node from REAL, unrelated concurrent GPU load (other users'/sessions' `heft_s6_h5_prep.py`
processes independently occupying 25-31GiB/GPU across all 4 GPUs at the time) -- not a fixable
flag issue, confirmed via `nvidia-smi --query-compute-apps`. Revisit an independent re-measurement
later if a dedicated allocation becomes available; the linear-order argument is the justification
for proceeding without it now, not a claim that reuse is exactly equivalent.

Tracks r(k=0.1) as the PRIMARY diagnostic (per the critique: r_raw crosses zero near k~0.5, so
that mode has no recoverable information and a flat line there is uninformative by construction)
alongside r(k=0.5) for continuity with v1/v2's own plots.
"""
import gc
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

import abacus_1gpc_config as cfg
from whitened_fourier_coords import build_whitening
from hyppm.diagnostics import cross_correlation_coefficient
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat, make_mass_ops, make_mass_leapfrog_step

SEED = int(os.environ.get("HMC_SEED", "1"))
STEP_INIT = float(os.environ.get("HMC_STEP_INIT", "3.0e-4"))
STEP_FLOOR = float(os.environ.get("HMC_STEP_FLOOR", "1.0e-8"))
STEP_CEILING = float(os.environ.get("HMC_STEP_CEILING", "3.0e-1"))
MAX_ITERS = int(os.environ.get("HMC_MAX_ITERS", "300"))
MAX_WALL_HOURS = float(os.environ.get("HMC_MAX_WALL_HOURS", "4.5"))
K_TRACK_PRIMARY = 0.1   # per the critique -- r_raw > 0.7 here, an actually-informative diagnostic
K_TRACK_LEGACY = 0.5    # kept for continuity with v1/v2's own plots (known near-zero ceiling)
CACHE_DIR = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/hmc_1gpc_wf_warmstart_v3_seed{SEED}")
FRAMES_DIR = CACHE_DIR / "frames"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

OBS_PATH = "/pscratch/sd/c/cjacobus/hyppm_runs/observation_cache_res348.npz"
NOISY_OBS_PATH = "/pscratch/sd/c/cjacobus/hyppm_runs/observation_cache_noisy_res348.npz"
FISHER_CACHE_V1 = f"/pscratch/sd/c/cjacobus/hyppm_runs/fisher_diagonal_calibration_1gpc_res{cfg.RES_LOCAL}.npz"
# Recalibrated AT THE CHAIN'S OWN STALLED STATE (iter=35), not s_true -- per direct critique: the
# reused v1 (s_true-calibrated) mass matrix was close (~1.2-1.3x) at low/mid k but off by ~69x at
# k=0.9048, badly underestimating the current state's own local stiffness there. Built by
# `hmc_1gpc_refisher_at_current_state_full.py`; see its own printed comparison table.
FISHER_CACHE_RECALIBRATED = (
    f"/pscratch/sd/c/cjacobus/hyppm_runs/fisher_diagonal_calibration_current_state_full_"
    f"res{cfg.RES_LOCAL}.npz")


def k_index_nearest(k_centers, k_target):
    return int(onp.argmin(onp.abs(onp.asarray(k_centers) - k_target)))


def main():
    t_start = time.time()
    print(f"=== HMC v3 on 1 Gpc/h Abacus chunk: corrected (real-noise, i.i.d.) likelihood, "
         f"WF warm start (seed={SEED}) ===", flush=True)
    m = cfg.build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
    delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]
    print(f"setup done, {time.time()-t_start:.1f}s", flush=True)

    obs = onp.load(OBS_PATH)
    noisy = onp.load(NOISY_OBS_PATH)
    noise_std = float(noisy["noise_std"])
    delta_final_obs_noisy = jnp.asarray(noisy["delta_final_obs_noisy"])
    core_mask_j = jnp.asarray(core_mask_3d)
    print(f"loaded noisy observation (noise_std={noise_std:.4e}, seed={int(noisy['seed'])}) "
         f"-> {NOISY_OBS_PATH}", flush=True)

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    s_true = jnp.asarray(obs["s_true"])
    s0 = jnp.asarray(obs["s0"])
    delta_wf = obs["delta_wf"]
    r_ic0_real = float(obs["r_ic0_wf"])

    def log_likelihood(s):
        delta_bare = s_to_delta(s)
        gp, gm = bare_delta_to_gp_gm(delta_bare)
        delta_final = forward(gp, gm)
        resid = jnp.where(core_mask_j, delta_final - delta_final_obs_noisy, 0.0)
        return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2

    def log_post(s):
        return log_prior_whitened(s) + log_likelihood(s)

    print("\n--- Fisher-diagonal mass matrix: RECALIBRATED at the chain's own current (stalled) "
         "state (iter=35), not s_true -- see this module's own docstring for why the reused v1 "
         "calibration was found insufficient at high k ---", flush=True)
    fisher = onp.load(FISHER_CACHE_RECALIBRATED)
    k_probe, fisher_vals = fisher["k_probe"], fisher["fisher_vals"]
    mass_hat = build_mass_hat(k_probe, fisher_vals, cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    draw_momentum, kinetic_energy, velocity = make_mass_ops(mass_hat, cfg.RES_LOCAL)
    mass_leapfrog_step = make_mass_leapfrog_step(draw_momentum, kinetic_energy, velocity)
    print(f"mass_hat: min={float(jnp.min(mass_hat)):.4f} max={float(jnp.max(mass_hat)):.4f}",
         flush=True)

    print("\n--- sanity: log_post at s_true / s0(WF), under the CORRECTED likelihood ---",
         flush=True)
    lp_true = float(log_post(s_true))
    lp0 = float(log_post(s0))
    print(f"log_post(s_true)={lp_true:.6e}  log_post(s0_wf)={lp0:.6e}  "
         f"gap(s_true - s0)={lp_true - lp0:.6e}  "
         f"{'PASS' if lp_true > lp0 else 'FAIL -- do not proceed'}", flush=True)
    if lp_true <= lp0:
        print("[abort] gate failed -- s0 still scores >= s_true, refusing to launch a chain that "
             "cannot converge to truth no matter how long it runs.", flush=True)
        return

    # Pilot search is tuned at the chain's own CURRENT state when resuming (not always s0) -- per
    # the same critique: local step-size behavior should be measured where the chain actually is,
    # not frozen at the warm-start point once the chain has moved ~40% of the way to s_true.
    chain_checkpoint_path_for_pilot = CACHE_DIR / "chain_checkpoint.npz"
    if chain_checkpoint_path_for_pilot.exists():
        _ckpt_for_pilot = onp.load(chain_checkpoint_path_for_pilot)
        pilot_start_x = jnp.asarray(_ckpt_for_pilot["s"])
        print(f"[pilot start] using chain's own current state (checkpoint iter="
             f"{int(_ckpt_for_pilot['it'])}), not s0 -> {chain_checkpoint_path_for_pilot}",
             flush=True)
    else:
        pilot_start_x = s0

    pilot_cache_path = CACHE_DIR / f"pilot_step_size_seed{SEED}.json"
    pilot_partial_path = CACHE_DIR / f"pilot_step_size_seed{SEED}_partial.json"
    if pilot_cache_path.exists():
        with open(pilot_cache_path) as f:
            step_size = json.load(f)["step_size"]
        print(f"\n[pilot search cache hit] step_size={step_size:.3e} -> {pilot_cache_path}",
             flush=True)
    else:
        print("\n--- small pilot step-size search from s0 (bidirectional) ---", flush=True)
        n_pilot, max_trials, factor = 3, 8, 3.0
        key = jax.random.PRNGKey(SEED)
        key, subkey = jax.random.split(key)
        # Resumable: this search's own trials are each expensive (~10-20+ min at this mass
        # matrix's stiffness) and this shared node has real, unpredictable GPU contention from
        # other concurrent work -- a mid-search OOM used to lose every trial done so far. Now
        # checkpointed to `pilot_partial_path` after EVERY trial, not just at the end.
        if pilot_partial_path.exists():
            with open(pilot_partial_path) as f:
                partial = json.load(f)
            history = [tuple(h) for h in partial["history"]]
            direction = partial["direction"]
            step = partial["next_step"]
            print(f"[partial pilot cache hit] resuming from {len(history)} completed trial(s), "
                 f"next step={step:.3e} -> {pilot_partial_path}", flush=True)
        else:
            accs = []
            x = pilot_start_x
            for i in range(n_pilot):
                subkey, k_i = jax.random.split(subkey)
                x, acc, _ = mass_leapfrog_step(k_i, x, log_post, STEP_INIT, cfg.N_LEAP)
                accs.append(bool(acc))
                gc.collect()
            acc0 = float(onp.mean(accs))
            print(f"  pilot step={STEP_INIT:.3e} accept={acc0:.3f} (n={n_pilot})", flush=True)
            history = [(STEP_INIT, acc0)]
            direction = factor if acc0 >= 0.5 else (1.0 / factor)
            step = STEP_INIT * direction
            with open(pilot_partial_path, "w") as f:
                json.dump({"history": history, "direction": direction, "next_step": step}, f,
                         indent=2)
        for _ in range(max_trials - len(history)):
            key, subkey = jax.random.split(key)
            accs = []
            x = pilot_start_x
            for i in range(n_pilot):
                subkey, k_i = jax.random.split(subkey)
                x, acc, _ = mass_leapfrog_step(k_i, x, log_post, step, cfg.N_LEAP)
                accs.append(bool(acc))
                gc.collect()
            acc_rate = float(onp.mean(accs))
            history.append((step, acc_rate))
            print(f"  pilot step={step:.3e} accept={acc_rate:.3f} (n={n_pilot})", flush=True)
            with open(pilot_partial_path, "w") as f:
                json.dump({"history": history, "direction": direction,
                          "next_step": step * direction}, f, indent=2)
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
        pilot_partial_path.unlink(missing_ok=True)

    print(f"\n--- adaptive-step main chain, up to {MAX_ITERS} iterations or {MAX_WALL_HOURS}h "
         f"wall time ---", flush=True)
    import subprocess
    import sys

    x_state_path = CACHE_DIR / "x_state.npz"
    chain_checkpoint_path = CACHE_DIR / "chain_checkpoint.npz"
    # Resumable, same motivation as the pilot search above: this shared node has real,
    # unpredictable GPU contention (see this module's own docstring) and each main-chain
    # iteration costs real time -- a mid-chain OOM should not throw away every iteration
    # completed so far. chain_checkpoint.npz is already written every 5 iterations (below);
    # only the "always start fresh from s0" bug on THIS end needed fixing.
    if chain_checkpoint_path.exists():
        ckpt = onp.load(chain_checkpoint_path)
        x = jnp.asarray(ckpt["s"])
        start_it = int(ckpt["it"])
        logps = list(onp.asarray(ckpt["logps"]))
        accs_all = list(onp.asarray(ckpt["accs"]))
        r05_trace = list(onp.asarray(ckpt["r05_trace"]))
        r_ic_trace = list(onp.asarray(ckpt["r_ic_trace"]))
        r01_trace = list(onp.asarray(ckpt["r01_trace"])) if "r01_trace" in ckpt else list(r05_trace)
        # NOTE: deliberately does NOT overwrite `step_size` with the checkpoint's own stale value
        # -- that value was tuned (and collapsed to ~3.5e-4) under the OLD, s_true-calibrated mass
        # matrix. The fresh pilot search above (run against the NEW recalibrated mass matrix,
        # starting from THIS state) already set `step_size` correctly; only state/history resume.
        _stale_step_size = float(ckpt["step_size"])
        onp.savez(x_state_path, x=onp.asarray(x))
        print(f"[chain checkpoint hit] resuming from iter {start_it} (old, now-discarded "
             f"step_size={_stale_step_size:.3e}); using freshly-tuned step_size={step_size:.3e} "
             f"instead -> {chain_checkpoint_path}", flush=True)
    else:
        onp.savez(x_state_path, x=onp.asarray(s0))
        x = s0
        start_it = 0
        logps, accs_all, r05_trace, r_ic_trace, r01_trace = [], [], [], [], []
    GROW, SHRINK = 1.02, 0.85
    for it in range(start_it, MAX_ITERS):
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
            [sys.executable, str(Path(__file__).parent / "hmc_1gpc_iteration_once_v3.py")],
            env=env, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[iteration {it} FAILED, returncode={result.returncode}]", flush=True)
            print(result.stdout[-3000:], flush=True)
            print(result.stderr[-3000:], flush=True)
            break
        for line in result.stdout.splitlines():
            if line.startswith("[hmc_1gpc_iteration_once_v3]"):
                print(f"  {line}", flush=True)
        out = onp.load(x_out_path)
        x = jnp.asarray(out["x"])
        acc = bool(out["accept"]); logp = float(out["logp"])
        r05 = float(out["r05"]); r_ic = float(out["r_ic"]); r01 = float(out["r01"])
        dt = time.time() - t0
        logps.append(logp); accs_all.append(acc)
        step_size = float(onp.clip(step_size * (GROW if acc else SHRINK), STEP_FLOOR, STEP_CEILING))
        accept_running = float(onp.mean(accs_all[-20:]))
        r05_trace.append(r05); r_ic_trace.append(r_ic); r01_trace.append(r01)
        onp.savez(x_state_path, x=onp.asarray(x))
        print(f"  [{it+1}/{MAX_ITERS}] logp={logp:.6e} accept={acc} "
             f"accept_rate_last20={accept_running:.3f}  next_step={step_size:.3e}  "
             f"r(k=0.1)={r01:.4f}  r(k=0.5)={r05:.4f}  r(real-space,core)={r_ic:.4f}  "
             f"wall={dt:.1f}s", flush=True)

        if (it + 1) % 5 == 0:
            onp.savez(CACHE_DIR / "chain_checkpoint.npz", s=onp.asarray(x), it=it + 1,
                     logps=onp.asarray(logps), accs=onp.asarray(accs_all),
                     r05_trace=onp.asarray(r05_trace), r_ic_trace=onp.asarray(r_ic_trace),
                     r01_trace=onp.asarray(r01_trace), step_size=step_size)

    accept_rate = float(onp.mean(accs_all)) if accs_all else 0.0
    total_wall = time.time() - t_start
    print(f"\naccept_rate={accept_rate:.3f}  n_iters={len(accs_all)}  final_step={step_size:.3e}  "
         f"total wall={total_wall:.1f}s ({total_wall/3600:.2f}h)", flush=True)

    onp.savez(CACHE_DIR / "chain_final.npz",
             s_final=onp.asarray(x), s_true=onp.asarray(s_true), s0=onp.asarray(s0),
             delta_wf=onp.asarray(delta_wf), delta_ini_true_bare=onp.asarray(delta_ini_true_bare),
             delta_final_obs_noisy=onp.asarray(delta_final_obs_noisy),
             core_mask_3d=onp.asarray(core_mask_3d),
             logps=onp.asarray(logps), accs=onp.asarray(accs_all),
             r05_trace=onp.asarray(r05_trace), r_ic_trace=onp.asarray(r_ic_trace),
             r01_trace=onp.asarray(r01_trace),
             step_size=step_size, noise_std=noise_std,
             RES_LOCAL=cfg.RES_LOCAL, RES_CORE=cfg.RES_CORE, BUF_CELLS=cfg.BUF_CELLS, DX=cfg.DX,
             N_P=cfg.N_P, A_INI=cfg.A_INI, A_END_CHAIN=cfg.A_END_CHAIN,
             mass_hat=onp.asarray(mass_hat).astype(onp.float32),
             r_ic0_wf=r_ic0_real, lp_true_at_start=lp_true, lp0_at_start=lp0)
    with open(CACHE_DIR / "chain_meta.json", "w") as f:
        json.dump({"accept_rate": accept_rate, "final_step_size": step_size,
                  "noise_std": noise_std, "n_iters": len(accs_all), "n_leap": cfg.N_LEAP,
                  "n_p": cfg.N_P, "wall_s": total_wall, "seed": SEED, "warm_start": "wiener_filter",
                  "likelihood": "iid_real_space_noisy_data", "mass_matrix": "reused_v1_cache",
                  "r_ic0_wf": r_ic0_real, "lp_true_at_start": lp_true, "lp0_at_start": lp0}, f,
                 indent=2)

    if r05_trace:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(onp.arange(1, len(r01_trace) + 1), r01_trace, "o-", label="r(k=0.1)")
        ax.plot(onp.arange(1, len(r05_trace) + 1), r05_trace, "s--", label="r(k=0.5)", alpha=0.6)
        ax.axhline(r_ic0_real, ls=":", color="gray", label=f"WF start, real-space r={r_ic0_real:.3f}")
        ax.axhline(1.0, ls=":", color="k")
        ax.set_xlabel("HMC iteration"); ax.set_ylabel("r(k)")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"1 Gpc/h chunk, corrected (real-noise) likelihood, WF warm start (seed={SEED})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(CACHE_DIR / "r_vs_iteration.png", dpi=130)
        print(f"saved {CACHE_DIR / 'r_vs_iteration.png'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
