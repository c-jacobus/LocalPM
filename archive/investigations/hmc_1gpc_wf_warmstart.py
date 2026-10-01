"""Field-level HMC on a genuine 1 Gpc/h Abacus chunk with real open (aperiodic) BCs
(`abacus_1gpc_config.build_forward_model`), initialized from an exact linear Wiener-filter
reconstruction (`wiener_filter_warmstart.solve_wiener_filter`, ported from `~/ATLAS/cg_wiener`)
instead of a random prior draw or the truth itself -- per explicit user request, picking up where
`hmc_chunked_no_bias_v4_random_movie{,_adaptive}.py` left off: a genuinely COLD (uncorrelated)
random start got stuck (frozen for 9+ rejections across two step-size halvings, `|grad|` at the
stuck point ~5350x its value at the truth) even with a Fisher-diagonal mass-matrix preconditioner
and adaptive step size -- the local machinery works, but the starting point was too far away for
it to bridge in a feasible number of iterations. The Wiener filter gives a MUCH better starting
point (a real point estimate consistent with the SAME data/noise model the likelihood uses, exact
at linear order), so the chain only has to correct genuinely nonlinear structure, not travel the
full prior-to-posterior distance from scratch.

Reuses `fisher_mass_matrix_lib.py`'s mass matrix + adaptive step-size Robbins-Monro rule
(`hmc_chunked_no_bias_v4_random_movie_adaptive.py`'s own mechanism) unmodified. Tracks r(k=0.5)
every iteration (the requested convergence diagnostic) plus saves a per-iteration 2-panel frame
(truth vs. current forward-evolved state, matching the v4 movie convention) for
`build_movie_from_frames.py` to assemble afterward.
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
from hyppm.inference.wiener_filter_warmstart import solve_wiener_filter
from whitened_fourier_coords import build_whitening
from hyppm.inference.sampler_premise_posterior import build_p_target_grid
from hyppm import forcesplit
from hyppm.diagnostics import cross_correlation_coefficient
from hyppm.inference.fisher_mass_matrix_lib import measure_fisher_diagonal, build_mass_hat, make_mass_ops, \
    make_mass_leapfrog_step

SEED = int(os.environ.get("HMC_SEED", "1"))
STEP_INIT = float(os.environ.get("HMC_STEP_INIT", "3.0e-4"))
STEP_FLOOR = float(os.environ.get("HMC_STEP_FLOOR", "1.0e-7"))
STEP_CEILING = float(os.environ.get("HMC_STEP_CEILING", "2.0e-2"))
MAX_ITERS = int(os.environ.get("HMC_MAX_ITERS", "300"))
MAX_WALL_HOURS = float(os.environ.get("HMC_MAX_WALL_HOURS", "10.0"))
K_TRACK = 0.5  # h/Mpc -- the requested convergence diagnostic
CACHE_DIR = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/hmc_1gpc_wf_warmstart_seed{SEED}")
FRAMES_DIR = CACHE_DIR / "frames"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)


def k_index_nearest(k_centers, k_target):
    return int(onp.argmin(onp.abs(onp.asarray(k_centers) - k_target)))


OBS_CACHE_PATH_TMPL = "observation_cache_res{}.npz"


def build_and_cache_observation(m, t_start):
    """Stage A: everything through the WF solve + log_post sanity check, cached to disk then
    the caller exits the process entirely (per the process-isolation fix below -- see this
    module's own history in ATLAS_WIENER_WARMSTART.md sec 9.5: TWO separate OOMs were observed
    from slow, genuine memory accumulation across many sequential forward()/grad() calls within
    ONE process, not from any single call exceeding a hard ceiling -- `gc.collect()` calls placed
    at the OOM sites helped but did not fully solve it; this project's own already-established
    fix for exactly this failure mode (CLAUDE.md's Pallas-fused-gather section: "each resolution
    in its own fresh subprocess to avoid cross-run memory-pool contamination") is to give this
    stage a clean process, not to keep chasing gc.collect() placements)."""
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
    delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]

    print("--- building TRUE observation (forward(true IC)) ---", flush=True)
    t0 = time.time()
    gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)
    delta_final_obs = forward(gp_true, gm_true)
    delta_final_obs.block_until_ready()
    print(f"forward(true) done, {time.time()-t0:.1f}s", flush=True)
    noise_std = float(0.05 * jnp.std(delta_final_obs[core_mask_3d]))
    print(f"noise_std = 5% of true final-field core RMS = {noise_std:.4e}", flush=True)

    print("\n--- Wiener-filter warm start (ATLAS cg_wiener port) ---", flush=True)
    t0 = time.time()
    S_grid, _ = build_p_target_grid(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    S_grid = jnp.where(jnp.isfinite(S_grid), S_grid, 0.0)
    D_end = float(forcesplit.growth_D(m["cosmo"], cfg.A_END_CHAIN))
    ninv_scalar = 1.0 / noise_std ** 2
    print(f"gain D(a_end={cfg.A_END_CHAIN:.4f})={D_end:.6e}  ninv_scalar={ninv_scalar:.4e}",
         flush=True)
    delta_wf, wf_info = solve_wiener_filter(delta_final_obs, S_grid, ninv_scalar, gain=D_end,
                                            res=cfg.RES_LOCAL, boxsize=cfg.BOXSIZE_LOCAL,
                                            tol=1.0e-5, max_iter=800, verbose=True)
    print(f"Wiener filter done: {wf_info}, {time.time()-t0:.1f}s", flush=True)

    k_wf, r_wf, _ = cross_correlation_coefficient(onp.asarray(delta_wf),
                                                  onp.asarray(delta_ini_true_bare), cfg.BOXSIZE_LOCAL,
                                                  n_bins=20)
    i05 = k_index_nearest(k_wf, K_TRACK)
    r_ic0_real = float(onp.corrcoef(onp.asarray(delta_wf)[onp.asarray(core_mask_3d)].ravel(),
                                    onp.asarray(delta_ini_true_bare)[onp.asarray(core_mask_3d)]
                                    .ravel())[0, 1])
    print(f"Wiener-filter IC: r(k={k_wf[i05]:.4f})={r_wf[i05]:.4f}  r(real-space,core)={r_ic0_real:.4f}",
         flush=True)

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    s_true = delta_to_s(delta_ini_true_bare)
    s0 = delta_to_s(jnp.asarray(delta_wf))

    def log_likelihood(s):
        delta_bare = s_to_delta(s)
        gp, gm = bare_delta_to_gp_gm(delta_bare)
        delta_final = forward(gp, gm)
        resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
        return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2

    def log_post(s):
        return log_prior_whitened(s) + log_likelihood(s)

    print("\n--- sanity: log_post at s_true / s0(WF) ---", flush=True)
    lp_true = float(log_post(s_true))
    lp0 = float(log_post(s0))
    print(f"log_post(s_true)={lp_true:.6e}  log_post(s0_wf)={lp0:.6e}", flush=True)

    obs_cache_path = CACHE_DIR.parent / OBS_CACHE_PATH_TMPL.format(cfg.RES_LOCAL)
    onp.savez(obs_cache_path, delta_final_obs=onp.asarray(delta_final_obs),
             noise_std=noise_std, s_true=onp.asarray(s_true), s0=onp.asarray(s0),
             delta_wf=onp.asarray(delta_wf), r_ic0_wf=r_ic0_real,
             wf_converged=wf_info["converged"], wf_n_iter=wf_info["n_iter"])
    print(f"\n[stage A done] cached observation -> {obs_cache_path}, "
         f"{time.time()-t_start:.1f}s. Re-run this script now to continue into stage B "
         f"(Fisher calibration + pilot search + main chain) in a FRESH process -- this "
         f"process-boundary is deliberate (see this function's own docstring), not an accident.",
         flush=True)


def main():
    t_start = time.time()
    print(f"=== HMC on 1 Gpc/h Abacus chunk, real open BCs, Wiener-filter warm start "
         f"(seed={SEED}) ===", flush=True)
    m = cfg.build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
    delta_ini_true_bare, core_mask_3d, cosmo, D_i = (m["delta_ini_true_bare"], m["core_mask_3d"],
                                                      m["cosmo"], m["D_i"])
    print(f"setup done, {time.time()-t_start:.1f}s", flush=True)

    obs_cache_path = CACHE_DIR.parent / OBS_CACHE_PATH_TMPL.format(cfg.RES_LOCAL)
    if not obs_cache_path.exists():
        build_and_cache_observation(m, t_start)
        return

    print(f"[stage B] loading cached observation from stage A -> {obs_cache_path}", flush=True)
    obs = onp.load(obs_cache_path)
    delta_final_obs = jnp.asarray(obs["delta_final_obs"])
    noise_std = float(obs["noise_std"])
    delta_wf = obs["delta_wf"]
    r_ic0_real = float(obs["r_ic0_wf"])
    wf_info = {"converged": bool(obs["wf_converged"]), "n_iter": int(obs["wf_n_iter"])}

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    s_true = jnp.asarray(obs["s_true"])
    s0 = jnp.asarray(obs["s0"])

    def log_likelihood(s):
        delta_bare = s_to_delta(s)
        gp, gm = bare_delta_to_gp_gm(delta_bare)
        delta_final = forward(gp, gm)
        resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
        return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2

    def log_post(s):
        return log_prior_whitened(s) + log_likelihood(s)

    print("\n--- Fisher-diagonal mass matrix (calibrated at s_true, this project's own established "
         "preconditioner convention) ---", flush=True)
    fisher_cache = CACHE_DIR.parent / f"fisher_diagonal_calibration_1gpc_res{cfg.RES_LOCAL}.npz"
    k_probe, fisher_vals = measure_fisher_diagonal(log_likelihood, s_true, cfg.RES_LOCAL, cfg.DX,
                                                   n_k=10, eps_fd=1e-3, cache_path=fisher_cache)
    mass_hat = build_mass_hat(k_probe, fisher_vals, cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL)
    draw_momentum, kinetic_energy, velocity = make_mass_ops(mass_hat, cfg.RES_LOCAL)
    mass_leapfrog_step = make_mass_leapfrog_step(draw_momentum, kinetic_energy, velocity)

    pilot_cache_path = CACHE_DIR / f"pilot_step_size_seed{SEED}.json"
    if pilot_cache_path.exists():
        with open(pilot_cache_path) as f:
            step_size = json.load(f)["step_size"]
        print(f"\n[pilot search cache hit] step_size={step_size:.3e} -> {pilot_cache_path} "
             f"(deterministic given the same seed/cached obs+Fisher data -- rerunning it would "
             f"just reproduce this exact value at real GPU cost, per direct user feedback)",
             flush=True)
    else:
        print("\n--- small pilot step-size search from s0 (bidirectional) ---", flush=True)
        n_pilot, max_trials, factor = 3, 8, 3.0
        key = jax.random.PRNGKey(SEED)
        key, subkey = jax.random.split(key)
        accs = []
        x = s0
        for i in range(n_pilot):
            subkey, k_i = jax.random.split(subkey)
            x, acc, _ = mass_leapfrog_step(k_i, x, log_post, STEP_INIT, cfg.N_LEAP)
            accs.append(bool(acc))
            gc.collect()  # a slow ~800MiB/dozen-calls accumulation was observed in production
                         # here -- cheap (ms) relative to a ~110s gradient call, so unconditional
                         # every call.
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
                gc.collect()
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

    print(f"\n--- adaptive-step main chain, up to {MAX_ITERS} iterations or {MAX_WALL_HOURS}h wall "
         f"time, starting from the Wiener-filter warm start ---", flush=True)
    print("--- each iteration runs in its OWN fresh subprocess (hmc_1gpc_iteration_once.py) -- "
         "see ATLAS_WIENER_WARMSTART.md sec 9.5: the lru_cache fix cut a real GPU-memory leak's "
         "rate dramatically but not to zero, and a 300-iteration chain needs far more calls than "
         "the ~26 that survived in-process. A fresh process per iteration is correct regardless "
         "of the leak's exact remaining source, at a modest (~10-20s/iteration) process-startup "
         "tax.", flush=True)
    import subprocess
    import sys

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
            [sys.executable, str(Path(__file__).parent / "hmc_1gpc_iteration_once.py")],
            env=env, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[iteration {it} FAILED, returncode={result.returncode}]", flush=True)
            print(result.stdout[-3000:], flush=True)
            print(result.stderr[-3000:], flush=True)
            break
        for line in result.stdout.splitlines():
            if line.startswith("[hmc_1gpc_iteration_once]"):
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
        onp.savez(x_state_path, x=onp.asarray(x))  # becomes X_IN for the NEXT iteration's subprocess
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
             step_size=step_size, noise_std=noise_std, D_i=D_i,
             RES_LOCAL=cfg.RES_LOCAL, RES_CORE=cfg.RES_CORE, BUF_CELLS=cfg.BUF_CELLS, DX=cfg.DX,
             N_P=cfg.N_P, A_INI=cfg.A_INI, A_END_CHAIN=cfg.A_END_CHAIN,
             mass_hat=onp.asarray(mass_hat).astype(onp.float32),
             r_ic0_wf=r_ic0_real)
    with open(CACHE_DIR / "chain_meta.json", "w") as f:
        json.dump({"accept_rate": accept_rate, "final_step_size": step_size,
                  "noise_std": noise_std, "n_iters": len(accs_all), "n_leap": cfg.N_LEAP,
                  "n_p": cfg.N_P, "wall_s": total_wall, "seed": SEED, "warm_start": "wiener_filter",
                  "r_ic0_wf": r_ic0_real, "wf_converged": wf_info["converged"],
                  "wf_n_iter": wf_info["n_iter"]}, f, indent=2)

    # r(k=0.5) vs iteration convergence figure -- the explicitly requested diagnostic.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, len(r05_trace) + 1), r05_trace, "-o", ms=3, color="#c1440e")
    ax.axhline(1.0, color="black", lw=0.8, ls=":")
    ax.axhline(r_ic0_real, color="gray", lw=0.8, ls="--", label=f"WF start, real-space r={r_ic0_real:.3f}")
    ax.set_xlabel("HMC iteration"); ax.set_ylabel(f"r(k={K_TRACK})")
    ax.set_title(f"1 Gpc/h chunk, real open BCs, Wiener-filter warm start (seed={SEED})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(CACHE_DIR / "r_k05_vs_iteration.png", dpi=140)
    print(f"saved {CACHE_DIR / 'r_k05_vs_iteration.png'}", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
