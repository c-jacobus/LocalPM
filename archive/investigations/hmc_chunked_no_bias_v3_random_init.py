"""Redo of the ORIGINAL cold-start experiment: initialize the chain at a genuinely FRESH, FULL
random prior draw (uncorrelated with s_true), not at s_true itself
(`hmc_chunked_no_bias_v2_fixed_whitening.py`'s own scope) -- now that `whitened_fourier_coords.py`'s
normalization bug is fixed (see RESULTS.md/CLAUDE.md's "gradient-chaos... RETRACTED" section).
The ORIGINAL claim ("cold-start gradient-based HMC via literal multi-step backprop is
CHAOTICALLY INTRACTABLE... no cold-start pilot search can find a workable step size") was made
under the buggy whitening, where a "fresh prior draw" was itself ~2000x too large in real-space
scale, injecting spurious information the likelihood then had to violently reject. Re-tested here
under the SAME fixed convention validated in `diagnose_hmc_cold_start_fixed.py`."""
import os
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hmc_chunked_no_bias import build_forward_model, RES_LOCAL, RES_CORE, BUF_CELLS, DX, N_P, \
    A_INI, A_END_CHAIN, N_LEAP
from whitened_fourier_coords import build_whitening
from sampler_premise_hmc import leapfrog_hmc_step

SEED = int(os.environ.get("HMC_SEED", "100"))
CACHE_DIR = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/hmc_chunked_no_bias_v3_random_seed{SEED}")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
# step_init: overridable via env, since the right scale near a random draw is not yet known --
# diagnose_hmc_cold_start_fixed.py's own gradient-magnitude check informs the first guess.
STEP_INIT = float(os.environ.get("HMC_STEP_INIT", "1.0e-5"))

t_start = time.time()
m = build_forward_model()
forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]

print("--- building TRUE observation (forward(true IC)) ---", flush=True)
t0 = time.time()
gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)
delta_final_obs = forward(gp_true, gm_true)
delta_final_obs.block_until_ready()
print(f"forward(true) done, {time.time() - t0:.1f}s", flush=True)
noise_std = float(0.05 * jnp.std(delta_final_obs[core_mask_3d]))
print(f"noise_std = {noise_std:.4e}", flush=True)

s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, RES_LOCAL * DX)
s_true = delta_to_s(delta_ini_true_bare)
d = RES_LOCAL ** 3
print(f"d={d}  std(s_true)={float(jnp.std(s_true)):.6f}  d^(-1/4)={d ** -0.25:.4e}", flush=True)


def log_likelihood(s):
    delta_bare = s_to_delta(s)
    gp, gm = bare_delta_to_gp_gm(delta_bare)
    delta_final = forward(gp, gm)
    resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
    return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2


def log_post(s):
    return log_prior_whitened(s) + log_likelihood(s)


key = jax.random.PRNGKey(SEED)
key, k0 = jax.random.split(key)
s0 = jax.random.normal(k0, s_true.shape, dtype=jnp.float64)
r_ic0 = float(jnp.corrcoef(s_to_delta(s0)[core_mask_3d].ravel(),
                           delta_ini_true_bare[core_mask_3d].ravel())[0, 1])
print(f"COLD START: s0 = fresh full random prior draw (seed={SEED}), "
     f"r(IC,real-space,core) vs truth = {r_ic0:.4f} (expect ~0, uncorrelated)", flush=True)

print("\n--- sanity check: log_post(s0) and its gradient ---", flush=True)
t0 = time.time()
lp0, g0 = jax.value_and_grad(log_post)(s0)
print(f"log_post(s0) = {float(lp0):.6e}  |grad| = {float(jnp.linalg.norm(g0)):.6e}  "
     f"n_nonfinite={int(jnp.sum(~jnp.isfinite(g0)))}  ({time.time() - t0:.1f}s)", flush=True)

print(f"\n--- pilot step-size search (bidirectional), step_init={STEP_INIT:.3e} ---", flush=True)
n_pilot, max_trials, factor = 3, 12, 3.0
key, subkey = jax.random.split(key)
accs = []
x = s0
for i in range(n_pilot):
    subkey, k_i = jax.random.split(subkey)
    x, acc, _ = leapfrog_hmc_step(k_i, x, log_post, STEP_INIT, N_LEAP)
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
        x, acc, _ = leapfrog_hmc_step(k_i, x, log_post, step, N_LEAP)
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
print(f"chosen step_size = {step_size:.3e}", flush=True)

print("\n--- main chain ---", flush=True)
N_ITERS = 30
x = s0
logps, accs_all, r_ic_all = [], [], []
for it in range(N_ITERS):
    key, k_i = jax.random.split(key)
    t0 = time.time()
    x, acc, logp = leapfrog_hmc_step(k_i, x, log_post, step_size, N_LEAP)
    dt = time.time() - t0
    logps.append(float(logp)); accs_all.append(bool(acc))
    r_ic = float(jnp.corrcoef(s_to_delta(x)[core_mask_3d].ravel(),
                              delta_ini_true_bare[core_mask_3d].ravel())[0, 1])
    r_ic_all.append(r_ic)
    print(f"  [{it + 1}/{N_ITERS}] logp={float(logp):.6e} accept={bool(acc)} "
         f"r(IC,real-space,core)={r_ic:.4f} wall={dt:.1f}s", flush=True)
    onp.savez(CACHE_DIR / "chain_checkpoint.npz", s=onp.asarray(x), it=it,
             logps=onp.asarray(logps), accs=onp.asarray(accs_all),
             r_ic_all=onp.asarray(r_ic_all), step_size=step_size)

accept_rate = float(onp.mean(accs_all))
print(f"\naccept_rate={accept_rate:.3f}  total wall={time.time() - t_start:.1f}s", flush=True)

onp.savez(CACHE_DIR / "chain_final.npz",
         s_final=onp.asarray(x), s_true=onp.asarray(s_true), s0=onp.asarray(s0),
         delta_ini_true_bare=onp.asarray(delta_ini_true_bare),
         delta_final_obs=onp.asarray(delta_final_obs),
         core_mask_3d=onp.asarray(core_mask_3d),
         logps=onp.asarray(logps), accs=onp.asarray(accs_all), r_ic_all=onp.asarray(r_ic_all),
         step_size=step_size, noise_std=noise_std, D_i=m["D_i"],
         RES_LOCAL=RES_LOCAL, RES_CORE=RES_CORE, BUF_CELLS=BUF_CELLS, DX=DX, N_P=N_P,
         A_INI=A_INI, A_END_CHAIN=A_END_CHAIN)
with open(CACHE_DIR / "chain_meta.json", "w") as f:
    json.dump({"accept_rate": accept_rate, "step_size": step_size, "noise_std": noise_std,
              "n_iters": N_ITERS, "n_leap": N_LEAP, "n_p": N_P, "wall_s": time.time() - t_start,
              "cold_start": True, "seed": SEED}, f, indent=2)
print("DONE", flush=True)
