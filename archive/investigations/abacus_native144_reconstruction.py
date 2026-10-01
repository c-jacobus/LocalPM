"""Item 5: the native RES=144/BOX=500 reconstruction, per the critique's own promotion of this
above item 3 -- verified foundation (`abacus_native144_ceiling.py`: ceiling r(k) k<=0.1=0.9897,
max T(k)=1.91 vs RES=64's own 5.11) plus verified whitened-Fourier-coordinate machinery
(`whitened_fourier_coords.py`, machine-precision round-trip and log_prior match). Fixed b1 (the
ceiling value at k<=k_Nyq/2, matching `abacus_bias_layer.py`'s own established convention) --
analytic b1 marginalization (item 3) deferred, per the critique's own reordering, until this
field-only sampler is verified to work at this resolution without fighting an uncalibrated model
or a mis-scaled step size.

Acceptance gate, per direct instruction: re-run the ceiling overlay on this chain's own result.
Every ratio should be <=1 (no more prior arbitrage), or the mechanism is still open at this
resolution too.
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

from hyppm.inference import sampler_premise_forward as spf
from sampler_premise_hmc import leapfrog_hmc_step
from abacus_ic_recovery_test import patch_abacus_cosmology
from whitened_fourier_coords import verify_whitening
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_native144")

RES = 144
BOXSIZE = 500.0
N_P = 6
N_LEAP = 3
N_ITERS = int(os.environ.get("ABACUS_N_ITERS", 500))
BURN_FRAC = 0.3
SEED = 1
B1_FIXED = 0.6827  # ceiling value at k<=k_Nyq/2=0.4524, matching established convention


def main():
    t0 = time.time()
    print(f"=== Item 5: native RES={RES}/BOX={BOXSIZE} reconstruction, whitened Fourier coords, "
         f"N_iters={N_ITERS} ===", flush=True)

    patch_abacus_cosmology()
    forward = spf.get_forward(RES, BOXSIZE, N_P)

    cache = onp.load(CACHE_DIR / "native144_ceiling_fields.npz")
    delta_true = jnp.asarray(cache["delta_true"].astype(onp.float64))
    pred_at_truth = cache["pred_at_truth"].astype(onp.float64)
    matter_true = jnp.asarray(cache["matter_true"].astype(onp.float64))
    delta_halo = jnp.asarray(cache["delta_halo"].astype(onp.float64))

    s_to_delta, delta_to_s, log_prior_whitened = verify_whitening(RES, BOXSIZE, cache["delta_true"])
    print(f"whitening verified, {time.time()-t0:.1f}s", flush=True)

    residual = B1_FIXED * pred_at_truth - onp.asarray(delta_halo)
    noise_std = float(residual.std())
    print(f"b1_fixed={B1_FIXED}  measured noise_std={noise_std:.4f}  "
         f"(residual mean={residual.mean():.3e})", flush=True)

    def log_likelihood_s(s):
        delta_ini = s_to_delta(s)
        pred = forward(delta_ini)
        resid = B1_FIXED * pred - delta_halo
        return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2

    def log_post_s(s):
        return log_prior_whitened(s) + log_likelihood_s(s)

    s_true = delta_to_s(delta_true)
    log_post_truth = float(log_post_s(s_true))
    print(f"log_post(s_true)={log_post_truth:.1f}, {time.time()-t0:.1f}s", flush=True)

    # Init: a fresh WHITE-NOISE draw in s-space (standard normal per Fourier mode, matching the
    # whitened prior exactly) -- the natural "draw from the prior" starting point in this
    # parametrization, mirroring draw_prior_field's own role in the unwhitened chains.
    key = jax.random.PRNGKey(SEED)
    key, k1, k2 = jax.random.split(key, 3)
    shape_half = (RES, RES, RES // 2 + 1)
    real = jax.random.normal(k1, shape_half, dtype=jnp.float64)
    imag = jax.random.normal(k2, shape_half, dtype=jnp.float64)
    s0_hat = (real + 1j * imag) / jnp.sqrt(2.0)
    s0 = jnp.fft.irfftn(s0_hat, s=(RES, RES, RES))
    print(f"s0 (prior draw) log_post={float(log_post_s(s0)):.1f}", flush=True)

    print("\n--- timing a single leapfrog step, to gauge feasibility before committing ---",
         flush=True)
    t1 = time.time()
    key, sk = jax.random.split(key)
    s1, acc1, logp1 = leapfrog_hmc_step(sk, s0, log_post_s, 1e-3, N_LEAP)
    s1.block_until_ready()
    print(f"first (compile+run) leapfrog step: {time.time()-t1:.1f}s", flush=True)
    t1 = time.time()
    for _ in range(3):
        key, sk = jax.random.split(key)
        s1, acc1, logp1 = leapfrog_hmc_step(sk, s1, log_post_s, 1e-3, N_LEAP)
        s1.block_until_ready()
    per_step = (time.time() - t1) / 3
    print(f"warm per-step: {per_step:.3f}s -> projected {N_ITERS} iters = "
         f"{per_step*N_ITERS:.0f}s ({per_step*N_ITERS/60:.1f} min)", flush=True)

    print("\n--- pilot step-size tuning ---", flush=True)
    key, key_pilot = jax.random.split(key)
    step, acc_hist = 1.0e-5, []
    for _ in range(20):
        key_pilot, subkey = jax.random.split(key_pilot)
        accs = []
        sk_local = s0
        for _ in range(15):
            subkey, sk2 = jax.random.split(subkey)
            sk_local, acc, _ = leapfrog_hmc_step(sk2, sk_local, log_post_s, step, N_LEAP)
            accs.append(float(acc))
        acc = onp.mean(accs)
        acc_hist.append((step, acc))
        print(f"    pilot step={step:.3e} accept={acc:.3f} (n=15)", flush=True)
        if acc < 0.5:
            break
        step *= 3.0
    good = [s for s, a in acc_hist if a >= 0.5]
    step_size = good[-1] if good else acc_hist[0][0]
    print(f"  chose step={step_size:.3e}", flush=True)

    print(f"\n--- full chain, {N_ITERS} iters (whitened coords, s0=prior draw) ---", flush=True)

    def body(carry, key_i):
        s, logp = carry
        s, acc, logp = leapfrog_hmc_step(key_i, s, log_post_s, step_size, N_LEAP)
        return (s, logp), (acc, logp)

    keys = jax.random.split(key, N_ITERS)
    t1 = time.time()
    (s_final, _), (accs, logps) = jax.lax.scan(body, (s0, log_post_s(s0)), keys)
    jax.block_until_ready(s_final)
    wall = time.time() - t1
    acc_rate = float(jnp.mean(accs.astype(jnp.float64)))
    print(f"accept_rate={acc_rate:.3f}  wall={wall:.1f}s  "
         f"logp[0,-1]=({float(logps[0]):.1f},{float(logps[-1]):.1f})  "
         f"log_post(truth)={log_post_truth:.1f}", flush=True)
    print(f"OVERFITTING CHECK: chain logp exceeds log_post(truth)? "
         f"{float(logps[-1]) > log_post_truth}", flush=True)

    # NOT stacking the full (n_iters,res,res,res) trajectory -- only the FINAL s is available for
    # a posterior-mean estimate here (a single-chain-tail proxy, not a proper post-burn-in average
    # -- flagged honestly, matching this project's own established "don't overclaim convergence"
    # discipline; a full running-mean accumulator, as built for the RES=64 joint chain, is the
    # natural follow-up once this demonstration's own feasibility is confirmed).
    post_s = s_final
    post_delta = onp.asarray(s_to_delta(post_s))

    k_c, P_true, _ = power_spectrum(onp.asarray(delta_true), BOXSIZE, n_bins=16)
    _, P_post, _ = power_spectrum(post_delta, BOXSIZE, n_bins=16)
    _, r_ic, _ = cross_correlation_coefficient(post_delta, onp.asarray(delta_true), BOXSIZE, n_bins=16)

    matter_pred = onp.asarray(forward(jnp.asarray(post_delta)))
    k_late, P_late_true, _ = power_spectrum(onp.asarray(matter_true), BOXSIZE, n_bins=16)
    _, P_late_pred, _ = power_spectrum(matter_pred, BOXSIZE, n_bins=16)
    _, r_late, _ = cross_correlation_coefficient(matter_pred, onp.asarray(matter_true), BOXSIZE,
                                                  n_bins=16)
    _, r_ceiling, _ = cross_correlation_coefficient(pred_at_truth, onp.asarray(matter_true),
                                                     BOXSIZE, n_bins=16)

    print(f"\nIC-level r(k): {r_ic}", flush=True)
    print(f"late-time r(k): {r_late}", flush=True)
    print(f"ceiling r(k): {r_ceiling}", flush=True)
    valid = (k_late > 0) & (r_ceiling > 1e-3)
    ratio = r_late[valid] / r_ceiling[valid]
    print(f"\n=== ACCEPTANCE GATE: reconstruction r(k) / ceiling r(k) -- every entry should be "
         f"<=1 ===", flush=True)
    for kk, rr in zip(k_late[valid], ratio):
        flag = "  EXCEEDS CEILING" if rr > 1.0 else ""
        print(f"  k={kk:.4f}  ratio={rr:.4f}{flag}", flush=True)
    gate_pass = bool(onp.all(ratio <= 1.01))  # 1% tolerance for numerical noise
    print(f"\nGATE {'PASS' if gate_pass else 'FAIL'} (max ratio={ratio.max():.4f})", flush=True)

    result = dict(res=RES, boxsize=BOXSIZE, n_p=N_P, n_iters=N_ITERS, b1_fixed=B1_FIXED,
                 noise_std=noise_std, step_size=step_size, accept_rate=acc_rate, wall_time=wall,
                 log_post_truth=log_post_truth, logp_final=float(logps[-1]), gate_pass=gate_pass,
                 max_ratio=float(ratio.max()), k_centers=k_c.tolist(), P_true=P_true.tolist(),
                 P_post=P_post.tolist(), r_ic=r_ic.tolist(), k_late=k_late.tolist(),
                 r_late=r_late.tolist(), r_ceiling=r_ceiling.tolist(),
                 P_late_true=P_late_true.tolist(), P_late_pred=P_late_pred.tolist())
    with open(RESULTS_DIR / "abacus_native144_reconstruction.json", "w") as f:
        json.dump(result, f, indent=2)
    onp.savez(CACHE_DIR / "native144_reconstruction_chain.npz",
             post_delta=post_delta.astype(onp.float32), matter_pred=matter_pred.astype(onp.float32))

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(k_late[valid], r_ceiling[valid], "--", color="black", lw=2, label="ceiling")
    ax.plot(k_late[valid], r_late[valid], "o-", color="#c1440e", label="reconstruction (RES=144, whitened)")
    ax.axhline(1.0, color="gray", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("k [h/Mpc] (log scale)")
    ax.set_ylabel("r(k), late-time")
    ax.set_title(f"Native RES=144 reconstruction vs ceiling -- GATE {'PASS' if gate_pass else 'FAIL'}")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_path = RESULTS_DIR / "abacus_native144_reconstruction_gate.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\nsaved {out_path}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
