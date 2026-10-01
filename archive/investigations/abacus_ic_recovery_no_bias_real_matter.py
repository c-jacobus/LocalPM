"""Per direct user request: before trusting anything about the bias-model chains (which showed a
suspicious, non-monotonic P(k)-ratio "hump" at the IC level -- the prior is a diagonal Gaussian
matched exactly to the true linear P(k), so a well-behaved posterior mean should show a SMOOTH,
monotonic decline toward the prior (shrinkage) at high k, not a dip-rise-fall pattern), isolate
whether that pattern is caused by the BIAS MODEL (the extra, still-not-fully-converged b1/noise_std
parameters interacting with the field) or is a more basic property of the field-recovery machinery
itself. This strips the bias layer out ENTIRELY: HMC directly on `delta_ini`, comparing the
forward model's prediction directly against Abacus's REAL z=0.2 MATTER field (not a halo tracer,
no bias transformation, b1 implicitly =1) -- the simplest possible version of this inference
problem using the exact same underlying machinery (`sampler_premise_forward`/`_posterior`/`_hmc`).

Differs from the EXISTING `abacus_ic_recovery_test.py` in one important way: that script's own
`data` is a SYNTHETIC, self-consistent target (`forward(delta_true) + iid noise` -- the model
evaluated at the truth, plus noise it generated itself), which can only ever test whether the
sampler can recover a field when the forward model is a PERFECT description of the data-generating
process. This script instead uses data = the REAL Abacus matter density field, so the (already-
well-documented) forward-model deficit (a fast, `res=64`/`N_p=4` PM reconstruction under-producing
power relative to the real, far-better-resolved N-body truth) is present here too, exactly as
degree it is in the bias-model chains -- an apples-to-apples control for the P(k)-ratio question.
"""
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
from hyppm.inference.sampler_premise_posterior import make_log_prior
from sampler_premise_hmc import run_chain_full
from abacus_ic_recovery_test import patch_abacus_cosmology, build_delta_true, ABACUS_COSMO_KWARGS
from abacus_joint_bias_inference import draw_prior_field
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres")

RES = 64
BOXSIZE = 2000.0
N_P = 4
N_LEAP = 3
N_ITERS = 3000
BURN_FRAC = 0.3
SEED = 1


def main():
    t0 = time.time()
    print("=== No-bias control: HMC directly on delta_ini vs Abacus's REAL matter field "
         "(raw density-field comparison, b1=1 implicitly, no bias/noise parameters) ===",
         flush=True)

    patch_abacus_cosmology()
    from discodj import DiscoDJ
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=ABACUS_COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    delta_true = build_delta_true(RES, cosmo)
    forward = spf.get_forward(RES, BOXSIZE, N_P)
    log_prior = make_log_prior(RES, BOXSIZE)

    bias = onp.load(CACHE_DIR / "bias_layer_products.npz")
    matter_true = jnp.asarray(bias["delta_matter_true"].astype(onp.float64))
    print(f"loaded real Abacus matter field (z=0.2), std={float(jnp.std(matter_true)):.4f}, "
         f"{time.time()-t0:.1f}s", flush=True)

    # Measure the REAL forward-model-vs-truth noise level directly (same "new constraint"
    # methodology as the bias-layer track's own measured-noise experiment) -- NOT a synthetic,
    # self-consistent noise level.
    pred_at_truth = onp.asarray(forward(delta_true))
    residual = pred_at_truth - onp.asarray(matter_true)
    noise_std_measured = float(residual.std())
    print(f"forward(delta_true) vs real matter_true: residual std (measured noise_std) = "
         f"{noise_std_measured:.4f}  (forward std={pred_at_truth.std():.4f}  "
         f"matter_true std={float(jnp.std(matter_true)):.4f})", flush=True)

    def log_likelihood(delta_ini):
        pred = forward(delta_ini)
        return -0.5 * jnp.sum((pred - matter_true) ** 2) / noise_std_measured ** 2

    def log_post(delta_ini):
        return log_prior(delta_ini) + log_likelihood(delta_ini)

    log_post_truth = float(log_post(delta_true))
    print(f"log_post(truth)={log_post_truth:.1f}  log_prior(truth)={float(log_prior(delta_true)):.1f}  "
         f"log_lik(truth)={float(log_likelihood(delta_true)):.1f}, {time.time()-t0:.1f}s", flush=True)

    x0 = draw_prior_field(RES, BOXSIZE, SEED)
    _, r0, _ = cross_correlation_coefficient(onp.asarray(x0), onp.asarray(delta_true), BOXSIZE,
                                             n_bins=8)
    print(f"x0 (prior draw): log_post={float(log_post(x0)):.1f}  "
         f"r(k) vs truth (should be ~0): {r0[:4]}", flush=True)

    print("\n--- pilot step-size tuning ---", flush=True)
    key = jax.random.PRNGKey(SEED + 100)
    step, acc_hist = 1.0e-5, []
    for _ in range(20):
        key, subkey = jax.random.split(key)
        _, accs_p, _ = run_chain_full(subkey, x0, log_post, step, N_LEAP, 30)
        acc = float(jnp.mean(accs_p.astype(jnp.float64)))
        acc_hist.append((step, acc))
        print(f"    pilot step={step:.3e} accept={acc:.3f} (n=30)", flush=True)
        if acc < 0.5:
            break
        step *= 3.0
    good = [s for s, a in acc_hist if a >= 0.5]
    step_size = good[-1] if good else acc_hist[0][0]
    print(f"  chose step={step_size:.3e}", flush=True)

    print(f"\n--- full-field HMC chain, {N_ITERS} iters (init away from truth) ---", flush=True)
    key_chain = jax.random.fold_in(key, 7)
    t1 = time.time()
    xs, accs, logps = run_chain_full(key_chain, x0, log_post, step_size, N_LEAP, N_ITERS)
    xs.block_until_ready()
    wall = time.time() - t1
    acc_rate = float(jnp.mean(accs.astype(jnp.float64)))
    print(f"accept_rate={acc_rate:.3f}  wall={wall:.1f}s  "
         f"logp[0,burn,-1]=({float(logps[0]):.1f},{float(logps[int(BURN_FRAC*N_ITERS)]):.1f},"
         f"{float(logps[-1]):.1f})  log_post(truth)={log_post_truth:.1f}", flush=True)
    print(f"OVERFITTING CHECK: chain logp exceeds log_post(truth)? "
         f"{float(logps[-1]) > log_post_truth}", flush=True)

    xs_np = onp.asarray(xs)
    n0 = int(BURN_FRAC * N_ITERS)
    post_mean = xs_np[n0:].mean(axis=0)

    k_c, P_true, _ = power_spectrum(onp.asarray(delta_true), BOXSIZE, n_bins=12)
    _, P_post, _ = power_spectrum(post_mean, BOXSIZE, n_bins=12)
    _, r_final, _ = cross_correlation_coefficient(post_mean, onp.asarray(delta_true), BOXSIZE,
                                                   n_bins=12)
    print(f"\nIC-level r(k): {r_final}", flush=True)
    print(f"IC-level P_post/P_true: {onp.where(P_true > 0, P_post / P_true, onp.nan)}", flush=True)

    matter_pred = onp.asarray(forward(jnp.asarray(post_mean)))
    k_late, P_late_true, _ = power_spectrum(onp.asarray(matter_true), BOXSIZE, n_bins=12)
    _, P_late_pred, _ = power_spectrum(matter_pred, BOXSIZE, n_bins=12)
    _, r_late, _ = cross_correlation_coefficient(matter_pred, onp.asarray(matter_true), BOXSIZE,
                                                  n_bins=12)
    print(f"late-time r(k): {r_late}", flush=True)
    print(f"late-time P_pred/P_true: {onp.where(P_late_true > 0, P_late_pred / P_late_true, onp.nan)}",
         flush=True)

    result = dict(res=RES, boxsize=BOXSIZE, n_p=N_P, n_iters=N_ITERS, noise_std=noise_std_measured,
                 step_size=step_size, accept_rate=acc_rate, wall_time=wall,
                 log_post_truth=log_post_truth, logp_final=float(logps[-1]),
                 k_centers=k_c.tolist(), P_true=P_true.tolist(), P_postmean=P_post.tolist(),
                 r_k_final=r_final.tolist(), k_late=k_late.tolist(), r_late=r_late.tolist(),
                 P_late_true=P_late_true.tolist(), P_late_pred=P_late_pred.tolist())
    with open(RESULTS_DIR / "abacus_ic_recovery_no_bias_real_matter.json", "w") as f:
        json.dump(result, f, indent=2)

    onp.savez(CACHE_DIR / "ic_recovery_no_bias_real_matter_chain.npz",
             delta_true=onp.asarray(delta_true).astype(onp.float32),
             post_mean=post_mean.astype(onp.float32),
             matter_true=onp.asarray(matter_true).astype(onp.float32),
             matter_pred=matter_pred.astype(onp.float32))

    # --- Figure: log-k P(k) ratio and r(k), IC level and late-time ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex="col")
    valid_ic = k_c > 0
    valid_late = k_late > 0
    P_ratio_ic = onp.where(P_true > 0, P_post / P_true, onp.nan)
    P_ratio_late = onp.where(P_late_true > 0, P_late_pred / P_late_true, onp.nan)

    axes[0, 0].plot(k_c[valid_ic], P_ratio_ic[valid_ic], "o-", ms=4, color="#2a6f97")
    axes[0, 0].axhline(1.0, color="black", lw=0.8, ls=":")
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_ylabel(r"$P_{\rm post}/P_{\rm true}$")
    axes[0, 0].set_title("IC level (delta_ini) -- NO BIAS, direct matter comparison")

    axes[1, 0].plot(k_c[valid_ic], r_final[valid_ic], "o-", ms=4, color="#c1440e")
    axes[1, 0].axhline(1.0, color="black", lw=0.8, ls=":")
    axes[1, 0].axhline(0.0, color="gray", lw=0.5, ls=":")
    axes[1, 0].axhspan(0.99, 1.01, color="gray", alpha=0.12)
    axes[1, 0].set_xscale("log")
    axes[1, 0].set_xlabel("k [h/Mpc] (log scale)")
    axes[1, 0].set_ylabel(r"$r(k)$")

    axes[0, 1].plot(k_late[valid_late], P_ratio_late[valid_late], "o-", ms=4, color="#2a6f97")
    axes[0, 1].axhline(1.0, color="black", lw=0.8, ls=":")
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_title("Late-time vs real Abacus matter field")

    axes[1, 1].plot(k_late[valid_late], r_late[valid_late], "o-", ms=4, color="#c1440e")
    axes[1, 1].axhline(1.0, color="black", lw=0.8, ls=":")
    axes[1, 1].axhline(0.0, color="gray", lw=0.5, ls=":")
    axes[1, 1].axhspan(0.99, 1.01, color="gray", alpha=0.12)
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_xlabel("k [h/Mpc] (log scale)")

    fig.suptitle("No-bias control: raw density-field HMC recovery vs real Abacus matter field")
    fig.tight_layout()
    out_path = RESULTS_DIR / "abacus_ic_recovery_no_bias_real_matter_pk_rk.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\nsaved {out_path}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
