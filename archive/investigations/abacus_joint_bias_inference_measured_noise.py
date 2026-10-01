"""Per direct user request ("experiment again with inferring ICs from a galaxy bias on the Abacus
sample, using new constraints"): the prior joint bias-layer inference
(`abacus_joint_bias_inference.py`) used `noise_std_shot` (pure Poisson shot noise, `1/(n_bar_halo*
dx^3)`) as the likelihood's noise level -- already flagged in that session as an underestimate of
the REAL halo-bias scatter, and directly implicated in the chain's own observed overfitting
(`logp` at convergence EXCEEDS `log_post(truth)`, and IC-level `P_post/P_true` overshoots to `1.64x`
at `k=0.057` while `r(k)` simultaneously declines there -- CLAUDE.md's own already-recorded
diagnosis). This was never fixed, just flagged.

New constraint, measured directly from the data rather than assumed: `abacus_bias_layer.py`'s own
bias-ceiling scan already reports `r(k<=k_max)` -- the REAL, TOTAL scatter around the optimal
linear-bias fit, including shot noise AND any genuine stochastic-bias component together, not just
the idealized Poisson piece. Compute the real-space residual `delta_halo - b1*delta_matter_true`
directly and use ITS OWN measured standard deviation as `noise_std` in the joint-inference
likelihood, replacing the theoretical shot-noise-only formula with an empirically-measured total
noise level -- a strictly more honest constraint, and a direct test of whether it cures the
overfitting.
"""
import os
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import sampler_premise_forward as spf
from hyppm.inference.sampler_premise_posterior import make_log_prior, build_p_target_grid
from sampler_premise_hmc import run_chain_full
from abacus_ic_recovery_test import patch_abacus_cosmology, build_delta_true, ABACUS_COSMO_KWARGS
from abacus_joint_bias_inference import draw_prior_field
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres")

RES = int(os.environ.get("ABACUS_RES", 64))
BOXSIZE = 2000.0
N_P = 4
N_LEAP = 3
N_ITERS = int(os.environ.get("ABACUS_N_ITERS", 3000))
BURN_FRAC = 0.3
SEED = 1
_SUFFIX = "" if RES == 64 else f"_res{RES}"


def measure_total_noise_std(delta_halo, delta_matter_true, b1):
    """The new constraint: real-space std of the residual after the optimal linear-bias fit --
    includes shot noise AND stochastic bias together, unlike the theoretical shot-noise-only
    formula `abacus_bias_layer.py` computed. `b1` is unchanged (still fit at the ceiling value from
    that script) -- only the NOISE LEVEL fed to the likelihood is new."""
    residual = onp.asarray(delta_halo) - b1 * onp.asarray(delta_matter_true)
    return float(residual.std()), float(residual.mean())


def main():
    t0 = time.time()
    print("=== Joint bias-layer field recovery, take 2: empirically-measured total noise "
         "(shot + stochastic bias) instead of pure shot noise ===", flush=True)

    patch_abacus_cosmology()
    from discodj import DiscoDJ
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=ABACUS_COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    delta_true = build_delta_true(RES, cosmo)

    bias = onp.load(CACHE_DIR / f"bias_layer_products{_SUFFIX}.npz")
    b1 = float(bias["b1_final"])
    noise_std_shot = float(bias["noise_std_shot"])
    delta_halo = jnp.asarray(bias["delta_halo"].astype(onp.float64))
    delta_matter_true = bias["delta_matter_true"].astype(onp.float64)

    noise_std_measured, residual_mean = measure_total_noise_std(bias["delta_halo"],
                                                                delta_matter_true, b1)
    inflation = noise_std_measured / noise_std_shot
    print(f"b1={b1:.4f}  noise_std_shot={noise_std_shot:.4f}  "
         f"noise_std_measured={noise_std_measured:.4f}  inflation={inflation:.2f}x  "
         f"residual_mean={residual_mean:.3e}", flush=True)

    forward = spf.get_forward(RES, BOXSIZE, N_P)
    log_prior = make_log_prior(RES, BOXSIZE)

    def bias_forward(delta_ini):
        return b1 * forward(delta_ini)

    def make_log_lik(noise_std):
        def log_likelihood(delta_ini):
            pred = bias_forward(delta_ini)
            return -0.5 * jnp.sum((pred - delta_halo) ** 2) / noise_std ** 2
        return log_likelihood

    log_lik_new = make_log_lik(noise_std_measured)

    def log_post(delta_ini):
        return log_prior(delta_ini) + log_lik_new(delta_ini)

    log_prior_truth = float(log_prior(delta_true))
    log_lik_truth_new = float(log_lik_new(delta_true))
    print(f"\n[new noise model] log_post(truth)={log_prior_truth + log_lik_truth_new:.1f}  "
         f"log_prior(truth)={log_prior_truth:.1f}  log_lik(truth)={log_lik_truth_new:.1f}, "
         f"{time.time()-t0:.1f}s", flush=True)
    log_lik_truth_old = float(make_log_lik(noise_std_shot)(delta_true))
    print(f"[old noise model, for reference] log_post(truth)="
         f"{log_prior_truth + log_lik_truth_old:.1f}  log_lik(truth)={log_lik_truth_old:.1f}",
         flush=True)

    x0 = draw_prior_field(RES, BOXSIZE, SEED)
    _, r0, _ = cross_correlation_coefficient(onp.asarray(x0), onp.asarray(delta_true), BOXSIZE,
                                             n_bins=8)
    print(f"x0 (prior draw): log_post={float(log_post(x0)):.1f}  "
         f"r(k) vs truth (should be ~0): {r0[:4]}", flush=True)

    print("\n--- pilot step-size tuning (adaptive geometric search) ---", flush=True)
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
    print(f"  pilot chose step={step_size:.3e}", flush=True)

    print(f"\n--- full-field HMC chain, {N_ITERS} iters (init away from truth), NEW noise model "
         f"---", flush=True)
    key_chain = jax.random.fold_in(key, 7)
    t1 = time.time()
    xs, accs, logps = run_chain_full(key_chain, x0, log_post, step_size, N_LEAP, N_ITERS)
    xs.block_until_ready()
    wall = time.time() - t1
    acc_rate = float(jnp.mean(accs.astype(jnp.float64)))
    print(f"accept_rate={acc_rate:.3f}  wall={wall:.1f}s  "
         f"logp[0,burn,-1]=({float(logps[0]):.1f},{float(logps[int(BURN_FRAC*N_ITERS)]):.1f},"
         f"{float(logps[-1]):.1f})  log_post(truth)={log_prior_truth+log_lik_truth_new:.1f}",
         flush=True)
    print(f"OVERFITTING CHECK: chain logp exceeds log_post(truth)? "
         f"{float(logps[-1]) > (log_prior_truth+log_lik_truth_new)}", flush=True)

    xs_np = onp.asarray(xs)
    stride = max(1, N_ITERS // 60)
    track_idx = list(range(0, N_ITERS, stride)) + [N_ITERS - 1]
    r_trace = []
    for i in track_idx:
        _, r_i, _ = cross_correlation_coefficient(xs_np[i], onp.asarray(delta_true), BOXSIZE,
                                                   n_bins=8)
        r_trace.append(r_i.tolist())
    k_bins_trace, _, _ = power_spectrum(xs_np[0], BOXSIZE, n_bins=8)

    n0 = int(BURN_FRAC * N_ITERS)
    post_mean = xs_np[n0:].mean(axis=0)
    k_c, P_true, _ = power_spectrum(onp.asarray(delta_true), BOXSIZE, n_bins=10)
    _, P_post, _ = power_spectrum(post_mean, BOXSIZE, n_bins=10)
    _, r_final, _ = cross_correlation_coefficient(post_mean, onp.asarray(delta_true), BOXSIZE,
                                                   n_bins=10)
    print(f"\nIC-level (post_mean vs truth): r(k)={r_final}", flush=True)
    print(f"IC-level P_post/P_true={(P_post / P_true)}", flush=True)

    matter_true = delta_matter_true
    matter_pred = onp.asarray(forward(jnp.asarray(post_mean)))
    _, r_late, _ = cross_correlation_coefficient(matter_pred, matter_true, BOXSIZE, n_bins=10)
    k_late, P_late_true, _ = power_spectrum(matter_true, BOXSIZE, n_bins=10)
    _, P_late_pred, _ = power_spectrum(matter_pred, BOXSIZE, n_bins=10)

    print(f"\nlate-time (forward-evolved recovered IC) vs TRUE Abacus matter field:", flush=True)
    for i in range(len(k_late)):
        print(f"  k={k_late[i]:.4f}  r={r_late[i]:.4f}  P_true={P_late_true[i]:.3e}  "
             f"P_pred={P_late_pred[i]:.3e}", flush=True)

    # --- Direct comparison against the OLD (shot-noise-only) chain's own already-cached result ---
    old_path = CACHE_DIR / f"joint_bias_chain{_SUFFIX}.npz"
    if old_path.exists():
        old = onp.load(old_path)
        post_mean_old = old["post_mean"].astype(onp.float64)
        _, r_final_old, _ = cross_correlation_coefficient(post_mean_old, onp.asarray(delta_true),
                                                           BOXSIZE, n_bins=10)
        matter_pred_old = onp.asarray(forward(jnp.asarray(post_mean_old)))
        _, r_late_old, _ = cross_correlation_coefficient(matter_pred_old, matter_true, BOXSIZE,
                                                          n_bins=10)
        print(f"\n=== Comparison: OLD (shot-noise-only) vs NEW (measured-total-noise) ===",
             flush=True)
        print(f"IC-level r(k):   old={r_final_old}", flush=True)
        print(f"                 new={r_final}", flush=True)
        print(f"late-time r(k):  old={r_late_old}", flush=True)
        print(f"                 new={r_late}", flush=True)

    result = dict(res=RES, boxsize=BOXSIZE, n_p=N_P, n_leap=N_LEAP, n_iters=N_ITERS,
                 b1=b1, noise_std_shot=noise_std_shot, noise_std_measured=noise_std_measured,
                 inflation=inflation, step_size=step_size, accept_rate=acc_rate, wall_time=wall,
                 k_centers=k_c.tolist(), P_true=P_true.tolist(), P_postmean=P_post.tolist(),
                 r_k_final=r_final.tolist(), k_late=k_late.tolist(), r_late=r_late.tolist(),
                 P_late_true=P_late_true.tolist(), P_late_pred=P_late_pred.tolist(),
                 track_idx=track_idx, r_trace=r_trace, k_bins_trace=k_bins_trace.tolist(),
                 logps=onp.asarray(logps).tolist(),
                 log_post_truth=log_prior_truth + log_lik_truth_new)
    with open(RESULTS_DIR / f"abacus_joint_bias_inference_measured_noise{_SUFFIX}.json", "w") as f:
        json.dump(result, f, indent=2)

    onp.savez(CACHE_DIR / f"joint_bias_chain_measured_noise{_SUFFIX}.npz",
             xs=xs_np.astype(onp.float32), delta_true=onp.asarray(delta_true).astype(onp.float32),
             x0=onp.asarray(x0).astype(onp.float32), post_mean=post_mean.astype(onp.float32),
             matter_true=matter_true.astype(onp.float32), matter_pred=matter_pred.astype(onp.float32))

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
