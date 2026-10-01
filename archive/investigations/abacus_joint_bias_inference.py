"""Joint field recovery against a REAL, biased Abacus tracer (halo number density, not the matter
density field directly) -- the actual "bias layer" test, building on `abacus_bias_layer.py`'s own
validated linear-bias fit (b1=0.740, r=0.989 at k<=k_Nyq/2, against Abacus's real z=0.2 halo
catalog) and `abacus_ic_recovery_test.py`'s own validated forward-model/cosmology-patching pattern.

Model: `bias_forward(delta_ini) = b1 * forward(delta_ini)` (b1 FIXED at the value fit with the
field held at Abacus's own truth -- the standard, simplest "bias-ceiling" scoping: this test asks
"can the field be recovered given a KNOWN bias," not "can field and bias be inferred jointly,"
which is the natural next refinement, not attempted here). `data = delta_halo` (the REAL Abacus
halo density contrast field), likelihood noise_std = the shot-noise value already computed
(`noise_std_shot`, from `n_bar_halo`) -- i.e. this session's already-established real-observable
shot-noise convention, not an arbitrary noise_frac choice.

Unlike `abacus_ic_recovery_test.py` (which initialized the chain AT the truth, to test STABILITY/
mixing), this test initializes AWAY from the truth -- a fresh draw from the model's own prior
(the same P(k)-diagonal Gaussian `make_log_prior` assumes) -- to test actual RECOVERY/convergence,
which is what the requested figures are meant to show.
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
from abacus_ic_recovery_test import (patch_abacus_cosmology, build_delta_true, ABACUS_COSMO_KWARGS)
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres")

RES = int(os.environ.get("ABACUS_RES", 64))  # see abacus_bias_layer.py's own override comment
BOXSIZE = 2000.0
N_P = 4
N_LEAP = 3
N_ITERS = int(os.environ.get("ABACUS_N_ITERS", 3000))  # override: run_chain_full's own
                                                       # jax.lax.scan stacks the FULL (n_iters,
                                                       # res,res,res) trajectory in memory --
                                                       # 6.3GB at RES=64/n_iters=3000, but ~50GB
                                                       # at RES=128 (OOMs on a 40GB GPU). Reducing
                                                       # n_iters is the lowest-risk fix (doesn't
                                                       # touch the shared HMC engine); most of the
                                                       # real convergence already happens in the
                                                       # first few hundred iterations per the
                                                       # RES=64 r(k)-vs-iteration trace.
BURN_FRAC = 0.3
SEED = 1
_SUFFIX = "" if RES == 64 else f"_res{RES}"


def draw_prior_field(res, boxsize, seed):
    """A fresh draw from the SAME diagonal-in-Fourier-space Gaussian prior `make_log_prior`
    assumes -- the natural, unbiased starting point for a genuine recovery/convergence test
    (as opposed to `abacus_ic_recovery_test.py`'s own init-at-truth choice, which tests stability,
    not recovery)."""
    p_target_grid, weight = build_p_target_grid(res, boxsize)
    norm = res ** 6 / boxsize ** 3
    var = p_target_grid * norm  # Var(delta_hat(k)), matches make_log_prior's own inv_var exactly
    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)
    shape = (res, res, res // 2 + 1)
    real = jax.random.normal(k1, shape, dtype=jnp.float64)
    imag = jax.random.normal(k2, shape, dtype=jnp.float64)
    std = jnp.sqrt(jnp.where(jnp.isfinite(var), var, 0.0) / 2.0)
    fdelta = (real + 1j * imag) * std
    return jnp.fft.irfftn(fdelta, s=(res, res, res))


def main():
    t0 = time.time()
    print("=== Joint bias-layer field recovery: real Abacus halo tracer, known b1 ===", flush=True)

    patch_abacus_cosmology()
    from discodj import DiscoDJ
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=ABACUS_COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    delta_true = build_delta_true(RES, cosmo)

    bias = onp.load(CACHE_DIR / f"bias_layer_products{_SUFFIX}.npz")
    b1 = float(bias["b1_final"])
    noise_std = float(bias["noise_std_shot"])
    delta_halo = jnp.asarray(bias["delta_halo"].astype(onp.float64))
    print(f"loaded bias layer: b1={b1:.4f}  noise_std_shot={noise_std:.4f}", flush=True)

    forward = spf.get_forward(RES, BOXSIZE, N_P)
    log_prior = make_log_prior(RES, BOXSIZE)

    def bias_forward(delta_ini):
        return b1 * forward(delta_ini)

    def log_likelihood(delta_ini):
        pred = bias_forward(delta_ini)
        return -0.5 * jnp.sum((pred - delta_halo) ** 2) / noise_std ** 2

    def log_post(delta_ini):
        return log_prior(delta_ini) + log_likelihood(delta_ini)

    print(f"log_post(truth)={float(log_post(delta_true)):.1f}  "
         f"log_prior(truth)={float(log_prior(delta_true)):.1f}  "
         f"log_lik(truth)={float(log_likelihood(delta_true)):.1f}, {time.time()-t0:.1f}s",
         flush=True)

    x0 = draw_prior_field(RES, BOXSIZE, SEED)
    _, r0, _ = cross_correlation_coefficient(onp.asarray(x0), onp.asarray(delta_true), BOXSIZE,
                                             n_bins=8)
    print(f"x0 (prior draw): log_post={float(log_post(x0)):.1f}  "
         f"r(k) vs truth (should be ~0, independent draw): {r0[:4]}", flush=True)

    print("\n--- pilot step-size tuning (adaptive geometric search) ---", flush=True)
    # FIX (per a direct user report that the posterior mean looked pixel-identical to the chain
    # start): the original fixed-candidate-ladder + "closest to [0.5,0.9]" tie-break degenerates to
    # picking the SMALLEST tested candidate whenever every candidate lands on the same side of the
    # target band (verified directly: at this exact config, ALL 5 candidates gave accept in
    # {1.0,0.8,1.0,1.0,1.0} at n_pilot=10 -- almost certainly binomial noise around a true
    # accept~1.0 plateau across this whole range, not genuine non-monotonicity -- so the chosen
    # step=3e-4 was likely far too conservative). Grow geometrically until acceptance genuinely
    # drops below the target band, then take the LARGEST still-viable step (n_pilot raised 10->30
    # for a less noisy per-candidate estimate). See investigations/synthetic_hmc_sanity_check.py
    # for the controlled test that found and confirmed this.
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
    print(f"  pilot chose step={step_size:.3e} (largest tested step with accept>=0.5)", flush=True)

    print(f"\n--- full-field HMC chain, {N_ITERS} iters (init away from truth) ---", flush=True)
    key_chain = jax.random.fold_in(key, 7)
    t1 = time.time()
    xs, accs, logps = run_chain_full(key_chain, x0, log_post, step_size, N_LEAP, N_ITERS)
    xs.block_until_ready()
    wall = time.time() - t1
    acc_rate = float(jnp.mean(accs.astype(jnp.float64)))
    print(f"accept_rate={acc_rate:.3f}  wall={wall:.1f}s  "
         f"logp[0,burn,-1]=({float(logps[0]):.1f},{float(logps[int(BURN_FRAC*N_ITERS)]):.1f},"
         f"{float(logps[-1]):.1f})", flush=True)

    xs_np = onp.asarray(xs)
    # r(k) vs iteration, tracked at a few representative k-bins, for the convergence figure.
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

    # Late-time (forward-evolved) comparison: matter field predicted from the recovered posterior
    # mean IC vs Abacus's own TRUE z=0.2 matter field (loaded from the bias-layer's own cache).
    matter_true = onp.load(CACHE_DIR / f"bias_layer_products{_SUFFIX}.npz")["delta_matter_true"].astype(onp.float64)
    matter_pred = onp.asarray(forward(jnp.asarray(post_mean)))
    _, r_late, _ = cross_correlation_coefficient(matter_pred, matter_true, BOXSIZE, n_bins=10)
    k_late, P_late_true, _ = power_spectrum(matter_true, BOXSIZE, n_bins=10)
    _, P_late_pred, _ = power_spectrum(matter_pred, BOXSIZE, n_bins=10)

    print(f"\nlate-time (forward-evolved recovered IC) vs TRUE Abacus matter field:", flush=True)
    for i in range(len(k_late)):
        print(f"  k={k_late[i]:.4f}  r={r_late[i]:.4f}  P_true={P_late_true[i]:.3e}  "
             f"P_pred={P_late_pred[i]:.3e}", flush=True)

    result = dict(res=RES, boxsize=BOXSIZE, n_p=N_P, n_leap=N_LEAP, n_iters=N_ITERS,
                 b1=b1, noise_std=noise_std, step_size=step_size, accept_rate=acc_rate,
                 wall_time=wall, k_centers=k_c.tolist(), P_true=P_true.tolist(),
                 P_postmean=P_post.tolist(), r_k_final=r_final.tolist(),
                 k_late=k_late.tolist(), r_late=r_late.tolist(),
                 P_late_true=P_late_true.tolist(), P_late_pred=P_late_pred.tolist(),
                 track_idx=track_idx, r_trace=r_trace, k_bins_trace=k_bins_trace.tolist(),
                 logps=onp.asarray(logps).tolist())
    with open(RESULTS_DIR / f"abacus_joint_bias_inference{_SUFFIX}.json", "w") as f:
        json.dump(result, f, indent=2)

    onp.savez(CACHE_DIR / f"joint_bias_chain{_SUFFIX}.npz", xs=xs_np.astype(onp.float32),
             delta_true=onp.asarray(delta_true).astype(onp.float32),
             x0=onp.asarray(x0).astype(onp.float32),
             post_mean=post_mean.astype(onp.float32),
             matter_true=matter_true.astype(onp.float32),
             matter_pred=matter_pred.astype(onp.float32))

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
