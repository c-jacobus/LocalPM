"""Sanity-check the HMC/forward-model/prior machinery against a SYNTHETIC truth whose P(k) is
guaranteed to match what `make_log_prior` assumes -- i.e., drawn directly from the SAME DiscoDJ
`with_ics()` generator at the SAME (default, unpatched) cosmology, eliminating both the real-vs-
assumed P(k) mismatch AND the `COSMO_KWARGS` monkey-patch's own real, newly-found scoping bug
(see below) as possible confounds. Motivated directly by a user report on the real-Abacus joint-
bias test (`abacus_joint_bias_inference.py`): the recovered posterior mean looked pixel-identical
to the chain's own prior-draw start, and the late-time field was far too smoothed -- i.e. the
chain barely moved in 3000 iterations, despite a healthy 0.938 accept rate. Two candidate
explanations: (1) a genuine sampler/HMC bug, or (2) a badly-conditioned/miscalibrated posterior
(e.g. an overconfident noise model) that makes 3000 iterations of full-field HMC genuinely
insufficient, independent of any Abacus-specific mismatch. This test isolates which, using a
"friendly" (self-consistent) truth, run with and without the bias layer.

**A real, previously mis-verified bug found while building this**: `abacus_ic_recovery_test.py`'s
own `patch_abacus_cosmology()` docstring claims "every reference inside `_build_forward`/
`make_log_prior`/`build_p_target_grid` is a bare module-level name, resolved in the DEFINING
module's own namespace at call time" -- true for `_build_forward` (defined in
`sampler_premise_forward.py`, referencing ITS OWN `COSMO_KWARGS`), but FALSE for `make_log_prior`/
`build_p_target_grid` (defined in `sampler_premise_posterior.py`, which imports `COSMO_KWARGS` BY
VALUE via `from sampler_premise_forward import get_forward, COSMO_KWARGS` at its own top level).
Both existing Abacus-track callers (`abacus_ic_recovery_test.py`, `abacus_joint_bias_inference.py`)
import `sampler_premise_posterior` BEFORE calling `patch_abacus_cosmology()`, so the prior/target-
P(k) grid has silently used the DEFAULT (non-Abacus) cosmology throughout every Abacus-track run so
far -- NOT the patched one. Numerically small here (Abacus sigma8=0.8079 vs default 0.8105,
Omega_c 0.2659 vs 0.2596 -- a few percent) so unlikely to be the dominant driver of the pixel-
frozen pathology, but a real, fixable correctness gap, flagged not silently patched over. This new
script sidesteps it entirely by using the UNPATCHED default cosmology throughout (no monkey-
patching at all), which is also the most literal reading of "a DISCO-DJ run with more comparable
P(k)."
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid

from hyppm.inference import sampler_premise_forward as spf
from hyppm.inference.sampler_premise_posterior import make_log_prior, build_p_target_grid
from sampler_premise_hmc import run_chain_full
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/synthetic_sanity_check")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RES = 64
BOXSIZE = 2000.0
N_P = 4
N_LEAP = 3
N_ITERS = 3000
BURN_FRAC = 0.3
NOISE_FRAC = 0.3  # for the no-bias trial's own synthetic Gaussian noise
SEED_TRUTH = 42
SEED_CHAIN = 1

# Reuse the SAME bias-layer numbers already fit against Abacus's own real halo catalog
# (results/abacus_bias_layer.json) -- these are properties of the TRACER SAMPLE (its
# number density -> shot noise, its bias vs the matter field), not of a specific realization, so
# reusing them on a synthetic-but-comparable-P(k) matter field is a fair, like-for-like test of
# whether THIS bias/noise configuration itself is what stalls the chain.
with open(RESULTS_DIR / "abacus_bias_layer.json") as f:
    _bias_meta = json.load(f)
B1 = _bias_meta["b1_final"]
NOISE_STD_SHOT = _bias_meta["noise_std_shot"]


def draw_truth_from_prior(res, boxsize, seed):
    """A real DiscoDJ `with_ics()` draw at the SAME (default, unpatched) cosmology `make_log_prior`
    assumes -- the exact recipe already validated in `sampler_premise_posterior.py`'s own __main__
    sanity check (E[log_prior] ~= -0.5*(res^3-1))."""
    dj0 = (DiscoDJ(dim=3, res=res, boxsize=boxsize, cosmo=spf.COSMO_KWARGS, precision="double")
          .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu"))
    dj = dj0.with_ics(white_noise_space="real", seed=seed, convert_to_numpy=True)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    fdelta = dj._ics["fphi"] * (-sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    return jnp.asarray(onp.asarray(jnp.fft.irfftn(jnp.asarray(fdelta), s=(res, res, res))))


def draw_prior_field(res, boxsize, seed):
    """A fresh draw from the SAME diagonal-in-Fourier-space Gaussian prior `make_log_prior`
    assumes -- the unbiased starting point for a genuine recovery/convergence test."""
    p_target_grid, weight = build_p_target_grid(res, boxsize)
    norm = res ** 6 / boxsize ** 3
    var = p_target_grid * norm
    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)
    shape = (res, res, res // 2 + 1)
    real = jax.random.normal(k1, shape, dtype=jnp.float64)
    imag = jax.random.normal(k2, shape, dtype=jnp.float64)
    std = jnp.sqrt(jnp.where(jnp.isfinite(var), var, 0.0) / 2.0)
    fdelta = (real + 1j * imag) * std
    return jnp.fft.irfftn(fdelta, s=(res, res, res))


def pilot_step_size(log_post, x0, key, target=(0.5, 0.9), n_pilot=30, step_init=1.0e-5,
                    growth=3.0, max_steps=20):
    """Adaptive geometric search, replacing an earlier fixed-candidate-ladder version that had a
    real tie-breaking bug: when EVERY tested candidate lands outside the target band on the same
    side (e.g. accept=1.0 for all of them, as happened for both trials below), 'closest to target'
    degenerates to picking the FIRST (smallest) candidate, not the largest viable one -- silently
    locking in a step size far too small for efficient mixing. Fix: grow the step geometrically
    until acceptance actually drops below `target[0]`, then take the LARGEST step still at or
    above it (fastest mixing among the tested, still-stable candidates). `n_pilot` raised 10->30:
    a 10-sample acceptance estimate is only resolved to +/-0.1 by binomial noise, not reliable
    enough to trust a monotonic-decrease assumption against (confirmed directly: the real-Abacus
    joint-bias run's own pilot saw accept jump 1.0->0.8->1.0 across increasing steps at n_pilot=10,
    almost certainly sampling noise, not a genuine non-monotonicity)."""
    step = step_init
    history = []
    for _ in range(max_steps):
        key, subkey = jax.random.split(key)
        _, accs, _ = run_chain_full(subkey, x0, log_post, step, N_LEAP, n_pilot)
        acc = float(jnp.mean(accs.astype(jnp.float64)))
        history.append((step, acc))
        print(f"    pilot step={step:.3e} accept={acc:.3f} (n={n_pilot})", flush=True)
        if acc < target[0]:
            break
        step *= growth
    good = [s for s, a in history if a >= target[0]]
    chosen = good[-1] if good else history[0][0]
    print(f"  pilot chose step={chosen:.3e} (largest tested step with accept>={target[0]})",
         flush=True)
    return chosen


def run_trial(name, log_post, log_prior, log_lik, delta_true, forward, matter_true, seed_chain):
    """Shared chain-running + diagnostics for one trial (no-bias or with-bias); saves the same
    result schema `plot_abacus_bias_convergence.py`-style figures expect."""
    t0 = time.time()
    logpt = float(log_post(delta_true))
    logprt = float(log_prior(delta_true))
    loglt = float(log_lik(delta_true))
    dof = RES ** 3
    print(f"[{name}] log_post(truth)={logpt:.1f}  log_prior(truth)={logprt:.1f}  "
         f"log_lik(truth)={loglt:.1f}  (well-calibrated noise would give log_lik(truth)~"
         f"-0.5*dof={-0.5 * dof:.1f})", flush=True)

    x0 = draw_prior_field(RES, BOXSIZE, seed_chain)
    _, r0, _ = cross_correlation_coefficient(onp.asarray(x0), onp.asarray(delta_true), BOXSIZE,
                                             n_bins=8)
    print(f"[{name}] x0 (prior draw): log_post={float(log_post(x0)):.1f}  "
         f"r(k) vs truth (should be ~0): {r0[:4]}", flush=True)

    print(f"[{name}] --- pilot step-size tuning ---", flush=True)
    key = jax.random.PRNGKey(seed_chain + 100)
    step_size = pilot_step_size(log_post, x0, key)

    print(f"[{name}] --- full-field HMC chain, {N_ITERS} iters (init away from truth) ---",
         flush=True)
    key_chain = jax.random.fold_in(key, 7)
    t1 = time.time()
    xs, accs, logps = run_chain_full(key_chain, x0, log_post, step_size, N_LEAP, N_ITERS)
    xs.block_until_ready()
    wall = time.time() - t1
    acc_rate = float(jnp.mean(accs.astype(jnp.float64)))
    print(f"[{name}] accept_rate={acc_rate:.3f}  wall={wall:.1f}s  "
         f"logp[0,burn,-1]=({float(logps[0]):.1f},{float(logps[int(BURN_FRAC * N_ITERS)]):.1f},"
         f"{float(logps[-1]):.1f})", flush=True)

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

    matter_pred = onp.asarray(forward(jnp.asarray(post_mean)))
    _, r_late, _ = cross_correlation_coefficient(matter_pred, matter_true, BOXSIZE, n_bins=10)
    k_late, P_late_true, _ = power_spectrum(matter_true, BOXSIZE, n_bins=10)
    _, P_late_pred, _ = power_spectrum(matter_pred, BOXSIZE, n_bins=10)

    print(f"[{name}] late-time (forward-evolved recovered IC) vs true matter field:", flush=True)
    for i in range(len(k_late)):
        print(f"  k={k_late[i]:.4f}  r={r_late[i]:.4f}  P_true={P_late_true[i]:.3e}  "
             f"P_pred={P_late_pred[i]:.3e}", flush=True)

    result = dict(res=RES, boxsize=BOXSIZE, n_p=N_P, n_leap=N_LEAP, n_iters=N_ITERS,
                 step_size=step_size, accept_rate=acc_rate, wall_time=wall,
                 logp_truth=logpt, log_prior_truth=logprt, log_lik_truth=loglt,
                 k_centers=k_c.tolist(), P_true=P_true.tolist(), P_postmean=P_post.tolist(),
                 r_k_final=r_final.tolist(), k_late=k_late.tolist(), r_late=r_late.tolist(),
                 P_late_true=P_late_true.tolist(), P_late_pred=P_late_pred.tolist(),
                 track_idx=track_idx, r_trace=r_trace, k_bins_trace=k_bins_trace.tolist(),
                 logps=onp.asarray(logps).tolist())
    with open(RESULTS_DIR / f"synthetic_{name}_inference.json", "w") as f:
        json.dump(result, f, indent=2)
    onp.savez(CACHE_DIR / f"synthetic_{name}_chain.npz", xs=xs_np.astype(onp.float32),
             delta_true=onp.asarray(delta_true).astype(onp.float32),
             x0=onp.asarray(x0).astype(onp.float32), post_mean=post_mean.astype(onp.float32),
             matter_true=onp.asarray(matter_true).astype(onp.float32),
             matter_pred=matter_pred.astype(onp.float32))
    print(f"[{name}] done, {time.time() - t0:.1f}s\n", flush=True)


def main():
    t0 = time.time()
    print("=== Synthetic HMC sanity check: comparable-P(k) truth, with and without bias ===",
         flush=True)
    delta_true = draw_truth_from_prior(RES, BOXSIZE, SEED_TRUTH)
    print(f"delta_true (synthetic, drawn from the SAME prior make_log_prior assumes): "
         f"mean={float(delta_true.mean()):.3e} std={float(delta_true.std()):.4f}", flush=True)

    forward = spf.get_forward(RES, BOXSIZE, N_P)
    log_prior = make_log_prior(RES, BOXSIZE)
    matter_true = onp.asarray(forward(delta_true))
    print(f"forward(delta_true): mean={matter_true.mean():.4f} std={matter_true.std():.4f}, "
         f"{time.time() - t0:.1f}s", flush=True)

    # --- Trial 1: no bias, direct density observation (same construction as
    # abacus_ic_recovery_test.py, but with a self-consistent synthetic truth). ---
    noise_std_nb = NOISE_FRAC * float(matter_true.std())
    key_noise = jax.random.PRNGKey(SEED_TRUTH + 1)
    data_nb = matter_true + noise_std_nb * onp.asarray(
        jax.random.normal(key_noise, matter_true.shape, dtype=jnp.float64))

    def log_lik_nb(d):
        return -0.5 * jnp.sum((forward(d) - jnp.asarray(data_nb)) ** 2) / noise_std_nb ** 2

    def log_post_nb(d):
        return log_prior(d) + log_lik_nb(d)

    run_trial("nobias", log_post_nb, log_prior, log_lik_nb, delta_true, forward, matter_true,
             SEED_CHAIN)

    # --- Trial 2: with bias, SAME b1/noise_std_shot already fit against Abacus's real halo
    # catalog -- tests whether THIS likelihood configuration stalls the chain even on a friendly,
    # self-consistent truth (isolating the noise-model-calibration hypothesis from any real-vs-
    # synthetic/cosmology mismatch). ---
    key_noise2 = jax.random.PRNGKey(SEED_TRUTH + 2)
    data_bias = B1 * matter_true + NOISE_STD_SHOT * onp.asarray(
        jax.random.normal(key_noise2, matter_true.shape, dtype=jnp.float64))
    print(f"bias trial: b1={B1:.4f} noise_std_shot={NOISE_STD_SHOT:.4f}", flush=True)

    def log_lik_bias(d):
        return -0.5 * jnp.sum((B1 * forward(d) - jnp.asarray(data_bias)) ** 2) / NOISE_STD_SHOT ** 2

    def log_post_bias(d):
        return log_prior(d) + log_lik_bias(d)

    run_trial("bias", log_post_bias, log_prior, log_lik_bias, delta_true, forward, matter_true,
             SEED_CHAIN)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
