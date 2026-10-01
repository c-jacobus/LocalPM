"""Per direct user request: rerun the Abacus bias-inference track "using new constraints" and,
this time, actually estimate a POSTERIOR over parameter values (not just a fixed point estimate for
`b1`/`noise_std` plugged into a field-only recovery, as every earlier session in this track did).

Design: a Metropolis-within-Gibbs scheme, not a single monolithic HMC trajectory over a combined
field+parameter vector -- deliberately, not as a shortcut. `delta_ini` (a ~262144-dimensional
field) and `(b1, noise_std)` (2 scalars) live on wildly different natural scales; a single HMC
step_size across a naively concatenated vector would either barely move the parameters or blow up
the field, and getting a diagonal mass-matrix reparametrization right (whitening the field AND
inventing a matching scale for the parameters) is a real design/verification project of its own,
not something to rush. A Gibbs sweep alternating (a) a full-field `leapfrog_hmc_step` (this
project's own already-validated engine, `sampler_premise_hmc.leapfrog_hmc_step`, unmodified) at
FIXED (b1, noise_std), with (b) a Metropolis random-walk update of (log_b1, log_noise_std) at FIXED
delta_ini, is standard, easy to verify, and gives exact posterior samples of the JOINT
(delta_ini, b1, noise_std) distribution under ordinary Gibbs-sampler theory. Block (b) is cheap:
`forward(delta_ini)` doesn't depend on (b1, noise_std) at all, so it's computed ONCE per sweep
(right after the field update) and reused for however many parameter proposals are evaluated.

Priors: log(b1) ~ Normal(log(0.7401), 0.15) (centered at the bias-ceiling-scan's own point
estimate, `abacus_bias_layer.py`); log(noise_std) ~ Normal(log(0.1583), 0.3) (centered at the
measured-total-noise point estimate from this session's own prior experiment,
`abacus_joint_bias_inference_measured_noise.py`) -- both weakly informative, not flat, since a
flat prior on noise_std in particular would let an unconstrained sampler drift toward degenerate
solutions (noise_std->0 with an increasingly overfit field, or noise_std->large with an
increasingly prior-dominated field).

Honest caveat, stated up front, not discovered after the fact: the likelihood is a plain per-CELL
independent Gaussian (`sampler_premise_posterior`'s own established real-space convention) over
`RES^3=262144` cells -- real CIC-deposited density cells are correlated with their neighbors at the
grid scale, so treating each as an independent Gaussian observation overstates the true information
content, and the posterior on noise_std in particular should be expected to be MUCH tighter than a
"real" effective-sample-size analysis would justify. Reported as measured, with this caveat
attached, not silently smoothed over.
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
from hyppm.inference.sampler_premise_posterior import make_log_prior
from sampler_premise_hmc import leapfrog_hmc_step
from abacus_ic_recovery_test import patch_abacus_cosmology, build_delta_true, ABACUS_COSMO_KWARGS
from abacus_joint_bias_inference import draw_prior_field
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres")

RES = int(os.environ.get("ABACUS_RES", 64))
BOXSIZE = 2000.0
N_P = 4
N_LEAP_FIELD = 3
N_SWEEPS = int(os.environ.get("ABACUS_N_SWEEPS", 2500))
BURN_FRAC = 0.3
SEED = 1
_SUFFIX = "" if RES == 64 else f"_res{RES}"
WARM_START = os.environ.get("ABACUS_WARM_START", "0") == "1"
STEP_B1_OVERRIDE = os.environ.get("ABACUS_STEP_B1")
STEP_NOISE_OVERRIDE = os.environ.get("ABACUS_STEP_NOISE")

B1_CEILING = 0.7401
NOISE_MEASURED = 0.1583
LOG_B1_PRIOR_MEAN = float(onp.log(B1_CEILING))
LOG_B1_PRIOR_STD = 0.15
LOG_NOISE_PRIOR_MEAN = float(onp.log(NOISE_MEASURED))
LOG_NOISE_PRIOR_STD = 0.3


def log_prior_params(log_b1, log_noise):
    return (-0.5 * ((log_b1 - LOG_B1_PRIOR_MEAN) / LOG_B1_PRIOR_STD) ** 2
           - 0.5 * ((log_noise - LOG_NOISE_PRIOR_MEAN) / LOG_NOISE_PRIOR_STD) ** 2)


def main():
    t0 = time.time()
    print("=== Joint (field, b1, noise_std) posterior via Metropolis-within-Gibbs ===", flush=True)

    patch_abacus_cosmology()
    from discodj import DiscoDJ
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=ABACUS_COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    delta_true = build_delta_true(RES, cosmo)

    bias = onp.load(CACHE_DIR / f"bias_layer_products{_SUFFIX}.npz")
    delta_halo = jnp.asarray(bias["delta_halo"].astype(onp.float64))
    delta_matter_true = bias["delta_matter_true"].astype(onp.float64)
    n_cells = RES ** 3

    forward = spf.get_forward(RES, BOXSIZE, N_P)
    log_prior_field = make_log_prior(RES, BOXSIZE)

    def log_lik_from_pred(pred_raw, b1, noise_std):
        resid = b1 * pred_raw - delta_halo
        return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2 - n_cells * jnp.log(noise_std)

    def make_field_log_post(b1, noise_std):
        def lp(delta_ini):
            pred = forward(delta_ini)
            resid = b1 * pred - delta_halo
            return log_prior_field(delta_ini) - 0.5 * jnp.sum(resid ** 2) / noise_std ** 2
        return lp

    log_post_truth_field = float(make_field_log_post(B1_CEILING, NOISE_MEASURED)(delta_true))
    print(f"log_post(truth; b1=ceiling, noise=measured) [field part only, no param prior] = "
         f"{log_post_truth_field:.1f}, {time.time()-t0:.1f}s", flush=True)

    if WARM_START:
        prev = onp.load(CACHE_DIR / f"joint_param_posterior_chain{_SUFFIX}.npz")
        x0 = jnp.asarray(prev["post_mean_field"].astype(onp.float64))
        log_b1_0 = float(onp.log(float(prev["b1_chain"][-1])))
        log_noise_0 = float(onp.log(float(prev["noise_chain"][-1])))
        print(f"[warm start] loaded post_mean_field from prior run, b1_0={onp.exp(log_b1_0):.4f} "
             f"noise_0={onp.exp(log_noise_0):.4f}", flush=True)
    else:
        x0 = draw_prior_field(RES, BOXSIZE, SEED)
        log_b1_0 = LOG_B1_PRIOR_MEAN
        log_noise_0 = LOG_NOISE_PRIOR_MEAN

    print("\n--- pilot: field HMC step size (at prior-mean params) ---", flush=True)
    key = jax.random.PRNGKey(SEED + 100)
    lp0 = make_field_log_post(onp.exp(log_b1_0), onp.exp(log_noise_0))
    step_field, acc_hist = 1.0e-5, []
    for _ in range(20):
        key, subkey = jax.random.split(key)
        accs = []
        xk = x0
        for _ in range(10):
            subkey, sk = jax.random.split(subkey)
            xk, acc, _ = leapfrog_hmc_step(sk, xk, lp0, step_field, N_LEAP_FIELD)
            accs.append(float(acc))
        acc = onp.mean(accs)
        acc_hist.append((step_field, acc))
        print(f"    pilot step={step_field:.3e} accept={acc:.3f} (n=10)", flush=True)
        if acc < 0.5:
            break
        step_field *= 3.0
    good = [s for s, a in acc_hist if a >= 0.5]
    step_field = good[-1] if good else acc_hist[0][0]
    print(f"  chose step_field={step_field:.3e}", flush=True)

    print("\n--- pilot: parameter MH step sizes (at x0) ---", flush=True)
    pred_raw0 = forward(x0)
    step_b1, step_noise = 0.03, 0.06
    if STEP_B1_OVERRIDE is not None and STEP_NOISE_OVERRIDE is not None:
        step_b1, step_noise = float(STEP_B1_OVERRIDE), float(STEP_NOISE_OVERRIDE)
        print(f"  step sizes OVERRIDDEN via env: step_b1={step_b1} step_noise={step_noise} "
             f"-- skipping pilot search", flush=True)
        trial_list = []
    else:
        trial_list = [(0.1, 0.2), (0.05, 0.1), (0.03, 0.06), (0.015, 0.03), (0.007, 0.015),
                     (0.003, 0.007)]
    for trial_step_b1, trial_step_noise in trial_list:
        key, subkey = jax.random.split(key)
        accs = []
        lb1, ln = log_b1_0, log_noise_0
        for _ in range(40):
            subkey, k1, k2, k3 = jax.random.split(subkey, 4)
            plb1 = lb1 + trial_step_b1 * jax.random.normal(k1, dtype=jnp.float64)
            pln = ln + trial_step_noise * jax.random.normal(k2, dtype=jnp.float64)
            lp_cur = log_prior_params(lb1, ln) + log_lik_from_pred(pred_raw0, jnp.exp(lb1), jnp.exp(ln))
            lp_prop = log_prior_params(plb1, pln) + log_lik_from_pred(pred_raw0, jnp.exp(plb1), jnp.exp(pln))
            acc = jnp.log(jax.random.uniform(k3)) < jnp.minimum(0.0, lp_prop - lp_cur)
            accs.append(float(acc))
            if acc:
                lb1, ln = plb1, pln
        acc_rate = onp.mean(accs)
        print(f"    trial step_b1={trial_step_b1:.3f} step_noise={trial_step_noise:.3f} "
             f"accept={acc_rate:.3f}", flush=True)
        if 0.2 <= acc_rate <= 0.6:
            step_b1, step_noise = trial_step_b1, trial_step_noise
            break
        step_b1, step_noise = trial_step_b1, trial_step_noise
    print(f"  chose step_b1={step_b1:.4f} step_noise={step_noise:.4f}", flush=True)

    print(f"\n--- full Gibbs chain, {N_SWEEPS} sweeps ---", flush=True)

    def sweep(carry, key_sweep):
        delta_ini, b1, noise_std, log_b1, log_noise = carry
        key_field, key_b1, key_noise, key_accept = jax.random.split(key_sweep, 4)

        log_post_field_fn = make_field_log_post(b1, noise_std)
        delta_ini, acc_field, _ = leapfrog_hmc_step(key_field, delta_ini, log_post_field_fn,
                                                    step_field, N_LEAP_FIELD)

        pred_raw = forward(delta_ini)

        prop_log_b1 = log_b1 + step_b1 * jax.random.normal(key_b1, dtype=jnp.float64)
        prop_log_noise = log_noise + step_noise * jax.random.normal(key_noise, dtype=jnp.float64)
        prop_b1 = jnp.exp(prop_log_b1)
        prop_noise = jnp.exp(prop_log_noise)

        lp_cur = log_prior_params(log_b1, log_noise) + log_lik_from_pred(pred_raw, b1, noise_std)
        lp_prop = log_prior_params(prop_log_b1, prop_log_noise) + log_lik_from_pred(pred_raw, prop_b1, prop_noise)
        log_accept = jnp.minimum(0.0, lp_prop - lp_cur)
        accept_param = jnp.log(jax.random.uniform(key_accept)) < log_accept
        log_b1 = jnp.where(accept_param, prop_log_b1, log_b1)
        log_noise = jnp.where(accept_param, prop_log_noise, log_noise)
        b1 = jnp.exp(log_b1)
        noise_std = jnp.exp(log_noise)

        logp_total = log_prior_field(delta_ini) + log_prior_params(log_b1, log_noise) + \
            log_lik_from_pred(pred_raw, b1, noise_std)

        new_carry = (delta_ini, b1, noise_std, log_b1, log_noise)
        return new_carry, (b1, noise_std, acc_field, accept_param, logp_total)

    keys = jax.random.split(key, N_SWEEPS)
    log_b1_0j = jnp.array(log_b1_0, dtype=jnp.float64)
    log_noise_0j = jnp.array(log_noise_0, dtype=jnp.float64)
    carry0 = (x0, jnp.exp(log_b1_0j), jnp.exp(log_noise_0j), log_b1_0j, log_noise_0j)

    # Chain over the field is NOT stacked in memory (only params + scalars are) -- avoids the
    # already-known RES=128 OOM mechanism (stacking a (n_iters,res,res,res) trajectory). Instead,
    # a running SUM of the field is accumulated once per outer block (thinned to one sample every
    # N_BLOCK sweeps) for every block at or past the burn-in point, giving a genuine post-burn-in
    # posterior-MEAN field at the end -- not just the chain's own final single state.
    N_BLOCK = 50
    n_blocks = N_SWEEPS // N_BLOCK
    assert n_blocks * N_BLOCK == N_SWEEPS
    n0_block = int(BURN_FRAC * n_blocks)

    def block_fn(carry, block_inputs):
        keys_block, block_idx = block_inputs
        (delta_ini, b1, noise_std, log_b1, log_noise), field_sum, n_samples = carry
        (delta_ini, b1, noise_std, log_b1, log_noise), (b1_tr, noise_tr, acc_f_tr, acc_p_tr, logp_tr) = \
            jax.lax.scan(sweep, (delta_ini, b1, noise_std, log_b1, log_noise), keys_block)
        past_burn = block_idx >= n0_block
        field_sum = field_sum + jnp.where(past_burn, delta_ini, 0.0)
        n_samples = n_samples + jnp.where(past_burn, 1, 0)
        new_carry = ((delta_ini, b1, noise_std, log_b1, log_noise), field_sum, n_samples)
        return new_carry, (b1_tr, noise_tr, acc_f_tr, acc_p_tr, logp_tr)

    keys_blocked = keys.reshape(n_blocks, N_BLOCK, 2)
    block_indices = jnp.arange(n_blocks)
    full_carry0 = (carry0, jnp.zeros((RES, RES, RES), dtype=jnp.float64), jnp.array(0))
    t1 = time.time()
    final_carry, (b1_tr, noise_tr, acc_f_tr, acc_p_tr, logp_tr) = \
        jax.lax.scan(block_fn, full_carry0, (keys_blocked, block_indices))
    jax.block_until_ready(final_carry)
    wall = time.time() - t1
    print(f"chain done, wall={wall:.1f}s", flush=True)

    (final_state, field_sum, n_field_samples) = final_carry
    n_field_samples = int(n_field_samples)
    print(f"posterior-mean field averaged over {n_field_samples} thinned post-burn-in samples "
         f"(one every {N_BLOCK} sweeps)", flush=True)

    b1_flat = onp.asarray(b1_tr).reshape(-1)
    noise_flat = onp.asarray(noise_tr).reshape(-1)
    acc_f_flat = onp.asarray(acc_f_tr).reshape(-1)
    acc_p_flat = onp.asarray(acc_p_tr).reshape(-1)
    logp_flat = onp.asarray(logp_tr).reshape(-1)
    print(f"accept_rate field={acc_f_flat.mean():.3f}  params={acc_p_flat.mean():.3f}", flush=True)
    print(f"logp[0,burn,-1]=({logp_flat[0]:.1f},{logp_flat[int(BURN_FRAC*N_SWEEPS)]:.1f},"
         f"{logp_flat[-1]:.1f})", flush=True)

    n0 = int(BURN_FRAC * N_SWEEPS)
    b1_post = b1_flat[n0:]
    noise_post = noise_flat[n0:]
    print(f"\nb1 posterior: mean={b1_post.mean():.4f} std={b1_post.std():.4f} "
         f"(prior mean {B1_CEILING:.4f})", flush=True)
    print(f"noise_std posterior: mean={noise_post.mean():.4f} std={noise_post.std():.4f} "
         f"(prior mean {NOISE_MEASURED:.4f})", flush=True)

    post_mean_field = field_sum / n_field_samples

    k_c, P_true, _ = power_spectrum(onp.asarray(delta_true), BOXSIZE, n_bins=12)
    _, P_post, _ = power_spectrum(onp.asarray(post_mean_field), BOXSIZE, n_bins=12)
    _, r_final, _ = cross_correlation_coefficient(onp.asarray(post_mean_field),
                                                   onp.asarray(delta_true), BOXSIZE, n_bins=12)

    b1_final = float(b1_flat[-1])
    matter_pred = onp.asarray(forward(post_mean_field))
    matter_true = delta_matter_true
    k_late, P_late_true, _ = power_spectrum(matter_true, BOXSIZE, n_bins=12)
    _, P_late_pred, _ = power_spectrum(matter_pred, BOXSIZE, n_bins=12)
    _, r_late, _ = cross_correlation_coefficient(matter_pred, matter_true, BOXSIZE, n_bins=12)

    print(f"\nIC-level r(k): {r_final}", flush=True)
    print(f"late-time r(k): {r_late}", flush=True)

    result = dict(res=RES, boxsize=BOXSIZE, n_sweeps=N_SWEEPS, step_field=step_field,
                 step_b1=step_b1, step_noise=step_noise, acc_field=float(acc_f_flat.mean()),
                 acc_param=float(acc_p_flat.mean()), wall_time=wall,
                 b1_chain=b1_flat.tolist(), noise_chain=noise_flat.tolist(),
                 logp_chain=logp_flat.tolist(), b1_mean=float(b1_post.mean()),
                 b1_std=float(b1_post.std()), noise_mean=float(noise_post.mean()),
                 noise_std_of_posterior=float(noise_post.std()),
                 k_centers=k_c.tolist(), P_true=P_true.tolist(), P_postmean=P_post.tolist(),
                 r_k_final=r_final.tolist(), k_late=k_late.tolist(), r_late=r_late.tolist(),
                 P_late_true=P_late_true.tolist(), P_late_pred=P_late_pred.tolist())
    with open(RESULTS_DIR / f"abacus_joint_param_posterior{_SUFFIX}.json", "w") as f:
        json.dump(result, f, indent=2)

    onp.savez(CACHE_DIR / f"joint_param_posterior_chain{_SUFFIX}.npz",
             b1_chain=b1_flat.astype(onp.float32), noise_chain=noise_flat.astype(onp.float32),
             logp_chain=logp_flat.astype(onp.float32),
             post_mean_field=onp.asarray(post_mean_field).astype(onp.float32),
             delta_true=onp.asarray(delta_true).astype(onp.float32),
             matter_true=matter_true.astype(onp.float32), matter_pred=matter_pred.astype(onp.float32))

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
