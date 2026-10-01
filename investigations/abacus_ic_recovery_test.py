"""Preparation for field-level inference on Abacus ICs: the smallest well-scoped recovery test
that uses a REAL Abacus initial-density realization (not a toy Gaussian draw) with the EXISTING
Task B sampler infrastructure (`sampler_premise_forward`/`_posterior`/`_hmc.py`) -- deliberately
WITHOUT a bias/galaxy layer yet (none exists in this project: `sampler_premise_posterior.
make_log_posterior`'s own likelihood is a plain Gaussian directly on the raw final density field).
This is intentionally the SMALLER of the two upgrades identified as needed before the real "joint
field + bias inference on an Abacus galaxy mock" goal -- verify field recovery alone first, per
this project's own incremental "verify small before scaling up" culture.

Two changes from the existing `sampler_premise_run_v3_res64.py`-style harness:
1. `delta_true` is a REAL cutout of Abacus's own `ic_dens_N576` (already used and validated to
   machine precision against Abacus's own `ic_disp` earlier this session), downsampled 576->RES
   via the SAME exact Fourier-domain truncation already validated in
   `abacus_chunked_highres_compare.py` (a real `(n1/n2)^3` normalization bug was caught and fixed
   there before trusting it) -- lossless within this test's own low-RES band, and (critically)
   still exactly PERIODIC at BOXSIZE=2000 (the box's own true size), unlike a real-space spatial
   crop, which would need open-boundary handling this test deliberately avoids for now.
2. `sampler_premise_forward.py`'s own module-level `COSMO_KWARGS`/`Z_INIT`/`A_INI` are monkey-
   patched to Abacus's REAL cosmology/z_init=99 BEFORE the first call to `get_forward` (its own
   `functools.lru_cache` means whatever module state is active at the FIRST call is what gets
   cached) -- verified safe by the same reasoning already used for `buffer_width_test`'s globals
   this session: every reference inside `_build_forward`/`make_log_prior`/`build_p_target_grid` is
   a bare module-level name, resolved in the DEFINING module's own namespace at call time.

Growth-scaling note (same caveat as `abacus_chunked_highres_compare.py`): `ic_dens` is already
time-evolved to Abacus's own z_init=99 -- feeding it through `local_2lpt.fft_2lpt` gives an
ALREADY-PHYSICAL `psi_1` needing no further D(a) scaling, but `sampler_premise_forward.forward`'s
own internal `psi_2lpt(D_i, E_i, ...)` call ALWAYS multiplies by `D_i=growth_D(cosmo,A_INI)`. Not
an issue here specifically: `forward` calls `fft_2lpt` on `delta_ini` ITSELF (the SAMPLER's
current state, drawn fresh each HMC step from the prior / proposed by leapfrog), not on a fixed
external psi_1 -- so as long as `delta_true` is expressed in the SAME "bare density at a_ini"
convention the prior/forward model expects throughout (i.e., Abacus's real ic_dens IS already
exactly that, at a_ini=1/100), no extra rescaling is needed here at all (unlike the earlier chunked
comparison, which had to inject an externally-precomputed psi_1). This is verified directly below
by checking `forward(delta_true)`'s own summary statistics look sane before trusting the chain.
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import asdf

from hyppm.inference import sampler_premise_forward as spf
from hyppm.inference.sampler_premise_posterior import make_log_posterior
from sampler_premise_hmc import run_chain_full
from abacus_chunked_highres_compare import fourier_downsample
from hyppm import forcesplit
from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DENS_PATH = ("/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/"
            "AbacusSummit_base_c000_ph000/ic_dens_N576.asdf")

# Abacus's own real cosmology (re-confirmed from the header directly this session, not carried
# from stale memory -- same values used throughout this session's Abacus track).
H0 = 67.36
OMEGA_B_PHYS = 0.02237
OMEGA_CDM_PHYS = 0.12
OMEGA_NCDM_PHYS = 0.0006442
N_S = 0.9649
SIGMA8 = 0.8079
H = H0 / 100.0
ABACUS_COSMO_KWARGS = dict(Omega_c=(OMEGA_CDM_PHYS + OMEGA_NCDM_PHYS) / H ** 2,
                          Omega_b=OMEGA_B_PHYS / H ** 2, h=H, n_s=N_S, sigma8=SIGMA8)
ABACUS_Z_INIT = 99.0
ABACUS_A_INI = 1.0 / (1.0 + ABACUS_Z_INIT)
ABACUS_Z_END = 0.2  # matches the real Abacus snapshot every "late-time" comparison uses
ABACUS_A_END = 1.0 / (1.0 + ABACUS_Z_END)

RES = 64
BOXSIZE = 2000.0  # Abacus's own real, exactly-periodic box -- NOT a spatial crop
N_P = 4
N_LEAP = 3
N_ITERS = 300
BURN_FRAC = 0.2
NOISE_FRAC = 0.3
SEED = 0


def patch_abacus_cosmology(patch_a_end=True):
    """Monkey-patch sampler_premise_forward's module globals to Abacus's real cosmology/z_init,
    BEFORE the first (cached) call to get_forward. Safe for `sampler_premise_forward`'s OWN
    module: every reference inside `_build_forward` is a bare name resolved in ITS OWN namespace
    at call time (verified directly, matching the same pattern already used and confirmed safe
    for buffer_width_test's globals this session).

    **`patch_a_end` fixes a real, previously-uncaught bug (SMOOTHED_LPT_MESH.md sec 2.1)**:
    `sampler_premise_forward.A_END` was hardcoded to `1.0` (z=0) and never touched here, so every
    "late-time" comparison against Abacus's real z=0.2 field was comparing a z=0 PREDICTION against
    a z=0.2 TRUTH (`D(1.0)/D(1/1.2)=1.1121`, 11.2% uncorrected extra growth). Default `True` now
    patches `A_END` to `ABACUS_A_END` (z=0.2) too, so the prediction and the truth share an epoch.
    Callers that specifically want the OLD (buggy, z=0) behavior for a direct side-by-side
    comparison can pass `patch_a_end=False` -- not the default, since evolving the reference
    forward instead of fixing the prediction was explicitly rejected as the wrong fix.

    NOTE (also from SMOOTHED_LPT_MESH.md sec 2.2, NOT fixed by this function): `sampler_premise_
    posterior.py` imports `COSMO_KWARGS` BY VALUE at its own module top level
    (`from sampler_premise_forward import get_forward, COSMO_KWARGS`), so `make_log_prior`/
    `build_p_target_grid` still see the DEFAULT cosmology regardless of what this function patches
    -- fixed separately, at the `sampler_premise_posterior.py` call sites themselves (see that
    module's own updated docstring)."""
    assert not spf._build_forward.cache_info().currsize, \
        "get_forward already called with the OLD cosmology -- patch must happen before ANY call"
    spf.COSMO_KWARGS = ABACUS_COSMO_KWARGS
    spf.Z_INIT = ABACUS_Z_INIT
    spf.A_INI = ABACUS_A_INI
    if patch_a_end:
        spf.A_END = ABACUS_A_END
    print(f"patched: COSMO_KWARGS={spf.COSMO_KWARGS}  Z_INIT={spf.Z_INIT}  A_INI={spf.A_INI:.6f}  "
         f"A_END={spf.A_END:.6f} (z={1.0 / spf.A_END - 1:.3f})", flush=True)


def build_delta_true(res, cosmo):
    """Abacus's real `ic_dens` is already time-evolved to THEIR z_init=99 -- but
    `sampler_premise_forward.forward`'s own convention (inherited from `driver.initial_state`)
    expects `delta_ini` to be the BARE, unit-growth (a=1-normalized) density, since it internally
    multiplies by `D_i=growth_D(cosmo,A_INI)` itself (`x0 = q + psi_2lpt(D_i,E_i,gp,gm)`, `gp`
    computed from `fft_2lpt(delta_ini)`, LINEAR in delta_ini). Dividing by `D_i` here exactly
    cancels that internal multiplication, recovering Abacus's own already-physical field as the
    NET input to the dynamics -- the same rescaling `abacus_chunked_highres_compare.py` applied to
    `psi_1` directly; here it's applied one linear step earlier, to `delta_ini` itself, with an
    IDENTICAL effect since `fft_2lpt` is linear. Caught directly, not assumed: without this,
    `log_prior(delta_true)` came out at `-21` instead of the expected `~-0.5*res^3` -- delta_true's
    own realized power was ~6000x too small relative to what the (a=1-normalized) prior assumes."""
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_576 = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    delta_ic = fourier_downsample(density_576, res)
    D_i = float(forcesplit.growth_D(cosmo, spf.A_INI))
    delta_true = delta_ic / D_i
    print(f"delta_true (Abacus real ic_dens, downsampled 576->{res}, rescaled by 1/D(a_ini={spf.A_INI:.4f})"
         f"=1/{D_i:.6e}): mean={delta_true.mean():.3e} std={delta_true.std():.4f} "
         f"(raw ic_dens std={delta_ic.std():.4f})", flush=True)
    return jnp.asarray(delta_true)


def pilot_step_size(log_post, x0, key, candidates, target=(0.5, 0.9), n_pilot=10):
    best = None
    for step in candidates:
        xs, accs, _ = run_chain_full(key, x0, log_post, step, N_LEAP, n_pilot)
        acc = float(jnp.mean(accs.astype(jnp.float64)))
        print(f"    pilot step={step:.2e} accept={acc:.3f}", flush=True)
        dist = 0.0 if target[0] <= acc <= target[1] else min(abs(acc - target[0]), abs(acc - target[1]))
        if best is None or dist < best[0]:
            best = (dist, step, acc)
    print(f"  pilot chose step={best[1]:.2e} (accept~{best[2]:.3f})", flush=True)
    return best[1]


def main():
    t0 = time.time()
    print("=== Abacus IC recovery test: real ic_dens, real cosmology, no bias layer yet ===",
         flush=True)

    patch_abacus_cosmology()

    from discodj import DiscoDJ
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=ABACUS_COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    delta_true = build_delta_true(RES, cosmo)
    forward = spf.get_forward(RES, BOXSIZE, N_P)
    print(f"forward model built, {time.time()-t0:.1f}s", flush=True)

    data_clean = forward(delta_true)
    data_clean.block_until_ready()
    noise_std = NOISE_FRAC * float(jnp.std(data_clean))
    key = jax.random.PRNGKey(SEED)
    key, k_noise = jax.random.split(key)
    data = data_clean + noise_std * jax.random.normal(k_noise, data_clean.shape, dtype=jnp.float64)
    print(f"data_clean: mean={float(jnp.mean(data_clean)):.4f} std={float(jnp.std(data_clean)):.4f}  "
         f"noise_std={noise_std:.4e}, {time.time()-t0:.1f}s", flush=True)

    log_post, log_prior, log_lik, _ = make_log_posterior(RES, BOXSIZE, N_P, data, noise_std)
    x0 = delta_true  # init-at-truth, per this project's own established Task B convention
    print(f"log_post(truth)={float(log_post(x0)):.1f}  log_prior(truth)={float(log_prior(x0)):.1f}  "
         f"log_lik(truth)={float(log_lik(x0)):.1f}, {time.time()-t0:.1f}s", flush=True)

    print("\n--- pilot step-size tuning ---", flush=True)
    key, key_pilot = jax.random.split(key)
    step = pilot_step_size(log_post, x0, key_pilot, [3.0e-5, 1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3])

    print(f"\n--- full-field HMC chain, {N_ITERS} iters (init at truth) ---", flush=True)
    key, key_chain = jax.random.split(key)
    t1 = time.time()
    xs, accs, logps = run_chain_full(key_chain, x0, log_post, step, N_LEAP, N_ITERS)
    xs.block_until_ready()
    wall = time.time() - t1
    acc_rate = float(jnp.mean(accs.astype(jnp.float64)))
    print(f"accept_rate={acc_rate:.3f}  wall={wall:.1f}s  "
         f"logp[0,burn,-1]=({float(logps[0]):.1f},{float(logps[int(BURN_FRAC*N_ITERS)]):.1f},"
         f"{float(logps[-1]):.1f})", flush=True)

    # Recovery diagnostic: r(k)/P_ratio between the POST-BURNIN POSTERIOR MEAN and the true field
    # -- this project's own established "k-resolved, not a real-space scalar" rule (CLAUDE.md
    # Non-negotiables) applies here exactly as it does to the forward-model's own accuracy checks.
    n0 = int(BURN_FRAC * N_ITERS)
    post_mean = onp.asarray(xs[n0:]).mean(axis=0)
    k_c, P_true, _ = power_spectrum(onp.asarray(delta_true), BOXSIZE, n_bins=10)
    k_c2, P_post, _ = power_spectrum(post_mean, BOXSIZE, n_bins=10)
    _, r_k, _ = cross_correlation_coefficient(post_mean, onp.asarray(delta_true), BOXSIZE, n_bins=10)
    print(f"\n{'k':>10s} {'P_true':>12s} {'P_postmean':>12s} {'r(k)':>10s}", flush=True)
    for i in range(len(k_c)):
        print(f"{k_c[i]:10.4f} {P_true[i]:12.4e} {P_post[i]:12.4e} {r_k[i]:10.4f}", flush=True)

    result = dict(res=RES, boxsize=BOXSIZE, n_p=N_P, n_leap=N_LEAP, n_iters=N_ITERS,
                 noise_frac=NOISE_FRAC, noise_std=noise_std, step_size=step, accept_rate=acc_rate,
                 wall_time=wall, k_centers=k_c.tolist(), P_true=P_true.tolist(),
                 P_postmean=P_post.tolist(), r_k=r_k.tolist(),
                 logp_truth=float(log_post(x0)))
    with open(RESULTS_DIR / "abacus_ic_recovery_test.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
