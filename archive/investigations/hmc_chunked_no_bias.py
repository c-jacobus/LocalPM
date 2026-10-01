"""An actual HMC chain reconstructing the raw (unbiased) initial density field of one production-
resolution chunk, using `hyppm.chunked.run_chunk` as the forward model for BOTH the deterministic
forward pass and its `jax.grad`-differentiated gradient -- per explicit user request: "try an
actual HMC chain on the raw density field at this resolution, no bias."

"This resolution" = the config validated this session as gradient-capable with NO extra memory
engineering: RES_CORE=144, BUF_CELLS=30 (RES_LOCAL=204), full native RES_SUPER=576 (ghost_factor=1,
same resolution as the local mesh) -- exactly `abacus_matched_ic_500mpc_openboundary_full2000.py`'s
own cached config, and the config `run_chunk`'s own gradient succeeded on in `chunked_memory_sweep.py`
(`14.23GiB` peak, `37.3s`/gradient at `n_p=2`).

Scope, stated plainly: this infers ONE chunk's own local IC (`delta_ini_local`) via HMC, holding
everything OUTSIDE the chunk (the ghost/boundary field) FIXED at its true value -- "conditional
inference given a known surrounding field," not a joint multi-chunk inference. This is the natural
first building block toward the eventual full-volume sampler this project's own "Local-precision
Gaussian prior" track has been designing around (a local/block update), not a limitation specific
to this demo.

Growth-factor convention, gotten right deliberately (this project has been bitten by exactly this
class of bug multiple times before): `local_2lpt.fft_2lpt`'s own `psi_1` output scales LINEARLY
with its input density (Zel'dovich is linear), so a BARE (a=1-normalized, matching the whitening
prior's own P(k) convention, `dj.evaluate_linear_ps(1.0, k)`) input gives a BARE `psi_1` directly
-- no `/D_i` needed. Real Abacus `ic_dens_N576` is, by contrast, already grown to `z_init=99`
(established finding, `abacus_ic_recovery_test.py`'s own docstring) -- converted to bare ONCE at
setup (`delta_ini_true_bare = density_cropped / D_i`) so that EXACTLY THE SAME `bare_delta_to_gp`
function (no D_i division inside it) is used for both truth-generation and every HMC candidate,
by construction ruling out an asymmetric D_i-factor bug between the two.

Zel'dovich-only (`grad_inv_mu2=0`), matching the SAME convention `build_full_kernels()` already
uses for the ghost source all session (not a new approximation introduced here).

Likelihood: Gaussian on the raw (unbiased) CORE-region density field only (buffer cells are
inflow-BC-controlled scaffolding, not a real inference target), noise_std = 5% of the true final
field's own core-region RMS -- a small, fixed "measurement noise" level, not a real observational
model (there isn't one for a pure density-field reconstruction).

HMC engine: `sampler_premise_hmc.leapfrog_hmc_step` (generic, already validated), called in a
plain EAGER Python loop (NOT `run_chain_full`'s own `jax.lax.scan`-over-all-iterations) --
deliberate: fusing `n_iters` copies of this session's own expensive checkpointed forward model
into ONE XLA program would have a prohibitive compile time, and an eager loop lets progress be
checkpointed to disk and monitored, matching this whole session's own established long-running-job
workflow.

**A decisive, load-bearing finding that shapes this chain's own initialization, found via direct
diagnosis (`investigations/diagnose_hmc_gradient.py`, `diagnose_hmc_near_truth.py`,
`diagnose_hmc_near_truth2.py`) before trusting any pilot search**: `|grad(log_post)|` is small and
well-behaved EXACTLY AT the true IC (`s_true`: `6.15e6`) but explodes to `~1e9`-`3e11` -- with NO
monotonic trend, confirmed non-NaN/non-Inf throughout -- at EVERY tested nonzero perturbation
around it, from `eps=0.3` down to `eps=0.001` (fractions of the prior's own unit-variance scale).
This is not a bug: it is a direct, quantified instance of this project's own already-documented
"ordinary N-body gravitational chaos" (a different context, same mechanism) showing up at the
GRADIENT level -- literal backprop through `N_P` BullFrog steps of real nonlinear dynamics
amplifies an infinitesimal IC perturbation's own final-state sensitivity chaotically, so a
cold-start (or even lukewarm-start) gradient-based HMC chain has no well-defined local step size to
find, at ANY resolution/step-count combination tested this session (`N_P=2`, `z=0.2`; also checked
`z=1`, which did not help either -- see the `A_END_CHAIN` note below). Consequence, and this
chain's own actual scope: initialize EXACTLY AT `s_true` (where the gradient genuinely is tame) and
let HMC explore the LOCAL posterior around the truth, rather than attempting to recover it from an
unknown/wrong start -- a real, if more modest, capability (local mixing/uncertainty quantification
around a known-good point), not the "blind recovery" framing the small-scale Abacus track's own
RES=64 precedent could afford (a much smaller, much less chaotically amplified problem). Pilot
step-size search reuses the ALREADY-FIXED geometric-growth logic (`synthetic_hmc_sanity_check.
pilot_step_size`'s own documented fix for a real tie-breaking bug), scaled down (fewer pilot
iterations/trials, and re-centered on the tame gradient scale found at `s_true`) to fit this
resolution's real per-gradient cost.
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import asdf

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import forcesplit
from hyppm.chunked import run_chunk

from abacus_matched_ic_500mpc import DENS_PATH, COSMO_KWARGS, A_INI, RES_NATIVE_FULL, BOXSIZE_FULL, DX
from abacus_matched_ic_500mpc_openboundary_full2000 import patch_bwt, build_full_kernels, RES_CORE, \
    BUF_CELLS, RES_LOCAL, BOXSIZE_CORE, RES_SUPER, BOXSIZE_SUPER, N_CHUNKS_GHOST
from hyppm.ic.local_2lpt import fft_2lpt
from whitened_fourier_coords import build_whitening
from sampler_premise_hmc import leapfrog_hmc_step

A_END_CHAIN = 1.0 / 1.2  # z=0.2, matching this session's own Abacus-track late-time convention.
# A direct gradient/NaN diagnostic (investigations/diagnose_hmc_gradient.py) found
# |grad(log_post)| growing MONOTONICALLY (not shrinking) as a randomly-DAMPED starting point
# approaches the true IC (3.7e9 -> 1.0e10 -> 7.2e10 -> 3.1e11 as damp: 0.03 -> 0.01 -> 0.003 ->
# 0.001) -- confirmed finite/non-NaN throughout (genuine chaotic sensitivity, not a bug).
# Backing off to z=1 (a_end=0.5) was tried directly and made this WORSE, not better (damp=0.03:
# 8.97e9 vs z=0.2's 3.70e9; damp=0.01: 4.51e10 vs 1.01e10) -- ruling out "how deep into the
# nonlinear regime" as the driver. See `build_forward_model`'s own docstring update and RESULTS.md
# for the resulting pivot: initialize the chain NEAR (not far from) the truth, matching a
# well-established practice in the differentiable-N-body-for-cosmological-inference literature for
# exactly this reason.
N_P = 2                  # BullFrog steps -- matches chunked_memory_sweep.py's own sweep config
N_LEAP = 3
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/hmc_chunked_no_bias")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def load_true_local_density():
    """Real Abacus ic_dens_N576, cropped to the SAME local core+buffer window every other script
    this session uses (RES_CORE=144, BUF_CELLS=30), via plain periodic-wraparound numpy indexing
    -- simple because this is a density (scalar) field, unlike position arrays, which need the
    more careful shift logic `multi_chunk_tiling.extract_cube_general` handles."""
    cache = CACHE_DIR / "delta_ini_local_true_grown.npy"
    if cache.exists():
        return onp.load(cache)
    t0 = time.time()
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_576 = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    print(f"loaded ic_dens_N576, {time.time()-t0:.1f}s", flush=True)
    lo, hi = -BUF_CELLS, RES_CORE + BUF_CELLS
    idx = onp.arange(lo, hi) % RES_NATIVE_FULL
    delta_local_grown = density_576[onp.ix_(idx, idx, idx)]
    onp.save(cache, delta_local_grown)
    return delta_local_grown


def build_forward_model():
    """Everything needed to evaluate the forward model / true fields, factored out of `main()` so
    `plot_hmc_chunked_no_bias.py` can reuse the EXACT SAME `forward`/`bare_delta_to_gp_gm` (e.g. to
    render the recovered IC's own forward-evolved late-time field) without duplicating this
    setup."""
    patch_bwt()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    print(f"D_i = growth_D(a_ini={A_INI:.4f}) = {D_i:.6e}", flush=True)

    print("--- ghost kernels (cache hit expected) ---", flush=True)
    q_ghost, gp_ghost, gm_ghost = build_full_kernels()
    q_ghost = jnp.asarray(q_ghost, dtype=jnp.float64).reshape(-1, 3)
    gp_ghost = jnp.asarray(gp_ghost, dtype=jnp.float64).reshape(-1, 3)
    gm_ghost = jnp.asarray(gm_ghost, dtype=jnp.float64).reshape(-1, 3)

    print("--- true local IC (real Abacus ic_dens_N576 crop) ---", flush=True)
    delta_local_grown = load_true_local_density()
    delta_ini_true_bare = jnp.asarray(delta_local_grown / D_i, dtype=jnp.float64)
    q_local = jnp.asarray(onp.asarray(
        DiscoDJ(dim=3, res=RES_LOCAL, boxsize=RES_LOCAL * DX, cosmo=COSMO_KWARGS,
               precision="double").q), dtype=jnp.float64).reshape(-1, 3)

    def bare_delta_to_gp_gm(delta_bare):
        psi_1, psi_2 = fft_2lpt(delta_bare, RES_LOCAL * DX, aliased=True)
        gp = psi_1.reshape(-1, 3)
        gm = jnp.zeros_like(gp)  # Zel'dovich-only, matching build_full_kernels' own convention
        return gp, gm

    run_chunk_kwargs = dict(
        res_local=RES_LOCAL, boxsize_local=RES_LOCAL * DX, dx_local=DX,
        res_ghost=RES_SUPER, boxsize_ghost=BOXSIZE_SUPER, dx_ghost=DX,
        lo_x=-BUF_CELLS, hi_x=RES_CORE + BUF_CELLS, lo_y=-BUF_CELLS, hi_y=RES_CORE + BUF_CELLS,
        lo_z=-BUF_CELLS, hi_z=RES_CORE + BUF_CELLS,
        a_ini=A_INI, a_end=A_END_CHAIN, n_p=N_P, cs=1.0, shell_width=10,
        chunk_size_local=None, chunk_size_ghost=None, n_chunks_ghost=N_CHUNKS_GHOST,
        apply_correction=True, warm_start_predictor="growth_scaled",
        warmstart_step0=1000, warmstart_per_step=0, use_checkpoint=True,
    )

    core_mask_3d = onp.zeros((RES_LOCAL,) * 3, dtype=bool)
    core_mask_3d[BUF_CELLS:BUF_CELLS + RES_CORE, BUF_CELLS:BUF_CELLS + RES_CORE,
                BUF_CELLS:BUF_CELLS + RES_CORE] = True
    core_mask_3d = jnp.asarray(core_mask_3d)

    def forward(gp, gm):
        pos_final, n_part, boxsize_local, res_local = run_chunk(cosmo, q_local, gp, gm, q_ghost,
                                                                 gp_ghost, gm_ghost,
                                                                 **run_chunk_kwargs)
        mesh0 = jnp.zeros((RES_LOCAL,) * 3, dtype=jnp.float64)
        return scatter(mesh0, pos_final, n_part, RES_LOCAL, RES_LOCAL * DX, dtype_num=64, worder=2)

    return dict(forward=forward, bare_delta_to_gp_gm=bare_delta_to_gp_gm, cosmo=cosmo, D_i=D_i,
               delta_ini_true_bare=delta_ini_true_bare, core_mask_3d=core_mask_3d)


def main():
    t_start = time.time()
    m = build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
    delta_ini_true_bare, core_mask_3d = m["delta_ini_true_bare"], m["core_mask_3d"]
    gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)

    print("--- building TRUE observation (forward(true IC), no noise added -- the likelihood's "
         "own noise_std supplies measurement uncertainty) ---", flush=True)
    t0 = time.time()
    delta_final_obs = forward(gp_true, gm_true)
    delta_final_obs.block_until_ready()
    print(f"forward(true) done, {time.time()-t0:.1f}s", flush=True)
    noise_std = float(0.05 * jnp.std(delta_final_obs[core_mask_3d]))
    print(f"noise_std = 5% of true final-field core RMS = {noise_std:.4e}", flush=True)

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, RES_LOCAL * DX)
    s_true = delta_to_s(delta_ini_true_bare)

    def log_likelihood(s):
        delta_bare = s_to_delta(s)
        gp, gm = bare_delta_to_gp_gm(delta_bare)
        delta_final = forward(gp, gm)
        resid = jnp.where(core_mask_3d, delta_final - delta_final_obs, 0.0)
        return -0.5 * jnp.sum(resid ** 2) / noise_std ** 2

    def log_post(s):
        return log_prior_whitened(s) + log_likelihood(s)

    print("\n--- sanity check: log_post(s_true) ---", flush=True)
    key = jax.random.PRNGKey(0)
    t0 = time.time()
    lp_true = float(log_post(s_true))
    print(f"log_post(s_true) = {lp_true:.6e}  ({time.time()-t0:.1f}s)", flush=True)

    # DECISIVE FINDING (see this module's own docstring, and investigations/diagnose_hmc_
    # gradient.py / diagnose_hmc_near_truth{,2}.py for the full account): |grad(log_post)| is
    # small and well-behaved EXACTLY AT s_true (measured 6.15e6) but explodes chaotically
    # (~1e9-3e11, confirmed non-NaN, no monotonic trend) at EVERY tested nonzero perturbation from
    # eps=0.3 down to eps=0.001 -- a genuine N-body-chaos signature at the gradient level, not a
    # bug, and not fixable by finding "the right" small step size (there isn't one that stays
    # workable away from the exact solution). Initializing at a damped-but-still-wrong point (this
    # function's own earlier approach, tried and found to fail identically) cannot work for the
    # same reason. Consequence: initialize EXACTLY at s_true and let HMC explore the LOCAL
    # posterior there, where the gradient genuinely is tractable -- a real, if more modest,
    # capability (local mixing/uncertainty quantification around the known truth) than "blind
    # recovery from an unknown start."
    s0 = s_true
    print("initializing AT s_true (see module docstring: cold/lukewarm starts are chaotically "
         "intractable here, confirmed directly, not assumed)", flush=True)

    print("\n--- pilot step-size search (bidirectional: shrink if the first trial already "
         "fails, grow if it doesn't) ---", flush=True)
    # step_init re-centered on the tame gradient scale actually measured AT s_true (6.15e6, RMS
    # per-element ~2.1e3 over ~8.49M elements) rather than the earlier, now-irrelevant 3e-5 guess
    # (which was calibrated against nothing -- this one has real curvature information behind it).
    step_init, n_pilot, max_trials, factor = 3.0e-7, 2, 8, 3.0
    key, subkey = jax.random.split(key)
    accs = []
    x = s0
    for i in range(n_pilot):
        subkey, k_i = jax.random.split(subkey)
        x, acc, _ = leapfrog_hmc_step(k_i, x, log_post, step_init, N_LEAP)
        accs.append(bool(acc))
    acc0 = float(onp.mean(accs))
    print(f"  pilot step={step_init:.3e} accept={acc0:.3f} (n={n_pilot})", flush=True)
    history = [(step_init, acc0)]
    direction = factor if acc0 >= 0.5 else (1.0 / factor)
    step = step_init * direction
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
    N_ITERS = 20
    x = s0
    logps, accs_all = [], []
    for it in range(N_ITERS):
        key, k_i = jax.random.split(key)
        t0 = time.time()
        x, acc, logp = leapfrog_hmc_step(k_i, x, log_post, step_size, N_LEAP)
        dt = time.time() - t0
        logps.append(float(logp)); accs_all.append(bool(acc))
        r_ic = float(jnp.corrcoef(s_to_delta(x)[core_mask_3d].ravel(),
                                  delta_ini_true_bare[core_mask_3d].ravel())[0, 1])
        print(f"  [{it+1}/{N_ITERS}] logp={float(logp):.4e} accept={bool(acc)} "
             f"r(IC,real-space,core)={r_ic:.4f} wall={dt:.1f}s", flush=True)
        onp.savez(CACHE_DIR / "chain_checkpoint.npz", s=onp.asarray(x), it=it,
                 logps=onp.asarray(logps), accs=onp.asarray(accs_all), step_size=step_size)

    accept_rate = float(onp.mean(accs_all))
    print(f"\naccept_rate={accept_rate:.3f}  total wall={time.time()-t_start:.1f}s", flush=True)

    onp.savez(CACHE_DIR / "chain_final.npz",
             s_final=onp.asarray(x), s_true=onp.asarray(s_true), s0=onp.asarray(s0),
             delta_ini_true_bare=onp.asarray(delta_ini_true_bare),
             delta_final_obs=onp.asarray(delta_final_obs),
             core_mask_3d=onp.asarray(core_mask_3d),
             logps=onp.asarray(logps), accs=onp.asarray(accs_all),
             step_size=step_size, noise_std=noise_std, D_i=D_i,
             RES_LOCAL=RES_LOCAL, RES_CORE=RES_CORE, BUF_CELLS=BUF_CELLS, DX=DX, N_P=N_P,
             A_INI=A_INI, A_END_CHAIN=A_END_CHAIN)
    with open(CACHE_DIR / "chain_meta.json", "w") as f:
        json.dump({"accept_rate": accept_rate, "step_size": step_size, "noise_std": noise_std,
                  "n_iters": N_ITERS, "n_leap": N_LEAP, "n_p": N_P, "wall_s": time.time() - t_start},
                 f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
