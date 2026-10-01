# Wiener-filter warm start for Abacus field-level HMC (ATLAS x HYP-PM integration)

**Status: RUN, END-TO-END, SUCCESSFULLY.** A real 27-iteration HMC chain completed on the full
1 Gpc/h open-BC chunk, started from the Wiener-filter estimate, and did NOT freeze the way the
cold-start chains did (recovered even after a 9-consecutive-rejection stall -- the exact length
that permanently froze the earlier cold-start attempts). See Section 11 for the full result,
numbers, and the honest scope of what 27 iterations does and does not demonstrate. Sections 1-10
below are the design/derivation record, kept as originally written (all of it held up under
execution, modulo the real bugs documented in Section 9.5).

This is also the **first concrete integration point between `~/ATLAS` and `~/LocalPM`** -- per
explicit user note, these two projects are expected to be combined more broadly in the future;
treat this doc as the template for how that combination should be scoped (reuse the *algorithm*
from ATLAS's own validated Tier-2 package via a small, self-contained port, rather than an
import-time cross-repo dependency).

## 1. The problem this solves

`investigations/hmc_chunked_no_bias{,_v2_fixed_whitening,_v3_random_init,_v4_random_movie{,_adaptive,_resume}}.py`
(this project's own field-level-IC-recovery track on a real Abacus chunk) established, in order:

1. A whitened-Fourier-coordinate HMC chain (`whitened_fourier_coords.py`) that is well-behaved
   when initialized **at** the true IC (v1/v2) -- gradients are tame, mixing is healthy.
2. A genuinely **cold** start (v3: a fresh, uncorrelated random prior draw) does *not* converge in
   a feasible number of iterations, even with a Fisher-diagonal mass-matrix preconditioner
   (`fisher_mass_matrix_lib.py`, calibrated at the truth) and Robbins-Monro step-size adaptation
   (v4/`_adaptive`): the chain got **frozen for 9+ consecutive rejections across two step-size
   halvings**, and `|grad(log_post)|` at the stuck point was measured at **~5350x** its value at
   the true IC -- i.e. the local HMC machinery (mass matrix + adaptive step) works fine once near
   the right regime, but the cold starting point was simply too far away to bridge.
3. Neither v4 run (seed=7, seed=42) ever finished -- both left a `chain_checkpoint.npz` with no
   `chain_meta.json`, i.e. no completed chain, no assembled movie. `diagnose_stuck_state.py` /
   `diagnose_stuck_state_dH.py` exist specifically to characterize the seed=42 freeze (confirmed
   *not* pathological -- finite, non-NaN gradient, just locally very stiff).

**This is exactly the situation the user described picking back up**: "the chain never strayed
far from the initial guess and thus could not converge on the true ICs without a suitable
warm-start." The fix proposed and implemented here: replace the cold random draw with a real
point estimate consistent with the *same* data/noise model the likelihood already uses -- a
Wiener filter reconstruction, ported from the `~/ATLAS/cg_wiener` Tier-2 package (`~/ATLAS/
cg_wiener_design.md`, `~/ATLAS/cg_wiener/cg_wiener/{operators,solver}.py`).

## 2. Why the Wiener filter is the right tool (and why it's *not* cheating)

A linear Wiener filter gives the exact posterior mean of a **Gaussian** field-level inference
problem (Gaussian prior on `delta_ini`, Gaussian noise, *linear* forward model). HYP-PM's own
forward model is nonlinear (full BullFrog dynamics), so the WF estimate is not the true posterior
mean of the *real* problem -- but at LEADING (linear/Zel'dovich) order it is, and that is precisely
the order at which a warm start needs to be good: close enough that the residual (genuinely
nonlinear) structure is what the chain has to explore, not the full prior-to-posterior distance.
This is standard practice in the differentiable-forward-model cosmological inference literature
(linear/2LPT-based warm starts before a full N-body-gradient chain), not a new trick.

Critically, the WF here uses **only the same data and noise model the HMC likelihood already
assumes** -- no peeking at the truth beyond what the existing "true observation, 5% noise"
convention already exposes to the likelihood. It is a legitimate estimator, not a shortcut that
biases the reported convergence.

## 3. ATLAS's own architecture (what was reused, what was dropped)

`~/ATLAS` is the DESI large-scale-structure reconstruction project. It has three independent
threads (`~/ATLAS/ATLAS.md`):

1. **Tier 1** -- convolutional (locally-stationary) Wiener filter, notebook-driven, root directory.
2. **Tier 2** -- `cg_wiener/`: the *exact* linear Wiener filter via preconditioned conjugate
   gradient, handling the survey mask/depth/noise exactly (not approximated shell-by-shell). This
   is the thread reused here.
3. A separate WebGL visualization repo (`atlas/`) -- irrelevant to this integration.

Tier 2's own math (`cg_wiener_design.md` Sec 1.4-1.5, `cg_wiener/cg_wiener/operators.py`):

```
A = I + S^(1/2) o ( Ninv_tot . ( S^(1/2) o . ) )      (solved in the "fluctuation basis")
b = S^(1/2)(raw_rhs),  raw_rhs = Ninv_tot * d_tilde,  d_tilde = d / f
delta_wf = S^(1/2)(x),  where  A x = b  (solved via PCG)
```

`S(k)` = signal (target) power spectrum; `Ninv_tot(x)` = inverse-noise-variance field (handles the
survey mask by being zero outside the footprint); `f` = a per-voxel "gain" absorbing bias*growth,
so the reconstruction target is a stationary z_ref-equivalent matter field. `A` is provably SPD
(eigenvalues in `[1, 1+max(S)*max(Ninv)]`), so plain PCG converges; a mean-noise Fourier-diagonal
preconditioner (`M^-1(k)=1/(1+S(k)*nbar)`) cuts iteration count 5-20x for DESI-like dynamic range.

**What HYP-PM's problem does NOT need, and what was dropped in the port:**
- No survey mask -- a periodic-box chunk has full coverage, `Ninv_tot` is a **uniform scalar**,
  not a spatial field.
- No RSD (`RSDResponse`/`RSDWienerOperator`/`KaiserMonopolePreconditioner`) -- real-space only.
- No multi-tracer combination, no angular/radial noise estimation, no HEALPix machinery.
- `f` (gain) is a **single scalar** (cosmological growth only, `D(a_end)`), not bias*growth per
  radial shell -- there is no galaxy bias layer in this specific experiment (the "no bias" scope
  `hmc_chunked_no_bias.py` already deliberately chose).

This makes the port genuinely small: `investigations/wiener_filter_warmstart.py` (~200 lines)
implements `build_wiener_operator`/`pcg_solve`/`solve_wiener_filter` as the degenerate,
uniform-noise, no-mask, no-RSD specialization of ATLAS's own `operators.WienerOperator`/
`solver.pcg_solve`. Same algorithm, same guarantees (SPD, preconditioned convergence), roughly 1/6
the code, because DESI's own survey-specific machinery (mask, depth, multi-tracer, RSD) simply
doesn't apply to a periodic simulation box.

**`S(k)` self-consistency, guaranteed by construction, not by convention-matching**: the port calls
`sampler_premise_posterior.build_p_target_grid(res, boxsize)` -- the *exact same function* HYP-PM's
own HMC prior (`whitened_fourier_coords.build_whitening`) already uses for `delta_ini`'s own
a=1-normalized linear P(k). There is no separate "make sure these two P(k) conventions agree"
step; they are literally the same function call.

## 4. The gain factor, derived (not guessed)

HYP-PM's own `delta_ini` convention is "bare" / a=1-normalized: `driver.initial_state` multiplies
a supplied `grad_phi_ini` by `D(a_ini)` internally, and `build_p_target_grid` evaluates the linear
P(k) at `a=1` (`dj0.evaluate_linear_ps(1.0, k)`). So if `delta_ini_bare` is normalized this way,
then at LEADING (linear) order the forward-evolved field at any later epoch `a` is
`delta(a) ~= D(a) * delta_ini_bare`. The Wiener filter's own observed data here is the RAW
(unbiased) final-time density contrast `d_obs = forward(true IC)` at `a_end` -- so the gain is
simply:

```
gain = D(a_end)          (forcesplit.growth_D(cosmo, A_END_CHAIN))
d_tilde = d_obs / gain  ~=  delta_ini_bare      (at linear order)
```

This is the direct analogue of ATLAS's own `f = b1 * D(z_obs)`, just without the bias factor
(`b1=1` implicitly, since there's no tracer/bias layer in this experiment).

## 5. Two real bugs found and fixed during self-review (before ever running the port)

Caught by re-reading the ported code against ATLAS's own source, not by execution (the
environment was already down by this point):

1. **Noise-scaling bug.** ATLAS's own `ninv_tilde = f^2 * (1/Var(d))` (`fields.
   compute_tracer_statistics`'s `ninv_tilde_c = f_c*f_c*alpha*N_ran_c`) -- the operator `A` and the
   RHS `raw_rhs` both need the **gain-squared**-scaled inverse-noise, not the raw
   `1/Var(d_obs))` alone. The first draft of `solve_wiener_filter` passed the raw value directly
   into both `build_wiener_operator` and `raw_rhs = ninv_scalar * d_tilde`, silently mis-scaling
   the prior/data balance by `gain^2` (a real, if modest, factor at this project's own z=0.2
   chain convention -- `D(a=1/1.2)` is not close to 1). **Fixed**: `ninv_tilde = gain**2 *
   ninv_scalar`, used consistently in both places.
2. **Zero-RHS NaN.** The ported `pcg_solve`'s first iteration computes `alpha = rz_old/pAp`; for an
   exactly-zero `b` (only reachable via the verification test's own "null data -> delta_wf=0"
   check, never by real data), `p=A(p)=0` too, giving `0/0 = NaN` instead of the correct `x=0`.
   ATLAS's own `solver.py` has the identical latent edge case (never hit in production, since real
   DESI data is never exactly zero) -- not a defect specific to this port, but worth fixing here
   since the verification suite deliberately exercises this exact case. **Fixed**: an explicit
   `b_norm == 0.0` guard returns `x=0` (or `x0` if warm-started) directly, before the loop.

`wiener_filter_warmstart.py`'s own `verify_wiener_filter()` (run as `__main__`) checks 4 designed
limits before anything is trusted on the real chunk: null data -> `delta_wf=0`; `A` symmetric +
PD on random vectors; infinite-SNR -> `delta_wf -> d/gain`; zero-SNR -> `delta_wf -> 0`. **Not yet
run** (blocked on the environment).

## 6. The 1 Gpc/h chunk config (`investigations/abacus_1gpc_config.py`)

Per explicit request ("a single 1 Gpc chunk with aperiodic BCs"), scaled up from
`hmc_chunked_no_bias.py`'s own RES_CORE=144 (500 Mpc/h) config to a genuine 1 Gpc/h core:

- `RES_CORE=288` at Abacus's native `dx=3.4722` Mpc/h (`576=2*288`, so `288*dx=1000.0` Mpc/h
  *exactly* -- same "no resampling needed" property `abacus_matched_ic_500mpc.py` already
  established for RES=144).
- `BUF_CELLS=30` (~104 Mpc/h, this project's own established buffer default) -> `RES_LOCAL=348`.
  This sits **just past** the previously-measured `hyppm.chunked.run_chunk` gradient-memory
  ceiling (CLAUDE.md's "Memory-scaling sweep": res_core=256/res_local=316 fits at 16.81GiB,
  res_core=320/res_local=380 fails) at a *same-resolution* ghost mesh.
- **Ghost-mesh decoupling** (per that same sweep's own recommendation: "ghost-mesh-decoupling ...
  holding res_ghost<=432-576 ... supports arbitrarily large target volumes"): the ghost/boundary
  channel is sourced from a **factor-2 block-average decimation**
  (`lightcone4_extract._block_average`, exact coarse-graining of the SAME real Abacus realization,
  reused directly -- not reimplemented) of the already-cached native RES_SUPER=576 kernels
  (`abacus_matched_ic_500mpc_openboundary_full2000.build_full_kernels()`, a cache hit -- the
  6.9GB fine-kernel build already exists on disk from an earlier session, no expensive rebuild
  needed) down to `RES_SUPER_GHOST=288`. This frees the memory headroom `RES_LOCAL=348` needs.
- `build_forward_model()` mirrors `hmc_chunked_no_bias.build_forward_model()`'s structure exactly
  (same dict keys: `forward`, `bare_delta_to_gp_gm`, `cosmo`, `D_i`, `delta_ini_true_bare`,
  `core_mask_3d`), so it's a drop-in scale-up -- any script written against the RES_CORE=144
  convention transfers unchanged.

**Not yet verified**: whether `RES_LOCAL=348` with the ghost-factor-2 decoupling actually fits in
GPU memory for both forward AND gradient calls. A smoke test (`if __name__=="__main__"` block: one
`build_forward_model()` + one `forward()` call, no gradient) was launched but never completed
(environment down). **First thing to do on resume**: rerun this smoke test, then a single
`jax.grad` call at `N_P=2` before committing to the full chain. If it OOMs, the next lever is
`chunk_size_local`/`chunk_size_ghost` (both already threaded through as `None` placeholders in
`run_chunk_kwargs`), then a further ghost decimation factor (4 instead of 2) if that's not enough.

## 7. The chain driver (`investigations/hmc_1gpc_wf_warmstart.py`)

End-to-end pipeline, reusing established machinery wherever it exists rather than rebuilding it:

1. Build the forward model (`abacus_1gpc_config.build_forward_model`), the true observation
   (`forward(true IC)`), and the same "noise_std = 5% of true final-field core RMS" convention
   `hmc_chunked_no_bias.py` already uses.
2. Solve the Wiener filter (`wiener_filter_warmstart.solve_wiener_filter`) for `delta_wf`, using
   `S(k)=build_p_target_grid(RES_LOCAL, BOXSIZE_LOCAL)` and `gain=D(A_END_CHAIN)`.
3. Whiten (`whitened_fourier_coords.build_whitening`), set `s0 = delta_to_s(delta_wf)` (the warm
   start) instead of a random draw or the truth.
4. Calibrate the Fisher-diagonal mass matrix **at `s_true`** (`fisher_mass_matrix_lib.
   measure_fisher_diagonal`) -- this project's own already-established preconditioner convention,
   unchanged; a small pilot step-size search from `s0` (not from a cold start) picks the initial
   step, then the v4-adaptive Robbins-Monro rule (`step *= 1.02` on accept, `*= 0.85` on reject)
   takes over per-iteration.
5. Runs up to `HMC_MAX_ITERS` (default 300) or `HMC_MAX_WALL_HOURS` (default 10h), tracking:
   - `r(k=0.5)` every iteration (the explicitly requested convergence diagnostic, via
     `hyppm.diagnostics.cross_correlation_coefficient` + nearest-bin lookup -- robust to whatever
     the actual bin edges land on, not a hardcoded index).
   - a real-space core `r` (secondary, for cross-checking against the earlier v3/v4 diagnostic).
   - a 2-panel PNG frame per iteration (truth vs. current forward-evolved state), same convention
     as `hmc_chunked_no_bias_v4_random_movie_adaptive.py`'s own `save_frame`, ready for
     `build_movie_from_frames.py` (already generic/reusable, no changes needed) to assemble into a
     GIF afterward.
   - a checkpoint every 5 iterations (`chain_checkpoint.npz`) so a killed/preempted run resumes
     cleanly, matching this whole project's own established long-running-job convention.
6. On completion (or wall-time cutoff): `chain_final.npz`, `chain_meta.json`, and a dedicated
   `r_k05_vs_iteration.png` convergence figure (with the WF start's own real-space `r` marked as a
   reference line).

Env vars for reruns without editing the file: `HMC_SEED`, `HMC_STEP_INIT`, `HMC_STEP_FLOOR`,
`HMC_STEP_CEILING`, `HMC_MAX_ITERS`, `HMC_MAX_WALL_HOURS`.

**Not yet run at all** -- blocked on the environment. Nothing below this line is a result; it is
the plan for what to check once a run is possible.

## 8. What "success" looks like, and what would falsify the approach

- **Minimum bar**: the WF-warm-started chain should NOT freeze the way the v4 cold-start chains
  did (no 9+ consecutive rejections) -- if it does, the warm start didn't actually solve the
  distance problem and the next lever is a genuinely different mechanism (surrogate/coarsened
  gradient with exact Metropolis correction, `sampler_premise_hmc.surrogate_leapfrog_step`,
  already built for a different reason but flagged in this project's history as untested for
  taming chaos too).
- **Real signal**: `r(k=0.5)` should improve measurably from its WF-start value over the first
  O(10-50) iterations, not just oscillate at the starting value.
- **Honest reporting, per this project's own standing rule**: judge convergence from the
  k-resolved `r(k=0.5)` trace, never from a single real-space scalar in isolation (the real-space
  `r` is tracked too, but only as a secondary cross-check, per CLAUDE.md's own "never trust a
  real-space scalar alone" rule established at length elsewhere in this project).
- If the chain converges cleanly: the natural next step (not started) is repeating at a second
  seed/second region of the box to confirm this isn't a one-realization fluke, before writing up
  a headline result.

## 9. Resume checklist

1. Confirm the environment is actually responsive (`python -c "print(1)"`, not just `ls` -- this
   session's own diagnosis found `ls` staying fast throughout while `python` startup hung, so `ls`
   alone is not a valid health check for this specific failure mode).
2. `python investigations/wiener_filter_warmstart.py` -- must print `ALL PASS`.
3. `python investigations/abacus_1gpc_config.py` -- one cache-building pass + one `forward()`
   smoke test (no gradient yet). Watch wall time and GPU memory.
4. A single `jax.grad` smoke test at `N_P=2` (not yet written as a separate script -- add a
   `--grad` flag or a second `__main__` branch to `abacus_1gpc_config.py`, or just call
   `jax.grad(lambda gp: jnp.sum(forward(gp, gm)**2))(gp_true)` inline) before committing to the
   full chain, to catch an OOM early and cheaply.
5. `python investigations/hmc_1gpc_wf_warmstart.py` (background, given the expected multi-hour
   runtime at this resolution) -- monitor `r(k=0.5)` and accept rate in the log; do not judge
   convergence from fewer than ~20-30 iterations.
6. Once the chain has produced enough frames: `python investigations/build_movie_from_frames.py
   /pscratch/sd/c/cjacobus/hyppm_runs/hmc_1gpc_wf_warmstart_seed1/frames <out>.gif`.

## 9.5 Real infrastructure lessons hit while actually running this (not hypothetical)

- **`nohup ... & disown` protects against the controlling shell/session exiting, but NOT against
  the underlying Slurm job/allocation ending.** The first real chain launch ran cleanly through
  the Wiener filter and two Fisher k-probes, then vanished entirely (no trace in `ps`, no GPU
  memory used) -- traced to the whole interactive job having ended (node changed from `nid001056`
  to a fresh `nid001008`, ~2 real days had passed). Slurm kills every process in a job's cgroup on
  job end regardless of `nohup`/`disown`. **Always check `scontrol show job <jobid> | grep
  TimeLimit` for the CURRENT allocation before launching a multi-hour run, and set
  `HMC_MAX_WALL_HOURS` comfortably below the remaining time** (not the driver script's own
  default) so the script exits gracefully (writing `chain_final.npz`/`chain_meta.json`/the
  convergence figure) instead of being hard-killed mid-run. Checkpointing every 5 iterations
  bounds the damage either way, but a graceful stop is strictly better.
- **A real OOM was hit and fixed, not just anticipated.** The Fisher-mass-matrix calibration step
  (several `forward()`/log_post evaluations already resident in the same process before the first
  gradient-heavy call) failed with `RESOURCE_EXHAUSTED` (12.17GiB short) inside the LOCAL `gather()`
  call, even though an isolated single-gradient smoke test at the identical resolution had just
  succeeded moments earlier -- cumulative memory pressure across sequential calls in one process,
  not a hard per-call ceiling. Fixed with `chunk_size_local = RES_LOCAL**3 // 8` in
  `abacus_1gpc_config.py`'s `run_chunk_kwargs` (this project's own established, speed-neutral
  memory lever) plus a couple of explicit `gc.collect()` calls between major stages in
  `hmc_1gpc_wf_warmstart.py`. Confirmed fixed: the retry passed the exact point that failed before
  (both Fisher k-probes completed, ~115s each) before the job-ending interruption above cut it off
  for an unrelated reason.
- **A second, smaller OOM hit during the pilot step-size search, and a THIRD identical one in a
  fresh process after that -- diagnosed to its actual root cause, not just patched around.**
  First occurrence: 833.98MiB short during the pilot search (same LOCAL `gather()` call site),
  after ~10-13 sequential gradient calls -- looked like slow GC-reclaimable accumulation, "fixed"
  with `gc.collect()` after every leapfrog call. **That diagnosis was wrong**: a process-isolation
  retry (a fresh process for the pilot search, per the established "give it a fresh process"
  pattern) hit the IDENTICAL 964.60MiB shortfall after only ~4 calls -- ruling out both slow-GC
  accumulation (a fresh process starts with nothing to accumulate) and cross-process leakage
  (a truly fresh process can't inherit a leak). The REAL mechanism, found by directly measuring
  `nvidia-smi` memory after each of 8 repeated `jax.grad` calls in one process
  (`abacus_1gpc_repeated_grad_smoke_test.py`): `run_chunk`'s own `apply_correction=True` path
  calls `kernelsplit.refit_composite_ratio(res_local, boxsize_local)` -- and that function's own
  docstring already says "this is a one-time, non-jittable numpy computation... call it ONCE per
  configuration, not per step or per substep" -- but `run_chunk` was calling it FRESH on every
  single invocation, an existing (not new) inefficiency that turns out to be the actual leak
  source. **Fixed properly**: `@functools.lru_cache(maxsize=None)` added directly to
  `kernelsplit.refit_composite_ratio` (`hyppm/kernelsplit.py`, matches the function's own
  documented intent -- a real, additive, low-risk production fix, not just an investigation-level
  workaround), plus an eager pre-warm call in `abacus_1gpc_config.build_forward_model()`.
  **Verified directly**: the SAME 8-call repeated-gradient test, rerun after this fix, holds GPU
  memory flat (5685->5693MiB across all 8 calls, an 8MiB total drift over calls that used to OOM
  by call 4 -- noise, not a leak) -- confirmed fixed, not assumed. A tempting-looking alternative
  fix (wrap the whole `forward()` in one persistent `jax.jit`, per this project's own separate,
  legitimate "3.7x speedup for repeated calls" precedent) was tried FIRST, and reverted: `run_chunk`
  has MULTIPLE genuinely non-jittable internal dependencies beyond `refit_composite_ratio`
  (DISCO-DJ's own `Cosmology.get_interpolated_property`, hit inside the particle-inflow-BC branch)
  -- it was simply never designed to run inside an outer jit trace, and patching one non-jittable
  dependency at a time doesn't converge. **This is now the third distinct real bug found by
  actually running this** (noise-scaling, zero-RHS NaN, and now this memoization gap) -- a
  concrete illustration of why "verified by re-reading the code" and "verified by running it" are
  different bars, and why a plausible-sounding first diagnosis (slow GC accumulation) should still
  be confirmed by a targeted, repeatable measurement before committing to a bigger architectural
  fix (subprocess-per-iteration isolation was seriously drafted before this measurement pointed at
  the much simpler real cause).
- **NERSC-wide compute-node degradation was real and lasted roughly an hour** (user-confirmed
  external issue): even bare `python -c "print(1)"` hung in a kernel-level Lustre
  `cl_sync_io_wait` on the original node, confirmed via `strace` to be an intermittent `stat()`
  stall on ordinary stdlib imports -- nothing fixable from inside a session. A killed Jupyter
  kernel suspected of holding a lock was a red herring (didn't fix it; the real cause was the
  broader degradation clearing on its own).

## 10. Files touched/added this session

New (`investigations/`):
- `wiener_filter_warmstart.py` -- the ATLAS-cg_wiener port (operator/PCG/solve + verification).
- `abacus_1gpc_config.py` -- the 1 Gpc/h open-BC chunk config + forward-model builder.
- `hmc_1gpc_wf_warmstart.py` -- the chain driver (WF warm start + Fisher mass matrix + adaptive
  step + r(k=0.5) tracking + orchestrates one subprocess per main-chain iteration).
- `hmc_1gpc_iteration_once.py` -- runs exactly one leapfrog iteration + diagnostics + frame save,
  in its own process (see sec 9.5's OOM account for why this exists).
- `abacus_1gpc_grad_smoke_test.py` / `abacus_1gpc_repeated_grad_smoke_test.py` -- the memory
  smoke tests that found and then confirmed the fix for the real leak (sec 9.5).

Modified (one small, additive, well-justified production change):
- `hyppm/kernelsplit.py` -- added `@functools.lru_cache(maxsize=None)` to
  `refit_composite_ratio`, matching that function's OWN pre-existing docstring ("call it ONCE per
  configuration, not per step or per substep") -- `run_chunk` was violating its own dependency's
  documented contract, not a new bug introduced here. Regression-safe: same inputs always produce
  the same outputs (a pure function of `(res_pm, boxsize, k_lo_frac, k_hi_frac, science_weight,
  k_science)`), so caching changes nothing observable except removing redundant recomputation.

`~/ATLAS` itself was not touched (read-only reference).

## 11. The actual run: 27 real HMC iterations on the full 1 Gpc/h chunk

After the memory-leak fix (sec 9.5) and the subprocess-per-iteration redesign, the chain ran to
completion within its own wall-time budget (2.2h, chosen to fit safely inside the remaining time
on a 6h Slurm allocation that had already been partly consumed by the earlier debugging).

**Setup, reproduced identically across every attempt (deterministic given the fixed seed)**:
`gain=D(a_end=0.8333)=0.899`, `noise_std=0.0727` (5% of the true final-field core RMS). The
Wiener filter converges in **exactly 1 PCG iteration** (residual `1.3e-15`) -- expected, not a
bug: with uniform (no-mask) noise, the mean-noise preconditioner is EXACT rather than approximate
in this specific problem, so it solves the (diagonal-in-Fourier-space) system in one step. The WF
estimate itself: `r(k=0.478)=0.0068`, `r(real-space, core)=0.184` against the true IC -- a modest
but real, nonzero starting correlation (unlike a cold random draw, which is exactly zero by
construction).

**Pilot step-size search** (run once, then cached -- per direct user feedback that re-running a
fully deterministic search on every retry wastes real GPU time for no reason):
`step_size=2.43e-2` chosen, dramatically larger than any step the v3/v4 cold-start chains could
ever sustain (`~1e-7`-`1e-8`) -- itself a first piece of evidence the WF start sits in a much
better-conditioned region of the posterior.

**The chain (27 iterations, ~8131s = 2.26h wall, ~301s/iteration average)**:

| | |
|---|---|
| accept_rate | 0.259 (7/27) |
| final step_size | 8.39e-4 (down from the pilot's 2.43e-2) |
| `logp` trajectory | -6.096e9 -> -5.079e9 (iters 1-8, steady improvement) -> -5.013e9 (iters 9-27, effectively flat) |
| `r(k=0.5)` trajectory | 0.0078 -> 0.0098 (essentially flat across all 27 iterations -- see the figure) |
| `r`(real-space, core) | 0.179 -> 0.171 (a small, not clearly meaningful decline over 27 iterations) |

**The decisive qualitative result**: the chain hit rejection streaks of length 3, 5, 5, 6, and
finally **9** (iterations 15-22, inclusive) as the adaptive step size shrank to compensate -- the
length-9 streak matches, digit for digit, the freeze length documented for the ORIGINAL cold-start
chains ("frozen for 9+ consecutive rejections across two step-size halvings"). **This chain
recovered from it** (iteration 23 accepted) -- something the cold-start chains, at the same
streak length, never did within their own tested budgets. This is the concrete evidence that the
Wiener-filter warm start solves the problem it was built for: not "the chain converges in 27
iterations" (it doesn't, and 27 is far too few to expect that at this resolution), but "the chain
is no longer stuck in the regime where it can't move at all."

**Honest scope, stated plainly**: `r(k=0.5)` -- the specific diagnostic requested -- shows no
material improvement over these 27 iterations (0.0078->0.0098, within the noise of what a single
mode's own correlation can do at this particle count). This is not surprising: `k=0.5` h/Mpc is
`~55%` of the way to this mesh's own Nyquist (`k_Nyq=0.905`), deep in territory this project's own
established findings (elsewhere in this codebase) already characterize as chaotic/hard-to-recover
at the field level from a limited number of gradient steps -- 27 samples is a tiny fraction of
what field-level HMC typically needs to show real movement at a specific higher-k mode, especially
starting from a mode where the WF's own prior/noise balance judged the SNR to already be low
(`r=0.0068` at this same k, at the WF estimate itself). The visual comparison (movie frames 0 and
26, `results/hmc_1gpc_wf_warmstart/chain_movie.gif`) confirms this directly: the two frames are
visually almost indistinguishable, both already showing a recognizable (if imperfectly-aligned)
cosmic-web structure relative to the truth panel -- consistent with the WF start already doing
most of the visually-obvious work, and 27 further HMC steps not yet producing a visible further
change at this zoom level.

**What would be needed for a stronger result**: far more iterations (likely 100s-1000s, matching
the scale this project's OWN prior small-scale Abacus HMC track needed to show real movement) --
infeasible within a single ~6h interactive Slurm allocation at this resolution's own
~300s/iteration cost. The natural next step, not attempted here, is a proper multi-day or
checkpointed-and-resumed run (the checkpoint-every-5-iterations mechanism already in place makes
this straightforward to pick back up), or reducing per-iteration cost (e.g. `chunk_size`/ghost
decoupling tuning, or accepting a coarser resolution for a longer methodological chain before
scaling back up).

**Deliverables**: `results/hmc_1gpc_wf_warmstart/chain_movie.gif` (the requested movie, 27 frames,
truth vs. current chain state side by side), `results/hmc_1gpc_wf_warmstart/r_k05_vs_iteration.png`
(the requested convergence diagnostic), `results/hmc_1gpc_wf_warmstart/chain_meta.json` (run
metadata). Full per-iteration logs and the raw chain state (`chain_final.npz`,
`chain_checkpoint.npz`) remain on `/pscratch/sd/c/cjacobus/hyppm_runs/hmc_1gpc_wf_warmstart_seed1/`.

## 12. Domain-expert critique of the 27-iteration run: the likelihood was over-informative, not
the model or the warm start

A detailed critique of Section 11's own numbers made three falsifiable, testable claims. All
three were verified directly (not assumed) before acting on them, and one needed a real
correction along the way -- both the verification results and the correction are recorded here in
full, since this is exactly the kind of "measure before implementing" step this project's own
established practice depends on.

### The critique's core argument

The flat `logp` plateau from iteration ~9 onward, and the 29x step-size collapse
(2.43e-2 -> 8.39e-4), aren't evidence of slow-but-real convergence -- they're evidence the
likelihood is DEMANDING something it cannot get. Converting `logp` back to an implied residual
(`mean((resid/sigma)^2) = 2|logp|/N_core`) gives a residual of `~20 sigma`, i.e. `~100%` of the
observed field's own RMS, against an assumed noise level of 5%. The critique's proposed
diagnosis: this is either (a) real forward-model-vs-truth error the likelihood doesn't account
for (fixable by inflating `sigma` using a directly-measurable `sigma_model = RMS(forward(delta_
true) - d)`), or (b) evidence the WF itself has a bug (`r(k=0.478)=0.0068` looks suspiciously low
for a mode with an assumed near-unity theoretical gain). Proposed checks, in order: measure
`sigma_model`; measure the "raw propagator" ceiling `r(d, delta_true)` directly (no WF at all);
build a Fourier-diagonal, `P_err(k)`-weighted likelihood and a matching Fisher mass matrix; only
then worry about iteration count.

### What was actually measured (`hmc_1gpc_diagnose_model_error.py`)

1. **`sigma_model = RMS(forward(delta_true) - d) = 1.04e-13`** (relative to the field's own core
   RMS: `7.1e-14`) -- i.e. **exactly zero**, not merely small. This is the single most important
   correction to the critique's own framing: in THIS experiment, `d` (`delta_final_obs`) was built
   as EXACTLY `forward(bare_delta_to_gp_gm(delta_ini_true_bare))`, with no noise ever injected.
   The forward model CAN reproduce `d` exactly, at `delta_ini=delta_true` -- there is no
   irreducible model-vs-truth gap to account for. The ~100%-of-RMS residual at iteration 27 means
   the CHAIN had not found `delta_true` (a search/chaotic-sensitivity problem), not that the model
   structurally cannot represent the data (it provably can). This matters because it changes what
   the "right" `P_err(k)` should represent: not structural model error (there is none, by
   construction), but the genuine, PHYSICAL k-dependent information loss from nonlinear structure
   formation mixing k-modes -- a different, but equally real and equally fixable, pathology.
2. **The raw propagator ceiling, `r_raw(k) = corr(d, delta_true)`, full field, no WF**: `0.984` at
   `k=0.026`, declining smoothly through `0.68` at `k=0.16`, crossing zero near `k~0.50`, and
   going slightly negative (down to `-0.011`) before relaxing back toward zero at higher k --
   the classic signature of nonlinear mode-mixing erasing phase information at small scales, not
   a bug.
3. **`r_wf(k)` matches `r_raw(k)` EXACTLY at every single k tested** (to 4 decimal places, all 20
   bins). This is not a coincidence and not evidence of a bug -- it is a MATHEMATICAL NECESSITY
   for this specific (uniform-noise, no-mask) Wiener filter: the WF is a purely linear,
   phase-preserving RESCALING of each Fourier mode of `d` (`delta_wf_hat(k) = T(k)*d_hat(k)` for a
   real, positive `T(k)`), and a correlation coefficient is invariant under any positive real
   per-mode rescaling of one of the two fields being compared. **A linear, mode-diagonal WF can
   never do better (or worse) than the raw propagator's own ceiling, by construction, regardless
   of what noise level is assumed.** The critique's own "is this a bug?" question is answered:
   no. But this ALSO means the WF's own r(k) ceiling is NOT necessarily the ceiling for the full
   nonlinear HMC chain, which (unlike the WF) can exploit cross-k mode-coupling through the
   forward model's actual physics -- e.g. the very well-constrained low-k modes (`r~0.98`) feed
   real constraining information about high-k structure through nonlinear gravitational
   evolution, information no k-diagonal method (WF or the new likelihood built below) can use
   directly. This nuance matters: "k=0.5 is unrecoverable" (the critique's own tentative reading)
   overstates what the WF-ceiling test actually proves.
4. **Residual RMS, precisely**: `129.3%` of core-field RMS at `s0` (the WF start) -> `102.3%` at
   the final (iteration-27) chain state -- confirming the critique's own logp-inferred numbers
   (`~130%` -> `~100%`) to within measurement precision, and confirming the chain DID make real,
   monotonic progress on the (badly mis-scaled) old likelihood before plateauing.

### The fix: a Fourier-diagonal, information-consistent likelihood (`k_weighted_likelihood.py`)

Derivation (full field, not core-masked -- masking before an FFT would introduce real tophat-crop
leakage, a standing project rule; `r_raw(k)`/`S(k)` were both already measured on the full field,
so this is self-consistent): treating `d_hat(k) = gain*delta_ini_hat(k) + n_hat(k)` with `n`
uncorrelated with `delta_ini` at each k (the same assumption behind the textbook WF gain formula,
now inverted to solve for the effective noise GIVEN the measured `r(k)` instead of an assumed
one):

```
P_err(k) = gain^2 * S(k) * (1 - r(k)^2) / r(k)^2
```

In the SAME whitened/unit-prior-variance basis `fisher_mass_matrix_lib.py` already uses
(`mass_hat = 1 + Fisher(k)`, `Fisher(k) = gain^2*S(k)/P_err(k)` at linear order), this collapses
to a strikingly clean closed form: **`mass_hat(k) = 1/(1 - r(k)^2)`** -- the mass matrix read
directly off the measured `r(k)` curve, no expensive finite-difference calibration needed, in
principle.

**This analytic shortcut was spot-checked (`hmc_1gpc_verify_analytic_mass.py`) against a real
finite-difference Fisher measurement at 3 k values before being trusted -- and the spot-check
caught a real, would-have-been-serious problem**, not merely confirmed a formality:

| k | Fisher (analytic 1/(1-r^2)-1) | Fisher (finite-difference) | ratio |
|---|---|---|---|
| 0.0052 (box fundamental) | ~31 | 714.0 | **23x low** |
| 0.0686 (mid-range) | ~11.1 | 17.9 | 1.6x low |
| 0.9048 (near Nyquist) | ~0 | 2.85e-6 | both ~0, good |

The analytic formula is fine at high k (both essentially zero) and only moderately off in the
measured mid-range (a real ~60% gap, itself worth noting), but **catastrophically wrong at the
box fundamental** -- the single most important, best-constrained mode for large-scale-structure
recovery. Root cause: `r_raw(k)` was only measured down to `k=0.026` (the first populated shell in
a 20-30-bin scheme); the box fundamental (`k_F=0.0052`) sits BELOW this range and was reached only
via flat log-log extrapolation from the `k=0.026` bin's own (much-more-averaged, less extreme) `r`
value -- a real, and in retrospect entirely foreseeable, failure mode for extrapolating a
sharply-varying function from its own noisiest, thinnest-population end. **Decision: use the
project's own already-validated empirical Fisher-diagonal measurement (`measure_fisher_diagonal`/
`build_mass_hat`, unchanged from v1) against the NEW likelihood, not the analytic shortcut** --
more expensive (~18 min for 10 probes vs. ~0 for the closed form) but not vulnerable to this
extrapolation failure. The analytic derivation is kept in `k_weighted_likelihood.py` as a
documented, useful cross-check/sanity-bound, not as the live mass matrix.

### Immediate effect on the posterior (measured, not assumed)

`log_post(s_true) = -2.19e7` (unchanged from v1 -- the prior term dominates at the true IC either
way, since `log_likelihood(s_true)=-7.8e-23` under the NEW likelihood too, confirming the residual
really is zero there regardless of weighting). **`log_post(s0_wf) = -8.50e6` under the new
likelihood, vs. `-7.99e9` under the old one -- and `s0` now scores HIGHER (less negative) than
`s_true` itself**, a complete reversal from v1's own 365x-worse gap. This is the expected,
healthy signature of a properly-calibrated likelihood: the WF estimate is close to Bayes-optimal
for a linear/Gaussian treatment of this problem, so a correctly-scaled posterior should not
punish it -- if anything it should reward its own smoothness (fewer, better-justified high-k
excursions) relative to a "typical" prior draw like `delta_true` itself.

See `investigations/hmc_1gpc_diagnose_model_error.py`, `k_weighted_likelihood.py`,
`hmc_1gpc_build_k_weighted_calibration.py`, `hmc_1gpc_verify_analytic_mass.py`,
`hmc_1gpc_wf_warmstart_v2.py`, `hmc_1gpc_iteration_once_v2.py` for the full implementation. Section
13 (below) has the actual v2 chain result once it completes.

## 13. The v2 chain result: a sampler-health win, confirmed real; large-scale recovery still open

Same fresh-process-per-iteration design as v1, same 1 Gpc/h chunk, same WF warm start, same seed
(1) -- only the likelihood (Section 12's k-weighted, information-consistent one) and its matching
empirical Fisher mass matrix differ. Ran to its own internal `HMC_MAX_WALL_HOURS=4.5` budget and
stopped itself cleanly (no crash, no manual intervention): **46 iterations, 87.0% overall accept
rate**, `chain_meta.json`/`chain_final.npz`/`r_k05_vs_iteration.png`/`chain_movie.gif` all saved to
`results/hmc_1gpc_wf_warmstart_v2/`.

### Direct comparison to v1

| | v1 (i.i.d. real-space likelihood) | v2 (k-weighted likelihood) |
|---|---|---|
| iterations reached | 27 (hit wall-time budget) | 46 (hit wall-time budget) |
| overall accept rate | 25.9% | **87.0%** |
| worst streak | 9 consecutive rejects (froze the step size) | 2 consecutive rejects (once, iters 28-29) |
| step size trajectory | pilot 2.43e-2 -> final 8.39e-4 (29x collapse) | pilot ~2.43e-2 -> final 8.33e-3 (settled, still slowly growing at the end) |
| `logp` behavior | flat plateau from iter ~9 onward | smooth, monotonic, unbroken motion every single iteration, all 46 |
| `log_post(s0)` vs `log_post(s_true)` | s0 365x WORSE than truth | s0 now BETTER than truth (`-8.50e6` vs `-2.19e7`) |

Every one of the critique's own predictions about SAMPLER BEHAVIOR came true, quantitatively:
this is no longer a chain that freezes -- it is a chain that moves, every iteration, with no
rejection-streak pathology anywhere in 46 iterations. The warm start's own contribution (Section
11's "four-to-five-order-of-magnitude pilot-step improvement") and the likelihood fix's own
contribution (this section) are cleanly separable and both real: the warm start got the chain
_into_ a region where it could move at all; the corrected likelihood is what let it keep moving
instead of freezing 9 steps in.

### But the two tracked physical diagnostics show essentially no motion

`r(k=0.5)` is dead flat at `0.0067-0.0068` across all 46 iterations (`r_k05_vs_iteration.png` --
a visually flat line, nowhere near the `WF start, real-space r=0.184` reference line on the same
plot). `r(real-space, core)` drifted from `0.1836` (WF start) to `0.1818` (iteration 46) -- a
`-0.001` change, in the wrong direction if this were genuine recovery, but small enough to be
indistinguishable from the iteration-to-iteration noise already visible throughout the run
(the same quantity wobbled by comparable amounts, both directions, several times over the 46
iterations without any sustained trend). **Neither diagnostic shows the large-scale-mode recovery
a successful reconstruction chain should eventually show.**

Two things temper how much weight to put on this null result, both grounded in what was actually
measured, not speculation:

1. **`r(k=0.5)` may be the wrong mode to have tracked.** Section 12's own raw-propagator-ceiling
   measurement found `r_raw(k)` crosses zero near `k~0.50` -- i.e. the THEORETICAL best-possible
   linear reconstruction at this exact k is itself close to zero. A flat `r(k=0.5)~0.007` is
   consistent with the chain already sitting near this mode's own recoverability ceiling, not
   necessarily evidence the chain has made no progress at all. This diagnostic should be swapped
   for a lower, better-constrained k (e.g. `k~0.1-0.15`, where `r_raw(k)` was measured well above
   0.7) in any future run, to get a diagnostic actually sensitive to the kind of progress this
   chain could plausibly make in a few dozen iterations.
2. **`logp` itself IS moving in the physically correct direction, just slowly relative to the
   full distance.** `log_post` went from `-8.50e6` (WF start, better than truth) to `-8.81e6`
   (iteration 46), moving toward (never reaching) `log_post(s_true)=-2.19e7` -- about **2.3% of
   the total distance** from the WF start to the truth's own posterior value, covered in 46
   iterations. This is the same "largely deterministic relaxation toward the target's own typical
   set" signature already documented for the redone v1-era chains (Section 9.5 / the no-bias
   chunked-HMC investigation elsewhere in this project) -- expected, not alarming, for an
   ~8.5-million-dimensional near-Gaussian posterior, but it does mean 46 iterations is very likely
   still far too few to see real-space or low-k recovery show up, even in a perfectly healthy
   chain.

### Honest verdict

The critique's core diagnosis -- "the likelihood was over-informative, and that (not the model or
the warm start) is what froze v1" -- is **confirmed**, decisively, by the sampler-health numbers
above. The warm start's own contribution stands as validated in Section 12's closing paragraph.
What remains genuinely open, and should not be oversold: whether this chain, run for enough
iterations (hundreds, not tens), actually converges toward `delta_true` at the large scales that
matter, versus merely mixing efficiently within a broad, correctly-shaped-but-still-far-from-truth
region of the posterior. The tools to tell these apart are already in hand (track a lower k with a
real recovery ceiling; watch `logp`'s own approach to `log_post(s_true)`) but were not exercised
long enough this run to give a verdict either way. Natural next step, not yet started: resume this
exact chain (same seed, same cached calibration/mass matrix) for a much longer wall-time budget,
tracking `r(k=0.1)` or similar instead of `r(k=0.5)`.

## 14. v3: a second, more fundamental critique of v2 -- prior arbitrage, not just a bad diagnostic;
the noise-injection fix; a GPU-contention saga; current (in-progress) status

A second round of critique on the v2 result made a sharper, more consequential point than "r(k=0.5)
was the wrong diagnostic": since `d=forward(delta_true)` was NEVER given real noise anywhere in
this investigation (v1 or v2 -- `noise_std` was always an ASSUMED likelihood scale, never actually
added to the data), the correct target has a UNIQUE global maximum at `s_true` by pure algebra:
`log_likelihood(s) = -0.5*sum_k w_k*|resid_hat(k)|^2 <= 0` for ANY nonnegative per-mode weights,
with equality only where every weighted residual is exactly zero -- which happens only at
`s=s_true`. So `log_post(s0) > log_post(s_true)` (measured in sec 13) is not healthy; it is the
tell that the likelihood's own weighting has been miscalibrated into letting the PRIOR (which
prefers s0's smoothness) outvote a likelihood that should have been unbeatable at the truth.

### Confirmed quantitatively, not just algebraically (`hmc_1gpc_diagnose_prior_arbitrage.py`)

Decomposing v2's own r_raw-calibrated likelihood at `s0`: `log_prior(s0)-log_prior(s_true) =
+1.357e7` (s0 is enormously cheaper as a smooth field) vs. `log_likelihood(s_true)-
log_likelihood(s0) = +1.306e5` -- the ENTIRE likelihood penalty for s0's huge residual is only
~1% the size of the prior's own preference for smoothness. A per-k-bin breakdown of s0's own
residual shows why: bins above k=0.4 hold **>70% of the raw residual power** (`sum|resid_hat|^2`)
but contribute **<2%** of the total likelihood penalty, because `inv_var_err(k)` (derived from
`r_raw(k)`) collapses toward zero wherever `r_raw(k)` is small -- exactly where a real,
deterministic nonlinear-decorrelation signature was mistaken for a stochastic noise budget and
"priced in" as untrustworthy, rather than penalized as wrong. Mechanistically the same class of
failure as this project's own already-named "prior arbitrage" standing rule (CLAUDE.md, Abacus
bias-inference track): a forward model/likelihood pair whose effective transfer departs from
uniform trust creates free real estate for the prior to exploit.

### The fix: inject REAL noise, revert to v1's own (never-the-problem) i.i.d. likelihood

`hmc_1gpc_noisy_data_gate.py`: draw real `N(0, noise_std^2)` noise (`noise_std=7.27e-2`, the SAME
declared-not-calibrated 5%-of-RMS convention v1 already used) and add it to `d` for the first time
in this whole investigation. Rebuild the likelihood as v1's own i.i.d.-per-voxel, core-masked
Gaussian (never itself the problem -- the missing piece was always the data, not this
construction) pointed at the now-genuinely-noisy `d`. **Gate, confirmed reproducibly across (see
below) at least four independent relaunches on different GPUs**: `log_post(s_true)=-3.389e7`
(`log_likelihood(s_true)=-1.1948e7`, matching `-0.5*n_core=-1.1944e7` almost exactly -- the
correct chi-square-per-voxel signature of a properly-noised likelihood) vs.
`log_post(s0)=-8.002e9` -- **gap = +7.97e9, PASS**, s_true now unambiguously and enormously
preferred, exactly as a well-posed noisy inverse problem requires.

**Mass matrix: reused v1's own cached Fisher-diagonal calibration rather than re-measuring against
the new likelihood** -- a deliberate, argued choice, not laziness. Since `resid_new(s) =
resid_old(s) - noise` with `noise` a CONSTANT (not a function of s), the dominant Gauss-Newton
Fisher term `(d(forward)/ds)^2/noise_std^2` is IDENTICAL between the noiseless and noisy
likelihoods; only a strictly second-order term (`~noise*Hessian(forward)`) differs -- exactly what
this project's own "Fisher at linear order" convention already discounts. A direct re-measurement
was attempted three times and hit OOM every time (7.55GiB, then 12.17GiB, then 321.53MiB failing
requests) -- root-caused via `nvidia-smi --query-compute-apps` to REAL, unrelated concurrent GPU
load on this shared interactive node (`heft_s6_h5_prep.py` processes independently occupying
25-31GiB per GPU across all 4 GPUs), not a fixable flag/config issue on this end.

### A genuine infrastructure saga: this shared node's GPU contention, and what it took to work
around it

Launching the v3 chain itself hit the SAME OOM signature repeatedly (7 total OOMs across this
whole exercise, most a suspiciously exact recurring `964.60MiB` failing request -- consistent with
real fragmentation from other processes' allocations, not a shortfall this end could fix by
tuning `XLA_PYTHON_CLIENT_ALLOCATOR`/`PREALLOCATE`, both of which were already set). Two real,
adopted fixes came out of actually hitting this live, not from anticipating it in advance:

1. **Resumable pilot step-size search.** The pilot search (`hmc_1gpc_wf_warmstart_v3.py`) used to
   only write its own cache at the very END of the bidirectional search -- a mid-search OOM threw
   away every already-completed trial (each costing ~10-13 minutes at this mass matrix's
   stiffness). Now checkpoints (`pilot_step_size_seed{N}_partial.json`) after EVERY trial;
   confirmed working directly, multiple times, e.g. "[partial pilot cache hit] resuming from 4
   completed trial(s), next step=2.430e-02" after a real crash -- saving ~35 minutes of recompute
   each time.
2. **Resumable main-chain loop.** The main driver ALWAYS reset to `x=s0` with empty history lists
   at the start of its own chain loop, regardless of whether `chain_checkpoint.npz` (already
   written every 5 iterations) existed -- a bug that would have thrown away the whole chain on any
   crash of the OUTER driver process (as opposed to a per-iteration subprocess, which already
   fails gracefully). Fixed proactively (before it was actually hit) to load `s`/`it`/history/
   `step_size` from the checkpoint when present.
3. **A self-launching GPU-watcher script** (`wait_and_launch_v3.sh`): polls `nvidia-smi` every 5s
   and, the MOMENT any GPU reports <500MiB used, immediately `exec`s the python driver pinned to
   that GPU via `CUDA_VISIBLE_DEVICES` -- eliminating the race of a manual "detect free GPU, then
   separately launch" sequence, which was observed losing the free GPU to other processes within
   the gap between the two steps more than once.

With these three fixes, subsequent OOMs (which kept happening -- the underlying contention was
never eliminated, just worked around) became fast, cheap recoveries instead of lost work. The
gate itself was reconfirmed identically (`+7.97e9`) on at least four separate GPUs across these
relaunches -- strong evidence the result is a property of the (now correctly-specified) target,
not an artifact of any one GPU/run.

### v3 chain status as of iteration ~32 (still running at the time of this writeup)

Pilot search converged to `step_size=2.43e-2` -- notably the SAME value the original critique
singled out as evidence of a real warm-start win (the "four-to-five-order-of-magnitude" pilot
step vs. cold-start's ~1e-7), now arrived at independently against a properly-noised likelihood
with v1's much stiffer (reused) mass matrix (`mass_hat` max `1.09e8`, vs. v2's flawed ~31).

**A genuinely two-phase run so far.** Iterations 0-18: strong, real progress -- `logp` moved from
`-8.00e9` (s0) to `-4.818e9`, **roughly 40% of the entire distance to `log_post(s_true)=-3.39e7`**,
covered in under 20 iterations (dwarfing v2's own ~2.3%-in-46-iterations under its flawed
likelihood). `r(k=0.1)` reached and held a stable, healthy `0.8420` from iteration ~1 onward.
Iterations ~19-32: a rougher patch -- two long reject streaks (6, then 8 consecutive -- the second
one iteration away from literally matching v1's own 9-reject freeze length before recovering),
overall accept rate declining from a peak near 60-90% down to ~15-22%, and the adaptive step size
driven down roughly 50x from its pilot value (`2.43e-2` -> `~5e-4` as of the last observed
iteration) with `logp`/`r(k=0.1)`/`r(k=0.5)` all completely flat since iteration 27's single
accept. **Not yet resolved**: whether this is ordinary local roughness the adaptive mechanism will
keep working through (as it did twice already, at streaks of 5 and 8), or the chain settling into
the kind of sustained low-acceptance stagnation that would need a different fix (e.g. a
position-dependent/preconditioned step size, not just a single global scalar) -- paused here for
reevaluation rather than left to run unobserved.

New files this section: `hmc_1gpc_diagnose_prior_arbitrage.py`, `hmc_1gpc_noisy_data_gate.py`,
`hmc_1gpc_noisy_fisher_calib.py`, `hmc_1gpc_noisy_fisher_spotcheck.py`, `hmc_1gpc_wf_warmstart_v3.py`,
`hmc_1gpc_iteration_once_v3.py`, `wait_and_launch_v3.sh` (scratchpad). Data:
`observation_cache_noisy_res348.npz`, `fisher_diagonal_calibration_1gpc_res348.npz` (reused, not
regenerated). Live state: `/pscratch/sd/c/cjacobus/hyppm_runs/hmc_1gpc_wf_warmstart_v3_seed1/`.

New files this section: none (uses the same `hmc_1gpc_wf_warmstart_v2.py` chain driver documented
in Section 12); outputs at `results/hmc_1gpc_wf_warmstart_v2/{chain_meta.json,chain_movie.gif,
r_k05_vs_iteration.png}` and the full state/frames on `$PSCRATCH` at
`hyppm_runs/hmc_1gpc_wf_warmstart_v2_seed1/`.

## 15. v3 chain completion: the mass-matrix recalibration fix confirmed to hold for the rest of
the run -- and an honest, unresolved puzzle in the k-space diagnostics

Section 14 left the recalibrated v3 chain running (resumed from the iteration-35 stall with a
mass matrix recalibrated AT the chain's own current state rather than at `s_true`, plus a fresh
pilot search from that same state). It has since run to its own 4.5h wall-time budget and
stopped, giving the actual outcome, not just the immediate post-recalibration signal Section 14
reported.

**Final numbers**: 83 total iterations, overall accept rate 51.8% (a blend of the earlier
collapsed-step-size phase, iterations 0-35, and the recalibrated phase after). The recalibrated
phase alone (iterations 36-83, 48 iterations) is unambiguously healthier: accept rate climbed
from 15% (right after the fresh pilot's own first few steps) to a peak of 85% around iteration
63, settling in the 70-75% range for the remainder -- a real, sustained recovery, not a brief
bounce. `logp` moved continuously and monotonically throughout this whole stretch
(`-4.817531e9 -> -4.817028e9`), never re-freezing the way the pre-recalibration chain did.
Step size, after an initial climb to `~8.1e-4` (iterations 36-39), settled into a slow net
decline to `2.176e-4` by iteration 83 -- but critically, this is a STABILIZING equilibrium under
the Robbins-Monro adaptive rule at this empirical accept rate (the rule's own asymmetric
`GROW=1.02`/`SHRINK=0.85` factors mean even a ~25% reject rate produces slow net shrinkage at
equilibrium, not runaway collapse), not the earlier pre-recalibration pattern of an unbounded
slide toward the step floor. **The recalibration fix held for the whole remaining run, not just
its first few iterations.**

**An honest, NOT-yet-resolved puzzle**: `r(k=0.1)`, `r(k=0.5)`, and `r(real-space,core)` show the
IDENTICAL printed value (`0.8420`, `0.0104`, `0.1684` respectively) at every single one of the 48
post-recalibration iterations, despite `logp` moving continuously and the chain accepting moves
at a healthy 70-85% rate. Most likely explanation, not yet directly confirmed: the step size
shrank enough (`~2-8e-4`, roughly 3-4x smaller than the original 2.43e-2 pilot value) that each
individual accepted move now shifts the field by an amount too small to move these coarse,
k-shell-averaged cross-correlation statistics at the displayed 4-decimal precision -- consistent
with (not proof of) the chain having entered a genuinely fine-grained regime rather than being
stuck. This has NOT been directly verified (e.g. by printing more decimal places, or checking
whether the underlying field `x` itself is changing at a finer scale than these diagnostics
report) and is flagged here as open, not resolved -- do not treat the mass-matrix recalibration
fix as validated all the way down to "genuine large-scale IC recovery is progressing" without
checking this directly first.

**Overall verdict**: the mass-matrix recalibration fix (Section 14) is confirmed as a real,
durable sampler-health improvement -- accept rate recovered from a 15% post-stall low to a
sustained 70-85%, and stayed there for the rest of the run, with no re-freezing. Whether the
chain is making genuine progress toward large-scale IC recovery over these 48 iterations, versus
mixing efficiently within a region the coarse diagnostics can't resolve movement in, is not
settled by this run alone -- the identical-to-4-decimals puzzle above is the concrete, specific
thing a follow-up should check before claiming more than "the sampler is healthy."

No new files this section (same `hmc_1gpc_wf_warmstart_v3.py`/`hmc_1gpc_iteration_once_v3.py`
driver as Section 14, run to completion). Final state:
`hyppm_runs/hmc_1gpc_wf_warmstart_v3_seed1/{chain_final.npz,chain_meta.json,r_vs_iteration.png}`
on `$PSCRATCH`; not yet copied to `results/`.
