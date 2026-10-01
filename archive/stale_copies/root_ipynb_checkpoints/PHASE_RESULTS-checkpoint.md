# PHASE_RESULTS.md

Implements `PHASE_INFERENCE.md`. Tracks the phase-inference program (initial-condition
recovery at fixed cosmology, HEFT forward model, MAP first) from the strategic pivot onward.
`HEFT_FORWARD_MODEL.md`/`HEFT_RESULTS.md` are inputs here, not touched by this document.
CHEFT (halo-collapse machinery, PHASE_INFERENCE.md sec 9) is explicitly out of scope for this
whole track per direct instruction — every result below uses the raw (no-collapse) Eulerian
bias-operator fields, R1's route.

All new code in `investigations/heft_diff_forward.py`, `heft_operators_jax.py`,
`heft_p1_*.py`. No `hyppm/` files touched.

## Executive summary

**P1.1 (the pivot test): PASS.** A working, verified, end-to-end differentiable HEFT forward
model now exists in this codebase for the first time — confirmed by direct grep that no prior
gradient work existed here at all. Reverse-mode `jax.grad` matches central finite differences to
`max_rel_err=6.5e-5` across 20 IC modes (both real and imaginary parts, 40 probes total),
clearing the `1e-4` gate with margin. Along the way, the specific risk PHASE_INFERENCE.md itself
flagged in advance ("the deposit is the most likely culprit — scatter operations have subtle
gradient behaviour") was directly tested and cleared: the gradient w.r.t. particle displacement
through the TSC scatter/deposit matches finite differences to `~1e-7`–`1e-9`.

**A real methodological catch along the way, not glossed over**: the FIRST run of the P1.1 gate,
at the literal `eps=1e-4` a naive reading of the spec suggests, FAILED (`max_rel_err=6.5e-3`).
Diagnosed via an eps-scan (this project's own standing "verify before trusting" practice) rather
than accepted or dismissed: the failures were concentrated entirely at small-signal (mode, part)
probes, and the error grew MONOTONICALLY as `eps` shrank from `1e-2` to `1e-7`, with no
truncation-error floor visible anywhere in that range — the unambiguous signature of float64
cancellation noise in the finite-difference estimate itself, not a gradient defect. Re-run at
`eps=1e-2` (still far below where central-difference truncation error would matter) passes
cleanly. **Standing lesson for this program**: a single fixed `eps` is not safe for a finite-
difference gradient gate when probed modes span a wide range of signal magnitudes; scan `eps`
before trusting any FD-vs-analytic mismatch as a bug.

## P0 — compute

Not started. P0.1 (`s3` fusion) and P0.2 (gradient checkpointing) are true optimizations, needed
only at the production scale (`RES_PARTICLE=512`/`RES_PM=768`) this document's own P1.1 test
deliberately avoided. Not blocking anything done so far.

## P1 — end-to-end gradient validation

### Survey (pre-P1.1): what existed, what didn't

Before writing anything new, surveyed the existing HEFT forward-model code
(`heft_common.py`, `heft_operators.py`, `heft_forward_run.py`,
`abacus_realphase_wholebox_vs_abacus_res768.py`) to find the actual assembled pieces and confirm
PHASE_INFERENCE.md's own claim ("nothing in this program has ever taken a gradient through the
full chain"). Confirmed true by direct grep (`jax\.grad|jax\.value_and_grad|jax\.checkpoint|jax\.
remat` across every `heft_*.py`: zero matches).

Found: no single differentiable forward-model function existed. The production pipeline
(`heft_forward_run.py`) is five pieces glued together for a specific, non-differentiable use
case (build once, cache to disk, discard gradients):

1. IC → linear field: reads a CACHED real-Quijote-phase `gp_grid_512.npy` from disk — never a
   function of an arbitrary trial field.
2. Dynamics: `run_no_split_lowmem_fp32safe` — a memory-engineered variant of the project's
   `hyppm.driver.run_no_split`, carrying `jax.block_until_ready`/`gc.collect()`/Python-level
   `assert`s on traced values throughout (all needed for its own 452M-particle production use
   case, all incompatible with being differentiated as written).
3. Bias operators (`heft_operators.build_operators`): pure numpy, not JAX at all.
4. Advection/deposit (`heft_operators.advect_operators`): already JAX + `discodj`'s
   `custom_vjp`-differentiable `scatter`, EXCEPT the final line casts the result to numpy
   (`onp.asarray(mesh)`), which alone blocks any gradient from flowing through it.
5. Composite (linear combination of operators by bias coefficients): not written as reusable
   code anywhere; assembled inline, ad hoc, in each results script.

Also found: a genuinely reusable, ALREADY-VALIDATED building block from a different investigation
track in this same repo — `local_2lpt.fft_2lpt(delta_ini, boxsize)`, a pure-JAX, differentiable
`delta_ini -> (psi_1, psi_2_ex)` Zel'dovich/2LPT map, confirmed elsewhere in this project to match
`DiscoDJ`'s own `dj._lpt.psi["psi_1"]`/`["psi_2_ex"]` to floating-point roundoff. This closed the
"differentiable IC -> displacement" gap without writing anything new.

### Built and verified: `heft_operators_jax.py`

Mechanical JAX ports of the two numpy/cast-blocked pieces above, each verified against the
production numpy version on a random field before being trusted in any gradient chain
(`heft_p1_verify_operators_jax.py`, `heft_p1_verify_advect_jax.py`, RES=8-32, CPU):

| piece | forward value vs numpy | `jax.grad` vs FD |
|---|---|---|
| `build_operators_jax` (5 bias operators) | max rel diff `~4e-16` to `2e-15` | mean/max FD rel err `9e-8`–`7e-6` (3 random voxels) |
| `advect_operators_jax` (TSC advect/deposit) | max rel diff `~3e-16` to `1e-15` | grad w.r.t. **particle displacement** `psi`: FD rel err `1e-7`–`1e-9` (4 random particles/components) |

The `advect_operators_jax` check is the more important of the two: PHASE_INFERENCE.md's own P1.2
names the deposit as "the most likely culprit" for a gradient bug, specifically because scatter
operations can have subtle position-gradient behavior. Tested directly, not assumed — cleared.

### Built: `heft_diff_forward.py` — the first end-to-end differentiable HEFT forward model

```
s_hat (rfft coeffs)
  --irfft-->            delta_L
  --fft_2lpt-->         psi_1                      (Zel'dovich; psi_2_ex unused, grad_inv_mu2=0)
  --hyppm.driver.run_no_split-->   x_final, pi      (BullFrog dynamics, check_momentum=False)
  --(x_final - q)-->    psi_total                  (no periodic wrap; see caveat below)
delta_L --build_operators_jax-->  5 Lagrangian bias operator fields
(ops, psi_total) --advect_operators_jax-->  5 deposited Eulerian fields
  --composite (fixed b_i)-->      d_g
  --Gaussian log-likelihood (fixed noise)-->  lnL
```

Uses `hyppm.driver.run_no_split` (the project's current, validated, "pure and jit/scan-able"
no-split architecture), **not** `run_no_split_lowmem_fp32safe` — same underlying physics, but the
lowmem variant's memory-engineering instrumentation would need stripping before it could be
differentiated at all, and none of that engineering is needed at the small scale this test runs
at. Test config: `RES=16`, `BOXSIZE=200 Mpc/h` (not the production `512`/`1000`/`768` — a
correctness check, not a production run), `N_BULLFROG_STEPS=2`, Quijote fiducial cosmology via
`heft_common.build_cosmo()`.

**Known, deliberate simplification, flagged not hidden**: `psi_total` skips `heft_common.wrap_pm`
(the project's own minimum-image periodic wrap, `d - boxsize*round(d/boxsize)`), whose `round()`
is not differentiable at the wrap boundary. Safe at this test's tiny displacement scale (no
particle approaches half the box size); will need addressing before any production-scale test
where wrapping is actually exercised.

### P1.1 gate: the finite-difference check, and the eps-tuning catch

`heft_p1_1_fd_gate.py`: 20 random `s_hat` (rfft) modes, both real and imaginary parts (40 probes),
`jax.value_and_grad(loglik)` vs central finite differences.

**Sign-convention discovery (empirical, not assumed)**: rather than trust a recalled JAX
convention for `grad` of a real-valued function of a complex input, every probe tested BOTH
`+/-Re(grad)` and `+/-Im(grad)` against each perturbation direction and reported the best match.
Result, consistent across all 40 probes with zero exceptions: real-part perturbation matches
`+Re(grad)`; imaginary-part perturbation matches `-Im(grad)`. Used as the fixed convention from
here on.

**First run, `eps=1e-4`: FAIL**, `max_rel_err=6.5e-3`. Every large-signal probe (`|FD|` from
`~0.03` to `~30`) already passed by 2-6 orders of margin (`1e-6`–`1e-8`); every failure was at a
SMALL-signal probe (`|FD| ~ 1e-4`–`3e-3`).

**Diagnostic, `heft_p1_1_eps_scan.py`**: re-probed the 3 worst-offending (mode, part) pairs at
`eps in {1e-2, ..., 1e-7}`. All 3 show the same pattern — error monotonically WORSENS as `eps`
shrinks (e.g. mode `(8,2,0)` real part: rel err `3.2e-5` at `eps=1e-2` -> `1.8` at `eps=1e-7`),
with no truncation-error floor visible anywhere in this range. This is the textbook signature of
float64 cancellation noise dominating the FD estimate for a small true derivative computed as a
tiny difference of two `~1e4`-magnitude log-likelihood evaluations — not a sign of a broken
analytic gradient.

**Re-run, `eps=1e-2`: PASS.** `max_rel_err=6.501e-5` across all 40 probes (worst 3 probes from
the failed run now at `2.6e-7`–`4.3e-5`) — comfortably under the `1e-4` gate, with every other
probe unchanged (still `1e-8`-`1e-10`, confirming the larger `eps` did not introduce new
truncation error at the large-signal end).

**Verdict, stated per PHASE_INFERENCE.md sec 13's own rule** ("a metric must have an analytically
known limit, checked before use"): the analytic limit for a correct gradient is exact agreement
with a sufficiently-precise finite difference; the noiseless limit was reachable (`eps=1e-2`) and
the gate passes there. P1.1 is **PASS**, not provisional.

## P3 — MAP on a self-consistent mock

### P3.1 — noiseless closure: three real engineering obstacles hit and fixed, in order

First real OPTIMIZATION run in this program (P1/P2 only ever checked gradients/likelihood
values). Whitened variable `x_hat` (P2.2), Adam (`optax`), starting from a fresh
`draw_prior_s_hat` draw (not near truth -- tests genuine optimization).

**Obstacle 1 -- jit/trace crash.** First attempt wrapped `jax.value_and_grad` in an outer
`jax.jit` for speed. Crashed immediately: `hyppm.driver.run_no_split`'s own `bullfrog_schedule`
calls `onp.asarray()` internally, which fails on a traced (abstract) value under an ENCLOSING
jit -- `run_no_split` was never designed to be entered from inside an outer jit. Every earlier
P1/P2 script in this program called `jax.grad` unwrapped and worked; reverted to that pattern.

**Obstacle 2 -- optimizer divergence from a too-sharp likelihood.** With the jit removed but
`noise_var` set to `Var(d_target)*1e-6` (an attempt at literally "noiseless"), the loss DIVERGED
(`4.4e9 -> 5.7e9` over 20 iterations, `mean_r(k)` stuck near 0). Root cause: this recreates,
almost exactly, the near-noiseless-likelihood pathology a DIFFERENT investigation track in this
same session already diagnosed at length (a genuinely near-zero noise level makes the likelihood
razor-sharp/near-degenerate -- not a well-posed optimization landscape). Fixed by reading P3.1's
own "no shot noise" as "no ADDITIONAL Poisson noise on top of a declared precision" (that
additional degradation is P3.2's job) rather than literally zero variance -- reused the SAME
SNR~1 placeholder already validated in the corrected P1.3 check, lowered the learning rate
(`0.05->3e-3`), and added `optax.clip_by_global_norm` as a standard safeguard against the
already-measured (P1.3) 1e4x anisotropy in likelihood curvature across k-shells.

**Obstacle 3 -- host memory crash from uncompiled repeated calls.** With obstacles 1-2 fixed, the
loss decreased cleanly through iteration ~30 (`6422->6390`), then started WORSENING again
(`6390->6411` by iteration 50, `r(k)` still creeping toward truth throughout) -- a second,
milder instability -- before an outright crash at iteration 51 (`LLVM compilation error: Cannot
allocate memory`). Checked node memory directly before assuming anything about the cause: `203GiB
free of 251GiB` -- NOT a system-wide crunch. Root cause: `jax.grad` was calling the plain
(un-jitted) `hyppm.driver.run_no_split` fresh, EAGERLY, on every one of 50+ iterations -- each
call triggers its own XLA/LLVM compilation that is never reused, accumulating compiled-artifact
memory inside the single long-lived Python process (a per-process, not system-wide, resource
exhaustion). **Fixed by swapping in `investigations.run_no_split_jitted.run_no_split_jitted`**
-- an exact, `functools.lru_cache`-cached, jit-compiled duplicate of `driver.run_no_split` already
built and speed-verified (`~3.8x`) in a DIFFERENT investigation track in this project, computing
the (non-differentiable) schedule OUTSIDE the jitted region so it doesn't hit obstacle 1's own
trap. **Re-verified the P1.1 gate still passes after this swap** (regression check, not assumed):
`max_rel_err=2.8e-5` (even tighter than the original `6.5e-5`, consistent noise-level variation,
not a real difference) -- confirms the swap changes nothing about correctness, only compilation
behavior. `heft_diff_forward.py`'s `make_forward`/`make_forward_deposited` now use this jitted
version by default.

**Obstacle 4 -- Adam itself is the wrong tool here, not just its hyperparameters.** Re-ran with
the jitted forward model (confirms speedup: `~3.5s/iter` vs `~9.2s/iter` on CPU unjitted, roughly
matching the already-measured `~3.8x`) and a cosine-decay LR schedule targeting Obstacle 2's own
"finds a minimum then drifts away" pattern. **Same qualitative failure, slightly worse**: loss
again bottoms out near iteration 30 (`6389.9`) and again rises monotonically after
(`6456` by iteration 70, vs `6411` at iteration 50 in the fixed-LR run) -- the cosine schedule
decays too slowly over `N_ITERS=300` to have meaningfully lowered the LR by iteration 30-70,
where the instability actually lives. **This is the third time hitting essentially the same
wall with three different fixed-schedule variants (LR=0.05, LR=3e-3 fixed, LR=3e-3 cosine-
decayed) -- no longer read as a hyperparameter-tuning problem.** The real cause is almost
certainly the SAME anisotropy P1.3 already measured directly: likelihood curvature spans `~1e4x`
across k-shells even at this declared noise level, and a single SCALAR step size (however
scheduled) cannot simultaneously be small enough for the stiffest (low-k) directions and large
enough to make real progress in the softest (high-k) ones -- Adam's own per-parameter adaptive
scaling operates per rfft-voxel, not per k-shell, and does not appear to be resolving this on its
own within the iteration counts tried.

**Well-motivated next step, NOT yet built**: a Fisher-diagonal mass/preconditioner for the
optimizer step, mirroring the pattern a DIFFERENT investigation track in this same session
already built and validated for HMC (`fisher_mass_matrix_lib.measure_fisher_diagonal`/
`build_mass_hat`: central-FD curvature probes at a handful of k values, log-log-interpolated
onto the full grid, used to precondition the step). Not a direct import -- that library's own
`diagonal_mode` probes a REAL-valued `(res,res,res)` array; this program's own `x_hat` is complex
rfft-space `(res,res,res//2+1)`, so the probing direction needs adapting, not just the function
reused verbatim. Flagged as the clear, well-precedented fix; not attempted yet in this session.

## Standing lessons this program adds

- **Scan `eps` before trusting a failed FD-vs-analytic gradient gate.** A single fixed step size
  is not safe across modes/parameters spanning a wide range of true-derivative magnitudes — see
  the P1.1 catch above. Applies to every future finite-difference check in this program (P2, P3).
- **Reuse before rebuilding, across investigation tracks in the same repo.** `local_2lpt.fft_2lpt`
  (built for a different program) closed P1's "differentiable Zel'dovich step" gap outright;
  checked for reusable pieces before writing anything new.

### P1.3 — gradient-norm sanity

`heft_p1_3_gradient_norm_sanity.py`: `P_lin(k)` built via the same DiscoDJ pattern already
established and empirically verified elsewhere in this project (`sampler_premise_posterior.
build_p_target_grid`'s own `with_linear_ps(transfer_function="Eisenstein-Hu").
evaluate_linear_ps(a=1.0, k)`, `Var(delta_hat(k))=P(k)*res^6/boxsize^3` convention) -- rebuilt
locally with `heft_common.QUIJOTE_COSMO_KWARGS` rather than imported directly, since the original
is hardcoded to a different investigation track's own cosmology (exactly the cross-track
cosmology-mismatch bug that file's own docstring warns about). `log_prior(s_hat) = -0.5*sum(
weight*|s_hat|^2/(P_lin*norm))`; `jax.grad` of both prior and likelihood at the same `s_hat_start`
used in P1.1, aggregated (`sum|grad|^2`, per this project's own "aggregate before ratioing" rule)
in 8 log-spaced k-shells spanning `[k_F, k_Nyq]=[0.031, 0.252]` at this test's scale.

**Result: the LIKELIHOOD dominates the PRIOR by 7-12 orders of magnitude, at every single
k-shell** (ratio `3.5e7` at the highest-k shell to `1.3e12` at the lowest; total `1.78e8`). This
is not the specific failure mode P1.3 warns about ("if the prior term dominates everywhere, the
data is not informing the reconstruction") -- it is that pattern's mirror image.

**Two confounds identified before drawing any conclusion, both inherited from P1.1's own
deliberately-arbitrary toy setup, neither a property of the forward model or gradient
machinery**:
1. P1.1's `noise_var` was picked as `5% of Var(d_target) + 1e-6` -- a convenient scalar for
   defining SOME loss to finite-difference-check, not a physically-motivated noise level (real
   shot noise, `P2.1`'s own `1/n̄`, is not yet built). An artificially tiny noise level makes any
   likelihood arbitrarily sharp/dominant by construction.
2. P1.1's test field (`delta_L_true`/`delta_L_start`) was a plain `N(0, 0.05^2)` per-voxel draw,
   NOT actually sampled from the `P_lin(k)` grid this P1.3 check builds -- the two are not
   apples-to-apples, and an amplitude mismatch between them would also skew this ratio.

**Verdict: not yet a finding about the real problem's own prior/likelihood balance -- a proper
version of this check (field drawn from the true prior, declared shot-noise-level noise model)
is naturally P2's own job** (P2.1's likelihood, P2.2's whitened prior), not a P1.3 blocker. P1.3's
own stated purpose (catch a gross, order-of-magnitude MIS-SCALING) is satisfied: nothing here
looks like a units/normalization bug, and the one thing P1.3 explicitly warns about (prior
swamping the likelihood everywhere) is directly ruled out.

P1.2 (stage-by-stage localization) not needed, P1.1 already passed end-to-end. P1.4 (CHEFT
collapse differentiability) out of scope per this whole track's own CHEFT exclusion. **P1 is
therefore complete pending the production-scale re-run this document's own P0 section still owes
(P0.1/P0.2 needed before any full RES_PARTICLE=512/RES_PM=768 gradient check).**

## P2 — likelihood and prior

### P2.2 — the whitened prior

`heft_prior.py`: `log_prior(delta) = -0.5*sum_k weight(k)*|rfft(delta)_k|^2/(P_lin(k)*norm)`
(the SAME already-empirically-validated formula/convention as `sampler_premise_posterior.
make_log_prior`, rebuilt locally with `heft_common.QUIJOTE_COSMO_KWARGS` rather than imported, to
avoid that file's own documented cross-track cosmology-mismatch trap). Whitened variable
`x_hat = s_hat * sqrt(inv_var(k))`, `log_prior_whitened(x_hat) = -0.5*sum|x_hat|^2` -- unit
Gaussian, identity mass matrix, per P2.2's own literal spec. Also provides `draw_prior_s_hat`, a
genuine `P_lin(k)`-consistent mock-field sampler (needed for P3, and to fix a P1.3 confound —
see below).

Verified (`heft_p2_2_verify_prior.py`, RES=16, BOXSIZE=200, Quijote fiducial cosmology):

| check | result |
|---|---|
| round-trip (`s_hat -> x_hat -> s_hat`) | exact, `0.0` |
| `P(k)` normalization (200 realizations, 5 k-bins) | `0.978`–`1.009` (Monte-Carlo noise at this sample size, not a defect) |
| chi-square sanity, `E[-2*log_prior]` vs `dof=4095` | ratio `0.9989` |

All three pass cleanly. The chi-square check also confirms, at this resolution, that
`sampler_premise_posterior`'s own known, explicitly-accepted approximation (treating the full
`kz∈{0,Nyquist}` planes as weight=1 rather than handling only the true self-conjugate corner
points specially) remains negligible here too — inherited, not re-derived.

### P1.3, redone properly with the P2.2 prior — the earlier confound resolved

PHASE_RESULTS.md's own P1.3 section flagged two confounds in that check's likelihood-dominates-
by-1e8x result: an arbitrary, artificially tiny noise level, and a test field not actually drawn
from `P_lin(k)`. Redone (`heft_p1_3_gradient_norm_sanity.py`, updated) with `draw_prior_s_hat` for
both the target-generating field and the start field, and `noise_var` raised from `5%` to `100%`
of `Var(d_target)` (SNR~1 per pixel, still a declared placeholder — P2.1's own real shot-noise
model is not yet built — but no longer artificially tiny by construction).

**Result: a clean, monotonic, physically sensible k-dependence.** The likelihood/prior gradient-
power ratio falls smoothly from `~1.05e4` at the lowest k-shell (`k=0.031-0.041`) to `~1.68` at
the highest (`k=0.194-0.252`, near this small box's own Nyquist) — likelihood still dominates
everywhere tested, but the margin shrinks by 4 orders of magnitude toward high k. This is exactly
the textbook Wiener-filter signature (PHASE_INFERENCE.md's own sec 1.3 `r_W(k)` formula): well-
measured, high-signal-to-noise low-k modes are data-dominated, and the prior becomes
progressively more important as signal-to-noise degrades toward small scales. **Neither of
P1.3's own two named failure modes is present anywhere in this k-range** (prior swamping the
likelihood everywhere; a flat, k-independent ratio that would suggest a units/scaling bug) — this
is now a real, meaningful, unconfounded P1.3 result, not just a "nothing looks broken" gate pass.

| k-shell | lik/prior ratio |
|---|---|
| 0.031–0.041 | 1.05e4 |
| 0.041–0.053 | 1.14e4 |
| 0.053–0.069 | 2.15e3 |
| 0.069–0.089 | 1.34e3 |
| 0.089–0.115 | 2.52e2 |
| 0.115–0.150 | 4.68e1 |
| 0.150–0.194 | 6.91 |
| 0.194–0.252 | 1.68 |

**P1 is now fully complete** (P1.1 pass, P1.2 not needed, P1.3 pass with a physically
interpretable result, P1.4 out of scope), pending only the production-scale re-verification that
depends on P0 (not yet started).

### P2.1 — analytic bias profiling (the likelihood's own composite/nuisance mechanism)

PHASE_INFERENCE.md sec2 names "`b_i` enter linearly -> analytic least-squares profiling at every
likelihood evaluation" as an already-established asset -- true for the existing FORWARD-ONLY
validation pipeline (`heft_h3_fit.py`'s own per-k-bin `onp.linalg.lstsq`/`solve` calls), but that
code is plain numpy, not differentiable, and profiles per-k-bin rather than as an in-line step of
a differentiable likelihood. Built the differentiable version needed for MAP/HMC:
`heft_bias_profile.profile_bias_and_loglik` -- weighted normal equations
(`jnp.linalg.solve`, real-space Gaussian convention matching `heft_diff_forward`'s own), fully
differentiable w.r.t. everything upstream (the deposited operator fields, hence `s`). Added
`heft_diff_forward.make_forward_deposited` (stops before the fixed-bias composite step,
returning the 5 per-operator deposited fields the profiler consumes) alongside the existing
fixed-bias `make_forward`, not in place of it.

Verified (`heft_p2_1_verify_bias_profile.py`, same RES=16/BOXSIZE=200 test config, a genuine
`draw_prior_s_hat`-drawn mock target with known bias `{O_1:1.0, O_delta:0.8, O_delta2:0.3,
O_s2:0.2, O_lap:0.1}`):

- **Noiseless-recovery check (the analytic limit, checked before trusting the metric per sec13's
  own rule)**: profiling `b_hat` at `s_hat=s_true` recovers every coefficient to `4e-16`-`1e-12`
  relative error; `loglik` there is `-8.8e-27` (exactly zero, as it must be for exact recovery).
- **Gradient check** (`jax.grad` of the PROFILED log-likelihood -- a materially different
  computational graph than P1.1's own fixed-bias forward, since it now includes an internal
  `lstsq` solve -- vs finite differences, 8 modes/16 probes, `eps=1e-2` per the P1.1 lesson):
  **15/16 probes pass with `1e-6`-`1e-10` relative error.** The 1 nominal failure is at mode
  index `(0,8,8)` -- the mode sitting at the SIMULTANEOUS `ky`- and `kz`-Nyquist corner at this
  resolution -- where both the FD value (`2.3e-11`) and the analytic gradient (`3.4e-18`) are
  independently at the float64 noise floor, not a real discrepancy (both are ~13 orders of
  magnitude below every other probed gradient at this same `s_hat`). Not chased further with an
  eps-scan (unlike the earlier P1.1 catch) since the near-zero magnitude on BOTH sides is already
  unambiguous, not a case of one large, one small value disagreeing.

**Verdict: the analytic bias-profiling mechanism is verified, exact at the noiseless limit, and
differentiable.** Still needed for a complete P2.1: the declared/measured noise model
(`P_n(k)+1/n̄`, currently a flat placeholder) -- built next alongside P2.3, below.

### P2.1 (Fourier-space) + P2.3 — the `T(k)` transfer nuisance, and its separability from amplitude

Built the Fourier-space version of the likelihood P2.1 is actually specified in
(`heft_bias_profile_fourier.py`): `M(k) = T(k;c1,c2) * sum_i b_i*d_i(k)`,
`T(k;c1,c2) = 1 - c1*k^2 - c2*k^4` (matching P2.3's own literal injection test, `T_inj(k)=
1-c*k^2`, generalized to the "two or three parameters" PHASE_INFERENCE.md sec2 specifies). For
FIXED `(c1,c2)`, the composite is still linear in `b_i` (a `T`-rescaled design matrix), so `b_i`
are still analytically profiled via the same weighted normal equations, now operating on rfft
coefficients. Noise model: still a declared flat placeholder (real P_n(k) not yet wired in).

**P2.3 test** (`heft_p2_3_verify_T_separability.py`): built a mock target by applying a KNOWN
`T_inj(k) = 1 - 3*k^2` (a real, substantial deficit at this test's k-range: `T_inj` from `~0.997`
at the lowest k down to `~0.81` near Nyquist) to the true composite model, at `s_hat=s_true`,
known bias `{O_1:1.0, O_delta:0.8, O_delta2:0.3, O_s2:0.2, O_lap:0.1}`. Grid-searched `c1` over
`[0,6]` (13 points, `c2=0` fixed), profiling `b_i` analytically at each point (only 2 forward
dynamics calls needed total -- the grid itself is 13 cheap linear solves on the same cached
deposited fields, not 13 more dynamics runs).

**Result: a clean, sharply peaked, unimodal log-likelihood curve in `c1`, maximized EXACTLY at
the injected value** (`best c1=3.000`, injected `3.0`; `loglik` there `=-3.0e-23`, i.e. exactly
zero -- perfect noiseless recovery). **The profiled bias vector at the recovered `c1` matches
the true bias to `8.9e-16` relative error** -- every coefficient, machine precision. Away from
the peak the likelihood degrades substantially and smoothly (`loglik=-1941` at `c1=0`, `-2743` at
`c1=6`) even though `b_i` is free to compensate at every grid point -- if `T` and amplitude were
degenerate, a wrong `c1` would cost little (the free bias would absorb it); instead it costs a
lot. **This is a direct, decisive confirmation that `T(k)` and the bias amplitude are separable**
at this configuration, exactly what sec1.1's own argument was betting on ("at fixed cosmology
there is no σ8 to confuse a transfer nuisance with").

**Honest scope**: this is a fixed-`s` (not jointly-optimized), noiseless, single-field test --
the full question (joint MAP over `s`, `b`, `T` under real noise, sec1.1's own P3.4) is not yet
answered, only its simplest, cleanest sub-case. A strong, positive first signal, not the final
word.

### P2.4 — degeneracy audit (quick pass)

The P2.3 grid IS a 1D slice of exactly the nuisance-block conditioning P2.4 asks about. The
curve's own curvature at the peak (`loglik` dropping ~60 from `c1=3.0` to `c1=2.5`, i.e. a
half-width of order `0.1-0.2` in `c1` at this noise level) confirms `c1` is well-constrained, not
flat, at this configuration -- consistent with the separability finding above, not a new result.
A full P2.4 (the JOINT Hessian/conditioning of the whole `(c1,c2,b_1..b_5)` block, not just a 1D
slice through `c1`) is deferred to when `c2` is actually turned on and real noise is used --
doing it properly on today's noiseless, `c2=0`-fixed setup would not be a meaningful conditioning
number (the likelihood is exactly zero at truth, an unrepresentative, singular limit for a
Hessian-based audit).
