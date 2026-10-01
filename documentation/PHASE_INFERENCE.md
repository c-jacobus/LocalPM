> **Status note (2026-10-01 docs consolidation):** Plan executed; superseded by documentation/PHASE_RESULTS.md. Its sec 13 standing rules are still cited. P3.2 (Poisson noise at n_bar=1.5e-4) remains open.

# PHASE_INFERENCE.md — v1

**Program:** Infer initial-condition phases from DESI-like galaxy data at fixed cosmology,
using Hyppm + HEFT as the differentiable forward model.

**Status:** This becomes the active program document. `HEFT_FORWARD_MODEL.md` (v2) is
retained as the forward-model validation record; its results are *inputs* here, not
ongoing work. `HEFT_RESULTS.md` Sessions 1–11 are the evidence base.

**Audience:** Claude Code. §§4–11 are the phase program. Read §0 and §1 first — §1 is the
argument for why this is tractable now, and it is load-bearing for every scoping decision
below.

---

## 0. Scope change

**In scope:** the initial-condition field `s(q)` at fixed fiducial cosmology. Bias
coefficients, a smooth transfer nuisance, and the stochastic amplitude are free and
marginalized. Everything else about the cosmology is held.

**Parked, not retired.** The σ₈ program (H5, §7 of v2) is parked with its result banked:
`Δlnσ8 = 1.3% ± 0.2%`, scale-independent, σ₈-independent to ~0.04% across the derivative
range, mechanism identified as an effective growth deficit, calibration route live
(SEM already 0.11% at two realizations). Also parked: the transferability program
(z, Ω_m, tracer dependence of the calibration), field-particle displacement error,
`res_pm` sweeps. None of these blocks phase inference — see §1.

**Retired, permanently.** The sixth operator (§5.2 of v2). A parameter-aligned error
cannot be absorbed by any nuisance-basis enrichment; this is structural, not a negative
measurement.

**Promoted to immediate.** The μ-wedge completion of the differentiator result. Five
sessions deferred, one to two days of work, and it completes the only publication-ready
result the program has. Do it first (§12), before any pipeline work.

---

## 1. Why phases are not forward-model-limited

This is the argument that makes the reorientation sensible, and it should be stated in
the paper as well as here.

### 1.1 The systematic is in the wrong direction to matter

Sessions 8–11 established `ΔM_⊥ ≈ −0.013 · S_⊥` with no k-dependence, where
`S = ∂M/∂lnσ8`. In plain terms: the model behaves like the truth evaluated at a σ₈ lower
by 1.3%. That is a **multiplicative amplitude offset**. A real multiplicative transfer
function does not move the argument of any Fourier mode. So:

- **Phase channel** (the argument of `s_k`): unaffected by the T deficit. Governed
  entirely by decorrelation, `1 − r`.
- **Amplitude channel** (the modulus of `s_k`): biased, by up to `1/T − 1 ≈ 3%` at high
  per-mode signal-to-noise, less where the prior dominates.

The program's headline risk lives in the amplitude channel. The deliverable lives in the
phase channel. Report both separately (§3) and the systematic becomes a bounded, quoted
effect rather than a blocker.

At fixed cosmology there is no σ₈ to confuse a transfer nuisance with, so a smooth `T(k)`
with two or three parameters can absorb the deficit outright. Whether `T(k)` is separable
from the IC amplitude given the prior is a real question, not an assumption — test it in
P3.4.

### 1.2 The forward model is 0.65% of the noise budget

Measured, not assumed: `P_n ≈ 43 (Mpc/h)³` after the W² correction (Session 5), against
`1/n̄ = 6575 (Mpc/h)³` for the validation halo sample. The forward model contributes
**0.65% of the total noise**. `P_n` could be an order of magnitude worse and the
reconstruction would barely move.

The reconstruction is shot-noise limited. That is the single most important fact for
scoping this program, and it is why field-particle displacement error, force resolution,
and the remaining accuracy items are all parked.

### 1.3 The reachable fidelity is set by the data, and you can compute it exactly

Per-mode Wiener-filter bound:

```
r_W(k) = sqrt( P_sig(k) / [P_sig(k) + 1/n_bar + P_n(k)] )
P_sig(k) = P_target(k)/W^2(k) - 1/n_bar
```

Every quantity on the right is already measured. Using the Session 3 `P_target` table
with the W² correction, indicative values for the validation sample:

| k | `P_sig` | `r_W` |
|---|---|---|
| 0.14 | ~10100 | ~0.78 |
| 0.27 | ~3300 | ~0.58 |
| 0.40 | ~1400 | ~0.42 |
| 0.62 | ~380 | ~0.23 |

Recompute these properly from the saved tables rather than trusting the arithmetic above.
For a DESI LRG-like sample at `n̄ ≈ 5e-4`, `1/n̄ ≈ 2000` and every number improves by
roughly a factor 3 in `P_sig/noise`.

**This curve is the gate.** The question is not "is the reconstruction good," it is
"does the reconstruction reach the Wiener bound the data allows." A pipeline at 90% of
`r_W` is doing its job; one at 40% has a defect regardless of how good `r` looks in
absolute terms.

---

## 2. Assets carried forward

Do not rebuild any of these:

- **H0.1–H0.9 integrity suite**, all passing. Extend, don't replace.
- **Operator construction** (§5.1 of v2), including the invariants form of `O_s2`.
- **CHEFT halo collapse** — but see §9 for the production problem.
- **TSC deposit, `res_pm/res_part = 1.5` non-commensurate, null window convention on both
  target and operators.** Consistency matters more than the convention itself.
- **`b_i` enter linearly** → analytic least-squares profiling at every likelihood
  evaluation. No MCMC dimensions for bias. This is a large practical advantage over
  HOD-based pipelines and should be stated in the paper.
- **`b_1 = 1` by number conservation**; `b_δ = b_1^L` with `1 + b_δ` equal to the
  large-scale Eulerian bias.
- **`b_E = 1.73–1.80`** measured directly from the floor catalog. Assert this at runtime.
  It is the check that caught the four-session `δ_L` sign error.
- **Measured `P_n(k)`** — the noise model is empirical, which is unusual and valuable.
- **`Δlnσ8 = 1.3% ± 0.2%`** as a quoted, bounded amplitude systematic.
- **The differentiator**: exact nonlinear velocity advection, 3× less decorrelation than
  the Zel'dovich baseline, two independent seeds.
- **All standing rules** (§11 of v2), especially the metric-limit rules.

---

## 3. Metrics (defines every gate below)

Let `s_true(k)` be the true IC field and `ŝ(k)` the MAP estimate or posterior mean.
All shell sums aggregated before ratioing.

### 3.1 Three channels, reported separately

```
r(k)     = sum Re[ s_hat conj(s_true) ] / sqrt( sum|s_hat|^2 * sum|s_true|^2 )
A(k)     = sqrt( sum|s_hat|^2 / sum|s_true|^2 )
cosdphi(k) = sum |s_hat||s_true| cos(arg s_hat - arg s_true) / sum |s_hat||s_true|
```

- **`r(k)`** — overall fidelity. Compare to `r_W(k)` from §1.3. **This is the headline.**
- **`A(k)`** — amplitude channel. This is where the 1.3% σ₈-equivalent systematic and any
  residual `T` deficit appear. Expected to sit near 1 if the `T(k)` nuisance is working,
  and near `1/T ≈ 1.03` if it is absent.
- **`cosdphi(k)`** — the phase channel proper, amplitude-weighted so high-power modes
  dominate. **This is the deliverable.** It should be insensitive to the `T(k)` nuisance;
  verify that rather than assuming it.

Analytic limits, to be checked before any of these is used to certify anything (§13):
`r → 1`, `A → 1`, `cosdphi → 1` in the noiseless, perfect-model limit. P3.1 exercises
exactly that limit.

### 3.2 Efficiency against the bound

```
eta(k) = r(k) / r_W(k)
```

**Gate: `eta(k) >= 0.90` for `k < 0.3`, `>= 0.80` for `k < 0.6`.** These are provisional;
revise once P3 establishes what a self-consistent mock achieves, since that sets the
ceiling for anything with model misspecification in it.

### 3.3 Posterior calibration (P5 only)

For sampled runs, per k-shell:

```
chi2(k) = mean over modes of |s_true - s_mean|^2 / var_post
```

**Gate: `chi2(k)` within 1 ± 0.1 across the band.** A posterior that is over-confident is
worse than one that is wide, because it produces confident wrong answers downstream. Also
report rank statistics / coverage at 68% and 95%.

### 3.4 Posterior predictive

Forward-model the inferred field and compare its `P(k)`, and at least one non-Gaussian
statistic, against the data. A reconstruction that fits mode-by-mode but fails the
posterior predictive indicates a likelihood misspecification.

---

## 4. Phase P0 — compute (critical path, unholds `s3` fusion)

`s3` fusion is unheld. The arithmetic:

| | per forward | per gradient | MAP (~500 iter) | HMC (~30 leapfrog, 10⁴ samples) |
|---|---|---|---|---|
| now (2.9 s/step × 16) | ~46 s | ~190 s | ~26 h | **~1.8 yr** |
| fused (~50 ms/step) | ~0.8 s | ~3 s | ~25 min | **~10 d** |

**MAP is achievable at current speed; sampling is not.** That is the staging insight: P1
through P4 can run in parallel with the fusion work, and only P5 waits on it. Do not
serialize the program behind the optimization.

**P0.1 — `s3` fusion.** Target the documented ~6.4 ms bandwidth bound. Report achieved
ms/step and the end-to-end forward time, not just the kernel time.

**P0.2 — gradient checkpointing (required, not optional).** A naive reverse-mode tape
stores 16 steps × 512³ particles × 3 components × 4 bytes ≈ 26 GB for positions alone,
roughly double that with velocities. That exceeds a 40 GB device before anything else is
allocated. Apply `jax.checkpoint` to the scan body: memory drops to O(1) steps (~3 GB) at
roughly 2× forward cost. Report peak device memory for forward and for forward+gradient.

Note this is the same reverse-mode memory wall jFoF documents for field-level VJPs. It is
expected, and it has a standard fix; the point is to apply the fix before P1 rather than
discovering it there.

**P0.3 — throughput accounting.** One table: forward, gradient, peak memory, at
`res_pm ∈ {768}` and `N_P = 16`. Every later time estimate references it.

---

## 5. Phase P1 — end-to-end gradient validation (blocking)

Nothing in this program has ever taken a gradient through the full chain. This is the
highest-information single test available and it is the pivot point for the whole route.

**P1.1 — finite-difference check.** Pick ~20 IC modes spanning `k ∈ [0.02, 1.0]`, both
real and imaginary parts. Compare `∂lnL/∂s_k` from reverse-mode autodiff against central
finite differences. **Gate: agreement to 1e-4 relative for every mode tested.** Use
float64 throughout (Session 4's float32 truncation bug makes this non-negotiable — and
confirm `JAX_ENABLE_X64` is on at module import, per that fix).

**P1.2 — the chain, stage by stage.** If P1.1 fails, localize by checking each stage
separately: `s → δ_L`, `δ_L → operators`, `operators → weights`, `advect`, `deposit`,
`composite`, `likelihood`. The deposit is the most likely culprit — scatter operations
have subtle gradient behaviour and TSC has a piecewise-quadratic kernel.

**P1.3 — gradient norm sanity.** `|∂lnL/∂s_k|` should scale roughly as
`1/[P_lin(k)]` from the prior plus a likelihood term. Report the ratio of the two
contributions by k-shell. If the prior term dominates everywhere, the data is not
informing the reconstruction and something is mis-scaled.

**P1.4 — CHEFT collapse differentiability.** The collapse uses a fixed FoF membership, so
it is a linear scatter/gather with no discrete decision inside the differentiated path —
gradients should flow cleanly. Confirm this explicitly rather than assuming it, since it
is the one construction that looks like it might not be differentiable and isn't.

---

## 6. Phase P2 — likelihood and prior

**P2.1 — likelihood.** Gaussian in Fourier space with the measured noise:

```
-2 lnL = sum_k |d(k) - M(k;s,b,T)|^2 / [ P_n(k) + 1/n_bar ] + sum_k ln(...)
```

Rationale for Gaussian over Poisson: `P_n` came out small and roughly white, the noise is
shot-noise dominated, and a Gaussian avoids the negative-rate pathology where `δ_g < −1`
in deep voids. A Poisson variant on the count field is the fallback if the posterior
predictive (§3.4) fails; do not start there.

Free nuisances: stochastic amplitude (1–2 parameters), smooth `T(k)` (2–3 parameters).
`b_i` profiled analytically, not sampled.

**P2.2 — prior.** `P(s) ∝ exp(−Σ|s_k|²/2P_lin(k))` at the fiducial cosmology. **Sample in
the whitened variable** `x_k = s_k/sqrt(P_lin(k))` so the prior is unit Gaussian and the
mass matrix is identity. This is what makes a 10⁷–10⁸-dimensional HMC conditionable, and
it should be built in from the start rather than retrofitted.

**P2.3 — `T(k)`–amplitude separability (the §1.1 open question).** With `T(k)` free and
the prior pinning the ensemble IC amplitude, verify the two are separable. Inject a known
`T_inj(k) = 1 − c k²`, run MAP, and check that the recovered `T` matches `T_inj` while
`A(k)` stays at 1. If they are not separable, `T(k)` must be fixed at its independently
measured value rather than fit, and the 1.3% then propagates into `A(k)` as a quoted
systematic.

**P2.4 — degeneracy audit.** Report the conditioning of the nuisance block
(`T` parameters, stochastic amplitude, profiled `b_i`) at fixed `s`. A near-degenerate
nuisance block will wreck sampler efficiency long before it biases anything.

---

## 7. Phase P3 — MAP on a self-consistent mock (Level 0)

Generate mock data *from Hyppm itself* with known `s`, add shot noise, then infer. This
tests the sampler, gradient, and likelihood with **zero model misspecification**, so it
establishes the ceiling for everything downstream.

**P3.1 — noiseless closure.** No shot noise, no nuisances, exact `b_i`. **Gate:
`r(k) > 0.999`, `A(k)` and `cosdphi(k)` within 1e-3 of 1, across the full band.** This is
the analytic-limit check from §3.1. If it fails, stop; nothing else is interpretable.

**P3.2 — with shot noise.** Add Poisson noise at `n̄ = 1.5e-4`, infer, and score `η(k)`
against `r_W(k)`. Expect `η` close to 1 — a self-consistent mock has no model error, so
the only limit is the noise and the optimizer.

**P3.3 — optimizer convergence.** L-BFGS or Adam. Report `η(k)` versus iteration count so
the convergence plateau is visible. Do not report a MAP result without showing that it
converged.

**P3.4 — with nuisances free.** Turn on `T(k)` and the stochastic amplitude. The loss in
`η(k)` relative to P3.2 is the cost of marginalization, and it is a number worth quoting.

---

## 8. Phase P4 — MAP on a Quijote mock (Level 1)

The real test: data generated from Quijote, inferred with Hyppm. Model misspecification
included, which is the entire point.

**P4.1 — halo target.** Data = the Quijote FoF halo field (`N_part ≥ 50`), same target
as the validation program. Infer `s`, score `r`, `A`, `cosdphi`, `η`. Compare the drop in
`η` against P3.4 — **that difference is the cost of Hyppm's forward-model error to phase
reconstruction, which is the number this whole program exists to produce.**

Prediction, registered in advance: given `P_n/(1/n̄) < 0.01`, the `η` drop should be
small, on the order of a few percent. `A(k)` should sit near 1 if `T(k)` is fit and near
1.03 if it is not. `cosdphi(k)` should be essentially unchanged between the two.

**P4.2 — HOD-painted target.** Apply a simple Zheng-style HOD to the Quijote halos to get
a galaxy-like sample with a realistic satellite fraction. Accept that at
`m_p = 6.6e11` this is unfaithful at the low-mass end — the purpose is to introduce
*satellite velocity dispersion and a one-halo term*, not to be a realistic DESI mock. See
§9.

**P4.3 — redshift space.** Repeat P4.1/P4.2 with `Ψ_s = Ψ + v_z/(aH) ẑ`. This is where
the differentiator earns its place in the pipeline rather than just in a validation
table: report `η(k, μ)` with Hyppm velocities versus Zel'dovich velocities. The
3× decorrelation margin should translate into a measurable `η` advantage.

**P4.4 — the amplitude systematic, propagated.** Quote `A(k)` with and without the
`T(k)` nuisance, and connect it explicitly to the banked `Δlnσ8 = 1.3% ± 0.2%`. This is
how the parked σ₈ work gets used rather than ignored.

---

## 9. The CHEFT collapse in production (blocking design decision)

Every result from Session 5 onward used Quijote's FoF membership to collapse halo members
to their centre. **In production there is no truth catalog**, and at `m_p = 6.6e11` a halo
finder cannot resolve the relevant hosts even if it were differentiable — so jFoF does not
rescue this.

The situation is better than the validation setup suggests, because the validation target
was pathological: one point per halo, zero internal dispersion, effectively a 100%-central
sample. Real galaxies have Fingers of God. So the model's particle-level dispersion and
the data's satellite dispersion are both present; they differ in amplitude and profile,
which is a nuisance-parameter problem rather than a missing ingredient.

Three routes, in order of confidence:

**R1 — no collapse, plus a FoG nuisance.** What the published HEFT literature does. Costs
redshift-space k-reach (the ~0.6 ceiling is exactly this) and inflates stochasticity, both
marginalizable. **Available now, and the default for P4 onward.**

**R2 — soft differentiable collapse** driven by Hyppm's own nonlinear density or the
retired A3 collapse score, calibrated once against Quijote and then applied blind. This is
where the A3 machinery gets a second life, and it is the route that could push past 0.6.
Research item, not a P4 dependency.

**R3 — hard collapse with a halo finder.** Blocked on mass resolution. Do not pursue.

**P9.1 (do this early, it is cheap and it de-risks P4).** Re-run the validation
comparison — `T(k)`, `P_n(k)`, `η` if available — under R1 rather than the truth-catalog
collapse, on the HOD-painted target from P4.2. This tells you what the collapse was
actually buying and therefore what R1 costs. Everything from Session 5 onward is
conditioned on a construction that will not exist in production, and that conditioning has
never been priced.

---

## 10. Phase P5 — posterior sampling

Waits on P0.1. Do not start before MAP works end to end.

**P5.1 — HMC in the whitened variable**, identity mass matrix, step size adapted on the
likelihood curvature. Report acceptance, effective sample size per wall-clock hour, and
ESS per k-shell (low-k modes will mix far more slowly than high-k ones and that
inhomogeneity is the thing to watch).

**P5.2 — calibration.** §3.3 gates: `chi2(k)` within 1 ± 0.1, coverage at 68% and 95%.

**P5.3 — posterior predictive.** §3.4.

**P5.4 — convergence.** Multiple chains from dispersed starts, `R̂` per k-shell. A single
chain that looks converged in the low-k modes and is stuck in the high-k ones is the
expected failure mode.

---

## 11. Phases P6–P7 — geometry and lightcone (the architectural payoff)

These are where the non-periodic local solve stops being a handicap and becomes the
selling point. Neither has ever been exercised.

**P6.1 — angular mask.** A DESI-like footprint. Work the likelihood in configuration
space with a masked variance so modes need not be independent, rather than fighting a
mask coupling matrix in Fourier space.

**P6.2 — radial selection `n̄(z)`.** Position-dependent shot noise; `1/n̄` becomes a field.

**P6.3 — boundary conditions.** The open question for a non-periodic solve: structure
outside the reconstructed volume influences structure inside it. Standard treatment is a
padded buffer region with the prior left loose and the likelihood not evaluated there.
Specify the buffer width from the rms displacement (~6 Mpc/h, so a buffer of order
30–50 Mpc/h), and **test sensitivity to it** — a reconstruction that depends on the buffer
width is not converged.

**P6.4 — `η(k)` degradation versus sky fraction.** The headline geometry result, and the
number that shows what the local solve buys against a periodic-box method.

**P7.1 — single effective redshift** first. DESI LRGs span z ≈ 0.4–1.1; start at one
effective z and validate against a Quijote snapshot at that z (snapnum 3 for z = 0.5).

**P7.2 — true lightcone.** A differentiable ODE integrator can emit the field at any `a`
along the trajectory, which is a genuine advantage over snapshot interpolation. Defer
until P7.1 works.

---

## 12. Ordering

**Immediate (days):**

1. **μ-wedges for the differentiator.** Completes the standalone result. Do not let this
   slip a sixth time.
2. **P0.2** gradient checkpointing. Required before any gradient work.
3. **P1.1–P1.4** end-to-end gradient validation. The pivot test.

**Near term, parallelizable:**

4. **P0.1** `s3` fusion (long-running, independent of P1–P4).
5. **P2** likelihood and prior, including P2.3 separability.
6. **P3** MAP on a self-consistent mock. P3.1 is blocking for everything after it.
7. **P9.1** price the no-collapse route. Cheap, and it de-risks P4.

**Then:**

8. **P4** MAP on Quijote mocks, real and redshift space. P4.1's `η` drop is the program's
   result.
9. **P5** sampling, once P0.1 lands.
10. **P6** geometry.
11. **P7** lightcone.

**Parked:** all σ₈ and transferability work, field-particle accuracy, `res_pm`.
**Retired:** sixth operator.

---

## 13. Standing rules

All of v2 §11 carries over unchanged. Especially:

- A metric must have an analytically known limit, and that limit must be checked before
  the metric is used anywhere. This applies to fitted parameters too (the `b_E` check
  caught a four-session sign error).
- Before asserting a metric's limit, verify every field entering it has support in the
  regime where the limit is taken.
- A comparison metric must not re-fit free parameters on the side being tested.
- Check every absolute power against a physical scale before trusting it.
- Aggregate before ratioing.

Added for this program:

- **Report `r`, `A`, and `cosdphi` separately, always.** Collapsing them into one number
  is what would let an amplitude systematic masquerade as a phase result, or vice versa.
- **Never report a reconstruction without `η(k)`.** Absolute `r` is uninterpretable
  without the Wiener bound it is being measured against; a good-looking `r` at low k and a
  bad `η` is a pipeline defect hiding behind favourable data.
- **Never report a MAP result without a convergence curve.** An unconverged optimum is
  indistinguishable from a model defect.
- **Every timing claim references the P0.3 throughput table**, with `res_pm`, `N_P`, and
  precision stated.
- **Assert `b_E ∈ [1.70, 1.85]` at runtime** on any halo target derived from the
  validation catalog.

---

## 14. Reporting

Per phase: one machine-readable table, plus a prose summary stating what was measured,
which gate it addresses, pass or fail, and the single number to remember. For every
metric, state its analytic limit and the measured value at that limit.

Flag explicitly any result that contradicts `HEFT_FORWARD_MODEL.md` v2 or
`HEFT_RESULTS.md`. When retracting, say what the claim was, what was wrong with it, and
what replaces it. The program's track record on this is good and it is the reason the
current results are trustworthy; keep it.
