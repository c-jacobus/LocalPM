# Next Steps: Local 2LPT, and the Sampler Premise Experiment

**Companion to `LOCAL_PRIOR_IMPLEMENTATION.md` and `LOCAL_PRIOR_PHASE0_CLOSURE.md`.**
Phase 0 is closed via the P13 off-ramp. This document specifies the two things to build next, in
order, plus three cheap follow-ups that were deferred with a reason.

**Read this first:** Task A (local 2LPT) has **no dependency on the prior work at all**. Task B
tests the premise the entire local-prior programme rests on, and needs only the existing FFT prior.
Neither task is blocked by the tight band's `38.6x`, and both are more informative per hour than a
tenth round of symbol fitting.

---

## 0. Two settled results the closure round did not compute

### 0.1 The halo repricing — do this arithmetic before anything else, it changes the framing

Degree is now settled at 8 per level, so §7 of the closure spec can be evaluated. Bytes per chunk
per prior-gradient evaluation, `6 * A_l^2 * d_l * 4 B` at float32:

| component | bytes/chunk | support (Mpc/h) |
|---|---|---|
| polynomial, fine (`A=512, d=8`) | 50.3 MB | 15.6 |
| polynomial, medium (`A=256, d=8`) | 12.6 MB | 31.3 |
| polynomial, coarse (`A=128, d=8`) | 3.1 MB | 62.5 |
| **polynomial total** | **66.0 MB** | **62.5** |
| restriction, medium (`hw=12` on fine) | 75.5 MB | 23.4 |
| restriction, coarse (`hw=56` on fine, single-stage) | 352.3 MB | 109.4 |
| **total, single-stage restriction** | **493.8 MB** | **109.4** |

Two consequences worth stating plainly, because they reframe the architecture's justification:

**1. The whole prior fits inside the existing dynamical buffer.** Support is 109 Mpc/h against the
~150 Mpc/h particle-vacuum buffer the tiling path already carries. So the prior adds **zero** to the
posterior Jacobian's support union and **zero** to local-update volume. The single-level alternative
at degree 150 would need 293 Mpc/h — nearly double the buffer, inflating local-update volume by
`(1086/800)^3 = 2.5x` and undercutting the exact economics the prior exists to protect.

**That is the real justification for tiering** — not the `2.4x` effective-parameter measurement,
which is honest but is the weaker argument. Record it that way.

**2. The restriction filter, not the polynomial, is the halo cost.** 352 MB of 494 MB is the coarse
level's single-stage `hw=56` filter. This makes the deferred cascade check (§4.2) the highest-value
cost item, not a footnote.

### 0.2 The `2.4x` finding, read correctly

Joint effective rank 115/201 at `tau=1e-6` versus 48 for the fine block alone. That is a genuine,
useful measurement and it means three tiers buy 2.4x the effective parameters, not 3x — the
small-`k` degeneracy (`s_i^(l) ~ k_i^2 dx_l^2/4`, bracket independent of `l`) eats the difference.

But parameter efficiency was never the reason for tiering. Support budget (§0.1) and per-unit-degree
byte cost (16x cheaper at coarse than fine) are. State the `2.4x` as a caveat on one argument, not
on the architecture.

---

## 1. Task A — Local 2LPT

### 1.1 Why this is the highest-value item in the programme

The tiling path currently computes `phi_2lpt_full` on the full super-box: a global scatter plus an
FFT-Poisson solve. It is the **last global operation in the forward model**. Everything else — the
dynamics, the gradients, the adjoints — is already nearest-neighbour.

**Be accurate about what this buys.** It is not a speedup at current scale: the ghost potential is
already cached, so its per-step cost is amortized. It is an **enabler at target scale**:

- a `5120^3` FFT is the thing you cannot do on a chunk-decomposed machine without an all-to-all;
- chunks become independently initializable — the full super-box field is never materialized;
- memory: a `5120^3` float32 field is 537 GB, which never needs to exist.

### 1.2 The construction

2LPT has three ingredients, and only two of them are nonlocal:

```
(1)  laplacian(phi1) = delta_ini                                   <- Poisson solve
(2)  S2 = sum_{i<j} [ phi1_,ii * phi1_,jj  -  (phi1_,ij)^2 ]       <- POINTWISE, 2-cell halo
(3)  laplacian(phi2) = S2                                          <- Poisson solve
```

Ingredient (2) is already completely local — a pointwise product of second derivatives. The FFT in a
standard 2LPT code is not there because 2LPT is nonlocal; it is there because inverting the Laplacian
on a periodic box is easiest that way.

**Critical: do not derive the sign, normalization, or growth-factor conventions from a textbook.**
Read DISCO-DJ's own 2LPT implementation and match its convention exactly — including where the
`-3/7` factor sits, whether `phi1` is sourced by `delta` at `z=0` or at `z_init`, and the `D_1`/`D_2`
definitions. The validation gate is agreement with DISCO-DJ's own output, so a convention mismatch
costs a session and produces a confusing near-miss rather than a clean failure.

### 1.3 The one real subtlety: Poisson is not hyperbolic, and 1/r is not exponential

This must be handled correctly or the whole task fails quietly.

`run_no_split`'s locality comes from **finite propagation speed over one BullFrog step** — the domain
of dependence is bounded by `cs * delta_eta`. A *static* Poisson solve has no such bound: the Green's
function decays as `1/r`. **Local relaxation alone cannot produce `phi1` to the required accuracy in
a chunk.** Do not assume the dynamics' locality argument transfers; it does not.

The correct construction is a band split, mirroring `kernelsplit`:

```
delta_ini  =  delta_coarse  +  delta_resid          (delta_coarse = low-pass, k < k_split)

phi1  =  phi1_coarse  +  phi1_resid
         |                |
         | exact, on the  | local relaxation, sourced by delta_resid
         | small          | (high-pass, so its Green's-function response is
         | replicated     | effectively screened -- the standard Ewald/PM
         | coarse mesh    | split argument, and it IS bounded-support)
```

Same for `phi2` from `S2`. The high-pass filter is what makes the local channel legitimate; without
it, you are relaxing a `1/r` kernel with a finite budget and the error will not decay from the
boundary.

**Reuse `test_b2_kernelsplit_completeness.py`'s complementary-kernel machinery** (validated to 1e-16)
for the split, applied to the Poisson Green's function rather than the force kernel. This is the same
identity, so completeness is a gate you already have.

**Good news about `S2`:** it depends on *second* derivatives of `phi1`, whose response to a distant
density fluctuation falls as `1/r^3`. So `S2` is dominated by local density and is far more forgiving
than `phi1` itself. Only the displacement `grad(phi1)` (response `1/r^2`) needs real long-range care,
and that is precisely what the coarse channel supplies.

### 1.4 Discretization: match the operators, don't just pick them

Use per-axis second differences `D_ii` that **sum exactly to the Laplacian already in use**. Then

```
sum_i D_ii phi  -  apply_laplacian(phi)  ==  0    to machine precision
```

which is a free, exact gate (G1 below). If your `D_ii` do not satisfy this, `S2`'s trace is
inconsistent with the source and every downstream number is contaminated.

For the mixed terms, use the product of two centred first differences (symbol
`-sin(k_i h) sin(k_j h)/h^2` against continuum `-k_i k_j`, i.e. a bounded `sinc` rolloff with no
divergence). Do **not** reach for a higher-order or DRP-style gradient here as a first move — that is
exactly the mistake the eighteenth session made on the force, where improving one member of an
operator pair without matching the other made the composite worse.

**If G2 shows the `S2` discretization error dominating**, the fix is the same Mehrstellen-style local
correction that gave a 45% reduction on the force: correct each second derivative by a truncated
polynomial in the discrete Laplacian, fit to the exact 3D composite ratio. `composite_ratio_fit.py`
already has this machinery. Follow-up, not a first move.

### 1.5 Gates

Standalone runs, JSON to `$HYPPM_OUT`, k-resolved reporting throughout.

**G1 — trace identity.** `sum_i D_ii phi - apply_laplacian(phi)` to `<1e-14` relative, on random
fields. Blocking; catches operator mismatch immediately.

**G2 — single-chunk periodic 2LPT vs DISCO-DJ spectral.** Same ICs, same white noise, same
conventions. Report `1-r(k)` and `P_ratio(k)` per band for **both** `phi2` and the full displacement
field.
- Pass: `1-r < 1e-4` for `k < 0.1`; report to `k_Nyq`.
- If `P_ratio` shows a smooth deficit growing as `k^2`, that is the `S2` discretization signature
  (§1.4's follow-up applies). If `1-r` is large, it is a convention or index bug, not accuracy.

**G3 — split completeness.** `phi1_coarse + phi1_resid` versus a monolithic FFT `phi1`, interior
agreement `<1e-12`. Sweep `k_split` and confirm insensitivity — if the answer depends on `k_split`,
the split is not complete.

**G4 — two-chunk seam.** Interior (beyond the halo) `max|local - monolithic| / RMS < 1e-12`. Report
the residual **profile versus distance from the seam**, not just the scalar: flat means an index
error, growing inward means a mean/constant-offset convention error, decaying from the seam is the
expected signature. This project's own history says the profile is the diagnostic.

**G5 — displacement, not just density.** Compare `Psi = -D1 grad(phi1) + D2 grad(phi2)` directly.
The density is what gets deposited; the displacement is what the forward model actually consumes, and
a `grad` error can hide in a density comparison.

**G6 — end-to-end dynamical.** Full 6-step forward model from local-2LPT ICs versus FFT-2LPT ICs,
same seed. Report `1-r` and `P_ratio` on the final field per band. **This is the number that
matters**; G2 is a component check.

**G7 — cost and memory.** Measure bytes moved, peak memory, and wall time for local versus FFT 2LPT
at `res_super = 256` and `512`. Report the extrapolation to `5120^3` explicitly, since the case for
this task is a target-scale argument.

### 1.6 Scope note

Build this in `investigations/local_2lpt.py` + `local_2lpt_gates.py`. Do not touch `hyppm/`. Promote
only after G1-G6 pass and the user signs off, on the same path `test_b2`/`test_e3`/`test_e4` took.

---

## 2. Task B — The sampler premise experiment

### 2.1 Why this comes before any more prior work

The local prior's entire value is the local-proposal case. Its cost model assumes local block updates
are a viable sampler. **That assumption has never been tested, and there is a well-known reason to
doubt it:** local block updates mix long-wavelength modes badly, with integrated autocorrelation time
scaling as `(L_T/L_c)^2`. Cosmology cares most about exactly those modes. This is the classical
motivation for multigrid Monte Carlo.

Also worth being blunt about the alternative case: for **full-field HMC**, a global FFT pair is
roughly 1% of a gradient (~3 TB of network against ~10 PB of memory traffic for forward+adjoint on
`5120^3`). So if full-field HMC is the sampler, the local prior buys essentially nothing and the last
nine rounds were insurance.

This experiment decides which world you are in, at `64^3`, in one session, using the **existing FFT
prior throughout**. No local operator required.

### 2.2 Setup

- ICs `64^3`, existing forward model, `N_p = 6`.
- Likelihood: Gaussian on the final density with a realistic noise level (and a second run at a
  much lower noise level, since the mixing problem gets worse as the data constrain more modes).
- Prior: FFT-diagonal, exact. Same prior in every arm — this experiment is about the *sampler*, not
  the operator.

Three arms:

| arm | sampler | what it tests |
|---|---|---|
| **R** | full-field HMC | reference: cost per effective sample, correct posterior |
| **L** | block updates on `4^3 = 64` local blocks (block-HMC or block-Gibbs) | the premise the local prior rests on |
| **M** | multigrid MC: alternate global coarse-level updates with local fine-level updates | the fallback, and the better story |

### 2.3 What to measure

- **Integrated autocorrelation time `tau_int` per `k`-bin** for the IC field. This is the whole point;
  a single scalar `tau_int` will hide the effect, which is confined to low `k`.
- **Cost per effective sample** per `k`-bin: `tau_int * (cost per iteration)`. Arm L's per-iteration
  cost is genuinely lower, so the comparison must be in these units, not iterations.
- **Posterior agreement**: arms L and M must reproduce arm R's posterior mean and `P(k)` within MC
  error. If they do not, there is a bug or a detailed-balance violation — check before interpreting
  any mixing result.
- **The scaling**: repeat arm L with `2^3` and `4^3` blocks and fit the exponent of
  `tau_int(k -> k_F)` versus `L_T/L_c`. Prediction is 2; measuring it is what makes the result
  transferable to 10 Gpc.

### 2.4 Decision rule

- **Arm L's low-`k` `tau_int` is acceptable** (say within ~3x of arm R per effective sample): the
  local prior is justified as specified. Proceed with Phase 1 as written.
- **Arm L fails, arm M works:** the tiered prior's real role is as the **multigrid MC hierarchy**,
  not as a block-Gibbs enabler. This is a *better* story — the tiering you have built is exactly the
  structure such a sampler needs — but it changes the requirements: the coarse levels must be
  **samplable**, not merely applicable. That means you need `Q_l^{-1/2}` per level, which is a
  different (and in some ways easier, since the meshes are small) problem. Reframe before building.
- **Both L and M fail:** full-field HMC is the sampler, the FFT prior is ~1% of a gradient, and the
  local prior should be shelved. That is a legitimate and valuable outcome — it would redirect effort
  to the forward model, where the `u*cot(u)` systematic (tens of percent above `k ~ 0.18`) is a
  larger error than anything argued about in nine rounds of prior fitting.

### 2.5 A parametrization that both tasks point toward

Worth testing inside arm M: sample **`(delta_coarse, delta_fine_highpass)` jointly** rather than
`delta_fine` alone.

- It removes `R` from the hot path entirely, which per §0.1 is 428 of 494 MB — the dominant halo cost.
- It is the natural parametrization for multigrid MC.
- It composes with Task A's band split, which already produces exactly this decomposition.

So the cost optimization and the sampler fallback point at the same design. If arm M is the answer,
this is very likely the parametrization.

---

## 3. Ordering

Task A and Task B are independent and can run in either order or in parallel. If choosing one: **Task
B first**, because it can invalidate Phase 1 before it is built, and it is cheaper. If Phase 1 is
going ahead regardless, Task A is the more valuable artifact.

---

## 4. Deferred items, each cheap and each with a reason

### 4.1 Rational form instead of polynomial (one afternoon, potentially supersedes nine rounds)

`LOCAL_PRIOR_IMPLEMENTATION.md` §0 rejected the rational/Helmholtz form because it needs a screened
solve per gradient. **That call was probably wrong.**

Polynomial approximation of `x^alpha` on `[eps, 1]` needs degree `~sqrt(1/eps)` — the law derived
twice and measured once, and why `p ~ 150`. **Rational** approximation of the same function needs
degree `~log(1/eps) * log(1/tol)` (Zolotarev). At `eps = 5.1e-4`, `tol = 1e-3`, that is roughly
**7 poles**, plus maybe 10-20 further degrees of freedom for BAO. Call it 20-30 against 150.

Every pathology of the last nine rounds — four incarnations of the sliver geometry, the conditioning
walls, the Runge divergence, the cross-level near-null space — is a consequence of high polynomial
degree. At degree ~10 in a rational form, none of them arise.

The cost is a screened solve per pole, `(lambda - sigma_j)^{-1}`. But your relaxation solver does
exactly this, screened solves are *easier* than Poisson (the screening length `1/sqrt(sigma_j)`
bounds the domain of dependence, so most poles converge in a handful of passes), the poles are
independent hence trivially parallel, and the support per pole is explicitly tunable — which is what
§0.1's support budget demands.

**Spike:** AAA or Zolotarev fit of `1/P_target` as a rational function of `lambda`. Report degree
needed for `1e-3`, the pole distribution, and the implied screening lengths. Two caveats to carry: it
does **not** fix anisotropy (a rational function of `lambda_disc` alone still hits the ~1.3% floor —
you still need `(e1,e2,e3)`), and the per-gradient cost model changes from multiplies to solves, so
it must be measured rather than assumed.

### 4.2 Cascade versus single-stage restriction (highest-value cost item)

`half_width = 56` (113 taps) was measured with `windowed_sinc_kernel(factor=4, ...)` — a single-stage
direct factor-4 filter. Per §0.1 this is 352 of 494 MB.

Two cascaded factor-2 stages, communicating **per stage** at each stage's own resolution:

| | bytes/chunk | support |
|---|---|---|
| single-stage `hw=56` | 352.3 MB | 109.4 Mpc/h |
| cascade, stage 1 (= reuse medium's restriction) | 0 (already paid) | 23.4 |
| cascade, stage 2 (`hw=12` on `256^3`) | 18.9 MB | 46.9 |
| **cascade total (predicted)** | **~19 MB incremental** | **~70 Mpc/h** |

Prediction to test, not a claim: whether two cascaded `hw~12-16` stages reach the coarse level's
`1e-3` leakage requirement. Session 13's "a milder coarsening step helps more than proportionally"
says probably yes. If it does, total prior halo drops from 494 MB to ~160 MB and support from 109 to
70 Mpc/h.

### 4.3 Tier factors `{1,3,9}` versus `{1,2,4}`

Filter taps are driven by the transition band between the tight band's edge (`0.3`) and its first
alias (`2*k_Nyq(level) - 0.3`). At `F=4`, `k_Nyq = 0.402`, so the transition is `0.3 -> 0.504` —
narrow, because the band edge crowds the level's Nyquist. At `F=3`, `k_Nyq = 0.536` and the transition
becomes `0.3 -> 0.772`, roughly **2.3x fewer taps** by the Kaiser estimate.

Tier factors were chosen for self-consistency (band edge below Nyquist). The *margin* turns out to
dominate filter cost. One line in the sweep.

---

## 5. Reporting

Per task, in the established style. Specifically:

- **§0.1's repricing table**, as the settled cost of the degree-8 fit, with the support-budget
  conclusion stated explicitly. This supersedes the round-6 `582/755 MB` and round-7 `110 MB`
  numbers, both of which remain withdrawn.
- **Task A:** G1-G7 results; the `k_split` insensitivity sweep; the seam residual *profile*; the
  target-scale extrapolation from G7. If the `S2` discretization error dominates, say so and quote
  its `k`-dependence rather than folding it into a scalar.
- **Task B:** `tau_int(k)` curves for all three arms, cost per effective sample per `k`-bin, the
  fitted `(L_T/L_c)` exponent, and the posterior-agreement check. **State which of §2.4's three
  worlds the measurement puts you in** — that is the deliverable, not the curves.
- **Any deferred item attempted:** the rational-form degree and pole distribution is the single
  number most likely to change the design.

Update `CLAUDE.md` with: the support-budget framing from §0.1 (the prior fits inside the dynamical
buffer, which is *why* tiering is justified); the corrected reading of the `2.4x` finding; the
Poisson-is-not-hyperbolic caveat from §1.3, which is a general trap and not specific to 2LPT; and
whichever of §2.4's worlds Task B establishes.
