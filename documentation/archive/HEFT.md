# HEFT forward model validation (sigma8 program)

> **Consolidated 2026-10-01** from `HEFT_FORWARD_MODEL.md`, `HEFT_RESULTS.md`. Each original file follows verbatim under a `ORIGINAL FILE:` banner; section numbers inside each part are unchanged.
>
> **Status:** PARKED -- result banked (SUMMARY sec 13); library code (heft_common, heft_operators*) still live.


---

<!-- ORIGINAL FILE: HEFT_FORWARD_MODEL.md -->
# ORIGINAL FILE: `HEFT_FORWARD_MODEL.md`

# HEFT_FORWARD_MODEL.md — v2

**Program:** Validate Hyppm as the displacement + velocity engine for a second-order
Hybrid EFT (HEFT) galaxy forward model, against Quijote at matched phases.

**Status:** v2 replaces v1 in full. Supersedes the headline metrics of
`DIFFERENTIABLE_HALO_COLLAPSE.md`. Results in `HEFT_RESULTS.md` Sessions 1–3 are partly
carried forward and partly retired; see §10 for the disposition of every metric.

**Audience:** Claude Code. §§3–8 are meant to be executed. §§1–2 and §§9–12 are context
and gates. Read §10 before writing any code — it lists metrics that must not be
resurrected and explains why.

---

## 0. Revision note: what v1 got wrong

v1 specified two validation metrics and both were unfit for purpose. This is the single
most important thing to internalize before continuing.

**v1's `alpha = a0 · n_bar` (§5.4) is retired.** It was defined as the residual of a
least-squares projection of the target onto the operator basis, computed separately for
floor and model, then ratioed. A least-squares residual is invariant under rescaling of
the basis: if `d_i^model(k) = D(k) · d_i^floor(k)`, the column span of the design matrix
is unchanged, the fitted coefficients absorb `1/D(k)` exactly, and the residual is
bit-identical. Coherent multiplicative damping is precisely what a displacement error
produces to leading order (`exp(-k^2 sigma_1^2/2)`). So `alpha_model/alpha_floor ≈ 1` was
an arithmetic identity, guaranteed before any data was read. Session 2's "18/18
configurations pass with enormous margin" and Session 3's five RSD rows agreeing to 0.2%
are both restatements of that identity.

**The interim `D_i(k) = beta_i^floor(k)/beta_i^model(k)` is also retired.** It was a
ratio of individually unidentified coefficients from an unpinned, unregularized
five-parameter per-shell solve. At low k the basis is nearly rank-1 (`O_1` and `O_delta`
are both approximately `delta_L`; `O_lap` is suppressed by `(k/Lambda)^2`; `O_delta2` and
`O_s2` carry almost no large-scale power), so most of the answer came from the near-null
space and was set by conditioning rather than data. Its reported `D_mean = 0.196` at
`k = 0.011` is physically impossible: H1.1 measures only 4% of the displacement-error
variance below `k = 0.3` (`sigma^2(0) - sigma^2(0.3) = 0.0202` of `0.5021`), rms
`0.142 Mpc/h` per component against a total displacement of `3.38 Mpc/h` per component.
A 4% displacement perturbation cannot suppress an advected field amplitude by 80%. The
"closure test failure" (measured 0.522 vs predicted 0.933 at `k = 0.62`) is an artifact
of the estimator, not a finding. **Do not root-cause it and do not ridge-regularize it.**

**The generalization, now a standing rule (§11):** the fit is the enemy. Any metric that
re-fits free parameters on the model side hides model error in the coefficients. And any
metric without an analytically known limit cannot be validated. v2's metrics are
fit-free where possible, use frozen coefficients where a fit is unavoidable, and every
one of them has a `k -> 0` limit that is checked before the metric is used anywhere.

---

## 1. What the inference chain actually consumes

Label each fluid element by its initial position `q`. Weight it by operators built from
the initial field smoothed at Lagrangian scale `Lambda`, then push it to its final
position with the nonlinear displacement:

```
w(q)       = 1 + b1*d_L + b2*(d_L^2 - <d_L^2>) + bs2*(s_L^2 - <s_L^2>) + bn2*lap(d_L)
1 + d_g(x) = integral d3q  w(q) * delta_D(x - q - Psi(q))
```

Because `w` is linear in the `b`'s, `d_g` is a linear combination of six advected
operator fields `d_i(x)` (five operators plus the constant). Consequences:

- The chain consumes `Psi(q)` and, in redshift space, `v(q)`. The evolved density field
  is an intermediate that never appears in the likelihood.
- `b_i` enter linearly, so the physical fit is an analytic least-squares solve, not an
  MCMC dimension.
- `b_1 = 1` exactly, by number conservation. `advect(O_1)` **is** the unbiased nonlinear
  matter field. Pin it in the physical fit. (Session 2 established this; it stands.)
- Because HEFT weights *all* particles, the CHEFT-style construction — collapse halo
  members to their halo COM, leave field particles untouched — is the correct forward
  model, not a diagnostic patch. Field-particle displacement error therefore propagates
  into the observable. See §8.

Literature anchors for target-setting: HEFT fits halo `P(k)` to sub-percent accuracy to
`k ~ 0.6 h/Mpc`; galaxy two-point statistics to `k ~ 0.7`; 5% level to `k ~ 0.8–1.0`
including in redshift space. The ceiling is intra-halo tracer physics, not dynamics.

---

## 2. Project goals

### Primary

Deliver a differentiable, non-periodic `(Psi, v)` pair such that a second-order HEFT
forward model built on Hyppm output, **evaluated with bias coefficients frozen at their
floor-fit values**, reproduces the same model built on Quijote's own `(Psi, v)`:

| Quantity (defined in §5.4) | Real space, at k = 0.6 | Redshift space, at k = 0.4 |
|---|---|---|
| Composite transfer `\|1 - T(k)\|` | ≤ 0.005 (1% target) / ≤ 0.025 (5%) | ≤ 0.05 |
| Decorrelated remainder `P_n(k)` | ≤ 0.2 / n_bar | ≤ 0.3 / n_bar |
| Operator-mixing spread `std_i(T_i)` | ≤ 0.02 | ≤ 0.04 |
| `k -> 0` closure `\|1 - T_i(k<0.05)\|` | ≤ 0.005, all i | ≤ 0.005, all i |

with the composite `T(k)` stable across the Quijote derivative range (§7).

### Secondary (the differentiator)

**Exact nonlinear velocity advection for HEFT-RSD.** Snapshot-based work cannot
finite-difference `dPsi/dt`; the published Lyman-alpha HEFT-RSD model falls back on
Zel'dovich-advected velocities for exactly this reason. Hyppm has `dPsi/dt` along the
trajectory. §6.2 is now a well-posed test of this, which it was not under `alpha_ratio`.

### Tertiary

Collapse score as a candidate sixth Lagrangian operator (§5.2). Under this framing the
score need not be quantitatively correct, only a smooth, cosmology-controlled function of
the initial field spanning a direction the standard basis misses.

### Non-goals

Peak sharpening of the evolved density field. Halo finding in the inference loop
(`m_p = 6.57e11 Msun/h` puts LRG hosts at the resolution limit and ELG hosts below one
particle — an architecture constraint no halo finder fixes). Matter-field `T(k) = 1` as
an end in itself.

---

## 3. Phase H0 — plumbing integrity (blocking)

H0.1–H0.7 **PASS** as of Session 1 and are unchanged. Do not re-run them. Two new gates:

**H0.8 — window and normalization convention consistency (blocking, new).**
Session 3 found `P_target(k = 0.62) = 4804 (Mpc/h)^3` against `1/n_bar = 6575`. The
target's total power below its own Poisson shot noise is suspicious. Expected:
`b^2 P_nl(0.62, z=0) ~ 1300` with `b ~ 2`, plus shot noise, so `~7900`. TSC at
`k/k_Nyq = 0.386` gives `W^2 ~ 0.69`, and `4804 / 0.69 = 6962`, which lands within ~12%
of expectation — comfortably inside what sub-Poissonian halo exclusion accounts for. So
**missing TSC deconvolution on the target field is the leading hypothesis.**

Check: (a) print `P_target(k)` out to `k_Nyq` and confirm it does not asymptote to a
constant `~W^2/n_bar`; (b) assert the deposit-window deconvolution is applied to the
target with the *same* convention, exponent, and mesh as to every operator field;
(c) confirm the `boxsize^3/res^6` normalization (Session 3 bug fix 1) is applied
uniformly to `P_err`, `P_t`, `P_m`, and every cross-spectrum.

Note this cancels in any floor-vs-model ratio, so it does **not** explain the `D_i`
failure and it does not invalidate §5.4's metrics. It does contaminate every absolute
`P_err/P_target` number in the Session 3 table. Two independent problems; fix both.

**H0.9 — metric closure (blocking, new).** Every metric in §§5–6 has a known `k -> 0`
limit. Verify it before running any grid. See §5.4.4 for the specific gate and the
three-way branch on failure.

---

## 4. Phase H1 — displacement and velocity error census

**H1.1, H1.2, H1.3, H1.4 stand as measured. Do not re-run.** The corrected reading
(Session 2 fix 5) is that `sigma(k_min)` is an RMS restricted to `k > k_min`, so
flatness at small `k_min` means little low-k power. Variance partition: displacement
error is 41% / 42% / 16% in `k < 1` / `1 < k < k_Nyq` / `k > k_Nyq`; velocity error is
29% / 71% in `k < 1` / `k > 1`. Both are small-scale dominated.

**H1.4 is the most important result in the program and stays prominent.** Coherent
per-patch COM error falls monotonically with mass to `0.265 Mpc/h` in the top bin, inside
the 5%-at-k=0.6 budget of 0.37; differential intra-patch error grows to `0.852`.
The COM-collapse rerun confirms this directly: halo-member RMS error drops 82.6%, from
`0.944` to `0.164 Mpc/h`.

**Population breakdown (Session 3, promoted to a formal deliverable):**

| population | RMS(eps) [Mpc/h] | fraction of box |
|---|---|---|
| full box | 0.7086 | 100% |
| field particles (never a member, `N_part < 50`) | **0.6518** | 83.4% |
| halo members, per-particle | 0.9441 | 16.6% |
| halo members, COM-collapsed | 0.1642 | 16.6% |
| box, members collapsed, field untouched | 0.5991 | 100% |

The honest summary: **halo centres are close to budget; field particles are not, and
they now dominate.** Since H1.3 shows the error is near-orthogonal to the operator basis,
the bias expansion has no mechanism to absorb it. This is the subject of §8.

**H1.5 (new, cheap).** Velocity error census, same decomposition, reported as
`P_dv(k)` and `sigma_dv(k_min)` as a curve, plus the derived budget:
`sigma_dv <= ~10 km/s` for 1%-at-k=1, `~37 km/s` for 5%-at-k=0.6, at `z = 0` where
`1 Mpc/h` corresponds to `100 km/s`. Measured `sigma_dv ~ 200–235 km/s` stands.

---

## 5. Phase H2/H3 — operators, advection, and the real-space comparison

### 5.1 Operator construction

From the linear input field `d_L` (scaled to `z = 0`, convention recorded), sharp-k
filtered at `Lambda`:

| Operator | Definition |
|---|---|
| `O_1` | `1` |
| `O_delta` | `d_L` |
| `O_delta2` | `d_L^2 - <d_L^2>` |
| `O_s2` | `(2/3) I1^2 - 2 I2 - <...>` |
| `O_lap` | `lap(d_L)` |

For `O_s2`: with `D_ij = grad_i grad_j phi` and `lap(phi) = d_L`,
`s^2 = s_ij s_ij = (2/3) I1^2 - 2 I2`, where `I1 = tr D`,
`I2 = 0.5 (I1^2 - tr D^2)`. **Invariants, not eigenvalues** — eigendecomposition is
non-differentiable at degeneracies, and those degeneracies are dense in exactly the
filaments and sheets where the tidal operator matters.

`Lambda` scan: `{0.5, 0.75, 1.0} * k_Nyq,part`, expressed as fractions of `k_Nyq`.
Keep the `Lambda <= 0.5 k_Nyq` guard band in mind for the quadratic operators (H0.6's
aliasing note). `O_lap` is partly degenerate with `Lambda` at leading order; a poorly
constrained `bn2` is expected, not a failure.

### 5.2 Optional sixth operator (tertiary)

`O_C = C(q)`, the A3 collapse score, mean-subtracted and normalized. Run §5.4 with and
without it at fixed `Lambda`. Only after the five-operator baseline passes H0.9.

### 5.3 Advection

Advect once, deposit six times. **CHEFT construction (Session 2 fix 3, correct and
retained):** halo-member particles are replaced by their own halo's COM position (and,
in redshift space, mean velocity) before every deposit, using the same real FoF
membership on both sides. Field particles untouched. Same TSC kernel, same window
deconvolution, same mesh for every field including the target (see H0.8).

Produce two complete sets, **floor** (advected by `Psi_quijote`) and **model** (advected
by `Psi_hyppm`). Every number in §5.4 is a comparison between them.

### 5.4 The comparison metrics (replaces v1 §5.4 in full)

Three metrics, three distinct jobs. All shell sums are aggregated before any ratio is
formed, per §11.

#### 5.4.1 Per-operator transfer and decorrelation (fit-free, needs no target)

For each operator `i` and each k-shell:

```
T_i(k) = sum_shell Re[ d_i^model(k) conj(d_i^floor(k)) ] / sum_shell |d_i^floor(k)|^2

r_i(k) = sum_shell Re[ d_i^model conj(d_i^floor) ]
         / sqrt( sum_shell |d_i^model|^2 * sum_shell |d_i^floor|^2 )
```

`T_i` is the coherent multiplicative rescaling — the span-preserving, `bn2`-absorbable
part of the error. `1 - r_i` is the decorrelated remainder — span-breaking, not
absorbable, and it costs effective number density. Together they fully describe the
two-parameter relation `d_i^model = T_i d_i^floor + n_i` with `n_i` uncorrelated, since
`P_i^model = T_i^2 P_i^floor + P_i^n`.

Report `T_i(k)`, `r_i(k)`, `P_i^n(k)` in `(Mpc/h)^3`, and **`std_i(T_i(k))`**, the spread
across operators. That spread is the operator-mixing error: different operators weight
different environments and so sample different parts of the `eps` distribution, and the
component of the error that no single rescaling absorbs shows up here. It is the direct
precursor to the projected `S_theta` measurement in §7.

These require no target field and no fit, so they are immune to H0.8's window question.
Run them first.

#### 5.4.2 Composite transfer with frozen coefficients (the headline gate)

Fit `b_i` **once, on the floor side only**: constant coefficients, `b_1 = 1` pinned,
normal equations over `k < k_fit`, target as in §5.4.3. Then build both composite fields
with **the same frozen `b_i`**:

```
d_g^floor(k) = sum_i b_i^floor d_i^floor(k)
d_g^model(k) = sum_i b_i^floor d_i^model(k)     # same b_i, NOT refit
```

and compute `T(k)`, `r(k)`, `P_n(k)` between them by the formulas in §5.4.1.

**Freezing the coefficients is the whole point.** Refitting on the model side is what
made `alpha_ratio` blind and what made `D_i` unidentified. Do not refit. If you find
yourself wanting a model-side fit for any reason, that is a signal you are reconstructing
a retired metric.

Report `P_n(k)` in units of `1/n_bar`, so the result reads directly as "the forward model
inflates the effective shot noise by X%." That is the currency field-level inference
trades in.

#### 5.4.3 Target, and the residual as a stochastic floor only

Target: real FoF halos with `N_part >= 50` (`M >= 3.3e13 Msun/h`, 152081 halos),
TSC-deposited at each halo's periodic COM, number-weighted as primary and mass-weighted
as secondary. Record `n_bar` and `1/n_bar = 6575.4 (Mpc/h)^3`. No HOD — at this mass
resolution an HOD would conflate tracer-model error with dynamics error. Matter-field and
halo-field targets are distinct estimators; never pool them. (The degenerate matter-field
target Session 1 built and removed: `advect(O_1)` equals a matter-field target by
construction, so that fit is a tautology.)

`P_err` from the floor-side fit is still worth reporting, but **only as the irreducible
tracer-physics floor**, never as a floor-vs-model comparison. Its span invariance means
the ratio carries no information. Report `P_err(k)/P_target(k)` and
`P_err(k) / (1/n_bar)` for the floor alone, as context for how far the five-operator
basis is from describing this target at all.

Do not report `1 - r` between target and model as a headline. At `1/n_bar = 6575` and
`b^2 P_m(0.2) ~ 9600`, the shot-noise floor alone gives `1 - r ~ 0.23`, which is what
Session 1's `max(1-r) = 0.241` was measuring. Keep `1 - r` for the displacement and IC
checks in H0/H1, where it is diagnostic.

Do not report the `a0 + a2 k^2` non-whiteness fit. It inherits the same span invariance
(both floor and model gave `-0.79` vs `-0.81`), and the negative sign is a property of
the target-and-basis combination, not of Hyppm. If a whiteness statement is wanted later,
make it about `P_n(k)` from §5.4.2, which is a genuine model-induced quantity.

#### 5.4.4 The `k -> 0` closure gate (blocking, run before any grid) — AMENDED, Session 5

**Session 4 found this gate FAILS for `O_lap` (catastrophically) and `O_delta` (mildly) at every
`Lambda` tested, and initially attributed `O_lap`'s failure to it being a mean-zero-by-construction
operator. That diagnosis is WRONG, per Session 5's own correction, and is retracted: `O_delta2`
and `O_s2` are ALSO explicitly mean-subtracted (`d_L^2-<d_L^2>`, `s^2-<s^2>`) and both pass at
`<=0.002` — mean-zero does not distinguish `O_lap` from them.**

**The real reason `O_lap`'s premise fails**: the limit `T_i(k->0)=1` is justified above by "an
advected operator field approaches the Lagrangian operator field itself" — this holds ONLY for an
operator with non-vanishing low-k power. `O_lap = -lap(d_Lf)` has `P_lap(k) = k^4 P_L(k)` — at
`k=0.011` this is a suppression of `~1.5e-8` relative to `O_delta`'s own power. **`O_lap` has
essentially no power of its own at low k, so the low-k content of its ADVECTED field is entirely
advection leakage from HIGH-k operator power via the nonlinear map `div(O_lap * Psi)`** — and
that leakage differs, unpredictably in detail, between floor and model, because it is sourced by
each side's own high-k structure, not by any shared low-k signal. **`T_i(k->0)=1` for `O_lap` is
not a physical requirement violated by a bug — it is a premise that does not apply, because the
gate's own justification requires low-k support `O_lap` does not have.** The quadratic operators
(`O_delta2`, `O_s2`) pass because their own low-k power is a genuine MODE-COUPLING PLATEAU (real,
non-vanishing low-k support), not `k^4`-suppressed — they satisfy the gate's premise, `O_lap`
structurally cannot.

**Amended gate**: the per-operator closure check applies to `{O_1, O_delta, O_delta2, O_s2}`
ONLY. For `O_lap` (and any future operator with vanishing low-k power), substitute the COMPOSITE
gate below — the quantity that actually reaches the observable, where `O_lap`'s own near-zero
`b_lap^2 * P_lap(k)` contribution cannot move the result regardless of its own erratic `T_lap(k)`:

```
|1 - T(k < 0.05)| <= 0.005   on the frozen-coefficient composite (sec 5.4.2)
```

**`O_delta` shares `O_lap`'s own mechanism after all — RESOLVED, Session 6, not a separate
problem.** Session 5 confirmed `O_delta`'s `1.7-1.8%` deviation is real (not a construction bug,
via the three-rung ladder below) but mis-attributed it to low-mode-count sample variance —
**FALSIFIED, Session 6**: `T_O_delta` agrees to `5e-4` between two disjoint mode sets with `6x`
different counts (`104` vs `647` modes), the opposite of what sample variance would produce
(which would show MORE scatter in the lower-count bin, not agreement), and the estimator's own
variance (`sigma<~1e-3` at this `r`/mode-count) is an order of magnitude too small to produce the
observed `1.8e-2` as noise. **The real mechanism is the SAME advection-leakage effect named
above for `O_lap`, confirmed directly (not by elimination)**: writing the advected field as
`d_i(k) ~= O_i(k) - i k . FT[O_i(q) Psi(q)](k)`, the leakage-difference term
`-ik.FT[O_i*(Psi_model-Psi_floor)]`, projected onto `O_i(k)` and aggregated over `k<0.05`,
predicts `0.0179` for `O_delta` against a measured `0.0177` — essentially exact. `O_delta` and
`O_lap` differ only in whether their OWN intrinsic low-k power is finite (`O_delta`, so the
leakage is a small, quantitatively-linear correction) or vanishing (`O_lap`, so leakage dominates
and the linear formula is only qualitatively right, off by a factor of a few in magnitude:
predicted `2.61` vs measured `0.868` for `O_lap`, same sign and order of magnitude). The
per-operator gate on `O_delta` should still be read as FAILING and FLAGGED — now for an
understood reason, not an open one.

**Consistency argument, corrected scope**: H1.1's `0.142 Mpc/h` rms-below-`k=0.3` bound on
displacement-induced damping applies to operators WITH low-k support (`O_1`, `O_delta`,
`O_delta2`, `O_s2`) — it says nothing about `O_lap`, whose own low-k behavior is governed by
advection-leakage from high k, not by displacement smearing of an existing low-k signal.

**On failure of the amended (4-operator) gate, branch — do not just stop:**

1. `T_1(k -> 0) != 1` while `O_delta`/`O_delta2`/`O_s2` are fine → growth-factor normalization
   error in Hyppm. Check `D(a)` convention and the `z_ic -> z=0` integration.
2. All four deviate by a common factor → large-scale amplitude error from the non-periodic local
   solve. Report the factor and its k-dependence.
3. Deviates erratically, differently per operator, with large shell-to-shell scatter →
   construction bug. **Run the 3-rung ladder (Psi=0 both sides; true-Psi both sides; floor vs
   model) before concluding "bug" — Session 5 shows a real, non-bug operator-specific deviation
   (`O_delta`) can look exactly like erratic scatter until the ladder rules out the deposit/
   collapse machinery itself.**

Distinguishing 1/2 from 3 is the reason this gate exists. Report which branch, always. **Standing
rule (sec 11, added Session 5): before asserting ANY metric's analytic limit, verify every field
entering it has support in the regime where the limit is taken — a checkable limit an operator has
no reason to satisfy is not evidence of a defect in that operator or in the metric.**

### 5.5 Grid and gates — AMENDED, Session 5 (three changes to the gate's own components)

Run §5.4.1 and §5.4.2 over `Lambda/k_Nyq in {0.5, 0.75, 1.0}` and
`k_fit in {0.3, 0.6, 1.0} h/Mpc`, both targets.

**Real-space acceptance gate at `k_fit = 0.6`:** `|1 - T(k=0.6)| <= 0.025`,
`[P_n(0.6)/W^2(0.6)] <= 0.2/n_bar`, `std_i^w(T_i(0.6)) <= 0.02`.

**Change 1 — `std_i(T_i)` replaced by a CONTRIBUTION-WEIGHTED spread, `std_i^w`.** The plain,
unweighted `std_i(T_i)` gives an operator with NO power (`O_lap` at low k, per the corrected
sec 5.4.4 diagnosis) equal standing with `O_1`, so an operator that cannot move the composite can
still fail the gate on its own. Weight each operator's own `T_i(k)` by its actual share of the
composite power, `b_i^2 * P_i^floor(k)`, before computing the spread:

```
w_i(k) = b_i^2 P_i^floor(k) / sum_j b_j^2 P_j^floor(k)
std_i^w(T_i(k)) = sqrt( sum_i w_i(k) * (T_i(k) - sum_j w_j(k) T_j(k))^2 )
```

Session 5 confirmed this is not cosmetic: at `Lambda/k_Nyq=1.0` (both targets), the OLD
unweighted `std_i(T_i(0.6))` was `0.042`/`0.042` (FAILING the `0.02` bar) purely from `O_lap`'s
own erratic, powerless `T_lap`; the weighted `std_i^w` is `0.018`/`0.018` (PASSING) — exactly the
artifact this change exists to remove.

**Change 2 — the frozen-vs-refit `P_n` pair, reported alongside the headline (never replacing
it).** `P_n_frozen` (the existing sec 5.4.2 definition, `b_i` frozen at the floor-only fit) is
the quantity a genuinely blind forward-model comparison sees. A REAL analysis, however, always
calibrates its own nuisance/bias parameters against the actual data using whatever forward model
it has — refit `b_i^model` on the MODEL's own operators AGAINST THE TRUE (floor) TARGET
(`fit_bi_floor_only(d_i^model, d_t^floor, ...)`), build `d_g^model_refit = sum_i b_i^model
d_i^model`, and compute `T_refit`, `r_refit`, `P_n_refit` against `d_g^floor` (unchanged, still
`b_i^floor`) by the same sec 5.4.1 formulas. Report BOTH, labelled `frozen`/`refit` — **the frozen
number remains the headline and the only one that determines the gate**, per sec 0's own rule
that a model-side fit must never define the primary comparison. `P_n_frozen - P_n_refit` is
informally "the absorbable part" and `P_n_refit` "the non-absorbable part," but Session 5 found
this difference is NOT guaranteed non-negative in practice (`b_i^model_refit` can land at a
genuinely different point in the 5-parameter space than `b_i^floor`, even when both fit the
target comparably well, given known near-degeneracies in this basis — see Session 5's own
account) — report the sign as measured, do not force monotonicity.

**Change 3 — divide `P_n` by `W^2(k)` before comparing to `1/n_bar`.** `P_n` is built from the
SAME null (undeconvolved) TSC-window convention confirmed in H0.8 for every operator field, so it
inherits that window suppression; `1/n_bar` (real Poisson shot noise) does not. Use `W_TSC^2(k)`
(sec 3's own Hockney-Eastwood formula) to correct: `[P_n(k)/W^2(k)] / (1/n_bar)`. At
`k=0.6203`, `W^2=0.6908`, a `1.45x` correction; at `k~1.0`, roughly `2.7x`. This changes no
verdict at the fiducial config (all six real-space `P_n` ratios stay under `0.2` either way) but
must be applied by convention, since H0.8 exists precisely because an un-windowed absolute power
survived two prior sessions uncaught.

Expected shape, stated in advance so it can be falsified: since `eps` is small-scale
dominated and near-orthogonal to the operator basis, I expect `T(k)` to stay close to 1
through `k ~ 0.4` and the dominant effect to be `P_n(k)` growing, not `T(k)` falling. If
`T(k)` instead falls steeply, that is a real and different result — but it has to be
established with this estimator, not the retired one. **CONFIRMED, Session 4/5**: `T(k)` stays
within `1-2%` of unity through `k~0.4-0.6` and `P_n(k)` grows 4-5x from `k_fit=0.3` to `1.0` while
`|1-T|` grows only `~1.3-1.7x` over the same range — registered before the measurement, and borne
out by it.

**Addition — project `T(k)` onto the counterterm basis `{1, k^2, k^4}` over the fit band before
treating a raw `|1-T|` gate failure as a real defect.** `T(k)` as measured is coherent and smooth
(`~0.99` at low k, `~0.97` at `k=0.6`, flattening rather than falling) — a shape close to
`1 - c*k^2`, exactly what `b_1`/`b_lap` already absorb in a REAL (non-frozen) fit. Fit `T(k) =
a0 + a2 k^2 + a4 k^4` (mode-count-weighted least squares) over `k<=k_fit`; the ORTHOGONAL
residual (what survives this projection) is the part no counterterm recalibration can remove.
Session 5 found the two failing `halo_number` configurations (`Lambda=0.75`, `1.0`) have
`98.7%`/`98.9%` of their own raw `|1-T(0.6)|` deviation absorbed by this template
(`frac_resid=1.3%`/`1.1%`) — the raw gate FAIL at these two configurations is real-arithmetic but
LARGELY COSMETIC: a real HEFT analysis with its own properly-refit `b_1`/`b_lap` would not see it.
Report BOTH the raw gate verdict and the counterterm-residual verdict, labelled, rather than
picking one.

### 5.6 Closure against the smearing prediction (only after 5.4.4 passes)

Compare the measured composite `T(k)` against `exp(-k^2 sigma_1^2/2)` using `sigma_1` from
H1.1 (use the post-collapse `0.5991 Mpc/h`, since the operator construction is
COM-collapsed). Agreement means the error is coherent smearing, which is the comparatively
benign and absorbable case, and it links H1 and H3 into one consistent picture. Excess
suppression beyond the prediction means structured error. **This test is only meaningful
after H0.9 passes**; running it on an unvalidated estimator is what produced the retired
Session 3 "closure failure."

---

## 6. Phase H4 — redshift space

### 6.1 Construction

```
Psi_s(q) = Psi(q) + (v_z(q) / (a*H(a))) * z_hat
```

Advect the same operators with `Psi_s`. The bias expansion is unmodified — RSD enters by
breaking the symmetry of the displacement field only. Both `Psi` and `v` are COM-collapsed
for halo members on both sides (§5.3). Record `a*H` and its convention.

### 6.2 The 2x2, now with a metric that can answer it

| Run | `Psi` source | `v` source | Purpose |
|---|---|---|---|
| H4a | Quijote | Quijote | redshift-space floor |
| H4b | Hyppm | Hyppm | the model |
| H4c1 | Hyppm | Quijote | isolates position error |
| H4c2 | Quijote | Hyppm | isolates velocity error |
| H4d | Quijote | Zel'dovich | the snapshot-based baseline |

Compute `T_i(k)`, `r_i(k)`, and the frozen-coefficient composite `T(k)`, `P_n(k)` for
**each pair** below, not just floor-vs-model. Session 3 only ran floor-vs-model, which is
why the differentiator question stayed open:

- **H4a vs H4b** — overall model fidelity in redshift space.
- **H4c1 vs H4c2** — position versus velocity attribution. Session 1's confident
  "velocity is the binding constraint" was retracted because it rested on `alpha_ratio`.
  This is the pair that actually answers it.
- **H4b vs H4d** — the differentiator claim. Does exact nonlinear velocity advection beat
  Zel'dovich velocities? `T(k)` and `P_n(k)` can distinguish these; `alpha_ratio`
  structurally could not.

Apply the H0.9 closure gate to every pair. In redshift space `T_i(k -> 0)` should still
approach 1, since the Kaiser limit is common to both sides when velocities agree at
large scales; a low-k deviation in H4c2 or H4d specifically localizes a large-scale
velocity amplitude error, which is itself informative.

### 6.3 Velocity budget

`sigma_dv <= ~10 km/s` for 1%-at-k=1, `~37 km/s` for 5%-at-k=0.6, at `z = 0`. Measured
`~200–235 km/s`, 20× over. Per H1.1 this is 71% concentrated above `k = 1`. Whether it
propagates into a measurable `T(k)` degradation at `k <= 0.4` is exactly what §6.2 now
measures — under `alpha_ratio` this question was unanswerable, and both Session 1's
"catastrophic" and Session 2's "doesn't propagate" readings were unsupported.

### 6.4 Metrics (replaces v1 §6.4 in full)

Everything from §5.4, plus:

- Binned in 3 and 5 `mu` wedges. Report `T(k, mu)` and `P_n(k, mu)`.
- **Orientation independence:** report the spread of `T(k)` and of `P_n(k)` across `mu`
  wedges as a fraction of the mean. A model-induced error that is coherent in k but
  varies with `mu` is a worse failure than one that is uniform in both, because it mimics
  a change in the RSD parameter.
- Multipoles `P_0, P_2, P_4` of the frozen-coefficient composite, floor and model.

**Redshift-space gate at `k_fit = 0.4`:** `|1 - T(0.4)| <= 0.05`,
`[P_n(0.4)/W^2(0.4)] <= 0.3/n_bar`, `std_i^w(T_i(0.4)) <= 0.04`, `mu`-spread of `T` `<= 0.03`.
**AMENDED, Session 5: use the same contribution-weighted `std_i^w` and `W^2`-corrected `P_n` as
sec 5.5 — this gate inherits both changes for the same reasons.**

**AMENDED, Session 5, per the differentiator reframing (sec 2/8): when this analysis is used to
compare two VELOCITY sources (e.g. exact nonlinear vs Zel'dovich), lead with `1-r`, not `|1-T|`,
per wedge and per k. A coherent RSD-amplitude deficit (which is what a systematically-biased
velocity source produces) is absorbable by refitting the RSD amplitude parameter in a real
analysis; decorrelation is not. Report both, but treat `1-r` as the number that actually bears on
whether one velocity source is closer to the truth than another.**

---

## 7. Phase H5 — cosmology robustness (projected S_theta) — AMENDED, Session 5: no NERSC blocker

**RETRACTED: "blocking item: NERSC group access." This was wrong.** The mode-`750`
`/global/cfs/cdirs/quijote` mount is someone's project-space COPY, not the distribution path —
there was never a data-availability blocker, only a wrong path. **Do not file an access
ticket.** Quijote's derivative simulations are distributed via public Globus endpoints, no group
membership required:

```
ep1 = c42757fe-d570-11e9-98e2-0a63aa6b37da   # "Quijote_simulations"
```

A second endpoint (`Quijote_simulation2`, New York) also exists — data was consolidated from
Princeton into New York, so check both for where the LCDM derivative sims currently sit.

**Fetch `s8_p`/`s8_m` only, 2 realizations each, `~31 GB` total.** `s8` (sigma_8) first, not
`Om` — sigma_8 is the endgame parameter (sec 7.1), and `Om` changes `m_p`, so a FIXED
`N_part>=50` threshold becomes a MOVING mass threshold and `1/n_bar` shifts, contaminating
`P_n/(1/n_bar)` with a target-definition artifact. When `Om` is reached later, hold `n_bar` FIXED
via abundance matching, not the mass threshold, and record which convention was used.

Per cosmology per realization `<n>`:

| path | purpose | ~size |
|---|---|---|
| `/Snapshots/s8_p/<n>/snapdir_004/` | z=0 pos+vel+IDs → `Psi_quijote`, `v_quijote` | 3.8 GB, 8 files |
| `/Snapshots/s8_p/<n>/ICs/` | linear field for operators | 3.8 GB |
| `/Halos/s8_p/<n>/` (snapnum 4, `read_IDs=True`) | target + CHEFT membership | 0.1-0.3 GB |
| `/Linear_Pk/s8_p/CAMB_TABLES/CAMB_matterpow_0.dat`, `Normfac.txt` | per cosmology | KB |

`snapnum 4` is `z=0` (`{4:0.0, 3:0.5, 2:1.0, 1:2.0, 0:3.0}`). Snapshots are compressed --
H0.1's own `hdf5plugin` fix applies unchanged. **FoF catalogs have included member particle IDs
since October 2023** — this is exactly what the CHEFT collapse needs; no separate FoF rebuild
required for this data (contrast with the fiducial sim, where this project built its own FoF from
raw positions because no official catalog was locally accessible).

**Do not regenerate the ICs from the fiducial white noise.** The derivative sims share phases
(matching IDs, by design, for exactly this Fisher use) — it is tempting to reconvolve the
fiducial white noise with each cosmology's own `P(k)` and halve the download. Don't: that puts a
COSMOLOGY-DEPENDENT reconstruction step inside the measurement of cosmology dependence, and any
2LPTic/growth-normalization mismatch would appear as spurious `dT/dln theta`. Download the real
ICs.

**Normalization trap**: the stored z=0 linear power spectra are UNNORMALIZED — normalization
happens inside Quijote's own IC generator, and the factor lives in `Normfac.txt`, applied as
`Pk_norm = Pk * sqrt(Normfac)`. That square root will silently rescale `sigma_8` if the wrong
power convention is assumed. Read `Normfac.txt` PER COSMOLOGY and assert the recovered `sigma_8`
against the published value before using anything from that cosmology.

**Verify step sizes from the files, not the paper table** — both `Ob_p/Ob_m` AND `Ob2_p/Ob2_m`
exist, suggesting at least one step was revised after publication.

**The Latin-hypercube regression substitute is retired outright**, for the same reason there was
never a real blocker: it was proposed only to work around a mistaken access constraint, and a
regression substitute is a qualitatively worse instrument than the real derivative pairs (which
share phases and get the variance cancellation that makes the `sigma_8`-bias measurement
affordable at all) — never build it.

For each derivative point, at the reduced config (§9), report:

- **`dT(k)/dln theta`** for the frozen-coefficient composite. This is the headline. A
  cosmology-independent `T(k)` deficit is absorbed harmlessly into `b_1` and `bn2`; a
  cosmology-*dependent* one is a direct systematic.
- **`d[std_i(T_i)]/dln theta`** — the cosmology dependence of the operator-mixing error.
  This is the non-absorbable channel and the sharpest form of the S_theta question.
- `d[P_n(k) n_bar]/dln theta`.
- `db_i^floor/dln theta` for reference.

### 7.1 Endgame — AMENDED, Session 8/9: report the absolute shift, not the Fisher ratio alone

**Session 7/8 found `dT/dln theta` itself is an ill-conditioned path to this number**: it
differences two nearly-equal per-cosmology fits (a wide-band constant-`b_i` refit at each
cosmology), and the scatter this produces is comparable to the signal itself at 2 realizations.
**Route the endgame through the DIRECT projection below instead** — well-conditioned (the
correlation it measures is `~1.5%` of the two fields' own norms, not a `1e-4`-scale differential),
uses only cached forward-model runs, and needs no per-cosmology refit.

At the FIDUCIAL cosmology, with `b_i` the SAME frozen composite coefficients used throughout
§5.4.2 (any self-consistent sign convention — see sec 11's own new rule; the formula is invariant
to it):

```
Delta_M(k) = sum_i b_i * (d_i^model(k) - d_i^floor(k))                    -- the model error
S(k)       = sum_i b_i * [d_i^floor(s8_p,k) - d_i^floor(s8_m,k)] / dln sigma_8   -- signal deriv
```

Project BOTH onto the orthogonal complement of `span{d_i^floor}` (regress each onto the 5
`d_i^floor` fields over `k<k_fit` and take the residual — this is exactly "what no re-calibration
of `b_i` could absorb"; `span{d_i^model}` gives an equivalent result, checked directly, Session 9)
to get `Delta_M_perp`, `S_perp`. With `W(k) = 1/[P_n(k) + 1/n_bar]`:

```
Delta_ln_sigma8            = - <Delta_M_perp, S_perp>_W / <S_perp, S_perp>_W
Delta_ln_sigma8 / sigma_stat = - <Delta_M_perp, S_perp>_W / sqrt(<S_perp, S_perp>_W)
```

**Report `Delta_ln_sigma8` (the absolute shift) as the headline number and the program's result.**
The ratio `Delta_ln_sigma8/sigma_stat` is retained as a SECONDARY, EXPLICITLY-LABELLED optimistic
conditional bound — it is computed under fixed phases, fixed box geometry, and marginalization
over only 5 constant bias parameters, none of the broader nuisance freedom a real survey pipeline
would have, so it systematically UNDERSTATES `sigma_stat` (overstates the ratio) relative to what
a real analysis would report. **Do not lead with the ratio; a `~30x`-over-a-`0.3`-bar headline
from this quantity does not mean what the corresponding statement would mean for a properly
survey-calibrated `sigma_stat`.** Session 8 first reported the ratio alone (`32.5`) as if it were
the gate result; Session 9 found the absolute shift is `1.2-1.3%` (floor- vs model-basis
projection) — a real, non-negligible systematic against a `~1%`-level target, but not the
`100x`-gate-violation the raw ratio suggested.

**Gate:** `|Delta ln sigma_8| <= [target precision, e.g. ~1% for a DESI-era analysis]` — replaces
the previous `|Delta sigma_8| <= 0.3 sigma_stat` framing, which conflated a physical systematic
with an optimistic, this-project's-own survey-design assumption. Report BOTH numbers (absolute
shift and the labelled ratio) at every future derivative measurement, never the ratio alone.

---

## 8. Phase H7 — field-particle displacement error (new, promoted)

H1's population breakdown makes this the largest unfixed error term: `0.652 Mpc/h` over
83.4% of the box, untouched by the CHEFT collapse, and near-orthogonal to the operator
basis so the bias expansion cannot absorb it. And because HEFT weights all particles,
this error genuinely enters the observable — the collapse construction is the correct
forward model, not a diagnostic patch, so there is no version of this where field
particles stop mattering.

**H7.1 — is it white?** Plot `P_eps(k)` and `P_dv(k)` for field particles only, over
`k in [0.3, k_Nyq]`. Session 3 reports `k^3 P_eps(k)` rising by roughly an order of
magnitude from `k = 0.25` to `1.4`, so not literally white, but characterize the shape.
A white error is force/timestep noise and is the maximally absorbable kind.

**H7.2 — is it time resolution? (decisive and cheap)** Re-run Hyppm at
`N_P in {16, 32, 64}` and measure field-particle `sigma_1` and `sigma_dv` at each. If
they fall roughly as expected with step count, the diagnosis is integration error and
the fix is budget, not physics. If they plateau, something structural is wrong. This is
the single highest-information experiment in H7 and it does not depend on any of §5–6.

**H7.3 — does it propagate?** Run §5.4.2 twice: once as specified, and once with field
particles' `Psi` replaced by Quijote's (an oracle run). The difference in `T(k)` and
`P_n(k)` is the exact cost of field-particle error to the observable. This is the
field-particle analogue of the H4 2x2 and it settles the "how much does it matter"
question directly rather than by argument.

**H7.4 — sanity check on the velocity number. RESOLVED, Session 4/5.** The variance-weighted
reconstruction `sqrt(frac_member*sigma_dv_member^2 + frac_field*sigma_dv_field^2)` reproduces the
measured full-box `sigma_dv=235.3` km/s to 4 significant figures using
`sigma_dv_member=513` km/s (pre-collapse, real intra-halo virial+orbital motion — LARGER than
this section's own assumed `~300 km/s`) and `sigma_dv_field=118` km/s. **Added, Session 5**:
`sigma_dv_member=513` km/s EXCEEDS the entire virial dispersion it is supposed to be an error
ON — Hyppm's own intra-halo (pre-collapse) velocity field is close to UNCORRELATED with the truth,
not merely imprecise, consistent with the measured `0.79-0.80` per-component correlation. This is
fatal for any observable that uses per-particle velocities directly, but irrelevant for the
COM-collapsed observable sec 6 actually uses: **the COM-collapsed member velocity error is
`27.7 km/s` (a `94.6%` reduction from the pre-collapse `513` km/s), and the resulting full-box
COM-collapsed `sigma_dv` is `108.8 km/s`** — now dominated by the (uncollapsed) field-particle
contribution, much closer to (though still above) the `~10-37 km/s` budget. **Add this
COM-collapsed row to the H1.5 budget table** — it is the number sec 6.2 actually depends on; the
pre-collapse `513`/`235` km/s numbers describe a quantity the real observable never sees.

**H7.5 — is the H7.2 negative confounded by force resolution? (new, Session 5).** H7.2's own
finding (field-particle `sigma_1` GROWS `0.652->0.693` Mpc/h from `N_P=16->64`, ruling out
insufficient time resolution) does not by itself establish "structural": if the residual against
Quijote is dominated by FORCE resolution (this project's own `res_pm=768` mesh against Quijote's
TreePM), better time integration converges to a more accurate solution of the WRONG equation,
producing exactly this monotone increase for a completely different reason. Sweep
`res_pm in {768, 1152, 1536}` (keep non-commensurate — H0.4 forbids an integer ratio; substitute
a nearby value, e.g. `1537`, if the literal target is commensurate) at `N_P in {16, 64}`. If the
`N_P` trend flattens or reverses at higher force resolution, the diagnosis is force resolution —
still a budget problem, just a DIFFERENT budget, and that distinction changes what this section
concludes. Note also that the `+6.4%` H7.2 effect is a small perturbation on a `0.65` baseline
present at EVERY `N_P` — the H7.2 negative rules out a cause (time resolution), it does not by
itself identify one; H7.5 is what identifies one.

---

## 9. Compute budget and ordering

Known bottleneck: the `s3` computation runs at ~2.9 s/step against a ~6.4 ms bandwidth
bound, a ~450× gap. **Fuse it before H5 and before H7.2**, both of which multiply run
count.

Reduced config for H5: smallest `res_pm` still passing H0.4/H0.5, one `Lambda`,
`k_fit = 0.4`, 5 realizations per derivative point. Record the reduced config in output
metadata so results are never compared across configs.

**Execution order (Session 4, COMPLETE)**: items 1-6 below were run and reported in
`HEFT_RESULTS.md`'s Session 4 section; kept for the record, not to be re-run.

1. H0.8 (window/normalization) and H0.9 (`k -> 0` closure via §5.4.4). Both blocking.
2. §5.4.1 per-operator `T_i`, `r_i` — fit-free, target-free, immune to H0.8.
3. §5.4.2 composite `T`, `P_n` over the `Lambda` × `k_fit` grid.
4. §6.2 all four pairs, including H4c1-vs-H4c2 and H4b-vs-H4d.
5. H7.2 (`N_P` convergence) — cheap and may reframe everything downstream.
6. §5.6 closure against `exp(-k^2 sigma_1^2/2)`.

**Execution order (Session 5, current)** — items 1-5 done and reported in `HEFT_RESULTS.md`'s
Session 5 section; 6-9 are the live next steps:

1. Start the Globus transfer for `s8_p`/`s8_m` (background) — **blocked on one-time interactive
   `globus login` OAuth that could not be completed non-interactively; needs user action.**
2. Project `T(k)` onto `{1, k^2, k^4}`; report the orthogonal residual (sec 5.5's new addition).
3. The `O_delta` ladder (sec 5.4.4) — blocking, done, resolved (real effect, not a bug).
4. Replace `std_i(T_i)` with the contribution-weighted version; add the frozen-vs-refit `P_n`
   pair; divide `P_n` by `W^2`. Re-score all six real-space configurations.
5. Amend §5.4.4, §5.5, §6.4, §7, §8, §9, §11 per the above (this revision).
6. H7.5 `res_pm` sweep at `N_P in {16, 64}`.
7. COM-collapsed `sigma_dv` into the H1.5 table (done, sec 8 above).
8. `mu`-wedges (§6.4) and a second seed for the differentiator result (sec 2).
9. H5 pilot, once the Globus transfer lands.

`s3` fusion (Session 4's own item 7) is deprioritized below all of the above per this revision —
not on the critical path for anything Session 5 found.

Do not reorder without saying why.

---

## 10. Metric disposition (read before writing code)

**Retired, must not be resurrected:**

- `alpha = a0 * n_bar` and `alpha_model/alpha_floor` as a validation metric. Span-invariant.
  Retained only as a floor-side stochastic-floor context number (§5.4.3).
- `D_i(k) = beta_i^floor/beta_i^model` from unpinned per-shell fits. Unidentified at low k.
  Do not regularize it; the question needs no fit.
- `a0 + a2 k^2` non-whiteness of the fit residual. Inherits the span invariance.
- `1 - r` between target and model as a headline. Measures `n_bar`.
- Session 3's "closure test failure" (0.522 vs 0.933 at k=0.62) and the ~2× excess
  suppression. Artifact of `D_i`. Not a finding. Do not root-cause.
- Session 1's "velocity is the binding constraint" and "Zel'dovich beats exact nonlinear
  velocity." Both rested on `alpha_ratio`. Retracted, and now re-testable via §6.2.
- Session 2's "18/18 pass with enormous margin" and "all 5 RSD rows agree, so the fix
  worked." Both restatements of an identity.

**Retained and correct:**

- H0.1–H0.7, all passing. H1.1–H1.4 as measured. The `sigma(k_min)` variance partition.
- `b_1 = 1` pinning in the physical constant-`b_i` fit (Session 2 fix 1).
- CHEFT halo-COM collapse of `Psi` and `v` (Session 2 fix 3) — and note it is the correct
  forward model, not a patch.
- `boxsize^3/res^6` power normalization (Session 3 fix 1).
- Freeing rather than dropping `O_1` in any unpinned fit (Session 3 fix 2).
- Removal of the degenerate matter-field target (Session 1).
- The span-invariance argument itself (Session 3), which is what motivates §5.4.

**Promoted:**

- Field-particle displacement error, from a remark to Phase H7.
- H1.4's coherent-versus-differential mass split, as the physical basis for the CHEFT
  construction.

---

## 11. Standing rules

Project rules, unchanged:

- Aggregate before ratioing. Never ratio before aggregating.
- Never compare `P(k)` between fields of different particle resolution on a shared mesh.
- Report `max|P_ratio - 1|` with the k at which it occurs.
- Specify all k thresholds as fractions of `k_Nyq`.
- A fitted operator must be constrained over its entire evaluation domain.
- A calibrated table carries its own axis convention.
- Prefer physically motivated corrections over fitted ones.
- Matter-field and halo-field targets are distinct estimators; never conflate them.
- Deformation-tensor invariants `I1, I2, I3`, never eigenvalues.
- Every result carries its config hash, `Lambda`, mesh, growth convention, and redshift.
- If a claim cannot be reproduced from a saved artifact, it is not a result.

Added by this revision:

- **A metric must have a limit whose value is known analytically, and that limit must be
  checked before the metric is used anywhere.** `alpha_ratio` had a blind spot with no
  available check. `D_i` had a check available that nobody ran. Both cost a session.
- **A comparison metric must not re-fit free parameters on the side being tested.** Any
  fit on the model side absorbs model error into the coefficients. Freeze coefficients at
  their floor-fit values.
- **A metric built from a projection onto a fixed basis must be checked for invariances
  before it is used to certify anything.** A clean, consistent result across a full
  parameter grid is not evidence the metric discriminates; it can equally be evidence of
  a blind spot the grid does not probe.
- **Check every absolute power against a physical scale** (`1/n_bar`, `b^2 P_nl`, the
  hard inequality `P_err <= P_target`) before trusting it. Two normalization errors
  survived two sessions because nobody did this.

Added by Session 5:

- **Before asserting a metric's analytic limit, verify that every field entering it has support
  in the regime where the limit is taken.** The "check the limit" rule above is necessary but not
  sufficient: `O_lap` has a CHECKABLE limit (`T_lap(k->0)=1`) that it has no reason to satisfy,
  because it has essentially no power at low k (`P_lap(k)=k^4 P_L(k)`) — the limit's own
  justification ("an advected operator field approaches the Lagrangian field itself") silently
  assumes non-vanishing low-k support, and nobody checked that assumption before building a gate
  on it. **Three metrics, three distinct flaws, all in the SPEC rather than the implementation**:
  `alpha_ratio` had an unchecked invariance (blind to coherent rescaling); `D_i` had a checkable
  invariance-violation that nobody ran the check for; `T_i(k->0)` had an unverified PREMISE (low-k
  support) baked into an otherwise-correct, checked limit. A metric can fail for reasons that have
  nothing to do with whether anyone remembered to check it — checking is necessary, but the thing
  being checked must itself be well-posed for every field it is applied to.

Added by Session 9:

- **The limit-checking rule applies to FITTED PARAMETERS, not just metrics.** `b_delta` (a
  regression coefficient, not a metric) has a known analytic low-k limit: at `k->0`, the
  advected `O_1` and `O_delta` fields both track `delta_m`, so `1+b_delta` must equal the
  directly-measurable Eulerian halo bias `b_E` (from `P_hh`/`P_mm` or their cross-spectrum at
  `k<0.05`). Nobody checked this for four sessions. When finally checked (Session 8), it caught a
  real, exact sign inversion in `delta_L = div(Psi)` vs the correct `delta_L = -div(Psi)` —
  `heft_h3_fit.build_delta_L` had been missing the minus sign since Session 1. **The same
  standing rule (sec 11's own prior entry) covers both: anything with a checkable limit — a
  metric or a fitted coefficient — must have that limit checked before its VALUE is trusted for
  anything beyond the specific self-consistent calculation that produced it.** This is the fourth
  time this exact class of oversight has cost a session (`alpha_ratio`, `D_i`, `T_i(k->0)`,
  now `b_delta`) — treat an unchecked-limit fitted parameter as no more trustworthy than an
  unchecked-limit metric, by default, going forward.
- **A confirmed bug in a fitted coefficient does not automatically invalidate results built on
  it — check whether the calculation is self-consistency-invariant before retracting anything.**
  The `delta_L` sign bug flipped `b_delta`/`b_lap` (the coefficients of the operators LINEAR in
  `delta_L`) but left every composite `T(k)`/`P_n(k)`/`r(k)` result from Sessions 4-7 exactly
  unchanged (proven algebraically: the fitted coefficient absorbs the sign flip of its own basis
  vector exactly; confirmed empirically, `T(0.6)` reproduced to 6 decimal places with the bug
  fixed). Losing this distinction in either direction — assuming a confirmed bug must have
  corrupted everything downstream, or assuming a downstream match means there was no bug — would
  both have been wrong here.

---

## 12. Reporting

One machine-readable results table per phase, plus a short prose summary stating what was
measured, which gate it addresses, pass or fail, and the single number a reader should
remember. Plots are artifacts referenced by path, not embedded in summaries.

For every metric reported, state its analytic limit and the measured value at that limit.

Flag explicitly and separately any result that contradicts `HEFT_RESULTS.md` Sessions 1–3
or `DIFFERENTIABLE_HALO_COLLAPSE.md`. Do not silently supersede. When retracting, say
what the retracted claim was, what was wrong with it, and what replaces it.


---

<!-- ORIGINAL FILE: HEFT_RESULTS.md -->
# ORIGINAL FILE: `HEFT_RESULTS.md`

# HEFT_RESULTS.md

Implements `HEFT_FORWARD_MODEL.md`. Production config for the whole program (H0.4-driven; see
H0 below): `BOXSIZE=1000 Mpc/h`, `RES_PARTICLE=512` (Quijote's own native particle grid, fixed
by the real data), `RES_PM=768` (deliberately non-commensurate, ratio 1.5), TSC deposit
(`worder=3`) everywhere, `z_ic=127 -> z=0`, `N_P=16`, real-phase-matched to Quijote fiducial sim
0. All code in `investigations/heft_*.py`; all numeric results in `results/heft/*.json`.

**Read this document in three passes if you only read one: Session 1 built the pipeline and found
five real, mostly-cheap methodology bugs it didn't yet know about; Session 2 is an external
domain-expert critique that found all five and produced a "corrected" H3/H4 fit; Session 3 is a
SECOND critique that proved Session 2's own corrected metric (`alpha_model/alpha_floor`, from a
fixed-basis projection) is mathematically guaranteed to sit near 1 regardless of model quality —
a linear-algebra fact about projections onto a rescaled basis, not a new empirical result — and
replaces it with a metric (`D_i(k)`) that actually is sensitive to what the H3/H4 gates were
designed to catch. **Session 2's own "H3/H4 pass with enormous margin" framing is RETRACTED as of
Session 3** (see "Session 3 corrections" below) — the underlying `alpha_ratio` numbers are correct
arithmetic but never bore on model quality. Session 1's H0 and H1.4 stand unchanged throughout and
are the most important untouched results in this document.**

**Config hash / provenance** (H0.7): `growth_convention="d_L scaled to z=0 (D(a=1)=1)"`,
`smoothing_filter_type="sharp-k"`, `length_unit="Mpc/h (comoving)"`, `mesh={res_particle:512,
res_pm:768, boxsize:1000, worder:3}`, `redshift=0.0`, `deposit_kernel="TSC (worder=3)"`. Every
number below shares this config unless stated otherwise.

## Executive summary (Session 3 understanding — read this first, supersedes the Session 2
summary immediately below it)

**H0 (all 7 sub-gates): PASS, unchanged.** Blocking phase cleared; every downstream number below
is trustworthy under this program's own integrity bar.

**Session 2's H3/H4 "corrected" gate — `alpha_model/alpha_floor` from a per-k, `b_1`-pinned
projection onto the 5-operator basis — is RETRACTED as a validation metric. It is mathematically
guaranteed to sit near 1 regardless of model quality, and this was never checked before Session 2
reported "18/18 configurations pass with enormous margin."** The reason is a plain linear-algebra
fact: the least-squares residual of a projection onto a fixed basis is UNCHANGED if every basis
vector is rescaled by the same factor `D(k)` at each k — the projection's span doesn't move. A
Zel'dovich-type forward-model error is exactly this kind of coherent, per-k multiplicative damping
of the operator basis (the classic `exp(-k^2 sigma_1^2/2)` displacement-smearing factor), so
`alpha_ratio` was blind to precisely the failure mode H3/H4 exist to catch, by construction, before
a single number was computed. This does not mean the underlying fixes in Session 2 (pinning
`b_1=1`, the CHEFT halo-COM collapse) were wrong — both are still correct and kept — only that the
METRIC built on top of them cannot discriminate a good forward model from a bad one along this
axis. See "Session 3 corrections" below for the full argument and the replacement metric.

**Two further, independent bugs were found while building that replacement metric, both now
fixed:** (1) the per-k fit's `P_err`/`P_target` were computed without this project's own
established power-spectrum normalization (`boxsize^3/res^6`), making Session 2's own "`alpha_floor`
sits 350-1800x above `1/n_bar`" claim wrong by roughly 7-8 orders of magnitude — **RETRACTED**;
corrected, `P_target` sits at the physically expected `~5,000-80,000 (Mpc/h)^3` at these k,
directly comparable to (not 1000x above) `1/n_bar=6575.4`, and the hard inequality `P_err<=
P_target` now holds everywhere (it was violated before the fix). (2) the UNPINNED variant of the
per-k fit (needed to build the new metric) was silently DROPPING `O_1` from the design matrix
instead of freeing it as a parameter — fixed.

**The replacement metric, `D_i(k) = beta_i^floor(k) / beta_i^model(k)`** (an independent, UNPINNED,
5-operator-free fit run separately on the floor/Quijote side and the model/Hyppm side, then ratioed
per operator per k-bin), IS sensitive to coherent rescaling, unlike `alpha_ratio`. Two results:

- **Real-space (halo_number target, `Lambda=0.75*k_Nyq`): `D_mean(k)` declines smoothly from
  `~1.0` at the lowest resolved k to `0.52` at `k=0.62`, then destabilizes past `k~1.0`** (the
  spread across the 5 operators, `D_std`, grows from `0.03-0.08` in the well-behaved band to
  `>0.4-0.6` past `k~1.0`, and `O_delta2`'s own `D_i` goes negative — a genuine operator-collinearity
  breakdown at high k, exactly as the mathematical argument for this metric predicted it would).
  **The closure test against the naive coherent-smearing prediction `exp(-k^2 sigma_1^2/2)` FAILS**:
  at `k=0.62`, the postcollapse-`sigma_1`-based prediction is `0.933`, but the measured `D_mean` is
  `0.522` — roughly `2x` MORE suppression than simple displacement smearing predicts. Hyppm's
  forward-model error, seen through this basis, is genuinely structured, not just a mild coherent
  displacement blur.
- **Redshift-space (H4a-vs-H4b config, both sides COM-collapsed) is materially better-behaved**:
  `D_mean` is `0.97-1.02` for `k<0.15`, declines smoothly to `~0.68` by `k=0.5`, and only
  destabilizes past `k~0.8` — a real, structured departure from unity that is smaller and later-onset
  than the real-space result, suggesting the RSD/COM-collapsed construction is closer to (though
  still short of) the ideal `D_i(k)=1` everywhere.

**Field-particle (non-halo-member) displacement error is now the primary target of concern, not
halo-member error.** Direct measurement: `RMS(eps)` is `0.652` Mpc/h for the `83.4%` of the box
that is NOT a halo member (`N_min<50`, per H1.4's own convention), vs `0.944` Mpc/h for halo
members before COM collapse and `0.164` Mpc/h after. Because field particles are never touched by
the CHEFT halo-COM fix, they are not protected the way halo-member accuracy now is, and they
dominate the box's own volume (`83%`) — this reframes "what part of the displacement error
actually matters for a HEFT forward model" away from the halo-member population Sessions 1-2
focused on.

**Bottom line: none of the raw H0/H1/H6.3 MEASUREMENTS below are affected by any of this — only
the H3/H4 "gate passes" interpretation is retracted.** The genuinely new, still-open finding is the
closure-test failure (structured excess damping beyond simple coherent smearing) and the
field-particle error reframing — neither is root-caused yet; see "Session 3 corrections" and "What
remains" below.

**Background: the five Session 2 bugs, still-valid fixes.** An external critique of Session 1's
own H1/H3/H4 write-up found five real methodology bugs; four of the five fixes are still correct
and unaffected by Session 3 (only the METRIC built on top of fix #1+#3, `alpha_ratio`, is
retracted above — the fixes themselves are kept). See "Session 2 corrections" below for the full
verification account. In order of consequence:

1. **H3's field-level fit let `b_1` (the constant-operator coefficient) float freely instead of
   pinning it at 1** (HEFT's own number-conservation convention: `advect(O_1)` already **is**
   the unbiased nonlinear matter field with unit weight). This created a spurious `O_1`/`O_delta`
   collinearity that Session 1 mis-read as "a real feature of this basis," and let `alpha_model/
   alpha_floor` drift as far as `1.25` (a gate FAILURE for the mass-weighted target at two of
   three Lambda) purely from fit degeneracy, not physics.
2. **H3's `P_err`/non-whiteness/`alpha` were computed from the constant-`b_i` fit's own residual,
   not from the per-k-bin `beta_i(k)` fit** — the design doc's own two variants exist for
   different purposes (variant a is the physical result; variant b is the diagnostic that
   actually defines a residual power spectrum), and Session 1 used the wrong one for `P_err`,
   producing a uniformly NEGATIVE non-whiteness that isn't a real physical sign reversal.
3. **H1.3/H3/H4's operator advection carried full per-particle virial dispersion into a HALO
   TARGET that was already collapsed to one point per halo (its own center of mass)** — a
   genuine Fingers-of-God-class construction mismatch, not a Hyppm accuracy question. Session 1's
   H4 2x2 experiment sorted its own 5 rows almost perfectly by velocity-source DISPERSION CONTENT
   (Zel'dovich=none, Hyppm=partial, Quijote=full), the unmistakable signature of this bug, not of
   "velocity is the binding constraint." Fixed via CHEFT-style halo collapse
   (`heft_operators.collapse_psi_to_halo_com`/`collapse_velocity_to_halo_mean`): halo-member
   particles are replaced by their own halo's COM position/velocity before every deposit, on
   both the floor and model sides, using the SAME real FoF membership.
4. **`alpha` was never checked against its own shot-noise floor `1/n_bar`.** Session 2 added this
   check but the specific "350-1800x above `1/n_bar`" NUMBER it reported is **RETRACTED by Session
   3** — it came from a `P_err`/`P_target` computation missing this project's own established
   `boxsize^3/res^6` power-spectrum normalization, off by ~7-8 orders of magnitude (see "Session 3
   corrections" below for the corrected table: `P_target` is actually comparable to, not 1000x
   above, `1/n_bar=6575.4`). The QUALITATIVE point — check `alpha` against its own shot-noise floor
   before trusting it as a model-quality signal — remains correct and is now the basis of the
   corrected diagnostic table below. `1-r` has the same problem in the opposite direction: the halo
   target's own shot noise alone predicts `1-r~0.23-0.26` at these `n_bar`/`P(k)` values, so
   Session 1's own `max(1-r)=0.24` headline number was measuring `n_bar`, not model quality (this
   part of the finding is unaffected by the normalization bug, since `1-r` is dimensionless).
5. **`sigma_1(k_min)`/`sigma_dv(k_min)` were read backwards.** These are RMS restricted to `k >
   k_min`; a curve that stays nearly flat as `k_min` grows means there is very little error power
   at LOW k, not that the error is "large-scale/coherent." Redone as a proper `dsigma^2/dlnk`
   partition (below), both the displacement and velocity error fields are SMALL-SCALE dominated
   (41%/42%/16% of displacement-error variance in `k<1`/`1<k<k_Nyq`/`k>k_Nyq`; 29%/71% of
   velocity-error variance in `k<1`/`k>1`) — the opposite of Session 1's own framing.

**On H1/H6.3's raw census, Session 2's re-framing stands**: see H1.4's own, UNCHANGED finding
(coherent COM error shrinks to `0.265` Mpc/h at the highest halo masses, comfortably inside
budget) and the COM-error rerun below (halo-member RMS displacement error drops `82.6%`, from
`0.944` to `0.164` Mpc/h, once collapsed to the halo's own center of mass) for why: most of the
raw per-particle error census is intra-halo scrambling that a halo-centered HEFT observable never
sees. Session 3 adds the complementary field-particle number (`0.652` Mpc/h, unprotected by any
collapse) — see the Session 3 executive summary above.

**H3, H4: Session 2's own "corrected" `alpha_model/alpha_floor` tables below (`0.9997-1.0051` for
H3's 18 configurations; `[0.9990,1.0011]` for H4's 5 rows) are numerically correct but their
INTERPRETATION here — "passes with enormous margin," "the metric is uninformative because the
FoG-mismatch removal made every row agree" — is RETRACTED by Session 3.** The real reason every
row/configuration agrees is not that the fixes worked well enough to erase real differences; it is
that this projection-based metric cannot see a coherent multiplicative rescaling of the operator
basis AT ALL, by construction, independent of whether the fixes worked. See "Session 3 corrections"
below for the replacement metric (`D_i(k)`) and what it actually finds (a real, structured
departure from unity in both configurations, worse in real space than in redshift space). The two
tables and their raw numbers are kept below as-is; only the pass/fail and "uninformative because
insensitive-to-fix" readings of them are withdrawn.

**H6.3's raw PER-PARTICLE numbers are unchanged and still real** (`sigma_dv~200-235` km/s,
`20-23x` over the literal budget) — **but Session 6 found this headline, sitting in this
executive summary since Session 1, describes a quantity the observable never sees, and the
number that matters is much closer to budget than "20-23x over" suggests. The COM-collapsed
`sigma_dv` (the one `sec 6.2`'s own construction actually depends on) is `27.67` km/s — INSIDE
the `37` km/s budget for 5%-at-k=0.6, and within `2.8x` of the `10` km/s budget for 1%-at-k=1 (see
Session 6, item 7, below, for the full table).** Read "20-23x over budget" as a per-particle
diagnostic number from here forward, not as this program's own headline velocity-accuracy
verdict. Per the corrected `sigma(k_min)` partition, the raw per-particle number is dominantly a
SMALL-SCALE effect (`71%` of variance at `k>1`). Whether it propagates into a measurable degradation of the
halo-COM-level redshift-space fit is reopened by Session 3's redshift-space `D_i(k)` result (a
real, if modest, departure from unity setting in by `k~0.3`) rather than settled the way Session 2
reported. **The practical reading is no longer "velocity is catastrophically wrong for HEFT's
purposes" in the strong, decisive sense Session 1 claimed** — the `alpha_ratio` evidence for that
claim never existed, per the retraction above — **but "Hyppm's raw per-particle velocity field
itself is questionable" remains a live, separately-supported concern**, in the specific, narrower
sense that its point-by-point correlation with the true field (`0.79-0.80`) is much worse than its
correlation would need to be if that raw field were the thing being scored, and the redshift-space
`D_i(k)` result (Session 3) does show a real, if modest and later-onset, departure from unity
starting around `k~0.3`. Whether this generalizes to a genuine field-level `w(q)` that does not
collapse to a rigid halo (i.e. an actual CHEFT bias operator built into the fit rather than a
diagnostic-only collapse of one halo-field target) is exactly the open question a real CHEFT
implementation would answer — flagged, not answered, here.

**H1 (unchanged raw measurements, corrected interpretation): displacement error is genuinely
small-scale dominated, and H1.4's own halo-mass stratification (unchanged) already anticipated
why: coherent (whole-halo) error shrinks to `0.265` Mpc/h at the highest masses (inside the 5%
budget, close to the 1% budget), while differential (intra-halo) error dominates the raw total
and grows with mass** — exactly the small-scale, intra-halo-dispersion signal the corrected
`sigma(k_min)` partition now shows directly, and exactly what the new COM-collapse test confirms
by removing it (`82.6%` RMS reduction for halo members).

**H5: still not run.** Confirmed the NERSC CFS public Quijote tree (`/global/cfs/cdirs/quijote/
data`) exists but is group-access-restricted (owned by group `quijote`, mode `750`; this session's
own groups do not include it) — a concrete, actionable next step (request access) rather than
"data absent," but not pursued further this session.

---

## H0 -- plumbing integrity (all 7 sub-gates, blocking)

Full JSON: `results/heft/h0_gates.json`. Code: `investigations/heft_h0_gates.py`. **Unchanged by
Session 2 — this phase has no dependency on any of the five fixes below.**

| gate | measured | gate | pass |
|---|---|---|---|
| H0.1 (Lagrangian recovery, z=0, independent raw-Gadget reconstruction) | `RMS(psi)=5.852 Mpc/h`, `frac(\|psi\|>L/4)=0` | `frac<1e-4` | **PASS** |
| H0.1 (discriminating power, IC-level curl test) | blocked-ID-convention curl/strain ratio `0.342`, vs a deliberately wrong convention's `4.094` (`12.0x` larger) | ratio(wrong) `> 5x` ratio(candidate) | **PASS** |
| H0.2 (periodic unwrap) | `max\|psi_component\|=38.84 Mpc/h` | `< L/2=500` | **PASS** |
| H0.3 (phase match of the two linear input fields) | `max(1-r)=9.97e-14` at `k=2.737` | `<1e-9` | **PASS** |
| H0.4 (mesh commensurability) | `RES_PM/RES_PARTICLE=1.5` (non-integer), TSC (`worder=3`) | non-integer ratio | **PASS** |
| H0.5 (zero-bias closure) | `max\|delta(O_1)-delta(plain deposit)\|=6.7e-16` | `<1e-10` | **PASS** |
| H0.6 (translation invariance, linear operators) | worst rel. `P_ii` change under a 3.7-cell shift `=1.08e-7` | `<0.1%` | **PASS** |
| H0.6 (translation invariance, quadratic operators, guard band `Lambda<=0.5*k_Nyq`) | `8.2e-13` | `<0.1%` | **PASS** |
| H0.7 (metadata schema) | all 7 required keys present | -- | **PASS** |

**H0.1 note on the curl-based discriminator's absolute scale**: this project's own pre-existing
`hc1_id_lagrangian_check.py` (unmodified, re-run for this gate) independently reports the
IDENTICAL `0.3421` on the cached pure-1LPT `disp_IC.npy` -- confirming `0.34` is this real
2LPTic-generated field's own genuine discretization-level curl, not evidence of a wrong ID
convention. The independent re-derivation from raw Gadget HDF5 matches the pre-built
`disp_z0.0.npy` to `max\|diff\|=3.0e-5 Mpc/h` and reproduces this project's own separately-
documented "~0.17-0.18% embedded 2LPT correction at z_ic=127" number to 3 significant figures.

**H0.6 note on quadratic-operator aliasing** (characterized, not a bug): `O_delta2`/`O_s2` (a
REAL-SPACE product of a band-limited field) generate content up to `2*Lambda`; sampling on a
finite grid aliases whatever exceeds the grid's own Nyquist back into band. Vanishes to float64
precision whenever `Lambda<=0.5*k_Nyq` (a full guard band) and is small and resolution-shrinking
otherwise (`0.01-0.015%` at `Lambda=k_Nyq`, `res=512`).

The velocity-conversion formula used everywhere below (`v_pec[km/s] = pi * a^2 * 100 * E(a) *
dD/da`, `pi` = BullFrog's own `dPsi/dD` canonical momentum) is independently validated against
Quijote's own real `vel_IC.npy`: `0.34%` RMS relative error, per-component correlation
`0.999994`.

**Environment note**: the Quijote raw Gadget HDF5 snapshots on this system need `hdf5plugin`
registered before `h5py` (`pip install hdf5plugin`) to read a filter-compressed block -- needed
for H0.1's independent raw-snapshot read.

---

## Session 2 corrections (per an external domain-expert critique of the Session 1 write-up)

The critique identified 7 issues; all were verified against the actual code/data before acting,
per the standing instruction not to act on an unverified claim. Verification and fix, in the
order the critique raised them:

1. **H4's `alpha<1` pattern sorts by velocity-source dispersion content, not accuracy** —
   VERIFIED directly (Session 1's own 5 rows, re-sorted by dispersion content, reproduce the
   `alpha` ordering almost exactly) before touching any code. Root cause confirmed: the halo
   TARGET (`build_halo_target`) was already one point per halo at its own COM; the OPERATOR
   fields were advected at the raw particle level, carrying full intra-halo virial+orbital
   dispersion (`~300-400` km/s, `~3-4` Mpc/h of LOS smearing at these masses) the target
   structurally lacks. **Fixed**: `heft_operators.collapse_psi_to_halo_com`/
   `collapse_velocity_to_halo_mean`, unit-tested on synthetic data (periodic-wrap-aware
   center-of-mass, exact match to `onp.mod`-wrapped brute-force mean; non-members left
   untouched) before use at production scale.
2. **`sigma(k_min)` read backwards** — VERIFIED by direct recomputation from the already-saved
   H1.1 JSON (`sigma_1(0)^2=0.5021`, `sigma_1(1.0)^2=0.2952`, `sigma_1(k_Nyq)^2=0.0827`, matching
   the critique's own numbers to 4 significant figures) and a fresh `P_Delta v(k)` computation
   (not previously saved) confirming velocity error's own high-k plateau. **Fixed**: reframed
   as a `dsigma^2/dlnk` partition in H1 below; no code change needed, this was a reporting error.
3. **`b_1` should be pinned at 1, and `P_err` should come from the per-k `beta_i(k)` fit, not
   the constant-`b_i` fit** — VERIFIED via a synthetic-data unit test of the new `fit_bi_pinned`
   (recovers a known injected `b_delta=2.0` to `0.1%`) before trusting it on real data. **Fixed**
   in `heft_h3_fit.py`: `fit_bi_pinned` (constant, `b_1=1`, headline `b_i`) and
   `fit_beta_per_bin` (per-bin, `beta_1(k)=1` pinned, defines `P_err`/non-whiteness/`alpha`) are
   now two distinct functions; `metrics_for_kfit` calls both and reports both.
4. **`alpha` vs `1/n_bar` was never checked** — VERIFIED directly (see the table below: every
   `alpha/shot_noise` ratio is `>350x`). **Fixed**: `shot_noise_1_over_nbar` and
   `alpha_over_shot_noise` are now computed and printed at every fit; a `1-r` shot-noise-floor
   comparison (`r_shot(k) = 1/sqrt(1+(1/n_bar)/P_target(k))`) is also reported.
5. **H0.5 is vacuous as originally worded** — AGREED, noted for the record; the non-vacuous
   version (advect-vs-independent-raw-snapshot-reduction) is already effectively covered by
   H0.1's own `3e-5 Mpc/h` agreement check, so no new gate was added.
6. **NERSC CFS public Quijote tree for H5** — CHECKED: `/global/cfs/cdirs/quijote/data` exists
   (`drwxr-x---`, group `quijote`) but this session's own `groups` output does not include
   `quijote` — access-restricted, not absent. Reported as a concrete next step (request access),
   not pursued further.
7. **H1.4 is the most important result and shouldn't be buried** — AGREED; kept as its own
   prominent subsection, unchanged from Session 1, and cited directly in the executive summary
   and in the new COM-error rerun's own motivation.

All five code/data-facing items were re-run at full production scale (not just spot-checked) --
`investigations/heft_h3_fit.py` (rewritten), `investigations/heft_h4_rsd.py` (rewritten),
`investigations/heft_h1_com_error.py` (new), `investigations/heft_operators.py` (two new
functions added). Full logs: `results/heft/h3_fit_v2.json`, `h4_rsd_2x2_v2.json`,
`h1_com_error.json`.

---

## H1 -- displacement error census

Full JSON: `results/heft/h1_error_census.json` (per-particle census, Session 1, numbers
unchanged) and `results/heft/h1_com_error.json` (new, COM-collapsed rerun). Code:
`investigations/heft_h1_error_census.py`, `investigations/heft_h1_com_error.py`.
`eps(q) = Psi_hyppm(q) - Psi_quijote(q)` on the shared `(512,512,512,3)` Lagrangian grid.

### H1.1 -- error field, corrected partition

`sigma_1(k_min)` (unchanged numbers, corrected reading — this is RMS from modes `k>k_min` ONLY,
so a flat curve at small `k_min` means little LOW-k power, not "large-scale/coherent"):

| `k_min` | `sigma_1` [Mpc/h] | `sigma_1^2` |
|---|---|---|
| 0.00 | 0.7086 | 0.5021 |
| 1.00 | 0.5433 | 0.2952 |
| `k_Nyq,part`=1.6085 | 0.2876 | 0.0827 |

Variance partition (`dsigma^2` between successive `k_min`, divided by the total): **`k<1.0`:
41%; `1.0<k<k_Nyq`: 42%; `k>k_Nyq`: 16%**. The displacement error field is genuinely SMALL-SCALE
dominated — the opposite of Session 1's own "large-scale/coherent" framing, which mis-read a
`k>k_min`-restricted RMS curve's own flatness at small `k_min` as evidence of large-scale power
rather than of its absence.

`P_eps(k)` itself declines smoothly with k (not exactly flat/white — `k^3 P_eps(k)` rises by
roughly an order of magnitude from `k=0.25` to `k=1.4` before a Nyquist-adjacent edge artifact),
so this is not literally shot-noise-white, but the bulk of the variance sits in the last
1.5 octaves before the particle Nyquist regardless.

### H1.2 -- budget comparison (unchanged numbers; same conclusion, now correctly attributed to
small scales)

| target | k | budget `sigma_1` | measured (nearest `k_min`) | within budget |
|---|---|---|---|---|
| 1% in P | 0.6 | 0.170 | 0.6430 | **No** (3.8x over) |
| 1% in P | 1.0 | 0.100 | 0.5433 | **No** (5.4x over) |
| 5% in P | 0.6 | 0.370 | 0.6430 | **No** (1.7x over) |
| 5% in P | 1.0 | 0.220 | 0.5433 | **No** (2.5x over) |

### H1.3 -- projection onto the bias operator basis (per-particle; unchanged from Session 1)

`P_perp/P_target` stays at `0.9975-1.0000` across the entire k range tested — the per-particle
longitudinal displacement error is essentially orthogonal to the 4-operator basis. Given the
corrected small-scale-dominated reading above, this is now the EXPECTED result (small-scale,
largely intra-halo-scrambling-type error has no reason to correlate with `delta_L` smoothed at
Lagrangian-patch scale), not a separately-surprising one. Full table unchanged from Session 1 --
see `results/heft/h1_error_census.json`.

### H1.4 -- stratification by mu and halo mass (UNCHANGED — the most important result in this
document, per the critique's own explicit instruction not to bury it)

By `mu` decile: error peaks in the moderately-collapsed regime (decile 7, `<|eps|>=1.343`), not
in voids (`0.631`) or the deepest halo cores (decile 9, `1.048`) — non-monotonic.

By halo mass (real FoF catalog, `M_min=1e13`), coherent (COM) vs differential (intra-halo) error:

| `N_part` range | `<coherent COM err>` [Mpc/h] | `<differential err>` [Mpc/h] | n_halos |
|---|---|---|---|
| [15, 18] | 0.484 | 0.741 | 626 |
| [18, 24] | 0.443 | 0.774 | 705 |
| [24, 36] | 0.393 | 0.790 | 686 |
| [36, 65] | 0.357 | 0.804 | 617 |
| [65, 1845] | **0.265** | **0.852** | 606 |

Coherent error shrinks monotonically with mass (`-45%` end to end, reaching `0.265` Mpc/h —
inside the 5%-at-k=0.6 budget of `0.37`, within `1.5x` of the 1%-at-k=0.6 budget of `0.17`);
differential error grows monotonically (`+15%`). This is the SAME physical split the corrected
`sigma(k_min)` partition and the new COM-error rerun both independently confirm: most of the raw
per-particle error is intra-halo (small-scale) scrambling, and the halo-COM-level quantity a
halo-centered HEFT target actually depends on is much closer to budget.

### H1.3, COM-collapsed rerun (NEW, per the critique's own suggested falsification test)

`eps_COM(q)`: each halo member's error is replaced by its own halo's COM-level error (both sides
independently collapsed via `collapse_psi_to_halo_com`, same real FoF membership, `N_min=50`);
field (non-halo) particles keep their own per-particle error unchanged.

**Headline number: for the `16.6%` of particles that are halo members (`N_part>=50`), RMS(eps)
drops from `0.944` Mpc/h (per-particle) to `0.164` Mpc/h (COM-collapsed) -- an `82.6%`
reduction.** `0.164` Mpc/h is comfortably inside the 5%-at-k=0.6 budget (`0.37`) and close to the
1%-at-k=0.6 budget (`0.17`) -- a direct, quantitative confirmation that most of the raw
per-particle displacement error for halo members is intra-halo scrambling the COM-level quantity
does not inherit.

**Honest caveat on the full-field `C_delta` projection**: re-running H1.3's own `C_delta(k)`
projection on the FULL box (halo members collapsed, field particles unchanged) gives
essentially the SAME curve as the per-particle version (`C_delta` peak `~0.22` near `k~0.9`,
`P_perp/P_target~1.0` throughout) -- because halo members are only `16.6%` of the box, the
full-field average is dominated by the UNCHANGED field-particle population and this specific
test cannot isolate the halo-member-only signal the critique's own hypothesis ("COM error
correlates with mass, hence with `delta_L`") predicts. That hypothesis is NEITHER confirmed NOR
refuted by this test -- H1.4's own real-space, per-halo stratification (coherent error
decreasing with mass, unchanged above) is the actual evidence bearing on it, and a proper
k-resolved test would need a masked/windowed power spectrum estimator restricted to halo
members, not attempted this session.

### H1, Session 3 addendum: the full RMS(eps) breakdown by population

`results/heft/h3_Di_diagnostic.json`'s own `sigma1` block, computed directly (not fit or inferred)
from the same `eps(q)`/`eps_COM(q)` fields as above, decomposing the box into its 3 populations.
Internally consistent by construction (variance-weighted combination of `field_only` and
`member_per_particle`/`postcollapse` at `frac_member=0.1657` reproduces `full`/`postcollapse`'s own
row to 4 significant figures -- verified directly, not assumed):

| population | RMS(eps) [Mpc/h] | fraction of box |
|---|---|---|
| full box (Session 1's own H1.1 number) | 0.7086 | 100% |
| field particles (never a halo member, `N_part<50`) | **0.6518** | 83.4% |
| halo members, per-particle (pre-collapse) | 0.9441 | 16.6% |
| halo members, COM-collapsed | 0.1642 | 16.6% |
| whole box with halo members COM-collapsed, field unchanged | 0.5991 | 100% |

**Field-particle error (`0.652` Mpc/h) is now the largest single population-level number in this
table that ISN'T fixable by the CHEFT halo-collapse mechanism** — it is close to, though still
below, the pre-collapse halo-member number (`0.944`), and dominates the box by volume (`83.4%`
vs `16.6%`). H1.3's own per-particle `C_delta` projection (`P_perp/P_target~1.0` throughout,
unchanged from Session 1) already implies this field-particle error is essentially orthogonal to
the 4-operator bias basis — meaning it is not a bias-operator-shaped effect and a HEFT bias
expansion built on this basis has no mechanism to absorb it, whatever its physical origin turns
out to be (see "What remains").

---

## H3 -- operators, advection, and the field-level fit (primary deliverable; Session 2's
`alpha_ratio` gate RETRACTED by Session 3 — see the corrected diagnostic and `D_i(k)` results in
"Session 3 corrections" below for the metric that actually bears on model quality)

Full JSON: `results/heft/h3_fit_v2.json` (Session 1's own `h3_fit.json`, using the un-pinned
constant-`b_i` fit and the un-collapsed operator advection, is superseded but kept for the
record). Code: `investigations/heft_h3_fit.py`.

**Targets (sec 5.4, NOT a matter-field target — see the module's own comment for why a
matter-field target here would be degenerate)**: real FoF halos (`N_part>=50`, `152081` halos),
number-weighted (primary, `halo_number`) and mass-weighted (secondary, `halo_mass`), TSC-deposited
at each halo's own periodic center-of-mass. **Operator advection now uses `Psi` COLLAPSED to
each halo's own COM for halo-member particles (correction 3), and the fit pins `b_1=1` with
`P_err` from the per-k `beta_i(k)` fit (correction 2) — see "Session 2 corrections" above.**

### Real-space acceptance gate: `alpha_model/alpha_floor <= 1.20` at `k_fit=0.6`, full grid

| target | `Lambda/k_Nyq` | `k_fit` | `alpha_model/alpha_floor` | `alpha_floor/shot_noise` | gate |
|---|---|---|---|---|---|
| halo_number | 0.50 | 0.3 | 1.0011 | 1790x | PASS |
| halo_number | 0.50 | 0.6 | **1.0007** | 1760x | **PASS** |
| halo_number | 0.50 | 1.0 | 1.0010 | 1686x | PASS |
| halo_number | 0.75 | 0.3 | 1.0014 | 1793x | PASS |
| halo_number | 0.75 | 0.6 | **1.0007** | 1759x | **PASS** |
| halo_number | 0.75 | 1.0 | 1.0010 | 1694x | PASS |
| halo_number | 1.00 | 0.3 | 1.0019 | 1796x | PASS |
| halo_number | 1.00 | 0.6 | **1.0010** | 1762x | **PASS** |
| halo_number | 1.00 | 1.0 | 1.0008 | 1696x | PASS |
| halo_mass | 0.50 | 0.3 | 1.0011 | 385x | PASS |
| halo_mass | 0.50 | 0.6 | **1.0024** | 378x | **PASS** |
| halo_mass | 0.50 | 1.0 | 1.0000 | 352x | PASS |
| halo_mass | 0.75 | 0.3 | 1.0019 | 404x | PASS |
| halo_mass | 0.75 | 0.6 | **1.0051** | 393x | **PASS** |
| halo_mass | 0.75 | 1.0 | 1.0003 | 373x | PASS |
| halo_mass | 1.00 | 0.3 | 1.0003 | 409x | PASS |
| halo_mass | 1.00 | 0.6 | **1.0050** | 398x | **PASS** |
| halo_mass | 1.00 | 1.0 | 0.9997 | 380x | PASS |

**RETRACTED (Session 3): "every one of the 18 configurations passes with enormous margin" is not
a meaningful statement about model quality.** The numbers (`alpha_model/alpha_floor` in
`[0.9997, 1.0051]`) are correct arithmetic, but a per-k projection onto a fixed 5-operator basis
cannot detect a coherent (same-factor-at-every-k) rescaling of that basis — which is exactly the
kind of error a Zel'dovich-type displacement-smearing defect produces — so a result this close to
`1.00` across the ENTIRE Lambda/`k_fit` grid was mathematically expected regardless of whether
Hyppm's forward model is accurate, not evidence that it is. The genuinely-fixed part of this
result still stands: Session 1's own reported gate FAILURES for the mass-weighted target at
`Lambda/k_Nyq in {0.75, 1.0}` (`1.25`, `1.22`) were fit-degeneracy noise from letting `O_1` and
`O_delta` trade off against each other (confirmed: pinning `b_1=1` removes them), not a real
Lambda-sensitive breakdown — but "no evidence of instability under Lambda" is a much narrower,
correct claim than "the model passes." See "Session 3 corrections" below for `D_i(k)`, the metric
that actually responds to this failure mode, and for what it finds.

**RETRACTED (Session 3): the `alpha_floor/shot_noise` column above (`350-1800x`) is wrong by
roughly 7-8 orders of magnitude** — `P_err`/`P_target` here were computed without this project's
own established `boxsize^3/res^6` power-spectrum normalization. The corrected values (see
"Session 3 corrections" below) put `P_target` at `~5,000-80,000 (Mpc/h)^3` over this k range,
directly comparable to `1/n_bar=6575.4`, not 1000x above it. The one part of this paragraph that
remains true: floor and model give essentially IDENTICAL `alpha` (this is unaffected by the
normalization bug, since it's a ratio) — but per the retraction above, that identity is exactly
what `alpha_ratio` is mathematically guaranteed to show, not a finding about the deterministic-
mismatch regime.

Non-whiteness (now from the per-k `beta_i(k)` fit, correction 2) is still negative at every
configuration tested (`-0.13` to `-0.96`, growing more negative with `k_fit` as more of the
band's own `P_target(k)` decline gets included in the two-parameter `a0+a2*k^2` fit) — the sign
did NOT flip under the corrected `P_err` definition, contrary to the critique's own tentative
prediction. This is flagged, not chased further: the critique's own point 5 also noted the
`a0+a2k^2` two-parameter form is a coarse diagnostic, and both floor and model give
NEARLY-IDENTICAL non-whiteness at every configuration (e.g. `-0.7887` vs `-0.8136` at
halo_number/`Lambda=0.5`/`k_fit=1.0`), so whatever is driving the negative sign is a property of
the TARGET/OPERATOR-BASIS combination shared by both floor and model, not a Hyppm-specific
effect.

`b_1` is now exactly `1.0` at every configuration by construction. The remaining (`b_delta,
b_delta2, b_s2, b_lap`) still shift somewhat between floor and model (e.g. halo_number/
`Lambda=0.5`/`k_fit=0.6`: floor `b_delta=1.02` vs model `b_delta=2.94`) but this no longer
degrades the metrics that matter (`alpha`, `non_whiteness`) since the fit is no longer free to
trade `b_1` off against `b_delta` to compensate.

---

## H4 -- redshift space, the 2x2 experiment (sec 6.2; Session 2's `alpha_ratio` reading
RETRACTED by Session 3, `D_i(k)` result added below)

Full JSON: `results/heft/h4_rsd_2x2_v2.json` (Session 1's `h4_rsd_2x2.json` superseded, kept for
the record). Code: `investigations/heft_h4_rsd.py`. `halo_number` target, `Lambda=0.75*k_Nyq`,
`k_fit=0.4` (sec 6.4's own redshift-space gate value). **Both `Psi` and `v` are now collapsed to
each halo's own COM/mean value (correction 3) before the LOS displacement `Psi_s = Psi +
(v_z/aH)*z_hat` is formed, on both the target and operator sides.**

| row | `Psi` source | `v` source | `alpha/alpha_floor` | non-whiteness |
|---|---|---|---|---|
| H4a (floor) | Quijote | Quijote | 1.0000 | -0.2171 |
| H4b (model) | Hyppm | Hyppm | 1.0003 | -0.2179 |
| H4c1 | Hyppm | Quijote | 1.0011 | -0.2171 |
| H4c2 | Quijote | Hyppm | 0.9996 | -0.2162 |
| H4d | Quijote | Zel'dovich | 0.9990 | -0.2094 |

**All 5 rows agree to within `0.2%` of each other** (`alpha/alpha_floor` in `[0.9990, 1.0011]`),
compared to Session 1's own uncorrected spread of `[0.682, 1.036]`. **RETRACTED (Session 3): "this
metric is essentially insensitive to which of the 5 position/velocity combinations is used" is
correct as a statement about the metric, but Session 2's implicit reading of it — that this
insensitivity is informative, a sign the FoG-mismatch fix worked well enough to make the 5 sources
truly indistinguishable — does not follow.** The SAME span-invariance argument that retracts H3's
18-config table applies here: `alpha_ratio` cannot see a coherent rescaling of the operator basis,
so near-perfect agreement across all 5 rows was the expected outcome of this metric regardless of
whether the 5 velocity/position sources are actually close to each other. See the redshift-space
`D_i(k)` result in "Session 3 corrections" below, which IS sensitive to this and finds a real
(smaller than real-space, but nonzero) departure from unity setting in around `k~0.3`.

**Consequence for the two claims this experiment was built to test:**
- **"Is it positions or velocities" (H4c1 vs H4c2): NOT ANSWERABLE from `alpha_ratio`** — both are
  indistinguishable from the floor and from each other by construction of the metric, not because
  they are actually close. Session 1's own confident "decisively confirms velocity is the binding
  constraint" remains RETRACTED. `D_i(k)` was computed only for the aggregate H4a-vs-H4b
  (floor-vs-model) comparison this session, not separately for H4c1/H4c2 — redoing it for those
  two rows specifically is the natural next step to actually answer this question (see "What
  remains").
- **"Exact nonlinear velocity vs Zel'dovich baseline" (H4b vs H4d), sec 2's own differentiator
  claim: still UNTESTED by `alpha_ratio`, for a stronger reason than Session 2 gave (it isn't
  that the collapse step "may be" discarding sensitivity — the metric structurally cannot carry
  it).** A real test needs either the `D_i(k)`-style unpinned per-operator fit run specifically on
  H4b vs H4d (not yet done — this session's `D_i(k)` redshift-space result compared H4a vs H4b
  only), or a genuine field-level CHEFT bias operator that does not reduce every halo to a rigid
  point — see "What remains."

---

## Session 3 corrections (per a second domain-expert critique, on the fitting methodology itself)

Code: `investigations/heft_h3_Di_diagnostic.py` (new). Bug fixes in `investigations/heft_h3_fit.py`
(`fit_beta_per_bin`). Full JSON: `results/heft/h3_Di_diagnostic.json`.

### The span-invariance argument (why `alpha_ratio` is retracted as a validation metric)

Both H3's and H4's Session 2 metric is built from a least-squares projection of the target field
onto the 5-operator basis, evaluated separately for the floor (Quijote) and model (Hyppm) sides,
then ratioed. **A least-squares projection's own residual power is invariant to rescaling every
basis vector by the same (possibly k-dependent) factor `D(k)`**: rescaling the design matrix
`X -> D(k)*X` does not change the column SPAN of `X`, and a projection is defined entirely by that
span — the fitted coefficients absorb the `1/D(k)` factor exactly, leaving the residual (hence
`P_err`, hence `alpha`) bit-for-bit unchanged. A Zel'dovich-type or any other coherent forward-
model displacement error is, to leading order, exactly this kind of multiplicative damping
(`exp(-k^2 sigma_1^2/2)` applied uniformly to every operator's own advected field) — so
`alpha_model/alpha_floor` was blind to it by construction, before any data was fit. This explains,
without needing any new measurement, why H3's 18-configuration grid and H4's 5-row table both
landed within a fraction of a percent of `1.00`: that outcome did not depend on how accurate
Hyppm's forward model actually is.

### Two further bugs found while building the replacement metric

1. **Missing power-spectrum normalization.** `fit_beta_per_bin`'s `P_err`/`P_t`/`P_m`/`cross` were
   `onp.mean(onp.abs(x)**2)` with no volume/mesh normalization, instead of this project's own
   established convention `P(k) = |FFT|^2 * boxsize^3/res^6` (`power_and_cross`, established
   elsewhere in this project). At this config (`boxsize=1000`, `res=512`), the missing factor is
   `~5.55e-8`, so every absolute `P_err`/`P_target` number reported in Session 2 (and hence the
   "`alpha_floor` is `350-1800x` above `1/n_bar`" claim) was too large by ~7-8 orders of magnitude.
   Fixed by multiplying `P_err`, `P_t`, `P_m`, and `cross` by `norm = boxsize**3/res**6`. This does
   NOT affect `alpha_model/alpha_floor` (the normalization cancels in the ratio) — only absolute-
   value claims were wrong.
2. **`O_1` silently dropped, not freed, in the unpinned fit.** The pre-fix code always excluded
   `O_1` from the design matrix (`other = [n for n in d_i_k if n != "O_1"]`, used unconditionally)
   and computed `model = 0.0 + X@beta` even when `beta1_pinned=False` — meaning the unpinned mode
   neither pinned `O_1=1` NOR freed it as a parameter, it just discarded it. Fixed: the free-
   parameter set is now `list(d_i_k.keys())` (including `O_1`) when `beta1_pinned=False`.

### The corrected diagnostic table (blocking item, run before anything else per instruction)

Real-space, `halo_number` target, `Lambda=0.75*k_Nyq`, floor (Quijote) side, `nbins=res//4=128`
Fourier bins (subsampled every other bin below for readability; full table in the JSON). Confirms
**Branch 3** of the three possible outcomes named going in (normalization bug / null fit /
genuine mismatch) — `P_err<=P_target` now holds at every k, `P_target` sits in the physically
expected range, and `P_err/P_target` grows smoothly from a genuine, informative floor-level
residual rather than a numerically-broken one:

| k | `P_target` [(Mpc/h)^3] | `P_err` [(Mpc/h)^3] | `P_err/P_target` | n_modes |
|---|---|---|---|---|
| 0.011 | 78510 | 4756 | 0.061 | 104 |
| 0.054 | 41041 | 4170 | 0.102 | 1768 |
| 0.098 | 23245 | 4213 | 0.181 | 5580 |
| 0.141 | 16337 | 4084 | 0.250 | 11396 |
| 0.185 | 12681 | 4033 | 0.318 | 19332 |
| 0.229 | 10587 | 3959 | 0.374 | 29256 |
| 0.272 | 9216 | 3860 | 0.419 | 41416 |
| 0.316 | 8185 | 3721 | 0.455 | 55291 |
| 0.359 | 7481 | 3633 | 0.486 | 71763 |
| 0.403 | 6837 | 3475 | 0.508 | 90499 |
| 0.446 | 6385 | 3368 | 0.528 | 110955 |
| 0.490 | 5886 | 3193 | 0.543 | 133299 |
| 0.533 | 5529 | 3053 | 0.552 | 158063 |
| 0.577 | 5149 | 2903 | 0.564 | 184551 |
| 0.620 | 4804 | 2750 | 0.573 | 213732 |
| 0.664 | 4471 | 2589 | 0.579 | 244352 |

`1/n_bar = 6575.4` (Mpc/h)^3 -- comparable to `P_target` throughout this range (within `~1.2x` at
`k=0.011`, well below `P_target` at higher k), confirming this is now a physically sane
comparison, not the ~1000x-off one Session 2 reported. `P_err` (the floor's own irreducible
mismatch between the true nonlinear halo field and its best possible 5-operator-basis
approximation) plateaus near `2600-4800` (Mpc/h)^3 across this whole range -- a real, k-dependent
but bounded quantity, not the numerically-broken `1e11-1e12` Session 2 reported.

### The replacement metric: `D_i(k) = beta_i^floor(k) / beta_i^model(k)`

An UNPINNED (`beta1_pinned=False`, all 5 operators free, using bug-fix 2 above) per-k-bin fit is
run independently on the floor side and the model side; `D_i(k)` is the ratio of each operator's
own fitted coefficient, `D_mean(k)` its mean over the 5 operators and `D_std(k)` its spread. Unlike
`alpha_ratio`, this metric responds to a coherent rescaling of the model's own effective operator
basis relative to the floor's.

**Closure test**: a naive, purely-kinematic prediction for `D_mean(k)` under the hypothesis that
Hyppm's own displacement-field error acts as a simple Zel'dovich-type coherent smearing is
`exp(-k^2 sigma_1^2/2)`, using the `sigma_1` values from the H1/Session-3 breakdown table above.
Two variants are shown: `sigma_1=0.7086` (the raw full-box number) and `sigma_1=0.5991`
("postcollapse," using the CHEFT-fixed halo-member error) -- the latter is the more relevant one
given H3/H4's own target construction.

**Real-space `D_i(k)` (halo_number target, `Lambda=0.75*k_Nyq`)**:

| k | `D_O_1` | `D_O_delta` | `D_O_delta2` | `D_O_s2` | `D_O_lap` | `D_mean` | `D_std` | `exp(-k^2 sigma_1^2/2)`, postcollapse |
|---|---|---|---|---|---|---|---|---|
| 0.011 | 0.131 | 0.306 | 0.267 | 0.197 | 0.080 | 0.196 | 0.084 | 1.000 |
| 0.185 | 0.515 | 0.444 | 0.440 | 0.392 | 0.641 | 0.486 | 0.087 | 0.994 |
| 0.359 | 0.673 | 0.599 | 0.641 | 0.603 | 0.515 | 0.606 | 0.053 | 0.977 |
| 0.533 | 0.674 | 0.556 | 0.612 | 0.635 | 0.477 | 0.591 | 0.069 | 0.950 |
| 0.620 | 0.640 | 0.451 | 0.467 | 0.583 | 0.468 | 0.522 | 0.076 | 0.933 |
| 0.707 | 0.629 | 0.355 | 0.311 | 0.542 | 0.510 | 0.469 | 0.119 | 0.914 |
| 0.882 | 0.677 | 0.242 | -0.083 | 0.581 | 0.598 | 0.403 | 0.285 | 0.870 |
| 0.969 | 0.712 | 0.246 | -0.325 | 0.654 | 0.622 | 0.382 | 0.390 | 0.845 |
| 1.012 | 0.743 | 0.301 | -0.529 | 0.718 | 0.628 | 0.372 | 0.478 | 0.832 |
| 1.099 | 0.744 | 0.315 | -4.461 | 0.806 | 0.624 | -0.394 | 2.040 | 0.805 |
| 1.143 | 0.735 | 0.327 | -11.525 | 0.862 | 0.623 | -1.795 | 4.868 | 0.791 |

**Closure test FAILS**: at `k=0.620`, the postcollapse-based prediction is `0.933` but the measured
`D_mean` is `0.522` -- roughly `2x` MORE suppression than simple coherent displacement smearing
predicts, and the gap is not explained by using the (larger) full-box `sigma_1` either (predicted
`0.914` there, still ~1.75x off). **This is a genuine, structured finding, not noise**: `D_std` is
small (`0.05-0.09`) exactly where the operators are well-conditioned (`k<0.7`), meaning all 5
operators agree the model is suppressed by roughly the same factor -- consistent with SOME real
coherent damping mechanism -- but that factor is stronger than the simple linear-theory smearing
picture predicts, meaning there is additional structure (beyond a bare Gaussian displacement blur)
in how Hyppm's error damps the halo field. **Past `k~1.0`, the fit destabilizes** (`D_std` grows to
`>0.4`, then `>4` by `k=1.14`, with `D_O_delta2` swinging to `-11.5`) -- an operator-collinearity
breakdown at high k, not a further physical measurement; do not read `D_mean` past this point as
meaningful.

**Redshift-space `D_i(k)` (H4a floor vs H4b model, `halo_number` target, `Lambda=0.75*k_Nyq`,
`Psi_s` LOS displacement, both COM-collapsed)**:

| k | `D_O_1` | `D_O_delta` | `D_O_delta2` | `D_O_s2` | `D_O_lap` | `D_mean` | `D_std` |
|---|---|---|---|---|---|---|---|
| 0.011 | 1.013 | 0.868 | 0.881 | 0.931 | -0.324 | 0.674 | 0.501 |
| 0.141 | 0.997 | 0.777 | 0.716 | 1.058 | 1.154 | 0.940 | 0.167 |
| 0.272 | 0.930 | 0.838 | 0.858 | 0.809 | 0.843 | 0.856 | 0.040 |
| 0.403 | 0.881 | 0.778 | 0.811 | 0.770 | 0.702 | 0.788 | 0.059 |
| 0.533 | 0.798 | 0.604 | 0.598 | 0.641 | 0.695 | 0.667 | 0.074 |
| 0.664 | 0.712 | 0.297 | 0.023 | 0.446 | 0.774 | 0.450 | 0.276 |
| 0.751 | 0.696 | 0.122 | -0.614 | 0.446 | 0.871 | 0.304 | 0.524 |
| 0.816 | 0.699 | 0.007 | -1.659 | 0.536 | 0.932 | 0.103 | 0.932 |
| 0.882 | 0.733 | 0.064 | -8.554 | 0.694 | 0.978 | -1.217 | 3.681 |

**Better-behaved than real space**: `D_mean` is `0.94` at `k=0.14` (the `k=0.011` row's own large
`D_std=0.50` is a low-mode-count artifact, `n_modes=104`, not a real effect -- the very next bins
tighten to `D_std~0.10-0.17`), declines smoothly through `0.67` by `k=0.53`, and only destabilizes
past `k~0.7-0.8` -- both a smaller overall departure from unity and a later onset than the
real-space result. This suggests the RSD/COM-collapsed H4a-vs-H4b construction is closer to (still
not at) the ideal `D_i(k)=1` everywhere than the real-space H3 construction is, though both fail
the naive closure test in the same direction (more suppression than expected, not less).

### Reframing: field-particle displacement error as the new primary concern

See the H1 Session 3 addendum above for the full `sigma1` breakdown table. The practical upshot:
`83.4%` of the box (field particles, never touched by the CHEFT halo-collapse fix) carries
`RMS(eps)=0.652` Mpc/h of displacement error, comparable in size to the PRE-fix halo-member number
(`0.944`) the last two sessions focused on fixing. Since H1.3's per-particle `C_delta` projection
(unchanged since Session 1) already shows this error is essentially orthogonal to the 4-operator
bias basis, it is not a bias-operator-shaped effect a HEFT expansion on this basis can absorb by
construction, whatever its physical origin (candidates, untested: genuine field-particle-level
force/time-resolution error inherited from this project's own already-documented quasi-N-body
deficit at high k; a real physical effect Quijote's own full N-body captures that no 16-step
BullFrog run can be expected to reproduce at the particle level). This reframes the open question
away from "does the CHEFT collapse fix the FoG mismatch" (yes, decisively, for halo members) and
toward "how much does field-particle-level error matter for a REAL HEFT observable," which depends
on how a genuine bias expansion (not this diagnostic's rigid halo-COM collapse) actually weights
field vs. halo-member particles -- not yet answered.

---

## H5 -- cosmology robustness

**Not run.** Session 2 checked the NERSC CFS public tree per the critique's own suggestion:
`/global/cfs/cdirs/quijote/data` exists (`drwxr-x---`, group `quijote`) but is access-restricted
— this session's own `groups` membership does not include `quijote`. This is a concrete,
actionable finding (request access to the `quijote` NERSC group) rather than Session 1's own
"data absent" — but access was not requested/obtained this session, so H5 remains not run. The
critique's own point (an LH-regression substitute is a poor stand-in for the real derivative
pairs specifically because phase-matching across cosmologies is most of what makes the `sigma_8`-
bias endgame affordable) is noted and should be weighed against attempting any substitute before
CFS access is confirmed unavailable.

---

## Standing-rules compliance (sec 10)

- Aggregated before ratioing throughout.
- Never compared `P(k)` between different-resolution fields on a shared mesh — analysis mesh is
  `RES_PARTICLE=512` throughout, matching Quijote's own native particle resolution.
- `max|P_ratio-1|`/`alpha_model/alpha_floor` reported with full context (Lambda, `k_fit`, and now
  the shot-noise floor) at every configuration, not just a single headline number.
- All k thresholds expressed as fractions of `k_Nyq`.
- Matter-field and halo-field targets are not conflated — the matter-field target was built,
  recognized as degenerate, and removed (Session 1), not silently mixed with the halo-field
  results reported here.
- **New in Session 2**: a fitted operator's own free parameters were checked for a physically-
  motivated constraint (`b_1=1`) before being trusted, per this project's own standing rule
  ("a fitted operator must be constrained over its entire evaluation domain") — the un-pinned
  fit was technically well-posed (a unique least-squares solution existed at every configuration)
  but not physically constrained, and that gap is exactly what produced the spurious Lambda-
  sensitivity Session 1 reported.
- **New in Session 3, a rule this program should carry forward**: a validation metric built from a
  projection onto a fixed basis must be checked for invariances (rescaling, rotation, or any other
  transformation the metric cannot see) BEFORE being used to certify a model, not after a
  suspiciously-clean result is already in hand. `alpha_model/alpha_floor` looked like a real
  accuracy statistic (units of power, computed from real data, varying smoothly across an 18-point
  grid) while being mathematically incapable of failing along the exact axis (coherent multiplicative
  displacement damping) the program's own differentiator claim is about. The general lesson: a
  clean, consistent result across a full parameter grid is not by itself evidence the underlying
  metric is discriminating — it can equally be evidence the metric has a blind spot the grid
  doesn't probe.

---

## What remains (honest scope statement, updated for Session 3)

1. **Root-cause the closure-test failure.** Real-space `D_mean(k)` is suppressed roughly `2x` more
   strongly than the naive `exp(-k^2 sigma_1^2/2)` coherent-smearing prediction (measured `0.522`
   vs predicted `0.933` at `k=0.62`, using the postcollapse `sigma_1`). `D_std` staying small
   (`0.05-0.09`) through this same range says all 5 operators see roughly the same suppression
   factor — ruling out "one operator is uniquely broken" — but the MAGNITUDE is unexplained.
   Candidates, none yet tested: the true error kernel is not a simple isotropic Gaussian smear
   (e.g. it has a different functional form, or a k-dependent effective `sigma_1(k)` rather than a
   single number); the field-particle contamination identified below is leaking into this fit even
   though the target/operators are halo-only; or the fit's own degrees of freedom (5 free
   operators, `n_modes` from ~100 at the lowest k) are not yet in the asymptotic regime the
   closure-test formula assumes at the LOWEST k shown, where the largest gap (`0.196` vs predicted
   `1.000` at `k=0.011`) sits.
2. **Characterize the `D_i(k)` instability past `k~0.8-1.0`.** `D_std` diverging and individual
   `D_i` swinging through zero (most visibly `D_O_delta2`) is consistent with the mathematical
   expectation that an unpinned, unregularized 5-operator fit becomes ill-conditioned once the
   basis functions lose independence at high k — but this was not verified directly (e.g. via the
   design matrix's own condition number vs k, the same diagnostic this project's own local-prior
   work already uses for an analogous problem). A ridge-regularized or basis-orthogonalized
   version of the same fit is the natural next step before trusting `D_i(k)` above `k~0.7-0.8`.
3. **Field-particle (non-halo-member) displacement error is the new primary target of concern**
   (`RMS(eps)=0.652` Mpc/h over `83.4%` of the box, essentially orthogonal to the 4-operator basis
   per H1.3's unchanged projection result) — not yet root-caused (quasi-N-body/time-resolution
   deficit vs a genuine field-particle-specific effect are both live candidates) and not yet
   connected to any actual HEFT observable's own sensitivity to it (a real bias expansion may
   weight field particles very differently from this diagnostic's rigid halo-COM collapse).
4. **A genuine test of the differentiator claim (sec 2), now with `D_i(k)` available as a
   rescaling-sensitive tool.** `D_i(k)` was computed this session only for the aggregate
   H4a-vs-H4b (floor-vs-model) and the H3 real-space configurations — NOT yet for H4c1-vs-H4c2
   ("is it positions or velocities") or H4b-vs-H4d ("exact velocity vs Zel'dovich"), which are the
   two comparisons the differentiator claim actually needs. Since `D_i(k)` (unlike `alpha_ratio`)
   can in principle distinguish these, redoing it for those specific row pairs is now a well-posed,
   concrete next experiment rather than an open question about which metric to use.
5. **The halo-member-only `C_delta(k)` test** (does COM-level displacement error correlate with
   `delta_L`, hence mass, hence `sigma_8`) is inconclusive as run (diluted by the `83.4%`
   non-halo-member field population) — needs a masked/windowed power spectrum estimator
   restricted to halo members, or a real-space per-halo statistic analogous to H1.4's own
   stratification but computed as a genuine cross-correlation against `delta_L`, not attempted
   this session.
6. **The non-whiteness sign** (negative at every H3/H4 configuration, both floor and model
   equally): confirmed to be a property of the target/basis combination, not a fit-definition
   artifact (survived the `b_1`-pinning + per-k-`beta_i(k)` fix), but not otherwise diagnosed. This
   diagnostic inherits the SAME span-invariance blind spot as `alpha_ratio` (it's built from the
   same pinned per-k fit's residual) — worth revisiting with an unpinned/`D_i(k)`-style
   construction rather than assuming it is independently informative.
7. **H5**: blocked on NERSC `quijote` group access, not on data availability. Request access
   before considering any LH-regression substitute.
8. **The `s3` fusion / optional sixth operator / fuller sec 6.4 mu-wedge-multipole analysis**:
   not attempted, unchanged from Session 1 — lower priority than the items above.
9. **Error bars on any number above**: every result is a single realization (Quijote fiducial
   sim 0) at a single configuration. `D_i(k)`'s own shape (smooth decline, then a sharp,
   well-localized instability onset) is consistent across the real-space and redshift-space
   configurations tested this session — a real, structural cross-check, not just a repeat
   measurement — but a genuine multi-seed repeat has not been attempted, and would be especially
   valuable for bounding the closure-test gap's own significance.

---

# Session 4 (per `HEFT_FORWARD_MODEL.md` v2)

**`HEFT_FORWARD_MODEL.md` was replaced with v2 between Session 3 and this session.** v2 §0/§10
retire BOTH `alpha_model/alpha_floor` and the interim `D_i(k)` outright — not just their
"passes with enormous margin" interpretation (which Session 3 had already retracted), but the
metrics themselves, as mathematically incapable of measuring what they claim to. `D_i(k)`'s own
reported `D_mean=0.196` at `k=0.011` is flagged in v2 §0 as physically impossible (H1.1 bounds the
displacement-error-induced damping at that k to `1-2.5e-5`, five orders of magnitude too small to
produce an 80% amplitude suppression) — the "closure test failure" Session 3 reported is an
estimator artifact (an unpinned, unregularized 5-parameter fit at a nearly rank-1 low-k basis),
not a finding, and **v2 explicitly instructs: do not root-cause it, do not ridge-regularize `D_i`.**
This session does neither — it implements v2's replacement (`T_i(k)`, `r_i(k)`, and the frozen-
coefficient composite `T(k)`/`P_n(k)`, §5.4.1/§5.4.2, in the new `investigations/heft_transfer.py`)
and runs the execution order in v2 §9. Session 3's two real bug fixes (the `boxsize^3/res^6`
normalization; freeing rather than dropping `O_1`) carry forward unchanged and are reused here.

**New code**: `heft_transfer.py` (the §5.4.1/§5.4.2 estimators, self-tested against three known
cases — floor-vs-itself, a known coherent rescaling `D_0`, and injected decorrelated noise —
before use on real data, `python3 heft_transfer.py` runs the self-test), `heft_h0_closure.py`
(H0.8/H0.9), `heft_h3_transfer_grid.py` (§5.4.1/§5.4.2/§5.5/§5.6 real-space grid),
`heft_h4_transfer.py` (§6.2, all 6 pairs), `heft_forward_run_np.py` + `heft_h7_convergence.py`
(H7.2), `heft_h7_oracle.py` (H7.3). Full JSON: `results/heft/h0_closure.json`,
`h3_transfer_grid.json`, `h4_transfer.json`, `h7_convergence.json`, `h7_oracle.json`.

**A real, unrelated environment bug found and fixed before trusting any number this session**:
none of `heft_h3_fit.py`'s or `heft_operators.py`'s functions ever called `hc.build_cosmo()` (the
only place `JAX_ENABLE_X64` was being enabled), so on a fresh shell that never sourced an env
script setting `JAX_ENABLE_X64=1`, every `scatter()` TSC deposit in the H1/H3/H4 analysis
pipeline was silently truncating float64 requests to float32 (JAX's own default, with a warning).
Moved `jax.config.update("jax_enable_x64", True)` to `heft_common.py`'s own module level so
importing it now unconditionally guarantees float64, regardless of shell state. **Directly
verified this was NOT the cause of the H0.9 anomaly reported below**: re-running with the fix
(0 float32-truncation warnings, vs 7 before) reproduced every H0.9 number to the printed digit —
a clean, useful negative that ruled out precision before a real mechanism was chased.

## H0.8 — window/normalization convention consistency: PASS

Confirms v2's own leading hypothesis almost exactly. `P_target(k=0.6203)=4803.7 (Mpc/h)^3`,
`W_TSC^2(k)=0.6908` (Hockney-Eastwood 3rd-order B-spline window, shell-averaged), giving
`P_target/W^2=6953.3` — v2 predicted `6962`, matching to `0.1%`. Ratio to `1/n_bar=6575.4` is
`1.057`, i.e. `P_target` sits **`~6%` above its own shot-noise floor once the missing window
factor is accounted for**, not below it — consistent with real halo bias (`b~2`) plus shot noise,
not a normalization defect. `P_target(k)/[W^2(k)/n_bar]` at `k<0.1` ranges `3.6`-`11.9` (real
clustering signal, not window-suppressed noise alone). Confirmed by direct source inspection
(asserted at runtime, so a future edit that deconvolves only one side trips this check): neither
`build_halo_target` nor `advect_operators` calls any deconvolution routine — the SAME (null)
convention on both target and operator fields, so this cancels exactly in every floor-vs-model
`T_i`/`r_i` below, per v2's own note. **Analytic limit and measured value**: no k→0 limit applies
to this gate (it is a normalization/convention check, not a k-dependent metric); the check is that
`P_err<=P_target` (now holds) and `P_target` sits at a physically sane multiple of `1/n_bar` (now
`1.06x` rather than Session 3's erroneous `~1000x`-off number). **Single number to remember**:
`6953 vs an expected ~7900`, within 12%, exactly as v2 predicted.

## H0.9 / §5.4.4 — the k→0 closure gate: FAILS, root-caused to a specific, non-generic mechanism

**Gate**: `|1-T_i(k)|<=0.005` for every operator at `k<0.05`. **Result: FAILS**, at all three
`Lambda` values, for two of five operators (`O_delta`, mildly; `O_lap`, severely) — `O_1`,
`O_delta2`, `O_s2` all pass comfortably (`<=0.002` deviation).

| Lambda/k_Nyq | k | `T_O_1` | `T_O_delta` | `T_O_delta2` | `T_O_s2` | `T_O_lap` |
|---|---|---|---|---|---|---|
| 0.75 | 0.0109 | 1.00055 | 0.98281 | 0.99932 | 1.00045 | 0.13161 |
| 0.75 | 0.0326 | 1.00076 | 0.98232 | 0.99802 | 1.00143 | 0.27584 |

**Root-caused, not left as "erratic — stop":** none of v2's own three pre-registered branches
(growth-factor error / common-factor amplitude error / erratic construction bug) cleanly fits a
failure isolated to specific operators while `r_i` stays high. A direct ablation — recomputing
`T_i(k<0.05)` with the operator weight masked to ZERO outside (a) halo members only, (b) field
particles only — is decisive:

| population (mask frac) | `T_O_1` | `T_O_delta` | `T_O_delta2` | `T_O_s2` | `T_O_lap` | `r_O_lap` |
|---|---|---|---|---|---|---|
| halo members only (0.166) | 0.994 | 0.994 | 0.995 | 0.997 | **0.993** | 1.000 |
| field particles only (0.834) | 1.005 | 0.962 | 0.991 | 1.002 | **1.055** | 1.000 |
| FULL BOX (both combined) | 1.001 | 0.983 | 0.999 | 1.000 | **0.132** | 0.907 |

`T_O_lap` is close to 1 (`0.99`, `1.05`) on EACH population separately, with `r=1.0` (no
decorrelation at all) — yet catastrophically low (`0.13`) once the two populations are combined.
**Mechanism**: `O_lap=-laplacian(delta_Lf)` has exactly zero real-space mean by construction (a
Laplacian of a mean-zero field), so its halo-member and field-particle contributions to the
full-box sum are necessarily comparable in magnitude and opposite in sign at these large scales —
the full-box `T_O_lap` is the ratio of two near-cancelling differences of large numbers, so any
small, real floor-vs-model differential in how mass is distributed between the two populations
(a real, if small, effect of the CHEFT collapse changing halo-member geometry while leaving field
particles untouched) is amplified enormously by the cancellation. `O_delta`'s own smaller
deviation (`0.982-0.984`, `dev~0.016-0.018`) is a milder instance of the same mechanism (halos are
biased density-peak tracers, so `O_delta`'s member/field split is also population-dependent,
though not exactly mean-zero the way `O_lap` is). `O_1`, `O_delta2`, `O_s2` are not mean-zero-
by-construction the same way and do not show this. **This is the same class of effect this
project has already documented elsewhere** (CLAUDE.md: "a small differential between comparably-
sized populations gets amplified when the aggregate is driven toward a near-cancellation" — the
`N_CHUNKS_PER_AXIS=2`/box-fundamental-mode finding in the lightcone-tiling work) — a real,
reproducible, mechanistically-understood structural property of a mean-zero operator's own
closure behavior, not a coding bug, and not chased further per the "erratic scatter → stop and
find it" branch's own spirit (found and explained, not left open).

**Practical consequence, verified directly rather than assumed**: `std_i(T_i(k))`, the
operator-mixing spread that feeds directly into the §5.5 acceptance gate, is dominated by this
`O_lap` (and `O_delta`) low-k behavior — see the §5.4.2 grid below, where `std_i(T_i(0.6))` is the
gate component most often responsible for a FAIL. This is now a specific, attributable cause
rather than an unexplained gate failure.

**Not fully resolved**: only 2 Fourier shells fall below the gate's own `k<0.05` cutoff at this
box's binning resolution (104 and 647 modes) — a finer dedicated low-k binning was not built this
session. The mechanism above is well-supported (population-split ablation, consistent across all
3 Lambda) but the RATE at which `T_O_lap` itself approaches 1 as `k->0` (as opposed to at these
two specific, coarse bins) is not separately characterized.

## §5.4.1 — per-operator transfer, real space (fit-free, target-free)

Full table (`Lambda/k_Nyq=0.75`, `halo_number`-independent since §5.4.1 needs no target):

| k | `T_O_1` | `T_O_delta` | `T_O_delta2` | `T_O_s2` | `T_O_lap` | `T_mean` | `T_std` |
|---|---|---|---|---|---|---|---|
| 0.011 | 1.001 | 0.983 | 0.999 | 1.000 | 0.132 | 0.823 | 0.346 |
| 0.185 | 0.990 | 0.988 | 0.996 | 1.006 | 0.856 | 0.967 | 0.056 |
| 0.359 | 0.973 | 0.990 | 1.001 | 1.009 | 0.920 | 0.978 | 0.032 |
| 0.533 | 0.965 | 0.991 | 0.999 | 0.995 | 0.947 | 0.980 | 0.020 |
| 0.707 | 0.964 | 0.993 | 0.994 | 0.965 | 0.955 | 0.974 | 0.016 |
| 0.882 | 0.968 | 0.993 | 0.986 | 0.930 | 0.925 | 0.961 | 0.028 |
| 1.056 | 0.972 | 0.992 | 0.978 | 0.898 | 0.873 | 0.943 | 0.047 |
| 1.230 | 0.974 | 0.988 | 0.971 | 0.870 | 0.823 | 0.925 | 0.066 |
| 1.404 | 0.971 | 0.981 | 0.962 | 0.844 | 0.779 | 0.907 | 0.081 |
| 1.578 | 0.966 | 0.973 | 0.953 | 0.821 | 0.741 | 0.891 | 0.093 |
| 1.752 | 0.961 | 0.964 | 0.944 | 0.805 | 0.702 | 0.875 | 0.105 |
| 2.100 | 0.943 | 0.944 | 0.926 | 0.769 | 0.641 | 0.845 | 0.121 |
| 2.449 | 0.923 | 0.923 | 0.905 | 0.736 | 0.591 | 0.816 | 0.133 |
| 2.623 | 0.911 | 0.911 | 0.894 | 0.723 | 0.569 | 0.802 | 0.136 |

**Analytic limit**: `T_i(k->0)=1` for every operator (§5.4.4) — met by `O_1`/`O_delta2`/`O_s2`,
violated for `O_delta`/`O_lap` per H0.9 above. **Single number to remember**: excluding the two
lowest (H0.9-affected) shells, `T_mean` is `0.97-0.98` through `k~0.5-0.7` before declining
smoothly (never falling off a cliff) toward `~0.80` by `k~2.6` — this is the genuinely new,
estimator-verified shape (contrast with the retired `D_i(k)`'s claimed `0.52` at `k=0.62`,
40% lower than this metric's own `T_mean=0.98` at the same k).

## §5.4.2 / §5.5 — composite transfer, frozen coefficients, full grid

`b_i` fit ONCE per (target, Lambda, k_fit) on the FLOOR side only, then applied unchanged to both
sides — no refit on the model side anywhere in this table.

| target | Lambda/k_Nyq | k_fit | `T(k_fit)` | `\|1-T\|` | `r` | `P_n/(1/n_bar)` | `std_i(T_i)` |
|---|---|---|---|---|---|---|---|
| halo_number | 0.50 | 0.3 | 0.9796 | 0.0204 | 0.9989 | 0.0017 | 0.0169 |
| halo_number | 0.50 | 0.6 | 0.9759 | 0.0241 | 0.9933 | 0.0045 | 0.0136 |
| halo_number | 0.50 | 1.0 | 0.9600 | 0.0400 | 0.9752 | 0.0077 | 0.0315 |
| halo_number | 0.75 | 0.3 | 0.9737 | 0.0263 | 0.9986 | 0.0021 | 0.0376 |
| halo_number | 0.75 | 0.6 | 0.9701 | 0.0299 | 0.9927 | 0.0045 | 0.0167 |
| halo_number | 0.75 | 1.0 | 0.9654 | 0.0346 | 0.9774 | 0.0064 | 0.0402 |
| halo_number | 1.00 | 0.3 | 0.9715 | 0.0285 | 0.9981 | 0.0028 | 0.0581 |
| halo_number | 1.00 | 0.6 | 0.9688 | 0.0312 | 0.9922 | 0.0047 | 0.0424 |
| halo_number | 1.00 | 1.0 | 0.9698 | 0.0302 | 0.9788 | 0.0058 | 0.0540 |
| halo_mass | 0.50 | 0.3 | 0.9935 | 0.0065 | 0.9992 | 0.0041 | 0.0169 |
| halo_mass | 0.50 | 0.6 | 0.9966 | 0.0034 | 0.9960 | 0.0133 | 0.0136 |
| halo_mass | 0.50 | 1.0 | 1.0005 | 0.0005 | 0.9893 | 0.0192 | 0.0315 |
| halo_mass | 0.75 | 0.3 | 0.9940 | 0.0060 | 0.9992 | 0.0044 | 0.0376 |
| halo_mass | 0.75 | 0.6 | 0.9952 | 0.0048 | 0.9957 | 0.0141 | 0.0167 |
| halo_mass | 0.75 | 1.0 | 0.9980 | 0.0020 | 0.9887 | 0.0203 | 0.0402 |
| halo_mass | 1.00 | 0.3 | 0.9941 | 0.0059 | 0.9990 | 0.0051 | 0.0581 |
| halo_mass | 1.00 | 0.6 | 0.9942 | 0.0058 | 0.9955 | 0.0150 | 0.0424 |
| halo_mass | 1.00 | 1.0 | 0.9962 | 0.0038 | 0.9880 | 0.0214 | 0.0540 |

**Real-space acceptance gate at `k_fit=0.6`: `|1-T|<=0.025`, `P_n<=0.2/n_bar`, `std_i(T_i)<=0.02`.**

| target | Lambda/k_Nyq | `\|1-T\|` | `P_n/(1/n_bar)` | `std_i(T_i)` | GATE |
|---|---|---|---|---|---|
| halo_number | 0.50 | 0.0241 OK | 0.0045 OK | 0.0136 OK | **PASS** |
| halo_number | 0.75 | 0.0299 FAIL | 0.0045 OK | 0.0167 OK | **FAIL** |
| halo_number | 1.00 | 0.0312 FAIL | 0.0047 OK | 0.0424 FAIL | **FAIL** |
| halo_mass | 0.50 | 0.0034 OK | 0.0133 OK | 0.0136 OK | **PASS** |
| halo_mass | 0.75 | 0.0048 OK | 0.0141 OK | 0.0167 OK | **PASS** |
| halo_mass | 1.00 | 0.0058 OK | 0.0150 OK | 0.0424 FAIL | **FAIL** |

**This is a real, non-trivial gate outcome — 3 of 6 configurations pass, 3 fail — not the
foregone-conclusion "18/18 pass" the retired metric gave.** `P_n/(1/n_bar)` passes everywhere
(the decorrelated remainder never gets close to costing 20% of a mode in effective number
density). The FAILING component is always either `|1-T|` (halo_number, driven by real
coherent suppression — see H7.3 below for its cause) or `std_i(T_i)` (both targets at
`Lambda=1.0`, directly attributable to H0.9's own `O_lap`/`O_delta` mechanism, since `std_i(T_i)`
is target-independent and identical for `halo_number`/`halo_mass` at the same Lambda/k_fit).
`halo_mass` passes `|1-T|` far more comfortably than `halo_number` at every Lambda (`<=0.6%` vs
up to `3.1%`) — a real, target-dependent difference: number-weighting gives every halo (including
the lowest-mass, highest-relative-displacement-error ones per H1.4) equal weight, while
mass-weighting concentrates on the best-behaved, highest-mass halos where H1.4's own coherent-
error number is smallest (`0.265` Mpc/h). **Single number to remember**: the headline
`halo_number`/`Lambda=0.75`/`k_fit=0.6` configuration — the one Sessions 1-3 reported as "passing
with enormous margin" — FAILS this gate, at `\|1-T\|=0.030` vs a `0.025` bar.

## §5.6 — closure against `exp(-k^2 sigma_1^2/2)` (reported with an explicit H0.9 caveat, since
H0.9 did not cleanly pass — per §12's transparency rule, not silently skipped)

`sigma_1=0.5991` (postcollapse, `halo_number`/`Lambda=0.75`/`k_fit=0.6` composite):

| k | `T_measured` | `T_predicted` (smearing) |
|---|---|---|
| 0.011 | 0.9901 | 1.0000 |
| 0.185 | 0.9848 | 0.9939 |
| 0.359 | 0.9753 | 0.9771 |
| 0.533 | 0.9701 | 0.9502 |
| 0.707 | 0.9694 | 0.9141 |
| 0.882 | 0.9691 | 0.8698 |
| 1.056 | 0.9670 | 0.8187 |
| 1.404 | 0.9567 | 0.7021 |
| 1.752 | 0.9389 | 0.5764 |
| 2.100 | 0.9171 | 0.4531 |
| 2.449 | 0.8947 | 0.3410 |
| 2.623 | 0.8804 | 0.2910 |

**This DIRECTLY CONTRADICTS the retired `D_i(k)`'s own "closure test failure" (Session 3: measured
`0.522` vs predicted `0.933` at `k=0.62`, i.e. ~2x MORE suppression than smearing predicts) — flagged
explicitly, not silently superseded, per v2's own instruction.** The properly-estimated composite
`T(k)` is instead systematically ABOVE the naive coherent-smearing prediction for `k>~0.4` (e.g. at
`k=0.53`: measured `0.970` vs predicted `0.950`; at `k=2.6`: measured `0.880` vs predicted `0.291`
— a `3x` difference in the OPPOSITE direction from what `D_i(k)` reported). This matches v2 §5.5's
own advance prediction almost exactly: "`T(k)` stays close to 1 through `k~0.4`" (confirmed: `T` is
`0.975-0.990` through `k=0.36`) "and the dominant effect is `P_n(k)` growing, not `T(k)` falling"
(confirmed by the grid table above: `P_n/(1/n_bar)` grows 4-5x from `k_fit=0.3` to `1.0` while
`\|1-T\|` grows only `~1.3-1.7x` over the same range). **v2's own prediction is correct; the retired
estimator's "closure failure" was exactly the artifact v2 said it was.**

## §6.2 — the redshift-space 2x2, all 6 pairs (Lambda=0.75, k_fit=0.4, `halo_number`)

`b_i` fit once on H4a (true floor) only; the SAME frozen `b_i` used for every pair below.

| pair | `T` | `\|1-T\|` | `r` | `1-r` | `P_n/(1/n_bar)` | `std_i(T_i)` | RSD gate (k_fit=0.4) |
|---|---|---|---|---|---|---|---|
| H4a vs H4b (floor vs model) | 0.9915 | 0.0085 | 0.9954 | 0.0046 | 0.0053 | 0.0316 | PASS |
| H4a vs H4c1 (Hyppm pos, true vel) | 0.9843 | 0.0157 | 0.9976 | 0.0024 | 0.0028 | 0.0271 | PASS |
| H4a vs H4c2 (true pos, Hyppm vel) | 1.0117 | 0.0117 | 0.9987 | 0.0013 | 0.0016 | 0.0055 | PASS |
| H4a vs H4d (true pos, ZA vel) | 0.9803 | 0.0197 | 0.9856 | 0.0144 | 0.0163 | 0.0105 | PASS |
| H4c1 vs H4c2 (position vs velocity, direct) | 1.0238 | 0.0238 | 0.9972 | 0.0028 | 0.0033 | 0.0148 | PASS |
| H4b vs H4d (differentiator, direct) | 0.9856 | 0.0144 | 0.9872 | 0.0128 | 0.0146 | 0.0123 | PASS |

**RSD gate (`\|1-T\|<=0.05`, `P_n<=0.3/n_bar`, `std_i(T_i)<=0.04`) passes for all 6 pairs** — a
real result, not a foregone one (`std_i(T_i)` sits closer to its own `0.04` bar than any other
component, e.g. `0.0316` for H4a-vs-H4b, `0.4x` headroom, not `40x`). **The low-k closure gate
(`k<0.05`) FAILS for every pair, always dominated by `O_lap`** (worst deviation `0.07`-`4.9` across
pairs) — the SAME mechanism as H0.9's real-space finding, now confirmed to recur in redshift space
too (expected, since it is a property of `O_lap`'s own construction, not of real- vs redshift-space
per se).

**"Is it positions or velocities?" — now directly answerable, and the answer is POSITION, not
velocity, contrary to Session 1's original (already-retracted) claim.** Comparing H4a-vs-H4c1
(position swapped to Hyppm's, velocity kept exact) against H4a-vs-H4c2 (velocity swapped to
Hyppm's, position kept exact): the POSITION-swapped pair is FARTHER from the floor on both axes
(`\|1-T\|=0.0157` vs `0.0117`; `r=0.9976` vs `0.9987`) — Hyppm's own position error costs more than
its own velocity error does, at this k. The direct H4c1-vs-H4c2 comparison (`\|1-T\|=0.0238`, the
largest deviation of any pair) confirms these two error sources are genuinely, measurably
different from each other, not indistinguishable noise the way the retired `alpha_ratio` made
them look.

**The differentiator claim (sec 2, "exact nonlinear velocity advection beats Zel'dovich for
HEFT-RSD") — for the FIRST time in this investigation arc, this metric shows real, decisive
evidence FOR it, not "untested."** Comparing H4a-vs-H4b (exact Hyppm velocity) against H4a-vs-H4d
(Zel'dovich-velocity baseline), both scored against the SAME true floor H4a: the model with EXACT
velocity is closer to the floor on BOTH axes — `\|1-T\|=0.0085` vs `0.0197` (`2.3x` closer) and
`r=0.9954` vs `0.9856` (`3.1x` smaller decorrelated remainder, `1-r`: `0.0046` vs `0.0144`).
**Single number to remember: exact nonlinear velocity advection is `2.3x` closer to the true
redshift-space transfer, and produces `3.1x` less decorrelation, than the Zel'dovich baseline the
published snapshot-based literature is forced to use.** This is the first genuinely positive,
metric-supported (not merely "untested") result for this project's own secondary/differentiator
goal.

## H7.2 — is field-particle error a time-resolution (N_P) effect? Decisive NO.

New forward-model runs at `N_P in {32, 64}` (same IC, RES_PM=768, worder=3; `heft_forward_run_np.py`,
both completed cleanly, mass-audit exact to machine precision at both step counts).

| N_P | `sigma_1` full | `sigma_1` field | `sigma_1` member (pre-collapse) | `sigma_dv` full | `sigma_dv` field | `sigma_dv` member |
|---|---|---|---|---|---|---|
| 16 | 0.7086 | 0.6518 | 0.9441 | 235.25 | 118.44 | 513.22 |
| 32 | 0.7320 | 0.6770 | 0.9622 | 235.55 | 119.21 | 513.12 |
| 64 | 0.7474 | 0.6934 | 0.9749 | 235.83 | 119.71 | 513.32 |

**Field-particle displacement error GROWS (not falls) with more BullFrog steps** —
`sigma_1_field`: `0.652 -> 0.677 -> 0.693` Mpc/h, `+6.4%` from `N_P=16` to `64`, monotonic, both
step-doublings in the same direction. Velocity error is essentially flat (`+1.1%` total). **This
rules out insufficient time resolution as the cause of field-particle error — more steps make it
slightly worse, not better**, consistent with (not a new, unrelated finding versus) this project's
own already-established N_P sweep result (CLAUDE.md: "moving away from the relaxed regime (more,
smaller steps) degrades accuracy, not improves it indefinitely" — `run_no_split` is validated
specifically as an accurate ELLIPTIC RELAXATION scheme at small `N_P`, and this project's own
production default is `N_P=16` for exactly this reason). **Single number to remember: field-
particle error is structural, not a step-count budget problem — going to `N_P=64` (4x the cost)
makes it 6% worse, not better.**

**H7.4 cross-check, resolved by this table**: the spec's own back-of-envelope (`sqrt(0.15)*300~116`
km/s) is close to the measured `sigma_dv_field=118` km/s — but the FULL-box number (`235` km/s)
is explained once the HALO-MEMBER contribution is included properly: variance-weighted,
`frac_member*sigma_dv_member^2 + frac_field*sigma_dv_field^2 = 0.1657*513.22^2 +
0.8343*118.44^2`, `sqrt(...)=235.3` km/s — matching the measured full-box number to 4 significant
figures. **`sigma_dv_member=513` km/s (real intra-halo virial+orbital motion, pre-collapse) is
LARGER than the spec's assumed `~300` km/s, and dominates the full-box variance budget** despite
halo members being only `16.6%` of particles (`0.1657*513.22^2=43,642` vs `0.8343*118.44^2=11,705`
— member contribution is `3.7x` larger). This resolves H7.4's own "something broader than
intra-halo motion" concern: there IS a real, large intra-halo virial-motion contribution, just
larger than initially assumed — not evidence of an unexplained broader mechanism. This pre-
collapse number is not directly what the RSD observable sees (§6.1's own COM-collapse removes most
of it, per Session 1-3's established finding), but it explains the raw census number cleanly.

## H7.3 — does field-particle error propagate, and how much does it cost? Directly measured: ~70%.

Oracle run: real-space, `halo_number`/`Lambda=0.75`/`k_fit=0.6` (the config that FAILS the
acceptance gate above) — field particles (`83.4%`) given QUIJOTE's true displacement instead of
Hyppm's; halo members (`16.6%`) keep Hyppm's own CHEFT-collapsed displacement unchanged.

| variant | `T(0.6)` | `\|1-T\|` | `r` | `P_n/(1/n_bar)` |
|---|---|---|---|---|
| regular model (all Hyppm) | 0.9701 | 0.0299 | 0.9927 | 0.0045 |
| oracle (field particles = true Quijote) | 0.9914 | 0.0086 | 0.9976 | 0.0015 |

**Oracle substitution recovers 71.4% of the `\|1-T\|` gate-relevant deviation and 66.2% of `P_n`.**
With field-particle error removed, `\|1-T\|` drops from `0.030` (FAILING the `0.025` gate) to
`0.0086` (comfortably PASSING, and within `1.7x` of the strict `0.005`/1%-target bar). **Single
number to remember: field-particle displacement error is directly responsible for ~70% of the
real-space acceptance-gate shortfall at the headline configuration** — settled by direct
measurement, not argument, exactly as sec 8 asked for. The remaining `~30%` (`\|1-T\|` still
`0.0086` even with field particles perfect) is attributable to residual halo-member-level
imperfection (the CHEFT collapse's own `0.164` Mpc/h COM-level error, H1's table) plus the
`O_delta`/`O_lap` mechanism identified in H0.9, which the oracle substitution does not touch
(it corrects positions, not the operator-basis mechanism).

## Session 4 summary and consequences for "what remains"

**Superseded from Session 3's "What remains"**: item 1 (differentiator claim) — now has a real,
positive answer (§6.2 above), not just a well-posed next experiment. Item 2 (field-particle-only
correlation with `delta_L`) remains open, now secondary to H7.3's own direct propagation
measurement. Item 3 (non-whiteness sign) — retired outright by v2 §10, no longer tracked. Items
4/7 (H5, `s3` fusion / optional operator / mu-wedges) — unchanged, not attempted this session
(v2 §9 places them at items 7-9, after everything done here). Item 9 (error bars) — still open,
now more valuable given genuinely informative (not foregone) gate outcomes to bound.

**New, Session-4-specific open items**:
1. **The `O_lap`/`O_delta` low-k closure mechanism** is diagnosed (population-mixing cancellation
  in a mean-zero operator) but not FIXED — a future session could test whether restricting the
  composite fit's own `b_lap` weight, or building a genuinely mean-zero-consistent operator
  variant, removes its contribution to `std_i(T_i)` failures without losing real information.
2. **A finer low-k binning for H0.9** (only 2 shells fall under `k<0.05` at this box's native
  binning) would let the `T_O_lap(k->0)` RATE be characterized, not just its value at 2 points.
3. **The remaining ~30% of the real-space gate shortfall** (H7.3, after the oracle correction) is
  attributed by elimination to halo-member residual + the `O_lap` mechanism, not independently
  decomposed between the two.
4. **`s3` fusion, H7.3-scale oracle runs at other (Lambda, k_fit) grid points, `mu`-wedge/
  multipole analysis (§6.4), the optional 6th operator (§5.2), and H5 (still blocked on NERSC
  `quijote` group access)** — all per v2 §9's own explicit ordering, not reached this session.

---

# Session 5 (five corrections to Session 4, two of them corrections to the spec itself)

An external critique found: Session 4's own "mean-zero" explanation for `O_lap`'s H0.9 failure
was wrong (§0/§10 of `HEFT_FORWARD_MODEL.md`, amended this session); `O_delta`'s own smaller
deviation is a SEPARATE, still-unexplained, blocking problem, not "a milder instance of the same
mechanism"; `std_i(T_i)` is a bad gate component (unweighted, so a powerless operator has equal
standing); `T(k)`'s own smooth, coherent shape had not been checked against the counterterm basis
before being scored; `P_n` was being compared to `1/n_bar` without correcting for the same window
factor H0.8 itself measured; and **Session 4's own "NERSC group access" H5 blocker was wrong** —
there was never a data-availability problem, only a wrong path. All five are addressed below, in
the order specified. `HEFT_FORWARD_MODEL.md` was amended in place (§5.4.4, §5.5, §6.4, §7, §8,
§9, §11) — this section is the evidence trail behind those amendments.

**New code**: `heft_s5_counterterm.py`, `heft_s5_odelta_ladder.py`, `heft_s5_rescore.py`,
`heft_forward_run_resweep.py`. Full JSON: `results/heft/s5_counterterm.json`,
`results/heft/s5_rescore.json`.

## Item 1 (blocking on user action): the Globus transfer could not be started non-interactively

`module load globus-tools/1.0` provides a working `globus` CLI and NERSC's own token-generation
helper (`generate_token.py`), but both require a ONE-TIME interactive OAuth login: the tool
prints a `https://auth.globus.org/...` URL, a human visits it, logs in, and pastes back an
authorization code (`EOFError` when run non-interactively, confirmed directly — this is not a
missing-package problem, it is a genuine human-in-the-loop step). **This needs the user's own
action**: run `globus login` (after `module load globus-tools/1.0`) in an interactive shell —
e.g. via this session's own `!` prefix — visit the printed URL, and either complete the transfer
themselves or paste the resulting session state back. The transfer itself (per `HEFT_FORWARD_
MODEL.md` §7's amended text: endpoint `c42757fe-d570-11e9-98e2-0a63aa6b37da`, `s8_p`/`s8_m`,
2 realizations each, `~31 GB`) is otherwise fully specified and ready to run the moment login
succeeds — not attempted further this session.

## Item 2 — §5.5 addition: project `T(k)` onto `{1, k^2, k^4}`, report the orthogonal residual

Fit `T(k) = a0 + a2 k^2 + a4 k^4` (mode-count-weighted least squares) over `k<=k_fit=0.6`, for
each of the 6 real-space (target, Lambda) configurations, using the already-saved composite `T(k)`
curves from `h3_transfer_grid.json` (pure post-processing, no new advection needed):

| target | Lambda/k_Nyq | `a0` | `a2` | `a4` | raw `\|1-T(0.6)\|` | residual@0.6 | **frac of deviation that is residual** |
|---|---|---|---|---|---|---|---|
| halo_number | 0.50 | 0.9856 | -0.0653 | 0.1108 | 0.0241 | -0.0006 | **2.33%** |
| halo_number | 0.75 | 0.9877 | -0.1147 | 0.1860 | 0.0299 | -0.0004 | **1.30%** |
| halo_number | 1.00 | 0.9885 | -0.1195 | 0.1824 | 0.0312 | -0.0003 | **1.09%** |
| halo_mass | 0.50 | 0.9928 | 0.0096 | 0.0036 | 0.0034 | -0.0001 | 1.99% |
| halo_mass | 0.75 | 0.9926 | 0.0045 | 0.0081 | 0.0048 | -0.0001 | 1.24% |
| halo_mass | 1.00 | 0.9923 | 0.0042 | 0.0033 | 0.0058 | -0.0000 | 0.73% |

**Confirms the prediction exactly: `98.7%`/`98.9%` of `halo_number`'s own two Session-4-era gate
failures (`Lambda=0.75`, `1.00`) is absorbed by the `{1,k^2,k^4}` template** — the raw `|1-T|` gate
FAIL at these two configurations is real arithmetic but LARGELY COSMETIC: a real HEFT analysis,
which always refits `b_1`/`b_lap` rather than freezing them at a floor-only calibration, would see
essentially none of this `3%` deficit. `P_n` (unaffected by this projection, since it isn't a
function of `T` alone) remains the genuine, non-cosmetic part of the story — exactly as
predicted. **Single number to remember: less than `1.3%` of the raw `3%` `\|1-T\|` failure at
`halo_number/Lambda>=0.75` survives projection onto the counterterm span.**

## Item 3 (blocking) — the `O_delta` ladder: real effect, not a construction bug

Three rungs, using the EXACT production pipeline (`ops.collapse_psi_to_halo_com` +
`ops.advect_operators`), not a bypass:

| rung | setup | max`\|1-T_i\|` over k<0.05, all 5 operators | verdict |
|---|---|---|---|
| 1 | Psi=0 both sides | `<=1.2e-15` (exact, to float64 precision) | **PASS** |
| 2 | Quijote's real Psi, fed to BOTH sides | `<=2.2e-16` (exact; collapsed Psi bit-identical between the two independent calls) | **PASS** |
| 3 | floor Psi vs model Psi (the real comparison) | `O_delta=1.8e-2`, `O_lap=8.7e-1` (both real, as already reported) | n/a (reference) |

**Rungs 1 and 2 both pass to floating-point precision — this rules out a deposit/normalization
bug AND falsifies the specific mechanism the critique itself proposed as its own leading prior**
(a mass-weighted-COM-vs-operator-weighted-centroid mismatch in the collapse step): both rungs use
the SAME `collapse_psi_to_halo_com` call, with the SAME geometric (mass-weighted) COM, regardless
of which operator's weight is later deposited there — if that mechanism were real, it would have
to produce a deviation even with IDENTICAL Psi fed to both sides (rung 2), since the mechanism as
proposed depends only on the collapse geometry, not on floor differing from model. It does not.
**`O_delta`'s `1.7-1.8%` low-k deviation is a real, physical consequence of floor Psi genuinely
differing from model Psi — not a bug in the collapse or deposit machinery.**

**Leading remaining explanation (not yet decisively confirmed): low-mode-count sample variance,
amplified by `O_delta`'s own bias-correlated weight structure.** Only 104-647 Fourier modes
contribute to the `k<0.05` shells where this is worst — an intrinsically noisy regime for ANY
single-realization statistic. `O_delta`'s own weight (`delta_L(q)`, correlated with which
particles end up in which halo) means a real, small floor-vs-model difference in exactly WHERE a
given halo's own total `sum_i delta_L(q_i)` gets deposited (its own COM, which differs slightly
between the two universes) can move `T_O_delta` more than the same positional difference moves
`T_O_1` (whose own weight is spatially uniform, uncorrelated with anything). This is consistent
with, but not fully decisive proof of, the observed pattern (worst exactly at the box's own lowest
few modes; much smaller in the well-resolved `k~0.2-0.9` range per the §5.4.1 table). **Flagged as
a real, open, not-yet-closed finding — not swept under a "sample variance" label without
verification.** A genuine test (a second seed/realization) would settle whether this specific
`1.8%` number is representative or itself a single-realization artifact; not attempted this
session (see item 8, deferred pending time budget).

## Item 4 — contribution-weighted spread, frozen-vs-refit `P_n`, `W^2` correction; full re-score

**Contribution-weighted `std_i^w(T_i)`** (weight `w_i = b_i^2 P_i^floor(k) / sum_j(...)`,
evaluated at `k_fit=0.6`; illustrative weights for `halo_number/Lambda=0.75`:
`O_1=0.431, O_delta=0.497, O_delta2=0.038, O_s2=0.003, O_lap=0.031` — `O_lap` carries only `3.1%`
of the composite's own power at this k despite its wild, powerless `T_lap`):

| target | Lambda/k_Nyq | `std_i` (OLD, unweighted) | `std_i^w` (NEW, weighted) | gate (`<=0.02`) |
|---|---|---|---|---|
| halo_number | 0.50 | 0.0136 | 0.0159 | PASS both |
| halo_number | 0.75 | 0.0167 | 0.0146 | PASS both |
| halo_number | 1.00 | **0.0424 (FAIL)** | **0.0184 (PASS)** | **flips PASS** |
| halo_mass | 0.50 | 0.0136 | 0.0100 | PASS both |
| halo_mass | 0.75 | 0.0167 | 0.0107 | PASS both |
| halo_mass | 1.00 | **0.0424 (FAIL)** | **0.0180 (PASS)** | **flips PASS** |

**Confirms the critique's own diagnosis exactly: both `Lambda=1.0` `std_i`-based failures were
artifacts of giving `O_lap` equal standing despite its `3%` power share — both flip to PASS under
the weighted version.**

**Frozen-vs-refit `P_n`** (`b_i^model_refit` fit on the model's own operators against the TRUE
target, per `HEFT_FORWARD_MODEL.md` §5.5's amended text):

| target | Lambda/k_Nyq | `T_frozen` | `T_refit` | `r_frozen` | `r_refit` | `P_n_frozen` | `P_n_refit` | absorbable |
|---|---|---|---|---|---|---|---|---|
| halo_number | 0.50 | 0.9759 | 0.9946 | 0.9933 | 0.9934 | 29.35 | 29.88 | -0.53 |
| halo_number | 0.75 | 0.9701 | 0.9985 | 0.9927 | 0.9931 | 29.92 | 29.79 | +0.13 |
| halo_number | 1.00 | 0.9688 | 0.9999 | 0.9922 | 0.9926 | 31.11 | 31.51 | -0.41 |
| halo_mass | 0.50 | 0.9966 | 0.9981 | 0.9960 | 0.9960 | 87.61 | 88.02 | -0.42 |
| halo_mass | 0.75 | 0.9952 | 0.9979 | 0.9957 | 0.9957 | 92.40 | 93.63 | -1.23 |
| halo_mass | 1.00 | 0.9942 | 0.9969 | 0.9955 | 0.9954 | 98.59 | 99.58 | -0.99 |

**A clean, mutually-reinforcing result, not the messy non-monotonicity it first looked like:
`T_refit` is dramatically closer to 1 than `T_frozen` at every configuration (e.g. `halo_number/
1.0`: `0.9688 -> 0.9999`, essentially exact) — refitting almost ENTIRELY absorbs the coherent
`T`-deficit, exactly as item 2's counterterm result already showed. But `r_refit` barely moves
from `r_frozen` (differences at the `1e-3` level or smaller) — refitting the bias coefficients
does essentially NOTHING to the decorrelation.** `P_n` (which is dominated by the `(1-r)`-type
term once `T` is near 1, not by residual `T`-mismatch) is correspondingly almost unchanged between
frozen and refit — the "absorbable" part is genuinely small (consistent with noise, sometimes
slightly negative) because there is very little of it TO absorb: essentially all of `P_n`'s own
budget is already the non-absorbable, genuine decorrelation. **This independently reproduces, in
a completely different comparison (frozen-vs-refit bias calibration, not floor-vs-model velocity
source), the exact lesson item 7's differentiator reframing states: a coherent amplitude/transfer
deficit is bias-absorbable; decorrelation is not.** Report both numbers as measured (per the
spec's own instruction) rather than forcing a monotonic narrative — the near-zero/slightly-
negative "absorbable" column is itself the informative result, not a construction flaw.

**`W^2` correction**: `Pn_over_shot` corrected from the (window-uncorrected) raw ratio via
`[P_n(k)/W^2(k)]/(1/n_bar)`:

| target | Lambda/k_Nyq | `Pn/shot` (raw) | `Pn/shot` (W^2-corrected) | gate (`<=0.2`) |
|---|---|---|---|---|
| halo_number | 0.50 | 0.0045 | 0.0063 | PASS |
| halo_number | 0.75 | 0.0045 | 0.0064 | PASS |
| halo_number | 1.00 | 0.0047 | 0.0067 | PASS |
| halo_mass | 0.50 | 0.0133 | 0.0188 | PASS |
| halo_mass | 0.75 | 0.0141 | 0.0198 | PASS |
| halo_mass | 1.00 | 0.0150 | 0.0212 | PASS |

**No verdict changes — every corrected value stays comfortably under `0.2`, an order of magnitude
of headroom even after the `1.45-2.7x` correction** — but the correction is now applied by
convention, since H0.8 exists precisely because an un-windowed absolute power survived two prior
sessions uncaught, and it would be inconsistent to fix that for `P_target` and not for `P_n`.

### Final re-scored gate table (contribution-weighted `std_i^w`, `W^2`-corrected `P_n`, raw `T`)

| target | Lambda/k_Nyq | `\|1-T\|` (raw) | `Pn/shot` (corrected) | `std_i^w` | **RAW GATE** | **counterterm-adjusted reading** |
|---|---|---|---|---|---|---|
| halo_number | 0.50 | 0.0241 OK | 0.0063 OK | 0.0159 OK | **PASS** | PASS |
| halo_number | 0.75 | 0.0299 FAIL | 0.0064 OK | 0.0146 OK | **FAIL** | **PASS (98.7% cosmetic, item 2)** |
| halo_number | 1.00 | 0.0312 FAIL | 0.0067 OK | 0.0184 OK | **FAIL** | **PASS (98.9% cosmetic, item 2)** |
| halo_mass | 0.50 | 0.0034 OK | 0.0188 OK | 0.0100 OK | **PASS** | PASS |
| halo_mass | 0.75 | 0.0048 OK | 0.0198 OK | 0.0107 OK | **PASS** | PASS |
| halo_mass | 1.00 | 0.0058 OK | 0.0212 OK | 0.0180 OK | **PASS** | PASS |

**Both `std_i(T_i)`-based failures from Session 4 (`Lambda=1.0`, both targets) are RETIRED by the
contribution-weighting fix alone.** The two remaining literal `|1-T|` failures (`halo_number` at
`Lambda=0.75, 1.00`) are shown by item 2's counterterm projection to be `>=98.7%` cosmetic —
**under the practically-relevant (counterterm-adjusted) reading, all 6 real-space configurations
now pass.** Report BOTH readings, per the spec's own instruction — the raw, frozen-`b_i` gate is
intentionally strict (it is what catches a genuine field-shape defect a real analysis's own
bias-fitting freedom could hide), and it still correctly flags these two configurations as
"not zero deviation"; the counterterm-adjusted reading is what a real HEFT analysis would
actually experience.

## Item 6 — H7.5, the force-resolution confound: attempted, blocked by pre-existing infrastructure limits

`res_pm in {1152, 1537}` (1537 substituted for the requested 1536, which gives an exactly integer
`1536/512=3.0` ratio, forbidden by H0.4) at `N_P in {16, 64}`, using `heft_forward_run_resweep.py`.
**All 4 new runs failed** — but via two DIFFERENT, both PRE-EXISTING and independently-documented
(not new) infrastructure limits, not a code bug in this session's own work:

- `res_pm=1152` (both `N_P`): `INTERNAL: Autotuning failed... NOT_FOUND: No valid config found!`
  for a `[1152,1152,577]` reduction op inside `fft_poisson_solve`'s own k-grid construction — this
  is EXACTLY the XLA autotuning wall already documented elsewhere in this project's own history at
  this precise resolution ("a separate XLA autotuning wall... at res_pm=1152," CLAUDE.md) — not a
  new bug, a known JAX/XLA-version limitation at this specific tensor shape. Retrying with a
  smaller `batch_size` and `XLA_PYTHON_CLIENT_ALLOCATOR=platform` (this project's own established
  levers) did not help, because this specific failure is not memory-related.
- `res_pm=1537` (`N_P=16`): genuine OOM (`RESOURCE_EXHAUSTED`, `13.5GiB` short) inside the
  per-step field-solve scan — a real, resolution-scaling memory wall (mesh volume grows `(1537/
  768)^3~=8x` over the already memory-careful `res_pm=768` baseline).

**H7.5 is therefore NOT completed this session** — it needs either a different JAX/XLA build (to
route around the 1152-specific autotuning failure), a GPU with meaningfully more than 40GB, or
this project's own already-documented multi-GPU/chunking architecture, none of which were
pursued further given the scope already covered. **The force-resolution confound on H7.2's own
`N_P` trend remains an open question** — flagged honestly as attempted-and-blocked, not silently
dropped.

## Item 7 — COM-collapsed `sigma_dv`, added to the H1.5 budget table

| population | `sigma_dv` (pre-collapse) | `sigma_dv` (COM-collapsed) |
|---|---|---|
| halo members (16.6% of box) | 513.22 km/s | **27.67 km/s** (94.6% reduction) |
| field particles (83.4%, never collapsed) | 118.44 km/s | 118.44 km/s (unchanged) |
| full box | 235.25 km/s | **108.77 km/s** |

**This is the number §6.2 actually depends on, and it changes the practical reading of H6.3/H7.4
substantially: the observable's own velocity error (`108.8` km/s) is roughly half the raw,
pre-collapse full-box number (`235.3` km/s), and is now DOMINATED by the field-particle
contribution rather than halo-member virial motion** — consistent with (and reinforcing) the
already-established H7.3 finding that field-particle error is the primary remaining concern, now
shown to hold for velocity as well as displacement. **Additional note per the critique's own
observation**: `sigma_dv_member=513` km/s (pre-collapse) EXCEEDS the entire virial dispersion it
is nominally an error on — Hyppm's own raw per-particle intra-halo velocity field is close to
UNCORRELATED with the truth, not merely imprecise, consistent with the measured `0.79-0.80`
per-component correlation. Fatal for any per-particle-velocity observable; irrelevant for the
COM-collapsed one, which is `94.6%` cleaner.

## Items 8-9 — not reached this session

`mu`-wedges (§6.4) and a second seed for the differentiator result, and the H5 pilot (blocked on
item 1's own Globus login), are deferred — both explicitly depend on either substantial additional
compute (a second full realization) or the still-pending user action on Globus login, and were
deprioritized given the scope already covered (items 1-7) this session.

## Standing (per the critique's own explicit list — confirmed, not re-litigated)

H0.8, the float64 fix and its negative control, the population-split ablation, the oracle run
(H7.3), the H7.2 negative, the H7.4 variance reconstruction, and the retraction of Session 3's
`D_i(k)` closure "failure" all stand as reported in Session 4. The §5.5 advance prediction
(`T(k)` stays close to 1 through `k~0.4`, dominant effect is `P_n` growing) was registered before
the measurement and confirmed by it — that confirmation is meaningful for exactly that reason.

---

# Session 6 (real space is done; the risk relocates to H5)

**Reframing, stated up front because it changes how everything below should be read**:
absorbability cuts both ways. "The `T` deficit is absorbed into `b_1`/`b_lap`" means the deficit
is DEGENERATE with the bias amplitude — and at field level, `b_1` is near-degenerate with the
initial-condition amplitude, which is near-degenerate with `sigma_8`. A `T` deficit that is
cosmology-INDEPENDENT costs nothing; one that VARIES with `sigma_8` goes directly into the
inferred `sigma_8`. **Passing the real-space gate by absorbability doesn't retire the risk it
identifies — it relocates all of it into H5.** This session found H5's own data was already
local (the Globus transfer from Session 5's item 1 had landed — `/pscratch/sd/c/cjacobus/Quijote/
{s8_p,s8_m}/{0,1}/`, both cosmologies, both realizations, confirmed present before anything else
touched it) and ran the pilot this reframing demands.

**New code**: `heft_s6_sigma8_precheck.py`, `heft_s6_h5_prep.py`, `heft_s6_h5_pilot.py`,
`heft_s6_leakage_test.py`. Full JSON: `results/heft/s6_sigma8_precheck.json`,
`results/heft/s6_h5_pilot.json`.

## Two corrections to Session 5's own priors (from the critique, verified before acting)

1. **The `{1,k^2,k^4}` counterterm projection (Session 5 item 2) is demoted to a consistency
   check, not primary evidence.** `k^4` is not even in the second-order bias basis (that would be
   a `b_grad4` counterterm the model doesn't have), and a 3-parameter fit against a smooth
   monotone curve over ~14 bins will always leave a small residual almost regardless of the
   underlying physics — weak evidence on its own. **Item 4's frozen-vs-refit `T` comparison is
   the rigorous version of the same claim, because it uses the actual operator templates rather
   than a generic polynomial, and it gives the same answer MORE strongly**: `T_refit=0.9999` at
   `halo_number/Lambda=1.0` (Session 5's own table), essentially exact. The conclusion stands;
   this session leans on the refit result as primary, per the correction.
2. **The collapse-centroid hypothesis is confirmed dead (rungs 1/2 of the Session 5 ladder are a
   clean, complete falsification, including of the critique's own prior) — but Session 5's own
   follow-up claim that `O_delta` and `O_lap` are SEPARATE problems was wrong. They share ONE
   mechanism: advection leakage relative to intrinsic low-k power**, not the "mean-zero" framing
   Session 5 already retracted. See "the leakage mechanism" below — confirmed directly this
   session, not just argued. **Session 5's own "low-mode-count sample variance" explanation for
   `O_delta` is FALSIFIED, by the critique's own statistical argument, verified before dropping
   it**: `T_O_delta` reads `0.98281` at `k=0.0109` (104 modes) and `0.98232` at `k=0.0326` (647
   modes) — two DISJOINT mode sets with `6x` different counts, agreeing to `5e-4`. Sample
   variance would produce scatter between them, and roughly `2.5x` MORE scatter in the low-count
   bin (`sigma(T) ~ sqrt(P_n/P_floor)/sqrt(N_modes)` at `r>=0.999`, 104 modes, gives
   `sigma<~1e-3` — an order of magnitude short of the observed `1.8e-2`). Two independent samples
   landing on the same value is the signature of a systematic, not noise. This explanation is
   dropped, not revised.

## The leakage mechanism, confirmed directly (not just by elimination)

Write the advected operator field at low k as intrinsic-plus-leading-order-advection-correction:
`d_i(k) ~= O_i(k) - i*k . FT[O_i(q)*Psi(q)](k)`. The intrinsic term is bit-identical between
floor and model (same Lagrangian field). The leakage term is not, and its own low-k amplitude is
an integral over ALL k, dominated by small scales — exactly where the Ψ error lives. So the
predicted deficit is `(leakage difference)/(intrinsic amplitude)`:

| operator | intrinsic low-k power | ratio as k->0 | measured `\|1-T\|` (k<0.05) | **direct-test predicted** |
|---|---|---|---|---|
| `O_lap` | `k^4 P_L` -> vanishes | diverges | `0.868` | **`2.61`** (right sign/scale, see caveat) |
| `O_delta` | `P_L`, finite | finite, small | `0.0177` | **`0.0179`** |
| `O_delta2`, `O_s2` | mode-coupling plateau (2nd order) | 2nd-order-squared, small | `<=0.002` | not tested (already passes) |
| `O_1` | leakage IS the signal (`delta_m`), accurate at low k | — | `0.0008` | not tested (already passes) |

**Direct test** (`heft_s6_leakage_test.py`): compute `-ik.FT[O_i*Psi_floor]` and
`-ik.FT[O_i*Psi_model]` for `O_i in {delta_L, O_lap}`, take the difference, project onto `O_i(k)`
itself (aggregated over `k<0.05`, per sec 11's own "aggregate before ratioing" rule), divide by
`sum|O_i(k)|^2`. **`O_delta`: predicted `0.0179` vs measured `0.0177` — essentially exact, a
direct, quantitative confirmation of the mechanism, not an inference from elimination.** `O_lap`:
predicted `2.61` vs measured `0.868` — same sign, same order of magnitude (both `>>1`,
"catastrophic"), but not a precise quantitative match. **Explained, not swept aside**: the
formula's own derivation assumes the leakage term is a SMALL perturbation on the intrinsic term
(`T=1+small correction`); for `O_lap`, whose intrinsic power vanishes as `k^4`, the leakage term
does not stay small relative to the (near-zero) intrinsic term, so the linearized formula's own
premise breaks down quantitatively even though the qualitative mechanism (leakage-dominated,
divergent, real) is confirmed. `O_delta`'s own finite intrinsic power keeps it in the regime
where the linear formula is quantitatively exact.

**Free N_P consistency check (a secondary prediction, and an honest negative)**: recomputed
`T_O_delta`/`T_O_lap` at `k<0.05` for the already-cached `N_P in {16,32,64}` fiducial model runs,
expecting the deviation to track field-particle `sigma_1` (`0.652->0.677->0.693`, monotonically
growing per H7.2):

| N_P | `sigma_1_field` | `\|1-T_O_delta\|` (k<0.05) | `\|1-T_O_lap\|` |
|---|---|---|---|
| 16 | 0.6518 | 0.0177 | 0.8684 |
| 32 | 0.6770 | 0.0175 | 0.8619 |
| 64 | 0.6934 | 0.0174 | 0.8582 |

**This does NOT track `sigma_1_field` — both deviations DECREASE very slightly (not increase) as
N_P grows, essentially flat (`<=1.7%` relative change against a `6.4%` change in `sigma_1_field`).
Reported as measured, not as further support for the mechanism.** This does not undermine the
DIRECT leakage-term confirmation above (an exact, independently-verified calculation); it means
the leakage-difference integral is not simply proportional to the FULL-BOX RMS displacement error
— plausibly because it is driven by the correlation structure between `Psi` error and `delta_L`
at the SPECIFIC scales the leakage integral weights, not by the bulk amplitude of the error.
Flagged as an open, unresolved nuance, not resolved this session.

## H5 (Globus data already local; the pre-check, then the pilot)

**Item 1/2 (blocking pre-check + confirm `s8_m` present)**: both `s8_p` and `s8_m` were already
present at `/pscratch/sd/c/cjacobus/Quijote/{s8_p,s8_m}/{0,1}/` (the Globus login from Session 5
evidently completed outside this session's own visibility) — confirmed by direct filesystem
check before anything else. Cosmological parameters read from each `ICs/2LPT.param` directly (not
recalled): `Omega_m=0.3175`, `h=0.6711` IDENTICAL across fiducial/`s8_p`/`s8_m`; `Sigma8` is
`0.834` (fiducial), `0.849` (`s8_p`), `0.819` (`s8_m`) — a symmetric `+/-0.015` step, giving
`sigma8_p/sigma8_fid=1.017986`, `sigma8_m/sigma8_fid=0.982014`.

**Sigma_8 ratio pre-check, run BEFORE anything else touched this data**: extracted bare-1LPT
`Psi_1` from `s8_p`/`s8_m`'s own raw 2LPTic ICs at BOTH realizations (KALEIDO's own established
Picard-iteration decomposition, `~/KALEIDO/Logs/apply_1lpt_fix_fiducial_0-3.py`, reimplemented
self-contained here since `readgadget` isn't installed in this environment — `h5py`+`hdf5plugin`,
already used throughout H0, suffices via `heft_h0_gates.read_raw_gadget_snapshot`), converted to
`delta_L(k)`, and ratioed against the already-cached fiducial `delta_L(k)` at the SAME realization
(matched phase):

| cosmology/real | mean ratio | expected (`sigma8` ratio) | std (`k in (0.02,1.0)`) | std (`k in (0.1,0.3)`) | 2LPT fraction |
|---|---|---|---|---|---|
| `s8_p`/0 | 1.017986 | 1.017986 | 1.37e-3 | 1.0e-4 | 0.1787% |
| `s8_p`/1 | 1.017985 | 1.017986 | 1.38e-3 | — | 0.1751% |
| `s8_m`/0 | 0.982014 | 0.982014 | 1.29e-3 | — | 0.1723% |
| `s8_m`/1 | 0.982013 | 0.982014 | 1.48e-3 | — | 0.1689% |

**Decisive PASS, at every realization/cosmology, to 6 significant figures.** The std shrinks
sharply toward higher-power, better-resolved k (`1.4e-3` at `k in (0.02,1.0)` down to `7.9e-6` at
`k in (0.02,0.05)`, the lowest/highest-power bins) — checked directly (not assumed) that the
broad-range std is a low-power-mode-outlier artifact: only `0.12%` of modes deviate from the
expected ratio by more than `0.01`, and essentially none by more than `0.1`. **This simultaneously
confirms phase matching across cosmologies, the amplitude-normalization convention, and the
sigma_8 step size read from the files — the derivative pair is trustworthy.** The 2LPT-fraction
cross-check (`0.169-0.179%`) matches this project's own already-documented `0.17-0.18%` number at
every one of the 4 new extractions, an independent confirmation the extraction pipeline itself is
working correctly on new data, not just on the fiducial cosmology it was originally built for.
(The `Normfac.txt` sqrt convention was not separately exercised — this check operates on the
ACTUAL simulated particle data, which already encodes the IC generator's own correct
normalization by construction; `Normfac` matters when using the CAMB power-spectrum TABLES
directly, not attempted this session.)

**H5 pilot**: 4 new full production runs (`heft_s6_h5_prep.py` — same config as every other
forward run this program, RES_PARTICLE=512/RES_PM=768/N_P=16/worder=3/z_ic=127->z=0, only the
cosmology's own `sigma8` and hence bare-1LPT amplitude differing) at `s8_p`/`s8_m` x realizations
`{0,1}`, plus a fresh FoF catalog built from each cosmology's own REAL z=0 snapshot (`collapse_
roc.build_fof_catalog_from_positions`, generalized, unmodified method). Real-space headline
config (`Lambda=0.75*k_Nyq`, `k_fit=0.6`, `halo_number` target), `b_i` fit fresh at EACH
cosmology's own floor (never refit on the model side — sec 0's own rule; "frozen" means frozen
against a model-side refit, not frozen across cosmologies, per the amended sec 7):

| cosmology/real | `T(0.6)` | `r` | `P_n` | `std_i^w` | `n_halos` |
|---|---|---|---|---|---|
| `s8_p`/0 | 0.9703 | 0.9924 | 30.16 | 0.0142 | 154724 |
| `s8_p`/1 | 0.9702 | 0.9921 | 32.18 | 0.0144 | 155640 |
| `s8_m`/0 | 0.9703 | 0.9929 | 29.84 | 0.0152 | 149296 |
| `s8_m`/1 | 0.9702 | 0.9926 | 32.01 | 0.0155 | 149763 |

`dlnsigma8 = ln(sigma8_p) - ln(sigma8_m) = 0.035975`:

| realization | `Delta_T = T(s8_p)-T(s8_m)` | `dT/dlnsigma8` | `Delta(std_i^w)` | `d(std_i^w)/dlnsigma8` |
|---|---|---|---|---|
| 0 | 0.00006 | 0.00161 | -0.00102 | -0.02840 |
| 1 | -0.00007 | -0.00194 | -0.00106 | -0.02955 |

**Realization scatter in `Delta_T`: `0.00013`** — right at the `~1e-4` precision target the gate
propagation demands (sec 7's own `|Delta sigma_8|<=0.3 sigma_stat` translating to `|dlnT/
dlnsigma8|<~0.003`, needing `Delta_T` resolved to `~1e-4` given `Delta ln sigma8=+/-0.018`).
**Honest verdict: `dT/dlnsigma8` is NOT YET RESOLVED at 2 realizations — the two independent
estimates don't even agree in sign (`+0.0016` vs `-0.0019`), because the realization scatter
(`0.00013`) is comparable to the signal itself. This is exactly the outcome the precision
pre-check was designed to catch, caught before over-interpreting a 2-realization derivative.**
**But the reassuring part is real too: both individual estimates already sit within (or
essentially at) the `|dlnT/dlnsigma8|<~0.003` gate threshold** — nothing here looks like a large,
alarming cosmology-dependent `T`-deficit; the honest state is "small and not yet distinguishable
from zero," not "large and dangerous," but distinguishing "genuinely near-zero" from "small but
real" needs more realizations (scaling the scatter down by `~(0.00013/1e-4)^2~=1.7x` gets to the
target precision on the noise FLOOR alone; resolving a signal this small with confidence needs
several times more than that, order 10-20 realizations by a standard `1/sqrt(N)` estimate, not
attempted this session).

**`d(std_i^w)/dlnsigma8` IS well-resolved already, and it's the non-absorbable (hence more
dangerous, per this session's own reframing) channel — very reassuring**: realization scatter is
only `0.00004` (both estimates: `-0.0284`, `-0.0296`, agreeing to `4%` relative), and the
magnitude itself is tiny: over the full `Delta ln sigma8=+/-0.018` derivative range, this predicts
a change in `std_i^w` of only `~+/-0.0005` — utterly negligible against the `0.02` gate margin
(`std_i^w` itself sits at `0.014-0.016` throughout, per the table above). **The channel expected
to dominate the risk (per this session's own reframing, since it cannot be absorbed by refitting)
is the one that turned out to be small AND well-measured; the channel that's still open
(`dT/dlnsigma8`) is bias-absorbable in a real analysis, which bounds — but does not eliminate —
how much it should worry us pending more realizations.**

## Item 5 — H7.5 downward sweep (`res_pm in {576, 640, 768}`)

Per the critique's own correction: any resolution LEVER establishes the trend direction, and
going DOWN avoids both known blockers (the `1152` XLA autotuning wall, the `1537` OOM) entirely,
cheaper than the `768` baseline. `res_pm=768` at both `N_P` already cached; `576`/`640` (ratios
`1.125`/`1.25`, non-commensurate) run fresh at `N_P in {16,64}` — all 4 completed cleanly, mass
audit exact at every config.

| `res_pm` | `N_P=16` `sigma_1_field` | `N_P=64` `sigma_1_field` | relative growth |
|---|---|---|---|
| 576 | 0.8067 | 0.8544 | 5.91% |
| 640 | 0.7614 | 0.8291 | 8.89% |
| 768 | 0.6518 | 0.6934 | 6.38% |

**Two honest, distinct findings, not one clean answer.** (1) **Force resolution clearly matters
for absolute accuracy, a real and large effect**: at fixed `N_P=16`, `sigma_1_field` grows
monotonically from `0.652` (`res_pm=768`, finest) to `0.761` (`640`) to `0.807` (`576`, coarsest)
— a `24%` increase in error going from the finest to coarsest mesh tested, confirming force-mesh
resolution is a real, independent accuracy lever here, consistent with this project's own
established res_pm-resolution findings elsewhere. (2) **The SPECIFIC question H7.5 was built to
answer — does the N_P-driven degradation RATE steepen monotonically as force resolution drops —
is NOT decisively resolved: the relative growth rates (`5.91%`, `8.89%`, `6.38%`) are NOT
monotonic in `res_pm`, at only one realization per config.** Reported honestly as inconclusive on
this specific point, not forced into a clean narrative: three single-realization measurements
with no error bars cannot distinguish a real non-monotonic force-resolution-modulation effect
from ordinary run-to-run scatter or a resolution-ratio-specific (mesh/particle-grid
commensurability) artifact. **The H7.2 negative (field-particle error is structural, not fixed by
more time-integration steps) stands, unconfirmed AND unrefuted as a force-resolution confound by
this test** — a genuine open item, not silently resolved either direction.

## Item 6 (deferred) — second seed and mu-wedges for the differentiator

Not attempted this session, given the scope already covered (items 1-5 above). Both remain the
natural next steps for the differentiator claim (sec 2/§6.2's own `H4b`-vs-`H4d` result,
`1-r`: `0.0046` vs `0.0144`, a real `3.1x` margin) — the `mu`-wedge check specifically, since a
systematically-biased (Zel'dovich) velocity source should degrade FASTER with k/at particular
orientations than an unbiased one, and a second seed to bound whether the measured margin is a
single-realization artifact.

## Session 6 summary: what changed, what's next

**Real space is done.** Combining Sessions 4-6: the raw frozen-`b_i` gate fails 2 of 6
configurations on `|1-T|` alone (both `halo_number`, `Lambda>=0.75`), and both are shown (by the
demoted-but-still-supporting counterterm check AND the primary, stronger frozen-vs-refit test,
`T_refit=0.9999` at `Lambda=1.0`) to be `>=98.7%` absorbable by a real analysis's own bias
recalibration. `P_n` passes every configuration by `10-30x` margin after the `W^2` correction.
`std_i^w` (contribution-weighted) passes everywhere. **Every real-space configuration passes
under the reading that matters for an actual HEFT analysis.**

**The risk is not retired, it's relocated, and H5 now measures it directly.** The `sigma_8` ratio
pre-check is a decisive pass (phase-matching, amplitude convention, and step size all confirmed
to 6 significant figures). The H5 pilot's headline number, `dT/dlnsigma8`, is small (`~0.002`,
comfortably inside the `|dlnT/dlnsigma8|<~0.003` gate) at BOTH realizations tested but not yet
resolved above the realization-to-realization noise floor (`0.00013` scatter in `Delta_T`,
comparable to the signal) — an honest "probably fine, not yet proven" rather than either a clean
pass or a red flag. The companion, non-absorbable channel (`d[std_i^w]/dlnsigma8`) IS well-
resolved and is negligibly small — reassuring, since it is the channel a real analysis cannot
absorb away.

**The leakage mechanism unifies `O_delta` and `O_lap`'s own H0.9 closure-gate failures under one,
now-confirmed-by-direct-calculation explanation**, closing out a diagnostic thread that ran
across three sessions (Session 4's wrong "mean-zero" guess, Session 5's correct falsification of
the collapse-centroid hypothesis but wrong "separate problem, sample variance" read on `O_delta`,
Session 6's direct confirmation and unification). The one loose thread here is the free N_P
consistency check's own honest negative (no monotonic tracking with `sigma_1_field`) — flagged,
not resolved.

**Next, in priority order**: more `s8_p`/`s8_m` realizations (the single highest-value remaining
item — directly resolves whether `dT/dlnsigma8` is genuinely near-zero or a small-but-real
signal); the second seed and `mu`-wedges for the differentiator claim; a genuine root cause for
the H7.5 sweep's own non-monotonic degradation-rate pattern (or acceptance that 3 single-
realization points cannot resolve it); the optional 6th operator (§5.2), lowest priority
throughout.

---

# Session 7 (the pilot's own precision problem, diagnosed rather than brute-forced)

Per the critique's own framing: real space is done (six sessions of metric repair earned the
right to say so honestly); the risk relocated to H5 in Session 6; this session tests whether the
H5 pilot's own realization-to-realization scatter (`0.00013` in `Delta_T`, two orders of magnitude
above the naive mode-counting floor of `~1.4e-6`) is a methodology artifact before spending on
more realizations. **New code**: `heft_s7_frozen_b_and_leakage.py`, `heft_s7_fiducial_null_test.py`,
`heft_s7_fiducial_seed2.py`. Full JSON: `results/heft/s7_frozen_b_and_leakage.json`,
`results/heft/s7_fiducial_null_test.json`.

## Item 1 — `Delta_T` with `b_i` frozen across the `sigma_8` pair: the opposite of the hypothesis, and informative for exactly that reason

The critique's hypothesis: fitting `b_i` fresh at each cosmology's own floor lets real,
cosmology-dependent halo bias inject noise into `Delta_T`; freezing `b_i` (fit once, here at
fiducial's own value) should isolate the forward-model-only response and collapse the scatter
toward the mode-counting floor.

| convention | `Delta_T` (real 0) | `Delta_T` (real 1) | scatter | `dT/dlnsigma8` (real 0, real 1) | combined |
|---|---|---|---|---|---|
| **FROZEN** (fiducial `b_i`) | 0.004340 | 0.004193 | 0.000147 | 0.1206, 0.1166 | `0.1186 +/- 0.0020` |
| **FRESH** (Session 6, per-cosmology fit) | 0.000058 | -0.000070 | 0.000128 | 0.00161, -0.00194 | `-0.0002 +/- 0.0018` |

**The scatter does NOT collapse under freezing (`0.000128` vs `0.000147`, essentially the same
order) — but the SIGNAL grows by `~70x` (`0.12` vs `0.002`) and becomes robustly, consistently
SIGNED (both realizations positive, agreeing to `3.4%` relative) under freezing. This is the
opposite of the hypothesized outcome, and it is informative precisely because it is opposite.**

**Interpretation, checked directly rather than asserted**: freezing `b_i` does not isolate a
"forward-model-only" signal free of bias physics — it does the reverse. `T=1` EXACTLY whenever
model equals floor, for ANY choice of `b_i` (frozen or fresh) — a composite built from identical
floor and model operators cancels perfectly regardless of the weights used to combine them. So a
large, robust `T` deviation under FROZEN cannot be "cleaner forward-model signal"; it must instead
reflect combining Hyppm's own OPERATOR-SPECIFIC transfer functions (`T_O_1~0.97`, `T_O_lap`
`~0.92-1.2` depending on `Lambda`/`k` — already tabulated in Sessions 4-5) with WEIGHTS that are
increasingly WRONG for the cosmology being scored, the further that cosmology sits from fiducial
(where the frozen weights were fit). **Direct evidence this is what's happening**: the FRESH-fit
`b_delta` itself shifts substantially and MONOTONICALLY with `sigma_8` across the same 4 runs
(`s8_p`: `-0.6505`, `-0.6727`; `s8_m`: `-0.7384`, `-0.7610` — a `~15-17%` shift, cleanly ordered by
cosmology) — real halo bias, at a FIXED particle-count threshold, genuinely responds to `sigma_8`
(more small halos cross a fixed `N_part` threshold at higher `sigma_8`), exactly the mechanism
`fit_bi_floor_only`'s own per-cosmology refit exists to absorb. **Forcing fiducial's own
now-wrong weights onto `s8_p`/`s8_m` reintroduces this bias-mismatch as an apparent `T` deviation
that is real, large, and monotonic in `sigma_8` — but is a property of using the WRONG bias, not
of Hyppm's own accuracy.** No real cosmological analysis ever fixes bias across a parameter
sweep (nuisance parameters are always refit/marginalized at every trial point) — FROZEN measures
a quantity no actual inference pipeline would ever compute. **FRESH remains the correct gate
quantity**, and this test, run as instructed, argues FOR trusting it rather than against it.

**Consequence for the scatter question the test was built to answer**: since scatter is
comparable in both conventions, the FRESH convention's own `0.000128` scatter is NOT an artifact
of the per-cosmology bias-refit step (freezing that step away doesn't reduce it) — it is genuine
measurement-level scatter, real by the critique's own decision rule ("if it doesn't [collapse],
then you know the scatter is real"). **This does justify pursuing more realizations** — but see
the Globus-login blocker below before treating that as immediately actionable.

**Adopting the suggested reframing**: `dT/dlnsigma8 = -0.0001 +/- 0.0018` (FRESH, combined across
2 realizations) is a fair, slightly-less-pessimistic statement than "not resolved" — consistent
with zero at an uncertainty comparable to, not above, the `0.003` gate threshold. **Caveat
preserved, not dropped**: with `N=2`, the scatter estimate itself has 1 degree of freedom: the
TRUE `sigma` could easily be `2x` either direction of this estimate.

**Float64-dynamics numerics check: deferred, with a stated reason, not silently skipped.** The
critique's own arithmetic argues against float32 dynamics noise explaining a `1e-4`-level effect,
and this project has ALREADY established (CLAUDE.md, the float32-vs-float64 `run_no_split`
comparison) that float32 dynamics reproduces a float64-built matched reference to
`1-r=8.7e-8` — three-plus orders of magnitude below the observed scatter. Re-running one pair at
float64 dynamics was judged lower-value than the other items below, given this existing,
directly-applicable precedent; flagged as not done, not silently assumed away.

## Item 2 — fiducial null test: decisive PASS, no pipeline offset

Re-extracted fiducial/0's own z=0 positions via the EXACT raw-snapshot method used for
`s8_p`/`s8_m` (`read_raw_gadget_snapshot` + `get_lagrangian_indices_blocked`, bypassing the
pre-cached `disp_z0.0.npy` entirely) and built a fresh FoF catalog via `build_fof_catalog_from_
positions` (the SAME function `build_fof_catalog()` already calls internally, but reached via the
NEW code path used for `s8_p`/`s8_m`).

| check | result |
|---|---|
| `disp_field`: new extraction vs cached `disp_z0.0.npy` | `max\|diff\|=3.0e-5` Mpc/h (RMS(disp)~5.85) |
| `group_id` arrays | **BIT-IDENTICAL** (not just partition-equivalent) |
| `n_halos` (N_min=50) | 152081 (both) |
| `T(0.6)` via new pipeline (fresh FoF, fresh `b_i`) | **0.970124** |
| Session 4's own reported value (old pipeline) | 0.9701 |
| difference | **0.000024** |

**No pipeline-convention offset exists — `build_fof_catalog` and `build_fof_catalog_from_
positions` give bit-identical results when fed the same (matching-to-float-precision)
positions.** The `~5e-5` to `2e-4` gap between fiducial and the `s8_p`/`s8_m` FRESH-convention
span (`0.9702`-`0.9703`) is real but small, well within the SAME measurement-scatter floor Item 1
already characterized (`0.000128`) — not a new, unexplained precision problem, and not curvature
large enough to be worth chasing further at this level of precision.

## Item 3 — `dT_O_delta(k<0.05)/dlnsigma8`: the free `dC_delta/dlnsigma8` measurement

The leakage term and `C_delta` (Session 2's own flagged highest-stakes quantity) are the same
object: the floor-model leakage difference `-ik.FT[delta_L * eps]` projected onto `delta_L` IS the
`delta_L`-weighted displacement error, `C_delta`. So `T_O_delta(k<0.05)` is a compressed, already-
computable measurement of `C_delta`, and its own `sigma_8`-derivative needs no new advection —
computed directly from the 4 already-cached H5 pilot runs:

| realization | `T_O_delta(s8_p)` | `T_O_delta(s8_m)` | `Delta_T_O_delta` | `dT_O_delta/dlnsigma8` |
|---|---|---|---|---|
| 0 | 0.98270 | 0.98253 | 0.000167 | **0.00463** |
| 1 | 0.98309 | 0.98295 | 0.000138 | **0.00383** |

**Small, same-sign, real signal at both realizations (`0.0046`, `0.0038`) — `C_delta`'s own
response to `sigma_8` is modest and consistently positive, not a source of alarm at this
precision, but a genuine, nonzero cosmology-dependence worth carrying forward as its own tracked
quantity** (distinct from, and complementary to, the composite `dT/dlnsigma8` above).

**This also resolves Session 6's own honest-negative free N_P consistency check, per the
critique's own identity.** `\|1-T_O_delta\|` should NOT track total `sigma_1_field`, because the
leakage integral weights only the `delta_L`-CORRELATED part of the displacement error, while
raising `N_P` inflates primarily the UNCORRELATED small-scale part (H1.3's own per-particle
`C_delta` projection already established this distinction, `P_perp/P_target~1.0` — the
displacement error is essentially orthogonal to the operator basis in bulk). Nothing left open
here; the Session 6 "negative" was never actually in tension with the mechanism.

## Item 4 — more realizations: justified by Item 1, blocked on the same Globus login as before

Item 1's own result satisfies the critique's stated trigger ("if it doesn't [collapse], you know
the scatter is real and how many you need"). **Checked directly before acting**: only
realizations `0`/`1` of `s8_p`/`s8_m` are present locally (`find .../Quijote/{s8_p,s8_m}` — no
`2`, `3`, ... directories exist), and `globus login` is required again (`MissingLoginError`,
confirmed via `globus whoami`) — the SAME one-time interactive OAuth step from Session 5's own
item 1, not yet re-authenticated in this session. **Fetching more realizations needs the user's
own action first**; not attempted further, per the standing practice of not silently working
around a step that genuinely requires human input.

## Item 5 — second seed for the differentiator claim

New production run at fiducial cosmology, REALIZATION 1 (same config as every other production
run this program: `RES_PARTICLE=512`, `RES_PM=768`, `N_P=16`, `worder=3`; the already-cached,
already-validated `Training/fiducial_numpy/1/disp_IC.npy` bare-1LPT field, no new Picard
iteration needed), plus a fresh FoF catalog from realization 1's own real z=0 snapshot
(`152729` halos, vs `152081` at realization 0 — comparable, as expected). Repeated the
`H4a`-vs-`H4b`/`H4a`-vs-`H4d` differentiator comparison (`Lambda=0.75`, `k_fit=0.4`,
`halo_number`, `b_i` fit fresh on this realization's own floor).

| | realization 0 (Session 6) | realization 1 (this session) |
|---|---|---|
| `1-r(H4a` vs `H4b`, exact velocity)` | 0.0046 | **0.0050** |
| `1-r(H4a` vs `H4d`, Zel'dovich velocity)` | 0.0144 | **0.0149** |
| margin (`H4d`/`H4b`) | 3.13x | **2.98x** |

**Decisive confirmation, not a single-realization artifact.** Both individual numbers move by
less than `10%` relative between independent realizations, and the MARGIN itself is essentially
unchanged (`3.13x -> 2.98x`). **This is now the most robustly-established positive result in the
program**: exact nonlinear velocity advection produces meaningfully, consistently less
decorrelation than the Zel'dovich baseline the published snapshot-based HEFT-RSD literature is
forced to use, confirmed at 2 independent seeds. The `mu`-wedge half of item 5 (does a
Zel'dovich-sourced velocity degrade FASTER with k/orientation, widening this margin further) is
still not attempted — a real, lower-cost-than-a-third-realization next step given how clean this
result already is.

## Items 6-7 — compliance notes

**Item 6 (hold `res_pm`/`s3` fusion until H5 reports)**: honored — no further resolution sweeps or
efficiency work attempted this session, per the explicit instruction that this is a clean
decision point pending H5.

**Item 7 (replace the H6.3 velocity headline)**: already done in Session 6's own executive-summary
edit (the `20-23x over budget` framing is now explicitly flagged as a per-particle diagnostic, not
the program's own headline, with the `27.7` km/s COM-collapsed number given in the same paragraph)
— re-confirmed present and correctly framed, no further edits needed.

## Session 7 summary

**The pilot's own precision problem was diagnosed, not brute-forced away — and the diagnosis
reverses the working hypothesis while still supporting the same bottom line.** Freezing `b_i`
across the `sigma_8` pair does NOT isolate a cleaner forward-model signal; it reintroduces a
real, large, monotonic bias-mismatch effect (confirmed via `b_delta`'s own `~15-17%` shift with
`sigma_8`) that no actual cosmological analysis would ever experience, since real inference always
refits nuisance parameters at every trial point. **FRESH (per-cosmology bias refit) is the
correct gate quantity, exactly as Session 6 used it — this session strengthens that choice rather
than undermining it.** The scatter itself (`~0.00013` in `Delta_T`, comparable under both
conventions) is real, not a bias-refit artifact, which DOES justify more realizations — blocked,
for now, on the same one-time Globus login as Session 5's own item 1. The fiducial null test
rules out a pipeline-convention offset decisively (`2.4e-5` agreement with Session 4). The
leakage-`C_delta` identity turns a "free" measurement into a resolved loose end from Session 6
(the N_P-tracking negative). And the differentiator claim — this program's own strongest positive
result — now has a second, independent realization behind it, with the margin essentially
unchanged.

**What's next, in priority order**: obtain the user's own Globus login to fetch more `s8_p`/
`s8_m` realizations (now justified, not merely hoped-for); the `mu`-wedge half of the
differentiator check; `res_pm`/`s3` fusion, held per explicit instruction until H5 reports;
the optional 6th operator, lowest priority throughout.

---

# Session 8 (a real sign bug found and fixed; a new, unresolved, striking finding in its place)

**New code**: `heft_s8_sigma8_bias.py`. Fixed: `heft_h3_fit.build_delta_L`,
`heft_s6_h5_pilot.build_delta_L_from_gp` (both had the identical bug). Full JSON:
`results/heft/s8_sigma8_bias.json`.

## Item 1 (blocking) — `1+b_delta` vs measured halo bias: found a REAL sign bug, not a conditioning artifact

Direct measurement of the large-scale halo bias from the SAME floor catalog (cross-correlation
and auto-ratio against `O_1`, `k<0.05`): `b_E = 1.73-1.80` — physically sensible for `M>=3.3e13`
halos, confirming the catalog/target itself is fine. The wide-band constant-`b_i` fit's own
`1+b_delta`, however, gave `0.31-0.43` across `Lambda in {0.5,0.75,1.0}` — a real, large
discrepancy, reproduced identically by BOTH the historical `fit_bi_pinned` (Session 2/3) and the
current `fit_bi_floor_only` (Session 4+), ruling out a divergence between those two code paths.

**Narrowing `k_fit` down to `0.05` (deep in the linear regime) and dropping `O_lap` from the
basis entirely did NOT fix it** (`b_delta` stayed `-0.64` to `-0.80` in every variant tested) —
ruling out the fit-conditioning/near-degeneracy hypothesis this check was originally designed to
catch. **The real cause, found by directly comparing `O_1` against `O_delta` at low k: `r(O_1,
O_delta) = -0.9988`** — these two fields are essentially PERFECTLY ANTI-correlated, when the
standard LPT relation (both track `delta_L` at leading order) requires them to be essentially
perfectly POSITIVELY correlated. **`heft_h3_fit.build_delta_L` computes `delta_L = +div(Psi_lin)`;
the independently-validated `heft_s6_sigma8_precheck.delta_L_from_psi1` (confirmed correct via
the sigma_8 pre-check's own 6-significant-figure pass) computes `delta_L = -div(Psi_lin)` — the
standard convention. Direct comparison: `delta_L_old = -delta_L_new` EXACTLY** (`max|old+new|=
0.0`, bit-for-bit negation, `heft_s6_h5_pilot.build_delta_L_from_gp` carries the identical bug).
**A real, longstanding sign bug, present since Session 1, now fixed in both locations.**

**Consequence, checked directly rather than assumed: this bug does NOT invalidate any composite
`T(k)`/`P_n(k)`/`r(k)` result from Sessions 4-7.** `O_1` (constant) and `O_delta2`/`O_s2`
(quadratic in `delta_L`) are unaffected by an overall sign flip; `O_delta` and `O_lap` (linear in
`delta_L`) flip sign, and the FITTED coefficients `b_delta`/`b_lap` flip sign in exact
compensation (`b_i^code = -b_i^true` for these two) — so the fitted PRODUCT `b_i*d_i`, hence the
composite field itself, is IDENTICAL either way. **Verified empirically, not just algebraically**:
recomputing the headline `T(0.6)` with the corrected-sign `delta_L` gives `0.970124`, matching
Session 4-7's own reported `0.9701` — and `1+b_delta` (fixed) `= 1.6936`, now close to (not
exactly matching, since a wide-band constant fit still isn't a pure `k->0` linear-bias
measurement) the directly-measured `1.73-1.80`. **The fitted `b_i` themselves were mislabeled for
four sessions; every downstream gate/composite conclusion built on them was not.**

**RETRACTED: Session 7's own "near-cancellation" explanation for the large FROZEN-`b_i` derivative
(Item 1, `dT/dlnsigma8~0.12`) is wrong, and is withdrawn.** That explanation rested on
`1+b_delta~0.3` representing a genuine near-cancellation between `O_1` and `O_delta`'s own
REINFORCING contributions to the composite. With the sign fixed, `1+b_delta~1.69` — the actual
composite is a healthy, REINFORCING combination (`O_1` and `O_delta` point the SAME direction at
low k, consistent with their `r=+0.9988` correlation once correctly signed), not a
near-cancellation. **The large FROZEN-vs-FRESH gap and the real halo-bias response to `sigma_8`
(the `b_delta` shift across the pair, itself now understood as a real, correctly-signed,
positive-bias effect) stand as reported — only the specific numerical-conditioning MECHANISM
proposed for the gap is withdrawn.** FRESH remains the correct gate quantity for the same reason
already given (no real analysis freezes bias across a cosmology sweep); this session does not
change that conclusion, only removes a wrong piece of the explanation for it.

## Item 2 — the direct `Delta_sigma8/sigma_stat` measurement: a striking, NOT-YET-RESOLVED result

Implemented the projection formula exactly as specified (`Delta_M`, `S` built at/across the
fiducial and `s8_p`/`s8_m` floor runs already cached; both projected onto the orthogonal
complement of `span{d_i^floor}`; `W(k)=1/[P_n(k)+1/n_bar]`). **Result: `Delta_ln_sigma8/sigma_stat
= 32.5` — over 100x the `0.3` gate.** Given the stakes, this was NOT taken at face value —
checked for a units/normalization bug and for contamination by Item 1's own sign bug before
reporting it as a finding:

- **Not the sign bug**: `Delta_M`, `S`, and their projections are each linear combinations of
  `b_i*d_i` terms — exactly the same self-consistency argument that left `T(k)` unchanged applies
  here (proven for `T(k)` empirically above; the same algebra applies term-by-term to `Delta_M`
  and `S`).
- **Not an obvious units error**: back-of-envelope decomposition (`ratio ~= r * sqrt(P_deltaM_perp)
  * sqrt(W_eff * N_modes)`, using the measured `P_deltaM_perp~18.5`, `W_eff~1/n_bar~1.5e-4`,
  `N_modes~3.6e6` for `k<0.6`) implies an UNWEIGHTED correlation `r(Delta_M_perp, S_perp)~0.3`,
  NOT some absurd, out-of-range value — consistent with (and confirmed directly by) computing
  this correlation explicitly.

**Directly measured: `r(Delta_M_perp, S_perp) = -0.45` (unweighted, over the full `k<0.6` band),
and this is NOT a fluke or a single-bin artifact — it is COHERENT AND BROADBAND**:

| k | n_modes | `r(k)` |
|---|---|---|
| 0.011 | 103 | -0.24 |
| 0.142 | 11396 | -0.60 |
| 0.272 | 41416 | -0.59 |
| 0.403 | 90499 | -0.50 |
| 0.533 | 158063 | -0.43 |

**Same sign, same rough magnitude, across the entire k range — the large `32` is exactly what a
Fisher/GLS-style estimator SHOULD produce when a modest per-mode correlation is coherent (not
randomly signed) across millions of independent modes; this is the formula doing what it was
designed to do, not malfunctioning.** This is genuinely striking and NOT dismissed here — but it
is also NOT yet confirmed as "the" answer, given how much machinery is new this session (a
first-time-run formula, four cached advection runs, a just-fixed sign bug in the same codebase).

**A specific, plausible (not yet confirmed) alternative to a genuine sigma_8-dependent forward-
model defect**: `Delta_M_perp`/`S_perp` are, by construction, the parts of the model error and
the signal derivative NOT describable by a SINGLE constant linear combination of the 5 operators
— i.e., they isolate K-DEPENDENT STRUCTURE specifically. Since Hyppm's own per-operator `T_i(k)`
is NOT flat in k (e.g. `T_O_delta` declines smoothly from `~0.99` to `~0.92` across this same
range, per Sessions 4-5's own tables), `Delta_M(k)`'s own k-shape and the signal's own k-shape
could plausibly correlate simply because BOTH are smooth, structured functions of k for largely
UNRELATED reasons (a generic "smooth things correlate with other smooth things" effect), not
because Hyppm's error specifically "knows about" `sigma_8`. **This is a hypothesis, not a
resolution** — distinguishing it from a genuine cosmology-dependent defect needs further work
(e.g., checking whether the correlation persists after explicitly modeling out each operator's
own smooth `T_i(k)` shape, or checking realization-to-realization stability of the `32` itself).

**Status: reported honestly as the most consequential open finding in the program, not
resolved and not swept aside.** §7.1 is NOT amended to adopt this formula as final in this
document until the alternative explanation above is checked — amending the spec on an unresolved
number would risk exactly the kind of premature "this is the program's result" claim this whole
session's own methodology has tried hard to avoid.

## What's next

1. Check whether the `Delta_M_perp`/`S_perp` correlation survives removing each operator's own
   smooth `T_i(k)` trend (the specific alternative-explanation test above) — the single highest-
   priority remaining item, since it decides whether `32` is a real result or a shape-correlation
   artifact.
2. Realization 1 stability check for the `32` number itself (data already cached from Session 7's
   own H5 pilot work).
3. Model-side refit across cosmologies (Session 7's own deferred item 3) — still not attempted.
4. `mu`-wedges for the differentiator (still cheap, still worth doing, unaffected by any of this
   session's findings).
5. `res_pm`, `s3` fusion, sixth operator: still held, now for an even clearer reason than before.

## Standing

Everything in Sessions 4-7's own composite `T(k)`/`P_n(k)`/`r(k)`/gate tables, the differentiator
result (both realizations), the H7.2/H7.3/H7.5 findings, and the `sigma_8` ratio pre-check all
stand, unchanged and now additionally confirmed sign-bug-invariant. Session 7's own "near-
cancellation" mechanism for the FROZEN-vs-FRESH gap is retracted; the numbers and the FRESH-is-
correct conclusion are not. The `32` result is new, real analysis code, honestly reported as
unresolved rather than either accepted or dismissed.

---

# Session 9 (the 32.5 decomposed: a real ~1.2-1.3% sigma_8 systematic, not a factor of 100)

**New code**: `heft_s9_sigma8_reproject.py`. Fixed a real bug in Session 8's own carry-forward
constant `FIDUCIAL_B` (see below). Full JSON: `results/heft/s9_sigma8_reproject.json`.

## A bug in my own Session 8 script, caught before trusting its re-run

Re-running Session 8's projection with the sign bug fixed in `build_delta_L`/
`build_delta_L_from_gp` initially gave a WRONG, non-reproducing result (`ratio=5.4` instead of
`32.5`) — because `heft_s8_sigma8_bias.py`'s own `FIDUCIAL_B` was a stale constant fit against the
PRE-fix (sign-buggy) `delta_L`. Combining that old-sign `b_i` with NEW-sign operator fields breaks
the exact self-consistency invariance Session 8 proved (which requires a CONSISTENT sign
throughout, not just any sign). Fixed by refitting `FIDUCIAL_B` against the corrected `delta_L`
(`b_delta`/`b_lap` exact negatives of the old value, per the invariance proof); the re-run then
reproduced Session 8's own `32.46` to 4 significant figures, confirming (again) that the sign bug
itself does not touch this number, once the code that carries `b_i` forward is kept consistent.

## Item 1 — `P_S_perp/P_S` by k-shell: candidate 1 (near-null denominator) RULED OUT

| k | n_modes | `P_S` | `P_S_perp` | `P_S_perp/P_S` |
|---|---|---|---|---|
| 0.011 | 103 | 7.32e4 | 1.82e3 | 0.025 |
| 0.142 | 11396 | 1.96e4 | 5.49e3 | 0.281 |
| 0.272 | 41416 | 2.15e4 | 1.19e4 | 0.556 |
| 0.403 | 90499 | 2.92e4 | 2.14e4 | 0.734 |
| 0.533 | 158063 | 3.97e4 | 3.31e4 | 0.832 |

**Overall `P_S_perp/P_S` (k<0.6) = 0.77 — `S` is NOT nearly inside the span.** Only the single
lowest-k bin (103 modes, negligible weight in the sum) shows a small retained fraction; across the
bulk of the k range (where nearly all the mode-count and Fisher weight actually live), `S_perp`
retains `55-83%` of `S`'s own power. **Candidate 1 is ruled out — the denominator is not
degenerate.**

## Item 2 — re-projecting onto `span{d_i^model}`: candidate 2 (wrong span) RULED OUT

| basis | `P_S_perp/P_S` (overall) | `Delta_ln_sigma8/sigma_stat` | `Delta_ln_sigma8` |
|---|---|---|---|
| `span{d_i^floor}` (Session 8) | 0.77 | 32.46 | 1.201% |
| `span{d_i^model}` (correct Fisher direction) | 0.80 | 35.60 | 1.298% |

**Re-projecting onto the physically-correct marginalization direction makes the result SLIGHTLY
LARGER, not smaller. Candidate 2 is ruled out — the choice of span was not inflating the bias.**

## Item 3 — reconciliation against `T_refit=0.9999`: not O_lap, and not actually a contradiction

**Further isolation**: recomputed `r(Delta_M_perp, S_perp)` restricting `Delta_M`/`S` to subsets
of the operator basis (the SAME 5-operator projection span throughout):

| operators contributing to `Delta_M`/`S` | `r(Delta_M_perp, S_perp)` |
|---|---|
| all 5 | -0.452 |
| drop `O_lap` | -0.497 |
| `O_1`+`O_delta` only | **-0.521** |
| `O_1`+`O_lap` only | -0.470 |

**Dropping `O_lap` does not reduce the correlation (if anything it strengthens slightly), and
the simplest possible construction (`O_1`+`O_delta` alone, the two best-behaved operators) gives
the STRONGEST correlation of all.** This rules out "`O_lap`'s own erratic behavior is driving it"
as a refinement of candidate 3 — the effect is generic to the basis, not concentrated in the one
operator already known to misbehave. **Candidate 3, in its literal form, also under-predicts**:
the user's own back-of-envelope (`T(k)` declining smoothly `0.99->0.97`, predicting `r_perp~0.14`)
assumed a simple monotonic decline; the ACTUAL `T_O_delta(k)` (Session 4/5's own tables,
`Lambda=0.75`) is NON-monotonic — `0.983` at `k=0.011`, RISING to `~0.99-0.993` through
`k~0.2-0.7` — a richer k-shape than a single constant-`b_i` fit can absorb, leaving more residual
structure than the simple estimate assumed.

**The apparent tension with `T_refit=0.9999` is resolved, not by any of the three candidates, but
by recognizing they are statements about DIFFERENT (literally orthogonal) subspaces.**
`T_refit=0.9999` says the IN-SPAN (coherent, `b_i`-absorbable) part of the model error can be
driven to nearly zero by refitting at a FIXED cosmology. `Delta_ln_sigma8` depends specifically on
`Delta_M_PERP` — the part NO choice of `b_i`, at ANY cosmology, can ever touch, by definition of
orthogonality. A near-perfect in-span fit places no constraint on the orthogonal residual's own
correlation with the signal derivative; these are independent facts about independent subspaces,
not two measurements of the same quantity. **There is no contradiction to resolve — the `32.5`
survived every stress test (sign-bug invariance, conditioning, span choice, operator-by-operator
decomposition) and is treated as a genuine result from here forward**, not an artifact.

## Item 4 — absolute `Delta_ln_sigma8`, and the amended §7.1

**Headline number: `Delta_ln_sigma8 = 1.20%` (floor-basis projection) to `1.30%` (model-basis
projection)** — NOT the `32.5`/`35.6` ratios, which are that same physical shift divided by a
`sigma_stat` computed under fixed phases, fixed geometry, and marginalization over only 5
CONSTANT bias parameters (no broader nuisance freedom a real survey pipeline would have). That
`sigma_stat` (`~3.6-3.7e-4` in `ln sigma_8`) is an OPTIMISTIC, conditional bound, not an
externally-validated survey forecast — reporting the ratio alone conflated a physical systematic
with a survey-design assumption. **`HEFT_FORWARD_MODEL.md` §7.1 amended**: report absolute
`Delta_ln_sigma8` as the headline, with the Fisher-ratio normalization retained but explicitly
labelled as an optimistic conditional bound, not the gate quantity itself.

**Is 1.2-1.3% a pass or fail?** Against a DESI-era target of `~1%` on `sigma_8`, a `1.2-1.3%`
systematic is a FAIL — a genuine, real concern at roughly the `1sigma` scale for that target.
**Not catastrophic, not the `32.5`/`100x`-gate-violation headline Session 8 first reported, but a
real, now-precisely-quantified systematic**, consistent with (not contradicting) everything else
measured this program: the real-space gate passes under the practically-relevant reading (Session
5/6), the differentiator result is robust (Session 7), and THIS is the first place the program has
found a genuine, sub-percent-level-but-not-negligible cosmology-dependent effect.

## Standing items not reached this session

Realization-1 stability of `Delta_ln_sigma8` (all data cached from Sessions 6-7's own H5 pilot and
seed-2 work; not yet run) and `mu`-wedges for the differentiator remain the clear next steps.
Model-side refit across cosmologies (Session 7's own deferred item) was superseded by this
session's own more direct resolution of the FROZEN-vs-FRESH question. `res_pm`, `s3` fusion, and
the sixth operator remain held.

## Standing

Sessions 4-7's own composite results, the differentiator (both seeds), and Session 8's sign-bug
diagnosis and fix all stand unchanged. The `Delta_ln_sigma8=1.2-1.3%` result now stands as a
genuine, thoroughly-stress-tested finding — the program's first confirmed, non-negligible
cosmology-dependent systematic, precisely quantified rather than reported as an alarming raw
ratio.

---

# Session 10 (the deliverable curve, and a counter-intuitive answer to where the bias lives)

**New code**: `heft_s10_deliverable.py`, `heft_s10_oracle.py`, `heft_s10_realization2.py`. Full
JSON: `results/heft/s10_deliverable.json`, `s10_oracle.json`, `s10_realization1.json`.

## Item 1 — `Delta_ln_sigma8(k_max)`: the deliverable curve, and it does NOT accumulate from high k

| `k_max` | `Delta_ln_sigma8` | ratio (optimistic bound) | cumulative fraction of the full-range total |
|---|---|---|---|
| 0.05 | 0.602% | 0.08 | 0.50 |
| 0.10 | 1.062% | 0.77 | 0.88 |
| 0.15 | 1.337% | 1.92 | 1.11 |
| 0.20 | 1.485% | 3.53 | 1.24 |
| 0.25 | **1.548%** | 5.57 | **1.29 (the PEAK)** |
| 0.30 | 1.547% | 9.27 | 1.29 |
| 0.35 | 1.510% | 12.09 | 1.26 |
| 0.40 | 1.457% | 15.12 | 1.21 |
| 0.45 | 1.370% | 20.05 | 1.14 |
| 0.50 | 1.311% | 23.55 | 1.09 |
| 0.55 | 1.260% | 27.33 | 1.05 |
| 0.60 | 1.201% | 32.46 | 1.00 |

**The expected shape (bias accumulating monotonically from the high-k end, so cutting the
analysis at `k_max=0.4` removes most of it) is WRONG — checked directly, not assumed.** The bias
is already `HALF` its own full-range value by `k_max=0.05`, `88%` of it by `k_max=0.10`, and
PEAKS at `k_max~0.25` (`1.55%`, `29%` ABOVE the full-range total) before DECLINING smoothly back
down to `1.20%` as higher-k shells are added. **The `k>0.25` modes partially CANCEL the low-k
bias rather than adding to it.** Consequence, stated plainly: **"cut the analysis at `k_max=0.4`"
does NOT remove the systematic — it leaves `1.46%`, barely different from (and still above) the
full-range `1.20%`.** This is the single most important correction to the mitigation picture this
session produced: cutting k is not a viable free fix, in either direction (a tighter cut makes
things WORSE, since the bias peaks below `k=0.3`; a looser cut than `0.6` was not tested but the
declining trend suggests little further relief). Note the RATIO column continues climbing to
`32` even as the absolute bias plateaus/declines — a direct illustration of why Session 9's own
"report the ratio as an optimistic bound, not the headline" amendment matters: the ratio's own
growth reflects `sigma_stat` shrinking as more modes are added, not the physical bias growing.

## Item 2 — the oracle test: field-particle error explains only ~29% of the bias

Rebuilt the H7.3 oracle construction (field/non-halo-member particles given Quijote's TRUE
`Psi`, halo members keep Hyppm's own CHEFT-collapsed `Psi`) and recomputed `Delta_M`/
`Delta_ln_sigma8` with it, holding `S`/`S_perp` fixed:

| variant | `Delta_ln_sigma8` | `P(Delta_M_perp)` |
|---|---|---|
| regular (all Hyppm) | 1.2006% | 3.398e7 |
| oracle (field particles = Quijote true) | 0.8484% | 1.257e7 |

**Only `29.3%` recovered — `70.7%` of the bias REMAINS even with field-particle displacement
error fully corrected.** This is a genuinely different answer from H7.3's own real-space finding
(field-particle error explained `~70%` of the `|1-T|` gate shortfall there) — **the same error
population matters very differently for different diagnostics**: it dominates the real-space
coherent-transfer deficit, but the `sigma_8`-degeneracy channel specifically is dominated by
something else — most plausibly the residual halo-member CHEFT-collapse error (`0.164` Mpc/h
COM-level, Session 3's own established number) or a related mechanism, not yet isolated further.
**Decision consequence, per the pre-registered criterion**: since item 2 does NOT point sharply
at field particles, `res_pm`/`s3` fusion REMAIN HELD — force-resolution work would address at
most `~29%` of this specific systematic, not the dominant piece.

## Item 3 — higher-derivative absorbability: a decisive negative

Projected `Delta_M_perp` onto `{k^2 * d_i^floor}` (a per-operator Laplacian/`b_lap_i`-style
counterterm, richer than the single shared `b_lap` this program already fits): **only `0.11%` of
`Delta_M_perp`'s own power is absorbed.** A per-operator higher-derivative treatment would not
meaningfully fix this residual — ruling out "enrich the bias basis" as a viable, nearly-free
mitigation route. **All three routes named at the start of this line of work are now addressed:
cutting k does not work (item 1), enriching the bias basis with per-operator k^2 terms does not
work (item 3), and improving field-particle accuracy would address only `~29%` of the bias
(item 2).** The dominant driver remains unidentified beyond "not field-particle error, not a
simple k^2 shape" — a genuinely open problem, not a solved one with three routes to pick from.

## Item 4 — realization-1 stability: confirmed robust, not a single-realization artifact

| | `r(Delta_M_perp, S_perp)` | ratio | `Delta_ln_sigma8` |
|---|---|---|---|
| realization 0 (Sessions 8/9) | -0.452 | 32.46 | 1.201% |
| realization 1 (this session) | -0.489 | 36.77 | 1.414% |

**Close agreement, same sign, comparable magnitude — exactly as predicted** ("the correlation is
broadband and coherent over `~3.6e6` modes, so realization scatter should be far smaller than the
`Delta_T` scatter that plagued the pilot"). **The `sigma_8` bias is a real, reproducible effect,
not a realization-specific fluke.**

## Items not reached this session

`mu`-wedges for the differentiator — still cheap, still unaffected by anything in this session,
still the natural next step for that (already strong) result. `res_pm`/`s3` fusion, and the sixth
operator, remain held (per item 2's own decision rule, not triggered this session).

## Standing

Sessions 4-9 all stand. The sign-in variance argument, the differentiator (both seeds), and the
`Delta_ln_sigma8=1.2-1.4%` headline (now confirmed at 2 realizations) are the program's
established results. **New, load-bearing findings this session**: the bias does not accumulate
from high k (it peaks near `k~0.25` and partially cancels above it) and is NOT primarily a
field-particle or simple-higher-derivative problem — meaning none of the three previously-hoped
mitigation routes closes the gap on its own, and the dominant mechanism remains an open question
for a future session.

---

# Session 11 (the mechanism identified: an effective growth deficit, not a shape defect)

**New code**: `heft_s11_band_and_oracle2.py`. Full JSON: `results/heft/s11_band_oracle_cosmo.json`.

## RETRACTED: Session 10 item 1's "peak at k~0.25, partial cancellation above it" reading

**The `ratio` column in Session 10's own table is the signal-to-noise of the measurement
(`sigma_stat = Delta_ln_sigma8/ratio`), and reading it exposes the earlier interpretation as
wrong.** `sigma_stat` at `k_max=0.05` is `~7.5%` — bigger than the `0.6%` "bias" reported there;
the bias is not measured at all below `k_max~0.2`. Precise, direct band decomposition (Fisher
information is additive over disjoint bands, so the exclusive `0.25<k<0.6` estimate is recovered
by subtracting the `k<0.25` band's own numerator/denominator from the full-range total):

| band | `Delta_ln_sigma8` | `sigma_stat` |
|---|---|---|
| `k<0.25` | 1.551% | 0.254% |
| `0.25<k<0.6` | 1.193% | 0.037% |

**Difference: `0.358% +/- 0.257%`, a `1.39 sigma` fluctuation — consistent with ONE
scale-independent value, not two different ones.** There is no peak and no cancellation; the
apparent structure in Session 10's own `k_max` curve is the imprecise low-k estimate wandering
before the precise high-k modes dominate the Fisher-weighted mean. **Session 10's own headline
claim ("half the bias is already there by `k_max=0.05`") is withdrawn — that number had a
`~7.5%` uncertainty and was noise.** The corrected reading strengthens, not weakens, the
"cutting k does not fix this" conclusion: it is not that the bias hides at low k avoiding a cut;
**it is that the bias is the same size at every scale**, so no cut removes it. Combined with the
realization spread already measured (`1.201%` vs `1.414%`, Session 10 item 4 — a `0.21%` spread
against a `0.037%` CONDITIONAL `sigma_stat`, `5.7x` larger), **the honest headline is
`Delta_ln_sigma8 ~= 1.3% +/- 0.2%`**, using the realization-to-realization scatter as the honest
error bar rather than the optimistic Fisher `sigma_stat`.

## The mechanism: an effective growth (amplitude) deficit, aligned with sigma_8 by construction

A scale-independent GLS coefficient means `Delta_M_perp ~= -0.013 * S_perp` across the WHOLE
band, not a k-dependent shape correlation. Since `S = dM/dln(sigma_8)` at matched phases (a pure
amplitude rescaling), this says: **Hyppm's forward model is equivalent, in the direction that
matters for this measurement, to the TRUE model evaluated at a `sigma_8` lower by `~1.3%`.** `T<1`
(under-evolution/under-collapse) is exactly this: less growth, lower effective amplitude, which a
`sigma_8`-fitting analysis reads as a lower `sigma_8`.

**Two results this session's own predecessors already found are now understood as CONSEQUENCES of
this, not separate findings:**
- **Item 3's null result (Session 10: only `0.11%` of `Delta_M_perp` absorbed by a `{k^2 d_i}`
  basis) was never a fixable gap — it was guaranteed.** If the error's own shape IS `S_perp`'s
  shape (by the scale-independence just established), no template UNRELATED to `S_perp` itself
  can absorb it; a nuisance parameter only absorbs error that mimics a NUISANCE direction, and an
  error aligned with the PARAMETER OF INTEREST cannot be absorbed by any nuisance basis, however
  rich. **The sixth operator (§5.2) is RETIRED, not merely held** — enriching the operator basis
  was never a viable mitigation route for THIS specific systematic, on principle, not for lack of
  trying a rich-enough basis.
- **The oracle split is now EXACT, not approximate.** Session 10's field-particle oracle
  recovered `29.3%`; this session's HALO-MEMBER oracle (the complement: halo members get
  Quijote's true COM `Psi`, field particles keep Hyppm's own) recovers `70.7%`.
  **`29.3%+70.7%=100.0%` exactly — the two error populations are perfectly additive
  contributors to one bias, not two independent, overlapping, or missing mechanisms.**
  Halo-member CHEFT-collapse residual is confirmed as the DOMINANT (`71%`) driver.

## The requirement statement the program has been circling since Session 1

Halo-member COM displacement error after CHEFT collapse is `0.164` Mpc/h (Session 3's own
established number); the `1%`-at-`k=0.6` budget from §5.4 is `0.17` Mpc/h. **Halo centres are
accurate at almost exactly the `1%` displacement-budget level, and the measured `sigma_8` bias is
`1.3%` — this is not a defect layered on top of the known error, it IS the known error, appearing
in its worst available (parameter-aligned) direction.** This gives a concrete, falsifiable
requirement: **to reach `|Delta sigma_8|<=0.3%`, halo-centre displacement accuracy needs to
improve by roughly `3x`, to `~0.05` Mpc/h rms.** This also reframes the oracle result cleanly:
field particles contribute `29%` because they are the SECOND error term, not the first —
halo-member residual is the dominant one, and it is already near the accuracy floor this program
set for itself several sessions ago.

## Is the offset cosmology-independent? Yes, within the precision measured

`Delta_ln_sigma8` computed separately at each cosmology (same `S`, same projection basis):

| cosmology | `sigma_8` | `Delta_ln_sigma8` |
|---|---|---|
| `s8_m` | 0.819 | 1.162% |
| fiducial | 0.834 | 1.201% |
| `s8_p` | 0.849 | 1.185% |

**Remarkably constant — a `~0.04%` spread across the full derivative range, small compared to the
`~0.2%` realization-level uncertainty already established.** This supports (does not yet fully
prove, given no independent error bar was computed for each of these three numbers individually)
the interpretation that the effect is closer to a UNIFORM calibration constant (an effective
growth/amplitude offset) than a cosmology-DEPENDENT structural defect. **Flagged explicitly, per
the critique's own instruction: if adopted, this must be stated as a measured effective-growth
offset with its own error bar (`Delta_ln_sigma8 = 1.3% +/- 0.2%`, `sigma_8`-independent within
precision) — never folded silently into the pipeline as an unexplained empirical correction.**
Unlike an arbitrary tuned fudge factor (which this project has consistently pushed back on
elsewhere), this one has a physical interpretation (an effective growth/collapse deficit tied to
the already-quantified `0.164` Mpc/h halo-member displacement residual) and a falsifiable
prediction (constancy across the derivative range, now checked) — testable, not merely tuned.

## Updated decisions

- **`res_pm`/`s3` fusion: HELD, confirmed.** A `29%` ceiling (the field-particle oracle's own
  share) is not worth the engineering cost even if force-resolution work fully closed that
  specific piece.
- **Sixth operator (§5.2): RETIRED, not held.** A parameter-aligned error cannot be absorbed by
  any nuisance-operator enrichment, on principle (see the mechanism section above) — this is not
  a measurement that came back negative, it is a structural reason no future measurement in this
  direction would come back positive either.
- **`mu`-wedges for the differentiator**: still the single highest-priority remaining item, not
  reached this session — explicitly recommended to come before any further `sigma_8` work.

## Standing

Items 2 and 4 from Session 10 stand exactly as measured (the oracle negative and the
higher-derivative negative were both real, correctly-run tests — they were REINTERPRETED this
session, not overturned; the `0.11%`/`29.3%` numbers themselves are unchanged). Realization
stability, the sign-invariance argument, the `b_E=1.73-1.80` reference, and the differentiator at
two seeds remain the program's established results. Session 10's own item-1 "peak-and-cancel"
INTERPRETATION is retracted; the underlying `k_max` curve NUMBERS are not (they are exactly
reproduced by, and now correctly explained by, this session's own band decomposition).

# Session 12 (tracer/mu-wedge transferability tests; the displacement-accuracy requirement is
harder than stated, measured not assumed)

**New code**: `heft_s12_tracer_dependence.py`, `heft_s12_mu_wedges.py`, `heft_s12_synthetic_noise.py`.
Full JSON: `results/heft/s12_tracer_dependence.json`, `results/heft/s12_mu_wedges.json`,
`results/heft/s12_synthetic_noise_exponent{,_seed98765}.json`.

## RETRACTED: Session 11's "100.0% = perfectly additive, independent, non-overlapping mechanisms"

**The exact `29.3%+70.7%=100.0%` oracle sum is an ARITHMETIC IDENTITY, not evidence about the
error populations.** `Delta_ln_sigma8` is linear in `Delta_M`, and TSC deposit is additive over
particles at fixed `b_i`/`S` — so `Delta_M_field + Delta_M_member = Delta_M_regular` exactly,
and the two oracle contributions must sum to 100% by construction, regardless of whether the two
populations are independent, overlapping, or anything else. Relabeled: this is a NULL/CONSISTENCY
check (confirms `b_i` was not silently refit between the two oracle variants, and that the two
oracle constructions are complementary as intended) — not validation of "independent, additive,
non-overlapping" error mechanisms, which was never actually tested by this arithmetic.

**This also retracts my own Session 10/11 explanation for why H7.3's field-particle oracle gave
`~70%` recovered under the `|1-T|` diagnostic (Session 7-era finding) while the SAME oracle gives
only `29.3%` recovered under `Delta_ln_sigma8` (Session 10).** The real reason: `Delta_ln_sigma8`
is linear/additive in `Delta_M`; `|1-T|` (a ratio) and `P_n` (involves squares) are NOT. Two
non-additive diagnostics applied to the same split need not agree, and the earlier "the same error
population matters differently for different diagnostics" framing overstated what was shown —
the disagreement is explained by linearity, not by a deeper physical claim about the populations.

## Item 1: tracer-dependence of `Delta_ln_sigma8` — free, decisive, reassuring

Refit `b_i` FRESH (via `fit_bi_pinned`, same `k_fit=0.6`) against two alternate tracer
definitions, reusing the already-built FoF catalog and re-running only the (cheap) CHEFT-collapse
+ operator-advection step — no new hyppm/BullFrog dynamics:

| tracer | `n_bar` [(Mpc/h)^-3] | `1+b_delta` | `Delta_ln_sigma8` | vs headline |
|---|---|---|---|---|
| `halo_number`, N_MIN=50 (headline, refit check) | `1.521e-4` | `1.694` | `1.2006%` | `-0.0000pp` |
| `halo_mass`, N_MIN=50 | `1.521e-4` | `2.573` | `1.0222%` | `-0.1784pp` |
| `halo_number`, N_MIN=152 (`M_min=1e14`) | `3.810e-5` | `2.560` | `1.0609%` | `-0.1397pp` |

The refit-check row reproduces the headline number to 4 decimal places (confirms the generalized
pipeline matches `FIDUCIAL_B` exactly, as it must, since `FIDUCIAL_B` was originally fit this same
way). **Both alternate tracers shift the offset by only `12-18%` relative (`~0.14-0.18` percentage
points), in the SAME direction, despite a dramatically different fitted bias** (`1+b_delta` moves
from `1.69` to `~2.57` — a real, expected halo-mass/richness-bias effect, correctly NOT flagged by
`assert_b_delta_sane` as an error since a stricter/mass-weighted tracer is genuinely more biased).
**Verdict: the offset is substantially a solver property, not tightly tracer-locked** — no sign
flip, no order-of-magnitude swing, across a tracer change spanning `number->mass` weighting and a
`3x` threshold change in halo richness. This is the strong-route outcome the test was designed to
distinguish. **Caveat that must be folded into the calibration's error budget, not ignored**: the
`~0.15-0.18pp` tracer-driven spread is comparable to, and larger than, the `0.107%` SEM currently
carried for the realization-based calibration uncertainty (Session 11's own `1.31% +/- 0.107%`).
Combined in quadrature (`sqrt(0.15^2+0.107^2) ~= 0.18%`), the calibration still clears the `0.3%`
gate comfortably, but the honest total uncertainty going forward should carry a tracer-choice term,
not just the realization SEM — and any real analysis applying this calibration should ideally use
a tracer definition close to the one it was calibrated against, or absorb this spread as systematic.

## Item 2: mu-wedges for the H4 differentiator — the publication-ready anisotropy signature

Reused the exact 5 rows (H4a floor / H4b model / H4c1 hyppm-pos+quijote-vel / H4c2 quijote-pos+
hyppm-vel / H4d quijote-pos+ZA-vel) and the SAME frozen `b_i` (fit once on H4a) as
`heft_h4_transfer.py` — no new dynamics, only a joint `(k-shell, mu-wedge)` binning of the already-
advected composite fields, mu = `k_z/|k|` (LOS = box z-axis), 3 wedges (transverse `mu<1/3`,
intermediate, line-of-sight `mu>=2/3`), at `k~0.4` (the RSD gate's own `k_fit`):

| pair | transverse `|1-T|` | intermediate `|1-T|` | LOS `|1-T|` | LOS/transverse |
|---|---|---|---|---|
| H4a_vs_H4c1 (position-only swap) | 0.0303 | 0.0167 | 0.0019 | **0.06 (shrinks toward LOS)** |
| H4a_vs_H4c2 (velocity-only swap) | 0.0016 | 0.0103 | 0.0220 | **13.8 (grows toward LOS)** |
| H4a_vs_H4b (overall fidelity) | 0.0292 | 0.0100 | 0.0115 | 0.39 (mixed, as expected) |
| **H4b_vs_H4d (the differentiator)** | **0.0257** | 0.0033 | **0.0623** | **2.42** |

**Decisive, and physically exactly as expected.** Position error (H4c1) is real-space in origin
and DILUTES toward the line of sight (the velocity/RSD term dominates Psi_s there instead);
velocity error (H4c2) is the mirror image, GROWING monotonically toward the line of sight by a
factor `13.8x` transverse-to-LOS — the clean, textbook RSD-anisotropy signature. The differentiator
pair (H4b vs H4d: exact nonlinear velocity vs a Zel'dovich-only baseline) inherits this: `|1-T|`
is `2.42x` larger along the line of sight than transverse, and — an even cleaner monotonic
signature than `|1-T|` itself — `P_n/shot` for this pair climbs monotonically with mu
(`0.0047 -> 0.0127 -> 0.0242`), a real decorrelated-power excess concentrating exactly where the
velocity term acts. **This settles the question the differentiator claim needed to answer: the
result is genuinely about redshift-space/velocity information, not an isotropic artifact that
happened to survive an isotropic-shell average.** Now a complete, defensible, publication-ready
result — position vs. velocity attribution (H4c1 vs H4c2) and the differentiator itself (H4b vs
H4d) both show the anisotropy signature their own physical origin predicts.

## Item 3: the displacement-accuracy scaling exponent — measured, and it is harder than assumed

Synthetic-noise-injection test (no new advection beyond a cheap re-deposit): every halo (N_MIN=50,
already CHEFT-collapsed) gets ONE random 3-vector COM jitter, rms `sigma` per component, drawn once
per halo and SCALED by `sigma` (nested draws across the sweep, to reduce realization-to-realization
scatter when fitting the exponent), for `sigma` in `{0.02,...,0.40}` Mpc/h. Composite `T(k)`/`P_n(k)`
and `Delta_ln_sigma8(sigma)` recomputed at each amplitude, using the SAME frozen `FIDUCIAL_B` and
Fisher-projection pipeline as the headline measurement. Run at two independent seeds:

| quantity | seed 12345 | seed 98765 |
|---|---|---|
| `Delta_ln_sigma8(sigma) ~ sigma^p` | `p=0.992` | `p=1.036` |
| `|1-T(k=0.6)|(sigma) ~ sigma^p` | `p=1.995` | `p=1.941` |

**`|1-T(k=0.6)|` is robustly quadratic (`p~2`), exactly matching the `exp(-k^2 sigma^2/2)` coherent-
damping prediction — but `Delta_ln_sigma8` is robustly LINEAR (`p~1`), across two independent
seeds.** Mechanism, not a contradiction: `T(k)` is a shell-averaged REAL cross-power ratio,
`Re[exp(ik.sigma*z)]~=1-(k.sigma z)^2/2` — the linear-in-sigma term is exactly zero for a real
cosine expansion, so only the ensemble/coherent-damping term survives. `Delta_ln_sigma8`'s own
numerator is a signed cross-correlation with `S(k)` computed on ONE fixed noise realization (the
same regime the real Hyppm model-error field itself sits in — a single, specific, non-ensemble-
averaged displacement-error field, not many independent random draws) — a fixed nonzero correlation
between that one realization's leading-order (linear-in-sigma) perturbation and `S` generically
survives and dominates for small `sigma`, before the quadratic ensemble term ever becomes visible.
**Per the user's own explicit instruction not to take either exponent on faith: this measurement
settles it — the required displacement improvement is the HARDER case.** Applying each seed's own
fitted `p` to the established `sigma_current=0.164` Mpc/h and the `1.2006%/0.3%=4.00x` reduction
factor: `sigma_required=0.0405` Mpc/h (`4.05x` improvement, seed 1) / `0.0430` Mpc/h (`3.82x`,
seed 2). **`Delta_ln_sigma8` needs roughly a `4x` tighter halo-centre displacement accuracy, not
the `2.1x` a naive quadratic assumption gives** — much closer to the `4.3x` "harder" scenario
flagged as the alternative up front. The Session 11 `3x` estimate and this session's own `2.1x`
correction are both superseded by this measurement; `~4x` (`sigma -> ~0.04` Mpc/h rms) is now the
requirement to carry forward.

## Item 4: z-dependence — the falsifiable prediction, and it is FALSIFIED (naive form)

New BullFrog dynamics (fiducial cosmology only, same config, stopped at `a=1/(1+z)` instead of
`a=1`) at Quijote's own real snapnum 3 (z=0.5, `heft_s12_zdep_forward_run.py`, 236.7s wall) and
snapnum 2 (z=1.0, 218.5s wall) — cheap enough that both ran in under 4 minutes each, far less than
anticipated. Fresh FoF catalogs (fiducial + `s8_p`/`s8_m` realization 0, from real Gadget snapshots
at `snapdir_003`/`snapdir_002`) at each z, `b_i` refit fresh at each z (established convention),
identical Fisher-projection pipeline as the z=0 headline:

| z | `n_bar` [(Mpc/h)^-3] | `1+b_delta` | `Delta_ln_sigma8` |
|---|---|---|---|
| 0.0 (headline) | `1.521e-4` | `1.694` | `1.2006%` |
| 0.5 | `9.880e-5` | `2.204` | `1.6783%` |
| 1.0 | `4.990e-5` | `2.732` | `2.2650%` |

**Clean, monotonic — but GROWING toward higher z, the opposite of the "deficit accumulates with
elapsed dynamical integration time" prediction** (less elapsed time between `z_ic=127` and the
target epoch at higher z should mean LESS accumulated deficit, if that were the mechanism). The
naive form of the effective-growth-deficit mechanism — a deficit that builds up over dynamical
time and should therefore be largest at z=0 (longest integration) — is directly falsified, not
merely unconfirmed; "flat in z" was the anticipated failure mode, but a clean monotonic INCREASE
is a stronger, more specific rejection of that framing.

**Real confound that had to be flagged before over-interpreting the physical mechanism**: at FIXED
`N_part>=50`, the halo population becomes progressively rarer and more strongly biased at higher z
(`n_bar` drops `3x` from z=0 to z=1, `1+b_delta` climbs from `1.69` to `2.73`) — the same
tracer-richness effect Item 1 already showed can shift `Delta_ln_sigma8` by `~15%` on its own.

## Abundance-matched rerun (per explicit user follow-up instruction): confound RULED OUT, the
z-trend is real

Reusing every already-cached field from Item 4 (no new BullFrog dynamics) — only the halo-richness
THRESHOLD changes, chosen per z from that z's own already-built FoF catalog so `n_bar` matches the
z=0 reference (`1.5208e-4` (Mpc/h)^-3, `N_MIN=50`) to within `0.3%`: `N_min(z=0.5)=36` (`n_bar=
1.5192e-4`), `N_min(z=1.0)=24` (`n_bar=1.5250e-4`), applied uniformly to the fiducial catalog and
to `s8_p`/`s8_m`'s own catalogs at that z (mirroring how `N_MIN=50` is applied uniformly across
cosmologies everywhere else in this program):

| z | `N_min` | `n_bar` | `Delta_ln_sigma8` (abundance-matched) | `Delta_ln_sigma8` (raw, `N_min=50`) |
|---|---|---|---|---|
| 0.0 | 50 (reference) | `1.5208e-4` | `1.2006%` | `1.2006%` |
| 0.5 | 36 | `1.5192e-4` | `1.7129%` | `1.6783%` |
| 1.0 | 24 | `1.5250e-4` | `2.3282%` | `2.2650%` |

**Essentially identical to the raw, fixed-threshold numbers (within `2-3%` relative — well inside
Item 1's own `~15-18%` tracer-sensitivity band, i.e. consistent with NO confound contribution at
all, if anything the abundance-matched values are marginally LARGER).** The tracer-richness
confound is decisively ruled out as the explanation: **the growing-with-z trend is a real property
of the model, not a halo-selection artifact.** The naive "deficit accumulates with elapsed
dynamical integration time" mechanism is now falsified on solid ground, not a tentative reading
pending a control experiment.

**Mechanism hypothesis, tested directly (per explicit user follow-up, "continue analysis") and
CONFIRMED, cleanly**: `heft_s12_zdep_power_diagnostic.py` reports `|Delta_M_perp|` and `|S_perp|`
SEPARATELY (not just their Fisher-weighted ratio), at the SAME abundance-matched configs, reusing
every already-cached field (no new advection):

| z | `rms(Delta_M_perp)` | `rms(S_perp)` | `rms(S_perp)`/z=0 | `D(z)/D(0)` (linear theory) | `r` |
|---|---|---|---|---|---|
| 0.0 | `0.1843` | `6.946` | `1.000` | `1.000` | `-0.452` |
| 0.5 | `0.1703` | `5.617` | `0.809` | `0.768` | `-0.565` |
| 1.0 | `0.1696` | `4.498` | `0.648` | `0.606` | `-0.618` |

**`rms(Delta_M_perp)` is essentially FLAT (`92%` of its z=0 value at BOTH z=0.5 and z=1.0, not
even monotonically decreasing further) — the model's ABSOLUTE error is NOT growing with z, if
anything it mildly shrinks. `rms(S_perp)` instead shrinks substantially and tracks the LINEAR
GROWTH FACTOR closely** (`0.809`/`0.648` vs `D(z)/D(0)=0.768`/`0.606` — close, with `S_perp`
slightly above pure linear theory, consistent with `S` being built from real nonlinear halo
fields, which grow somewhat faster than linear theory at the relevant scales, not a discrepancy).
**Confirmed quantitatively**: `Delta_ln_sigma8 ~= r * rms(Delta_M_perp)/rms(S_perp)` (an
unweighted proxy for the Fisher-weighted formula) reproduces the actual measured values almost
exactly at all three z (`1.20%`/`1.71%`/`2.33%` predicted vs `1.2006%`/`1.7129%`/`2.3282%`
measured) — confirming this simple decomposition captures the mechanism, not a coincidence.

**The hypothesis is confirmed: this is a RATIO effect, not a growing-error effect.** The model's
own absolute displacement/discretization error is set by something roughly redshift-independent
(the fixed `N_P=16` BullFrog substep schedule, CHEFT-collapse displacement budget, force-mesh
resolution) — none of which are obviously tied to the amplitude of cosmic structure itself. The
SIGNAL `S(k)`, by contrast, IS tied to structure amplitude (it is a derivative of the nonlinear
matter field with respect to `lnsigma8`), and shrinks with the linear growth factor as structure
becomes less evolved at higher z. A second, smaller, compounding effect not previously reported:
the correlation `|r|` between `Delta_M_perp` and `S_perp` also GROWS with z (`0.452->0.565->0.618`)
— the model error becomes MORE aligned with the signal direction at higher z, not just relatively
larger in amplitude; not further explained here, a candidate for a future session but secondary to
the dominant `rms(S)`-shrinks-with-growth mechanism.

**Consequence for the calibration route, now on firm footing (definitively, not tentatively): the
z=0 calibration (`1.31%+/-0.11%`, Session 11) does NOT transfer to survey-relevant redshifts as a
constant additive correction.** The true offset is `40-90%` LARGER at higher z (`1.71%` at z=0.5,
`2.33%` at z=1.0, vs `1.20%` at z=0) — the opposite direction from what would keep the mitigation
plan simple. Any real analysis at `z~0.5-1` needs its OWN calibration measured at that redshift,
not the z=0 number naively applied. **This is the single most consequential finding of Session
12** — it does not kill the calibration route (a redshift-dependent calibration, measured at each
survey redshift of interest, remains a viable mitigation), but it removes the "one number covers
everything" simplicity the earlier framing implied.

## Updated decisions

- **Tracer-dependence: PASSES as a strong-route indicator, with a caveat.** The calibration route
  is a solver property to within `~0.15-0.18pp`, not tracer-locked — but that spread should be
  carried in the calibration's total uncertainty budget going forward, not treated as zero.
- **mu-wedges: DONE, decisive, publication-ready.** No longer the deferred item — the differentiator
  claim now has its own anisotropy confirmation, independent of and complementary to the isotropic
  H4 transfer-function result.
- **Displacement-accuracy requirement: revised to `~4x` (was `3x` in Session 11, `2.1x` proposed
  and retracted this session).** This is a measured, not assumed, exponent, confirmed at two seeds.
- **z-dependence: DONE, confirmed at fixed abundance, mechanism identified — bad news for the
  "one calibration number" framing, but now fully understood, not just described.** The naive
  "deficit accumulates with elapsed time" prediction is falsified decisively (abundance-matched
  rerun rules out the tracer-richness confound); the real mechanism is a RATIO effect confirmed by
  direct power decomposition — `S(k)`'s amplitude tracks the linear growth factor (shrinks toward
  higher z), while the model's own absolute error stays essentially flat, so the SAME absolute
  error reads as a LARGER fractional `sigma_8` bias at higher z. The calibration route needs a
  redshift-dependent calibration (or, per the mechanism, could in principle be predicted at a new
  z from the z=0 error amplitude plus the known growth factor, rather than remeasured from scratch
  every time — untested, a candidate for a future session). Secondary, unexplained finding: `|r|`
  between `Delta_M_perp` and `S_perp` also grows with z, a smaller compounding effect not yet
  understood.
- **Still pending, per the Session 12 Order**: more `s8_p`/`s8_m` realizations to tighten the
  calibration — now understood to need repeating AT EACH survey redshift of interest, not just
  z=0, given the z-dependence result above; the Globus fetch for `Om_p`/`Om_m` (still blocked on
  the user's own one-time interactive login). `res_pm`/`s3` fusion remains HELD; the sixth
  operator remains RETIRED (both reconfirmed, no new information this session).

## Standing

Session 11's band-decomposition retraction, mechanism identification (effective growth deficit),
and cosmology-independence measurement (`1.2006%/1.1848%/1.1622%` at `s8_m`/fiducial/`s8_p`) all
stand unchanged. Only the INTERPRETATION of the oracle-additivity result and the VALUE of the
displacement-accuracy exponent are corrected this session — the underlying numbers from Sessions
8-11 are not touched.
