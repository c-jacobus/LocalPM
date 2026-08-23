# Three-Tier Local Precision Operator — Phase 0 Closure Spec

**Companion to `LOCAL_PRIOR_IMPLEMENTATION.md`.** Supersedes parts of its §2 (see §2 below for
exactly which). Read that document's §0-§1 first for why this work exists and how it interacts with
the non-negotiables; nothing there has changed.

**Scope:** close Phase 0 for the three-tier operator with one joint fit, confirm or falsify the
predictions accumulated over eight rounds of investigation, and price the halo honestly. Then hand
off to Phase 1.

---

## 0. Standing record — what is established, retracted, and open

Carry this table forward verbatim. Several numbers in earlier `RESULTS.md` sections are withdrawn
and must not be quoted.

### Established (survives its own error bar)

| Result | Value | Confirmations |
|---|---|---|
| Anisotropy mechanism: `lambda_disc` spread at fixed `abs(k)` sets an `e1`-only floor | `1.13-1.20%` at `k<=0.3`, degree 120-160 | 4 independent: analytic spread, directional binning (`+6.25e-2` axis vs `-7.47e-2` diagonal), the `0.3-0.6` band floor match (predicted `5.4%`, measured `5.59%`), and the single-level plateau |
| `e2`/`e3` break that floor | `5.59% -> 1.90%` (2.9x) in `0.3<k<=0.6` | 1 clean measurement |
| Degree law `n ~ sqrt(1/eps)*log(1/tol)/2` | single-level needs `p~120-160` | 2 independent derivations (arc-share, branch-point exponent), 1 measurement (plateau onset at 120) |
| Coarsening trade-off: the radial win and the angular loss are the same lever | qualitative, mechanism confirmed | direct measurement (`1.11%` at `dx` vs `24.4%` at `4dx`, same physical band, same degree) |
| One-component cap: axis ray has `e1<=1`, hence `mu>=1/3`; face/body diagonals reach `e1` up to 3 | exact | hand-verified at `abs(k)=0.3`: `e1 = 0.8491 / 1.0864 / 1.1761` |
| Branch point at `s=1`: `1/P` is smooth in `k`, the operator is polynomial in `sin^2(k dx/2)`, and the map has a sqrt branch at Nyquist | algebraic (`~1/n`) convergence there, for any local operator | derivation + the fine level's degree plateau |
| Cubic symmetry: the octahedral group has no `l=2` invariant | mesh-axis residual contributes at `l>=4` | group theory; **caveat**: holds at linear order in the residual only |

### Retracted (do not quote)

| Number | Why |
|---|---|
| `1.93e-3`, `0.19-0.36%` | fitted on a `mu_local`-rescaled sliver; `T_40(-71) ~ 6.5e85` off-band. Valid only as an in-band measurement with out-of-band behaviour undefined |
| `5.49%` (`Q_label=80`) | `cond*eps ~ 0.6` exceeded the reported residual |
| `45%`, `63%` (linear-`B` / mpmath) | absolute-residual objective; `sqrt(1/P)` spans ~300x, so the objective was dominated by high `k` |
| `~22x` and `~7x` halo savings | both pre-measurement estimates, superseded by §7 |

### Valid but measuring the wrong object

`4.767e-3` (three-level combined, hard partition). A hard partition is not an operator — a
polynomial in the invariants at coarse `dx` does not vanish outside its nominal band. The number is
a correct measurement of a construction that will not be deployed.

### Open

Whether a three-tier operator, fit jointly and constrained everywhere it will be evaluated, meets a
graduated error budget. That is what this spec measures.

---

## 1. What is retired — do not rebuild these

Each was tried, each failed for an understood reason. Rebuilding any of them is a regression.

| Retired | Reason |
|---|---|
| `Q = B^T B` / `B^2` parametrization | introduced only to buy positivity and halve dynamic range. Positivity is now LP rows (§4.3); dynamic range is handled by row scaling (§4.2). The square was the source of the `log(B^2)` singularity, the continuation warm-start scheme, and semi-definiteness (`B(k0)=0 => Q(k0)=0 =>` infinite prior variance) |
| Three-stage block-triangular fitting | existed because an L2/multiplicity objective starved the 6-modes-per-shell axis ray. Minimax weights every constraint equally, so the starvation is gone. Freezing stage 1 also forced evaluation at `mu=0.216` where axis data cannot reach — sign-flipping divergence. **Keep the block-triangular structure as a verification check (§6, P4), never as a fitting procedure** |
| Hard band partition + raised-cosine windows + completeness constraint | bands were a heuristic for which level works where; the real requirement is on the sum. Completeness becomes a *derived, verified* property (§6, P11), not an imposed one |
| `mu_local` sub-range rescaling | correct diagnostic, invalid operator |
| Grid-mode sampling | makes coefficients depend on box size (20/41/83 distinct axis points at `RES=256/512/1024`; 414 at production). The symbol relation depends only on `k*dx` |
| IRLS with multiplicity weights; Markov-Lukacs SOS; `scipy.optimize.least_squares` on a nonlinear objective; Stieltjes 3-term recurrence at high degree | superseded by a single LP in an SVD-orthonormalized basis. All four produced their own distinct failure mode |

---

## 2. Corrections to `LOCAL_PRIOR_IMPLEMENTATION.md`

Three of that document's specifications were wrong. They matter here.

### 2.1 §2.5's impulse-response measurement is invalid for this operator

The original text said: apply `R^T Delta_hat R` to a unit impulse and FFT to get the exact symbol.
**That is only valid for a translation-invariant operator, and this one is not.**

Write `R = S H` (`H` a separable symmetric low-pass FIR, translation-invariant on the fine mesh;
`S` decimation by `F`). Then a level's contribution is `L_l = R_l^T Q_l R_l`, whose fine-space matrix
elements are

```
<k' | L_l | k>  =  H(k') * Q_l(k_c) * H(k)   for  k' = k + G,  G a coarse reciprocal lattice vector
```

so `L_l` is invariant under shifts by the *coarse* spacing, not by one fine cell. It has a
well-defined diagonal part and genuine off-diagonal (alias) terms. An impulse-response FFT smears
the aliasing into a fake symbol.

**Correct measurement — pure tones, two quantities per level:**

- **Diagonal transfer** `M_l(k)`: apply `L_l` (with `Q_l = 1`) to `exp(i k.x)`, project onto the same
  mode. Well-defined, and this is the quantity the fit needs.
- **Alias leakage** `A_l(k) = max_G |<k+G|L_l|k>| / |<k|L_l|k>|`, over the `F^3 - 1` nonzero coarse
  reciprocal lattice vectors. Equals `max_G |H(k+G)| / |H(k)|`, i.e. the filter's stopband.

The fine level (`F=1`) has no restriction: `M_fine = 1` exactly, `A_fine = 0`. Only medium and coarse
carry this.

### 2.2 The stopband requirement was understated

§2.6 said "budget 30-40 dB". Alias leakage enters the prior at the same relative order as the
stopband, so **the tightest tolerance sets the requirement: `1e-3` needs >=60 dB, not 30-40 dB.**
Check this before fitting (§6, P1b); if the current half-band cascade does not deliver it, add stages
or lengthen the filters. This is cheap and entirely local.

### 2.3 There are two error budgets, not one, and they add

- **Diagonal:** the fit residual `max |Q_diag^-1 / P_target - 1|`. What every round has measured.
- **Off-diagonal:** alias leakage. Never measured. It does something the diagonal budget cannot
  express: it **breaks statistical homogeneity** at the coarse-cell scale, so the implied field
  variance depends on position modulo `dx_coarse`. For a cosmological prior that is a mesh imprint,
  not just an accuracy loss. Bound it (P1b) and measure it directly on draws (P14).

---

## 3. The new standing rule

Fourth appearance of one failure mode:

| round | symptom |
|---|---|
| 3 | `mu_local` fit on the `k<=0.3` sliver, evaluated over the full BZ -> `T_40(-71) ~ 1e86` |
| 5 | weights concentrated on 2.9% of the range -> weighted Gram sliver |
| 6 | 400 equal-width bins, only ~18 inside the fit band |
| 8 | stage 1 fit on `mu in [1/3,1]`, evaluated at `mu=0.216` -> sign-flipping divergence with degree |

> **A fitted operator must be constrained over the entire domain on which it will be evaluated —
> accurately where required, merely bounded everywhere else.**

Add this to `CLAUDE.md` beside the two existing safeguards. The existing safeguard 2 (assert basis
arguments stay inside the stability interval) is a special case. Implement it as an assertion: for
every fit, verify that every sample point the operator will ever see is either an accuracy row or a
bounding row in the LP.

---

## 4. The fit

### 4.1 The operator

Three tiers, per the configuration already measured (§7 discusses the alternative):

| level | `F` | `dx` | own `k_Nyq` | mesh per chunk |
|---|---|---|---|---|
| fine | 1 | 1.953 | 1.609 | `512^3` |
| medium | 2 | 3.906 | 0.804 | `256^3` |
| coarse | 4 | 7.813 | 0.402 | `128^3` |

Below `k_split = 0.04`: unchanged, the small replicated coarse block of
`LOCAL_PRIOR_IMPLEMENTATION.md` §1.1/§3.1. Out of scope here.

```
Q_diag(k)  =  sum_l  M_l(k) * Q_l( s(k, dx_l) )

Q_l(s)     =  sum_{a+2b+3c <= d_l}  c^(l)_{abc} * e1^a * e2^b * e3^c
e1 = s1+s2+s3,   e2 = s1s2+s1s3+s2s3,   e3 = s1s2s3,   s_i = sin^2(k_i dx_l / 2)
```

**Linear in every level's coefficients simultaneously.** That is the whole reason this is one LP and
not three fits plus a stitching scheme.

Two properties worth internalizing:

- **Halo is set by total `s`-degree `d_l`, independent of how coefficients are distributed among the
  invariants.** At `d=14`, monomials with `a+2b+3c<=14` number **147** versus **15** for `e1`-only.
  Ten times the fitting power, identical communication. Never run `e1`-only except as the §6/P5
  control.
- The isotropic target is representable: `k^2 dx^2/4 = e1 + (e1^2-2e2)/3 + 8(e1^3-3e1e2+3e3)/45 +
  ...` via Newton's identities on `arcsin^2(sqrt(s))`. The `e1`-only restriction is what makes it
  unreachable, not locality.

### 4.2 Sampling — continuum, product form

**Do not sample grid modes. Do not sample a tensor grid in `s` with rejection.** Sample the
`(abs(k), n_hat)` product so radial and angular resolution are controlled independently — they are
the two mechanisms in play:

- **Radial:** ~60 Chebyshev nodes in `s_ref = sin^2(k dx_fine / 2)` across `[k_split, k_Nyq(fine)]`.
  Chebyshev nodes are the optimal abscissas; this is what kills Runge.
- **Angular:** ~100-point quadrature on the octant wedge `n1>=n2>=n3>=0` (cubic symmetry means the
  wedge is the full domain). **Include the axis (1,0,0), face-diagonal (1,1,0)/sqrt2, and
  body-diagonal (1,1,1)/sqrt3 rays as designated quadrature points** — these are the loci where the
  invariants degenerate and where every previously-found worst point sat.

For each `(abs(k), n_hat)`: `k_i = abs(k) * n_i`, then `s_i^(l) = sin^2(k_i dx_l / 2)` per level.
~6000 rows for ~450 coefficients. Compare 20.4M grid points in the round-7 generic stage.

Row scaling: divide each row and its RHS by `target(k) = 1/P_target(k)`, making the objective
relative. This is what the absolute-residual attempt (`45%`) got wrong.

**Train/validate split:** fit on the node set, validate on an independent, denser node set. Keep this
standard for every fit — it is the guard against the exact-interpolation trap that produced the
mpmath confusion, and the one procedural thing the round-8 run got right (`1.398e-4` train vs
`2.094e-4` validate).

### 4.3 The LP

Minimize `t` subject to, for every sample point `k`:

```
accuracy rows (two-sided):    | Q_diag(k)/target(k) - 1 |  <=  t * tol(k)/tol_min
positivity rows:                Q_diag(k)                  >=  eps_pos * target(k)
bounding rows (everywhere):     Q_diag(k)/target(k)         <=  C_max
```

with graduated `tol(k)`: `1e-3` for `k<=0.3`, `1e-2` for `0.3<k<=0.6`, `1e-1` above. `eps_pos ~ 1e-3`,
`C_max ~ 10`. Positivity is now exact and *definite*, not semi-definite.

The bounding rows are §3's standing rule made operational: every point the operator will be evaluated
at appears in the LP, even where accuracy is not required.

Practicalities:

- Solve in an SVD-orthonormalized, column-equilibrated basis so the columns stay conditioned.
  Report `cond` and effective rank beside every residual (the project's own rule).
- `scipy.optimize.linprog` with HiGHS. ~450 variables, ~20k rows. Seconds.
- If the minimax vertex returns large cancelling coefficients, add box bounds on `c` or an L1
  penalty — still an LP.
- **Fitter self-test:** assert the achieved `t` is non-increasing in degree. A nested basis cannot do
  worse with more freedom; if it does, the solve is broken. This assertion fires automatically on the
  degree-200 regression and would have caught three earlier rounds.

### 4.4 Do not band-limit; do not chase the branch point

Keep `P_eff = P_target` as the specification. The graduated tolerance already accommodates the `s=1`
branch point — the fine level's job above `k_Nyq/2` is to be smooth, positive, and known, not
accurate. Justify the loose high-`k` tolerance with the posterior-sensitivity test (§6, P13), not by
declaring a different prior.

The reasoning, stated so it can be checked: the prior's high-`k` fidelity only needs to beat the
forward model's own, and the forward model is already wrong by tens of percent there from `u*cot(u)`
plus CIC aliasing.

---

## 5. Diagnostics to report with every single fit result

Non-negotiable. Every one of these is cheap and each has already caught at least one bug.

1. `max |Q_diag^-1/P_target - 1|` **per band** (`k<=0.3`, `0.3-0.6`, `>0.6`), train and validate.
2. `min` and `max` of `Q_diag(k)` over the **full** Brillouin zone, not the fit band.
3. `cond` and effective numerical rank of the (scaled, equilibrated) design matrix.
4. Achieved LP `t`, solver status, and whether the self-test (non-increasing in degree) passed.
5. The **worst point's full classification**: `k`, `n_hat`, `(e1,e2,e3)`, `s` per level, and which
   locus it sits on (axis / face / generic / band edge / `s=1`).
6. Per-level `max |M_l Q_l| / |Q_diag|` — see P11, catastrophic cancellation check.
7. `log(residual)` versus degree, as a plot. A straight line means geometric convergence and its
   slope measures the effective Bernstein `rho` **empirically**. This replaces predicted magnitudes
   with a measurement, which is the right response to four consecutive failed magnitude forecasts.

---

## 6. Tests: the predictions to confirm or falsify

Each test states its pass criterion **and what a failure means**, so a negative result is
informative rather than just a stop.

### P1 — `M_l(k)` normalization (blocking; do this first)

Measure the diagonal transfer per level by pure tones (§2.1). It is required LP input, and it is the
most likely place for a silent `F^3` normalization error — the thirteenth session already hit exactly
this class of bug (raw FFT coefficients at two resolutions differing by exactly `(192/48)^3 = 64`).

- **Pass:** `M_l(k) -> 1` as `k -> 0` to within `1e-6`; `M_fine = 1` identically; `M_l` decreases
  monotonically toward each level's own Nyquist.
- **Fail:** a constant offset that is a power of `F` is a normalization convention error in `S`/`S^T`.
  Fix before anything else — every downstream number depends on it.

### P1b — alias leakage / stopband (blocking)

Measure `A_l(k) = max_G |<k+G|L_l|k>| / |<k|L_l|k>|` per level.

- **Pass:** `A_l(k) < 1e-3` for `k <= 0.3`, `< 1e-2` for `0.3 < k <= 0.6`. (Equivalently >=60 dB
  stopband in the tight band.)
- **Fail:** add cascade stages or lengthen the half-band filters. Do **not** proceed to the fit with
  leakage above the diagonal tolerance — the two budgets add (§2.3), so a `1e-3` diagonal fit with
  `1e-2` leakage is a `1e-2` operator, and the fit effort is wasted.

### P2 — LP feasibility and conditioning

- **Pass:** solver status 0 (optimal); `cond` of the scaled design matrix `< 1e6`; effective rank
  equals nominal parameter count; `min Q_diag > 0` over the full BZ; no coefficient exceeding
  `~1e3 * typical`.
- **Fail (status 4 / degenerate):** almost certainly a target that is not boundedly achievable at
  some sample point — check the bounding rows and the worst point's classification before assuming
  infeasibility. That is exactly how the round-8 stage-2 failure presented.

### P3 — the headline number

Joint LP, all three levels, `(e1,e2,e3)` basis, degrees swept.

- **Pass:** meets the graduated budget — `<=1e-3` for `k<=0.3`, `<=1e-2` for `0.3-0.6`, `<=1e-1`
  above — on the **validate** sample, at degrees whose halo cost beats the single-level reference
  (§7).
- **Partial (within a few x):** take the off-ramp gate (P13) and go to Phase 1. Report the factor.
- **Fail (order of magnitude off):** report the worst point's classification and the
  log-residual-vs-degree slope. Those two together say whether it is degree-starved, at a
  representability floor, or hitting a locus the basis cannot reach.

Baselines to beat, both on the record: single-level `e1`-only `1.13-1.20%` at `k<=0.3` (degree
120-160), and the hard-partition three-level `4.767e-3` combined.

### P4 — block-triangular consistency (verification, not fitting)

Restrict the joint solution to the axis ray and compare its residual against a standalone pure-`e1`
minimax fit at the same radial degree.

- **Pass:** comparable (within ~2x). The Newton-identity structure guarantees the axis ray sees only
  pure-`e1` terms, so the joint fit's axis behaviour should be reproducible by an `e1`-only fit.
- **Fail:** the joint LP is trading axis accuracy for bulk accuracy in a way minimax should not
  permit. Check the row scaling and that the designated ray points are actually in the sample.

### P5 — anisotropy floor control (fifth confirmation)

Run the identical joint LP restricted to `e1`-only per level.

- **Pass:** plateaus at `~1.1-1.4%` at `k<=0.3`, i.e. reproduces the established floor.
- **Fail:** if `e1`-only now does *better* than `1.1%`, the floor was never a floor and the whole
  anisotropy story needs revisiting. If it does much worse, the LP setup differs from the SVD recipe
  in some way that needs finding before P3 is trusted.

This is the control that makes P3 interpretable. Run it.

### P6 — convergence-rate measurement

Sweep total degree per level; plot `log(residual)` vs degree per band.

- **Report:** the slope, hence the effective `rho`. Geometric convergence is a straight line;
  algebraic (`~1/n`) convergence curves. Expect algebraic behaviour in the `>0.6` band (branch point)
  and geometric below.
- **Use:** this is how the degree requirement gets *measured* instead of estimated. Both prior
  estimates (arc-share, branch-point exponent) agreed on `p~120-200` for single-level and one
  measurement confirmed it; there is no comparable estimate for the three-tier joint fit, so measure
  it rather than predict it.

### P7 — box-size independence (correctness, not accuracy)

Fit once with continuum sampling. Then evaluate the resulting symbol residual on explicit grids at
`RES = 256, 512, 1024` at the **same** `dx`.

- **Pass:** the residual is identical across the three (to sampling resolution), and the coefficients
  do not change at all — they were never fit to a grid.
- **Fail:** something in the pipeline is still touching grid modes. This test exists because
  grid-mode fitting made coefficients `L`-dependent, which is wrong on its face.

### P8 — halo repricing (see §7)

Report measured degrees, resulting halo, and bytes per chunk against the single-level reference.

### P9 — train/validate gap

- **Pass:** validate residual `<= 1.5x` train residual.
- **Fail:** under-sampled — increase node counts. A large gap with a small train residual is the
  exact-interpolation trap.

### P10 — full-grid safeguards

Both permanent safeguards, on every result: full-grid `min`/`max Q_diag`, and the §3 assertion that
every evaluation point is covered by an accuracy or bounding row.

### P11 — catastrophic cancellation across levels

The joint LP may find a solution where levels have large, cancelling contributions. Mathematically
fine, numerically dangerous in the deployed operator.

- **Pass:** `max_k max_l |M_l Q_l| / |Q_diag| < ~3`.
- **Fail:** add an L1 or L-infinity penalty on per-level contribution magnitude to the LP (still an
  LP) and re-solve. Do not deploy a fit that fails this even if P3 passes.

This also **derives** completeness rather than imposing it: if `sum_l M_l Q_l` reproduces the target
with `O(1)` per-level contributions, the band split is doing what windows were supposed to enforce.

### P12 — deployed-operator equivalence (the test that catches implementation bugs)

Build the actual real-space stencil operators from the fitted coefficients. Apply to a random field.
Compare the measured symbol against the fitted symbol.

- **Pass:** agreement to `1e-12` relative on the diagonal.
- **Fail:** a sign, index, axis-ordering, or restriction/prolongation error. This is the class of bug
  that produced the axis-reversal and CIC-reconstruction failures in earlier sessions, and no amount
  of symbol-space fitting can detect it.

Also assert here: `Q` symmetric to `1e-14` (random-vector inner-product test) on the **full** operator
including all three levels, and restriction/prolongation adjoint per stage and end-to-end.

### P13 — the off-ramp gate, quantified

If P3 lands within a few times the budget, replace the L-infinity gate with a defensible alternative
rather than continuing to chase a measure-zero locus (the axis ray is ~6 modes per shell, `~1e-3` of
the mode budget).

- **Mode-weighted percentile** (99th) and **RMS** of `eps(k) = Q_diag^-1/P_target - 1`.
- **`l=2` projection per shell:** must be zero to machine precision. This is a *code correctness*
  check — the octahedral group has no `l=2` invariant, so a nonzero value means the residual
  computation is wrong.
- **`l=4` (Kubic harmonic `K_4`) amplitude per shell:** the physical number. Compare against the
  survey's hexadecapole error budget.
- **Caveat to state, not bury:** the no-`l=2` result holds at linear order in the residual. Nonlinear
  mode coupling through the forward model can generate a quadrupole at second order in `eps`. If
  `eps` is at the percent level in the tight band this is `~1e-4` and irrelevant; if the off-ramp is
  taken with `eps` at several percent, estimate it.
- **Posterior-sensitivity test** (the justification for the loose high-`k` tolerance): at `64^3`,
  inject a smooth `2%` `P_eff` error above `k=0.3` into the FFT-diagonal prior and measure the bias
  on recovered IC power at `k<0.1`. Below MC error means the tolerance is earned and quotable as the
  prior's systematic, exactly as `u*cot(u)` is quoted for the force.

### P14 — statistical homogeneity (new; the off-diagonal budget)

Alias leakage makes `Q` non-translation-invariant at fine-cell resolution, so the implied field
statistics can depend on position modulo `dx_coarse`. For a cosmological prior that is a mesh imprint.

- Draw ~100 realizations at a small resolution. Bin cells by their position **within a coarse cell**
  (`F^3` classes). Compare per-class variance.
- **Pass:** class-to-class variance spread consistent with sampling noise (`sqrt(2/N)`).
- **Fail:** P1b's stopband is insufficient in practice regardless of what the symbol-space bound
  said. Add cascade stages.

This test has never been run in any form and it measures an error the diagonal budget structurally
cannot express.

---

## 7. Halo repricing

The round-6 `582 MB` / `755 MB` numbers were taken with `d_radial` pushed to 80-120 chasing floors
that degree cannot fix; the round-7 `110 MB` estimate assumed fixes whose effect is unmeasured. Both
are provisional. Reprice from the measurement.

Formula, per level: halo `= d_l` cells at that level's own resolution; chunk face `A_l = 512/F_l`
cells; bytes `= 6 * A_l^2 * d_l * 4` (float32) exchanged per gradient evaluation.

| level | `A_l` | bytes per unit degree |
|---|---|---|
| fine | 512 | 6.29 MB |
| medium | 256 | 1.57 MB |
| coarse | 128 | 0.39 MB |

**Reference to beat:** single-level `e1`-only at degree 120 = `755 MB`/chunk, which itself never met
`1e-3`.

Report the total against that, plus the cascade restriction cost (~34 MB in 5 rounds, per
`LOCAL_PRIOR_IMPLEMENTATION.md` §2.7 — recompute for 4 stages if `F=4` is the deepest level) and the
`16.4 MB` allreduce for the sub-`k_split` block.

**Note the asymmetry the table makes obvious:** degree is ~16x cheaper at the coarse level than the
fine one. So the LP should be *allowed* to spend degree where it is cheap — consider per-level degree
caps reflecting the byte cost rather than a uniform degree, and report the cost-optimal allocation
found. That is a small change to the sweep and it is the actual optimization the three-tier
architecture exists to enable.

**Alternative tier configuration, if `F in {1,2,4}` does not reach the budget:** `F in {1,4,16}`
gives each level a wider `lambda` range per unit degree (`eps = 1/16` per factor-4 step vs `1/4` per
factor-2 step), which the `sqrt(1/eps)` law says cuts degree per level further. It also worsens each
level's anisotropy exposure (the coarsening trade-off — the radial win and the angular loss are the
same lever), which the `(e1,e2,e3)` basis is there to absorb. Try it as a second configuration if the
first falls short; do not assume either way.

---

## 8. Decision rule

Run P1, P1b first — they are blocking and cheap. Then P2, P3, P5, P9, P10, P11 as one sweep. Then
P4, P6, P7, P8.

- **P3 passes the graduated budget, P11 and P14 clean:** Phase 0 closes. Fit the production
  coefficients, freeze them, promote the fitter and its diagnostics into `tests/`, and start Phase 1
  (§4 of `LOCAL_PRIOR_IMPLEMENTATION.md`).
- **P3 within a few x:** take P13's gate, record the factor and the `l=4` amplitude, and start
  Phase 1 anyway. The fine level already works, all mechanisms are identified and quantified, and
  `T7` plus the dynamical tests are now more informative per hour than further symbol-fit refinement.
- **P3 an order of magnitude off, with P5 confirming the `e1` floor and P6 showing algebraic
  convergence in the tight band:** that is a genuine representability result for local operators of
  this form. Report it as such — it is a publishable negative and it redirects the design toward the
  `F in {1,4,16}` configuration or a fourth tier, not toward more fitting.
- **Any of P1, P1b, P7, P12 fails:** stop and fix. Those are correctness, not accuracy, and every
  accuracy number downstream of a broken one is meaningless.

---

## 9. What to write up

Per phase, in this repo's established style. Specifically:

- The measured `M_l(k)` and `A_l(k)` curves, with any normalization surprise.
- The P3 table, per band, train and validate, with `cond`/rank beside every number.
- The log-residual-vs-degree plot and the extracted effective `rho` per band.
- The P5 control result — whether the `e1` floor reproduced.
- The halo repricing against `755 MB`, including the cost-optimal per-level degree allocation.
- P11 and P14 results, since both measure things no previous round measured at all.
- Whichever gate was ultimately used (graduated L-infinity or P13's percentile + `l=4`), with the
  justification, so the prior's error budget is quotable downstream.

Update `CLAUDE.md` with: §3's standing rule; the corrected stopband requirement (>=60 dB, not 30-40);
the two-budget framing (diagonal fit residual **and** alias leakage); the retirement list in §1 so
nothing here gets rebuilt; and the four established results in §0 with their confirmation counts.

**On the eight rounds that produced this spec:** most of the retractions traced to specification
errors in the brief, not to execution errors in the implementation. The durable outputs are the four
established mechanisms in §0 and the conditioning discipline that caught five separate fitter bugs.
Both belong in `CLAUDE.md` regardless of where the residual finally lands, because they generalize
well beyond this operator.
