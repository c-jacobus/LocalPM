# LAGRANGIAN_HALO_SURROGATE.md — v3

**Date:** 2026-09-16. **Supersedes v1 and v2 in full**; keep both in the repo marked retired.
**Audience:** the Claude Code agent that owns the project. Self-contained. Read §0 before code.

**Program.** A local-stencil, fully differentiable collapse model that turns the Lagrangian
initial field into a small set of *scale-space collapse operators*. These are appended to the
HEFT basis and their coefficients are profiled by the same least-squares solve HEFT already
uses. No halo finder, no catalog, no root-find, no discrete event in the gradient path.

**The construction in one line.** Each Lagrangian site carries a smooth probability `p_ℓ(q)`
of *first* collapsing at each level `ℓ` of a fixed mass ladder; each level deposits its own
field at a gate-weighted centroid; everything downstream is linear in those fields.

**Relationship to other documents.** Extends `PHASE_INFERENCE.md` and resolves its §9
production blocker (no membership information is needed anywhere). Reuses the
deformation-tensor machinery of `DIFFERENTIABLE_HALO_COLLAPSE.md`. Uses the metric set of
`HEFT_FORWARD_MODEL.md` v2 §5.4 unchanged as the scoring instrument. HEFT is the incumbent and
every gate is stated relative to it. The integration point is
`PHASE_INFERENCE.md` §5.4.2: the composite becomes `n_g = Σ_ℓ b_ℓ O_ℓ + Σ_i b_i O_i^HEFT`, and
`P_n` must be re-measured for the new forward model.

---

## 0. Instructions to the implementing agent

1. **This document was written without repository access.** Every baseline in §6 is quoted.
   Stage B0 re-measures them on the current pipeline and freezes them. **No gate may be
   evaluated against a quoted number, only against the frozen B0 table.**
2. **Verify before building.** Answers go at the top of the first results file:
   - Exact definitions of `T_i(k)`, `r_i(k)`, `P_n(k)` in `HEFT_FORWARD_MODEL.md` v2 §5.4, and
     the HEFT fit convention (scalar or k-dependent, k-range, weighting).
   - Whether FoF *membership* (particle IDs per halo) exists for the Quijote seeds in use.
     v1's CHEFT collapse implies yes. S1 depends on it.
   - Whether `ψ_1LPT` was generated with continuum `k` or finite-difference-consistent
     discrete `k`. This decides how S0.4 is posed.
   - How line-of-sight velocities enter the current RSD pipeline.
   - The mesh and deposit kernel used for the HEFT operator fields.
3. **Conventions carry over:** float64 asserted at import; every test returns the measured
   quantity plus pass/fail; every metric's analytic limit checked first; aggregate before
   ratioing; invariants never eigenvalues; provenance metadata on every result.
4. **Pre-registration.** Thresholds here are fixed before measurement. If one is badly posed,
   amend this document with the reason *before* re-running, and keep the old result.
5. **No tuning to outcomes.** Every constant in §3 is measured from an independent quantity
   (C1, C2) or taken from the literature. The only fitted quantities are linear coefficients,
   fit exactly as HEFT's are, plus the `CAL` barrier under cross-fit.
6. **Stop conditions.** If B0 cannot reproduce the §6 quoted HEFT baselines within 20%, stop
   and report. If S2b fails on all targets, stop and take the §12 off-ramp; do not build S4–S5.

---

## 1. Motivation

- **k-reach.** HEFT stops at `k ≈ 0.6 h/Mpc` real space, `≈ 0.4` redshift space, because a
  polynomial in the Lagrangian environment cannot represent a collapsed object. The ceiling is
  tracer physics, not dynamics, so further solver accuracy does not move it. Collapse operators
  can.
- **Tracer access.** Phase reconstruction is shot-noise limited; `r_W` roughly doubles across
  the band for a tenfold increase in tracer density. §3.7 puts ELG-mass hosts in scope at 512³
  by analytic marginalization, so this is addressed by the design rather than deferred.
- **FoG in production.** A per-level `σ_v(M_ℓ)` gives a differentiable, mass-dependent FoG
  kernel, so the velocity-advection advantage survives into an analysis where FoG is present
  in the data rather than deleted by a truth-catalog collapse.
- **Architecture.** Local stencils only, on the existing chunked non-periodic layout. The one
  non-local step is IC generation, already paid.

**Foundation (from v1 §2, retained).** The proto-halo patch of a `10^13` halo is 3 Mpc/h
across — `k ≈ 0.33 h/Mpc`, a fifth of Nyquist — and so is well resolved in the initial
conditions even though the halo cannot form in a PM with 0.78 Mpc/h softening. Predict collapse
where it is resolved.

**Caveat on the noise argument.** "Further forward-model accuracy buys nothing" holds at
`1/n̄ = 6575`, where `P_n = 43` is 0.65% of the floor. At the tenfold density this program
targets, the same `P_n` is 6.5% of the floor. S2 and S7 report the noise budget at both
densities.

---

## 2. Prohibitions (each one is a mistake already made)

These are not style preferences. Each was implemented or proposed and found broken.

| Do not | Why |
|---|---|
| Solve for a threshold-crossing scale `R_c(q)` | `F(q,R)` is **not monotone in `R`**. Roots are born and annihilated in pairs as phases move; at a tangency `∂F/∂R = 0` the implicit-function gradient diverges and `R_c` jumps at full weight. Use per-level gates and a survival product (§3.3). |
| Prefer a root-find to a soft-argmax for smoothness | Reversed. A soft-argmax is C^∞ in the level values; the *root* is the non-smooth object. |
| Deposit at `q + Ψ_ℓ(q)` and call it a patch average | The smoothing is centred on `q`, not the patch centre. To first order the offset is `(I + ∂Ψ_ℓ/∂q)(q − q_c)`, and in 1LPT at collapse that factor is ≈ 0.44 for a spherical patch (Appendix A.3). The offset is inherited, not removed. Use §3.5. |
| Treat `m_p/M(q)` as an exact deduplication identity | Requires every patch point to carry the patch mass. Per-particle excursion-set labels are known to be poor (White 1996; Sheth, Mo & Tormen 2001): only near-centre points first-cross at the patch scale. Deduplication is a **diagnostic** (S3.3), not an identity. Level amplitudes are linear coefficients. |
| Use a `R_min` clamp | A point just under threshold has no crossing, sits at the clamp, and deposits spurious weight into the lowest bin. `M_ℓ` are fixed constants; no clamp exists. |
| Build `e, p` "from the invariants" | `e² − p² = (λ1−λ2)(λ2−λ3)/δ²` requires eigenvalue *ordering* and is not a symmetric function. Use `s² = (2/3)(I1² − 3 I2)`, which is (Appendix A.4). SMT accuracy comes from the scale-dependent barrier `B(S)`, not local `e, p`. |
| Take massive objects "from the dynamical field" above `1e14` | Identifying them is a halo finder in the gradient path, banned by §13. Extend the ladder instead (§3.1). |
| Assume the HOD parameters must be sampled | Only if level amplitudes are tied to a parametric HOD. One linear coefficient per level profiles with the HEFT coefficients. A parametric HOD is an optional *prior* on `b_ℓ`. |
| Set masses from `M = (2π)^{3/2} ρ̄ R_G³` with `σ_G = dx√(n/2)` | At `n ≤ 2` the kernel is narrower than a cell and level variance is set by the grid cutoff, not the filter. Use variance matching (§3.2). |
| Claim halo exclusion comes for free | Lagrangian non-overlap is not Eulerian exclusion, and sub-Poisson noise is a likelihood property. Claim withdrawn; only the S2 residual power is asserted. |
| Frame this as replace-or-supplement | False dichotomy. HEFT operators stay in the basis; S2 measures what collapse operators *add*. |

---

## 3. Model definition

Notation: `q` a Lagrangian lattice site; `dx = 1.953 Mpc/h` at 512³ in 1 Gpc/h;
`ρ̄ = 8.81e10 M_⊙/h per (Mpc/h)³`; `m_p = ρ̄ dx³ = 6.56e11`. `δ_L` is the linear density at the
target redshift in the project's growth convention. `ψ` is the 1LPT displacement, `Ψ` the PM
displacement. `[f]_ℓ` means "`f` smoothed to level `ℓ`".

### 3.1 The ladder

Ascending cascade: level `ℓ` from level `ℓ−1` by `m` separable passes of `[a, 1−2a, a]`. One
pass adds variance `2a·dx²` per axis. **Constraint `a ≤ 1/4`**, so the Fourier response
`1 − 4a sin²(k dx/2)` stays non-negative. Cumulative variance is the sum of increments.

Target spacing: factor 1.6 in mass (1.170 in `σ`). After level 8 the cumulative `σ` exceeds two
fine cells; **decimate by 2** (plain subsampling, adds no variance) and continue on 256³. At
`σ = 2` fine cells the Gaussian response at the new Nyquist is `exp(−π²/2) ≈ 0.007`.

Regenerate by script; do not hard-code. Nominal masses are for orientation only — the labels
used come from §3.2.

| level | `σ_ℓ` (Mpc/h) | `σ_ℓ/dx` | passes × `a` | grid | nominal `M` |
|---|---|---|---|---|---|
| −2 | 0.863 | 0.442 | 1 × 0.0977 | 512³ | 8.9e11 |
| −1 | 1.010 | 0.517 | 1 × 0.0360 | 512³ | 1.4e12 |
| 0 | 1.181 | 0.605 | 1 × 0.0492 | 512³ | 2.3e12 |
| 1 | 1.381 | 0.707 | 1 × 0.0673 | 512³ | 3.7e12 |
| 2 | 1.615 | 0.827 | 1 × 0.0920 | 512³ | 5.9e12 |
| 3 | 1.889 | 0.967 | 1 × 0.1259 | 512³ | 9.4e12 |
| 4 | 2.210 | 1.131 | 1 × 0.1722 | 512³ | 1.5e13 |
| 5 | 2.584 | 1.323 | 1 × 0.2355 | 512³ | 2.4e13 |
| 6 | 3.023 | 1.548 | 2 × 0.1611 | 512³ | 3.8e13 |
| 7 | 3.535 | 1.810 | 2 × 0.2204 | 512³ | 6.1e13 |
| 8 | 4.135 | 2.117 | 3 × 0.2010 | 512³ | 9.8e13 |
| 9 | 4.837 | 2.476 | 1 × 0.2062 | 256³ | 1.6e14 |
| 10 | 5.657 | 2.897 | 2 × 0.1411 | 256³ | 2.5e14 |
| 11 | 6.616 | 3.388 | 2 × 0.1930 | 256³ | 4.0e14 |
| 12 | 7.739 | 3.962 | 3 × 0.1760 | 256³ | 6.4e14 |
| 13 | 9.051 | 4.634 | 3 × 0.2408 | 256³ | 1.0e15 |

Levels −2 to 0 are **sub-grid**, inactive until S4. Levels 1–3 are **marginal**, reported
separately in every table. **Levels 4–13 are the v3 core and cover LRG hosts completely.**

Stencil reach: 15 fine cells through level 8; 37 fine-cell equivalents through 13, of which 22
live on the coarse grid and can use a coarse chunk buffer. The §3.5 centroid smoothing adds the
same again per level. Report the realized buffer.

Three distinct cascades, and they are not interchangeable:
- **Stage A barrier** needs `δ_L` only. One scalar field.
- **Stage B with local shear** needs `ψ` (3 components) so `F_ij = ∂ψ_i/∂q_j` can be differenced
  per level. `I1 = tr F = −δ_L`.
- **The deposit** needs a separate cascade on `Ψ` (3 components). v1 conflated this with the
  `ψ` cascade. Both are required.

### 3.2 Mass labels by variance matching

```
S_res,ℓ   = Var[ δ_ℓ ] measured on the grid (cross-check against the analytic sum over grid
                       modes with the exact discrete transfer function)
S_unres,ℓ = ∫_{outside grid Nyquist cube} P_lin(k) exp(−k² σ_ℓ²) d³k/(2π)³
S_ℓ       = S_res,ℓ + S_unres,ℓ
M_ℓ       = mass at which the top-hat linear variance σ²_TH(M) equals S_ℓ
```

This matches the top-hat convention the FoF mass-function fits use, absorbs the grid cutoff at
the bottom of the ladder, and assumes nothing Gaussian about the kernel. `M_ℓ` depends on
cosmology through `P_lin`, by design. **Hold `σ_ℓ` fixed in Mpc/h across resolution changes.**

### 3.3 Gates and first-crossing probabilities

```
z_ℓ(q) = ( δ_ℓ(q) − B_ℓ ) / τ_ℓ
g_ℓ(q) = Φ( z_ℓ(q) )                              probit gate
p_ℓ(q) = g_ℓ(q) · Π_{ℓ' > ℓ} ( 1 − g_ℓ'(q) )      first crossing at level ℓ
τ_ℓ²   = σ_B² + S_unres,ℓ
```

The product runs over all *coarser* levels: the excursion-set walk from large scales down.
`Σ_ℓ p_ℓ = 1 − Π_ℓ(1 − g_ℓ) ≤ 1` identically.

- **`σ_B` is measured, not tuned** (C1). Literature values for the diffusing barrier (Maggiore
  & Riotto 2010; Corasaniti & Achitouv 2011) and proto-halo overdensity scatter (Robertson et
  al. 2009) are of order 0.2–0.3 in units of `δ_c`. A probit of this width is the physical
  crossing probability.
- `S_unres,ℓ` is negligible for core levels and dominant for sub-grid levels; the same formula
  is used throughout.
- **Known approximation, with a predicted signature.** The product treats the *stochastic* part
  of successive levels as independent. The deterministic correlation between adjacent levels is
  fully captured, since `g_ℓ` uses the actual `δ_ℓ`. Independence understates survival through
  coarse levels, which shifts weight toward coarse crossings, so the expected bias is **toward
  higher masses**. If S3.1 shows the untuned SMT mass function over-predicting the massive end,
  that is the signature; `CAL` absorbs it at leading order. S4.1 tests the field-level effect.
- **Numerics.** Accumulate `log(1 − g_ℓ) = log Φ(−z_ℓ)` via `jax.scipy.special.log_ndtr`. Never
  form `1 − g` directly.
- **Streaming.** The cascade runs fine→coarse but the product needs coarser levels first. Pass 1
  accumulates `T(q) = Σ_ℓ log(1−g_ℓ)` per grid resolution. Pass 2 rebuilds the cascade with a
  running partial sum `A_ℓ`, giving `log Π_{ℓ'>ℓ}(1−g_ℓ') = T − A_ℓ`. Prolong coarse-grid gates
  to the fine grid with a C¹ (quadratic or cubic B-spline) prolongation.

### 3.4 Barrier

Three configurations, all per-level constants:

```
SC  : B_ℓ = δ_c = 1.686
SMT : B_ℓ = √a δ_c [ 1 + β ( S_ℓ / (a δ_c²) )^γ ],  (a, β, γ) = (0.707, 0.485, 0.615)
CAL : B_ℓ free, smooth and monotone in ℓ, fit to the FoF mass function on seed A only
```

Verify the SMT form and constants against Sheth & Tormen (2002) eq. 2 before use. Cosmology
dependence enters through `S_ℓ(θ)` — the standard universality assumption.

Optional local-shear term, **only if S3 triggers it**, and requiring an amendment:

```
s_ℓ²(q) = (2/3)( I1² − 3 I2 ) = Σ_i (λ_i − λ̄)²      a true symmetric invariant
z_ℓ(q)  = ( δ_ℓ − B_ℓ − κ s_ℓ²/δ_c ) / τ_ℓ
```

Polynomial in the invariants, no division by `δ`, no eigen-solve.

### 3.5 Deposit position: gate-weighted mean-shift centroid

Points with appreciable `p_ℓ` form a compact *core* around each proto-halo centre. The smooth,
catalog-free estimate of that centre is one mean-shift step using the level's own kernel with
`p_ℓ` itself as the weight:

```
c_ℓ(q)  = [ p_ℓ ]_ℓ (q)                        p_ℓ smoothed with the level-ℓ kernel
Δq_ℓ(q) = σ_ℓ² ∇c_ℓ(q) / ( c_ℓ(q) + ε_c )      central-difference gradient
G_ℓ(q)  = ∂Ψ_ℓ/∂q                              3×3 central difference of smoothed PM Ψ
x_ℓ(q)  = q + Ψ_ℓ(q) + ( I + G_ℓ(q) ) Δq_ℓ(q)
```

- For an isolated core of per-axis variance `s²` the step covers `σ_ℓ²/(σ_ℓ² + s²)` of the
  distance to the centre — exact for a compact core, ≈ 0.67 for a core filling the top-hat
  patch. Step gain fixed at 1; a second iteration is a listed variant (V-x2), not baseline.
- A mean-shift step is a convex combination of neighbour positions, so `|Δq_ℓ|` is bounded by
  the kernel support. `p_ℓ > 0` implies `c_ℓ > 0`, so `p_ℓ·Δq_ℓ` is always finite. `ε_c` exists
  only to make the `0/0` case at `p_ℓ = 0` safe under autodiff — use the double-`where` pattern.
- `(I + G_ℓ)` transports the Lagrangian shift to Eulerian space at first order. This is the same
  Jacobian that caused v1's inherited offset, now applied to the *correction*.
- `σ_ℓ² ∇[·]_ℓ` is the kernel's first moment exactly for a Gaussian, to a few percent for the
  three-tap cascade once more than two passes have accumulated (Appendix A.2). Covered by S1.
- **Do not use `1 + δ_ℓ` as the mean-shift weight.** For a field smoothed at `σ_ℓ` that step
  covers only 10–30% of the offset.
- Cost: one extra scalar cascade per level to form `c_ℓ`, roughly doubling the surrogate's
  stencil traffic. Accept for v3; optimize after S2.

For redshift space, cascade the line-of-sight velocity used by the existing RSD pipeline to get
`v_ℓ`, and add `v_ℓ,∥/(aH)` to `x_ℓ`.

### 3.6 Operators, coefficients, FoG

```
O_ℓ(x) = Σ_q  p_ℓ(q) · K_ℓ( x − x_ℓ(q) )
n_g(x) = Σ_ℓ b_ℓ O_ℓ(x)  +  Σ_i b_i O_i^HEFT(x)
```

- `K_ℓ` in real space is the project's existing C¹ deposit kernel on the existing operator mesh.
  In redshift space it is that kernel convolved along the line of sight with a Gaussian of width
  `σ_v(M_ℓ)/(aH)`, applied by 3- or 5-node Gauss–Hermite quadrature. `σ_v(M)` is the Evrard et
  al. (2008) virial scaling with one global multiplier `α_v`, fixed at 1 until S5.
- **All `b_ℓ` and `b_i` are profiled together by the existing HEFT least-squares solve, with the
  same fit convention, k-range and weighting.** Never give a collapse operator more freedom per
  operator than a HEFT operator gets.
- Adjacent levels are strongly correlated. Add a second-difference smoothness penalty on `b_ℓ`
  versus `ℓ` to the normal equations, strength set by the condition number (target `< 1e8`), and
  record it.
- Interpretation: with exact deduplication `b_ℓ = N_gal(M_ℓ)·m_p/M_ℓ`, a nonparametric HOD in
  mass bins. The ratio `b_ℓ/(m_p/M_ℓ)` against a halo-count target is the **effective
  occupation**, reported as a diagnostic (S3.3). A parametric HOD, when the parked σ₈ program
  wants one, becomes a prior on `b_ℓ`.
- Memory: up to 16 operator meshes. If that binds, merge levels into bands of two *after*
  computing `p_ℓ` and `x_ℓ` per level, and record the banding.

### 3.7 Sub-grid levels (inactive until S4)

Levels −2 to 0 use exactly the machinery above. Their gates are wide because `S_unres,ℓ` is
large, so `p_ℓ(q)` is the probability, *given the resolved field*, that the cell hosts a first
crossing at that mass (Appendix A.5). `O_ℓ` is then a Poisson-mean field for ELG-mass hosts. No
new modes are inferred and nothing runs at 1024³.

### 3.8 Smoothness audit

| link | smoothness |
|---|---|
| PM `Ψ` | smooth (adjoint exists) |
| three-tap cascades, decimation, B-spline prolongation | linear |
| `δ_ℓ`, `F_ij`, `G_ℓ`, `∇c_ℓ` stencils | linear |
| `I1, I2`, `s²` | polynomial |
| probit gate, log-survival sum, `p_ℓ` | C^∞ |
| `Δq_ℓ` with `ε_c` guard, `x_ℓ` | C^∞ in the fields |
| deposit kernel | C¹ |
| Gauss–Hermite FoG | smooth |
| least-squares profiling | smooth while the normal matrix is well conditioned |

**C¹ end to end, limited only by the deposit kernel.** S6 tests this rather than asserting it.

---

## 4. Cost and memory (estimate, then measure and report)

- Cascades: `δ_L` (1 field, or `ψ` with 3), `Ψ` (3), `v_∥` (1 in redshift space), plus one
  scalar `c_ℓ` cascade per level. Two streaming passes. Levels 9–13 cost one eighth per sweep.
- Peak resident on the Lagrangian side under ~8 GB float32-equivalent at 512³: cascade state,
  `T`, `A_ℓ`, `p_ℓ`, `c_ℓ`, `Δq_ℓ`, scratch. Operator meshes are extra.
- Reverse mode: smoothing passes are self-adjoint, so they need no stored activations.
  Rematerialize the per-level nonlinearities (`jax.checkpoint` per level). **Report backward
  memory and time separately**; v1 reported forward only.
- **Gate (S6.4):** surrogate forward+backward adds ≤ 50% to the wall-clock of the current
  forward+backward model.

---

## 5. Data, seeds, targets

- **Reference:** Quijote fiducial, 512³ in 1 Gpc/h, FoF catalogs, the two seeds already used for
  the velocity-advection result — **seed A** and **seed B**. The surrogate's Lagrangian lattice
  coincides with the Quijote particle lattice.
- **Targets**, each as a number-density field and a mass-weighted field, on the HEFT mesh:
  `T13` (`1e13 ≤ M < 1e14`), `T14` (`M ≥ 1e14`), `T_all` (`M ≥ 1e13`), and `T_HEFT` (whatever
  target the `HEFT_RESULTS.md` baseline used, exactly).
- **Cross-fitting rule.** Linear coefficients and any `CAL` barrier are fit on one seed and
  evaluated on the other, both directions reported. The seed-to-seed difference is the error bar
  used in every gate, written `Δ_seed`.
- **Inverse-crime rule.** No test may score the surrogate against data generated by the
  surrogate.
- S4/S5 additionally use the AbacusSummit DESI mocks named in `PHASE_INFERENCE.md`, and a
  1024³-particle simulation with matched large-scale phases if one exists. Check whether the
  Quijote high-resolution set shares seeds; if not, S4.1 alone carries S4.

---

## 6. Quoted baselines (to be re-measured and frozen in B0)

| quantity | quoted | source |
|---|---|---|
| HEFT k-reach, real / redshift space | 0.6 / 0.4 h/Mpc | v1 §1.1 |
| Hyppm displacement `\|1−T\|` / `1−r` | 0.03 / 0.007 | Sessions 4–11 |
| forward-model noise `P_n` | 43 (Mpc/h)³, `P_n/(1/n̄) < 0.01` | `PHASE_INFERENCE.md` §1.2 |
| shot noise, current tracer | `1/n̄ = 6575` | same |
| `P_sig` at k = 0.27 / 0.40 / 0.62 | 3300 / 1400 / 380 | same |
| `r_W` at those k, `1/n̄ = 6575` | 0.58 / 0.42 / 0.23 | same |
| `r_W` at those k, `1/n̄ = 658` | 0.91 / 0.82 / 0.60 | same |
| `P_target(k=0.62)` | 4804, below `1/n̄` | v1 §6.2 |
| COM accuracy with FoF-membership collapse | 0.164 Mpc/h | v1 §6.3 |
| PINOCCHIO positions / masses / mass function | 1–2 Mpc/h; 20–40%; 10% above 30–50 particles | v1 §8 |
| velocity advection vs Zel'dovich | 3× less decorrelation, two seeds | v1 §1.3 |
| forward-model wall-clock | 46 s current, 0.8 s fused | v1 §4.3 |
| PM softening | 0.78 Mpc/h | v1 §1.2 |

---

## 7. B0 — freeze the HEFT baseline (blocking)

Using the *current* pipeline and the *exact* scoring code that will later score the surrogate,
for seeds A and B, targets `T_HEFT`, `T13`, `T14`, `T_all`, real space:

- `T(k)`, `1 − r(k)`, and residual power `P_err(k) = ⟨|δ_target − δ_model|²⟩`, in the project's
  k-bins from the fundamental to `k = 1.0`.
- Cross-fit and self-fit. The difference is the **HEFT overfitting floor**.
- `k_reach^HEFT`: apply whatever criterion `HEFT_FORWARD_MODEL.md` uses. If none is written
  down, define it as the largest `k` at which `1 − r²(k)` of the cross-fit model stays below its
  own value at `k = 0.6`, and record that definition.
- The same in redshift space, for S5.

**Gate B0:** reproduces the §6 quoted values for `T_HEFT` within 20%; otherwise stop and report.
Output `BASELINE_HEFT.json`. **All later gates read from it.**

---

## 8. C — calibration measurements (no tuning to outcomes)

**C1 — barrier scatter.** For each FoF halo with ≥ 30 members, compute the Lagrangian centre of
mass of its members, find the level `ℓ*` whose `M_ℓ` is nearest the halo mass, and record
`δ_ℓ*` there. Report mean and standard deviation per mass bin, seed A. `σ_B` is the pooled
standard deviation. Report the mean against the SC and SMT barriers. **Sanity range: `σ_B`
between 0.15 and 0.6**; outside it, stop and investigate.

**C2 — level variances.** `S_res,ℓ` measured against the analytic grid-mode sum with the exact
discrete transfer function. **Gate: 1% per level.** Then tabulate `S_unres,ℓ`, `S_ℓ`, `M_ℓ`.

---

## 9. S0 — integrity gates (blocking)

**S0.1 cascade variance.** Realized second moment of each level's impulse response against the
sum of `2a dx²` increments. **Gate 1e-10 relative** — an exact identity for the kernel.

**S0.2 commutation.** `F_ij` smooth-then-difference versus difference-then-smooth.
**Gate `< 1e-12`**, float64.

**S0.3 translation covariance.** Shift the ICs by a non-integer number of cells **by phase
rotation in the IC generator**, not by grid interpolation. Compare `Σ_q p_ℓ` per level and the
power spectrum of each `O_ℓ`. **Gate 0.1% for levels ≤ 8; 1% for decimated levels 9–13.** The
looser bound is decimation's known price; if it fails, move the decimation point one level
later and re-test.

**S0.4 trace identity.** `tr F_ℓ = −δ_ℓ` at every level. If `ψ` used finite-difference-consistent
discrete `k`: **gate `< 1e-10`, asserted at runtime.** If continuum `k`, the identity cannot hold
to that precision — instead gate the Fourier-space ratio against the known stencil response
`sin(k dx)/(k dx)` per axis to `1e-10`, and record which case applies.

**S0.5 structural.** No eigendecomposition, no root-find, no argmax/argmin/sort in the
differentiated path. Assert over the traced jaxpr.

**S0.6 probability closure.** `Σ_ℓ p_ℓ + Π_ℓ(1−g_ℓ) = 1` pointwise, **gate 1e-12**, and
`0 ≤ p_ℓ ≤ 1` everywhere.

**S0.7 hard-gate limit.** As `τ → 0` with the SC barrier, `Σ_q p_ℓ m_p/M_ℓ` must converge to the
hard first-crossing count from direct thresholding of the same cascade. **Gate 1% at `τ = 0.01`.**
This is the analytic limit of the gate construction.

**S0.8 centroid on a synthetic blob.** Set `p_ℓ` by hand to a compact Gaussian blob of known
centre and per-axis variance `s²`, with `Ψ = 0`. Deposited positions must contract toward the
centre by `s²/(σ_ℓ² + s²)`. **Gate 5% on the contraction factor** for `s/σ_ℓ ∈ {0.25, 0.5, 1.0}`.
Then add a uniform strain `Ψ = A q` and verify `(I + G)` transport. **Gate 1e-6**, since first
order is exact for a linear map.

**S0.9 collapsed-mass fraction.** `Σ_q Σ_ℓ p_ℓ m_p / (V ρ̄)` against the FoF collapsed fraction
above the ladder floor. A single physical-scale number, cheaper and earlier than the full mass
function. **Report; no gate** until S3 sets one.

**S0.10 float64 and provenance.** `JAX_ENABLE_X64` asserted at import. Metadata: `dx`, ladder
table, decimation point, barrier configuration and constants, `σ_B`, `S_unres` table, `ε_c`,
smoothness-penalty strength, banding, growth convention, redshift, seeds, git hash.

---

## 10. S1 — position accuracy (deciding gate 1 of 2)

The test v1 lacked, and it decides the k-reach claim. Uses FoF membership **as truth only**.
Seeds A and B, SMT barrier, levels 4–13.

For each FoF halo, member Lagrangian sites `q_i`, per-member weight `w_i = Σ_ℓ p_ℓ(q_i)`:

- **S1.1 centre error.** `| Σ_i w_i x_ℓ(q_i)/Σ_i w_i − x_FoF |`, rms per mass bin.
- **S1.2 member scatter.** rms of `x_ℓ(q_i)` about their weighted mean, per mass bin.
- **S1.3 labelled fraction.** `Σ_i w_i/N_members`, and the distribution of member weight over
  levels relative to `ℓ*`. Measures the per-particle excursion-set failure directly.

Comparators, scored by the same code on the same halos: **RAW** (`q + Ψ(q)`), **V1**
(`q + Ψ_ℓ(q)`, no centroid — the v1 rule), **V2** (`x_ℓ(q)` of §3.5), **V2×2** (two mean-shift
iterations), **ORACLE** (catalog COM collapse, quoted 0.164 Mpc/h), **PINOCCHIO** (literature,
1–2 Mpc/h).

**Gates (V2, both seeds):**

| mass bin | S1.1 centre error (3D rms) | S1.2 member scatter (3D rms) |
|---|---|---|
| `1e13–3e13` | ≤ 0.5 Mpc/h | ≤ 0.8 Mpc/h |
| `3e13–1e14` | ≤ 0.5 Mpc/h | ≤ 1.0 Mpc/h |
| `≥ 1e14` | ≤ 0.5 Mpc/h | ≤ 1.5 Mpc/h (≈ one virial radius) |

Rationale for 0.5: a 3D rms of 0.5 is 0.29 per axis, suppressing power by
`exp(−k²σ²) ≈ 3%` at `k = 0.62`. It sits between ORACLE and PINOCCHIO, where a catalog-free
method honestly belongs. **Additionally V2 must beat both RAW and V1 in every bin**, or the
centroid machinery is not earning its cost and should be removed.

S1.3 has no gate; it feeds the §11 trigger.

---

## 11. S2 — head-to-head against HEFT (deciding gate 2 of 2)

Real space. Targets `T_HEFT`, `T13`, `T14`, `T_all`. Same mesh, window, scoring code and fit
convention as B0. Cross-fit between seeds in both directions.

Configurations: **H** (HEFT only — this is B0), **H+C** (HEFT plus `O_ℓ`, levels 4–13), **C**
(`O_ℓ` only), **H+C4** (HEFT plus `O_ℓ` merged into 4 bands, small added parameter count).

**First apply the closure discipline:** check `T(k) → 1` as `k → 0` for every configuration and
target before any other number is used.

**S2a non-inferiority at low k.** For every k-bin below 0.3:
`P_err^{H+C}(k) ≤ P_err^{H}(k) + 2 Δ_seed`. With HEFT in the basis this can fail only through
cross-fit instability or a plumbing error — which is what it is there to catch.

**S2b superiority at high k.** Both seeds, cross-fit:

| k (h/Mpc) | required `P_err^{H+C}/P_err^{H}` |
|---|---|
| 0.40 | ≤ 0.90 |
| 0.62 | ≤ 0.80 |
| 0.80 | ≤ 0.80 |

**S2c reach.** `k_reach^{H+C} ≥ 0.8` by the B0 definition, against `k_reach^{H} ≈ 0.6`.

**S2d not just more parameters.** H+C4 must deliver ≥ two thirds of the H+C improvement at
`k = 0.62`.

**Reported, no gate:** configuration C alone at all k. If C alone satisfies S2a it is a
candidate HEFT replacement; otherwise the collapse operators are a supplement, which is a fully
acceptable outcome.

**Science translation, every configuration.** Insert the measured `P_err` into
`r_W(k) = sqrt( P_sig / [P_sig + P_err(k)] )` at `k = 0.27, 0.40, 0.62` and set it beside the §6
predictions. Also report the budget with `1/n̄ → 658`, to show where the forward model stops
being negligible.

**If S2b fails on all targets, stop.** Take the §12 off-ramp.

### Ablations (run with S2; each is one switch)

| id | change from H+C | question |
|---|---|---|
| A1 | deposit at RAW | does scale-matched smoothing matter at field level |
| A2 | deposit at V1 | does the centroid step matter at field level |
| A3 | SC instead of SMT barrier | does barrier shape matter once `b_ℓ` is free |
| A4 | `σ_B` × 0.5 and × 2 | sensitivity to the one measured width |
| A5 | hard gates, `τ = 0.01` | what the soft gate costs or gains |
| A6 | drop the survival product, `p_ℓ = g_ℓ` | is first-crossing ordering doing work |
| A7 | levels 1–3 added | are marginal levels usable |
| A8 | no smoothness penalty on `b_ℓ` | conditioning versus fidelity |
| A9 | local-shear term, `κ` from a C1-style measurement | only if S3 triggers it |

Report each as the change in `P_err` at `k = 0.40` and `0.62` relative to H+C, with `Δ_seed`.

---

## 12. S3–S7

### S3 — mass function and labelling diagnostics (not an off-ramp)

- **S3.1 mass function.** `n_ℓ = Σ_q p_ℓ(q) m_p/(M_ℓ V)` against the FoF mass function
  integrated over each level's bin. **Gates: SMT untuned within 25%** for levels 4–13;
  **CAL fit on seed A, evaluated on seed B, within 10%** (PINOCCHIO's figure).
- **S3.2 per-particle labels.** For every FoF member, expected label
  `Σ_ℓ p_ℓ log M_ℓ / Σ_ℓ p_ℓ` against log true host mass: scatter, bias, rms. Repeat at
  proto-halo centres only. This is the Sheth–Mo–Tormen (2001) test; expect large per-particle
  scatter and much smaller at centres. No gate.
- **S3.3 effective occupation.** `b_ℓ/(m_p/M_ℓ)` from the S2 fit to the number-density target,
  per level. Exact deduplication gives 1.
- **S3.4 halo weight scatter.** Per FoF halo, `W_h = Σ_{i∈members} Σ_ℓ b_ℓ p_ℓ(q_i)`. Report
  `CV²` at fixed mass. Uncorrelated weight scatter inflates effective shot noise by `(1 + CV²)`.

**Trigger for labelling variants.** If `CV² > 0.2` in any core mass bin **and** S2b is missed or
marginal, implement and test one at a time, in this order:

- **V-norm** (self-normalized core counting). Replace `p_ℓ` in `O_ℓ` by
  `p_ℓ/(ε_N + N_{K,ℓ} c_ℓ)`, `N_{K,ℓ} = (2π)^{3/2} σ_ℓ³/dx³`, `ε_N = 1`. Each core then sums to
  about one object whatever its size. `ε_N` softens core birth; S6.2 must scan through one.
- **V-dil** (soft patch dilation). Replace `g_ℓ` by `1 − exp( N_ℓ [ log(1−g_ℓ) ]_ℓ )` with
  `N_ℓ = M_ℓ/m_p` — a smooth "some neighbour within the patch has crossed". Restores full-patch
  labelling at the price of larger cores in §3.5.
- **V-x2.** Two mean-shift iterations, if S1.2 fails but S1.1 passes.

Each variant requires an amendment and a re-run of S1, S2, S6.2.

### S4 — sub-grid levels and ELG-mass hosts

Activate levels −2 to 0.

- **S4.1 marginalization test.** Generate `N ≥ 4` 1024³ initial fields sharing all modes below
  the 512³ Nyquist with seed A and differing above it. Run the *hard-gate* ladder at 1024³ on
  each, average the level fields, and compare with the 512³ marginalized `O_ℓ` (deposit with
  `Ψ = 0`, isolating the gate). **Gate: `r ≥ 0.95` for `k ≤ 0.6` and amplitude within 15%**, for
  each of levels −2 to 3. Also tests the §3.3 independence approximation.
- **S4.2 displacement resolution.** `Ψ_ℓ` at levels 1–4 from the 512³ PM against a 1024³ PM with
  the same phases. **Gate `1 − r ≤ 0.02` for `k ≤ 0.8`.** Decides whether ELG work ever needs a
  larger PM. If no 1024³ PM run is affordable, report and defer.
- **S4.3 field-level.** With a matched higher-resolution halo catalog or the Abacus ELG mock,
  repeat S2 for target halos in `1e12–1e13`. **Gate: H+C beats H in `P_err` at `k = 0.4` by
  ≥ 10%.**

### S5 — redshift space and FoG

Add `v_ℓ,∥` and the Gauss–Hermite FoG kernel. Targets: redshift-space versions of the S2 targets
built from FoF halos with a per-halo virial line-of-sight dispersion, plus the Abacus DESI mock.

- **S5a** non-inferiority to redshift-space HEFT for `k < 0.2`, as S2a, monopole and quadrupole.
- **S5b** redshift-space `k_reach ≥ 0.6`, against HEFT's `≈ 0.4`.
- **S5c** `P_err` ratio `≤ 0.80` at `k = 0.4` for `μ > 0.6` modes — where FoG lives.
- Report `α_v` sensitivity over a factor 1.5 either way. If the best `α_v` differs from 1 by more
  than 20%, say so; do not silently adopt it.

### S6 — gradients and navigability

- **S6.1 finite difference.** `∂lnL/∂s_k` reverse-mode versus central differences, ~20 modes
  spanning `k ∈ [0.02, 1.0]`. **Gate 1e-4 relative.** Protocol of `PHASE_INFERENCE.md` P1.1.
- **S6.2 likelihood slices.** `lnL` along lines in `s`-space at fine spacing: one random
  direction, and one chosen to drive a single level-6 peak across its barrier, because that is
  where an identification-based model breaks. **Gate: no jump or kink above the finite-difference
  noise floor.** For reference, run the same slice through a minimal v1-style root-find `R_c` and
  show the difference.
- **S6.3 HMC energy error.** `ΔH` over trajectories at two step sizes differing by 4×. **Gate:
  consistent with `O(h²)` scaling, no heavy tail**, and no worse than the HEFT model under the
  same integrator.
- **S6.4 cost.** Forward+backward overhead **≤ 50%** of the current model. Report ESS per
  wall-clock hour against HEFT.

### S7 — end-to-end reconstruction against HEFT

The payoff test. Mock data: the Quijote FoF halo field for seed B (never surrogate output). Run
the existing phase-reconstruction procedure — MAP first, short HMC if affordable — once with
forward model H and once with H+C, identical settings.

- Measure `r_W(k)` of reconstructed against true initial phases.
- **S7a:** H+C not worse than H at any `k < 0.3` beyond `Δ_seed`-equivalent scatter from two
  noise realizations.
- **S7b:** H+C better than H at `k = 0.40` and `k = 0.62`.
- Report both against the §6 ceilings 0.58 / 0.42 / 0.23. If S4 passed, repeat with the denser
  tracer sample against 0.91 / 0.82 / 0.60.

---

## 13. Risks and off-ramps

**S1 fails, S2 passes.** The field-level model works despite imprecise centres. Keep it, drop
the k-reach claim beyond what S2c measured, open V-x2.

**S1 passes, S2b fails.** Positions are fine and the operators still add nothing. Likely cause
is labelling: consult S3.3 and S3.4, try V-norm then V-dil. If both fail, collapse operators do
not beat a polynomial basis at this resolution. **Off-ramp:** keep a single summed operator
`Σ_ℓ O_ℓ` as a sixth HEFT operator if it helps at all, and close the program. Note a
parameter-aligned error cannot be absorbed by basis enrichment, so this addresses k-reach only,
never the σ₈ systematic.

**S6.3 fails.** Locate the offending link with per-link S6.2 slices against the §3.8 audit. The
deposit kernel is the only C¹ element; try the next-order B-spline. Fall back to MAP-only use.

**S4.1 fails.** The independence approximation is too crude at large `S_unres`. Restrict to
resolved levels and return ELG access to the 1024³-ladder route, which needs a 1024³ 1LPT field
but — subject to S4.2 — not a 1024³ PM.

**Costs accepted knowingly.** Up to 14 extra linear coefficients with a smoothness prior (S2d
prices this). Roughly double the stencil traffic of v1, from the centroid cascade. Decimated
levels only approximately translation covariant (S0.3). `σ_B`, the barrier constants and `α_v`
all carry cosmology dependence and each needs the `S_θ` treatment when the σ₈ program unparks —
**do not forget this.** Every HEFT validation number is a property of HEFT and none transfers to
H+C without B0-style re-measurement.

---

## 14. Standing rules

All rules from `HEFT_FORWARD_MODEL.md` v2 §11 and `PHASE_INFERENCE.md` §13 carry over.
Load-bearing here:

- Deformation-tensor invariants, never eigenvalues. `s²` is an invariant; `e` and `p` are not.
- A metric must have an analytically known limit, checked before use: S0.1, S0.2, S0.4, S0.6,
  S0.7, S0.8, and `T(k) → 1` in S2.
- Before asserting a limit, verify every field entering it has support where the limit is taken.
- Check every absolute quantity against a physical scale.
- Aggregate before ratioing.
- Hold `σ_ℓ` fixed in Mpc/h across resolution changes, never in units of `dx`.
- **No discrete event in the differentiated path:** no root-find, argmax, sort, threshold
  selection, object identification or counting. S0.5 enforces this structurally. Any exception
  requires an amendment with a navigability test attached.
- **No tuning to outcomes.** Constants are measured from independent quantities (C1, C2) or
  taken from the literature. Only linear coefficients, and `CAL` under cross-fit, are fitted.
- **Every comparison with HEFT uses the same scoring code, mesh, window, fit convention and
  seeds, and is cross-fit.**

---

## 15. Ordering

1. **§0 verification questions.** Written answers first.
2. **B0.** Freeze `BASELINE_HEFT.json`. Blocking.
3. **C1, C2.** Measure `σ_B`, level variances, `M_ℓ`.
4. **S0.1–S0.10.** Blocking. **S0.4 and S0.8 first.**
5. **S1.** Position accuracy with comparators. Days, not weeks — Stage A barrier, `δ_L` cascade
   only, no `ψ` tensor needed.
6. **S2 with ablations.** The decision point. Stop here if S2b fails and §13 offers nothing.
7. **S3.** Diagnostics; open variants only if triggered.
8. **S6.1–S6.2.** Gradients early, before building further.
9. **S5.** Redshift space and FoG.
10. **S4.** Sub-grid levels.
11. **S6.3–S6.4, then S7.**

Do not build S5 or S4 before S2 passes. Do not run S7 before S6.1 passes.

---

## 16. Reporting

One machine-readable table per stage, plus a prose summary naming what was measured, the gate it
addresses, pass or fail, and the single number to remember. For every metric state its analytic
limit and the measured value at that limit. **Every H+C number is printed beside the matching H
number from `BASELINE_HEFT.json`, with `Δ_seed`.**

Flag any result contradicting `HEFT_FORWARD_MODEL.md` v2, `PHASE_INFERENCE.md`,
`HEFT_RESULTS.md`, or this document. When retracting, say what the claim was, what was wrong,
and what replaces it.

---

## Appendix A — derivations to check

**A.1 Mean-shift with a Gaussian kernel.** With weight `f` and kernel `G_σ`,
`∫ (q'−q) G_σ(q'−q) f(q') dq' = σ² ∇(G_σ * f)(q)`, since `(q'−q)G_σ = σ² ∇_q G_σ(q'−q)`. Hence
the weighted local centroid is `q + σ² ∇[f]/[f]`. For a compact blob of per-axis variance `s²`
centred at `q_c`, `[f] ∝ G` with variance `σ² + s²` and the step is `−(q−q_c) σ²/(σ² + s²)`.

**A.2 First moment of a three-tap cascade.** One pass has first moment `2a dx²` times the
central difference of `f`. For a cascade it is the sum over passes of that pass's variance times
the central difference of `f` smoothed by all other passes. `σ_ℓ² ∇[f]_ℓ` approximates this to a
few percent once more than two passes have accumulated.

**A.3 Why v1's `Ψ_R` inherits the offset.**
`q + Ψ_R(q) ≈ q_c + Ψ_R(q_c) + (I + ∂Ψ_R/∂q)(q−q_c)`. In 1LPT `tr ∂ψ_R/∂q = −δ_R = −1.686` at
collapse, so for a spherical (isotropic) patch `I + ∂ψ_R/∂q ≈ 0.44 I`. The rms offset inside a
uniform sphere is `√(3/5) R_T`, so a fully labelled patch would retain a spread of `≈ 0.34 R_T`:
1.0 Mpc/h at `1e13`, 2.2 at `1e14`. In practice only the core is labelled, so the true number is
smaller — and S1's V1 comparator measures it.

**A.4 Shear invariant.** `tr F² = I1² − 2 I2`, so
`Σ_i (λ_i − I1/3)² = tr F² − I1²/3 = (2/3)(I1² − 3 I2)`, and
`(λ1−λ2)² + (λ2−λ3)² + (λ1−λ3)² = 3 s²`. By contrast
`e² − p² = (λ1−λ2)(λ2−λ3)/δ²` is not symmetric under relabelling.

**A.5 Marginalized gate.** Distinct Fourier modes of a Gaussian field are independent, so
`δ_ℓ = δ_ℓ^res + δ_ℓ^unres` with `δ_ℓ^unres ~ N(0, S_unres,ℓ)` independent of the resolved field.
With a Gaussian barrier of scatter `σ_B`,
`P(δ_ℓ > B | δ_ℓ^res) = Φ( (δ_ℓ^res − B_ℓ)/√(σ_B² + S_unres,ℓ) )`. The only approximation is
treating successive levels' unresolved parts as independent in the survival product.

**A.6 Decimation aliasing.** Decimating by 2 at `σ = 2` fine cells puts the new Nyquist at
`kσ = π`, where the Gaussian response is `exp(−π²/2) ≈ 0.007`.

## Appendix B — references for constants

Bond, Cole, Efstathiou & Kaiser 1991 (excursion sets, filter dependence) · White 1996 and
Sheth, Mo & Tormen 2001 (per-particle versus centre-of-mass mass prediction; ellipsoidal
barrier) · Sheth & Tormen 2002 (moving-barrier form and constants) · Maggiore & Riotto 2010,
Corasaniti & Achitouv 2011 (diffusing barrier) · Robertson, Kravtsov, Tinker & Zentner 2009
(proto-halo linear overdensity and scatter) · Evrard et al. 2008 (virial `σ_v(M)`) · Monaco et
al. (PINOCCHIO), Bond & Myers 1996 (peak-patch) — comparison methods.
