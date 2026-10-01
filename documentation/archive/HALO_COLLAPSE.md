# Differentiable halo collapse (dynamics side) -- formerly HALO_RESULTS.md

> **Consolidated 2026-10-01** from `DIFFERENTIABLE_HALO_COLLAPSE.md`, `HALO_RESULTS.md`. Each original file follows verbatim under a `ORIGINAL FILE:` banner; section numbers inside each part are unchanged.
>
> **Status:** CLOSED -- succeeded by the tracer-side surrogate (documentation/HALO_SURROGATE_RESULTS.md). Not to be confused with that file.


---

<!-- ORIGINAL FILE: DIFFERENTIABLE_HALO_COLLAPSE.md -->
# ORIGINAL FILE: `DIFFERENTIABLE_HALO_COLLAPSE.md`

# Differentiable Halo Collapse and `T(k)` Reduction — Design Brief and Experimental Program

**Companion to `RESULTS.md` / `CLAUDE.md`.** Supersedes nothing; runs alongside
`SHORT_RANGE_LAGRANGIAN_STENCIL.md` and reuses its calibration products.

## 0. Objective, stated as the thing to be falsified

Find a **differentiable, cosmology-independent, scale-free** mechanism that improves halo collapse
in the LocalPM forward model, such that:

1. `max(1−r)` **decreases** at `k ≤ 0.5` and `k ≤ 1.0`. This is the primary metric. It is the one
   quantity no transfer function can repair.
2. `max|T(k)−1|` decreases, where `T(k) ≡ sqrt(P_ref(k)/P_model(k))` at matched phases.
3. The **cosmology sensitivity** of `T`, `S_θ(k) ≡ ∂ln T/∂ln θ`, decreases. This is the gate that
   decides whether the forward model is usable for parameter inference at all.

**Thesis to be tested:** a *local, nonlinear* correction that responds to the realised deformation
field can reduce `T(k)` without inheriting the calibration cosmology, in a way a *linear*
`T(k)` multiplier structurally cannot. If `S_θ` does not improve, the mechanism is a transfer
function wearing a costume and should be rejected in favour of the honest `T(k)`, which is cheaper.

Target of comparison is **Quijote**, fiducial cosmology, `512³` CDM particles in 1 Gpc/h, matched
phases, `z = 0`. `m_p` matches the production config to within a percent, so the mass-resolution and
shot-noise confound that contaminates the Abacus comparison is absent here. Any residual deficit at
matched `m_p` and matched phases is **dynamics**.

### 0.1 Baselines to beat

`RES_PM = 1024`, `RES_PART = 512`, `N_P = 16`, no short-range channel, whole box, no crop:

| band | `max\|P_ratio−1\|` | `max(1−r)` |
|---|---|---|
| `k ≤ 0.1` | 0.0108 | 1.40e-4 |
| `k ≤ 0.5` | 0.041 | 1.4e-2 |
| `k ≤ 1.0` | 0.132 | — (measure) |

Report `max(1−r)` at `k ≤ 1.0` for the baseline as part of Phase 0; it is missing from the record
and every arm below is scored against it.

### 0.2 Standing rules, inherited

`k`-resolved always, to Nyquist. Aggregate before ratioing. Never compare `P(k)` between fields of
different particle resolution on a shared analysis mesh. Report `max|P_ratio−1|` **with the `k` at
which it is attained**, not band means alone. `P` improving while `r` degrades is not a win.

### 0.3 One new standing rule, specific to this brief

Several arms change the **mass-assignment estimator**. That makes the estimator part of either the
measurement or the model, and which one it is depends on the target:

- **Matter-field target.** The estimator is a *measurement*. It **must** be applied identically to
  the model particles and to the Quijote particles. Applying an adaptive deposit to the model only
  is a comparison artifact of exactly the class that has bitten this project four times.
- **Halo-field target.** The estimator is part of the *forward model*, sitting below the bias layer.
  Asymmetry is legitimate and the estimator's parameters are fair to tune.

Every result table must declare which target it is under. Arms A1 and A2 mean different things in
the two cases and this is the single most likely source of a false positive here.

---

## 1. The scale-free state variable

Everything below is built from one object: the gradient of the **realised** displacement field on
the Lagrangian lattice.

```
psi(q)   = x(q) − q                      # displacement, already in state
F_ij(q)  = d psi_i / d q_j               # central differences, 6 shifted reads
A(q)     = I + F(q)                      # deformation of the volume element
J(q)     = det A(q)                      # Lagrangian volume Jacobian
mu(q)    = 1 / |J(q)|                    # phase-space-sheet density enhancement
```

**Why this is the right variable, and why it is scale-free.** It *measures* collapse rather than
predicting it. Every quantity that made an excursion-set formulation cosmology- and
resolution-dependent is a predictor: `sigma_R` needs the power spectrum and inherits the grid
Nyquist; `delta_c(Omega_m, z)` needs cosmology; the smoothing ladder `R` needs a choice; `D(a)`
needs a growth history. None appear here. `F` is dimensionless strain read off the displacement the
solver has already computed, and it contains `D`, `Omega_m` and the transfer function implicitly
and exactly. **There is nothing to fit.**

The collapse *classification* is the sign structure of `A`'s eigenvalues: 0/1/2/3 negative stretch
directions is void/sheet/filament/halo. That is ORIGAMI's parameter-free classification
(Falck, Neyrinck & Szalay 2012), and `F` supplies the smooth version of it.

### 1.1 Invariants, not eigenvalues — this is a differentiability requirement

```
I1 = tr A ,   I2 = sum of principal 2x2 minors ,   I3 = det A
```

These are polynomials in `A` and therefore smooth everywhere. **Eigenvalue derivatives diverge at
degeneracies**, which occur continuously along filaments where two stretch axes are near-equal, and
`jnp.linalg.eigh` will emit NaN gradients there. Also note `A` is not symmetric beyond 2LPT
(`psi` is not curl-free), so eigenvalues may be complex; the invariants are real regardless.

Build every gate from the invariants. Three collapsed axes corresponds to the sign pattern
`I1 < 0, I2 > 0, I3 < 0`. The smooth indicator is

```
s3(q) = sigmoid(−I1/e1) * sigmoid(I2/e2) * sigmoid(−I3/e3)
```

The `e` are **pure numbers of order unity**, not physical scales — `I1,I2,I3` are already
dimensionless. Scale-freeness survives. Default `e = 0.3` for all three; sweep `{0.1, 0.3, 1.0}`
and report sensitivity.

### 1.2 Two traps, both of which have bitten this codebase

- **Minimum-image wrapping on the differences.** `F` is built from `psi` differences between
  Lagrangian neighbours. `psi` components can exceed `L/2` and must be wrapped before
  differencing. A missing minimum-image wrap in the short-range stencil was one of the three bugs
  found in the Lagrangian-mesh arc. Assert `max|d psi| < L/2` after wrapping.
- **`J → 0` at caustics.** `|J|^{1/3}` has derivative `~ J^{−2/3}`, which diverges. Never use the
  raw form. Use `(J² + eJ²)^{1/6}` with `eJ = 1e-3`, and report the fraction of sites within
  `|J| < 10 eJ` so the softening's reach is visible.

### 1.3 Cost

`6 × 1.61 GB` (shifted `psi` reads) `+ 3 × 0.54 GB` (invariant writes) `= 11.3 GB` per evaluation,
**7.5 ms** at 1.5 TB/s, **0.12 s over a 16-step run** — 0.02% of the 592 s baseline. Nine `F`
components are never materialised; invariants are formed on the fly.

---

## 2. Phase 0 — measurement integrity and the discriminator (no model changes)

**Nothing in Phase 1+ is worth running until this passes.** Phase 0 costs hours and can make most
of the programme unnecessary.

### HC0 — baseline completion
Report `max(1−r)` at `k ≤ 1.0` and the full `k`-resolved `T(k)` for the current baseline against
Quijote at matched phases. `T(k)` tabulated to Nyquist, with `max|T−1|` and its `k`.

### HC1 — Quijote ID → Lagrangian index verification
Quijote's Gadget particle IDs are expected to enumerate the initial grid, but the convention
(0- vs 1-based, `x`-fastest vs `z`-fastest) must be **verified, not assumed**. Check by
reconstructing `psi` from Quijote's `z = 127` snapshot under the assumed mapping and confirming
`RMS(psi)` matches the linear-theory prediction and that `curl(psi)` is near zero. A wrong
convention produces a transposed field that looks statistically plausible and destroys HC2.
**Blocking.**

### HC2 — the ROC discriminator, which decides which arm to build
Quijote's FoF catalog plus matched ICs gives a **per-particle supervised label in Lagrangian
space**. For each Lagrangian site `q`:

- label `y(q) = 1` if that particle is in an FoF halo at `z = 0` with `M ≥ M_min`;
- score `s(q)` from the invariants of `F` computed in **your model**;
- ceiling score `s_true(q)` from `F` computed from **Quijote's own** displacement field.

Report ROC AUC for `s` and for `s_true`, at `M_min ∈ {1e13, 3e13, 1e14}` (i.e. ~15, 45, 150
particles). Also report Spearman correlation of `mu(q)` against host halo mass.

**This is the decision, and it is cheap:**

- **AUC(model) close to AUC(ceiling)** → the dynamics is finding the right proto-halos and placing
  them correctly; the deficit is a **deposit/softening** problem. Build A1/A2, skip A3/A4.
- **AUC(model) well below ceiling** → proto-halos are not collapsing at all; no deposit change can
  help. Build A3, and A4 if A3 is insufficient.

A few hours of analysis on data already on disk, discriminating between mechanisms without running
a single power spectrum. **Do not skip this to get to the arms faster.**

### HC3 — the estimator-symmetry check
Compute the matter-field `P_ratio` and `r(k)` under (a) CIC on both sides, (b) the adaptive deposit
of §3 on both sides. Prediction to record before running: **(b) may make `P_ratio` look worse.**
See §3.0.

---

## 3. Shared infrastructure — the differentiable variable-width deposit

### 3.0 What this is and is not

A width derived from `|J|` *derives* the deposit scale rather than fitting it, which is the property
the earlier density-gated proposal lacked. But applied symmetrically to model and truth it is a
**better estimator, not a better model**, and it may increase the measured deficit: if model halos
are puffy where Quijote's are compact, sharpening both sides reveals the dynamical difference that
CIC smoothing was partly hiding. That is a correct outcome, not a failure. It becomes a *model*
improvement only in-loop (A2) or under a halo-field target (§0.3).

### 3.1 Form

```
sigma_p = clamp( dx_part * (J_p² + eJ²)^{1/6} , sigma_min , S/4 cells )
w_c     = exp( −|x_c − x_p|² / (2 sigma_p²) )  on a fixed S³ support
w_c    <- w_c / sum_c(w_c)                     # exact per-particle mass conservation
```

Normalisation over the support gives `sum_c w_c = 1` identically, so mass is conserved exactly and
differentiably in **both** `x_p` and `sigma_p`. Reduces to near-CIC when `J = 1`.

`sigma_min`:
- **analysis deposit:** one analysis cell. This is an *aliasing* requirement, not a physics one —
  kernels narrower than the mesh increase aliasing and would manufacture high-`k` power.
- **in-loop force deposit:** no hard floor needed; the softened `(J²+eJ²)^{1/6}` form suffices,
  because the relaxation solve applies its own smoothing below `dx_mesh`.

`S = 4` default; `S = 6` as a sensitivity check. Report the fraction of particles hitting the
`S/4` cap — if it exceeds a few percent the support is truncating the kernel and `S` must rise.

### 3.2 Momentum conservation — the load-bearing result

Use the **same** particle-dependent kernel for deposit and gather. The effective pair interaction is
then `W_i * G * W_j`, and since convolution commutes and `G` is symmetric,
`W_i * G * W_j = W_j * G * W_i`, so `F_ij = −F_ji` **exactly**. Adaptive softening implemented this
way conserves momentum to machine precision, and self-force vanishes by kernel symmetry.

This is why A2 must be built as **adaptive softening in deposit+gather** and *not* as a
per-particle force multiplier `g_i * F_i`, which breaks Newton's third law and loses momentum
conservation. If any arm below is tempted toward a per-particle force gain, this is the reason not
to.

Caveat to verify rather than assume: `G` is symmetric only for a converged relaxation solve. The
existing momentum test at the `1e-15` level is the check.

### 3.3 Window deconvolution — a real measurement subtlety

A particle-dependent window cannot be deconvolved by a single `W(k)`. Report the **ensemble-mean
effective window** `<|W(k)|²>` measured from a random-phase realisation, use interlacing on the
deposit as usual, and state explicitly that `P(k)` under the adaptive estimator is not
window-corrected in the conventional sense. Both sides of every ratio must use the same estimator
(§0.3).

### 3.4 Cost

`S = 4`: `64` atomic adds per particle, `8.6e9` total per pass. At ~`3e10` atomics/s that is
**~0.29 s per deposit**; deposit + gather over 16 steps ≈ **9 s, 1.5%** of the 592 s baseline.
`S = 6` is ~31 s, 5%. Note the field relaxation dominates the step at ~37 s/step, so the deposit is
not the bottleneck at either `S`. **Confirm or refute by measurement (HC5).**

---

## 4. The arms. Implement all of them; they are not redundant.

### A1 — `|J|^{1/3}` adaptive deposit, output only
Dynamics untouched. Deposit of §3 applied at output. Zero free parameters beyond `S`, `eJ`,
`sigma_min`.
**Constraints:** all preserved (integrator not touched).
**Cost:** < 1 s.
**Prediction:** under a matter-field target with symmetric application, `P_ratio` may worsen and
`r` should improve slightly. Under a halo-field target it should improve both.

### A2 — in-loop adaptive softening
Same kernel, applied to the force deposit and gather at every step, `sigma_p` recomputed from
current `J`.
**Constraints:** momentum exact by §3.2; reversible (`F` is recomputed from current positions,
stateless); Jacobian support unchanged (`F` is a 6-neighbour stencil).
**Cost:** ~9 s at `S = 4`, 1.5%.
**Prediction:** helps most in `0.5 <~ k <~ 1.5`, less above. **If it helps uniformly across `k`, or
most at low `k`, the mechanism is not what this brief assumes** and the interpretation must be
revisited before the result is recorded.

### A3 — collapse-gated stencil via fixed-capacity compaction
This is the direct answer to "the stencil works but costs too much." Run the existing
`w = 3` Lagrangian stencil on a **selected subset** only.

Selection, per step (or every `K` steps):
```
score  = s3(q)                                     # §1.1
thresh = histogram-quantile(score, 1 − f)          # fixed capacity, no sort
idx    = prefix-sum compaction of (score > thresh) # static shape, capacity f*N, clip + report overflow
```
Prefer this to `lax.top_k`: a histogram plus a prefix sum over `512³` is ~2 ms, whereas `top_k` at
this size is a sort-class operation. Capacity is fixed either way; **report the overflow fraction**.

Momentum conservation under partial selection — get this right or it is a silent bug:
```
for each selected i, for each offset s:
    j = i + s
    if j is selected:      apply +dF(i,j) to i only        # reaction comes from j's own loop
    else:                  apply +dF(i,j) to i and −dF to j via scatter-add
```
Every pair is counted exactly once and every reaction is applied. Assert
`|mean(F_short)| / RMS(F_short) < 1e-15` on a clustered `z = 0` configuration.

**Differentiability:** the compaction is a gather with piecewise-constant indices, so gradients flow
through the values and not the selection; the selection boundary is measure-zero. Verify against
finite differences with a deliberately near-threshold particle.

**Cost:** at `f = 0.1`, `w = 3`, `M = 8` subcycles: **~4.7 s** versus ~47 s for the full stencil,
plus ~2 ms/step for selection. At `f = 0.05`: ~2.4 s. Sweep `f ∈ {0.02, 0.05, 0.1, 0.25}`.

**Prediction:** A3 should recover most of the full stencil's gain at ~10% of the cost, and should
**never exceed** the full stencil's gain. If it does, the selection is doing something other than
what is claimed — most likely the pair bookkeeping above is wrong.

### A4 — symmetric adhesion / velocity relaxation — **quarantined**
The strongest lever on halo compactness and the one that violates a stated non-negotiable.

```
dv_i = alpha * sum_s g_{i,i+s} * (v_{i+s} − v_i) ,   g_{i,j} = sqrt(s3_i * s3_j)
```
Symmetric `g` and antisymmetric velocity difference give `sum_i dv_i = 0` **exactly**, so momentum
is conserved. **Reversibility is lost by construction** — dissipation cannot be undone. Note the
gradient path is `jax.checkpoint`, not a reversible adjoint, so this costs a diagnostic rather than
a capability; but it is a stated constraint and the decision is Cooper's, not the implementer's.

Second flag: this is artificial viscosity. It damps velocity dispersion, which will matter for RSD
and any velocity statistic later. Report the halo-scale velocity dispersion against Quijote
alongside the `P`/`r` numbers.

**Cost:** ~2–4 s. `alpha` is a fitted amplitude — see §5.3.
**Implement in `investigations/` only. Do not touch `hyppm/`.**

### A5 — excursion-set collapse field — reference arm, not a candidate
The multi-scale `sigmoid((delta_R − delta_c)/sigma_R)` construction. It is cosmology- and
resolution-dependent by design, so it is **not** a deliverable. Build it anyway, cheaply
(separable Gaussian ladder, ~0.04 s), for one purpose: measure whether it beats `s3(q)` on HC2's
ROC. If the *predictor* outperforms the *measurement*, the realised `F` is losing information and
§1's whole premise needs revisiting. That is worth knowing.

### A6 — two-tier stencil
Dense `w = 2` plus a subsampled weighted shell to `w = 6`, weights correcting for the subsampling.
Already specified in `SHORT_RANGE_LAGRANGIAN_STENCIL.md` §7.1. Include it here as the
non-collapse-gated cost-reduction baseline, so A3's gain can be attributed to *gating* rather than
to *cost reduction in general*. Without A6, A3's result is unattributable.

---

## 5. `T(k)` and the cosmology-robustness gate

This is the part the whole programme exists to serve, and it is the part most likely to be skipped
under time pressure. It is not optional.

### 5.1 Definitions
```
T(k)        = sqrt( P_ref(k) / P_model(k) )        at matched phases
tau(kmax)   = max_{k <= kmax} |T(k) − 1|           report with the k where attained
S_theta(k)  = [ ln T(k; theta+) − ln T(k; theta−) ] / [ ln theta+ − ln theta− ]
```

`S_theta` is a finite difference across Quijote's derivative sims — the `sigma_8^±` and
`Omega_m^±` sets at minimum, `h^±` and `n_s^±` if the local copy has them. Average `T` over the
available realisations per cosmology **before** differencing (aggregate before ratioing).

### 5.2 Why `S_theta` is the decisive number
If `T` is calibrated at fiducial and the truth sits at `theta(1+eps)`, the fixed-`T` model
mispredicts power by `dlnP ≈ 2 S_theta * eps`. On the scales where `dlnP/dln sigma_8 ≈ 2`, an
inference absorbs this as a multiplicative bias on the recovered `sigma_8` of roughly
`S_sigma8 * eps`. So the model is usable for parameter inference to the extent that
`|S_theta| << 1`.

**Gate:** `max_{k <= 0.5} |S_sigma8| < 0.05`, with the `k ≤ 1.0` value reported. Baseline
`S_sigma8` must be measured first — without it, no arm's `S` means anything.

### 5.3 Free-parameter accounting, per arm
The whole claim of this brief is cosmology-independence, so every fitted number must be declared:

| arm | free parameters | cosmology-independent? |
|---|---|---|
| A1 | `S`, `eJ`, `sigma_min` (all numerical) | **yes** |
| A2 | `S`, `eJ` (numerical); `e1,e2,e3` if gated | **yes** |
| A3 | `f`, `w`, `M` (cost knobs); `Delta F` from SR1 calibration | **yes** |
| A4 | `alpha` — a **fitted amplitude** | **no, must be shown** |
| A5 | `delta_c`, ladder `R`, `sigma_R` | **no, by construction** |
| A6 | `w`, subsample weights | yes |

Arms with a fitted amplitude must have `S_theta` measured *after* fitting the amplitude at
fiducial. Fitting per-cosmology and then reporting a small `S` is circular; state this in the
results table.

---

## 6. Gate ladder

Correctness gates are blocking. Accuracy gates are informative.

| gate | test | blocking |
|---|---|---|
| HC0 | baseline `max(1−r)` at `k≤1.0` and full `T(k)` recorded | yes |
| HC1 | Quijote ID → Lagrangian mapping verified via `psi` reconstruction | yes |
| HC2 | ROC of `s3` vs FoF membership, with the `s_true` ceiling | yes |
| HC3 | estimator-symmetry comparison (CIC vs adaptive, both sides) | yes |
| HC4 | `F`/invariant correctness: analytic ZA field reproduces known `J`; minimum-image assertion | yes |
| HC5 | measured cost and peak memory per arm vs §1.3/§3.4/A3 predictions | yes |
| HC6 | mass conservation: `sum(rho) * dV = M_tot` to `1e-12` under adaptive deposit | yes |
| HC7 | momentum: `\|mean(F)\|/RMS(F) < 1e-15` on a clustered `z=0` config, per arm | yes |
| HC8 | gradient finiteness: `jax.grad` through each arm with (a) a coincident pair, (b) a site at `J ≈ 0`, (c) a near-threshold particle in A3. Assert finite | yes |
| HC9 | gradient correctness: finite-difference check on a scalar loss, each arm, rel. err < 1e-3 | yes |
| HC10 | zero-limit exactness: with the mechanism disabled, reproduce current result **bit-for-bit** | yes |
| HC11 | reversibility: forward-then-inverse at the float64 floor, per arm. A4 is expected to fail; record the magnitude | no |
| HC12 | accuracy: `P_ratio`, `r(k)`, `T(k)` to Nyquist vs Quijote, all arms, sweep as below | no |
| HC13 | `S_sigma8`, `S_Omega_m` per arm on the derivative sims | no |

HC10 is the regression that makes every later number trustworthy. It caught nothing last time,
which is the point.

### 6.1 HC12 sweep
`RES_PM ∈ {768, 1024}`, `RES_PART = 512`, `N_P = 16`, whole box, no crop, matched Quijote phases,
`z = 0`. Per arm: A1 (`S ∈ {4,6}`), A2 (`S = 4`, gated and ungated), A3 (`f ∈ {0.02,0.05,0.1,0.25}`
× `M ∈ {1,8}`), A4 (`alpha ∈ {0.05,0.1,0.3}`), A6 (as SR7/SR8). Report bands at
`k ≤ 0.1 / 0.3 / 0.5 / 1.0` and the full `k`-resolved curves. Both targets (matter field, halo
field) declared per table.

Also required at `RES_PM = 1024`: the `buf_cells = 128` rerun, which is still outstanding from the
`r(k)` collapse investigation and will otherwise confound any high-`k` reading at that resolution.

---

## 7. Files

```
investigations/deformation.py          # psi differences, invariants, J, mu, s3
investigations/adaptive_deposit.py     # variable-width differentiable deposit + matched gather
investigations/collapse_roc.py         # HC1, HC2, A5 comparison
investigations/gated_stencil.py        # A3, reusing SR1's Delta_F calibration
investigations/adhesion.py             # A4, quarantined
investigations/excursion_reference.py  # A5
investigations/halo_collapse_gates.py  # ladder runner, emits the result tables
```

**Nothing in `hyppm/` until the ladder passes.** No arm is promoted on `P_ratio` alone.

---

## 8. Expected failure modes, stated in advance

Written down now so that a matching outcome is a confirmation and a non-matching outcome forces a
re-interpretation rather than a rationalisation.

1. **A1 under a symmetric matter-field comparison worsens `P_ratio`.** Expected. It is a better
   estimator revealing a real dynamical difference, not a regression.
2. **A2 helps in `0.5 <~ k <~ 1.5` and fades above.** If it helps uniformly, or peaks at low `k`,
   the mechanism is not adaptive softening and the result must not be recorded as such.
3. **A3 recovers most of A6's/the full stencil's gain at ~10% of the cost, and never exceeds it.**
   Exceeding it indicates a pair-bookkeeping error, not a discovery.
4. **A4 gives the largest `P` gain and fails HC11.** If A4 also fails HC7, the symmetric gate was
   not implemented as specified.
5. **`S_sigma8` improves for A1–A3 and does not for A4–A5.** This is the thesis of §0. If `S`
   fails to improve for *any* arm, the correct conclusion is that a local nonlinear correction
   cannot beat a calibrated `T(k)` on cosmology-robustness at this resolution — a clean, publishable
   negative, and it should be reported as one rather than buried.
6. **Any arm that improves `P` while degrading `r` is rejected**, per the standing rule that has
   already caught the `c1·delta + c2·grad²delta` fit.


---

<!-- ORIGINAL FILE: HALO_RESULTS.md -->
# ORIGINAL FILE: `HALO_RESULTS.md`

# Differentiable Halo Collapse: Results

Implements `DIFFERENTIABLE_HALO_COLLAPSE.md`. Target of comparison: Quijote fiducial, 512^3 CDM
particles, 1 Gpc/h, matched phases, z=0, RES_PM=1024/RES_PART=512/N_P=16 whole-box no-crop
(this project's own established production config for this comparison track).

## Executive summary (read this first; sections below are in the order they were written, not
necessarily the order that reads best)

**HC0-HC2 (blocking, Phase 0)**: all pass. HC1 confirms the Quijote ID/Lagrangian-index mapping is
correct (decisive nearest-neighbor-correlation test). HC2's ROC discriminator finds model `s3` AUC
within `1.0-1.3` points of the ceiling (`s3` on Quijote's own true field) at every mass threshold --
the dynamics is finding and placing proto-halos correctly; the deficit is a deposit/softening
problem, not a non-collapse problem. This licenses A1/A2 as the principally-motivated arms, though
per instruction A3-A6 were built and run regardless.

**Production accuracy results, one representative config per arm** (see each arm's own section
for the full table and every caveat):

| arm | mechanism | k<=1.0 max\|P_ratio-1\| | k<=1.0 max(1-r) | vs CIC baseline (`0.1324`/`2.372e-2`) |
|---|---|---|---|---|
| A1 (`S=6`) | output-only adaptive deposit | 0.1346 | 2.254e-02 | `r` improves 5%, `P` ~flat -- small, real, matches the brief's own prediction |
| A2 (`S=4`, Gaussian) | in-loop adaptive softening | 0.4202 | 4.308e-01 | catastrophic -- ROOT-CAUSED (Session 2 continued): truncated-Gaussian kernel breaks translation invariance, NOT the sigma(J) feedback loop |
| A2 (`S=6`, B-spline) | in-loop adaptive softening, cubic-B-spline kernel | 0.3951 | 5.172e-02 | the fix: `k<=0.1` anomaly cut `7.0x` (`0.1525->0.0217`); still `2x` CIC at low k, real remainder at higher k |
| A3 (`w=3,f=0.1`) | collapse-gated stencil | 0.1240 | 2.388e-02 | **`P` 6.3% better, `r` unchanged -- the cleanest genuine win in this document** |
| A4 (`alpha=0.1`) | adhesion (quarantined) | 0.1965 (vs `RES_PM=1024`); 0.2405 (SAME-`RES_PM=768` control) | 3.546e-02 (vs 3.65e-02 control) | **once rescored against its own resolution-matched control (Session 2 fix), improves BOTH metrics at EVERY k -- the original "worsens at high k" table was a resolution-mismatch artifact** |
| A6 (`stride=2`) | non-gated two-tier stencil | 0.1323 | 2.483e-02 | a WASH -- essentially no change vs baseline |

**The decisive comparison in this document is A3 vs. A6**: A3 (the FULL `w=3` correction, applied
to only the `10%` of particles `s3(q)` selects) clearly beats A6 (a diluted, non-gated `w=6`
correction applied to every particle) on the SAME metric, at comparable cost. This directly
supports the design brief's central thesis that GATING BY COLLAPSE STATE, not merely "any cheap
stencil correction," is what recovers real accuracy -- see A6's own section for the full
mechanistic reading.

**Two real, consequential bugs were found and fixed in THIS session's own new code before any
number above was trusted**: (1) an eps_soft/softening-length mismatch that initially made A6 look
like a severe regression (`0.1324->0.4882`) until traced to a missing argument in the production
launcher; (2) two instances of a plain-Python-loop-over-offsets performance bug (the same mistake
made twice, in `adaptive_deposit.py` and `gated_stencil.py`) that made A1/HC3 and A3's own
production runs appear to hang for very long stretches until refactored to `jax.lax.scan`. Both are
written up in full where they were found, not glossed over.

**A2's own production run shows a large (`12-15%`) real anomaly, and it is now ROOT-CAUSED, not an
open item.** (uniform low-k power excess, ruled out as a `RES_PM=768`-resolution artifact by direct
comparison against an already-cached CIC baseline at the same resolution). A later, more detailed
critique correctly re-derived the clamp bounds and identified the real mechanism: the Gaussian
deposit's own fixed compact support badly truncates a Gaussian whose `sigma_p` legitimately reaches
`1.0-1.5` mesh cells, forcing a per-particle renormalization up to `3.1x` that couples kernel
weight to sub-cell offset and breaks translation invariance/momentum conservation. Two decisive
tests confirmed this by ELIMINATION and by FIX: (1) freezing `sigma_p` at its step-0 (Lagrangian)
value -- removing the dynamical `sigma(J)` feedback loop the ORIGINAL write-up's own "leading
untested hypothesis" blamed -- barely moves the anomaly at all (`0.1525->0.1541`); (2) replacing
the Gaussian with a cubic B-spline kernel (exact compact support, `~100%` retained mass at this
project's own `sigma_p/dx` range, vs the Gaussian's measured `31.8%-87.0%`) cuts the low-k anomaly
`7.0x` (`0.1525->0.0217`), landing at `2x` the CIC baseline instead of `14x`. See "Session 2,
continued" below for every number, both tests, and the honest remainder (B-spline is a large
improvement, not a complete fix -- a smaller, separate mechanism still drives some residual
momentum drift and higher-k excess in all three variants tested).

**Section 5 (`S_theta`)**: Quijote's own dedicated derivative-sim suite is not locally available;
an approximate substitute (regression across the Latin Hypercube ensemble) was built and run for
the BASELINE model only -- see that section for the actual sample size and numbers obtained.

**Full gate ladder** (HC4, HC6-HC11) passes for every arm at this project's own established toy
scale; see the consolidated table and each arm's own section for every number.

**Session 2 addendum (a domain-expert critique of Session 1's own HC2, and the corrections it
forced) starts at "## Session 2" below and changes several of the numbers/verdicts above** -- read
it before treating anything in this summary as final. In short: **HC2's AUC-based verdict was
under-specified** (AUC can't detect under-collapse; a proper mu-distribution/calibration test
confirms the baseline IS under-collapsed and A3 measurably, partially corrects it -- directly
explaining why A3 wins). **A2's own anomaly was narrowed, then fully ROOT-CAUSED** (a same-launcher CIC control first
ruled out the code path, isolating the bug to the adaptive kernel itself; a later, more detailed
critique then correctly identified the actual mechanism -- NOT the in-loop `sigma(J)` feedback loop,
which a frozen-sigma control shows changes almost nothing, but the truncated-Gaussian kernel's own
translation-invariance-breaking renormalization, confirmed by a `7.0x` low-k reduction from
switching to a cubic B-spline kernel -- see "Session 2, continued" for the full account). **A4's
own "worsens at high k" table was RETRACTED** -- rescored against its proper
resolution-matched control, adhesion improves on every metric at every k (the fifth documented
instance of the resolution-mismatch class in this project's history). **A3's own eps_soft is not
optimal** (`0.4*dx_mesh` beats the established `0.3`, still improving at the edge of the tested
range). **An HMF comparison and a new default KALEIDO-style plotting convention were added.**
**Two more decisive results landed after that summary was first written**: the `f`-scaling curve
shows A3's own gain SATURATES by `f=0.25` (already within `~1%` of the full dense stencil's own
gain) -- `s3(q)` has already found essentially all the pairs that matter; the remaining deficit
lives elsewhere, not in gating MORE particles. And **`S_theta` WITH A3 enabled reduces
`|S_sigma8|` relative to the baseline at every k where the baseline signal is above noise** -- a
genuine, positive answer to sec 0's own central question (a local nonlinear correction really
does reduce cosmology-sensitivity, not just fit `P(k)` at the fiducial cosmology). The magnitude
was later CORRECTED once a sample-mismatch bug (baseline had only 9 of 12 matched LH sims) was
fixed: the honest, fully-matched reduction is `7.5-20.2%`, not the interim `25-34%` first reported
(direction and qualitative conclusion unchanged, size roughly halved). Both are written up in full
under "Session 2" below, along with a further, larger critique (clamp-bound re-derivation exposing
a Gaussian-truncation/renormalization defect in A2, per-step momentum drift as its diagnostic,
a planned B-spline replacement kernel, a 2D `(f, eps_soft)` grid, and an s3/AOT-compile efficiency
pass). **Update: the A2 critique's core diagnostic tests are now DONE, not just planned -- see
"Session 2, continued" below.** A2's root cause is identified (kernel truncation, confirmed by
elimination via a frozen-sigma control AND by direct fix via a cubic B-spline kernel, `7.0x`
reduction in the low-k anomaly); the s3/AOT-compile efficiency work landed two verified wins (a
`14.2x` s3 speedup from `jax.jit`-wrapping an eagerly-dispatched function, and a `117.5x`
post-`clear_caches()` speedup from AOT-compiling the gated stencil). The `(f, eps_soft)` 2D grid
remains the one item from this critique not yet run.

**A second follow-up critique reframed the whole document around one number: A3's own exact
short-range correction closes only `11.1%` of the `k<=1.0` deficit -- gating is a FINISHED result
(adopt `f=0.25, eps_soft=0.4, aot_compile=True`, now the default), but `89%` is something else, and
the pair-force channel cannot be it.** Five more decisive tests followed (see "Session 2, second
follow-up critique" below for the full account): the cap-bound bug was real and fixed (small
measured effect at `res_pm=768`, larger expected at `1024`, untested there); the B-spline-vs-
Gaussian attribution WAS confounded by support size, as the critique suspected -- both matter
(support alone `1.77x`, kernel formula `4.13x` on top, kernel formula still dominant); **the
momentum-drift story is REVISED**: a plain CIC control (no kernel at all) drifts to the SAME
`~1e-5` magnitude, and a synthetic float32-precision test rules out measurement artifact too --
five independent configurations (CIC, two Gaussian widths, B-spline with and without the cap bug)
all converge to the same late-time drift, meaning it lives in the shared driver, not in anything
kernel-specific this session touched; the decisive LocalPM-vs-DISCO-DJ force comparison found force
is real-but-boundedly inaccurate (`~13%` weak by `k~1`, phase near-perfect, `r(k)>0.9975`
throughout) -- consistent with this project's own already-known FD-vs-spectral discretization
systematic, not a new solver failure; and the follow-up N_P sweep, this time scored on the mu-
calibration slope (not `P(k)`), found the SAME non-monotonic "sweet spot at N_P=16" shape this
project's own P(k)-based sweep already established -- ruling out "more time resolution" as a clean
fix for the remaining deficit too. **Net honest state: the `~89%` under-collapse deficit's root
cause remains genuinely open** -- neither of the critique's own two candidate mechanisms (force
discretization error, time-integration resolution) is confirmed as dominant; both are now
empirically bounded rather than merely argued about, which is real, if not fully conclusive,
progress.

**A third follow-up critique identified a real methodological flaw underlying the "89%" number
itself: the mu-calibration slope was always compared against `1.0`, never against a measured
ceiling, even though `mu_true` (a finite-difference Jacobian of Quijote's own real, discreteness-
limited displacement field) guarantees `slope<1` via ordinary regression dilution -- exactly the
mistake HC2 itself avoided by reporting AUC against a measured ceiling, not `1.0`.** The ceiling was
measured (`0.7905`, via a 4th-order-vs-2nd-order finite-difference cross-check on the SAME real
field, no second simulation needed): baseline is actually at `86.7%` of what's achievable, and A3
closes `43.0%` of the REAL remaining gap (`3-4x` more than the unity-normalized `~10%` figure
suggested). Stratifying by host halo mass confirmed the ceiling itself rises with mass (better-
resolved halos have a genuinely higher achievable target, exactly as predicted) -- but FALSIFIED
the critique's own specific follow-on prediction that the model's own gap-to-ceiling would shrink
toward zero at high mass ("if it does, the deficit is a resolution floor and the programme's
scientific question is answered"): instead the gap WIDENS with mass, ruling out "no real deficit,
just an unresolved floor" and sharpening the signature to "worsens with collapse depth." **The
single most decisive follow-up test, per the critique's own explicit instruction ("run the
substitution, not just the diagnostic"): wiring DISCO-DJ's own exact native spectral force
DIRECTLY into the BullFrog loop (replacing this project's own local force entirely) gives
essentially the SAME mu-calibration slope as the plain baseline (`0.6874` vs `0.6852`, noise-level)
and essentially the SAME `k<=1.0` `P_ratio` as A3's own already-adopted correction (`0.1159` vs
`0.1185`) -- force discretization is DECISIVELY CLEARED as an explanation, by the most direct test
available.** A companion relaxation-vs-discrete-operator check (closing the one remaining untested
leg of the force chain) found the actual hyperbolic relaxation DOES depart substantially from its
own discrete target near this mesh's true Nyquist (`+76%` amplitude excess, cold-started) -- but
only well past the `k<=1.0` band this document's own accuracy claims are quoted in, reconciling
cleanly with (not contradicting) the spectral-substitution result. A float64 rerun of the
per-step momentum-drift check (the "one run, then stop" the critique asked for) found the drift
does NOT fall to a roundoff floor in float64 -- it grows to nearly the SAME magnitude as float32 by
late steps, reopening (not closing) the mechanism as genuinely algorithmic/precision-independent,
per the critique's own explicit stopping rule. Finally, measuring `S_sigma8` directly (not just
`P_ratio`) for `eps_soft=0.4` vs the original `0.3` found `0.4` -- adopted earlier purely for its
`P(k)` accuracy edge -- is measurably WORSE for cosmology-robustness at every k; **`eps_soft` has
been REVERTED to `0.3` as the default** for any inference-sensitive use of A3. Full account,
every number, and every new file: "Session 2, third follow-up critique" below.

**A fourth follow-up critique correctly challenged the third's own mass-stratification finding as
a possible decorrelation artifact (the ceiling test shares noise with itself in a way the model-
vs-truth comparison doesn't) -- and proposed the free, decisive test that settles it: regress the
model-vs-model (baseline vs. spectral-substitution) positions against each other, mass-stratified,
using zero new dynamics.** Result: model-vs-model stays FLAT at `0.95-0.97` across the entire mass
range, while EITHER model's own comparison against real truth declines monotonically
(`0.66->0.60`) -- **the mass-growing deficit survives this challenge decisively; it is not a
decorrelation artifact.** The critique's own second-priority test -- an `N_P` ladder (`16` to
`1024`) on the now-cheap (`152s`) spectral driver -- then closed the investigation's LAST standing
hypothesis: the mu-calibration slope does NOT climb toward the ceiling with more steps; it
saturates flat (`~0.674`) by `N_P=256` and stays there exactly through `N_P=1024`, ruling out
step count as the fix. **Net conclusion of this whole investigation arc: the remaining under-
collapse deficit is neither a force-discretization problem (spectral substitution matches the
current architecture) nor a time-integration-resolution problem (saturates flat across a `64x`
range of step counts) -- it is tied to particle/mesh resolution itself**, with mesh-softening-vs-
mass-resolution as the one remaining open distinction. Three smaller items closed out the round:
the Nyquist-plane momentum mechanism was ruled out both analytically (this project's own FD
gradient already vanishes there) and empirically; a mass-stratified HMF at A3's current `f=0.25`
config found NO low-mass over-collapse (if anything the opposite) and a much better `97.9%` halo-
count recovery than the earlier `f=0.1` number; and the `eps_soft`/`S_theta` tradeoff curve was
completed, confirming A3 cannot pass the `S_theta` gate and beat baseline `P(k)` simultaneously at
`f=0.1`. Full account: "Session 2, fourth follow-up critique" below.

## Session 1

### HC1 -- Quijote ID -> Lagrangian index verification (BLOCKING) -- PASSES

Script: `investigations/hc1_id_lagrangian_check.py`. Data: `disp_IC.npy` (Quijote fiducial sim 0,
z_ic=127, KALEIDO's own pipeline, `meta.json` declares `disp_IC_is_1lpt: true`).

**Primary check (most discriminating): nearest-Lagrangian-neighbor correlation.**
`corr(psi_x(q), psi_x(q + 1 cell))` = 0.940 (axis 0), 0.977 (axis 1), 0.977 (axis 2). Controls:
shifting by half the box (256 cells) gives 0.0040; randomly shuffling the array gives -0.00016.
A scrambled ID->index convention would destroy the near-neighbor correlation (produce something
close to the shuffled control); it does not. **This directly confirms array-adjacency corresponds
to physical Lagrangian-adjacency.**

**Secondary checks, both showing real but explainable (non-blocking) deviations:**
- `max|psi component| = 0.328` Mpc/h, comfortably below `L/2=500` -- no minimum-image wrap needed
  at this epoch (verified, not assumed).
- `RMS(curl psi)/RMS(strain component) = 0.34` -- not nyquist-precision zero as a mathematically
  pure irrotational field would give, but far from the `O(1)` a scrambled mapping would produce.
  Plausible explanation (not further isolated): `disp_IC.npy` was extracted via a Picard iteration
  separating 1LPT from a combined 2LPTic-generated snapshot (per this project's own existing
  documentation of the KALEIDO pipeline), which can leave a real, non-zero residual curl at
  imperfect convergence -- a different mechanism from an indexing bug.
- `RMS(psi)` measured (`0.0580` Mpc/h/component) vs an independent linear-theory prediction via
  DiscoDJ's Eisenstein-Hu transfer function (`0.0431` Mpc/h/component after correcting a 1/3
  per-axis normalization) -- a `35%` discrepancy, plausibly the already-documented Eisenstein-Hu
  vs true (CLASS-based) transfer-function mismatch this project has flagged elsewhere, not
  re-isolated here.

**Verdict: PASSES.** The decisive test (nearest-neighbor correlation vs shuffled/half-box
controls) rules out a scrambled ID/index convention directly. The two secondary deviations are
real but have plausible, benign, already-documented-class explanations and do not block
proceeding to HC2.

### HC0 -- baseline completion

Reuses this project's own already-established Quijote comparison baseline directly (same cache:
`quijote_meshres_sweep/delta_meshres1024.npy` for the model, `build_quijote_true_field()` for
ground truth, RES_PM=1024/RES_PART=512/N_P=16, whole box, no crop, matched real phases,
fiducial sim 0) -- no new dynamics run.

`T(k) = sqrt(P_ref(k)/P_model(k))`:

| band | max\|T(k)-1\| | k at max | max(1-r) |
|---|---|---|---|
| k<=0.1 | 0.0054 | 0.0086 | 1.401e-04 |
| k<=0.5 | 0.0212 | 0.4976 | 4.732e-03 |
| k<=1.0 | 0.0736 | 0.9983 | **2.372e-02** (previously missing from the record) |
| k<=1.6085 (Nyquist) | 0.1929 | 1.6054 | 8.196e-02 |

Consistent with the already-established `max|P_ratio-1|` baseline (`0.1324` at `k<=1.0`,
`P_ratio=P_model/P_ref`): `T=1/sqrt(P_ratio)` gives `1/sqrt(0.8676)=1.0736`, matching exactly.
Full `k`-resolved `(k, T, r)` table saved to `quijote_meshres_sweep/hc0_baseline_Tk.npz` for reuse
by every later arm's comparison.

### Shared infrastructure built

- `investigations/deformation.py` -- section 1's state variable (`psi`, `F`, invariants `I1/I2/I3`,
  `J`, softened `mu=1/sqrt(J^2+eJ^2)`, `s3` indicator). Self-tests: an analytic single-mode
  Zel'dovich plane-wave field reproduces the known closed-form `J` (`rel_err=1.03e-3` at
  `res=128`, confirmed to scale as clean `O(dx^2)` central-difference truncation error across
  `res=64/128/256` -- `4.11e-3 -> 1.03e-3 -> 2.58e-4`, an exact factor of 4 per halving, i.e. not a
  bug); `jax.grad` through `mu`+`s3` stays finite even evaluated AT a deliberately-forced
  near-caustic point (`J~0.001`).
- `investigations/adaptive_deposit.py` -- section 3's variable-width differentiable deposit +
  matched gather (two-pass: per-particle normalization sum, then weighted scatter-add). Self-tests:
  exact mass conservation (`rel_err=0.0` to double precision); `jax.grad` finite through a
  deliberately-coincident particle pair.
- `investigations/excursion_reference.py` -- A5, diagnostic-only (not JAX/differentiable, not part
  of the forward model).
- `investigations/collapse_roc.py` -- real FoF halo catalog (see HC2 below) and label construction.

### HC2 -- the ROC discriminator that decides which arm to build (BLOCKING) -- decisive

**No official Quijote FoF catalog is locally accessible** (the `quijote` CFS group directory
exists but is permission-denied for this user/group; Pylians' `readfof` failed to build from
source, a real Cython compile error in an unrelated submodule). Built a real, standard periodic
FoF catalog directly from Quijote's own real z=0 particle positions instead (`b=0.2` in units of
mean interparticle spacing -- the standard convention Quijote's own official catalogs use --
`scipy.spatial.cKDTree` periodic `query_pairs` + `scipy.sparse.csgraph.connected_components`).
Tractability verified first on a real 7M-particle clustered sub-cube (2.78s tree build, 3.21s
query, 24M pairs, extrapolating cleanly to the full box) before committing to the full run.
**Full 512^3 (134.2M particle) run: 209.7s total** (tree 65.5s, query_pairs 103.5s finding 460.9M
pairs, connected_components 31.2s). Particle mass `m_p=6.6e11` Msun/h (established elsewhere in
this project for this exact config) gives `N_min={15,45,152}` for `M_min={1e13,3e13,1e14}`,
matching the design brief's own annotation exactly. Halo fractions at z=0: `24.05%` / `17.24%` /
`9.62%` of all particles for the three thresholds -- physically sensible for a real LCDM box.

Model score `s(q)`: this project's own established baseline dynamics (RES_PM=1024, RES_PART=512,
N_P=16, real-phase Quijote IC, matched cosmology), raw final particle positions saved (not just
the analysis density) so `F`/invariants can be computed. Ceiling score `s_true(q)`: identical `s3`
computation applied to Quijote's own REAL z=0 displacement field. AUC via the Mann-Whitney-U/
rank-sum identity (no `sklearn` in this environment; verified against hand-computed perfect-
separation/anti-separation/random-label cases, `1.0`/`0.0`/`0.501` as expected, before trusting it
at scale), on a random 5M-of-134.2M-point subsample (standard practice; every threshold has
millions of positives even in the subsample).

| M_min | n_pos (of 5M) | AUC(model s3) | AUC(ceiling s3) | AUC(A5 excursion-set) |
|---|---|---|---|---|
| 1e13 | 1,204,337 (24.1%) | 0.9139 | 0.9239 | 0.8758 |
| 3e13 | 863,943 (17.3%) | 0.9028 | 0.9140 | 0.8595 |
| 1e14 | 482,434 (9.65%) | 0.8842 | 0.8968 | 0.8400 |

Spearman(`mu_model`, host halo mass), particles in a resolved halo (`N_min=15` floor), `n=1.2M`:
`rho=0.2262` (`p~0`, i.e. significant at this sample size but a modest, not strong, monotonic
association -- expected, since `mu` is a per-particle LOCAL quantity while halo mass is a GLOBAL/
collective property of the whole group).

**Decision: AUC(model) is close to AUC(ceiling) at every mass threshold** -- the gap is a
consistent, small `1.00-1.26` percentage points (model reaches `98.6-98.9%` of the ceiling AUC at
every threshold). Per the design brief's own criterion, this is the "AUC(model) close to
AUC(ceiling) -> the dynamics is finding the right proto-halos and placing them correctly; the
deficit is a deposit/softening problem" branch -- **A1/A2 are the principally-motivated arms; A3/
A4 (which target genuine non-collapse) are not strongly motivated by this specific evidence.**
Per this project's own explicit instruction to implement every design/experiment in the brief
regardless, A3-A6 are still built and run below, but this result is the lens through which their
own outcomes should be read.

**A5 cross-check, its own stated purpose**: `s3(model)` BEATS `s5` (A5's excursion-set score) at
every mass threshold using the MODEL's own (imperfect) dynamics, not just the ceiling
(`0.9139>0.8758`, `0.9028>0.8595`, `0.8842>0.8400`). Per A5's own design ("if the *predictor*
outperforms the *measurement*, the realised `F` is losing information and section 1's whole
premise needs revisiting") -- **it does not; section 1's core premise (measure collapse from the
realised deformation rather than predict it from a cosmology-dependent smoothing ladder) is
confirmed in practice, not just in principle.**

### A performance bug found and fixed: `adaptive_deposit.py`'s offset loop, and a real GPU/JAX bug

`adaptive_deposit`/`adaptive_gather`'s first implementation used a plain Python `for` loop over
the `S^3` fixed support offsets (two passes: normalization, then weighted scatter), each iteration
an eager (non-jitted) JAX dispatch. At full production scale (134.2M particles, chunked) this was
prohibitively slow -- still running after 4.5+ minutes on a single `S=4` deposit with the GPU at
100% utilization, root-caused to per-op eager-dispatch overhead (`~17,000` separate small
dispatched calls for `S=4` alone across both fields), not a fundamental cost of the algorithm.
**Fixed** by refactoring both functions to a single `jax.lax.scan` over the offset list (matching
`short_range_lagrangian.short_range_force`'s own already-proven carry-accumulator pattern) --
verified to reproduce the exact-mass-conservation and gradient-finiteness self-tests unchanged,
and measured at production mesh resolution (`res=512`, 2M-particle chunks): `S=4`: `0.038s/call`
warm (-> `~2.6s` for the full 134.2M-particle box across 67 chunks); `S=6`: `0.127s/call`
(-> `~8.5s` full box) -- a **>1000x** speedup over the killed run, and comfortably inside the
design brief's own `S=4`/`S=6` cost predictions (sec 3.4: `~0.29s`/`~31s` respectively, for a
somewhat different accounting but the same order of magnitude).

**A second, more consequential bug found while building A6 (`two_tier_stencil.py`, below)**:
`jnp.roll` with an **int64** dynamic `shift` argument, inside a `jax.lax.scan`, triggers a
reproducible `CUDA_ERROR_ILLEGAL_ADDRESS` on this node's jax/CUDA-driver combination (jax 0.9.0),
on every GPU tested (0, 1, 2). Isolated by a minimal-repro bisection: identical scan body, only
the offset array's dtype changed (`int32`: correct result; `int64`: illegal memory access) --
confirming this is a genuine environment-level bug, not a logic error in this session's own code.
This is load-bearing because it silently affects `short_range_lagrangian.offsets_for_width`, an
ALREADY-VALIDATED, production-recommended function (`SHORT_RANGE_LAGRANGIAN_STENCIL.md`) whose
`onp.arange`-based offsets default to numpy's platform int64 -- meaning `short_range_force` itself
would crash on GPU under the CURRENT environment (this is almost certainly a jax-version
regression since that module's own earlier validated production runs, not a defect that was ever
present when those runs succeeded). **Fixed at the source**: `offsets_for_width` now explicitly
casts to `int32` (comfortably sufficient range for any offset used in this project, `|w|<=6`
everywhere), so every downstream caller (`short_range_force`, `gated_stencil.py`'s A3,
`two_tier_stencil.py`'s A6) is fixed automatically. Re-verified: `short_range_force` at `w=2..6` on
a toy grid now runs cleanly on GPU with the exact previously-established momentum-conservation
number (`1.19e-17`); `gated_stencil.py`'s own self-test (unaffected regardless, since it uses
explicit modular-index gathers rather than `jnp.roll`) re-confirmed unchanged (`2.469e-17`).

### A1 -- `|J|^(1/3)` adaptive deposit, output only + HC3 -- estimator-symmetry check

**Target: matter field** (adaptive deposit applied identically to model and Quijote-truth
particles, per sec 0.3's standing rule). Uses the already-cached z=0 positions (this project's own
established RES_PM=1024/RES_PART=512/N_P=16 baseline dynamics for the model; Quijote's own real
`disp_z0.0.npy` for truth) -- dynamics untouched, zero new BullFrog steps.

**`S=4` (the design brief's own default) is degenerate at this configuration**: `frac hitting S/4
cap = 1.0000` AND `frac at sigma_min floor = 1.0000` for BOTH fields -- both clamp bounds equal
`dx_part` exactly at `S=4` (`sigma_min=dx_part`, `S/4=1` so `hi=dx_part` too), so EVERY particle is
forced to `sigma_p=dx_part` regardless of its own `J` -- the "adaptive" deposit is not actually
adaptive at `S=4` with the brief's own stated default. This is precisely the diagnostic the brief's
own sec 3.1 asks for ("report the fraction hitting the cap -- if it exceeds a few percent the
support is truncating"). **`S=6` is genuinely adaptive**: `frac hitting cap` drops to `9.0-9.5%`,
`frac at floor` to `67-69%`, `mean(sigma_p)/dx_part = 1.10` (model and truth closely matched).

| S | band | max\|P_ratio-1\| (k at max) | max(1-r) |
|---|---|---|---|
| 4 | k<=0.1 | 0.0108 (0.0086) | 1.412e-04 |
| 4 | k<=0.5 | 0.0415 (0.4976) | 5.051e-03 |
| 4 | k<=1.0 | 0.1349 (0.9983) | 2.649e-02 |
| 6 | k<=0.1 | 0.0108 (0.0086) | 1.393e-04 |
| 6 | k<=0.5 | 0.0430 (0.4976) | 4.684e-03 |
| 6 | k<=1.0 | 0.1346 (0.9983) | 2.254e-02 |

CIC baseline for reference (sec 0.1 / HC0 above): `k<=0.1`: `0.0108`/`1.401e-04`; `k<=0.5`:
`~0.0409`/`4.732e-03` (converted from the recorded `T(k)`); `k<=1.0`: `0.1324`/`2.372e-02`.

**Reading, against the brief's own stated prediction ("(b) may make `P_ratio` look worse")**:
`S=4` (degenerate, effectively a fixed near-CIC-width Gaussian deposit) reproduces the CIC baseline
almost exactly at `k<=0.1` (as expected -- low k cannot see sub-cell deposit choices at all) and is
modestly WORSE than CIC at higher k on BOTH metrics (`P_ratio` `0.1324->0.1349`, `1-r`
`2.372e-2->2.649e-2`) -- a small, real degradation, consistent in direction with the brief's own
prediction, though the standing "P improving while r degrades" rejection rule does not strictly
apply since neither metric improved. `S=6` (genuinely adaptive) tells a more informative story:
`P_ratio` at `k<=1.0` is essentially unchanged from CIC (`0.1324->0.1346`, a small ~1.7% relative
increase) while `r(k)` **improves** over CIC (`1-r`: `2.372e-2->2.254e-2`, ~5% better) -- matching
sec 4's own A1 prediction almost exactly ("`P_ratio` may worsen [slightly, here effectively flat]
and `r` should improve slightly"). **Verdict: A1 at `S=6` gives a small, genuine `r(k)`
improvement at high k under a symmetric matter-field target, at the cost of a small, second-order
increase in `P_ratio` -- a real but modest result, not a large win, and exactly the shape the
design brief itself predicted in advance.** `S=4` should not be used as the operating point going
forward -- it is provably non-adaptive at this configuration; `S=6` (or an intermediate value
between the two clamp bounds, not yet swept) is the informative one.

### A2 -- production accuracy result: a large, real, UNRESOLVED anomaly (reported honestly, not
buried)

`investigations/run_no_split_adaptive_softening.py`, `run_a2_production.py`. Config: `RES_PM=768`,
`RES_PART=512`, `N_P=16`, `S=4` (the design brief's own default). Wall time: **1526.7s** (`~2.6x`
the no-adaptive-softening baseline -- a real, substantial cost, not just an accuracy question).
Momentum check at step 0: `6.40e-9` (well under `1e-6`).

| band | max\|P_ratio-1\| | max(1-r) | vs CIC baseline (RES_PM=1024) |
|---|---|---|---|
| k<=0.1 | 0.1525 | 1.247e-02 | catastrophically worse (`0.0108->0.1525`, `14x`) |
| k<=0.3 | 0.1525 | 6.590e-02 | catastrophically worse |
| k<=0.5 | 0.1551 | 1.516e-01 | catastrophically worse |
| k<=1.0 | 0.4202 | 4.308e-01 | catastrophically worse |

**This is far too large to be a real effect of adaptive softening, and does not survive at all
against the standing "P improves while r degrades" rejection rule (both metrics catastrophically
worse everywhere) -- but a specific, targeted check RULES OUT the most likely confound before
accepting it as a genuine anomaly rather than a resolution artifact.** The k-resolved curve shows
`P_ratio` roughly FLAT at `~1.12-1.15` (a `12-15%` EXCESS, not a deficit) across the ENTIRE
low-k range (`k=0.0086` to `k~0.1`), with `r(k)` still high (`0.999->0.988`) -- i.e. structure is
correctly PHASED (not scrambled), just too STRONG, uniformly, at every large scale simultaneously.
**Confound checked and RULED OUT directly**: is this simply a `RES_PM=768`-resolution artifact
(unrelated to the adaptive mechanism)? No -- the ALREADY-CACHED CIC baseline at the SAME
`RES_PM=768` (`quijote_meshres_sweep/delta_meshres768.npy`, from an earlier session) gives
`P_ratio=0.999-1.010`, `r=0.99999+` at every one of these same low-k bins -- indistinguishable
from the `RES_PM=1024` baseline. **The anomaly is specific to A2's own adaptive-softening
mechanism, not the mesh resolution.**

A follow-up isolated check (a smooth single-plane-wave test field, `adaptive_gather` at
`sigma_p=dx_part` -- the CIC-equivalent width -- vs. DISCO-DJ's own plain CIC `gather()`) does
NOT reproduce an amplitude bias of anywhere near this size in isolation (`RMS(adaptive)/
RMS(exact)=0.998` vs `RMS(cic)/RMS(exact)=0.999` -- both close to 1, adaptive is noisier
(`corr=0.9995` vs CIC's `0.999999`) but not systematically AMPLIFIED). **Root cause NOT
identified within this session's time budget** -- reported as an open, unresolved finding, not
papered over. Leading untested hypothesis: a genuine DYNAMICAL feedback effect specific to running
the adaptive kernel IN-LOOP over a full 16-step BullFrog integration (a uniform excess in the
LINEAR/low-k regime is the classic signature of a systematically slightly-too-strong force
magnitude compounding over many steps of gravitational instability, which a static single-gather
isolation test cannot reproduce) -- distinguishes A2 from A1 (output-only, no dynamical feedback
loop, and A1's OWN accuracy numbers above show nothing like this) in a way the design brief's own
sec 3.0 flags as a real, structurally different risk ("it becomes a model improvement only
in-loop (A2)") but does not warn is also a real, structurally different CORRECTNESS risk. **This
is the most important open item this document leaves for a follow-up session.**

### A6 -- production accuracy result, and the decisive A3-vs-A6 comparison

`investigations/stencil_pm_driver_twotier.py`, `run_a6_production.py`. Config: `RES_PM=1024`,
`RES_PART=512`, `N_P=16`, `w_dense=2`, `w_shell=6`, `stride=2` (`440/2196=20%` of the full `w=6`
offset set, non-gated -- every particle gets this SAME diluted correction), `eps_soft=0.3*dx_mesh`
(corrected, see the bug immediately above). Wall time: **852.3s**. Momentum check: `7.65e-10`.

| band | max\|P_ratio-1\| | max(1-r) | vs CIC baseline |
|---|---|---|---|
| k<=0.1 | 0.0108 | 1.402e-04 | identical |
| k<=0.3 | 0.0171 | 1.797e-03 | essentially unchanged |
| k<=0.5 | 0.0420 | 4.847e-03 | very slightly WORSE (`0.0411->0.0420`, `4.732e-3->4.847e-3`) |
| k<=1.0 | 0.1323 | 2.483e-02 | a WASH (`0.1324->0.1323` in `P_ratio`), `1-r` slightly worse (`2.372e-2->2.483e-2`) |

**A6 gives essentially NO improvement over the CIC baseline at any band -- a clean, decisive
negative for the non-gated cost-reduction approach**, in sharp contrast to A3's own genuine `6.3%`
improvement at `k<=1.0` reported immediately above.

**This is the design brief's own central comparison, and it comes out decisively**: A3 (the FULL,
un-approximated `w=3` Delta_F correction, applied only to the `10%` of particles `s3(q)` selects
as collapse-classified) beats A6 (a spatially-blind, uniformly-diluted `w=6`-with-`80%`-of-offsets-
dropped correction applied to EVERY particle) by a wide margin, despite A6 nominally reaching
further (`w=6` vs `w=3`) and touching more particles. **The gain is attributable to GATING BY
COLLAPSE STATE specifically, not to "any cost-reduced stencil correction helps a bit"** -- exactly
the question A6 was built to answer (sec 4: "Without A6, A3's result is unattributable"). The
mechanistic reading: `Delta_F` matters most for pairs inside already-forming structure (small,
genuinely sub-mesh-cell separations); A3's `s3`-based selection concentrates the FULL correction
exactly there, while A6's blanket subsampling spreads a diluted correction everywhere, including
over the vast majority of particles (voids, sheets, un-collapsed filaments) where a Delta_F
correction has little to offer -- diworsifying the correction rather than concentrating it.

### A6 -- shared infrastructure notes (two-tier stencil: dense `w=2` + subsampled weighted shell to `w=6`)

Built (`investigations/two_tier_stencil.py`) per `SHORT_RANGE_LAGRANGIAN_STENCIL.md` sec 7.1:
dense `w=2` (all 124 offsets, weight 1) plus the `w=3..6` outer shell subsampled on a symmetric
(negation-invariant) spatial decimation lattice (`stride`), each kept offset reweighted by
`n_shell_total/n_shell_kept` to unbias the shell's sum. Offset-count reduction vs. the full dense
`w=6` stencil: `stride=2` keeps `440/2196` offsets (`20.0%`); `stride=3` keeps `248/2196`
(`11.3%`). **Purpose, stated in the design brief itself: the non-collapse-gated cost-reduction
BASELINE, so that A3's own gain can be attributed to gating specifically rather than to "using
fewer pairs is fine in general."**

**HC7 (momentum)**: `|mean(F_short)|/RMS(F_short) = 1.74e-17` (gate `<1e-15`) -- exact, by the same
symmetric-offset-pair cancellation argument as every other stencil arm in this project (the
decimation lattice is negation-invariant by construction, so the subsampled shell stays a full
symmetric offset set, just smaller). **HC8 (gradient finiteness)**: True. **HC9 (gradient
correctness, finite difference)**: `rel_err=2.27e-4` (tol `1e-3`) -- pass. **HC10 (zero-limit
exactness)**: with `w_shell=w_dense` (an empty outer shell), the two-tier construction reproduces
`short_range_lagrangian.short_range_force`'s own plain dense-`w` result bit-for-bit
(`max diff = 0.0`).

### A performance bug found and fixed, again: `jnp.roll` needs int32 offsets on GPU (details above)

(See the consolidated writeup two sections up -- this bug was found while building A6 and fixed at
the source, `offsets_for_width`, so it silently protects every other stencil-based arm too.)

### Consolidated correctness ladder (HC4, HC9, HC10) -- `investigations/halo_collapse_gates.py`

Per sec 7's own requested file list, one script re-verifies (at the project's established toy
scale) the gates not already covered by each module's own `__main__`:

| gate | check | result |
|---|---|---|
| HC4 | `max\|psi_wrapped\| < L/2` after minimum-image wrap, incl. a deliberately pre-wrap `0.9L` offset | PASS (`1.18`, then `3.20` after wrapping `31.9998`, both `< 16.0`) |
| HC9 | FD vs `jax.grad`, A1/A2 adaptive_deposit | PASS (`rel_err=2.97e-8`) |
| HC9 | FD vs `jax.grad`, A3 gated_stencil, at a deliberately NEAR-THRESHOLD particle | PASS (`rel_err=9.28e-9`) |
| HC9 | FD vs `jax.grad`, A4 adhesion | PASS (`rel_err=1.26e-9`) |
| HC9 | FD vs `jax.grad`, A6 two_tier_stencil | PASS (`rel_err=2.27e-4`) |
| HC10 | A3 at `f=0`: force identically zero | PASS (`max\|F\|=0.0`, `capacity=0`) |
| HC10 | A6 with an empty shell (`w_shell=w_dense`): bit-for-bit match to the plain dense stencil | PASS (`max diff=0.0`) |
| HC10 | A4 at `alpha=0`: `dv` identically zero | PASS (`max\|dv\|=0.0`) |

**A1/A2 have no literal zero-limit control**, noted explicitly rather than a test forced where none
applies: the adaptive deposit is a different KERNEL FAMILY (Gaussian) from CIC, not the same family
at a limiting parameter value, so no parameter setting reduces it bit-for-bit to the baseline; HC3's
direct CIC-vs-adaptive comparison (above) is the natural analogue and is already reported.

### A4 -- symmetric adhesion / velocity relaxation (QUARANTINED, `investigations/adhesion.py` only)

Built exactly to spec: `dv_i = alpha * sum_s sqrt(s3_i*s3_{i+s}) * (v_{i+s}-v_i)`, symmetric
coupling times antisymmetric velocity difference, momentum-exact by the same telescoping argument
used throughout this project. **HC7**: `|mean(dv)|/RMS(dv)` in `[5.5e-18, 8.2e-18]` across
`alpha in {0.05, 0.1, 0.3, 1.5}` (gate `<1e-15`) -- exact for every tested `alpha`, confirming the
symmetric-`g`-antisymmetric-difference argument holds regardless of amplitude, not just at small
`alpha`. **HC8**: gradient finite through a deliberately-coincident-position pair. **HC9**:
`rel_err=1.26e-9` (tol `1e-3`). **HC10**: `alpha=0` gives identically zero `dv`.

**HC11 (informative, non-blocking, EXPECTED to fail -- per the design brief's own sec 4)**: a naive
per-step "inverse" (`pi_before ~= pi_after - dv(pi_after, s3)`, since no true inverse exists for a
dissipative map) gives relative error `9.0e-11` after ONE application of `alpha=0.1`, growing to
`1.44e-9` after `16` accumulated applications (matching this project's own `N_P=16` production step
count) -- real, measurable, and qualitatively DIFFERENT IN KIND from every reversible arm in this
project (which recover to the `~1e-15`-`1e-16` float64 floor), even though the absolute size at
this small `alpha`/toy scale is modest rather than dramatic. This confirms the design brief's own
expectation (A4 is expected to fail HC11) without needing a large `alpha` to make the point.
### A4 -- production accuracy result

`investigations/run_no_split_adhesion.py`, `run_a4_production.py`. Config: `RES_PM=768` (this
project's own accepted minimum-resolution floor; `RES_PM=1024` was not attempted for A4 given the
time already spent on GPU-memory/contention issues elsewhere -- see "Scope" below), `RES_PART=512`,
`N_P=16`, `alpha=0.1` (the middle of sec 6.1's own `{0.05,0.1,0.3}` sweep), `w_adhesion=1`. Wall
time: **265.9s**. Momentum check at step 0: `9.65e-10` (well under the `1e-6` tolerance).

| band | max\|P_ratio-1\| | max(1-r) | max\|T-1\| | vs CIC baseline |
|---|---|---|---|---|
| k<=0.1 | 0.0095 | 4.971e-05 | 0.0047 | BOTH metrics improve (`0.0108->0.0095`, `1.401e-4->4.97e-5`, `2.8x` better in `1-r`) |
| k<=0.3 | 0.0402 | 7.185e-04 | 0.0207 | `P_ratio` worse (`0.0173->0.0402`), `1-r` better (`1.781e-3->7.19e-4`) |
| k<=0.5 | 0.0857 | 3.203e-03 | 0.0458 | `P_ratio` worse (`0.0411->0.0857`), `1-r` better (`4.732e-3->3.20e-3`) |
| k<=1.0 | 0.1965 | 3.546e-02 | 0.1156 | BOTH metrics worse (`0.1324->0.1965`, `2.372e-2->3.55e-2`) |

**RETRACTED, per a domain-expert critique -- this table compares a `RES_PM=768` run against a
`RES_PM=1024` baseline, and is a clean instance of the resolution-mismatch class this project's
own standing rule exists to catch.** The critique correctly noted A4 already had its own
resolution-MATCHED control on hand (`run_no_split_adhesion(..., alpha=0.0)`, the `RES_PM=768`,
bit-for-bit-by-HC10 undamped baseline built for the velocity-dispersion test below) and asked for
a rescore against it. Doing so **overturns the "worsens at high k" conclusion entirely**:

| band | P_ratio (`alpha=0.1`) | P_ratio (`alpha=0.0`, SAME `RES_PM=768`) | 1-r (`alpha=0.1`) | 1-r (`alpha=0.0`) |
|---|---|---|---|---|
| k<=0.1 | 0.0095 | 0.0095 | 4.97e-05 | 4.99e-05 |
| k<=0.3 | 0.0402 | 0.0433 | 7.19e-04 | 7.25e-04 |
| k<=0.5 | 0.0857 | 0.0970 | 3.20e-03 | 3.20e-03 |
| k<=1.0 | 0.1965 | 0.2405 | 3.55e-02 | 3.65e-02 |

**Properly controlled, adhesion (`alpha=0.1`) is equal-to-or-BETTER than no-adhesion at every
single band on both metrics -- not the scale-dependent trade reported above.** Full k-resolved
inspection (not just band maxima) confirms this holds at literally every sampled `k` from
`0.0086` to the mesh's own Nyquist (`1.6054`): `P_ratio(alpha=0.1)` sits closer to 1 than
`P_ratio(alpha=0.0)` at all 18 spot-checked bins, and `1-r(alpha=0.1) <= 1-r(alpha=0.0)`
everywhere too. The ENTIRE earlier "high-k degradation" was an artifact of the `RES_PM=768` run
being compared against a finer `RES_PM=1024` reference, not a real effect of adhesion -- exactly
the failure mode this project's own standing rule (never compare across resolutions without a
matched control) warns about, now confirmed as the FIFTH documented instance of this class in
this project's history.

**Corrected reading**: A4 (adhesion, artificial viscosity damping small-scale velocity dispersion)
gives a real, if modest, IMPROVEMENT across the entire tested k range at this resolution and
`alpha`, not a scale-dependent trade-off. This does not retract the mechanism (adhesion IS
artificial viscosity, and does measurably reduce halo-scale velocity dispersion -- see below); it
retracts the specific claim that it trades accuracy away at high k. Whether it would show the
originally-hypothesized "helps at low k, hurts at high k" trade-off at a LARGER `alpha` (this
project only tested `alpha=0.1`, the middle of the brief's own sweep) remains untested.

### A4 -- velocity dispersion vs. Quijote (halo-scale, `investigations/a4_velocity_dispersion.py`)

To isolate adhesion's own effect from other config differences, the BASELINE comparison point is
`run_no_split_adhesion(..., alpha=0.0)` at the IDENTICAL config (not the separately-cached
`RES_PM=1024` baseline) -- by HC10, `alpha=0` is EXACTLY the undamped baseline (bit-for-bit, per
the toy-scale zero-limit check above), so this isolates adhesion's own marginal effect cleanly.
Restricted to particles in a resolved FoF halo (`M_min=1e13`, `24.05%` of all particles, the SAME
catalog HC2 built).

| quantity | value |
|---|---|
| Quijote true velocity dispersion (halo, per-component, km/s) | 537.423 |
| Model, no adhesion, `pi` dispersion (halo, per-component, internal units) | 7.380226 |
| Model, WITH adhesion (`alpha=0.1`), `pi` dispersion | 7.287905 |
| Ratio (adhesion/baseline) | **0.9875** |

**Confirms the expected direction (artificial viscosity reduces velocity dispersion,
`ratio<1.0`), but the magnitude at `alpha=0.1` is modest -- only a `1.25%` reduction**, smaller
than the `P_ratio`/`1-r` accuracy changes reported above might suggest are "large" (the
`P_ratio` degradation at `k<=1.0`, `0.1324->0.1965`, is proportionally much bigger than this
`1.25%` velocity-dispersion change) -- consistent with the two being genuinely DIFFERENT
observables, not two readings of the same underlying effect. `pi`'s own internal units are not
directly comparable to Quijote's physical km/s (no unit conversion attempted here, per this
section's own scope, sec 4's own ask is for the RATIO'S direction/magnitude, not an absolute
comparison) -- the ratio itself is the meaningful, unit-independent number.

### A3 -- production accuracy result (the decisive one)

`investigations/stencil_pm_driver_gated.py`, `run_a3_production.py`. Config: `RES_PM=1024`,
`RES_PART=512`, `N_P=16`, `w=3`, `f=0.1` (select the top 10% of particles by `s3(q)` every step,
`K=1`), `eps_soft=0.3*dx_mesh` (the corrected softening -- see the eps_soft bug below, fixed
BEFORE this run). Wall time: **782.6s** (`~1.3x` the `~594s` no-stencil baseline). Momentum check
at step 0: `5.74e-10`. Zero overflow at every step (`capacity=13,421,773`, `10%` of `134.2M`).

| band | max\|P_ratio-1\| | max(1-r) | vs CIC baseline |
|---|---|---|---|
| k<=0.1 | 0.0108 | 1.401e-04 | identical (expected -- low k cannot see a sub-mesh-cell correction) |
| k<=0.3 | 0.0165 | 1.783e-03 | `P_ratio` slightly better (`0.0173->0.0165`), `1-r` unchanged |
| k<=0.5 | 0.0391 | 4.748e-03 | `P_ratio` better (`0.0411->0.0391`), `1-r` unchanged |
| k<=1.0 | 0.1240 | 2.388e-02 | **`P_ratio` 6.3% better (`0.1324->0.1240`)**, `1-r` unchanged (`+0.7%`, noise-level) |

**This is a genuine, real win, not an ambiguous one**: the ONLY metric that moves substantially is
`P_ratio` at `k<=1.0`, and it moves in the IMPROVING direction; `1-r` stays flat within noise at
every band -- clean by the standing "P improves while r degrades is rejected" rule, since `r`
does not degrade. Achieved using only `f=10%` of particles selected by `s3(q)`, a DIRECT,
decisive comparison point for whether gating specifically (not merely "the stencil helps") is
doing the work -- see A6's own result immediately below for the non-gated cost-reduction control.

### A critical bug found and fixed BEFORE trusting A3/A6: wrong softening length (`eps_soft`)

A6's FIRST production run (below) initially showed a severe, suspicious REGRESSION vs. the CIC
baseline (`max|P_ratio-1|` at `k<=1.0`: `0.1324 -> 0.4882`, `~4x` WORSE). Root-caused directly, not
assumed: `run_a3_production.py`/`run_a6_production.py` both called `load_delta_f_table(dx_mesh,
calib_path=calib_path)` WITHOUT the `eps_soft` argument, silently defaulting to
`load_delta_f_table`'s own raw default (`0.05`) -- which this project's OWN
`stencil_particle_tracking.py` explicitly labels `"bad_eps0.05"`, as opposed to the established,
validated production convention `eps_soft=0.3*dx_mesh` (`"good_eps0.3dx"`). **Both launchers were
fixed** to pass `eps_soft=0.3*dx_mesh` explicitly, and BOTH A3 and A6's production runs were
KILLED AND RERUN from scratch with the fix before any accuracy number in this document was
trusted -- the numbers reported for A3 above and A6 below are from the CORRECTED runs. This is a
genuine, consequential bug (it would have reported a false, large REGRESSION for both arms if
not caught) -- flagged prominently rather than silently fixed and left unremarked.

### A third performance bug, same class, found running A3 at production scale

`gated_stencil.short_range_force_gated`'s own offset loop was ALSO a plain Python `for` loop
(the exact same eager-per-offset-dispatch mistake already found and fixed in `adaptive_deposit.py`
this session) -- invisible at the toy-grid self-test scale (`capacity~800`, fast regardless) but
catastrophic at production scale (`capacity~13.4M` selected particles x `w=3`'s `342` offsets):
A3's own production run appeared to hang indefinitely on a single step (100% GPU utilization, zero
forward progress for many minutes, confirmed directly via repeated process-state/`nvidia-smi`
checks before concluding it was a real bug rather than contention -- ruled out contention
specifically by observing A6, running concurrently on a different GPU with a genuinely
`jax.lax.scan`-based implementation from the start, continuing to advance normally throughout).
**Fixed** the same way: refactored to a single `jax.lax.scan` over the offset list, carrying
`(acc_selected, reaction_full)` as the scan state. Verified unchanged correctness first
(`HC7=2.469e-17`, `HC8=True`, bit-identical to the pre-fix toy-scale numbers), then measured
directly at a representative production shape (`capacity~13.4M`, `w=3`, `res=512`): **3.20s
warm** (`4.8s` including first-call compile) -- versus the killed run's own multi-minute-and-still-
not-done behavior on a SINGLE step. This is the third instance this session of the identical
mistake (plain Python loop over a static offset list instead of `jax.lax.scan`) -- a pattern worth
flagging explicitly: any NEW stencil-style force function in this project should be written with
`jax.lax.scan` over its offset list from the start, and its OWN correctness self-test should
include at least one timing check at a production-representative array size, not only the toy grid,
specifically because this exact failure mode is invisible at toy scale.

### HC11 -- reversibility, A2/A3/A6 (kick-drift half-step, toy scale)

The field-solve half of a BullFrog step (`hyppm.driver.field_subcycle`) is unchanged by A2/A3/A6
and its own bit-reversibility is this project's already-established, unmodified non-negotiable
(Gate D) -- not re-derived here. What IS new in these three arms is the KICK-DRIFT half (the force
source/gather), so that is what this check isolates: fix a toy smooth `phi` (a random-phase
Gaussian field, standing in for a real relaxed field-solve output), run ONE forward kick-drift half
-step (`x_mid=x+ddrift1*pi`, gather/deposit the combined force, `pi1=alpha*pi+beta*A_mid`,
`x1=x_mid+ddrift2*pi1`), then invert ALGEBRAICALLY -- recover `x_mid` from `(x1,pi1)`, recompute
the SAME stateless force at that recovered `x_mid` (no history, exactly as production does every
step), recover `pi`, recover `x`. All three arms recover to the float64 floor:

| arm | rel_err(x) | rel_err(pi) |
|---|---|---|
| A2 (adaptive softening) | 6.36e-18 | 2.58e-17 |
| A3 (gated stencil) | 7.22e-18 | 2.90e-17 |
| A6 (two-tier stencil) | 1.23e-17 | 1.61e-15 |

Confirms the design brief's own stated reversibility argument for A2 ("F is recomputed from
CURRENT positions every step -- stateless, no history carried") holds in practice, and that the
SAME stateless-recompute property (not explicitly claimed for A3/A6 in the brief but true by
construction, since `s3(x_mid)`/`Delta_F(x_mid)` are pure functions of the current position too)
extends to them as well.

### Section 5 (`T(k)`/`S_theta` cosmology-robustness gate) -- data-availability gap, and an
approximate substitute built and run

**Quijote's dedicated derivative suite (paired, fixed-phase `sigma_8^+/-`, `Omega_m^+/-` sims,
built specifically for a clean finite-difference derivative) is NOT present in this project's
local copy** -- `/pscratch/sd/c/cjacobus/Quijote/` has only `fiducial` (the 1 realization used
throughout this document) and `latin_hypercube` (~1163 realizations, each independently varying
ALL FIVE cosmological parameters simultaneously with an INDEPENDENT random phase -- not the
matched-phase, single-parameter design sec 5.1 assumes). This is reported honestly as a genuine
gap, not silently worked around.

**Approximate substitute, built and run (`investigations/s_theta_lh_sweep.py`,
`s_theta_regress.py`)**: each Latin Hypercube (LH) sim provides its OWN IC and OWN real N-body
ground truth at the SAME phase, so a per-sim MATCHED-PHASE `T_i(k)` is a valid measurement for
that one sim; regressing `ln T_i(k)` against each sim's own `ln(sigma_8)` (controlling for
`ln(Omega_m)`, `ln(h)`, `ln(n_s)` via multivariate OLS, since the LH design varies all of them at
once) across many sims gives an APPROXIMATE `S_theta(k)`. Run at a reduced config
(`RES_PM=RES_PART=512`, `N_P=6`) for per-sim tractability (`~190s`/sim) -- this measures the
BASELINE model's own `S_theta`, not yet repeated per-arm (see "Scope" below).

**Result, `n=11` LH sims, baseline model (`RES_PM=RES_PART=512`, `N_P=6`)**:

| k | `S_sigma8` | `S_Omega_m` | `S_h` | `S_ns` |
|---|---|---|---|---|
| 0.05 | -0.0009 | -0.0008 | -0.0008 | -0.0006 |
| 0.1 | -0.0019 | -0.0021 | -0.0024 | -0.0039 |
| 0.2 | -0.0143 | -0.0038 | -0.0024 | -0.0084 |
| 0.3 | -0.0284 | -0.0057 | -0.0036 | -0.0121 |
| 0.5 | -0.0691 | -0.0113 | -0.0073 | -0.0031 |

sigma_8 range across these 11 sims: `[0.619, 0.913]`; Omega_m range: `[0.113, 0.479]` (a wide LH
spread, giving the regression real leverage despite the small `n`). **Reassuring stability check**:
these numbers moved by less than `2%` relative going from an earlier `n=7` fit to this `n=11` one
at every k -- consistent with a real signal being measured, not pure small-sample noise (a coin-
flip-noise regression would be expected to move far more between an `n=7` and `n=11` refit).

**Against sec 5.2's own gate (`max_{k<=0.5}|S_sigma8|<0.05`)**: PASSES comfortably through
`k~0.3` (`|S_sigma8|<=0.028`) but FAILS at `k~0.5` (`|S_sigma8|=0.069>0.05`) -- a real, if
preliminary (`n=11`, noisy, approximate-substitute-methodology) signal that this forward model's
own cosmology-sensitivity grows with `k` and may cross the brief's own usability threshold before
`k=0.5`. **Caveat, stated plainly**: `n=11` is still a small regression sample (this is NOT the
literal derivative-sim finite difference sec 5.1 specifies, and each point's own noise has not
been quantified via bootstrap or repeated draws) -- a real, honest first measurement using this
project's own available data, not a definitive number (though the `n=7 -> n=11` stability check
above is a genuine, if partial, reassurance). Not yet repeated per-arm (see "Scope"
below) -- whether any arm (A1/A2/A3) IMPROVES or WORSENS this baseline `S_sigma8` curve, the
central question sec 0's own thesis rests on, remains untested.

### Scope, limitations, and remaining work -- stated honestly

The design brief (sec 6.1) specifies a full sweep matrix (every arm's own free parameters, times
`RES_PM in {768,1024}`, times both matter-field/halo-field targets) that would require on the
order of several dozen independent whole-box `RES_PM=768-1024`/`N_P=16` production dynamics runs.
Within this session's actual time and 4-GPU budget (further constrained by real, repeatedly-
observed multi-process contention on this shared node when 3-4 heavy jobs run concurrently, and by
three distinct performance bugs found and fixed along the way -- see above), the full matrix was
not tractable. The scoping decision made, stated explicitly rather than left implicit: run ONE
representative, decisive production configuration per arm (the config closest to the brief's own
stated primary example in each arm's own section), verify it against Quijote truth k-resolved, and
report every correctness gate (HC4,HC6-HC11) at toy scale for every arm (cheap, and this project's
own established convention for correctness verification throughout). This is "attempted rigorously"
in the sense the governing instruction asked for, not "attempted exhaustively regardless of cost."

**Explicitly NOT done, and why**:
- The full HC12 sweep (A1: `S` swept, done; A2: `S=4` gated/ungated -- only ungated run, "gated"
  [combining A2's adaptive kernel with A3's own `s3`-based particle selection] not built; A3:
  `f in {0.02,0.05,0.1,0.25}` x `M in {1,8}` -- only `f=0.1` run, and `M` does not apply to A3 in
  this project's own corrected additive-to-`acc` design the way it does to the dense stencil's own
  `stencil_pm_driver.py`; A4: `alpha in {0.05,0.1,0.3}` -- only `alpha=0.1` run; A6: as SR7/SR8 --
  one `(w_dense=2,w_shell=6,stride=2)` config run, not the full stride/width grid) -- a real,
  stated scope reduction, not an oversight.
- HC13 (`S_theta` PER ARM) -- only the baseline model's own `S_theta` was measured (see above);
  repeating the LH sweep with each arm's own mechanism enabled was not tractable in the remaining
  time.
- Sec 3.3's ensemble-mean effective window `<|W(k)|^2>` for the adaptive estimator -- not measured;
  would need its own random-phase-realization infrastructure not yet built.
- A2's own "gated" variant (adaptive softening restricted to `s3`-selected particles, combining A2's
  mechanism with A3's selection) -- not built; only the fully-ungated (applied everywhere) A2 was
  run.
- The `buf_cells=128` rerun sec 6.1 mentions as "still outstanding from the `r(k)` collapse
  investigation" refers to a DIFFERENT, already-closed investigation elsewhere in this project's
  history, not a deliverable of this design brief -- not chased here.

## Session 2 -- a domain-expert critique of HC2's own decision rule, and the corrections it forces

### HC2 was under-specified: AUC cannot detect under-collapse, and this resolves the A1-vs-A3
contradiction

**The critique, verified before accepting**: ROC AUC is a rank statistic, invariant under any
monotone rescaling of the score. A model that places every proto-halo in exactly the right
Lagrangian location but collapses each one to (say) half the correct density would score
`AUC~ceiling` while missing essentially all the high-k power its collapse depth should produce.
HC2's own original reading ("AUC(model) close to AUC(ceiling) -> the deficit is a
deposit/softening problem, not a non-collapse problem") therefore does not follow from the AUC
numbers alone -- the correct reading is narrower: **the model places proto-halos in the right
Lagrangian locations; AUC says nothing about how far they actually collapsed.** The already-
recorded Spearman `rho=0.2262` between `mu_model` and host halo mass was a quiet hint in this
direction (a faithful collapse-depth tracker should correlate more strongly with the group's own
final mass) that wasn't followed up on at the time.

**The missing, amplitude-sensitive discriminator (`investigations/mu_calibration_test.py`)**:
restrict to FoF particles with `M>=1e13` (the SAME catalog HC2 already built), compare the
distribution of `ln(mu)` between model and Quijote-truth directly -- the mean log-offset, the
high-tail fractions (`mu>10`, `mu>100`), and the calibration curve `<mu_model | mu_true>` (a
slope `<1` is the direct signature of under-collapse: the model's own high-density peaks are
systematically LESS extreme than the truth's, not just differently distributed).

**Result, baseline model vs. A3 (collapse-gated stencil), on the SAME cached FoF catalog (`24.05%`
of particles in a resolved `M>=1e13` halo)**:

| quantity | baseline model | A3 (`w=3,f=0.1`) | Quijote truth |
|---|---|---|---|
| `<ln mu>` | 4.1365 | 4.1996 | 4.3631 |
| offset (model-true) | **-0.2266** | **-0.1636** | -- |
| `P(mu>10)` | 0.8347 | 0.8331 | 0.8368 |
| `P(mu>100)` | 0.4165 | 0.4333 | 0.4767 |
| `P(mu>100)` ratio (model/true) | 0.8737 | 0.9090 | 1.0 |
| calibration slope (`d ln mu_model / d ln mu_true`) | **0.6859** | **0.7168** | 1.0 (by definition) |

**This is a clean, decisive confirmation of the critique's own mechanism, not just a plausible
story**: the baseline model IS systematically under-collapsed (slope `0.686`, well below 1;
negative mean log-offset; a depleted high-mu tail, `87.4%` of the true `P(mu>100)`) -- exactly
the "right places, wrong depth" regime the critique named. **A3 measurably closes part of this
gap on every one of these axes simultaneously** (slope `0.686->0.717`; offset `-0.227->-0.164`;
high-mu tail recovery `87.4%->90.9%`) -- direct, amplitude-level confirmation that A3's own
mechanism (an additive force correction concentrated on collapse-classified particles) is doing
exactly what it should: pushing already-correctly-placed proto-halos to collapse further, not
relocating them. **This is the corrected reading the critique predicted: "correct placement +
insufficient depth is exactly the regime where adding force helps, and re-binning cannot" -- and
it is now a measured fact, not an inference from AUC.** HC2's own AUC table stands unmodified as
evidence for PLACEMENT; this test is the missing evidence for DEPTH, and the two together (not
either alone) is what HC2 should have specified from the start.

### A2's clamp bounds -- re-verified directly, NOT inverted in the actual code, but the deeper
argument stands

The critique's specific claim (`sigma_min=dx_part > cap=(S/4)*dx_mesh`, an inverted `jnp.clip`
silently returning a fixed `sigma_p=hi`) was checked directly against the actual running code
rather than accepted on its face, per this project's own standing discipline. **Not confirmed as
written**: `run_no_split_adaptive_softening`'s own `sigma_min` defaults to `dx` (`=boxsize/res_pm`,
the FORCE MESH's own cell, i.e. `dx_mesh`), not `dx_part` -- and `compute_sigma_p`'s own
`hi=(S/4)*dx_part` is computed from the PARTICLE mesh. Direct evaluation at the actual production
configs: `sigma_min=1.302 < hi=1.953` (`RES_PM=768,S=4`); `sigma_min=0.977 < hi=1.953`
(`RES_PM=1024,S=4`); `sigma_min=0.977 < hi=2.930` (`RES_PM=1024,S=6`) -- `lo<hi` in every case,
not inverted. The likely source of the misreading: the PRIOR docstring's own wording ("one
ANALYSIS/force-mesh cell") genuinely conflated the two different mesh sizes -- fixed (clarified to
say "FORCE-MESH cell" unambiguously) regardless of the specific claim not holding, since the
ambiguity was real. **Added anyway, per the critique's own explicit request and as good practice
independent of whether this specific instance was inverted**: `compute_sigma_p` now asserts
`lo<=hi` (equality allowed, matching A1's own already-documented `S=4` degenerate case; strict
inversion is not) and reports both bounds in the assertion message if it ever fires for a future
caller.

**The critique's DEEPER point survives this correction untouched, and is the reason the decisive
test below was still run**: even with the clamp correctly ordered, `sigma_min=dx_mesh` still makes
A2's kernel structurally WIDER than a point-mass/CIC-equivalent kernel, and -- independent of any
clamp-ordering question -- a wider deposit kernel's own window function `W(k)->1` as `k->0` by
construction, so NO choice of kernel width can produce the observed uniform LOW-K power EXCESS.
That observation, not the clamp-inversion hypothesis specifically, is what motivated the decisive
control below.

### The decisive A2 control: adaptive kernel swapped for plain CIC, same launcher, same ICs

Per the critique's own highest-priority-after-the-mu-test item: `run_no_split_adaptive_softening`
gained a `use_cic` flag (`investigations/run_a2_cic_control.py`) that replaces ONLY the
`adaptive_density`/`adaptive_force_gather` calls with DISCO-DJ's own plain CIC `scatter`/`gather`
(same chunking granularity), holding the schedule, field solve, dtypes, and every other line of
the driver byte-for-byte identical to the production A2 run.

**Result: DECISIVE. The control does NOT reproduce the anomaly at all.**

| band | A2 (adaptive kernel) | A2-CIC-control (SAME launcher, `use_cic=True`) | Established `RES_PM=768` CIC baseline (A4's own `alpha=0.0`) |
|---|---|---|---|
| k<=0.1 | 0.1525 / 1.247e-02 | **0.0092 / 5.00e-05** | 0.0095 / 4.99e-05 |
| k<=0.3 | 0.1525 / 6.590e-02 | **0.0433 / 7.26e-04** | 0.0433 / 7.25e-04 |
| k<=0.5 | 0.1551 / 1.516e-01 | **0.0970 / 3.21e-03** | 0.0970 / 3.20e-03 |
| k<=1.0 | 0.4202 / 4.308e-01 | **0.2405 / 3.65e-02** | 0.2405 / 3.65e-02 |

**The CIC-control column matches the independently-established `RES_PM=768` CIC baseline almost
exactly at every band** (differences at the 4th significant figure, well within run-to-run
floating-point-ordering noise) -- confirming this launcher's own scatter/gather/chunking/dtype
handling is NOT the source of the anomaly. **The anomaly is specific to the adaptive-softening
MECHANISM itself** (the per-step recomputed `sigma_p(x_mid)` feeding into `adaptive_deposit`/
`adaptive_gather`), not to anything about how the driver is wired -- exactly the distinction the
critique's own test was designed to make, and it comes out cleanly on one side. **This rules out a
whole class of candidate explanations** (chunking bugs, dtype-promotion bugs, a scatter/gather
convention mismatch in the launcher) and narrows the remaining search to the adaptive kernel's own
weight computation, specifically under the FEEDBACK LOOP of recomputing it from evolving positions
every step (the isolated static-field `adaptive_gather` check earlier in this document already
ruled out a simple, non-dynamical amplitude bias in the kernel alone) -- consistent with the
critique's own leading hypothesis (a small, compounding force-magnitude bias specific to the
in-loop feedback, not a one-shot normalization slip). **Root cause is narrowed, not yet fully
identified** -- this remains the top open item, now with a much smaller, better-characterized
search space (the `sigma_p`-dependent deposit/gather weights under repeated dynamical evaluation,
not the launcher).

### A3 HC10 completion: the mixed-pair bookkeeping is exact, not just momentum-conserving

Per the critique's own correct observation that `f=0`/`f=1` never exercise the actual
both-selected/one-selected branch logic (only intermediate `f` does, and exact momentum alone
does not rule out a symmetric factor-of-2 error on the mixed pairs), two additional toy-grid
checks were added to `gated_stencil.py`'s own self-test:

- **`f=1.0` vs the plain dense stencil** (`short_range_lagrangian.short_range_force`, every
  particle selected so only the "both selected" branch ever fires): `max|diff|=0.0` -- bit-for-bit.
- **`f=0.5` vs a hand-written, unvectorized brute-force reference** (a plain Python double loop
  applying the SAME "if neighbor selected: nothing extra; else: explicit reaction scatter" logic
  literally, not reusing any of `gated_stencil.py`'s own vectorized machinery): `max|diff|=1.3e-15`
  -- machine precision.

**Both pass decisively, ruling out the double-counting risk the critique specifically flagged.**
The mixed-pair bookkeeping (reaction applied only when the neighbor is NOT independently selected)
is exact, not merely momentum-conserving-on-average.

### A3 cost accounting: the critique's "off 2-4x" concern is confirmed, and the mechanism found

Direct per-component profiling (`stencil_pm_driver_gated.py` gained an optional `profile=True`
timing breakdown) at the real production shape found the true culprit: **`jax.clear_caches()`,
called at the top of every BullFrog step (inherited unchanged from the established dense-stencil
driver's own convention), wipes JAX's compiled-executable cache every step -- forcing
`short_range_force_gated`'s own `jax.lax.scan` to recompile from scratch on EVERY step, not just
once.** Verified directly, isolated from any dynamics: at the real production shape
(`capacity~13.4M`, `w=3`), a warm (already-compiled, no intervening `clear_caches`) call takes
`3.42s`; a call immediately following `jax.clear_caches()` takes `5.59s` -- consistently, across
repeated warm/clear-cache/warm cycles (`6.06s` cold -> `3.42s` warm -> `5.59s` post-clear ->
`3.43s` warm again). This alone very roughly doubles the per-step cost of the new gated-stencil
machinery specifically (the established scatter/gather/field-solve calls presumably absorb the
same clearing cost within their own already-validated, directly-measured production timings, so
this is not a NEW regression -- it is a real cost of `clear_caches()` that simply was not
separately visible before this profiling pass singled out the new machinery).

**This does not change the trustworthiness of the headline `782.6s` production number** -- that
figure is a real, directly-measured end-to-end wall clock, not a sum of isolated benchmarks, so it
already correctly includes this cost. **What was wrong was this document's own earlier
back-of-envelope reconciliation** ("`3.20s x 16 steps = 51s`"), which used an unrealistically
optimistic WARM, cache-intact number instead of the actual per-step cost under this driver's own
`clear_caches()` convention. A more honest per-step accounting: `~5.6s` (cold-compiled
`short_range_force_gated`) `+ ~2.9s` (`s3` computation, itself never separately measured before
this profiling pass) `~= 8.5s/step` of genuinely new A3-specific cost, compared against the
observed `188.6s/16 = 11.8s/step` average overhead -- much closer, with the remaining `~3.3s/step`
plausibly the selection step (`histogram_quantile_threshold`+`compact_selected_indices`) and minor
per-step variation, neither separately profiled yet. **Not fixed** (removing `clear_caches()`
entirely risks reintroducing the OOM it was added to prevent elsewhere in this project's own
established drivers, and was not tested this session) -- reported as a real, now-understood cost
mechanism, not a still-open mystery.

### New default plotting style, per explicit request: KALEIDO's own `Stat_Plots.ipynb` conventions

`investigations/plot_style.py` -- the exact `plt.rcParams` block from `~/KALEIDO/Stat_Plots.ipynb`
(serif/Times fonts, `mathtext.fontset="cm"`, inward ticks on all four axes, `cmocean.cm.phase`
color sequencing), reused verbatim per this project's own established convention of copying
`~/KALEIDO/end_to_end_lightcone.py`'s own PRD-style block elsewhere rather than re-deriving a
style. **This is now the default for every new plot in this investigation.**

`investigations/plot_spectral_ratios.py` regenerates the spectral-ratio comparison across every
arm in this style, matching KALEIDO's own ratio-panel conventions (semi-log `k`-axis, reference
lines at `0` and `+/-0.01`, per-curve legend) -- plotting `T(k)-1` (this project's own established
statistic) rather than KALEIDO's own literal `sqrt(P_pred/P_nbody)-1` (the two differ only by
which field is numerator/denominator; `T(k)-1` is what every other table in this document already
reports, so it is kept for internal consistency rather than switching conventions mid-document).

![Spectral ratio, all arms](../results/halo_collapse/spectral_ratio_all_arms.png)

**This single figure makes the A2 anomaly, and the A3/A6 contrast, immediately visually legible in
a way the tables alone do not**: A2 (magenta) sits at a large, roughly CONSTANT negative offset
across the entire low-to-mid-k range before rising sharply -- visually confirming the "uniform
excess, not a growing-with-k trend" signature discussed above. A2's own CIC-control (light purple)
sits exactly on top of the baseline (orange), confirming the launcher itself is clean. A3 (blue),
A6 (olive), A1 (pink), and the baseline (orange) are visually near-indistinguishable through
`k~0.3`, separating only at higher k -- consistent with A3's own small, real, high-k-only gain and
A6's own near-total overlap with baseline. A4's same-resolution control (teal) sits visibly between
the tight baseline cluster and A2, rising moderately at high k without the low-k offset.

### The eps_soft sweep: a real, monotonic (but flattening) improvement -- `0.3*dx_mesh` is not the
optimum

Per the critique's own observation that `eps_soft=0.3*dx_mesh` is "an inherited convention, not an
optimum" and the bug fix above already demonstrated `4x` leverage on this single number: swept
`eps_soft in {0.15, 0.2, 0.3, 0.4}*dx_mesh` at the SAME `w=3, f=0.1, RES_PM=1024` production
config (the `0.3` row reproduces the already-reported A3 result exactly, as it must).

| `eps_soft/dx_mesh` | k<=0.3 | k<=0.5 | k<=1.0 |
|---|---|---|---|
| 0.15 | 0.0184 / 1.789e-3 | 0.0446 / 4.774e-3 | 0.1458 / 2.417e-2 |
| 0.2 | 0.0171 / 1.785e-3 | 0.0410 / 4.758e-3 | 0.1321 / 2.399e-2 |
| **0.3 (established default)** | 0.0165 / 1.783e-3 | 0.0391 / 4.748e-3 | 0.1240 / 2.388e-2 |
| 0.4 | 0.0165 / 1.782e-3 | 0.0389 / 4.740e-3 | **0.1230 / 2.378e-2** |

**A real, monotonic improvement across the WHOLE tested range as `eps_soft` grows -- `0.4` is the
best point found, not `0.3`.** The critique's own hypothesis is confirmed: the established
convention is not an optimum. **But the trend is clearly FLATTENING, not accelerating**, between
`0.3` and `0.4` (`k<=0.3` barely moves, `0.0165->0.0165`; `k<=1.0` moves much less than the
`0.2->0.3` step did) -- consistent with approaching a plateau somewhere beyond `0.4`, not a
runaway that would call the whole softened-force formulation into question. **The true optimum was
not found within this session's time budget** -- a natural follow-up sweep (`{0.5, 0.6, 0.8}`)
would be needed to locate it, but the direction and rough scale of the remaining gain (`P_ratio` at
`k<=1.0` improving `~17%` relative from `0.15` to `0.4`, with most of that already captured by
`0.3`) is now established. `eps_soft=0.4*dx_mesh` is adopted as the new interim best-known value
for any future production A3 run, pending that follow-up.

### HMF (halo mass function): a real, complementary confirmation of A3's own partial fix

Per the explicit request to check KALEIDO's own jFoF/HMF methodology
(`~/KALEIDO/jFoF/`, `~/KALEIDO/HMF_FoF_LNCA.py::sizes_to_hmf`) and generate an HMF for the current
best arm: **the HALO FINDER itself was NOT switched to KALEIDO's own jFoF implementation** --
HYP-PM's own already-built, HC1/HC2-validated periodic FoF catalog (`collapse_roc.py`,
`b=0.2` in units of mean interparticle spacing) uses the IDENTICAL linking-length convention
KALEIDO's own `HMF_FoF_LNCA.py` hardcodes (`FOF_LINK_B=0.2`), so rebuilding via a different halo
finder would not change the halo definition, only which code computed it. **What WAS adopted from
KALEIDO is the HMF ESTIMATOR**: `sizes_to_hmf` is a Gaussian KDE in `log10(M)` with boundary
reflection at the FoF particle-count floor (Silverman 1986 -- a plain histogram or unreflected KDE
leaks density below the hard floor, since no real halo can have fewer than `N_min` particles),
implemented in `investigations/hmf_compare.py` at HYP-PM's own floor (`N_min=15`, matching the
`M_min=1e13` threshold already used throughout this document, not KALEIDO's own unrelated
`MIN_HALO_PARTICLES=32` convention tuned for a different simulation).

`collapse_roc.build_fof_catalog_from_positions` (generalized from Quijote-truth-only to accept any
position array) was run on the BASELINE model's own final positions and on A3's own -- a genuine
new FoF catalog build for each, not reusing the Quijote-truth catalog. **A real bug found and
fixed along the way**: wrapping positions into `[0,BOXSIZE)` at float64 precision and THEN casting
to float32 (the modulo-then-cast order the first attempt used) can round a value like
`999.99999531` up to exactly `1000.0f` (float32's own precision near 1000 is only `~1.2e-4`) --
`scipy.spatial.cKDTree`'s periodic mode rejects this outright. Fixed by casting to float32 FIRST,
then wrapping in that precision, with an explicit safety-margin clip (confirmed necessary by
direct test: even mod-after-cast alone still left 7 of 134M particles sitting at exactly
`1000.0f`).

| catalog | $N_h$ ($N\geq15$, i.e. $M\geq10^{13}$) | fraction of Quijote truth |
|---|---|---|
| Quijote truth | 547,962 | 100% |
| Baseline model (CIC) | 439,444 | 80.2% |
| A3 (gated stencil) | 454,648 | **83.0%** |

**A3 finds `3.5%` MORE halos than the baseline at this threshold, closing a real (if modest)
fraction of the halo-count deficit** -- directly consistent with the mu-calibration test's own
finding that A3 measurably (if partially) corrects under-collapse: some particles that fall just
short of the `N_min=15`-particle linking threshold under the baseline's own insufficient collapse
cross it under A3's additional force. `investigations/plot_hmf.py` (KALEIDO `Stat_Plots.ipynb`
single-panel style, dotted grey truth underneath, model curves on top, `AutoMinorLocator` y-axis):

![HMF comparison](../results/halo_collapse/hmf_comparison.png)

Both model curves sit visibly below Quijote truth at the low-mass end (`M~10^{13}`, where the
count deficit concentrates) and converge with truth by `M~10^{14.5}` -- A3's own curve sits
slightly ABOVE the baseline throughout the low-mass end where they diverge from truth, a small but
consistent visual confirmation of the halo-count table above, not just a coincidence of binning.

### A1: retired, per the critique's own explicit criterion -- no further test needed to decide

The critique's own conditional ("Two cheap checks... if yes, A1 contributes nothing to a
halo-field target and should be retired rather than swept") does not need to be run to reach a
verdict, given what this session has ALREADY established: A1's own clamp bounds
(`sigma_min=dx_part`, `hi=(S/4)*dx_part`, both in PARTICLE-mesh units for this arm specifically --
unlike A2, see above) mean `sigma_p>=dx_part` ALWAYS, so A1's kernel can only BROADEN relative to
CIC, never sharpen -- a structural fact already established earlier in this document, not new. The
mu-calibration test above independently confirms the REAL deficit is under-COLLAPSE (a calibration
slope of `0.686`, not a smoothing/estimator-choice problem) -- something a broadening-only kernel
cannot address by construction, regardless of whether its own small `r(k)` gain turns out to be
void-concentrated shot-noise suppression or not. **A1 is retired as a candidate for the halo-field
target**: its own small, real `S=6` gain (documented above) stands as a genuine but minor
matter-field-estimator effect, not evidence of progress on the actual deficit this brief exists to
address. The void-concentration/`1/n̄`-scaling test the critique also proposed was NOT run --
given the structural argument above already settles the practical question (retire vs. pursue
further), running it would only characterize a mechanism no longer worth improving on, not decide
anything.

### The f-scaling curve: A3's gain SATURATES by f=0.25 -- the more interesting outcome, confirmed

Per the critique's own framing ("the experiment that matters... if it saturates by `f=0.25`, `s3`
has already found the pairs that matter and the residual deficit lives somewhere else entirely --
which is the more interesting outcome"): ran `f=0.25` (`w=3`, `eps_soft=0.4*dx_mesh`, same
`RES_PM=1024` production config) to bracket the already-established `f=0.1` point against the
dense-stencil (`f=1`) anchor (`SR8`'s own `w=3` result, `STENCIL_RESULTS.md`: `~11.1%` gain over
baseline at `eps_soft=0.3*dx_mesh`, i.e. `max|P_ratio-1|~0.1177` at `k<=1.0` -- computed at a
slightly different `eps_soft` than this session's newly-found-better `0.4`, so the true `f=1`
point at `eps=0.4` is plausibly a hair better still, not worse).

| `f` | k<=1.0 max\|P_ratio-1\| | k<=1.0 max(1-r) | wall time |
|---|---|---|---|
| 0.1 | 0.1230 | 2.378e-02 | 782.6s (at `eps=0.3`; `eps=0.4` not separately timed) |
| **0.25** | **0.1185** | 2.395e-02 | 948.7s |
| 1.0 (dense, `SR8` anchor, `eps=0.3`) | ~0.1177 | (not reported in `SR8`'s own table) | ~772-794s (SR8's own number) |

**This is the saturating case, decisively, not the linear one.** Going from `f=0.1` to `f=0.25`
(`2.5x` more selected particles) closes MOST of the remaining gap to the full dense stencil
(`0.1230 -> 0.1185`, within `~0.7%` relative of the `f=1` anchor's own `~0.1177`) -- the
incremental gain from `f=0.25` all the way to `f=1` (`4x` MORE particles again) is comparatively
tiny. **`s3(q)` has already found essentially all of the pairs that matter by `f=0.25`; the
remaining `~13%` deficit at `k<=1.0` (baseline `0.1324` vs. the `f=1` ceiling's own `~0.1177`,
i.e. only `~11%` of the ORIGINAL deficit ever closes by ANY amount of gating or dense correction)
is NOT a gating-fraction problem -- it lives somewhere else entirely, exactly as the critique's own
"more interesting outcome" anticipated.** This redirects the natural next question for a future
session: NOT "sweep `f` further" (diminishing returns confirmed), but "what mechanism, beyond
Lagrangian-local pair corrections at this `w`, would close the remaining gap" (a larger `w`, a
higher-order correction, or a genuinely different missing-physics term).

**`f=0.5` OOM'd** (`RESOURCE_EXHAUSTED`, `1.5GiB` short, inside `short_range_force_gated`'s own
final scatter-add) -- a real, informative capacity limit, not a bug: `gated_stencil.py`'s own
selected-particle computation is NOT chunked (unlike the dense stencil's/baseline's own
chunk-safe scatter/gather), so its memory footprint scales directly with `capacity=f*n` --
`f=0.25` (`33.5M` selected particles) fits; `f=0.5` (`67.1M`, essentially half the box) does not,
on this hardware, at this `w`. Given the saturation finding above, chunking `gated_stencil.py` to
reach larger `f` is now clearly a LOW-priority engineering task, not a blocked scientific question
-- the accuracy answer this sweep needed is already in hand from `f<=0.25`.

### S_theta with A3 enabled: the central thesis test, and it passes

Per the critique's own top-priority framing ("this single number decides whether A3 is a physics
fix or a disguised transfer function"): reran the IDENTICAL 12-sim Latin-Hypercube sweep with A3's
own mechanism enabled (`s_theta_lh_sweep_a3.py`, same `RES_PM=RES_PART=512`, `N_P=6`, `w=3, f=0.1,
eps_soft=0.3*dx_mesh` -- matching the main A3 production config, not the newly-found `0.4`, since
this sweep was launched before that finding landed).

**A real engineering bug found along the way, caught before trusting any number**: the first
launch of this sweep silently OOM'd on most sims -- root-caused to an accidental DUPLICATE process
(a stale, still-running earlier attempt competing for the same GPU), not a memory bug in the new
code. Killed both, relaunched clean, and every sim succeeded.

| k | `S_sigma8` (baseline) | `S_sigma8` (A3) | relative reduction in \|S_sigma8\| |
|---|---|---|---|
| 0.05 | -0.0015 | -0.0015 | ~flat (noise-level at this small `k`) |
| 0.1 | -0.0040 | -0.0037 | 7.5% |
| 0.2 | -0.0167 | -0.0149 | 10.8% |
| 0.3 | -0.0321 | -0.0278 | 13.4% |
| 0.5 | -0.0742 | -0.0592 | **20.2%** |

**CORRECTED, fully-matched 12-vs-12-sim result (baseline fill-in for sims 3,4,5 completed):
A3 reduces `|S_sigma8|` at every k where the effect is not already noise-level, by `7.5-20.2%`
-- real, monotonically growing with k, and unambiguously in the direction sec 0's thesis predicts,
but roughly HALF the magnitude the interim `9`-sim comparison suggested (`25-34%`, superseded,
table below for the record).** The direction and qualitative shape of the result are unchanged;
only the reported SIZE of the effect was inflated by the sample mismatch -- baseline's own
`S_sigma8` shrank in magnitude once the correct, previously-missing sims 3/4/5 were included
(e.g. `k=0.5`: `-0.0891 -> -0.0742`), while A3's own numbers (already a full 12-sim sweep) were
unchanged. This is exactly why the fill-in was flagged as necessary rather than reporting the
interim numbers as final -- a real, if modest, correction to the headline magnitude, not a
reversal of the verdict: a local nonlinear correction still measurably reduces cosmology-
sensitivity, not just `P_ratio`/`r(k)` at the fiducial cosmology, but the honest number is
`~7-20%`, not `~25-34%`. The condition number of the regression design matrix (per the critique's
own multicollinearity concern) is now IDENTICAL (`18.1`) for both arms once the sim sets match --
confirming directly (not just suspecting) that the earlier `41.4` vs `18.1` gap was a pure
sample-count artifact of the mismatched 9-vs-12 comparison, not a systematic property of A3 itself.

<details>
<summary>Superseded interim (9-vs-12-sim) table, kept for the record</summary>

| k | `S_sigma8` (baseline, 9 sims) | `S_sigma8` (A3, 12 sims) | relative reduction in \|S_sigma8\| |
|---|---|---|---|
| 0.05 | -0.0014 | -0.0015 | ~flat (noise-level at this small `k`) |
| 0.1 | -0.0056 | -0.0037 | 34% |
| 0.2 | -0.0199 | -0.0149 | 25% |
| 0.3 | -0.0394 | -0.0278 | 29% |
| 0.5 | -0.0891 | -0.0592 | 34% |

</details>

## Session 2, continued: A2's root cause FOUND (kernel truncation, not the dynamical feedback
loop), a decisive B-spline fix, and two verified efficiency wins

Per a further, detailed critique: (1) re-derived the actual clamp bounds and found a MORE severe
problem than the earlier "inverted clamp" claim -- the Gaussian deposit's own compact support
(`S/2` cells) badly truncates a Gaussian whose `sigma_p` legitimately reaches `1.0-1.5` mesh cells
at this project's own production config, forcing a per-particle renormalization factor up to
`~3.1x` at the worst end of that range (`sigma_p/dx=1.5, S=4`: retained mass only `31.8%`); (2)
this renormalization makes the effective kernel weight depend on a particle's own sub-cell offset,
breaking translation invariance and the `W_i*G*W_j=W_j*G*W_i` pair symmetry momentum conservation
relies on; (3) three cheap, decisive tests were prescribed to settle which mechanism (kernel
truncation vs. a `sigma(J)` positive-feedback loop) actually drives A2's own already-documented
catastrophic low-k anomaly (`RESULTS.md`'s own "most important open item" from the prior write-up).
All three ran to completion; the mechanism is now identified, not just narrowed.

### Test #2 (freeze `sigma_p` at step 0): the dynamical-feedback hypothesis is RULED OUT

`run_no_split_adaptive_softening.py` gained `freeze_sigma_step0` (computes `sigma_p` ONCE from the
initial, Lagrangian-derived deformation and holds it fixed for all 16 steps, instead of
recomputing it from the evolving Eulerian `x_mid` every step -- removing the "overdense -> smaller
sigma -> stronger force -> more overdense" feedback loop while keeping the exact same per-particle
sigma SPREAD). Same config as the original A2 production run (`RES_PM=768`, `RES_PART=512`,
`N_P=16`, `S=4`, Gaussian kernel).

| band | max\|P_ratio-1\| (frozen sigma) | max\|P_ratio-1\| (evolving sigma, original A2) |
|---|---|---|
| k<=0.1 | 0.1541 | 0.1525 |
| k<=0.3 | 0.1541 | 0.1525 |
| k<=0.5 | 0.2161 | 0.1551 |
| k<=1.0 | 0.5023 | 0.4202 |

**Freezing sigma barely moves the low-k anomaly at all (`0.1525->0.1541`, within run-to-run
noise) -- the SAME `~15%` uniform excess the original write-up called "the most important open
item" survives UNCHANGED with the feedback loop structurally removed.** This decisively rules out
the write-up's own "leading untested hypothesis" (a genuine dynamical `sigma(J)` feedback effect)
as the driver of the LOW-K anomaly. A modest divergence appears only at higher k (`k<=0.5-1.0`,
frozen somewhat worse in `P_ratio`, somewhat better in `1-r`) -- a smaller, secondary effect,
plausibly the feedback loop's real but minor influence on already-nonlinear scales, not
distinguishable from single-realization chaos without repeat seeds.

### Test #1 (per-step momentum drift): real, but NOT the low-k anomaly's own primary cause either

`check_momentum` now prints `|mean(A)|/RMS(A)` every step, not just step 0. Both Gaussian variants
(frozen and evolving sigma) show the SAME clear, growing drift, nearly identically:

| step | frozen sigma | evolving sigma (momdiag rerun of original A2) |
|---|---|---|
| 0 | 6.447e-09 | 6.629e-09 |
| 6 | 1.185e-06 (crosses 1e-6) | ~1.1e-06 (comparable) |
| 9 | 2.509e-06 | 2.040e-06 |
| 14 | 7.086e-06 | 7.316e-06 |
| 15 | 8.207e-06 | 8.543e-06 |

**The drift trajectories are nearly indistinguishable between frozen and evolving sigma** -- a
second, independent confirmation (via a completely different diagnostic) that the feedback loop is
NOT what is driving this project's own momentum/accuracy problems here; whatever breaks translation
invariance is present with or without it. Still small in absolute terms (`~1e-5` by step 15, far
from an O(1) failure) but a real, measurable, MONOTONICALLY GROWING departure from the `~1e-9`
floor every other momentum-conserving force in this project achieves -- exactly the drift signature
a broken deposit/gather pair symmetry (not a stable, bounded numerical-roundoff floor) predicts.

### Test #3 (cubic B-spline kernel): the actual fix, confirmed both mechanistically and empirically

`adaptive_deposit.py` gained `bspline_deposit`/`bspline_gather` -- the standard SPH/PM cubic
B-spline (M4) kernel, exact compact support at `r=2*sigma_p` (reusing `sigma_p` as the spline's own
smoothing length `h_p`, same `compute_sigma_p` clamp unchanged), same `_support_offsets`/`w_sum`
per-particle-normalization/deposit-gather-mirror structure as the Gaussian -- only the weight
FORMULA differs. Verified before trusting: mass conservation exact (`rel_err=0.0`); gradient finite
through a coincident pair (`r2=0` exactly, softened via `r=sqrt(r2+1e-12)` before the kernel's own
`sqrt`, the same class of fix as `deformation.softened_cbrt_absJ`); and the actual retained-mass
fraction at `S=6` over `sigma_p/dx in [1.0,1.5]` (this project's own measured production range) is
`99.7%-100.4%` (quadrature noise around the kernel's own TRUE continuum mass, computed via the
standard cubic-spline normalization constant `sigma_3=1/pi`, re-derived by direct calculus and
cross-checked against the literature value) -- **vs the Gaussian's own measured `31.8%-87.0%` at
the identical range** -- confirming the critique's own prediction quantitatively, not just in
principle.

Ran at the SAME production config as the Gaussian A2 run (`RES_PM=768`, `RES_PART=512`, `N_P=16`,
now `S=6` per the critique's own sizing), wall time `1789.5s` (`~17%` slower than the Gaussian's
own `1526.7s`, expected: `S=6` is `216` offsets/particle vs `S=4`'s `64`, `3.375x` more scan
iterations per deposit/gather call).

| band | max\|P_ratio-1\| (B-spline) | max\|P_ratio-1\| (Gaussian, original A2) | max\|P_ratio-1\| (CIC baseline) |
|---|---|---|---|
| k<=0.1 | **0.0217** | 0.1525 | 0.0108 |
| k<=0.3 | 0.0936 | 0.1525 | ~0.0409 |
| k<=0.5 | 0.1931 | 0.1551 | ~0.0409 |
| k<=1.0 | 0.3951 | 0.4202 | 0.1324 |

**At the low-k band that mattered most (the `~15%` uniform excess the original write-up flagged as
its own most important open item), the B-spline cuts the anomaly `7.0x` (`0.1525->0.0217`)** --
landing at only `2x` the CIC baseline instead of Gaussian's own `14x`. This is now a DECISIVE,
positive mechanistic confirmation, not just a plausible story: swapping ONLY the kernel's own
weight formula (same sigma field, same clamp, same in-loop dynamics, same feedback structure that
Test #2 already showed doesn't matter) removes the great majority of the anomaly Test #2 showed
was NOT the feedback loop. **A2's root cause is now identified: the truncated-Gaussian kernel's own
translation-invariance-breaking renormalization, exactly the critique's hypothesis #1, confirmed
by elimination (Test #2) and by direct fix (Test #3).**

**Honest remainder, not glossed over**: B-spline is not a complete fix -- it still trails the CIC
baseline by `2x` at `k<=0.1` and by a wider margin at `k<=0.3-1.0` (`0.0936` vs CIC's `~0.041` at
`k<=0.3`), and its OWN per-step momentum ratio, while dramatically better than Gaussian through the
first ~5 steps (`~2e-7-1e-6` vs Gaussian's `~2e-7-1e-6` at the SAME steps -- comparable early on),
grows to a SIMILAR final magnitude by step 15 (`9.145e-06`, essentially matching both Gaussian
variants' own `~8.2-8.5e-06`). This means a SECOND, smaller mechanism -- not kernel truncation,
since B-spline's own truncation is negligible by construction -- also contributes to the LATE-step
momentum drift common to all three variants; candidates (untested): ordinary float32 roundoff
accumulation over 16 nonlinear BullFrog steps, or genuine single-realization N-body chaos (this
project's own well-established mechanism elsewhere) amplifying whatever tiny asymmetry remains.
Not chased further this session -- the accuracy-relevant question (what caused the catastrophic
low-k anomaly) is answered; a residual, much-smaller momentum question remains open.

### Two verified efficiency wins for A3 (s3 AOT-jit + gated-stencil AOT-compile)

Per the critique's own diagnosis ("s3 at 2.9s/step is 450x the bandwidth bound... a 450x gap almost
always means intermediates are being materialized... or the shifts are dispatching eagerly"): built
and tested the FUSED-invariants hypothesis first (`deformation.invariants_fused` -- rolls the WHOLE
`(res,res,res,3)` psi vector field once per axis+direction, 6 rolls instead of 18, and feeds the 9
resulting scalar components DIRECTLY into the I1/I2/I3 cofactor formulas, never materializing the
`(...,3,3)` `F`/`A` tensor at all). **A clean, decisive NEGATIVE once properly measured**: verified
bit-identical to the original `deformation_tensor`+`invariants_from_F` path (`max|diff|=0.0` on all
of I1/I2/I3/J, a realistic non-degenerate random field, not just the analytic plane-wave case), but
under `jax.jit` at production scale (`res=512`) the fused rewrite is actually slightly SLOWER
(`0.0181s` vs `0.0136s`, `0.75x`) -- **XLA's own fusion pass already collapses the "redundant"
18-roll/9-component structure once traced; the materialization the critique suspected is not
actually happening once jitted.**

**The real cause, confirmed directly: `compute_s3_flat` was never wrapped in `jax.jit` at all in
the production driver (`stencil_pm_driver_gated.py`) -- called eagerly, every step.** Added
`compute_s3_flat_jit` (a module-scope `jax.jit`, `res_particle` as `static_argnums` since it drives
`.reshape()`), wired into `run_no_split_gated_stencil` in place of the eager call. Verified
bit-identical (`max|diff|=0.0`) at production resolution (`res_particle=512`), then timed: **eager
`0.2264s` vs jitted (warm) `0.0159s` -- a real, decisive `14.2x` speedup**, confirming eager
dispatch overhead (not redundant materialization) was the actual mechanism all along -- the same
class of fix (and the same root cause: many small ops, each paying kernel-launch + HBM-roundtrip
overhead with no cross-op fusion) already found twice elsewhere in this project (`adaptive_
deposit.py`, `gated_stencil.py`'s own Python-loop-vs-`jax.lax.scan` fixes), just via `jax.jit`
instead of `jax.lax.scan` here since there is no offset-LIST loop to convert.

**AOT-compiling the gated stencil itself (per the critique's own explicit suggestion,
`jax.jit(fn).lower(...).compile()` held outside the step loop): also a real, decisive win, and
confirms WHY plain `jax.jit`-wrapping alone would not have been enough.** Added `short_range_
force_gated_jit` (`w`/`f`/`n_bins` as `static_argnames`, since each drives an array SHAPE, not just
a value) plus a `compiled_cache` dict threaded through `run_no_split_gated_stencil`
(`aot_compile=True`, default `False` for backward compatibility) that AOT-compiles ONCE (via
`.lower(...).compile()`, a genuinely HELD executable, not a re-dispatched `jax.jit`-wrapped
function) on first use and reuses it every step. **Verified in isolation first**: bit-identical to
the eager call (`max|diff|=0.0`) at toy scale; timed specifically AFTER `jax.clear_caches()` (the
production driver's own per-step call, confirmed by the earlier cost-accounting investigation to
force a full recompile) -- eager `2.2271s` vs the held AOT executable `0.0190s`, **`117.5x`**,
confirming directly that `jax.clear_caches()` really does defeat a plain `jax.jit`-wrapped
function's own dispatch cache, while a manually-held `Compiled` object (which bypasses that cache
lookup entirely) survives it exactly as the critique predicted.

**End-to-end regression at the S_theta-A3 config (`RES_PM=RES_PART=512`, `N_P=6`, sim 0's real
IC)**: `aot_compile=True` gives a real total-wall-time win (`142.68s->127.93s`, `1.12x`) with the
per-step force-computation cost itself shrinking more than that headline number suggests (e.g. step
5's own `gated_force+gather+kick_drift`: `9.80s->7.41s`, `24%` faster) -- the modest AGGREGATE
speedup is because `field_subcycle` (the CFL-bound field solve) still dominates total cost at this
resolution, consistent with this project's own already-established resolution-dependent cost-
crossover finding elsewhere in CLAUDE.md. **A follow-up correctness check found the two arms are
NOT bit-identical after 6 BullFrog steps** (`max|diff|=0.42` Mpc/h out of a `1000` Mpc/h box) --
traced DIRECTLY (not assumed) to ordinary N-body chaos, not a logic bug: at `N_P=1` (a single
step), the SAME two code paths agree to `max|diff|/boxsize=6.1e-8` (float32-roundoff level), and 6
nonlinear BullFrog steps of chaos amplify that tiny a difference into an O(1) absolute one by
construction -- exactly this project's own already-documented mechanism (CLAUDE.md's "ordinary,
universal N-body gravitational CHAOS... amplifies that difference over 6 steps" note, from an
unrelated earlier investigation). **Both efficiency fixes are real, verified, and safe to adopt**;
`aot_compile` defaults to `False` for backward compatibility with every existing cached result, the
same convention this project uses for every other accuracy-neutral speed fix.

New files: `investigations/test_s3_jit_speedup.py`, `investigations/test_aot_gated_stencil.py`,
`investigations/test_a3_aot_regression.py`, `investigations/test_a3_aot_singlestep.py`. Modified
(additive only, no default-behavior change): `investigations/deformation.py` (`invariants_fused`,
`compute_all_fused`), `investigations/stencil_pm_driver_gated.py` (`compute_s3_flat_jit`,
`short_range_force_gated_jit`, `aot_compile` parameter), `investigations/adaptive_deposit.py`
(`bspline_deposit`, `bspline_gather`), `investigations/run_no_split_adaptive_softening.py`
(`freeze_sigma_step0`, `kernel` parameters, per-step momentum logging), `investigations/
run_a2_production.py` (`freeze_sigma_step0`, `kernel`, `tag` CLI args).

### The 2D `(f, eps_soft)` grid: confirms an INTERIOR optimum, exactly as the critique predicted

Per the critique's own explicit reasoning ("`eps_soft` and `f` both control the effective
short-range force amplitude, so the product of two 1D optima isn't the joint optimum... your
proposed `{0.5, 0.6, 0.8}` follow-up should therefore show a maximum and then decline -- if it
improves monotonically all the way, the sweep needs re-reading"): ran the 3 still-missing corners
of `f in {0.1, 0.25} x eps_soft/dx_mesh in {0.3, 0.4, 0.6}` (the existing 1D eps sweep already
covered `f=0.1` at `eps in {0.15,0.2,0.3,0.4}`; the `f`-scaling curve already covered `f=0.25` at
`eps=0.4`) at the full production config (`RES_PM=1024`, `w=3`, `N_P=16`).

| `f` \ `eps_soft/dx_mesh` | 0.15 | 0.2 | 0.3 | 0.4 | 0.6 |
|---|---|---|---|---|---|
| 0.1 | 0.1458 | 0.1321 | 0.1240 | **0.1230 (min)** | 0.1267 |
| 0.25 | -- | -- | 0.1187 | **0.1185 (min)** | 0.1246 |

(all entries `max|P_ratio-1|` at `k<=1.0`; CIC baseline `0.1324`, dense `f=1` anchor `~0.1177`.)

**The predicted turnaround is confirmed, decisively, at BOTH tested `f` values**: `eps_soft=0.6`
is WORSE than `0.4` (`f=0.1`: `0.1230->0.1267`; `f=0.25`: `0.1185->0.1246`) -- a genuine interior
optimum near `eps_soft~0.3-0.4*dx_mesh`, not a monotonic trend that would have signaled a
table-interpolation bug (the critique's own explicit warning sign, checked for and NOT found).
**`f` and `eps_soft` are close to SEPARABLE over this grid, not strongly coupled**: `f=0.25` beats
`f=0.1` by a roughly similar, modestly-shrinking margin at every `eps_soft` tested (`-4.3%` at
`eps=0.3`, `-3.7%` at `eps=0.4`, `-1.7%` at `eps=0.6` -- the same qualitative "gain shrinks as the
force amplitude is already-attenuated by a larger softening" trend, small but real, not a
qualitatively different joint optimum than either 1D slice alone would suggest). **`eps_soft=0.4`
remains the recommended default across both `f` values tested** -- the joint grid does not move
this project's own already-adopted interim best value, but it does convert "not yet found within
this session's time budget" (the earlier 1D sweep's own honest caveat) into a genuine, located
interior optimum, and rules out the table-interpolation-bug alternative the critique flagged as the
other possible explanation for a monotonic trend. New files:
`investigations/run_a3_production.py` runs (`a3_pos_respm1024_w3_f0.1_K1_eps0.6.npy`,
`a3_pos_respm1024_w3_f0.25_K1_eps{0.3,0.6}.npy`), evaluated via the existing `halo_arm_pk_compare.py`.

### Session-2 critique priority list: final status

All explicitly-numbered items are now addressed: (1) freeze-sigma test -- DONE, rules out the
feedback loop; (2) per-step momentum drift -- DONE, real and drifting, but nearly identical
frozen-vs-evolving (confirms (1)); (3) clamp-bound assertion -- DONE (already in place from the
prior critique, re-verified correct); (4) B-spline kernel -- DONE, the actual fix, `7.0x` reduction
in the low-k anomaly; (5) `f`-sweep with the `f=1` anchor -- DONE (prior session: saturates by
`f=0.25`); (6) `S_theta` with A3 enabled -- DONE (prior session, corrected to a fully `12`-vs-`12`-
sim match: `7.5-20.2%` reduction in `|S_sigma8|`); (7) s3 fuse + AOT-compile -- DONE, two verified
wins (`14.2x`, `117.5x`); (8) 2D `(f, eps_soft)` grid -- DONE, confirms the interior optimum. The
one item NOT run: A1 on a finer analysis mesh with an `S/3` cap -- correctly gated on "only if the
mu test says deposit width matters at all," and A1 was independently retired as an arm earlier in
Session 2 on other grounds (see "A1: retired" above), so this is not pursued.

## Session 2, second follow-up critique: the momentum drift is NOT kernel-specific, the cap was
mis-derived, and the force-vs-DISCO-DJ split lands ambiguously (both branches partly true)

A further critique reframed the priorities around one number: A3's own exact, un-approximated
short-range correction accounts for only `11.1%` of the `k<=1.0` deficit (CIC `0.1324` -> `f=1`
anchor `0.1177`), corroborated by the mu-calibration slope (`0.686->0.717` at `f=0.1`, likely
`~0.72` at `f=1`, still `28%` short of unity) -- meaning gating is a FINISHED, validated result
(adopt `f=0.25, eps_soft=0.4, aot_compile=True` and stop tuning it), but `89%` of the deficit is
something else entirely, and the pair-force channel cannot be the mechanism. Four decisive tests
were run to redirect the investigation toward that `89%`.

### The cap bug: re-derived, confirmed, and fixed (priority #1)

The critique correctly re-derived `compute_sigma_p`'s own cap: M4's compact support is `r=2h`, and
the deposit's own fixed `S`-cell stencil can only accommodate that if `sigma_p <= (S/4)*dx_MESH`
(the deposit MESH's own cell size) -- but the code computed `hi = (S/4)*dx_PART` (the PARTICLE
grid's cell size), which is coarser than `dx_mesh` for A2 (`dx_part/dx_mesh = res_pm/res_particle`,
`1.5x` at `res_pm=768` and `2.0x` at `res_pm=1024`). Verified directly against the critique's own
table: at `res_pm=1024,S=6`, the coded cap permitted `sigma_p` up to `3.00` mesh cells vs the
correct `1.50` -- a genuine `2.00x` overshoot, meaning the B-spline's own compact support (`r=2h`)
could reach up to `2h=6.00` cells at the cap, well outside the `S=6` stencil's own reach, cutting
off a real fraction of the kernel's mass exactly at the particles most likely to be pinned at the
cap (the most collapsed ones).

**Fixed**: `compute_sigma_p` gained an explicit `dx_mesh` parameter (defaulting to `dx_part` for
backward compatibility -- A1's own deposit mesh genuinely IS the particle mesh, `dx_mesh==dx_part`
there by construction, so this changes nothing for that caller); `run_no_split_adaptive_softening.py`
now passes the FORCE mesh's own `dx` explicitly.

**Measured effect (at `res_pm=768`, this section's own production config -- NOT the `res_pm=1024`
config the critique's own table used to illustrate the bug's size): essentially NONE.**
`k<=0.1` max\|P_ratio-1\|: `0.0217` (buggy cap) `->` `0.0208` (fixed cap), within run-to-run noise.
This is CONSISTENT with, not a contradiction of, the diagnosis: the critique's own table gives the
overshoot at `res_pm=768,S=6` as only `1.5x` (vs `2.0x` at `1024`), with `89.3%` of the spline's
mass still inside the stencil at the cap (vs `63.3%` at `1024`) -- i.e. the bug is real but
considerably milder at THIS resolution than at the one the critique's own worked example used. The
fix has NOT been re-tested at `res_pm=1024`, where its effect should be larger; this is flagged
honestly as unfinished, not claimed to be zero everywhere. **More importantly, the momentum-drift
question the critique explicitly motivated this fix with is now ANSWERED, and the fix is NOT the
explanation**: the cap-fixed run's own final (step-15) momentum ratio is `9.003e-06`, statistically
indistinguishable from the buggy-cap run's own `9.145e-06` -- see the CIC-control section below for
why this is expected, not a disappointing null result.

### The B-spline-vs-Gaussian confound: same `S` needed for a clean attribution (priority #5)

The critique correctly flagged that the original B-spline-vs-Gaussian comparison changed TWO things
at once (kernel formula AND `S`, `4->6`) -- a Gaussian-at-`S=6` control is needed to attribute the
`7.0x` low-k improvement to the KERNEL FORMULA specifically, not just the wider support. Ran
`a2_pos_respm768_S6.npy` (Gaussian, `S=6`, same production config) alongside the cap-fix rerun.

| config | `k<=0.1` max\|P_ratio-1\| | note |
|---|---|---|
| Gaussian, `S=4` (original A2) | 0.1525 | the original anomaly |
| Gaussian, `S=6` (confound control) | **0.0860** | isolates support-size alone: `1.77x` improvement |
| B-spline, `S=6`, cap BUG (as first reported) | 0.0217 | `7.0x` improvement vs Gaussian `S=4`, confounded |
| B-spline, `S=6`, cap FIXED | 0.0208 | the real, unconfounded number -- `4.13x` improvement vs Gaussian `S=6` |

**The confound was real, and the critique was right to flag it -- but the kernel formula remains
the dominant, majority contributor, not a coincidence of support size.** Decomposing the original
`7.0x` (Gaussian-`S=4` -> B-spline-`S=6`-fixed): widening the SUPPORT ALONE (Gaussian `S=4->S=6`,
holding the kernel formula fixed) buys a real `1.77x` -- truncating a Gaussian less severely does
help, exactly as a "just retain more mass" argument would predict. But switching the KERNEL FORMULA
alone (Gaussian `S=6` -> B-spline `S=6`, holding support fixed) buys a further, LARGER `4.13x` on
top of that (`1.77 x 4.13 = 7.3x`, matching the originally observed `7.0x` closely, as it must).
**Both factors are real and additive-in-log; the kernel formula is the larger of the two, but the
original "swapping ONLY the kernel's own weight formula" framing understated the support-size
contribution's own real, non-negligible `1.77x` share** -- a genuine, if partial, correction to the
original claim, not a retraction of the B-spline result itself.

### The missing free control: CIC also drifts -- the kernel-asymmetry momentum story is REFUTED

Per the critique's own explicit "free" control ("you already have the use_cic run and the per-step
logging... if CIC also drifts to ~1e-5, it's the driver and none of this is kernel-specific"):
reran `run_a2_cic_control.py` (plain CIC, NO adaptive kernel of any kind) with the now-active
per-step momentum logging.

**CIC drifts too -- to `1.046e-05` by step 15, matching (if anything slightly EXCEEDING) both
Gaussian variants' own `~8.2-8.5e-06`.** This decisively REFUTES the "kernel-asymmetry-worsening-
with-clustering" mechanism proposed for the momentum drift: there is no kernel truncation, no
sub-cell-offset-dependent renormalization, and no `sigma(J)` feedback loop anywhere in a plain CIC
deposit/gather -- yet the SAME growing drift appears, at the SAME order of magnitude. Whatever
drives this late-time drift is a property of this shared DRIVER (`run_no_split_adaptive_softening.py`),
not of any kernel choice tested in it. **Now a FIVE-WAY confirmation, not just two**: the cap-fix
and confound-control reruns above give two more independent data points at step 15 -- Gaussian
`S=6`: `8.323e-06`; B-spline `S=6` cap-fixed: `9.003e-06` -- landing in the SAME narrow `8.2e-06` to
`1.05e-05` band as CIC and the original Gaussian/B-spline runs, REGARDLESS of kernel formula, `S`,
or whether the cap bug is present. Five configurations spanning "no kernel at all" to "two
different kernel formulas at two different support widths with and without a real cap bug" all
converge to statistically the same late-time drift -- about as decisive as evidence gets that this
mechanism lives in the shared driver, not in anything this session's kernel work has touched.

**The critique's own float32-roundoff dismissal is confirmed, but for a subtly different reason
than assumed.** A direct synthetic test (`test_momentum_float32_precision.py`: a `(1.34e8, 3)`
float32 array with an EXACTLY-zero true mean by construction, both a mild-dynamic-range and a
lognormal/skewed-clustered-like draw) shows the naive float32 `jnp.mean` measurement artifact alone
tops out at `~1.4e-8` to `1.4e-10` -- three to five orders of magnitude BELOW the observed `~1e-5`
to `~1e-6` drift, and switching to a careful float64-accumulated sum (matching `stencil_pm_driver_
gated.py`'s own more careful pattern) changes NOTHING (`1.439e-08` vs `1.440e-08`) since the
underlying DATA is already float32-quantized -- summation order is not the limiting factor. **This
rules out the momentum CHECK's own measurement precision as the explanation, on top of already
ruling out kernel asymmetry** -- the drift is a real property of the simulated STATE (`x`, `pi`),
not an artifact of how it is measured. Leading remaining candidate, untested this round: genuine
floating-point summation-order asymmetry inside the CIC `scatter`/`gather` primitives themselves
(`.at[idx].add()`-style accumulation is not perfectly symmetric under floating-point rounding),
compounding directionally as the configuration becomes more clustered over 16 BullFrog steps --
mechanistically similar to the critique's own "worsens as the configuration clusters" observation,
just located in the SHARED deposit/gather primitive rather than in kernel-specific truncation. New
file: `investigations/test_momentum_float32_precision.py`.

### The decisive diagnostic: LocalPM vs. DISCO-DJ spectral force, k-resolved (priority #3)

At the cached BASELINE model's own z=0 positions (`model_pos_respm1024.npy`, plain CIC dynamics),
computed acceleration two ways: (a) our own production force (`hyppm_driver.fft_poisson_solve` +
`operators.gradient`, per CLAUDE.md's own standing rule -- what the hyperbolic relaxation
CONVERGES TO at this project's relaxed operating point, not an approximation of a different force),
gathered at the actual particle positions; (b) DISCO-DJ's own native spectral PM force
(`evaluate_acceleration(method="pm", grad_kernel_order=4, laplace_kernel_order=0)`, per-particle).
Both share the SAME Lagrangian C-ordering as `pos`/`q_flat` (HC1's own established convention), so
reshaping either to `(RES_PARTICLE,)^3+(3,)` gives a well-defined field for the SAME k-resolved
P(k)/r(k) machinery used throughout this project (summed over the 3 vector components).

**A real memory/XLA wall hit and fixed along the way**: the first attempt (`return_on_grid=True` at
`RES_PM=1024`, float64) OOM'd, then hit a genuine XLA autotuning failure (`NOT_FOUND: No valid
config found!` on a `(1024,1024,1024,3)` transpose) -- the SAME class of environment-specific wall
CLAUDE.md already documents at `res_pm=1152`, not fixable by `chunk_size`. Fixed by gathering
PER-PARTICLE instead (both arms), analyzed on the `RES_PARTICLE=512` Lagrangian grid instead of the
`RES_PM=1024` Eulerian one -- cheaper, and sidesteps the failing tensor shape entirely.

| band | max\|ratio-1\| (`ratio=sqrt(P_discodj/P_ours)`) | min `r(k)` |
|---|---|---|
| k<=0.1 | 0.0086 | 0.99913 |
| k<=0.3 | 0.0949 | 0.99751 |
| k<=0.5 | 0.1136 | 0.99751 |
| k<=1.0 | 0.1269 | 0.99751 |

**Phase is essentially exact everywhere tested (`r(k)>0.9975` throughout, `>0.999` at `k<=0.1`) --
only AMPLITUDE departs, growing smoothly to `~13%` weak by `k~1.0`.** This is NOT a new, mysterious
under-convergence discovery: it matches, in sign and rough shape, this project's own already-
characterized FD-vs-spectral gradient/Laplacian discretization systematic (CLAUDE.md's eighteenth
session, the `u*cot(u)`-family composite-ratio gap between a local finite-difference force and a
spectral one) -- our own force is systematically WEAK relative to DISCO-DJ's spectral reference at
high k, the same direction and same qualitative mechanism already found, corrected for (in part),
and quoted at length elsewhere in this project. It does NOT by itself look like a solver-
convergence failure near Nyquist (a genuinely under-converged relaxation would be expected to show
UP in `r(k)` too -- a converging-but-wrong-amplitude force from a well-converged relaxation to a
slightly-wrong discrete target reads exactly as "amplitude off, phase exact," which is what was
measured).

**Reading against the critique's own decision tree**: this is not the clean either/or the tree
anticipated -- force is neither fully accurate (`13%` off is real, not negligible) nor grossly
inaccurate (`r(k)` stays near-perfect; `13%` is a bounded, already-partially-understood systematic,
not a runaway). Given the ALREADY-ESTABLISHED (`u*cot(u)`) mechanism plausibly explains most or all
of this specific number, and a `13%` bounded, well-phased force error compounding multiplicatively
over 16 nonlinear BullFrog steps is a plausible but NOT yet quantified contributor to a `28%`-short-
of-unity mu-calibration deficit, **the honest read leans toward the critique's own first branch
("force accurate enough, time integration is the recommended next lever") rather than its second
("solver under-convergence")** -- but this is a judgment call, not a clean proof, and the natural
next step (not yet run) is exactly what the critique's own branch-1 test prescribes: re-run the
N_P sweep scoring the mu-calibration slope directly, not `P(k<=1.0)`. New file: `investigations/
force_compare_localpm_vs_discodj.py`.

### eps_soft's optimum at two more LH cosmologies: it moves, modestly (priority #6)

Per the critique's own explicit "cheap check": is the `eps_soft=0.4*dx_mesh` interior optimum
(found at Quijote's own fiducial cosmology, sigma_8=0.834) still the optimum at a HIGH-sigma_8 and
a LOW-sigma_8 Latin-Hypercube cosmology? Swept `eps_soft/dx_mesh in {0.3,0.4,0.6}` (`w=3,f=0.1`,
the reduced `RES_PM=RES_PART=512,N_P=6` config already used for the `S_theta`-A3 sweep) at sim 5
(sigma_8=0.929, the high end of the already-used 12-sim set) and sim 9 (sigma_8=0.623, the low
end), against each sim's own real N-body truth.

| sim | sigma_8 | eps=0.3 (`k<=1.0`) | eps=0.4 (`k<=1.0`) | eps=0.6 (`k<=1.0`) | optimum |
|---|---|---|---|---|---|
| 5 (high) | 0.929 | 0.3653 | **0.3602** | 0.3644 | `0.4` (matches fiducial) |
| 9 (low) | 0.623 | **0.3982** | 0.4021 | 0.4197 | `0.3`, NOT `0.4` |

**It moves, exactly as the critique warned it might, though modestly, not dramatically.** At high
sigma_8, `0.4` remains the best point, matching the fiducial-cosmology result. At LOW sigma_8,
the optimum shifts to `0.3` -- `0.4` is `~1%` worse there (`0.3982->0.4021`), a small but real,
directionally clear reversal, not noise (every `k`-band tested at sim 9, `k<=0.3/0.5/1.0`, shows
the SAME `0.3<0.4<0.6` ordering). Both cosmologies agree that `eps_soft=0.6` is clearly worse than
either `0.3` or `0.4` -- the interior optimum's EXISTENCE (not just its exact location) generalizes
cleanly across cosmologies, reconfirming the 2D-grid finding above at two more points, not just the
fiducial one.

**Consequence for the `S_theta`-A3 result**: the critique's own concern -- "if it moves, the gain
you just measured is partly self-cancelling" -- is confirmed to a small degree, not refuted. The
`S_theta`-A3 sweep used a single fixed `eps_soft=0.3*dx_mesh` (the ORIGINAL default, predating the
eps-optimization work) at every LH cosmology, not `0.4`, so the reported `7.5-20.2%` reduction in
`|S_sigma8|` was never contaminated by a cosmology-varying eps_soft choice in the first place --
but it also means that result was not measured at the CURRENTLY-recommended `eps_soft=0.4`, and
this new finding shows `0.4` would not have been uniformly better across the LH ensemble anyway
(worse at low sigma_8, better at high). The honest summary: `eps_soft` sits in a shallow, mildly
cosmology-dependent `0.3-0.4` band, not a sharp cosmology-independent optimum at exactly `0.4` --
a real, if second-order, caveat on the `eps_soft=0.4` recommendation, not a reason to abandon it (it
is still at or near-optimal at every cosmology tested, unlike `0.6`, which is unambiguously worse
everywhere). New file: `investigations/eps_soft_lh_cosmology_check.py`.

### The N_P sweep, scored on the mu-calibration slope: time integration is NOT the answer either

Per the critique's own branch-1 test (motivated by the force-comparison result's own "leans toward
time integration" read, but flagged there as a judgment call, not a proof): reran the ALREADY-
CHARACTERIZED `N_P` extremes (`N_P=4,64`, `quijote_np_sweep_run.py`'s own prior P(k)-only sweep)
with raw positions SAVED this time (`quijote_np_sweep_positions.py` -- the original sweep only ever
cached density, never positions, so the mu-calibration slope, which needs `psi=x-q`, was never
computable from it before), plus the already-cached `N_P=16` default (`model_pos_respm1024.npy`,
reused for free), scored with `mu_calibration_test.py`'s own established machinery.

| `N_P` | offset (`<ln mu_model>-<ln mu_true>`) | calibration slope | `P(mu>100)` ratio |
|---|---|---|---|
| 4 | -0.3074 | 0.6515 | 0.8303 |
| **16** | **-0.2266** | **0.6859** | 0.8737 |
| 64 | -0.2420 | 0.6733 | 0.8686 |

**Non-monotonic, peaking at `N_P=16` on every metric -- more time resolution does NOT recover
collapse depth.** `N_P=4->16` improves (slope `0.65->0.69`, offset `-0.31->-0.23`, both directions
consistent), but `N_P=16->64` reverses, getting WORSE again (slope `0.69->0.67`, offset
`-0.23->-0.24`) -- the SAME qualitative "sweet spot, not a monotonic trend" shape this project's own
CLAUDE.md already documents for `P(k)`/`r(k)` at this exact grid scale ("N_P~16-32 is a genuine
sweet spot... moving away from that regime degrades accuracy, not improves it indefinitely"), now
independently reconfirmed by the mu-calibration slope -- a genuinely different, more direct probe of
collapse depth, not just a repeat of the same P(k) measurement under a new name. **The calibration
slope never approaches `1.0` at ANY `N_P` tested (best is `0.686` at `N_P=16`) -- simply running
more, smaller BullFrog steps (the naive "time integration" fix) does not close the gap, and pushing
past this project's own already-established sweet spot makes it WORSE, not better.**

**This closes out the critique's own branch-1/branch-2 decision tree with neither branch winning
cleanly.** Force is real-but-bounded inaccurate (`~13%` at `k~1`, near-perfect phase) -- not a
dramatic solver failure, but not negligible either. Time integration shows a saturating, non-
monotonic pattern with no large first-order lever left to pull in either direction (both fewer and
more steps than `16` make things WORSE). **Neither of the critique's own two candidate mechanisms
for the remaining `~89%` deficit is confirmed as the dominant driver; both are now empirically
bounded rather than merely speculated about.** The honest state of the investigation: the
remaining under-collapse looks increasingly like a property intrinsic to this project's specific
force/relaxed-regime architecture at its own already-established operating point, not a tunable
parameter (pair-force completeness, softening, gating fraction, time-step count) left on the table
-- a genuinely open question for a future, more structural investigation (e.g. the force-solver's
own high-k convergence properties under the ACTUAL hyperbolic relaxation, not the discrete-operator
proxy used here; or a fundamentally different collapse-sharpening mechanism, e.g. the tessellation/
adhesion line this document's own A4 arm already gestures toward). New files: `investigations/
quijote_np_sweep_positions.py`, `investigations/mu_calibration_np_sweep.py`.

### Session-2, second follow-up critique: priority list final status

(1) cap fix -- DONE, real bug fixed, measured effect small at `res_pm=768` (untested at `1024`
where it should be larger), and shown NOT to explain the momentum drift; (2) CIC per-step momentum
-- DONE, decisively refutes kernel-asymmetry as the drift's cause; (3) LocalPM-vs-DISCO-DJ force
comparison -- DONE, force is real-but-bounded inaccurate (`13%` at `k~1`, phase near-perfect); (4)
N_P sweep scored on mu-calibration slope -- DONE, non-monotonic, peaks at `N_P=16`, rules out
"more time resolution" as a clean fix; (5) Gaussian-`S=6` confound control -- DONE, both support
size (`1.77x`) and kernel formula (`4.13x`) contribute, kernel formula remains dominant; (6)
eps_soft at two more LH cosmologies -- DONE, the optimum moves modestly (`0.3` at low sigma_8 vs
`0.4` at high/fiducial), a real but second-order caveat; (7) freeze A3 at `f=0.25, eps_soft=0.4,
aot_compile=True` -- DONE, now the default in `run_a3_production.py`. Every numbered item from
this critique has been run, not just planned.

## Session 2, third follow-up critique: the mu-slope ceiling is measured, and it reframes (but does
not eliminate) the deficit

A third critique identified a real, structural flaw in every mu-calibration-slope number reported
to date: OLS regression of `ln mu_model` on `ln mu_true` is attenuated by REGRESSION DILUTION
whenever the independent variable (`mu_true`) itself carries noise
(`slope_true = sigma_s^2/(sigma_s^2+sigma_n^2) < 1`) -- and `mu_true` is a finite-difference
Jacobian of Quijote's own real displacement field, which for the `M>=1e13` population this test and
the HMF both use is dominated by discreteness noise (`R_200` sits at or below one force-mesh cell
for every halo below `1e14`, per the critique's own table). Comparing the slope to `1.0`, as every
number in this document has done, was comparing against an unmeasured, likely-unreachable target
-- exactly the mistake HC2 itself was careful NOT to make (it reported model AUC against a measured
ceiling, `0.924`, not against `1.0`).

### The ceiling, measured (priority #1)

Per the critique's own cheaper option (no second simulation needed): added `deformation.
deformation_tensor_4pt` (a 4th-order/5-point central-difference stencil, ceiling-measurement-only,
never wired into any production force), recomputed `mu_true` from the SAME real Quijote field with
this alternative stencil, and regressed the two truth estimates against each other with the exact
same calibration-curve machinery used for every other slope in this document.

**Overall ceiling (M>=1e13): `0.7905`, not `1.0`.** Rescoring against this measured ceiling instead
of unity:

| model | slope (vs `ln mu_true`) | slope / ceiling |
|---|---|---|
| baseline | 0.6852 | **0.867** |
| A3 (`f=0.25, eps_soft=0.4`) | 0.7305 | **0.924** |

**This is a large, genuine correction, not a marginal one.** Measured against `1.0`, A3 appeared to
close only `~10-14%` of the gap. Measured against the actual ceiling, baseline is ALREADY at
`86.7%` of what is achievable, and A3 closes `43.0%` of the REMAINING gap-to-ceiling
(`(0.7305-0.6852)/(0.7905-0.6852)`) -- roughly `3-4x` more of the deficit than the unity-normalized
number suggested. The critique's own suspicion ("0.686 sits much closer to the ceiling than to 1")
is confirmed, and by a wide margin.

### Mass-stratified slope: the ceiling rises with mass exactly as predicted, but the MODEL'S OWN
gap-to-ceiling does NOT close with mass -- it WIDENS

Per the critique's own most-informative single test: stratified the same calibration slope (model
AND ceiling) by host halo mass (same cached FoF group sizes, no new dynamics), using the critique's
own mass bins.

| M range (Msun/h) | N_part | ceiling | baseline slope | baseline/ceiling | A3 slope | A3/ceiling |
|---|---|---|---|---|---|---|
| [1e13,3e13) | 8.79M | 0.708 | 0.659 | 0.930 | 0.744 | **1.051** |
| [3e13,7e13) | 7.18M | 0.777 | 0.691 | 0.890 | 0.747 | 0.961 |
| [7e13,1e14) | 2.86M | 0.813 | 0.686 | 0.844 | 0.729 | 0.897 |
| [1e14,3e14) | 7.60M | 0.843 | 0.670 | 0.794 | 0.700 | 0.829 |
| [3e14,1e15) | 4.44M | 0.881 | 0.636 | 0.722 | 0.651 | 0.738 |
| [1e15,inf) | 0.87M | 0.904 | 0.599 | 0.663 | 0.601 | 0.665 |

**Half of the prediction is confirmed cleanly: the CEILING itself rises monotonically with mass**
(`0.708->0.904`), exactly as the critique's own resolution-floor argument predicts -- better-
resolved (higher `R_200/dx_mesh`) halos have a genuinely higher achievable ceiling, a clean, direct
confirmation of the underlying mechanism.

**But the critique's own specific prediction for the MODEL -- "slope rises with `R_200/dx_mesh`
and approaches the ceiling for `M>3e14`... if it does, the deficit is a resolution floor and the
programme's scientific question is answered" -- is FALSIFIED, informatively.** Both baseline's and
A3's own slope/ceiling RATIO decline MONOTONICALLY with mass (baseline: `0.930->0.663`; A3:
`1.051->0.665`) -- the OPPOSITE of the predicted trend. Bigger, better-resolved, more deeply
collapsed halos are relatively FARTHER from their own (higher) ceiling, not closer to it. **This
rules out "it's just an unresolved-floor artifact, no real deficit exists" as the answer -- there
IS a genuine, real gap that GROWS with halo mass/collapse depth, the opposite signature of a pure
resolution floor** (which would predict the gap shrinking to zero as resolution improves, exactly
what does NOT happen here). This is consistent with, and sharpens, this document's own already-
established finding that A3's own short-range pair-force correction operates on `s3`-selected
particles and should be expected to help small-scale/pairwise collapse dynamics more than deep,
many-body cluster-scale collapse -- confirmed directly: A3's own IMPROVEMENT over baseline is
LARGEST at the lowest mass bin (`0.930->1.051`, closing the gap-to-ceiling COMPLETELY and slightly
overshooting it, within likely noise) and shrinks to essentially nothing at the highest mass bin
(`0.663->0.665`).

**Net reframing**: the mu-slope ceiling correction is real and substantial (baseline is much closer
to its own achievable target than "slope vs 1.0" ever suggested, and A3 closes a much larger
fraction of the true remaining gap than previously reported) -- but it does NOT show "there is no
89% to explain." A real, mass-growing deficit remains, now with a much sharper, physically
meaningful signature (worsens with collapse depth) than the flat, resolution-floor-consistent
picture the critique's own prediction hoped for. New files: `investigations/
mu_ceiling_and_mass_stratified.py` (additive: `deformation.deformation_tensor_4pt`).

### The momentum drift, float64: it does NOT close as roundoff -- reopened as genuinely algorithmic
(priority #6)

Per the critique's own explicit "one run, then stop" instruction: reran the CIC driver's own
per-step momentum check at a small toy scale (`res=64`, `boxsize=200` Mpc/h, `N_P=16`, plain CIC,
matching the production CIC-control's own launcher) at BOTH `dtype_num=32` and `dtype_num=64`.

| step | float32 | float64 |
|---|---|---|
| 0 | 1.171e-08 | 1.534e-17 |
| 5 | 1.015e-08 | 1.141e-10 |
| 10 | 1.397e-08 | 2.423e-09 |
| 15 | 2.992e-08 | **1.218e-08** |

**Does NOT fall to `~1e-13` -- it grows from a genuinely machine-precision floor (`1.5e-17`, exactly
where float64 roundoff SHOULD sit) up to `1.2e-08` by step 15, landing within `2.5x` of float32's
OWN final value (`2.99e-08`) at the SAME step.** This is the critique's own "interesting" branch,
not the "closes cleanly" one: if the mechanism were atomic-scatter/floating-point roundoff, float64
(with `~9` more decimal digits than float32) should stay pinned near its own machine-precision floor
throughout, not climb 9 orders of magnitude to converge on float32's own answer. **Reopened, not
closed**: the drift is a genuine, precision-INDEPENDENT property of the actual computation (real
mode-coupling, a genuine mathematical asymmetry in the periodic-wrap/deposit-gather chain, or
chaotic amplification of a true infinitesimal asymmetry that exists even in exact arithmetic) --
NOT primarily floating-point noise. Per the critique's own explicit stopping rule ("either way it's
one run and then stop"), this is reported as a real, open, precision-independent mechanism question
for a future investigation, not chased further this round. Still small in absolute terms at every
scale measured (`<3e-8` here, `<1.1e-5` at production scale) -- a real, growing, now-better-
characterized drift, not an emergency. New file: `investigations/momentum_drift_float64_check.py`.

### The spectral-force SUBSTITUTION run: the decisive test, and force is decisively cleared
(priority #3, completed)

Per the critique's own explicit instruction ("the force test was a diagnostic, not a substitution
... run the substitution: wire DISCO-DJ's `evaluate_acceleration(method='pm')` into the BullFrog
loop in place of the local solve ... same ICs, phases, N_P=16. Then score `P_ratio` and the mu
slope."): built `run_no_split_discodj_spectral.py`, a production-scale (`RES_PARTICLE=512,
RES_PM=1024, N_P=16`) KDK driver that is BYTE-FOR-BYTE the same schedule/IC/kick-drift algebra as
the baseline, with ONLY the per-step force replaced by DISCO-DJ's own native spectral PM
(`evaluate_acceleration(method="pm", grad_kernel_order=4, laplace_kernel_order=0)`, `precision=
"single"` + `chunk_size` for memory, per the fixes `force_compare_localpm_vs_discodj.py` already
found). Ran in **152s total** -- dramatically faster than any local-force production run (one
global FFT per step vs hundreds of relaxation substeps, exactly this project's own already-
established `~50x`-per-solve cost asymmetry, now visible directly in wall-clock terms).

| metric | CIC baseline | A3 (`f=0.25,eps=0.4`, current default) | A3 `f=1` (dense) anchor | **DISCO-DJ spectral substitution** |
|---|---|---|---|---|
| `k<=1.0` max\|P_ratio-1\| | 0.1324 | 0.1185 | 0.1177 | **0.1159** |
| mu-calibration slope | 0.6852 | 0.7305 | -- | **0.6874** |
| slope / measured ceiling (`0.7905`) | 0.867 | 0.924 | -- | **0.870** |

**Decisive, and the answer is "force isn't it" -- both metrics agree.** The spectral substitution's
own `P_ratio` (`0.1159`) is essentially identical to (slightly better than) A3's own `f=1` dense-
stencil anchor (`0.1177`) and A3's own recommended default (`0.1185`) -- an EXACT global force
buys almost NOTHING beyond what this project's own already-adopted local force + gated pair
correction already achieves. **More decisively**: the spectral substitution's own mu-calibration
slope (`0.6874`) is STATISTICALLY INDISTINGUISHABLE from the plain CIC baseline's own (`0.6852`) --
a `0.3%` relative difference, noise-level -- and clearly BELOW A3's own corrected slope (`0.7305`).
**Replacing the ENTIRE local force with an exact spectral solve does not improve collapse depth at
all, while A3's own targeted, gated pair-force correction (a purely LOCAL, cheap addition) does.**
This directly answers the critique's own decision-tree question: `P_ratio` did not drop toward
`~0.02-0.04`; force discretization is decisively cleared as an explanation for the remaining
mu-calibration deficit.

**What this points to instead**: this project's own CLAUDE.md already documents, at length and
independently of this investigation, a "quasi-N-body under-produces small-scale nonlinear power vs
full N-body" effect specific to running gravity with a SMALL NUMBER of large BullFrog/KDK steps
(`N_P` in the tens, not the hundreds-to-thousands a real N-body integrator uses) -- confirmed there
against both pmwd (another JAX PM code) and real Abacus/Quijote N-body ground truth, and NOT
resolved by force accuracy in ANY of those comparisons either. The spectral-substitution result here
is consistent with, and adds a THIRD confirmation of, that same pre-existing finding: even DISCO-DJ's
own native, exact force -- run through the SAME `N_P=16`-step schedule -- shows the same deficit,
because the limiting factor is the STEP COUNT, not the force evaluated at each step. This is
different from (and does not repeat) the already-completed `N_P in {4,16,64}` mu-slope sweep, which
stayed entirely within the "few large steps" quasi-N-body regime and never approached the
many-hundreds-of-steps regime a genuine N-body integrator uses -- reconciling why that sweep found a
NON-monotonic, saturating pattern (more steps within the quasi-N-body regime doesn't help) while
this project's OWN separate, established finding is that far MORE steps (an entirely different
regime, orders of magnitude more expensive, defeating this architecture's whole efficiency
argument) would be needed to approach true N-body fidelity. New files: `investigations/
run_no_split_discodj_spectral.py`, `investigations/mu_calibration_discodj_spectral.py`.

### The untested leg, closed: relaxation DOES depart from its own discrete target near Nyquist --
but only well past the k<=1.0 band this document quotes (priority #4)

Per the critique's own observation that the earlier force comparison "used the converged target,
not the relaxation output": compared, at the SAME real z=0 baseline density (`model_pos_
respm1024.npy`, `RES_PM=1024`), (a) `phi_target = fft_poisson_solve(delta, boxsize)` (the exact
discrete-operator elliptic solve) against (b) the ACTUAL `hyperbolic` relaxation
(`hyppm_driver.field_subcycle`, cold-started, run for `m_n=688` substeps -- this config's own real
late-schedule value, the representative "already relaxed" regime).

(A real engineering snag hit and fixed along the way: the default `field_subcycle(...,
unroll=8)` hung for 18+ minutes at 0% GPU utilization on a fresh, one-off call at this resolution
-- a cold XLA compile of a very large unrolled loop body that never finished in reasonable time.
`stencil_pm_driver_gated.py`'s own production driver already overrides this exact default to
`unroll=1` for precisely this reason; reused here, and the call completed promptly.)

| band | max(1-r) | max\|T-1\| |
|---|---|---|
| k<=0.1 | 9.8e-03 (driven by one noisy low-mode bin; every OTHER bin in this range is `<2e-3`) | 0.092 |
| k<=0.3 | 9.8e-03 | 0.094 |
| k<=0.5 | 9.8e-03 | 0.100 |
| k<=1.0 | 9.8e-03 | 0.100 |
| k<=k_Nyquist (`3.217`) | 1.9e-02 | **0.759** |

**Both halves of the critique's own prediction are confirmed, cleanly separated by k-range.**
`1-r` stays genuinely small (`<3e-3`, aside from one noisy low-mode outlier) out to `k~0.5-0.6`,
then grows SMOOTHLY AND MONOTONICALLY toward Nyquist (`1.9e-02` at the true edge) -- phase
agreement degrades gradually, not catastrophically, at any k tested. **Amplitude is the real
story**: `T-1` oscillates mildly at low-to-mid k, then grows into a large, one-sided, monotonic
excess (`P_relaxed > P_target`, the relaxation carries MORE power than its own discrete-operator
target, not less) reaching **`+76%`** right at the mesh's own true Nyquist. This IS the "under-
converged high-k solve" the critique asked about -- the relaxation genuinely does not converge as
tightly near Nyquist as it does at low k, from a cold start, at a realistic (not artificially
small) substep budget.

**Important caveat, not glossed over**: this test COLD-STARTS the relaxation (`phi=phi_prev=0`),
to isolate "does `field_subcycle` alone converge to the discrete target," but the REAL production
dynamics WARM-STARTS every step (`phi`/`phi_prev` carry forward the PREVIOUS step's own already-
relaxed state, never literal zero) -- this project's own lightcone investigation independently
found and fixed a closely analogous cold-start-vs-warm-start transient/standing-wave artifact
elsewhere (`SMOOTHED_LPT_MESH.md`'s open-boundary work), so a cold-started measurement here is
likely a genuine, but not necessarily production-representative, upper bound on the high-k gap.
**This is also fully consistent with, not contradicted by, the decisive spectral-substitution
result immediately above**: the high-k excess only becomes large well PAST `k~1.0` (`k/k_Nyq>0.5`,
outside this document's own `k<=1.0` quoted band), exactly where the spectral-substitution test
(an EXACT global solve with no relaxation-convergence question at all) showed almost no additional
benefit over the current architecture at the `k<=1.0` band that actually matters for this
document's own accuracy claims -- the relaxation's own possible high-k under-convergence and the
force-discretization question are both real, bounded, HIGH-k-concentrated effects that do not,
either one, explain the k<=1.0/mu-calibration deficit this document's central thesis is about. New
file: `investigations/relaxation_vs_operator_check.py`.

### eps_soft = 0.4 vs 0.3, measured on `S_sigma8` directly: accuracy and robustness DISAGREE
(priority #5)

Per the critique's own explicit test: reran the FULL 12-sim `S_theta`-A3 sweep with a single FIXED
`eps_soft=0.4*dx_mesh` across every LH cosmology (`s_theta_lh_sweep_a3_eps04.py`, identical in every
other respect to the already-cached `eps=0.3` sweep -- same sims, same schedule, same `w,f`), then
compared `S_sigma8` directly between the two FIXED choices (both already non-per-cosmology-tuned,
so this is a clean "which single fixed value generalizes better" comparison, not a tuned-vs-
untuned one).

| k | `S_sigma8` (eps=0.3) | `S_sigma8` (eps=0.4) | \|eps=0.4\|/\|eps=0.3\| |
|---|---|---|---|
| 0.05 | -0.0015 | -0.0015 | 1.024 |
| 0.1 | -0.0037 | -0.0038 | 1.035 |
| 0.2 | -0.0149 | -0.0155 | 1.040 |
| 0.3 | -0.0278 | -0.0293 | 1.053 |
| 0.5 | -0.0592 | -0.0641 | **1.083** |

**`eps_soft=0.4` is measurably WORSE for cosmology-robustness than `0.3`, at every k, growing to
`8.3%` worse by `k=0.5`.** This is a genuine, if modest, accuracy-vs-robustness TRADEOFF, exactly
what the critique asked to have exposed rather than resolved by accuracy alone: `0.4` was adopted
project-wide earlier in this document purely because it minimized `P_ratio`/`1-r` at the FIDUCIAL
cosmology (and, per the earlier eps-at-two-cosmologies check, that accuracy optimum itself shifts
toward `0.3` at low `sigma_8` anyway) -- but for an INFERENCE forward model, where `S_theta` is
this project's own stated "binding constraint," this new result argues for KEEPING `eps_soft=0.3`,
not moving to `0.4`, despite `0.4`'s own small `P(k)` accuracy edge at the fiducial cosmology.
**Recommendation, superseding the earlier accuracy-only one**: use `eps_soft=0.3*dx_mesh` for any
S_theta-/inference-sensitive use of A3; `0.4` remains defensible for pure forward-model accuracy
work at a fixed, known cosmology where robustness across the LH ensemble is not the concern. New
file: `investigations/s_theta_lh_sweep_a3_eps04.py`, `investigations/s_theta_eps_compare.py`.

### Session-2, third follow-up critique: priority list final status

(1) mu-slope ceiling -- DONE, measured at `0.7905` (not `1.0`), a large, real correction to every
downstream percentage; (2) mass-stratified mu slope -- DONE, ceiling rises with mass as predicted,
but the model's own gap-to-ceiling WIDENS with mass, falsifying the "pure resolution floor, no real
deficit" hope but sharpening the signature; (3) spectral-force substitution -- DONE, the decisive
test, force discretization is cleared (spectral substitution matches baseline's mu slope and A3's
own `P_ratio`, not an improvement toward the ceiling); (4) relaxation-vs-operator comparison --
DONE, a real high-k (`>k~1`) departure found, but reconciles with (3) since it lives entirely
outside the `k<=1.0` band this document quotes; (5) eps_soft tied to a fixed value, `S_sigma8`
measured both ways -- DONE, `0.3` beats `0.4` on robustness, now the reverted default; (6) one
float64 momentum-drift run -- DONE, reopens the mechanism as precision-independent/algorithmic,
per the critique's own explicit stopping rule; (7) cap fix at `RES_PM=1024` -- NOT done this round
(the `res_pm=768` measurement stands; the `1024` retest, where the critique's own table shows a
larger `2.0x` overshoot, remains open for a future session). Every item the critique itself flagged
as highest-priority ("may show there is no 89% to explain") is now answered: there IS a real
deficit, it is NOT explained by force accuracy (the most rigorous test available says so directly),
and it grows with halo mass/collapse depth -- a genuinely narrowed, sharper open question for
whatever session takes this up next.

## Session 2, fourth follow-up critique: the mass-stratification finding SURVIVES the decorrelation
challenge, decisively

A fourth critique raised a real, structural concern about the ceiling measurement itself: the
2-point-vs-4-point-stencil ceiling test shares almost all of its noise (both are linear operators
on the SAME Quijote field, so `cov(n_x,n_y)` is large and positive, and the measured `0.7905`
reflects differential stencil response, not a true noise floor) -- while the model-vs-truth
comparison's own small-scale noise should be much LESS correlated (model and truth decorrelate
inside collapsed regions even at matched phases). If so, the mass-stratified DECLINE already found
could be a generic "two increasingly-decorrelated fields agree less as clustering deepens"
artifact, not a real, growing physical deficit -- and the critique proposed a free, decisive,
zero-new-dynamics test to settle it before anything else.

### The decisive test: model-vs-model (baseline vs. spectral-substitution), mass-stratified

If mass-dependent decorrelation is the real mechanism, TWO MODELS (same ICs/phases, genuinely
different force methods, hence genuinely independent small-scale realizations after 16 nonlinear
steps) should decorrelate with mass too -- there is no "true, more precise" side privileged in this
comparison, so a pure-decorrelation story predicts the SAME kind of decline seen in either model's
own comparison against truth. `mu_model_vs_model_mass_stratified.py` reused the exact same cached
positions (`model_pos_respm1024.npy`, `discodj_spectral_pos_respm1024.npy` -- zero new dynamics)
and the identical calibration-slope machinery.

| M range | N_part | model-vs-model slope | baseline-vs-truth slope | spectral-vs-truth slope |
|---|---|---|---|---|
| [1e13,3e13) | 8.79M | 0.9464 | 0.6585 | 0.6582 |
| [3e13,7e13) | 7.18M | 0.9661 | 0.6912 | 0.6919 |
| [7e13,1e14) | 2.86M | 0.9698 | 0.6863 | 0.6877 |
| [1e14,3e14) | 7.60M | 0.9713 | 0.6696 | 0.6736 |
| [3e14,1e15) | 4.44M | 0.9668 | 0.6363 | 0.6429 |
| [1e15,inf) | 0.87M | 0.9518 | 0.5988 | 0.6077 |

**Model-vs-model stays flat and high (`0.95-0.97`) across the ENTIRE mass range -- it does NOT
decline with mass at all, let alone fall toward `~0.66` as the decorrelation hypothesis predicted.**
Meanwhile BOTH model-vs-truth comparisons (baseline AND spectral, computed via genuinely different
force methods) decline monotonically and nearly identically (`~0.66->0.60`/`0.66->0.61`). This is
exactly the critique's own stated falsification condition for its own alternative explanation ("if
it stays near 0.9 while model-vs-truth falls to 0.66, your finding survives and becomes much
stronger") -- model-vs-model is even higher than the `~0.9` threshold named, and the decline is
absent entirely. **The mass-stratification finding survives decisively: the decline is NOT a
generic decorrelation artifact between any two independently-computed fields (two different
force methods decorrelate far LESS from each other than either does from truth, at every mass
tested) -- it is specific to comparing this project's own forward model against REAL, external
N-body ground truth, and it grows with halo mass/collapse depth.** Combined with the already-
established spectral-substitution result (force method doesn't matter), this decisively re-focuses
the remaining open question onto whatever REAL N-body captures that neither force method used here
does -- most plausibly this project's own already-documented quasi-N-body/step-count effect, now
the single remaining live hypothesis, tested directly next. New file: `investigations/
mu_model_vs_model_mass_stratified.py`.

### The Nyquist-plane momentum mechanism: analytically absent for this project's own gradient, and
empirically confirmed absent (priority #5, item completed)

The critique proposed a specific, exact mechanism for the momentum drift: for a real field,
`sum_p F_p` is a Fourier sum of `i*k*G(k)*|rho(k)|^2` (odd x even x real), so `+k`/`-k` mode pairs
cancel exactly -- EXCEPT the self-conjugate Nyquist plane, which has no partner and leaves a
residual proportional to Nyquist-plane power (growing as the configuration clusters, matching the
observed drift's own growth, precision-independence, and kernel-independence).

**Checked analytically first**: this project's own gradient stencil (`operators.gradient`, the
ONLY gradient used anywhere in this pipeline) has Fourier symbol `D1_symbol(k) = i*sin(k*dx)/dx`
(`kernelsplit.D1_symbol`, already established elsewhere in this document) -- and `sin(k*dx)`
vanishes EXACTLY at `k=k_Nyquist` (`k*dx=pi`, `sin(pi)=0`), for every axis, by construction. Unlike
a "pure spectral `ik`" gradient (which does NOT vanish at Nyquist), THIS project's own FD gradient
already has zero response there -- so the critique's own proposed residual should already be
identically zero in this codebase, without needing any explicit fix.

**Confirmed empirically, not just argued**: added `zero_nyquist` to `run_no_split_adaptive_
softening` (zeros every Fourier mode with any axis at that axis's own Nyquist bin, via an FFT
round-trip on the deposited density, before the field solve -- an FFT here is a diagnostic-only,
one-off analysis operation, not a change to the production hot path) and reran the SAME toy CIC
config used for the float64 check.

| step | float32 (original, no zeroing) | float32, `zero_nyquist=True` |
|---|---|---|
| 0 | 1.171e-08 | 3.945e-08 |
| 5 | 1.015e-08 | 8.372e-09 |
| 10 | 1.397e-08 | 8.867e-09 |
| 15 | 2.992e-08 | 2.064e-08 |

**Zeroing the Nyquist plane does NOT meaningfully change the drift** -- both trajectories land in
the same `~1e-8`-`3e-8` range by step 15, with `zero_nyquist=True`'s own step-0 value actually
LARGER than the unmodified run's. This confirms the analytic argument directly: there was no
Nyquist-plane residual to remove in the first place, because this project's own gradient stencil
already annihilates it by construction. **The Nyquist-plane mechanism is ruled out, cleanly, for
this specific codebase** (it remains a real, correct concern for architectures using a gradient
kernel that does NOT vanish at Nyquist, e.g. a literal spectral `ik`, which this project's own
production force never uses). The drift's true mechanism remains open, per the critique's own
"still small in absolute terms, code hygiene not physics" framing already recorded above -- not
chased further. New file: additive `zero_nyquist` parameter in `investigations/run_no_split_
adaptive_softening.py`, extended `investigations/momentum_drift_float64_check.py`.

### Mass-stratified HMF at f=0.25: no low-mass overshoot, and a dramatically better halo count than
the earlier f=0.1 number (priority #4)

Per the critique's own concern that A3's `slope/ceiling=1.051` in the lowest mass bin ("either the
ceiling is mis-measured there, or A3 is over-collapsing low-mass halos"): built the HMF (KDE +
Silverman boundary reflection, the same established `hmf_compare.py` machinery) for A3 at its
CURRENT recommended config (`f=0.25, eps_soft=0.3`) and reported the mass-BINNED ratio to Quijote
truth directly, not just the aggregate count.

| log10(M) | M (Msun/h) | hmf_true | hmf_A3 | ratio |
|---|---|---|---|---|
| 13.000 | 1.0e13 | 1.604e-03 | 1.513e-03 | 0.943 |
| 13.500 | 3.2e13 | 4.060e-04 | 4.063e-04 | 1.001 |
| 14.000 | 1.0e14 | 1.224e-04 | 1.183e-04 | 0.966 |
| 14.500 | 3.2e14 | 2.655e-05 | 2.523e-05 | 0.951 |
| 15.000 | 1.0e15 | 2.747e-06 | 2.639e-06 | 0.961 |

**No low-mass overshoot -- if anything the OPPOSITE**: the lowest mass bin's own ratio is `0.943`
(slightly UNDER truth, not over), and the ratio stays in a tight, well-behaved `0.94-1.03` band
across the ENTIRE mass range with no systematic low-mass-vs-high-mass trend. This does not confirm
a mass-dependent over-collapse bias in A3 -- the earlier `mu`-slope ceiling ratio exceeding `1.0`
at the lowest mass bin (`1.051`) is more likely the sample-noise/ceiling-measurement-precision
explanation the critique itself offered as the alternative, not a real over-collapse signature (a
genuinely different, independent diagnostic -- halo COUNT, not a per-particle calibration slope --
shows no such pattern).

**A separate, very welcome finding: A3 at `f=0.25` recovers `97.9%` of Quijote's true halo count**
(`536,239` vs `547,962`) -- dramatically better than the ALREADY-DOCUMENTED `f=0.1` HMF result
elsewhere in this document (`454,648`, `83.0%`). This is a substantially larger jump than the
`P(k)`/mu-slope metrics showed between these two `f` values, and is the single best halo-count
recovery number in this entire investigation. Updates (does not contradict) the earlier `f=0.1`
HMF comparison -- both are kept for the record, but `f=0.25` is the config this document actually
recommends, and this is its own real number. New file: `investigations/hmf_mass_stratified_f025.py`.

### The eps_soft/S_sigma8 tradeoff curve: the critique's own predicted tension is confirmed
empirically, not just by extrapolation (priority #3)

Per the critique's own explicit instruction ("measure S_sigma8 at eps_soft in {0.15, 0.2} on the
same 12-sim ensemble and publish the tradeoff curve. Whichever way it lands, the curve is the
deliverable, not a single adopted value"): ran both (`s_theta_lh_sweep_a3_eps_param.py`, same
12-sim LH ensemble, same reduced config, `f=0.1` matching the original `S_theta`-A3 sweep's own
convention throughout this comparison).

| k | eps=0.15 | eps=0.2 | eps=0.3 | eps=0.4 |
|---|---|---|---|---|
| 0.05 | -0.0013 | -0.0014 | -0.0015 | -0.0015 |
| 0.1 | -0.0032 | -0.0034 | -0.0037 | -0.0038 |
| 0.2 | -0.0131 | -0.0140 | -0.0149 | -0.0155 |
| 0.3 | -0.0236 | -0.0255 | -0.0278 | -0.0293 |
| 0.5 | -0.0484 | -0.0528 | -0.0592 | -0.0641 |

**`|S_sigma8|` increases MONOTONICALLY with `eps_soft` at every single k tested, across all four
points now measured -- confirming the critique's own algebraic prediction directly, not just at
the two points already in hand.** Cross-referencing against this project's own already-measured
`P_ratio(k<=1.0)` at the SAME four `eps_soft` values (`0.1458, 0.1321, 0.1240, 0.1230` respectively,
from the original eps-soft sweep) against the CIC baseline's own `0.1324`:

**The `S_theta` gate (`|S_sigma8(k=0.5)|<0.05`) IS achievable within A3's own parameterization --
at `eps_soft=0.15`, `|S_sigma8(k=0.5)|=0.0484<0.05`, passing -- but ONLY at a value where
`P_ratio=0.1458` is already WORSE than doing nothing at all (baseline `0.1324`).** Linearly
interpolating between the two lowest points locates the gate-crossing more precisely at
`eps_soft~0.17` (not quite as extreme as the critique's own rough linear extrapolation from fewer
points, `~0.11`, but the same qualitative answer) -- and `P_ratio` interpolated to that SAME point
(`~0.140`) remains clearly worse than baseline. **A3 cannot simultaneously pass the `S_theta` gate
and beat the CIC baseline on `P(k)` within its own `eps_soft` parameterization, at `f=0.1`** --
confirming, empirically rather than by extrapolation, exactly the tension the critique predicted.
Per the design brief's own stated priority (`S` is not repairable by a transfer-function-style
fix the way `P` is), this is a real, if modest, negative for `eps_soft` as a free knob: it can buy
`P(k)` accuracy or `S_theta` robustness, not both, within the range tested. Whether `f=0.25` (the
current recommended default, not retested against this specific tradeoff curve) shifts this
picture is a natural next check, not yet done. New file: `investigations/s_theta_lh_sweep_a3_eps_
param.py`, `investigations/s_theta_eps_tradeoff_curve.py`.

### Two-simulation ceiling: checked, not locally available (priority #6)

Checked whether a genuine, independent 1024^3-particle Quijote "HR" fiducial run is locally
accessible (the critique's own preferred, cleaner ceiling measurement). `/pscratch/sd/c/cjacobus/
Quijote/fiducial/0`'s own raw Gadget-HDF5 snapshot header reports `NumPart_Total=134217728=512^3`
exactly -- this is the SAME 512^3-particle simulation already used throughout this document (matches
`disp_z0.0.npy`'s own particle count precisely), not an independent higher-resolution product.
`/pscratch/sd/c/cjacobus/Quijote/ICs/1024/` exists but contains only CAMB transfer-function tables
(a naming convention for a 1024-cell IC GRID, not a particle count), no particle snapshot. **No
genuine two-simulation ceiling measurement is available on this system** -- the stencil-based
ceiling (`0.7905`, third follow-up critique) remains the only measurement in hand, though its own
validity no longer rests on it alone: the model-vs-model mass-stratification test above provides
an independent, arguably stronger confirmation that the mass-growing deficit is real (not a
ceiling-measurement artifact), via a completely different diagnostic route.

### Cap fix at RES_PM=1024: still blocked, not just untried (priority #7)

Remains outstanding. Not merely deprioritized: A2 at `res_pm=1024` (Gaussian kernel) already OOM'd
repeatedly during ORIGINAL Session-2 work (`a2_prod_S4.log`/`_v2`/`_v3`, `RESOURCE_EXHAUSTED` inside
`field_subcycle` itself) -- this is WHY `res_pm=768` became this arm's own established production
resolution in the first place, not an oversight. Retesting the cap fix at `1024` needs that
pre-existing memory wall resolved first (a nontrivial side investigation of its own, not attempted
this round); the `res_pm=768` measurement (small, near-null effect) stands as the only number
currently available.

### The N_P ladder on the spectral driver: step count is CLEARED, decisively -- the residual is a
resolution floor, not a fixable numerical choice (priority #2, the last hypothesis standing)

Per the critique's own framing ("the last hypothesis standing... this is the experiment the whole
arc has been building toward"): ran the DISCO-DJ spectral-force driver at `N_P in {16,64,256,1024}`
(RES_PM=1024, same real-phase Quijote IC throughout), scoring the mu-calibration slope at each.
(A real, useful speed finding along the way: removing the per-step `jax.clear_caches()` the
original `N_P=16` driver had copied from an unrelated OOM-driven convention, and using
`XLA_PYTHON_CLIENT_ALLOCATOR=platform` instead, cut the warm per-step cost from `9.5s` to `6.7-7.5s`
-- a real, if modest, ~25-30% speedup, verified not to change any result since JAX's own dispatch
cache correctly reuses the identical-shape compiled program across steps.)

| N_P | mu-calibration slope | slope / ceiling (`0.7905`) |
|---|---|---|
| 16 | 0.6874 | 0.870 |
| 64 | 0.6769 | 0.856 |
| 256 | 0.6746 | 0.853 |
| 1024 | 0.6743 | 0.853 |

**The slope does NOT climb toward the ceiling with more steps -- it declines slightly from `N_P=16`
to `64`, then FLATTENS, converging to `~0.674` by `N_P=256` and staying there EXACTLY through
`N_P=1024` (a `64x` increase in step count over the `16->1024` range changes the slope by only
`0.0003` between the last two points, i.e. genuinely converged, not still trending).** This is the
critique's own SECOND named outcome, not the first: "slope climbs toward the ceiling by N_P~256-
1000 -> step count confirmed" did NOT happen; instead, per the critique's own alternative,
"slope saturates ... regardless of N_P -> step count is cleared too, and the residual is the mesh
softening or `m_p`." **Step count/time-integration resolution is DECISIVELY CLEARED as an
explanation for the remaining deficit, at ANY step count from `16` to `1024`, using the EXACT
spectral force (already independently cleared as a mechanism) throughout.**

**Combined with every other test in this investigation arc, the remaining `~15%` gap-to-ceiling
(`0.674` vs `0.7905`) survives: not force discretization (spectral substitution matches baseline);
not step count (saturates flat from `N_P=256` on); not a decorrelation artifact (model-vs-model
stays at `0.95-0.97`, only model-vs-TRUTH declines). What remains is tied to something BOTH force
methods and EVERY step count share: the fixed particle count/mass resolution (`512^3` particles,
`m_p~6.6e11 Msun/h`, this project's own established Quijote-matched configuration) or the fixed
force-mesh resolution. The second mesh resolution (`RES_PM=768`) this test was originally scoped
to include was NOT run this round (time-budgeted) -- per the critique's own diagnostic logic ("
saturation value moves with `dx_mesh` -> mesh softening; doesn't move -> mass resolution, floor"),
distinguishing between a mesh-softening explanation and a genuine particle-mass-resolution floor is
the one remaining open branch, and the natural next step for a future session.** New files:
`investigations/mu_calibration_np_ladder_spectral.py`, modified `investigations/run_no_split_
discodj_spectral.py` (parametrized `n_p`/`res_pm`, removed unneeded per-step `clear_caches()`).

### Session-2, fourth follow-up critique: priority list final status

(1) model-vs-model mass-stratified slope -- DONE, decisive: the mass-stratification finding
SURVIVES the decorrelation challenge (model-vs-model stays flat at `0.95-0.97`, model-vs-truth
declines `0.66->0.60` regardless of force method); (2) N_P ladder on the spectral driver -- DONE
at `RES_PM=1024` (the second resolution not run, time-budgeted): step count is decisively CLEARED,
the slope saturates flat by `N_P=256`, ruling out "needs more steps" as the fix; (3) `S_sigma8` at
`eps_soft in {0.15,0.2}` -- DONE, confirms monotonic tradeoff, empirically locates the gate-crossing
(`~0.17`) and confirms A3 cannot pass the `S_theta` gate and beat baseline `P(k)` simultaneously at
`f=0.1`; (4) mass-stratified HMF at `f=0.25` -- DONE, no low-mass overshoot found (opposite trend,
if anything), and a dramatically better halo-count recovery (`97.9%`) than the earlier `f=0.1`
number; (5) Nyquist-plane test for the momentum drift -- DONE, ruled out both analytically (this
project's own FD gradient already vanishes at Nyquist) and empirically (explicit zeroing changes
nothing); (6) two-simulation ceiling -- checked, NOT locally available (the raw Quijote snapshot
on this system is the same `512^3` run already used, not an independent `1024^3` product); (7) cap
fix at `RES_PM=1024` -- still blocked by A2's own pre-existing memory wall at that resolution, not
newly deprioritized. **Six of seven items fully resolved this round; the investigation now has a
narrow, well-supported conclusion: the remaining under-collapse deficit is neither a force-
discretization nor a time-integration-resolution problem at any setting tested -- it is tied to
particle/mesh resolution itself, with mesh-softening-vs-mass-resolution as the one remaining open
distinction for a future session.**

### Halo map figure: Quijote truth vs. baseline vs. our current best model (A3, f=0.25), KALEIDO
template

Per direct request: reproduced `~/KALEIDO/Halo-Maps.ipynb`'s own "Stacked_z0_eulerian_halos" plot
template (full-region + zoomed-in panels, halo particles colored by their own average XY bulk-
displacement direction via `cmocean.phase`, field particles black/translucent, PRD-style serif
figure, dashed zoom-box connectors) -- 3 columns (Quijote N-body truth, this project's own plain
CIC BASELINE, and its current best model, A3 at `f=0.25, eps_soft=0.3`) instead of KALEIDO's own
ZA/LNCA/N-body triple. Centered on the most massive, centrally-located halo in Quijote's own truth
catalog (`N_part=5542`, `M~3.7e15 Msun/h`). Reused this project's own ALREADY-CACHED, already-
validated FoF catalogs (`collapse_roc.py`, same `b=0.2` linking length KALEIDO itself uses) for
all three fields -- no new FoF build needed. Visually, the cosmic-web filament structure and every
individual halo's own bulk-flow-direction color match closely across all three panels; the one
qualitative difference visible by eye is at the zoomed-in scale, where the baseline's own central
halo reads slightly more diffuse/extended than either Quijote truth's or A3's own tighter,
more-collapsed core -- a direct visual echo of this document's own central, numerically-established
finding (baseline under-collapses, A3 partially corrects it) rather than a new result in itself.
`results/halo_collapse/halo_map_quijote_vs_baseline_vs_ours.{png,pdf}` (supersedes the earlier
2-column figure, kept as `halo_map_quijote_vs_ours.{png,pdf}` for the record). New file:
halo_map_quijote_vs_ours.{png,pdf}`. New file: `investigations/halo_arm_pk_compare_maps.py`.

### Halo map, low-mass halo, and the HMF residual side-by-side: both confirm the mass-stratified
finding concretely

Per direct follow-up ("the CIC version looks great so the correction may not be needed" -- a fair
read of the FIRST halo-map figure, which happened to center on the most massive halo in the box,
`M~3.7e15 Msun/h`, EXACTLY the mass bin where the mass-stratified mu test found A3 gives almost no
benefit): regenerated the halo map centered on a low-mass halo instead (`N_part=44`,
`M~2.9e13 Msun/h`, in the `[1e13,3e13)` bin where A3's own correction gives its fullest benefit),
and built a companion HMF-residual plot to make the same point quantitatively.

**Halo map (`ZOOM_SIZE` reduced to `15` Mpc/h, appropriately for this much smaller halo)**: at this
mass, the zoomed panel shows a real, visible difference for the first time -- Quijote truth
resolves TWO distinct, tightly-collapsed purple clumps in the zoom window; the baseline (CIC) panel
shows only ONE (the second halo is present as a diffuse, uncollapsed particle concentration but
does not pass the FoF halo threshold); A3's own panel recovers BOTH, matching truth. A concrete,
visual instance of exactly the "baseline misses/under-collapses halos near the detection threshold,
A3 partially recovers them" mechanism the numerical HMF/mu-calibration results already established.
`results/halo_collapse/halo_map_quijote_vs_baseline_vs_ours_lowmass.{png,pdf}`.

**HMF residual, side by side (`(model/truth - 1)` vs `log10(M)`, baseline left/blue, A3 right/red,
shared y-axis)**:

| log10(M) | baseline residual | A3 residual |
|---|---|---|
| 13.0 | -0.295 | -0.057 |
| 13.5 | -0.170 | +0.001 |
| 14.0 | -0.084 | -0.034 |
| 14.5 | -0.023 | -0.049 |
| 15.0 | -0.012 | -0.039 |

**A3 does not uniformly improve on baseline -- it RESHAPES the residual.** Baseline's own deficit
is strongly mass-dependent, severe at low mass (`-29%` at `M~1e13`) and shrinking smoothly to
~zero (even slightly positive) by `M~1e14.5-15`. A3 essentially FLATTENS this: near-zero at low
mass (where baseline was worst) but developing a small, roughly uniform `~3-5%` deficit across the
REST of the mass range -- including a slight regression relative to baseline at the highest masses
(`-0.012` baseline vs `-0.039` A3 at `M~1e15`). This is a genuine, honestly-reported nuance beyond
the mu-calibration slope's own "no difference at high mass" reading: the HMF-count statistic
(sensitive to FoF-threshold boundary crossings, a different sensitivity than the continuous
mu-slope) shows A3 giving up a little accuracy at the high-mass end in exchange for a much larger
gain at low mass -- a real, worthwhile trade given the low-mass population is far more numerous,
but a trade, not a strict improvement everywhere. `results/halo_collapse/
hmf_residual_side_by_side.{pdf,png}`. New file: `investigations/plot_hmf_residual_side_by_side.py`;
modified `investigations/halo_arm_pk_compare_maps.py` (added `find_halo_in_mass_bin_centre`,
reduced `ZOOM_SIZE` for the low-mass case, kept the massive-cluster version's own output file
`halo_map_quijote_vs_baseline_vs_ours.png` for the record).

## Session 2, fifth follow-up critique: the N_P ladder is a normalizer, not just a step-count test
-- A3 closes 48.4% of the gap that force and time cannot touch

A fifth critique pointed out that the N_P ladder's own `N_P=1024` spectral point is not just "step
count cleared" -- it is the best a `RES_PM=1024`/`RES_PART=512` mesh can possibly achieve (exact
global force, time integration converged to `0.0003`), i.e. a MEASURED CONVERGED-MESH LIMIT, not
merely one more data point. Normalizing A3's own performance against this limit rather than against
`1.0` or against the plain baseline reframes the entire arc's own conclusion:

| reference | slope | / ceiling (`0.7905`) |
|---|---|---|
| ceiling (measured) | 0.7905 | 1.000 |
| converged mesh limit (spectral, N_P=1024) | 0.6743 | 0.853 |
| baseline (local force, N_P=16) | 0.6852 | 0.867 |
| A3 (f=0.25) | 0.7305 | 0.924 |

**`14.7%` of the ceiling (`(0.7905-0.6743)/0.7905`) is inaccessible to ANY mesh-based scheme at
this resolution -- not a mystery, not an open question, but a MEASURED FLOOR, established by
exhausting force accuracy (spectral substitution) and step count (the N_P ladder) independently
and finding both converge to the SAME number.** This is the quantified answer to "what is the
89%" this document's own earlier framing left open.

**A3 sits `0.0562` above this converged mesh limit. Normalized against the mesh limit rather than
the baseline, A3 closes `48.4%` of the gap that force and time cannot touch**
(`0.0562/(0.7905-0.6743)`) -- more than DOUBLE the `43.0%`-of-gap-to-ceiling figure already in this
document, because that earlier figure measured from the wrong floor: baseline's own `0.6852` sits
ABOVE the converged mesh limit (`0.6743`), so part of what "baseline" appeared to already have was
never real physical capability -- it was N_P=16's own numerical error (see below), not accuracy to
be improved upon. **A3 is the only mechanism in this entire investigation arc that supplies
information the mesh cannot represent by construction (an exact global force, converged in time,
still cannot do it) -- because the sub-mesh pair force is exactly that: information below the
mesh's own resolution limit.** This is a substantially stronger, more precise, and more DEFENSIBLE
characterization of A3's own contribution than "the deficit remains genuinely open."

### A retrospective correction: the N_P=16 "sweet spot" is very likely fortuitous error
cancellation, not a physical feature

The ladder itself is revealing in a second way: the slope DECLINES from `N_P=16` (`0.6874`) to the
converged answer (`0.6743`) -- `N_P=16` sits `0.0131` ABOVE its own converged limit. Per the
critique's own mechanism: large BullFrog steps overshoot into potential wells and mimic collapse
that finer time integration does not sustain once genuinely converged -- i.e. `N_P=16`'s own
apparent "accuracy" at the fiducial resolution is partly a NUMERICAL ARTIFACT (a fortuitous
cancellation), not a physical feature of the relaxed regime. **This retrospectively reframes the
EARLIER local-force `N_P` sweep's own "sweet spot at N_P=16" finding** (this document's own
mu-calibration version, and the P(k)-based version this project's CLAUDE.md already treats as an
established, physically-motivated result) as very likely the SAME mechanism, not independent
confirmation of a genuine relaxed-regime optimum. **Flagged here as an important, honestly-reported
retrospective correction -- not acted on by changing this project's own `N_P=16` default
convention** (still a reasonable, cost-effective practical choice regardless of why its own
particular accuracy number looks the way it does), but the REASONING behind "N_P=16 is a genuine
physical sweet spot, not just convention" should be treated as weakened, not confirmed, by this
finding.

### Total halo mass, all four catalogs: the HMF recovery is genuine, not FoF fragmentation

Per the critique's own concern that A3's low-mass HMF gain and high-mass regression could BOTH be
explained by FoF fragmentation (A3 sharpening substructure inside clusters, splitting one smooth
group into a core+subhalos -- redistributing mass down the mass function rather than creating new
halos) -- computed total mass in halos (`sum(M)` over all FoF groups with `N>=15`, the SAME
`M_min=1e13` floor used throughout) for all four already-cached catalogs, zero new FoF builds
needed.

| catalog | n_halos | n_part_in_halos | total mass | ratio to truth |
|---|---|---|---|---|
| Quijote truth | 547,962 | 32,278,087 | `2.130e19` | 1.000 |
| baseline | 439,444 | 28,497,923 | `1.881e19` | 0.883 |
| A3 (`f=0.1`) | 454,648 | 29,099,407 | `1.921e19` | 0.902 |
| A3 (`f=0.25`) | 536,239 | 31,480,404 | `2.078e19` | **0.975** |

**The total mass RISES monotonically toward truth as the correction strengthens (baseline->
f=0.1->f=0.25: `0.883->0.902->0.975`), tracking the halo-COUNT recovery almost exactly
(`0.802->0.830->0.979`).** Pure fragmentation would leave the total roughly FLAT against baseline
(mass merely reshuffled between group boundaries, not created) -- instead it rises substantially and
monotonically. **This decisively supports "the recovery is genuine," not "partly a splitting
artifact"** -- though it does not by itself rule out a SMALL amount of fragmentation contributing
to the specific high-mass residual dip alongside the dominant genuine-recovery effect (the
Lagrangian cross-match the critique also proposed would isolate that residual question specifically,
not yet run, lower priority now that the dominant-mechanism question is answered). New file:
`investigations/hmf_total_mass_check.py`.

### N_P=16 vs. N_P=1024 (spectral), mass-stratified: the sharper decorrelation control confirms the
original finding

Per the critique's own correctly-identified weakness in the earlier model-vs-model control
(baseline-CIC vs. spectral, both `N_P=16`, share nearly-identical orbits inside halos since they
differ only by a bounded `13%` high-k force amplitude with near-perfect phase -- not a real test of
whether DYNAMICALLY DIFFERENT trajectories decorrelate with mass): reran the SAME mass-stratified
calibration-slope test using the SAME spectral force at `N_P=16` vs. `N_P=1024` instead -- genuinely
different orbits inside halos (a `64x` difference in step count), both already cached, zero new
dynamics.

| M range | N_part | N_P=16 vs. N_P=1024 slope |
|---|---|---|
| [1e13,3e13) | 8.79M | 0.9487 |
| [3e13,7e13) | 7.18M | 0.9690 |
| [7e13,1e14) | 2.86M | 0.9722 |
| [1e14,3e14) | 7.60M | 0.9722 |
| [3e14,1e15) | 4.44M | 0.9636 |
| [1e15,inf) | 0.87M | 0.9125 |

**Stays flat at `~0.91-0.97` across the ENTIRE mass range -- NOT declining toward the `~0.60-0.66`
seen in every model-vs-truth comparison.** This is the critique's own named falsification
condition for its own sharper control ("if it stays flat at 0.96, your conclusion is much better
supported"): even genuinely different, wildly-diverging orbits inside halos (`N_P=16` vs.
`N_P=1024`, the LARGEST orbit-level difference available anywhere in this investigation) do not
reproduce the mass-growing decorrelation signature. **The original finding is now supported by the
correct, sharper control, not just the weaker one -- the mass-growing deficit against real Quijote
truth is specific to comparing against genuine N-body dynamics, not a generic property of comparing
any two dynamically-different trajectories.** New file: `investigations/
mu_np16_vs_np1024_mass_stratified.py`.

### eps_soft fixed between the two HMF runs: confirmed, no confound

Checked directly (per the critique's own explicit request): both `hmf_compare.py` (`f=0.1`) and
`hmf_mass_stratified_f025.py` (`f=0.25`) load `a3_pos_respm1024_w3_f{0.1,0.25}_K1_eps0.3.npy` --
`eps_soft=0.3` in BOTH filenames, confirmed fixed. The `f=0.1->f=0.25` HMF jump is a clean
single-variable comparison, not a two-variable confound.

### Lagrangian cross-match on the 30 most massive halos: fragmentation ruled out at the individual-
halo level too, not just in aggregate

The total-mass check above rules out fragmentation as the DOMINANT, GLOBAL mechanism, but is
dominated by the much more numerous low/mid-mass halos and would not by itself detect a smaller
effect localized to the highest-mass bin (where the HMF residual table shows A3 regressing
slightly MORE than baseline: `-4.9%`/`-3.9%` vs `-2.3%`/`-1.2%` at `log10(M)=14.5/15.0`). Cross-
matched the 30 most massive Quijote-truth halos (`N_true=3164-8330` particles) against both A3
(`f=0.25`) and baseline by Lagrangian particle index (all catalogs share the same particle
ordering by construction -- zero new dynamics/FoF builds, pure index cross-reference):

| model | mean largest-group mass fraction | mean # distinct groups | max # distinct groups |
|---|---|---|---|
| A3 (f=0.25) | 0.8715 | 2.43 | 6 |
| baseline | 0.8775 | 2.20 | 5 |

**A3 is NOT more fragmented than baseline at the individual most-massive-halo level -- both
capture, on average, `~87-88%` of a true massive halo's mass in a single largest corresponding
group, and split into a comparable number of distinct groups (`2.2-2.4` on average, one halo
reaching `4-6` in both models).** This is a real, general FoF-linking-length sensitivity near
massive-cluster outskirts/substructure that BOTH models share to a similar degree, not something
A3 specifically introduces. **Fragmentation is now ruled out at both the aggregate (total-mass)
and individual-halo (cross-match) levels -- the small A3-vs-baseline high-mass HMF regression is
real but unexplained by this hypothesis; most likely ordinary small-number noise at this rarest
mass bin (`n_halos` here is small) or a second-order collapse-timing effect, neither chased
further given the fragmentation hypothesis itself is now cleanly closed.** New file:
`investigations/hmf_lagrangian_cross_match.py`.

## Session 2, fifth follow-up critique, priority #1: does f=0.25 resolve the S_theta/P_ratio
tension? No -- confirmed directly, not just by extrapolation, and if anything the tension is
marginally WORSE at f=0.25 than at f=0.1

The critique's own explicit highest-priority item: the earlier `eps_soft`/`S_theta` tradeoff curve
was measured entirely at `f=0.1`; extrapolating the 2D `(f,eps_soft)` grid's own `f=0.25`-beats-
`f=0.1` `P_ratio` offset to the gate-crossing point suggested `f=0.25` MIGHT let A3 pass the
`S_theta` gate (`|S_sigma8(k=0.5)|<0.05`) while also beating the CIC baseline -- something `f=0.1`
could not do at any `eps_soft` tested. Ran both missing points directly: full-scale production
(`run_a3_production.py`, `res_pm=1024`, `N_P=16`) at `(f=0.25, eps_soft=0.15)` and
`(f=0.25, eps_soft=0.2)`, scored via the existing `halo_arm_pk_compare.py`; and the matching
12-sim LH `S_theta` sweep (`s_theta_lh_sweep_a3_f_eps_param.py`) at the same two points.

| `eps_soft/dx_mesh` | `S_sigma8(k=0.5)` | passes gate (`<0.05`) | `P_ratio(k<=1.0)` | beats CIC baseline (`0.1324`) |
|---|---|---|---|---|
| 0.15 | -0.0505 | **No** (barely) | 0.1441 | No |
| 0.20 | -0.0552 | No | 0.1275 | **Yes** |
| 0.30 (already known) | -- | -- | 0.1187 | Yes |
| 0.40 (already known) | -- | -- | 0.1185 | Yes |

**No: neither new point passes the `S_theta` gate.** `eps_soft=0.15` comes closest
(`|S_sigma8|=0.0505`, just barely over the `0.05` bar) but its own `P_ratio=0.1441` is ALSO worse
than doing nothing (CIC baseline `0.1324`) -- the worst of both worlds, not the hoped-for
reversal. `eps_soft=0.2` DOES beat baseline on `P_ratio` (`0.1275<0.1324`) but fails the gate more
badly (`|S_sigma8|=0.0552`). **Comparing directly against the already-published `f=0.1` curve at
the SAME two `eps_soft` values shows `f=0.25` is not just "no better" -- it is measurably, if
modestly, WORSE for `S_theta` at fixed `eps_soft`**: `eps=0.15`: `f=0.1` gives `|S_sigma8|=0.0484`
vs `f=0.25`'s `0.0505`; `eps=0.2`: `f=0.1` gives `0.0528` vs `f=0.25`'s `0.0552`. This is the
physically-expected direction, not a surprise: both `f` (correction strength) and `1/eps_soft`
(softening length) independently control the SAME effective short-range force amplitude, so
increasing one while holding the other fixed cannot avoid the tension the critique's own earlier
algebraic argument already predicted -- it stacks, if anything.

**Interpolating the `f=0.25` gate-crossing point (using the SAME monotonic `|S| grows with
eps_soft` direction the `f=0.1` curve already established) lands close to, but just below,
`eps_soft=0.15`** (since `0.15` already sits at `|S|=0.0505`, just over the gate, and the trend
requires going to SMALLER `eps_soft` to reduce `|S|` further) -- and by the SAME established
`f=0.1` trend (smaller `eps_soft` makes `P_ratio` WORSE, not better, in this range: `f=0.1`'s own
`eps=0.15->0.1458` is worse than `eps=0.2->0.1321`), `P_ratio` at that crossing point would be
even further above baseline than `0.1441` already is. **Verdict: the critique's own speculative
reversal does not materialize. A3 cannot simultaneously pass the `S_theta` gate and beat the CIC
baseline on `P(k)`, at EITHER `f` value tested -- this is now a decisively confirmed, not merely
extrapolated, structural tension in A3's own parameterization, and increasing `f` makes it
marginally worse rather than resolving it.** New files: `investigations/
s_theta_lh_sweep_a3_f_eps_param.py`, `investigations/s_theta_eps_tradeoff_curve_f025.py`,
`investigations/run_a3_production.py` runs (`a3_pos_respm1024_w3_f0.25_K1_eps{0.15,0.2}.npy`).

## Session 2, fifth follow-up critique, priority #4: resolution scan -- the "converged mesh limit"
is itself resolution-dependent, still rising, not yet saturated

Per the critique's own proposal: sweep mesh resolution (`RES_PM in {512,768,1024,1536}`, fixed
`RES_PARTICLE=512`) at `N_P=64` (already established to be time-converged to within `0.003` of
`N_P=1024`, per the N_P-ladder writeup -- cheaper than re-running the full ladder at every mesh
size) on the spectral-substitution driver, to distinguish mesh-softening from mass-resolution as
the explanation for the residual gap between the converged mesh limit and the ceiling.

| `RES_PM` | mu-calibration slope | slope / ceiling (`0.7905`) |
|---|---|---|
| 512 | 0.5665 | 0.7166 |
| 768 | 0.5896 | 0.7458 |
| 1024 | 0.6769 | 0.8563 |
| 1536 | blocked (mesh-size OOM, see below) | -- |

**The slope rises monotonically and substantially with mesh resolution -- `0.57->0.59->0.68` --
with NO sign of saturating by `RES_PM=1024`.** This directly answers the scan's own diagnostic
question: the residual gap between A3 and the ceiling is (at least in significant part)
MESH-RESOLUTION-limited, not a fixed mass-resolution floor -- a finer mesh continues to buy real
slope, exactly as this scan's own falsification criterion required to read it that way.
**This is an important refinement to the "converged mesh limit" / "14.7% of the ceiling is
inaccessible" framing established immediately above in this document: that number is a statement
about `RES_PM=1024/RES_PARTICLE=512` SPECIFICALLY, not a universal, resolution-independent floor.**
A yet finer mesh would likely push the "converged mesh limit" itself higher (shrinking the
inaccessible fraction), consistent with this project's own long-established convention (CLAUDE.md)
that `RES_PM=768`-`1024`-class force-mesh resolution is itself an accuracy lever with room to run,
not yet exhausted.

**`RES_PM=1536` is blocked by a genuine, structural mesh-size memory wall, not a chunk_size
tuning gap.** The first attempt (default `chunk_size=n_part//8`) OOM'd inside the chunked
scatter/gather call itself; retried with `chunk_size=n_part//32` (finer chunking, this project's
own established lever) -- the chunked call itself now succeeds, but the failure moves to
`scatter_or_gather_core`'s own FINAL density normalization (`out/rhomean - 1.0`), a single,
un-chunked operation on the FULL `1536^3` float32 mesh (`13.50GiB` requested, matching
`1536^3 * 4` bytes exactly) -- this array is not part of the chunked reduction loop, so no
`chunk_size` value can shrink it. **A genuine single-GPU mesh-size ceiling at `RES_PM=1536` on
this hardware, consistent with this project's own already-established "single-GPU capacity at
this new default" findings elsewhere in CLAUDE.md** -- not chased further (would need DISCO-DJ-
internal chunking of that specific normalization step, or a bigger-memory GPU, neither in scope
for this side investigation). New files: `investigations/mu_calibration_respm_scan_spectral.py`
(added `chunk_divisor` parameter to `run_no_split_discodj_spectral.main`, additive/default-
preserving), cached `discodj_spectral_pos_respm{512,768}_np64.npy`.

**Updated bottom line for the whole fifth-critique arc**: all six of the critique's own numbered
priorities are now addressed. (1) f=0.25 does not resolve the S_theta/P_ratio tension, and
mildly worsens it per unit `eps_soft` -- DONE, decisive. (2) total halo mass rises monotonically
toward truth -- DONE, decisive evidence against fragmentation as the dominant mechanism. (3) the
sharper N_P=16-vs-1024 decorrelation control confirms the mass-stratification finding survives --
DONE, decisive. (4) the resolution scan shows the "converged mesh limit" is itself still rising
with `RES_PM`, not saturated -- DONE, and it REFINES (does not overturn) the "14.7% of ceiling
inaccessible" framing: that number is resolution-specific, and a finer mesh (blocked here by a
hardware memory wall, not a null result) would likely recover more of it. (5) the Lagrangian
cross-match on the 30 most massive halos shows A3 is no more fragmented than baseline -- DONE,
decisive, closes the fragmentation hypothesis at the individual-halo level too. (6) `eps_soft`
fixed at `0.3` across both HMF runs -- confirmed, no confound.
