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
