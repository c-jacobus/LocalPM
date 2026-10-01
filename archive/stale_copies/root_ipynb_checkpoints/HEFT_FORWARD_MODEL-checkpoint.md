# HEFT_FORWARD_MODEL.md

**Program:** Validate Hyppm as the displacement + velocity engine for a second-order
Hybrid EFT (HEFT) galaxy forward model, against Quijote at matched phases.

**Status:** supersedes the headline metrics of `DIFFERENTIABLE_HALO_COLLAPSE.md`.
See §9 for what is retired, demoted, and carried forward.

**Audience:** Claude Code. Everything in §§3–7 is meant to be executed. §§1–2 and §§8–10
are context and gates; read them before writing code, do not skip to the tests.

---

## 1. Why the goals changed

The previous program targeted the matter-field transfer function deficit `T(k)` as the
headline metric, on the implicit assumption that the inference chain consumes a nonlinear
*density field*. It does not. Under a HEFT forward model the chain consumes the
**displacement field** `Psi(q)` and, in redshift space, the **velocity field** `v(q)`.
The density field is an intermediate that never appears in the likelihood.

HEFT construction (for orientation, not for implementation — see §5):

```
w(q)      = 1 + b1*d_L + b2*(d_L^2 - <d_L^2>) + bs2*(s_L^2 - <s_L^2>) + bn2*lap(d_L)
1 + d_g(x) = integral d3q  w(q) * delta_D(x - q - Psi(q))
```

Bias operators are built from the **initial** field smoothed at a Lagrangian scale.
No scale cut is applied to the evolved field. All nonlinearity in the tracer field is
carried by `Psi`. Consequences that drive this spec:

- `Psi` fidelity, not `T(k)`, sets the reach of the forward model.
- The bias coefficients `b_i` enter **linearly**, so they can be profiled out with an
  analytic least-squares solve. No MCMC over bias nuisances.
- A random displacement error damps the advected field as `exp(-k^2 sigma^2 / 2)`,
  which is degenerate with the `bn2` higher-derivative counterterm. Random error is
  therefore cheap. **Structured** error is not. See §4.
- Redshift space enters by adding `v_z/(aH)` to `Psi`. The RSD displacement is of order
  3–5 Mpc/h, an order of magnitude larger than the real-space error budget, so the
  velocity field is expected to be the binding constraint. See §6.

Literature anchors for target-setting (independent, do not re-derive):
HEFT fits halo `P(k)` to sub-percent accuracy to `k ~ 0.6 h/Mpc`; galaxy two-point
statistics to `k ~ 0.7 h/Mpc`; 5% level to `k ~ 0.8–1.0 h/Mpc` including in redshift
space; unbiased cosmology in a 3x2pt setting to `kmax = 0.4 Mpc^-1 ~ 0.6 h/Mpc`.
The ceiling is set by intra-halo (1-halo) tracer physics, not by dynamics — which is
exactly why displacement fidelity buys reach right up to that ceiling and not past it.

---

## 2. Revised project goals

### Primary

Deliver a differentiable, non-periodic `(Psi, v)` pair of sufficient fidelity that a
second-order HEFT forward model built on Hyppm output reaches, relative to the same
pipeline built on Quijote's own `(Psi, v)`:

| Quantity | Real space | Redshift space |
|---|---|---|
| `P_err` excess over N-body floor | ≤ 20% | ≤ 30% |
| `P_err` whiteness (see §5.4) | non-whiteness ≤ 0.15 to k = 0.6 | ≤ 0.20 to k = 0.4 |
| Recovered `b_i` shift | within 1 sigma of floor-fit `b_i` | same |
| `sigma_8` recovery bias | ≤ 0.3 sigma_stat | ≤ 0.3 sigma_stat |

with `b_i` stable across the Quijote derivative range (§7).

### Secondary (the differentiator)

**Exact nonlinear velocity advection for HEFT-RSD.** Snapshot-based HEFT work cannot
finite-difference `dPsi/dt` because public suites lack closely spaced snapshots; the
published Lyman-alpha HEFT-RSD model falls back on Zel'dovich-advected velocities for
this reason. Hyppm has `dPsi/dt` exactly along the trajectory. H4d quantifies the gain.
This is the strongest available claim that Hyppm does something structurally unavailable
to the alternative.

### Tertiary

Repurpose the A3 collapse score as a **candidate sixth Lagrangian operator** (§5.2,
optional arm). Under this framing the score does not need to be quantitatively correct;
it needs to be a smooth, cosmology-controlled function of the initial field spanning a
direction the standard basis misses.

### Explicit non-goals

- Peak sharpening of the evolved density field.
- Halo finding in the inference loop. At `m_p = 6.57e11 Msun/h`
  (512^3, 1 Gpc/h, Om = 0.3175) a 20-particle FoF group is `1.3e13`. LRG hosts sit at
  or below the resolution limit; ELG hosts are sub-particle. This is an architecture
  constraint, not an accuracy one, and no halo finder fixes it.
- Matter-field `T(k) = 1` as an end in itself.

---

## 3. Phase H0 — plumbing integrity (blocking)

Nothing downstream is trustworthy until every item here passes. Write each as a test
that returns pass/fail plus the measured quantity, not a plot.

**H0.1 Lagrangian coordinate recovery.** Quijote Gadget particle IDs index the initial
lattice. Recover `q(id)` and *verify the ordering empirically* rather than assuming
row-major: reconstruct `q`, compute `Psi = x - q` with periodic unwrapping at `z = 0`,
and check that `|Psi|` has a sane distribution (rms of order 5–8 Mpc/h, no population at
`~L/2` which would indicate a transposed axis convention). Report the rms and the
fraction of particles with `|Psi| > L/4`. **Fail if that fraction exceeds 1e-4.**

**H0.2 Periodic unwrapping.** `Psi` must be computed with minimum-image convention.
Assert `max|Psi_component| < L/2` by construction.

**H0.3 Phase match.** Confirm Hyppm and the Quijote realization share ICs, by
cross-correlating the two linear input fields: require `1 - r(k) < 1e-9` across the band.
If this fails, everything else is meaningless. Report `max(1-r)` and the k at which it occurs.

**H0.4 Deposit kernel and mesh commensurability.** Use TSC for all deposits, and choose
`res_pm / res_part` **non-commensurate**. The known checkerboard artifact at
`res_pm = 2 * res_part` is a deposit pathology, not physics, and it will contaminate every
advected operator field identically and therefore silently survive ratios. Assert the
chosen ratio is not an integer. Deconvolve the assignment window before any spectrum.

**H0.5 Zero-bias closure.** With `w(q) = 1` (constant operator only), the advected field
must reproduce the matter density field of the same simulation to machine precision, since
that is an identity, not a model. Require `1 - r(k) < 1e-10` and
`max|P_ratio - 1| < 1e-6`, reported with the k of the maximum.

**H0.6 Translation invariance of the operator pipeline.** Shift the ICs by a
non-integer number of cells, rebuild all operators and advect. Every `P_ij` must be
invariant to within 0.1%. This is the check that caught the A2 kernel-truncation problem;
it applies with equal force to the operator smoothing kernel in §5.1.

**H0.7 Growth-factor and unit conventions.** Every field carries its own convention in
metadata: whether `d_L` is scaled to `z = 0` or to the snapshot redshift, the smoothing
filter type and `Lambda`, the length unit, and the mesh. A calibrated table without its
axis convention is not a calibrated table. Assert presence of all seven keys.

---

## 4. Phase H1 — displacement error census

This is the single highest-value block and it requires no bias model at all. Run it first
after H0. It may make large parts of the A-series moot.

### H1.1 Error field

```
eps(q) = Psi_hyppm(q) - Psi_quijote(q)
```

Deposit `eps` on the Lagrangian grid (it is naturally a function of `q`, so no advection
needed — this is a regular-grid field). Report:

- `P_eps(k)`, total, and Helmholtz-decomposed into longitudinal (`eps` component along
  `k_hat`) and transverse parts. Longitudinal error is what damps density modes.
- `sigma_1^2(k_min) = (1/3) * integral_{k>k_min} d3k/(2pi)^3 P_eps(k)`, reported as a
  function of `k_min`. This separates large-scale coherent error, which a non-periodic
  local solve will have and which HEFT is largely insensitive to, from small-scale error,
  which it is not. **HEFT is exactly invariant to a global translation and sensitive only
  to gradients of `eps`.** Do not report a single `sigma_1`; report the curve.
- Per-component rms in units of `dx_mesh` as well as Mpc/h.

### H1.2 Budget comparison

Leading-order damping `T(k) ~ exp(-k^2 sigma_1^2 / 2)` gives the following budget for a
random error. Report where the measured `sigma_1` falls:

| Target | k (h/Mpc) | sigma_1 (Mpc/h) | sigma_3D (Mpc/h) |
|---|---|---|---|
| 1% in P | 0.6 | 0.17 | 0.29 |
| 1% in P | 1.0 | 0.10 | 0.17 |
| 5% in P | 0.6 | 0.37 | 0.65 |
| 5% in P | 1.0 | 0.22 | 0.39 |

At `res_pm = 512` in 1 Gpc/h (`dx = 1.95 Mpc/h`) this is a budget of **0.09 to 0.33
mesh cells**. Treat the table as a sanity frame, not a gate — the real gate is H1.3.

### H1.3 Projection onto the bias operator basis (the actual measurement)

Build the operator fields on the Lagrangian grid (§5.1) and regress the longitudinal
error against them, per k-bin:

```
C_i(k) = < eps_par(k) * conj(O_i(k)) > / < |O_i(k)|^2 >     for O_i in {d_L, d_L^2, s_L^2, lap(d_L)}
```

Then form the residual error orthogonal to the full basis and report its power
`P_eps_perp(k)`. Rank the three components explicitly:

1. **`C_delta(k)` — highest stakes.** An error linear in `d_L` is a rescaling of the
   Zel'dovich displacement, hence near-degenerate with an initial-condition amplitude
   change, hence near-degenerate with `sigma_8`. This is absorbable *and that is exactly
   the problem*: it will be absorbed into the parameter being measured. Report
   `C_delta(k)` and its k-dependence prominently.
2. **`C_{delta^2}`, `C_{s^2}` — second order.** These shift `b2` and `bs2`, which are
   marginalized nuisances. Dangerous only through their cosmology dependence (§7).
3. **`P_eps_perp(k)` — third order.** Adds to `P_err`, i.e. costs effective number
   density. Quantify it in those units in §5.4 rather than as a raw number.

### H1.4 Stratification by collapse environment

Bin `eps` by the existing `mu` statistic and by proto-halo membership (trace Quijote FoF
members back to `q`). Report `<eps_par | mu-bin>` and the per-patch centre-of-mass
displacement error as a function of halo mass. HC2 established that positions are right
and amplitude is wrong; this quantifies whether the amplitude error is *differential*
across the proto-halo patch (which smears it, and matters) or *coherent* over the patch
(which just moves it, and matters much less).

**Reporting rule:** aggregate the error field before forming any ratio. Never ratio a
per-realization quantity.

---

## 5. Phase H2/H3 — operators, advection, and the field-level fit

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

For `O_s2`: with `D_ij = grad_i grad_j phi` and `lap(phi) = d_L`, the traceless tidal
tensor gives `s^2 = s_ij s_ij = (2/3) I1^2 - 2 I2`, where `I1 = tr D` and
`I2 = 0.5 (I1^2 - tr D^2)`. **Use the invariants, not eigenvalues** — eigenvalue
decomposition is non-differentiable at degeneracies and those degeneracies are dense in
filaments and sheets, i.e. exactly where the tidal operator matters.

`Lambda` scan: `{0.5, 0.75, 1.0} * k_Nyq,part`. Express all k thresholds as fractions of
`k_Nyq`. Report `b_i(Lambda)`; instability in `b_i` under `Lambda` is a primary breakdown
diagnostic, not a nuisance to be averaged over. Note that `O_lap` is partially degenerate
with the choice of `Lambda` at leading order — both are `k^2` corrections — which is why
`bn2` is the least constrained coefficient in the literature (published central values
span roughly [-9, 4]). Do not interpret a poorly constrained `bn2` as a failure.

### 5.2 Optional sixth operator (tertiary goal)

Add `O_C = C(q)` where `C` is the A3 collapse score, mean-subtracted and normalized.
Run the H3 fit with and without it at fixed `Lambda` and report the change in `P_err`
and the AIC-style penalty for one extra linear parameter. This is a cheap add-on; do it
only after the five-operator baseline passes.

### 5.3 Advection

Advect once, deposit six times (five operators plus the constant). Same TSC kernel,
same window deconvolution, same mesh for every operator field — the fields are compared
mode by mode, so any inconsistency in assignment is a pure systematic.

Produce two complete sets:
- **Floor set:** operators advected by `Psi_quijote`.
- **Model set:** operators advected by `Psi_hyppm`.

Every downstream number is a comparison between these two. Absolute numbers from the
model set alone are not interpretable.

### 5.4 Target field and fit

**Target.** Quijote FoF halos with `N_part >= 50` (`M >= 3.3e13 Msun/h`) as the primary,
plus a mass-weighted halo field as a secondary. Record `n_bar` and `1/n_bar` explicitly
and carry them through. Do **not** paint an HOD; at this mass resolution an HOD is
unfaithful and would conflate tracer-model error with dynamics error. The
matter-field and halo-field targets are distinct estimators and must not be pooled.

**Fit.** `b_i` enter linearly, so solve normal equations over `k < k_fit`:

```
A_ij = sum_k w(k) Re[ d_i(k) conj(d_j(k)) ]
v_i  = sum_k w(k) Re[ d_t(k) conj(d_i(k)) ]
b    = solve(A, v)
```

Run two variants:
- **(a) Constant-`b_i`:** the physical model. This is what gets reported as the result.
- **(b) Per-k-bin transfer functions `beta_i(k)`:** the diagnostic. Running of `beta_i`
  with k localizes where the model breaks and in which operator direction. Report
  `beta_i(k)` curves for both floor and model sets on the same axes.

**Metrics.** For each of `k_fit` in `{0.3, 0.4, 0.5, 0.6, 0.8, 1.0} h/Mpc`:

- `P_err(k) = < |d_t - sum_i b_i d_i|^2 >`
- **Non-whiteness:** fit `P_err = a0 + a2 k^2` over the band; report `a2 * k_fit^2 / a0`.
  This is the headline metric. A white residual is cheap to marginalize; a
  scale-dependent one eats nuisance parameters and constraining power. The published
  virtue of HEFT over pure EFT is precisely that the residual comes out nearly white.
- **Effective shot-noise inflation:** `alpha = a0 * n_bar`. This puts `P_err` in the
  currency field-level inference actually trades in. Report `alpha_model / alpha_floor`.
- `1 - r(k)` between target and best-fit model — primary diagnostic, as always, not
  `P_ratio` alone.
- `max|P_ratio - 1|` **with the k at which it occurs.**

**Acceptance gate (real space):** `alpha_model / alpha_floor <= 1.20` and
non-whiteness `<= 0.15` at `k_fit = 0.6 h/Mpc`.

---

## 6. Phase H4 — redshift space

Quijote snapshots carry velocities. This block is where the project's differentiator
lives, and where the binding constraint most likely is.

### 6.1 Construction

```
Psi_s(q) = Psi(q) + (v_z(q) / (a*H(a))) * z_hat
```

Advect the same operators with `Psi_s`. Do not modify the bias expansion — RSD enters by
breaking the symmetry of the displacement field only. Record `a*H` and its convention.

### 6.2 The 2x2 experiment (do this one first)

Cross the position and velocity sources. This isolates which field is the bottleneck and
it is the cheapest high-information experiment in the whole program:

| Run | `Psi` source | `v` source | Purpose |
|---|---|---|---|
| H4a | Quijote | Quijote | redshift-space floor |
| H4b | Hyppm | Hyppm | the actual model |
| H4c1 | Hyppm | Quijote | isolates position error |
| H4c2 | Quijote | Hyppm | isolates velocity error |
| H4d | Quijote | Zel'dovich | the baseline snapshot-based work is forced to use |

H4c1 vs H4c2 answers "is it positions or velocities". H4b vs H4d is the secondary-goal
claim: if exact nonlinear velocity advection beats ZA velocities by a margin larger than
the H4c2 gap, that is the publishable result.

### 6.3 Velocity error budget

Derive and check this early, because it is likely to reset expectations. The RSD
displacement error is `sigma_dv / (aH)`. In Mpc/h at `z = 0`, `aH = 100h km/s/Mpc`, so
`1 Mpc/h` of displacement corresponds to `100 km/s`. Against the 1%-at-`k=1` budget of
`sigma_1 <= 0.10 Mpc/h`:

```
sigma_dv <= ~10 km/s   (z = 0)
sigma_dv <= ~9 km/s    (z = 0.5, aH = H0*E(z)/(1+z) ~ 88 h km/s/Mpc)
```

Relative to a typical halo velocity dispersion of 300–500 km/s this is a **2–3%
fractional velocity accuracy** requirement. The 5%-at-`k=0.6` corner relaxes this to
roughly 37 km/s, or ~10%. Measure `P_dv(k)` decomposed the same way as `P_eps` in H1.1,
report `sigma_dv(k_min)` as a curve, and state which corner of the budget Hyppm currently
occupies. **Report this number before running H4b–H4d** — if it is far outside budget,
the ordering of the rest of the program should change.

### 6.4 Metrics

Everything from §5.4, plus:

- Binned in 3 and 5 `mu` wedges. Report `P_err(k, mu)`.
- **Orientation independence** of the residual: report the spread of `a0` across `mu`
  wedges as a fraction of the mean. The claim that makes HEFT-RSD tractable is that the
  residual is scale- *and* orientation-independent; a residual that is white in k but
  varies with `mu` is a different and worse failure than one that is white in both.
- Multipoles `P_0, P_2, P_4` of the fitted model vs target, with `1 - r` per multipole.

**Acceptance gate (redshift space):** `alpha_model / alpha_floor <= 1.30`,
non-whiteness `<= 0.20`, and `mu`-spread of `a0` `<= 0.15` at `k_fit = 0.4 h/Mpc`.

---

## 7. Phase H5 — cosmology robustness (projected S_theta)

This is the central open question of the programme and the reformulation makes it both
sharper and cheaper than the unprojected version.

Use the Quijote derivative pairs. **Verify the step sizes and the seed-matching
convention from the Quijote documentation rather than from memory or from this file** —
the derivative sets are only usable if phases are matched across cosmologies, and the
step sizes have been revised between data releases. Report what you find before using it.

Parameters: `Om`, `s8` (highest priority), then `h`, `ns`, `Ob`.

### 7.1 What to measure

For each derivative point, run the full H1 + H3 pipeline (reduced config, §8) and report:

- `S_theta^raw(k) = dlnT/dlntheta` for continuity with prior results.
- **`dC_delta/dln theta`** — the derivative of the *linear-in-`d_L` displacement error
  coefficient* from H1.3. This is the highest-stakes quantity in the programme. A
  cosmology-independent `C_delta` is absorbed harmlessly into `b1`; a
  cosmology-*dependent* `C_delta` is a direct `sigma_8` systematic, because it mimics the
  IC amplitude.
- `db_i/dln theta` for all five coefficients, floor set and model set separately. The
  quantity that matters is the *difference* of the two derivatives, not either alone.
- `d(alpha_model / alpha_floor)/dln theta`.

### 7.2 The endgame test

Run the field-level fit with `sigma_8` free (or, minimally, do a two-point-derivative
Fisher projection using the measured `db_i/dtheta`) and report the recovered `sigma_8`
bias when the forward model is Hyppm rather than Quijote, in units of the statistical
error at the box volume. **This single number is the programme's result.** Everything
upstream is instrumentation for it.

**Gate:** `|Delta sigma_8| <= 0.3 * sigma_stat` across the full derivative range.

---

## 8. Compute budget and ordering

Known bottleneck: the `s3` computation runs at ~2.9 s/step against a ~6.4 ms bandwidth
bound, a ~450x gap. **Fuse it before H5.** H5 multiplies the cost by the number of
derivative points and is not affordable at current throughput. H1 and H3 at the fiducial
cosmology are affordable now.

Reduced config for H5: use the smallest `res_pm` that still passes H0.4 and H0.5, a
single `Lambda`, `k_fit = 0.4 h/Mpc`, and 5 realizations per derivative point. State the
reduced config in the output metadata so results are not later compared across configs.

**Execution order, and do not reorder without saying why:**

1. H0 (all, blocking)
2. H1.1–H1.4 — no bias model needed, may retire A-series arms
3. H6.3 velocity error budget — one number, may reset the whole plan
4. H3 real space, floor and model sets
5. H4a–H4c2
6. `s3` fusion
7. H5
8. H4d and the optional sixth operator, if time remains

## 9. Disposition of the previous programme

**Retired.** A1 (structurally incapable of sharpening; inverted clamp), A2 (spurious
low-k excess from Gaussian kernel truncation with broken translation invariance).
Neither targets a quantity the HEFT chain consumes. Do not spend further cycles on the
B-spline kernel replacement or the `sigma_p` freeze unless H1.4 shows the differential
intra-patch error is the dominant term.

**Demoted.** Matter-field `T(k)` as headline metric — keep as a monitored diagnostic
only. The `f`-sweep and the 2D `(f, eps_soft)` grid — hold until H1.4 reports.

**Carried forward.** HC0–HC13 integrity suite (still binding, extended by H0).
HC2 ROC discriminator (its finding — right positions, wrong amplitude — is the premise
of H1.4). The `mu` statistic as a stratification variable. The A3 collapse-gated stencil,
reframed as an operator generator (§5.2). All standing rules in §10.

---

## 10. Standing rules (enforce, do not re-litigate)

- Aggregate before ratioing. Never ratio before aggregating.
- Never compare `P(k)` between fields of different particle resolution on a shared mesh.
- Report `max|P_ratio - 1|` with the k at which it occurs.
- Specify all k thresholds as fractions of `k_Nyq`.
- A fitted operator must be constrained over its entire evaluation domain.
- A calibrated table carries its own axis convention.
- `1 - r(k)` is the primary diagnostic, not `P_ratio` alone.
- Prefer physically motivated corrections over fitted ones.
- Matter-field and halo-field targets are distinct estimators; never conflate them.
- Deformation-tensor invariants `I1, I2, I3`, never eigenvalues.
- Every result carries its config hash, `Lambda`, mesh, growth convention, and redshift.
- If a claim cannot be reproduced from a saved artifact, it is not a result.

## 11. Reporting

One results table per phase, machine-readable (JSON or Parquet), with a short prose
summary that states: what was measured, which gate it addresses, pass or fail, and the
single number a reader should remember. No plots in the summary; plots are artifacts
referenced by path.

Flag explicitly and separately any result that contradicts a claim in
`DIFFERENTIABLE_HALO_COLLAPSE.md`. Do not silently supersede.
