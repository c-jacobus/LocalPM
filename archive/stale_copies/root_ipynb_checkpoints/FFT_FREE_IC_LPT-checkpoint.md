# FFT-free IC and LPT synthesis for HYP-PM

**Status:** design, pre-registration phase. No measurements taken.
**Supersedes:** `hyppm_ic_fftfree_design.md`. Read Section 0 before anything else.
**Environment:** NERSC/Perlmutter, JAX. Single-GPU gates first, sharded gates later.
**Consumer:** Hyppm forward model, per chunk, per forward pass, inside the FLI loop.

---

## 0. Decision record — what changed and why

Four errors in the previous version, all load-bearing.

**0.1 The buffer was wrong by an order of magnitude, and the stated reason was wrong.**
The previous doc claimed a fine-level kernel range of `1/k_t = 10 Mpc/h` while its own
cost appendix budgeted 200 Mpc/h. Cause: `P(k) -> A k^n_s` at low `k`, so
`sqrt(P) ~ k^0.5` is **non-analytic at the origin**, and multiplying by any analytic
window leaves the non-analyticity untouched. Tail exponents in 3D (`f_hat ~ k^a`
non-analytic at 0 gives `f ~ r^-(3+a)`):

| target | low-k behaviour | real-space tail |
|---|---|---|
| `T_delta = sqrt(P)` | `k^0.5` | `r^-3.5` |
| `T_Psi = sqrt(P)/k` | `k^-0.5` | `r^-2.5` |
| `T_phi = sqrt(P)/k^2` | `k^-1.5` | `r^-1.5` |

No filter fixes this. Only an operator **analytic in `k^2`** is exponentially local.
Consequence: the fine operator `R` must *define* the split, and the coarse level must
carry `T - R` **exactly**, not `T * W_lo`. The old `W_lo + W_hi = 1` construction did
not sum to `T` below `k_t`; the mismatch was order unity in the potential.

**0.2 The multigrid path imports lattice anisotropy that is worse than the floor it
was built to beat.** The 7-point Laplacian symbol
`L_hat = (4/h^2) sum_i sin^2(k_i h / 2)` is anisotropic near Nyquist:

| | ratio to true `k^2` |
|---|---|
| half Nyquist, on-axis | 0.811 |
| half Nyquist, body diagonal | 0.933 |
| Nyquist, on-axis | 0.405 |

For a `k^-3.5` transfer function that is `(0.933/0.811)^1.75 = 1.28`, a **27% angular
error at half Nyquist**. Radial pre-warping fixes the angular average only. This is
worse than MUSIC's ~2% floor that gate P2 was written to beat, so the old P2 could
have killed the design for a reason unrelated to the idea under test.

**0.3 `C_fit` was ill-posed.** A rational function decaying faster than `1/s` has
residues summing to zero exactly, so `C_fit = sum|a_j| / |sum a_j|` diverges precisely
when the fit is good. Removed.

**0.4 The discrete-continuity argument was wrong.** `i k . i k = -k^2` exactly, so
spectral derivatives are already consistent. The only legitimate reason to prefer the
PM solver's stencils is transient suppression at the first step. That is now gate G11,
a measurement rather than an assumption.

**0.5 Retained from the critique but not adopted as stated.** Two independent latents
were proposed to dodge restriction aliasing. They do not compose with "`R` defines the
split": `A^2 + B^2 = T^2` with `B = R` needs `A = sqrt(T^2 - R^2)`, and where the fit
is good to `1e-3` that is `sqrt(2e-3) T = 4.5% T` — a square root converts a `1e-3`
operator residual into a 4.5% amplitude that the coarse grid cannot resolve. **The
additive single-latent split is strictly better** because `T - R` is `1e-3 T` there,
genuinely negligible. The restriction-aliasing problem is therefore real and must be
solved directly (Section 2.5, G4), not sidestepped.

---

## 1. The three constraints, and the one construction that meets all of them

No FFT. Real-space convolution permitted. That leaves:

1. **Applied, never inverted.** No solves in the model -> no truncation hazard, no
   `custom_vjp`, no fixed-iteration discipline, no warm-start trap.
2. **Exponentially (or better) local.** Buffer must be tens of Mpc/h, not hundreds.
3. **Exactly isotropic.** No lattice symbol anywhere in the operator.

A **sum of Gaussians applied as separable 1D convolutions** satisfies all three, and
nothing else considered does.

```
R(k) = sum_m  c_m exp(-k^2 sigma_m^2 / 2)
```

- **Isotropy.** The discrete separable symbol is `prod_i g_hat(k_i)`. For a sampled
  Gaussian the aliasing correction is `exp(-2 pi^2 (sigma/h)^2)`; at `sigma/h = 0.6`
  that is `1e-3`, at `0.7` it is `6e-5`, at `1.5` it is `5e-20`. Above the threshold
  the product collapses to `exp(-k^2 sigma^2 / 2)` — a function of `|k|` alone.
  **No lattice anisotropy at all.** (A previous estimate of `sigma/h >= 1.5` was
  needlessly conservative; the correct threshold for `1e-3` is `0.59`.)
- **Locality.** Truncation at `4 sigma` leaves `~3e-4` in the tail, and the decay is
  Gaussian, not the `B^-1/2` crawl of a truncated power law.
- **Cost.** ~9 separable passes per Gaussian for scalar + gradient (Section 2.4),
  `M ~ 10` Gaussians, ~50-70 ms per chunk (Appendix A). Roughly `5x` under the
  multigrid design it replaces.
- **Adjoint.** Linear and separable. The transpose of a 1D convolution is the flipped
  1D convolution. Use `jax.linear_transpose`.
- **Lineage.** This is Salmon's and MUSIC's convolution picture with a *separable
  kernel decomposition* replacing the tabulated 3D kernel — which is exactly where
  MUSIC's 2% off-centre residual came from (sampling a 3D radial kernel on a finite
  mesh). Frame it to Tom that way.

---

## 2. Architecture

### 2.1 Two levels, split defined by the operator

```
T = R  +  (T - R)
    ^        ^
  fine     coarse
per-chunk  global
```

- **Fine (L1).** Per chunk, `dx_hi`, core + buffer. Applies `R` by separable
  convolution. No solves. No communication beyond the buffer.
- **Coarse (L0).** Global, `dx_lo`, whole survey. Applies `T - R` exactly. Carries the
  `k^0.5` non-analyticity, BAO, and the fit residual. Rational operator via
  screened-Poisson multigrid — this is where the previous design's machinery belongs,
  and where its cost is negligible because the grid is 1-3% of the fine cell count.

**The relaxation that makes this work:** below the coarse Nyquist, `T - R` corrects
`R` *exactly*. So the fine fit only has to be accurate **above** `k_Nyq,coarse`.
Below it, `R` may be anything smooth. This dissolves BAO on the fine level entirely
(all BAO structure is below 0.4 h/Mpc) and relaxes the fit to roughly one octave.

### 2.2 The transition scale is the central design knob

Let `k_s` be the scale where `R` takes over, `sigma_max ~ 1/k_s`.

```
fine buffer (operator)   ~  4 sigma_max  ~  4/k_s
coarse Nyquist required  ~  3 k_s        ->  dx_lo ~ pi/(3 k_s)
```

Making `R` more local shrinks the chunk buffer but sharpens the `T - R` transition,
lengthening the coarse kernel and forcing a finer coarse grid. The trade is favourable
in one direction: on the *global* coarse grid, non-locality costs halo width, not
replicated volume. Indicative numbers for a 1 Gpc/h chunk at `dx_hi = 2`, 6 Gpc/h
survey, plus a 25 Mpc/h displacement buffer (sCOLA's measured value):

| `k_s` | `sigma_max` | op buffer | total buffer | chunk vol factor | `dx_lo` | coarse cells | % of fine |
|---|---|---|---|---|---|---|---|
| 0.10 | 10 | 40 | 65 | 1.44 | 10.5 | 570^3 | 0.7% |
| 0.15 | 6.7 | 27 | 52 | 1.33 | 7.0 | 860^3 | 2.4% |
| 0.30 | 3.3 | 13 | 38 | 1.24 | 3.5 | 1700^3 | 18% |

Default `k_s = 0.15`. **G1 sweeps this and reports the table with measured numbers.**

### 2.3 Latent

Single white noise field `eps` on the fine grid. Prior `-0.5|eps|^2`, exactly separable
across chunks, zero cross-chunk prior coupling. Counter-based RNG keyed on global cell
index in test mode so the field is reproducible under any decomposition.

### 2.4 The fine operator: two coefficient sets, one set of convolutions

Fit two coefficient vectors on a **shared** `sigma_m` grid:

```
R_delta(k) = sum_m c^d_m exp(-k^2 sigma_m^2/2)   ~   T_delta = sqrt(P)
R_phi(k)   = sum_m c^p_m exp(-k^2 sigma_m^2/2)   ~   T_phi   = -sqrt(P)/k^2
```

Apply as:

```
delta_hi   = sum_m c^d_m ( G_{sigma_m}  conv  eps )
Psi_hi,i   = sum_m c^p_m ( d_i G_{sigma_m}  conv  eps )
```

**Key point.** The symbol of the derivative-of-Gaussian `d_i G_sigma` is
`i k_i exp(-k^2 sigma^2/2)`, and `Psi_hat_i = i k_i T_phi`. So the displacement
coefficients *are* the potential coefficients, applied with DoG kernels instead of G
kernels. **Derivatives come from exact derivative-of-Gaussian kernels, not finite
differences — no FD anisotropy anywhere.** This is what removes error 0.2.

DoG kernels are separable: derivative-of-Gaussian along one axis, plain Gaussian along
the other two. Pass-sharing (Appendix A) gives ~9 passes per Gaussian for the scalar
plus all three gradient components.

Note `delta = -div Psi` is *not* exact at the discrete level here, because the two
coefficient sets are fit independently. That is correct and deliberate: the continuum
targets are consistent, so the discrete inconsistency sits at the fit-error level
(`1e-3`), which is far better than inheriting the 27% Laplacian anisotropy from
deriving one from the other.

### 2.5 Restriction to the coarse grid — Haar is not good enough

The coarse level needs `eps_lo = S eps` with `S S^T = I` (whiteness preserving).

**Haar / block-average fails.** `S_hat(k) = prod_i cos(k_i h_lo / 2)`. At
`k_t h_lo = 0.5` that is `|S_hat|^2 = 0.939` — a 6% alias in power, and it is
*separable hence anisotropic*. IC6 in the previous doc tested prolongation only and
would not have caught it.

**Use a high-order orthogonal scaling filter** — Daubechies-4 (8-tap) or coiflet-3.
For `N` vanishing moments the passband error scales as `(k h)^{2N}`; at `k h = 0.5`,
Daub4 should reach `~1e-3`. Panphasia is direct precedent: Jenkins found the degree-one
S1 blocks reconstruct phases poorly and moved to S8/S27 for exactly this reason. An
8-tap separable restriction is 24 ops/cell, applied once per pass. Cost is irrelevant;
use the longest filter that passes G4.

### 2.6 The coarse operator

`T - R` on the coarse grid, applied by rational operator + multigrid:

- **Real poles** for the smooth IR non-analytic part (`k^-1.5` in the potential). This
  is the fractional-power case the rational-SPDE literature handles (Bolin & Kirchner
  2020); AAA or Chebyshev-Pade on the real `s = k^2` axis, then partial fractions.
- **Complex-conjugate pole pairs for BAO.** The Green's function of a complex-shifted
  Helmholtz is `exp(-a r) cos(b r) / r` — a damped ring. The BAO feature in the kernel
  *is* a damped ring at the sound horizon. This is the physically natural
  representation and should need 1-2 pairs, not a special branch. Solve the pair as a
  2x2 real block system; complex-shifted Laplacians with `Re(kappa^2) > 0` are the
  well-conditioned case for multigrid.
- Multigrid: **fixed** iteration count, never a residual tolerance (H6). Symmetric
  V-cycle. Since this is 1-3% of cells, be generous with cycles.

A Gaussian sum cannot be used here: representing an oscillation in `k` by a signed sum
of kernels all centred at `k = 0` is a Prony-type problem with runaway cancellation.
Confirmed unusable; do not attempt.

### 2.7 Combination

```
phi_field = Prolong(coarse) + fine
```

Prolongation by the dual of the chosen orthogonal filter. Add the coarse contributions
to `delta` and `Psi` after prolongation — do **not** take derivatives of the combined
field with stencils, or you reintroduce 0.2.

---

## 3. Pre-registered predictions

Register before running. Do not edit after the first measurement; append outcomes.

- **P1.** G0 passes: 1LPT initialisation plus BullFrog is sufficient for
  `a_init <= 0.05`, no explicit 2LPT branch. *Confidence 0.7.* Raised from 0.6: this
  largely confirms BullFrog's stated design goal. Not higher, because ZA initial data
  genuinely lacks `D_2 Psi^(2)` and a per-step-2LPT-exact integrator does not
  automatically repair wrong initial data — only makes the residual third order.
- **P2.** Angular spread of the full discrete 3D symbol at fixed `|k|` is `< 3e-4` at
  half Nyquist. **Kill criterion: if `> 1e-2`, the separable-Gaussian isotropy claim
  has failed** and the correct action is to fall back to explicit isotropy-optimised
  3D stencils, not to tune. Compare against 27% for a 7-point Laplacian on the same
  target.
- **P3.** `M <= 12` Gaussians for `1e-3` relative fit over `[k_Nyq,coarse, k_Nyq,fine]`
  at `k_s = 0.15`.
- **P4.** `sigma_max` lands within 30% of `1/k_s`, and a `4 sigma_max` buffer achieves
  `< 1e-3` core error. G3 becomes one confirmatory run, not a sweep.
- **P5.** Truncating the buffer below `3 sigma_max` produces a **spurious low-k
  excess** and breaks translation invariance — the A2 signature, not a deficit.
- **P6.** Haar restriction fails G4 at `> 1e-2`; Daub4 or coiflet-3 passes at `< 1e-3`.
- **P7.** All `c^d_m > 0` and all `c^p_m > 0` for the fine fit, because with BAO
  excluded the targets are close to completely monotone in `k^2` (Bernstein). If true,
  conditioning is a non-issue and Beylkin-Monzon exponential-sum fitting applies
  directly. If signs alternate, report `sum|c_m| / max|R|` and treat values `> 30` as
  a warning.
- **P8.** BAO on the coarse grid needs `<= 2` complex-conjugate pole pairs for `1e-3`.
- **P9.** Per-chunk wall clock 50-100 ms at `554^3` on one H100. Stated as a
  measurement target, not a parity claim against any FFT baseline.

---

## 4. Gates

### G0 — Is 2LPT needed at all? (first, blocking)

`delta^(2)` is quadratic in `delta_L`, so mode coupling between two high-k modes
generates power at `k -> 0` regardless of any split. `grad laplacian^-1 delta^(2)` is
the only object in the IC stage that no scale split can localise. Kill it and the fine
stage is fully local.

Periodic test box, `L = 1000 Mpc/h`, `N = 512^3`. FFT reference permitted — this gate
is about dynamics, not synthesis.

| Arm | ICs | Steps |
|---|---|---|
| REF | 2LPT at `a_init = 0.02` | 100 BullFrog |
| A | 1LPT (ZA) at `a_init` | `N_step` |
| B | 2LPT at `a_init` | `N_step` |

Scan `a_init in {0.02, 0.05, 0.10}` x `N_step in {4, 6, 10}`. Evaluate at `z = 0.5`.

Metrics, all three:
1. `r(k)`, `P_arm/P_REF` on Eulerian density, `k < 0.7`.
2. Displacement: per-particle `|dPsi|` median and 95th pct; `r(k)` of `div Psi`.
3. **The ten-operator Lagrangian collapse basis built from each arm**, operator by
   operator. This is the actual downstream consumer and the only metric that answers
   the question as posed.

**Pass:** `|P_A/P_REF - 1| < 0.5%`, `1 - r_A < 1e-4`, and
`|A - REF| < 1.2 |B - REF|` on all three families.

### G1 — Fit and transition sweep

Beylkin-Monzon exponential-sum fit of `T_delta` and `T_phi` on a shared `sigma` grid,
with `sigma_min >= 0.6 dx_hi` enforced. Sweep `k_s in {0.10, 0.15, 0.20, 0.30}`.

Deliverable is the Section 2.2 table with measured entries: `M`, `sigma_max`, operator
buffer, chunk volume factor, required `dx_lo`, coarse pole count, estimated total cost.
Not a pass/fail. Choose `k_s` from it and record the choice.

**Fit the discrete truncated kernels, not the continuum Gaussians.** Define each basis
function as the actual 1D stencil that will be applied, compute its exact discrete
symbol `sum_j g_j cos(k j h)`, and fit `c_m` against those. Sampling, truncation, and
renormalisation errors are then absorbed into the fit residual and there is no separate
error budget to track.

### G2 — Isotropy (replaces the old P2)

For each basis function: 1D discrete symbol vs continuum Gaussian, target `< 1e-4`.

Then the full 3D discrete symbol `prod_i g_hat(k_i)` summed with fitted `c_m`: sample
at fixed `|k|` over a Lebedev or Fibonacci sphere of directions, at `|k| =
{0.25, 0.5, 0.75, 1.0} k_Nyq`. Report max-min spread. **Tests P2.**

Include the 7-point Laplacian on the same target as a control, to confirm the
comparison reproduces 27% at half Nyquist.

### G3 — Buffer (confirmatory)

Sweep truncation at `{3, 4, 5, 6} sigma_max`. Core field error vs an untruncated
reference. **Tests P4.** Deliberately include a `2 sigma_max` run to confirm the P5
failure signature.

### G4 — Restriction

Sweep Haar, Daub2, Daub4, coiflet-3. Two measurements:
1. `|S_hat(k)|^2` flatness over `k < k_Nyq,coarse`, and its **angular** spread.
2. The real test: total two-level field power `P_total(k)` against `P(k)` across the
   transition region. This is where the cross-term `2 R (T-R) S_hat^2` bites.

**Tests P6.** The previous doc's IC6 tested prolongation only and would have missed
this entirely.

### G5 — Coarse operator

Rational fit of `T - R` including complex pairs. Multigrid convergence on the
complex-shifted 2x2 real block system — report residual reduction per V-cycle. **Tests
P8.** Fallback if multigrid stalls: tabulated radial kernel on a coarser sub-level;
record the decision.

### G6 — Chunked vs global reference

Periodic test box with a global FFT reference available. Same white noise, synthesised
(i) globally by FFT and (ii) chunked by the two-level path.

**Pass:** `r(k) > 0.9999` and `|P_chunk/P_global - 1| < 1e-3` across the band.

### G7 — Translation invariance (standing regression)

Shift the chunk decomposition by half a chunk in each direction, re-synthesise from the
same global white noise, compare. Examine the low-k end of the difference power
spectrum specifically. Run on every subsequent change to the synthesis path, not once.

### G8 — Adjoint (one line)

The IC stage is linear. Check `jax.linear_transpose` against a finite-difference
directional derivative on a random projection, `< 1e-5` relative in float32. No
`custom_vjp`, no iteration-count memory concern, nothing to store.

### G9 — Cost and scaling

Per-chunk timing and memory at the chosen `k_s`. Then strong/weak scaling of the coarse
level with halo exchange. Reuse the harness from arXiv:2607.10983 where applicable.
**Tests P9.**

### G10 — 2LPT branch (conditional on G0 failure)

See Section 5.

### G11 — Start-up transient: spectral vs stencil-matched ICs

Do DoG-exact displacements produce a measurable transient when handed to a
stencil-based PM force solver? Compare: (a) DoG-exact `Psi`, (b) `Psi` pre-warped to
match the PM solver's gradient symbol *radially*, (c) `Psi` from the PM stencils
directly. Measure `P(k)` and `r(k)` at `z = 0.5` against the converged reference.

If (a) and (b) are indistinguishable, use (a) — it is isotropic and free. Do not
pre-warp on principle; pre-warping deliberately reintroduces anisotropy and must earn
its place.

---

## 5. Fallback: 2LPT branch

Only if G0 fails.

`delta^(2) = sum_{i<j} [phi_,ii phi_,jj - phi_,ij^2]`. The six tidal components come
from second-derivative-of-Gaussian kernels — still separable, still exact, still
isotropic. Everything local except the inverse Laplacian.

**Route A (recommended).** Restrict `delta^(2)` to the coarse grid, solve there, use
the result as Dirichlet data for a local chunk solve. MUSIC's coarse-fine structure
with the Wiener grid as the coarsest level.

**Route B (free cross-check).** Jenkins' trick: assign each particle a signed "2LPT
mass" proportional to `m * delta^(2)` and call the existing gravity solver; the
returned acceleration is `grad phi^(2)`. Jenkins introduced this precisely because the
second-order overdensity lives at irregular particle-load positions where Fourier
methods stop being straightforward. Zero new code.

**Validation reference.** Do **not** validate against MUSIC alone. MUSIC shipped an
incorrect second-order displacement field; the bug was found externally by Tassev et al.
during the sCOLA work and fixed by Hahn in v1.51. The second-order branch is the one
that historically shipped wrong. Use Jenkins' analytic spherically-symmetric test case
— three orders of magnitude in linear scale, eleven in particle mass, analytic rather
than another code.

**Adjoint.** `delta^(2)` is the only nonlinearity in the IC stage. Recompute the six
tidal components in the backward pass rather than storing them (~4 GB/chunk otherwise);
they are cheap separable convolutions on a field already retained.

---

## 6. Hazards

| # | Hazard | Mitigation |
|---|---|---|
| H1 | Kernel truncation -> spurious low-k excess. A2 precedent. | G3, G7. Reproduce the failure deliberately once. |
| H2 | Broken translation invariance from decomposition-dependent boundary error. A2 precedent. | G7 as standing regression. |
| H3 | Narrow-Gaussian aliasing and anisotropy. | Enforce `sigma_min >= 0.6 dx`. G2. |
| H4 | Haar restriction aliasing at the percent level. | G4; high-order orthogonal filter. |
| H5 | Complex-shifted Helmholtz multigrid stalls. | G5; fallback to tabulated coarse kernel. |
| H6 | Residual-tolerance solver on the coarse level makes the map non-deterministic -> inconsistent gradients, broken detailed balance. | **Fixed cycle count, never a tolerance.** Assert in code. |
| H7 | Warm-starting the coarse solve across HMC samples makes the map path-dependent. Safe within a forward pass, unsafe across samples. | Assert cold start in the IC stage. |
| H8 | Pre-warping derivatives reintroduces anisotropy. | G11 must justify it; default is DoG-exact. |
| H9 | Validating 2LPT against MUSIC alone. | Section 5, Jenkins analytic case. |

Hazards that **no longer exist** because nothing is inverted on the fine level: rational
fit conditioning on the fine band, `custom_vjp` correctness, symmetric-V-cycle adjoint
exactness, fixed-iteration discipline on the fine path, BAO branch, and the separate
wiggle grid. Five gates and one whole subsystem deleted relative to the previous doc.

---

## 7. Build order

1. **G1 fit stage, standalone.** `src/ic/gauss_fit.py`. CPU, numpy/scipy, seconds on a
   login node. Beylkin-Monzon on the discrete truncated symbols. Produces the Section
   2.2 table.
2. **G0 in parallel.** Independent — uses the existing FFT path. Separate agent run.
3. **G2 isotropy.** Pure symbol arithmetic, no fields. Cheap, and it is the kill gate.
4. `src/ic/sepconv.py` — separable G and DoG convolution with pass-sharing, halo
   handling, `jax.linear_transpose`. **G8.**
5. Fine synthesis end to end. **G3.**
6. `src/ic/restriction.py`. **G4.**
7. Coarse operator. **G5.**
8. Two-level assembly. **G6, G7.**
9. **G9, G11.**

Steps 1-3 are all cheap, all run before any field code exists, and any of them can
reshape or kill the design. Do them first.

**The single highest-value first experiment:** G1 at `k_s` scanned, with G2 run on each
resulting fit. Thirty minutes of scipy. It returns `M`, `sigma_max`, the buffer, the
sign pattern of `c_m` (P7), and the isotropy spread (P2) — five registered predictions
resolved before a line of JAX is written.

---

## 8. Deliverables

- `src/ic/gauss_fit.py`, `src/ic/sepconv.py`, `src/ic/restriction.py`,
  `src/ic/coarse_op.py`, `src/ic/synthesis.py`
- `tests/gates/g0.py` ... `g11.py`, one per gate, each emitting a JSON block with the
  registered criterion and the measured value
- `results/ic_gates.json` — accumulating ledger
- Plain-English session summary appended to `NOTES.md` after each gate run

---

## Appendix A — cost model (estimates, replaced by G9)

Chunk: 1 Gpc/h core, `dx_hi = 2`, buffer 27 (operator, `k_s = 0.15`) + 25
(displacement) = 52 Mpc/h -> `554^3 = 1.7e8` cells, 0.68 GB per float32 array.

Pass-sharing per Gaussian, for scalar + all three gradient components:

```
A = G_z conv eps                          1 pass
B = G_y conv A                            1
  G_x conv B      -> delta, phi           1
  dG_x conv B     -> Psi_x                1
C = dG_y conv A                           1
  G_x conv C      -> Psi_y                1
D = dG_z conv eps                         1
E = G_y conv D                            1
  G_x conv E      -> Psi_z                1
                                          9 passes
```

`M = 10` -> 90 passes. Traffic `90 x 2 x 0.68 GB = 122 GB` -> ~49 ms at 2.5 TB/s.
Flops `90 x 20 taps x 2 x 1.7e8 = 6e11` -> ~20 ms at 30 Tflop/s fp32. **~50-70 ms per
chunk per forward pass.**

Working memory: 4 buffers (accumulate `delta`, `Psi` on the fly rather than storing the
`M` intermediates) -> ~3 GB. Do not store intermediates; the accumulate-on-the-fly form
is what makes the shared-`sigma` design pay.

Coarse level at `k_s = 0.15`: `860^3 = 6.4e8` cells, 2.4% of the fine total. Even at
15 poles and 10 V-cycles the coarse multigrid is a minority of the budget.

## Appendix B — references

- Hahn & Abel 2011, MNRAS 415, 2101 (MUSIC), arXiv:1103.6031
- Jenkins 2010, MNRAS 403, 1859 (ic_2lpt_gen; 2LPT via N-body Poisson solver), arXiv:0910.0258
- Jenkins 2013, MNRAS 434, 2094 (Panphasia; S1 vs S8/S27 basis order), arXiv:1306.5968
- Pen 1997, ApJL 490, L127 (convolution picture), astro-ph/9709261
- Salmon 1996, ApJ 460, 59 (white-noise convolution)
- Beylkin & Monzon 2005/2010 (approximation by exponential sums)
- Bolin & Kirchner 2020, JCGS 29, 274 (rational SPDE approach)
- Tassev et al. 2015 (sCOLA; MUSIC 2LPT bug), arXiv:1502.07751
- Leclercq et al. 2020, A&A 639, A91 (buffer = max particle displacement), arXiv:2003.04925
- McAlpine, Jasche, Lavaux, Doeser, Loureiro 2026 (Manticore-Deep), arXiv:2606.10020
- Horowitz 2026 (JAX geometric multigrid PM; benchmark harness), arXiv:2607.10983
- Michaux, Hahn, Rampf & Angulo 2021 (IC truncation and discreteness errors)
