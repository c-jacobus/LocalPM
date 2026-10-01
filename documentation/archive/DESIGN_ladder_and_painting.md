> **Status note (2026-10-01 docs consolidation):** IMPLEMENTED (despite the 'specification, not yet implemented' status line below) -- see documentation/LADDER_RESULTS.md and documentation/PAINT_SPEED.md. The proposed hyppm/ module layout in sec 10 was never built; painting landed as hyppm/paint*.py.

# Design Brief: Continuation Ladder (Step × Resolution) and Redshift-Space Painting Layer

**Target:** Hyppm / LocalPM
**Status:** specification, not yet implemented
**Audience:** implementation agent (Claude Code) + reviewer

---

## 0. Scope, non-goals, and dependency order

### In scope

- **Part I** — Replace the ad-hoc MAP schedule with a two-axis continuation ladder over PM step count and force-mesh resolution, with `k_max` slaved to resolution and the HEFT operator basis held fixed across rungs.
- **Part II** — Extend the painting layer from a scalar HEFT density to a redshift-space field with a spatially varying line-of-sight deposit kernel, and move the one-halo term into the stochastic sector as a compound-Poisson noise model.

### Explicitly out of scope

- Any change to the force-correction operator `S_θ`. See §0.1.
- Halo finding, HOD, or any catalogue-level intermediate. Retired with prejudice; see §5.1 for the sharpened argument that should now be quoted in the paper.
- Replacing the outer optimizer. The ladder is an outer loop; whatever inner optimizer is current (L-BFGS, or Newton-CG if that lands first) plugs in unchanged behind the interface in §3.4.

### 0.1 Dependency on the S_θ measurement — read this first

**Neither part should be merged to the production path ahead of the `S_θ` measurement against Quijote derivative sims.** `S_θ` changes the forward model's force law, which changes (a) the landscape the ladder is annealing over and (b) the matter field the bias coefficients are fit against. Bias-layer numbers obtained before `S_θ` lands will need re-deriving.

This is a *merge* gate, not a *development* gate. Build both, validate both against fixed reference configs, keep them behind feature flags. Two items are cheap and unaffected by `S_θ` and may be run immediately:

- **G0** (redshift-space velocity-advection comparison) — uses existing machinery, no new physics.
- **L1** (step-count low-k invariance) — a property of the stepper, not of the force law.

---

# PART I — THE CONTINUATION LADDER

## 1. Design principles

### 1.1 The two axes are not alternatives and are not symmetric

| | Step count `N_s` | Mesh resolution `N_g` |
|---|---|---|
| What it limits | Temporal accuracy of orbit integration | Spatial force resolution, aliasing |
| Error at low k | ~Zero, *if the stepper is 1LPT-exact* | Nonzero — mass-assignment aliasing and force anisotropy leak down |
| Cost scaling | Linear in `N_s` | `~N_g³ log N_g` |
| Role | Pure high-k homotopy | Cost reduction |

**Consequence.** Step count is the clean homotopy path; resolution is a cost lever. They are navigated differently:

- **`N_s` is annealed** — it is the continuation parameter proper. Coarse rungs are *the same model* at the scales currently being fit.
- **`N_g` is slaved** — it is not annealed independently. It is set to the smallest mesh that does not contaminate the currently active `k_max`.

### 1.2 The 1LPT-exactness precondition

The entire argument for step count as a clean homotopy rests on the stepper reducing exactly to 1LPT in the large-scale/few-step limit — i.e. FastPM-style kick and drift factors, which DISCO-DJ supports. If the configured stepper does not have this property (e.g. plain leapfrog in `a` or in conformal time), the coarse rungs are *biased surrogates at all k* and the ladder will move between basins rather than through one.

**Gate L1 tests this precondition and must pass before anything else in Part I is built.**

### 1.3 Velocities converge more slowly than displacements

FastPM-type steppers are constructed to reproduce the ZA *displacement*. The velocity field is less controlled. Since exact nonlinear velocity advection is a headline differentiator, and since RSD couples to `v` directly rather than through continuity, the step ladder must be terminated on a **velocity** criterion, not a displacement criterion. See Gate L2.

---

## 2. Slaving `k_max` and `N_g`

### 2.1 The relation

Define the active band edge `k_max^act(rung)`. Then:

```
k_Nyq = π N_g / L_box
require:  k_Nyq ≥ R_Nyq · k_max^act,        R_Nyq = 4  (default; 3 is the floor)
→         N_g ≥ R_Nyq · k_max^act · L_box / π
```

Round `N_g` up to the next power of two. For `L_box = 1000 Mpc/h`:

| `k_max^act` [h/Mpc] | min `N_g` (R=4) | chosen `N_g` | `dx` [Mpc/h] |
|---|---|---|---|
| 0.05 | 64 | 64 | 15.6 |
| 0.10 | 128 | 128 | 7.81 |
| 0.20 | 255 | 256 | 3.91 |
| 0.40 | 510 | 512 | 1.95 |

`R_Nyq = 4` is chosen so the active band sits below `k_Nyq/4`, where CIC aliasing and the force-kernel anisotropy of a PM solver are both well below the 0.5% level. **Do not lower `R_Nyq` below 3 without re-running Gate L3.**

### 2.2 What must NOT be slaved to the mesh

This is the single most important invariant in Part I and the easiest to get wrong.

> **The Lagrangian smoothing scale `R_L` is fixed in Mpc/h and is identical at every rung.**

If `R_L` tracks `dx` (e.g. `R_L = 2·dx`, a natural-looking default), then the HEFT operators `{δ_L, δ_L²−⟨δ²⟩, s², ∇²δ_L}` change *definition* between rungs. The bias coefficients then drift for reasons that have nothing to do with the continuation, the fixed point moves discontinuously, and Gate L4 will fail for a reason that looks like basin-hopping but is not.

Set `R_L` once, from the final rung: `R_L = 2 · dx(N_g^final)`. At `N_g = 512`, `R_L = 3.91 Mpc/h`. Hold it. At coarse rungs `R_L` will be *smaller* than the local `dx`, which means the operators are mesh-limited rather than `R_L`-limited at those rungs — that is acceptable and expected, because the active `k_max` is correspondingly low. It must be logged, not "fixed."

**Other quantities that are fixed across all rungs:**

- `R_L` (above)
- The HEFT operator *set* (which operators, in which order)
- `eps_soft` **in Mpc/h**, not in units of `dx`. The current optimum `0.4·dx_mesh` is defined at `N_g = 512` → `eps_soft = 0.781 Mpc/h`, held constant. Letting `eps_soft` track `dx` changes the force law between rungs.
- Initial conditions: the same white-noise realization, band-limited by prolongation (§3.2), never re-drawn.
- Cosmology, `z_init`, `z_final`.

**Quantities that change across rungs:** `N_s`, `N_g`, `N_p` (particle count, tied to `N_g`), `k_max^act`, taper width, inner-solver tolerance, iteration budget.

---

## 3. Ladder mechanics

### 3.1 Rung schedule

Rungs are ordered pairs `(N_s, N_g)` with `k_max^act` derived. Default ladder:

| Rung | `N_s` | `N_g` | `k_max^act` | Taper `Δln k` | Rel. cost/iter |
|---|---|---|---|---|---|
| 0 | 4 | 64 | 0.05 | 0.30 | 1 |
| 1 | 8 | 128 | 0.10 | 0.30 | 16 |
| 2 | 16 | 256 | 0.20 | 0.25 | 256 |
| 3 | 32 | 512 | 0.40 | 0.20 | 4096 |
| 4 | `N_s*` | 512 | `k_max^prod` | 0.20 | — |

Rung 4 exists because of §1.3: `N_s*` is set by the **velocity** convergence criterion from Gate L2 and may exceed 32. `k_max^prod` comes from Gate G5 (§6.4), not from the resolution relation — production `k_max` is set by where model error crosses the stochastic floor, which may be *below* `0.4`.

**Band spacing.** Equal-`Δk` rungs waste effort: mode count grows as `k³`. Space rungs by equal added Fisher information, which for a roughly flat SNR band means `k_max ∝ n^(1/3)` — the doubling schedule above approximates this. Taper width is constant in `Δln k`, not `Δk`.

### 3.2 Prolongation: Fourier zero-padding, exact

Because the state variable is the white-noise field in Fourier space, prolongation is exact and needs no interpolation:

```python
def prolong(s_coarse_rfft, N_coarse, N_fine):
    """Embed a coarse rfft white-noise field into a fine grid.

    The coarse solution space is a linear subspace of the fine one, so
    the coarse fixed point is the restriction of a point on the fine
    path -- not a different object requiring interpolation.
    """
    # 1. allocate fine rfft array, zeros
    # 2. copy coarse modes into the matching |k| locations
    #    (careful with rfft layout and the Nyquist plane of the coarse grid)
    # 3. scale by (N_fine/N_coarse)**3 if the FFT convention is unnormalized
    # 4. DROP the coarse Nyquist plane entirely -- do not embed it.
```

**Two traps:**

1. **Nyquist plane.** The coarse grid's Nyquist plane is real-valued and represents a folded pair of fine-grid modes. Embedding it directly injects a spurious mode with wrong phase. Zero it.
2. **Normalization.** In whitened coordinates the prior is `N(0, I)` at *both* resolutions but with different mode counts. Confirm that `|s_fine|²` after prolongation equals `|s_coarse|²` mode-for-mode, and that the newly-introduced fine modes are initialized to **zero, not to prior samples**. Zero is the conditional mode given the coarse solution and is the correct warm start.

Restriction (fine → coarse, needed only for diagnostics) is truncation, the adjoint of zero-padding.

### 3.3 Transition criteria and backtracking

Advance from rung `i` to `i+1` when **either**:

- **(a)** the band-restricted gradient norm `‖P_band ∇f‖ / ‖P_band ∇f‖_init < τ_g` with `τ_g = 0.1`, or
- **(b)** the iteration budget for the rung is exhausted (§3.5).

Do **not** advance on a fixed iteration count alone. Condition (a) is the real criterion; (b) is a safety valve.

**On entry to rung `i+1`:**

1. Prolong (§3.2).
2. Re-evaluate the objective at the prolonged point. Record `f_entry`.
3. **Backtracking check:** if `f_entry > f_exit(rung i) · (1 + τ_jump)` with `τ_jump = 0.25` — i.e. the objective jumped by more than 25% on entry — the `k_max` increment was too aggressive. Halve `Δk_max` and insert an intermediate rung at the same `(N_s, N_g)`. Log the event. Three consecutive backtracks at the same rung is a hard failure: stop and report.
4. Re-fit bias coefficients (§3.4) before the first inner iteration.

### 3.4 Bias coefficients across rungs — the fixing protocol

Bias coefficients are **not** held fixed across rungs (unlike `R_L`). They are refit, but under a specific protocol that keeps the refit from being a source of basin motion.

```
On entry to each rung:
  1. Freeze the field s at the prolonged value.
  2. Solve for bias coefficients ONLY, on the newly active band, by
     linear least squares (the HEFT model is linear in the b_i at
     fixed field, so this is a small closed-form solve -- no
     optimizer, no forward-model re-evaluation beyond one pass to
     build the operator fields).
  3. Warm-start from the previous rung's coefficients; the LSQ solve
     makes this irrelevant for the answer but it catches conditioning
     problems if the two disagree strongly (log the delta).
  4. Unfreeze and run the inner optimizer on (s, b) jointly.
```

**Why refit rather than carry:** the coefficients are band-dependent in practice (the expansion is truncated), so carrying rung-0 coefficients into rung-3 imports a low-k-calibrated model into a band where it is wrong, producing a large spurious `f_entry` and triggering spurious backtracks.

**Why closed-form and not optimizer:** at fixed field the model is linear in `b_i`. Using a general optimizer here wastes forward evaluations and introduces a second source of non-convergence.

**Critical — do not confuse this with profiling.** This is a warm-start convenience inside the MAP loop, not an estimator. Per the Neyman–Scott result already on record (field-MAP profiling biases bias parameters by 50–113σ at 262,144 nuisance dimensions vs. 5 parameters), the *production* inference marginalizes over the field. Nothing in the ladder changes that. The ladder's output is an HMC initialization, not a point estimate.

### 3.5 Iteration budget — where the savings actually come from

A doubling ladder with equal iterations per rung costs **~1.9× the final rung alone** (`4+8+16+32 = 60` vs `32` in step-units, and worse in mesh-units). The ladder only pays if iterations are allocated inversely to rung cost.

Default allocation (fractions of total inner iterations):

| Rung | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Budget share | 0.45 | 0.30 | 0.15 | 0.07 | 0.03 |

Target: rung 3+4 together consume < 10% of iterations and the ladder total is **< 0.5×** the cost of a direct solve at the final config. That target is Gate L5's acceptance criterion.

Inner-solver tolerance should loosen correspondingly: tight tolerance at rung 0 (cheap, and the answer there is the foundation), loose-then-tightening at the top.

### 3.6 Interface

```python
@dataclass(frozen=True)
class Rung:
    n_steps: int
    n_grid: int
    k_max: float           # h/Mpc, active band edge
    taper_dlnk: float
    iter_budget: int
    inner_tol: float

@dataclass(frozen=True)
class LadderConfig:
    rungs: tuple[Rung, ...]
    R_L: float             # Mpc/h, INVARIANT across rungs
    eps_soft: float        # Mpc/h, INVARIANT across rungs
    R_nyq: float = 4.0
    tau_g: float = 0.10
    tau_jump: float = 0.25
    max_backtrack: int = 3

def run_ladder(cfg: LadderConfig, data, inner_solve) -> LadderResult:
    """inner_solve(s0, b0, rung, tol, budget) -> (s, b, diagnostics)

    Optimizer-agnostic. Swapping L-BFGS for Newton-CG changes only
    inner_solve.
    """
```

`LadderResult` must carry, per rung: `f_entry`, `f_exit`, iterations used, backtrack events, per-band `‖Δs‖` against the previous rung, wall-clock, and forward-model evaluation count.

---

## 4. Part I gates

Gates are sequential. Each has a numeric acceptance criterion. Report per-band, k-resolved — not scalar summaries.

**Band definition for all reporting:** logarithmic bands in `k`, edges at `[0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64]` h/Mpc. Report `1−r(k)`, `P_model/P_ref`, `cos(dφ)`, `med|dφ|`, `⟨a⟩`, `sd(a)/⟨a⟩` per band.

### Gate L1 — Step-count low-k invariance (the precondition)

*Blocks everything else in Part I. Runnable now; independent of `S_θ`.*

Run the forward model at `N_s ∈ {4, 8, 16, 32, 64}`, fixed `N_g = 512`, identical ICs, one seed.

| Criterion | Threshold |
|---|---|
| `\|P(N_s=4)/P(N_s=64) − 1\|` for `k < 0.1` | < 0.005 |
| `1−r` between `N_s=4` and `N_s=64`, `k < 0.1` | < 1e-4 |

**If this fails,** the stepper is not 1LPT-exact. Do not proceed — fix the stepper (FastPM kick/drift factors) or abandon the step axis and use resolution alone. Record which.

### Gate L2 — Velocity convergence, and setting `N_s*`

Same runs as L1. Statistics on the line-of-sight velocity field and on `δ_g^s`, not on `δ_m`.

| Criterion | Threshold |
|---|---|
| `\|σ(v_∥; N_s) / σ(v_∥; 64) − 1\|` | < 0.01 defines `N_s*` |
| `1−r(δ_g^s; N_s*, 64)` at `k < k_max^prod` | < 1e-3 |

**Deliverable:** the value of `N_s*`. Expect it to exceed the value a displacement-only criterion would give. Report both so the gap is documented.

### Gate L3 — Prolongation correctness

1. **Unit:** prolong a random coarse field, restrict it back, assert bit-level round-trip on the retained modes. Assert `|s|²` preservation. Assert the coarse Nyquist plane is dropped.
2. **Physical:** run the forward model at `(N_s, 64)` and at `(N_s, 512)` from the prolonged IC. Compare at `k < k_Nyq(64)/4 = 0.05`.

| Criterion | Threshold |
|---|---|
| `\|P_64/P_512 − 1\|`, `k < 0.05` | < 0.01 |
| `1−r(64, 512)`, `k < 0.05` | < 1e-3 |

**If the physical test fails but the unit test passes,** `R_Nyq = 4` is insufficient. Raise it and re-derive the schedule in §2.1.

### Gate L4 — Fixed-point continuity (is the ladder staying in one basin?)

**This is the gate that decides whether the whole strategy is sound.**

Run the ladder. At each rung transition, record the per-band norm of the change in the fixed point, restricted to modes present at *both* rungs:

```
d_i(band) = ‖ s*_{i+1} − prolong(s*_i) ‖_band / ‖ s*_i ‖_band
```

| Criterion | Threshold |
|---|---|
| `d_i` for bands fully inside `k_max^act(rung i)` | decreasing, ratio `d_{i+1}/d_i < 0.5` |
| No band shows `d_i` increasing across two consecutive rungs | — |

**If `d_i` plateaus or jumps,** the ladder is moving between basins, not through one. Diagnose in this order: (1) is `R_L` actually invariant? (2) is `eps_soft` in Mpc/h and invariant? (3) is the bias refit (§3.4) producing large coefficient jumps? (4) genuine multimodality — in which case reduce `Δk_max` and re-run, and if that does not fix it, the step/resolution homotopy is not connecting the basins and Part I should be reconsidered.

### Gate L5 — End-to-end value

Three seeds. Ladder MAP vs. direct MAP at the final config from a Wiener-filter warm start.

| Criterion | Threshold |
|---|---|
| Same basin: `1−r(s*_ladder, s*_direct)` at `k < k_max` | < 1e-3 |
| Forward-model evaluations | ladder < 0.5 × direct |
| Gap closure (vs. current 93.2% baseline) | ≥ 93.2%, target > 97% |
| Seed-to-seed consistency of the above | all 3 seeds pass |

---

# PART II — THE PAINTING LAYER

## 5. What HEFT does and does not supply

HEFT is a bias expansion for a **scalar density**: advected Lagrangian weights `{1, δ_L, δ_L²−⟨δ²⟩, s², ∇²δ_L}` give `δ_g` in real space. The existing validation (`P_n ≈ 43 (Mpc/h)³` against a `1/n̄ = 6575` floor) says that machinery works.

Redshift space needs two things HEFT does not supply:

- **A velocity at the tracer position.** Already available, and better than competitors' — advecting the bias weights with the full nonlinear PM displacement *including* the RSD shift `v_∥/aH`.
- **A velocity dispersion.** Missing. This is §6.

### 5.1 Why there is no halo catalogue — the sharpened argument

The existing record blocks HOD-on-halos on mass resolution (`m_p = 6.6×10¹¹ M☉/h` puts a `2×10¹³ M☉/h` LRG host at ~30 particles). **The force-resolution argument is stronger and should replace it in the paper**, because it converts a resource limitation into a structural one:

```
LRG host:        M ≈ 2×10¹³ M☉/h
                 R_200m ≈ 0.66 Mpc/h   (Ω_m = 0.3175)
Current force:   eps_soft = 0.4 · dx(512³) = 0.78 Mpc/h

→ eps_soft > R_200m.  The softening length exceeds the virial
  radius of the host.
```

To resolve internal structure sufficiently to place satellites requires `eps ≲ 0.1 R_vir ≈ 0.066 Mpc/h`, i.e. `dx ≈ 0.17 Mpc/h`, i.e. **`N_g ≈ 6000³` over 1 Gpc/h**. That is not a factor-of-two shortfall; it is >10× in linear resolution and >10³ in memory.

**Consequence to state plainly:** field-level bias is not a fallback in this architecture, it is the only consistent choice, and the argument is a force-resolution argument rather than a compute-budget argument. Quote these numbers.

---

## 6. Redshift-space deposit with spatially varying dispersion

### 6.1 The construction

Replace "CIC deposit, then global FoG damping in Fourier space" with:

> Deposit each particle as a CIC kernel in the transverse directions, convolved with a Gaussian of width `σ_v(q)` along the **local** line of sight.

This is the ensemble average over unresolved virial motion. It is deterministic, differentiable, introduces no latent variables and needs no reparameterization trick.

**Scale check.** At `z = 0.8`, `aH ≈ 87 km/s per Mpc/h`. So `σ_v = 300 km/s → 3.45 Mpc/h` comoving `→ 1.77 cells` at `N_g = 512`. The kernel is marginally resolved. This is enough to represent it, but means Gate G1 (deposit convergence against a finer mesh) is mandatory before the fitted `c_i` are trusted.

### 6.2 Implementation: Gauss–Hermite quadrature along the LOS

Three options were considered:

| Option | Cost | Wide-angle | Verdict |
|---|---|---|---|
| (a) Direct anisotropic stencil deposit | ~6.5× CIC | ✓ | Works, but new deposit kernel to write and differentiate |
| (b) Bin by `σ_v`, CIC + FFT-convolve per bin | `n_bins` FFTs | ✗ plane-parallel only | **Validation reference only** |
| (c) Gauss–Hermite quadrature points | `n_q` × CIC | ✓ | **Primary** |

**Primary (c):** replace each particle with `n_q` quadrature points displaced along the local LOS, with Gauss–Hermite weights:

```python
def deposit_los_dispersion(pos, los_hat, sigma_v, n_q=7):
    """Deposit with per-particle LOS Gaussian smoothing.

    ∫ f(x + s·n̂) N(s; 0, σ²) ds  ≈  Σ_i (w_i/√π) f(x + √2 σ t_i n̂)

    t_i, w_i: Gauss-Hermite nodes/weights (physicists' convention).
    Reuses the existing CIC deposit -- nothing new to differentiate.
    Works for per-particle los_hat, so wide-angle is free.
    """
```

**Known risk:** CIC is piecewise linear, not smooth, so Gauss–Hermite convergence is **not** spectral. `n_q = 7` at `σ ≈ 1.8` cells is expected to suffice but is not guaranteed. Gate G1 measures this explicitly. If convergence is poor, fall back to option (a).

**Symmetry note:** GH nodes are symmetric about zero, so the deposit conserves the centroid exactly, which matters for not biasing the dipole/quadrupole.

### 6.3 The `σ_v` expansion

Parameterize dispersion in the **same Lagrangian operator basis already built and validated for the density bias**:

```
u(q)     = 1 + c₁ δ_L(q) + c₂ (δ_L²−⟨δ²⟩)(q) + c_s s²(q)
σ_v²(q)  = σ₀² · softplus(u(q)) / softplus(1)
```

- The `softplus` normalization gives `σ_v(u=1) = σ₀` exactly, keeps `σ_v² > 0` for all `u`, and is **smooth**. Do not use a hard clamp or a `max()`. A hard clamp makes the objective piecewise-defined and will reproduce the L-BFGS pathology already diagnosed elsewhere in this project (skipped curvature updates, stalls at non-stationary points).
- Operators are evaluated at the Lagrangian position `q`, smoothed at the same `R_L` as the density bias. No new fields to build.
- 4 new nuisance parameters: `{σ₀, c₁, c₂, c_s}`. All marginalized.
- `σ₀` is partially degenerate with the overall RSD amplitude; expect a correlated posterior with `f σ₈`, and do not be alarmed by it. Report the marginalized constraint, not the conditional.

**Why this beats a global FoG nuisance (Route R1 as currently specified):** FoG is a second moment of a field that varies with environment. A single global parameter models a spatially varying phenomenon as a constant. This expansion costs 3 extra parameters, reuses existing infrastructure, and is physically correct at leading order.

### 6.4 Wide-angle: this is a competitive argument, not just a correctness fix

Fourier-space FoG damping requires a **global** line-of-sight axis. It is plane-parallel by construction. Periodic-box codes either accept that approximation or bolt on a wide-angle expansion after the fact.

A per-particle deposit kernel oriented along the **local radial direction** is exact for wide angles with no additional machinery. `los_hat` is just `(x − x_obs)/|x − x_obs|`.

This is a case where the non-periodic lightcone geometry buys **correctness** rather than convenience — a materially stronger form of the argument than "tiling is awkward," and it should be written up as such. Gate G2 quantifies the size of the effect so the claim is backed by a number.

---

## 7. The one-halo term belongs in the noise, not the signal

### 7.1 Argument

The one-halo term lives in the multiplicity of galaxies within a single host. That multiplicity is **not a function of the initial conditions at any resolution reachable here** (§5.1). It is largely incoherent with the linear field. Modelling it deterministically means fitting modes that carry no information about `s`, at the cost of a flexible deterministic component that will absorb signal.

### 7.2 Compound-Poisson noise model

```
P_stoch(k, μ) = (1/n̄) [ 1 + A_1h · |u(k; r_s)|² · D(k μ σ_1h) ]

u(k; r_s) = 1 / (1 + (k r_s)²)           # exponential-profile FT; smooth, cheap
D(x)      = 1 / (1 + x²/2)               # Lorentzian FoG damping of the 1h term
```

Three parameters: `{A_1h, r_s, σ_1h}`. `A_1h` absorbs all satellite-fraction prefactors. Correct `k`-dependence, correct `μ`-dependence, enters exactly where it belongs.

### 7.3 Two implementation requirements — both easy to get wrong

1. **Correction to an earlier claim:** `A_1h` is **not** conjugate. It enters the per-mode *variance* nonlinearly, so it cannot be marginalized in closed form. What is true, and sufficient, is that it requires **no forward-model re-evaluation** — the noise model is a cheap analytic function of `(k, μ)`. So the 3 parameters can be sampled jointly with everything else at negligible marginal cost, or Gibbs-updated between field updates.

2. **The log-determinant term is not constant.** Because `N` now depends on parameters, the Gaussian log-likelihood normalization `−½ Σ_k log N(k,μ)` must be carried. Dropping it (common when `N` is fixed) biases `A_1h`, `r_s`, `σ_1h` and through them `σ₈`. Add an explicit unit test: with the log-det term omitted, the recovered `A_1h` should be visibly biased; with it included, unbiased on simulated data.

### 7.4 Consequence for production `k_max` — expect it to move down

The `P_n ≈ 43` figure was measured **under the collapse construction, which is a validation-only object** (Route R1, no collapse, is the production default). Production stochasticity will be substantially larger.

**Required action:** measure `P_n(k, μ)` under R1 with this noise model and re-derive the scale at which model error crosses the stochastic floor. **Do not assume the current pipeline's `k_max` survives.** Gate G5.

---

## 8. On ML

**Constrained, yes. Unconstrained painting map, no.**

An unconstrained network mapping PM fields to `δ_g` destroys the cosmology-robustness thesis that `S_θ` exists to establish, and duplicates a crowded literature.

The existing `S_θ` pattern is the right one and should be the *only* pattern used: **a learned operator on local, cosmology-independent invariants, entering as a correction to a term that carries a free marginalized coefficient, so residual error is absorbed by a nuisance.** A learned `σ_v(local invariants)` fits this template exactly and is a legitimate extension if §6.3's polynomial leaves a residual the nuisances cannot absorb. Do not introduce a second, unconstrained pattern.

**Against reusing the A3 collapse gate as a proto-halo indicator.** The A3 result found the deficit "broadly distributed across the halo population rather than concentrated in the top-scored fraction." That is direct evidence the collapse score is a weak discriminator of exactly the objects a proto-halo selector would need to identify. Using the collapse invariants as **continuous predictors** inside the `σ_v` expansion is fine (soft weighting). Using them as a **selection** inherits the demonstrated weakness. Do not.

---

## 9. Part II gates

### Gate G0 — Redshift-space velocity advection *(runnable now, highest value/cost ratio)*

Repeat the two-seed exact-vs-Zel'dovich velocity comparison, with the statistic evaluated on `δ_g^s` rather than `δ_m`.

| Criterion | Expectation |
|---|---|
| Decorrelation ratio (ZA baseline / exact), `δ_g^s` | ≥ 3× (the matter-field result); **hypothesis: larger** |
| Consistency across the two existing seeds | required |

**Why this first:** RSD couples to `v` directly rather than through continuity, so the advantage should *grow* in redshift space. If it does, this is the cleanest quantitative differentiator in the programme and it costs almost nothing to obtain. If it does *not* grow, that is important negative information about how much the velocity claim is worth, and it is better to know early.

### Gate G1 — Deposit kernel correctness and quadrature convergence

1. **Analytic:** single particle, uniform `σ_v`, plane-parallel. Compare GH deposit against the exact Fourier-space Gaussian damping.
2. **Convergence in `n_q`:** `n_q ∈ {3,5,7,9,11}` at `σ_v/dx ∈ {0.5, 1, 2, 4}`.
3. **Mesh convergence:** repeat at `N_g = 1024` and compare at fixed physical `k`.

| Criterion | Threshold |
|---|---|
| GH vs. exact, `k < k_max^prod`, chosen `n_q` | < 0.2% in `P(k,μ)` |
| Centroid shift (dipole leakage) | < 1e-6 in units of `dx` |
| `N_g = 512` vs `1024`, `k < k_max^prod` | < 0.5% in `P_0`, `P_2` |

**If (2) shows poor convergence at `σ_v/dx ≲ 1`,** switch to option (a) direct stencil deposit. Record the decision.

### Gate G2 — Wide-angle quantification

Construct a lightcone-like geometry with a wide opening angle (≥ 30°). Compare: local-LOS deposit vs. global-axis Fourier damping.

**This gate has no pass/fail — it produces a number for the paper.** Report the fractional difference in `P_0`, `P_2`, `P_4` as a function of opening angle. Expect the quadrupole to be most affected.

### Gate G3 — `σ_v` expansion against simulation

Fit `{σ₀, c₁, c₂, c_s}` against Quijote / AbacusSummit LRG mocks in redshift space.

| Criterion | Threshold |
|---|---|
| `1−r(δ_g^s)` per band, `k < k_max^prod` | improved vs. global-FoG baseline |
| `P_2` residual, `k < k_max^prod` | < 2% |
| `P_4` residual | reported (no gate — diagnostic) |
| μ-wedge residuals (4 wedges) | flat in μ within errors |

**Comparison arm is mandatory:** the same fit with `c₁ = c₂ = c_s = 0` (global FoG). If the spatially varying model does not beat it, report that and revert — 3 parameters must earn their place.

### Gate G4 — Stochastic model under Route R1

Measure `P_n(k, μ)` under R1 (no collapse) against Abacus LRG mocks. Fit `{A_1h, r_s, σ_1h}`.

| Criterion | Threshold |
|---|---|
| Residual `P_n` after model, flatness in `k` | within 10% over `0.1 < k < 0.5` |
| Residual flatness in `μ` | within 10% |
| Log-det unit test (§7.3) | passes |
| Recovered `r_s` | physically plausible (~0.1–0.3 Mpc/h) |

### Gate G5 — Re-derive production `k_max`

Using G3 + G4: find `k_×` where deterministic model error crosses the measured stochastic floor.

**Deliverable:** `k_max^prod`, with the crossing curve plotted. Feed back into §3.1 rung 4. Explicitly compare against the `k_max` the current pipeline assumes and flag the delta.

### Gate G6 — Cosmology robustness of the new nuisances

Refit `{σ₀, c₁, c₂, c_s, A_1h, r_s, σ_1h}` at ≥2 cosmologies from the Quijote derivative suite.

| Criterion | Threshold |
|---|---|
| Fractional drift in each `c_i` per unit `Δσ₈/σ₈` | reported; flag any > 1 |
| `Δlnσ₈` recovered with new layer | consistent with existing 1.3% ± 0.2% or better |

**Note:** the existing unmarginalized 1.3% σ₈ amplitude bias at `r(k=0.1) = 0.842` would not survive peer review as a cosmology result without explicit scoping. Whatever this gate returns must be reported with that scoping intact.

---

## 10. Module layout

```
hyppm/
  ladder/
    schedule.py      # Rung, LadderConfig, k_max↔N_g slaving, budget allocation
    prolong.py       # Fourier zero-pad / truncate, Nyquist handling, unit tests
    driver.py        # run_ladder, transition logic, backtracking, diagnostics
    bias_refit.py    # closed-form LSQ bias solve at frozen field
  paint/
    deposit.py       # deposit_los_dispersion (GH), plane-parallel FFT reference
    dispersion.py    # sigma_v expansion, softplus normalization
    stochastic.py    # compound-Poisson P_stoch, log-det term
  diagnostics/
    bands.py         # band definitions; 1−r, cos(dφ), med|dφ|, ⟨a⟩, sd(a)/⟨a⟩
    ladder_report.py # per-rung tables, d_i continuity plot
```

### Config additions

```yaml
ladder:
  enabled: true
  R_nyq: 4.0
  R_L_mpch: 3.906          # INVARIANT. Derived from final rung; do not slave to dx.
  eps_soft_mpch: 0.781     # INVARIANT. Mpc/h, not units of dx.
  tau_g: 0.10
  tau_jump: 0.25
  max_backtrack: 3
  rungs:
    - {n_steps: 4,  n_grid: 64,  k_max: 0.05, taper_dlnk: 0.30, budget_frac: 0.45}
    - {n_steps: 8,  n_grid: 128, k_max: 0.10, taper_dlnk: 0.30, budget_frac: 0.30}
    - {n_steps: 16, n_grid: 256, k_max: 0.20, taper_dlnk: 0.25, budget_frac: 0.15}
    - {n_steps: 32, n_grid: 512, k_max: 0.40, taper_dlnk: 0.20, budget_frac: 0.07}
    - {n_steps: null, n_grid: 512, k_max: null, taper_dlnk: 0.20, budget_frac: 0.03}
      # n_steps from Gate L2 (N_s*); k_max from Gate G5 (k_max^prod)

paint:
  rsd:
    enabled: true
    n_quad: 7
    local_los: true        # false => plane-parallel, validation only
  dispersion:
    sigma0_kms: 300.0
    c1: 0.0
    c2: 0.0
    cs: 0.0
  stochastic:
    model: compound_poisson
    include_logdet: true   # do not disable; see §7.3
    A_1h: 0.0
    r_s_mpch: 0.2
    sigma_1h_kms: 400.0
```

---

## 11. Execution order

**Now, independent of `S_θ`:**

1. **G0** — RSD velocity-advection comparison. Cheapest item, highest information about the headline claim.
2. **L1** — Step-count low-k invariance. Decides whether Part I is viable at all.

**Then, in parallel with the `S_θ` measurement:**

3. L2, L3 — velocity convergence and prolongation.
4. G1 — deposit kernel, quadrature convergence.
5. L4 — fixed-point continuity. *The go/no-go for the ladder strategy.*

**After `S_θ` lands:**

6. L5 — end-to-end ladder value.
7. G3, G4 — `σ_v` expansion and stochastic model fits.
8. G5 — re-derive production `k_max`. Expect it to move.
9. G2 — wide-angle quantification (paper figure).
10. G6 — cosmology robustness.

**Retired / not to be built:** halo catalogues at any resolution (§5.1); deterministic one-halo modelling (§7.1); A3 collapse gate as a proto-halo selector (§8); unconstrained learned painting maps (§8).

---

## 12. Open questions carried forward

- **Mass-matrix rebuild under vanilla HMC breaks detailed balance** unless Riemannian metric terms are carried or the metric is frozen post-warm-up. Unaffected by this document, but note that the ladder's Gauss-Newton-style curvature (if Newton-CG lands) provides an *analytic* mass matrix, which sidesteps the issue entirely. Worth pursuing for that reason alone.
- **Is the MAP even the right target?** In 262k dimensions the mode is not in the typical set: a posterior draw has `|s|² ≈ N_modes` while the MAP sits well below. Since profiling is ruled out, MAP serves only as HMC initialization and preconditioner. That should cap how much is invested in the last few percent of gap closure. If Gate L5 shows the ladder converging well but HMC burn-in unchanged, stop optimizing the MAP and put the effort into the sampler instead.
- **A2 kernel fix (truncated Gaussian → B-spline)** is unresolved and independent of this document, but note that the same "hard cutoff breaks a smoothness property" failure mode appears in §6.3's warning against hard clamps. Worth checking whether any other kernel in the pipeline has a truncation that has not been audited.
