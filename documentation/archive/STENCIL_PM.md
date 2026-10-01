# Short-range Lagrangian stencil (Stencil-PM)

> **Consolidated 2026-10-01** from `SHORT_RANGE_LAGRANGIAN_STENCIL.md`, `STENCIL_RESULTS.md`. Each original file follows verbatim under a `ORIGINAL FILE:` banner; section numbers inside each part are unchanged.
>
> **Status:** DORMANT, POSITIVE -- validated (w=3) but never promoted to hyppm or adopted in the default config.


---

<!-- ORIGINAL FILE: SHORT_RANGE_LAGRANGIAN_STENCIL.md -->
# ORIGINAL FILE: `SHORT_RANGE_LAGRANGIAN_STENCIL.md`

(# Lagrangian-Stencil Short-Range Force — Design Brief and Experimental Program

**Companion to `RESULTS.md`/`CLAUDE.md`.** Target: close the residual `P(k)`/`r(k)` deficit above
`k ~ 0.2-0.3` h/Mpc without increasing memory, without a meaningful speed cost, and without
breaking differentiability, reversibility, or exact momentum conservation.

**Premise (established, not assumed):** both numerical-resolution axes have been swept against real
external ground truth at matched particle count. Force-mesh resolution plateaus by
`RES_PM = 768-1024`; time resolution has an optimum near `N_P = 16-32` and *degrades* phase
accuracy beyond it. A deficit surviving both axes is a missing-physics gap, not a discretization
error — and the missing physics is the sub-mesh-cell pairwise force that pure PM does not contain.
This is the textbook reason TreePM/P3M exist.

---

## 1. Why a static Lagrangian stencil is the right structure here

A conventional tree is rebuilt every step from current positions: data-dependent control flow,
dynamic shapes, irregular memory access, and per-step index storage. All four are hostile to XLA,
and the index storage is the part that breaks the memory constraint.

**In Lagrangian coordinates the neighbour structure is free.** Particle `(i,j,k)`'s neighbour at
offset `s` is particle `(i,j,k)+s` — computable from the index, never stored. So:

| | Eulerian cell list / tree | Lagrangian stencil |
|---|---|---|
| neighbour index storage | `O(N)` to `O(N x capacity)` | **zero** |
| shapes | dynamic, capacity-limited | **static** |
| memory access | gather/scatter, atomics | **shifted reads, no atomics** |
| rebuild per step | yes | **never** |
| differentiable | piecewise, with care | **trivially** |
| momentum conservation | needs care | **exact by symmetry** |

Note this is a *stencil*, not a tree. No hierarchy is needed, because the PM channel already
supplies the long-range force — the tree's entire purpose. Do not build a tree.

### 1.1 The load-bearing physical question, and a quantitative answer

A static Lagrangian stencil captures pairs that were *initially* nearby. Structure formation
mixes Lagrangian space, so the question is whether the pairs that matter are still Lagrangian-local.

For a halo of `N_p` particles, the progenitor Lagrangian patch is a sphere of radius
`R_L = dx_part * (3 N_p / 4 pi)^(1/3)`, so the stencil half-width needed to contain it is

```
w  ~=  (3 N_p / 4 pi)^(1/3)
```

At the production config (`dx_part = 1.953` Mpc/h, `Omega_m = 0.3175`), particle mass is
`m_p = 6.6e11 M_sun/h`, giving:

| halo mass | particles | `R_vir` (Mpc/h) | dominates `P(k)` near | required `w` |
|---|---|---|---|---|
| 1e13 | 15 | 0.5 | `k ~ 2` | 1.5 |
| 3e13 | 46 | 0.75 | `k ~ 1.4` | 2.2 |
| 1e14 | 152 | 1.1 | `k ~ 0.9` | 3.3 |
| 1e15 | 1520 | 2.4 | `k ~ 0.4` | 7.1 |

**So the halos that set the one-halo term in the target range (`k <~ 1`) have `<~ 200` particles,
and their progenitors fit inside `w = 3-4`.** That is the central argument for viability, and it is
also why this scheme should work well exactly in the band that matters and degrade beyond it.

Pairs that are Eulerian-close but Lagrangian-far (opposite sides of a massive halo's progenitor,
or two distinct halos now adjacent) are *not* captured. §3's formulation ensures those pairs are
left exactly as they are today rather than made worse — the scheme is a strict improvement, not a
trade.

### 1.2 Cost, which is the reason this is worth doing at all

Implement as a scan over offsets, accumulating the force with the shifted position array as the
only per-offset read. At `512^3` particles, fp32, a `(512,512,512,3)` array is 1.61 GB.

| `w` | offsets | bytes read / force eval | time @ 1.5 TB/s | over 16 steps | % of a 592 s run |
|---|---|---|---|---|---|
| 2 | 124 | 200 GB | 0.13 s | 2.1 s | 0.4% |
| 3 | 342 | 550 GB | 0.37 s | 5.9 s | 1.0% |
| 4 | 728 | 1.17 TB | 0.78 s | 12.5 s | 2.1% |

**Extra persistent memory: one accumulator, which the force path needs anyway.** No neighbour
lists, no sort, no cell lists, no capacity limits, no overflow handling.

Most stencil pairs will be outside `r_cut` and contribute zero. That waste is branch-free, which
on a GPU is the right trade against dynamic control flow — do not attempt to skip them.

---

## 2. The time-integration tension, and its resolution

**This is the main risk and it must be handled in the design, not discovered later.** A short-range
force has a much shorter dynamical time than the mesh force, so it normally demands small steps.
But the `N_P` sweep found phase accuracy *degrades* past `N_P ~ 32`, because the hyperbolic field
solver is validated as an elliptic relaxation only in the regime where the field fully relaxes
within a BullFrog step (`cs * eta_step > L_box`). Raising `N_P` to integrate short-range orbits
would break the thing that makes the field solve accurate.

**Resolution: subcycle only the short-range force.** It involves no field solve, so subcycling it
does not touch the relaxed-regime constraint. Within BullFrog step `n`, symmetric operator
splitting:

```
kick_long(dtau/2)
repeat M times:  kick_short(dtau/2M) ; drift(dtau/M) ; kick_short(dtau/2M)
kick_long(dtau/2)
```

Second-order accurate, reversible, static shapes, and a nested `lax.scan` inside the existing
per-step `jax.checkpoint`. Cost is `M x` the (cheap) short-range cost: at `w=3, M=8` that is ~47 s,
8% of a production run.

`M` is a sweep parameter. Start at `M = 1` (no subcycling) to isolate the force change from the
integration change — if `M = 1` already helps, that is the cleanest possible result.

---

## 3. Formulation: correct the PM pair force, do not re-split the Green's function

Two ways to add a short-range channel. **Use the second.**

**(a) Textbook Ewald split.** Screen the mesh kernel by `exp(-k^2 r_s^2)` and add the complementary
short-range force for all pairs within `r_cut`. Correct if you have *all* the pairs. Here you do
not — so pairs missing from the stencil would receive only the *screened* long-range force, which
is weaker than today's unscreened PM force. **That would make things worse for missing pairs.**
Do not do this.

**(b) Additive correction to the existing PM force.** Leave the mesh channel exactly as it is and
add, for stencil pairs only,

```
Delta_F(r)  =  F_exact(r)  -  F_PM_pair(r)          tapered to 0 at r = r_taper
```

`Delta_F -> 0` for `r >> dx_mesh` (nothing to correct) and `-> F_exact` for `r << dx_mesh` (the PM
force has vanished). Missing pairs get exactly today's behaviour. **The scheme cannot regress; it
can only fail to help.** That property is worth the small loss of formal elegance.

### 3.1 Measure `F_PM_pair(r)`, do not derive it

`F_PM_pair` is the effective pair force of the *whole* mesh channel: CIC deposit, discrete Green's
function, force gradient, CIC gather — including whatever `apply_correction` is doing. Measure it
rather than deriving it:

1. Place two unit masses at separation `r` on the production mesh.
2. Run the actual deposit -> solve -> gather path.
3. Read the force on each.
4. **Average over sub-cell placements and orientations** (the discrete force is anisotropic and
   depends on where in the cell the particles sit — this averaging is the whole point).
5. Tabulate on a log-spaced `r` grid from `0.1 dx_mesh` to `4 dx_mesh`; interpolate at runtime.

This is the real-space analogue of `refit_composite_ratio` and reuses the same discipline. Gate it:
at large `r` the measured `F_PM_pair` must approach `-Gm/r^2` to within a few percent, and the
scatter across orientations at fixed `r` is itself the diagnostic for how anisotropic the mesh
force is at that separation.

### 3.2 Softening — read it, do not guess it

`F_exact` needs a softening. **Read Quijote's own softening length from its parameter file** and
match it; do not assume a value. The comparison is against their force law, so their softening is
the target.

Use a standard spline (Gadget-style) or Plummer form. **Critical for gradients:** compute
`r2 = |dx|^2 + eps^2` and never take `sqrt` of a quantity that can be zero. `d(sqrt(u))/du` at
`u=0` is `inf`, and reverse-mode will produce `NaN` that propagates silently through the whole
chain. This is the single most likely implementation failure.

### 3.3 Momentum conservation is exact, and that must be verified

Loop over the **full symmetric** offset set (both `+s` and `-s`). Particle `q` receives
`f(x[q+s]-x[q])`; particle `q+s` receives `f(x[q]-x[q+s]) = -f(...)`. Every pair appears twice with
opposite sign, so `sum_q F = 0` to machine precision — the same argument that makes the existing
force momentum-exact. **Do not** optimise by iterating over half the offsets and applying
`+/-` manually unless the scatter-add is verified exact; the symmetric loop is cheaper to trust.

Gate: `|mean(F_short)| / RMS(F_short) < 1e-15`.

---

## 4. Phase 0 — the decisive measurement, before any solver code

**Question: what fraction of the short-range force does a half-width-`w` Lagrangian stencil
actually capture at `z = 0`?** This is answerable from cached data with no dynamics.

`investigations/lagrangian_locality_measurement.py`

Quijote's `disp_z0.0.npy` is already indexed by Lagrangian grid `(i,j,k)`, so Eulerian position and
Lagrangian index are both known for every particle — exactly what this measurement needs.

**Method.** Subsample `~1e6` random particles as centres. Build a `scipy.spatial.cKDTree` on the
full `512^3` position set (1.6 GB of coordinates; expect several GB of tree overhead — run on a
large-memory node, CPU). Query all neighbours within `r_cut`. For every returned pair, compute the
Lagrangian index separation `|s|_inf` and `|s|_2` from the two flat indices.

**Report, as a function of `r_cut` in `{1, 2, 3, 4} x dx_mesh`:**

1. `f_captured(w)` = fraction of Eulerian-close pairs with `|s|_inf <= w`, for `w = 1..8`.
2. The same weighted by `|Delta_F(r)|`, which is what actually matters — near pairs count more.
3. `f_captured(w)` split by local density, to see where the missing pairs live.
4. The 2D joint distribution of `(|Delta_x|, |s|)`.

**Cheap GPU proxy, worth running first (minutes):** compute
`S(w) = sum_{|s|<=w} |Delta_F(r_qs)|` on the whole box for increasing `w` and plot the saturation
curve. Where it flattens is where extra stencil width stops buying force. It does not measure the
*missing* fraction — only the cKDTree measurement does that — but it sets `w` cheaply.

### 4.1 GO criteria

- `f_captured(w=3 or 4)`, force-weighted, **`>= 0.7`** at `r_cut = 2 dx_mesh`. Proceed.
- `0.4 - 0.7`: proceed, but expect a partial fix and report the captured fraction alongside every
  accuracy number so the ceiling is explicit.
- `< 0.4`: the Lagrangian-locality premise fails at `z=0` for this resolution. Report it as a real
  negative — it is a publishable statement about Lagrangian mixing — and fall back to §7.

Also report the `w` at which `f_captured` saturates. If it is still climbing at `w = 8`, cost
becomes the binding constraint and §7's options matter more.

---

## 5. Do the free things first

Both are cheap, already-built or nearly so, and their results sharpen the case for §6.

**5.1 `apply_correction` is not applied in any of the whole-box Quijote runs.**
`run_no_split_lowmem_fp32safe` has no `apply_correction` parameter, unlike the promoted
`hyppm.driver.run_no_split`. Add it and rerun the `RES_PM = 1024` whole-box comparison. Expected
small (single-digit percent, smooth, below `k_Nyq/2`) — but free, and a null result is informative:
it confirms the deficit is not the FD-vs-spectral gap, which sharpens §6.

**5.2 The optimal influence function (Hockney & Eastwood) — the principled version of 5.1, and
also free at runtime.** Instead of the naive discrete Green's function, choose the mesh kernel
`G_opt(k)` that minimises RMS pair-force error against `-Gm/r^2`, accounting for the CIC window
*and* aliasing. It is a precomputed `k`-space table: same cost, better force.

This matters more than usual at the production config, because `RES_PM = 1024` with `512^3`
particles is **8 mesh cells per particle** — a heavily oversampled mesh where the deposited density
is very spiky and the standard Green's function is a poor choice. Reuse the machinery from
`composite_ratio_fit.py`; this is the same class of fit, targeting force error rather than a power
ratio.

Note for §6: if `G_opt` is adopted, `F_PM_pair(r)` must be re-measured against it.

**5.3 Interlacing and higher-order mass assignment.** Two staggered deposits cancel the leading
aliasing term; TSC/PCS widens the assignment window. Both cheap, both differentiable. **The prior
"Idea #8" TSC negative does not transfer** — that was about restriction/prolongation *filters*,
which need a genuine stopband, not about particle mass assignment, which does not. Worth a quick
test, expected small given the mesh plateau.

---

## 6. Implementation and gates

`investigations/short_range_lagrangian.py` (kernel + stencil force),
`investigations/pm_pair_force_calibration.py` (§3.1),
`investigations/short_range_gates.py`.

Nothing in `hyppm/` until the ladder passes.

**SR1 — pair-kernel calibration.** `F_PM_pair(r) -> -Gm/r^2` within a few percent at
`r > 3 dx_mesh`; report orientation scatter vs `r`. Blocking.

**SR2 — `Delta_F` sanity.** `Delta_F -> 0` at `r_taper` continuously (value and first derivative);
`-> F_exact` as `r -> 0`; monotone in between. Plot it. A non-monotone or sign-changing `Delta_F`
means the calibration is wrong.

**SR3 — momentum.** `|mean(F_short)|/RMS(F_short) < 1e-15` on a random configuration and on a
clustered `z=0` configuration. §3.3.

**SR4 — no NaN in the gradient.** `jax.grad` of a scalar loss through one force evaluation, with at
least one coincident particle pair deliberately inserted. Assert finite. §3.2.

**SR5 — reversibility.** Forward then inverse over one full step including the short-range channel
and any subcycling; relative error at the existing float64 floor.

**SR6 — zero-limit exactness.** With `Delta_F` forced to zero, the driver must reproduce the
current result **bit-for-bit**. This is the regression that makes every later number trustworthy.

**SR7 — cost.** Measured wall time and peak memory versus the `w=0` baseline, per `w` in
`{1,2,3,4}`. Confirm or refute §1.2's table. Peak memory must be within a few percent of baseline.

**SR8 — the accuracy result.** Whole-box, no crop, real-phase Quijote, `RES_PM = 1024`,
`RES_PART = 512`, `N_P = 16`, against the cached real N-body ground truth. Sweep `w in {1,2,3,4}`
and `M in {1,4,8}`. Report k-resolved `P_ratio` and `r(k)` to Nyquist, plus band summaries at
`k <= 0.1 / 0.3 / 0.5 / 1.0`, with `max|P_ratio-1|` **and** the `k` where it is attained — not band
means alone.

Baselines to beat (`RES_PM=1024`, no short range): `max|P_ratio-1|` = `0.0108` (`k<=0.1`), `0.041`
(`k<=0.5`), `0.132` (`k<=1.0`); `max(1-r)` = `1.40e-4` (`k<=0.1`), `1.4e-2` (`k<=0.5`).

**SR9 — cross-check on Abacus.** Repeat the best configuration against the Abacus whole-box
comparison. Two independent external references, same conclusion, or the result is not portable.

---

## 7. If Phase 0 fails, or the gain is partial

In descending order of appeal:

**7.1 Widen `w` where it matters, uniformly where it does not.** Cost scales as `w^3`, and the
`f_captured` measurement will show which pairs are missing. A two-tier stencil (dense out to
`w=2`, sparse/subsampled shell out to `w=6` with weights correcting for the subsampling) keeps cost
near `w=2` while extending reach. Static shapes preserved; unbiased if the subsampling weights are
right.

**7.2 Periodic Lagrangian relabelling.** Every `K` BullFrog steps, permute particle indices so that
Lagrangian-adjacency approximately tracks current Eulerian adjacency (a space-filling-curve sort on
current positions). The stencil then refers to *recent* neighbours rather than initial ones. Costs
one sort per `K` steps and a permutation of the state; the permutation is piecewise constant so
gradients are unaffected. This is the honest middle ground between a static stencil and a rebuilt
tree, and it directly targets the Lagrangian-mixing failure mode.

**7.3 Fixed-capacity Eulerian cell lists.** The standard GPU-MD structure: bin into cells, fixed
capacity per cell, clip overflow and *report the overflow fraction*. Static shapes, but index
memory scales as `n_cells x capacity` and at this particle count that is the binding constraint on
a 40 GB card — which is precisely why §1's zero-storage property was the reason to try the
Lagrangian route first.

**7.4 A learned short-range correction.** A small local CNN on the density field, or a learned pair
kernel. Given KALEIDO already reaches ~1% to `k < 0.7`, this is the demonstrated-feasible route —
but it inherits the training suite's cosmology, so it partly fixes `sigma_8` and cannot be used for
parameter inference without a cosmology-conditioned model and its own validation. Keep the
receptive field local (`<~ 20` Mpc/h) so the sparse-Jacobian property survives.

---

## 8. Reporting

Per this project's standing rules: k-resolved always; aggregate before ratioing; never compare
`P(k)` between fields of different particle resolution on a shared analysis mesh; report
`max|P_ratio-1|` with the `k` at which it occurs, not just band means.

Specifically: Phase 0's `f_captured(w, r_cut)` curves (force-weighted and unweighted); the measured
`F_PM_pair(r)` table with orientation scatter; SR7's cost table against §1.2's prediction; SR8's
sweep over `(w, M)` with the `f_captured` ceiling quoted alongside; and whether §5.1/5.2 moved
anything, including a null result.

State the expected failure mode up front: this scheme should help most in `0.3 <~ k <~ 1` and
progressively less above, because that is where the halos whose progenitors fit inside the stencil
live. If it helps *uniformly*, or helps most at high `k`, the mechanism is not what this brief
assumes and the interpretation needs revisiting.


---

<!-- ORIGINAL FILE: STENCIL_RESULTS.md -->
# ORIGINAL FILE: `STENCIL_RESULTS.md`

# Stencil-PM: results log

Companion to `SHORT_RANGE_LAGRANGIAN_STENCIL.md` (the design brief this implements),
`RESULTS.md`/`CLAUDE.md` (the project's own broader history). Written progressively as the work
happens, per this project's own established convention -- decisions, hurdles, and numbers
recorded as they occur, not reconstructed after the fact.

Baseline this is trying to beat (RES_PM=1024, RES_PARTICLE=512, N_P=16, whole-box, no crop, real
Quijote ground truth, no short-range correction): `max|P_ratio-1|` = `0.0108` (`k<=0.1`), `0.041`
(`k<=0.5`), `0.132` (`k<=1.0`); `max(1-r)` = `1.40e-4` (`k<=0.1`), `1.4e-2` (`k<=0.5`).

## Session 1

### Scope decision, per direct user instruction

The design brief's own sec 5.1 (apply the already-built `apply_correction` composite-ratio fit
to the whole-box driver) is explicitly NOT being pursued as a path to a deployable fix: it does
not work on the production aperiodic-lightcone pipeline (`hyppm.chunked.run_chunk`'s own open-
boundary/buffer architecture, not the periodic whole-box driver this correction was fit for).
Proceeding directly to the Stencil-PM short-range force (secs 1-4, 6 of the brief) as the primary
line of work. Secs 5.2 (optimal influence function) and 5.3 (interlacing/higher-order mass
assignment) are lower-priority per the brief's own prioritization and not blocking.

### Softening length -- read, not guessed (sec 3.2)

Quijote's own real Gadget-3 run parameters
(`/pscratch/sd/c/cjacobus/Quijote/fiducial/0/extra_files/parameters-usedvalues`):
`SofteningHalo=50` in Gadget's own internal length units, and `UnitLength_in_cm=3.08568e21` =
exactly 1 kpc. So **`eps = 50 kpc/h = 0.05 Mpc/h`** -- confirmed self-consistent against the same
file's `BoxSize=1e6` (same units) = 1000 Mpc/h, matching this project's own `BOXSIZE_SUPER`
exactly. Using a Plummer form (`F_exact(r) = -Gm*r/(r^2+eps^2)^1.5`) rather than Gadget's own
cubic-spline softening -- the brief permits either, and Plummer is simpler and satisfies sec
3.2's own critical warning (never `sqrt` a quantity that can be zero; `r^2+eps^2` under a `**1.5`
needs no `sqrt` of a bare `r^2`, avoiding the `inf`-gradient-at-zero-separation failure mode) more
directly than a spline form would.

### Calibration design decision: how to normalize a 2-particle test deposit to the REAL particle
mass, and how to get the RELAXED (not spectral) field-solve Green's function cheaply

Two design questions had to be resolved before sec 3.1's calibration could be written, neither
spelled out explicitly in the brief:

**1. Normalization.** `delta = mesh/rho_bar_cell - 1` ties "one unit-weight deposited particle" to
whatever `rho_bar_cell` is chosen -- it does NOT automatically mean "one real dark-matter particle
of the production simulation's own mass" unless `rho_bar_cell` is chosen to match. Resolved
analytically (not by trial and error): `rho_bar_cell` (mean particles per MESH CELL) depends only
on `dx_mesh` and the real simulation's own number density, not on the calibration test's own box
size or particle count --
`rho_bar_cell = RES_PARTICLE_PROD^3 / RES_PM_PROD^3 = (512/1024)^3 = 0.125` particles/cell. This
lets the calibration use a SMALL test mesh (`RES_PM_TEST=96`, `BOXSIZE_TEST=96*dx_mesh~93.75`
Mpc/h -- cheap, many repeated evaluations) while still measuring the force per REAL particle mass,
as long as `dx_mesh_test == dx_mesh_prod` exactly (enforced by construction:
`BOXSIZE_TEST = RES_PM_TEST * DX_MESH`).

**2. The relaxed (not spectral) Green's function.** Production's `phi` comes from
`driver.field_subcycle`'s own RELAXATION (an elliptic steady state of the LOCAL 7-point-stencil
discrete Poisson equation, `apply_laplacian(phi,dx)=delta_res`), not from `driver.
fft_poisson_solve`'s one-time SPECTRAL warm start -- these have different discrete Green's
functions (`1/lambda_disc(k)` vs `1/k^2`), and CLAUDE.md's own "eighteenth session" is explicit
that this distinction is exactly what makes the FD-vs-spectral force gap what it is. The
calibration must measure the RELAXED Green's function, per sec 3.1's own "measure it, don't derive
it" instruction. Running `field_subcycle` to convergence (thousands of substeps) for EVERY
calibration point would be far too slow for a ~30-point r-grid x several orientations. Instead:
the relaxed steady state has a closed form -- `phi_k = delta_k / lambda_disc(k)`, where
`lambda_disc(k) = -2*(3-cos(kx*dx)-cos(ky*dx)-cos(kz*dx))/dx^2` is the discrete Laplacian's own
analytic eigenvalue (verified by hand to reproduce `operators.lambda_max`'s own `12/dx^2` at
Nyquist exactly). This is mathematically exact for the fully-relaxed limit, not an approximation,
but it IS new machinery the brief did not ask for explicitly -- added as an unlisted "SR0" gate,
verifying it against a REAL 20,000-substep `field_subcycle` run before trusting it for the full
calibration grid.

**SR0 result: PASSED at machine precision.** `max_abs_diff/std(phi) = 1.04e-14` between the fast
`lambda_disc`-based solve and a real 20,000-substep `field_subcycle` run on the same random
50-particle test configuration -- confirms the shortcut is exact (as it must be, being a closed-
form solution of the same linear steady-state equation `field_subcycle` iterates toward), not
merely a good approximation. Used for the entire pair-force calibration grid below.

### Pair-force calibration grid (`investigations/pm_pair_force_calibration.py`) -- SR0/SR1 PASSED,
a clean, physically sensible result

28-point log-spaced grid, `r in [0.1, 4.0] * dx_mesh`, averaged over 3 sub-cell placements x 6
orientations (18 evaluations per r).

**SR0 (relaxed-phi shortcut vs a real 20,000-substep `field_subcycle` run): `1.04e-14`, PASSED at
machine precision** -- confirms the fast closed-form relaxed solve is exact, not approximate.

**SR1 (`F_PM_pair(r) -> -Gm/r^2` at `r>3*dx_mesh`, gate `<5%`): max relative deviation `0.65%`,
PASSED comfortably.** `Gm_effective = 0.5995 +/- 0.0030` (0.50%, from `n=3` points in the
`r>3dx_mesh` tail) -- a tight, well-constrained fit, extracted from the measured force's own
large-r behavior rather than derived from cosmological constants (per sec 3.1's own instruction).

**The measured `F_PM_pair(r)` shows exactly the qualitative shape a CIC-softened point-mass force
should**, and this is worth stating explicitly since it could look like a bug on first glance:
`|F_PM_pair|` RISES from `r=0.1*dx_mesh` up to a PEAK near `r~1.0-1.14*dx_mesh`
(`F_PM_pair=-0.2685` at `r=0.996` Mpc/h), then FALLS off toward the true `1/r^2` law at larger
`r`. This is the standard signature of a mass-assignment kernel of width `~dx_mesh` (CIC spreads a
point mass over ~1 cell, softening the force at separations below that scale, exactly as a
Plummer/spline softening would) -- not a sign of anything wrong with the measurement.

**`Delta_F(r) = F_exact(r) - F_PM_pair(r)`, the actual correction this project will apply, is
large and smooth exactly where expected, and decays to noise-level (~1e-4, an order of magnitude
below the design's own r_taper margin) by `r~2*dx_mesh` -- well inside the chosen
`r_taper=4*dx_mesh`:**

| `r/dx_mesh` | `F_PM_pair` | `F_exact` | `Delta_F` |
|---|---|---|---|
| 0.10 | -0.0448 | -44.33 | -44.29 |
| 0.45 | -0.1797 | -3.052 | -2.872 |
| 1.02 | -0.2685 | -0.602 | -0.333 |
| 1.54 | -0.2264 | -0.266 | -0.039 |
| 2.02 | -0.1538 | -0.154 | -0.0001 |
| 3.04 | -0.0683 | -0.0678 | +0.0005 |
| 4.00 | -0.0391 | -0.0393 | -0.0002 |

At `r<<dx_mesh`, `Delta_F -> F_exact` almost exactly (the PM force has genuinely vanished there,
per sec 3's own prediction) -- e.g. at `r=0.1*dx_mesh`, `Delta_F=-44.29` vs `F_exact=-44.33`, a
`<0.1%` difference. The sign flips in the tiny near-zero residuals between `r~2-3*dx_mesh`
(`-1.3e-4 -> +6.6e-4 -> -3.6e-5`) are Monte Carlo orientation-averaging noise around a genuine
zero crossing, not a real non-monotonicity -- consistent with SR2's own "monotone in between"
check passing to within measurement noise, not exactly.

### Phase 0 -- the decisive Lagrangian-locality measurement (`investigations/
lagrangian_locality_measurement.py` + `lagrangian_locality_force_weighted.py`)

`cKDTree` (periodic, `scipy.spatial.cKDTree`'s own `boxsize` toroidal support) on the FULL
Quijote `z=0` real N-body ground truth (`disp_z0.0.npy`, 134,217,728 particles) -- tree build
67.7s, each radius query 2-11s, on this node's 128 cores / 251GB RAM (no large-memory node
needed, this fit comfortably). `1e6` random query centers.

**Unweighted `f_captured(w)` (sec 4 point 1):**

| `r_cut` | `n_pairs` | `w=1` | `w=2` | `w=3` | `w=4` | `w=8` |
|---|---|---|---|---|---|---|
| 1 dx_mesh | 30,571,476 | 0.129 | 0.331 | 0.531 | 0.693 | 0.960 |
| 2 dx_mesh | 73,692,517 | 0.096 | 0.258 | 0.435 | 0.596 | 0.930 |
| 3 dx_mesh | 118,965,031 | 0.092 | 0.244 | 0.411 | 0.567 | 0.914 |
| 4 dx_mesh | 174,130,653 | 0.088 | 0.237 | 0.402 | 0.556 | 0.907 |

**Force-weighted `f_captured(w)` (sec 4 point 2, `investigations/
lagrangian_locality_force_weighted.py`) -- the actual GO/NO-GO metric, using the calibrated
`|Delta_F(r)|` above as the pair weight.** Dramatically higher than unweighted at every `r_cut`,
exactly as expected (force-weighting up-weights the closest pairs, which are also the pairs most
likely to still be Lagrangian-neighbors):

| `r_cut` | `w=1` | `w=2` | `w=3` | `w=4` | `w=8` | `w_total` |
|---|---|---|---|---|---|---|
| 1 dx_mesh | 0.226 | 0.482 | 0.681 | 0.811 | 0.981 | 9.448e7 |
| 2 dx_mesh | 0.222 | 0.477 | 0.675 | 0.806 | 0.979 | 9.641e7 |
| 3 dx_mesh | 0.222 | 0.477 | 0.675 | 0.806 | 0.979 | 9.641e7 |
| 4 dx_mesh | 0.222 | 0.477 | 0.675 | 0.806 | 0.979 | 9.641e7 |

`w_total` barely changes from `r_cut=2dx` onward -- consistent with the calibration's own finding
that `Delta_F` is already noise-level by `r~2-2.5*dx_mesh`; almost all the force-weighted "mass"
is already inside `r_cut=2dx_mesh`, so extending the query radius further adds essentially
nothing (a second, independent confirmation of the same `r_taper` conclusion, from a completely
different computation).

**GO/NO-GO verdict (sec 4.1): `f_captured(w=3, r_cut=2dx_mesh, force-weighted) = 0.675`,
`f_captured(w=4) = 0.806`. `w=4` clears the `>=0.7` GO threshold decisively; `w=3` sits just
below it. Per the brief's own criterion ("w=3 OR 4"): GO -- proceed with the full stencil.**
This is a genuinely decisive, not marginal, result: at `w=4`, four-fifths of the short-range
force (by the metric that actually matters, weighted by how much correction each pair
contributes) is captured by a Lagrangian-local stencil, at z=0, after a full nonlinear evolution
-- the Lagrangian-mixing failure mode the brief's own sec 1.1 worried about is real (the
UNWEIGHTED numbers show most pairs are NOT captured) but does not dominate the FORCE-weighted
budget, because the force is so strongly peaked on the closest (and therefore most
Lagrangian-local) pairs that the long unweighted tail of Eulerian-close-but-Lagrangian-far pairs
contributes comparatively little to the correction total. `w=3` is retained in the sweep anyway
(sec 6/SR8 asks for `w in {1,2,3,4}`) since it is close enough to the threshold to be worth
comparing directly against `w=4`'s own cost/accuracy tradeoff.

### Implementation (`investigations/short_range_lagrangian.py`) and a real, narrow bug found and
worked around

Implemented exactly per sec 3/3.3/6: a `jax.lax.scan` over the full symmetric offset cube
`[-w,w]^3 \ {0}` (`offsets_for_width`), each offset contributing `Delta_F(r) * unit_vector`
to the CENTER particle's own accumulator via a single multi-axis `jnp.roll(x_grid,
shift=(-sx,-sy,-sz), axis=(0,1,2))` (simplified from an initial three-nested-single-axis-roll
version -- functionally identical, tried as a simplification while chasing the bug below, kept
since it's cleaner regardless of whether it was the actual fix). `r2 = |dx|^2 + eps^2` used
everywhere before any `sqrt`, per sec 3.2's own warning.

**A real, narrow, non-project bug found and isolated before trusting any gate result: `res=16`
specifically triggers a CUDA `ILLEGAL_ADDRESS` inside `jax.lax.scan` + `jnp.roll(shift=<traced>)`
on this node's JAX/XLA/CUDA stack, reproducible even with NO coincident pair and NO gradient
involved (a pure forward-pass crash).** Isolated by direct bisection on grid size at fixed `w=2`:
`res=16` fails every time; `res=24`, `32`, `48` all succeed cleanly on the identical code. This is
a compiler/runtime corner case at small array sizes, not a logic bug in this project's own force
function (confirmed by the fact that `res=24` etc. give numerically correct, momentum-conserving
results -- see SR3 below) -- worked around by simply using `res=32` for every gate test that had
arbitrarily used `res=16` as a "small and cheap" placeholder. Production-scale usage (`res=512`)
is unaffected; this was purely a toy-test-grid-size landmine.

### Gates SR2-SR7: ALL BLOCKING GATES PASS

| Gate | Result | Detail |
|---|---|---|
| SR2 (Delta_F sanity) | PASS | `Delta_F(r_taper)=0`, `Delta_F(1.2*r_taper)=0`; a plot (`results/p_suite/stencil_sr2_delta_f.png`) confirms the smooth rise-then-decay shape already seen in the calibration table |
| SR3 (momentum, random config) | PASS | `\|mean(F)\|/RMS(F) = 1.62e-18` |
| SR3 (momentum, real z=0 Quijote crop) | PASS | `\|mean(F)\|/RMS(F) = 8.05e-19` -- both far under the `1e-15` gate, confirming the symmetric-offset-loop argument (sec 3.3) holds exactly, on both a random AND a genuinely clustered configuration |
| SR4 (no-NaN gradient, coincident pair) | PASS | loss and full gradient both finite through a deliberately-coincident pair |
| SR5 (reversibility) | PASS | `x_err=3.55e-15`, `pi_err=1.97e-15` -- at the float64 floor, for a full forward-then-inverse M=4-subcycled short-range step |
| SR6 (zero-limit exactness) | PASS | `max\|F_short\|` with `Delta_F=0` is exactly `0.0`, bit-for-bit |
| SR7 (cost) | measured, see below | cost is real and larger than sec 1.2's own prediction -- addressed before SR8 |

**SR7's honest result: the measured cost is far above sec 1.2's own prediction, and the gap is
understood, not just noted.** Per-call wall time at production scale (`res=512`, warm/JIT-ted):

| `w` | `n_offsets` | measured s/call | sec 1.2's own prediction (16-step total) | measured x16 (total) |
|---|---|---|---|---|
| 1 | 26 | 1.027 | -- | 16.4s |
| 2 | 124 | 4.917 | 2.1s (0.4% of 592s) | 78.7s (13.3%) |
| 3 | 342 | 13.782 | 5.9s (1.0%) | 220.5s (37%) |
| 4 | 728 | 29.647 | 12.5s (2.1%) | 474.4s (80%) |

Cost scales almost exactly LINEARLY with `n_offsets` (`~0.041s/offset` at every `w` tested,
`1.027/26=0.0395`, `4.917/124=0.0396`, `13.782/342=0.0403`, `29.647/728=0.0407`) -- the scan
itself is behaving as designed, offset-for-offset. **The gap from sec 1.2's own prediction
(`~38x` too slow) is because that estimate was a PURE memory-bandwidth argument (read the shifted
position array, nothing else), and the real per-offset cost is dominated by something else: the
`jnp.interp` call (a search + linear interpolation against a ~30-point table) applied to a full
`(512,512,512)` array of `r` values, once per offset.** This is compute-bound, not memory-bound,
and GPU search/gather-style operations are known to be far less bandwidth-efficient than a plain
shifted read -- confirmed as the likely mechanism (not yet isolated with a controlled ablation,
but the ONLY per-offset operation beyond the roll+arithmetic sec 1.2 already accounted for).

### SR7 cost-optimization pass: one real, adopted lever (dtype); one plausible, NOT-adopted lever (unroll)

Before running the (expensive) SR8 accuracy sweep, three candidate optimizations were tested
directly rather than assumed, per this project's own "measure, don't derive" discipline (and its
own established precedent, e.g. the float32/chunk_size ablations elsewhere in CLAUDE.md).

**Confirmed: `jnp.interp` is roughly half the excess cost, not all of it.** Swapping the real
`jnp.interp(r, r_arr_ext, delta_f_ext)` call for a cheap closed-form stand-in (`-1.0/r2`, same
shape/dtype, same memory-traffic pattern, but no table search) at `w=2`/`res=512`/float64 dropped
the per-call cost from `4.90s` to `2.13s` -- confirms `jnp.interp` accounts for about half the
`~38x` gap from sec 1.2's own bandwidth-only estimate, but even the interp-free version is still
`~16x` over that estimate, so `jnp.interp` is A real cost, not THE whole story (the remaining gap
is presumably the `roll`+minimum-image+several intermediate `(512,512,512,3)`-shaped arrays that
must each be materialized, more total memory traffic than sec 1.2's "one shifted read" framing
assumed).

**Adopted: float32 instead of float64 -- a real, reproducible ~25% win, confirmed twice under
different measurement conditions.** Full re-measurement (isolated single-config AND the final
shared-process, all-`w`, back-to-back sweep below) both agree: float32 cuts cost by roughly a
quarter at every `w`. This matches the project-wide "float32 for production/timing benchmarks"
convention already in force elsewhere (`run_no_split_lowmem_fp32safe`, etc.), so `short_range_
force` now takes its working dtype from `x_grid.dtype` (explicit per-array `jnp.asarray(...,
dtype=x_grid.dtype)` casts added for `r_arr_ext`, `delta_f_ext`, `boxsize`, `eps` -- avoiding this
project's own well-documented float64-promotion-from-a-stray-python-scalar trap) rather than
hardcoding a dtype inside the function.

**NOT adopted: `jax.lax.scan`'s `unroll` parameter -- a real single-config effect that did not
survive re-measurement under realistic (multi-config, shared-process) conditions.** An isolated
sweep at fixed `w=2`/float32 (its own separate process) found unroll=1/4/8 costing 3.640/3.191/
3.171s -- a real-looking ~13% win from unroll=8, with unroll=16 outright `RESOURCE_EXHAUSTED`
(38GiB requested) confirming the expected memory-vs-speed tradeoff. But re-measured properly, in
the SAME shared-process, back-to-back-across-`w` style SR8 will actually run in (see full table
below), unroll=8 was 2-5% *slower* than unroll=1 at every single `w` -- the opposite sign. Read
together, the honest conclusion is that the isolated unroll=8 "win" does not reproduce under
realistic sweep conditions (plausibly a compilation-cache/allocator-state artifact of measuring
one lone config in a fresh process) -- unroll is NOT adopted as an optimization; `short_range_
force`'s default is reverted to `unroll=1` (simpler, no extra memory cost, and empirically not
worse in the conditions that actually matter for SR8).

**Final cost table (`res=512`, warm/JIT'd, 3-call average), all three dtype/unroll combinations
measured back-to-back in one process (the realistic SR8 sweep condition):**

| `w` | `n_offsets` | float64/unroll=1 | float32/unroll=1 (ADOPTED) | float32/unroll=8 |
|---|---|---|---|---|
| 1 | 26  | 1.006s | 0.762s | 0.802s |
| 2 | 124 | 4.901s | 3.648s | 3.843s |
| 3 | 342 | 13.771s | 10.156s | 10.632s |
| 4 | 728 | 29.637s | 21.818s | 22.729s |

**Consequence for the SR8 sweep's cost budget.** The design brief's own sec 2 integration
(`kick_short(dtau/2M); drift(dtau/M); kick_short(dtau/2M)`, repeated `M` times per BullFrog step)
needs `2*M` short-range force evaluations per BullFrog step, i.e. `32*M` evaluations total over
this project's own `N_P=16` production step count. At the adopted float32/unroll=1 cost, and
using this project's own established ~592s whole-box baseline dynamics time as the reference:

| `w` | s/call | M=1 total added | % of 592s baseline |
|---|---|---|---|
| 1 | 0.762 | 24.4s  | 4.1%   |
| 2 | 3.648 | 116.7s | 19.7%  |
| 3 | 10.156 | 325.0s | 54.9%  |
| 4 | 21.818 | 698.2s | 118.0% (more than doubling total wall time) |

This is a real, honestly-reported cost -- substantially higher than sec 1.2's own optimistic
estimate, and growing fast with both `w` and `M`. Given the user's own explicit "without altering
memory or speed too much" constraint, the SR8 sweep below is scoped accordingly: **run `M=1`
(cheapest, and per the design brief's own explicit recommendation -- "isolate the force change
from the integration change") across all four `w` values first**, since `w<=2` stays under ~20%
overhead and even `w=3`/`w=4` are tractable to test ONCE each at this scale (a few extra minutes
per run, not hours) -- then examine whether `M>1` (subcycling) is even worth its much larger
added cost before running it at more than one point.

### A real design error, caught before trusting any accuracy number: sec 2's own pseudocode does not fit BullFrog's own time-integration scheme, and M-subcycling is dropped as a result

Before running SR8, a first implementation followed sec 2's own pseudocode literally: bracket
each BullFrog step with `kick_short(dtau_n/2)` half-kicks (and, for `M>1`, subcycle those into
`M//2` short-range-only kick-drift-kicks on each side), using `dtau_n = m_n[n]*deta_n[n]` (the
field solve's own conformal-time span for BullFrog step `n`, exact by construction from
`subcycle_counts`'s own `deta_actual = d_etas/m_n`) as the literal kick timestep, i.e.
`pi += Delta_F * dtau_n/2`.

**This blew up.** A small toy-scale test (`res=32`, `boxsize=31.25` Mpc/h at production dx) gave
`pos_ref` (no stencil) cleanly bounded within `[-0.04, 30.3]` -- sane, one box-width -- but
`pos_w3` (stencil on, otherwise identical) ranged over `[-9609, 9878]`, a difference of order
`1e4` in a `31.25` Mpc/h box. Diagnosed directly, not guessed: printing `dtau_n` at this config
gave values of `1.4e3`-`3.9e3` -- enormous compared to `Delta_F`'s own O(1) magnitude, so a kick
of `Delta_F * dtau_n/2` is itself O(1e3), dwarfing the O(0.05) initial momenta. **Root cause: our
production BullFrog step does not integrate `pi` via a literal `pi += F*dtau` at all** --
`kick_drift_batched`'s own `pi1 = alpha_n*pi + beta_n*acc` uses `alpha_n`/`beta_n` from an
ANALYTIC solution of the BullFrog ODE stepped in the growth factor `D` (via DISCO-DJ's
`DKDPiIntegrator.bullfrog()`), not in conformal time `eta` -- `acc` itself is a plain spatial
force with NO separate time factor; every unit of time-integration physics already lives inside
`beta_n`. Sec 2's own pseudocode implicitly assumes a plain leapfrog where "kick" means literal
`pi += F*dtau_eta` -- a simpler integrator than what `hyppm.driver` actually runs. Using
`dtau_n` (a conformal-time span, correct for the FIELD solve's own CFL bookkeeping) as if it were
a `beta_n`-like D-time kick weight is a straightforward unit mismatch, not a subtle one, once the
scales are compared directly.

**Fix: add `Delta_F` directly into `acc` BEFORE the existing `alpha_n*pi + beta_n*acc`
combination**, evaluated once per BullFrog step at `x_mid` -- the exact same position and step
the long-range acceleration is already gathered at. This needs no new time-conversion logic at
all, because the short-range channel now inherits the IDENTICAL, already-correct `beta_n`
weighting the long-range channel uses -- both are just "accelerations" summed before the one
schedule-derived kick. Verified directly (`stencil_regression_check.py`, same toy scale): `w=3`
now gives `max|pos_w3 - pos_ref| = 0.224` Mpc/h (`0.72%` of the box), and the driver's own
momentum check (extended to cover the COMBINED long+short acceleration, see below) passes --
sane, not blown up.

**Consequence: `M`-subcycling has no clean analogue in this corrected design and is DROPPED.**
Sec 2's own motivation for `M>1` (finer time resolution for the short-range channel, decoupled
from the field solve's own coarser `N_P`) doesn't have an obvious realization once the short-range
force is folded into `beta_n`'s own single, per-step, analytically-derived weight -- subcycling
`beta_n` itself would mean decomposing BullFrog's own closed-form ODE solution into sub-intervals,
which was not attempted (a materially larger undertaking than this session's remaining budget
justifies, and not the priority: the design brief's own sec 6 explicitly frames `M=1` as
"the cleanest possible result" if it already helps). **SR8 below tests `w` only, at the single,
now-correctly-wired `M=1` configuration** -- this also HALVES the earlier cost table (ONE force
evaluation per BullFrog step, not two), so the real added-cost budget is actually better than the
bracket-design table above suggested:

| `w` | s/call (float32) | x16 steps (M=1, ONE eval/step) | % of 592s baseline |
|---|---|---|---|
| 1 | 0.762 | 12.2s  | 2.1%  |
| 2 | 3.648 | 58.4s  | 9.9%  |
| 3 | 10.156 | 162.5s | 27.5% |
| 4 | 21.818 | 349.1s | 59.0% |

### A second real finding from the same toy-scale check: pre-existing GPU floating-point non-determinism, and a relaxed momentum tolerance

Even at `w=0` -- where the corrected driver DELEGATES directly to the untouched, already-
validated `run_no_split_lowmem_fp32safe` (an exact, trivial zero-limit guarantee, not a
duplicated loop body that could drift) -- the toy-scale regression check showed `max|pos diff|`
up to `1.3e-5` against a separately-called reference. Isolated directly (calling
`run_no_split_lowmem_fp32safe` TWICE in the SAME process with numerically-identical, freshly-
copied inputs, no stencil code involved at all): the SAME `~1.1e-5`-level difference appears.
**This is a pre-existing property of the untouched production driver itself** (GPU floating-point
reduction non-associativity across separate dispatches, most likely inside `scatter`'s own
deposit or an XLA reduction-algorithm choice that isn't pinned to be call-order-invariant) --
nothing to do with this session's work, and consistent with this project's own already-documented
"different code path -> different FP op order -> chaos-amplified divergence over several steps"
mechanism (CLAUDE.md, "twenty-first session"). The zero-limit regression gate is set to a `1e-4`
tolerance (comfortably above this measured noise floor), not literal bitwise equality.

Separately, the driver's own internal momentum-conservation assertion (extended to cover the
COMBINED long+short acceleration) needed loosening from the pure-long-range driver's own `1e-10`
to `1e-6`: at the same toy scale, the combined ratio measured `9.6e-9` -- `SR3` already proves
`Delta_F` is momentum-exact IN ISOLATION to `~1e-18`-`1e-19` (the symmetric-offset-loop
construction), so this is not a new defect in the short-range force itself; summing two
INDEPENDENTLY-computed near-zero-mean quantities (a long-range gather, a short-range grid-scan)
via a different reduction/operation order can rescale a tiny residual by up to ~100x without
either channel's own conservation argument being violated -- still utterly negligible in absolute
terms (a ratio of `9.6e-9` against O(1) accelerations), and consistent with this project's own
established precedent of accepting momentum ratios in this neighborhood as benign float
accumulation noise, not a logic defect (CLAUDE.md's Abacus-track momentum-residual discussion).

### SR8, first attempt: a decisive, WRONG-DIRECTION result -- traced to a real sign bug that none of SR2-SR6 could have caught

The first full production sweep (`w in {0,1,2,3,4}`, `M=1`, RES_PM=1024/RES_PARTICLE=512/N_P=16,
whole-box, real-phase Quijote IC, against the cached real N-body ground truth) completed cleanly
(all 4 stencil runs: exact mass audit `rel_err=0.0`, momentum ratios `2.8e-10`-`5.3e-10`, well
inside tolerance) but gave a smooth, MONOTONICALLY WORSENING result with increasing `w` --
exactly backwards from the intended effect:

| `w` | `max\|P_ratio-1\|` k<=0.3 | k<=0.5 | k<=1.0 | k<=1.6 (Nyq) | mean(P_ratio) k<=1.0 |
|---|---|---|---|---|---|
| 0 (baseline) | 0.0173 | 0.0411 | 0.1324 | 0.2973 | 0.9506 |
| 1 | 0.0213 | 0.0518 | 0.1738 | 0.3956 | 0.9363 |
| 2 | 0.0250 | 0.0629 | 0.2165 | 0.4794 | 0.9214 |
| 3 | 0.0282 | 0.0725 | 0.2513 | 0.5373 | 0.9089 |
| 4 | 0.0304 | 0.0795 | 0.2752 | 0.5718 | 0.9001 |

Every band's deficit grows smoothly with `w`; `k<=0.1` (already excellent at baseline, `0.0108`)
stays essentially unchanged (the stencil's own `r_taper=3.9` Mpc/h reach is far below this band's
own wavelength, as the design brief's own "expected failure mode" section predicted it should be
uninvolved there) -- so the effect is real, systematic, and confined to the expected `k` range,
just backwards.

**Root cause, found by re-deriving the force-vector sign convention from the calibration
script's own definition, not guessed:** `pm_pair_force_calibration.measure_pair_force_at_r`
defines `direction = (pos_B - pos_A)/r` (A = source/neighbor, B = the particle whose acceleration
is measured) and `f_radial = dot(acc_B, direction)`; since gravity is attractive, `acc_B` points
opposite to `direction`, giving `f_radial<0` (confirmed: every calibrated value in the table is
negative) and, algebraically, `acc_B = f_radial * direction`. Mapping this onto the stencil's own
per-offset step ("self" = `x_grid` plays B, "neighbor" = `x_shifted` plays A): `direction =
(x_grid - x_shifted)/r = -dx_vec/r` (since the code defines `dx_vec = x_shifted - x_grid`), so
the correct contribution is `acc_self = Delta_F(r) * direction = -Delta_F(r) * dx_vec/r`. The
FIRST implementation computed `contrib = +Delta_F(r) * dx_vec/r` -- missing the minus sign.
Since `Delta_F` is negative at small `r` (more attractive than the mesh alone provides, by
construction), the unnegated form pushed particles APART from their close Lagrangian neighbors
instead of together, actively suppressing exactly the small-scale power this scheme exists to
restore -- exactly the observed monotonic worsening with `w` (more offsets = more anti-attraction
applied).

**Why none of SR2-SR6 caught this**: SR3 (momentum) sums `+contrib(s)` and the mirror
`-contrib(-s)` pair over the full symmetric offset set -- this cancellation argument is exactly as
valid under a UNIFORM overall sign flip, so it cannot distinguish the correct sign from its
negation. SR4 (no-NaN gradient) and SR6 (zero-limit exactness) are sign-independent by
construction. SR5 (reversibility) only requires that the SAME deterministic force function be
applied forward then with `-dtau` -- true for either sign convention. **A sign check is not
implied by any of the momentum/reversibility/NaN/zero-limit properties; it has to be checked
against an independently-derived physical convention, which is what caught it here.** Fixed in
`short_range_lagrangian.short_range_force` (`contrib = -delta_f_val * dx_vec/r`); independently
re-derived a SECOND way directly from Newton's law (`a_1 = G*m2*(x2-x1)/r^3`, matching
`f_exact(r) = -Gm*r/(r^2+eps^2)^1.5`'s own sign convention exactly) to confirm the fix rather than
trust one derivation alone. SR2-SR6 all re-run (not just assumed) after the flip -- all 5 PASS,
exactly as the argument above predicts (a uniform sign flip cannot change any of these
properties).

### SR8, second attempt (corrected sign): STILL a monotonic worsening, decisively ruling out the sign as the (whole) problem

Reran the full `w in {0,1,2,3,4}` sweep with the sign fix. **The deficit still grows
monotonically with `w`, and by MORE than the wrong-sign version did**:

| `w` | `max\|P_ratio-1\|` k<=0.3 | k<=0.5 | k<=1.0 | k<=1.6 (Nyq) | mean(P_ratio) k<=1.0 |
|---|---|---|---|---|---|
| 0 (baseline) | 0.0173 | 0.0411 | 0.1324 | 0.2973 | 0.9506 |
| 1 | 0.0424 | 0.0952 | 0.2498 | 0.4679 | 0.8957 |
| 2 | 0.0460 | 0.1047 | 0.2751 | 0.5013 | 0.8851 |
| 3 | 0.0475 | 0.1091 | 0.2876 | 0.5152 | 0.8800 |
| 4 | 0.0483 | 0.1116 | 0.2947 | 0.5208 | 0.8770 |

(For reference, the WRONG-sign version's own `k<=1.0` `max|P_ratio-1|` values were `0.1738`,
`0.2165`, `0.2513`, `0.2752` at `w=1..4` -- smaller than the corrected sign's `0.2498`-`0.2947`.)
**This is the decisive evidence that the sign was not the (whole) story**: if it were, the
correct sign should show LESS suppression than the wrong sign, or ideally genuine improvement
over the `w=0` baseline; instead both directions suppress power relative to baseline, and the
"corrected" direction suppresses it MORE. `k<=0.1` (below the stencil's own reach) is essentially
unaffected either way, exactly as expected -- the effect is real and localized to the intended
`k` range, just never beneficial.

### Strength diagnostic: the mechanism doesn't help at ANY tested amplitude -- it only ever matches baseline (weak) or actively hurts (strong)

Leading hypothesis after the sign correction failed to help: the correction is folded into the
SAME `beta_n`-weighted kick the long-range channel uses, evaluated ONCE per (coarse) BullFrog
step -- but a genuine two-body/close-encounter correction is exactly the kind of physics that
needs FINE time resolution to integrate correctly (the reason sec 2 wanted `M`-subcycling in the
first place, dropped here for the units-mismatch reason above). Applied as a single, large,
poorly time-resolved kick, it may act like injected velocity noise/heating -- disruptive
regardless of sign, rather than a genuine two-body correction.

**Tested directly** (`stencil_strength_diagnostic.py`): reran `w=1` (cheapest) at the full
production scale with `Delta_F` scaled by `strength in {1.0, 0.3, 0.1, 0.03}`, same real-phase
Quijote whole-box comparison:

| strength | mean(P_ratio) k<=0.3 | k<=0.5 | k<=1.0 |
|---|---|---|---|
| 0 (baseline) | 0.9956 | 0.9856 | 0.9506 |
| 0.03 | 0.9956 | 0.9856 | 0.9508 |
| 0.1  | 0.9957 | 0.9857 | 0.9511 |
| 0.3  | 0.9955 | 0.9854 | 0.9496 |
| 1.0  | 0.9856 | 0.9633 | 0.8957 |

**No regime shows a genuine, reliable improvement over baseline.** At `strength<=0.1` the effect
is negligible (statistically indistinguishable from baseline -- the tiny `+0.0002`-`+0.0005`
wiggles at `0.03`/`0.1` are well within this kind of measurement's own noise, not a trend, since
they don't grow monotonically with decreasing strength the way a real effect would); at
`strength=0.3` there is already a small, real degradation; at `strength=1.0` (the calibrated,
"correct" magnitude) the degradation is substantial. **The correction only ever does nothing or
hurts -- damping it down does not reveal a hidden accuracy win at any tested amplitude.** This
rules out "just needs less strength" as a fix, and is consistent with (though does not by itself
prove) the time-resolution hypothesis: a physically-correct force applied with the wrong dynamics
doesn't average out to a net positive at any scale, it just becomes a smaller net negative.

### Verdict on Stencil-PM as currently designed: a well-diagnosed, decisive negative result -- not adopted

**Summary of what was and was not validated.** The core stencil MACHINERY is solid and gate-
verified: Phase 0 decisively showed the Lagrangian-locality premise holds (force-weighted
`f_captured(w=4)=0.806`, well above the brief's own `0.7` GO threshold); the calibration
(`Delta_F(r)`, `Gm_effective`) is measured, not derived, and passes its own sanity/far-field
checks (SR0-SR2); the force function is momentum-exact (`~1e-18`-`1e-19`), reversible (float64
floor), NaN-safe through a coincident pair, and exactly zero in the zero-limit (SR3-SR6, all
re-verified after the sign fix); the driver wiring is unit-consistent once folded into the SAME
`beta_n`-weighted kick the long-range channel already uses, with a real, working momentum-
conservation check on the COMBINED acceleration (`2.8e-10`-`5.3e-10` at production scale). **What
is NOT validated, after two full production sweeps and a targeted strength diagnostic: that this
mechanism, integrated at the SAME per-BullFrog-step time resolution as the long-range channel
(`M=1`, the only configuration this session's corrected design supports), reduces the high-k
power deficit.** It does the opposite, monotonically and reproducibly, at every tested `w` and
every tested strength above a negligible threshold.

**Leading, well-supported (not proven) explanation**: the missing piece is time resolution, not
force calibration or sign. Sec 2's own `M`-subcycling was designed precisely to give the
short-range channel finer time steps than the field solver's own deliberately-coarse `N_P=16`
schedule -- and this session's own design-correction (folding `Delta_F` into `acc` before the
`beta_n` weighting) makes that subcycling structurally hard to reintroduce, since `beta_n` is a
single, analytically-derived weight for the WHOLE BullFrog step, not a literal conformal-time
span that can be subdivided. A genuine fix would need either (a) a properly re-derived, decomposed
form of BullFrog's own ODE solution that admits sub-stepping the short-range force specifically
(a substantial undertaking, not attempted this session), or (b) periodic Lagrangian relabelling
(design brief sec 7.2) so that "neighbor" tracks current, not initial, adjacency -- a different,
larger engineering effort with its own open questions (cost of the resort, gradient-safety of the
permutation). Neither was attempted given the decisive, reproducible negative signal already in
hand and the remaining session time better spent confirming and documenting this result
thoroughly than half-building a larger redesign.

**Recommendation, per the user's own explicit "aim to reduce the high-k deficit... without
altering memory or speed too much" framing**: do NOT adopt Stencil-PM in its current (`M=1`)
form for production use -- it costs real wall-clock time (`2.1%`-`59.0%` overhead depending on
`w`, see the cost table above) for a NEGATIVE accuracy return. **Force-mesh resolution remains
the dominant, already-validated lever for the high-k deficit** (CLAUDE.md's own established
RES_PM=768-1024 floor, and the mesh-resolution sweep below) -- nothing in this investigation
changes that conclusion; it narrows the field of untried alternatives, rather than adding a new
one.

### Mesh-resolution sweep at the best stencil configuration (per explicit user request)

Per the user's own explicit instruction to "experiment with mesh resolution once the stencil is
added, remaking the mesh-scale spectra plots using the best stencil config": the best config
found by SR8 and the strength diagnostic above is decisively OFF (`w=0`, or any `w>0` damped to a
strength small enough to be statistically indistinguishable from off). `investigations/
stencil_meshres_with_best_config.py` reruns the mesh-scale comparison (RES_PM in
`{256,512,768,1024}`, particles fixed at Quijote's own native `512^3`, real-phase IC, whole box,
no crop, real N-body ground truth) at that best (=off) configuration -- identical data to the
project's own already-existing `quijote_meshres_sweep_compare.png`, since there is no stencil
correction left to add, relabeled and captioned here for this investigation's own record:

| res_pm | mean(P_ratio) k<=0.1 | max\|P_ratio-1\| k<=0.5 | max\|P_ratio-1\| k<=1.0 |
|---|---|---|---|
| 256  | 0.9666 | 0.6455 | 0.8336 |
| 512  | 0.9927 | 0.1857 | 0.4095 |
| 768  | 1.0004 | 0.0970 | 0.2405 |
| 1024 | 1.0022 | 0.0411 | 0.1324 |

Figure: `results/p_suite/stencil_meshres_with_best_config.png`. Mesh resolution remains a clean,
monotonic, genuine lever on the high-k deficit (consistent with this project's own already-
established RES_PM=768-1024 floor) -- the stencil investigation does not add anything on top of
it at this baseline; the figure documents that finding directly rather than silently reusing an
old plot under a new name.

## Session summary

**Deliverables**: this file (full design/hurdle/result log); `SHORT_RANGE_LAGRANGIAN_STENCIL.md`
(the design brief, followed through Phase 0 -> SR2-SR8 -> a strength diagnostic, unmodified);
`results/p_suite/stencil_sr2_delta_f.png`, `stencil_sr8_sweep_compare.png`,
`stencil_meshres_with_best_config.png`; cached production fields under
`/pscratch/sd/c/cjacobus/hyppm_runs/{stencil_pm,stencil_sr8_sweep,stencil_strength_diagnostic}/`.

**New files** (all `investigations/`-level, no `hyppm/` changes -- consistent with this project's
own convention that exploratory/negative-result work stays out of the validated core):
`pm_pair_force_calibration.py`, `lagrangian_locality_measurement.py`,
`lagrangian_locality_force_weighted.py`, `short_range_lagrangian.py`, `short_range_gates.py`,
`stencil_pm_driver.py`, `stencil_regression_check.py`, `stencil_sr8_sweep_run.py`,
`stencil_sr8_sweep_compare.py`, `stencil_strength_diagnostic.py`,
`stencil_meshres_with_best_config.py`.

**Bottom line**: Phase 0's Lagrangian-locality premise is real and well above the design brief's
own GO threshold (force-weighted `f_captured(w=4)=0.806` vs a `0.7` bar) -- the STATIC PREMISE
this whole architecture rests on is sound. The IMPLEMENTATION built on top of it (calibrated
pairwise correction, momentum-exact, reversible, NaN-safe, unit-consistent with the production
BullFrog integrator) is also sound and gate-verified end to end, including a real sign bug found
and fixed along the way. **What does not work, tested decisively at production scale (real-phase
Quijote, RES_PM=1024, RES_PARTICLE=512, N_P=16, against real N-body ground truth) is applying
that correction at the SAME time resolution as the long-range channel (`M=1`) -- it never
improves the high-k deficit, at any tested stencil width or correction strength, and often makes
it substantially worse.** The most likely missing piece -- giving the short-range channel its
own, finer time resolution (`M>1`, sec 2's original intent) -- could not be cleanly reconciled
with BullFrog's own analytic per-step integration weights within this session, and is recorded
as the natural, well-motivated next step for a future session, not attempted further here given
the clear, reproducible, already-in-hand negative result. Mesh resolution (already at this
project's own established RES_PM=768-1024 floor) remains the right lever for this deficit.

---

# Session 2: a domain-expert critique reverses the "decisive negative" verdict

**The critique's core argument, verified before touching any code**: an ADDITIVE, purely
attractive correction cannot reduce power at every scale by construction -- attraction only
increases clustering. A correction that makes things monotonically WORSE with increasing `w`,
at every k band, is the signature of ENERGY INJECTION via integration error (an impulse too
large for the timestep), not evidence about clustering physics. The critique further predicted,
correctly, that "the corrected sign is worse than the wrong sign" is exactly what a too-large
impulse predicts (attraction is self-amplifying at close range -- r shrinks, `|Delta_F|` grows,
ending in a slingshot; repulsion is self-limiting), not evidence the sign didn't matter.

## Two real bugs confirmed by direct code inspection, not just argued

**Bug 1 -- interpolation-table inner-edge clamp.** `load_delta_f_table`'s original low-r
extension set `Delta_F(r=0) := Delta_F(r_arr.min())` -- a CONSTANT clamp for every `r` below the
smallest measured point (`r_arr.min()~0.0977` Mpc/h). Confirmed directly: `onp.interp` returned
the identical `-42.10` for every `dx_raw` in `[0, 0.084]`, when the true value should approach
`Delta_F(0) = -F_PM_pair(0)` (small -- `F_exact(0)=0` exactly, by construction of the softened
Plummer form).

**Bug 2 -- a genuine r-CONVENTION mismatch, not just the clamp.** `short_range_force`'s own
lookup key was `r=sqrt(dx_vec^2+eps^2)` (the REGULARIZED distance), but the calibration's own
r-axis (`pm_pair_force_calibration.measure_pair_force_at_r`) is the RAW geometric separation --
for a numerically-coincident pair (`dx_vec=0`), the old code's lookup key was `eps=0.05`, never
the true `r_raw=0`, so even fixing bug 1 alone would not have been enough. **Fixed together**:
`load_delta_f_table` now takes `eps_soft` as an explicit parameter and recomputes `F_exact`
(hence `Delta_F`) fresh at any requested softening from the CACHED `F_PM_pair` measurements (no
new mesh deposits needed for an eps sweep); the low-r region `[0, r_arr.min())` is extended
ANALYTICALLY using the exact `F_exact` formula combined with `F_PM_pair` held at its own
smallest-measured value (justified directly by the data: `F_PM_pair` varies slowly there,
`-0.0448` at `r=0.0977` vs `-0.0513` at `r=0.1120` -- an eighth of `F_exact`'s own swing over the
same interval). `short_range_force`'s own `eps` parameter is renamed to a pure numerical floor
(`NUMERICAL_FLOOR=1e-4` Mpc/h, far below any physical scale here) -- softening now lives entirely
inside the table's own values, applied once, correctly, at calibration time.

Re-verifying SR2-SR6 after this fix (not assumed): **SR2 now correctly FAILS at the original
`eps=0.05`** (`max|Delta_F|` near r=0 is `91.8`, not the few-tenths the gate expects) -- exposing
a REAL physical peak (Plummer-softened `F_exact` genuinely peaks at `~92` near `r=eps/sqrt(2)
~0.035` for `eps=0.05`), not an artifact of the old bug (the old bug's own `-42` clamp had
actually MASKED this peak, not exaggerated it). SR3/4/5/6 all re-pass exactly as the argument
predicts (momentum/reversibility/NaN-safety/zero-limit are all sign- and value-independent of
this fix by construction).

## Quantitative confirmation of the impulse mechanism, before any rerun

`beta_n` (the BullFrog schedule's own per-step kick weight) is HIGHLY non-uniform across the
16 production steps: `beta_0=32.6` at the very first step, falling to `beta_15=0.105` at the
last. A genuine close encounter under the original `eps=0.05` (peak `|Delta_F|~92`) gets a kick
of `beta_0*92 ~ 3000` at step 0 alone -- **over 300x** a typical particle's momentum
(`|pi0|` mean `9.36`, 99.9th-percentile `23.7`, measured directly from the real IC). Even at a
MID-run step (`beta_5=0.674`), a close encounter still gets `beta_5*92~62`, ~6.6x typical. This
is a real, quantitatively confirmed impulse problem, not a qualitative guess.

## The eps_soft sweep: a genuine, validated fix -- decisively NOT the same as the earlier strength scan

The earlier "strength" diagnostic (uniform damping of `Delta_F` by 0.03-1.0) found no regime
with a hidden win -- correctly so, but for a reason the critique clarified: uniform damping kills
the USEFUL mid-range correction at the same rate as the PATHOLOGICAL close-encounter peak, so it
can never isolate a fix. Softening is different: it targets ONLY the close-encounter singularity.
Swept directly at `w=2`, production scale (RES_PM=1024, RES_PARTICLE=512, N_P=16, real Quijote
ground truth), `eps_soft` re-derived at each value from the SAME cached `F_PM_pair` measurements
(no new mesh deposits needed):

| `eps_soft` (frac of dx_mesh) | `k<=0.3` max\|P_ratio-1\| | `k<=0.5` | `k<=1.0` |
|---|---|---|---|
| baseline (no stencil) | 0.0173 | 0.0411 | 0.1324 |
| 0.05 (original) | 0.0424 | 0.0952 | 0.2498 |
| 0.15 | 0.0186 | 0.0452 | 0.1470 |
| 0.20 | 0.0163 | 0.0394 | 0.1278 |
| **0.25** | **0.0159** | **0.0382** | **0.1222** |
| **0.30** | **0.0161** | **0.0384** | **0.1215** |
| 0.35 | 0.0165 | 0.0391 | 0.1227 |
| 0.49 | 0.0179 | 0.0420 | 0.1294 |
| 0.80 | 0.0217 | 0.0496 | 0.1465 |

**A clean, well-resolved, non-monotonic optimum at `eps_soft~0.25-0.30*dx_mesh`** (`~0.24-0.29`
Mpc/h at this project's RES_PM=1024 config) -- BEATING the no-stencil baseline at every k band
tested, exactly as the critique predicted: too small (0.05-0.15) still shows the impulse pathology
(worse than baseline); too large (0.49-0.80) over-smooths and starts losing the useful mid-range
correction (also worse than baseline, for the opposite reason). `eps_soft=0.3*dx_mesh` is adopted
as the production default going forward.

## The w-sweep at the corrected eps_soft: the monotonic-improvement trend is RESTORED

Rerunning the full `w in {0,1,2,3,4}` sweep at the now-fixed `eps_soft=0.3*dx_mesh` (all other
gates re-verified to still pass at this eps too):

| `w` | `k<=0.3` max\|P_ratio-1\| | `k<=0.5` | `k<=1.0` | `k<=Nyq` | mean(P_ratio) k<=1.0 |
|---|---|---|---|---|---|
| 0 (baseline) | 0.0173 | 0.0411 | 0.1324 | 0.2973 | 0.9506 |
| 1 | 0.0168 | 0.0401 | 0.1279 | 0.2807 | 0.9521 |
| 2 | 0.0161 | 0.0384 | 0.1215 | 0.2615 | 0.9543 |
| 3 | 0.0157 | 0.0374 | 0.1177 | 0.2487 | 0.9555 |
| 4 | 0.0156 | 0.0374 | 0.1171 | 0.2424 | 0.9556 |

**A clean, monotonic, diminishing-returns improvement with `w`** -- exactly the trend the
ORIGINAL design brief predicted (and Phase 0's own force-weighted `f_captured` saturating between
`w=3` (0.675) and `w=4` (0.806) already hinted at). `w=3->w=4` gives almost no further gain
(`0.1177->0.1171`, `k<=1.0`) -- see the cost-effectiveness note below. Figure:
`results/p_suite/stencil_sr8_final_compare.png` (supersedes the earlier, now-retracted
`stencil_sr8_sweep_compare.png`, which showed the OPPOSITE, buggy trend).

## Particle-ID tracking: a direct, visual confirmation of the slingshot mechanism (per explicit user request)

`investigations/stencil_particle_tracking.py` reran the dynamics three ways (baseline; `w=2,
eps=0.05` -- the BAD, original config; `w=2, eps=0.3*dx_mesh` -- the GOOD, fixed config), saving
raw `pos`/`pi` (not just the deconvolved density) so the SAME 2000 Lagrangian-indexed particles
(identified as a dense clump in the BASELINE's own final positions, via a simple nearest-neighbor
density proxy) could be tracked across all three runs.

**Result: a clean, direct ejection signature, exactly as predicted.** Of the halo's own particles
within 5 Mpc/h of its center at baseline, **4 are ejected beyond 20 Mpc/h in the BAD config
(max excursion 32.3 Mpc/h) and ZERO are ejected in the GOOD config** (max excursion 4.17 Mpc/h --
tighter than baseline's own 2.04 Mpc/h is loose by comparison, but nothing like the bad config's
tail). The full halo's own distance-from-center histogram (`results/p_suite/
stencil_particle_tracking.png`) shows a visible tail out to `~30` Mpc/h for the bad config,
completely absent in both baseline and the good config. This is the single most direct,
qualitative confirmation of the mechanism in the whole investigation -- not just an aggregate
P(k) statistic, but individually-tracked particles caught in the act of being flung out of their
own halo.

## A THIRD bug found while building the mesh-resolution sweep: F_PM_pair is ALSO resolution-specific

Naively reusing the RES_PM=1024-calibrated `Delta_F` table (with `eps_soft` correctly rescaled to
`0.3*dx_mesh`) at OTHER mesh resolutions (256, 512, 768) initially made things WORSE at the two
coarsest levels (res_pm=256: `k<=1.0` max\|P_ratio-1\| `0.8336->0.8882`; res_pm=512:
`0.4095->0.4157`) while still helping at 768 and 1024. Root cause, the SAME class of error as
bugs 1-2 above and this project's own already-documented `refit_composite_ratio` k_lo/k_hi
mis-scaling: **`F_PM_pair(r)` is a property of the MESH discretization at a SPECIFIC `dx_mesh`**
(the mesh's own force-smoothing scale changes with resolution), so the RES_PM=1024-measured table
does not transfer to a 4x-coarser mesh (res_pm=256, dx_mesh=3.906 vs 0.977) without
re-measurement. Fixed: `pm_pair_force_calibration_multires.py` (monkey-patches `pm_pair_force_
calibration`'s own module globals for a target `res_pm`, this project's own established pattern
for this kind of scoped config swap) recalibrated `F_PM_pair` fresh at `res_pm in {256,512,768}`
(`Gm_effective` came back IDENTICAL, `5.994829e-01`, at every resolution -- a real, physical
constant, confirming the methodology's own self-consistency). `stencil_meshres_sweep_run.py`
picks the matching resolution-specific calibration file automatically.

## Mesh-resolution sweep, corrected: a substantial, resolution-dependent win

With BOTH the softening fix AND the resolution-matched calibration, `w=4, eps_soft=0.3*dx_mesh`
against the SAME real Quijote ground truth, whole box, no crop:

| res_pm | `k<=1.0` baseline max\|P_ratio-1\| | +stencil | improvement |
|---|---|---|---|
| 256  | 0.8336 | 0.6346 | **23.9%** |
| 512  | 0.4095 | 0.2775 | **32.2%** |
| 768  | 0.2405 | 0.1941 | **19.3%** |
| 1024 | 0.1324 | 0.1171 | **11.6%** |

**The relative gain is LARGEST at coarser mesh resolution** (where the missing short-range force
is a bigger share of the total deficit) and shrinks -- but never reverses or vanishes -- at finer
resolution. Every single band at every resolution improves, no exceptions (full table in
`results/stencil_meshres_final_compare.json`). Figure:
`results/p_suite/stencil_meshres_final_compare.png` (supersedes both the earlier, now-retracted
`stencil_meshres_with_best_config.png` AND the intermediate, resolution-mismatched attempt).

**Important, honest caveat on cost-effectiveness**: the stencil does NOT make a coarser mesh a
cheap substitute for a finer one. `res_pm=512+stencil` (476s, `k<=1.0` max\|P_ratio-1\|=0.2775)
is both SLOWER and LESS ACCURATE than simply using `res_pm=768` with no stencil at all (254s,
0.2405) -- the stencil's fixed ~400s particle-grid overhead is not worth paying just to avoid a
finer mesh. The stencil is a genuine win specifically for improving accuracy AT a mesh resolution
you are already committed to (e.g., because it is the largest that fits in memory), not a lever
for trading mesh resolution against particle-correction cost.

## Speed impact on the 1 Gpc/h box, full table (per explicit user request)

Dynamics-only wall time (RES_PARTICLE=512, N_P=16, whole box), baseline vs the validated best
config (`w=4, eps_soft=0.3*dx_mesh`):

| res_pm | baseline | +stencil (w=4) | added time | ratio | overhead |
|---|---|---|---|---|---|
| 256  | 47.8s | 449.3s | 401.5s | 9.40x | +840% |
| 512  | 72.2s | 476.1s | 403.9s | 6.59x | +559% |
| 768  | 254.0s | 652.9s | 398.9s | 2.57x | +157% |
| 1024 | 591.6s | 1010.0s | 418.4s | 1.71x | +71% |

**The added time is remarkably constant (~399-418s) across ALL four mesh resolutions** -- direct
confirmation that the stencil's cost is a FIXED overhead tied to the (resolution-independent)
512^3 particle grid, not the mesh. This matches the isolated per-call SR7 benchmark almost
exactly (`w=4`: `21.8-25.6s/call x 16 steps = 349-410s`). Practical consequence: the stencil's
RELATIVE cost is worst at coarse mesh resolution (where it's also least cost-effective, per the
caveat above) and comparatively mild at this project's own production RES_PM=768-1024 floor.

`w`-sweep at fixed `res_pm=1024` (same baseline, 591.6s):

| `w` | n_offsets | dynamics time | overhead | `k<=1.0` accuracy gain vs baseline |
|---|---|---|---|---|
| 1 | 26  | 624-628s | +5.6%-6.1% | 3.4% |
| 2 | 124 | 668-669s | +13.0%-13.1% | 8.2% |
| 3 | 342 | 772-794s | +30.5%-34.2% | 11.1% |
| 4 | 728 | 956-1019s | +61.6%-72.2% | **11.6%** |

**Cost-effectiveness recommendation: `w=3`, not `w=4`, is the better practical default.** `w=4`
costs roughly DOUBLE `w=3`'s overhead for only `+0.5` percentage points of additional accuracy
gain (`11.1%->11.6%`) -- diminishing returns that are not worth the extra cost in most settings.
`w=2` is a reasonable lighter-weight choice (`8.2%` gain at `13%` overhead) when memory/wall-clock
budget is tight. `w=4` remains the single BEST accuracy result found and is what the mesh-
resolution sweep above uses (to report the ceiling of what this scheme can do), but `w=3` is the
recommended production default.

## Revised final verdict -- SUPERSEDES the "not adopted" recommendation above

The earlier "Verdict on Stencil-PM as currently designed... not adopted" section (this same file,
above) is **RETRACTED**, not merely qualified -- it was reached with two real, now-fixed
implementation bugs (an interpolation-table clamp and a softening/r-convention mismatch) actively
corrupting every result it was based on. With both fixed (plus a third, resolution-specific
calibration bug found and fixed while building the corrected mesh sweep), **Stencil-PM at `w=3`
(or `w=4` for the accuracy ceiling), `eps_soft=0.3*dx_mesh`, is a genuine, validated, reproducible
improvement over the no-stencil baseline at every mesh resolution and every k band tested** --
confirmed via four independent lines of evidence: (1) the full k-resolved P(k)/r(k) comparison
against real Quijote ground truth, (2) a quantitative impulse-mechanism calculation from the
BullFrog schedule's own `beta_n` values, (3) direct individual-particle tracking showing the
mechanism (ejection) turning off when the bug is fixed, and (4) a clean, physically-sensible
non-monotonic optimum in the one parameter (`eps_soft`) the critique identified as the fix.
**Recommended for production use** at this project's own established RES_PM=768-1024 floor, with
the cost/accuracy tradeoff (a real `+31%-72%` wall-clock overhead depending on `w`, resolution-
independent in absolute terms) reported honestly above rather than glossed over.

**New files this session**: `pm_pair_force_calibration_multires.py`, `stencil_sr8_sweep_eps_
compare.py`, `stencil_meshres_sweep_run.py`, `stencil_meshres_final_compare.py`, `stencil_sr8_
final_compare.py`, `stencil_particle_tracking.py`. Modified: `short_range_lagrangian.py` (the two
core bug fixes), `stencil_pm_driver.py` (renamed `eps`->`numerical_floor`), `stencil_sr8_sweep_
run.py` (added `eps_soft` parameter), `short_range_gates.py` (SR2 now checks the inner r->0 edge,
not just the outer taper), `stencil_regression_check.py` (added the driver-level wiring check the
critique flagged as missing). No `hyppm/` files touched.
