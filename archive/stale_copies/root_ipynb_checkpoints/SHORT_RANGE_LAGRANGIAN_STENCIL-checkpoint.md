# Lagrangian-Stencil Short-Range Force — Design Brief and Experimental Program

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
