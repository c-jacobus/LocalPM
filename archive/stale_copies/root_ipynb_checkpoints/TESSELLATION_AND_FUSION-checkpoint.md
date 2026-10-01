# Tessellation Mass Assignment + Substep Fusion — Implementation Brief

**Two independent workstreams, deliberately bundled because they multiply.** Track F (fusion) buys
wall time on the existing solver. Track T (tessellation) buys accuracy at fixed cell count, which
converts into wall time by letting `res_pm` drop. Neither depends on the other; do F first because
it is smaller and it accelerates every subsequent experiment.

**Target:** ~1 minute dynamics wall time on a 1 Gpc/h box at production accuracy. Current baseline
is 592 s at `res_pm=1024` / `res_part=512` / `N_p=16`, of which the field solve is ~99.7%.

**Do not touch `hyppm/` until the gate ladders pass.** Both tracks change core numerics.

---

## 0. The two numbers this brief is built on

Verify both before starting; every estimate below depends on them.

**Substep count.** `deta_max = 0.9 dx / (cs sqrt(3))`. At `dx = 1000/1024 = 0.9766` and `cs = 1`,
`deta_max = 0.5076`. With `eta_total ~ 8267` Mpc/h that is **~16,300 substeps** for the run,
~1,020 per BullFrog step, i.e. ~0.52 box crossings per step. Print the actual `sum(m_n)` from
`subcycle_counts` at the production config and use that number, not this estimate.

**Cost per substep.** `592 s / 16,300 = 36.3 ms`. Minimum traffic for a leapfrog pass is four
`1024^3` fp32 arrays (`phi`, `phi_prev`, `phi_new`, frozen source) `= 17.2 GB`, i.e. **~12.3 ms at
1.4 TB/s**. So the substep loop runs at **~34% of the memory-bandwidth roofline** — a measured 3x
headroom, not an assumed one.

**Shot noise, which motivates Track T.** At `res_pm=1024` with `512^3` particles there are **8 mesh
cells per particle**. `P_shot = 1/n_bar = boxsize^3/res_part^3 = 7.45 (Mpc/h)^3`, against a Quijote
signal of order 5-10 `(Mpc/h)^3` near `k ~ 3`. **The deposited density is noise-dominated over the
upper part of the band.** This is the leading candidate explanation for the mesh-resolution plateau
at `res_pm = 768-1024`: past that point the extra cells resolve shot noise, not signal.

---

# TRACK F — Substep kernel fusion

## F.1 What is actually slow

`hyperbolic.step` compiles to 7 separate fusion kernels (measured previously via
`jax.jit(f).lower().compile().memory_analysis()` plus HLO inspection), with `jnp.roll`'s periodic
lowering producing 6 `concatenate` ops in the compiled HLO. Reported `temp_size_in_bytes` was small,
so the cost is **kernel-launch and pass count, not unfused temporaries** — each of the 7 kernels
re-reads `phi` from HBM.

Note the resolution dependence already measured: `field_subcycle`'s share of total cost rises from
32% at `res_pm=192` to 99.7% at `res_pm=512`, and the earlier 8.85x `lax.scan` win at `res_pm=192`
came from removing *outer*-loop dispatch overhead, which is already negligible at production
resolution. **Do not expect that factor again. The remaining win is inside the substep body.**

## F.2 Confirm before optimising

`investigations/fusion_profile.py`

1. `jax.jit(hyperbolic.step).lower(...).compile()`, then `memory_analysis()` and
   `cost_analysis()` at `res_pm in {512, 1024}`.
2. Dump the HLO (`XLA_FLAGS=--xla_dump_to=...`) and count fusion regions and the bytes each reads.
3. Compare measured bytes/substep against the 17.2 GB minimum. **Report the ratio.** If it is ~1,
   the 3x gap is compute or latency, not traffic, and F.3 will not deliver — say so and stop.

## F.3 Fusion, in increasing order of effort

**(a) Single-expression body.** Rewrite the substep as one fused elementwise expression over
pre-shifted views, avoiding `concatenate`-producing `roll` lowerings. Try `jnp.pad` once per
substep followed by `lax.slice`, and try index arithmetic with `lax.dynamic_slice`. Cheap to try,
possibly enough.

**(b) Pallas / Triton tiled stencil.** One kernel: load a tile plus halo into SRAM, apply the
7-point stencil and the leapfrog update, write once. This is the standard fix for a
launch-bound stencil and should reach ~70-85% of roofline.

**(c) Temporal blocking — the one that goes below the roofline.** Load a tile plus a `k`-cell halo,
perform `k` substeps in SRAM, write back. Global traffic falls by ~`k` (minus halo redundancy;
`k = 4` with a 4-cell halo on a 32^3 tile is ~2.5x net). **This is the project's own architectural
thesis applied one level down** — the same causal-locality argument that justifies chunking
justifies this, at cache scale.

Constraint: temporal blocking interacts with the `lax.scan` carry. The scan must be restructured
so its unit is `k` substeps, not one. Keep the grouped-scan padding structure already validated.

## F.4 Gates

| gate | criterion |
|---|---|
| F1 | bit-for-bit vs the current substep at `res_pm=192`, `<1e-15` relative |
| F2 | same at `res_pm=1024` (fp32: `<1e-6`, and *report* the value — fp32 reassociation is real) |
| F3 | Gate E4 unchanged: `max(1-r) <= 1.2e-8`, `max\|P_ratio-1\| <= 1.4e-4` with the growth-scaled predictor |
| F4 | reversibility at the existing float64 floor |
| F5 | measured ms/substep and effective GB/s at `res_pm in {512, 1024}`, versus the 12.3 ms roofline |
| F6 | peak memory not increased (temporal blocking adds halo buffers) |

## F.5 Two cheap levers to fold in while there

**Chebyshev `tau` scheduling** (Track A §6.3, still deferred). Fixed-`tau` critically damped at
`k_F` is the optimal *fixed* parameter; a per-pass Chebyshev schedule is the optimal *polynomial*.
Same asymptotic `O(N)`, better constant — expect **1.3-2x**. Small change to `field_subcycle`.

**Re-measure the growth-scaled predictor's budget fraction at `res_pm=1024`.** The 2x pass-budget
reduction was measured at `res_pm=192`. Do not assume it transfers; the residual spectrum differs.
Sweep `budget_frac` at 1024 against Gate E4's bar.

## F.6 Expected wall time (`res_pm=1024`)

| configuration | passes | ms/pass | wall |
|---|---|---|---|
| baseline | 16,300 | 36.3 | 592 s |
| + F.3(a)/(b) fusion | 16,300 | ~12-15 | **~200-245 s** |
| + predictor (2x, if it transfers) | 8,150 | ~12-15 | **~100-122 s** |
| + Chebyshev (1.5x) | 5,400 | ~12-15 | **~66-81 s** |
| + temporal blocking (2.5x) | 5,400 | ~5-6 | **~28-32 s** |

**At `res_pm=512` the same stack lands at ~12 s**, which is why Track T matters: if tessellation
lets 512 reach 1024's accuracy, the target is met without the hardest item on this list.

---

# TRACK T — Phase-space tessellation mass assignment

## T.1 The idea, and the one boundary that must be respected

The Lagrangian grid defines a 3D sheet in 6D phase space. Tetrahedralise it with **fixed
connectivity** in Lagrangian index space; each tetrahedron carries **exactly equal mass** and its
current volume follows from its four vertex positions. Density is then a piecewise-constant
function of a smooth sheet rather than a sum of delta functions: **discreteness shot noise is
largely removed.**

Prior art: Abel, Hahn & Kaehler (2012); Hahn, Angulo & Abel (2015); Hahn & Angulo (2016).
**Verify these references before citing them** — author lists and years are from memory.

**Critical scoping decision.** Use the tessellation for the **source term only**, and keep the
elliptic solve on the uniform mesh.

- For a *density*, inverted tetrahedra after caustic formation are physically correct — the sheet
  genuinely folds and multiple streams overlap; `|det|` with overlapping tets is the right answer.
- For a *PDE mesh*, one inverted element destroys positive-definiteness and the solve fails.

So the single-stream restriction is not a property of tessellation; it is a property of *solving on
it*. Sourcing only removes the restriction entirely, keeps the operator uniform and
multigrid-friendly, and needs no monitor function, no gain parameter, and no limiters — in contrast
to the moving-mesh work, which is a different design and is not what this brief proposes.

## T.2 Reuse DISCO-DJ, do not reimplement

**Read the source first and record exactly what was found.** DISCO-DJ is the natural home for
tessellation utilities and may already have them. Search its tree for: `tet`, `tetra`,
`simplex`, `sheet`, `phase_space`, `deposit`, and any non-CIC mass-assignment order in
`core/scatter_and_gather.py`.

Three outcomes, in order of preference:

1. **A tessellation deposit exists** — import and wrap it. Verify its Lagrangian index convention
   against `dj.q` element-by-element, exactly as the Quijote grid-ordering check did (that check
   found `0.0` max abs diff and it is the reason the phase-matched comparisons work at all).
2. **Only the decomposition/connectivity exists** — reuse it, write the deposit.
3. **Nothing exists** — implement per T.3, and reuse `scatter()`'s own unnormalised
   `weight=`-argument path (the already-established convention for additive accumulation across
   multiple calls, verified to `~1e-15`).

**Do not write a second `scatter`.** Deposit tetrahedron quadrature points as ordinary weighted
particles through the existing, validated path. That keeps the mass audit, the `weight=`
convention, and the batching machinery unchanged.

## T.3 Construction

**Decomposition.** Six tetrahedra per Lagrangian cube, using a fixed vertex-offset table. Two
conventions exist (the "Delaunay" 6-tet split and the alternating/body-centred 5-tet split). Pick
the 6-tet split for uniformity; record the offset table explicitly in the module docstring, because
a wrong table is a silent bug that produces plausible-looking density.

**Volume.** For vertices `x0..x3`,
`V = det[x1-x0, x2-x0, x3-x0] / 6`, evaluated with the **explicit Cramer/cofactor expansion**, not
`jnp.linalg.det` — the project has hit cuSolver batched-linalg autotuning failures twice on
`(res,res,res,3,3)`-shaped arrays. Reuse `mm_hessian_operator`'s existing elementwise formulas.

**Access pattern.** Every vertex offset is a fixed Lagrangian shift, so all four vertex position
arrays come from `jnp.roll` on the same array — the identical pattern as the Laplacian stencil and
the short-range stencil. Static shapes, no connectivity storage, no gather.

**Minimum image.** Vertex differences must be periodic-wrapped
(`d -= L * round(d/L)`) or tets straddling a box face get volumes of order `L^3`. This exact
omission has already bitten this project once in the short-range stencil.

**Density.** `rho = m_tet / |V|` with `m_tet = rho_bar * dx_part^3 / 6`. **Use `|V|`, not `V`** —
the sign flip after caustic formation is physical, and the mass is still there.

**Deposit.** Sample each tet at `n_q` fixed barycentric points, each carrying `m_tet / n_q`, and
deposit through `scatter()` with an explicit `weight=`.

| `n_q` | barycentric points | deposit cost vs CIC | expected `P_shot` reduction |
|---|---|---|---|
| 1 | centroid | 6x | ~6x |
| 4 | 4-point degree-2 rule | 24x | ~24x |
| 8 | centroid + 4 vertices + 3 edge midpoints | 48x | ~48x |

**Honest limitation:** fixed quadrature under-samples highly stretched post-caustic tets, whose
volume can exceed a mesh cell by orders of magnitude. The literature's answer is adaptive
refinement, which requires dynamic shapes. Do not attempt it. Instead **measure** the tail: report
the distribution of `|V| / dx_mesh^3` and the mass fraction in tets exceeding it. That number is
the honest ceiling on what fixed-`n_q` tessellation can deliver.

## T.4 Two free by-products worth taking

**Caustic indicator.** The **signed** `V` flips at shell crossing, giving a per-element,
per-step, physically-motivated multi-stream flag at zero extra cost. This is the natural
replacement for the short-range channel's single global `eps_soft = 0.3 dx_mesh`: soften where the
sheet has folded, not uniformly. If the stencil is ever revisited, this is the change most likely to
alter its cost/benefit.

**The `1/J` source.** `|V|/V_0` is exactly the Jacobian whose reciprocal is the density — the same
quantity derived for the moving-mesh work (`Js delta = 1/J_eta - Js`). The algebra is already on
record; reuse it rather than rederiving.

## T.5 Phase 0 — two measurements from cached data, before any solver code

`investigations/tessellation_phase0.py`. Both operate on the cached Quijote `disp_z0.0.npy`
(already Lagrangian-indexed) and the existing cached `res_pm` grids. No dynamics.

**G1 — inverted-tet fraction versus Lagrangian coarsening.** Compute signed `V` for coarsening
factors `n = 1, 2, 3, 4, 6` (macro-tets on every `n`-th particle). Report the fraction with
`V < 0`, the `|V|` distribution, and the mass fraction in inverted elements.

This does not gate Track T as scoped (§T.1 needs no positive volumes) but it **does** decide
whether the two-level Lagrangian-FEM variant is ever viable, and it is nearly free to compute
alongside G2. Expect inversions to be common at `n = 1` and to fall with `n`; RMS displacement is
5.85 Mpc/h against `dx_part = 1.953`, so `n <= 2` being clean would be a genuine surprise.

**G2 — the decisive one: shot-noise reduction and accuracy at fixed cell count.** Build the
tessellation density from the *same* cached z=0 positions onto `res_pm in {256, 512, 768, 1024}`
at `n_q in {1, 4, 8}`, and compare `P(k)` **and `r(k)`** against the cached real Quijote ground
truth, whole box, no crop, matched analysis resolution.

**The question G2 answers:** does tessellation density at `res_pm=512` match CIC density at
`res_pm=1024`?

GO if `max|P_ratio-1|` at `k<=1.0` for (512, tessellation) beats or matches (1024, CIC)'s `0.1324`.
Then the production config drops to `res_pm=512`, the field solve gets ~8x cheaper before any Track
F work, and combined with F.6 the target is met.

Report `r(k)` alongside `P(k)` in every row. `P` improving while `r` degrades would mean the
quadrature is adding correlated structure rather than removing noise — that must not slip through.

Also report the measured `P_shot` floor per `n_q`, so the improvement can be attributed to noise
removal rather than to an incidental smoothing.

## T.6 Gates

| gate | criterion |
|---|---|
| T1 | **Mass conservation.** `sum(mesh) == n_tet * n_q * m_tet/n_q` exactly; `delta_bar = 0` to `1e-16`, at every step of a real run |
| T2 | **Uniform-grid limit.** On an undisplaced grid, all `V = dx_part^3/6` to `1e-15`, and the deposited field is uniform to `1e-15` |
| T3 | **Linear-displacement limit.** For a pure single-mode Zel'dovich displacement in the single-stream regime, the tessellation density must match the analytic `1/(1-D lambda)` to `<0.1%` |
| T4 | **Index convention.** Vertex offsets and `dj.q` ordering verified element-by-element, `0.0` max diff (the Quijote check's standard) |
| T5 | **Minimum image.** Volumes near box faces are `O(dx_part^3)`, not `O(L^3)` |
| T6 | **CIC fallback.** With `n_q=1` and the tet volume forced to `dx_part^3/6` (i.e. ignoring deformation), the result must reduce to a plain CIC deposit of centroids — a wiring check that exercises the full code path, unlike a bypass |
| T7 | **Differentiability.** `jax.grad` through the deposit is finite, including a deliberately degenerate (zero-volume) tet. `|V|` needs `sqrt`-free handling: `max(|V|, V_floor)` with `V_floor` reported, since `d|V|/dV` is undefined at 0 |
| T8 | **Momentum.** The force path is unchanged, so `\|mean(F)\|/RMS(F)` must be unmoved from baseline |
| T9 | **Cost.** Measured deposit time and peak memory versus CIC, at every `n_q`. The deposit is currently a small share of total; confirm `n_q=8` does not invert that |
| T10 | **The accuracy result.** Full dynamical run, whole box, real-phase Quijote, `n_q` and `res_pm` swept, `P(k)` and `r(k)` k-resolved to Nyquist, band summaries at `k <= 0.1/0.3/0.5/1.0` with `max\|P_ratio-1\|` **and** the `k` where it occurs |
| T11 | **Cross-check on Abacus** at the best config. Two independent external references, or the result is not portable |

## T.7 Expected cost

The deposit currently costs `~3 s` of a 592 s run (~0.5%). At `n_q=8` that becomes `~150 s` at
`res_pm=1024` — **which would make the deposit the dominant cost and defeat the purpose.** So:

- Sweep `n_q` and take the smallest that delivers. `n_q=1` (6x, ~18 s) is likely enough to move the
  shot-noise floor by the factor that matters.
- **The gain is meant to be spent on a coarser mesh.** At `res_pm=512` the field solve is 72 s
  baseline, so even `n_q=4` (~72 s deposit) roughly doubles a much smaller number. Report the total,
  not the deposit in isolation.
- The deposit cost scales with **particle count**, not mesh, so it is resolution-independent in
  absolute terms — the same structure the short-range stencil showed (~400 s fixed overhead). That
  is precisely why it must be paired with a `res_pm` reduction to be worth anything.

---

## 3. Ordering, and the decision points

1. **F.2** — confirm the roofline gap is traffic. If not, F.3 will not deliver; stop and say so.
2. **F.3(a)/(b)** — fusion. Gates F1-F6. Expect 592 s -> ~200-245 s.
3. **T.5/G2** — the decisive tessellation measurement, from cached data. Hours.
4. **Decision point.** If G2 shows (512, tessellation) >= (1024, CIC): move production to
   `res_pm=512`, and with F.3 the run is ~12-20 s. Target met, and neither Chebyshev nor temporal
   blocking is needed. If G2 fails, continue F.5 and F.3(c) at `res_pm=1024`.
5. **T.6** gates, then T10/T11.
6. **F.5** (Chebyshev, predictor re-measurement) and **F.3(c)** (temporal blocking) as needed.

## 4. Standing rules that apply

Aggregate before ratioing, never per-mode-then-max. Never compare `P(k)` between fields of
different particle resolution on a shared analysis mesh. Report `max|P_ratio-1|` with the `k` at
which it occurs, not band means alone. Specify all `k` thresholds as fractions of `k_Nyq`. A
calibrated table must carry its own axis and units convention explicitly and the consumer must
assert it. Diff the base case first when a promotion check surprises you.

## 5. Reporting

F.2's measured bytes/substep against the 17.2 GB minimum; F.5's ms/substep and effective GB/s;
G1's inverted-tet fractions versus coarsening; G2's `P(k)`/`r(k)` table across `(res_pm, n_q)` with
the measured `P_shot` floor per `n_q`; T.3's stretched-tet tail (mass fraction in tets exceeding a
mesh cell) as the honest ceiling; T10's full sweep; and the total-cost comparison at the chosen
config against the 592 s baseline.

State up front what would falsify the Track T premise: if tessellation at fixed `res_pm` does *not*
improve `P(k)` near Nyquist, then shot noise was not what limited the mesh-resolution plateau, and
the mechanism assumed throughout this brief is wrong.
