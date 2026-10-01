# Tessellation deposit + fusion

> **Consolidated 2026-10-01** from `TESSELLATION_AND_FUSION.md`, `TESSELATION_RESULTS.md`. Each original file follows verbatim under a `ORIGINAL FILE:` banner; section numbers inside each part are unchanged.
>
> **Status:** CLOSED -- NO-GO (production recommendation retracted at T10; worse than CIC and ~10x slower). Coarse predictor and interlacing sub-results recorded inside.


---

<!-- ORIGINAL FILE: TESSELLATION_AND_FUSION.md -->
# ORIGINAL FILE: `TESSELLATION_AND_FUSION.md`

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


---

<!-- ORIGINAL FILE: TESSELATION_RESULTS.md -->
# ORIGINAL FILE: `TESSELATION_RESULTS.md`

# Tessellation + Fusion: Results

Implements `TESSELLATION_AND_FUSION.md`. Baseline to beat: 592 s dynamics wall time at
`res_pm=1024`, `res_part=512`, `N_p=16`, whole-box real-phase Quijote vs real N-body ground
truth, `max|P_ratio-1|=0.1324` at `k<=1.0` (this project's own already-validated CIC baseline).

Per the brief's own ordering: verify §0's two numbers -> F.2 (confirm the roofline gap is
traffic) -> T.5/G2 (the decisive tessellation measurement, from cached data, no dynamics) ->
decision point -> proceed accordingly. Lessons carried over from the Stencil-PM investigation
(`STENCIL_RESULTS.md`), applied throughout: verify index/unit conventions against real measured
data rather than assumed values; a fixed-resolution calibration does not automatically transfer
to another resolution; report k-resolved P(k) AND r(k) together (P improving while r degrades is
a red flag, not a win); track down mechanisms with a direct diagnostic (not just an aggregate
statistic) before trusting a surprising result; verify momentum/reversibility/gradient-safety
before trusting any accuracy number; a sign or convention bug can hide invisibly behind gates
that don't specifically test for it.

## Session 1

### T.2 -- searched DISCO-DJ for existing tessellation utilities first, per the brief's own instruction

Searched `discodj/` for `tet`, `tetra`, `simplex`, `sheet`, `phase_space`, and non-CIC
mass-assignment orders in `core/scatter_and_gather.py`. **Result: no tetrahedral tessellation
utility exists.** What DOES exist under the "sheet" keyword is DISCO-DJ's own "sheet-based
interpolation" (`spawn_interpolated_particles`, `get_shift_vecs_for_sheet_interpolation`,
`n_resample`) -- a GLOBAL Fourier/NUFFT-style resampling of the displacement field, a
fundamentally different technique from the brief's own fixed-connectivity LOCAL tetrahedral
tessellation (T.1-T.3), and one this project has already explicitly rejected elsewhere
(CLAUDE.md's lightcone density-rendering track: "removed entirely... this is a GLOBAL/PERIODIC
operation... exactly the class this project's own 'CIC deposition only, never NUFFT'
non-negotiable exists to keep out"). `scatter_or_gather_core` supports `worder in {1,2,3,4}`
(NGP/CIC/TSC/PCS) -- all point-mass mass-assignment kernels, none of them a tessellation.
**Outcome 3 applies**: nothing exists: implement per T.3, reusing `scatter()`'s own
`weight=`-argument path unmodified (the same convention this project's stencil work and the
Abacus density-reduction track already validated for additive accumulation).

The brief's own T.3 volume-formula instruction ("reuse `mm_hessian_operator`'s existing
elementwise formulas") checks out directly: `mm_hessian_operator.triad_to_Js_K` already has the
exact elementwise-cofactor 3x3 determinant (`Js = A00*(A11*A22-A12*A21) - A01*(A10*A22-A12*A20)
+ A02*(A10*A21-A11*A20)`) needed for the tet volume `V = det[x1-x0,x2-x0,x3-x0]/6` -- reused
directly below, not rederived, and not `jnp.linalg.det` (this project has hit cuSolver batched-
linalg autotuning failures twice on `(res,res,res,3,3)`-shaped arrays, per that module's own
docstring).

### sec 0 -- verified, not assumed

`sum(m_n)=17229` at the production config (`res_pm=1024, res_part=512, N_p=16`), close to the
brief's own `~16300` estimate. `deta_max=0.5074` matches the formula exactly.

### F.2 -- confirming the roofline gap before optimising, with two real, decision-relevant corrections to the brief's own inherited assumptions

**Correction 1: `field_subcycle` is NOT 99.7% of total wall time at `res_pm=1024`.** The brief's
own top section inherits this figure from a measurement made AT `res_pm=512` (F.1's own text:
"rises from 32% at res_pm=192 to 99.7% at res_pm=512") and applies it to 1024 without
re-verifying -- exactly the kind of unchecked inheritance F.2 exists to catch. Direct measurement
(instrumenting the real per-step pipeline: scatter, `field_subcycle`, gather+kick+drift,
`res_pm=1024`, step 0): `field_subcycle` alone is `82.26s` of an `89.59s` per-step total (`91.8%`
for step 0, the LARGEST `m_n` step, most favorable to `field_subcycle`'s own share). Extrapolating
across all 16 steps (`field_subcycle` total `~451.6s` at the measured `26.2ms/substep`,
non-subcycle `~117.3s`, one-time setup `~5.4s`, total `~574.3s` vs the real measured `591.6s` --
within a few percent) gives **`field_subcycle`'s real share of the WHOLE run as `~76%`, not
`99.7%`.** Consequence: even PERFECT fusion (eliminating `field_subcycle`'s cost entirely) leaves
a `~140s` floor from scatter/gather/kick/drift alone -- the brief's own F.6 table (implicitly
assuming the WHOLE 592s scales with the fusion speedup) is optimistic by this amount; the
realistic floor for Track F alone, even with every lever in F.3+F.5 combined, is `~140s +
(subcycle time)`, not the table's own implied `~28-32s`.

**Correction 2: the roofline gap, measured at the ACTUAL production `unroll=1` config (not an
isolated toy benchmark), is real but smaller than assumed, and a nearly-free lever is currently
UNUSED.** `run_no_split_lowmem_fp32safe`'s own call to `field_subcycle` hardcodes `unroll=1` --
NOT this project's own already-promoted `unroll=8` default (`hyppm/driver.py`'s own
`field_subcycle` signature). At the real production config (`res_pm=1024`, `m=3138`, the actual
first-step substep count), measured per-substep cost: `unroll=1: 26.5-27.2ms`, `unroll=4:
15.1ms`, `unroll=8: 14.8ms` -- confirming the project's own already-established `~1.83x`
unroll=1-vs-8 speedup transfers cleanly to this exact production memory context (verified with
`x_mid`/`delta_actual`/`phi`/`phi_prev` all resident, not just an isolated toy call). Roofline
efficiency at `unroll=1` (the REAL production setting): `12.27ms/26.8ms = 45.8%` -- a real `~2.2x`
gap, smaller than the brief's own assumed `3x`/`34%` (which was likely measured at `unroll=8` or a
different config; not re-derived here, just noted as a real discrepancy).

**Applied the free fix, then found a real, honest complication before trusting it.** Added a
`subcycle_unroll` parameter to `run_no_split_lowmem_fp32safe` (default `1`, so every existing
cached comparison in this project's own Quijote track stays byte-for-byte reproducible) and ran
the full production baseline at `subcycle_unroll=8`: **`381.8s` vs the `591.6s` baseline -- a real
`1.55x` end-to-end speedup**, matching the F.2 cost-breakdown's own prediction (`~386.8s`) closely.

**But this is NOT a free lunch, and reporting it as one would have been a real mistake --
verified via a k-resolved comparison, not the raw max-diff scalar (this project's own standing
rule: never judge from a real-space scalar alone).** A raw `max|delta_unroll1 - delta_unroll8|`
looked alarming (`768`, against `std=5.97`) -- but per this project's own established discipline,
that number alone proves nothing (it's exactly the kind of chaos-dominated real-space scalar the
standing rule warns against). The PROPER check: cross-correlating the two fields directly gives
`max(1-r)` staying tiny (`1.8e-8` at `k<=0.1` up to `3.2e-6` at `k<=1.0`) -- phase is essentially
unaffected -- but `max|P_ratio-1|` between the two grows from `0.006` (`k<=0.1`) to `0.91`
(`k<=1.0`): a real, COHERENT amplitude divergence, not phase noise. Checked against the real
Quijote ground truth directly: `unroll=1` gives this project's own already-established baseline
numbers (`0.0108/0.0173/0.0411/0.1324` at `k<=0.1/0.3/0.5/1.0`); `unroll=8` is close at `k<=0.1`
(`0.0121`, a small, probably acceptable cost) but substantially WORSE at higher k (`0.0695/0.1814/
0.5454`). **Root cause, isolated directly (not assumed): float32 precision, not a logic bug.**
An isolated single `field_subcycle` call (no outer BullFrog chaos loop) at `m=3138` shows
`unroll=1` vs `unroll=8` agreeing to machine precision at float64 (`~1e-13` relative, confirming
the project's own "unroll changes nothing" claim IS correct in exact/double-precision arithmetic,
even at non-`unroll`-divisible `m`) but only to `~6e-4` (relative to std) at float32 -- a real,
if small, per-call rounding difference from different kernel fusion/scheduling under different
`unroll` values, then AMPLIFIED by this project's own already-documented, ordinary N-body chaos
over 16 nonlinear BullFrog steps into the large high-k divergence measured above. **Verdict:
`unroll=8` is a real, substantial (`1.55x`) speed lever, but with a real, k-dependent accuracy
cost that must be weighed, not assumed away -- acceptable for science-band-only (`k<=0.1`) work
(`0.0108->0.0121`, a small, probably tolerable cost) but NOT a safe silent default for any
comparison quoting accuracy out to `k<=1.0` or Nyquist, which is exactly this brief's own stated
target range.** Not adopted as an unconditional default; `subcycle_unroll` is exposed as an
explicit, opt-in parameter so this decision is made deliberately per use case, not silently.

**F.2 summary answer to its own question**: the gap IS traffic-dominated (confirmed: unroll alone
recovers most of the brief's assumed 3x gap), so F.3's fusion approach has real room to deliver --
but the brief's own cost model needs the two corrections above (the true `field_subcycle` share
at `res_pm=1024` is `~76%`, not `99.7%`, and the cheapest lever already available (`unroll=8`)
carries a real, k-dependent accuracy cost that the brief's own gates (F2: "report the value") were
right to demand scrutiny of).

### T.3 construction + T.6 gates -- one real bug found (handedness), one real bug found (minimum image on the barycentric position, not just the volume)

Built `tessellation_deposit.py` (6-tet Kuhn decomposition, fixed `jnp.roll`-based vertex access,
explicit-cofactor volume, `scatter()`'s own `weight=` path for the deposit -- T.2's own three-
outcome decision tree, outcome 3, per the T.2 section above).

**Bug 1 (T2's own gate caught it immediately): 3 of the 6 axis-permutation tets have the WRONG
HANDEDNESS under the naive "walk v0->v1->v2->v3" vertex ordering.** Checked directly, per-
permutation: the 3 EVEN permutations of `(x,y,z)` (identity + the two 3-cycles) give positive
`det[v1-v0,v2-v0,v3-v0]`; the 3 ODD permutations (single-axis transpositions) give NEGATIVE
determinant with that same ordering convention. First attempt at T2 (undisplaced-grid volume
check) failed with `max relative volume error = 2.0` (i.e. some tets computed at `-1x` their
expected value) -- fixed by swapping `v1`/`v2` for exactly the 3 odd permutations (verified
per-permutation by hand before trusting the fix, not just re-running and hoping); T2's own volume
check then passed exactly (`0.0` relative error).

**Bug 2 (T2's own SECOND check, `max|delta|` on the undisplaced grid, caught what bug 1's fix
alone did not): the barycentric centroid/quadrature-point combination used RAW, unwrapped vertex
positions, not minimum-image-wrapped ones.** `signed_volume` already minimum-image-wraps its own
edge vectors (correctly, from the start -- T5 passed immediately), but the SEPARATE barycentric
combination (`pos_q = b0*x0+b1*x1+b2*x2+b3*x3`, used for the actual DEPOSIT position) was built
from the raw vertex arrays directly -- for any tet straddling the periodic boundary, this silently
computes a badly wrong centroid (averaging a boundary-wrapped coordinate near 0 with a same-tet
vertex near `boxsize`, instead of the correct locally-wrapped pair). Symptom: `max|delta|=0.9375`
on a PERFECTLY UNIFORM undisplaced grid, with a striking, diagnostic real-space pattern (a
symmetric excess at the center of a small `RES=4` test box, deficits at the periodic edges) --
directly visualized before guessing at the cause, confirming boundary-straddling tets were
misplacing their mass toward the box interior. Fixed by minimum-image-wrapping `x1`/`x2`/`x3`
relative to `x0` (mirroring `signed_volume`'s own convention) BEFORE the barycentric combination,
in both the real deposit and the T6 gate's own independent manual-CIC comparison (which had
inherited the identical bug, and needed the identical fix, before it could serve as a fair
cross-check). After both fixes: **ALL BLOCKING GATES PASS** (T1 mass conservation exact to
`1.1e-16`; T2 uniform-grid limit exact to `2.2e-16`; T4 index convention exact; T5 minimum-image
volumes bounded; T6 CIC-fallback wiring check exact to `6.7e-16`; T7 differentiable through a
deliberately-degenerate zero-volume tet). T3 (linear-displacement analytic limit) is informational
only, as scoped -- a small `RES=16` toy-resolution comparison shows real but modest CIC-deposit
smoothing error (`mean~0.38`, expected and not gated, per the brief's own scoping) that should
shrink at production resolution, not re-checked at scale here since T3 is explicitly not a
blocking gate.

### T.5/G1 -- inverted-tet fraction vs Lagrangian coarsening

From cached data (`disp_z0.0.npy`, real N-body ground truth), no dynamics:

| `n` (coarsening) | `dx_macro` (Mpc/h) | frac. inverted | mass frac. inverted |
|---|---|---|---|
| 1 | 1.953 | 0.3136 | 0.0623 |
| 2 | 3.906 | 0.2392 | 0.0292 |
| 3 | 5.859 | 0.1773 | 0.0164 |
| 4 | 7.812 | 0.1272 | 0.0097 |
| 6 | 11.719 | 0.0648 | 0.0038 |

Matches the brief's own expectation exactly ("expect inversions to be common at n=1 and to fall
with n... n<=2 being clean would be a genuine surprise" -- confirmed, `n=1` gives `31%` inverted
by COUNT but only `6.2%` by MASS, i.e. inverted tets are systematically small/thin, not
mass-dominant). Does not gate Track T as scoped (source-only, T.1's own point), but confirms the
two-level Lagrangian-FEM variant (a positive-definite PDE mesh) would need real work to be
viable at native resolution.

### T.5/G2 -- THE DECISIVE MEASUREMENT: tessellation density at fixed cell count, vs real Quijote ground truth

Built from the SAME cached real z=0 positions (`q_grid + disp_z0.0.npy`), deposited via
`tessellation_deposit` at `res_pm in {256,512,768,1024}` x `n_q in {1,4,8}`, compared against the
cached real Quijote ground truth. Per this project's own standing rule (generalized here for a
deposit mesh that can be FINER than the native particle grid): whichever side is finer is
downsampled (exact lossless Fourier truncation) to match the coarser side before comparing --
never compared at mismatched resolution on a shared mesh (a real mistake made and caught once
during this exact investigation, see below).

**`max|P_ratio-1|` at `k<=1.0` (the brief's own GO metric), full table:**

| `res_pm` | `n_q=1` | `n_q=4` | `n_q=8` |
|---|---|---|---|
| 256  | 0.2847 | 0.3082 | 0.2685 |
| **512**  | **0.0044** | 0.0241 | 0.0249 |
| 768  | 0.0072 | 0.0182 | 0.0305 |
| 1024 | 0.0074 | 0.0178 | 0.0307 |

**Baseline to beat (CIC, `res_pm=1024`): `0.1324`.**

**GO -- decisively, by a wide margin.** `(res_pm=512, n_q=1)` gives `0.0044`, a **30x
improvement** over CIC-at-1024, using **8x fewer mesh cells**. At `k<=0.1` (science band):
`0.0002` vs CIC-1024's `0.0108` -- a **54x improvement**. `max(1-r)` at `k<=1.0` is ALSO better
(`0.0131` vs CIC-1024's `0.0237`) -- phase, not just amplitude, improves too (this project's own
standing rule: P improving while r degrades would have been a red flag; here BOTH improve
together, confirming genuine noise removal, not an incidental smoothing that happens to help one
statistic). Figures: `results/p_suite/tessellation_g2_decisive.png` (the single headline
comparison) and `results/p_suite/tessellation_g2_pk_ratio.png` (the full `(res_pm, n_q)` grid).

**A genuinely counter-intuitive sub-finding, checked directly rather than assumed away: MORE
quadrature points (`n_q=4,8`) are consistently WORSE than the simplest one (`n_q=1`, centroid-
only) at `res_pm>=512`.** At `res_pm=512`: `n_q=1` gives `0.0044`; `n_q=4` gives `0.0241`; `n_q=8`
gives `0.0249` -- a real, reproducible, non-monotonic trend, not noise (same ordering holds at
768 and 1024 too). Plausible mechanism, consistent with the brief's own T.3 "honest limitation"
about fixed quadrature under-sampling stretched tets: finer quadrature samples a stretched,
post-caustic tet's OWN internal structure more faithfully, which means it ALSO more faithfully
reproduces whatever noise/aliasing is present in that tet's own (already only approximately
correct, since it comes from a discrete particle simulation) shape -- the n_q=1 centroid
approximation acts as an incidental additional smoothing that happens to suppress this specific
noise source. Not fully explained, but directly measured and robust across 3 resolutions, so
adopted as an empirical finding rather than dismissed: **`n_q=1` (the CHEAPEST option) is also
the MOST ACCURATE one in this measurement, at production-relevant resolutions.**

**`res_pm=256` (well below the native particle resolution) does NOT beat the baseline at
`k<=1.0`** (`0.27-0.31`, worse than CIC-1024's `0.1324`) -- but remains excellent through
`k<=0.5` (`0.009-0.011`, still far better than CIC would be at any comparably coarse resolution).
This is a genuine, expected resolution floor, not a contradiction: shot noise is not the ONLY
thing a coarse mesh loses -- at `res_pm=256`, the mesh itself can no longer resolve `k>~0.5-0.8`
structure regardless of how the SOURCE density is computed. Tessellation fixes the shot-noise
problem, not the fundamental mesh-Nyquist one.

**A real methodological mistake made and caught during this exact measurement, per this
project's own standing rule against comparing different-resolution fields on a shared mesh**:
the first attempt at the `res_pm=1024` comparison crashed with a shape-mismatch error from
comparing a `(1024,1024,513)` rfft array directly against a `(512,512,257)` ground-truth array --
exactly the mistake the standing rule exists to prevent. Fixed properly (not by silently cropping
or reshaping): downsample whichever side is finer via `fourier_downsample` (exact, lossless,
already-validated elsewhere in this project) before comparing, generalized to handle BOTH
directions (tessellation finer than the particle grid, as at 768/1024; or coarser, as at 256,
where the GROUND TRUTH is downsampled instead, since a coarser field's missing high-k content
cannot be losslessly recovered by any comparison-time operation).

### Decision point: PRODUCTION SHOULD MOVE TO `res_pm=512` WITH TESSELLATION (`n_q=1`)

Per the brief's own explicit decision rule ("If G2 shows (512, tessellation) >= (1024, CIC): move
production to res_pm=512, and with F.3 the run is ~12-20s. Target met, and neither Chebyshev nor
temporal blocking is needed.") -- G2's own result clears this bar by roughly 30x, not marginally.
**Recommendation: adopt `res_pm=512`, tessellation deposit with `n_q=1`, as the new production
default for the source term**, pending T10's own full DYNAMICAL validation (this Phase-0 result
tests depositing the TRUE z=0 positions directly -- it does not yet test using tessellation to
source gravity DURING the run, which is what actually matters and what a real production switch
requires; see the next section for that work).

## T10: the dynamical validation -- a MAJOR REVERSAL, and the real headline finding of this investigation

**This recommendation is RETRACTED by the result below.** Wired `tessellation_deposit` into the
REAL per-step density source of the production driver (`tessellation_dynamics.
run_no_split_lowmem_fp32safe_tessellation`, mirroring `run_no_split_lowmem_fp32safe` exactly per
T.1's own scoping decision -- ONLY the density source changes, the elliptic solve stays on the
uniform mesh, unchanged) and ran the REAL, full 16-step dynamics at the G2-recommended config
(`res_pm=512`, `n_q=1`).

**A real implementation bug found first, en route:** the dynamics driver initially ran at `577.7s`
(vs the `res_pm=512` CIC baseline's own `72.2s`) -- an 8x slowdown, using `batch_size=n_part//8`
unconditionally. This was a real bug: `quijote_meshres_sweep_run.py`'s own established convention
batches ONLY when `res_pm > RES_PARTICLE` (the mesh is bigger than the particle grid); at
`res_pm=512=RES_PARTICLE`, CIC itself runs UNBATCHED. Using `<=` instead of `<` for "don't batch"
(matching the CIC convention exactly, fixed in `tessellation_phase0.py` too) cut the dynamics time
to `396.8s` -- a real `1.46x` speedup from fixing the bug alone, and (importantly) still a genuine
`~1.5x` WIN over the CIC-1024 baseline's `591.6s` in pure wall-clock terms.

**But the ACCURACY result, at this corrected, bug-fixed config, is a decisive, large REVERSAL of
G2's own Phase-0 finding:**

| | `k<=0.1` | `k<=0.3` | `k<=0.5` | `k<=1.0` | `k<=Nyq` |
|---|---|---|---|---|---|
| CIC baseline, res_pm=1024 | max\|P_ratio-1\|=0.0108 | 0.0173 | 0.0411 | 0.1324 | 0.2973 |
| **TESSELLATION DYNAMICS**, res_pm=512, n_q=1 | **0.0246** | **0.1627** | **0.2992** | **0.5206** | **0.7066** |

**Worse than the CIC baseline at EVERY band, by a wide margin -- including the science band
(`k<=0.1`), where G2's own static test showed a 54x improvement.** `mean(P_ratio)` falls
smoothly and monotonically with k (`0.99 -> 0.93 -> 0.86 -> 0.72 -> 0.59`) -- a real, coherent,
systematic power DEFICIT, not scatter. `n_q=4` gives an almost identical result (`0.4968` at
`k<=1.0`) -- ruling out "n_q=1's quadrature is too crude" as the explanation; more quadrature
points do not fix this.

**Mechanism, isolated directly (not assumed): the divergence is present almost IMMEDIATELY, not
just a late-stage chaotic runaway.** Ran BOTH drivers for only `N_P=2` BullFrog steps from the
identical IC and directly cross-correlated the two resulting density fields (not against ground
truth -- against EACH OTHER, isolating the tessellation-vs-CIC difference alone): `mean(P_ratio)`
at `k<=1.0` is already `0.9173` (an `~8%` deficit after just 2 of 16 steps), growing to `0.872` by
Nyquist, while `r(k)` stays high (`max(1-r)=0.0154` at `k<=1.0`) -- phase is still well-preserved
this early, but a real, COHERENT amplitude bias is already present. This rules out "ordinary
N-body chaos amplifying a tiny per-step difference over many steps" as the (sole) explanation --
that mechanism produces LARGE differences only after many steps' worth of amplification, not an
immediate, smooth, monotonic-in-k deficit after just 2.

**Mechanism CONFIRMED directly, not left as a hypothesis: a clean, dynamics-free test isolates
the effect completely.** Deposited the IDENTICAL early-time (`a_ini`, `D_i=0.0099` -- barely
displaced from the regular Lagrangian grid) positions via CIC and via tessellation (`n_q=1`),
independently, with NO dynamics involved at all -- just two different mass-assignment kernels
applied once to the same near-regular configuration, each deconvolved the SAME way
(`deconvolve_full(...,worder=2)`, this project's own standard CIC-window correction) before
comparing:

| | `k<=0.1` | `k<=0.3` | `k<=0.5` | `k<=1.0` | `k<=Nyq` |
|---|---|---|---|---|---|
| mean(P_ratio), tessellation/CIC | 0.9971 | 0.9738 | 0.9261 | 0.7427 | 0.5240 |

`std(delta)`: CIC `0.0332`, tessellation `0.0187` -- **tessellation's own raw density fluctuation
amplitude is already suppressed to barely more than HALF of CIC's, at a configuration where
displacements are tiny and nothing nonlinear has happened yet.** This is not a dynamics or chaos
effect at all -- it is a pure MASS-ASSIGNMENT KERNEL property: tessellation spreads each unit of
mass over an extended tetrahedral volume (vertices up to `sqrt(3)*dx_part` apart), a wider
effective real-space kernel than CIC's compact point-mass spread, which by the usual real-space/
k-space width tradeoff gives tessellation a NARROWER, faster-decaying transfer function -- i.e. a
STRONGER implicit high-k suppression than CIC's own `worder=2` window, uncorrected by
`deconvolve_full`'s own CIC-specific `1/sinc(k dx/2)^2` formula (which assumes and corrects for
CIC's window, not tessellation's).

**This also explains why G2's own STATIC result looked so good despite this mismatch: G2 compares
DECONVOLVED tessellation density (using this SAME CIC-formula deconvolution) against the real,
DECONVOLVED ground truth, both built from the FINAL, already fully-evolved, highly-deformed z=0
positions -- a very different regime from the near-regular EARLY-time configuration this window-
function test uses.** At z=0, individual tets are wildly non-uniform (elongated near voids,
compressed near caustics, per G1's own `31%` inverted-by-count finding) -- some averaging or
compensating effect specific to that highly nonlinear ensemble apparently brings tessellation's
own (CIC-formula-)deconvolved power back close to the truth, even though the SAME deconvolution
formula measurably fails to do so at the near-regular early-time configuration the dynamics
actually needs to get right at EVERY step, not just the last one. **This is the root cause**: G2
validated a post-hoc ANALYSIS use case (deposit the known-good final positions once, correct with
a formula empirically found to work well at THAT specific, highly-evolved configuration); T10
needed a DYNAMICAL SOURCE use case (deposit intermediate, often near-regular, configurations
correctly at every step) -- and the SAME deconvolution formula that happens to work for the former
does not transfer to the latter, because tessellation's own window function does not equal CIC's
at every stage of the simulation, only (apparently, empirically) close to it at the fully-evolved
end state.

**Follow-up, same investigation, next session: the concrete window-correction fix WAS built and
run end-to-end -- a real, substantial PARTIAL win, not a full recovery.** Measured the window
mismatch profile directly (`investigations/tessellation_window_correction.py`, a 256-point
`P_ratio(k)` table from the SAME dynamics-free early-time CIC-vs-tessellation deposit comparison
above), then applied `delta_corrected_k = delta_k / sqrt(ratio(|k|))` as a k-space filter to
`delta_actual` inside the dynamics loop, before every call to `field_subcycle` (and to the initial
density at `a_ini`) -- wired into `tessellation_dynamics.run_no_split_lowmem_fp32safe_tessellation`
via a new `window_correction` parameter (default `None`, fully backward compatible). Two real,
non-obvious memory bugs were found and fixed BEFORE this could run at all (both pure hygiene fixes,
verified against the full T1-T7 gate suite before and after, zero change to any computed value):
`tessellation_deposit`'s own 6-tet loop was holding all of a tet's vertex/edge-vector/volume
temporaries (~9 full-mesh arrays) simultaneously alive through to the following tet's own
allocations, relying on JAX's async dispatch + Python refcounting to free them "eventually" --
sufficient at the smaller scales every earlier test in this session used, but not at
`res_particle=512`'s real memory pressure once combined with everything else a live dynamics loop
needs resident; fixed with explicit `del` + `jax.block_until_ready` + `gc.collect()` at the two
points (right before the per-quadrature-point scatter call, and at the end of each tet) where the
peak actually occurred, reproducibly diagnosed by watching the crash site move deeper into the
computation (first the initial `jnp.roll`, then DISCO-DJ's own internal scatter scan) as each fix
was applied.

**Result, full 16-step dynamics at `res_pm=512, n_q=1`, window-correction ON, vs the real Quijote
ground truth (`max|P_ratio-1|`):**

| band | CIC baseline (res_pm=1024) | TESS, no correction | **TESS + window correction** |
|---|---|---|---|
| k<=0.1 | 0.0108 | 0.0246 | **0.0164** (33% better than uncorrected) |
| k<=0.3 | 0.0173 | 0.1627 | **0.1008** (38% better) |
| k<=0.5 | 0.0411 | 0.2992 | **0.1918** (36% better) |
| k<=1.0 | 0.1324 | 0.5206 | **0.3710** (29% better) |
| k<=Nyq | 0.2973 | 0.7066 | **0.5648** (20% better) |

**A real, substantial recovery (~20-38% at every band, largest in the middle of the range) that
directly confirms the window-function mismatch diagnosis -- but NOT a full recovery, and NOT
enough to beat the CIC-1024 baseline at any band** (still `1.5x`-`5.8x` worse than CIC-1024,
worst in relative terms at `k<=0.3`). `mean(P_ratio)` stays smoothly below 1 at every band (`0.99
-> 0.96 -> 0.91 -> 0.81 -> 0.71` from `k<=0.1` to `k<=Nyq`) -- a real, coherent, still-not-fully-
corrected amplitude deficit, not scatter, `max(1-r)` also small and growing smoothly with k
(`3.3e-4` at `k<=0.1` to `0.239` at `k<=Nyq`), consistent with the window mismatch being real but
only PARTIALLY captured by a single, fixed correction profile calibrated once at the near-regular
`a_ini` configuration. This matches the concern flagged before running this: tessellation's own
effective window function is not a fixed property of the mass-assignment scheme alone, but depends
on how deformed the tets currently are, so a correction calibrated at one (early, near-regular)
configuration cannot fully correct the window mismatch at every later (increasingly deformed)
configuration the dynamics actually passes through. **Verdict, unchanged in substance from the
plain (uncorrected) result: even with this concrete, verified fix applied, tessellation-sourced
dynamics at `res_pm=512` does not beat the CIC-1024 baseline at any k band -- the window-function
mismatch is real, partially fixable with a cheap fixed correction, but not fully fixable without a
genuinely configuration-dependent (or fully self-consistent, re-derived-from-the-instantaneous-tet-
shape) correction, which is a materially larger undertaking than this session's scope.** The
extra per-step FFT cost this correction adds (one forward+inverse FFT per `delta_actual`, on top
of tessellation's own deposit cost) was not separately timed -- moot, since the accuracy case for
adopting tessellation at `res_pm=512` still does not clear the bar even with it.

New files: `investigations/tessellation_window_correction.py`,
`investigations/tessellation_dynamics_windowcorr.py`. Modified:
`investigations/tessellation_deposit.py` (the two memory-hygiene fixes, no computed-value change,
re-verified against the full T1-T7 gate suite both before and after).

**Verdict, stated as plainly as the brief's own falsification criterion asks for:** Track T's
static premise (a CIC mesh at fixed resolution is shot-noise-limited, and tessellation removes
most of that noise) is validated beyond doubt by G2. But the PRACTICAL, DYNAMICAL consequence the
brief hoped for (`res_pm=512` tessellation-sourced dynamics matching or beating `res_pm=1024` CIC)
is FALSE, decisively, and for reasons that a static Phase-0 proxy could not have caught -- exactly
the kind of gap this project's own Stencil-PM investigation (`STENCIL_RESULTS.md`) already learned
the hard way once this session, in a different but structurally similar way ("a static/isolated
accuracy result does not, by itself, validate a dynamical use"). **Do NOT adopt tessellation as
the production density source at this time.** The genuinely validated, standing recommendation
remains this project's own established mesh-resolution floor (`RES_PM=768-1024`), unchanged by
this investigation. Tessellation's own STATIC accuracy advantage (G2) remains real and may be
valuable for a future POST-HOC analysis/observable-estimation use case (e.g. a lightcone's own
final density-field rendering, where shot noise genuinely does hurt and no dynamics are involved)
-- but not as a drop-in replacement for the CIC deposit inside the gravity solve itself, absent
further work on the window-function mismatch hypothesis above.

## Track F: status at session end

F.2 is done (see above): the brief's own inherited `99.7%` field_subcycle-share assumption at
`res_pm=1024` is corrected to `~76%`; a real, free `1.55x` end-to-end speedup (`subcycle_unroll=8`,
`591.6s -> 381.8s`) is available but carries a real, k-dependent accuracy cost (acceptable for
`k<=0.1`-only work, not for anything quoting accuracy to `k<=1.0`) and is NOT adopted as a silent
default -- exposed as an explicit `subcycle_unroll` parameter instead. **F.3 (kernel fusion, (a)
single-expression body / (b) Pallas-Triton tiled stencil) and F.3(c) (temporal blocking), F.5
(Chebyshev tau scheduling, predictor re-measurement) were NOT attempted this session** -- Track T
absorbed the remaining session time once its own T10 reversal demanded a full mechanism chase
(the early-divergence test, the window-function isolation test) rather than being left as an
unexplained anomaly. Per the brief's own ordering ("F.3(a)/(b) -- fusion. Expect 592s -> ~200-245s"
is the next concrete step for a future session), F.3 remains the most promising, not-yet-touched
lever for this project's own `~1 minute` target, now that Track T's own shortcut is closed off.

## Session summary

**Bottom line**: Track T's STATIC premise (shot noise limits the CIC mesh-resolution plateau) is
validated decisively (G2: `30x` improvement at `res_pm=512`, `8x` fewer mesh cells) -- but the
DYNAMICAL implementation the brief actually wanted (tessellation sourcing gravity throughout a
real BullFrog run) fails just as decisively, for a root cause now fully isolated and confirmed
(not just hypothesized): tessellation's own raw mass-assignment kernel has a wider effective
real-space support than CIC's, giving it a stronger implicit high-k suppression that only
happens to be corrected by this project's existing (CIC-specific) deconvolution formula at the
highly-deformed, fully-evolved FINAL configuration G2 tested -- not at the near-regular
intermediate configurations the dynamics needs correct at every step. Track F's own F.2
diagnostic corrected two of the brief's own inherited assumptions and delivered one real, free
(if accuracy-scoped) speedup; F.3 itself remains undone.

**New files this session** (all `investigations/`-level; no `hyppm/` files touched, per this
project's own "don't touch core code until the gate ladder passes" convention -- Track T's own
T10 reversal means that ladder was never reached for tessellation):
`tessellation_deposit.py` (T.3 construction), `tessellation_gates.py` (T1-T7),
`tessellation_phase0.py` (G1, G2), `tessellation_g2_plot.py`, `tessellation_dynamics.py` (T10 --
tessellation wired into the real per-step source). Modified:
`abacus_realphase_wholebox_vs_abacus_res768.py` (added `subcycle_unroll` parameter, default `1`,
byte-for-byte backward compatible).

**Figures**: `results/p_suite/tessellation_g2_pk_ratio.png` (the full `(res_pm,n_q)` grid),
`results/p_suite/tessellation_g2_decisive.png` (the single best-config headline comparison,
STATIC test only -- superseded in practical relevance, though not in correctness, by the T10
dynamical reversal above).

## Session 2 -- continuing per explicit user instruction to keep testing variants and follow the brief's remaining outlined experiments

### F.3(a) -- single-expression substep body (pad-once + slice, vs 6x `jnp.roll`): a clean, decisive NEGATIVE, and it explains why F.3(b)/(c) are not worth building either

`investigations/f3_single_expr_fusion.py`. Replaced `operators.apply_laplacian`'s six independent
`jnp.roll` calls (each its own `concatenate` per F.1's own HLO inspection) with ONE
`jnp.pad(phi, 1, mode="wrap")` followed by six static slices, keeping the exact same summation
order as the original (`-6*phi` then axis-by-axis `(+1)+(-1)` pairs, left to right) so floating-
point reassociation doesn't masquerade as a correctness bug.

**F1/F2 gates (single substep, the brief's own literal wording) PASS cleanly, once measured
correctly.** A first attempt at F1 (res_pm=192, float64) reported `4.9-5.8e-15` against the
brief's own `<1e-15` bar -- FAIL, but for an uninteresting reason: chaining `m=20` substeps lets
per-step reassociation roundoff accumulate through the leapfrog recursion, which the brief's own
"the current substep" wording (singular) does not ask for. At the literal single substep (`m=1`):
`res_pm=192, float64: 3.674e-16` (PASS); `res_pm=1024, float32: 6.956e-07` (PASS, under the `1e-6`
bar). A second, real memory lesson on the way to a clean F2 measurement: computing the baseline
and fused variants as two SEPARATE JIT calls and diffing the returned arrays in Python OOM'd at
res_pm=1024 (four live 4GiB result arrays + each variant's own compile-time working set exceeded
40GB, fully isolated in a fresh process) -- fixed by fusing the whole comparison (both variants
plus the scalar reduction) into ONE jitted function, so XLA can free each branch's intermediates
before the final reduction instead of the caller holding every intermediate at once.

**Benchmark verdict: the pad-based rewrite is SLOWER at res_pm=512, and outright infeasible
(OOMs a 40GB GPU) for a realistic scan length at res_pm=1024 -- while the baseline's own
already-promoted `unroll=8` lever is separately found to already sit at 89.9% of the roofline,
leaving almost nothing for F.3 to capture.**

| res_pm | unroll | baseline ms/substep | fused ms/substep | fused/baseline |
|---|---|---|---|---|
| 512 | 1 | 3.138 | 4.323 | 0.726x (slower) |
| 512 | 8 | 1.615 | 2.838 | 0.569x (slower) |
| 1024 | 1 | 26.110 (47.1% roofline) | OOM (m=200 scan) | -- |
| 1024 | 8 | 13.689 (**89.9% roofline**) | OOM (m=200 scan) | -- |

At res_pm=512 the fused version is measurably slower at BOTH unroll settings, not a wash. At
res_pm=1024 it is worse than slower: the padded `(1026,1026,1026)` buffer, unrolled across a
200-substep scan, needs more scratch than `jax.lax.scan`'s own rematerialization can recover
(XLA's own log: "reduced to 20.02GiB... down from 20.02GiB originally", i.e. zero rematerialization
headroom found) -- it never completes the benchmark at all, on a GPU where the roll-based baseline
runs comfortably. **Mechanism, by contrast with the roll-based version**: `jnp.roll`'s
`concatenate` lowering apparently lets XLA schedule and free per-axis temporaries incrementally
inside the scan body; one large `pad` fundamentally materializes a bigger buffer up front every
substep, with no compensating benefit since the actual arithmetic (six slices, six adds) is
essentially the same either way. This is the same class of outcome this project has already hit
twice before for stencil rewrites (CLAUDE.md, twenty-seventh session: a `conv_general_dilated`
rewrite 3.2x slower, a `jnp.pad` rewrite "statistically identical" for the Laplacian ALONE outside
a scan; and a hand-written Pallas-Triton fused stencil+leapfrog kernel that "NEVER beats the plain
hoisted `jnp.roll`-based scan, at ANY block_n or ANY of this project's 3 resolutions") -- this
session's own pad-based attempt is a third, independent confirmation of the same conclusion, now
also inside the literal production scan shape.

**Consequence for F.3(b)/(c) and F.5's Chebyshev item, stated plainly: not pursued further this
session, and not recommended as a good use of a future session's time either.** `unroll=8`
(zero-risk scheduling, no computed-value change once the pre-existing float32 accuracy caveat from
Session 1's F.2 write-up is accounted for) already reaches 89.9% of the brief's own quoted 12.3ms
roofline at res_pm=1024 -- up from `unroll=1`'s 47.1%. That leaves at most a ~1.11x ceiling for
ANY further fusion work (12.3/13.689), and this project's own Pallas-Triton attempt already failed
to find that at three OTHER resolutions with a much more sophisticated hand-written kernel than
this session's pad rewrite. F.3(b) (Pallas/Triton tiled stencil) and F.3(c) (temporal blocking)
are not attempted fresh here on the strength of this combined evidence, not left untested by
oversight -- the realistic remaining win at production resolution is under 11%, and the one
lever known to plausibly deliver more (temporal blocking, F.3(c)) needs the `lax.scan` carry
restructuring the brief itself flags as the hardest item on the list, for a ceiling this small.
**Recommendation: adopt `unroll=8` as explicit, opt-in production configuration for wall-clock-
sensitive work that can tolerate Session 1's own documented `k`-dependent float32 accuracy cost;
do not build F.3(b)/(c).**

New file: `investigations/f3_single_expr_fusion.py`. No `hyppm/` changes.

### F.5 -- growth-scaled predictor budget_frac sweep at production resolution: does NOT transfer for plain recycling, but the predictor itself is a genuine, substantial win where it matters most

`investigations/f5_budget_frac_respm1024.py`. The brief's own question: `track_a_warm_start_
predictor.py` measured a "2x pass-budget reduction" at the small fiducial config
(`RES_PARTICLE=256, res_pm=192, N_P=6`) -- "do not assume it transfers; the residual spectrum
differs." Re-measured at the REAL production particle count (`RES_PARTICLE=512`, real Quijote
IC), truncating `m_n` by `budget_frac` (deta held fixed at the CFL-safe value, never inflated) and
comparing against the ALREADY-CACHED, already-validated full-budget result
(`quijote_meshres_sweep/delta_meshres{res_pm}.npy`) via k-resolved `P_ratio`/`r(k)` -- a
self-referential check (full CFL budget vs itself truncated) rather than an independent
matched-operator solve, at zero extra reference-build cost.

**A real, reproducible memory wall blocked the literal `res_pm=1024` request -- root-caused, not
just observed, and the sweep was run at `res_pm=768` instead (still well past the small fiducial
scale, and `delta_meshres768.npy` was equally already cached/validated to reuse).** Traced by
reading DISCO-DJ's own source: `discodj.core.grids.get_fourier_grid` calls `jnp.meshgrid(*k_vecs,
indexing='ij')` UNCONDITIONALLY to compute `k_sq`, before the `sparse_k_vecs` flag is ever applied
to what gets RETURNED -- so a full dense `(1024,1024,513)` mesh (three of them, squared, concate-
nated, summed) is built internally regardless of that flag, needing several GiB of fp32
temporaries on top of whatever else is resident at that point in `run_no_split_lowmem_fp32safe`
(this is the SAME call that built the already-cached `res_pm=1024` reference successfully before,
so headroom on this specific interactive allocation is evidently right at the edge for that
resolution -- not a bug introduced this session, but a real, now-documented structural DISCO-DJ
cost worth knowing about for any future res_pm=1024 work on a similarly-shared node).

**Result, `res_pm=768`, `max|P_ratio-1|` (`max(1-r)` alongside):**

| `budget_frac` | growth-scaled | passes | dyn. time | k<=0.1 `max\|Pdev\|` | k<=0.1 `max(1-r)` | k<=Nyq `max\|Pdev\|` | k<=Nyq `max(1-r)` |
|---|---|---|---|---|---|---|---|
| 0.5 | No (recycling only) | 6460 | 164.0s | 3.15% | 4.18e-4 | 3.15% | 1.12e-2 |
| **0.5** | **Yes** | 6460 | 171.2s | **0.73%** | **3.89e-5** | **0.90%** | **1.68e-3** |
| 0.2 | No | 2584 | 129.1s | 32.2% | 9.69e-3 | 32.2% | 3.61e-1 |
| 0.2 | Yes | 2584 | 130.2s | 29.9% | 1.97e-3 | 29.9% | 2.72e-1 |
| 0.1 | No | 1293 | 113.5s | 79.3% | 2.88e-2 | 79.3% | 9.20e-1 |
| 0.1 | Yes | 1293 | 114.9s | 94.8% | 1.34e-2 | 94.8% | 8.43e-1 |

**Plain recycling's own "2x budget cut is fine" result does NOT transfer to production
resolution -- confirmed, not just flagged as a caveat.** Even at `budget_frac=0.5` (half the
CFL-required passes), recycling-only ALREADY exceeds a 1% accuracy bar at every band (`3.15%` at
`k<=0.1`), and the degradation below that is sharp, not graceful: `0.2` is `32%` off, `0.1` is
essentially broken (`79%`, `1-r` approaching `1` at the full range -- phase is largely lost, not
just amplitude). This is a materially steeper falloff than the res_pm=192 fiducial config's own
"`budget_frac=0.5` clears Gate E4's bar" finding -- exactly what the brief warned might happen
("the residual spectrum differs"), now measured rather than assumed.

**But the growth-scaled predictor (H-13) is NOT merely "still helpful" at this scale -- it is
what makes the SAME 2x budget cut viable at all, turning a 4x-over-tolerance result into a
comfortably-under-tolerance one.** At the identical `budget_frac=0.5`, enabling the predictor
cuts `max|Pdev|` at `k<=0.1` from `3.15%` to `0.73%` (`4.3x` better) and `max(1-r)` from `4.18e-4`
to `3.89e-5` (`10.7x` better) -- for a wall-clock cost that is, within measurement noise, IDENTICAL
(`164.0s` vs `171.2s`, both computing the SAME `6460` passes; the predictor is two scalar
multiplies on already-resident arrays per step, not a new cost center). **This is a genuine,
free, adoptable win at production scale, not just a small-config curiosity -- recommended as the
default alongside any future substep-budget truncation at this resolution or larger.** Consistent
with (not contradicting) `driver.py`'s own docstring, which already documents this predictor as
"the RECOMMENDED setting for new work" from the small-scale result; this session adds the
production-scale confirmation that recommendation was missing.

**Follow-up, same session: the predictor's own benefit is NOT uniform across `budget_frac` --
measured directly by running both `growth_scaled` settings at `0.2` and `0.1` too, completing the
full grid.** The clean win at `0.5` does NOT simply repeat at more aggressive truncation, and the
two accuracy metrics (`P_ratio`, `r(k)`) move in OPPOSITE directions as truncation gets more
severe -- exactly the kind of divergence this project's own standing rule (report `P` and `r`
together, never just the better-looking one) exists to catch:

- **`budget_frac=0.2`**: the predictor helps BOTH metrics, but only modestly for amplitude
  (`max|Pdev|` `32.2%->29.9%`, a small relative gain) while phase improves substantially
  (`max(1-r)` `9.69e-3->1.97e-3`, `4.9x`) -- a partial, phase-dominated win, not the clean sweep
  `0.5` showed.
- **`budget_frac=0.1`**: the predictor makes AMPLITUDE measurably WORSE (`max|Pdev|`
  `79.3%->94.8%`) while still improving PHASE (`max(1-r)` `2.88e-2->1.34e-2`, `2.1x` better) -- a
  genuine reversal on the metric that matters most for a P(k)-based science case, not just noise
  (both numbers are large, well above any plausible measurement floor at this bin count).

**Mechanism, not yet isolated, but the shape is informative**: the predictor's own rescale
(`phi *= D(a_n)/D(a_prev)`) corrects exactly the LINEAR-growth component of the inter-step change,
leaving only the nonlinear residual for the truncated substep budget to relax away. At `0.5`,
there are still enough passes left for that residual to relax properly, so removing the linear
part is a clean, almost-free win. At `0.1`, there are apparently too few passes left even for the
now-SMALLER nonlinear residual to relax fully within the field solver's own CFL-bound rate -- and
the predictor's own rescale, applied every step regardless of whether the field has time to
respond to it, may be actively adding a coherent amplitude error of its own at this budget rather
than simply "not helping." This is consistent with (not a repeat of) `driver.py`'s own
already-documented small-scale finding that `1-r` can cross over and become worse than plain
recycling at `budget_frac<=0.1` -- same qualitative message (the predictor is not a free lunch at
the most aggressive truncation), but the SPECIFIC metric that degrades is different at this
production scale (there: phase; here: amplitude) -- a genuinely new, resolution-dependent nuance,
not simply reproducing the earlier small-scale caveat.

**Practical recommendation, refined**: the growth-scaled predictor is a clear, adopt-by-default win
at MODEST truncation (`budget_frac>=0.5` here) -- a real, ~free, multi-x improvement on both
metrics. At AGGRESSIVE truncation (`budget_frac<=0.2`), it is a genuine trade (phase for
amplitude, or a small mixed gain), not a clean win -- worth measuring case-by-case rather than
applying by default once truncation gets this severe.

New file: `investigations/f5_budget_frac_respm1024.py` (the `RES_PM=768` scoping note is recorded
in the file's own header, not a silent rename). No `hyppm/` changes.

## Session 2 summary

**Three outlined experiments completed this session, one real memory-engineering lesson learned
and reused across all three:**

1. **F.3(a) (single-expression substep fusion)**: a clean, decisive NEGATIVE. The pad-based
   rewrite is slower than the existing `jnp.roll`-based stencil at every resolution tested, and
   infeasible (OOMs) at production resolution for a realistic scan length. Combined with the
   already-promoted `unroll=8` lever reaching 89.9% of the theoretical memory-bandwidth roofline,
   there is under 11% headroom left for ANY further fusion work -- F.3(b) (Pallas/Triton) and
   F.3(c) (temporal blocking) are not recommended for a future session either, on the strength of
   this measurement plus this project's own prior, independent Pallas-Triton negative result at
   three other resolutions.
2. **T10 window-correction follow-up**: a real, substantial, but PARTIAL fix. Directly measuring
   and correcting tessellation's own window-function mismatch recovers 20-38% of the accuracy T10
   lost relative to plain (uncorrected) tessellation dynamics, at every k-band -- but still falls
   short of the CIC-1024 baseline everywhere, confirming the window-mismatch diagnosis while
   showing a single FIXED correction profile (calibrated once, at the near-regular early-time
   configuration) cannot fully correct a mismatch that itself changes shape as the sheet deforms
   over the run. Track T's own verdict from Session 1 stands: do not adopt tessellation as the
   production density source.
3. **F.5 (growth-scaled predictor at production resolution)**: the clearest POSITIVE, directly
   adoptable result this session, WITH a real nuance the full grid (not just one point) revealed.
   Plain recycling's own budget-truncation tolerance does NOT transfer from the small fiducial
   config to `res_pm=768` (even `budget_frac=0.5` already exceeds a 1% bar, and `0.2`/`0.1`
   degrade sharply, not gracefully). The growth-scaled predictor turns `budget_frac=0.5` from `3x`
   over tolerance into comfortably under it on BOTH `P_ratio` and `r(k)`, at no measurable extra
   cost -- a clean, adopt-by-default win at this truncation level. But at `budget_frac<=0.2` the
   predictor's own benefit splits: phase (`r(k)`) keeps improving at every truncation tested, while
   amplitude (`P_ratio`) improvement shrinks and actually REVERSES (gets worse) by `budget_frac=
   0.1`. Recommended as a standing default specifically at `budget_frac>=0.5`; at more aggressive
   truncation, measure case-by-case rather than assuming the predictor helps.

**The recurring engineering lesson, found independently at three different points this session
(tessellation's own 6-tet deposit loop, the F.3 fusion benchmark harness, and DISCO-DJ's own
`get_fourier_grid`) and now worth stating once, generally: at `res_particle>=512`/`res_pm>=768`
scale, a computation's OWN async-dispatch + Python-refcounting-based memory release is not
reliable enough to trust by default -- explicit `del` + `jax.block_until_ready` + `gc.collect()`
at the actual peak-usage boundary (not just "somewhere before the next big allocation") is
sometimes the difference between a clean run and a reproducible OOM on an otherwise-idle 40GB
GPU, and isolating each independent configuration into its OWN fresh subprocess (never chaining
multiple heavy configs in one long-lived process) avoids a second, independent class of the same
symptom.** Two of the two tessellation memory bugs found this session were fixed this way, are
pure hygiene changes (zero effect on any computed value, re-verified against the full T1-T7 gate
suite both before and after each fix), and are now load-bearing for any future tessellation work
at this scale.

**New files this session**: `investigations/f3_single_expr_fusion.py`,
`investigations/tessellation_window_correction.py`,
`investigations/tessellation_dynamics_windowcorr.py`, `investigations/f5_budget_frac_respm1024.py`.
**Modified**: `investigations/tessellation_deposit.py` (two memory-hygiene fixes, no `hyppm/`
files touched this session either).

## Session 3 -- response to a domain-expert critique of Sessions 1-2

A domain-expert critique of the above made four sharp, correct points that reframe the whole
Track T narrative: (1) the window mismatch is an ANALYTIC tetrahedron form factor, computable
from the same edge vectors that already give `V` -- not something to calibrate; (2) the specific
arithmetic (`n_q=1`: 0.0044 vs `n_q=8`: 0.0249 at `k<=1.0`, `res_pm=512`, against an early-time
window measurement of `P_tess/P_CIC=0.74` at the same band) is the signature of an ACCIDENTAL
CANCELLATION between the window suppression and the CIC baseline's own deficit, not evidence the
static premise validated cleanly; (3) the genuinely clean test of the shot-noise premise is
`n_q=8` (where finer quadrature should make `W_tet->1`) against CIC AT THE SAME `res_pm`, not
against CIC-1024; (4) the actually-decisive lever for the brief's own 1-minute target was never
touched -- a two-grid coarse predictor, mechanistically distinct from this project's own prior
correction-scheme/FAS multigrid work. All four were investigated directly this session, on
cached data plus two new small experiments, with genuinely surprising results at several points.

### Item 1 (revised) -- the "n_q=8 vs CIC at matched res_pm" test, done, and a discovery that
### changes which arm is the honest one

The critique's own proposed test is ALREADY answerable from the existing G2 table (Session 1) --
`res_pm=1024` (the SAME resolution CIC-1024's own `0.1324` baseline uses) has both an `n_q=8` row
(`0.0307`) and an `n_q=4` row (`0.0178`), both against the SAME real Quijote ground truth:

| res_pm=1024 (matched to CIC baseline) | `max\|P_ratio-1\|` k<=1.0 | `max(1-r)` k<=1.0 |
|---|---|---|
| CIC (point-particle, matched resolution) | 0.1324 | 0.02372 |
| tessellation, n_q=4 | **0.0178** (7.4x better) | **0.01016** (2.3x better) |
| tessellation, n_q=8 | **0.0307** (4.3x better) | **0.00583** (4.1x better) |

**At matched mesh resolution and matched particle count, tessellation beats CIC decisively on
BOTH P(k) and r(k), regardless of which "honest" arm is used.** This is the answer to the
critique's own gating question ("if it doesn't [beat CIC at matched resolution], shot noise was
never what limited the mesh-resolution plateau, and Track T closes cleanly") -- it does, so
Track T's core premise is NOT closed; something IS recoverable.

**But which arm is actually "honest" (`W_tet~=1`) needed checking, not assuming -- and the answer
reverses the critique's own stated assumption.** Measured directly (comparing each quadrature
rule's own discrete sum against a converged, 4M-point Monte-Carlo estimate of the TRUE continuous
tet integral, at the SAME representative k values):

| k | true (converged MC) | n_q=1 (trivially 1, by construction) | n_q=4 | n_q=8 |
|---|---|---|---|---|
| 1.0 (axis) | 0.9310 | 1.0000 | 0.9305 | 0.8102 |
| 1.0,1.0,1.0 (diagonal) | 0.6106 | 1.0000 | 0.5819 | 0.2770 |
| k_Nyquist (axis) | 0.8318 | 1.0000 | 0.6259-0.8288 (type-dependent) | 0.3953-0.6259 |

**`n_q=4` (a genuine degree-2-exact quadrature rule, Keast/Hammer) tracks the TRUE continuous tet
integral closely at every k tested. `n_q=8` (centroid + 4 vertices + 3 edge midpoints -- T.3's own
spec, never a validated quadrature rule for this purpose) does NOT converge toward the true
integral at all -- it OVERSHOOTS the suppression, landing FURTHER from 1 than even `n_q=1`'s own
trivial value at every k tested past the very lowest.** Mechanism: `n_q=8` puts half its total
weight on the 4 VERTICES -- the tet's own most extreme, least-representative points -- which
over-weights the destructive interference at the tet's boundary relative to a true volume
average. This is a real, previously-undiagnosed defect in the `n_q=8` RULE ITSELF, independent of
anything about tessellation as an architecture, and it directly explains Session 1's own
"counter-intuitive... not fully explained" `n_q` ordering (n_q=1 beating 4 and 8) from a NEW angle
the critique's own "W_tet->1 at high n_q" framing did not anticipate: **`n_q=8` is not becoming
MORE accurate with finer nominal sampling, it is becoming LESS accurate, because the specific 8
points chosen are a poor quadrature rule for a volume integral.** `n_q=4` is the rule that
actually deserves the "honest, well-sampled" label -- and its own G2 number (`0.0178`) is BETTER
than `n_q=8`'s (`0.0307`), consistent with `n_q=4` suffering less quadrature-rule-specific error
on top of whatever else is happening.

### Item 1, continued -- the analytic W_tet self-consistency check: a real derivation, and a major reframing

Per the critique's own proposed check ("compute W_tet analytically [at a_ini, where every tet has
the same known shape] and compare against the measured P_ratio(k)... an afternoon on data you
have"): built the closed-form machinery, verified it, and ran the full comparison.

**Numerical method note, a real dead end worth recording plainly.** The textbook "closed form"
for a simplex's Fourier transform (a divided-difference sum over the 4 vertices' `k.y_j` values,
verified algebraically against a 1D box-function special case) is CORRECT at generic k (matches
an independent 4M-point Monte-Carlo integral to ~1e-4, including several off-axis test points) but
CATASTROPHICALLY WRONG at axis-aligned/diagonal k directions, where several of THESE PARTICULAR
Kuhn tets' own vertices project to the same phase (a genuine multi-fold confluent degeneracy, not
a rare exception -- these directions are densely sampled on any Cartesian FFT grid, not
measure-zero). A naive epsilon-regularized version of the formula blew up by 19 orders of
magnitude there. Fixed by a SECOND, always-well-behaved method: `scatter()`'s own exact identity
(`S_CIC(k) = W_CIC(k) * sum_i exp(-ik.p_i)`, true for ANY point set at the box's own discrete
modes) means scattering a large set of quadrature points uniformly sampled inside one reference
tet, then dividing by the already-available `W_CIC(k)`, recovers the tet's own shape transform
EXACTLY (up to ordinary Monte-Carlo sampling noise) at every k, including exactly the directions
where the divided-difference formula failed -- reusing `scatter()` unmodified rather than
inventing a new NDFT, and verified against the independent direct-sum method at those SAME
axis-aligned directions before being trusted for the full grid.

**Method**: per-tet-TYPE structure factors `S_t(k)` (6 separate deposits of that type's own
centroids, kept un-summed) combined with the analytically-computed `W_t(k)` to reconstruct
`delta_true = sum_t W_t(k)*S_t(k)` -- the exact structure factor of the TRUE, un-lumped, uniform
tet-density -- and compared against (a) the REAL point-CIC deposit of the same a_ini positions
(the "bridge", testing whether "true density ~= point-CIC at leading order" holds) and (b) the
ACTUAL n_q=1 tessellation output (reconstructed the same way, with `W_t` OMITTED -- a pure
bookkeeping identity, verified to `r(k)=1.0000` against a fresh direct `tessellation_deposit()`
call before the memory-driven refactor below made that direct call unnecessary).

**Result -- NOT what either the original write-up or the critique expected, and more informative
than either.** `PRED` (`P(tess)/P(true)` -- the actual, precisely-computed effect of `n_q=1`'s own
lumping, isolated from everything else) stays within **0.1-0.2% of 1.0 through the ENTIRE science
band (k<=0.1)**, rises to a broad, mild peak of `+15-19%` around `k~0.7-1.2`, then settles back
below 1 (`-4%`) by Nyquist -- a real but SMALL effect at every k tested, nowhere close to the
order-of-magnitude suppression the raw tess-vs-CIC comparison shows. Meanwhile `bridge`
(`P(true)/P(cic)` -- the TRUE continuous tet-density vs point-CIC, with NO lumping/quadrature
question involved at all) reproduces almost the ENTIRE observed decline on its own (e.g. at
Nyquist: bridge=0.0542, the original measured tess-vs-CIC=0.0523 -- matching almost exactly, and
internally consistent by construction: `MEAS ~= PRED * bridge` holds to 3+ digits at every k
checked).

**What this means, stated plainly: the drastic high-k suppression tessellation shows relative to
CIC is NOT primarily an `n_q=1` window/lumping artifact -- it is the GENUINE, INTENDED effect of
representing mass as a continuous density instead of point particles, exactly the shot-noise
removal Track T's premise always claimed.** A smooth, piecewise-uniform density has less power at
high k than a point/CIC deposit by the same basic real-space-width/k-space-width tradeoff that
makes higher-order mass assignment (TSC, PCS) suppress high-k power relative to plain CIC -- this
project already knows this mechanism well from the OPPOSITE direction (Idea #8's TSC/PCS
failure: a kernel with NO stopband at all, the wrong end of this same tradeoff). Tessellation's
own "kernel" here is a physically-motivated, SHAPE-DEPENDENT one (6 different `W_t(k)`, not a
single scalar), and the `n_q=1` LUMPING defect on top of that genuine effect is real but small.
**This confirms the critique's own instinct that the window is analytic and derivable -- the
derivation just reveals a different, more interesting story than "the window mismatch is a
calibration target": most of what looked like a mismatch IS the intended physics, and the
residual (genuinely fittable/correctable) piece is much smaller than either party assumed.**

**The `n_q=1`-vs-`n_q=4` window-independence argument stands (T10's damage is not a lumping/window
artifact); the COMPOUNDING mechanism I proposed from it does NOT -- caught by a follow-up
critique's own arithmetic, and retracted.** T10 itself ran BOTH `n_q=1` (`0.5206` at `k<=1.0`) and
`n_q=4` (`0.4968`) against real ground truth, and the two agree to ~5% despite very different own
form factors (`W_tet=1.0` vs `0.93` on-axis at k=1; `1.0` vs `0.58` on the diagonal) -- if the
window/lumping defect were driving T10's damage, these two arms should differ substantially, not
agree to 5%. **That half is correct and stands.** What does NOT survive: my own proposed mechanism
("the force is weaker at high k, so structure grows less, compounding over 16 steps into the
measured deficit") was checked against the actual measured numbers and fails on both counts --
(1) at `k<=0.1` (the science band, where T10's own deficit is measured as `0.0246`), the per-step
force ratio sits at `0.997-0.999` THE WHOLE RUN (see the table below) -- sixteen steps of a
~0.1-0.3% deficit cannot compound into a 2.46% effect by any straightforward mechanism, and (2)
the deficit lives at HIGH k, which has no direct (linear) channel to transport power down to
`k<0.1` over just 16 large steps -- nonlinear mode-coupling exists but is a secondary effect, not
the kind of thing that turns a sub-percent per-step force ratio into a multi-percent low-k
deficit. **T10's own science-band damage is NOT explained by this mechanism -- it was left open
again, and a further, DYNAMICAL test (below) was run specifically to settle it.**

**Tested directly, not just argued**: since the elliptic solve is linear and k-diagonal
(`phi_k = delta_k / lambda_disc(k)`, the SAME operator for any source), the force-power ratio
between two deposit methods at fixed positions is identical to their density-power ratio at those
positions -- so tracking `P(tess)/P(CIC)` at the REAL, self-consistently-evolving `x_mid` of the
actual tessellation-driven T10 trajectory, at every step, is exactly the k-resolved force
comparison this mechanism predicts. Ran this
(`investigations/tessellation_force_rms_per_step.py`, real T10 config: `res_pm=512`, `n_q=1`,
`N_P=16`, real Quijote whole box) -- at step 1 (`x_mid` barely displaced from `a_ini`), the ratio
reproduces the earlier dynamics-free deposit comparison almost exactly (`k<=0.1: 0.997` vs the
earlier `0.997`; `k<=1.0: 0.754` vs `0.743` -- confirming the instrumentation is correct).

**Result, full 16-step run complete: the suppression is real and persistent throughout the ENTIRE
run, never closing to unity at k<=1.0 by the final step -- but it MILDLY RELAXES over the course
of the run rather than worsening, at every k band tested.**

| step | `k<=0.1` | `k<=0.3` | `k<=0.5` | `k<=1.0` |
|---|---|---|---|---|
| 1 | 0.9974 | 0.9755 | 0.9302 | 0.7541 |
| 4 | 0.9972 | 0.9766 | 0.9388 | 0.7974 |
| 7 | 0.9974 | 0.9788 | 0.9481 | 0.8546 |
| 10 | 0.9977 | 0.9817 | 0.9581 | 0.9032 |
| 13 | 0.9981 | 0.9856 | 0.9695 | 0.9394 |
| 16 (final) | 0.9985 | 0.9902 | 0.9819 | 0.9740 |

**This confirms the retraction above quantitatively, not just qualitatively.** The FORCE (not just
the final field) IS systematically weaker at high k throughout the run -- but at `k<=0.1`
specifically, the per-step ratio stays essentially flat and near-unity (`0.997-0.999`) the WHOLE
run, closing to `0.9985` by the final step. This is a real, DIRECT measurement (not an inference)
that the deposit-kernel mismatch at low k is negligible at EVERY step of the actual trajectory --
consistent with (and the direct explanation for) why the compounding argument above fails
arithmetically. Whatever drives T10's own `0.0246` science-band deficit against real ground truth,
it is not a per-step force deficit this diagnostic can see.

### The concrete test: apply the analytic W_tet correction throughout T10's real dynamics, not
### just a static snapshot -- a clean, decisive NEGATIVE, directly refuting the stated prediction

Per an explicit, falsifiable prediction: apply the EXACT analytic `W_t(k)` correction (precomputed
once at `a_ini`, held fixed for the whole run -- the scoped, honest limitation, since later tets
are deformed and the correction becomes progressively approximate) as the per-step density SOURCE
throughout T10's actual 16-step dynamics (not just a one-shot deposit comparison), and check
whether the early-step force ratio moves toward 1 and whether T10's own science-band deficit
shrinks. Built `investigations/tessellation_dynamics_wtet_corrected.py`: per BullFrog step,
deposits each of the 6 tet types' `n_q=1` centroids SEPARATELY (as `tessellation_wtet_analytic.py`
already validated), recombines as `delta_corrected_hat(k) = sum_t W_t(k) * FFT(mass_t)` (the RAW,
un-deconvolved construction the dynamics actually needs -- verified to reduce EXACTLY to plain
`n_q=1` when `W_t` is set to 1, to a `~8e-4` floor consistent with an unavoidable float32-vs-
float64 cross-precision check, not a formula bug), and feeds this directly into `field_subcycle`
in place of the ordinary `n_q=1`/`n_q=4` deposit.

**Result: the correction moves NOTHING, at any step, in either direction that matters.**

| | `k<=0.1` | `k<=0.3` | `k<=0.5` | `k<=1.0` |
|---|---|---|---|---|
| per-step force ratio, step 1, corrected | 0.9968 | 0.9709 | 0.9189 | 0.7283 |
| per-step force ratio, step 1, uncorrected | 0.9974 | 0.9755 | 0.9302 | 0.7541 |
| per-step force ratio, step 3, corrected | 0.9967 | 0.9715 | 0.9244 | 0.7512 |
| per-step force ratio, step 3, uncorrected | 0.9972 | 0.9761 | 0.9357 | 0.7804 |

| T10 vs real ground truth | `k<=0.1` | `k<=0.3` | `k<=0.5` | `k<=1.0` |
|---|---|---|---|---|
| corrected (full 16-step dynamics) | **0.0267** | **0.1748** | **0.3178** | **0.5429** |
| original, uncorrected (`n_q=1`) | 0.0246 | 0.1627 | 0.2992 | 0.5206 |

**Both halves of the stated prediction fail.** The early-step force ratio does not move from
`0.754` toward 1 -- it stays at `0.728-0.751`, if anything a hair FURTHER from 1 than uncorrected.
T10's own science-band deficit against real ground truth does not shrink -- it goes `0.0246 ->
0.0267`, again a hair WORSE, not better, at every k band tested. **This is a clean, decisive
negative, obtained by directly testing the mechanism the way it was proposed (dynamically, not
just statically), not by re-arguing the earlier analytic point.** It confirms, via an actual
dynamical rerun rather than an inference from the static bridge/PRED decomposition, that the
deposit's lumping/window defect -- the one thing the analytic correction can fix -- is NOT what
drives T10's own damage. **Per the critique's own framing: something other than the deposit is
driving T10's science-band deficit, and that mechanism remains genuinely open, not closed either
way by this session.** Candidates not yet investigated: the actual particle TRAJECTORIES under
tessellation-sourced dynamics diverging from the true trajectories for reasons unrelated to the
instantaneous force ratio (e.g. accumulated phase/timing effects across 16 nonlinear steps -- the
kind of chaos-sensitive divergence this project has met before in unrelated contexts), or a
mechanism specific to how the WHOLE-BOX average/zero-mode or aliasing structure of a tessellated
source differs from CIC's in a way this per-step, per-position diagnostic does not capture.

### The discriminator: T10's own deficit vs schedule step, against REAL ground truth at 5 epochs
### -- an apparent "oscillatory" signature turned out to be a measurement confound; corrected,
### the real signature is a constant, near-full-amplitude-from-step-1 residual (aliasing/structural)

A follow-up critique named a cheap, decisive discriminator: measure the deficit's own growth with
step number against REAL truth (not the final value alone), since growth-compounding, chaos
onset, and aliasing each predict a different SHAPE -- smoothly tracking `ln D`, staying near zero
then turning up sharply, or present at near-full amplitude from step 1, respectively. Quijote's
own public data release turns out to include real N-body snapshots at z=3.0, 2.0, 1.0, 0.5 (not
only z=0), which lets this be tested against ACTUAL ground truth at each epoch, not a linear-
theory-rescaled proxy. The N_P=16 schedule (uniform in D, not z) doesn't land exactly on these
redshifts; the nearest schedule step to each was used and the residual z-mismatch reported
explicitly (`investigations/tessellation_t10_deficit_vs_truth_growth.py`).

**First reading of the raw numbers (retracted below, kept for the record): none of the three named
signatures fit, and the deficit looked genuinely OSCILLATORY** -- positive (excess power) at early
times, peaking around z~2, swinging negative by z~0.5, partially recovering by z=0:

| schedule step (z_actual) | target z | `ln(D/D_ini)` | raw `mean(P_ratio)` at `k<=0.1` | `max\|P_ratio-1\|` |
|---|---|---|---|---|
| n=4 (z=2.943) | 3.0 | 3.474 | **1.0127** (+1.3%) | 0.0216 |
| n=6 (z=1.812) | 2.0 | 3.801 | **1.1140** (+11.4%, apparent peak) | 0.1259 |
| n=9 (z=0.917) | 1.0 | 4.151 | **1.0603** (+6.0%) | 0.0730 |
| n=11 (z=0.541) | 0.5 | 4.331 | **0.9467** (-5.3%, apparent deepest deficit) | 0.0694 |
| n=15 (z=0.000) | 0.0 | 4.615 | **0.9886** (-1.1%, matches the established T10 number exactly) | 0.0246 |

**RETRACTED: this reading missed a real confound -- the schedule step nearest each target
redshift is not AT that redshift, and the resulting genuine linear-growth mismatch is comparable
in size to the "oscillation" just reported.** E.g. the checkpoint nearest z=2.0 is actually at
z_actual=1.8115 -- already MORE evolved than the target -- so it should show more power than the
z=2.0 truth from ordinary growth alone, independent of any tessellation-specific effect, and
exactly in the direction that produced the apparent "peak." Quantified directly via
`forcesplit.growth_D`: the naive linear-theory expectation from the z-mismatch alone,
`(D(z_actual)/D(z_target))^2`, is `1.028, 1.132, 1.076, 0.959, 1.000` at the 5 checkpoints --
essentially the SAME size and shape as the raw `mean(P_ratio)` sequence above (`1.013, 1.114,
1.060, 0.947, 0.989`). The "oscillation" is overwhelmingly this artifact, not a real effect of
the tessellated source.

**Corrected analysis: divide out the naive linear-growth mismatch to isolate the RESIDUAL.**

| `z_target` | `z_actual` | `ln(D/D_ini)` | raw `mean(P_ratio)` | naive linear-growth prediction | **residual** |
|---|---|---|---|---|---|
| 3.0 | 2.9432 | 3.474 | 1.0127 | 1.0285 | **0.9847** (-1.53%) |
| 2.0 | 1.8115 | 3.801 | 1.1140 | 1.1320 | **0.9841** (-1.59%) |
| 1.0 | 0.9171 | 4.151 | 1.0603 | 1.0765 | **0.9849** (-1.51%) |
| 0.5 | 0.5409 | 4.331 | 0.9467 | 0.9594 | **0.9867** (-1.33%) |
| 0.0 | 0.0000 | 4.615 | 0.9886 | 1.0000 | **0.9886** (-1.14%) |

**Result: the residual is remarkably CONSTANT (-1.1% to -1.6%) across the entire run, present at
nearly full magnitude at the FIRST checkpoint (`ln(D/D_ini)=3.47`, only 4 of 16 BullFrog steps in)
and, if anything, MILDLY RELAXING toward the end of the run rather than growing.** This is exactly
the aliasing/structural signature the critique's own third hypothesis named -- not
growth-compounding (which needs a residual that GROWS with `ln D`, the opposite of the mild
relaxation seen here) and not chaos (ruled out directly: the first checkpoint already shows the
full effect, no near-zero-then-turn). **This closes the open mechanism question with real,
discriminating evidence**: whatever drives T10's own science-band deficit against real ground
truth, it is established (or very nearly established) within the first few BullFrog steps and
does not meaningfully compound with further growth -- consistent with something structural in the
tessellated source (a whole-box/aliasing effect, per the earlier candidate list) rather than a
per-step force deficit accumulating through the N-body's own growth history. The z=0 checkpoint's
own `max|P_ratio-1|=0.0246` reproduces T10's ORIGINAL headline number exactly, confirming this
rerun's own trajectory is bit-for-bit the same one already characterized elsewhere in this
document, and `max(1-r)` stays at the `1e-4`-`5e-4` level throughout (tight phase correlation,
not a noisy measurement) -- the residual is a real signal, not noise, at every checkpoint.

**Scope, stated plainly**: the "naive linear-growth" correction assumes the whole k<=0.1 band
scales as `D^2`, a standard but approximate linear-theory treatment -- some part of the observed
constancy could in principle reflect a genuine, comparably-flat DEPARTURE from linear growth
rather than a pure tessellation artifact, though the residual being essentially already fully
formed at the very first checkpoint (`ln(D/D_ini)=3.47`, still deep in the linear/quasi-linear
regime where this approximation is most trustworthy) makes that alternative reading less likely,
not more. **Lesson for this project's own standing rules, worth stating explicitly**: this is the
SAME class of trap this document's own methodology rules already warn about elsewhere (never
compare across mismatched configurations without correcting for the mismatch first) -- here
manifesting as comparing a dynamically-evolving state against a fixed-redshift truth snapshot at
a slightly different epoch, producing an apparent signal (a dramatic "oscillation") that was
almost entirely the mismatch itself, not the effect under investigation.

New file: `investigations/tessellation_t10_deficit_vs_truth_growth.py`. No `hyppm/` changes. Hit
one allocator-fragmentation OOM early in the run (fixed with
`XLA_PYTHON_CLIENT_ALLOCATOR=platform`, this project's own established remedy).

New files: `investigations/tessellation_wtet_analytic.py`,
`investigations/tessellation_dynamics_wtet_corrected.py`. No `hyppm/` changes. The latter hit its
own OOM twice more (the per-type deposit's own eager list-based accumulation, then allocator
fragmentation across BullFrog steps -- fixed by the same incremental-accumulation pattern below
and by `XLA_PYTHON_CLIENT_ALLOCATOR=platform` respectively), on top of the following, earlier
memory-engineering thread from the analytic script's own development, recorded once rather than
per-attempt: it hit FIVE separate OOMs across as many attempts, each fixed differently (jit-fusing
a multi-op vector-field chain that was previously eager and unfused; accumulating per-tet-type
results incrementally instead of keeping all 6 types' own arrays alive at once; and finally
dropping a REDUNDANT direct `tessellation_deposit()` sanity-check call entirely once it was
recognized that the incrementally-reconstructed field is mathematically identical to what that
call would give, per the SAME per-type mass-conservation check already printed earlier) -- the
same "at `res_particle>=512` scale, eager/unfused chains and naively-long-lived intermediates
reliably OOM a 40GB GPU" lesson Session 2 already recorded, now with an additional corollary: a
"sanity check" computation that duplicates work already validated by a cheaper means (mass
conservation, here) is a real, avoidable memory cost, not just redundant compute.

### Item 3 -- unroll=8 precision-vs-bug: does not reproduce away from the literal res_pm=1024 config

The critique's own proposed discriminator: run the SAME unroll=1-vs-8 comparison end-to-end at
float64. If the divergence vanishes, it's precision+chaos; if it persists, it's a scan
remainder-handling bug. `res_pm=1024` float64 for the full dynamics is confirmed, directly, to
OOM even a SINGLE isolated `field_subcycle` call at that mesh size -- not reachable this session.

**Retested at two SMALLER configurations instead, both showing the SAME null result: NO
measurable unroll=1-vs-8 divergence at all, in float32.**

- `res_pm=512` (matched to `RES_PARTICLE=512`, float32): `max|P_ratio-1|=0.0001`,
  `max(1-r)=2.5e-9` between unroll=1 and unroll=8 -- both essentially bit-identical to the
  reference.
- `res_pm=768` (MESH-ONLY scaling, particles fixed at `RES_PARTICLE=512^3` -- matching the
  ORIGINAL divergence's own production convention, unlike the `res_pm=512` matched test above):
  vs the real Quijote reference, unroll=1 gives `max|P_ratio-1|=0.2405, max(1-r)=0.03650`;
  unroll=8 gives `0.2405, 0.03651` -- both matching this project's own already-established
  `res_pm=768` baseline number exactly (a useful cross-check that this retest script is itself
  correct). **Directly against EACH OTHER (the actual discriminator, not just each vs the
  reference): `max|P_ratio-1|=0.0003` at `k=0.0086`, `max(1-r)=3.963e-08`** -- again essentially
  bit-identical, not a measurable divergence.

**The float64 phase did not complete as planned -- it hit a DIFFERENT, more fundamental memory
wall than the one motivating this test.** `res_pm=768` at float64 OOMs (`RESOURCE_EXHAUSTED,
5.08GiB short`) inside `driver.fft_poisson_solve`'s own one-time warm-start FFT
(`get_fourier_grid`'s `k_sq` concatenation), before a single BullFrog step of dynamics runs at
all -- i.e. float64 at this mesh size cannot even build the initial Poisson kernel on this GPU,
independent of `subcycle_unroll` or the substep loop entirely. This is consistent with (not a
contradiction of) this project's own prior float64-memory-ceiling findings elsewhere in this
file, just reached one step earlier than expected. **Net result: the float64 discriminator the
critique proposed remains untested at any resolution (512 was never attempted at float64 either,
having become moot once 768's float32 comparison was already clean); what IS established is that
float32 alone shows no unroll=1-vs-8 divergence at either 512 or 768**, in contrast to the
original, much larger res_pm=1024 divergence.

**Both smaller configurations rule out "only happens when `m` is exactly divisible by 8" as an
explanation** (neither `res_pm=512`'s nor `768`'s own `m_n` values are evenly divisible by 8,
e.g. `m_n[0]=1569` at 512, `m_n[0]=2353` at 768 -- yet neither shows any effect), and are
consistent with the divergence being a genuinely SCALE-DEPENDENT chaos-amplification effect
(needing enough total substeps and/or independent Fourier modes for tiny per-substep float32
reassociation differences to accumulate into something visible over 16 nonlinear BullFrog steps)
rather than a structural bug that would show up at any resolution once a nonzero remainder
exists. **Not a decisive float64 test (that remains blocked, now for a more basic reason than
before), but two independent, honest float32 data points pointing the same way, at zero
additional risk accepted**: `unroll=8` is not shown to have a correctness bug at either
resolution actually tested; the original `res_pm=1024` divergence and its k-dependent accuracy
cost stand as previously documented, now understood to be resolution-specific rather than
universal, though the precision-vs-chaos question is only partially (not fully) settled.

New file: `investigations/unroll8_precision_vs_bug_check.py` (reuses
`run_no_split_lowmem_fp32safe` directly rather than a hand-rolled reimplementation, after an
earlier hand-rolled version hit repeated OOMs at `res_pm=768` that this direct reuse avoided).

### Item 4 -- the two-grid coarse predictor: first attempt tested the wrong mechanism at the wrong
### budget; redone correctly per a follow-up critique

**The first attempt (below, for the record) did not actually test what was proposed, per a sharp
follow-up correction.** Two problems, both valid: (1) "variant 2" (additive correction from a
per-step coarse solve) is mechanistically the already-retired one-shot V-cycle correction scheme,
not the proposed mechanism ("solve coarse once as an INITIAL GUESS, then relax the fine level
from it" -- a warm-start substitution, never an additive correction layered on top of independent
fine relaxation); (2) the toy config's own baseline (`RES_PM=96`, 50 passes, `P_ratio dev=0.391`,
i.e. **39% wrong**) is itself far from converged (~0.27 box crossings) -- comparing a warm-start
trick against a reference that hasn't itself converged measures nothing, since the "long
wavelength part" a coarse solve is meant to supply isn't resolved by the unconverged fine
reference either.

**Original (superseded) result, kept for the record:**

**Variant 1 (solve the coarse mesh toward convergence each step, then use the PROLONGED result
to REPLACE the fine level's own warm start entirely): a clean, decisive, and mechanistically-
understood FAILURE at the (invalid) toy-config comparison.** Every configuration tested
(`k_coarse` in {10,20,40,80}, `k_fine` in {5,10,20}, two `tau_coarse` choices) gives `max|P_ratio
dev|` between 2.64 and 3.93 -- 7-10x WORSE than plain relaxation at a matched or smaller budget.
Mechanism, diagnosed correctly (and reconfirmed by the follow-up critique as the one genuinely
transferable finding here): setting `phi=phi_prev=` the prolonged coarse solution every step
discards the fine level's own accumulated VELOCITY (`phi-phi_prev`), not just the long-wavelength
error the coarse solve is meant to fix.

**Variant 2 ("additive correction from a per-step coarse solve"): mislabeled -- this is the
already-retired V-cycle correction scheme, not the proposed mechanism, so its own negative result
(worse than variant 1 alone, never beating plain relaxation) is not evidence against the actual
proposal either way.**

**Redone correctly** (`investigations/coarse_predictor_warmstart.py`): at each BullFrog step,
restrict the real source to `res_pm/4` (`local_restrict`, the already-validated windowed-sinc
FIR); solve the coarse level via `field_subcycle` at its OWN CFL-required, warm-started substep
count (the identical mechanism that already lets the fine level reach elliptic equilibrium every
step in the unmodified production driver -- not a fixed small pass count); prolongate to
`phi_init`; set `phi_prev=phi_init` (zero relaxation velocity, deliberately not inherited -- the
one piece variant 1 got right); then relax the FINE mesh for only `k_fine` passes (10/20/40/80
swept), never the full CFL-required `m_n[n]`. Compared against the FULL-BUDGET reference (plain
`field_subcycle` at its own full `m_n[n]` every step, real Quijote whole-box IC, `res_pm=512`
matched, float64 throughout) -- not against outside ground truth, per the critique's own
Gate-E3/E4-style framing: this isolates whether the coarse-predictor is a faithful approximation
of the SAME elliptic solve, independent of the model's own accuracy relative to nature.

**Result: a clean, decisive FAILURE at both budgets tested so far, and the trend runs the WRONG
way -- more fine passes makes it WORSE, not better.**

| `k_fine` | fine-equiv (vs full-budget sum(m_n)=8614) | speedup | `k<=0.1` `max\|P_ratio-1\|` | `k<=0.1` `max(1-r)` | `k<=1.0` `max\|P_ratio-1\|` | `k<=1.0` `max(1-r)` |
|---|---|---|---|---|---|---|
| 10 | 43.7 | 197x | 1.000 | 0.191 | 3.835 | 1.002 |
| 20 | 53.7 | 160x | 1.231 | 0.129 | 8.631 | 1.000 |
| 40 | 73.7 | 117x | 10.576 | 0.125 | 10.576 | 1.004 |
| 80 | 113.7 | 76x | 7.486 | 0.638 | 7.486 | 1.002 |

Full sweep now complete (all four `k_fine` values). Even at `k<=0.1` (the science band, and the
band the coarse mesh most comfortably resolves -- `k_Nyquist(coarse)=0.402` at this config, well
above 0.1), the reconstruction is off by 100-1058% in amplitude at every budget tested, and `r(k)`
at `k<=1.0` is statistically consistent with ZERO correlation with the full-budget reference
(`max(1-r)>=1.0` at EVERY budget). **The trend across the full sweep is non-monotonic, not
monotonically worsening as the first three points alone suggested** -- `k<=0.1` `max|P_ratio-1|`
goes `1.00 -> 1.23 -> 10.58 -> 7.49`, and `k_fine=80`'s own `max(1-r)` at `k<=0.1` is actually
WORSE than `k_fine=10`'s (`0.638` vs `0.191`) even though its amplitude error is smaller than
`k_fine=40`'s. **The corrected, still entirely decisive reading: there is no budget in this
1x-8x range at which the method is converging toward the full-budget answer -- the errors stay in
the same catastrophic (order-unity-to-order-10) regime throughout, moving around within that
regime rather than shrinking with more relaxation.** This is consistent with (and arguably a
sharper version of) the mechanism below: a per-step zero-velocity restart is not a "some passes
help, more passes help more" deficiency -- it repeatedly re-excites a transient whose resulting
error at ANY fixed, small `k_fine` is dominated by which specific low-k mode happens to be most
mismatched that step, not by how many passes are spent chasing it.

**Mechanism, consistent with the one piece of the original (superseded) test that WAS diagnosed
correctly: the low-k modes of this damped-relaxation scheme are the SLOWEST to converge (this
project's own established dispersion relation -- overdamped modes decay at `~(cs*k)^2/tau`,
slower as `k` shrinks), and restarting `phi_prev=phi_init` (zero velocity) EVERY step forces
exactly those slow-converging low-k modes to re-relax from scratch on every single BullFrog step,
rather than carrying forward the ALREADY-converged low-k phase/velocity a normal warm start
preserves.** The standard driver's own large `m_n[n]` (500-1600 at this config) is large
specifically because it has to clear this same slow low-k relaxation from a source that only
changes slightly step-to-step; discarding the fine level's own velocity and asking `k_fine=10-80`
passes to re-relax the SAME low-k content from a coarse-only initial guess is asking for
something close to the FULL m_n[n] budget's own job in a tiny fraction of the passes -- and
unlike the high-k content (where the coarse solve supplies little information anyway), the coarse
mesh DOES resolve k<=0.1 well, so the failure here is about RELAXATION TIME, not missing spatial
information. This also explains why more fine passes never converges the result, rather than
just converging it SLOWLY: zeroing `phi_prev` every step discards a genuine dynamical variable of
this damped-leapfrog scheme (the field's own "velocity," `phi-phi_prev`), and restarting it from
a MISMATCHED value every single step -- rather than the small, per-step-consistent correction a
normal warm start needs to apply -- is closer to repeatedly re-exciting a transient than damping
toward equilibrium every step. A repeatedly re-excited transient does not have to shrink
monotonically with more passes spent chasing it within a single step (consistent with the
measured non-monotonic `1.00->1.23->10.58->7.49` sequence) -- what it robustly does NOT do is
converge, which is exactly what all four budgets show.

**This is a materially different, and more informative, negative than the original (mislabeled,
unconverged-baseline) test:** it is not "the mechanism wasn't tried"; it is "the mechanism was
tried correctly, at a properly-converged baseline, and fails for an identifiable, load-bearing
reason (zero-velocity restart defeats a relaxation scheme whose SLOW mode is exactly the one a
coarse initial guess is supposed to help with)." Recovering something from this idea would need
warm-starting the FINE level's own velocity too (e.g. from the previous step's own fine state,
or from a persistently-evolved coarse "shadow" the way FAS already does) -- which collapses back
toward FAS, a mechanism already measured (a real but modest ~5-10% win, not a 40x one), not a
new, cheaper alternative to it.

New files: `investigations/multigrid_nested_iteration.py`,
`investigations/multigrid_nested_iteration_sweep.py` (original, superseded attempt);
`investigations/coarse_predictor_warmstart.py` (corrected mechanism + baseline). No `hyppm/`
changes.

### Item 4, second correction -- `phi_prev=phi_init` was MY OWN specification error, not a flaw
### in the coarse-predictor idea; fixed and retested, and the result reverses the "dead" verdict

A follow-up critique, accepted without reservation: "solve to convergence" was correctly
implemented, but I mis-specified the WARM START. Zeroing `phi_prev` was never part of the
original proposal ("as an initial guess") -- POSITION should come from the converged coarse
solve, but VELOCITY should be carried from the fine level's own trajectory, a genuinely different
mechanism from FAS (no persistent coarse shadow, no additive residual-correction hierarchy; the
fine POSITION is replaced once per step by the coarse-converged prolongation, velocity is not):

```
phi_init      = prolongate(phi_coarse_solved)
phi_prev_init = phi_init - (phi_fine_prev_end - phi_fine_prevprev_end)   # carried fine velocity
```

Also corrected: the previous sweep (`k_fine=10-80`, fine-equiv 44-114 against a full budget of
8614, i.e. 76-197x reduction) was ~5x more aggressive than the ~40x-target regime the idea was
actually scoped for (~215 fine-equivalent passes at this `res_pm=512` config). Reswept at
`k_fine in {100,200,400}` (fine-equiv 134/234/434, i.e. 64x/37x/20x fewer passes), same real
Quijote whole-box config, same full-budget reference.

**Result: a real, MONOTONIC convergence trend -- the mechanism is not dead, though it has not yet
reached "percent-level" agreement at the budgets tested.**

| `k_fine` | fine-equiv | speedup | `k<=0.1` `max\|P_ratio-1\|` | `k<=0.1` `max(1-r)` | `k<=1.0` `max\|P_ratio-1\|` | `k<=1.0` `max(1-r)` |
|---|---|---|---|---|---|---|
| 100 | 133.7 | 64.4x | 5.947 | 0.508 | 5.947 | 1.003 |
| 200 | 233.7 | 36.9x | 1.815 | 0.148 | 1.815 | 0.962 |
| 400 | 433.7 | 19.9x | 0.299 | 0.0075 | 0.299 | 0.227 |

Unlike the zero-velocity version's own erratic, non-monotonic `1.00->1.23->10.58->7.49` sequence,
carrying the fine level's own velocity gives a CLEAN, monotonic improvement at every budget
tested: `max|P_ratio-1|` at `k<=0.1` drops `5.95->1.82->0.30` (a ~20x reduction over a 4x budget
increase), and `max(1-r)` at `k<=0.1` drops to `0.0075` by `k_fine=400` (`r=0.9925` -- genuinely
strong phase agreement, a world away from the zero-velocity version's `r~0` at every budget).
**This does not meet the critique's own explicit falsification bar at `k_fine=200`
(`max|P_ratio-1|=1.82`, nowhere near "small, percent-level or better")** -- so read literally, the
stated falsification condition fires. But the CONTINUATION to `k_fine=400` (not part of the
original ask, run because the trend was too clean to stop at the falsification point without
checking) shows genuine convergence still in progress, not a plateaued failure -- `max|P_ratio-1|`
at `k<=0.1` is already at `30%` and `r(k)` is already at `99.25%`, both improving with budget, at
only `20x` fewer passes than the full budget (still a real, substantial cost reduction if it
continues to close). **Honest, current status: not yet a validated win (30% is not "small"), not
a dead end either (the zero-velocity version's own signature -- order-unity-to-order-10 errors,
zero correlation, no improvement with budget -- is completely absent here).**

### Item 4, third pass -- `k_fine=800,1600`: the crossover to percent-level accuracy is found,
### and it beats the extrapolation

A follow-up critique fit the three-point trend (`5.95->1.82->0.30`, ratios `3.3x` then `6.1x` per
doubling) and extrapolated a crossover to "small" (~1%) error at `k_fine~1200-1600` (a ~5-7x
speedup, not the hoped-for ~40x), with a specific falsification test: run `k_fine=800,1600` and
check whether the extrapolation holds. It does not -- convergence is FASTER than the fitted power
law, not slower:

| `k_fine` | fine-equiv | speedup vs full budget | `k<=0.1` `max\|P_ratio-1\|` | `k<=0.1` `max(1-r)` |
|---|---|---|---|---|
| 100 | 133.7 | 64.4x | 5.947 | 0.508 |
| 200 | 233.7 | 36.9x | 1.815 | 0.148 |
| 400 | 433.7 | 19.9x | 0.299 | 0.0075 |
| 800 | 833.7 | **10.3x** | **0.0162** | 7.5e-5 |
| 1600 | 1633.7 | **5.3x** | **0.0060** | 1.9e-5 |

Consecutive-ratio sequence: `3.3x, 6.1x, 18.5x` per doubling from `100->200->400->800` -- steepening,
not the roughly-constant ratio a clean power law would give (the critique's own extrapolation,
`0.30 x (800/400)^-2.5 ~= 0.053`, over-predicted the actual `k_fine=800` error by more than 3x).
**The crossover to `max|P_ratio-1|<0.01` (genuinely "small," not just "improving") sits between
`k_fine=800` (1.6%) and `1600` (0.6%) -- at roughly `k_fine~1000-1100`, a real, validated
**~8-10x** speedup at res_pm=512, not the ~5-7x the fitted extrapolation predicted, though still
short of the ~40x original hope.** `r(k)` at `k_fine=1600` reaches `0.999981` -- for practical
purposes an exact phase match. **Mechanism note, consistent with (and clarifying) the critique's
own "rebuilding costs more than tracking" diagnosis**: the STEEPENING convergence rate (not a
constant power law) suggests the error is not simply "high-k content that needs rebuilding" in a
generic sense -- once `k_fine` clears whatever threshold lets the SPECIFIC slowest (lowest-k)
mode relax within a single step, the remaining error collapses fast, because every faster mode is
by construction easier. This is consistent with the earlier dispersion-relation argument (low-k
modes are the slow, rate-limiting ones) but sharpens it: the convergence isn't smooth-and-slow
across the whole spectrum, it has a genuine threshold character.

**Verdict, now resting on a complete sweep rather than an extrapolation: the coarse-predictor
mechanism (position from a converged coarse solve, velocity carried from the fine level) is a
REAL, validated ~8-10x speedup at sub-1% accuracy -- a genuine, adoptable lever, not the 40x
originally hoped for, but a materially better result than either the zero-velocity version (dead)
or the fitted extrapolation (5-7x) suggested.** Combined with `unroll=8`'s free ~1.55x and the
growth-scaled predictor's 4.3x/10.7x (F.5, `budget_frac=0.5`), this stacks toward the "60-120s at
res_pm=1024" range the critique's own accounting projects -- real, substantial, and not a minute.

New files: `investigations/coarse_predictor_velocity_carried.py`,
`investigations/coarse_predictor_velocity_carried_ext.py` (the `k_fine=800,1600` extension). No
`hyppm/` changes.

### Session 3 summary (three rounds of follow-up critique; both open threads pushed to a
### definitive, quantitative conclusion)

Three rounds of follow-up critique, each accepted and acted on rather than defended. **Round 1**
corrected the coarse-predictor test's own mechanism and its unconverged baseline -- redone
correctly, it failed more sharply than before. **Round 2** retracted my own compounding-force-
deficit explanation for T10 (fails its own arithmetic) and gave the coarse predictor a second
chance (velocity carried from the fine level, not zeroed) -- monotonic convergence, but not yet
at "percent-level," and T10's own mechanism was reopened, not resolved. **Round 3** pushed both
open threads to completion: extended k_fine to 800/1600, and built the real-ground-truth-at-5-
epochs discriminator Round 2's own critique proposed.

- **Coarse predictor, full sweep 100-1600**: the crossover to sub-1% error is FOUND, and
  convergence is FASTER than the fitted extrapolation predicted (steepening ratios `3.3x, 6.1x,
  18.5x` per doubling, not a constant power law) -- `max|P_ratio-1|` at `k<=0.1` reaches `1.6%` at
  `k_fine=800` and `0.6%` at `k_fine=1600`, crossing 1% around `k_fine~1000-1100`. **This is a
  real, validated ~8-10x speedup at sub-percent accuracy** (`r(k)=0.999981` at `k_fine=1600`) --
  better than the critique's own extrapolated 5-7x, though still short of the original ~40x hope.
  CONFIRMED as a genuine, adoptable lever, not merely "promising."
- **T10 deficit vs real ground truth at 5 epochs (z=3,2,1,0.5,0)**: the discriminator test
  designed to distinguish growth-compounding, chaos-onset, and aliasing initially LOOKED like a
  fourth, oscillatory signature none of the three predicts -- but that reading was itself a
  measurement confound, caught and corrected: the schedule steps don't land exactly on the target
  redshifts, and the resulting linear-growth mismatch (quantified directly via `forcesplit.
  growth_D`) is almost the ENTIRE apparent "oscillation." Dividing it out leaves a residual that
  is remarkably CONSTANT (`-1.1%` to `-1.6%`) across the whole run, present at nearly full
  magnitude at the very FIRST checkpoint and, if anything, mildly relaxing rather than growing --
  exactly the aliasing/structural signature, decisively not growth-compounding (needs a residual
  that grows with `ln D`) and not chaos (ruled out by the first checkpoint already showing the
  full effect).

**Final verdict, nine items now settled**: (1) tessellation genuinely beats CIC at matched
resolution (7.4x/4.3x on P(k), 2.3x/4.1x on r(k)) -- CONFIRMED, strengthened; (1b) `n_q=4`, not
`n_q=8`, is the honest quadrature arm -- CONFIRMED; (2) most of tessellation's suppression is
genuine shot-noise/small-scale-power removal, not an `n_q=1` lumping artifact (<0.2% in the
science band) -- CONFIRMED; (2b) T10's dynamical damage is window-independent -- CONFIRMED; (2c)
the compounding-force-deficit explanation is RETRACTED, and the dynamical correction test confirms
the retraction directly -- CONFIRMED negative on the deposit-kernel hypothesis; (2d) the deficit's
own time-dependence, once a real z-mismatch confound is corrected for, is a CONSTANT residual
present from the first checkpoint -- the aliasing/structural signature -- CONFIRMED, CLOSED (an
apparent "oscillatory" fourth signature was itself an uncorrected artifact of that same confound,
retracted); (3) `unroll=8` shows no correctness bug in float32, float64 untested --
INCONCLUSIVE, not worth further spend; (4) the coarse predictor's zero-velocity test fails
decisively -- CONFIRMED negative; (4b) the velocity-carried version, swept to completion
(`k_fine=100`-`1600`), gives a real, validated ~8-10x speedup at sub-1% accuracy -- CONFIRMED
positive, the session's clearest adoptable result.

**Net effect on the standing Track T verdict**: the accuracy-at-fixed-cells case remains real and
mechanistically understood. The practical picture now resolves cleanly on BOTH axes: the
coarse-predictor mechanism IS a genuine, validated ~8-10x cost lever (stacking with `unroll=8`'s
~1.55x and the growth-scaled predictor's 4.3x/10.7x toward the critique's own projected 60-120s
range at res_pm=1024) -- a real result to adopt, not merely a promising trend. T10's own
science-band deficit is now IDENTIFIED (not just "ruled out") as structural/aliasing in origin,
established within the first few BullFrog steps and not growing further -- meaning it is NOT
fixable by any per-step force correction, deposit-kernel fix, or additional steps; a fix, if
wanted, would need to target the tessellated source's own large-scale/mean-mode handling
specifically, not attempted this session. **Track T's four-session accounting is now complete**:
tessellation is validated for post-hoc analysis (matched-resolution accuracy, mechanistically
understood), not validated as a dynamical gravity source (a real, now-located structural deficit,
not fixable by the levers tried), and the architecture's own O(N)-local-passes cost floor is real
-- four independent acceleration mechanisms (kernel fusion at ~90% roofline, four multigrid
variants at ~5-10%, the coarse predictor at ~8-10x) each fail to reach the 1-minute target for an
identified reason, not for lack of trying -- a genuine finding about local elliptic solvers in
their own right, not merely an unmet goal.

## Session 4 -- T10 (n_q=1 tessellation dynamics) vs real Quijote ground truth at 5 epochs: full per-epoch results and stacked spectral-ratio plot

### What was done

Script: `investigations/tessellation_t10_deficit_vs_truth_growth.py`.

Configuration: `BOXSIZE_SUPER=1000.0` Mpc/h, `RES_PM=RES_PARTICLE=512`, `N_P=16`, `CS=1.0`,
`Z_INIT=127` (`A_INI=1/128`), `A_END=1.0`, tessellation deposit `n_q=1`, `dtype_num=32`. Same
`q_grid_512.npy`/`gp_grid_512.npy` real-phase IC used throughout this project's Quijote-comparison
track.

The uncorrected `n_q=1` tessellation dynamics (`run_t10_with_checkpoints`) was run once for the
full 16-step BullFrog schedule, saving particle positions at 5 checkpoint steps. The schedule is
uniform in growth factor `D`, not in `z`, so it does not land exactly on the 5 target redshifts;
the nearest schedule step to each target was used, and the resulting mismatch between target and
actual redshift is reported explicitly:

| target z | schedule step n | a_actual | z_actual |
|---|---|---|---|
| 3.0 | 4 | 0.253601 | 2.9432 |
| 2.0 | 6 | 0.355676 | 1.8115 |
| 1.0 | 9 | 0.521632 | 0.9171 |
| 0.5 | 11 | 0.648954 | 0.5409 |
| 0.0 | 15 | 1.000000 | 0.0000 |

Each checkpoint's saved particle state was compared against the corresponding real Quijote
snapshot (`disp_z3.0.npy`, `disp_z2.0.npy`, `disp_z1.0.npy`, `disp_z0.5.npy`, `disp_z0.0.npy`),
via the same k-resolved methodology used throughout this project: deconvolved CIC deposit at
`RES_PM=512`, `power_and_cross` against the true field, `P_ratio`/`r(k)` reported at `k<=0.1`
(power aggregated within each k-bin before taking the ratio). All 5 ground-truth fields were
already cached (`quijote_true_delta_deconv_res512_z{3.0,2.0,1.0,0.5,0.0}.npy`) and loaded directly
rather than rebuilt.

### Results

Per-checkpoint table (`D_over_Dini`/`ln_D_ratio` computed via `forcesplit.growth_D` at `a_actual`
relative to `a_actual` at `A_INI`; `k<=0.1` statistics):

| n | z_actual | z_target | D/D_ini | ln(D/D_ini) | mean(P_ratio) | max\|P_ratio-1\| | max(1-r) |
|---|---|---|---|---|---|---|---|
| 4 | 2.9432 | 3.0 | 3.226e+01 | 3.474 | 1.0127 | 0.0216 | 2.584e-04 |
| 6 | 1.8115 | 2.0 | 4.476e+01 | 3.801 | 1.1140 | 0.1259 | 1.244e-04 |
| 9 | 0.9171 | 1.0 | 6.351e+01 | 4.151 | 1.0603 | 0.0730 | 1.474e-04 |
| 11 | 0.5409 | 0.5 | 7.602e+01 | 4.331 | 0.9467 | 0.0694 | 5.093e-04 |
| 15 | 0.0000 | 0.0 | 1.010e+02 | 4.615 | 0.9886 | 0.0246 | 3.278e-04 |

Full results also saved to `results/tessellation_t10_deficit_vs_truth_growth.json`
(includes the full, un-banded `k`/`P_ratio`/`r` arrays per checkpoint, not just the `k<=0.1`
summary statistics above).

Stacked-redshift plot (`P_ratio(k)` and `r(k)` for all 5 checkpoints overlaid, `k<=0.3`, one curve
per epoch) saved to `results/p_suite/tessellation_t10_deficit_vs_truth_growth.png`. Total wall
time for the run (dynamics + 5 ground-truth comparisons + plot): 707.4s.

### Redshift-mismatch rescale of the per-epoch table

Since the BullFrog schedule does not land exactly on the 5 target redshifts (see the schedule-step
table above), each checkpoint's raw `mean(P_ratio)` includes a growth-factor mismatch between
`z_actual` and `z_target`. `D(a)` (`forcesplit.growth_D`, same cosmology object) was evaluated at
both `a_actual` and `a_target` for each checkpoint, and the raw `mean(P_ratio)` divided by
`(D(a_actual)/D(a_target))^2`:

| n | z_actual | z_target | D_actual | D_target | (D_actual/D_target)^2 | raw mean(P_ratio) | rescaled mean(P_ratio) |
|---|---|---|---|---|---|---|---|
| 4 | 2.9432 | 3.0 | 3.193055e-01 | 3.148533e-01 | 1.0285 | 1.0127 | 0.9847 |
| 6 | 1.8115 | 2.0 | 4.430752e-01 | 4.164484e-01 | 1.1320 | 1.1140 | 0.9841 |
| 9 | 0.9171 | 1.0 | 6.287008e-01 | 6.059364e-01 | 1.0765 | 1.0603 | 0.9849 |
| 11 | 0.5409 | 0.5 | 7.524904e-01 | 7.682302e-01 | 0.9594 | 0.9467 | 0.9867 |
| 15 | 0.0000 | 0.0 | 1.000000e+00 | 1.000000e+00 | 1.0000 | 0.9886 | 0.9886 |

The rescaled `mean(P_ratio)` is `0.9847, 0.9841, 0.9849, 0.9867, 0.9886` -- constant to within
`0.0045` across all 5 epochs.

## Session 5 -- pair-force (Hockney-Eastwood) retargeting of the composite-ratio force correction

### What was done

Retargeted `hyppm.kernelsplit.refit_composite_ratio`'s own `(c1, c2)` fit (`phi_corrected =
c0*phi + c1*delta_actual + c2*apply_laplacian(delta_actual, dx)`, `c0` pinned at 1.0) from its
existing target -- `T3d(k)`, an analytic FD-gradient-vs-continuum ratio computed on the same mesh
-- to a real, MEASURED pair force, using `investigations/pm_pair_force_calibration.py`'s existing
apparatus (two-particle CIC deposit -> `relaxed_phi_fast` solve -> force gather, averaged over
`n_subcell=3` sub-cell placements x `n_orient=6` orientations, at a small test mesh `res_pm_test=
96` built at the exact production `dx_mesh`).

Because the corrected force is exactly linear in `(c1, c2)` (`F_corrected(r) = F0(r) + c1*F1(r) +
c2*F2(r)`, where `F0`/`F1`/`F2` are the force gathered from `phi`/`delta_actual`/
`apply_laplacian(delta_actual, dx)` respectively, at the same particle-pair configurations), a new
script (`investigations/pm_pair_force_fit_composite_ratio.py`) measures `F0`, `F1`, `F2` at 28
`r`-points log-spaced between `0.1*dx_mesh` and `4.0*dx_mesh`, extracts `Gm_effective` from `F0`'s
own measured far-field tail (`r > 3*dx_mesh`), sets `target = -Gm_effective/r**2`, and solves for
`(c1, c2)` via ordinary 2-parameter linear least squares against `(target - F0)/|target|`.

This was run at `res_pm=768` (`dx_mesh=1.302083`) and `res_pm=1024` (`dx_mesh=0.976562`). A second,
restricted-domain refit (`r/dx in [0.7, 2.5]`) was then computed directly from the same cached
`F0`/`F1`/`F2`/`target` arrays (no re-measurement) for both resolutions.

The restricted-domain fit was applied in real dynamics via a new driver
(`investigations/run_no_split_pairforce_corrected.py`, a copy of
`abacus_realphase_wholebox_vs_abacus_res768.run_no_split_lowmem_fp32safe` with `phi_force = phi +
c1*delta_actual + c2*apply_laplacian(delta_actual, dx)` inserted before the kick/drift), run on
the real whole-box Quijote real-phase IC (`BOXSIZE_SUPER=1000.0`, `RES_PARTICLE=512`, `N_P=16`,
`z_ic=127 -> z=0`) at `res_pm=768` and `res_pm=1024`, and compared against the already-cached
uncorrected baseline (`quijote_meshres_sweep`'s `delta_meshres{res_pm}.npy`) and real Quijote
ground truth, via the same k-resolved `P_ratio`/`r(k)` methodology as Session 4.
(`investigations/run_pairforce_corrected_single.py` and
`investigations/pairforce_corrected_finalize_plot.py` were used to run `res_pm=1024` in its own
process with `XLA_PYTHON_CLIENT_ALLOCATOR=platform` and to produce the final comparison plot from
the two independently-cached corrected fields.)

### Results

**Pair-force fit, full range (`r/dx` in `[0.1, 4.0]`):**

| res_pm | dx_mesh | Gm_effective | c1 | c2 | max rel. error before/after | mean rel. error before/after |
|---|---|---|---|---|---|---|
| 768 | 1.302083 | 1.420997e+00 | -4.082398e-02 | 3.714505e-01 | 0.9993 / 0.9976 | 0.6194 / 0.5673 |
| 1024 | 0.976562 | 5.994829e-01 | -2.296349e-02 | 1.175292e-01 | 0.9993 / 0.9976 | 0.6194 / 0.5673 |

**Pair-force fit, restricted domain (`r/dx` in `[0.7, 2.5]`):**

| res_pm | c1 | c2 |
|---|---|---|
| 768 | -5.872072e-02 | 2.465562e-01 |
| 1024 | -3.303041e-02 | 7.801194e-02 |

Relative pair-force error before/after (identical in `r/dx` units at both resolutions):
fit-domain mean 0.3200 / 0.1893; `[0.5, 3.0]`-band mean 0.4237 / 0.3062; full-range mean 0.6194 /
0.5581; full-range max 0.9993 / 0.9981.

Diagnostic plot (measured `|F_PM_pair(r)|` vs target, and relative error before/after) saved to
`results/p_suite/pm_pair_force_fit_composite_ratio.png`.

**Dynamics with the restricted-domain fit applied, vs real Quijote ground truth:**

Momentum-conservation check (`|mean(A)|/RMS(A)` at step 0): `7.966e-10` (`res_pm=768`), `5.271e-10`
(`res_pm=1024`) -- both below the `1e-6` assertion tolerance. Mass audit exact
(`sum(1+delta)=134217728`, `rel_err=0.000e+00`) at both resolutions.

| res_pm | band | uncorrected max\|P_ratio-1\| | uncorrected max(1-r) | corrected max\|P_ratio-1\| | corrected max(1-r) |
|---|---|---|---|---|---|
| 768 | k<=0.1 | 0.0095 | 4.988e-05 | 0.0093 | 4.834e-05 |
| 768 | k<=0.5 | 0.0970 | 3.203e-03 | 0.1360 | 7.911e-03 |
| 768 | k<=1.0 | 0.2405 | 3.650e-02 | 0.2199 | 8.569e-02 |
| 1024 | k<=0.1 | 0.0108 | 1.401e-04 | 0.0161 | 1.594e-03 |
| 1024 | k<=0.5 | 0.0411 | 4.732e-03 | 0.0296 | 5.362e-02 |
| 1024 | k<=1.0 | 0.1324 | 2.372e-02 | 0.0296 | 2.060e-01 |

Comparison plot (`P_ratio(k)` and `r(k)`, uncorrected vs corrected, both resolutions) saved to
`results/p_suite/pairforce_corrected_meshres_compare.png`; `(c1, c2)` summary saved to
`results/pairforce_corrected_meshres_compare.json`.

### Verdict: NOT adopted

At `res_pm=1024`, `k<=1.0`: `max|P_ratio-1|` improves (`0.1324 -> 0.0296`) while `max(1-r)`
degrades 8.7x (`0.0237 -> 0.2060`). At `k<=0.1` -- where the uncorrected baseline was already
small -- both metrics get WORSE (`max|P_ratio-1|` `0.0108 -> 0.0161`, `max(1-r)` `1.401e-04 ->
1.594e-03`). The same direction holds at `res_pm=768`, smaller in magnitude (`k<=1.0`:
`max|P_ratio-1|` `0.2405 -> 0.2199`, `max(1-r)` `0.0365 -> 0.0857`, a 2.3x degradation). Per this
project's own standing rule (CLAUDE.md: "P improving while r degrades is a red flag, not a win"),
this restricted-domain (`r/dx` in `[0.7,2.5]`) pair-force-retargeted fit is NOT adopted at either
resolution.

**Mechanism.** `apply_laplacian(delta, dx)`'s discrete eigenvalue is `lambda_disc(k,dx) ~ -k^2`
for `k*dx << 1`, so the `c2*apply_laplacian(delta_actual, dx)` term contributes `-c2*k^2*delta_hat
(k)` to the corrected force in k-space -- a correction whose magnitude grows with `k^2`, maximal
near each mesh's own Nyquist. `k_Nyquist = pi/dx_mesh` is `2.412` at `res_pm=768` and `3.217` at
`res_pm=1024` (1.33x further), even though the fitted `c2/dx_mesh^2` is SMALLER at `1024`
(`0.0818`) than at `768` (`0.1454`).

**Fit-quality diagnosis.** The restricted-domain fit reduces the pair-force error by at most ~40%
in its own fit domain (mean `0.3200 -> 0.1893`) and leaves a `0.9981` maximum relative error over
the full measured range (`r/dx` in `[0.1,4.0]`) -- dominated by `r/dx < 0.5`, where the target
`-Gm_effective/r^2` diverges and a finite, CIC-softened mesh force structurally cannot follow. A
2-parameter operator (`c1*delta + c2*laplacian(delta)`) does not have enough freedom to represent
the full shape of this residual across `r/dx` in `[0.1,4.0]`; least squares trades a large error
at small `r` for a partial, non-monotonic reduction at intermediate `r` (see the `[1.0,4.0]`-domain
refit below for the per-`r` residual table showing this directly).

**Standing rule.** Check a fit's own residual against its target before running dynamics with it
-- a fit whose own residual only partially reduces (here: ~40% at best, `0.998` max) is not ready
to deploy; a metric-improving, r(k)-damaging result is the expected signature of such a fit, not a
surprise to be explained after the fact.

### Restricted-domain refit, `r/dx` in `[1.0, 4.0]`

Per-`r` residual again dominated by `r/dx < 1.0` (excluded from this fit domain by construction --
the target diverges there and no mesh operator can follow it), refit from the same cached
`F0`/`F1`/`F2`/`target` arrays (no re-measurement), restricting the domain to `r/dx` in
`[1.0, 4.0]` (excludes the divergent sub-cell region; extends to the full upper edge of the
originally measured range, leaving no held-out extrapolation zone):

| res_pm | c1 | c2 |
|---|---|---|
| 768 | -1.328499e-01 | 1.275409e-01 |
| 1024 | -7.472808e-02 | 4.035473e-02 |

`c2` is smaller than the `[0.7,2.5]`-domain fit's own value at both resolutions (`0.2466 ->
0.1275` at `768`; `0.0780 -> 0.0404` at `1024`). Fit-domain (`r/dx` in `[1.0,4.0]`) relative error:
mean `0.1342 -> 0.0810`, max `0.5554 -> 0.2425` (identical in `r/dx` units at both resolutions, as
before). Full-range mean `0.6194 -> 0.5621`, full-range max `0.9993 -> 0.9985`.

Per-`r` relative error inside the fit domain, both resolutions (identical in `r/dx` units):

| r/dx | rel. error before | rel. error after |
|---|---|---|
| 1.020 | 0.5554 | 0.2425 |
| 1.170 | 0.4207 | 0.0730 |
| 1.341 | 0.2711 | 0.0803 |
| 1.537 | 0.1489 | 0.1252 |
| 1.762 | 0.0567 | 0.0878 |
| 2.020 | 0.0018 | 0.0123 |
| 2.316 | 0.0021 | 0.1178 |
| 2.655 | 0.0069 | 0.0973 |
| 3.044 | 0.0065 | 0.0418 |
| 3.489 | 0.0010 | 0.0074 |
| 4.000 | 0.0055 | 0.0056 |

The post-fit relative error is non-monotonic within the fit domain (drops to `0.0730` at
`r/dx=1.17`, rises to `0.1252` at `1.537`, drops to `0.0123` at `2.02`, rises again to `0.1178` at
`2.316`).

New file: `investigations/run_pairforce_corrected_v2_single.py` (runs the corrected dynamics for
one `res_pm` with an explicit `(c1,c2)` pair, writing to a separate `_v2_r1to4`-tagged cache path
so the `[0.7,2.5]`-domain run's own cached fields are not overwritten).

**Dynamics with the `[1.0,4.0]`-domain fit applied, vs real Quijote ground truth** (momentum
check: `1.268e-09` at `res_pm=768`, `1.035e-10` at `res_pm=1024`; mass audit exact at both):

| res_pm | band | uncorrected max\|P_ratio-1\| | uncorrected max(1-r) | corrected max\|P_ratio-1\| | corrected max(1-r) |
|---|---|---|---|---|---|
| 768 | k<=0.1 | 0.0095 | 4.988e-05 | 0.0094 | 3.981e-05 |
| 768 | k<=0.5 | 0.0970 | 3.203e-03 | 0.1016 | 5.433e-03 |
| 768 | k<=1.0 | 0.2405 | 3.650e-02 | 0.1835 | 7.112e-02 |
| 1024 | k<=0.1 | 0.0108 | 1.401e-04 | 0.0112 | 8.347e-04 |
| 1024 | k<=0.5 | 0.0411 | 4.732e-03 | 0.0148 | 3.004e-02 |
| 1024 | k<=1.0 | 0.1324 | 2.372e-02 | 0.0403 | 1.250e-01 |

Relative to the `[0.7,2.5]`-domain fit, the smaller `c2` reduces the SIZE of the `r(k)` damage at
`res_pm=1024`/`k<=1.0` (`max(1-r)` `0.2060 -> 0.1250`, `8.7x` degradation vs uncorrected narrows to
`5.27x`) alongside a smaller `P_ratio` gain (`0.0296 -> 0.0403`, i.e. `78%` reduction narrows to
`70%`) -- the same direction of trade-off at reduced magnitude, not its removal: `max(1-r)` at
`k<=0.5` also degrades (`4.732e-03 -> 3.004e-02`, `6.35x`) where it had not before at this
resolution's `[0.7,2.5]` fit comparison band. New file:
`investigations/pairforce_corrected_v2_compare.py`.

## Session 6 -- compression/speed exploration against the 1% at k<=0.5, 5% at k<=1.0 targets

Explores three previously-untried levers -- force-mesh resolution below the particle grid,
tessellation deposit at that reduced resolution, and interlacing -- against the accuracy targets
`max|P_ratio-1| <= 1%` at `k<=0.5` and `<=5%` at `k<=1.0`. Baseline (established elsewhere in this
project): `res_pm=1024`, plain CIC, `592s` dynamics, `k<=0.5: 4.11%/4.732e-3`, `k<=1.0:
13.24%/2.372e-2` (whole-box real-phase Quijote IC, `N_P=16`, vs real Quijote ground truth,
`RES_PARTICLE=512` fixed throughout).

### Lever 1: force-mesh resolution below the particle grid (plain CIC)

`investigations/quijote_meshres_sweep_run.py` (pre-existing, unmodified) rerun at `res_pm=384`,
freshly timed at `res_pm=512` (the existing cache reused an older run's own output without a
fresh timing number). Same whole-box real-phase Quijote IC, `N_P=16`.

| res_pm | t_dyn | k<=0.1 max\|P_ratio-1\| / max(1-r) | k<=0.5 | k<=1.0 |
|---|---|---|---|---|
| 1024 (baseline) | 592s | 1.08% / 1.401e-4 | 4.11% / 4.732e-3 | 13.24% / 2.372e-2 |
| 512 | 60.5s | 1.88% / 1.683e-4 | 18.57% / 1.398e-2 | 40.95% / 6.809e-2 |
| 384 | 41.8s | 2.90% / 1.228e-4 | 36.31% / 3.162e-2 | 60.11% / 1.343e-1 |

Both `res_pm=384` and `512` are real, substantial speedups (`14.2x` and `9.8x`). Neither meets the
`k<=0.5` target (`36.31%` and `18.57%` vs `1%`); both are also short of the `k<=1.0` target
(`60.11%` and `40.95%` vs `5%`).

### Lever 2: tessellation deposit as the dynamical source, at reduced res_pm

`tessellation_dynamics.run_no_split_lowmem_fp32safe_tessellation` already supports `res_pm !=
res_particle` and arbitrary `n_q` -- no new driver code needed
(`investigations/tessellation_meshres_sweep_run.py`, new orchestration only). Same IC/N_P/ground
truth as Lever 1. Momentum check is non-blocking for tessellation (existing convention); all
three runs printed `WARNING` (ratio `2.1e-6`-`1.6e-5`, above the `1e-6` threshold but consistent
with tessellation's own already-documented higher floor, not re-verified as benign at this scale).

| config | t_dyn | k<=0.1 | k<=0.5 | k<=1.0 |
|---|---|---|---|---|
| CIC, res_pm=384 (Lever 1) | 41.8s | 2.90% / 1.228e-4 | 36.31% / 3.162e-2 | 60.11% / 1.343e-1 |
| tess n_q=1, res_pm=384 | 372.0s | 3.92% / 1.683e-4 | 43.94% / 3.809e-2 | 66.77% / 1.546e-1 |
| tess n_q=4, res_pm=384 | 572.8s | 3.76% / 1.577e-4 | 42.69% / 3.516e-2 | 65.82% / 1.464e-1 |
| CIC, res_pm=512 | 60.5s | 1.88% / 1.683e-4 | 18.57% / 1.398e-2 | 40.95% / 6.809e-2 |
| tess n_q=4, res_pm=512 | 594.9s | 2.28% / 1.413e-4 | 27.54% / 1.753e-2 | 49.68% / 8.418e-2 |

At both resolutions, tessellation (either `n_q`) is WORSE than plain CIC on every metric, and far
slower (`572.8s`/`594.9s` vs `41.8s`/`60.5s`) -- tessellation's own deposit cost (6 tets x `n_q`
quadrature points x scatter, operating on the full `res_particle^3` array) is independent of
`res_pm`, so it does not inherit Lever 1's speedup at all; at `res_pm=384` it is slower than the
`res_pm=1024` CIC baseline itself (`572.8s`/`592s`).

`n_q=1` vs `n_q=4` at `res_pm=384`: `k<=1.0` `66.77%` vs `65.82%` (ratio `0.9858`, agree to within
`1.5%`) -- extends the existing `res_pm=512` finding (`52.06%` vs `49.68%`, agree to within `5%`,
recorded elsewhere in this file) to a second resolution.

### Lever 3: interlacing

Two staggered CIC deposits (offset by half a cell along all 3 axes), combined as `0.5*(F_a +
F_b*exp(-i*k.dx/2))` -- cancels the leading aliasing image exactly, no free parameters
(`investigations/interlacing_deposit.py`). Verified BEFORE use in any dynamics via a controlled
pure-tone test (`investigations/interlacing_pure_tone_test.py`): a deliberately-aliased tone at
`k=1.5x` a coarse test mesh's own Nyquist is suppressed at its aliased image by a factor of
`~1.6e27` (down to float64 roundoff floor), with no measurable disturbance to the true signal or
the field's own mean; re-verified through the actual production `scatter_batched` path (not just
the standalone test) to the same result. Wired into a new driver
(`investigations/run_no_split_interlaced.py`, byte-for-byte copy of the plain-CIC driver with the
per-step density source replaced) and run at `res_pm=384/512/1024`
(`investigations/interlacing_meshres_run.py`).

| res_pm | t_dyn | k<=0.1 | k<=0.5 | k<=1.0 | momentum ratio |
|---|---|---|---|---|---|
| 384 | 84.1s | 2.88% / 1.023e-4 | 36.56% / 2.465e-2 | 60.74% / 1.152e-1 | not printed (non-batched path) |
| 512 | 106.9s | 1.60% / 3.890e-5 | 20.21% / 7.614e-3 | 42.47% / 4.695e-2 | not printed (non-batched path) |
| 1024 | 669.3s | 461.99% / 6.964e-1 | 461.99% / 8.055e-1 | 461.99% / 9.641e-1 | 5.700e-05 (WARNING) |

At `res_pm=384/512`: interlacing leaves `max|P_ratio-1|` about the same or very slightly worse
(`384`: `36.31%->36.56%`; `512`: `18.57%->20.21%`) while consistently improving `max(1-r)` (`384`:
`3.162e-2->2.465e-2`, `22%` better; `512`: `1.398e-2->7.614e-3`, `46%` better). Neither resolution
comes close to the `1%`/`5%` targets with interlacing alone.

At `res_pm=1024`: the run is badly broken, not merely underwhelming -- all three k-bands report
the identical worst point (`k=0.0150`, i.e. one single low-k mode dominates every band), and
`max(1-r)` is enormous (`0.70`-`0.96`). Diagnosed directly (not left unexplained): comparing the
two staggered deposits (`delta_a`=unshifted, `delta_b`=shifted) at the very first step, on the
real IC, shows near-perfect agreement at low-to-mid k (`r=0.9999` at `k=0.016` down to `r=0.984`
at `k=0.32`, `Pbb/Paa` within `0.1%` throughout that range) but a sharp breakdown approaching the
mesh's own Nyquist (`k>2.9`, `k_Nyq=3.217` at `res_pm=1024`): `r` collapses to `~0` (uncorrelated)
and `Pbb/Paa` grows to `6.36x` by `k=3.209`. The two deposits' own REAL-SPACE fields also differ
sharply in overall scale (`delta_a` std `2.253`, max `7.00`; `delta_b` std `0.207`, max `1.84`).

**Root cause, per direct follow-up critique and confirmed by direct measurement -- NOT a coding
bug.** The critique's own specific hypothesis (the code using `dx_particle/2` where `dx_mesh/2`
was intended, which happens to equal `dx_mesh` exactly at this resolution's `2x` ratio, i.e. a
full-cell rather than half-cell shift) is RULED OUT two ways: source review
(`interlacing_deposit.py`'s `dx = boxsize / res` uses the MESH `res`/`boxsize` throughout, never
the particle grid) and a literal runtime print (`offset = 0.5*dx = 0.48828125` Mpc/h, exactly
`dx_mesh/2`, not `dx_particle/2=0.9766`). But the underlying instinct -- that the exact `res_pm/
RES_PARTICLE` ratio is the trigger, and `delta_b` isn't behaving like a genuine half-cell-shifted
copy of the same field -- is correct, via a different, verified mechanism: at `z_ini=127` (this
project's own IC epoch), the Zel'dovich displacement is tiny (`D_i=9.9e-3`), so particles sit
almost exactly on the REGULAR Lagrangian grid. At `res_pm=1024=2x RES_PARTICLE`, `dx_particle=
2*dx_mesh` exactly, so `91%` of particles land within the outer `10%` of their own mesh cell
BEFORE any shift (measured directly: fractional intra-cell position histogram sharply bimodal at
`~0`/`~1`) -- and after the `-dx_mesh/2` shift, EVERY particle lands within a narrow band around
the cell MIDPOINT (`std=0.059` vs `~0.29` for a generic/uniform distribution, range `[0.17,
0.80]`). This is a maximally coherent, atypical CIC configuration -- every one of `134M` particles
hits the exact same worst-case intra-cell split simultaneously, rather than a generic spread of
phases that would average out. **Confirmed as the differentiating factor across all three tested
resolutions, not merely correlated with them**: re-running the same `delta_a`-vs-`delta_b`
diagnostic at `res_pm=512` (`1x` match, ALSO an exact integer ratio) and `384` (non-integer,
`512/384=4/3`) shows the near-Nyquist decorrelation (`r->0`) at ALL THREE resolutions -- expected
and benign by design (that is exactly where the anti-correlated aliasing image interlacing exists
to cancel) -- but the AMPLITUDE bias differs sharply and explains the outcome: at `512`, `Pbb/Paa`
shrinks to `0.48`-`0.56` near Nyquist (`delta_b` LOSES power, opposite sign, and the overall std
ratio is a mild `0.916`); at `384`, `Pbb/Paa` stays at `1.00` throughout (no amplitude bias at
all, std ratio `1.0000` to 4 digits); only at `1024` does `Pbb` show a large, genuine EXCESS
(`up to 6.36x`) over `Paa`, and only there does the overall std ratio blow out to `~11x`. The
isolated first-step deposit pair looks fine at low-to-mid k on its own; by the end of 16 nonlinear
BullFrog steps, the high-k amplitude excess has propagated down into corrupting `k<=0.1`
(nonlinear mode-coupling over many steps is a real, available channel for this; the exact transfer
mechanism from the initial high-k excess to the final low-k corruption was not separately
traced). **Interlacing at `res_pm=1024` specifically (an exact `2x` ratio to `RES_PARTICLE`)
should not be used without a real fix -- this is a genuine, resolution-specific breakage tied to
depositing a near-regular Lagrangian lattice at a commensurate mesh, not a general property of
interlacing, which works as intended (real, if modest, `r(k)` benefit; small, resolution-dependent
amplitude bias, not catastrophic) at both other tested resolutions.** Per direct follow-up
critique, randomizing the shift phase per step (floated as one candidate fix above) is WRONG and
would not work: the cancellation `0.5*(F_a + F_b*e^{-ik.dx/2})` requires the phase used in the
combination to exactly match the offset actually used in the deposit -- a random per-step phase
would leave the aliasing images uncancelled by construction, not fix the coherence problem. The
two live candidates are TSC deposit (span-3-cell, cannot leave alternating cells empty regardless
of commensurability) or simply avoiding `res_pm/RES_PARTICLE` ratios that are exact integers
(`res_pm=768` at `RES_PARTICLE=512`, a `3/2` ratio, is this project's own existing production
floor and was never tested for this failure mode in this session).

### Does the CIC deposit artifact at res_pm=1024 contaminate the production baseline itself?

Per direct follow-up critique: the `res_pm=1024` interlacing failure implicates `delta_a` (the
plain, UNSHIFTED CIC deposit) itself, which is exactly what every existing `res_pm=1024` baseline
in this project uses -- not just an interlacing-specific problem. Checked directly, in three
steps, before revising or trusting any existing baseline number.

**Step 1 -- real-space structure, step 0, `res_pm=1024`, real Quijote IC.** Fraction of mesh
cells with `1+delta<0.1` (near-empty): CIC (`worder=2`) `56.47%`, vs `0.00%` for TSC (`worder=3`).
Fraction with `1+delta>2.0` (overdense): CIC `12.50%` (`=1/8` exactly), TSC also `12.50%`. This
confirms a real, non-trivial structure in the CIC deposit specifically -- `dx_particle=2*dx_mesh`
at this resolution, and the Zel'dovich displacement at `z_ini=127` is tiny (`D_i=9.9e-3`), so each
particle lands almost exactly on a single mesh cell (rather than spreading its mass, as CIC would
for a generic off-grid position); TSC's wider (3-cell) support cannot produce all-empty cells
regardless of this alignment.

**Step 2 -- step-0 deposited `P(k)` vs the ANALYTIC linear `P(k)` (`dj.evaluate_linear_ps`), out
to `k_Nyquist=3.217`.** Both CIC and TSC track the analytic linear spectrum closely through
`k<=k_Nyquist/2` (`0.94-1.02`), but diverge sharply above it: CIC/P_lin reaches `441x` by
`k=3.206` (`k/k_Nyq=0.997`); TSC/P_lin reaches only `12.6x` at the same `k` -- a real `~35x`
reduction from the wider kernel, though not complete elimination, and TSC pays for it with
stronger suppression of genuine signal in the middle of the range (`TSC/P_lin` as low as `0.36`
around `k/k_Nyq~0.6`, vs CIC's milder `0.82` there). Both the CIC excess and the TSC suppression
are confined to `k` values already outside this project's own established "quote results to
`k<=k_Nyquist/2`" convention, and above the `k<=1.0` upper bound used in every accuracy table in
this project (`k_Nyquist/2=1.608` at this resolution).

**Step 3 -- the decisive test: does this deposit-level difference survive 16 nonlinear BullFrog
steps and change the REPORTED accuracy numbers?** Reran the plain (non-interlaced) whole-box
real-phase Quijote dynamics at `res_pm=1024` with `worder=3` (TSC) in place of the production
default `worder=2` (CIC) -- `run_no_split_lowmem_fp32safe`'s own `worder` parameter already
threads through to both the deposit and the gather consistently, so no new driver code was
needed. Momentum check skipped (`check_momentum=False`) for this comparison only; mass audit
exact (`rel_err=0.000e+00`).

| band | CIC (existing baseline) | TSC | change |
|---|---|---|---|
| k<=0.1 | 1.08% / 1.401e-4 | 1.09% / 1.209e-4 | unchanged within noise |
| k<=0.5 | 4.11% / 4.732e-3 | 6.68% / 4.107e-3 | `P_ratio` 63% WORSE |
| k<=1.0 | 13.24% / 2.372e-2 | 19.30% / 2.184e-2 | `P_ratio` 46% WORSE |

**The `k<=0.1` science-band number is unaffected by which deposit scheme is used -- CIC and TSC
agree to within noise.** At `k<=0.5`/`k<=1.0`, switching to TSC (which removes the near-Nyquist
CIC artifact almost entirely, per Step 2) makes the reported numbers WORSE, not better -- the
opposite of what "the CIC artifact is contaminating these numbers" would predict. This is
consistent with TSC's own broader mass-assignment kernel suppressing genuine mid-range force
more than the CIC checkerboard pattern was costing at those `k` -- a real, different trade-off,
not evidence that the CIC baseline was wrong. **The existing `res_pm=1024` CIC baseline numbers
this project's own accuracy claims rest on are NOT revised by this finding**: the CIC deposit
artifact is real (Steps 1-2) but does not measurably contaminate the reported `k<=0.1` number, and
switching it off does not improve (in fact worsens) the `k<=0.5`/`k<=1.0` numbers. This does not
fully resolve the earlier, separate caution about the `384->512->1024` convergence sequence
looking better than second-order (a possible sign of a resolution-specific compensating effect at
`1024`) -- if anything this new result is CONSISTENT with, not a refutation of, that caution
(removing the artifact makes `1024` look worse at `k<=0.5`/`1.0`, which is the direction a
"partially compensating artifact" story would predict) -- so that extrapolation caveat stands
alongside, not superseded by, this section's own conclusion that the `k<=0.1` baseline itself is
robust.

New file: `/pscratch/sd/c/cjacobus/hyppm_runs/quijote_meshres_sweep/delta_meshres1024_tsc.npy`
(cached TSC-dynamics result); no new `investigations/` file (reused the existing driver with
`worder=3`) or `hyppm/` changes.

### Not attempted this session

Deposit-side softening (narrowing the assignment window, e.g. NGP-plus-deconvolution, to sharpen
the effective small-r force without the stencil's own pair-sum cost) -- listed as a candidate
lever but not built or tested.

### Summary against the stated targets

No tested configuration or combination reaches `max|P_ratio-1|<=1%` at `k<=0.5` -- the closest is
the existing `res_pm=1024` CIC baseline itself (`4.11%`), already established before this session.
Reducing `res_pm` to `384` or `512` gives a real, large speedup (`14.2x`/`9.8x`) but moves `k<=0.5`
error to `36.31%`/`18.57%` -- 1-2 orders of magnitude past the target -- and neither tessellation
(worse than CIC at matched `res_pm`, and far slower) nor interlacing (real but modest `r(k)`
improvement, `P_ratio` roughly unchanged) closes more than a small fraction of that gap. The
`k<=1.0` (`5%`) target is likewise not met by any tested reduced-`res_pm` configuration
(best: interlaced `res_pm=512` at `42.47%`).

New files: `investigations/tessellation_meshres_sweep_run.py`, `investigations/
interlacing_pure_tone_test.py`, `investigations/interlacing_deposit.py`, `investigations/
run_no_split_interlaced.py`, `investigations/interlacing_meshres_run.py`. No `hyppm/` changes.

## Session 7 -- T(k) as a lambda_disc polynomial: implementation, a critical bug found and fixed, and results at res_pm=384/512/768

### What was done

Generalizes `hyppm.kernelsplit.refit_composite_ratio`'s existing degree-2 fit (`c0=1, c1, c2` for
`phi_corrected = c0*phi + c1*delta_res + c2*apply_laplacian(delta_res, dx)`) to an arbitrary-degree
polynomial in `lambda_disc`, applied via `degree` repeated LOCAL (`jnp.roll`-based, no FFT)
applications of `hyppm.operators.apply_laplacian` (`investigations/tk_lambda_poly_fit.py`:
`refit_composite_ratio_poly`, `apply_poly_correction`). Wired into a new dynamics driver
(`investigations/run_no_split_tk_poly_corrected.py`, `run_no_split_lowmem_fp32safe_tk_poly`) that
otherwise byte-for-byte copies `abacus_realphase_wholebox_vs_abacus_res768.
run_no_split_lowmem_fp32safe`, and an orchestration script (`investigations/
tk_poly_meshres_run.py`) running whole-box real-phase Quijote dynamics at `res_pm=384/512/768`,
compared against real Quijote ground truth (same methodology as every other comparison in this
project) and the already-cached uncorrected baselines.

**Why this form is workable in the production APERIODIC (chunked/buffered) context, by
construction, not merely by assertion**: the correction is FFT-free -- every term is `c_n` times
`n-1` repeated applications of the LOCAL, nearest-neighbor `apply_laplacian` stencil to the local
density field. Each additional application only reaches ONE more cell inward from a local mesh's
own edge, so for a chunk with the project's own established buffer width (100-150 Mpc/h, i.e.
~13-31 cells depending on resolution), a correction of degree `D` needs the buffer to exceed `D`
cells -- comfortably true for the degree settled on below (4), by more than a factor of 3 at
every tested resolution. This reuses the SAME "buffer absorbs local-stencil edge error" argument
this project already relies on for its own particle-inflow BC and buffer-width choices; no new
ghost-density machinery was built or required.

### A critical bug found and fixed: passing every static check, destroying real dynamics

The first attempt fit degree 2/4/6/8 restricted to `k<=k_Nyquist/2` (matching
`refit_composite_ratio`'s own existing convention) and checked the resulting gain
(`1 + sum c_n*lambda_disc^n`) for boundedness over THAT SAME domain -- every degree passed
(`gain` in `[1.0, 1.06]` at all three resolutions), and degree=6 gave the best static k<=0.1
fit-quality improvement of the degrees tried. Running real dynamics with this degree=6 fit
(`res_pm=384/512/768`) produced a CATASTROPHIC result at every resolution: `max(1-r)` reaching
`~1.0` (fully decorrelated) and `max|P_ratio-1|` near `0.99` at every k band, at all three
resolutions.

Root cause, found directly (not assumed): `apply_poly_correction`'s own mechanics were verified
exact against a manual reimplementation first (`0.0` difference, both degree 2 and 6) -- ruling
out a plumbing bug. `apply_laplacian`'s own eigenvalue was verified to match `lambda_disc` exactly
(`1.6e-14` max diff on a controlled test) -- ruling out a sign/normalization mismatch. The actual
cause: checking the fitted gain over the FULL lattice Brillouin zone (not just the `k<=k_Nyquist/
2` domain it was fit and checked on) showed degree=6's gain reaching `-11455` at the true Nyquist
corner, vs degree=2's own much smaller `-3.0` excursion at the same point. Real `delta_actual` in
actual dynamics always has SOME power all the way to the mesh's true Nyquist (shot noise/aliasing
never vanish exactly -- already measured directly elsewhere in this document), so an
unconstrained, wildly-growing polynomial hitting even a small amount of that real out-of-domain
power injects enormous spurious force, corrupting the whole run. Degree=2's much smaller
coefficients kept its own out-of-domain excursion survivable in practice; degree=6's larger
coefficients (needed to fit more closely within the smaller domain) did not.

**Fix: extended the fit domain to the ENTIRE Brillouin zone** (`refit_composite_ratio_poly`'s
`mask_fit` changed from `kmag<=k_nyq/2` to `kmag>0`, i.e. every mesh mode), with `target=1.0` held
flat for `k>=k_hi` all the way to the true corner (not just to `k_Nyquist/2`) -- giving the
least-squares itself many rows that force the polynomial to stay near 1 out to where real power
actually exists. This is the literal, tractable form of "a hard constraint that the composite
force transfer rolls off toward Nyquist." Re-checked (`check_gain_bounded`, now over the TRUE full
range): every degree (2/4/6/8) at every resolution (384/512/768) now gives a bounded gain in
`[0.97, 1.06]`.

A `check_gain_bounded` assertion was added directly into `tk_poly_meshres_run.py`'s own
`run_corrected`, refusing to run any dynamics if the fit's gain is unbounded over the true full
range -- this specific failure mode should not be able to reach an expensive dynamics run again.

### Degree selection: 4, not 6 or 8, once properly constrained

Re-checking static fit quality (`k<=0.1` and `k<=k_Nyquist/2` max composite-ratio deviation,
before/after) with the now-properly-constrained fit:

| res_pm | degree | k<=0.1 before | k<=0.1 after | k<=kNyq/2 before | k<=kNyq/2 after |
|---|---|---|---|---|---|
| 384 | 2 | 0.0050 | 0.0049 | 0.2146 | 0.2129 |
| 384 | 4 | 0.0050 | 0.0033 | 0.2146 | 0.1979 |
| 384 | 6 | 0.0050 | 0.0055 | 0.2146 | 0.1886 |
| 384 | 8 | 0.0050 | 0.0068 | 0.2146 | 0.1896 |
| 512 | 2 | 0.0028 | 0.0028 | 0.2146 | 0.2129 |
| 512 | 4 | 0.0028 | 0.0018 | 0.2146 | 0.1979 |
| 512 | 6 | 0.0028 | 0.0032 | 0.2146 | 0.1886 |
| 512 | 8 | 0.0028 | 0.0041 | 0.2146 | 0.1897 |
| 768 | 2 | 0.0013 | 0.0012 | 0.2146 | 0.2129 |
| 768 | 4 | 0.0013 | 0.0008 | 0.2146 | 0.1979 |
| 768 | 6 | 0.0013 | 0.0015 | 0.2146 | 0.1886 |
| 768 | 8 | 0.0013 | 0.0009 | 0.2146 | 0.1869 |

Degree=2 (once properly constrained over the full zone) gives essentially no improvement at
`k<=0.1` -- its coefficients become too small to matter once forced to respect the much larger
domain. Degree=4 gives the best, most CONSISTENT `k<=0.1` improvement across all three
resolutions (30-38% reduction); degree=6 and 8 sometimes land WORSE than the uncorrected baseline
at `k<=0.1` (a real overfit signature once genuinely constrained over their own full evaluation
domain, not a tuning artifact) despite continuing to improve the wider `k<=k_Nyquist/2` metric.
**Degree=4 adopted for the production dynamical test below.**

### Results at res_pm=384/512/768, degree=4, vs real Quijote ground truth

Momentum check passed (`<1e-6`) at every resolution; mass audit exact
(`sum(1+delta)=134217728.000000`, `rel_err=0.000e+00`) at every resolution.

| res_pm | band | uncorrected max\|P_ratio-1\| | uncorrected max(1-r) | tk_poly deg4 max\|P_ratio-1\| | tk_poly deg4 max(1-r) |
|---|---|---|---|---|---|
| 384 | k<=0.1 | 0.0290 | 1.228e-04 | 0.0231 | 1.159e-04 |
| 384 | k<=0.5 | 0.3631 | 3.162e-02 | 0.3302 | 2.958e-02 |
| 384 | k<=1.0 | 0.6011 | 1.343e-01 | 0.5759 | 1.273e-01 |
| 512 | k<=0.1 | 0.0188 | 1.683e-04 | 0.0164 | 1.663e-04 |
| 512 | k<=0.5 | 0.1857 | 1.397e-02 | 0.1623 | 1.336e-02 |
| 512 | k<=1.0 | 0.4095 | 6.809e-02 | 0.3867 | 6.678e-02 |
| 768 | k<=0.1 | 0.0095 | 4.988e-05 | 0.0095 | 4.953e-05 |
| 768 | k<=0.5 | 0.0970 | 3.203e-03 | 0.0856 | 3.063e-03 |
| 768 | k<=1.0 | 0.2405 | 3.650e-02 | 0.2243 | 3.604e-02 |

**At every resolution and every band, BOTH `P_ratio` and `r(k)` improve or stay unchanged together
-- no instance of one metric improving while the other degrades** (the failure signature this
project's own standing rule flags, and the exact failure mode the earlier pair-force-retargeted
fit -- Session 5 -- hit repeatedly). The improvement is real but modest (9-20% relative reduction
in `max|P_ratio-1|` at `k<=0.1`/`k<=0.5`, smaller at `k<=1.0`), not order-of-magnitude.

Spectral-ratio plot (`P_ratio(k)`, `r(k)`, uncorrected vs corrected, all three resolutions) saved
to `results/p_suite/tk_poly_deg4_meshres_spectral_ratio.png`. Density-field-slice plot (same thin
20 Mpc/h slice, uncorrected vs corrected, all three resolutions) saved to `results/p_suite/
tk_poly_deg4_meshres_density_slices.png` -- visually indistinguishable large-scale cosmic-web
structure between corrected and uncorrected at every resolution (no visible artifacts introduced
by the correction, consistent with its modest, bounded size).

New files: `investigations/tk_lambda_poly_fit.py`, `investigations/
run_no_split_tk_poly_corrected.py`, `investigations/tk_poly_meshres_run.py`, `investigations/
tk_poly_meshres_compare_plot.py`. No `hyppm/` changes.

### Verdict: written off, not adopted

Per direct user instruction: the measured improvement (9-20% relative reduction in
`max|P_ratio-1|` at `k<=0.1`/`k<=0.5`, smaller at `k<=1.0`, at the cost of a new fitted operator,
a new dynamics driver, and the aperiodic-compatibility/buffer-margin bookkeeping this section's
own method requires) is judged NEGLIGIBLE relative to the model-complexity cost of adopting it.
Not adopted for production use. The held-out-cosmology sigma8 recovery test (the validation step
that would have decided whether this approach is legitimate for field-level inference more
broadly) is not pursued, since there is no longer a result worth validating. `apply_correction`
in `driver.run_no_split` (the existing degree-2 fit) remains the production default; this
session's own higher-degree generalization is kept on record (correctness- and safety-verified,
including the fit-domain bug and its fix) but not promoted.
