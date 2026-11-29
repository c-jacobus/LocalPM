# Fluid species prototype: pressureless (cold) Eulerian fluid next to the N-body

**Status (2026-11-21): PROTOTYPE, stage 1 of 2.** Built at the advisor's suggestion of an optional fluid component: first a
separate collisionless (pressureless) fluid, then an upgrade to carry temperature and pressure. Periodic box, prototype force,
not wired into the lightcone mosaic, nothing default changed in the engine. **Update (same day): limiters allowed for the fluid
only (user); the fluid's default advection is now second-order `muscl` (section 6). Section 7 compares every fluid description
against this architecture, SPH on the P3M cell list included.** Sections 2-3 record the first-order stage as measured.

Code: `hyppm/fluid/pressureless.py` (model), `hyppm/fluid/ics.py` (FFT Gaussian field + spectral 2LPT, prototype ICs only).
Gates: `investigations/fluid_gates.py` (F1, F2, F3) -> `results/gate_fluid_prototype.json`, figures
`figures/fluid_prototype_{pancake_D*,pk_res*_amp*,slices_res*_amp*}_<flux>.png`. Environment: hyperion.

## 1. Model

Two species share one potential. In BullFrog's time D with u = dx/dD:

    particles   x' = pi,                         pi' = -(g/D)(pi - A/D)
    fluid       rho' + div(rho u) = 0,           (rho u)' + div(rho u u) = -(g/D)(rho u - rho A/D)
    gravity     A = -grad phi,  lap phi = f_c delta_c + f_f delta_f,   f_c + f_f = 1

The fluid is the Eulerian form of the particles' own equation of motion without pressure, i.e. single-stream collisionless
matter. **It is not equivalent to particles after shell crossing**: it cannot multi-stream, so crossing streams merge (sticky
dust; mass piles into a few cells). Pressure, stage 2, is what turns that into a shock with a hot interior.

Discretisation (static regular mesh, cell i centred at i dx, the same points the CIC deposit uses):

* **Time:** BullFrog's DKD unchanged, with the particles' own (alpha, beta). Drift = pure advection over dD/2; kick =
  `rho u <- alpha rho u + beta rho A`. Exact in time for Zel'dovich flow; all error is spatial (F1: 8 vs 64 steps and
  4 vs 16 substeps give the same peak to < 1%).
* **Advection:** first-order unsplit **kinetic upwind flux** (Bouchut, Jin & Li 2003). Each cell sends q u_a^+ / q u_a^- at
  its own centre velocity. Mass and momentum are conservative to roundoff, positivity holds for Courant
  dtau/dx sum|u_a| <= 1, and there is **no limiter**. The advection is sub-cycled with a static count per half drift
  (scan / reverse-mode safe), and the run returns the Courant number it actually reached.
* **Gravity:** the matched-operator elliptic solve (7-point Laplacian symbol by FFT) + the 2nd-order central-difference
  gradient: the production pair `run_no_split` relaxes to. **This FFT is the prototype's stand-in for the production force,
  not a licence.** The production step is sourcing convf / split with `f_c delta_c + f_f delta_f`.
* **Momentum is exact for the two-species system.** The particles' CIC gather is the adjoint of their deposit, and the
  fluid's force sits on the same cells, so the total force is -rho_tot^T D G rho_tot = 0. F2 measures 1e-16.

## 2. The flux choice (measured; the reason the default is "kinetic")

Three first-order fluxes were built (`advect(flux=)`). They trade the two errors a cell-average scheme can make:

| flux | stagnation-point peak (F1, D = 0.5, N = 512, exact 1.667) | large scales: free stream dD = 0.5, fluid / particle P at k = 0.016 | z = 0, RES 128, fluid / DM P at k = 0.016 |
|---|---|---|---|
| `kinetic` (default) | 2.58 (+55%, one cell, does not converge pointwise) | 0.995 | 0.973 |
| `face` (mass-weighted u_f) | 1.70 (+2%) | 0.949 | 0.933 |
| `face_avg` ((u_i + u_i+1)/2) | 1.70 (+2%) | 0.950 | 0.929 |

* **Kinetic** is the only one whose summed mass flux equals the total momentum, so mass moves with its momentum on large
  scales. The cost: at a converging stagnation point the cell fills at its neighbour's centre velocity, about 2x the true
  face velocity. That gives a one-cell spike that pulls mass from its neighbours (`fluid_prototype_pancake_D1.0.png`).
* **The face fluxes** get the stagnation rate right, but their mass flux ~ rho (u + dx/2 du/dx) is biased in converging
  cells. Cosmic flows correlate that with density systematically, which gives a **flat large-scale power deficit that does
  not converge** (0.929 -> 0.933 from 128^3 to 256^3 at k = 0.04). It first looked like a nonlinear effect; the free-streaming
  test (no gravity) showed it is pure advection.
* **For field-level inference the large scales matter more, so `kinetic` is the default.** At second order both defects
  shrink as dx^2 (section 5).

## 3. Gates (all on the default kinetic scheme; `results/gate_fluid_prototype.json`)

**F1: 1-D Zel'dovich pancake vs the exact cell-averaged solution.** Pure-fluid universe, L = 100 Mpc/h, delta_L = 0.8 cos kq
(shell crossing at D = 1.25), a = 0.1 -> D_end, 8 steps. These are absolute quantities: rho in units of the mean, rho u in
Mpc/h.

| N | L1(rho) D = 0.5 | L1(rho u) D = 0.5 | L1(rho) D = 1.0 | peak D = 1.0 (exact cell avg 5.0) | particles max dx error D = 1.0 |
|---|---|---|---|---|---|
| 64 | 3.1e-2 | 0.23 | 0.117 | 7.9 | 0.27 Mpc/h |
| 128 | 1.6e-2 | 0.10 | 0.100 | 10.7 | 0.13 |
| 256 | 8.6e-3 | 0.055 | 0.071 | 13.4 | 0.067 |
| 512 | 4.4e-3 | 0.028 | 0.044 | 15.4 | 0.033 |

Convergence order of L1 is 0.92-0.96 at D = 0.5 and 0.5-0.7 at D = 1
(80% of the way to crossing). Mass is exact, Courant <= 0.45. PASS (gated as a convergent first-order scheme; the pointwise
peak is reported, not gated).

The particle run of the same wave is first order too (0.27 -> 0.033 Mpc/h). That is CIC-PM with one particle per cell:
the deposit of a displaced lattice is an upwind-like difference. BullFrog is exact in time, not in space; my first
expectation that the particles would be exact was wrong.

**F2: 3-D two-species box at z = 0.** L = 500 Mpc/h, Quijote CAMB spectrum, 2LPT at a = 0.1, 8 steps. The fluid fraction is
Omega_b / Omega_m = 0.154, and the fluid IC is the CIC deposit of the same 2LPT lattice.

Absolute checks:

* Linear sigma_8 is 0.8341 / 0.8344 against the band-limited table value 0.8332 / 0.8339 (RES 128 / 256).
* The evolved DM-only field has sigma 1.61 / 3.24, skewness 14.5 / 29.6 and max delta 158 / 850, a properly nonlinear
  z = 0 field. The fluid's skewness is 17 / 90, higher than the DM's because the sticky collapse concentrates mass.

Conservation:

* Fluid mass error is 0 to 1e-16, and the minimum rho is 0.08 / 0.04 (stays positive).
* Total two-species momentum is 1e-16 against pi_rms 6.
* The maximum Courant number is 0.19 / 0.26.

Power ratios P_b / P_a (r >= 0.998 at k <= 0.1 in every row):

| comparison | RES | k = 0.04 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|
| fluid / DM, same run | 128 | 0.964 | 0.906 | 0.786 | 0.685 | 0.569 |
| | 256 | 0.973 | 0.944 | 0.883 | 0.826 | 0.747 |
| DM with fluid / DM-only run | 256 | 1.003 | 1.001 | 0.997 | 0.995 | 0.990 |
| total matter with fluid / DM-only | 256 | 0.999 | 0.992 | 0.978 | 0.966 | 0.945 |
| linear control (amp 0.01): fluid / DM | 128 | 1.000 | 0.999 | 0.998 | 0.996 | 0.986 |
| | 256 | 1.000 | 1.000 | 0.999 | 0.999 | 0.997 |

What the table says:

* Conservation, calibration and the linear regime all pass.
* The nonlinear fluid / DM agreement fails the 1% target at the largest scales: -3.6% / -2.7% at k = 0.04. It converges
  slowly; the deficit at k = 0.1 roughly halves per doubling, 9.4% -> 5.6%.
* That is the first-order scheme's nonlinear numerical diffusion (~ |u| dx) plus sticky collapse. It is absent at amp 0.01,
  where |u| is 100x smaller.
* Part of the high-k difference is physical rather than an error: a pressureless fluid is not multi-streaming matter.
  Separating the two needs the second-order scheme.
* Cost (wall times include compilation): the fluid adds ~60-85% to the particle forward at equal mesh, 1.6 vs 1.0 s at 128^3
  and 3.5 vs 1.9 s at 256^3, with 5 / 11 advection substeps per half drift.

**F3: reverse-mode gradient** (IC -> two-species run -> sum w log(1 + rho_fluid), RES 32). AD vs central FD agrees to
1.4e-7 at eps = 1e-5. At larger eps the FD crosses CIC cell boundaries and upwind-switch kinks: 2e-4 at eps = 1e-3. The
same pattern shows in the IC deposit alone, so the gradient itself is correct. PASS.

## 4. Known limits of the prototype

1. **First order in space** (the kinetic scheme; superseded by section 6). Large-scale fluid power is 3-4% low at z = 0 for
   dx = 2-4 Mpc/h, and there is a one-cell overshoot at every convergence point. Both are scheme limits, not bugs.
2. The fluid IC is a CIC deposit of the particle lattice, which carries the CIC window from the start. The fluid and the
   particles also share ICs: no baryon-CDM relative velocity or transfer-function difference.
3. The prototype force (FFT, periodic) is not the production force. Open tiles, convf / split sourcing and the FFT-free ICs
   have not been ported.
4. The substep count is static and the Courant number is only reported (max seen 0.29, budget 1). A production version
   should refuse a run above 1.

## 5. Next: stage 2 (temperature and pressure), and the decision it needs

The pressure upgrade adds an energy equation (or entropy / internal energy), with P = (gamma - 1) rho e. The pressure force
enters the kick as -grad P / rho with its own time factor in D units; the adiabatic a^-2 cooling of comoving temperature
gets the same treatment. The mesh, the kick / drift split and the gravity coupling stay. The Riemann solver changes: HLL /
HLLC instead of the kinetic flux.

**Decision (RESOLVED 2026-11-21, user: "limiter allowed for fluid only"; the original question follows).** Both
stage-1 defects and the shock capturing stage 2 needs call for a second-order reconstruction (MUSCL-Hancock). Every
standard robust form of it uses a slope limiter (minmod / MC / van Leer) to stay positive at shocks and at the sticky
delta-shocks of the cold fluid. Unlimited second order oscillates and goes negative there. The rule was written for the
closed moving-mesh line, but it is literal, so a limiter is not added without the user's decision. Without one, the fluid
stays first order: about 3% low at large scales and about 6% at k = 0.1 at dx = 2 Mpc/h.

## 6. Second order with a limiter (2026-11-21; limiters allowed for the fluid only) -- now the default

`advect(flux="muscl")` (minmod) / `"muscl_mc"` (monotonised central). Primitive (rho, u) are reconstructed linearly per axis
with the limited slope, and the kinetic flux is evaluated on the face states (q_L u_L^+ + q_R u_R^-), with SSP-RK2 in time.
The face states put the velocity AT the face, which fixes the stagnation rate, while keeping the kinetic flux's
mass / momentum consistency up to O(dx^2).

**F1 (pancake, `F1_pancake_D*_muscl*`).** The peak is right: at D = 1, N = 512 it is 5.03 (minmod) / 5.01 (MC) against an
exact 5.00, where first order gave 15.7. L1 converges at order 1.5-2.0: L1(rho) at D = 1, N = 512 is 5.3e-4 / 1.1e-4,
against 4.4e-2 at first order.

**F2 (3-D, `F2_box_res*_amp1_muscl*`).** Fluid / DM power in the same run; conservation exact in every row:

| scheme | RES | k = 0.04 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|
| kinetic (1st order) | 256 | 0.973 | 0.944 | 0.883 | 0.826 | 0.747 |
| muscl (minmod) | 128 | 0.973 | 0.967 | 0.965 | 0.977 | 1.121 |
| | 256 | 0.970 | 0.970 | 0.964 | 0.964 | 0.999 |
| muscl_mc | 128 | 0.977 | 0.990 | 1.035 | 1.101 | 1.349 |
| | 256 | 0.969 | 0.977 | 0.987 | 1.007 | 1.084 |

* Total matter with the fluid / DM-only (minmod, 256) is 0.994 / 0.994 / 0.992 / 0.992 / 0.992: within 0.8% at every k.
* The small-scale power is now right, or above the DM's (MC at 128: +35% at k = 0.5). The excess is the sticky collapse
  concentrating mass, which multi-streaming DM does not do.
* Minmod is the default: it is the more conservative limiter, and MC overshoots more at coarse resolution.
* Cost: a 256^3 two-species run takes 9.8 s against 1.9 s for the particles alone (wall time, float64, including
  compilation); kinetic took 3.5 s.
* The pure-fluid run reached Courant 0.58 with the old velocity-growth allowance of 3, so `suggest_n_sub` now uses 5.

**F3 with the limiter (`F3_gradient_muscl`).** AD vs FD agrees to 4e-7 at eps <= 1e-6. At eps >= 1e-5 the FD crosses the
limiter's switching surfaces, which are dense: there is one per cell, variable, axis and substep. That was checked on the
advection step alone, where both limiters go 1e-3 -> 1e-7 as eps -> 1e-7.

**OPEN: a ~1.5% large-scale amplitude deficit of the fluid.** Measured as the propagator <delta delta_ini>, fluid / DM at
k = 0.016 is 0.9865 (128^3) and 0.9795 (256^3), so it does not converge with resolution. What it is not:

* **Not time stepping.** 8 / 32 / 64 steps give 0.9865 / 0.9866 / 0.9866, and 8 or 32 substeps change nothing.
* **Not the limiter.** Minmod and MC give the same value.
* **Not linear dynamics.** At amp 0.01 the fluid / DM agreement is within 1e-4 at these k.
* **Not mainly Galilean non-invariance.** A uniform bulk velocity U = 30 Mpc/h per unit D changes the low-k value by only
  +0.3% (opposite sign); it does erase small-scale power, -2% (muscl) / -7% (kinetic) at k = 0.2. That is the known
  grid-code Galilean problem, measured here.
* **Not the IC sampling.** An 8-particles-per-cell fluid IC moves it 0.9865 -> 0.9882 (and k = 0.1 from 0.974 -> 0.987).

It grows from a = 0.15 onward, i.e. before most shell crossing, and it is flat in k. A physical stickiness effect should
enter at O(k^2) through the small-scale stress, so this reads as numerical. It is the one stage-1 grid result that does not
yet have a cause.

## 7. Every fluid description considered, against this architecture

**The constraints that decide it:**

* static regular force mesh;
* CIC deposit / gather and local stencils;
* exact momentum conservation;
* reverse-mode differentiable with bounded memory (scan + checkpoint);
* chunk-parallel open tiles with no exchange during the N-body (B = 16 buffer);
* BullFrog D-time stepping;
* float32 on A100-80GB;
* the existing P3M pair machinery (`hyppm/gravity/pp_list.py`): a cell-list Pallas loop with a custom VJP, measured at 0.80 s
  forward / 1.30 s VJP per evaluation for 134M particles at r_cut = 2 dx (~34 neighbours at mean density), z = 0
  (P3M_HALO_CORRECTION_DESIGN.md sec 13.5).

**The physics scale that matters for the choice.** At the production spacing dx = 1.95 Mpc/h the IGM's filtering (Jeans)
scale, ~0.1-0.3 Mpc/h comoving, is unresolved. Pressure therefore acts dynamically only in hot gas (groups, clusters, the
shocked WHIM), which sits within 1-2 cells of halo centres on the mesh. Any mesh-resolution method therefore gets thermal
structure only at the mesh scale. Only a Lagrangian ADAPTIVE method (SPH, MFM) resolves halo gas below dx without AMR. **The
observable should pick the method:**

* tSZ / X-ray profiles need resolved hot gas (adaptive);
* matter P(k) needs little: non-radiative gas changes matter P by ~1% only at k ~ 1;
* the large baryonic suppression is feedback, which no description here contains without a sub-grid model.

| # | Description | Cold limit (stage 1) | Pressure / shocks (stage 2) | Fit to the architecture | Cost estimate (C = 512 tile; N-body 2.9 / 12.4 s fwd / grad) | Verdict |
|---|---|---|---|---|---|---|
| A | **Eulerian finite volume on the force mesh** (BUILT: MUSCL + kinetic; stage 2 = HLLC + dual-energy) | sticky dust; ~1.5% large-scale deficit open; Galilean-sensitive small scales | standard, robust shock capture; needs dual energy (cold gas at Mach ~100: e from E - KE is noise) | static mesh, local stencils, exact momentum (sec 1), differentiable, upwind data dependence stays inside the B = 16 buffer | per RK stage ~0.02 s at 256^3 f64 measured -> ~0.1 s at 512^3 f32; ~2 x 10 substeps per half drift -> ~+30-60 s per tile forward unless sub-cycled smartly | Viable; mesh-limited resolution; two open systematics |
| B | **SPH on the P3M cell list** | EXACTLY the N-body (P = 0: pair terms vanish) | artificial viscosity broadens shocks; weak mixing; E0 noise; adaptive h resolves halo gas | reuses `pp_list.build` / tiles / custom-VJP pattern / culling; needs (i) a scalar density pass, (ii) a two-weight force pass (the kernel's `w_i w_j f(r)` is one weight array; SPH needs A_i + A_j = two separable passes), (iii) velocities in the tile for the viscosity term, (iv) a table in r / h_ij; adaptive h = Newton iteration (implicit-diff) or capped at a mesh fraction | density + force ~2 kernel evaluations = ~1.6 / 2.6 s per hydro force at 134M particles (from the measured pp16 kernel), times Courant substeps for hot gas (dD ~ 0.01 late = 50-100 evaluations) unless only hot cells are active (the kernel already skips w = 0 particles) | Most accurate particle option inside halos; most new kernels; highest cost |
| C | **Meshless finite mass / volume (GIZMO-style)** | Riemann exchange between particles makes it fluid-like (sticky), not N-body | best shocks and mixing of the particle methods, no viscosity; limiter now allowed | same cell list as B plus a per-particle 3x3 gradient-matrix pass and a per-pair HLLC | ~2-3x B per evaluation | Best accuracy per particle; biggest build; only if B is insufficient |
| D | **PM hydro (HPM-style) on the force mesh**: gas particles carry entropy; pressure deposited by CIC, -grad P / rho by the same central stencil, gathered by CIC; shocks by a mesh viscosity that generates entropy | EXACTLY the N-body | approximate shocks; pressure resolved at dx; particle noise at 1 per cell | maximal reuse: deposit, stencil gradient, gather, an extra term in BullFrog's kick; momentum exact by the gravity adjoint argument (sum grad P = 0); chunk-local; differentiable | one extra deposit + stencil + gather per pressure kick (~10-20% of a gravity step); sub-cycle only the pressure kick | Cheapest, best fit, no low-k systematic by construction; lower fidelity in shocks |
| E | **PIC / FLIP / MPM hybrid** (particles carry state, the mesh does the pressure / energy step) | N-body | Riemann / MUSCL on the mesh with Lagrangian advection (Galilean invariant) | as D plus an Eulerian step per substep; FLIP ringing / PIC heating known | between A and D | No clear gain over D + A at this resolution |
| F | Lagrangian-remap ALE on the static mesh | = A | = A | = A (the remap IS the advection step) | = A | Not distinct |
| G | Moving Voronoi mesh (AREPO) | -- | best general-purpose | **excluded**: static-mesh non-negotiable; moving-mesh line closed | -- | Excluded |
| H | AMR grid | -- | resolves halo gas | **excluded**: the force-mesh AMR test (2026-11-10) found block AMR at ~1.3x the full 2x mesh cost; not tested for the fluid itself | -- | Excluded unless the user reopens it for the fluid |
| I | Vlasov 6-D / lattice Boltzmann / Schrodinger-Poisson | -- | Vlasov: prohibitive; LBM: unsuited to Mach >> 1 compressible flow; SP: fuzzy-DM physics, not baryons | -- | -- | Excluded |
| J | Non-dynamical baryon models (baryonification, gas HEFT operators, filtering of the particle field) | -- | none (parametric) | trivial; already the tracer-layer pattern | ~0 | The baseline any fluid must beat for P(k)-level inference |

**Structural observations:**

* **Every particle description (B, D, E) has the N-body as its exact cold limit.** In those families the stage-1 "cold fluid"
  is the existing particle code with a second species. The Eulerian cold fluid (A) only makes sense as the cold limit of a
  grid hydro, and the two open systematics above are what it costs.
* **The momentum-exactness argument transfers unchanged to A and D**: central stencil, CIC adjoint. For B / C it is pairwise
  antisymmetry, which `pp_list` already guarantees to float32 summation order.
* **Differentiability is no obstacle for any of A-E.** A and D are stencils plus CIC. B / C follow the `pp_list` custom-VJP
  pattern. Adaptive h in B needs an implicit-function VJP, or fixed / capped h.
* **Chunking.** A's upwind domain of dependence over a BullFrog step is |u| dD ~ 1-3 cells, the same as the particles', so the
  B = 16 buffer covers it. B / C need a 2h neighbour halo per evaluation: the particles already carry buffers, and h is
  capped by the cell size of the list.

**Recommendation.** Prototype stage 2 as D first, then A, on the same standard tests: Sod tube, Sedov blast, and the
adiabatic Zel'dovich pancake with gas (Bryan et al. 1995). D is the cheapest, reuses everything, has no large-scale
systematic, and stays N-body in the cold limit. A extends the built code. Then decide B (SPH on the P3M list) by the
observable. If resolved hot-halo gas (tSZ / X-ray profiles) is the goal, B is the only route at this resolution without AMR,
and its kernels are an extension of `pp_list`, not a new subsystem. If the goal is matter / galaxy P(k) or field-level
inference, D (or even J) is likely sufficient. This should be confirmed with the advisor before building B or C.

## 8. Option D built: particle-mesh hydro, tested on shock fronts against DiffHydro (2026-11-21)

**User request:** "Try the first option, build for gradients and speed. Test on shock fronts. compare against DiffHydro"
(Horowitz, Lukic, Nagamine, Oku, arXiv:2512.13403).

**Files:**

* Code: `hyppm/fluid/pmhydro.py`.
* Harness: `investigations/pmhydro_vs_diffhydro.py`.
* Exact solutions: `investigations/shock_exact.py`. Toro's Riemann solver, and the Sedov self-similar ODEs; checks xi0 =
  1.03278 / 1.15167 for gamma = 1.4 / 5/3, and Sod p* = 0.30313.
* Record: `results/gate_pmhydro_vs_diffhydro.json`.
* Figures: `figures/pmhydro_vs_diffhydro_{sod_smooth0,sedov}.png`.
* DiffHydro: the public code (MIT) at commit 9e2fdf5, cloned to `/pscratch/sd/c/cjacobus/ext_codes/DiffHydro_public`, run
  from the hyperion python via `sys.path` (not installed). Its paper-benchmark scheme: MUSCL + Van Leer, HLLC (Davis
  speeds), unsplit RK2.

**Test setup.**

* Both codes float32, on one A100-80GB.
* Same CFL protocol: an adaptive schedule built by a host loop, then replayed as a fixed dt array in each code's
  differentiable loop.
* Timings are warm and exclude building the schedule.
* Every 3-D configuration ran in its own process, so peak memory is clean.

### 8.1 The scheme, as it ended up (each item was a measured failure of the version before it)

* **Gas = particles (m, v, u).** Pressure is on the force mesh, through the CIC deposit / gather. Viscous pressure is
  q = rho (c2 (dx theta)^2 - c1 c_s dx theta) in compression; c1 = 0.5, c2 = 2.
* **Time:** KDK with one rate evaluation per step.
* **Gradients:** a scan with two-level (sqrt) checkpointing.
* **Energy (kinetic + thermal)** is conserved exactly by the spatial operator: the gather is the deposit's adjoint, and the
  stencils are an adjoint pair. **Momentum** is exact except through vacuum cells.
* **Cold limit:** at u = 0 the scheme is the N-body exactly.
* **Staggered (MAC) mesh** (velocities and accelerations on faces, compact D+ / D-). The collocated central gradient has a
  2-cell null mode, and Sod rang at the grid scale with it; more particles per cell made it worse.
* **Adiabatic work per particle**, du_i = -(gamma - 1) u_i theta(x_i). The per-cell rate -(P / rho) theta drove cold particles
  sharing a cell with hot gas to u < 0: 21% of the energy ended up in negative u in Sedov. Clipping that at 0 produced
  +4..27% energy errors that looked like an integrator problem. The per-particle form keeps the energy identity, by the
  deposit / gather adjoint.
* **Pressure smoothing:** available, default OFF. It widened shocks (Sod L1 0.0074 -> 0.0116 at two passes) and made the
  viscous heating negative where q and the smoothed theta disagree.
* **PIC-FLIP blend:** available, default 0. It gives at most 15% on Sod L1 and raises the velocity error near the shock.
* **Gradient:** AD vs FD in float64 agrees to 1.3e-10 (eps = 1e-6). The gradient is finite in every configuration that fit
  in memory.

### 8.2 Sod (double tube, periodic, t = 0.1): L1 against the exact solution

| N | PM hydro, 1 / cell | PM hydro, 4 / cell | PM hydro, 16 / cell | DiffHydro |
|---|---|---|---|---|
| 200 | 0.094 | 0.0122 | 0.0105 | 0.0053 |
| 400 | 0.092 | 0.0082 | 0.0062 | 0.0028 |
| 800 | 0.098 | 0.0078 | 0.0060 | 0.0016 |

These are L1(rho); P and v follow the same pattern.

* **DiffHydro converges.** We are 2-5x worse.
* **Our error stops converging** at a particle-noise floor in the smooth regions, which falls with particles per cell. Our
  shock itself converges at first order.
* **At 1 particle per cell the rarefaction fails.** Particles spread to more than a cell apart and CIC cannot represent the
  density.

### 8.3 Sedov-Taylor blast, 3-D (E = 1, rho0 = 1, P0 = 1e-5, energy in a 1.5-cell Gaussian, t at R = 0.3)

| run | steps | ms / step | L1(rho) | R_peak (exact 0.300) | ray scatter | peak rho (exact 6) | energy err | gradient: s / peak GiB |
|---|---|---|---|---|---|---|---|---|
| DiffHydro 64^3 | 516 | 0.80 | 0.240 | 0.293 | 2.7% | 2.68 | 0 | 3.6 / 2.8 |
| ours 64^3, 1 / cell | 580 | 0.46 | 0.619 | 0.262 | 57% | 1.62 | 7e-4 | 1.25 / 0.77 |
| ours 64^3, 8 / cell | 481 | 4.58 | 0.476 | 0.277 | 2.8% | 2.29 | 3e-4 | 9.9 / 5.4 |
| DiffHydro 128^3 | 2176 | 6.22 | 0.175 | 0.299 | 0.9% | 3.47 | 0 | OOM (86.6 GiB) |
| ours 128^3, 1 / cell | 2837 | 3.05 | 0.627 | 0.279 | 39% | 1.41 | 2e-3 | 44 / 11.1 |
| ours 128^3, 8 / cell | 2256 | 30.3 | 0.734 | 0.240 | 24% | 1.47 | 1e-3 | OOM (78 GiB) |
| DiffHydro 256^3 | -- | -- | NaN | -- | -- | -- | -- | -- |
| ours 256^3, 1 / cell | 14749 | 26.0 | 0.438 | 0.276 | 29% | 1.87 | 9e-3 | OOM (181 GiB) |

**DiffHydro 256^3 failed.** All fields went non-finite in one step: at step 1584 with its default CFL 0.4, and at step 5770
(t = 0.0105) with CFL 0.2. Both unit mappings fail the same way, so it is not our setup. The same problem ran cleanly at
64^3 and 128^3.

### 8.4 Reading

1. **Accuracy at shock fronts: DiffHydro wins clearly.** It converges in Sod and Sedov (Sedov R 0.293 -> 0.299, scatter
   2.7% -> 0.9%).
   * Our Sod has a particle-noise floor 2-5x above its error.
   * Our Sedov does NOT converge. At 8 particles per cell the 64^3 run is nearly right in shape (2.8% scatter, R 0.277),
     but 128^3 degrades (24% scatter, R 0.240).
   * The swept shell breaks into petals and axis jets: the lattice-imprint / shell instability that particle methods
     with a cold lattice show at strong shocks. Random lattice jitter does not cure it.
   * Energy is conserved in every run, so this is a representation problem of point-particle gas at strong shocks, not a
     bookkeeping one.
2. **Speed.**
   * Per step at equal cells, ours at 1 particle per cell is 1.7-2x faster (0.46 vs 0.80 ms at 64^3; 3.05 vs 6.22 ms at
     128^3). It needs 10-30% more steps, so the net is ~1.5x.
   * At 8 per cell it is 5-6x slower per step: the cost grows ~10x for 8x the particles, in the atomic scatters.
   * At 1 per cell it is fast but wrong on strong shocks. The accurate-enough configuration is not cheaper than DiffHydro.
3. **Gradients.**
   * Ours: 2-3x cheaper in time and 3.6x in memory at 64^3, 1 per cell (1.25 s / 0.77 GiB vs 3.6 s / 2.8 GiB). It runs the
     128^3 gradient in 11 GiB, where DiffHydro's per-step checkpointing needs 86.6 GiB and OOMs.
   * Most of that is the sqrt checkpointing, a design choice DiffHydro could also adopt. It is not intrinsic to particles.
   * Our 8 per cell / 256^3 gradients OOM as well, since the carry is 11 floats per particle.
4. **Robustness.** Ours ran every configuration to the end, with energy within 1%. DiffHydro blew up at 256^3 on this blast.

**Verdict on option D for shocks.** It is not competitive with a Godunov grid code (DiffHydro's method) at shock fronts,
and more particles do not fix it. What it keeps:

* the exact N-body cold limit;
* exact energy accounting;
* cheap, low-memory gradients;
* no failures.

Those matter where pressure is weak or smooth: the IGM, and gas following the DM. That is the HPM use case, not shock
fronts. **For shock-dominated hot gas, the evidence points to option A upgraded to HLLC, i.e. DiffHydro's scheme on our
mesh**, with our sqrt checkpointing, which DiffHydro lacks at 128^3. Its cold limit then carries the open ~1.5% low-k
deficit of section 6.

**Not done:**

* the cosmological coupling: a pressure term in BullFrog's D-time kick, and the hook `rates(extra_accel_mesh=)`;
* a Pallas deposit / gather for the 8 particles-per-cell case;
* the Zel'dovich-pancake-with-gas test.

## 9. Godunov grid gas: DiffHydro-class shocks, coupled to the DM, and its cost (2026-11-21)

**User request:** "Try these further modifications, target DiffHydro-like performance and see how much that will cost, up to
3x DM-alone will be tolerated." Read as: build the sec 8 recommendation (Godunov grid + HLLC), match DiffHydro on shocks,
couple the gas to the N-body, and price DM + gas against DM alone.

**Code:**

* `hyppm/fluid/godunov.py`: dimensionally split (Strang) MUSCL-Hancock + HLLC (Davis speeds, as DiffHydro), van Leer /
  MC / minmod limiters, dual energy (entropy), sqrt checkpointing plus per-sweep remat.
* `hyppm/fluid/cosmo_gas.py`: the gas in BullFrog's D-time next to the DM.
* Gates:
  * `investigations/pmhydro_vs_diffhydro.py` (code `gd`) and `investigations/gas_cosmo_gates.py` (G1-G5);
  * records `results/gate_pmhydro_vs_diffhydro.json` (`sedov_gd_*`, `fdcheck_godunov_f64`, `sod_*` rows `godunov_*`) and
    `results/gate_cosmo_gas.json`;
  * figures `figures/cosmo_gas_*.png`, `figures/pmhydro_vs_diffhydro_*.png`.

### 9.1 Shock fronts against DiffHydro (same harness and protocol as sec 8)

**Why split.** Split MUSCL-Hancock does one flux evaluation per axis sweep at Courant 0.8. DiffHydro's unsplit RK2 does two
per step at 0.4 over the SUM of the axes.

**Sod, L1(rho / P / v), N = 200 / 400 / 800:**

| scheme | rho | P | v | steps |
|---|---|---|---|---|
| Godunov (van Leer) | 0.0062 / 0.0034 / 0.0017 | 0.0056 / 0.0027 / 0.0013 | 0.0116 / 0.0055 / 0.0026 | 64 / 126 / 250 |
| DiffHydro | 0.0053 / 0.0028 / 0.0016 | 0.0039 / 0.0020 / 0.0010 | 0.0106 / 0.0053 / 0.0028 | 167 / 334 / 667 |

At N = 800 both match within ~10%, with 2.7x fewer steps for the Godunov code.

**Sedov.** The fixed float32 gradient and the lean sweep are below; table 9.1b gives the timings.

| run | steps | L1(rho) | R (exact 0.300) | ray scatter | peak rho |
|---|---|---|---|---|---|
| Godunov 64^3 | 90 | 0.232 | 0.293 | 2.7% | 2.71 |
| DiffHydro 64^3 | 516 | 0.240 | 0.293 | 2.7% | 2.68 |
| Godunov 128^3 | 366 | 0.171 | 0.299 | 0.9% | 3.48 |
| DiffHydro 128^3 | 2176 | 0.175 | 0.299 | 0.9% | 3.47 |
| Godunov 256^3 | 1532 | 0.117 | 0.298 | 0.6% | 4.20 |
| DiffHydro 256^3 | -- | NaN (sec 8.3) | | | |

**9.1b Speed and gradients on the same Sedov runs** (lean sweep; warm; schedule building excluded):

| N | Godunov fwd | DiffHydro fwd | speed-up | Godunov grad (s / GiB) | DiffHydro grad (s / GiB) |
|---|---|---|---|---|---|
| 64 | 0.033 s | 0.41 s | 12x | 0.20 / 0.29 | 3.6 / 2.8 |
| 128 | 0.93 s | 13.5 s | 15x | 6.7 / 2.3 | OOM (86.6 GiB) |
| 256 | 28.7 s | NaN | -- | 182 / 29.0 | -- |

**Accuracy is DiffHydro-equivalent or better at every resolution, and energy is exact in float32.** The 256^3 run completes
where DiffHydro's blew up.

**Three bugs found and fixed on the way:**

1. **Float32 NaN gradients from the van Leer limiter.** 2 dl dr / (dl + dr) has a 1 / (dl + dr)^2 derivative that underflows
   for slopes ~1e-20 while dl dr > 0 still selects the branch. The selection threshold is now dl dr > 1e-30. Clamping the
   HLLC denominators had been the first guess and was not the cause; it is kept, because it is harmless.
2. **A 55 GiB gradient block at 256^3.** It went away with checkpointing per sweep (31.9 GiB).
3. **Slow sweeps.** The first sweep (stacked arrays, four HLLC flux vectors, a second primitive pass for the dual energy) ran
   at 10-24 ms per 256^3 sweep, against a 0.47 ms bandwidth floor. `sweep_lean` (separate arrays, the upwind side chosen
   before a single star state, the entropy re-sync inline) runs at 6.5 ms on every axis and agrees with the reference to
   9e-8. A Strang pair went 65 -> 36 ms, its gradient 324 -> 156 ms.

**Gradient vs FD (float64):** 6e-8 (sweep), 4.8e-7 (coupled DM + gas, G5).

### 9.2 The cosmological coupling

**D-time variables:**

* comoving rho = 1 + delta;
* momentum rho pi, with pi = dx/dD;
* P_hat = P / (a^2 Ddot^2 rho_bar).

With these the pressure acceleration is exactly -grad P_hat / rho, and the gas obeys the standard Euler equations, plus:

* the DM's own BullFrog kick (rho pi <- alpha rho pi + beta rho A, with the kinetic-energy change moved into E);
* a uniform background factor (a1 / a2)^(3 (gamma - 1)) (a1 Ddot1)^2 / (a2 Ddot2)^2 on the internal energy per substep.

The linear limit reproduces the standard Jeans scale k_J = a sqrt(4 pi G rho_m) / c_s. Substep counts are host-resolved per
BullFrog step; one Strang pair per half drift was always enough at Courant <= 0.8.

**Gates:**

* **G1 (absolute).** Uniform gas cools as T ~ a^-2: T(1) / T(0.1) = 0.0100000028. PASS.
* **G2 (absolute, linear Jeans).** Hot gas, T = 1e8 K at a = 0.1, cooling as a^-2 (k_J(z = 0) = 0.45), against the linear
  two-fluid ODE.
  * At 128^3 / 8 steps, k <= 0.24 agreed within 0.01 when the gas started isothermal (P ~ rho). That initial condition seeds
    an entropy mode the ODE does not have; the agreement was a cancellation of two errors.
  * With the physically right ADIABATIC start (P ~ rho^gamma) the simulation sits below theory at k = 0.1-0.25. It improves
    with both steps and grid:

    | k | 128^3, 8 steps | 128^3, 32 steps | 256^3, 8 steps | ODE |
    |---|---|---|---|---|
    | 0.089 | 0.859 | 0.882 | 0.873 | 0.894 |
    | 0.164 | 0.588 | -- | 0.628 | 0.680 |

  * The post-Jeans acoustic oscillation (ratio minimum at k ~ 0.39, then rising) is captured at 256^3 and damped at 128^3,
    where those modes have < 7 cells per wavelength.
  * The pressure normalisation is right; the residual is time-splitting plus resolution damping of acoustic modes, in a
    deliberately pressure-dominated test. NOT passed at the 0.02 tolerance; converging.
* **G3 (realistic box, 256^3, dx = 1.95 Mpc/h = the production spacing, T_ini = 10 K adiabatic at z = 9).** The first two
  rows are absolute checks.

  | quantity | gas on force mesh | gas 2x coarser |
  |---|---|---|
  | gas mass with T > 1e5 K | 52% | 52% |
  | mass-weighted T | 1.5e6 K | 1.0e6 K |
  | gas mass with T > 1e7 K | 3.9% | 1.9% |
  | T_max | 9.8e7 K | 7.1e7 K |
  | gas / DM P at k = 0.016 / 0.1 / 0.3 / 0.5 | 0.979 / 0.980 / 0.953 / 0.891 | 0.982 / 0.977 / 0.907 / 0.810 |
  | DM with gas / DM only at k = 0.2 / 0.3 / 0.5 | 0.999 / 0.999 / 0.997 | 0.990 / 0.981 / 0.960 |

  * Shock heating is consistent with non-radiative simulations, which put ~30-50% of baryons above 1e5 K at z = 0, with
    cluster-scale maxima.
  * Gas mass is exact, and the DM stats are strongly nonlinear (skewness 29.6).
  * The gas's large-scale power is ~2% low (k = 0.016). That is the open grid-advection bias of sec 6, read now as numerical
    diffusion whose coefficient correlates with collapsed structure (a small negative "bias"). It does not converge with the
    mesh. Treat it as a calibratable systematic.
* **G5.** FD check, above.

### 9.3 Cost: DM + gas vs DM alone (G4; each config its own process; one A100; float32; the 8-step forward)

| config (box 500 Mpc/h) | DM alone fwd / grad | DM + gas fwd / grad | ratio fwd / grad | peak GiB (grad) |
|---|---|---|---|---|
| 128^3, gas on force mesh | 8.7 ms / 35 ms | 82 ms / 552 ms | 9.4x / 15.9x | 3.4 |
| 256^3, gas on force mesh | 65 ms / 279 ms | 921 ms / 5.92 s | 14.1x / 21.3x | 31.3 |
| 128^3, gas 2x coarser | 8.7 ms / 35 ms | 18 ms / 106 ms | **2.1x / 3.0x** | 2.4 |
| 256^3, gas 2x coarser | 65 ms / 279 ms | 137 ms / 792 ms | **2.1x / 2.8x** | 19.3 |

**The prototype's DM-alone is unusually cheap**: an FFT Poisson solve, ~4x cheaper per particle than production. Against the
production DM-alone, the C = 512 tile's N-body at 2.91 / 12.36 s forward / gradient (CLAUDE.md), scaled per cell
(256^3 / 500 Mpc/h has the production dx; the tile has 544^3 cells, x 9.6):

* the gas on the force mesh adds ~8.2 s / ~54 s: **~3.8x / 5.4x DM alone, over budget**;
* the gas 2x coarser adds ~0.7 s / ~4.9 s: **~1.2x / 1.4x, inside budget**. It is also inside 3x against the cheap prototype
  DM (2.1x / 2.8x).

**What the budget buys.** The 2x-coarser gas mesh keeps the global shock heating (52% hot) but halves the > 1e7 K gas, i.e.
it under-resolves cluster cores. It also costs the DM 1 / 2 / 4% in power at k = 0.2 / 0.3 / 0.5, because 15% of the
gravitating mass is then represented at 2 dx.

Full-resolution gas fits only with roughly another 2x of speed. The candidates:

* a fused Pallas sweep: the lean sweep is still ~13x its bandwidth floor;
* a hand-written HLLC adjoint: the gradient / forward ratio is 6.4x, against ~4x for the DM.

Neither is built yet.

## 10. DM power loss of the coarse gas mesh, hand-written adjoints, Pallas kernels (2026-11-21)

**User request:** "investigate the gas kernel and DM power loss. try to accelerate the gas kernel with hand-written adjoints
everywhere. benchmark against other solvers at field level" (benchmark: sec 11).

### 10.1 The DM power loss at gas_r = 2

Cause: about half of it is how the coarse gas SOURCES gravity. Piecewise-constant prolongation spreads 15% of the mass uniformly
over each 2^3 block. The fix is `cosmo_gas.run(gas_src="dmtrace")`: the gas takes the DM's sub-cell shape,
rho_g,fine = P(rho_g) w with w = rho_c / P(R rho_c), so the coarse-cell gas mass is exact. The force on the gas is the exact
adjoint, R(w A), so momentum stays exact.

DM in the gas run / DM-only run, 256^3, dx = 1.95 Mpc/h:

| gas mesh | k = 0.2 | 0.3 | 0.5 |
|---|---|---|---|
| x1 | 0.999 | 0.999 | 0.997 |
| x2, piecewise-constant | 0.990 | 0.981 | 0.960 |
| x2, dmtrace | 0.995 | 0.990 | 0.979 |

The remainder is the coarse gas's own dynamics: it collapses less at 2 dx.

### 10.2 Hand-written adjoints

* **`godunov_adj.sweep_adj` (XLA).** The sweep is written as pointwise blocks joined by stencil shifts:
  * B1 primitives -> slopes -> B2 limiter + predictor -> face shift -> B3 HLLC -> flux difference -> B4 update + entropy re-sync.
  * The reverse pass is written by hand in that order, with the shift transposes explicit and only the input state kept.
  * Each block's local Jacobian is the jax.vjp of that elementwise block.
  * It equals autodiff to 2-6e-16 (float64, all axes, dual-energy branch exercised).
  * Speed gain at the XLA level: only 0-14% (per-sweep gradient ~20 ms). XLA splits each pass into 14-55 kernels, and the
    "stencil-local" single-function form was slower (11 / 65-75 ms).
* **`godunov_pallas.sweep_pallas` (Triton, A100) -- the default on GPU in float32 (`godunov.SWEEP_PALLAS="auto"`).**
  * Forward: one kernel; each lane loads the 5-cell stencil of all six fields along the sweep axis and computes both face
    fluxes in registers.
  * Reverse: four fused kernels, nothing stored from the forward pass, each recomputing what it needs from the input state:
    * K1, cell: flux recompute + B4 VJP;
    * K2, face: HLLC VJP, writing unique slots (no atomics);
    * K3, cell: B2 VJP;
    * K4, cell: the shifted slope cotangents + B1 VJP.
  * The pointwise mathematics is the same block functions, so the forward equals sweep_lean to 2-6e-8 and the gradient equals
    autodiff to 3-6e-5 max relative at 256^3 (float32 roundoff through the stencil).
  * Per 256^3 sweep: forward 1.7 ms (XLA 6.5-7.0), gradient 6.7-7.0 ms (XLA 20-22).
* **A limiter fix the kernel exposed.** In cold gas (P ~ 1e-6) the van Leer limiter's kink sat exactly where float32 roundoff
  lands: XLA got a pressure slope of exactly 0 (derivative 0), the kernel 1e-13 (derivative O(1)), so the gradients differed by
  O(1) there. Slopes below `SLOPE_REL` = 1e-6 of the local value are now treated as zero in every limiter. It is a no-op
  physically; FD gates still pass (3.5e-8 coupled, 1.0e-7 sweep, float64).
* **The per-pair checkpoint (`cosmo_gas.PAIR_REMAT`) stays ON.** Without it the 256^3 gradient OOMs (60-80 GiB), with either
  adjoint.

### 10.3 Cost with the Pallas kernels (G4, 256^3, dx = 1.95 Mpc/h, one A100, float32)

| config | DM + gas fwd / grad | vs prototype DM (0.065 / 0.279 s) | projected vs production DM (2.91 / 12.36 s) |
|---|---|---|---|
| gas on the force mesh, XLA lean (sec 9) | 0.92 / 5.92 s | 14.1x / 21.3x | 3.8x / 5.4x |
| **gas on the force mesh, Pallas** | **0.34 / 2.12 s** | 5.3x / 7.6x | **1.9x / 2.4x (inside 3x)** |
| gas x2 + dmtrace, Pallas | 0.092 / 0.49 s | 1.35x / 1.74x | 1.09x / 1.16x |

The projection scales the per-cell gas increment to the C = 512 tile's 544^3 cells.

**Full-resolution gas now fits the 3x budget.**

**Sedov against DiffHydro with the Pallas sweep (same accuracy as 9.1):**

| N | forward, ours vs DiffHydro | gradient, ours vs DiffHydro |
|---|---|---|
| 64 | 0.012 s vs 0.41 s (33x) | 0.064 s / 0.29 GiB vs 3.6 s / 2.8 GiB (56x) |
| 128 | 0.30 s vs 13.5 s (45x) | 1.9 s / 2.3 GiB vs OOM |
| 256 | 8.3 s vs NaN | 56 s / 28 GiB |

**Not optimised:** the host-side substep schedule pass (`resolve_substeps`) compiles each BullFrog step separately and takes
~4 min. It is a one-time cost per configuration, but worth fixing for interactive use.

## 11. Field-level benchmark: RAMSES (uniform grid) and Gadget-4 (SPH) from identical ICs (2026-11-21)

**Setup.**

* Codes, built and IC-converted by `investigations/ref_hydro_ics.py`, with the conventions verified in each source:
  * RAMSES dev 386c774, uniform grid, MUSCL-Hancock + HLLC, minmod, dual energy with a calibrated beta_fix, DM read from OUR
    particle list (ascii) and gas from grafic cells;
  * Gadget-4 c64a4a2, non-radiative density-entropy SPH, TreePM.
* Location: `/pscratch/sd/c/cjacobus/ext_codes/`, MPICH 4.2.3 built there, 8-32 CPU ranks on this node.
* ICs: `investigations/gas_refbench.py export`.
  * White noise drawn at 512^3, the 256^3 / 128^3 fields by exact Fourier truncation (shared phases).
  * 2LPT at z = 9; gas adiabatic, T = 10 K at the mean; SPH gas on the half-cell-offset lattice.
  * Everything translated by dx/2 into the RAMSES frame and back.
  * Absolute check: sigma_8(lin) 0.8309 / 0.8302 vs the band-limited 0.8339 / 0.8332 (one realisation).
* Fields on our mesh; higher resolution reaches it only by exact Fourier truncation.
* Record `results/gate_gas_refbench.json`; figures `code-comp/gas_refbench_{pk,slices}_res*.png`.

**Results, 256^3 (dx = 1.95 Mpc/h), ours vs RAMSES 256^3** (P ratio / r at k = 0.05 / 0.1 / 0.2 / 0.3 / 0.5):

| ours | DM | gas | T_mw [K] | f(T > 1e5) | f(T > 1e7) |
|---|---|---|---|---|---|
| van Leer, 2-point gradient (prototype default) | 1.000 / 0.998 / 0.990 / 0.980 / 0.960; r >= 0.9993 | 1.000 / 1.002 / 1.012 / 1.025 / 1.069; r >= 0.9990 | 1.46e6 | 0.516 | 0.038 |
| minmod | (same) | 0.999 / 0.996 / 0.990 / 0.982 / 0.970; r >= 0.9992 | 1.45e6 | 0.543 | 0.037 |
| **minmod + 4th-order gradient (RAMSES's stencil)** | **1.001 / 1.002 / 1.002 / 1.002 / 1.004; r = 1.0000** | **0.999 / 0.999 / 0.997 / 0.994 / 0.983; r >= 0.9998** | **1.86e6** | **0.592** | **0.050** |
| gas x2 + dmtrace, minmod + 4th order | 1.002 / 1.001 / 0.997 / 0.992 / 0.983; r >= 0.998 | (128^3 gas mesh) | 1.29e6 | 0.603 | 0.027 |
| RAMSES 256^3 | -- | -- | 1.89e6 | 0.599 | 0.051 |

**At 128^3:** ours (minmod + 4th order) vs RAMSES 128^3 has DM 1.003-1.007 with r = 1.0000 to k = 0.5, gas 1.000-0.966 with
r >= 0.9993, and T_mw 7.96e5 vs 8.37e5 K. RAMSES's own temperatures barely depend on beta_fix: T_mw 8.0-8.4e5 K over a
factor of 100.

**What it shows:**

1. **The gas solver reproduces RAMSES at the field level** once the two codes use the same limiter and force stencil. Our 8
   BullFrog steps match RAMSES's ~30-50 to r = 1.0000 (DM), and the gas agrees to <= 1.7% in P at k <= 0.5.
2. **The earlier "cooler gas" (-23 / -38% T_mw at 256 / 128) was GRAVITY, not hydro.**
   * The prototype's 2-point central-difference force loses small-scale power: DM 2-4% low at k 0.2-0.5 at 256^3, 6-11% at
     128^3. That gives shallower wells and less virial heating.
   * RAMSES's 5-point stencil (`poisson/force_fine.f90:233-310`) removes it.
   * `pressureless.GRAD_ORDER = 4` makes it an option; it keeps momentum exact (odd circulant).
   * The production force is convf / split, not this stand-in. **The production port must be checked against the same
     benchmark.**
3. **The "~2% large-scale gas bias" (secs 6, 9) is shared by RAMSES:** gas / DM at k = 0.016 is 0.983 (RAMSES 256) vs 0.980
   (ours), and 0.974 vs 0.976 at 128. It shrinks with resolution in both codes. It is a property of Eulerian grid hydro at this
   resolution, not of our scheme.
4. **Higher-resolution reference:** RAMSES 512^3 was not run. The export alone was OOM-killed under this session's ~57 GB host
   cap; it needs a CPU batch job.
5. **Gadget-4 SPH:**
   * 256^3 was stopped at z = 5.0: hydro-Courant steps of d ln a ~ 0.0045 put it at > 1 day on 32 cores.
   * 128^3 is still running (z = 2.2 at 18:30) in `/pscratch/sd/c/cjacobus/ext_codes/refruns/bench_gadget_res128`. Fold it in
     with `python gas_refbench.py compare 128` once its a = 1 snapshot exists. It is the Lagrangian check on point 3.

### 11.1 Cold-gas (void) temperatures: the dual-energy threshold (2026-11-21)

**Observation.** The field-level temperature maps showed void gas far warmer in ours than in RAMSES. Median T at rho < 0.5,
256^3: RAMSES 78 K, ours 462 K (van Leer), 5.0e3 K (minmod), 7.4e3 K (minmod + 4th order). Adiabatic cooling from 10 K at z = 9
would leave it well below 1 K, so all of these are numerical heating.

**Cause.** Our switch trusts E - KE wherever it exceeds ETA1 = 1e-3 of the TOTAL energy. In slow void flows the momentum the
limiter diffuses becomes heat once it crosses that small threshold. RAMSES compares against local velocity differences instead.

Sensitivity, minmod + 4th order, 256^3:

| ETA1 | void T | T_mw | f(T > 1e5) | f(T > 1e7) |
|---|---|---|---|---|
| 1e-3 | 7.4e3 K | 1.86e6 K | 0.592 | 0.050 |
| 1e-2 | 0.9 K | 1.82e6 K | 0.523 | 0.050 |
| 1e-1 | 0.04 K | 1.47e6 K | 0.238 | 0.046 |

At 1e-2 the voids are cold and the hot gas is unchanged, but the 1e5-1e7 K (WHIM) fraction drops from 59 to 52%. That fraction
also moved in RAMSES with its own switch (0.554 -> 0.452 over beta_fix x100 at 128^3), so it is not converged in either code at
this resolution. 1e-1 suppresses real shock heating.

**Default unchanged (1e-3); decision pending.** The candidates are ETA1 = 1e-2 or a Galilean-invariant switch (local velocity
jump / shock indicator, as RAMSES and Enzo use).

## 12. Stochastic thermal feedback: star formation + AGN (2026-11-21)

**User request:** "work on injecting thermal shocks from quasars/star formation stochastically".

**Files:**

* Code: `hyppm/fluid/feedback.py`, hooked into `cosmo_gas.run(feedback=, fb_consts=)` after each BullFrog kick.
* Gates: `investigations/gas_feedback_gates.py` (FB1-FB3); runs via `gas_refbench.py ours` with `GB_FB*`.
* Analysis: `investigations/gas_feedback_analysis.py`.
* Record: `results/gate_gas_feedback.json`.
* Figures: `figures/gas_feedback_{pk,sfrd}_res256.*` and `figures/gas_slices_*_fbstochastic_*.png`.

### 12.1 Scheme

* **Stochastic thermal feedback** (Dalla Vecchia & Schaye 2012, EAGLE): each step a cell's budget dE_c is injected as a fixed
  dT_c with probability p = dE_c / (m_gas e(dT_c)).
  * SN: 1e49 eps_SN erg per M_sun formed, dT_SN = 10^7.5 K.
  * AGN: f_BH eps_rf c^2 per M_sun formed in hosts > M_q, with f_BH = 1e-3, dT_AGN = 10^8.5 K.
* **Frozen draws:** one uniform per (step, channel, cell) from a seed. Modes:
  * stochastic: hard events, the forward model;
  * soft: sigmoid((p - u) / tau) DIVIDED BY ITS EXACT MEAN over u, so E[w] = p. Without the division it injected 7.9x the
    budget, because the sigmoid averages to ~ tau ln 2 for rare events;
  * mean: w = p.
* **Energy accounting:** energy goes into E and the entropy; gas is not converted to stars (energy only).
* **Float32:** energies are formed in 1e50 erg. A coarse cell forms ~1e11 M_sun per step, ~1e60 erg, which overflowed
  float32 to NaN on the first try.
* **Star formation: the resolution-aware collapsed-fraction model.**
  * psi_* = eps_* [f_coll(> M_min) - f_coll(> M_q)] m_gas / t_dyn.
  * f_coll is the EPS conditional collapsed fraction given the cell's Mo & White-linearised contrast; sigma comes from the CAMB
    table for the cell volume and the halo masses.
  * t_dyn is the free-fall time at 200 x the mean density.
  * Massive hosts are quenched: their energy is the AGN channel.
  * The first, density-THRESHOLD model formed 3000x too few stars, with a history rising to z = 0: at dx = 3.9 Mpc/h a 1e14
    M_sun cluster is one cell at delta ~ 20.

### 12.2 Gates (float64, CPU)

* **FB1:** sum(dE) equals the reported injection to 0 relative in every mode; the mass is untouched; "mean" injects exactly the
  budget.
* **FB2:** over 200 seeds, injected / budget is 0.984 (SN, -1.6 sigma) / 1.005 (AGN, +0.2 sigma) for stochastic, and 0.999 /
  1.002 for the debiased soft mode.
* **FB3:** coupled DM + gas gradients w.r.t. eps_* and the IC momenta vs FD: 8e-9 ("mean"), 8e-9 ("soft").

### 12.3 Calibration and physics (256^3, 500 Mpc/h, identical ICs, minmod + 4th-order force, stochastic)

**Absolute: the star-formation history against Madau & Dickinson (2014).**

* MD14 integrated z = 9 -> 0 is 8.06e8 M_sun/Mpc^3 formed (5.88e8 alive with R = 0.27); t_0 = 13.8 Gyr.
* A 3 x 3 scan at 128^3 gives M_min = 1e10, M_q = 10^11.5 M_sun/h, eps_* = 0.047. SFRD / MD14 at z = 6.0 .. 0.1 is
  1.19 / 1.34 / 0.85 / 0.74 / 0.80 / 0.93 / 1.07 / 1.24 (rms 0.09 dex).
* With the same parameters at 256^3: 0.86 / 1.26 / 0.96 / 0.95 / 1.13 / 1.39 / 1.70 / 2.07, i.e. 9.8e8 M_sun/Mpc^3 (+21%).
* **The calibration is per grid spacing** (as HEFT is): late-time star formation rises with resolution.

**Coupling efficiencies (eps_SN, eps_rf) set the feedback strength:**

| eps_SN / eps_rf | matter P_fb / P_nofb at k = 0.2 / 0.3 / 0.5 / 0.75 | f(T > 1e5) | gas frac. in 1 + delta_tot > 100 (of cosmic) |
|---|---|---|---|
| none | 1 | 0.592 | 0.674 |
| 0.03 / 0.0015 | 0.998 / 0.996 / 0.992 / 0.988 | 0.637 | 0.640 |
| 0.1 / 0.0015 | 0.998 / 0.995 / 0.989 / 0.984 | 0.695 | 0.634 |
| 0.1 / 0.015 | 0.988 / 0.975 / 0.951 / 0.935 | 0.772 | 0.518 |
| 1 / 0.015 (EAGLE values) | 0.981 / 0.961 / 0.926 / 0.900 | 0.967 | 0.459 |

* **The EAGLE efficiencies overheat this model.** 97% of the gas ends above 1e5 K and the whole box is at 1e6-1e7 K, because
  the SN budget alone is ~9e14 erg / g averaged over all gas. EAGLE's efficiencies assume radiative cooling, which loses most
  SN energy in the ISM; this gas has none. Without cooling the couplings must be EFFECTIVE ones, far below EAGLE's.
* The DM responds at 0.1-1% (k <= 0.75). Stochastic and mean modes inject the same totals; stochastic suppresses the gas more
  at k 0.1-0.3.
* **Cost:** forward 0.39-0.41 s vs 0.30 s without feedback (+30%, from the hydro substeps the hot gas needs). The gradient cost
  with feedback has not been measured.

### 12.4 Open (decisions for the user)

1. **Calibration target for (eps_SN, eps_rf).** Options: a hydro-simulation suppression curve (BAHAMAS / FLAMINGO-like), X-ray
   cluster gas fractions, or the z = 0 baryon census. Or leave them free nuisance parameters for inference (the gradients
   exist).
2. **The event temperature at this cell mass.** One event heats a whole ~1e12 M_sun cell to dT. The scheme was designed for
   ~1e6 M_sun particles. Options: keep a fixed dT (rare, enormous events), or scale dT with cell mass.
3. **Per-spacing star-formation calibration**, as for HEFT.
4. **No gas -> star conversion and no radiative cooling.** Both are outside the "non-radiative + feedback" scope built here.

## 13. Field level vs CAMELS IllustrisTNG CV_0 (target chosen by the user, 2026-11-21)

**Files and data:**

* Driver: `investigations/camels_tng_bench.py` (`ics` / `truth` / `ours TAG` / `compare`).
* Record: `results/gate_camels_tng.json`.
* Data: `/pscratch/sd/c/cjacobus/ext_data/camels/{TNG_CV0,TNGDM_CV0}` (public, Flatiron).
* Our runs: `/pscratch/sd/c/cjacobus/hyppm_runs/camels_tng/`.
* The DM-only twin's Blosc filter needs `hdf5plugin`, installed ONLY in `/pscratch/sd/c/cjacobus/ext_codes/pylib`. pip had also
  dropped numpy 2.5.5 and h5py there; they were removed so they cannot shadow hyperion's.

**ICs and absolute checks:**

* The ICs use the simulation's own phases. 2LPTic dummy-glass mapping: tiles x-major, gas on the integer lattice, CDM at +dx/2;
  our frame = the CDM lattice. delta_L comes from a SPECTRAL divergence of psi.
* Band check vs the CAMELS input spectrum: 1.001-1.02 at k > 1.3 h/Mpc. The low-k bands (0.79-1.21) sit within cosmic
  variance; the scalar sigma_8 0.43 vs 0.53 reflects too few modes in 25 Mpc/h, so the scalar gate was replaced by the
  mode-count-aware band check.
* TNG z = 0 target: gas 15.9% / stars 0.44% of the mass; stellar mass density 1.66e8 M_sun/Mpc^3; T_mw 1.01e6 K; f(T > 1e5)
  0.585; f(T > 1e7) 0.012.

**Ours: 256^3, dx = 0.098 Mpc/h, 2LPT at a = 0.02, 48 steps, minmod + 4th-order gradient.**

* **N-body vs the TNG DM-only twin:** P 0.997 / 0.992 / 0.948 / 0.878 / 0.65 at k = 0.5 / 1 / 2 / 4 / 8; r >= 0.9965 to
  k = 4. Above k ~ 2 the 1x PM mesh (no pair force) is the limit, so field-level claims stop at k ~ 4.
* **TNG suppression S(k) = P_TNG / P_DMO:** 0.992 / 0.983 / 0.941 / 0.865 / 0.750 at k = 0.5 / 1 / 2 / 4 / 8.
* **No feedback vs TNG:**
  * gas P 1.09 / 1.12 / 1.28 / 1.47 at k = 0.5-4, r 0.9997 / 0.998 / 0.978 / 0.94 -- the gas stays in haloes where TNG has
    expelled it;
  * pressure P 0.80-0.65 -- TNG's AGN-heated gas is hotter;
  * global temperatures already match: f(T > 1e5) 0.586 vs 0.585, T_mw 1.11e6 vs 1.01e6 K.
* **Star formation at this resolution needs the THRESHOLD model.** Cells are smaller than M_min, so the collapsed-fraction
  model is undefined.
  * A density threshold makes the history RISE to z = 0 (TNG peaks at z ~ 2), even with a quench window. Without cooling the
    dense-gas mass only grows.
  * Phenomenological fix: `eps_z_slope`, eps_*(z) = eps_* (1 + z)^beta. Fitted to TNG's stellar formation times over z < 5
    (98% of TNG's stars): beta = 2.0, eps_* = 0.0128 (delta_* 200, delta_q 3000). The history is then within 0.87-1.23 of TNG
    at z = 3.6-0.1 (rms 0.077 dex).
* **Feedback suppression so far (`mean` mode, eps_SN 0.1 / eps_rf 0.015, before the beta fit):** S_ours down to 0.986 / 0.965 /
  0.938 at k = 2 / 4 / 8. That is too weak vs TNG's 0.941 / 0.865 / 0.750; stronger couplings are needed.

**Bugs fixed this round:**

* **`resolve_substeps` compiled every step:** 882 s for a 2.3 s forward. It now compiles once per substep count (438 s; still
  host-bound, more to gain).
* **NaN in stochastic mode at small cells:** an event heats a 1e7 M_sun cell to 10^8.5 K mid-step, the step's Courant number
  goes NaN, and the retry computed its new count from the NaN. A non-finite Courant number now quadruples the substeps.
  Verified: all three stochastic runs below complete (substeps 2-16 per step, forward 4.9-5.5 s vs 2.3 s without feedback).

**Stochastic coupling scan (beta 2.0, eps_* 0.0128, delta_* 200, delta_q 3000), `compare` 2026-11-21:**

| run | S_ours k=1 / 2 / 4 / 8 | gas P vs TNG k=1 / 2 / 4 | pressure P vs TNG k=1 / 2 / 4 | stars [M_sun/Mpc^3] |
|---|---|---|---|---|
| TNG (target) | 0.983 / 0.941 / 0.865 / 0.750 | -- | -- | 1.66e8 |
| no feedback | -- | 1.116 / 1.281 / 1.470 | 0.736 / 0.702 / 0.651 | -- |
| eps_SN 0.1, eps_rf 0.015 | 0.998 / 0.995 / 0.992 / 0.985 | 1.104 / 1.233 / 1.345 | 0.716 / 0.676 / 0.608 | 2.10e8 |
| eps_SN 0.3, eps_rf 0.05 | 0.997 / 0.989 / 0.976 / 0.971 | 1.094 / 1.173 / 1.163 | 0.736 / 0.677 / 0.566 | 1.70e8 |
| eps_SN 1.0, eps_rf 0.15 | 0.991 / 0.971 / 0.954 / 0.950 | 1.066 / 1.053 / 0.930 | 0.691 / 0.610 / 0.491 | 1.14e8 |

* The strongest coupling brings the GAS clustering to TNG's level at k <= 4 (1.07 / 1.05 / 0.93), but the MATTER suppression
  is only about a third of TNG's at k = 4-8 (0.954 / 0.950 vs 0.865 / 0.750). The DM barely responds: our heated gas leaves the
  halo cores but does not carry enough mass far enough to pull the DM out (no outflow momentum, no winds).
* Pressure gets WORSE with feedback (0.65 -> 0.49 at k = 4): the energy goes into expanding hot bubbles of LOW pressure
  instead of TNG's hot, pressure-supported halo atmospheres. Gas r vs TNG also drops (0.94 -> 0.92 at k = 4).
* Stronger feedback self-regulates star formation (2.1e8 -> 1.1e8 against TNG's 1.66e8).
* `figures/camels_tng_slices.{pdf,png}` (`investigations/plot_camels_slices.py`; rows TNG / no feedback / the weakest and
  strongest stochastic runs; gas density, T, P, DM, 0.98 Mpc/h slab). Same filaments and haloes cell for cell. TNG's halo gas
  is more extended and its IGM sits at ~1e4 K (UV background photo-heating, absent here: our voids are < 1e3 K). Stochastic
  events show as isolated 1e5-1e6 K bubbles around small haloes.
* Reading: thermal-only injection into a non-radiative gas cannot reproduce TNG's S(k). TNG's matter suppression comes from
  kinetic AGN winds and the cooling / heating cycle. Matching it would need a kinetic (momentum) channel and a UV background
  plus cooling -- a modelling decision, not a coupling value.

**Still open:**

1. The Gadget-4 128^3 reference (sec 11) was killed at node end; restart from `refruns/bench_gadget_res128`.
2. User decisions: a kinetic feedback channel and a UV background / cooling (above); ETA1 (sec 11); the calibration target
   (sec 12).

## 14. Opt-in sub-grid physics: cooling + UV background, kinetic feedback, reionization bubbles, convolution radiative transfer (2026-11-21)

User: "consider how difficult a kinetic feedback channel and cooling would be, all of these would be lovely opt-in features. try this
out here. simultaneously consider the application of reionization bubbles and radiative transfer through the same medium via
optimized convolution". All four are BUILT, opt-in (off by default, `FeedbackParams` fields), gated, and run on the CAMELS TNG
benchmark of sec 13.

**How hard each one was, and why** (the assessment asked for):

* **Cooling: moderate, and the hard part is stiffness, not rates.** The rates are textbook (KWH96, ~40 lines). A z = 0 halo cell has
  t_cool far below a BullFrog step, so an explicit update is useless. A table lookup inside a Newton iteration is not robust either
  (the cooling curve has three peaks). Solution: bisection in log T (always converges) followed by ONE Newton step whose root is
  gradient-stopped, so the derivative comes from the implicit function theorem. FD-exact gradient (gate S1) through a
  non-differentiable solver. Real limits: no metals; mu fixed at 0.59 in the T <-> e conversion (neutral gas: 1.22); stars are
  not removed from the gas.
* **The UV background must come WITH cooling.** Without it cooled gas collapses to 1e2 K. An ionisation-EQUILIBRIUM table misses
  the ~2e4 K released when neutral gas is first ionised: it is added explicitly as `T_reheat` x the reionization switch's
  increment per step.
* **A resolution floor is mandatory.** Cooled gas would otherwise collapse to one cell. Here this is a Jeans pressure floor
  (Truelove: Jeans length >= `n_jeans` cells), the grid form of an effective equation of state. At dx = 0.098 Mpc/h it binds at
  ~1e5 K x (1 + delta) / 1000 at z = 0 for N_J = 1: this mesh cannot host galaxies, only halo gas cooled to its own resolution.
* **Kinetic feedback: easy, once the momentum rule is fixed.** A stochastic event in a cell pushes its 6 face neighbours OUTWARD
  with EQUAL momentum magnitudes, sized so the kinetic energy equals the event energy for gas at rest. Net momentum is exactly zero
  (an isotropic random-direction kick conserves it only on average, as in TNG). Gate S2: net momentum 0 to the bit; energy
  3000 / 3000 (1e50 erg).
* **Reionization bubbles and radiative transfer via convolution: easy on the machinery we already have, but the RT is a
  mean-free-path approximation, not a ray tracer.** Both reduce to ONE FFT-free multi-scale operator: a Gaussian pyramid (binomial
  blur + 2x restriction, O(N^3)) read back by trilinear prolongation in Horner form (also O(N^3)).
  * Bubbles = the excursion set (21cmFAST's algorithm, Gaussian filters): max over scales of zeta <rho S>_R / <rho>_R, the max
    taken inside the read-back.
  * RT = the optically thin, mean-free-path-attenuated kernel e^{-r/lambda} / (4 pi r^2). It is FITTED as a non-negative sum of
    the pyramid's own MEASURED level responses, 3 widths per octave (level l blurred 0 / 1 / 3 extra passes), against the
    cell-averaged kernel normalised to the continuum photon budget. The homogeneous remainder nbar sigma (lambda - sum w) is added,
    exact because the read-back preserves sums.
  * Real limits: lambda is uniform per step. The receiver-local / iterated mfp (Davies & Furlanetto 2022) is the next step and
    costs nothing extra (weights by the receiving cell's lambda). Shadowing by intervening neutral gas is not modelled.

**Gates** (`investigations/gas_subgrid_gates.py` -> `results/gate_gas_subgrid.json`, CPU float64):

| gate | result |
|---|---|
| S1 non-stiff hot halo (rho 1e3, 1e6 K, 1e7 yr) | 9.522e5 K = fine explicit reference 9.522e5 K |
| S1 stiff dense gas (rho 1e4, 3e8 yr) | 9185 K vs reference 8861 K (4 implicit sub-steps; 1 step gave 1.18e4) |
| S1 photo-heated IGM from 100 K (Gamma_12 0.86, 3e8 yr) | 4011 K vs 4471 K (1 step: 3304) -- the remaining transient error is 10% |
| S1 gradient dT1/drho, dT1/dT0 | -81.065 / 1.0818 = FD to 5 digits |
| S2 kinetic | net momentum 0.00e+00, KE 3000 = event 3000 |
| S3 RT, uniform source, lambda 3 / 20 / 200 cells | Gamma / (nbar sigma lambda) = 1.0000 at every lambda; point source per shell max 2.2 / 1.8 / 1.7%, photon-weighted 0.4-0.6% |
| S4 bubbles | x_ion in [0, 1]; ionised volume 1.4 / 28 / 59% for zeta 1 / 10 / 100 (monotone) |

Bugs found by the gates before any production run (all fixed): one implicit step per BullFrog step (stiff tail and transient
both off by 30-40%); the RT far term as an e^{-R/lambda} tail double-counted the coarse levels' periodic wrap (+3-8%); the lattice
1/r^2 shell sum over-counts the continuum photon budget by up to 17% at lambda ~ 3 cells.

**CAMELS TNG CV_0 runs (sec 13 setup: 256^3, 48 steps, stochastic mode).** All runs use the same star formation (threshold, eps_* 0.0128,
beta 2.0, delta_* 200, delta_q 3000) and thermal couplings eps_SN 1.0 / eps_rf 0.15, kinetic eps_kin 0.2, dT_kin 1e8 K. Records in
`results/gate_camels_tng.json`.

| run | S_ours k=1 / 2 / 4 / 8 (TNG 0.983 / 0.941 / 0.865 / 0.750) | gas P vs TNG k=2 / 4 | pressure vs TNG k=2 / 4 | stars (TNG 1.66e8) | fwd |
|---|---|---|---|---|---|
| thermal only, no cooling (sec 13) | 0.991 / 0.971 / 0.954 / 0.950 | 1.05 / 0.93 | 0.61 / 0.49 | 1.14e8 | 5.5 s |
| cooling + uniform UVB, no feedback | 1.001 / 1.006 / 1.016 / 1.037 | 1.33 / 1.66 | 0.73 / 0.71 | 7.15e8 | 24.2 s |
| cooling + UVB + thermal | 0.988 / 0.971 / 0.949 / 0.961 | 1.05 / 0.92 | 0.62 / 0.51 | 1.66e8 | 28.9 s |
| cooling + UVB + thermal + kinetic AGN | 0.985 / 0.960 / 0.936 / 0.957 | 0.99 / 0.80 | 0.59 / 0.46 | 1.49e8 | 37.9 s |
| same, UVB from bubbles + convolution RT | 0.986 / 0.964 / 0.941 / 0.964 | 1.01 / 0.83 | 0.62 / 0.48 | 1.47e8 | 36.3 s |

* **Cooling behaves physically.** On its own it ENHANCES matter power (S > 1, the known cooling contraction) and quadruples star
  formation (dense gas accumulates above the threshold). Feedback on top self-regulates the stars to TNG's 1.66e8 without retuning.
  Absolute IGM check: the median T at 1 + delta ~ 1 is 5.7e3 K with the uniform UVB (3.6e3 without it; TNG 1.3e4). Right
  order, ~2x cool -- the approximate UVB shape and the fixed mu.
* **Kinetic AGN is the strongest lever on the MATTER**, not just the gas: S_ours at k = 4 is 0.954 -> 0.936. The gas profile reaches
  TNG's at k = 2 (0.99) and is over-evacuated at k = 4 (0.80). The slices show large hot outflow bubbles reaching further into the
  voids than TNG's.
* **The remaining gap is at k >= 4: our S(k) turns back UP (0.957 at k = 8 vs TNG 0.750).** Our N-body itself is 0.66 of the
  DM-only twin at k = 8 (no pair force, 1x mesh): halo cores are unresolved, so there is little small-scale DM power for feedback
  to remove. A feedback-calibration claim above k ~ 4 needs the P3M pair force (`LH_PP`) or a 2x mesh first.
* **Pressure is low in every variant (0.46-0.73 at k = 4).** Our feedback makes hot, LOW-pressure bubbles; TNG's halo atmospheres
  are pressure-supported. This is the observable this model gets worst (relevant to tSZ).
* **Bubbles + RT: absolute checks FAIL, as calibration** (`fb_x_ion_*`, `fb_g12_rt_mean` in the run file):
  * reionization is far too late: x_ion(volume) 0.03 / 0.16 / 0.46 at z = 7.1 / 4.9 / 2.7. At this resolution little gas
    exceeds delta_* before z ~ 5; zeta would need ~30x;
  * Gamma_RT overshoots the UVB at low z: 1.0 / 2.5 vs ~0.7 / 0.05 at z = 1.7 / 0.1, and undershoots it at z > 3. Worseck's mfp
    fit is only valid at z > 2.3, there is no redshifting horizon (photons leave the ionising band in ~c/H), and f_esc = 0.1 at
    low z is too high;
  * the matter / gas results barely change vs the uniform UVB, as expected: the UVB matters for the IGM, not haloes. The IGM
    reads 2.3e4 K (over-heated by the high Gamma).
  * Next: calibrate zeta to an absolute x_ion(z) (Planck tau / z_re ~ 7.7); an effective attenuation 1 / lambda_eff = 1 / lambda
    + 1 / lambda_H with lambda_H ~ c / (3 H) [the photon-number loss rate for nu^-1.5 sources]; f_esc(z); and the receiver-local
    lambda.
* **Cost:** cooling is the expensive piece. 24 s vs 2.3 s forward at 256^3: 4 sub-steps x 36 bisections x 3 trilinear table
  lookups per cell. Levers: 20 bisections from the previous step's T, a 2-D table when Gamma is uniform, a Pallas kernel. Kinetic
  events raise the substep count (Courant on 1000 km/s winds: 87 pairs in one step); the RT pyramid is cheap (+0 within noise).

Figure: `figures/camels_tng_slices.{pdf,png}` (rows TNG / no feedback / cooling + UVB / + thermal + kinetic / RT + bubbles).

## 15. Calibrating the sub-grid model to IllustrisTNG / CAMELS (2026-11-21/22)

User: "match the calibration variables to Illustris and Camels, build any Kinetic AGN, etc, needed".

**Parameter mapping** (TNG: Pillepich et al. 2018, Weinberger et al. 2017; CAMELS: Villaescusa-Navarro et al. 2021):

| TNG / CAMELS | ours (`FeedbackParams`) | TNG value -> ours |
|---|---|---|
| SN wind energy e_w = e_bar_w N_SNII 1e51 erg x metallicity factor (A_SN1) | `eps_sn` (1e49 erg per M_sun formed) | 3.6 x 0.0118 x 1e51 x (0.25 .. 1) ~ 1-4e49 -> **2.0** |
| wind thermal fraction tau_w = 0.1 | `sn_kin_frac` | **0.9** kinetic |
| wind speed v_w = 7.4 sigma_DM, >= 350 km/s (A_SN2) | `dT_kin_sn` (kick energy per unit mass as a T) | ~650 km/s -> **1e7 K** (scales as A_SN2^2) |
| BH growth (Bondi, seeds 8e5 / h M_sun in > 5e10 / h hosts) | `f_bh` x the core accretion proxy eps_* m(delta > delta_q) / t_ff | calibrated to TNG CV_0's rho_BH = **1.49e6 M_sun/Mpc^3** |
| thermal (quasar) mode eps_r eps_f = 0.2 x 0.1 | `eps_rf` | **0.02** |
| kinetic mode eps_f,kin <= 0.2 (A_AGN1) | `eps_kin` | **0.2** x A_AGN1 |
| kinetic event energy threshold f_re 1/2 sigma^2 m_enc (A_AGN2, burstiness) | `dT_kin` | f_re = 20, sigma ~ 250 km/s -> **3e7 K** |
| mode switch chi = min(0.002 (M_BH / 1e8)^2, 0.1): kinetic for M_BH >~ 1e8.2 | `agn_switch` + `log10_m_kin` on a host-mass field | M_200 ~ 1e12.2, corrected for the proxy's bias (below) |

**Built for it:**

* **`host_log10_mass`:** a per-cell host mass from the same Gaussian pyramid as sec 14. It is the largest level whose mean
  contrast exceeds Delta, with mass rho_m <rho>_l (2 pi)^{3/2} sigma_l^3, sigma_l MEASURED from the level's response. It is
  calibrated on TNG's own z = 0 total density: Delta = 200 gives a largest host of 1e13 and 6% of the mass above 1e12. Delta = 50
  gives 2e13 and 12% (Sheth-Tormen for the full P(k): 31%; a 25 Mpc/h box lacks the large modes). It is BIASED LOW by ~2-3x in
  mass -- a Gaussian-weighted mean dilutes a halo -- so the switch mass is a calibration variable, not TNG's number.
* **Mode switch:** chi = sigmoid((log M_host - log10_m_kin) / 0.15). The thermal AGN budget gets (1 - chi), the kinetic chi.
* **Separate kick energies** for SN winds and AGN events.
* **Diagnostics:** `m_bh` (BH growth per step), `f_kin_agn` (kinetic share of the AGN budget).
* **`investigations/camels_calib_summary.py`:** stellar mass, BH mass, SFH per z-bin vs TNG (from its stellar formation times),
  IGM temperature -> `results/gate_camels_calib.json`.

**Round 1** (TNG values as mapped, eps_* 0.0128 from sec 13, f_bh 0.93 from a scaling of the sec 14 run, switch 12.2; eps_kin 0.2 /
0.05 / 0.0125). All three are IDENTICAL, because the kinetic channel never fired:

* kinetic share 1-2% at z = 0, because the proxy's hosts sit below 12.2;
* stars 3.0e7 vs TNG 1.66e8 (SFH 0.10-0.28 of TNG's in every z-bin): TNG-strength winds regulate star formation and eps_* must
  rise;
* rho_BH 1.5e5 vs 1.49e6;
* the IGM at 5.2e4 K (TNG 1.3e4), traced to a BUG: the logistic star-forming / AGN selections had an exponential tail. Summed
  over every mean-density cell and boosted by (1 + z)^2, it formed stars and grew BHs at z = 35 (m_bh 2e8 M_sun per step at
  z = 35). FIXED: the selections are cut 4 widths below threshold. This affects the threshold-model runs of secs 13-14 slightly
  (early-time sources), not their low-z conclusions.

**Round 2** (tail fixed): eps_* 0.064 / 0.032 (x5 / x2.5), f_bh 2.0 (aimed at rho_BH with the higher star formation), switch
11.8, eps_kin 0.2 / 0.05.

Round 2 results (TNG-strength winds; the AGN never fires because no gas exceeds delta_q = 3000 -- max 1 + delta_gas = 657 at
z = 0 with winds; rho_BH 4.3e3):

| eps_* | stars formed (TNG alive 1.66e8) | S_ours k=2 / 4 / 8 (TNG 0.941 / 0.865 / 0.750) | gas P vs TNG k=2 / 4 | pressure k=2 / 4 | T_IGM (TNG 1.3e4) |
|---|---|---|---|---|---|
| 0.064 | 1.85e8 | 0.927 / 0.865 / 0.870 | 0.76 / 0.39 | 0.43 / 0.25 | 9.7e3 K |
| 0.032 | 1.49e8 | 0.942 / 0.886 / 0.880 | 0.87 / 0.51 | 0.48 / 0.29 | -- |

SN winds ALONE reproduce TNG's matter suppression at k = 2-4, but they evacuate the halo gas: gas power 0.4-0.5 and pressure 0.25-0.3
at k = 4. The matter is right for the wrong reason -- the gas / pressure observables break the degeneracy.

**BH accretion rebuilt (round 3).** BHs now follow the TOTAL matter, not a gas threshold. `inject` takes `rho_tot` (cosmo_gas
passes 1 + delta of the step's Poisson source). Accretion = f_bh x m_gas / t_ff(rho_tot) inside resolved haloes (total contrast
> 200) of seeded hosts (M_host > 10^10.7, TNG's 5e10 / h); host mass and switch from the total density.

Round 3 (eps_* 0.064, switch 11.8, eps_rf 0.02 thermal, dT_kin 3e7):

| f_bh, eps_kin | rho_BH (TNG 1.49e6) | stars | S_ours k=2 / 4 / 8 | gas P k=2 / 4 | pressure k=2 / 4 | T_IGM | kin. share z=0 |
|---|---|---|---|---|---|---|---|
| 1e-4, 0.2 | 6.0e4 | 1.11e8 | 0.812 / 0.760 / 0.777 | 0.25 / 0.10 | 0.15 / 0.04 | 1.9e4 | 0.46 |
| 4e-4, 0.2 | 1.4e5 | 9.0e7 | 0.783 / 0.751 / 0.790 | 0.15 / 0.07 | 0.10 / 0.02 | 7.1e4 | 0.49 |
| 4e-4, 0.05 | 1.7e5 | 9.2e7 | 0.785 / 0.753 / 0.793 | 0.16 / 0.07 | 0.11 / 0.02 | 6.4e4 | 0.51 |

**The central finding of the calibration: TNG's nominal AGN efficiencies do not transfer to a 100 kpc mesh.** With BHs 10-25x
LIGHTER than TNG's, the AGN already blows the halo gas out completely (gas power 0.07-0.25, pressure 0.02-0.15). eps_kin barely
matters (0.2 vs 0.05): the THERMAL mode at TNG's 0.02 dominates. In TNG the quasar-mode energy goes into kpc-scale dense gas and
is largely radiated away (its thermal mode is known to be inefficient). On our mesh every erg couples to a 1e9-1e10 M_sun cell
that cannot cool. TNG's parameters are effective values for TNG's resolution (TNG itself calibrates them at TNG100). On this
mesh they are recalibrated against TNG's OUTPUTS -- S(k), gas power, pressure, SFH, rho_BH -- not copied.

Round 4 (BH growth aimed at TNG's rho_BH with f_bh 4e-3; AGN effective coupling cut to 1/200 and 1/50 of TNG's nominal at TNG's 10:1
kinetic:thermal ratio, eps_rf 1e-4 / eps_kin 1e-3 and x4; SN 70% THERMAL, sn_kin_frac 0.3; plus an SN-only control):

| run | rho_BH | stars | SFH / TNG z-bins 0-0.5 .. 3-5 | S_ours k=2 / 4 / 8 | gas P k=2 / 4 | pressure k=2 / 4 | T_IGM |
|---|---|---|---|---|---|---|---|
| SN only (70% thermal) | 0 | 1.87e8 | 1.66 1.37 0.88 0.68 1.07 | 0.918 / 0.861 / 0.879 | 0.72 / 0.37 | 0.43 / 0.25 | 1.38e4 |
| + AGN x1 (1/200 TNG) | 3.8e6 | 1.41e8 | 0.69 0.86 0.76 0.66 1.09 | 0.843 / 0.782 / 0.789 | 0.39 / 0.14 | 0.24 / 0.09 | 1.56e4 |
| + AGN x4 (1/50 TNG) | 2.5e6 | 1.19e8 | 0.44 0.57 0.63 0.64 1.08 | 0.812 / 0.761 / 0.771 | 0.25 / 0.09 | 0.16 / 0.04 | 2.1e4 |

**Where the calibration stands at node end (no default changed):**

* **Calibrated to TNG's absolute numbers:**
  * stars: eps_* 0.032-0.064 with TNG winds gives 1.5-1.9e8 vs TNG 1.66e8; the SFH is within 0.66-1.7 of TNG's per z-bin. Too
    much late star formation with SN only; AGN cuts the late bins.
  * BH mass: f_bh ~ 1.6e-3 hits rho_BH = 1.49e6 (4e-3 gives 3.8e6 / 2.5e6 at AGN x1 / x4).
  * IGM temperature: 1.4-1.6e4 K with winds vs TNG 1.3e4.
  * kinetic AGN share: 0.5 at z = 0, 0.1 at z ~ 2 (TNG: kinetic at low z in massive BHs).
  * The UVB, stars, BHs and the IGM are now each within a factor < 2 of TNG.
* **NOT calibrated: no setting reproduces TNG's S(k) AND its gas / pressure together.** Runs that match TNG's matter suppression at
  k = 2-4 have 2-3x too little gas power and 3-4x too little pressure at k = 2-4. Runs that keep the gas (sec 14's thermal +
  kinetic) suppress too little.
* **DM back-reaction is NOT the missing piece:** TNG's own DM vs its DM-only twin is 1.009 / 0.990 / 0.931 at k = 2 / 4 / 8 -- it
  barely responds at k <= 4. Ours already responds by 1-5% (P_DM(fb) / P_DM(nofb) 0.98-0.99 at k = 4). TNG's k = 2-4 suppression
  is gas redistribution, and our feedback pays 2-3x more gas per unit of matter suppression.
* **Pressure is low by ~20% even at k = 0.5 in EVERY run, with or without feedback:** a feedback-independent offset in the hot
  gas. Suspects: the fixed mu, missing metal-line cooling (no metals), TNG's hotter group atmospheres.
* Open, in order:
  1. why our ejection costs so much gas -- the kick is applied to a whole 1e9-1e10 M_sun cell, whereas TNG's winds recouple in
     the CGM and AGN kicks act on ~1e7 M_sun of gas: try sub-cell mass loading (kick a fraction of the cell's mass);
  2. the large-scale pressure offset;
  3. the matter resolution limit above k ~ 4 (sec 14, LH_PP or a 2x mesh).

Figure: `figures/camels_tng_slices_calib.{pdf,png}` (rows TNG / no feedback / sec 14 thermal + kinetic / TNG winds / TNG winds + BH
AGN). Records: `results/gate_camels_tng.json` (spectra, key "compare"), `results/gate_camels_calib.json` (stars, BHs, SFH, IGM).

## 16. Multiple fluid simulations at once, and clean gradients for marginalisable sub-grid parameters (2026-11-22)

User: "try comparing vs multiple fluid sims at once and focus on taking clean gradients. We want later to have fluid parameters we can
marginalize over to manage model misspec".

### 16.1 Three hydro codes on ONE set of initial conditions

CAMELS CV_0 of **IllustrisTNG (AREPO), SIMBA (GIZMO) and Astrid (MP-Gadget)** share the same 2LPTic ICs (2LPT.param: seed 1, identical
cosmology, Nsample 256): one forward of ours is compared with all three at field level. (Swift-EAGLE's CV ICs come from monofonIC:
different phases, excluded; CROCODILE is not public.) `camels_tng_bench.py truth SUITE` (TNG / SIMBA / Astrid; BH mass is now `BH_Mass`,
the earlier TNG figure 1.49e6 used particle dynamical masses: the true TNG rho_BH is 6.25e5) and `investigations/camels_multisim.py`
-> `results/gate_camels_multisim.json`. Each suite's DM-only twin agrees with TNG's to 1.000 (r = 1.0000) at k <= 4 -- the DM codes
agree; everything below is baryonic physics.

| suite | S(k) = P_tot / P_DMO at k = 0.5 / 1 / 2 / 4 / 8 | gas P vs TNG k = 0.5 / 2 / 4 | rho_* | rho_BH | T_IGM (median at 1 + delta ~ 1) |
|---|---|---|---|---|---|
| TNG | 0.992 / 0.983 / 0.941 / 0.865 / 0.750 | 1 | 1.66e8 | 6.25e5 | 1.3e4 K |
| SIMBA | 0.897 / 0.852 / 0.786 / 0.737 / 0.655 | 0.49 / 0.21 / 0.18 | 2.11e8 | 5.81e5 | **1.5e6 K** |
| Astrid | 0.996 / 0.989 / 0.964 / 0.925 / 0.842 | 1.06 / 1.26 / 1.74 | 1.01e8 | 1.52e6 | 4.4e3 K |

* **The codes disagree far more than any of our residuals.** SIMBA's jets suppress matter already at k = 0.5 (10%) and heat the IGM to
  1.5 MK; Astrid barely suppresses and keeps its gas clustered. Gas-field r vs TNG at k = 4: SIMBA 0.889, Astrid 0.948.
* **Our no-feedback run is Astrid's gas to 2-3% at k <= 2** (r >= 0.997): 1.02 / 1.03 / 1.02 at k = 0.5 / 1 / 2.
* None of our runs reaches SIMBA's large-scale suppression (our S at k = 0.5 never below 0.988): that needs energy carried to Mpc scales
  (SIMBA's jets: ~7000 km/s).
* **Implication for marginalisation:** the misspecification the sub-grid parameters must absorb is the SIMBA-TNG-Astrid spread
  (S(k = 2) 0.79-0.96, gas power x 0.2-1.3), not the few-% residual against one code.

### 16.2 Clean gradients through the full sub-grid model

**The parameters are traced.** `feedback.inject(..., theta=)` takes a dict of traced scalars overriding the numeric fields
(`feedback.THETA_KEYS`); the static `FeedbackParams` keeps the structure (channels, modes, switches). `cosmo_gas.run(..., theta=)` threads
it through every step. `hyppm/fluid/subgrid_model.py` is the CAMELS-geometry wrapper (Fourier-truncated TNG CV_0 ICs, schedule resolved
once on the host, `forward(theta)`, differentiable summaries); coordinates u = ln(param) for positive parameters.

**What had to change for the gradients to be clean** (each found by the gate below, not assumed):

* **The hard 4-width cutoff on the star-forming / AGN / halo selections** (sec 15's tail fix) was a step in the forward
  (sigmoid(-4) = 1.8% jump). It is now `smooth_window`: the logistic times a 5x narrower logistic 4 widths below.
* **sqrt of the kick energy at zero:** infinite derivative, 0 x inf = NaN gradient in every cell without a budget. Fixed with a
  double-where safe sqrt.
* **The event energy CANCELS in the deterministic mode** (p ~ 1 / dT, energy per event ~ dT). The gate found d/d dT_kin = 0 exactly,
  i.e. CAMELS's A_SN2 (wind speed) and A_AGN2 (burstiness) had NO effect. The relaxed "soft" trigger does not rescue it (for rare
  events, p << tau, the injected energy is again dT-independent). The physical, differentiable form is a **mass-loaded wind**:
  momentum 2E / v_w shared outward by the 6 neighbours (capped at the full-energy kick), the remainder E - P^2 sum 1/(2 rho_n)
  thermalised in the neighbours. Momentum exact, energy = budget for neighbours at rest, smooth in v_w. It is also the sub-cell mass
  loading sec 15 named as the lever against over-ejection.
* **float32 once the step constants are traced.** Products like eps x 1e49, eps x c^2 M_sun and conv x 1e10 M_sun overflowed, and
  G rho_phys ~ 1e-36 is denormal. The constant ratios are now formed on the host in double, and the free-fall time at mean density
  is a per-step constant (`t_ff0_yr`).
* **Compile time.** The step loop was unrolled: 1350 s to compile + run the gradient at 32^3 x 8 steps. It is now one `lax.scan`
  per run of equal Strang-pair count (stacked per-step constants): 120 s, **bit-identical** loss and gradients. Pair counts are
  rounded up to a 1.5x ladder (1, 2, 3, 4, 6, 8, 12, ...): fewer distinct compiles in the schedule pass, longer scan runs, at most
  1.5x substeps.

**Gate** (`investigations/gas_grad_gates.py` -> `results/gate_gas_grad.json`). Float64, 32^3 x 8 steps, full model (Godunov gas + DM,
cooling + uniform UVB, thermal + kinetic SN, halo BH accretion, thermal / kinetic AGN with the host-mass switch), mean mode. L = a
random combination of all fit summaries; AD vs central FD (h = 1e-3 in u):

| parameter | rel. error | parameter | rel. error |
|---|---|---|---|
| eps_star | 1.2e-4 | f_bh | 1.5e-5 |
| eps_z_slope | 4.5e-4 | eps_rf | 3.3e-6 |
| delta_star | 1.3e-4 | eps_kin | 1.6e-5 |
| eps_sn | 5.7e-4 | dT_kin (A_AGN2) | 3.5e-6 |
| sn_kin_frac | 2.0e-3 | log10_m_kin | 7.3e-6 |
| dT_kin_sn (A_SN2) | 8.6e-6 | IC: particle positions (+ gas built from them) | 1.8e-3 |
| | | IC: particle momenta (+ gas) | 1.2e-3 |

An independent 1% perturbation of the six gas variables fails (6-25%), and that is NOT an adjoint error: it flips the dual-energy
branch of the cold 10 K IGM, a discontinuity by design. The physical direction -- particles perturbed, gas built from them inside the
graph, as an inference moves -- passes. Float32 forward and gradient at 32^3: finite, no overflow (checked with warnings as errors).

### 16.3 Gradient-based fits to each code (`investigations/camels_fit_subgrid.py`, `results/gate_camels_fit.json`)

Mean-mode model (cooling + uniform UVB, thermal + mass-loaded kinetic SN, halo BH accretion, thermal / kinetic AGN with the host-mass
switch), 9 parameters in u-coordinates, Adam (lr 0.15) with exact gradients, Courant schedule re-resolved every 10 iterations or on a
violation. Loss: S(k) vs our own no-feedback run; gas and pressure power vs the code after dividing out OUR measured N-body deficit
T_N = P_dm(ours) / P_DMO(code); mean pressure (absolute); rho_*, rho_BH (sigma 0.3 dex). 6 log k-bands 0.5-4 h/Mpc, sigma 0.05 in
log power. Same truth-free starting point for every code.

**Three things the first round (128^3) taught, each of which changed the setup:**

1. **The "pressure" of the truth fields was mis-defined.** gas x T_mw uses each particle's own mu (from its electron abundance), so
   cold neutral gas counts twice per unit internal energy relative to our fixed-mu convention. Thermal pressure (gamma - 1) rho u is
   mu-free: `truth` now stores `Pu` = CIC of m u and the fits use it (also for the absolute mean pressure).
2. **Sub-grid parameters do not transfer across resolution.** The 128^3 TNG best fit re-evaluated at 256^3
   (`camels_fit_restest.py`): stars -0.96 -> -0.05 in log, gas residual +0.13 -> +0.65 at k = 3.4, while our N-body deficit T_N is
   unchanged (0.99 -> 0.76 at both). The k-dependent pressure tilt at 128^3 was the GAS resolution, not the N-body. Fits are done at
   the resolution the model will be used at (256^3 = the codes' own particle spacing).
3. **The 128^3 optimum sat in a degenerate corner:** feedback weakened until the kinetic-AGN switch passed the largest host
   (10^13.7-14). The Fisher matrix there had 3 constrained directions out of 9 (eigenvalues 0.3-2.2, the rest < 5e-3), the
   kinetic-AGN parameters unidentifiable. It was escaping the mis-defined pressure (1.), not calibrating.

**256^3 fits (mu-free pressure):**

| | Astrid (best L 39.2, 25 it) | TNG (best L 235.4, 20 it) |
|---|---|---|
| S(k) ours / code, k = 0.6 -> 3.4 | 1.004 -> 1.056 | 1.007 -> 1.091 |
| gas power (after T_N) | 1.03 -> 1.12 | **1.08 -> 1.47** |
| pressure fluctuation power (after T_N) | 0.87 -> 0.81 | **0.75 -> 0.63** |
| mean pressure (absolute) | 0.86 | 0.99 |
| rho_* / rho_BH | 1.8x / 2.1x | 1.1x / 5.4x |
| eps_* / eps_SN / sn_kin_frac / v-wind (dT_kin_sn) | 0.0149 / 0.47 / 0.40 / 3.7e6 K | 0.0205 / 0.64 / 0.36 / 4.7e6 K |
| f_bh / eps_rf / eps_kin / dT_kin / log M_kin | 1.1e-3 / 2.5e-5 / 2.9e-4 / 7.6e6 / 13.1 | 1.4e-3 / 3.4e-5 / 3.6e-4 / 9.8e6 / 12.9 |

* **Astrid is fit to within sigma in everything but the pressure normalisation** (fluctuations and mean both -13 to -14%: an amplitude,
  not a shape).
* **TNG exposes a missing channel.** Its gas is LESS clustered than ours AND its pressure MORE structured: hot, pressure-supported halo
  atmospheres. Every channel of ours either cools away (thermal, in one cell) or ejects (kinetic); the fit can only trade gas against
  pressure (iterations 5 -> 20: pressure chi^2 1074 -> 230 while gas 19 -> 288).
* **Added for it: `agn_heat_level`**, the thermal AGN energy spread over a halo-scale region by the same pyramid (continuous level
  index, hat weights between levels: energy-exact, differentiable; gate d/d level 9.1e-6).
* **Halo-scale heating does not resolve the TNG tension (negative result).** A refit warm-started from the TNG best with `agn_heat_level`
  free (start 2 = sigma 2.7 cells) went to best L 235.18 vs 235.37 without it. The optimiser walked the level back in (2 -> 1.27); at the
  fitted thermal AGN efficiency (eps_rf ~ 2.5e-5) there is too little thermal AGN energy for its spatial distribution to matter. The
  missing ingredient is not WHERE the thermal energy goes but a population of hot, bound halo gas -- in TNG, the kinetic-mode energy
  thermalised inside massive haloes. Next candidate: thermalise the kinetic wind's remainder over the halo scale (the `_spread` operator
  applied to the mass-loaded wind's thermal part) rather than in the 6 neighbours.
* **Systematic under-suppression at high k.** In both 256^3 fits our S(k) lies above the code's by 0.4 -> 5.6% (Astrid) and 0.7 -> 9.1%
  (TNG) from k = 0.6 to 3.4: within 1-2 sigma per band at the 5% floor, but coherent. Figure: `code-comp/camels_subgrid_fits.{pdf,png}`
  (`investigations/plot_camels_fits.py`).
* **SIMBA (partial, 10 + 5 iterations, best L 988).** The first attempt took ~420 s per iteration because nearly every step re-resolved /
  recompiled the Courant schedule as the winds sped up. Resumed from its iteration-5 point with `CF_CFL=0.45` (headroom), it ran at 42 s
  per warm iteration. At the best point (eps_SN 1.34, sn_kin_frac 0.49, SN wind 3.2e7 K ~ 900 km/s, f_bh 0.015, eps_kin 3.7e-3, AGN kick
  1.1e8 K ~ 1700 km/s, kinetic switch 10^10.6):
  * **S(k) is reproduced to within 4% from k = 0.6 to 3.4**, including the Mpc-scale suppression no earlier run reached (0.93 vs
    SIMBA's 0.90 at k = 0.6): ours / SIMBA 1.039 / 1.024 / 0.995 / 0.972 / 0.961 / 0.972;
  * the gas and pressure SHAPES are wrong: gas 1.39 -> 0.58, pressure fluctuations 3.1 -> 0.38 from k = 0.6 to 3.4 (SIMBA's jets
    spread the gas to Mpc scales; ours stay too clustered at low k and over-evacuate at high k); mean pressure 0.59, stars 0.31x,
    BHs 3.7x. Not converged.
* **Summary of the three codes:** the model's parameter family reaches EVERY code's matter suppression (TNG, Astrid and SIMBA, which
  span S(k = 2) 0.79-0.96); what differs between the codes -- and what the model reproduces only for Astrid -- is the spatial
  distribution of the hot gas. For marginalisation over S(k) the parameters already span the misspecification; for gas / pressure
  observables (tSZ, X-ray) they do not yet.

### 16.4 Toward marginalisation: what is ready, what is open

Ready:
* every sub-grid parameter is a traced, gated input (AD = FD), and so is the IC; a joint (IC, theta) HMC or a profile over theta needs
  no new machinery -- `subgrid_model.Model.forward(theta, x0, p0)` with gas built from the particles inside the graph;
* the per-code best fits give the first, concrete scale of the model misspecification in parameter space (16.3 table);
* the 256^3 gradient costs ~35 s (one A100, 61 GiB peak: one fit per GPU).

Open, in order:
1. the TNG pressure / gas tension (hot bound atmospheres) -- 16.3;
2. a SIMBA fit (fast winds' cost);
3. the Fisher matrix at the TNG and SIMBA 256^3 fits. **Astrid's is done** (`camels_fit_fisher.py`, row-by-row reverse passes --
   `jax.jacrev` vmaps the backward over every residual: 247 GiB; 21 rows in 20 min; `results/gate_camels_fit_fisher.json`):
   eigenvalues 17 / 2.1 / 1.1 / 0.14 then <= 8e-3 -- **about four effective parameters out of nine** on these observables. Best
   constrained: the SN energy (eps_* and eps_SN equally: their product) with BH growth; least: the kinetic channels (eps_kin, wind
   speeds). A marginalisation should therefore sample the well-constrained eigen-directions freely and put the across-code spread
   (16.3 table) as the prior on the weak ones -- the data at this level do not pin them;
4. turn the three fits into a prior: a Gaussian in u centred on the codes' mean with covariance >= their spread, then check that a joint
   (IC, theta) posterior on one code's mock, with theta marginalised, recovers the cosmological / IC summaries unbiased against the
   OTHER codes -- the test that the parameters absorb the misspecification rather than just fit one code.

## 17. The hot-gas problem, gas phase diagrams and shocks vs the three codes, and the sub-grid prior (2026-11-22)

User: "Fix hot gas problem and then build prior. Check impact on density-temperature gas phase diagram and compare to target codes, show me
result of this and the shocks vs all at field-level in code-comp".

### 17.1 Diagnosis first: phase diagrams and shocks of the current fits (`investigations/camels_phase_shocks.py`)

Applied IDENTICALLY to every code and to ours on the same 256^3 mesh: mass, mass x T and momentum smoothed by the same 1-cell Gaussian
before T and v are formed. **Without the smoothing the analysis is wrong:** particle codes leave CIC cells EMPTY in voids at 1 particle per
cell (T = 0), and the shock finder flagged them as Mach > 30 "shocks" over the voids (first version). Gas velocities of the codes are
now in the truth files (`gmom`). Fields of our fits: `investigations/camels_fit_fields.py` -> RUNDIR/fitfields_<tag>.npz.

**Phases** (Dave et al. 2010 split; smoothed fields; `code-comp/camels_phase_fits.{pdf,png}`):

| | diffuse | WHIM | hot (> 1e7 K) | condensed |
|---|---|---|---|---|
| TNG / our TNG fit | 0.393 / 0.404 | 0.595 / 0.592 | **0.012 / 0.005** | 0 / 0 |
| SIMBA / our SIMBA fit | **0.062 / 0.302** | 0.919 / 0.688 | 0.019 / 0.010 | 0 / 0 |
| Astrid / our Astrid fit | 0.402 / 0.403 | 0.585 / 0.594 | **0.012 / 0.003** | 0 / 0 |

**Where the thermal energy is** (TNG vs our TNG fit, by 1 + delta_gas bin: energy share / mass share / mass-weighted T):

| 1 + delta | TNG | ours |
|---|---|---|
| 0-1 | 0.016 / 0.189 / 8.5e4 K | 0.007 / 0.193 / 3.5e4 K |
| 1-10 | 0.093 / 0.364 / 2.6e5 K | 0.061 / 0.301 / 2.0e5 K |
| 10-100 | 0.298 / 0.317 / 9.5e5 K | 0.313 / 0.347 / 9.1e5 K |
| 100-1000 | 0.495 / 0.123 / 4.1e6 K | 0.619 / 0.158 / 3.9e6 K |
| > 1000 | **0.097 / 0.007 / 1.4e7 K** | **0 / 0 / --** |

**The hot-gas problem is a CORE-DENSITY problem, not a temperature problem.** Total thermal energy matches (0.99), and at a given density
our gas has TNG's temperature (4.1 vs 3.9e6 K at 1 + delta = 100-1000). What is missing is the densest gas: TNG keeps 0.7% of its gas
above 1 + delta = 1000 holding 10% of the thermal energy at 1.4e7 K (group / cluster cores); ours has none, even without feedback
(max 1 + delta ~2e3 unsmoothed). Pressure-fluctuation power ~ (rho T)^2 is dominated by exactly those cores -> the 0.63-0.75 pressure
deficit. The same deficit as our N-body's 0.76 of the DM-only power at k = 3.4: under-resolved halo cores.

**Shocks** (Ryu et al. 2003 on the mesh; `code-comp/camels_shocks_fits.{pdf,png}`):

| | shock-cell fraction code / ours | code's M > 2 shocks matched by ours within 1 cell | shock-map r(k) k = 0.5 / 1 / 2 / 4 |
|---|---|---|---|
| TNG | 0.183 / 0.162 | 60% | 0.94 / 0.84 / 0.53 / 0.26 |
| Astrid | 0.193 / 0.162 | 69% | 0.99 / 0.95 / 0.77 / 0.48 |
| SIMBA | 0.342 / 0.219 | 25% | -0.34 / 0.12 / 0.15 / 0.04 |

The accretion shocks are at the same places at field level for TNG and Astrid; ours have ~3x too many strong (M ~ 10-30) shocks, and
SIMBA's dense network of weak jet-driven IGM shocks is not reproduced (nor their positions).

### 17.2 Three candidate fixes, tested in order

1. **Unresolved virial heating** (`vir_heat`: halo gas relaxed towards f T_vir(M_host); gated 3e-5). WRONG FIX -- the temperature is already
   right; a TNG refit drove its efficiency DOWN at every iteration (0.5 -> 0.32), best L 227 vs 235. Kept opt-in, not recommended.
2. **Halo-scale thermalisation of the mass-loaded wind** (`wind_therm_level`; gated 2.3e-5) -- in that refit it stayed ~1.7 (sigma ~2-3
   cells); no effect on the cores. Kept opt-in.
3. **A PGD gravity nuisance** (`pgd_g`, Dai et al. 2018 in-loop form in the prototype's FFT force). NEGATIVE: with a broad band
   (k_l 1, k_s 16 h/Mpc) it distorts large scales (DM power at k = 0.6 -5% / -14% at g = 0.3 / 0.7) and lowers pressure; with the
   project's band scaled to this spacing (k_l dx 0.68, k_s dx 3.1: 7 / 32 h/Mpc) it LOWERS small-scale power (0.75 -> 0.70 at k = 3.4,
   g = 1). No cores in either. Consistent with the project's record: PGD moves power, it does not make structure.
4. **A 2x force mesh** (`subgrid_model.Model(force_r=2)`: gravity on 512^3, gas on 256^3 tracing the DM's sub-cell shape -- the production 2x
   structure): NO change (P_dm / P_DMO 0.737 vs 0.753 at k = 3.4, no cores). Force resolution is not the bottleneck.
5. **TIME STEPS -- the actual cause.** 96 BullFrog steps instead of 24 (same 1x mesh, TNG's best-fit theta):

   | | 24 steps | 96 steps | TNG |
   |---|---|---|---|
   | P_dm / P_DMO, k = 0.6 / 1.2 / 2.4 / 3.4 | 0.989 / 0.950 / 0.839 / 0.753 | **0.998 / 0.995 / 0.964 / 0.931** | 1 |
   | hot gas (> 1e7 K) | 0.0043 | **0.0099** | 0.012 |
   | pressure power vs TNG, k = 0.6 -> 3.4 | 0.75 -> 0.47 | 0.81 -> 0.59 | 1 |
   | gas above 1 + delta = 1000 | 0 | 0 | 0.007 |

   The project's step-convergence record at fine spacing already said so (DIFFPM_DESIGN 16.5-16.7: 1% in P to k = 2 needs ~128 steps at
   dx ~ 0.2): with 24 steps from a = 0.02 at dx = 0.098 the halo cores never collapse. **The "hot-gas problem" was mostly a gravity
   INTEGRATION deficit that no feedback channel could fix** (which is why every fit traded gas against pressure). Stars rise with it
   (2.7e8 vs 1.7e8 at the old theta): the sub-grid parameters are refitted at 96 steps. The 1 + delta > 1000 cores are still absent --
   the remaining gap is the gas grid in the cores (TNG's moving mesh concentrates resolution there; our grid holds a cluster core in
   ~one cell).
   **Cost of 96 steps for gradients:** one checkpoint per step would hold ~74 GB of carries at 256^3. `cosmo_gas.run` now does TWO-LEVEL
   (sqrt) checkpointing: runs of equal steps become an outer scan over chunks of `CHUNK` = 8 steps, each a checkpointed inner scan --
   ~L / 8 stored carries. Gated exact: loss identical, gradients to 1.1e-13 (32^3 x 24 steps, f64, chunked vs plain).

### 17.3 After the fix: 96 steps, refitted (`<code>_s96` in results/gate_camels_fit.json)

Each code refitted at 96 steps (warm start, 12 / 12 / 8 iterations): best L TNG 235 -> **124.5**, Astrid 39.2 -> **20.3**, SIMBA 988 -> **817**.
Phase / shock analysis of the refits (`camels_phase_shocks.py ... s96`; `code-comp/camels_phase_s96.{pdf,png}`,
`code-comp/camels_shocks_s96.{pdf,png}`; before: `camels_phase_fits`, `camels_shocks_fits`):

| | hot gas, code / ours 24 steps -> 96 steps | diffuse / WHIM, code vs ours (96) | M > 2 shocks matched | shock-map r(k) k = 0.5 / 1 / 2 / 4 |
|---|---|---|---|---|
| TNG | 0.012 / 0.005 -> **0.011** | 0.393 / 0.595 vs 0.404 / 0.585 | 60% | 0.94 / 0.84 / 0.54 / 0.26 |
| Astrid | 0.012 / 0.003 -> **0.010** | 0.402 / 0.585 vs 0.403 / 0.587 | 70% | 0.99 / 0.95 / 0.78 / 0.48 |
| SIMBA | 0.019 / 0.010 -> 0.011 | 0.062 / 0.919 vs 0.264 / 0.725 | 27% | -0.12 / -0.03 / 0.14 / 0.04 |

The phase diagrams now carry the hot cluster atmospheres to 1e7.2 K at 1 + delta ~ 1e3 like TNG and Astrid. Still different: TNG's and
Astrid's warm diffuse plume (1e5-1e6 K at 1 + delta ~ 1-10) is thinner in ours; TNG's photo-heated IGM floor (~2e3 K at low density)
is replaced in ours by the adiabat; nobody's model here has the cool dense branch (our Jeans floor forbids it); SIMBA's jet-heated
1e6 K IGM is only partly reproduced (diffuse 26% vs 6%).

### 17.4 The prior (`hyppm/fluid/subgrid_prior.py`, `results/camels_subgrid_prior.json`) and its coverage test

Gaussian in the fit coordinates u: mean = the three 96-step fits' mean; covariance = kappa (2) x the codes' sample covariance + a floor
(0.7 in ln for positive parameters, 0.15 / 0.3 for sn_kin_frac / log10_m_kin) so the directions the codes do not sample stay open.
Mean theta: eps_* 0.024, eps_SN 0.75, sn_kin_frac 0.51, SN wind 1.15e7 K, f_bh 2.3e-3, eps_rf 5.3e-5, eps_kin 6.1e-4, AGN kick 3.2e7 K,
switch 10^12.5; marginal sigma (u) 1.0 (eps_*, eps_SN) .. 2.9 (eps_rf). Every code's fit at Mahalanobis distance 0.77 / 0.81 / 0.77.

**Prior-predictive coverage** (`investigations/camels_prior_check.py`: 12 draws, one conservative Courant schedule at the componentwise
most energetic draw, 256^3 x 96 steps; `results/gate_camels_prior.json`, `code-comp/camels_prior_coverage.{pdf,png}`): fraction of each
code's observables (S(k), gas and pressure power x 6 bands, 4 phase fractions) inside the draws' 5-95% envelope:

| | coverage | outside |
|---|---|---|
| TNG | 15 / 22 (68%) | every pressure band, the hot fraction |
| Astrid | 13 / 22 (59%) | every pressure band, WHIM + hot fractions, gas at k = 3.4 |
| SIMBA | 4 / 22 (18%) | S(k), gas, pressure, phases -- nearly everything |

* **S(k) and gas power: covered for TNG and Astrid.** Prior draws span S(k = 3.4) 0.75-1.0.
* **Pressure: missed for all three** (codes 20-40% above the envelope at every k). Widening the prior cannot fix it -- no parameter moves
  it far enough: it is the still-absent 1 + delta > 1000 cores. Options: a pressure-amplitude nuisance in observable space, or the
  core physics (gas resolution / cooling into cores).
* **SIMBA is outside the MODEL FAMILY, not just the prior**: its own best fit is L = 817. Its jets spread gas to Mpc scales and heat
  the IGM to 1e6 K; our channels do not reach that. Covering SIMBA needs a jet-like channel (fast, hydrodynamically decoupled kinetic
  AGN that deposits at Mpc distance), not a wider Gaussian.

## 18. Field-level MAP of the initial phases from a hydro simulation (queued 2026-11-22)

User: "Queue jobs to attempt MAP fitting to phases of a hydro-sim given fixed cosmology and hydro parameters".

`investigations/hydro_map.py` implements LIGHTCONE_MAP_RUNBOOK.md section 1 element by element on the periodic hydro forward (the
production driver is built around the lightcone mosaic, so the method is re-implemented, not invented): tblur band anneal (taper width
6, 25 stops over the first 60%), Wiener constrained-realisation start from the MEASURED linear response (calibration draws),
draw-centred prior 0.5 |x - xi|^2 with pCN centre steps (rho 0.9) and the iterate kicked by g_k = 1 / (1 + F_k), the one-sided FD shell
Fisher at the start + refreshes at 30% / 60% with the drop / keep-at-0 rules, L-BFGS (history 6, carried across stops, reset at a
refresh) with Armijo from lr0 = 1, health checks every stop (IC r(k) and A(k) against the TRUE CAMELS ICs, IC kurtosis), state every
iteration + automatic resume + stop before the wall clock; theta pinned per run (`theta_pinned.json`). Absolute checks at startup:
sigma_8 of the true linear field vs the band-limited CAMELS input spectrum; std / skew / max of the data field.

* Parameters: whitened white noise x on 256^3, delta_L = sqrt(P_CAMELS / dx^3) rfft(x); a JAX 2LPT port; the gas built from the
  particles inside the graph; 96 steps with the code's fitted sub-grid theta.
* Data: the code's z = 0 gas density. Likelihood Fourier-diagonal with N_k = the inter-code disagreement (mean over code pairs of
  P(d_a - d_b) / 2, floored at 1% of P_d): a hydro model-error scale that does not use our model at the true ICs.
* Control: our forward at the true ICs + Gaussian noise of the same N_k (pipeline validation before the code runs are read).
* Band cap k_cap = 1.5 h/Mpc (`HM_KCAP`); the measured Fisher should be read to confirm where the data stop constraining phases.

Two bugs the 32^3 smoke test caught (fixed before queueing): (1) the Courant schedule resolved at the true ICs does not hold as the
iterate moves (Courant 0.45 -> 2.8 in six iterations, an unstable Godunov step) -- the schedule is now re-resolved at the iterate when
Courant > 0.9; (2) the Wiener start had g = 1 (a bare prior draw): an unnormalised rfft of unit white noise has variance n^3 per mode,
missing from the signal term. After the fix the start's r against the true ICs is 0.82 / 0.81 / 0.79 at k ~ 0.27-0.53 (32^3).

Queued: `slurm/hydro_map_4gpu.sbatch` (one node, 4 GPUs: control_TNG / TNG / SIMBA / Astrid, tags `hmap_<target>_v1`), 3 chained
4-h chunks 61826803 -> 61826805 -> 61826807, 150 iterations each. Logs: `results/hydro-map-<target>-v1-<jobid>.log`; state:
`/pscratch/sd/c/cjacobus/hyppm_runs/hydro_map/hmap_*`. Read the control's IC r(k) / A(k) / kurtosis first.

## 19. Gradient flow and memory of the hydro forward; multi-resolution MAP (2026-11-23)

User: "Keep working on the hydro aspects ... focus on optimizing the gradient flow and the memory usage ... experiment with multi-resolution
jobs and inherit from the multi-scale gravity harness. Test here on single GPU and submit multi-GPU jobs".

### 19.1 Where the time and memory go (`investigations/hydro_profile.py` -> `results/gate_hydro_profile.json`)

256^3 x 96 steps, TNG's 96-step theta, one A100-80GB, warm timings; memory = XLA's compiled temp allocation (the platform allocator
reports no peak):

| configuration | forward | gradient | ratio | gradient temp |
|---|---|---|---|---|
| full model, original cooling | 50.4 s | 107.0 s | 2.1 | 48.3 GiB |
| full model, optimised cooling (19.2) | **12.9 s** | **65.5 s** | 5.1 | **43.1 GiB** |
| gas + gravity only (no sub-grid) | 5.0 s | 35.6 s | 7.2 | 35.0 GiB |
| ... PAIR_REMAT off | 5.0 s | 36.2 s | 7.3 | 43.9 GiB |
| ... CHUNK 4 / 16 | 5.0 / 4.9 s | 36.0 / 36.0 s | 7.2 / 7.3 | 34.8 / 38.3 GiB |
| ... STEP_REMAT off, CHUNK 8 / 4 / 3 | -- / 5.0 / 5.0 s | OOM (86.8 GiB) / 35.2 / 35.2 s | 7.1 | -- / 60.1 / 59.2 GiB |
| 128^3 x 96, full model (original cooling) | 6.7 s | 13.6 s | 2.0 | 4.7 GiB |

* **The original cooling solver was 90% of the forward** (45 of 50 s): 4 implicit sub-steps x 36 bisection iterations x three trilinear
  lookups per cell per step.
* **The checkpoint layout is NOT where the gradient time goes**: dropping a recompute level (pair or step remat), or changing the chunk
  length, moves the gradient by <= 1 s while costing 9-25 GiB. The defaults stay (CHUNK 8, STEP_REMAT, PAIR_REMAT).
* **It is the Godunov sweep's reverse pass.** Per BullFrog step at 256^3 (micro-benchmark): gas drift (2 Strang pairs) 21.9 ms forward /
  130 ms value + gradient (x 5.9); gravity 10.8 / 30.8 ms (x 2.8); Poisson + gradient x 2.3, CIC gather x 3.7. The four hand-written
  backward kernels move ~150 floats per cell per sweep (~10 GB at 256^3, ~7 ms at the A100's bandwidth = the measured time): they are
  at the memory roofline for their design; a speed-up needs FUSED backward kernels (not attempted). Block size / warp count: no gain
  (BLOCK 128-512, 4-8 warps all ~10.1-10.8 ms minimum per sweep value + gradient).

### 19.2 The cooling solver: 10x (`hyppm/fluid/cooling.py`; gate `investigations/cooling_opt_gate.py` -> `results/gate_cooling_opt.json`)

* The (Gamma, n_H) part of the trilinear interpolation is computed ONCE per solve (only T changes between bisection iterations); the
  heating, cooling and n_e tables are STACKED so each corner is one gather of 3 values instead of three gathers;
* 18 bisection iterations instead of 36: the bracket (<= 8.5 dex) closes to 3e-5 dex and the existing implicit-function Newton step
  squares the error;
* the bisection root is a NAMED value (`checkpoint_name("cool_root")`) and the step checkpoint saves it
  (`save_only_these_names`, `cosmo_gas.SAVE_COOL_ROOT`): the backward's recompute no longer re-runs the bisection (256 MiB per step).

Gate (float64, 20000 random cell states over the table, three epochs / step lengths): temperatures equal to the original solver to
<= 3.7e-7 relative, gradients (rho, T0, Gamma) to <= 8.7e-5. One 256^3 cool_step: 920 -> 89 ms (x 10.4), with gradient 959 -> 98 ms.
The full-model gradient gate (`gas_grad_gates.py`, 32^3, f64, AD vs FD) is unchanged: worst 2.0e-3, every parameter as before.
End to end at 256^3 x 96: forward 50.4 -> 12.9 s, gradient 107 -> 65.5 s, gradient memory 48.3 -> 43.1 GiB.

### 19.3 Allocator

BFC pool instead of the platform allocator: gas + gravity gradient 35.6 -> 34.2 s (-4%), but the full-model gradient OOMs (cannot place a
48 GiB block after the schedule pass fragments the pool). The platform allocator stays for the hydro forward.

### 19.4 Multi-resolution MAP (`investigations/hydro_map.py` `HM_INIT_FROM`, `HM_KSTART`; `slurm/hydro_map_multires.sbatch`)

The nested-tier rule of `hyppm/lightcone/nested.py` on the hydro forward: a coarse (128^3) MAP's whitened IC x and prior draw xi are embedded
in the fine grid by copying the coarse Fourier modes (x (n / n_1)^{3/2}, Nyquist planes excluded) into a fine prior draw, so that
restrict(x_fine) = x_coarse exactly and the new modes come from the prior; the fine run skips the WF start, measures its own Fisher and opens
the band from `HM_KSTART` x k_cap (0.5) instead of 1/8. Smoke 32 -> 64: embedded start r 0.92 / 0.88, improving from there.

Interactive 128^3 control test (truth = our forward + inter-code noise N_k, 96 steps, 40 iterations, 10 stops to k_cap 1.5, 13-23 s per
iteration incl. 2 Fisher refreshes): absolute checks pass (whitened truth std 0.989; data 1 + delta_gas std 8.6, skew 9.6, max 715); IC r
vs truth WF-CR start -> final: k 0.39 0.87 -> 0.994, 0.55 0.60 -> 0.93, 0.78 0.13 -> 0.70, 1.10 0.02 -> 0.35; A 0.77-1.16 (the lowest shell
holds a handful of modes), IC kurtosis +0.004 throughout (runbook health bound +-0.02). Negative Fisher shells at the start (k 0.25-0.46)
and at the first refresh (0.83-1.49) are handled by the robustness rules; they turn positive later (F 1527 -> 3556 at the lowest shell).
Multi-GPU chain submitted: 61862381 (stage 1, 128^3, 150 iterations, 4 targets) -> 61862383 -> 61862386 (stage 2, 256^3).

### 19.5 Fused cooling kernel (`hyppm/fluid/cooling_pallas.py`, `cooling.COOL_PALLAS` = auto: on for float32 on a GPU)

A GPU trace of the 256^3 x 96 gradient (`jax.profiler`, 58 s host / 56.5 s GPU busy: the gradient is GPU-bound, 0.8 s idle) still put the
cooling bisection at 7.7 s (14%): 0.67 ms per iteration per 256^3 call. One Pallas/Triton kernel now runs all 18 bisection iterations with
each cell's bracket, corners and inputs in registers; same arithmetic and stacked table, root gradient-stopped (the IFT Newton step on the
live inputs stays in XLA). It is GATHER-bound, not bandwidth-bound (24 table loads per iteration): 1.27x per cool_step (88.8 -> 69.8 ms,
with gradient 100.8 -> 79.9 ms); vs the XLA loop |d ln T| <= 3.8e-5, gradients 1e-5 .. 2.5e-4 (float32; `results/gate_cooling_pallas.json`).
**Gate trap:** `jax.jit` caches on the Python function, so comparing two module-level modes through the same lambda compares one program
with itself (an exact 0 difference); clear the caches (`jax.clear_caches()`) between modes.
A safeguarded Newton solve in the kernel (`cooling.COOL_NEWTON`, slope from the same loads) FAILS: implicit-Euler g(log T) is stiff and
kinked at the table nodes, 25% of cells are still > 1e-4 dex off after 16 iterations. Kept at 0 (bisection).
End to end 256^3 x 96 (TNG fit): forward 12.9 -> **8.9 s**, gradient 65.5 (one noisy reading; traced 58) -> **49.6 s**, 47.9 GiB temp.
New trace: forward sweeps 12.5 s (each runs ~3.9x: forward + chunk / step / pair recomputes), backward sweep kernels 14.0 s, cooling
kernel 4.0 s, the rest < 1 s each.

### 19.6 Courant factor (`investigations/hydro_cfl_test.py` -> `results/gate_hydro_cfl.json`)

| cfl | Strang pairs (96 steps) | forward | max Courant | gas P / P(0.45) at k 1.6 / 4 / 6.4 | pressure P ratio, same k | hot fraction |
|---|---|---|---|---|---|---|
| 0.45 | 178 | 9.0 s | 0.38 | 1 | 1 | 0.0107 |
| 0.6 (fit default) | 160 | 8.5 s | 0.50 | 1.002 / 1.010 / 1.019 | 1.001 / 1.010 / 1.019 | 0.0107 |
| 0.8 | 96 (the 1-pair minimum) | 7.3 s | 0.59 | 1.013 / 1.056 / 1.089 | 1.015 / 1.050 / 1.090 | 0.0107 |

Total-matter power moves <= 1% at every k, 1 - r <= 7e-4. Not a lever: halving the pairs gives the forward only 1.23x (sweeps are now a
minority of the forward) while the gas / pressure power shifts by more than the fit's 5% error floor at k >= 4. The fit's cfl 0.6 stays.

### 19.7 Remat with the full model; fit readiness

Dropping the per-step checkpoint (STEP_REMAT 0) is NOT an option once sub-grid physics is on: 158 GiB at CHUNK 4, 92 GiB at CHUNK 2 (the
gas-only model fitted at 60 GiB, sec 19.1). Defaults stay CHUNK 8 / STEP_REMAT / PAIR_REMAT / SAVE_COOL_ROOT.
Sub-grid fit at the production setting (`camels_fit_subgrid.py TNG`, CF_N 256, CF_STEPS 96, warm start TNG_s96, key `TNG_speedtest`):
**47 s per Adam iteration** (forward + gradient + residuals; first iteration incl. compile 267 s), was ~35 s at 24 steps / ~110 s at 96
steps before secs 19.2-19.5. Best L 122.9 vs 124.5 (the s96 fit was already at its optimum; L moves 123-129 at lr 0.15: lower the rate
for polishing). Pressure power remains the dominant term (press 168-208 of L), the known model-family miss (sec 17).
Remaining cost: Godunov sweeps 56% of the gradient's GPU time (forward kernels compute-bound, recomputed ~3.9x; backward kernels
bandwidth-bound at ~100 floats per cell); next lever = fusing the backward kernels or a face-based forward (not attempted).

## 20. Posterior of the hydro sub-grid parameters at fixed phases (2026-11-24)

User: "try both summary statistic and field-level fits to the 3 code outputs as full catalogs ... describe these as posterior fits to the
hydro parameters. Try HMC chains at fixed phases"; "submit the 256 chains ..., run MAP fits here ... make fisher forecast ellipses ...
corner plots using our format".

### 20.1 Method (`investigations/hydro_theta_hmc.py`, `slurm/hydro_theta_hmc.sbatch`, plots `investigations/plot_theta_posteriors.py`)

CAMELS CV_0 TNG / SIMBA / Astrid share one set of ICs; our forward runs on those phases, so theta (the 9 fitted sub-grid parameters)
is the only unknown. 256^3 x 96 steps (the resolution the s96 fits were made at; sub-grid parameters do not transfer across resolution).
* **summary** likelihood = the sub-grid fit's statistics (S(k), gas and pressure power with our N-body deficit divided out, mean pressure,
  rho_*, rho_BH; 5% per band, 0.3 dex scalars; 21 numbers).
* **field** likelihood = total matter, gas density and pressure FIELDS mode by mode (exact Fourier truncation of each code's 256^3
  deposits), k <= 3 h/Mpc, 7122 effective modes per field, noise per k shell = inter-code disagreement (mean over code pairs of
  |D_a - D_b|^2 / 2) + our measured gravity model error (our no-feedback N-body vs the code's own DMO run at the same phases,
  theta-independent, scaled by each field's power), floored at 1% of the code's power. Measured at 256^3: inter-code N/P 0.2-0.4% (total
  matter: the floor binds), 7-20% (gas), 8-19% (pressure) at k 0.25-2.8; gravity error <= 0.2% at k < 3 (1% at 128^3).
* Prior: independent Gaussians in the sampling coordinates centred on the fiducial: 1 dex for positive parameters, 1 dex for
  log10 M_kin, logit(f_kin,SN) sigma 2 (NOT the sec 17 SubgridPrior: it was built from these fits).
* MAP: saddle-free Newton (finite-difference Hessian of the gradient, |eigenvalues|, refreshed every 3 steps) from the code's s96 fit;
  Fisher forecast = Gaussian with that Hessian + prior precision at the MAP. HMC: mass = that matrix, L = 5, step adapted to ~0.75
  acceptance in a 20-sample warm-up; one Strang-pair schedule per chain (resolved at the MAP, cfl 0.6), proposals with Courant > 0.9
  rejected; resumes; chains 61929436 -> 37 -> 39 (summary), 61929440 -> 41 -> 43 (field).
* Smoke tests at 128^3 (TNG): summary 4 / 5 accepted, |dH| < 0.2 once settled; field runs; both found the traps below.

### 20.2 Traps found on the way

* The field likelihood's total-matter noise from the inter-code spread alone sits at the 1% floor -- the codes agree with EACH OTHER on
  total matter at fixed phases far better than a gravity model error would allow; our own gravity error is therefore added (it turned out
  small: <= 0.2% at 256^3, so total matter does carry the S(k) information).
* A non-positive Hessian eigenvalue floored at the prior precision made that direction prior-wide in the mass matrix (proposals blew up);
  saddle-free |lambda| fixed it.
* **Memory (fixed in `cosmo_gas.run`, exact): schedules whose Strang-pair count changes step to step** (SIMBA's fitted theta: n_sub
  1, 2, 3, 4, 6, 4, 6 ...; 11 groups of 1-33 steps) put most steps in SHORT groups (< 2 CHUNK), which were plain scans: the backward
  kept every such step's carry (~0.8 GB at 256^3) for the whole run -> 80-119 GiB (SIMBA and Astrid at cfl 0.45 / 0.6). Consecutive short
  groups are now packed into checkpointed segments of >= CHUNK steps (`SEG_REMAT`, default on): SIMBA's gradient 80.8 -> 58.2 GiB XLA
  temp, values / gradients equal to float32 order (64^3 gate: value 7e-8, gradients 1e-5 .. 2e-4). A first guess (too many pairs per
  drift; `PAIR_CHUNK` two-level pair checkpointing, bit-identical, kept) did NOT fix it -- the per-run schedule log (`[schedule]`) and
  XLA's memory analysis found the real cause. Measure, do not guess.

### 20.3 MAP + Fisher forecasts (keys `map256_<code>_<lik>` in `results/gate_hydro_theta_hmc.json`; `figures/hydro_theta_fisher_*.{pdf,png}`)

TNG (256^3): summary MAP U 124.7 (chi^2 S 5.4, gas 58, press 181: pressure is the known model-family miss), field MAP U 3292 (chi^2 tot
1825 / gas 2611 / press 2141 over 7122 modes each -- below the mode count: the inter-code noise is conservative). Laplace sigma in ln theta
(summary | field): eps_star 0.64 | 1.51, eps_sn 0.64 | 1.51, f_kin,SN (logit) 1.98 | 0.68, dT_kin,SN 2.23 | 1.14, f_BH 0.66 | 1.70,
eps_r 1.49 | 1.70, eps_kin 2.23 | 1.99, dT_kin 2.18 | 2.24, log10 M_kin 0.56 | 0.51 (prior 2.30 / 1.0). **The two are complementary:
power spectra pin star formation, SN energy and BH accretion; the fields pin the SN wind's kinetic fraction and speed** (prior-wide in the
summary) and flip the f_BH - eps_r correlation. eps_star - eps_SN is a strong degeneracy in both; eps_kin - M_kin in both.
Astrid summary (cfl 0.45 Newton, record lost to the memory bug): Laplace sigma eps_star 0.69, eps_sn 0.66, f_BH 0.75, eps_r 0.85,
eps_kin 0.81, log10 M_kin 0.32 -- the AGN parameters are constrained by Astrid's power spectra, not by TNG's.

### 20.4 The single-resolution hydro MAP (sec 18, job 61826803, first 4 h chunk)

TNG (real CAMELS gas) and control_TNG both ran all 25 band stops to k_cap 1.5: IC r vs the true CV_0 phases at k 0.42 / 0.63 / 0.94 =
0.99 / 0.84 / 0.52 (TNG) and 0.97 / 0.81 / 0.53 (control), IC kurtosis -0.0008, A 0.8-1.0 at k <= 0.42. A at k 0.63-0.94 is 0.55-0.82, below
the runbook's 0.8-1.0 inside band; the control shows the same, so it is not specific to the code data, but watch it in the continuation.
The phases are recovered from a real hydro code's gas as well as from our own mock (the
remaining iterations are in the chained jobs). SIMBA and Astrid failed on their first gradient with 121 / 87 GiB -- the short-group memory
bug of 20.2, fixed since; their continuation jobs (61826805 -> 07) start fresh with `SEG_REMAT`.

### 20.5 Astrid summary forecast; codes compared (`figures/hydro_theta_fisher_codes_summary.{pdf,png}`)

Astrid summary MAP (256^3, cfl 0.6, guarded Hessian): U 20.4 (chi^2 S 2.3, gas 5.5, press 24.6, star 2.0, bh 2.3 -- a far better fit than
TNG's 124.7). Laplace sigma in ln theta: eps_star 0.66, eps_sn 0.65, f_kin,SN (logit) 1.13, dT_kin,SN 1.50, f_BH 0.71, eps_r 0.82, eps_kin
0.84, dT_kin 2.11, log10 M_kin 0.29 -- Astrid's power spectra constrain the AGN channel and the SN wind, TNG's do not.
TNG vs Astrid in the summary likelihood: most parameters overlap, but **Astrid needs ~0.5 dex less SN energy (eps_SN) and ~0.6 dex more
BH accretion (f_BH), the 68% regions disjoint**: the power spectra alone tell the two codes' feedback apart, mainly through f_BH.
Trap: the finite-difference Hessian can hit a NaN gradient (a step across the Courant limit); `fd_hessian` now retries the other side and
falls back to the prior precision for that column (logged) -- the first Astrid run died in `eigh` on it.

### 20.6 Astrid field forecast; field-level code comparison (`figures/hydro_theta_fisher_codes_field.{pdf,png}`)

Astrid field: U 946.8 at the start (chi^2 tot 1108 / gas 367 / press 413 over 7122 modes each -- a much closer field match than TNG's
1825 / 2611 / 2141); the Newton polish found NO descent in 6 halvings despite |g| 413, so this forecast is the Fisher matrix AT THE
ASTRID s96 SUMMARY FIT, not at a field MAP (the line search now logs each trial's U and Courant number, so the chains will say why).
Laplace sigma in ln theta: eps_star 1.23, eps_sn 1.23, f_kin,SN (logit) 0.41, dT_kin,SN 0.41, f_BH 1.09, eps_r 1.08, eps_kin 1.10, dT_kin 1.14,
**log10 M_kin 0.063**. At field level **TNG and Astrid separate most strongly in the SN wind's kinetic fraction (~0.05 vs ~0.5, far outside
each other's 95% regions)** and in f_BH; Astrid's field fixes its AGN halo-mass threshold to 0.06 dex.

### 20.7 SIMBA summary; the Newton step needs a trust region; a second memory limit

SIMBA summary MAP (256^3, from the SIMBA_s96 fit, 4 Newton steps: U 821 -> 660; chi^2 S 0.7, gas 213, press 1100 -- pressure is the
model-family miss): eps_star 0.097, eps_SN 0.58, f_kin,SN 0.57, dT_kin,SN 4.6e7 K, f_BH 7.1e-3, eps_r 8.8e-5, **eps_kin 0.041 (~150x TNG /
Astrid's 2.6e-4), dT_kin 3.3e8 K, log10 M_kin 11.6** -- SIMBA's power spectra demand strong KINETIC AGN feedback from lower-mass haloes
(its jets). Laplace sigma (ln): eps_star 0.63, eps_sn 0.63, f_kin,SN (logit) 0.43, dT_kin,SN 1.27, f_BH 0.73, eps_r 1.53, eps_kin 0.71,
dT_kin 0.084, log10 M_kin 0.015 -- the last two very tight, probably the sharp curvature near the Courant limit of the hot jets: trust the
HMC over the Laplace there. (These numbers are from the log: the record was lost, see below.)
* **Newton needs a trust region.** Nearly flat (prior-dominated) directions make the saddle-free step huge; the hydro forward returns NaN
  far from the fit (not a Courant rejection: U and the Courant number are both NaN). SIMBA accepted only lam = 1/8 and 1/16 of the full
  step. `HT_TRUST` (0.5 in q per coordinate) now caps the step.
* **A second memory limit.** The rebuild at the SIMBA MAP (n_sub sum 507, max 8 per drift) OOMs at 104 GiB WITH the segment packing
  (the start schedule, 458 pairs, fits). MAP-only records are now written BEFORE any rebuild, with a resumable state (the Astrid and SIMBA
  summary records were lost twice to this); an HMC run rebuilds only if the MAP's max Courant number exceeds `HT_REBUILD_COURANT` 0.7.

### 20.8 The second memory limit, measured: a fragmented pair schedule (fix: a non-decreasing schedule)

SIMBA's MAP theta resolves to 96 steps in 21 groups (pair counts 1, 2, 4, 6, 8, 6, 8, 6, ... -- the hot jets push individual steps to 8).
XLA's compiled memory plan of the gradient (compile only, `memory_analysis`): **109.9 GiB at CHUNK 8, 104.3 at CHUNK 4** -- with the
segment packing of 20.2 on; neither the chunk length nor the segments help when there are this many distinct step bodies. The running
maximum of the resolved counts (`cosmo_gas.MONO_SCHED`; never fewer pairs than resolved, so every step still satisfies its Courant
bound) gives 5 groups (1 x 21, 2 x 4, 4 x 2, 6 x 7, 8 x 62) and **48.9 GiB**, for 575 instead of 507 pairs (+13% gas work, a slightly finer
gas solve). NOT a global default (it changes the forward of every earlier fit): ON in `hydro_theta_hmc.py` (`HT_MONO`, default 1) and in
`hydro_map.py` for NEW runs only (`HM_MONO`; a resumed run keeps the rule it started with, logged as `[schedule] monotone pair schedule`).
Rule: a hydro gradient's memory follows the NUMBER OF DISTINCT STEP GROUPS, not the pair count -- look at the `[schedule]` line first.

### 20.9 Status at the end of 2026-11-24

Forecasts recorded (`results/gate_hydro_theta_hmc.json`, `figures/hydro_theta_fisher_{TNG,Astrid,codes_summary,codes_field}`): TNG
summary + field, Astrid summary + field (field at the summary fit, 20.6). SIMBA summary: MAP and Laplace widths in 20.7 (log only), field not
run. The six HMC chains (61929436 -> 37 -> 39 summary, 61929440 -> 41 -> 43 field) start with every fix of 20.2-20.8 (segments,
monotone schedule, guarded Hessian, trust region, record-before-rebuild); their records include each run's MAP + mass, so
`plot_theta_posteriors.py fisher` fills in SIMBA and `... hmc` draws the posteriors when they finish.

### 20.10 First field-level HMC chain (TNG, 256^3 x 96, interactive node; `figures/hydro_theta_hmc_TNG.{pdf,png}`)

Started from the recorded MAP + mass (`HT_INIT_REC=map256_TNG_field`, written as the chain's resumable state under the batch chain's tag
`TNG_field`), L 5, warm-up 12, 239 s per sample (schedule at the MAP: 170 pairs). 55 samples: acceptance 0.73 on samples 13-45 with
|dH| < 0.5 typical; HMC agrees with the Fisher forecast in every degeneracy (eps_star - eps_SN, f_BH - eps_r, eps_kin - M_kin) and in most
widths, EXCEPT dT_kin,SN, whose posterior sits at 1e8-1e9 K against the Gaussian forecast's ~1e7 (a long upward tail the quadratic
approximation misses). Posterior sd in q (samples 13-45, 33 correlated draws: indicative only): eps_star 1.42, eps_sn 1.43, logit f_kin,SN 0.88,
ln dT_kin,SN 1.24, ln f_BH 1.73, ln eps_r 2.38, ln eps_kin 2.39, ln dT_kin 1.98, log10 M_kin 0.73.
**The chain then entered a funnel and stuck**: eps_kin -> 4.7e-6 (almost no AGN kinetic energy), where dT_kin is unconstrained, and
dT_kin drifted along the prior to 4.3e9 K; from sample 43 on, 12 proposals crossed the fixed schedule's Courant limit (dH = inf), from 46
every one. Not a sampler bug: that direction is bounded only by the prior (1 dex Gaussian about 3e7 K), and the model's numerical schedule
cannot integrate the hot tail. Options: a physical prior bound on dT_kin (a modelling choice), a more conservative schedule (cfl 0.45:
numerical, moves the wall outward), or sampling the AGN kinetic ENERGY rather than (eps_kin, dT_kin) separately. Chain stopped at 55; the
batch field chain (61929440) would resume it from this state.

### 20.11 Bounded heating temperatures (user: "Sample energy"); the chain restarted

`hydro_theta_hmc.py` now samples dT_kin and dT_kin,SN as BOUNDED coordinates: uniform in log10 dT on [5, 9] (1e5-1e9 K) through a logit
(`BOUND`, `HT_BOUND`, default on; the record carries `bound` and `plot_theta_posteriors.py` maps it back), while eps_kin -- the kinetic
ENERGY efficiency -- keeps its 1-dex prior. So the funnel eps_kin -> 0 can no longer run the temperature past the schedule's Courant limit.
Runs in this parametrisation use the tag suffix `_bnd` (also the batch launcher: `slurm/hydro_theta_hmc.sbatch`), so no state in the old
coordinates is ever resumed under the new transform. `HT_START_REC=<record>` starts Newton at another record's MAP (physical theta)
converted to the current coordinates.
TNG field, bounded (`TNG_field_bnd`): Newton from the 20.3 field MAP, 2 steps, U 3307.54 -> 3307.37 (|g| 27.6 -> 5.0); MAP eps_star 0.0249,
eps_SN 0.85, f_kin,SN 0.049, dT_kin,SN 1.17e7 K, f_BH 6.9e-5, eps_r 7.7e-6, eps_kin 2.2e-4, dT_kin 1.6e7 K, log10 M_kin 13.64. Laplace sigma
(q): ln eps_star 1.61, ln eps_sn 1.61, logit f_kin,SN 0.94, logit dT_kin,SN 0.88, ln f_BH 1.66, ln eps_r 1.78, **ln eps_kin 1.06 (was 1.99
with the unbounded temperature)**, logit dT_kin 1.42, log10 M_kin 0.44. HMC from there; the batch field chain (61929440 ->) resumes it.
Bounded chain on the interactive node (until the node ended): samples 1-6, 3 accepted, 241 s per sample, warm-up step 0.69 -> 0.44;
no Courant rejection so far (the old chain's funnel is closed); one proposal (sample 5) returned a FINITE dH of 1e6 -- a forward state that
misbehaves without tripping the NaN / Courant checks; correctly rejected, but worth a look if it recurs. The batch field chain resumes it.

### 20.12 Bounded chain results; the fixed-schedule problem; envelope schedules (2026-11-25)

**Bounded TNG field chain** (`TNG_field_bnd`, 70 samples): samples 11-56 healthy (acceptance 0.78, U 3305-3315, no Courant rejection),
`figures/hydro_theta_hmc_TNG.{pdf,png}` (`PT_RANGE=10:56`). The jet temperature dT_kin fills its 1e5-1e9 K range (prior-dominated: the
field data do not constrain it; honest now that it is bounded); dT_kin,SN shows two humps (1e7, 1e9 K; 46 correlated draws). At sample 57
the chain entered a LOWER-U region (U 3303.8 < MAP 3307.4: f_kin,SN 0.35, both temperatures near the 1e5 K bound, M_kin 1e11): a ridge
(the Hessian there has eigenvalue -46), not a clean second mode; a one-time mass refresh there (`HT_REMASS`) did not help, and the chain
then ran along eps_star - eps_SN to eps_sn = 23.6 and stuck on Courant rejections (the same funnel as 20.10, now in the SN energy).
**Batch summary chains** (61929436, started 16:11, bounded code, tags without `_bnd`): acceptance 0.20 (TNG: healthy for 22 samples,
then stuck with dH ~ 1e2-1e4), 0.27 (SIMBA: posterior sigma ~0.1, step too large), 0.15 (Astrid: 10 of the first 13 proposals dH = inf).
**Common cause: the fixed per-chain schedule (resolved at the MAP) with "Courant > 0.9 = zero probability".** Wherever the posterior is
wide, plausible proposals reach hotter / faster feedback the schedule cannot integrate. The field jobs 61929440 / 41 / 43 are HELD
(they would resume the stuck `TNG_field_bnd` state and spend 4 h rejecting); release with `scontrol release <id>` once relaunched.
**Envelope schedule** (`HT_ENVELOPE=<k>`, new): the chain's schedule is resolved at the most energetic point of the q_map +- k sigma box
(feedback up, AGN threshold down), so any proposal inside the box is Courant-safe. TNG field, k = 2: 275 pairs vs 170 at the MAP (+60%, max 3 per
drift). **Finding: at the SAME theta the field U is 3347 on the envelope schedule vs 3307 on the MAP schedule -- the substep count moves the
field chi^2 by ~40, far more than the posterior's own scale (1 sigma ~ dU 1). The schedule is part of the model**: chains must keep one
fixed schedule, chains on different schedules sample different posteriors, and the real fix is a schedule CONVERGED in this sense (enough
pairs that U stops changing -- to be measured). First envelope samples (`TNG_field_env`): see the log; to be continued in batch.

### 20.13 Schedule scan at fixed theta: the field likelihood does NOT converge in the time step (`investigations/hydro_schedule_conv.py`, `results/gate_hydro_schedule_conv.json`)

TNG field likelihood at the MAP of `TNG_field_bnd` (one theta), 256^3 x 96 steps, Strang-pair schedule resolved at five Courant factors:

| cfl | pairs (max / drift) | U | chi^2 gas | chi^2 pressure | chi^2 total matter |
|---|---|---|---|---|---|
| 0.6 | 170 (2) | 3307.4 | 2600 | 2159 | 1841 |
| 0.45 | 178 (2) | 3307.3 | 2600 | 2160 | 1840 |
| 0.3 | 266 (3) | 3347.4 | 2587 | 2215 | 1878 |
| 0.2 | 352 (4) | 3368.0 | 2581 | 2243 | 1897 |
| 0.15 | 519 (6) | 3389.4 | 2576 | 2272 | 1916 |

U rises by ~20 per refinement and the rise per unit Courant number ACCELERATES: no convergence toward a dt -> 0 limit. Reading: for an
upwind-type Godunov scheme at fixed dx the numerical diffusion per unit time grows as the Courant number falls (~ (1 - nu)), so more
substeps drift toward the most diffusive, dx-limited solution; pressure and total matter degrade, gas improves slightly. Consequences:
(1) the schedule is PART OF THE MODEL -- this corrects 20.12's "converge the schedule": that limit is the most diffused solution, not
a better one; (2) the sub-grid fits (made on cfl 0.6 schedules) partly calibrate the solver's numerical diffusion; (3) a posterior must use
ONE fixed schedule for every theta (the envelope schedule of 20.12 does), the same schedule for fitting and sampling, and the shift between
two schedules is a numerical systematic to report. Open: a time-stepping that holds the per-step Courant number near a fixed value (so the
numerical diffusion does not depend on theta through the pair count), and the gas-solver resolution itself (dx) as the real lever.

### 20.14 Box prior + corner schedule (user: "CAMELS-like +-0.6 dex"); TNG field chain

`hydro_theta_hmc.py` `HT_BOX=1` (tags `_box`, launcher `slurm/hydro_theta_box.sbatch`, not submitted): EVERY parameter bounded and uniform
in its display coordinate -- each efficiency over +-0.6 dex (factor 4) about THAT CODE's 256^3 s96 fit (the CAMELS convention: each suite
varies about its own fiducial; a box about the shared fiducial would have excluded TNG's own fit, f_BH 1.8 dex below it), temperatures
1e5-1e9 K, f_kin,SN 0-1, log10 M_kin 11-14 -- and ONE schedule per chain built at the box's most energetic corner (`q_corner`; efficiencies,
temperatures, kinetic fraction at the top, M_kin at the bottom), used from the Newton step on (the schedule is part of the model, 20.13).
TNG field: corner schedule 665 pairs (max 8 / drift; 3.9x the MAP schedule's 170), gradient 126-132 s, sample 630 s (L 5); MAP U 3410.2
(box schedule: higher U than the lighter schedules, as 20.13 predicts; f_BH 4.2e-4 at the MAP vs 6.9e-5 on the cfl 0.6 MAP schedule -- the
schedule moves the MAP). Samples 1-10: 7 accepted, NO Courant rejection; log10 M_kin piles at the box's upper edge (13.7-14: TNG's
fields prefer weaker AGN feedback than the box allows -- a box-limited direction); sample 9 reached the lower-U slow-wind corner (U 3404.5:
f_kin,SN 0.27, dT_kin,SN 1.35e5 K, at the temperature floor) with one large-dH rejection after it. Continues in batch with `_box` tags.
Samples 10-13 all rejected from the slow-wind corner (dH 235, 339, 43, 12): no Courant failure any more (the box + corner schedule removed
those), but fixed-mass HMC tuned at the MAP cannot move where the curvature is much sharper (the same corner showed eigenvalue -46 in
20.12). Next lever: a sampler that adapts to local curvature (a mass refresh with step re-tuning at the corner, a longer-trajectory /
smaller-step regime, or a Riemannian / NUTS-style sampler), or a narrower temperature floor if the slow-wind corner is unphysical. Held
batch jobs (61929437 / 39 / 40 / 41 / 43) still wait for the user's call; the box launcher is ready but not submitted.

## 21. Matching our sub-grid parameters to each code's own (CAMELS 1P calibration; 2026-11-26)

User: "Work instead on matching the parameters of the target codes such that using the same numbers in their and our code gives the same
result". The hand mapping of sec 15 (TNG's physical parameters -> ours) does not satisfy this: TNG's nominal values do not transfer to a
100 kpc mesh. The CAMELS parameters are defined RELATIVE to each code's fiducial (A_SN1, A_AGN1, A_SN2, A_AGN2 = 1 is that code), and the
**1P set** varies one at a time (0.25 / 0.5 / 1 / 2 / 4 x) at fixed ICs -- an exact calibration design for theta(A).

* **Data** (`investigations/camels_1p_download.sh`, public Flatiron, 51 runs, all downloaded): the 1P runs use **seed 67** (CV_0: seed 1),
  so the 1P ICs (47 files) were downloaded and our linear field rebuilt from them (`camels_tng_bench.py ics 1P_ICs dL_unit_256_1P.npy`;
  `ics()` now takes the IC directory and globs the files). Absolute check passed: P_field / P_input 0.994-1.005 at k > 2.8 (mode-rich bands),
  sigma_8 0.40 vs band-limited 0.53 (cosmic variance of a 25 Mpc/h realisation, within the mode-count tolerance; CV_0 reads 0.43). The
  model takes the field from `SM_IC` (default `dL_unit_256.npy`: nothing earlier changes). `camels_tng_bench.SUITES` now carries every 1P
  run as `<code>_1P_<run>` (hydro run + that code's own DM-only 1P fiducial); `investigations/camels_1p_truths.sh` converts them as they
  arrive. CAMELS parameter numbering is the same for all three codes: p3 A_SN1, p4 A_AGN1, p5 A_SN2, p6 A_AGN2.
* **Phase independence (the precondition)**: TNG's CV_0 parameters fit the seed-67 fiducial nearly as well (U 127 vs 124.7 on CV_0, S(k)
  chi^2 0.1); the seed-67 MAP (4 Newton steps, not fully converged) agrees with the CV_0 MAP within ~1 sigma in every constrained
  parameter (eps_star 0.05 sigma, eps_kin 0.03, eps_r 0.45, log10 M_kin 0.8, f_BH 0.9, eps_SN 0.9; prior-dominated wind / jet parameters
  move more). Same code + parameters on other phases give the same constrained theta: a map to the code's own parameters is meaningful
  at about this precision.
* **Fits** (`slurm/camels_1p_maps.sbatch`: 62069133 TNG, 62069135 Astrid, 62069136 / 38 SIMBA; fiducials on the interactive node):
  MAP + Laplace sigma of theta for every 1P run, summary likelihood, 256^3 x 96, seed-67 phases, 6 Newton steps from the code's CV_0 fit.
  Protocol (part of the model, sec 20.13): our forward resolves its own schedule at each theta with cfl 0.6, in calibration and use alike.
* **Map** (`investigations/camels_param_map.py`): q_i(A) = q_i0 + sum_j b_ij ln A_j per code (optional quadratic), Laplace-weighted;
  `fit --holdout` uses 0.25 / 4 / 1 and keeps 0.5 / 2 apart; `validate CODE RUN ...` runs our forward at theta(A) and compares its summary
  chi^2 with the run's own MAP on the same schedule (the "same numbers -> same result" test).
* **Astrid's fiducial on seed 67** (6 Newton steps, U 83.4 -> 37.8; its CV_0 MAP had U 20.4 on CV_0): shifts vs the CV_0 MAP in Laplace sigma
  -- eps_r 0.0, eps_SN +0.3, eps_kin +0.4, log10 M_kin +0.9, f_BH -1.2, f_kin,SN -1.4, eps_star -1.9. Phase dependence is LARGER than TNG's
  (up to ~2 sigma), so the map must be calibrated and validated on the SAME phases -- the 1P set does exactly that. Both codes' AGN mass
  threshold moves up by the SAME +0.45 dex on seed 67: our host-mass proxy depends on the realisation (its largest haloes), not on either
  code's physics -- a candidate for a realisation-independent definition.
* **The seed-67 realisation is structurally different, and SIMBA most of all.** Processed fields, 1P fiducial / CV_0, power at k 0.5-4:
  gas 1.2-1.4x (TNG), 1.0-1.2x (Astrid), 1.5-2.0x (SIMBA); pressure fluctuations 2.7-3.4x, 2.8-3.5x, 3.3-4.8x -- the 25 Mpc/h seed-67 box
  most likely holds a more massive cluster, and pressure power in so small a box is dominated by its largest objects. Our forward sees the
  same phases (TNG re-fit: U 92), but SIMBA's CV_0 theta gives U 2169 on its seed-67 fiducial (751 on CV_0; gas chi^2 2004, pressure 2282):
  its jet response to the big cluster is the strongest and its CV_0 calibration does not transfer. **Consequence for the goal**: "same
  numbers -> same result" can be calibrated and tested exactly at FIXED phases (the 1P design), but its transfer to other realisations is
  limited by how phase-independent each code's feedback response is in our model -- ~1 sigma TNG, ~2 sigma Astrid, worse for SIMBA.
  The SIMBA fiducial did not finish on the interactive node; job (RUNS=p1_0) submitted.
* **First non-fiducial calibration point** (TNG, A_AGN1 = 4, interactive node, 5 Newton steps): U 128 -> 84; it starts at nearly the
  fiducial's U (127): quadrupling TNG's radio-mode feedback barely changes these summary statistics in a 25 Mpc/h box (few massive BHs).
  Its MAP has a LOWER eps_kin than the fiducial MAP (7.8e-5 vs 2.5e-4) -- both fits are unconverged (|g| 42 / 67; U still falling ~7-9 per
  step under the 0.5 trust region), so slopes cannot be read yet. The trust region default is now 1.0 (`HT_TRUST`; the line search still
  halves into the valid region), picked up by the queued batch fits; converged MAPs are required before `camels_param_map.py fit`.
* Unconverged interactive 1P MAPs renamed to *_summary_unconv (TNG p1_0 / p4_2, Astrid p1_0) so the batch re-fits them (TNG / Astrid fiducials: jobs 62079507 / 62079508).
* **Correction (converged TNG fiducial, 2026-11-27).** Re-fitted from the unconverged MAP with trust region 1.0, 6 steps: U 92.2 -> 66.9,
  |g| ~12 (converged). MAP vs the CV_0 MAP in Laplace sigma: eps_star -1.1 (0.0086 vs 0.0186), eps_SN -1.5 (0.49 vs 1.29), f_BH -0.4, eps_r
  +0.2, log10 M_kin +0.9. The "~1 sigma, eps_star 0.05 sigma" above came from the UNCONVERGED fit; converged, TNG's phase shift is up to
  ~1.5 sigma, mostly ALONG the eps_star - eps_SN degeneracy (both fall), where the data are weakest. Lesson: never compare unconverged MAPs.
* **First calibrated slopes: TNG, A_SN1** (interactive node, converged MAPs, 6 Newton steps each, from the converged fiducial):
  A_SN1 = 0.25: U 103 -> 74.6 (gas chi^2 161 -> 59 at the fiducial theta: weaker winds keep gas in haloes); A_SN1 = 4: U 213 -> 183,
  plateaus with gas / pressure chi^2 153 / 193 -- **our model family cannot reproduce TNG at 4x its SN wind energy** (the strong-feedback
  end, cf. SIMBA). ln eps_star = -3.24 / -4.76 / -6.42 at A_SN1 = 0.25 / 1 / 4: steps of 1.52 and 1.66 per factor 4, nearly LINEAR in ln A.
  Weighted fit (`camels_param_map.py fit`, 3 runs): d q / d ln A_SN1 = -1.15 +- 0.33 for ln eps_star (3.5 sigma) and -0.88 +- 0.33 for
  ln f_BH (2.7 sigma); every other parameter consistent with zero. TNG's SN wind energy maps in our model mainly onto star-formation
  efficiency and BH accretion (both falling with A_SN1) -- not onto our SN energy eps_SN (+0.14 +- 0.33): the codes' parameters do not map
  one to one onto ours, which is why the calibration has to be empirical. Validation at A_SN1 = 0.5 / 2 waits for those fits (batch).
* **TNG, A_AGN1 = 0.25** (interactive, 6 steps, U 98.6 -> 87.7, |g| 3.2): MAP shifts vs the fiducial MAP all < 1 sigma (eps_star -0.7,
  eps_SN -0.6, eps_r -0.5, eps_kin -0.5, log10 M_kin -0.2): TNG's radio-mode feedback barely registers in our theta in a 25 Mpc/h box (few
  massive BHs; its main signature, pressure, chi^2 174 vs 116 at the fiducial theta) -- A_AGN1 will be the weakly constrained slope.
  Node fits so far: TNG p1_0, p3_n2, p3_2, p4_n2 (recorded; the batch skips them). Remaining: 13 TNG + 16 Astrid + 16 SIMBA runs + the SIMBA /
  Astrid fiducials in the queued batch jobs.
