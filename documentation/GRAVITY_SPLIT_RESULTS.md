# GRAVITY_SPLIT_RESULTS.md -- results for GRAVITY_SPLIT_SOLVER.md

## Pre-registration freeze

Section 6 (predictions P1-P12) frozen 2026-09-23 13:03, before any arm was run:

* sha256 of the section 6 text (from "## 6. Pre-registered predictions" up to "## 7. Hazards"): `7f2678132f42d9326445b3f97a6da0fa02d004b3af8181371a6d304dfc503355`
* sha256 of the whole spec file at freeze: `8d7e183eeb04ea6ebc340cdea6257e1accc1a9092efdfe64d32315c44120414a`

The spec asks for a tagged commit. No commit or tag was made: that needs the user's go-ahead. These
hashes are the freeze until then. Any later edit to section 6 changes the first hash.

## Status at a glance

| gate | status |
|---|---|
| G0 W audit | done except the real-field leg; H0 of P8 not supported (below) |
| G1 L0 multigrid | shared solver built (`hyppm/mg.py`, shared with the IC coarse level, bit-identical there); gate not yet run |
| G1 | dot-product passes (f32 6.5e-8, f64 4e-19); n_V = n_DC = 2 meets the criterion; RBGS 0.164/cycle (P1's <= 0.1 missed at nu = 2) |
| G2 | S-G0 kernel fits: all c >= 0, kappa_c = 1 (P3); long-chain probes partial (alpha = 1.0 only) |
| G3/G4 (periodic, first pass) | wave vs split multigrid on Quijote: done, below |
| G5-G9 | not started |

## G0 -- W baseline audit (`investigations/gravity_split_g0.py`, `results/gravity_split/g0_audit.json`)

**Production configuration audited.** This is `run_chunk` as the N3 benchmark calls it:
* 1 Gpc/h core, 512^3, a 26-cell (50.8 Mpc/h) buffer, so NL = 564;
* a_ini = 0.01 to 1, N_P = 8, c_s = 1, float32;
* damping tau = 2 c_s k_min = 9.86e-3, with k_min = sqrt(3) pi / ((NL+1) dx) the chunk's lowest
  Dirichlet mode (Option A);
* 3.5 damping e-folds per step, 700 substeps of 1.015 h^-1 Mpc (the CFL substep);
* warmstart_step0 = 500 extra substeps on step 0 only;
* 5581 substeps in all, against 8491 for the full CFL budget.

Option A caps the elapsed field time, not the substep length. From step 5 on, the 3.5 e-fold cap
equals the CFL count anyway.

**History dependence (report, not fixed).** (phi, phi_prev) crosses every step boundary:
* **`run_chunk`** (`hyppm/chunked.py:280-285, 388`) carries it across steps, rescaled by
  D(a_{n+1})/D(a_n) (`warm_start_predictor="growth_scaled"`).
* **`driver.run_no_split`** (`:585`) carries it unmodified.
* **Initial value:** an FFT Poisson solve at a_ini (`chunked.py:225`).
* **Reverse pass:** no custom_vjp. `jax.checkpoint` of each step saves (x, pi, phi, phi_prev) as
  residuals and replays the forward substep scan. `hyperbolic.step_inverse` is used only by Gate D,
  never by autodiff.

So W's force at step n depends on every earlier step's source, not only on current positions. The
split arms remove exactly this dependence (C3).

**Plane-wave response <R_W(k)>.** This is exact: a plane wave is an eigenmode of W's periodic update,
so this is the damped-leapfrog recursion for one mode (lambda = the 7-point symbol), 400 directions.
It is measured relative to the CONVERGED 7-point operator, so it isolates the relaxation error. The
linear source at step n is proportional to D_n + ddrift1_n (the drift midpoint).

Coherent error R/T - 1, per step (steps 0..7):

| k (h/Mpc) | cold start | production (growth-scaled carry + 500 extra on step 0) | carry unmodified (run_no_split style) |
|---|---|---|---|
| 0.006 | +1.4e-2 every step | -2.5e-3, +4.1e-3, +1.3e-3, ... +1.2e-4 | +1.2e-2 ... +1.6e-3 |
| 0.019 | -2.7e-2 | -1.7e-3, -7.6e-3, -2.5e-3, ... -3.1e-4 | -2.2e-2 ... -4.3e-3 |
| 0.060 | +8e-4 ... +2.6e-2 | -1.9e-3, +8e-5, +3e-4, ... +2.4e-4 | +6.7e-4 ... +3.4e-3 |
| 0.105 | -2.4e-2 | -1.6e-3, -6.8e-3, -2.2e-3, ... +1.9e-4 | -2.0e-2 ... +2.7e-3 |

* **Incoherent (direction) spread:** at most 1.2e-4 at k < 0.1 and 6.6e-3 at k = 1.
* **Cold start:** fails by construction. 3.5 e-folds leave ~e^-3.5 = 3% of every transient.
* **Production:** the worst step is step 1, up to 0.9%. There the growth-scaled predictor rescales
  the carry by D(a_{n+1})/D(a_n) while the source sits at the drift midpoint. Steps 3-7 are 1e-4 to
  1.5e-3.
* **Sign:** the error oscillates with k. This is ringing from the capped damping budget, not a
  uniform deficit.

**Growth amplification** (sec 2.5, LambdaCDM growth ODE, Om = 0.3175, a_i = 0.01):
* A constant coherent eps gives dP/P = 4.77 eps. The spec's EdS estimate is 4.7.
* With eps_n applied during step n, an early error weighs much more than 1/N_P: step 0 spans half
  the ln a range. The predicted dP/P at k < 0.1 is:
  * production: -1.2e-2 .. +1.1e-2, oscillating in k (-3e-3 at k = 0.006, -1.2e-2 at 0.019, +1.1e-2
    at 0.041, -5e-3 at 0.060);
  * unmodified carry: -1.9e-2 .. +1.9e-2;
  * cold start: -4.6e-2 .. +4.1e-2.

**P8's prior H0 is not supported as stated.** The coherent W error at k < 0.1 reaches 0.2-0.9% in
steps 0-2, not below 0.1%. Because it alternates in sign with k, it cannot by itself produce a
smooth ~1.3% deficit, and it partly cancels in broad k bins. Two cautions apply. This is the linear,
periodic, single-mode response. The real-field leg (W's output at actual positions against the
converged operator on the same density, open boundaries, nonlinear source history) has not run
yet, and it is the measurement P8 should rest on.

**c_solve** (one BullFrog step's field solve at NL = 564, float32, A100, m = 698):
1.51 s forward, 3.18 s forward plus adjoint. Over 8 steps that is ~12 s forward and ~25 s per
gradient, against the chunk's measured 58-68 s of dynamics.

**Buffer factor.**
* Production chunk: (564/512)^3 = 1.34.
* The spec's 4.1 is (800/500)^3: a 500 Mpc/h core with a 150 Mpc/h buffer, the older convention.
  P6 and P11 should be re-read against 1.34, which shrinks the split's advantage from the buffer.

**Spec gaps found while auditing, flagged, not resolved.**
* **No eps_soft.** C5 pins eps to "the current production eps_soft", but production has none: its
  softening is implicit in CIC plus the 7-point operator. `eps_soft` appears only in the stencil
  investigations (0.3-0.4 dx_mesh). S-G's target T(k) = exp(-k^2 eps^2/2)/k^2 needs an explicit eps,
  and this is a decision for the user.
* **No Horowitz code.** The Horowitz multigrid is not installed or cloned anywhere. `hyppm/mg.py` is
  the L0 solver: our own V-cycle, now shared with the FFT-free IC coarse level.

## Wave vs split multigrid on the Quijote harness (first G3/G4 pass, periodic)

`investigations/gravity_split_quijote.py`, figure `results/p_suite/gravity_wave_vs_multigrid_quijote.png`,
numbers `results/gravity_split/quijote_wave_vs_multigrid.json`, `quijote_force_timing.json`,
`static_force_response.json`.

**Setup.** Quijote real-phase ICs (z = 127, Zel'dovich), 512^3 particles, 512^3 CIC deposit/gather,
the harness's BullFrog schedule (N_P = 16), float32. All arms run through `hyppm.bullfrog.run_steps`
and differ ONLY in the mesh force:
* **W**: the production wave: phi carried across steps, FFT warm start, tau = critical at k_F, the
  full CFL substep budget (343-1569 per step), 7-point Laplacian, 2nd-order gradient.
* **W-conv**: W's own operator solved exactly every step. This isolates the relaxation error.
* **split S-G0**: L0 multigrid long range + Gaussian-sum short range. Settings: alpha = 1.8, 4th order
  by defect correction, quintic transfers, n_V = n_DC = 2, periodic here; 7 terms; eps = 0,
  provisional. It carries no state across steps.
* **REF**: the exact spectral force.

**Static force response** on a random field, relative to the exact force:

| k | 0.1 | 0.2 | 0.5 | 0.72 | 1.0 | 1.37 |
|---|---|---|---|---|---|---|
| split, amplitude | 1.0004 | 1.0000 | 1.0000 | 1.0001 | 0.9987 | 0.863 |
| split, 1-r | 3e-8 | 2e-8 | 9e-8 | 2e-7 | 4e-6 | 1e-2 |
| W-conv, amplitude | 0.998 | 0.992 | 0.947 | 0.897 | 0.80 | 0.61 |

The long and short channels sum to 1 at every k.

**Against Quijote** (bands aggregate power before the ratio):

| arm | P-1, k <= 0.1 | 0.1-0.3 | 0.3-0.5 | 0.5-1 | 1-r, 0.3-0.5 | 0.5-1 |
|---|---|---|---|---|---|---|
| W | -0.98% | -5.5% | -14.9% | -31.7% | 9.6e-3 | 4.2e-2 |
| W-conv | -0.97% | -5.5% | -14.9% | -31.7% | 9.6e-3 | 4.2e-2 |
| split S-G0 | **-0.63%** | **-4.0%** | **-11.2%** | **-26.0%** | **7.7e-3** | **3.3e-2** |
| REF | -0.79% | -4.1% | -11.2% | -25.8% | 7.7e-3 | 3.3e-2 |

* **The split force matches the exact force in the dynamics**: within ~0.2% of REF in every band.
  The remaining deficit against Quijote is shared with REF: it is the mesh and step count, not the
  solver.
* **W's error is its operator, not its relaxation.** W equals W-conv except at the box fundamental
  (k = 0.006), where W is -7.8% against -1.5%. That is G0's low-k ringing, now seen in the dynamics.
  Above that, the 7-point Laplacian with the 2nd-order gradient costs 1.5-6 points of power
  relative to the split force.
* **W runs without its correction here.** `apply_correction` and the T(k) nuisance are off in the W
  arm, so this is the raw-operator comparison. The production default absorbs part of W's gap with
  a fitted T(k).

**Cost, warm, per step at 512^3 float32:**

| force | forward | forward + gradient |
|---|---|---|
| W, field solve | 0.87 s | 3.70 s |
| split | 0.79 s | out of memory (65 GiB) |
| split, long range | 0.61 s | 1.56 s |
| split, short range | 0.17 s | out of memory |
| REF | 0.02 s | 0.04 s |

**Cost is not yet P5's <= W/10.** The L0 multigrid itself is ~4 ms. The long range's 0.61 s is the
fine-grid G_sigma (a 57-tap roll-sum per axis) and the transfers. They need the IC code's optimised
separable convolution. The short range needs an explicit adjoint (the transpose of an odd DoG
convolution is the negated DoG); JAX's autodiff tape of the IC convolution path asks for 65 GiB.

## Cost with gradients, the 2LPT long range, softening, and a 512^3 gradient on one GPU

### Fast split force (`hyppm/gravity/split/{long_range,short_range_gsum}.py`)

**Changes.**
* G_sigma on the fine grid now uses the IC code's tuned separable VALID convolution (it was a
  57-tap roll-sum).
* The restriction is the explicit P^T (it was `jax.linear_transpose`).
* The short range has a hand-written adjoint. The transpose of an odd DoG convolution is -D, so the
  VJP is a divergence-form synthesis.
* A potential form is available: K_S fitted as a scalar Gaussian sum (3 passes per term), then one
  band-optimised derivative.

**Correctness.** Each change is exact: the adjoints pass the dot-product test at 1e-15, and the fast
Gaussian matches the roll-sum to 1e-15. In band the potential form matches the DoG form (amplitude
within 5e-4 of exact to k = 0.72, 1-r <= 2e-7).

**Cost per step at 512^3, float32, warm:**

| force | forward | forward + gradient | VJP temporaries |
|---|---|---|---|
| W (wave) | 0.87 s | 3.70 s | -- |
| split, DoG short range | 0.196 s | 0.48 s | 9.1 GiB |
| split, potential short range | ~0.11 s | ~0.26 s | 5.6 GiB |
| (long range alone) | 0.027 s (was 0.61) | 0.088 s | 1.9 GiB |

The split is **~8x (forward) and ~14x (gradient) cheaper than W** at this box with the potential
form. P5 (<= W/10 per force evaluation) is met on the gradient and nearly on the forward.

### Long range from the analytic 2LPT field (per-step global sync removed)

**The question:** are we using the exactness of 2LPT at long range?

**Before:** no. BullFrog's step weights were the only place, and the split's long range was
recomputed from the evolved particles every step.

**Tested:** a long range built entirely from the precomputed Lagrangian 2LPT field. The deposit of
q + D psi_1 + E psi_2 at each step's source epoch is stored as an 8 MB L0 potential per step; only the
short range sees the evolved particles.

| long range from | P-1, k <= 0.1 | 1-r, k <= 0.1 | P-1, 0.1-0.3 | 1-r, 0.3-0.5 |
|---|---|---|---|---|
| evolved particles | -0.63% | 5e-5 | -4.04% | 7.7e-3 |
| **analytic 2LPT** | **-0.80%** | **1e-5** | **-4.04%** | **7.2e-3** |
| analytic Zel'dovich | -1.42% | 1.2e-4 | -5.04% | 7.0e-3 |

**2LPT at alpha = 1.8 costs ~0.15% of power at k <= 0.1, with slightly better phases.** Against the
particle-sourced split it differs by <= 0.24% in P and 7.5e-5 in 1-r at k <= 0.1. Zel'dovich is not
enough. Because the long range becomes precomputable, the per-step global coupling (P7) disappears.
The residual -0.15% is the nonlinear long-mode growth 2LPT misses; a larger split scale or 3LPT
would shrink it (untested). `lpt_longrange.json`.

### Softening scan (`gravity_split_softening_scan.png`, `softening_scan.json`)

S-G0 with eps = 0 to dx, P and r at z = 0 against Quijote:

| eps / dx | P-1, k <= 0.1 | 0.1-0.3 | 0.3-0.5 | 1-r, 0.3-0.5 |
|---|---|---|---|---|
| 0 | -0.63% | -4.0% | -11.2% | 7.7e-3 |
| 0.25 | -0.84% | -4.9% | -13.5% | 8.4e-3 |
| 0.5 | -1.13% | -7.6% | -20.4% | 1.2e-2 |
| 0.75 | -1.84% | -12.6% | -31.7% | 2.1e-2 |
| 1.0 | -2.98% | -19.9% | -45.7% | 3.7e-2 |

**Monotonic: any softening removes power the mesh is already short of.** eps = 0 stays the default.

### 512^3 / 1 Gpc/h gradient on one A100-40GB (`investigations/gravity_split_gpc_grad.py`, `gpc_grad_run_res512.json`)

**The model:** white noise -> FFT 2LPT ICs -> 8 BullFrog steps with the split force -> collapse-tracer
galaxies, 10 levels, plane-parallel RSD, per-level FoG -> scalar loss. d loss / d noise:
* **finite at 512^3**;
* **25.8 s per gradient warm** (244 s including compilation), under
  XLA_PYTHON_CLIENT_ALLOCATOR=platform;
* the forward alone is 8.9 s warm with the default allocator (peak 24.5 GiB).

**What made it fit, each measured:**
1. **Reversible adjoint** (`hyppm/gravity/split/adjoint.py`). The split force is history-free, so a
   BullFrog step inverts exactly and the backward reconstructs the trajectory. The memory is one
   step, whatever N_P. W cannot do this.
2. **Custom-VJP TSC deposit and gather** (`paint_gather.scatter_multi_scan`, `gather_multi`).
   DISCO-DJ's VJP needs 87 GiB.
3. **Potential-form short range.** 5.6 vs 9.1 GiB of VJP temporaries.
4. **Painting ladder restructured** (identical arithmetic: 7e-8 forward, 7.7e-6 gradient at 64^3):
   * smoothing chain computed once;
   * log-survival checkpointed;
   * one small compiled VJP per level, summed. The loss is linear in the painted field, so this is
     exact.
   * The per-level prefix-replay form needed 23-26 GiB per level; one jit over all ten levels asked
     for 64.9 GiB.
5. **Explicit staging:** x_N, pi_N parked on the host between the painting backward and the dynamics
   backward (3.2 GiB), and the painting runs from the RSD positions only.

**Verification at 64^3:**
* reversible gradient vs plain autodiff through the same forward: cos 1.000000, relative 2.7e-6;
* directional finite difference 1.2e-3 (float32);
* staged vs value_and_grad: 3e-6;
* float32 reconstruction drift: 1.8e-4 Mpc/h at 64^3, 4.5e-3 Mpc/h at 512^3.

**Not yet verified at 512^3:** an independent gradient check at that size. This model also uses TSC
deposit and gather (the custom-VJP primitives), while the Quijote comparison arms used CIC.

## Chunk-wise HMC with the multiscale likelihood (`investigations/chunk_hmc_mosaic.py`)

**The model.** A 2 x 2 x 1 mosaic of cubic chunks at the tracer's dx = 1.953 Mpc/h, one chunk per GPU
(`jax.pmap`):
* **Global part (small grids, plain autodiff, one compiled pullback):** eps (unit white noise per
  cell) -> FFT 2LPT ICs -> the long range from the analytic 2LPT field per step (8 MB L0 potential
  each; no per-step global coupling).
* **Per chunk:** a cubic (C + 2B)^3 local grid. The x/y buffers come from the neighbours; the z buffer
  holds the chunk's own periodic images, which is exact because the mosaic's z period IS C. The chunk
  runs BullFrog N_P = 8 with the split force (global 2LPT long-range window + local short range) and
  the reversible adjoint. Collapse-tracer galaxies (10 levels, RSD, FoG) are deposited from the
  CORE-OWNED particles only, then overlap-added into the mosaic.
* **Likelihood and sampler:** the multiscale likelihood (Doeser+24, A-avg, Table D1, rows by accepted
  samples) on the assembled mosaic. HMC with mass 1 + W F (the collapse runs' shell Fisher) on the
  unitary rfft of eps.

**Gradient check (C = 32, B = 16, 4 GPUs).** The directional finite difference converges to the
adjoint as O(h^2): 2.7e-2 at h = 3e-2, 2.5e-3 at h = 1e-2. Mass is conserved exactly
(131072 = 131072).

**The run.** C = 64 (125 Mpc/h chunks, a 250 x 250 x 125 Mpc/h mosaic), B = 32 (62.5 Mpc/h),
L = 10, cold start from a prior draw. Table D1 is compressed so the exact likelihood takes over at 50
accepted samples (n_scale 0.02). **~10 s per iteration**, i.e. ~1 s per full-mosaic gradient across
4 GPUs. Compile ~20 min, once.
* **Run 1** froze the step at iteration 15. It stalled once the exact target took over (11 accepts
  in 70 iterations, dH +3 to +17): the exact target is far stiffer than the coarse multiscale rows.
* **Run 2** re-adapts the step for 20 iterations after every change of target.

Initial-field shell correlation r with the truth (k shells 0.025-0.058 / 0.058-0.133 / 0.133-0.305 /
0.305-0.70):

| iteration | 1 | 20 | 40 | 60 | 100 | 140 | 280 (end) |
|---|---|---|---|---|---|---|---|
| r | .30 .08 .02 .01 | .34 .22 .11 .00 | .42 .41 .27 .01 | .47 .57 .35 .02 | .50 .66 .40 .04 | .53 .70 .42 .03 | **.57 .76 .46 .04** |

Run 2 accepted 130 of 280 in ~50 min. In its last frame the chain's z = 0 dark matter reproduces the
target's large-scale web, with no visible seam at the chunk boundaries (x, y = 125 Mpc/h).

The chain recovers the large-scale initial phases steadily from a cold start through the chunked
model; the dark-matter panel of the movie shows the target's large-scale filaments emerging.

**Open issues.**
* Acceptance thins again at the frozen post-switch step. The exact target's stiffness keeps
  growing as the chain approaches the data, so it needs continuous adaptation in this phase (or
  dual averaging) and longer trajectories.
* The 0.058-0.133 shell sits at A = 0.82, the cold start's power deficit, not yet corrected.
* This verification ran at 125 Mpc/h chunks, not 1 Gpc/h. At 1 Gpc/h the same code costs about
  26 s x ~1.5 (buffer) per chunk gradient, i.e. ~6 min per L = 10 iteration: an overnight chain.
* Cosmetic: the six-panel notebook labels the vertical axis z_LOS, but these frames are x-y slabs of
  the mosaic plane, with the line of sight out of the page.

**Movies** (`$SCRATCH/hyppm_movies/`): `anneal_six_panel_ms_msl_movie_mosaic_c64_run1.mp4` (131 frames,
run 1) and `..._mosaic_c64.mp4` (run 2).

## Wiener start, dual-averaged step, compile time, and the chunking control

### Wiener constrained-realisation start (default from now on)
Cold starts froze some large-scale features: the lowest IC shell reached only r = 0.57 after 280
iterations of run 2. `chunk_hmc_mosaic.wiener_cr_start` changes the start in eps-space:
1. Calibrate the forward model's linear response R(k) and residual N(k) from `CH_NCAL` = 3 forward draws.
2. Start from the Wiener mean + sqrt(g) xi, a constrained realisation. It never starts at the WF mean
   itself, since fixed-step HMC started there is metastable (MULTISCALE_RESULTS sec 7).

### Step adaptation
Dual averaging (Hoffman & Gelman: delta = 0.65, gamma = 0.05, t0 = 10, kappa = 0.75):
* It restarts, with an exploration factor of 2, only on a SUBSTANTIAL target change (Table D1 weight
  change > 0.2) or at the switch to the exact likelihood.
* The first version restarted on every Table-D1 interpolation step. Each restart re-centred mu on
  log(10 eps), which pushed eps to 3.4 and produced NaN trajectories.
* The step freezes after `CH_WADAPT` = 60 exact-target iterations. It re-opens if acceptance drops
  below 25% over the last 25 iterations.

**Validation run.** C = 64, B = 32, L = 10, same mock as runs 1 and 2 (`chunk_hmc_mosaic_mosaic_c64_wf.json`):

| iteration | 1 | 20 | 60 | 100 | 140 | 171 |
|---|---|---|---|---|---|---|
| r (4 IC shells) | .70 .68 .16 .00 | .71 .70 .17 .01 | .74 .74 .28 .02 | .74 .76 .35 .03 | .75 .77 .37 .02 | **.75 .78 .39 .03** |
| eps | 0.020 | 0.12 | 0.18 | 0.093 | 0.042 | 0.0348 (frozen) |

* The exact target took over at iteration 82, and the chain did not stall there (run 1 stalled).
* Acceptance over the last 60 iterations was 75%, at 11.8 s per iteration.
* The two lowest shells start at the level the cold chain had after 280 iterations. They end at
  .75/.78, against the cold chain's .57/.76.
* The 0.058-0.133 shell amplitude is A = 0.99, against 0.82 cold. The cold start's power deficit is gone.

Movie: `$SCRATCH/hyppm_movies/anneal_six_panel_ms_msl_movie_mosaic_c64_wf.mp4` (173 frames; the
headline is shortened so it no longer clips).

### Compile time: ~20 min -> ~2.5 min at C = 64
Profiled per executable (`investigations/compile_profile_{mosaic,global}.py`; the mosaic profiler
still has the old pre-`q, own` signatures). Nothing was intrinsic; every cost was graph size:

| executable | before | after | fix |
|---|---|---|---|
| global long-range VJP | 389 s | 13.7 s | coarsest-level MG sweeps as `fori_loop` (60 were unrolled in every V-cycle), `lax.map` over steps, symmetric-solve `custom_vjp` (VJP = the same solve, no tape) |
| chunk backward | 188 s | 59 s | painting ladder prefix shared across levels, BullFrog steps as `lax.scan` (reverse scan for the adjoint) |
| chunk forward | 48 s | 31.5 s | same |

* The persistent compilation cache (`/pscratch/sd/c/cjacobus/jax_compile_cache`) makes a re-launch
  with an identical config reuse all of this.
* At the overnight size (C = 256), the first forward + gradient takes 57 + 145 s.
* `hyppm/mg.py`'s change is bit-identical for the IC path (`tests/test_w_mg_shared.py` passes).
* The gradient check is unchanged (FD rel 2.5e-3 at h = 1e-2).

**Trap: closure constants are baked into the executable.** Large arrays captured by a jitted/pmapped
closure (the chunk's `q` grid, the ownership mask) are embedded as constants:
* It costs compile time and device memory per executable.
* At the Quijote size it exceeds the proto limit ("GpuExecutableProto exceeded maximum protobuf size
  of 2GB").
* In jax 0.5.3 this surfaced as pmap outputs with an unreadable "UnspecifiedValue" sharding, pointing
  nowhere near the cause.
* Fix: pass them as arguments (`in_axes=None`). This is the same rule as PHASE_RESULTS sec 27's
  "pass the band filter as an argument".

### Chunking control against Quijote (`gravity_split_chunked_vs_single_quijote.png`)
1 Gpc/h, 512^3, N_P = 16, same Quijote ICs, z = 0. Band values are P/P_Q - 1 and 1 - r:

| arm | k <= 0.1 | 0.1-0.3 | 0.3-0.5 |
|---|---|---|---|
| split, CHUNKED 2x2x2 (500 Mpc/h cores, B = 32) | -0.38%, 3.7e-5 | -6.6%, 1.1e-3 | -20.2%, 8.3e-3 |
| split, chunk code, ONE periodic chunk (TSC) | -0.38%, 3.7e-5 | -6.6%, 1.1e-3 | -20.2%, 8.3e-3 |
| split, single box, 2LPT long range (CIC harness) | -0.80%, 6.6e-6 | -4.0%, 1.1e-3 | -11.2%, 7.2e-3 |
| exact spectral force (CIC) | -0.79%, 5.6e-5 | -4.1%, 1.3e-3 | -11.2%, 7.7e-3 |
| W, damped wave | -0.98%, 6.1e-5 | -5.5%, 1.5e-3 | -14.9%, 9.6e-3 |

* **The chunking is free.** Eight open 500 Mpc/h chunks with 62.5 Mpc/h buffers reproduce the same
  code run as one periodic box to three digits in every band.
* The extra high-k power loss relative to the CIC arms comes from the chunk code itself, not from
  the decomposition.
* The known difference is the TSC deposit/gather of its custom-VJP primitives (a force window
  W_TSC^2 instead of W_CIC^2). This is attribution by elimination: a CIC build of the chunk code was
  not run.

### Overnight chain at the larger volume (job 58817470, `slurm/chunk_hmc_mosaic_overnight.sbatch`)
* **Geometry:** 2x2x1 mosaic of 500 Mpc/h chunks (C = 256, B = 32 -> 320^3 local grids), a
  1000 x 1000 x 500 Mpc/h volume at dx = 1.953, 4 A100-40GB.
* **Start and step:** Wiener start and dual averaging as above; L = 8, 400 iterations requested
  under a 12 h limit.
* **Smoke test:** warm forward 12.6 s, gradient 19.9 s, i.e. ~3 min per iteration, so the limit, not
  N_ITER, ends the chain at ~200+ iterations. State and frames are written every iteration.
* **Memory:** needs `XLA_PYTHON_CLIENT_ALLOCATOR=platform`. The chunk backward wants a single 17 GiB
  temporary, which the default BFC allocator could not place after fragmentation.
* **Two more memory fixes at this size:** the global long range over steps must be `lax.map`, not
  `vmap` (which materialises every step at once); per-chunk force windows are cut on the host one
  step at a time.
* **Mass (changed before launch, 2026-09-24):** the warm-up now uses the TAPER-MATCHED mass
  (`CH_MASS=taper`, the new default; MULTISCALE_RESULTS sec 8). The old `1 + W F` pinned the large
  scales for the whole warm-up. Verified at C = 64 against the fixed-mass Wiener run before the job was
  released: iteration 119, r `.90/.86/.54` vs `.75/.77/.36`, and 4,400 nats lower `U`.

## A 2 Gpc/h lightcone from the chunked split model: curved-sky RSD and redshift evolution (forward only)

`investigations/lightcone_mosaic.py` (+ `lightcone_mosaic_validate.py`); figure
`results/p_suite/lightcone_mosaic_2gpc.png`; numbers `results/lightcone_mosaic_validation.json`
(k < 0.08 fits); fields and caches in `$SCRATCH/hyppm_runs/lightcone_mosaic/`.

**Why forward only, and why at dx = 1.953.** The user asked for a lower resolution. HALO_SURROGATE
sec 59 measured that the collapse tracer's levels are physical scales calibrated at dx = 1.953, and at
dx = 3.9 the galaxy field vanished. The user chose full resolution, forward only (the validations need
no gradient).

**Setup.**
* A 2x2x1 mosaic of 1 Gpc/h chunks (C = 512, B = 32, 576^3 local grids): 2000 x 2000 x 1000 Mpc/h,
  N_P = 16, seed 0.
* The observer is at (0, 0, 500), the lower-left corner of the plane at mid-depth; the lightcone
  reaches r = 2870 Mpc/h, z = 1.38.
* Stages: ICs on CPU; per-step L0 long-range potentials from the chunks' core-owned 2LPT deposits;
  four chunk processes in parallel, each streaming its force window per step.
* **Cost: 115 s per chunk (55 s dynamics), ~6 min end to end.**
* **Calibration gate:** sigma_8 = 0.8337 against 0.8340 expected for this grid; std(delta_L) = 2.5986
  (sec 59: 2.5991).
* **Mass is conserved** to float32: 5.3687e8 particles in every matter field.

**What each particle carries.**
* **Lightcone epoch:** the first step bracket whose END is past the shell. Within it the crossing is
  solved by bisection, with position and momentum interpolated linearly in D and r(D) taken from an
  exact conformal-time table.
* **Radial RSD:** s = x + a D'(a) (pi . rhat) rhat.
* **Radial FoG:** each level's sigma_l as a per-particle Gaussian displacement along rhat (Monte-Carlo;
  a grid-axis stencil cannot be radial).
* **Tracer evolution:** the collapse ladder on delta_L D(a_obs)/D(1). A copy with the z = 0 tracer
  everywhere (lightcone_hmc_collapse.py's convention) was painted for comparison.

**Validation, on cubes (312.5 Mpc/h) at r = 400-2500 along three directions.** Each ratio uses two
fields from the SAME cube, so window and cosmic variance cancel.

| check | result |
|---|---|
| per-particle RSD geometry | transverse part <= 1e-6 Mpc/h; radial length = a D' (pi . rhat) to 6e-6 Mpc/h (rms displacement 3.3 Mpc/h), all chunks |
| matter growth along the LOS | P_lc,real / P_z0 vs <D^2(a(r))>: 0.850/0.857 (z = 0.14) ... 0.335/0.328 (z = 1.13), within 1-3% in every cube |
| RSD direction | the mode-by-mode Kaiser fit with the RADIAL LOS always exceeds the x-axis fit, by an amount growing with the cube's angle from x (theta = 20 deg: 0.57 vs 0.54; 70 deg: 0.58 vs 0.26) |
| f(z) | f_fit rises with z as f(z) does; f_fit / f = 0.887 +- 0.04 (k < 0.04), 0.835 (k < 0.08), 0.795 (k < 0.12) |
| galaxies | beta_fit / (f/b) = 0.72 at k < 0.08 (radial FoG damps further) |
| tracer | evolved: b rises 1.97 -> 3.64 (z = 0.14 -> 1.13) and galaxies per unit mass fall to 0.21 of their z ~ 0 value by z = 1.3; the z = 0 tracer stays flat, b ~ 1.9-2.3 |

**Reading of the f deficit.** It is scale-dependent, falling toward 1 as k_max decreases, which is the
signature of nonlinear velocity damping. It is largest in the nearest cubes (0.71-0.79 at r = 400),
where the LOS varies most across a cube. A wrong growth or velocity factor would give a
k-independent offset. **Not closed:** the remaining ~10% at k < 0.04 is 3 sigma from 1. A control with
linear (ZA) displacements painted the same way would separate the two mechanisms; not run.

**Two bugs found and fixed on the way.**
1. **Float32 bracket-edge rounding in the shell crossing.** The bracket end was evaluated as
   x0 + (x1 - x0) * 1, which is not x1; 74 of 191M particles in the observer's chunk were never
   flagged.
2. **OOM (22 GiB) from computing all ten tracer-level weight arrays in one jit.** Now one shared ladder
   prefix plus a per-level jit, with the FoG offset fused into the deposit.

### The 4x4x1 plane with a centred observer: forward verification before inference

Same pipeline (`lightcone_mosaic.py` with `LC_NCH=4 LC_OBS=center`, env in `$SCRATCH/plane4.env`):
* **Geometry:** 16 chunks of 500 Mpc/h (C = 256, B = 32), the inference-sized chunk, making a
  2000 x 2000 x 500 Mpc/h plane at dx = 1.953, N_P = 16, seed 0. One global IC field is shared by
  every chunk (coordinated ICs). The observer is at (1000, 1000, 250); the r = 1 Gpc/h circle reaches
  z ~ 0.35.
* **Gates:** sigma_8 0.8341 vs 0.8340 expected; mass exact (2.6844e8 particles in every matter field).
* **Cost:** chunks run in four staggered waves of four, one per GPU, ~50 s per chunk and 83 s per wave:
  **the whole plane in ~5.5 min** plus 2.9 min of long-range setup.
* **Symmetry check:** chunks equidistant from the centre see identical epoch ranges (both corners
  D = 0.747-0.874, the edge chunks 0.797-0.913).

Renders, in the ATLAS/Visualizations.ipynb full-page circular layout with this project's colour
schemes (`lightcone_plane_render.py`): `results/p_suite/lightcone_plane4_{ic,dm,gal}.png`.
* **Dark matter** is continuous across every chunk boundary, including the four meeting at the
  observer.
* **Galaxies:** the radial Fingers of God point at the observer everywhere, a direct visual
  confirmation of the curved-sky RSD.
* Rendering note: `Colormap("cmocean:balance").to_mpl()` defaults to 256 colours and bands visibly
  on a page-width colorbar; use `to_mpl(N=1024)`.
* Fields and caches: `$PSCRATCH/hyppm_runs/lightcone_plane4/` (ICs, L0 potentials, per-chunk local
  grids, assembled `glob_*.npy`).

## Retraction log

* **"The first 512^3 gradient completed" was wrong.** A traceback's "stack trace before
  transformation" was misread as a completed first pass. The first full-model gradient did not
  complete until the restructuring above.

(empty)

## 6x6x1 Gpc/h lightcone plane, production split end to end (2026-09-25)

`investigations/lightcone_big.py` (driver `$SCRATCH/plane6_run.sh`), 36 chunks of 1 Gpc/h at C=512
(dx=1.953), B=32, N_P=16, observer at the centre, circle radius 3 Gpc/h. No global fine array exists
at any stage: ICs are the FFT-free two-level synthesis (per-chunk fine windows of block-keyed white
noise + ONE global 768x768x128 coarse level shared by all chunks), the long range is the split
gravity's L0 grid built from chunk-local smooth+restrict contributions (overlap-added), one global
L0 solve per step.

| stage | wall (s) | notes |
|---|---|---|
| pass1 (restricted noise, 4 GPUs) | 13 | |
| coarse1 (global coarse delta/phi) | 73 | coarse eps std 1.0000 |
| pass2 (fine delta/Psi1/S2/Psi2 fine, 4 GPUs) | 159 | ~13 s/chunk |
| coarse2 (coarse Psi2 Poisson) | 47 | |
| calib (absolute sigma_8, band power) | 22 | sigma_8 0.829-0.832 vs 0.834 band-limited expected; P/P_target 0.995-1.01 for k>0.05 |
| lr (per-step L0 contributions, 4 GPUs) | 248 | |
| solve (L0, 16 steps) | 45 | |
| chunk (dynamics + lightcone + RSD/FoG + paint, 4 GPUs) | 1355 | 109.6 s/chunk mean (52.3 s dynamics), 9 waves |
| **forward total** | **1962** | 32.7 min, ICs to per-chunk lightcone grids |
| **assemble** (7 global 3072x3072x512 fields) | **941** | 110 s overlap-add + 19 s write per 19.3 GB field |
| render (3 panels, CPU) | 109 | |

Mass: 4,831,838,184 of 36*512^3 = 4,831,838,208 on the lightcone (float32 accumulation). Renders
`results/p_suite/lightcone_plane6_{ic,dm,gal}.png` show no chunk seams. The assembly is
single-threaded `onp.add.at`-style fancy indexing (`fold_add`); interior chunks need no wrap and
could use slice adds -- the obvious ~5-10x lever if the 16-minute assembly matters.

Two bugs fixed on the way: `hyppm/mg.py` coarsened anisotropic periodic grids on axis 0 only
(the 768x768x128 coarse grid crashed at (12,12,2) vs (12,12,4)) -- now requires every axis even
(`tests/test_w_mg_shared.py` passes); and pass2's per-chunk fine synthesis on a 722^3 window asked
for 33 GiB -- now applied in axis-0 slabs (`slab_valid`/`slab_periodic`, exact; the C=128 periodic
verify reproduces 3.5e-7 / 9e-5 / 7e-4 max deviation for dL / Psi1 / Psi2 exactly as before).

## 10x10x1 Gpc/h lightcone plane (2026-09-25)

Same pipeline, `LC_NCH=10` (100 chunks, 100 x 512^3 = 1.34e10 particles),
observer at (5000, 5000, 500), circle radius 5 Gpc/h, rings z = 0.5/1/2/3. Driver `$SCRATCH/plane10_run.sh`,
output `/pscratch/.../lightcone_plane10` (1.6 TB), renders `results/p_suite/lightcone_plane10_{ic,dm,gal}.png`.

| stage | 6x6 (s) | 10x10 (s) | ratio (chunks x2.78) |
|---|---|---|---|
| pass1 | 13 | 24 | |
| coarse1 | 73 | 103 | |
| pass2 | 159 | 361 | 2.27 |
| coarse2 | 47 | 62 | |
| calib | 22 | 23 | sigma_8 0.829-0.832 vs 0.834 |
| lr | 248 | 635 | 2.56 |
| solve | 45 | 112 | |
| chunk | 1355 | 3673 | 2.71 (108.8 s/chunk, 52.0 s dynamics) |
| **forward** | 1962 | **4993** (83 min) | |
| **assemble** | 941 | **1324** (22 min) | 1.41 |
| render | 109 | 285 | |
| **total** | 3012 | **6602** (110 min) | |

Mass on the lightcone 13,421,772,744 of 100*512^3 = 13,421,772,800 (float32). No seams.

Two changes for this size: the global coarse operator (1280x1280x128) vmapped all poles at once and
asked for 39 GiB -- `lightcone_big.COARSE_BATCHED` now scans over poles above the 6x6 grid size
(`apply_coarse(batched=False)`, same result up to summation order); and `lightcone_mosaic.fold_add` now
adds contiguous slices instead of fancy-indexing (bit-identical on a test mosaic). Correction to the 6x6
note above: the fancy indexing was NOT the whole assembly cost -- per chunk the add went 3.0 s -> 1.1 s,
and what remains is reading each chunk's 0.76 GB local grid plus writing each 54 GB global field
(~60 s); the assembly is now I/O-bound.

Render template: per-field label format (`circle_figure(label_outline=, cross_color=)`): ring labels
white with a black outline (thin, 0.8, on dark matter), rings broken where they pass through a label,
observer crosshair white on dark matter/galaxies and black on the IC map.

## Lightcone-native HMC on the mosaic (2026-09-25, `investigations/lightcone_hmc_mosaic.py`)

The data are the redshift-space LIGHTCONE galaxy field of `lightcone_mosaic.py` (per-particle
shell crossing, radial RSD, radial FoG, collapse tracer on delta_L D(a_obs)/D(1)); NCH x NCH x 1 chunks
in staggered pmap groups of 4, observer at the centre.

**The adjoint.** The mosaic's reversible adjoint only took cotangents at the final state. On the
lightcone a particle's observables depend on the step boundaries of the bracket it crosses in, at a
crossing fraction t that is IMPLICIT in |xl - obs| = r(Dl). `crossing_vjp` injects, in the reverse
scan, t (gxl + lam rhat) at the bracket's end and (1-t)(gxl + lam rhat) at its start (and t gpl,
(1-t) gpl for the momenta), lam = -(gxl.dx + gpl.dpi + gDl dD) / (rhat.dx - r'(Dl) dD). The states are
the ones the reversible adjoint already reconstructs, so no history is stored.
* Unit test (float64, 2000 particles, a bracket at r ~ 800 Mpc/h, loss weighted on the epoch): adjoint
  vs central FD `1.3e-7 / 2.6e-9 / 6.8e-9 / 8.8e-10` for (x0, pi0, x1, pi1); without the lam term
  `4.7e-2` and `3.3e-1` on the positions. **r'(D) must be the SEGMENT slope of the piecewise-linear
  table the bisection actually uses** -- a smoothed `onp.gradient` slope left `8.8e-3`.
* End to end (C = 64, 16 chunks, N_P = 16, float32): directional FD vs adjoint `6.9e-4`, the mosaic's own
  float32 floor. Dropping lam there only moves it to `1.4e-3`: the term is O(v/c) in this loss, which
  is why the float64 unit test is the one that validates it.

**Cost.** Warm forward + gradient 6.6 s at C = 64 (4 groups). The first version was 53 s: every step's
force window round-tripped through the host and ~200 eager scatter-adds ran per gradient; one jitted
gather/scatter per group with the per-chunk cache left on its GPU fixed it (C = 128 unoptimised was
50 s + 83 s; not re-measured).

**Likelihood / start / mass.** Real-space whitening h = (g - d) W / sigma, sigma^2 = gbar(r)/(n_bar dx^3)
with gbar(r) the lightcone's expected abundance from data-independent calibration draws, W = the
observed sphere r <= R_obs (ATLAS: the window only through N^-1); the Gaussian multiscale taper acts
on h. Wiener CR start with the response R_h(k) calibrated through the window; mass
1 + F_lc(k) x taper ratio, F_lc = R_h^2 / f_obs -- the lightcone's own Fisher. Absolute gate at start:
truth sigma_8 0.817 vs 0.833 expected; lightcone matter in the sphere skew +22.8, max 272.

Chain: `slurm/lightcone_hmc_mosaic.sbatch`, job 58878308, C = 64 (500 x 500 x 125 Mpc/h, R_obs =
250 Mpc/h, z <= 0.085), L = 40, 130 iterations (~5 min each). Caveat carried from sec 31.7: the plane is
periodic (and z is a single chunk's own period), so its largest modes are pinned by geometry; the
non-periodic super-box version is the follow-up.

### The non-periodic super-box version (same file, `LH_PAD`/`LH_PADZ`)

PHASE_RESULTS sec 32's geometry on the mosaic: the prior domain is a periodic SUPER-BOX of
(NCH + 2 PAD) C x (NCH + 2 PAD) C x (1 + 2 PADZ) C cells; dynamics, lightcone and galaxies run only on
the NCH x NCH x 1 ACTIVE chunks at its centre, whose buffers take the real (non-periodic) neighbours;
the long-range 2LPT source covers the whole super-box on 4 cubic tiles of NZ cells (one pmap group,
`make_lpt_tiles`). Periodic images sit >= PAD chunks from the active region. At C = 64, PAD = PADZ = 1:
750 x 750 x 375 Mpc/h around the 500 x 500 x 125 Mpc/h active slab (sec 32's footprint : super-box ratio).
* Gradient: directional FD -> adjoint as h shrinks, `2.7e-4 / 9.4e-5 / 1.5e-4` at h = 5e-3 / 3e-3 / 1e-3
  (h >= 0.01 is outside the FD's linear range: `2.4e-2` at 0.03). Periodic plane regression unchanged.
  Warm forward + gradient 8.7 s (periodic plane: 6.6 s).
* Mass: full updates use sec 31's sandwich `M = I + T W T`, T^2 = footprint Fisher x taper ratio (from
  the lightcone calibration: F_obs = R_h^2 / f_obs^2), PCG with the block preconditioner. Validated:
  symmetry `1.8e-7`, 2K/N `1.0001`. **The preconditioner is nearly exact here: residual 5.8e-8 (the
  float32 floor) by n = 5**, so 150 velocity iterations (sec 31's count, 5.2 s per solve at 28M cells) was
  30x too many; defaults are now 10 / 20. Every 2nd iteration is an HMC move on the UNOBSERVED cells
  (identity mass, own dual-averaged step, 10 leapfrogs) -- sec 31.7's lever.
* **U must be accumulated in float64.** At U ~ 1.4e7 a float32 sum resolves ~1 nat: the first smoke
  run printed dH = -0.00, -1.00, -44.00, +5.00. Fixed for both geometries (the periodic chain, U ~ 2e6,
  had the same defect at ~0.25 nat).
* Region x k-band summary written every 10 iterations (`regions.json`): posterior std/prior and
  r(mean, truth) of the band-passed eps per band of distance from the observed region (0 / 0-50 /
  50-100 / 100-200 / >200 Mpc/h) -- sec 32's flexibility test.

### Scaling the lightcone inference to 2 x 2 x 0.5 Gpc/h (2026-09-25, same file)

16 chunks of 500 Mpc/h (C = 256, B = 32, dx = 1.953), 4 per GPU, observer at the centre, R_obs = 1 Gpc/h,
periodic plane (the non-periodic super-box at this scale needs the chunked FFT-free ICs made
differentiable: next).

* **The long range is now the coarse L0 path** (`lightcone_big.py`'s production split): each window's
  core-owned 2LPT deposit is Gaussian-smoothed and Lagrange-restricted locally on a zero-padded grid,
  overlap-added into the global L0 grid, one symmetric periodic solve per step (its own adjoint), and
  every chunk prolongs a coarse window and takes the 4th-order gradient INSIDE its step. The fine
  per-step force (51 GB at this size) is never formed. Identical maths to the old global fine path:
  galaxy field / matter / gradient agree to `6.8e-6 / 6.5e-6 / 1.2e-5` rms (C = 64 reference).
* **Host memory mode** (`LH_HOST=1`, default): a chunk's backward wants one 19.7 GiB temporary, so the
  global fine fields, the per-group lightcone caches and everything above the model (likelihood FFTs,
  noise weights, data, optimizer vectors) live on the CPU backend; GPUs hold only chunk work, the coarse
  grids and, transiently, the IC FFT and its adjoint. Two OOMs on the way (the per-group caches left on
  the GPUs; ~15 GB of HMC-only diagnostics built before the anneal branch).
* **Cost at 2 x 2 x 0.5 Gpc/h: 53 s forward + 69 s gradient warm** (4 groups x 4 GPUs); ~2.2 min per
  L-BFGS iteration. Absolute gate: truth sigma_8 `0.8341` vs `0.8340`; lightcone matter skew `+23.6`.
* **Probe-measured shell Fisher at the Wiener start** (Rademacher, central differences, 12 gradients,
  33 min, cached): `734 / 76 / 29 / 6.4 / 0.57 / 0.003` for k < 0.025 / -0.058 / -0.133 / -0.305 /
  -0.701 / above. Smooth and monotone -- the 3-draw calibration estimate it replaces was not
  (`1.45e4, 55, 18, 4.1, ...` with sign-noisy response), and that estimate is the likely cause of the
  super-box chain's stall (full step collapsed to 1e-4 at the exact target).
* **The RES=128 taper-Fisher ratio does not transfer to a Gpc lightcone.** `fisher_taper.json` gives
  F_T/F_exact ~ 5e-4 at EVERY k at the coarsest stop -- correct for the 250 Mpc/h box it was measured
  in, where large-scale information is nonlinear (from the small scales the taper removes, sec 8). On a
  2 Gpc/h lightcone the large scales are linearly constrained and the coarse Gaussian keeps them
  (T = 0.98 at k = 0.008), so the tapered curvature there is ~F, not 5e-4 F. With the file ratio the
  first preconditioned step blew the lowest shell up to A = 7.9 (r = 0.01) -- and Armijo ACCEPTED it,
  because the same step collapsed the unconstrained high-k modes to the prior mean (U 1.34e8 -> 1.4e6).
  With `M = 1 + F(k) T_w(k)` (`LA_PRECOND=taper`, default for the anneal): first step lr = 1,
  r 0.62/0.45/0.09 -> 0.68/0.53/0.12, A = 0.91. The standing "fitted operator outside its data" rule, in
  a new place; the super-box HMC's sandwich mass used the same file ratio.
* Anneal (`LH_MODE=anneal`): sec 27's preconditioned L-BFGS (two-loop, Armijo from lr0 = 1, history
  carried across stops), Wiener CR start, the Gaussian multiscale taper walked coarse -> exact in 12
  stops over 60% of 90 iterations. Run `lc2gpc_anneal` (results below when complete).

**Anneal result (`lc2gpc_anneal`, stopped at iteration 71 of 90 to free the node for validation).**
Exact target reached at iteration 54 (stop 12). Initial-field shell correlation with the truth, whole
plane: `0.69 / 0.55 / 0.13 / 0.01` for k = 0.025-0.058 / -0.133 / -0.305 / -0.701 (Wiener CR start
0.62 / 0.45 / 0.09 / 0.00); amplitudes A = 0.94 / 0.74 / 0.29 / 0.12, all < 1 (MAP shrinkage of weakly
constrained modes; no large-scale inflation). The two lowest shells converged within ~15 iterations;
the exact-target phase moved U by only ~1e-3 relative, r flat. Structure: the MAP's positive peaks
coincide with the truth's inside the observed disk, its voids are shallow (a barrier tracer constrains
where peaks are, not how deep voids go), and it relaxes to zero outside R_obs.
`results/p_suite/lightcone_anneal_lc2gpc_anneal.png` (`lightcone_anneal_figure.py`).

### Probe-measured mass for both chunked samplers (2026-09-26, `probe_fisher.py`)

Both 12-hour chains were cancelled and rebuilt. The mosaic L = 40 chain (58855102) had run 2 h for 5
iterations: two dual-averaging proposals at 10-20x eps0 (dH 2.5e7, 1.8e7) wasted 47 min, and dH came out
quantised (-8.00, -44.00: float32 U at 3.4e7). Fixes, in `chunk_hmc_mosaic.py` and `lightcone_hmc_mosaic.py`:
* **Mass = 1 + sum_l w_l F_l(k) with THIS model's level Fishers**, by Gauss-Newton shell probes:
  v^T H_W v = (1/N) sum wH W |FFT(a Jv)|^2 is linear in the taper, so one central-difference J v
  (2 forwards) per shell gives all six levels -- 12 forwards, no gradients (16 s at the C = 64 mosaic,
  50 s at the C = 64 lightcone super-box). Cross-check where the old table is valid: in the 250 Mpc/h
  mosaic the coarsest level's share at the lowest shell is 3.7e-4, reproducing fisher_taper.json's ~5e-4.
* float64 accumulation of U and K; step exploration capped at 2x the largest accepted step.
* Validation runs (C = 64): mosaic 4/5 accepted, dH +0.01 ... -8.7, step doubling 0.02 -> 0.16 then a
  +324 reject at 0.32 (vs 2e7); lightcone super-box 4/4, sandwich symmetry 7e-6, 2K/N 1.0001, PCG
  residual 1.5e-6 at n = 20 (defaults now 20 / 50: slower than with the old mass).
Resubmitted: 58892693 (mosaic C = 256, L = 40, `mosaic_c256_L40_v2`) and 58892694 (lightcone, now the
NON-periodic super-box, C = 64, L = 40, block updates, `lcsb_c64_L40_v2`).

### Differentiable chunked FFT-free ICs in the inference model (2026-09-26, `fftfree_ic_chunked.py`, `LH_IC=fftfree`)

The production two-level split of `lightcone_big.py` rebuilt as a function of the noise with an adjoint:
pass1 (restricted noise per chunk) -> global coarse A_d, A_p -> pass2 (fine synthesis + prolonged coarse,
S2, restricted-S2 block, fine psi2 Poisson part) -> global coarse A_2 -> finish (psi2 coarse part, box
means removed). Per-chunk stages pmapped over groups of 4; global stages on the L0 coarse grid only; the
adjoint is the chain reversed with jax.vjp. No global fine field and no FFT anywhere. Periodic plane only.

Gate (`test_fftfree_ic_chunked.py`, C = 64, 4 x 4 chunks, same noise as the global FFT synthesis;
`results/fftfree_ic_chunked_gate.json`):
* delta_L: 1-r <= 1e-7 and |P_ff/P_fft - 1| <= 2e-4 for k < 0.7; 0.998 at 0.7-1.2; 0.80 above 1.2
  (the fits end at 0.65 k_Nyq by design, FFT_FREE_IC_RESULTS). psi1: 1-r <= 2e-5, P within 6e-4 to
  k = 1.2. psi2: 1-r 5e-4 - 9e-4 in the science band, P 0.985 in the lowest shell (S2 is a product: psi1's
  near-Nyquist deficit couples into every k; G11 says FFT-free 2LPT keeps 99.9% of the 2LPT correction
  after evolution). The real-space window rms (delta 9%, psi2 23%) is that near-Nyquist band -- a
  diagnostic, not the verdict.
* Adjoint vs central FD of <t, IC windows> (the IC map is exactly quadratic, so central FD is exact up to
  roundoff): 1.5e-5 at h = 0.1. End-to-end lightcone model: 3.9e-3 / 4.9e-3 at h = 0.03 / 0.01 against
  the FFT model's own 6.9e-4 / 4.2e-3 -- the same float32/nonlinear FD floor (both drift identically at
  h >= 0.06).
* **Memory: the autodiff transpose of the tuned fine synthesis needed 19-34 GiB of temporaries per
  C = 256 chunk** (block-banded gather + matmul along axis 0 and optimization-barrier transposes; per-slab
  checkpointing did not bound it -- 33.5 / 19.4 / 23.3 GiB at 1 / 4 / 18 slabs). The synthesis is linear,
  so `fine_linear` gives it an explicit custom_vjp: each VALID convolution's transpose is a VALID
  convolution of the cotangent zero-padded by 2J with reversed taps, the crop's a zero pad. Dot test
  2e-14 (float64), equal to the autodiff transpose to 1e-15; stage temp 25.6 -> 10.6 GiB.
* **Cost at 2 x 2 x 0.5 Gpc/h: 56 s forward + 58.5 s gradient warm -- 115 s, vs 122 s with the global
  FFT ICs.** First call compiles ~13.5 min (persistent cache).
Run: `lc2gpc_anneal_ff` (same recipe, noise, Fisher as `lc2gpc_anneal`).

### MAP at three scales, and a slab-sharded multi-node path (2026-09-26 .. 28)

**Single-node MAP anneals (FFT-free ICs, C = 256):** 1x1x0.5 Gpc/h, 90 its, 1 h 48 min (43 s/it):
r = 0.68/0.54/0.15/0.01. 2x2x0.5 Gpc/h, 90 its, 8 h 38 min (3.8 min/it): r = 0.70/0.55/0.14/0.01 -- matches
the FFT-IC anneal (0.69/0.55/0.13/0.01). Amplitudes creep up slowly once exact (A 4th shell 0.10 -> 0.13).

**Replicated host state does not scale.** 3x3x0.5 on one node peaked at 223-245 GB host RSS (OOM-killed once);
4x4x1 on 4 nodes would need 450-600 GB PER NODE (every rank held the whole box) -- more nodes do not help.

**Slab-sharded design (`shard.py`, `lightcone_map_sharded.py`, `build(frame=...)`):** each rank owns an x-slab
of whole chunk columns + a 105-cell halo (the reach of the FFT-free IC windows, E1 + HF); windows are cut
from the halo-extended noise (`pre`), deposits folded back onto owners (`post`, its exact adjoint: 2.8e-14);
the L0 coarse grids stay replicated and summed; above the model a slab -> pencil distributed FFT; noise
(truth, calibration, Wiener CR) block-keyed per chunk core so the mock is independent of the rank count.
The FFT-free IC algorithm is unchanged; `fftfree_ic_chunked.make(frame=...)` accumulates the noise gradient
on the extended slab for the caller to fold.
* Gates: 1 rank (slab = box, periodic halo) and 2 nodes: each rank's slab == the global model --
  delta_L identical, galaxy 1.1-1.3e-5, gradient 2.4-3.1e-5 (GPU scatter noise). Sharded driver's full
  objective gradient vs FD: 8.2e-4 at h = 3e-3 (1 rank).
* Memory: the gradient held three copies of every group's IC-window cotangents (~100 GB at 9 groups); now
  one, consumed in place by the IC adjoint. 3x3x0.5 on one node: peak 245 -> 183 GB; ~395 s per iteration.
* Multi-node traps fixed on the way: JAX's Slurm auto-detect gives one GPU per process (pass
  local_device_ids); jax.devices("cpu")[0] is rank 0's CPU (use local_devices(backend="cpu")); device_put
  into a PmapSharding is rejected multi-process (device_put_sharded); ascontiguousarray promotes 0-d
  (cross-rank scalar sums).
2-node gradient gate with block-keyed DATA noise too (the data noise was first seeded per rank, so the data
depended on the rank count): U0 = 4.00458944e6 on 1 rank AND on 2 nodes (identical to all printed digits);
adjoint 1436.21 vs 1435.63 (4e-4 on a cancelling directional derivative = the 1e-5 gradient noise).
Jobs: 3x3x0.5 sharded single node (59055795), 4x4x1 on 4 nodes smoke (59055796) -> production (59056620,
48 h, after the smoke), HMC fit 1x1x0.5 (59055803, LH_FISHER=fd).

### Where a sharded lightcone gradient spends its time, and a 2.4-2.8x speedup (2026-09-29, `profile_lc_grad.py`)

Profiled the 3 x 3 x 0.5 Gpc/h sharded MAP (36 chunks of 256 + 32, 9 pmap groups, one node) with guarded
section timers (`prof.py`, `LH_PROF=1`; inert otherwise). Warm: forward 164 s + gradient 241 s = 405 s,
the 387 s/it the run showed. About 215 s was GPU work; about 170 s was single-threaded host work: every IC
window went GPU -> host for the mean removal / psi2 finish / (4, L^3, 3) transposes and back (`f.icwin`
33 s + `icw.finish` 17 s per pass), the IC windows were regenerated four times per iteration
(`LH_RECOMPUTE`), the lightcone forward was re-run inside the gradient (57 s), and the window
cotangents were added on the host. The host-side window gathers themselves are NOT the cost (XLA:CPU
gather 0.04 s, scatter-add 0.36 s per group).

Three changes, each checked against the old path:
* **Device-resident mode** (`LH_DEVCACHE`, auto on >= 70 GiB GPUs with the FFT-free plane): IC windows,
  lightcone caches and window cotangents stay on the group's GPUs; the finish / mean removal / transposes
  and the adjoint's mean-correction are pmaps (`fftfree_ic_chunked.forward_dev` / `adjoint_dev`). Warm at
  3 x 3 x 0.5: **forward 164 -> 84 s, gradient 241 -> 87 s (2.4x)**, peak GPU 50 GB of 80. Against the host
  path at 1 x 1 x 0.5: g / m / gradient to 1.5e-5 / 8e-6 / 4e-5 max relative (float32 roundoff), delta_L
  identical. The 40 GB fallback is the old host mode, unchanged.
* **Illinois crossing root finder** (`LH_ROOT=illinois`): the 24-step bisection was ~70% of the lightcone
  forward (261 ms per call on 320^3 particles, 4.2 s per chunk over 16 steps). Regula falsi with the
  Illinois modification on the SAME f reaches the same float32 residual floor in 6 evaluations (90 ms;
  `bench_lc_select.py`); in the model g / m / gradient agree with bisection to 9e-6 / 8e-6 / 1.7e-5 rms
  relative. The implicit crossing adjoint does not depend on how the root was found.
  **Both together, measured warm at 3 x 3 x 0.5: forward 57 s + gradient 88 s = 146 s, against 405 s
  (2.8x)**; the lightcone forward kernel is 28 s of the 57 (54 s with bisection).
* **Driver** (`lightcone_map_sharded.py`): `LA_LS=fwd` -- Armijo trials cost a forward only, the adjoint
  runs once on the accepted step, and a rejected step is followed by the quadratic-interpolated one
  (clipped to [0.1, 0.5] lr) instead of halving; first step identical to the old path (U 387911.1 vs
  387911.4). A per-rank setup cache (`setup_r{rank}.npz`: winv, data spectra, truth spectrum and slab)
  lets a resumed run skip calibration / mock / response (297 s -> 45 s at 1 x 1 x 0.5, ~25 min at 3 x 3);
  sigma_8 is re-checked on the cached truth (the absolute-calibration rule applies to a cached mock too).

Defaults left as they were (`LA_LS=grad`, `LH_ROOT=bisect`) so the queued batch job's behaviour is
unchanged until approved; the device mode is automatic but the batch requests `-C gpu` (40 GB), where it
is off -- `-C "gpu&hbm80g"` is what makes the 2.4x available to it.

### The fast path under 40 GB: the halo ladder's adjoint was the memory, not the dynamics (2026-09-29, `memscan_lc.py`)

The device-resident mode needed 50 GB. Compile-time `memory_analysis()` of the per-chunk kernels (L = 320,
one GPU) located it: the chunk backward's 19.9 GiB temporary is almost all the PAINTING adjoint
(`paint_vjp` 18.7 GiB), not the reversible dynamics (`back_lc` 4.9 GiB) or the forward (7.6 GiB). The
painting is the halo-surrogate ladder -- a multigrid of 10 collapse levels, five on the 320^3 window and five
on the decimated 160^3 grid, with a shared smoothing prefix. Measured piece by piece: one full-resolution
level's adjoint 2.7 GiB, a decimated one 1.3 GiB, the prefix adjoint 2.2 GiB -- so the 18.7 was scheduling
and residual liveness, not any one level:
* the ladder PREFIX's residuals (every smoothing pass of every level) were held live across all ten level
  adjoints: `jax.checkpoint` on the prefix (recompute it in its own backward, `LH_PV_CKPRE`) takes the
  painting adjoint 17.4 -> 10.3 GiB;
* XLA overlapped the independent level deposits: an `optimization_barrier` chain (`LH_SERIAL_LEVELS`)
  runs one level at a time -- forward 7.6 -> 4.1 GiB, backward a further ~1-2 GiB;
* per-level FoG noise draws: 0.6 GiB, not worth it (kept off).
Plus the LITE device mode (`LH_DEVCACHE=lite`, auto on 40 GB GPUs): lightcone caches and cotangents stay on
the GPUs, but the IC windows are regenerated ON the GPUs at each use (pass2 + finish, ~0.5 s per group)
instead of stored -- the windows were 8.3 GB per GPU at 3 x 3.

**Measured at 3 x 3 x 0.5 Gpc/h on a 40 GB A100 node: peak 35.0 GB (profile) / 35.7 GB (the MAP driver),
forward 77 s + gradient 109 s = 186 s per iteration** (host mode on the same GPUs: 405 s; full mode on 80 GB:
146 s). The driver's setup reproduces the host-mode run exactly (sigma_8 0.8342, skew +22.95, the response
table, start U 302125552.4); lite vs full g / m / gradient 9e-6 / 8e-6 / 1.8e-5 rms relative (the float32
scatter-order floor). Both memory switches are pure scheduling / recomputation (no math change) and default
ON whenever a device mode is active. **Defaults, per the user (2026-09-29): `LH_DEVCACHE=auto`,
`LH_ROOT=illinois`, `LA_LS=fwd`** -- the queued jobs pick them up at start. The HMC-fit path (global frame,
no recompute, lite on 40 GB) passes the model's FD gradient check with them: rel 6.5e-3 (h = 1e-2) ->
8.3e-4 (h = 3e-3), lightcone mass exact. The multi-node (LH_DIST) device path is untested on a single node. A tempting further cut does NOT work: storing the crossing state only
for core-owned particles -- buffer particles' crossing epoch D_l scales delta_L in the ladder prefix, so
their crossing adjoint is nonzero.

**First anneal on the new defaults (1 x 1 x 0.5 Gpc/h, one 40 GB node, lite mode, 2026-09-29):** the full recipe
(FD Fisher, 90 its, 12 stops) in 67 min -- Fisher table 5 min after compile, 22 s per iteration (43 s for the
earlier run at this size), peak 25.5 GB. Final r = 0.74 / 0.53 / 0.13 / 0.01, A = 0.97 / 0.71 / 0.28 / 0.11 (A < 1
throughout); the earlier run (a different, non-block-keyed truth) ended at 0.68 / 0.54 / 0.15 / 0.01, and its final
frame looks the same (collapsed peaks on a smooth, unconstrained small-scale background). Movie:
`results/p_suite/anneal_six_panel_ms_msl_movie_lcmap_nch2_fast.mp4`. The sharded driver now saves the true
matter panel (`six_truth_dm`, and `m_slab` in the setup cache); `add_truth_dm.py` backfills older runs.

**Correction, same day (the user): that anneal did not converge -- it locked onto the sharpest peaks with no
small-scale structure -- and the cause was the RECIPE, not resolution.** The sharded driver's "anneal" (inherited
from `lightcone_hmc_mosaic.anneal`) was NOT the established lightcone MAP of PHASE_RESULTS sec 60
(`lightcone_anneal_collapse.py`). It had (1) no freeze, so every mode the data cannot constrain was free from
iteration 0 and MAP drove it to zero, leaving only the collapse tracer's peaks on a smooth background; (2) the
Gaussian multiscale weight schedule (the HMC warm-up kernel) in 12 stops instead of the tblur band (factor-6
smoothstep, k_max k_cap/8 -> k_cap = k_Nyq/4 in 25 stops over 60%, then -> 1.2 in 24); (3) the raw iterate
reported instead of the Rao-Blackwellised estimate; (4) unblurred galaxy panels. Same dx (1.953) as sec 60.
**`lightcone_map_sharded.py` now runs sec 60's loop by default (`LA_SCHED=tblur`; `msl` = the old):** tblur band,
sliding resampled freeze (modes above min(k_max, `LA_KPIN_CAP` = 0.6) held at x_WF + sqrt(g) xi, fresh xi every
stop, block-keyed), free modes started at the Wiener mean, mass 1 + F_start (the FD Fisher of the final objective
at the Wiener start), RB estimate reported and shown, galaxy panels blurred by the current band. The setup cache
carries x_WF and sqrt(g) (older caches: rerun with `LA_SETUP_CACHE=0`). First run (1 x 1 x 0.5, same mock):
RB start r = 0.76 / 0.65 / 0.28 / 0.02 (the previous loop ENDED at 0.74 / 0.53 / 0.13 / 0.01), and by iteration 10
the fitted dark matter is a full cosmic web and the band-blurred galaxy field tracks the data's
(`results/p_suite/anneal_six_panel_ms_msl_movie_lcmap_nch2_tblur_frame011.png`).

### The sec-60 loop finished on the 1 x 1 x 0.5 Gpc/h lightcone; cap/band 0.4 and the mass refresh; 4-hour chunks (2026-09-29/30)

**Judge on the OBSERVED REGION in narrow shells.** The driver's whole-box shells average the observed sphere with
the unobserved corners (28% at this size) and read r = 0.82 / 0.75 / 0.46 where the observed region, radially
apodised (the same window on both fields), reads 0.96 / 0.93-0.87 / 0.77-0.41. The driver now logs the ten narrow
shells 0.025 .. 0.70 every diagnostic iteration (`obs r ... | A ...`, `obs_r` / `obs_A` in `anneal.json`).

**The first tblur run used cap 0.6 / band 1.2 -- the periodic box's setting, wrong for the lightcone at
n_bar = 3e-4 (sec 61).** Signature, exactly sec 61's: above k = 0.4 amplitude without phase (r = 0.00-0.02 at
A = 0.66-0.87). The refreshed Fisher says why: F = 2.5 at 0.32-0.47 and 0.38 at 0.47-0.70 -- the data do not
constrain those modes. Intervention at iteration 76: `LA_KPIN_CAP = LA_KFINAL = 0.4` (now the driver default; the
restart re-pins everything above 0.4 to a fresh constrained draw) and the robust mass refresh
(`LA_MASS_REFRESH=0.3,0.6`, default; FD shell Fisher of the final objective at the current iterate, a non-positive
shell keeps its previous value, one-sided differences = 13 gradients). The start-measured mass was too small
EVERYWHERE: 2-3x at k > 0.3, up to 1000x at the largest scales (F = 4e4 against 85 at k ~ 0.008).
Final (130 its, the last 30 at the fixed band), observed-region r by narrow shell:

| k | 0.025-0.058 | -0.093 | -0.133 | -0.18 | -0.25 | -0.305 | -0.40 | > 0.40 |
|---|---|---|---|---|---|---|---|---|
| r | 0.96 | 0.93 | 0.87 | 0.77 | 0.59 | 0.41 | 0.23 | 0 (held: the Wiener mean) |
| A | 0.87 | 0.94 | 0.92 | 0.86 | 0.69 | 0.50 | 0.33 | 0.03 |

It plateaued by iteration 95. Movie: `results/p_suite/anneal_six_panel_ms_msl_movie_lcmap_nch2_tblur.mp4` (the
k_max label steps back from 0.75 to 0.40 at frame 76, the intervention).

**4-hour chunks instead of multi-day jobs.** The driver resumes BY ITSELF from its tag's state (no script logic):
state every iteration in two alternating generations, the counter committed by rank 0 only after every rank has
written (an allreduce barrier); setup, Fisher, refreshed mass, movie frames and history all persist; it stops
cleanly before `SLURM_JOB_END_TIME` (2.5 x the longest iteration + 3 min) and a completed run exits at once.
Tested at 1 x 1 x 0.5: a forced stop after 3 iterations, a bare relaunch resumed at 3, refreshed the mass, finished.
`slurm/lc_map_chunk_{1,4}node.sbatch` + `slurm/lc_chain.sh NODES TAG N [AFTER]`. The queued production jobs were
cut to 4 h in place (`scontrol update TimeLimit`, queue age kept) and three follow-up chunks chained behind each.
Two restart costs found by the test: (a) the FD probes divided by a numpy float64 scalar, promoting the whole
model to float64 -- a second full compile (~8 min) and slower probes; fixed (`.astype(DT)`, and `U_only` casts);
(b) the pmapped kernels MISS the persistent compile cache on every identical relaunch (~10 min per chunk).
Diagnostics (RB estimate, shells, frame) run every `LA_STRIDE` iterations (3 on large runs).

**The clean run (everything right from iteration 0; `lcmap_nch2_tblur04`, 100 its, 68 min) beats the intervened one
in every shell** -- the refresh at 30% matters while the band is still opening (whole-box r in 0.133-0.305 at
iteration 40: 0.41 against 0.30):

| k | 0.025-0.058 | -0.093 | -0.133 | -0.18 | -0.25 | -0.305 | -0.40 |
|---|---|---|---|---|---|---|---|
| Wiener mean (start) | 0.95 | 0.85 | 0.69 | 0.51 | 0.30 | 0.14 | 0.06 |
| clean run, final r | 0.97 | 0.94 | 0.88 | 0.79 | 0.63 | 0.45 | 0.27 |
| A | 0.87 | 0.91 | 0.88 | 0.81 | 0.67 | 0.50 | 0.31 |

(the start has r = A in every shell, the tower property of a posterior mean.) Movie:
`results/p_suite/anneal_six_panel_ms_msl_movie_lcmap_nch2_tblur04.mp4`. Its first ten iterations reproduce the
earlier run's objective to the printed digit, so none of the speed / chunking changes moved the optimisation path.

**Compile cache fixed.** JAX 0.9 builds `pmap` on `shard_map`, and an UNNAMED pmap axis is written into the module
as `<axis 0x7f...>` -- a memory address -- so the persistent-cache key changed on every launch. With
`axis_name="gpu"` on every pmap a warm relaunch's first forward + gradient take 60 + 101 s instead of 223 + 426 s,
and the driver reaches its first iteration in 266 s instead of 709 s. Start Fisher and refresh use one-sided
differences (7 and 13 gradients).

### The IC prior must be centred on a DRAW, not on zero: the vanishing disk and the missing small scales (2026-09-30)

User report on the clean run: outside a disk the field reverts to zero, and the smallest scales look wrong. Measured
on the actual iterate (the field the forward model evolves), band power / the prior's, 1 x 1 x 0.5 run:
inside the observed sphere 0.74 / 0.78 / 0.50 / 0.13 at k < 0.058 / 0.058-0.133 / 0.133-0.25 / 0.25-0.40, then 1.00
above 0.4 (the held draw); OUTSIDE 0.12 / 0.04 / 0.01 / 0.00. The forward model and the data are fine (outside the
sphere the likelihood weight is zero, by construction). The cause is the prior: 0.5 |x|^2 pulls every free mode the
data do not hold to ZERO -- the whole unobserved region below the freeze scale, and a deep notch at 0.13-0.4 inside,
next to full-power held modes. The movie made it look worse by showing the RB mean in the IC panel while the DM and
galaxy panels came from the realisation.

**Fix (`LA_PRIOR=cr`, now the default; `LA_FREEZE=none` with it): 0.5 |x - xi|^2, xi one fixed prior draw** -- the
optimisation form of a constrained realisation (Hoffman-Ribak). Where the likelihood is silent the minimiser is the
draw itself (full prior power, structure that varies freely); any departure from the draw costs prior, a phase
rotation included (the zero-centred prior lets a phase rotation through free -- sec 54's peak planting). The band
anneal then acts on the likelihood alone. Start: x_WF + g xi (the linear minimiser). Hessian unchanged (1 + F).

Three arms, 500 x 500 x 250 Mpc/h, same mock, 100 its (realisation band amplitude; k < 0.058 ... 0.305-0.40):

| arm | A outside the footprint | A inside | r inside |
|---|---|---|---|
| zero-centred + freeze (sec 60/61) | 0.79 0.54 0.31 0.17 0.11 0.11 0.26 | 0.79 0.89 0.86 0.79 0.66 0.50 0.35 | 0.96 0.92 0.87 0.78 0.62 0.45 0.24 |
| draw-centred, no freeze | 1.01 0.92 0.98 1.06 0.99 0.98 0.98 | 0.94 1.06 1.01 0.96 0.94 0.94 0.96 | 0.88 0.87 0.78 0.61 0.36 0.17 0.04 |
| draw-centred + freeze | 1.15 0.99 0.92 1.05 0.99 0.98 0.98 | 0.87 1.07 1.04 0.98 0.96 0.95 0.96 | 0.86 0.87 0.79 0.62 0.36 0.17 0.04 |

The draw-centred realisation has r = r_mean^2 in every shell (0.96^2 = 0.92 / 0.92^2 = 0.85 / 0.87^2 = 0.76 /
0.61 / 0.38 / 0.20) -- EXACTLY what a posterior sample has (the tower property: r_mean = A_mean, and a sample's
correlation is r_mean * A_mean). So the zero-centred numbers were a shrunken mean, not a field; the draw-centred run
is a posterior-like realisation of the same posterior. The freeze adds nothing under the centred prior; no peak
planting in any arm (IC excess kurtosis 0.00). Caveat: `x - g xi` is NOT a calibrated mean here (A up to 1.17 at the
lowest shell -- g from the window-diluted response); average realisations over draws for a mean.

At 1 x 1 x 0.5 Gpc/h (`lcmap_nch2_cr`, 100 its, 68 min): the realisation's A = 1.05 / 1.02 / 0.98 / 0.95 / 0.93 /
0.93 / 0.96 inside the footprint and 1.05-0.99 OUTSIDE it (was 0.12 .. 0.00), r = 0.92 / 0.88 / 0.78 / 0.63 / 0.39 /
0.18 / 0.06 (k to 0.40; r_mean^2 of the clean zero-centred run: 0.94 / 0.88 / 0.77 / 0.62 / 0.40 / 0.20 / 0.07),
IC excess kurtosis -0.01. No disk; the fitted IC, dark matter and galaxies are one realisation, and the IC panel is
blurred exactly as the truth's (2 Mpc/h, both in units of the truth's sigma). Movie:
`results/p_suite/anneal_six_panel_ms_msl_movie_lcmap_nch2_cr.mp4`.

### Unconstrained modes must VARY, not sit at the first draw; FoG in the movie (2026-09-30, continued)

User: "the unobserved modes and regions should be allowed to vary freely, not fixed to zero or frozen at the first
guess". The draw-centred prior with ONE xi freezes them at the first guess. `LA_XI_RESAMPLE=stop` (default) redraws
the centre at every schedule stop (`LA_PCN_RHO`, 0 = fresh) and moves the iterate by the new draw where the data are
silent. Three versions, 1 x 1 x 0.5:
* k-diagonal shift g (xi' - xi): the unobserved region took only g of each draw (g is the super-box average, small
  at low k) -- realisation A outside 0.50-0.70 at k < 0.13. Wrong.
* window-aware shift (full new draw outside the footprint, g-shift inside; sec 61.5's LA_HELD_WINDOW idea): A outside
  1.00-1.08 at every k -- but from iteration ~43 (band past k ~ 0.3) the fit PLANTED PEAKS again: IC excess kurtosis
  0.05 -> +42, power 1.1-1.4x at 0.06-0.25 inside (`lcmap_nch2_cr_rsd`; the fixed-draw run ended at -0.01). Leading
  cause (not yet isolated): the g-shift jolts the data-constrained modes inside the footprint at every stop and the
  optimiser rebuilds the fit with peaks in the weak 0.3-0.4 band.
* running (`lcmap_nch2_cr_rsd2`): inside the footprint only the modes ABOVE the current band are redrawn; in-band ones
  are not shifted (their prior centre moves; they relax toward it as far as the data allow).

**RSD in the movie.** The galaxy panels are now the redshift-space field at the native cell, unblurred
(`LA_FRAME_GAL=native`, default; target = the clean true field via the renderer's `SIX_SET='GAL_TARGET = "truth"'`).
Fingers of God point at the central observer, measured: radial/tangential gradient power 0.56 (true galaxies),
0.54 (fitted), 0.99 (real-space dark matter, the control).

**Multi-node fix, checked on one node** (2 processes x 2 GPUs, `LH_NDEV`/`LH_COORD`): the 4-node smoke 59055796
crashed re-sharding pmap outputs (under jax.distributed they are not PmapSharding); `sh` now tests the device set.
1 vs 2 ranks: U0 agree to 1e-8, adjoint to 7e-5, FD 1.2e-4 / 2.8e-4. The 1-hour 4-node test (59106231) had been
misconfigured (C = 64 slab thinner than the 105-cell halo); resubmitted at C = 128 (59131570). All MAP jobs are
HELD pending the prior-redraw fix.

**Mode-wise variance kicks (user's design, `lcmap_nch2_pcn`, running).** Instead of redrawing, the prior centre takes
a small pCN step at every stop, xi <- rho xi + sqrt(1 - rho^2) xi' (`LA_PCN_RHO` = 0.9: ~0.44 sigma per stop,
decorrelated over the ~49 stops, prior variance preserved), and the iterate is kicked by g_k (xi' - xi) with
g_k = 1 / (1 + F_k), the posterior-variance fraction from the MEASURED (start / refreshed) likelihood Fisher
(`LA_XI_KICK=fisher`, default): constrained modes barely move, unconstrained ones follow the offset, partially
constrained ones in proportion; outside the footprint the whole offset (F = 0 there). It replaces the Wiener
filter's window-diluted g, the leading suspect for the planting. Kicks happen at stops (objective recomputed there
anyway): no extra gradients. Reference for "varies freely": the periodic HMC chain cXMgm (MULTISCALE_RESULTS sec 8.4)
-- a sampler, whose fresh momenta do this naturally.

**The mode-wise kicks work once the refresh's Fisher is extrapolated correctly (`lcmap_nch2_pcn`, 100 its, 84 min on
40 GB GPUs).** First attempt: kurtosis spikes (+23) right after the first refresh -- the bug was the refresh itself:
probes stop at the cap (k <= 0.4) and a log-log interpolation CLAMPED F = 2.6 for every higher k (truth 0.5 at
0.3-0.7, 0.002 above): mass 3.6 on every small-scale mode, so with the pCN kicks the small-scale iterate lagged its
moving prior centre by Delta xi (1 - 1/3.6) every stop and the optimiser lurched. Now the refresh falls back to the
start Fisher's own shells above its range (this also fixes the preconditioner of every earlier refreshed run, where
it only slowed the small scales). Also: the constrained-realisation START is window-aware (the draw itself outside
the footprint; the box-averaged g left it at 0.53-0.69). Result: excess kurtosis within +-0.02 at EVERY iteration;
final realisation r = 0.95 / 0.92 / 0.85 / 0.72 / 0.49 / 0.24 / 0.08 (k to 0.40), A = 0.97 / 0.95 / 0.89 / 0.85 /
0.80 / 0.81 / 0.89 inside and 0.98-1.05 outside. Movie (native-resolution redshift-space galaxy panels, truth
target): `results/p_suite/anneal_six_panel_ms_msl_movie_lcmap_nch2_pcn.mp4`.

### A DESI DR1-like footprint on a 2 x 2 x 0.25 Gpc/h slab: MAP on 1 and 2 nodes, HMC (2026-09-30 .. 10-01)

Operational summary of everything in this and the preceding lightcone sections: `LIGHTCONE_MAP_RUNBOOK.md`.

**Footprint** (`make_desi_nbar.py`, `LH_NBAR_MAP`): n_bar(x) = sum_t n_t(R) C_t(pix)/C_ref over BGS_BRIGHT-21.5 + LRG,
ATLAS's angular maps (nside 512 RING, equatorial) and DR1 clustering-catalog n(R) (Planck18 comoving Mpc/h), on the
driver's cell grid with the slab in the equatorial plane. 1024 x 1024 x 128 cells, footprint 54%, median n_bar
3.06e-4 (h/Mpc)^3. The driver uses mask = n_bar > 0 and sigma^2 = gbar(r) / (n_bar dx^3) voxel by voxel; the
footprint weight for the kicks / start / diagnostics is the mask smoothed over 25 Mpc/h on the halo-extended slab.
Start Fisher on this footprint: the lowest shell came out NEGATIVE (F = -62; the Wiener start is locally
non-convex at low density) -- clipping it would put mass ~1 where the curvature is largest, so a non-positive
shell below the last positive one is now dropped and interpolated, one above it kept at ~0.

**MAP, one node** (80 GB, full device mode, tag `lcmap_desi_slab`, 100 its, the current defaults) and **MAP, two
nodes / 8 GPUs** (job 59148932, 40 GB GPUs, lite mode, `slurm/lc_map_desi_2node.sbatch`, tag `lcmap_desi_slab_2n`,
100 its in 3.3 h at 60-140 s/it): U at iteration 0 = 12707.1 on both (block-keyed noise: rank-count independent),
final shells equal to two digits. Final realisation inside the footprint, k 0.025-0.058 / -0.093 / -0.133 / -0.18 /
-0.25 / -0.305 / -0.40:

| | | | | | | | |
|---|---|---|---|---|---|---|---|
| start r (Wiener CR) | 0.59 | 0.61 | 0.42 | 0.24 | 0.08 | 0.02 | 0.00 |
| final r | 0.90 | 0.86 | 0.77 | 0.62 | 0.38 | 0.18 | 0.05 |
| final A inside | 0.96 | 0.94 | 0.89 | 0.84 | 0.80 | 0.82 | 0.89 |
| final A outside | 0.96 | 1.02 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |

IC excess kurtosis within +-0.01 at every iteration; r plateaued by ~iteration 60 below k = 0.25. Outputs:
`results/p_suite/lc_convergence_lcmap_desi_slab{,_2n}.png`, `anneal_six_panel_ms_msl_movie_lcmap_desi_slab{,_2n}.mp4`,
and with the footprint outlined in every panel `..._lcmap_desi_slab_2n_footprint.mp4` (renderer `SIX_CONTOUR`).
In the unobserved wedges and the ~200 Mpc/h disk around the observer the fit carries a free, full-amplitude web
that does not match the target -- the intended behaviour.

**Multi-node tests in the same batch window**: 4-node production shape (C = 256, 8 x 8 x 2, job 59131570) setup +
one iteration and a clean wall-clock stop; the 4-node 3 x 3 chain chunk (59056620) stopped cleanly at it 21.
One failure: chunk 59116498 was killed by Slurm inside a mass refresh it began with 2300 s left (11 probe shells x
~225 s) -- the guard now adds the refresh's cost when one is due next (no data lost: the next chunk resumed at 27).

**HMC on the slab** (`LA_MODE=hmc`, tag `lchmc_desi_slab`): zero-centred prior, Wiener CR inside / draw outside,
Gaussian multiscale warm-up over 50 accepts, taper-matched mass from 11 probe-measured level-Fisher shells
(F_l from 6e5 at k ~ 0.004 down smoothly; the coarsest level reads a ~6 floor above k ~ 0.5), L = 20. ~27 min
per trajectory on one 80 GB node (~75 s per gradient). Dual averaging from eps 0.01 overshot to 0.144 (dH +71)
and then oscillated: accepted at 0.04 (dH -2..-15), rejected at 0.068-0.075 (dH +60..+82) -- every other trajectory
lost. `LA_HMC_EPS_MAX = 0.05` (default) caps it. 10 trajectories / 7 accepts as of 2026-10-01; realisation r
inside rose 0.59 -> 0.75 in the lowest shell, kurtosis +0.01, A outside 0.95-1.00. Continued as 2-node chunks
(`slurm/lc_hmc_desi_2node.sbatch` splits the 1-rank state into rank halves; the 2-rank resume was smoke-tested on
one node with 2 x 2 GPUs: resumed at trajectory 10, accepted, dH -0.04).
