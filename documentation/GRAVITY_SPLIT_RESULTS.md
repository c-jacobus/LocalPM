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

### First fit to REAL data: DESI DR1 BGS_BRIGHT-21.5 on the 2 x 2 x 0.25 Gpc/h equatorial slab (2026-10-01)

Operational record: `LIGHTCONE_MAP_RUNBOOK.md` sec 5b. Tag `lcmap_desi_bgs_real`, one 80 GB node, 75 of 100 iterations
(stopped by the wall clock; resumable).

**Data** (`investigations/make_desi_bgs_data.py`, ATLAS `cg_wiener` machinery): BGS_BRIGHT-21.5 clustering catalogs,
both caps, WEIGHT, OBSERVED redshifts (redshift space), Planck18 comoving Mpc/h, equatorial axes, observer at the slab
centre; CIC deposit (galaxies whose cloud would wrap through the thin slab are dropped first); N_ran = ATLAS's cached
separable selection; alpha over the footprint; lambda = alpha N_ran; kappa = sum w^2 / sum w = 1.376. Outputs
`desi_bgs_slab2x2x025_{nbar,data}.npy` = lambda / (kappa dx^3) and N_g / lambda. 126,844 galaxies in the slab, R =
293-1083 Mpc/h, footprint 43% of the slab, median n_eff 2.3e-4. Driver: `LH_DATA` (+ `LH_NBAR_MAP`); the data enter in
model units d = gbar(r)(1 + delta_g); the mock machinery still runs on a prior draw for the model's own absolute checks
(sigma_8 0.8332 vs 0.8339, matter skew +22.8), and the fit is judged by `data r / A` (model galaxies vs DESI, narrow
shells, footprint-apodised).

**Absolute check on the data** (data band power against the model's own mock in the same footprint), resolved by a
direct noise measurement: at k = 0.7-1.4 the data's power is kappa-Poisson x CIC window to 3-9% -- the noise model is
right (the likelihood's white noise is ~15% high at k ~ 0.4 because the data's CIC deposit filters its noise:
conservative). At k < 0.06 the data are 6.5x their noise against 9.4x for the model's mock: **b_BGS ~ 0.83 b_tracer**.

**Result** (iteration 75; model galaxies vs the DESI data inside the footprint):

| k | 0.025-0.058 | -0.093 | -0.133 | -0.18 | -0.25 | -0.305 | -0.40 |
|---|---|---|---|---|---|---|---|
| r | 0.93 | 0.95 | 0.94 | 0.92 | 0.89 | 0.85 | 0.78 |
| sqrt(P_model / P_data) | 0.98 | 0.96 | 0.93 | 0.90 | 0.86 | 0.81 | 0.74 |

Pixel correlation of the smoothed slabs inside the footprint: r = 0.92 at 20 Mpc/h, 0.89 at 8, 0.79 at 3. IC excess
kurtosis 0.00 and IC amplitude outside the footprint 1.00 at every iteration. Figures:
`results/desi_bgs_vs_model_lcmap_desi_bgs_real{,_s3,_s20}.png`, `results/lc_convergence_lcmap_desi_bgs_real.png`;
movies `hyppm_movies/anneal_six_panel_ms_msl_movie_lcmap_desi_bgs_real{,_native}.mp4` (truth panels greyed).

**How to read it -- three cautions, each measured:**
* data-space r is NOT bounded by the truth's sqrt(S/(S+N)) (that bounds the true field, not an estimate fitted to
  the data); it cannot by itself detect noise-fitting. The proper test (residual chi^2 per dof by k band) is not
  yet run.
* FoG: the model fit has them at native resolution (radial/tangential gradient power 0.50; the mock's clean truth
  0.43); 8 Mpc/h smoothing erases them (1.03). The DESI data at n_bar ~ 2e-4 read 0.88 natively (the mock's noisy data
  0.94): Poisson dots dominate a 10 Mpc/h slab. Show galaxy panels at native resolution when FoG are the point.
* Real shortfalls: the bias mismatch above is absorbed by lowering the IC amplitude inside the footprint (A ~ 0.8 at
  k < 0.06 vs a prior draw), which also lowers the collapse tracer's ABUNDANCE -- the fit's mean galaxy density in
  the footprint is 0.72 against the data's 0.93 (the mock fit: 0.82 vs 0.91). Both point at the same missing piece:
  a free linear-bias / abundance nuisance (or a tracer recalibrated to BGS). The 60% mass refresh was skipped by a
  resume bug (now fixed); the data's distances are Planck18 against the model's own cosmology.

**Bugs found and fixed on the way:** results/ flattening broke 130 readers of `results/<subdir>/` JSON (names
restored, readers repointed); the wall-clock guard counted a refresh iteration as an ordinary one (stopped a chunk
with 106 min left -- refresh time is now measured and budgeted separately); the setup cache saved `m_slab=None` as an
object array (now an empty array); a resume exactly at a refresh iteration dropped that refresh (now keyed on the
last measured refresh's iteration).

### Speed audit of the forward model, and a per-kernel profile of one chunk (2026-10-07)

Measurement only: no production code changed. Record `results/lc_chunk_kernel_profile.json`; scripts
`investigations/bench_lc_{chunk_components,pm_kernels,scatter_layout,scan_padding,chunk_nopad}.py`. One A100-80GB,
float32, warm; `make_lc_chunk` with `LH_NP=16`, ladder tracer unless noted, ICs a periodic C^3 FFT 2LPT field windowed
to L (timings do not depend on where the ICs came from).

**The global coarse solve is not a cost (the audit's first question).** The long range is sourced by the analytic
2LPT density, so the L0 multigrid (2 V-cycles + 2 defect-correction sweeps, h = 7.8 Mpc/h, one solve per step epoch,
its own adjoint) runs once per forward, outside the dynamics. From the 2026-09-29 sharded profile (3 x 3 x 0.5,
`prof6_dev.log`, `mem6_lite.log`): `f.solve` and `b.solve` are 0.1-0.2 s each in an iteration of 146-186 s, ~0.1%.
Making it local would save nothing. What the long-range channel does cost is the 16 per-epoch 2LPT deposits
(`f.lp` 6.5 s, `b.lp` 6-8 s) and the per-step window prolongation (3 ms per step per chunk, below).

**One chunk, C = 128, B = 32 (L = 192, the DESI-slab shape), production code:**

| | ms |
|---|---|
| chunk forward | 848 |
| -- dynamics + lightcone crossing (16 steps) | 731 |
| ---- per step: TSC scatter / short-range Gaussian sum / TSC gather (3 ch) / long-range window | 9.5 / 7.0 / 8.8-11.8 / 3.0 |
| ---- crossing root finder (estimated: dynamics minus 16 steps) | ~260 |
| -- painting, ladder (HEFT `channels` mode: 173) | 102-117 |
| chunk backward | 1200 |
| -- reversible dynamics adjoint (`back_lc`) | 1130 (16 x ~70) |
| ---- per step `acc` VJP: force recompute 27 + gather VJP 31 (its three channel scatters 22) + rest | 62 |
| -- painting VJP, ladder | ~60-110 |

Particle-mesh interpolation (scatter + gather and their VJPs) is ~55-60% of the chunk; the short-range convolutions
~15%; the crossing ~13%; painting ~8%. One crossing evaluation costs 10.9 ms although its distance part is 0.4 ms and
its `jnp.interp` over the 6000-entry r(D) table 3.0 ms: the two do not fuse well. In this test 14 of the 16
brackets had no crossing particle, yet every bracket runs the full root finder.

**Found: the scan-chunk padding is an atomic hot spot.** `ch = min(n, 2**21)` pads n = 7,077,888 particles to
8,388,608 (18.5%); the padded rows sit at position 0 with weight 0, and their 27 atomic adds each pile onto the same
cells. With a chunk that divides n (n/4): scatter **10.3 -> 2.9 ms**, gather 8.7 -> 7.6 ms; whole chunk **forward
848 -> 686 ms, backward 1200 -> 817 ms (1.36x)**, painting 117 -> 45 ms; gradient and galaxy field equal to
1.4e-5 / 3.1e-6 max relative (float32 summation order). At C = 256 (L = 320) the padding is 2.4% and the gain only
~3% (forward 3098 -> 3007, backward 3825 -> 3659 ms). Every `scatter_multi_scan` / `gather_multi` caller with
`min(n, 2**21)` is affected (dynamics, painting, the 2LPT long-range deposits). APPLIED: next section.

**Standalone kernel alternatives at L = 192 (the interleaved gather is now applied: next section):**
* interleaved force mesh (L^3, 3): gather 8.8 -> 5.2 ms; the gather VJP's 3-channel mesh scatter 22.4 -> 10.1 ms
  (one atomic per tap instead of three). Exact up to summation order.
* projected, not measured in the model: caching each step's per-particle acceleration in the forward (1.36 GB per
  chunk at L = 192, 6.3 GB at L = 320) removes the backward's force recompute and makes the trajectory
  reconstruction exact; skipping crossing-free brackets and a per-bracket cubic r(D) would take the crossing from
  ~260 to ~30 ms; a shared-stencil 5-channel scatter would take HEFT painting from 20 scatters to 4. Together with
  the padding fix: ~2-2.5x on the chunk kernels at C = 128.
* ladder painting weights exceed 1e-6 of their maximum on only 14-19% of particles (1e-3: 2-7%): a fixed-capacity
  compaction would cut the ladder's scatters; lower priority now that HEFT is the default tracer.
* FFT-free IC windows (from the code, not benchmarked): each chunk synthesises from a noise window of C + 2(E1 + HF)
  = C + 210 cells (338^3 at C = 128: 5.4x the chunk window, 18x the core), set by `RH = 64` (the S2 restriction
  halo, E1 = RH + 12). A two-level coif3 restriction should reach ~26 fine cells; an RH sweep, or synthesising the
  linear fields per core and assembling windows from neighbours, is the IC lever.

**Failures and non-results (do not retry without a new reason):**
* **Sorting particles by cell makes the scatter SLOWER** (9.6 -> 15.2-18.1 ms; neighbouring particles then hit the
  same addresses back to back) and leaves the gather unchanged.
* **An interleaved (L^3, 4) layout is worse**, not better: 3-channel scatter 29.9 ms against 22.4 for three separate
  scatters and 10.1 for (L^3, 3); gather 6.5 vs 5.2 ms. The padded fourth channel does not buy alignment here.
* **CIC is not a speed lever as measured**: a naive CIC scatter took 12.2-12.5 ms against TSC's 8.7-9.6 ms, both
  WITH the 2^21 padding, so the comparison is confounded; CIC gathers were faster (3.1-5.1 ms). Its case remains
  accuracy (the chunk code's TSC window is the known high-k loss, sec "Chunking control") and the CIC-only rule.
* **Per-term timings of the short-range Gaussian sum are not interpretable**: single terms measured 1.0-5.9 ms in no
  consistent order and sum to 17.6 ms against the fused 7.0 ms; whether cropping each term to its own halo helps
  was not resolved. Coarsening the three widest terms (35-57 taps, sigma 7.9-13.3 Mpc/h) remains untested.
* The crossing-cost and backward-cache numbers above are projections from standalone kernels; only the padding fix
  was measured end to end.

### Speed changes applied (2026-10-07): 1.9x per C = 128 chunk, accuracy unchanged to float32 roundoff

Three changes from the audit above, all exact up to float32 summation order, now in the code (no switch, always on):
1. **Scan chunks without a padding hot spot** (`paint_gather._chunk_step`, every `gather_multi` / `scatter_multi_scan`
   forward and VJP): rows per chunk = ceil(n / ceil(n / chunk)), so fewer padded rows than chunks instead of up to
   18.5% of n piled on position 0.
2. **Interleaved 3-channel force gather** (`paint_gather.IL_CHANNELS = 3`): the gather reads, and its VJP
   scatter-adds into, a (res^3, 3) copy of the mesh -- one transaction per tap for all three components. Other channel
   counts keep the planar loop ((res^3, 4) measured worse).
3. **Lightcone crossing** (`lightcone_hmc_mosaic.make_lc_chunk.select`): a bracket with no crossing particle skips the
   root finder (`lax.cond`, per device -- nothing is written there anyway); r(D) is read from a short contiguous
   slice of the SAME (Dt, rt) table around the bracket (same knots, same `jnp.interp` arithmetic; the binary search
   runs over the slice instead of 6000 entries); the bracket-end radius is one scalar lookup instead of one per
   particle. The crossing adjoint (`rprime`) is unchanged.
Plus one bug fix found while gating on a one-GPU node: `build`'s `sh()` treated any one-device array as "already on
the group's GPUs", so with `LH_NDEV=1` host/CPU arrays reached the GPU pmaps unplaced ("incompatible devices"). It now
compares the device SET with the group's GPUs -- identical behaviour for 4-GPU groups.

**Speed, same node, old and new code back to back** (`bench_lc_chunk_nopad.py`; the old code is a scratch copy of
`hyppm` with only these edits reverted; one A100-80GB, ladder tracer, observer 150 Mpc/h off the window so 2 of 16
brackets hold crossings):

| one chunk | forward old -> new | backward old -> new | forward + backward |
|---|---|---|---|
| C = 128 (+32), L = 192 | 853 -> 362-400 ms | 1203 -> 719-723 ms | **2056 -> ~1100 ms (1.87x)** |
| C = 256 (+32), L = 320 | 3065 -> 1645-1668 ms | 3828 -> 3249-3254 ms | **6893 -> ~4910 ms (1.40x)** |

Whole 2 x 2 x 1 mosaic of C = 128 chunks (`gate_lc_speed_equivalence.py`, 4 GPUs, FFT-free ICs, full device mode,
warm; includes ICs, long range and assembly, which these changes do not touch):

| tracer | forward old -> new | gradient old -> new |
|---|---|---|
| ladder (code default) | 1.69 -> 1.22 s | 2.80 -> 2.44 s |
| S3 split, 10-channel basis + matter (the queued DESI HMC chain's configuration) | 4.10 -> 3.19 s | 3.07 -> 2.61 s |
| HEFT, channels mode (default for new work) | 2.48 -> 1.91 s | 2.77 -> 2.36 s |

The gain is largest at C = 128 (the DESI-slab chunk), where the padding was 18.5%; at C = 256 it was 2.4%, and the
backward gains only from the interleaved gather VJP. A production chunk sees crossings in more brackets than this
benchmark (the slab's 250 Mpc/h chunks span 1-3), so its forward saving from item 3 is somewhat smaller.

**Accuracy: unchanged.** Every comparison is against the code before the change on identical inputs, k-resolved over
the whole periodic plane (`results/gate_lc_speed_equivalence_{ladder,s3,heft}.json`), with the NOISE FLOOR measured
first by re-running the unchanged code (`_ladder_noisefloor.json`: the atomic deposits are not bit-reproducible):

| | noise floor (old vs old) | ladder new vs old | S3 new vs old | HEFT new vs old |
|---|---|---|---|---|
| galaxy field: max rel / max abs(P-1) / max 1-r | 1.5e-5 / 4e-8 / 5e-11 | 1.2e-5 / 7e-8 / 5e-11 | 1.3e-5 / 4e-8 / 6e-11 | 1.2e-5 / 1e-7 / 9e-11 |
| lightcone matter | 3.9e-6 / 7e-8 / 4e-11 | 3.6e-6 / 8e-8 / 4e-11 | 5.3e-6 / 3e-7 / 4e-11 | 4.8e-6 / 2e-7 / 4e-11 |
| noise gradient | 1.1e-4 / 1.4e-5 / 1e-9 | 5.4e-5 / 9e-7 / 1e-9 | 7.3e-5 / 1e-6 / 2e-9 | 7.1e-5 / 2e-6 / 8e-9 |

(k shells 0.006-1.61 h/Mpc.) Every difference sits at or below the run-to-run floor of the unchanged code. Per chunk
(both sizes, same node): gradient wrt psi_1 1.8e-5 / 3.3e-5 and galaxy field 3.3e-6 max relative.
* `tests/test_r_paint_fused.py`: 13/13 pass -- including R4/R5 (the 3-channel gather and both VJPs against DISCO-DJ's
  own gather, i.e. the interleaved path), R6 (chunk-size invariance) and R10 (the scan scatter).
* Directional finite-difference check of the full lightcone model (`lightcone_hmc_mosaic.py check 128 32`, NCH = 2,
  FFT-free ICs, one GPU with `LH_NDEV=1`): rel 6.0e-2 / 3.9e-4 / 3.6e-4 at h = 1e-2 / 3e-3 / 1e-3 -- converging to the
  float32 floor (the record before the change: 8.3e-4 at h = 3e-3). Galaxy mean / std 1.0231 / 6.3645 and the adjoint
  -1.9805e4 equal the 4-GPU run (-1.9803e4): the one-GPU path now agrees with the four-GPU one.

**Consequences for running jobs.** Code-only, no new environment variable; the queued DESI HMC chunks
(`hyppm-hmc-bgshod`) pick it up at their next start: first launch recompiles (persistent-cache miss), the chain's
U changes at float32 roundoff only. Not yet done from the audit: caching per-step forces for the backward, shared-
stencil multi-channel painting deposits, coarsening the widest short-range terms, the IC window size (RH).

### 1 Gpc/h chunks (C = 512, L = 576): speed, and making the S3 chunk fit one 80 GB GPU (2026-10-07)

One chunk of 512^3 core cells + 32 buffer (191M particles), one A100-80GB, `XLA_PYTHON_CLIENT_ALLOCATOR=platform`.
Scripts: `bench_lc_chunk_nopad.py`, `memscan_lc_tracer.py` (compile-time `memory_analysis`, nothing allocated),
`proto_s3_paint_scan.py`.

**The applied speed changes (previous section) at this size**, old vs new code on the same node:

| tracer | forward old -> new | backward old -> new |
|---|---|---|
| ladder, 10 levels | 18.5 -> 11.0 s | does not fit either way (one 64 GiB temporary) |
| HEFT, channels | 19.5 -> 12.0 s | 22.1 -> 18.8 s (fits: 36 GiB temp + 15 args + 5 out); gradient equal to 6.6e-5 |

The padding fix is worth little here (0.96% padding at n = 576^3); the forward gain is the crossing and the gather.

**Memory, S3 tracer** (`LH_TRACER_BASIS=10 LH_TRACER_MATTER=1 LH_TRACER_SPLIT=1`, the DESI HMC configuration; compile-
time GiB, temp / args / out):

| | production | scan prototype |
|---|---|---|
| painting forward | 47.9 / 6.4 / 15.0 | 22.4 / 6.4 / 15.0 |
| painting VJP | 169.8 / 7.1 / 5.7 | 54.2 (no in-place) |
| **chunk forward** | **48.0 / 8.0 / 26.3 = 82.3 (does not fit)** | **23.7 / 8.0 / 26.3 = 58.1** |
| **chunk backward** | **176.1 / 13.0 / 5.2 = 194.3** | **53.2 / 13.0 / 5.2 = 71.4** |

Where the S3 adjoint's memory went (one full-resolution level, L = 576): the per-level weight's VJP 12.1 GiB (the
Hessian peak weight, ~17 grids), one deposit VJP 5.2 GiB, the level unit as written (weight + 4 deposits, one
checkpoint) 29.6 GiB -- and the whole painting VJP 170 GiB, i.e. XLA ran ~6 levels at once: the
`optimization_barrier` chain (`LH_SERIAL_LEVELS`) does not serialise the S3 path at this size. The prototype makes the
order structural, with no change of arithmetic:
* `lax.fori_loop` over the levels of each resolution group (the per-level weight is the production closure itself,
  chosen by `lax.switch`), and `lax.scan` over the four deposits of a level (central + 3 Gauss-Hermite nodes);
* the prefix is stacked per group INSIDE its checkpoint, and level i's cotangent is written back into slot i of the
  same stacked buffer (in place) -- inputs and cotangents never coexist: 61 -> 53 GiB;
* the per-level weight is checkpointed (its Hessian residuals are not held while the deposits run), and each deposit
  is differentiated wrt its position only, the chain to (s, rh, sf) applied by hand.

**Checked:** against production at C = 64 and C = 128 on realistic (2LPT + lightcone dynamics) inputs: forward
<= 5e-7 and every adjoint (xl, pl, Dl, delta_L) <= 1.5e-6 max relative (production is deterministic against itself
here: 0). **Speed at C = 128 unchanged**: painting forward 179 -> 178 ms, VJP 300 -> 314 ms (+5%). **It runs**: one
S3 C = 512 chunk forward + backward on one 80 GB GPU, 15.3 s + 25.0 s warm, gradient finite. With the default BFC
allocator the backward's single 53 GiB temporary did not find a contiguous block -- keep the platform allocator
(production's setting). The margin is ~8 GiB; a 40 GB GPU cannot hold it.

**Wired into the model on 2026-10-07** (section "Memory changes applied" below; it was held back at first because the queued DESI HMC chain runs the S3 path). Wiring it means: replace the S3
branches of `paint` / `paint_vjp_split` in `make_lc_chunk` with the prototype's, re-run
`gate_lc_speed_equivalence.py s3` (save before / compare after) and the FD check. The same restructuring would apply to
the plain ladder (10 levels, 64 GiB backward temp) and is untested there. Remaining larger saving if more margin is
needed: a hand-written VJP of `hs.peak_weight` (~5 GiB, three gates with global rms).

**Also found:** `make_lc_chunk`'s chunk functions are pmapped over `LH_NDEV` GPUs; with `LH_NDEV=1` `build`'s `sh()`
passed host arrays through unplaced -- fixed (device-set comparison), see the previous section.

### Phase-sheet deposits in place of TSC for the painting: no gain (2026-10-07)

Question (user): could DISCO-DJ's phase-sheet deposit replace CIC/TSC in the painting and buy anything? Read first:
the closed tessellation line (`archive/TESSELLATION.md`). Its result: a tetrahedral sheet deposit was statically
better than CIC (G2), but as the gravity SOURCE it made the dynamics worse than CIC at every k and was ~10x slower (T10,
Session 6). It named a post-hoc, no-dynamics rendering as the one use left open -- which is what the painting is.
**What DISCO-DJ has** (`core/scatter_and_gather.py`, re-checked 2026-10-07): no tetrahedra. Its "sheet-based
interpolation" (`n_resample`, `spawn_interpolated_particles`) interpolates psi(q) to sub-lattice shifts and deposits
n_resample^3 CIC/TSC sub-particles per particle, by FOURIER interpolation (a global FFT: excluded by the CIC/no-NUFFT
rule and impossible on an open chunk) or LINEAR interpolation (local, FFT-free: usable on a chunk).

**Static test, linear variant** (`investigations/sheet_deposit_static_test.py`, `results/sheet_deposit_static_test.json`):
real Quijote z = 0 particles (512^3, 1 Gpc/h, dx = 1.953 = the model's cell), production TSC painter, whole periodic box;
matter and a halo-like tracer proxy (Lagrangian peaks above 1.5 sigma at 4 Mpc/h, 6.7% of particles). Max |P/P_A - 1| /
max (1 - r) against arm A (fine particles, today's painting):

| arm | matter k <= 0.1 | matter k <= 0.4 | tracer k <= 0.1 | tracer k <= 0.4 | deposit time |
|---|---|---|---|---|---|
| D: fine + sheet n = 2 (the drop-in) | 0.04% / 2e-7 | 0.81% / 1.4e-4 | 0.19% / 4e-5 | 2.2% / 3.8e-4 | 4.0 s vs 0.29 s (14x) |
| B: 256^3 coarse + sheet back to the fine lattice | 0.35% / 1e-5 | **7.0%** / 2.4e-3 | 0.34% / 1e-5 | 2.0% / 7.5e-4 | 0.30 s |
| C: 256^3 coarse, weight 8, no interpolation | 0.03% / 1e-5 | 0.29% / 1.8e-3 | 0.17% / 1.6e-4 | 2.3% / 1.8e-3 | 0.22 s |

**Verdict: no gain, three ways.**
* **As a drop-in painting deposit (D)** it costs ~8-14x on the deposits, which are already the dominant cost, and the
  S3 painting does 40 of them per chunk. What it buys -- suppression of particle discreteness noise -- is worth nothing
  to this likelihood. It is cut at k = 0.4, and the particle density, even counting only the ~15% of particles that
  carry tracer weight (~0.02 (h/Mpc)^3), is ~70x the galaxy density n_bar = 3e-4: galaxy Poisson noise dominates by
  orders of magnitude. Meanwhile it shifts the tracer field by ~2% at k <= 0.4, so the tracer would need recalibration.
* **As a way to evolve 8x fewer particles (B)**, linear sheet interpolation is WORSE than simply depositing the coarse
  particles (7.0% vs 0.29% in matter power at k <= 0.4). Inside halos the sheet is folded many times; interpolating
  psi linearly across the folds puts mass between the streams. This test used the TRUE fine N-body displacements
  subsampled, so it is the best case: a coarse N-body's own trajectories would be worse still.
* **As the gravity source**, it was already measured negative (T10).
The one use the record leaves open is post-hoc rendering of a final density field (movies, figures), where particle
noise is visible and nothing is differentiated.

**Revisited 2026-10-27 (user: "compare [the phase-sheet tessellation] to CIC or TSC, can we make it faster in an inference context?").**
Measured on one C = 256 chunk's particle load (304^3 = 28 M lattice-ordered particles, 2.3 Mpc/h rms displacement, the 320^3 open mesh,
float32, compiled; `investigations/bench_deposit_methods.py`, `results/bench_deposit_methods.json`):

| deposit | forward | VJP wrt positions | temp |
|---|---|---|---|
| **CIC `scatter_multi_scan` (production)** | **5.3 ms** | 4.4 ms (block gather) | 0.09 GiB |
| TSC | 16.0 ms (3.0x) | 12.4 ms | 0.14 GiB |
| tetrahedral phase sheet, n_q = 1 (`archive/investigations/tessellation_deposit.py`) | 31.1 ms (5.9x) | none built | 2.5 GiB |
| CIC, one unchunked scatter-add | 4.7 ms | | 1.6 GiB |
| CIC, unchunked `jax.ops.segment_sum` | 3.8 ms | | 0.8 GiB (~5 GiB at C = 512) |
| CIC, argsort + sorted segment_sum | 42.4 ms | | 5.7 GiB |
| CIC, chunked scan: 1-D vs 2-D accumulator, scatter modes, chunk 0.9-7 M rows | 5.0-5.3 ms | | 0.04-0.27 GiB |

So in an inference context the phase sheet is 6x CIC and 2x TSC per deposit even before its accuracy (T10: as the gravity source it is
worse than CIC at every band; as the painting it adds nothing below the galaxy shot noise), and it has no adjoint. CIC's deposit is near
what XLA's scatter does: no chunked formulation beats it; only the unchunked segment_sum saves 1.5 ms (28%), at a memory cost a C = 512
chunk cannot pay, worth ~2% of a 78 ms convf step. Where particle-mesh interpolation actually costs in the step (C = 256): deposit 5.3,
deposit VJP 4.4, force gather 8.6, gather VJP 17.7 ms (its 3-channel atomic scatter) -- ~36 of ~78 ms. The lever left there is a
privatised (shared-memory tile) atomic scatter exploiting the lattice ordering, which XLA does not do and Pallas' Triton backend does not
expose shared-memory atomics for; not attempted.

### Memory audit of the inference chain (2026-10-07): where the bytes are, and what to cut

Method: a line-by-line inventory of `lightcone_map_sharded.py`, `build()`, `fftfree_ic_chunked.py` and `shard.py` (every
array that scales with the grid, the chunk window or the group count); compile-time `memory_analysis` of the chunk
kernels; and one real MAP run of the driver under a memory sampler (S3 tracer, 2 x 2 x 1 chunks of C = 128 on one A100,
`LH_NDEV=1`, 4 iterations including the start Fisher and two refreshes: host RSS 11.7 GiB, GPU 12.3 GiB peak -- at this
box size dominated by compiled executables, so the production budget below is from the inventory, scaled).
N_s = the rank's owned cells (0.54 GB per float32 field on the DESI slab 1024 x 1024 x 128, P = 1; 2.4 GB on
1536 x 1536 x 256); S = its rfft half-spectrum; L = C + 2B; n_g = chunk groups per rank.

**Per-GPU budget, device-full mode, S3 tracer** (DESI C = 128, n_g = 16 | 3 x 3 x 0.5 C = 256, n_g = 9):
lightcone caches 60 L^3 B/chunk 6.8 | 17.7 GB; IC windows `Wg` 28 L^3 B 3.2 | 8.3; window cotangents `gW` during the
backward 3.2 | 8.3; one chunk backward (compile-time) 7.4 | 33.4 GiB. Peak ~20 | ~68 GB of 80: the C = 256 S3 chain only
just fits an 80 GB GPU and cannot run on the 40 GB ones (lite drops `Wg`, still ~59 GB). The S3 painting rewrite
(`proto_s3_paint_scan.py`, sec "1 Gpc/h chunks") takes the backward to 2.7 | 12.7 GiB.
**Host per rank** (inventory): ~42 GB (DESI) | ~140 GB (1536) resident, the largest legitimate item the L-BFGS history
(12 N_s float32: 6.4 | 29 GB), plus transients that approach the 256 GB node at 1536.

**Savings, ranked by size** (DESI | 1536; "verified" = read in the code and confirmed, else from the inventory):
1. **S3 painting as level/deposit scans** -- GPU 4.7 | 20.7 GiB per chunk backward, exact (measured; not wired in).
2. **FFT-free IC gather indices** (`fftfree_ic_chunked.make`, W1/W2: dense int32 flat indices of every chunk's halo
   window, (C+128)^3 and (C+210)^3 per chunk, all groups, on the host; plus `fl_H`): ~16 | ~28 GB host. The windows are
   boxes: per-axis 1-D index vectors (3 x n ints) express the same gather. Verified.
3. **Line-search state outlives the iteration** (`lightcone_map_sharded.py:1679-1685`): after an accepted step
   `st_new` keeps `Wg` (GPU), the halo-extended noise and the coarse potentials until the next trial forward rebinds it,
   so the old and new forward state briefly coexist -- `del st_new` after `grad_of`: GPU 3.2 | 8.3 GB, host 1.2 | 5.2 GB.
   Verified.
4. **HMC mode carries the MAP setup**: one forward + adjoint, an IC synthesis and MAP-only state (RB estimate, prior
   centre, Fisher, mass) run and stay resident before the HMC dispatch (line 1627): ~6.8 | 30 GB host and one wasted
   gradient (inventory).
5. **Dead persistent fields in MAP** (truth noise, `dL_true`, the r grid, `xwf_hat` / `d_hat` / `t_hat` after their
   last use, unused `Kj`, `disp`): ~4.3 | 19 GB host (inventory).
6. **Global k-grid `G["K"]` in `light_global`**, unused by the sharded driver and NOT divided by the rank count:
   0.27 | 1.2 GB on every rank. Verified.
7. **float64/complex128 where 32-bit suffices**: Fisher probe phases (742, 978, 1420), the HMC running mean `mean_dL`
   (float64, which forces a complex128 FFT -- and its own compile -- every trajectory), several `onp.interp` /
   `smoothstep_taper` intermediates, `restriction.py:47` (a numpy float64 scalar promotes the restriction under x64):
   ~3 | ~12 GB transient host (inventory).
8. **Duplicates**: numpy + jax copies of `winv`, the prior centre, `wH`; `RB["dLx"]` a copy of `last["dL"]`; `lp_H` a
   second copy of `fl_H` on the plane; `LP q/own` duplicating `QO` on GPU 0: ~2 | ~9 GB host (verified for `lp_H`).
9. **`ics_global` under device-full mode** regenerates every group's windows just to read the delta_L cores, at each
   diagnostic: 2.7 | 7.1 GB per GPU of transient peak.
10. **Accumulator donation** in the window overlap-adds (`plc`): one halo-slab transient each (x 21 channels for S3's
    galaxy field): ~0.7 | 2.8 GB host per call.
11. **Movie frames** kept on every rank, growing per iteration: ~1.3 | 2.8 GB per 200 HMC trajectories.
Items 2, 3, 6 and 8 are pure bookkeeping (no arithmetic change). Item 1 is roundoff-level. Item 7 changes only random
streams / summation precision of diagnostics and probes. None has been applied.

### Memory changes applied (2026-10-07): GPU peak -60%, host peak -19%, 1.4x faster gradients, outputs unchanged

The audit above, applied (user: "apply them all, gate and document, confirm gains by running locally"). Developed in a
scratch copy of `hyppm` + the driver (`$SCRATCH/hyppm_runs/speed_gate/dev`) so the queued DESI HMC chunks could not
start on half-edited files, gated there, then copied into the repo in one step.

**Applied** (numbers = the audit's items):
1. **S3 painting as level / deposit loops** (`make_lc_chunk`: `paint_s3`, `s3_prefix`, `paint_vjp_split`): the
   prototype of sec "1 Gpc/h chunks", now the code path for every `LH_TRACER_SPLIT=1` run.
2. **Per-axis window indices** (`shard.GlobalFrame/SlabFrame.axes`, `build`, `fftfree_ic_chunked.make`): every chunk
   window -- the fine windows, the IC's halo windows W1 / W2, the coarse windows -- is held as three index vectors
   (3, n) instead of n^3 flat int32 indices; `ext` / `plc` gather and scatter-add with broadcast advanced indexing
   (identical values; repeated indices of a wrapping window still add up). DESI slab: ~17.8 GB of host int32 -> ~1 MB.
3. **The accepted line-search state is released** after its gradient (`st_new = None`), instead of surviving the
   diagnostics and the next trial forward.
4. **HMC mode no longer runs the MAP's setup**: the 7-gradient MAP start Fisher (HMC uses its own level Fishers; the
   placeholder is never written to `fisher_start.json`) and the pre-dispatch MAP gradient, diagnostics and frame.
5/6. **Dead state**: the truth noise after the mock; `light_global`'s GLOBAL k-grid (not divided by the rank count).
7. **No float64 / complex128 where the value is float32 anyway**: the Fisher probe phases are drawn slab by slab from
   the SAME random stream (verified bit-identical to the full-size draw), never a full complex128 array; the HMC running
   mean is cast to float32 before its FFT (no complex128 FFT, no extra compile); `Kc` stays float32; the IC restriction
   no longer promotes to float64 through a numpy-scalar tap (`restriction.py`).
8. **One buffer instead of two**: `wH`, `winv` and the prior centre are numpy views of their CPU jax arrays; the RB
   realisation references the forward's delta_L instead of copying it; the long-range deposit reuses the chunks'
   lattice on GPU 0; `Kj` removed. The movie's band filter is built only when a blurred panel needs it.
10. **The window overlap-adds donate their accumulator** (in place: no second copy of a halo-slab or 21-channel field).

**Not applied, and why:** item 9 (`ics_global` regenerating the windows) -- it is not at the memory peak once item 3
frees the line-search state, and the fix costs a second IC pass at every diagnostic; item 11 (movie frames on non-zero
ranks) -- multi-rank only, cannot be gated on one GPU, and a rank that skips frames could desynchronise the frame
collectives on resume; the remaining dead fields of item 5 (`dL_true`, the r grid, `xwf_hat`, `d_hat`, `t_hat`) -- they
are still read by nested diagnostics or the resume path; the float64 `smoothstep_taper` / `onp.interp` temporaries --
shrinking them changes the taper / mass values themselves.

**Gates.**
* Model, before vs after on identical inputs, k-resolved over the whole plane
  (`results/gate_lc_speed_equivalence_mem_{s3,heft}.json`, 2 x 2 x 1 chunks of C = 128, one GPU): galaxy field max
  rel 4.1e-5 / 4.0e-5, |P/P_ref - 1| <= 2.4e-7, 1 - r <= 4.6e-10; lightcone matter 1.2e-5; noise gradient max rel 9.6e-5,
  |P - 1| <= 1.1e-5, 1 - r <= 8.7e-9 (S3 / HEFT) -- the float32 roundoff level of the earlier gates (noise floor
  measured there: gradient 1.1e-4).
* The slab-wise probe phases are bit-identical to the old full-array draw over consecutive shells.
* Driver, the same MAP before and after (`investigations/memaudit_run_set.sh`, `memaudit_compare_map.py`,
  `results/memaudit_map_before_after.json`): identical setup (sigma_8 0.8357, skew, response table); start Fisher equal
  in the best-measured shell to 6e-4, the higher shells within the finite-difference estimator's own run-to-run noise
  (the unchanged code gave 21.10 and 20.93 in the lowest shell on two runs); the iterates then follow slightly different
  L-BFGS paths from those preconditioners (U per iteration within 2.7%, final state rms 1e-3 relative) -- the
  driver cannot be compared at roundoff, the model gates above are the exactness test.
* HMC: a smoke run of the new HMC path (S3, 2 x 2 x 1 chunks of C = 128, 2 trajectories, L = 2): no MAP start Fisher
  (only the HMC's level-Fisher probes), both trajectories accepted (dH -0.003, -0.17), peak 9.1 GiB host / 7.9 GiB GPU.
  The long before/after HMC runs did not fit the allocation and were stopped; the HMC's memory change is items 4 / 7.

**Gains, measured here** (MAP, 4 x 4 x 1 chunks of C = 128 = the DESI slab's chunk on a 1000 x 1000 x 250 Mpc/h plane,
S3 tracer, start Fisher + 3 iterations, ONE A100-80GB with LH_NDEV=1 so all 16 chunks share it, 1 s memory sampling):

| | before | after |
|---|---|---|
| GPU peak / mean | 33.5 / 15.0 GiB | **13.4 / 7.9 GiB** |
| host RSS peak / mean | 28.7 / 15.7 GiB | **23.3 / 13.0 GiB** |
| time per gradient (start Fisher) | ~115 s | **~81 s** |
| wall time, whole run | 2305 s | **2043 s** |

The GPU gain is mostly item 1 (the S3 chunk backward 7.4 -> 2.7 GiB at C = 128, 33 -> 13 GiB at C = 256, by compile-time
analysis) plus item 3; the host gain mostly item 2, which scales with the chunk count (64 chunks on the DESI slab: the
~17.8 GB of indices alone). The speedup is the S3 painting and the index gathers.

### Where the time goes in one 1 Gpc/h chunk (C = 512 + 32, 191M particles), current code (2026-10-08)

One A100-80GB, warm, platform allocator, after the speed and memory changes above. Chunk kernels:
`investigations/profile_chunk_ops.py` (S3 tracer; realistic 2LPT + lightcone-evolved state; observer 150 Mpc/h off the
window, so particles cross in the last 5 of 16 brackets) -> `results/profile_chunk_ops_C512.json`. Everything around the
kernels: `investigations/profile_chunk_outer.py`, a one-chunk plane under the section timers (lite device mode, HEFT
`combined` -- the S3 run's 21 output channels need ~27 GB of host buffers and the 56 GB allocation could not hold them;
the outer stages do not depend on the tracer) -> `results/profile_chunk_outer_C512.json`.

| stage (one forward + one gradient) | forward | gradient | sum | share |
|---|---|---|---|---|
| FFT-free IC synthesis + adjoint (pass1/pass2/coarse; lite mode regenerates the windows: `icw.dev` 6.9 + 6.8 s) | 10.9 s | 18.5 s | **29.4 s** | **35%** |
| N-body dynamics, 16 BullFrog steps (forward) and the reversible adjoint | 6.3 s | 17.3 s | **23.6 s** | **28%** |
| S3 painting (10 levels x 4 deposits + matter) and its VJP | 6.1 s | 9.6 s | **15.7 s** | **19%** |
| 2LPT long-range source deposits (16 epochs) and their VJP | 3.0 s | 4.5 s | 7.5 s | 9% |
| window gathers / overlap-adds on the host, folds | 2.2 s | 2.9 s | 5.1 s | 6% |
| lightcone crossing (root finder in the 5 brackets with crossings) | 2.5 s | (in the adjoint) | 2.5 s | 3% |
| coarse L0 multigrid solves (16) | 0.06 s | 0.07 s | 0.13 s | 0.2% |
| **total** | **~31 s** | **~53 s** | **~84 s** | |

One BullFrog step, forward (identical on the evolved and the initial state to 3%): force gather 177 ms (44%),
short-range Gaussian-sum convolutions 120 ms (30%), density deposit 105-114 ms (27%), long-range window 8 ms (2%);
400 ms total, x 16 = the 6.3 s. The adjoint step is 1.08 s (2.7x): it recomputes the force and runs the gather VJP
(an atomic 3-channel scatter + 27 reads), the convolutions' adjoint and the deposit's VJP (a gather).
S3 painting, forward: 41 full-particle deposits at ~107 ms each = 4.4 s of the 6.1 s; the ladder prefix 0.15 s, the
per-level weights 0.01-0.03 s each, the radial RSD positions 0.07 s; the rest is the 21-channel accumulation.

**The largest contributors, by operation class:** particle-mesh interpolation of 191M particles -- every deposit and
gather (~105-180 ms each, ~200 of them per iteration across dynamics, adjoint, painting and the long-range source) --
is the single dominant cost; then the IC synthesis's separable convolutions on its (C + 210)^3 halo window (pass2: 2.7 s
forward, 8.2 s adjoint, plus 13.7 s of window regeneration in lite mode, which the full device mode avoids when it fits).
The coarse global solve remains negligible.

### IC generation and its adjoint: 2.4x faster on a 1 Gpc/h chunk (2026-10-08)

Target: the FFT-free IC stage, 35% of a C = 512 chunk's forward + gradient (previous section). Timing with the HEFT tracer
from here on (user). All in `hyppm/ic/fftfree_ic_chunked.py`, developed in a scratch copy and gated before the copy back.

**Applied (all exact: outputs and gradient equal to the old code at float32 roundoff):**
1. **Pass-2 windows are parked in PINNED host memory** in the lite device mode (`LH_IC_PARK=1`, default), instead of
   regenerating pass 2 twice more per iteration (the chunk forward and the chunk backward each asked for the windows;
   the long-range deposits too). Device -> pinned host ~6 GiB/s, back ~25 GiB/s; costs 28 L^3 B of host RAM per chunk
   (5.3 GB at C = 512; ~12.7 GB per node on the DESI slab).
2. **The IC adjoint accumulates the noise gradient on GPU 0** (`LH_IC_GDEV=1`, default) -- one transfer at the end -- instead
   of moving every pass-1 / pass-2 window cotangent to the host and overlap-adding it there.
3. **Smaller halos, at their exact bounds.** The two-level coif3 restriction's reach, measured: the restricted core
   block is bit-identical for RH >= 32 (28 already differs at roundoff), so RH 64 -> 32. The psi window halo E1 must keep
   S2's 12-cell wrap (tidal-derivative taps reach 10) outside everything read from it: E1 >= B + HP + 12 = 68 (was 76),
   asserted. Pass-1 window C + 128 -> C + 64; pass-2 window C + 210 -> C + 194. The driver's slab halo E1 + HF follows (97).
4. **Synthesis slabs of ~350 rows, not ~48.** Every slab carries the synthesis halo (2 HF = 58 rows) through all its
   separable passes, so the old slabbing did ~2.2x the work; it dated from before the synthesis had its hand-written
   adjoint. Now 2 slabs at C = 512, 1 at C <= 256. Slabbing never changes a value.

**Measured, one C = 512 chunk (HEFT `combined`, lite mode -- the only one that fits a 1 Gpc/h chunk on 80 GB; one A100):**

| | forward | gradient | IC stage (fwd + grad) |
|---|---|---|---|
| before | 26.0 s | 44.4 s | 29.4 s |
| + items 1 (numpy parking), 2, 3 | 28.3 s | 38.8 s | -- |
| + item 1 with pinned memory | 19.9 s | 31.9 s | ~14.3 s |
| + item 4 (2 slabs) -- the code now | **19.5 s** | **29.9 s** | **~12.1 s** |

IC sections now: pass 2 2.96 s (incl. the parking copy), window uploads 1.13 + 0.76 s, pass 1 0.74 s, coarse 1.6 s,
pass-2 adjoint 3.82 s (was 8.17), pass-1 adjoint 0.54 s (was 2.02), host overlap-add 0.01 s (was 2.36).
Small plane (2 x 2 x 1 chunks of C = 128, one GPU): lite forward 7.11 -> 3.73 s, gradient 9.48 -> 4.84 s; full mode
gradient 7.29 -> 4.63 s. Gates (whole plane, k-resolved): `results/gate_ic_speed_heft_{lite,full}.json` -- galaxy field
max rel <= 1.3e-5, |P - 1| <= 1.2e-7, 1 - r <= 9e-11; gradient max rel <= 5.8e-5, |P - 1| <= 2.1e-5, 1 - r <= 8e-9.

**Failures, recorded:**
* **Parking in plain (pageable) host memory was SLOWER than regenerating** at C = 512: the extra copy after pass 2 cost
  2.4 s and each re-upload of a 5.3 GB window set ~4 s, against 3.45 s to regenerate it (forward 26.0 -> 28.3 s). It
  won at C = 128 (small windows) and hid the loss there. Pinned memory fixed it.
* **E1 = 56** (the first bound read off the code, E1 >= B + HP) would have put S2's wrapped edge inside the psi_2 fine
  synthesis's input and corrupted psi_2 in the outer 12 cells of every chunk window -- caught on reading the S2 slab
  halo, before any run.
* **One slab** at C = 512 is no faster than two (pass-2 adjoint 4.13 vs 3.82 s) and peaks 3.5 GB higher (70.5 vs 67.0 GB).

**Not done:** pass 2's adjoint still re-runs its forward (`jax.vjp` of the whole pass), although only S2's linearisation
needs a primal (psi); parking psi on its own window (~3.3 GB at C = 512) and applying the synthesis transposes directly
would save an estimated ~1.5-2 s per gradient at C = 512 (tried: next section).

### Pass-2 adjoint and the N-body adjoint (2026-10-08)

HEFT timing; one A100; `investigations/bench_ic_pass2.py`, `bench_nbody_adjoint.py` (and scratch benches in
`$SCRATCH/hyppm_runs/speed_gate/`).

**Pass 2, stage by stage (C = 512, platform allocator).** Forward 1.94 s, `jax.vjp` 3.18 s. The stages alone sum to only
~1.0 s: fine delta+psi synthesis 0.56, psi_2 fine synthesis 0.21, the two prolonged coarse parts 0.16, S2 0.07, the
restriction 0.02.
* **A fusion pathology, found and fixed.** Adding the prolonged coarse gradient D(P(c_p)) to the synthesised psi let XLA
  fuse the prolongation's roll chain into the synthesis's consumers and recompute it per use: 1.65 s for what costs
  0.56 + 0.09 s apart. An `optimization_barrier` between them takes that stage 1.72 -> 0.62 s. Applied (exact).
  In the whole pass it is worth less (1.94 -> 1.86 s), because of the next item.
* **Most of the remaining ~0.9 s per call is the PLATFORM ALLOCATOR.** The same pass runs in 0.88 s under JAX's
  caching (BFC) allocator or CUDA's `cuda_malloc_async` pool: the platform allocator pays a real cudaMalloc / free of
  the pass's ~37 GiB temporary on every call. But BFC (default 75% and at 95%) and the async pool both OOM on the VJP's
  32-40 GiB single allocations at C = 512 -- the fragmentation the platform allocator exists to avoid. NOT changed;
  it is a model-wide cost (every large jitted call pays it), worth a dedicated look (e.g. smaller per-call temporaries
  so a pooling allocator fits).
* **A transpose adjoint for pass 2** (`s_pass2_T`, opt-in `LH_IC_PSIPARK=1`): the forward also parks psi on its window
  (pinned host, 12 nR^3 B per chunk); the adjoint re-linearises only S2 at it and applies every linear stage's transpose
  directly (the synthesis's hand-written adjoint slab by slab; `jax.linear_transpose` of the restriction, prolongation and
  derivative) -- no forward re-run. Gated exact (gradient max rel <= 5.7e-5 lite / 5.0e-5 full). **Net-neutral at
  C = 512** (pass-2 adjoint 3.82 -> 3.33 s, but parking 3.3 GB of psi adds 0.56 s to the forward: 19.5 + 29.9 ->
  20.1 + 29.5 s); ~4% at C = 128 in full mode, for up to ~14 GB more pinned host per node on the DESI slab. Kept OFF by
  default.

**The N-body adjoint (C = 512, per step of 16; `back_lc` = 1.03 s per step, 16.5 s per gradient).**

| piece (alone) | ms |
|---|---|
| force recompute inside the VJP: deposit 105, short-range convolutions 119, long-range window 13, gather 177 | 396 |
| gather VJP: wrt positions 157 + wrt the mesh (an atomic 3-channel scatter) 252 | 306 together |
| deposit VJP (a 27-tap gather of the mesh cotangent) | 143 |
| short-range adjoint (divergence-form synthesis) | 119 |
| long-range window VJP | 36 |
| **jax.vjp(acc) as `back_lc` calls it** | **818** |
| reconstruction, crossing injections, scan (the rest of the 1.03 s) | ~210 |

* **Failure: skipping the crossing VJP in brackets without crossings** (lax.cond, as the forward's root finder does) --
  no gain (16.45 vs 16.50 s); the crossing injections are not where the ~0.2 s per step goes. Reverted.
* **The lever is the particle-mesh kernels**, ~60% of the step. Measured at L = 576 with the same chunking and layout,
  CIC against the production TSC: deposit 93 -> 47 ms (2.0x), 3-channel gather 391 -> 81 ms (4.8x), the gather VJP's
  3-channel scatter 159 -> 75 ms (2.1x). CIC is also what CLAUDE.md's "CIC deposition only" asks for, and the chunk code's
  TSC window is the known extra high-k power loss (-20% vs -11% at k 0.3-0.5, sec "Chunking control"). It changes the
  force kernel, so it needs the k-resolved accuracy check against Quijote and a tracer recalibration before adoption --
  a user decision, not done.
* **Caching instead of recomputing** the forward's per-step density (skip the deposit: ~1.7 s per gradient) or force
  mesh (skip deposit + convolutions + window: ~3.8 s) costs 12 / 37 GB of pinned host per C = 512 chunk and needs host
  offload from inside the forward's lax.scan -- not done.

**Gating note:** every shipped path was gated at float32 roundoff on the 2 x 2 x 1, C = 128 plane (galaxy field, matter,
gradient, k-resolved): the defaults in lite mode (gradient max rel 5.1e-5), and barrier + transpose adjoint in lite and
full modes (5.7e-5 / 5.0e-5). A final full-mode rerun of the defaults and a lite rerun of the opt-in path were blocked:
/pscratch hung on this node (processes stuck in Lustre `cl_sync_io_wait`, even a bare `import jax` from the conda env).


### CIC vs TSC in the chunk N-body, against Quijote at 512^3 (2026-10-08) -- CIC now the default

`hyppm/paint_gather.py`: `gather_multi` / `scatter_multi_scan` take `order` (3 = TSC, the default -- bit-identical to
before where no atomics are involved, and within the old code's own atomic run-to-run floor where they are, 6e-8 /
1.2e-7, `investigations/gate_tsc_unchanged.py`; 2 = CIC: 8 taps, same chunking, layout and hand-written VJPs, matching
a plain-JAX autodiff reference to 1e-16 in forward and both VJPs, mass exact, `gate_cic_primitives.py`).
`chunk_hmc_mosaic.make_chunk`'s N-body force reads `CH_PM_ORDER` (default 3). Test: `investigations/quijote_cic_vs_tsc.py`
(`run_cic_vs_tsc.sh`) -- the production chunk code as one periodic 512^3 / 1 Gpc/h chunk on Quijote's real-phase ICs
(z = 127, N_P = 16, 2LPT long range), only the N-body deposit / gather switched; the final particles through the SAME
float64 CIC analysis deposit + window deconvolution as the Quijote truth; whole box, k-resolved
(`results/quijote_cic_vs_tsc.json`). The TSC run reproduces the 2026-09 record digit for digit.

| k band | TSC (production): P/P_Q - 1, 1 - r | **CIC** | exact spectral force, CIC harness (record) |
|---|---|---|---|
| <= 0.1 | -0.48%, 4.6e-5 | **-1.03%, 1.7e-5** | -0.87%, 7.0e-5 |
| 0.1-0.3 | -7.5%, 1.3e-3 | **-4.7%, 1.3e-3** | -4.5%, 1.6e-3 |
| 0.3-0.5 | -19.7%, 7.5e-3 | **-11.0%, 6.4e-3** | -10.9%, 7.1e-3 |
| 0.5-1.0 | -38.6%, 4.0e-2 | **-25.6%, 3.0e-2** | -25.4%, 3.2e-2 |
| 1.0-k_Nyq | -60.4%, 1.3e-1 | **-48.8%, 1.1e-1** | -48.5%, 1.1e-1 |

* **CIC puts the chunk code at the method's own floor:** within ~0.2% of the exact-spectral-force arm in every band
  above k = 0.1 (the remaining deficit is the mesh / step resolution, not the force). TSC's extra deficit -- the known
  "TSC window" loss, sec "Chunking control" -- is removed: 2.8 / 8.7 / 13.0 points of power recovered at
  k = 0.1-0.3 / 0.3-0.5 / 0.5-1.0, and phases improve (1 - r smaller in every band).
* **At k <= 0.1 TSC reads closer to Quijote (-0.48% vs -1.03%)**, but the exact-force reference reads -0.87%: TSC's
  large-scale power sits ~0.4% ABOVE the exact force, an offset, not an accuracy -- CIC tracks the reference there too
  (1.6e-1 % apart) and has the best phases at k <= 0.1 of any arm (1 - r 1.7e-5).
* **Speed, same A100** (`time` mode, C = 512 + 32 lightcone chunk, 191M particles): dynamics forward 8.88 -> **5.68 s
  (1.56x)**, reversible adjoint 17.31 -> **9.65 s (1.79x)**; the 512^3 single-box 16-step dynamics 4.34 -> 3.61 s
  (1.20x; it has no lightcone crossing and a different force-window path, so the deposits are a smaller share).
* **Switched to CIC as the production default the same day (user decision, 2026-10-08)**: `CH_PM_ORDER` default 2.
  Every run directory is PINNED to the order it started with (`chunk_hmc_mosaic.pin_pm_order`, called by
  `lightcone_map_sharded`, `lightcone_hmc_mosaic run` and `chunk_hmc_mosaic run`): `pm_order.json` in the run directory;
  a directory with saved state and no stamp predates the switch and stays TSC; asking a stamped / legacy run for the
  other order is refused (`use a new tag`). Reason: Slurm snapshots the script and environment at submission, so the
  queued DESI BGS hod HMC chunks (59286371/73/74) cannot be reached by editing launchers -- they resume
  `lchmc_desi_bgs_hod`, stamped TSC, and continue on the dynamics their chain, setup cache and Fishers were made with.
  Not affected: `hyppm.chunked.run_chunk` (the omega runs), the tracer / painting deposits (still TSC), the CIC analysis.
* **Gradient**: FD directional derivatives of <ct, g> through forward + reversible adjoint (2 x 2 x 1 C = 128 + 32,
  HEFT, one GPU; `investigations/gate_lc_grad_fd.py`, `results/gate_lc_grad_fd_pm{2,3}.json`): best relative agreement
  per direction CIC 4.0e-2 / 5.8e-2 / 1.4e-1, TSC 2.5e-2 / 5.1e-2 / 1.0e-1 -- indistinguishable, both at the float32 FD
  floor of this test (a sum over 8M cells). The exact check is the primitive gate (CIC VJPs = autodiff to 1e-16); the
  adjoint is jax.vjp of acc built from them.
* **Still open**: the S3 / HEFT tracer calibrations were fitted on TSC dynamics; new CIC runs should re-run the tracer
  calibration (runbook sec 7b) before claims at k >= 0.3, where CIC moves the matter power by 4-13 points.

Run under the /pscratch OST-61 outage (2026-10-08): numpy / scipy / jax / filelock from a verified-wheel overlay on the
home filesystem, bytecode via PYTHONPYCACHEPREFIX, no GPU preallocation, no compile cache, no matplotlib (so no figure
yet) -- `run_cic_vs_tsc.sh` carries the recipe.


### Matched-IC benchmark against pmwd, JaxPM and FastPM, 512^3 / 1 Gpc/h, z = 0 (2026-10-14)

**2026-11-02: extended to the current production model, FastPM's COLA mode, map2map and the LNCA on the same IC and hardware -- `CODE_AUDIT_2026-11-02.md` (the table there supersedes the "ours" row below, which is the 2026-10-14 configuration).**

`investigations/bench_codes_matched_ic.py` (+ `slurm/bench_fastpm.sbatch`) -> `results/bench_codes_matched_ic.json`.
Every code starts from the SAME linear field: Quijote fiducial #0's phases, delta_L = -i k.psi_1 taken spectrally from
Quijote's Zel'dovich displacement (absolute check: sigma_8 of the field 0.8336 vs 0.8340 band-limited expected), lattice
q = i dx everywhere; each code then does its own 2LPT and stepping; the final particles go through the SAME float64 CIC
deposit + deconvolution as the Quijote truth; P/P_Q - 1 and 1 - r over the whole box. Warm times, one A100-80GB for the
JAX codes; FastPM (C) on one CPU node (128 MPI ranks, srun wall incl. IC read + snapshot write). Codes outside the repo:
pmwd 0552bc0 (~/pmwd), JaxPM 0.1.6 + jax-cosmo 0.1.0 + jaxdecomp 0.2.9 (0.3.x does not lower on CUDA under JAX 0.9.0)
in /pscratch/sd/c/cjacobus/bench_codes/site2, FastPM 15b6c4f.

| run | hardware | forward | gradient | k<=0.1 | 0.1-0.3 | 0.3-0.5 | 0.5-1.0 |
|---|---|---|---|---|---|---|---|
| **ours**, 16 BullFrog, 1x, CIC split multigrid | 1 GPU | **6.4 s** | (chunk: see below) | -1.0%, 1.7e-5 | -4.7%, 1.3e-3 | -11.0%, 6.4e-3 | -25.6%, 3.0e-2 |
| pmwd, 16 steps, 1x | 1 GPU | 4.7 s | 15.7 s | -1.0%, 6.3e-5 | -5.0%, 1.2e-3 | -11.7%, 5.6e-3 | -26.3%, 2.6e-2 |
| pmwd, 63 steps (default), 1x | 1 GPU | 9.9 s | 35.6 s | -0.8%, 5.5e-5 | -4.2%, 1.3e-3 | -10.4%, 5.9e-3 | -25.1%, 2.7e-2 |
| JaxPM, 10 leapfrog steps, 1x | 1 GPU | 2.8 s | does not fit (1.16 kB/particle ~ 145 GiB) | -12.9% | -17.7% | -26.0% | -40.1% |
| JaxPM, 16 steps | 1 GPU | 4.3 s | does not fit | -6.4% | -9.8% | -16.4% | -30.5% |
| JaxPM, 64 steps | 1 GPU | 15.9 s | does not fit | -0.5%, 4.2e-5 | -2.5%, 6.6e-4 | -7.4%, 2.9e-3 | -21.6%, 1.8e-2 |
| FastPM, 16 steps, 1x | 1 CPU node | 46.5 s | -- | 0.0%, 3.5e-5 | -2.1%, 5.8e-4 | -7.2%, 2.6e-3 | -21.5%, 1.7e-2 |
| FastPM, 10 steps, 2x (paper standard) | 1 CPU node | 77 s | -- | +0.1% | -0.8% | -3.2% | -10.8% |
| FastPM, 40 steps, 2x | 1 CPU node | 237 s | -- | +0.3% | 0.0% | -1.4% | -7.6% |

* **At 1x mesh and 16 steps ours = pmwd in accuracy** (to ~0.7 points per band; ours has the best large-scale phases of any
  run, 1 - r 1.7e-5); FastPM's 1x/16 is ~3-4 points better in power at k = 0.1-1 (its FFT force with the FastPM kick/drift
  factors); JaxPM's plain leapfrog needs ~64 steps to match (it converges: -0.5% at k <= 0.1 at 64 steps).
* **Speed at 1 Gpc/h, one GPU: the FFT codes are faster** -- pmwd's 16-step gradient 15.7 s vs our C = 512 + 32 chunk's
  N-body dynamics forward + reversible adjoint 5.7 + 9.6 s (CIC, `quijote_cic_vs_tsc.py time 2`), plus our FFT-free IC
  synthesis (pmwd's LPT is 0.09 s of FFTs). Full production chunk (ICs, lightcone, HEFT, adjoint): ~38 s (estimate).
* **pmwd 2x mesh is excluded**: its own white-noise path at 128^3 gives +14% large-scale power and partial decorrelation
  vs its 1x run (1x 16 vs 63 steps agree to 0.1%) -- a defect of this pmwd version under JAX 0.9.0, not the harness.
  Its 2x timings (16 steps: 16.5 / 55.6 s; 63: 61 / 208 s) stand.
* Harness traps hit (recorded so they are not relearned): pmwd normalises growth in matter domination (D ~ a, D(1) = 0.789
  here) -- a z = 0 field must be divided by its D(1) or the run is 0.62x too weak in power; pmwd must be called WITHOUT an
  outer jit beyond 1x/63 steps (its nbody is a Python loop of jitted steps; one outer jit plans 40-266 GiB) but is 1.7x
  faster with it where it fits; jax-cosmo caches growth tables inside the cosmology object (pass it as a jit argument);
  a FastPM binary linked on a GPU node carries libmpi_gtl_cuda and hangs silently at MPI init on a CPU node.

**Extrapolation to larger boxes (512/Gpc, one forward + gradient)** -- ours: one C = 512 chunk per A100-80GB, ~38 s,
GPU-h = L^3 x 38 s; pmwd: single-GPU only, memory caps it at ~1.3 Gpc/h; JaxPM (jaxdecomp-distributed): GPUs set by its
1.16 kB/particle gradient (2.8x ours), wall a model (compute + ~200 global FFT all-to-alls at an assumed 40 GB/s/node):

| L [Gpc/h] | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| ours: GPUs / GPU-h | 1 / 0.011 | 8 / 0.08 | 64 / 0.68 | 216 / 2.3 | 512 / 5.4 | 1000 / 10.6 |
| JaxPM: GPUs / GPU-h | 3 / 0.004 | 23 / 0.12 | 178 / 1.0 | 601 / 3.4 | 1424 / 8.1 | 2781 / 15.8 |

Ours past ~3-4 Gpc/h requires sharding the coarse L0 long-range grids and IC coarse levels (today global, replicated per
rank, and the L0 grids on GPU 0: GPU 0 overflows at ~4 Gpc/h with a C = 512 chunk, node host at ~6-8 Gpc/h). For surveys,
chunks only where the footprint is (skipping not yet implemented) beat the FFT codes' bounding box by 2-4x more (cone to
R = 2.5 Gpc/h: f_sky 0.35 -> 68 C = 512 or 308 C = 256 chunks, 0.72-0.77 GPU-h per gradient; narrow surveys favour C = 256).
All of this is modelled from single-chunk measurements; a 2 x 2 x 2 C = 512 mosaic on 2 nodes is the check.


#### Benchmark completed (2026-10-15): measured production chunk, JaxPM gradient, and a LOCAL long range with LPT BCs

**Measured full production chunk** (`investigations/bench_lc_chunk512_full.py` -> `results/bench_lc_chunk512_full.json`;
C = 512 + 32, one A100-80GB, lite mode, HEFT, CIC, FFT-free ICs): **forward 23.4 s, gradient 21.8 s = 45.2 s** (the
earlier 38 s was an estimate; the extrapolation table above scales by 1.19: ours at 10 Gpc/h 12.5 GPU-h per gradient).
The same run's absolute IC check: sigma_8 0.8333 vs 0.8340 band-limited (0.9992), P_field/P_target 0.991-1.001 to k = 1.2.
**`ic_fits.pkl` was regenerated**: the 2026-10-14 scratch cleanup removed `hyppm_runs/lightcone_plane10/` (the default
`IC_FITS` path); `lightcone_big.fits()` rebuilt it from the ledger (deterministic, 3.2 MB, halos 29 / 24), verified by the
check above; backup at `/global/cfs/cdirs/nyx/cjacobus_bench_codes/ic_fits.pkl.backup`.

**JaxPM gradient** (`results/bench_jaxpm_grad_small.json`, 128^3 / 256^3 on one GPU, 512^3 does not fit): grad / forward =
6.3-7x (not pmwd's 3.3x); scaled to 512^3 with the measured 512 / 256 forward excess (1.8x): ~27 s at 16 steps, ~107 s at
the 64 steps it needs to match our accuracy.

**Long range from LPT, locally -- the remaining global solve removed** (user: "LPT should enable absolute parallelism").
The production long range is the L0 Poisson solve of the Gaussian-smoothed (14.06 Mpc/h) 2LPT density, global and
periodic. Three replacements, single 512^3 box, 16 steps, CIC, vs Quijote (`results/bench_codes_matched_ic.json`):

| long range | P-1, k<=0.1 | 1-r, k<=0.1 | P-1, 0.1-0.3 | 0.3-0.5 | 0.5-1.0 |
|---|---|---|---|---|---|
| A: production (L0 multigrid, global) | -1.0% | 1.7e-5 | -4.7% | -11.0% | -25.6% |
| B: local 2LPT ACCELERATION only (no Poisson; `lpt_local_longrange_test.py`) | **-4.9%** | 9.2e-5 | -7.7% | -13.3% | -27.4% |
| G: global periodic solve, 7-point L0 operator (`lpt_bc_dynamics_test.py`) | +1.3% | 1.2e-5 | -2.0% | -8.8% | -23.8% |
| **L: 2x2x2 local Dirichlet solves, 500 Mpc/h cores, LPT BCs, margin 125 Mpc/h** | **+1.3%** | **1.9e-5** | **-2.0%** | **-8.8%** | **-23.8%** |
| L, margin 62 Mpc/h | +1.3% | 2.8e-5 | -2.0% | -8.8% | -23.8% |
| L, margin 31 Mpc/h | +1.3% | 4.4e-5 | -2.0% | -8.8% | -23.8% |

* **B fails**: the analytic 2LPT acceleration (a = D psi_1 + (E - D^2) psi_2; the coefficient sign checked against A) misses
  the late nonlinear long-mode growth that the Poisson solve of the deposited 2LPT DENSITY carries (force power off by 3%
  at k = 0.05-0.1 and 14% at 0.1-0.15 at D = 0.97); -4 points of P at k <= 0.1.
* **L = G to every printed digit**: solve Poisson for the 2LPT density only on each chunk's window, with Dirichlet values from
  the Eulerian LPT potential (D phi_1 + (E - D^2) phi_2, mass-weighted deposit, same smoothing / restriction). Boundary
  errors decay harmonically into the core: at z = 0 the core force error vs the global solve is 0.45% (margin 125 Mpc/h)
  against 14% with zero BCs and 15% for B (`lpt_bc_local_poisson_test.py`). Locality costs <= 3e-5 in 1 - r at k <= 0.1
  and nothing in P, down to a 31 Mpc/h margin -- inside the chunk buffer B = 32 cells = 62 Mpc/h, so NO extra volume.
* G vs A is the L0 OPERATOR (7-point vs the production multigrid with defect correction), not locality: an implementation
  must run the production operator (Dirichlet V-cycles) on the window. Not implemented in the model yet.
* What this removes at scale: the replicated 16-epoch L0 grids (0.27 GB/Gpc^3 per rank), their cross-rank sums, and the
  GPU 0 overflow at ~4 Gpc/h. What is left global: the IC's coarse-level pole terms (periodic screened-Poisson V-cycles,
  screening lengths to ~10 Gpc/h) -- the same harmonic-decay argument applies with a global layer only at a much coarser
  level (16/Gpc: 16 MB at 10 Gpc/h); untested. The forward is then chunk-local; the gradient needs only neighbour halo sums
  of the noise gradient and scalar reductions.


### Chunk-local long range with LPT boundary conditions, built into the mosaic (2026-10-15): `LH_LR=lptbc`

`hyppm/gravity/split/lpt_bc.py` + `lightcone_hmc_mosaic.py` (opt-in `LH_LR=lptbc`; default `global` unchanged) +
`fftfree_ic_chunked.adjoint(extra=)`. The global periodic L0 solve is replaced by one Dirichlet solve per chunk on a
coarse window around its potential window (`window_size`: q 2^j - 1 interior, J = 2 shell; >= `LH_LR_MARGIN` = 4 cells
beyond; C = 256: 99^3 windows, 39 Mpc/h margin). Source: the existing core-owned coarse deposits (in a distributed run a
neighbour halo exchange), minus each epoch's box mean (one scalar -- the deposits are density; `solve_periodic` subtracts
it implicitly, and forgetting it made the first build 20-470x wrong). Boundary: phi_LPT = D phi_1 + (E - D^2) phi_2 from
the IC's coarse coefficient grids (phi_1 = -P(cp), phi_2 = +P(c2), coefficient -> point values by the measured coif3
stencil), Gaussian-smoothed at 1.8 h_lo, first-order Eulerian shift (Lagrangian / Taylor / mass-weighted-deposit boundary
values give the same core accuracy: 0.48 / 0.43 / 0.45% at a 125 Mpc/h margin, `lpt_bc_local_poisson_test.py`). Interior:
the production 4th-order operator by defect correction, Dirichlet V-cycles, symmetric custom VJP; the boundary path is
autodiffed into `cp` / `c2` cotangents passed to the IC adjoint.

Gates (2 x 2 x 2 mosaic of C = 256 + 32, 1 Gpc/h, HEFT, FFT-free ICs, one A100, chunks in sequence; vs the global solve):
* **Unit** (`gate_lpt_bc_unit.py`, float64): manufactured potential 5.8e-4 (4 + 4) / 3.2e-6 (8 + 8); VJP vs FD 1e-10..1e-14.
* **Diagnostic** (`LH_LR_DEBUG=1`): boundary values vs the global potential on the window shell corr 0.9995, rms 0.99;
  local potential windows 0.5% (first epoch) - 1.5% (last) rms of the global ones over the WHOLE window.
* **Fields** (`gate_lc_speed_equivalence.py`, `results/gate_lc_speed_equivalence_lptbc256*.json`): galaxy / matter P - 1
  <= 6e-4 in the few-mode lowest shell, <= 1.1e-4 elsewhere, 1 - r <= 1.4e-5 to k = 0.8 (the global code's own run-to-run
  floor: 1e-8 / 1e-11, `..._floor256.json`, so this is the real model difference). Gradient P - 1 <= 1.1e-3, 1 - r ~6e-5
  flat. Dropping the boundary's IC path (`LH_LR_DEBUG_NOBC=1`) breaks the large-scale gradient (-14%, 1 - r 1.7e-2 at
  k < 0.03): the path is wired and carries the long modes.
* **Gradient exactness** (`gate_lc_grad_fd_smooth.py`, natural-amplitude 30 Mpc/h directions): FD -> analytic as O(h^2)
  (0.75% / 0.29% at h = 0.1), identical to the global model. Responses dg / dm to the same perturbation agree with the
  global model to ~1e-3 in power and 1 - r <= 1.5e-5 per shell (`lptbc_response_check.py`); a 6% difference in the
  scalar <ct, dg> was cancellation in a near-orthogonal random projection, not a response difference.
* **Cost**: forward 26.8 -> 28.5 s, gradient 36.8 -> 38.3 s at 4 + 4 (default; 8 + 8 gives identical outputs at
  +18% / +11%; 2 + 2 is +3% / +2%). Removes the replicated 16-epoch L0 grids and their reduction; the IC's coarse
  levels remain global (next).


#### Buffer width with the chunk-local long range (2026-10-15): the knee is B ~ 24, set by the short-range reach

Truth: the same 1 Gpc/h box as ONE C = 512 chunk (its buffer wraps onto itself: exactly periodic, no chunk boundaries;
`speed_gate/bwref_ref.npz`). Runs: 2 x 2 x 2 mosaics of C = 256 with `LH_LR=lptbc`, chunks in sequence on one A100-80GB
(HEFT, FFT-free ICs, lite mode), `gate_lc_speed_equivalence.py compare bw256b{B}` (+ `GATE_B`, `LH_IC_E1`); peak GPU from
an nvidia-smi sampler (the platform allocator reports no peak to JAX). Worst shell to k = 1.2:

| config (1 Gpc^3) | g / m P-1 | g / m 1-r | grad 1-r | forward | gradient | peak GPU |
|---|---|---|---|---|---|---|
| C = 256, B = 32 | 5.4e-4 | 3e-5 | 6e-5 | 28.6 s | 38.3 s | 29.7 GB |
| C = 256, B = 24 (E1 = 68 / 60) | 7.4e-4 | 5e-5 | 1e-4 | 26.8 / 26.4 s | 35.7 / 37.1 s | 26.2 / 26.0 GB |
| C = 256, B = 20, E1 = 56 | 1.5e-3 | 2e-4 | 6e-4 | 24.6 s | 26.2 s (*) | 24.0 GB |
| C = 256, B = 16 | 3.3e-3 | 1e-3 | 3e-3 | 24.7 s | 32.4 s | 22.8 GB |
| C = 256, B = 8 | 8e-3 | 2e-2 | 2e-2 | 21.7 s | 30.1 s | 20.6 GB |
| C = 512 (one chunk), B = 32, global (truth) | -- | -- | -- | 24.2 s | 21.9 s | 72.8 GB |
| C = 512 (one chunk), B = 24, E1 = 60, lptbc | (self-wrapping: cost only) | | | 21.7 s | 22.0 s | 65.4 GB |

* With the long range local, the buffer only has to carry the SHORT-RANGE force's reach (~46 Mpc/h = 24 cells at the
  production split) through ghost particles: errors grow ~10x per 8 cells below B = 24. B = 24 is safe (< 1e-3 everywhere).
* Smaller buffers save less than their volume (B = 24: -7% time, -12% memory for -27% window cells): fixed per-chunk costs.
  E1 = B + 36 (`LH_IC_E1`, exact: fields bit-identical) buys nothing measurable at C = 256.
* (*) B = 20's gradient 26 s (vs 36-37 s at B = 24, 32 s at B = 16) is not monotonic in B -- probably an XLA kernel-shape
  effect at L = 296; UNCONFIRMED (the repeat run is queued in `run_lpt_experiments.sh` phase A).
* Chunk size matters more than the buffer: one C = 512 chunk does a 1 Gpc^3 forward + gradient in 44-46 s vs ~62-67 s for
  eight C = 256 chunks, at 2.5x the GPU memory.


### Late 2LPT start and step schedules (2026-10-15): start at z = 9; uniform in D; 8-12 steps for the lightcone

All against Quijote (single 512^3 box, `bench_codes_matched_ic.py ours`, `BENCH_AINI/BENCH_NP/BENCH_2LPT0`, `CH_SCHED`) and,
for the lightcone, against the converged 24-step run of the same late-start mosaic (2 x 2 x 2, C = 256, lptbc, B = 24:
`gate_lc_speed_equivalence.py compare lc24vs*`). Figures: `results/step_schedules_snapshot.png`,
`results/step_schedules_lightcone.png`; code comparison `results/bench_matched_ic_pk_r_{quijote,abacus}.png` (ours vs JaxPM).

* **Late 2LPT start beats the z = 127 / 16-step production in every band, with far fewer steps** (snapshot vs Quijote,
  P - 1 at k <= 0.1 / 0.1-0.3 / 0.3-0.5 / 0.5-1): production -1.0 / -4.7 / -11.0 / -25.6% (6.6 s); 2LPT at z = 9, 6
  uniform steps -0.4 / -2.3 / -7.1 / -18.8% (2.0 s); 4 steps -0.4 / -2.6 / -7.9 / -19.8% (1.1 s). Start a = 0.1-0.15 is
  the sweet spot; a = 0.3 is back at production accuracy. Cost: 1 - r at k <= 0.1 4.3e-5 vs 1.7e-5. The PM's early
  epochs under-grow small scales where 2LPT is exact (deviation stats, `lpt_deviation_stats.py`: |x - x_2LPT| rms 0.16
  Mpc/h at z = 8.5, 99.8% of particles within one cell to z ~ 1.8; 2.45 Mpc/h rms, 62% within a cell at z = 0).
* **On Abacus (2 Gpc/h, 512^3, z = 0.2)** the late start stays near the truth's shot-noise r-ceiling to k ~ 0.06 and
  beats JaxPM-64 in power and phases at k > 0.1; the old production decorrelates from k ~ 0.03 (1 - r 5e-3 at k = 0.1 vs
  3e-4) at this 3.9 Mpc/h grid -- the early-start problem the late start removes (mechanism not pinned down).
* **Late-dense schedules (CH_SCHED=lc:k1:k2:a_c) are WORSE**: starving z ~ 3 -> 0.3 of steps costs 2-13 points vs
  Quijote at k = 0.1-0.5 (6 steps lc:2:4:0.75: -4.3 / -13.6%; lc:1:5:0.7: -11.8 / -33.1%) and degrades the lightcone too.
  The nonlinear epoch needs its steps; uniform in D from z = 9 is the schedule. (`driver.bullfrog_schedule_segments`
  builds such schedules from unmodified DISCO-DJ segments; an explicit-node route via DISCO-DJ's array time_var was
  rejected: it splits drifts at the index midpoint and returns the step index as all_D.)
* **The lightcone needs more steps than a snapshot** (late start, galaxy field vs 24 steps, k = 0.1-0.2 / 0.4-0.6 / ~1.4):
  12 steps +0.2 / +0.8 / +2%, 1 - r <= 5e-4; 8 steps +0.4 / +1.9 / +5%, <= 3e-3; 6 steps +1.1 / +4.6 / +12%, <= 1e-2. The
  excess is high-k power from the lightcone crossing interpolated within big late steps (the snapshot is converged at 4-6).
  Old production vs the same reference: -1.7 / -5.6 / -15%. Mosaic cost (2 x 2 x 2 C = 256, one GPU, fwd / grad): old
  27.3 / 36.8 s; 12 steps 24.5 / 33.0 s; 8 steps 22.3 / 29.1 s. **Recommended lightcone setting: CH_A_INI = 0.1, 8-12
  uniform steps.** Next lever: a better within-step crossing interpolation (2LPT-informed trajectory) so 6 steps suffice.
* Our gradient, old -> new (6 steps), one A100: lightcone chunk dynamics fwd + adjoint 15.3 -> 6.3 s per Gpc^3; full
  production chunk (ICs + lightcone + HEFT) 45.4 -> 32.9 s. The tracer (S3 / HEFT) was calibrated on the old dynamics:
  recalibrate before science claims with the new start.


### Late start as default + output assembly / HEFT / device-mode speedups (2026-10-15): one 1 Gpc/h chunk 84 s -> 31.6 s

**Defaults changed (user decision):** `CH_A_INI=0.1`, `LH_NP=12` (code and every `slurm/lc_*` launcher, `LH_NP=${LH_NP:-12}`).
`pm_order.json` now pins the WHOLE dynamics per run directory (`chunk_hmc_mosaic.pin_dynamics`, `lightcone_hmc_mosaic.pin_run`,
called by `lightcone_map_sharded` and `lightcone_hmc_mosaic run`): new runs take CIC / a = 0.1 / 12 steps; an unstamped run
with saved state, or an older order-only stamp, keeps the legacy TSC / a = 0.01 / 16 (the queued DESI hod chain); the stamp
beats the environment for start and steps, and an explicit contradicting `CH_PM_ORDER` is refused.

**Profile under the new dynamics** (`profile_chunk_outer.py 512 32`, HEFT channels, lite; `results/profile_chunk_outer_C512.json`,
the 2026-10-08 one kept as `..._2026-10-08.json`): forward 22.6 s = output overlap-add f.plc 7.4 (33%) + chunk kernels f.lc 6.3
+ IC 5.9 + 2LPT long-range source deposits f.lp 2.3; gradient 18.9 s = reversible adjoint + paint VJP 8.1 + IC adjoint 6.5
+ long-range deposit adjoint 3.7. Changes, each gated on a 2 x 2 x 2 C = 256 mosaic and / or one C = 512 chunk against the
old code path (`gate_lc_speed_equivalence.py`, `results/gate_lc_speed_equivalence_{heftopt_*,c512dev}.json`):

| change | switch | equivalence | effect |
|---|---|---|---|
| output overlap-add as contiguous slab adds (dynamic_slice / update; run lengths static, starts data) | `LH_PLC_SLABS=1` (default) | fields P-1 <= 3e-8, 1-r <= 6e-11 | f.plc 7.4 -> 3.8 s at C = 512 |
| HEFT forward: the 5 operators in ONE 5-channel scatter per position (4 instead of 20 deposits) | always | (same gate) | f.lc 6.3 -> 5.9 s |
| full device mode at C = 512 (fits since the late start / memory changes: no IC window regeneration) | `LH_DEVCACHE=auto` = full on 80 GB | fields 1e-8 | fwd -1.9 s, grad -1 s |
| output fields accumulated on GPU 0, moved to host once | `LH_PLC_DEV=auto` (full mode and < 8 GB) | fields P-1 2.6e-8, 1-r 1e-10 | fwd 15.8 -> 13.6 s |
| CIC for the 2LPT long-range SOURCE deposits | `LH_LP_ORDER=2` (opt-in, NOT default) | P-1 up to 8e-4 at k = 0.06-0.2 | ~ -2.6 s per fwd + grad |

**One C = 512 (+32) chunk, one A100-80GB, HEFT, forward / gradient:** session start 31 / 53 s (84) -> CIC + IC work 23.6 / 21.8
(45.4) -> late start, lite 22.6 / 18.9 (41.5) -> slabs + HEFT 18.6 / 19.3 (37.9) -> full mode 16.6 / 17.9 (34.5) -> GPU
accumulation **13.7 / 17.9 s (31.6 s)** with all defaults (IC absolute check unchanged: sigma_8 ratio 0.9992). What remains:
the reversible N-body adjoint (~8 s), IC pass 2 (~3 + 3.7 s), the 2LPT long-range source deposits (~6 s, CIC opt-in).
At C = 256 (2 x 2 x 2, lite) the exact changes give ~3% (the overlap-add is a smaller share); full mode there -11% fwd.

### The multi-chunk lightcone run SEQUENTIALLY on one GPU, new defaults (2026-10-15)

`investigations/run_seq_lightcone_test.sh` (logs `/pscratch/sd/c/cjacobus/hyppm_runs/seq_lightcone/`; `SEQ_PHASES=CD32` reruns
C(32) + D only): `LH_NDEV=1`, HEFT, FFT-free ICs, CIC, 2LPT at a = 0.1, 12 steps, one A100-80GB.

* **A, correctness: a 2 x 2 x 2 mosaic of C = 256 vs the SAME 1 Gpc/h as ONE periodic C = 512 chunk** (no boundaries;
  `speed_gate/c512full_ref.npz`). g = galaxy field, m = matter, ge = IC gradient:

| long range, buffer | g max 1-r / max abs(P-1) | m max 1-r | ge max 1-r / max abs(P-1) | fwd / grad (s) |
|---|---|---|---|---|
| global, B = 32 | 2.8e-8 / 1.4e-6 | 1.3e-8 | 1.5e-6 / 1.6e-4 | 20.4 / 31.7 |
| lptbc, B = 32 | 3.6e-5 / 4.4e-4 | 1.9e-5 | 7.6e-5 / 1.4e-3 | 21.3 / 32.7 |
| lptbc, B = 24 | 4.3e-5 / 5.4e-4 | 2.2e-5 | 8.8e-5 / 1.1e-3 | 20.0 / 30.7 |

  The global-LR mosaic is the one-chunk answer to float32; chunk-local lptbc costs 4e-5 in 1-r and 5e-4 in P (the
  `LH_LR=lptbc` section's level), B = 24 adds nothing measurable. One C = 512 chunk: 15.8 / 17.9 s; the 8-chunk tiling is
  1.27x forward and 1.7x gradient (the gradient scales with the buffered volume, (304/256)^3 = 1.67).
* **B, gradient of the lptbc mosaic** (`gate_lc_grad_fd_smooth.py`, natural-amplitude smooth directions): FD converges to
  the adjoint, rel 3.7e-3 / 5.6e-4 at h = 0.1 (1.4e-1 / 6.7e-2 at h = 1: truncation, decreasing as h^2).
* **C, scaling.** 8 chunks (1 Gpc^3): fwd 20.0 s, grad 30.7 s, peak GPU 31.7 GB, host RSS 13.4 GB. 32 chunks (4 x 4 x 2,
  2 x 2 x 1 Gpc/h): **full device mode ran out of the 80 GB GPU** -- it keeps ~7 IC-window fields per chunk resident (0.8 GB
  at L = 304, 25 GB for 32). Fixed: `LH_DEVCACHE=auto` now falls back to lite when the resident windows would exceed
  `LH_DEVFULL_GB` (default 16) per GPU, and the startup line prints the mode actually used. Rerun in lite: GPU peak 18.7 GB,
  but host RSS reached 55.5 GB and the process was killed by the 57 GB cap of the shared (jupyter) allocation -- lite
  parks the windows on pinned host memory. **Not measured yet: needs a full node (256 GB host).**
* **D, end-to-end MAP smoke** (`lightcone_map_sharded.py 256 24`, lptbc, 4 iterations, no mass refresh): runs; `[pm]`
  stamps CIC / a = 0.1 / 12; truth sigma_8 0.8344 vs 0.8340, lightcone matter skew +22.7, max 615; realisation kurtosis
  +0.00, A outside 1.00-1.06, realisation A 0.95-1.03. Peak GPU 30.6 GB, host 35.2 GB, 21 min including the 230 s setup.
  The tracer at c0 profiles to c_lap ~ 5.4 by iteration 2: the HEFT coefficients need recalibrating on the new dynamics.

### Collapse tracer (S3) speed-ups and memory savings (2026-10-16)

Survey of the S3 paint path first (`paint_s3`, `paint_vjp_split` in `hyppm/lightcone/lightcone_hmc_mosaic.py`): per chunk 41
single-channel TSC deposits forward (10 levels x central + 3 GH satellite nodes, + matter) and 41 deposit VJPs, a dense
(10, L^3) channel broadcast per level, and a (21, L^3) channel stack carried to the host even when the coefficients are
held. Changes, all exact up to float32 summation order:

| change | switch | effect |
|---|---|---|
| GH satellite node 0 (offset 0, the central's position and weight) reuses the central deposit: 41 -> 31 deposits | `LH_S3_FAST=1` (default) | fwd -4% at C = 384 |
| a level adds into the <= 2 channels its hat column touches, not a dense (NB, L^3) broadcast | (same) | fwd temporaries -0.8 GiB at C = 512 |
| adjoint: central + node-0 cotangents merged into ONE deposit VJP at s (41 -> 31) | (same) | grad -6% at C = 384; backward memory unchanged (53.28 GiB temp at C = 512) |
| adjoint: the deposit VJP is linear in the weight, so ONE gather of gct at s serves every level's centred node + matter (41 -> 22) | `LH_S3_FAST=2` (opt-in) | grad -13% at C = 384, but +4.3 GiB backward temp at C = 512 (57.55 GiB): C <= 384 only |
| **held coefficients: the chunk paints the COMBINED field sum_i c_i G_i (one L^3 accumulator) instead of 21 channels** | `forward(cvec=c)`; driver `LA_COMBINE=1` (default) in the held branch of `U_only` | **C = 384: fwd 12.2 -> 6.7 s, host RSS 18.6 -> 10.4 GB; C = 512: chunk fwd output 26.3 -> 12.1 GiB on GPU; host assembly 21x smaller (BGS_ANY 1024x1024x512: ~45 -> 2.1 GB)** |

Gates: `gate_lc_speed_equivalence.py` (S3, 2x2x1 C = 128, old-code reference `s3fastA`): old-vs-old floor g max rel 1.4e-5 /
gradient max 1 - r 2.2e-7; mode 1 1.3e-5 / 2.5e-7; mode 2 1.1e-5 / 2.8e-7 (`results/gate_lc_speed_equivalence_s3fast{A,C,D}.json`).
FD gradient (`lightcone_hmc_mosaic check 128 32`): adjoints old / mode 1 / mode 2 = 37430 / 37422 / 37422, identical FD
convergence. Combined forward: `investigations/gate_s3_combined.py` vs sum_i c_i G_i, c0 and a random c: max rel 1.0e-5, max
1 - r 7e-11 (`results/gate_s3_combined.json`). Driver smoke in the BGS_ANY hod configuration (S3, held monotone theta,
lptbc, B = 24, 2x2x1 C = 128 mock, 3 iterations): U identical (22703.1 / 22703.0, 75792.4 / 75792.6), diagnostics identical,
**iterations 24 / 34 / 29 s -> 16 / 23 / 20 s (-32%)**.

Warm timings, one A100-80GB (fwd / grad, s): C = 256: 3.9 / 5.1 (mode 0) -> 3.9 / 4.9 (1) -> 3.7 / 4.6 (2); C = 384: 12.7 / 15.7
-> 12.2 / 14.7 -> 12.2 / 13.7, combined fwd 6.7. **C = 512, B = 24 (the BGS_ANY hod geometry), mode 1 + combined: 15.0 /
22.7 s, host RSS 20.7 GB, GPU peak 80.7 GB**; the old path does not run under a 57 GB host cap (killed at 58 GB, B = 24 and 32).
At B = 32 the C = 512 S3 backward no longer fits 80 GB in ANY mode (53.28 GiB request fails; pre-existing, not these changes):
the October-7 margin is gone, the B = 24 production run peaks at 77.6-80.6 GB. The chunk backward is the next memory lever.

**Backward memory (2026-10-16 .. 19).** Where the C = 512 S3 chunk backward's 48.9 GiB temp block came from, from the XLA
buffer assignment (`XLA_FLAGS=--xla_dump_to`, compile cache off): the buffers at the TOP of the block are the per-level weight
VJP's residuals (~19 masks / intermediates per level inside the `lax.switch` of `s3_wfun`); the reverse N-body loop's live set
(47.6 GB) was second. Changes:
* **Exact-divisor scan chunks** (`hyppm/paint_gather._chunk_step`, always on): n = 560^3 split 84 x 2090667 padded 28 rows, so
  every chunked operand and stacked output was a full (n, C) copy; now 98 x 1792000, a free reshape. The N-body loop's live
  peak 47.6 -> 36.1 GB; the temp block unchanged (not binding). Gate `s3fastE`: at the noise floor.
* **Hand-written `peak_weight` VJP** (`hyppm/tracer/halo_surrogate._peak_weight_hessian_lean`, `HS_PEAK_VJP=1`, DEFAULT since
  2026-10-19): only delta_l is the residual; the backward recomputes the Hessian (linear stencil), applies the gate
  cotangents incl. the rms (global) term, the invariants' cofactors, and `jax.linear_transpose` of the stencil. Equal to
  autodiff at 4e-16 (float64 unit test); mosaic gate `s3fastF` at the floor (gradient 1 - r 1.6e-7), FD unchanged. **Chunk
  backward temp 48.9 -> 35.0 GiB, paint VJP 43.5 -> 29.6 GiB; runtime GPU peak C = 512 B = 24 80.7 -> 71.1 GB (speed
  unchanged, 14.9 / 22.7 s); C = 512 B = 32 now FITS: 72.9 GB, 16.5 / 24.0 s.**
* `LH_BWD_BARRIER=1` (paint adjoint finished before back_lc): no effect on memory; kept (harmless).

### HEFT chunk, IC stage (2026-10-19): the noise windows were crossing host -> GPU on first use

Profile under the current defaults (`profile_chunk_outer.py 512 32`, HEFT `channels`, full device mode, platform allocator;
`results/profile_chunk_outer_C512_platform.json`): forward 14.5-14.7 s + gradient 17.7 s; N-body + paint 13.9 s (43%), IC
9.0 s (28%), 2LPT long-range deposits 5.9 s (18%), the output fold 2.3 s (7%).
* **The pass-2 "kernel" in the model was 1.77 s, but 0.98 s when called again on the same inputs** (`LH_P2_REPEAT=1`, a
  diagnostic in `fftfree_ic_chunked.forward_dev`; a probe call placed before the original takes the 1.78 s, so it is the FIRST
  use of fresh inputs, not the call). The caller hands the global noise over in host memory (`unfold` -> `toH`), so every
  pass-1 / pass-2 window was cut on the CPU and crossed to the GPU as pageable memory when the pmap first consumed it.
  **Fix `LH_IC_EPSDEV=auto` (default; on when the rank's noise is <= 6 GB): the noise goes to GPU 0 once per call and the
  windows are cut there** (window index arrays cached on the GPU). A window cut is a gather, so the kernels' inputs are
  bit-identical. Gate (2 x 2 x 1, C = 128, HEFT, `results/gate_lc_speed_equivalence_epsdev_{full,lite}.json`): galaxy field
  max rel 5.9e-6 / 7.9e-6, gradient max rel 2.2e-3 / 2.8e-3, 1 - r 1.6e-7 / 1.8e-7, against an old-vs-old floor of
  1.5e-3 / 2.7e-3 and 1.2e-7 / 1.5e-7 (`epsdev_*_floor`). C = 512, platform: pass 1 0.72 -> 0.08 s, window cut 0.35 -> 0,
  pass-2 kernel 1.79 -> 0.91 s; pass-2 adjoint 3.66 -> 2.92 s, pass-1 adjoint 0.24 -> 0.07 s. **Chunk 14.5 + 17.7 -> 12.7 +
  17.0 s; IC ~9.0 -> ~5.9 s.**
* **Allocator** (the 2026-10-08 open item): at today's memory, JAX's BFC pool (`XLA_PYTHON_CLIENT_ALLOCATOR=default
  XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`) now FITS the C = 512 HEFT chunk: warm 13.7 / 17.7
  -> 13.6 / 15.7 s before the IC fix, **12.1 / 14.6 s with it (26.8 s against 31.4 s this morning)**; the gain is in the long-
  range deposit adjoint (b.lp 3.7 -> 2.3 s) and the pass-2 adjoint (2.9 -> 2.1 s). cuda_async: ~nothing (31.4 s). Pass 2 alone:
  1.85 s (platform) vs 0.88 s (BFC); the 10-08 "fusion pathology" behind the pass-2 barrier is also mostly allocator (stage c1
  1.72 s platform, 0.59 s BFC). The launchers still set the platform allocator (see the S3 result below before switching).
* **The S3 collapse tracer under BFC** (C = 512, combined held forward, lite): B = 24 12.0 / 18.7 s (platform with the IC fix
  13.3 / 22.1; before it 14.9 / 22.7) -- but **B = 32 OOMs under BFC** (a 39.8 GiB request on the 2nd repetition: fragmentation)
  while the platform allocator runs it (14.8 / 23.6 s). BFC is a per-configuration choice, not a default: it fits the HEFT
  C = 512 chunk and S3 C = 512 B = 24; the launchers keep `XLA_PYTHON_CLIENT_ALLOCATOR=platform`.
* **Failure: `LH_IC_PSIDEV=1`** (the transpose pass-2 adjoint with psi kept on the GPU instead of pinned host): pass-2 adjoint
  2.92 -> 3.28 s on the platform allocator, OOM under BFC. With the windows cut on the GPU, the VJP's forward re-run is
  cheaper than holding psi. Opt-in, not to be enabled.
* **BFC is the DEFAULT for HEFT (user decision, 2026-10-19):** `LH_ALLOC=auto` in `lightcone_hmc_mosaic` (applied before the
  JAX backend starts, overriding the launchers' platform export) = BFC at 95% when `LH_TRACER=heft`, platform otherwise;
  `LH_ALLOC=platform|bfc` forces, `LH_ALLOC_FRAC` sets the fraction. BFC preallocates the GPU: use `LH_ALLOC=platform` to
  share a GPU between processes. Verified from a launcher-like environment: HEFT C = 512 12.3 / 14.6 s; HEFT 2 x 2 x 2 C = 256
  lptbc B = 24 (8 chunks in sequence, full mode) 15.7 / 26.7 s (10-15: 20.0 / 30.7 s); an S3 build stays on platform.

### TSC kernels (2026-10-20): block gathers; what TSC costs now

Context: SAMPLING_RESULTS 9.13 -- CIC's kinks make the N-body gradient non-smooth (periodic 192^3: gradient check 1.7e-2 CIC vs
8e-6 TSC, Gauss-Newton lambda_max 2,727 vs 595), so TSC may be needed for sampling. Kernel bench `investigations/bench_tsc_kernels.py
512 32` (L = 576, the z = 0 positions of a production chunk; `results/bench_tsc_kernels_C512.json`), ms per call:

| kernel | CIC | TSC production | TSC block |
|---|---|---|---|
| 3-channel force gather | 54-63 | 193 | **90** (bit-identical) |
| 1-channel deposit | 37-42 | 95-99 | 92 (block scatter-add + ghost fold: no gain) |
| gather VJP (mesh + positions) | 114 | 290 | 293 (scatter-bound; block scatter no gain) |
| deposit VJP (cotangent gather; every paint adjoint) | 53 | 169 | **83** (positions bit-identical) |

**Applied (`hyppm/paint_gather.py`, `PG_TSC_BLOCK=1`, default):** for order 3 the 27 taps are a 3 x 3 x 3 block, fetched by ONE
slice gather from a periodically padded interleaved copy ((res + 2)^3 C floats per call: 2.3 GB for the force at L = 576) --
in `gather_multi`'s forward and in the deposit VJP (`_s_bwd`). The atomic scatters keep the element form. Exact: float64 CPU
unit test (C = 1 / 3 / 5, edge positions) <= 4e-16 in gather, scatter and both VJPs; mosaic gate (2 x 2 x 1 C = 128, TSC N-body,
`results/gate_lc_speed_equivalence_tscb_{heft,s3}.json`) at the old-vs-old floor (gradient max rel 2.4e-5 / 2.8e-5 vs floor
2.1e-5 / 2.6e-5; note the TSC floor is ~100x tighter than CIC's 1.5e-3 -- the smoothness itself).

**One C = 512 (+32) chunk, warm, one A100 (fwd / grad, s):**

| | HEFT (BFC) | S3 collapse tracer (combined held forward, platform, lite) |
|---|---|---|
| CIC N-body (current default) | 12.3 / 13.5 (25.8) | 14.4 / 20.7 (35.1) |
| TSC, old kernels | 14.6 / 20.2 (34.7, +35%) | 17.1 / 29.2 (46.3, +32%) |
| **TSC, block kernels** | **12.8 / 16.8 (29.6, +15%)** | **15.4 / 24.4 (39.8, +13%)** |

The block kernels remove ~60% of TSC's extra cost. The painting is TSC in every configuration, so the CIC rows gain too (S3 CIC
14.8 / 23.6 -> 14.4 / 20.7 s since the morning). What remains of TSC's penalty is the atomic scatters (deposit, and the 3-channel
scatter in the gather VJP), 2.3-2.5x CIC. Not reached: `hyppm.chunked.run_chunk` (the omega sampling runs) uses DISCO-DJ's own
scatter / gather, not these kernels.

**Two bugs found on the way:** `LH_ALLOC=auto` left a non-HEFT process that exported no allocator on JAX's default (BFC at 75%,
which OOMed the S3 chunk) -- auto now sets platform for every non-HEFT tracer; the bench's new forward-only option kept a second
reference to the forward's cache across repetitions -- fixed.

**`run_chunk` (the omega / sampling N-body) with the fused gather** (`HYPPM_FUSED_GATHER=1`, DEFAULT since 2026-10-20 (user); was opt-in: the TSC sampling
chains run this code; `investigations/bench_run_chunk_tsc.py`, `results/bench_run_chunk_tsc.json`): its force was three one-channel
DISCO-DJ gathers per step; now one 3-channel `gather_multi` (the TSC block kernel for worder 3). DISCO-DJ's gather and
`gather_multi` agree at float64 roundoff (values 5e-15, mesh / position gradients 3e-15 / 7e-12, CIC and TSC); gate
`tests/test_w_run_chunk_tsc.py` passes with the flag (every recorded number equal to 1e-12; the committed record is the flag-off run).
Periodic 192^3, dx 1.953, 8 steps, float32, eager (as the gate runs it), forward / forward + gradient:

| | three DISCO-DJ gathers | fused gather |
|---|---|---|
| CIC | 9.6 / 38.0 s | 7.4 / 25.0 s |
| TSC | 10.9 / 45.3 s | **6.9 / 28.6 s** |

TSC with the fused gather is 37% faster than TSC today and 25% faster than the CIC path the sampling runs use now; against CIC
fused it costs +14% (forward + gradient). A user decision to default it (it changes the queued chains' code path, at roundoff).

### `run_chunk` at a 512^3 chunk with a 24 / 32-cell buffer now fits one A100-80GB (2026-10-20)

User: the default 512^3 chunk must fit, forward + gradient. Bench `investigations/bench_run_chunk_open.py` (record
`results/bench_run_chunk_open.json`): the production OPEN geometry of the sampling harness -- local chunk NL = 512 + 2 B at
dx = 1.953, the 2LPT ghost deposit on a decoupled coarse mesh over a padded super-box (ghost_factor 2), pre-resolved schedule and
ghost indices (jit), TSC, 12 steps from a = 0.1, float32; compiled memory printed before running. At the start: the forward
compiled to 46 GiB of temporaries, forward + gradient to 196-198 GiB (+ 15 args), and the compile itself died at a 57 GB host cap.
Changes, each measured (compiled temp / args / out, GiB, B = 32), all exact:

| change | forward + gradient |
|---|---|
| start (DISCO-DJ scatter + 3 DISCO-DJ gathers) | host OOM during compile (DISCO-DJ index lists embedded as constants, REALISTIC_HALO_MODEL 7.21) |
| `HYPPM_PG_SCATTER=1`: the unweighted deposits through `paint_gather.scatter_multi_scan` (= DISCO-DJ's `counts res^3 / n - 1`, 1e-14 / gradients 1e-11) | 196 / 15 / 4.3 |
| step-input pass-through, per-step barriers | no change (the wrong diagnosis: recorded so it is not retried) |
| **anchored buffers in `paint_gather`** (zero accumulators and scan output stacks made data-dependent: XLA had created all 25 deposit accumulators and 12 gather output stacks at program start, 19 + 27.5 GB) | **79 / 15 / 4.3** (forward 53.6 -> 15.9) |
| `q_local = q_ghost_flat = None`: the lattices generated in-graph, anchored (bit-identical to passing `dj.q`) | 80 / 8.5 / 4.3 |
| **`HYPPM_CKPT_SEG=3`**: checkpoint segments of 3 steps around the per-step checkpoints (bit-identical gradient, float64) | **45.4 / 8.5 / 4.3 = 58 GiB** |

**Run, warm, one A100 (TSC):** B = 32 (NL 576, ghost 576^3 over 2.25 Gpc/h): forward 31.4 s, forward + gradient 119.3 s (segments of
4: 121.5 s), 17 GB host. **B = 24 (NL 560): forward 29.0 s, forward + gradient 109.9 s, 58 GiB compiled** -- with the ghost mesh
MATCHED to the chunk (560^3): with a 576^3 ghost mesh against a 560^3 chunk the two near-equal (n, 3) buffer sizes fragmented XLA's
temp block (89 GiB for a 53 GB live peak) and it OOMed. **Rule: res_ghost = res_local.**
Gates: `tests/test_w_run_chunk_tsc.py` PASS with every change on (all numbers at roundoff of the old record; TSC adjoint vs FD
1.2e-10 at h = 1e-4); mosaic gates of the shared `paint_gather` changes against old-code references
(`results/gate_lc_speed_equivalence_anch_{heft_tsc,s3_tsc,heft_cic}.json`): gradient max rel 3.7e-5 / 2.9e-5 / 2.2e-3, each at its
floor.

**Defaults:** `HYPPM_PG_SCATTER=1`, `HYPPM_FUSED_GATHER=1`, `PG_TSC_BLOCK=1`, anchored buffers (always), and **`HYPPM_CKPT_SEG=auto`**
= segments of 3 for local chunks >= 384^3, none below (segments cost +13.5% forward + gradient at 192^3: 33.6 vs 29.6 s); an integer
forces. Pass `q_local = q_ghost_flat = None` to generate the lattices in-graph (callers that pass arrays are unchanged). Mosaic
recheck at C = 512 (TSC, current code): HEFT 13.4 / 16.9 s, peak 68.8 GiB; S3 15.8 / 24.0 s -- unchanged.

### 2 x 2 x 1 Gpc/h, 4 chunks of C = 512 (+32), one per GPU: forward + gradient (2026-10-20/21)

HEFT combined, TSC, FFT-free ICs, BFC, full device mode, `-C gpu&hbm80g` (plain `-C gpu` can land on 40 GB A100s, where the
IC pass 2 alone (34 GiB temp) OOMs). Warm, same-node pairs; logs `results/bench-4chunk-{ic,host,split}-*.out`.

| state | forward | gradient |
|---|---|---|
| start (FFT ICs, host mode) | 26.1 s | -- |
| start (FFT-free) | 17.5 s | OOM (IC pass-2 VJP, 39.8 GiB temp on GPU 0) |
| + windows freed before the IC adjoint, noise kept on GPU 0, lazy delta_L, VJP slab fallback | 16.3 s | 25.0 s |
| + per-shard GPU->GPU0 copies and pinned D2H (`LH_XFER_FAST=1`) | 12.1 s | 20.8 s |
| + shared cd/cp pole solves (`LH_IC_SHARED=1`) + pole solves split over the 4 GPUs (`LH_IC_SPLIT=1`) | **11.0 s** | **18.6 s** |

Changes (all defaults; exact up to float32 summation order): `fftfree_ic_chunked` -- `IC_NSLAB_ADJ=auto` (pass-2 VJP retried with
2x slabs on RESOURCE_EXHAUSTED: 39.8 -> 31.9 GiB, but 3.35 vs 2.07 s per window, so only when needed), `LH_IC_SHARED`, `LH_IC_SPLIT`
(`multilevel.apply_coarse_shared` / `make_coarse_split`; float64 check 1e-15 fwd / 1e-13 adjoint), `LH_IC_MEMPROBE=1` (opt-in
liveness print). `lightcone_hmc_mosaic` -- `LH_XFER_FAST` (`to0`: per-shard device_put, 145 -> 17.5 ms per (4, 576^3); `toH`:
pinned_host then numpy onto the CPU device, 833 -> 82 ms per 2 GiB -- a pinned_host array is still a GPU-device array and CPU gathers
reject it), Wg freed before the IC adjoint, `unfold` keeps GPU-0 noise in the device modes, `last_dL` assembled lazily (1 process).
Gates: `gate_lc_speed_equivalence compare memfix_heft_tsc` (1 GPU) and `memfix4_heft_tsc` (4 GPUs) vs the anch_heft_tsc reference:
g / m max rel 3e-5 / 8e-6, gradient max rel 9e-5, 1 - r <= 1.5e-9 (the IC coarse change is 7e-8 in delta_L, amplified by the N-body;
two identical runs already differ by 6e-6 in g). Tried and rejected: `LH_HOST=0` (chunk backward OOMs on GPU 0), `LH_IC_PSIPARK=1`
(42.8 GiB, worse), coarse adjoint = forward (operators only near-self-adjoint: 2e-4 rms), `linear_transpose` (fails on fori_loop).
Remaining at 11.0 / 18.6 s: chunk N-body 6.0 + 10.8 s, LPT long-range deposits 2.3 + 1.5 s, IC pass-2 VJP 3.4 s (2 slabs would be
~2.1 s if GPU 0 had ~4 GiB more headroom), gct window cut on the host 0.45 s.

### Is the chunk a "periodic sub-box"? The wrap is harmless, the missing inflow is the error, a 2LPT ghost layer removes it (2026-10-22)

User premise: inference must be entirely chunk-parallel after the ICs, the LPT boundary conditions stress-tested in the standard
configurations, and "periodic sub boxes are absolutely not acceptable". The lightcone chunk (`chunk_hmc_mosaic.make_chunk`) evolves
the C + 2B Lagrangian window on a PERIODIC L^3 local mesh (buffer wraps onto itself, no inflow, short-range Gaussian-sum force as a
periodic convolution; stencil reach halo 28 + derivative 10 = 38 cells = 74 Mpc/h at alpha = 1.8). `investigations/lptbc_open_tile_test.py`
(record `results/lptbc_open_tile_test.json`) isolates what that costs at the CORE against the same force on the whole periodic 1 Gpc/h
box: one 512^3 box, white noise -> delta_L (sigma_8 0.8346 vs 0.8340 band-limited), FFT 2LPT at a = 1 (rms displacement 6.0 Mpc/h per
axis, max 39), the production CIC deposits / gathers and `short_range_gsum.fit_kernel_potential(1.8, dx)`; a C = 256 window at the lattice
origin, the short-range force at its core particles four ways. rms |F - F_true| / rms |F_true| over the core (and in shells of lattice
distance from the nearest core face), the whole-box rms |F| = 6.88; one A100-80GB, warm cost of deposit + force + gather:

| tile | B | ghosts G | mesh | rms | worst particle | core shells [0-4) / [4-8) / [8-16) / [16-32) / >32 cells | cost |
|---|---|---|---|---|---|---|---|
| periodic (production) | 32 | -- | 320^3 | 1.04e-4 | 3.7e-2 | 3.4e-4 / 6.7e-5 / 4.0e-6 / 3e-7 / 3e-7 | 0.035 s |
| open, no ghosts (zero = mean density beyond the mesh; 3% of the window particles leave and are dropped) | 32 | 0 | 320^3 | 1.05e-4 | 3.6e-2 | 3.4e-4 / 6.0e-5 / 5.5e-6 / 1e-6 / 1e-6 | 0.044 s |
| open + 2LPT ghost layer (outside lattice points at their 2LPT positions) | 32 | 8 | 336^3 | **3.8e-6** | 1.9e-3 | 7.6e-6 / 2.8e-6 / 2.8e-6 / 4e-6 / 3e-6 | 0.053 s |
| open + Zel'dovich ghosts (proxy: ghosts 1.0 Mpc/h rms off the true positions) | 32 | 8 | 336^3 | 1.7e-5 | 1.3e-2 | 5.5e-5 / 5.7e-6 / 2.9e-6 / 4e-6 / 3e-6 | 0.048 s |
| open + 2LPT ghosts | 32 | 16 | 352^3 | 4.1e-6 | 1.3e-4 | 3.4e-6 / 3.5e-6 / 3.6e-6 / 5e-6 / 4e-6 | 0.057 s |
| periodic (production) | 24 | -- | 304^3 | 1.35e-3 | 3.7e-1 | 4.3e-3 / 1.1e-3 / 2.0e-4 / 2.5e-6 / 3e-7 | 0.031 s |
| open, no ghosts | 24 | 0 | 304^3 | 1.41e-3 | 2.9e-1 | 4.5e-3 / 1.4e-3 / 2.5e-4 / 4.4e-6 / 1e-6 | 0.041 s |
| open + 2LPT ghosts | 24 | 8 | 320^3 | 1.09e-4 | 7.2e-2 | 3.6e-4 / 4.3e-5 / 6.4e-6 / 4e-6 / 2e-6 | 0.044 s |
| open + 2LPT ghosts | 24 | 16 | 336^3 | 7.0e-6 | 5.7e-3 | 1.9e-5 / 3.6e-6 / 3.8e-6 / 5e-6 / 3e-6 | 0.051 s |
| open + ZA ghosts | 24 | 8 / 16 | 320^3 / 336^3 | 2.6e-4 / 2.0e-4 | 1.1e-1 / 8.2e-2 | 8.2e-4 / 2.3e-4 / 4.3e-5 ... | 0.046 / 0.051 s |

* **The periodic wrap contributes nothing.** The naive open box (zero-padded convolution, particles that leave the mesh dropped)
  reproduces the periodic tile's error to three digits at both buffers. What both share is the MISSING INFLOW: lattice points
  outside the window that have moved in are absent, and window particles that moved out are either wrapped onto the far buffer
  (periodic) or lost (open). The error is a face effect: 3.4e-4 in the outermost 4 core cells at B = 32, 4e-6 by 8 cells in, 3e-7
  deep inside -- the kernel's Gaussian tail from the 32-38 cell band. At B = 24 the face error is 4.3e-3 and reaches 16 cells in.
* **A 2LPT ghost layer removes it.** Outside lattice points within G cells of the window, at their 2LPT positions, deposited with the
  window particles on an open (L + 2G)^3 mesh (mean density subtracted only where the lattice covers): at B = 32, G = 8 the core
  error falls 27x to the test's own floor (3.8e-6 rms, set by float32 and the shifted gather); at B = 24, G = 8 it falls 12x
  (1.1e-4), G = 16 reaches the floor. The floor is a property of the test (the deep-core shells of every open variant sit at
  2-5e-6 against 3e-7 for the periodic ones), not of the method.
* **Ghosts need only be LPT-accurate.** With ghosts displaced 1.0 Mpc/h rms from the truth (the Zel'dovich proxy; |2LPT - truth| at
  a = 1 is of that order in an N-body) the core error is 1.7e-5 at B = 32 -- 6x better than the production tile, and 2.4e-4 at
  B = 24 (5x). This is sCOLA's "LPT buffer" (Aubin+ 2026, 8 Mpc/h), measured here on our kernel.
* **Cost.** Mesh (L + 2G)^3 / L^3 = 1.16x at C = 256, G = 8 (1.086x at C = 512); the measured +50% per force evaluation includes a
  second deposit for the lattice coverage, which is fixed per chunk and would be computed once. The ghost positions are
  q + D psi_1 + E psi_2 per step (no force on them). **The IC windows already cover a ghost layer of up to 36 cells** (pass-2 psi
  windows extend E1 = B + 36 beyond the core); only the chunk's window cut and the local mesh grow.
* **Not built.** The production tile is unchanged (B = 32 at C = 512; the B sweep of 2026-10-15 measured the end-to-end consequence
  of this face error against a seamless reference: P - 1 <= 5.4e-4 at B = 32, 7.4e-4 at B = 24, 3.3e-3 at B = 16). The open tile
  with a G = 8 2LPT ghost layer is the design that makes the chunk genuinely open at the same B, or lets B drop to 24 at the
  accuracy of today's B = 32; it changes `make_chunk.acc` (open convolution, ghost deposit), the chunk's IC window cut, and the
  local mesh size -- a model change for the user to call.

**Long-range mode pinned per run (same day).** `chunk_hmc_mosaic.pin_dynamics` now preserves extra stamped fields and
`lightcone_hmc_mosaic.pin_run` stamps `lr` (global | lptbc) in `pm_order.json`: a resume follows the stamp, an explicit contradicting
`LH_LR` is refused ("use a new tag"), a stamp without `lr` (every run before today) takes the current environment / default and records
it. Verified on the CPU backend (new run stamped; resume under the other mode refused; resume without LH_LR follows the stamp).

**Stress test of `LH_LR=lptbc` in the standard configurations: queued** (`slurm/lptbc_stress_{c512,4x4x2,2node}.sbatch`, jobs
60116166 / 60116169 / 60116171; logs `/pscratch/sd/c/cjacobus/hyppm_runs/lptbc_stress/`, records
`results/gate_lc_speed_equivalence_c{512_222,512_221,256_442}_*.json`, `results/gate_lc_grad_fd_smooth_lptbc_C*.json`). Results below
when they land.

### The open tile BUILT: a 2LPT ghost layer around the evolved window, `CH_GHOST` (2026-10-22, same day)

User: "build the open tile with the 2LPT ghost layer". `chunk_hmc_mosaic.make_chunk(G=)` / `CH_GHOST=G` (default 0 = the periodic
local box, unchanged): the evolved C + 2B window sits inside an OPEN (Lp = L + 2G)^3 mesh whose outer G cells hold the lattice points
of the ghost shell on their 2LPT trajectories at each step's source epoch (the same (D, E) as the long-range source; deposited with
the particles, never kicked); the short range is `short_range_gsum.force_open_potential` (zero padding = mean density, no
fluctuation, beyond the mesh; explicit adjoint, dot-product 1.7e-14 and equal to autodiff to 5e-16, `investigations/
lptbc_open_tile_smoke.py`); a particle that leaves the mesh gets no force; the long-range force window covers the whole mesh
(`nwin` from Lp, coarse window offsets shifted by G). The ghosts' psi come from the chunked IC's own pass-2 window, which already
holds psi on C + 2 E1 cells: `fftfree_ic_chunked.make(G=)` cuts the psi windows G cells wider on every side (Lp; delta_L stays L;
needs E1 >= B + G + HP + 12: 68 at B = 24, 76 at B = 32 -- `LH_IC_E1`), forward and adjoint on every path; the chunk splits the
window into interior (evolved) and shell (ghost) by six static face slabs (`psi_split` / `psi_merge`, transpose to 8e-16, no index
arrays) and the reverse scan carries the ghost shell's psi cotangents (`back_lc` returns them; the LPT boundary layer's gradient
path). Pinned per run (`pm_order.json` `ghost`, alongside `lr`; a contradicting `CH_GHOST` is refused). Wired for the lightcone
chunk on the FFT-free periodic plane in a device-resident mode; the periodic sampler's own `dynamics` asserts G = 0.

Gates (2 x 2 x 2 mosaic of C = 256, B = 24, HEFT, FFT-free ICs, lite, 8 chunks in sequence on one A100-80GB, logs
`/pscratch/sd/c/cjacobus/hyppm_runs/lptbc_stress/o_*.log`; "truth" = the SAME 1 Gpc/h as ONE periodic C = 512 chunk,
`speed_gate/c512full_ref.npz` of 2026-10-15; records `results/gate_lc_speed_equivalence_open_*.json`). Worst shell to k = 1.2:

| tile (all B = 24 unless noted) | mesh | vs | g P-1 / 1-r | m P-1 / 1-r | gradient P-1 / 1-r | fwd / grad (s) |
|---|---|---|---|---|---|---|
| periodic G = 0, global LR (regression) | 304^3 | today's own reference | 9.7e-9 / 5e-11 | 1.3e-8 / 2e-11 | 7e-6 / 1.4e-7 | 13.3 / 24.0 |
| periodic G = 0, global LR | 304^3 | truth | 9.8e-5 / 5.7e-6 | 8.2e-5 / 2.2e-6 | 4.2e-4 / 1.3e-5 | 13.3 / 24.1 |
| periodic B = 32, global LR (2026-10-15 record) | 320^3 | truth | 1.4e-6 / 2.8e-8 | 1.3e-8 (1-r) | 1.6e-4 / 1.5e-6 | 20.4 / 31.7 (then) |
| **OPEN G = 8, global LR** | 320^3 | truth | **6.0e-6 / 2.2e-8** | 1.1e-5 / 9.9e-9 | 7.9e-5 / 1.6e-6 | 13.9 / 26.0 |
| **OPEN G = 8, chunk-local LR (lptbc)** | 320^3 | truth | 4.4e-4 / 3.6e-5 | 2.8e-4 / 1.9e-5 | 1.35e-3 / 7.6e-5 | 14.8 / 26.9 |
| periodic G = 0, lptbc (this morning) | 304^3 | global, same B | 4.4e-4 / 3.6e-5 | 2.8e-4 / 1.9e-5 | 1.3e-3 / 7.6e-5 | 14.0 / 24.7 |

* **The periodic path is unchanged** (G = 0 reproduces the morning's reference at the model's run-to-run floor: GPU atomics).
* **The ghost layer does what the force test predicted.** At the same buffer, the open tile is 16x better than the periodic one in
  galaxy power and 250x in 1 - r against the seamless truth, and it reaches the periodic B = 32 tile's accuracy (2.8e-8 in 1 - r)
  with the same 320^3 mesh. Being open costs 5% forward and 8% gradient over the periodic B = 24 tile (the ghost deposit and the
  larger mesh); it is the accuracy of B = 32 at the cost of B = 24 + 8.
* **With the chunk-local long range the tile is no longer the limiting approximation.** Open + lptbc against the truth equals lptbc
  against global (4.4e-4 in the few-mode lowest shell, 1e-4 elsewhere; 1 - r 3.6e-5): what remains between a chunk and the
  seamless box is the local Dirichlet solve's boundary approximation, not the tile.
* **Gradient.** Unit checks pass (above). FD gate on a tiny open mosaic on the CPU backend (2 x 2 x 1 of C = 64 + 8, G = 8,
  `results/gate_lc_grad_fd_smooth_global_C64B8_2x2x1_G8.json`): the finite difference converges on the analytic derivative as
  h^2 (6.8e-3, 5.9e-4, 1.5e-4; the other direction at the 2e-4 float32 floor). GPU FD gate at C = 256 + 24, G = 8, lptbc: below.
* **Memory.** Host RSS 29.0 -> 29.6 GB (the wider psi windows); the open mesh and the ghost arrays are small against the
  chunk's painting temporaries. At C = 512 the same B = 32, G = 8 tile needs `LH_IC_E1=76` (pass-2 windows (C + 152)^3, +8% IC).

**Chunk-local long range in the standard configurations, measured on this node (one GPU, 2 x 2 x 2 of C = 256 + 24, HEFT).**
Against the global solve: fields 4.4e-4 / 2.8e-4 (g / m) in P, 3.6e-5 / 1.9e-5 in 1 - r, gradient 1.3e-3 / 7.6e-5 (the 2026-10-15
level); FD gradient gate converges as h^2 (3.6e-3 / 1.3e-4 at h = 0.1, `gate_lc_grad_fd_smooth_lptbc_C256B24_2x2x2.json`); cost
14.9 -> 15.9 s forward and 24.1 -> 25.1 s gradient per Gpc^3 (`bench_lc_chunk256_full_here_{global,lptbc}.json`: the local Dirichlet
solves 0.89 s, their window cotangents' transfer 0.96 s; the GLOBAL solve at this size is below the 50 ms print threshold). HMC
smoke (2 x 2 x 2, mock, probe level Fishers, L = 8, global): trajectories 0 / 1 accepted with dH -0.0006 (eps 0.01) and -1.77 (eps
0.05); the run died at this allocation's 57 GB host cap on its third trajectory (the lptbc rerun: below). The C = 512 layouts do
not fit this allocation (host cap: the 2 x 2 x 1 reference died at 56.6 GB) and are in the queued jobs
(`slurm/lptbc_stress_{c512,4x4x2,2node}.sbatch`).

**Where the local mode saves over the global one -- measured and modelled.** On ONE node it does not: the local solves cost 4-7%
and the global solve is free at <= 4 Gpc^3. The saving is structural and starts where the global mode's REPLICATED coarse
stacks (NP x cshape, one for the source and one for the potential, per rank) and its host-staged allreduces grow with the box:

| mosaic | coarse cells | global: two replicated 12-epoch stacks per rank | global solve on GPU 0, fwd + grad (scaled from 0.09 + 0.09 s at 8.4 M cells) | allreduces per iteration (host-staged psum, ~3.5 GB/s) |
|---|---|---|---|---|
| 2x2x1 Gpc/h | 8.4 M | 0.8 GB | 0.2 s | none |
| 4x4x1 | 34 M | 3.2 GB | 0.7 s | 2 x 0.5 s |
| 10x10x1 | 210 M | 20 GB | 4.6 s | 2 x 2.9 s |
| 10x10x10 | 2.1 G | 206 GB (does not fit a node) | 46 s | 2 x 29 s |

The local mode removes the potential stack, the solve and the potential-window gathers today, and its own cost stays per chunk
(~1 s per Gpc^3 per pass). **Still global under lptbc:** `ar_dev(acc)` allreduces the whole coarse SOURCE stack (103 GB at
10x10x10) before the window solves. The replacement is a neighbour halo exchange on the coarse grid: each chunk's Dirichlet window
needs the source within (n_s - C/FC)/2 ~ 18 coarse cells = 72 fine cells of its own slab, inside the sharded frame's existing
97-cell fine halo, so `SlabFrame.pre/post` at the coarse level (H/FC = 24 cells) replace the allreduce with ~0.3 GB per rank per
iteration of nearest-neighbour traffic and ~0.8 GB of per-rank coarse memory; the per-epoch mean becomes NP scalar reductions.
Not built: it needs >= 2 ranks to test (the 2-node job). After it, the only global pieces post-ICs are scalar reductions and the
inference layer's distributed FFTs (which scale: ~2 GB per rank per transform at 10x10x10).

**HMC smoke, global vs chunk-local long range (2026-10-22, 2 x 2 x 2 of C = 256 + 24, periodic tile, mock, probe level Fishers,
L = 8 leapfrogs, fixed eps 0.01 then the 0.05 cap, one GPU; `lightcone_map_sharded_lptbc_stress_hmc_here_{global,lptbc2}`):**

| | start U | traj 0 (eps 0.01): dH, U after | traj 1 (eps 0.05): dH, U after | s per trajectory |
|---|---|---|---|---|
| global | 67134597.9 | -0.0006, 67135209.2 | -1.77, 67138511.1 | 427 / 482 |
| lptbc | 67134597.9 | -0.0061, 67135209.2 | -1.77, 67138510.7 | 441 / 498 |
| **OPEN (G = 8) + lptbc** (the new defaults) | 67134597.8 | +0.0006, 67135209.0 | -1.76, 67138510.4 | 465 / 524 |

All three accepted both; the energy error is set by the step size, not by the long-range mode or the tile (identical to three digits at eps 0.05),
and the states agree to the printed digit of U: the local solve's symmetric adjoint is as consistent with its forward in the
Hamiltonian flow as the global solve's. +3% per trajectory. (Host RSS 50 GB at this layout: the global run's third trajectory was
killed by this allocation's 57 GB cap, so both runs are two trajectories.) **FD gradient gate of the OPEN + lptbc tile on the GPU**
(`gate_lc_grad_fd_smooth_lptbc_C256B24_2x2x2_G8.json`): rel 0.145 / 0.021 / 0.0036 and 0.067 / 0.0031 / 0.00026 at h = 1 / 0.3 / 0.1
-- h^2 convergence, the same as the periodic lptbc and global gates.

**Defaults flipped the same day (user directives: "inference entirely parallel post ICs"; "periodic sub boxes are absolutely not
acceptable"):** `LH_LR` defaults to `lptbc` in `lightcone_hmc_mosaic`; `lightcone_map_sharded.py` sets `CH_GHOST=8` unless exported;
`pin_run` keeps pre-existing runs (saved state, no `lr` / `ghost` in the stamp) on global / periodic unless their launcher exports
otherwise (the BGS_ANY launchers export lptbc), and `fftfree_ic_chunked.e1_for(B, G)` sizes the IC halo (76 at B = 32, G = 8). Not
yet confirmed at C = 512 or on two nodes: the queued jobs 60116166 / 60116169 / 60116171 (`slurm/lptbc_stress_*.sbatch`) run their
gate stages with explicit settings and their MAP / HMC stages on the new defaults; their records land in
`results/lptbc-stress-*-<jobid>.out` and `results/gate_lc_speed_equivalence_c{512_222,512_221,256_442}_*.json`.

**The open tile at the production buffer, and the local solve's margin is the lever (2026-10-22, last runs of the session; same
gate, vs the seamless truth, worst shell):**

| tile | mesh | long range | g P-1 / 1-r | m P-1 / 1-r | gradient P-1 / 1-r | fwd / grad (s) |
|---|---|---|---|---|---|---|
| OPEN G = 8, B = 32 | 336^3 | global | 2.5e-6 / 2.5e-8 | 5.0e-6 / 7.0e-9 | 1.3e-4 / 1.5e-6 | 15.7 / 20.3 |
| OPEN G = 8, B = 32 | 336^3 | lptbc, window 115^3 (11-cell margin) | 8.6e-5 / 1.0e-5 | 1.3e-4 / 5.7e-6 | 3.7e-4 / 2.9e-5 | 16.7 / 21.4 |
| OPEN G = 8, B = 24 | 320^3 | lptbc, margin 4 (7-cell window) | 4.4e-4 / 3.6e-5 | 2.8e-4 / 1.9e-5 | 1.35e-3 / 7.6e-5 | 14.8 / 26.9 |
| **OPEN G = 8, B = 24** | 320^3 | **lptbc, `LH_LR_MARGIN=12` (13-cell window = 115^3)** | **8.7e-5 / 1.0e-5** | 1.3e-4 / 5.8e-6 | 3.5e-4 / 2.9e-5 | 14.9 / 27.0 |

* Behind an 8-cell ghost layer, widening the buffer from 24 to 32 buys 2.4x in galaxy power and nothing in 1 - r (the ghost
  layer has already removed the face error); the open tile saturates at a few e-6 in P at both buffers.
* **The chunk-local long range's error is set by the Dirichlet window's margin, not by the buffer**: B = 24 with a 12-cell margin
  equals B = 32 with the 11 cells its rounding happened to give (5x better than the 4-cell default), for +1% forward. Default
  changed to `LH_LR_MARGIN=12`. (On this 1 Gpc/h test box the window + boundary halo exceeds the 128-cell periodic coarse axis and
  wraps, which is consistent with the periodic truth here; a production plane is >= 2 Gpc/h.)
* The gradient time's non-monotonic dependence on the mesh size (20.3 s at 336^3, 27.0 at 320^3) is an XLA kernel-shape effect of
  the kind seen on 2026-10-15 (B = 20); not investigated.

**Production choice following from these gates:** open tile `CH_GHOST=8`, `B = 24`, `LH_LR=lptbc`, `LH_LR_MARGIN=12` -- the periodic
B = 32 tile's accuracy at B = 24's cost, no global solve, 1e-5 in 1 - r against the seamless box.

### Searching the local mode for time and memory (2026-10-22, continued): three probes

User: "continue searching for time and memory savings in local mode". The local-mode iteration at 2 x 2 x 2 C = 256 + 24 (one GPU,
HEFT, open tile) is ~15 s forward + ~27 s gradient: IC pass-2 adjoint 10.7, N-body adjoint + paint VJP 9.2, chunk kernels 7.0,
long-range SOURCE deposits 3.1 + 2.3, output overlap-add 2.0, IC pass-2 1.4, IC windows 1.1, local solves 0.9 (+ ~1.0 of their
adjoint windows). What is local-mode-specific: the source deposits and the Dirichlet solves (per epoch, 12 of them), the cycle
count, and, for surveys, which chunks must run at all.

1. **Fewer source epochs with interpolation in D -- NEGATIVE.** `investigations/lptbc_epoch_interp_probe.py`
   (`results/lptbc_epoch_interp_probe.json`): the 12 local potential windows of a forward, the force (4th-order gradient) at the
   dropped epochs rebuilt from a subset, worst relative rms over epochs and chunks:

   | nodes kept of 12 | linear in D | quadratic in D |
   |---|---|---|
   | every 2nd + ends (7) | 3.9e-3 | 3.6e-4 |
   | every 3rd + ends (5) | 7.8e-3 | 1.2e-3 |
   | 4 | 1.2e-2 | 2.6e-3 |
   | 3 | 2.4e-2 | 6.9e-3 |

   A coherent long-range force error amplifies ~4.7x into P over the run (GRAVITY_SPLIT_SOLVER sec 2.5): even the best variant
   (7 nodes, quadratic, 3.6e-4) would cost ~1.7e-3 in P for a ~6% saving. The smoothed 2LPT density's D-dependence is not close
   enough to quadratic at 14 Mpc/h. Do not revisit below a spline with >= 7 nodes, which saves too little to matter.
2. **Chunk skipping (sCOLA's "only tiles intersecting the footprint") -- nothing to gain in the CURRENT geometries.** Chunks whose
   core has zero footprint weight: BGS_ANY 2 x 2 x 1 Gpc/h (4 x 4 x 2 of C = 256): 0 of 32 (the R <= 1 Gpc/h sphere reaches every
   chunk, if only by 1%); DESI DR1 slab (8 x 8 x 1 of C = 128): 5 of 64 (8%). The per-chunk footprint fractions run from 0.01 to
   0.65 (BGS_ANY), so most chunks are mostly empty but none is empty. The saving is geometric and grows with the volume: a 10 x 10 x 1
   plane with a 5 Gpc/h disc skips 21% of its chunks, a cap like sCOLA's Euclid north (29% of its bounding cube) 71%. Its local-mode
   dividend: an inactive chunk still contributes its (analytic, cheap) 2LPT source to its neighbours' Dirichlet windows and keeps its
   IC adjoint for that path, but runs no dynamics, lightcone, painting or N-body adjoint -- roughly half its cost. The same holds for
   the lightcone's early stop (a chunk stops when the shell has passed its nearest corner): zero at 2 x 2 x 1 with the observer at
   the centre (every chunk's nearest corner is the observer), ~25% of the dynamics at r = 2 Gpc/h, ~60% at r = 5. Both are drivers of
   the 10 x 10 x 1 case, not of the current production. Not built.
3. **The Dirichlet cycle count**: the 2026-10-15 gates already hold the answer -- 2 + 2 cycles are as accurate as 4 + 4 and 8 + 8 at the
   field level (galaxy 4.3e-4 / 4.7e-5 vs 5.8e-4 / 5.1e-5 vs 6.0e-4 / 5.1e-5 in P / 1 - r against the global solve; gradient 1.3e-3
   either way) at +0.9 / +0.6 s instead of +1.7 / +1.5 s per Gpc^3 (`gate_lc_speed_equivalence_lptbc256{nv2,nv4,}.json`); the
   unit gate's manufactured-potential figure (8.7e-3 at 2 + 2) does not transfer to the smooth LPT boundary data of the mosaic.
   Re-gated below with the open tile and the 12-cell margin.

   **Re-gated (open tile G = 8, B = 24, margin 12, vs the seamless truth):** 2 + 2 cycles 7.7e-5 / 1.0e-5 (g P-1 / 1-r), 1.2e-4 / 5.7e-6
   (m), gradient 4.4e-4 / 3.0e-5, at 14.2 / 26.3 s -- against 4 + 4's 8.7e-5 / 1.0e-5, 1.3e-4 / 5.8e-6, 3.5e-4 / 2.9e-5 at 14.9 / 27.0 s.
   Same accuracy, 0.7 s less per pass per Gpc^3. **Default now `NV, NDC = 2, 2`** (`lpt_bc.py`; `LH_LR_NV` / `LH_LR_NDC` override).
   The local solves are now ~0.4 s of a 14 s forward: the local long range costs about what the global one did on one node.

**Where the local mode's remaining time goes, and what is NOT local-specific:** the IC pass-2 adjoint (10.7 s), the N-body adjoint
with the paint VJP (9.2 s) and the chunk kernels (7.0 s) are the same in both modes; the only local-mode items left are the source
deposits (5.4 s, per epoch and per chunk, cannot be interpolated across epochs at the required accuracy) and the halo exchange that
would replace the coarse-source allreduce on several nodes. Memory: the local mode holds no global potential stack; the open tile's
wider psi windows add ~2% host RSS (29.0 -> 29.6 GB at this layout) and the open mesh ~9% of the chunk's force fields at C = 512.

### Matched-IC forward vs Gadget-III at the sCOLA paper's particle spacing: Quijote latin_hypercube_HR (2026-10-22)

**Status at a glance (written 02:20, 2026-10-23, for the morning; the sections below carry every table):**
1. **The forward's deficit at k = 0.1-0.5 was the 2LPT-sourced long range, not the mesh or the steps** (2x mesh: nothing; 24
   steps: nothing; evolved source: 72 / 57 / 37% of the deficit gone at 0.1-0.2 / 0.2-0.3 / 0.3-0.5, 1 - r 3x lower).
2. **The fix needs no exchange: the chunk-local evolved source inside the lptbc Dirichlet window (`QH_LRSRC=local`) equals the
   global per-step solve to every printed digit on both sims and at both spacings.** Gated (geometry 1.4e-3; correction-off =
   production to 2e-5). Cost +22 s per Gpc^3 at C = 256 / dx = 0.98 (52 vs 30 s); at the production C = 512 chunk an estimated
   forward 11 -> ~15 s, gradient 18.6 -> ~24 s. NOT yet in `lightcone_hmc_mosaic`.
3. **At the production spacing (dx = 1.95) it fixes only k < 0.2; 0.2-0.5 there is the 1x mesh, and 1 - r ~ 3e-4 at 0.1-0.2 is the
   512^3 particle sampling in every variant.** 2x mesh + 24 steps + local at 512^3: -0.24 / -0.76 / -2.0% at 30 s per Gpc^3.
4. **"No split, LPT BCs, Poisson V-cycle only" runs and is gated (force 5e-3 vs the split) but is not better:** the fine-mesh
   window's 2LPT boundary 31 Mpc/h from the core costs -0.4% in P below k = 0.1 and 2-7x in 1 - r (8 + 8 = 4 + 4: boundary, not
   solver); at 2x / 24 it beats the split by 0.2 points of P at 0.1-0.5 (the split's undeconvolved long-range TSC window, fixable)
   but is worse in r everywhere at 2.1x the time. Keep the split.
5. **Spec that exceeds sCOLA's marks (1% past 0.4, r > 0.999 past 0.6), 1024^3 / 2x mesh / chunk-local evolved source:** 24 steps
   from a = 0.05 gives -0.34 / -0.71 / -1.84% at 0.2-0.3 / 0.3-0.5 / 0.5-0.75 with 1 - r 8.2e-5 / 2.8e-4 / 8.5e-4 at 228 s per
   Gpc^3 (dynamics; ~300 s full forward) vs their 650-1340 node-s; 48 steps from a = 0.1 gives -0.65 / -1.06 / -1.96% with the best
   phases (459 s). **The start epoch is the cheapest lever** (free; a = 0.1 was tuned for the soft 1x / dx = 1.95 mesh), but it
   needs the steps: a = 0.025 at 24 steps gains power (-0.54% at 0.3-0.5) and loses 1.5-1.8x in 1 - r. **Recommended spec:
   1024^3 particles, 2x short-range mesh, chunk-local evolved source, 24 steps from a = 0.05 (228 s dynamics per Gpc^3);** the
   2x / 48 / a = 0.05 and 2x / 48 / a = 0.025 combinations are queued in batch jobs (60149525, 60150725) as the likely next step up.
   **In narrow shells the recommended spec holds 1% through k = 0.46 and r > 0.999 through 0.63 (sCOLA: 0.4 and 0.6): both marks
   exceeded, at 2-4x fewer node-seconds than their forward, with a gradient.** Figure `figures/quijote_hr_matched_pk_r.png`
   (curated: production, local, 2x/24, 2x/24 from a = 0.05, 2x/48; sim 1 production and local) and `..._pk_r_spec.png` (the whole
   mesh x steps x start family).
6. Figures: `figures/quijote_hr_matched_pk_r.png` (1024^3, curated), `..._pk_r_512.png` (production spacing), `..._pk_r_nosplit.png`.
   Records `results/quijote_hr_matched_{0,1,fid512}_b24_g8*.json`. Harness modes in `quijote_hr_matched_forward.py`'s docstring.
   The harness's source stage is epoch-outer since 00:45 (the old one held NP x 7 GB on the host and OOM-killed a run).

User: "prepare to run at matched ICs with those ... just in the forward direction", two sims transferred to
`/pscratch/sd/c/cjacobus/Quijote/latin_hypercube_HR/{0,1}` (1024^3 particles in 1 Gpc/h, dx = 0.977 Mpc/h = Aubin+ 2026's particle
spacing; each sim its OWN cosmology: Cosmo_params.dat = Omega_m, Omega_b, h, n_s, sigma_8). `investigations/quijote_hr_matched_forward.py`
(stages prep / truth / run / compare; records `results/quijote_hr_matched_{sim}_b24_g8.json`; arrays under
`/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/{sim}/`).

**Matched ICs, the sim's own phases.** The HDF5 ICs are blosc-compressed (`import hdf5plugin` before h5py). 2LPTic built them from a
64^3 "dummy glass" (a regular grid) tiled 16x, so particle IDs decode to (tile, in-tile) lattice indices -- `lattice_index()`, verified
by the displacement at z = 127 (0.035 / 0.033 Mpc/h rms per axis for sims 0 / 1; a naive ID -> (i, j, k) read gives 240 Mpc/h). psi_1 =
displacement / D(z = 127) of the sim's cosmology (DISCO-DJ growth; the 2LPT part at z = 127 is 3/7 D ~ 0.5% and is read as first
order), delta_L = i k . psi_1 spectrally, psi_2 from delta_L by `fft_2lpt(aliased=True)` on the CPU backend (90 s at 1024^3; the
dealiased path would need 1536^3 arrays). **Absolute check** against the sim's OWN sigma_8 parameter (the only usable anchor:
2LPTic renormalises its input table to `Sigma8`, so `ICs/Pk_mm_z=0.000.txt`'s normalisation is arbitrary): sim 0 0.6678 vs 0.6641
(1.0055), sim 1 0.8640 vs 0.8619 (1.0024); the excess is the 2LPT second-order content of the divergence. Evolved-field checks on the
truth (z = 0 snapshot, CIC + deconvolution on the native 1024^3 mesh): sim 0 sigma 8.16, skew +114, max 10757, 1.2% of cells above
delta = 10; sim 1 sigma 13.0, skew +105, max 13132, 1.5%.

**The forward.** The production dynamics at this spacing: 4 x 4 x 4 chunks of C = 256 + 24, the OPEN tile (8-cell 2LPT ghost layer,
mesh 320^3), 12 BullFrog steps uniform in D from 2LPT at a = 0.1, CIC, the global periodic long range (L0 solve of the smoothed 2LPT
density at the 12 source epochs on the 1024^3 -> 256^3 grid; the chunk-local solve is 1e-4 off it), chunks four at a time over the
node's four A100-40GB (jax.pmap). Same CIC + deconvolution analysis as the truth; whole box; P / P_Gadget - 1 and 1 - r per band
(power summed within the band first).

| sim 0 (Omega_m 0.176, sigma_8 0.664), k [h/Mpc] | 0.006-0.025 | 0.025-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | 1.5-2 | 2-3.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P / P_Gadget - 1 | -0.10% | -0.32% | -0.81% | -1.8% | -2.9% | -4.5% | -7.7% | -11.9% | -19% | -29% | -48% |
| 1 - r | 1.2e-7 | 1.3e-6 | 1.1e-5 | 8.7e-5 | 2.8e-4 | 8.2e-4 | 2.3e-3 | 4.8e-3 | 1.1e-2 | 2.5e-2 | 7.8e-2 |

Model field: sigma 5.97, skew +75, max 4805, 1.07% above delta = 10 (the 1x-mesh PM's deficit in the densest cells).

**Cost.** Dynamics 30 s wall for the whole box (64 chunks, 0.48 s per chunk effective, 4 in parallel) = 120 GPU-s per Gpc^3 at this
spacing on 40 GB cards, i.e. 4.8e-3 GPU-s per million evolved particles per step (ghost layer included; 2.6e-3 for a C = 512 chunk on
an 80 GB card). The harness's "forward 1103 s" is its one-off HOST-side overlap-add of the 64 chunks' 12-epoch source deposits into a
52 GB global density (840 s) plus the 12 coarse solves (58 s); in the production mosaic that stage runs on the GPUs (~3 s per
8 chunks). Not a model cost.

**Against the paper (same particle spacing, their 2x force mesh and 10 COLA steps vs our 1x mesh and 12 BullFrog steps; their
Gadget4 lightcone to z = 10.9, our Gadget-III z = 0 snapshot -- the harder epoch):** sCOLA 1% in P to k = 0.4, r > 0.999 to k = 0.6;
ours 1% to 0.1, 3% to 0.3, 4.5% to 0.5, r > 0.999 to k = 0.5 (0.9992 at 0.3-0.5, 0.998 at 0.5-0.75). The phases are comparable; the
power deficit at 0.2-0.5 was first read as the force-mesh resolution -- WRONG, see the 2x-mesh, 24-step and long-range-source runs
below: it is the 2LPT-sourced long range, and the chunk-local evolved source fixes it. In node-seconds for the dynamics: 30 s here vs ~650 s per Gpc^3 for the paper's lightcone-stopped run on 128 cores (their
numbers; a factor ~20 with the mesh difference unmatched). Sim 1 (sigma_8 0.86): below.

| sim 1 (Omega_m 0.214, sigma_8 0.862), k [h/Mpc] | 0.006-0.025 | 0.025-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | 1.5-2 | 2-3.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P / P_Gadget - 1 | -0.12% | -0.40% | -1.1% | -2.6% | -4.3% | -6.3% | -10.2% | -15.3% | -24% | -36% | -56% |
| 1 - r | 1.2e-7 | 1.2e-6 | 1.3e-5 | 1.2e-4 | 4.1e-4 | 1.2e-3 | 3.3e-3 | 7.3e-3 | 1.8e-2 | 4.0e-2 | 1.2e-1 |

Model field sim 1: sigma 8.88, skew +68, max 6774, 1.34% above delta = 10 (truth 13.0 / +105 / 13132 / 1.47%). Dynamics 23 s wall
(0.36 s per chunk; the compile cached from sim 0). Figure `figures/quijote_hr_matched_pk_r.png` (narrow shells,
`investigations/quijote_hr_matched_plot.py`, shell data `results/quijote_hr_matched_shells.json`): the power deficit crosses 1% at
k = 0.10 / 0.08 and 3% at 0.29 / 0.18 (sims 0 / 1), 1 - r crosses 1e-3 at k = 0.46 / 0.39 -- the higher-sigma_8 universe is harder
by the expected margin (more nonlinear at fixed k). Both sims: the large scales (k < 0.05) agree to 0.1-0.4% in power and 1e-6 in
1 - r, so the phases and the growth are right; everything beyond is the 1x force mesh and 12 steps.

**Time, this run vs COLA, per Gpc^3 at this particle spacing (node-seconds; theirs = 128-core node, ours = one 4-GPU node):** ours
dynamics 30 / 23 s (sims 0 / 1), a full production forward ~100 s (estimate: the source stage on the GPUs); sCOLA 64/16 to a = 1
1340, 192/16 630, lightcone-stopped 650 / 300; monolithic tCOLA 820 (their 2x mesh and 10 COLA steps throughout). 13-45x fewer
node-seconds for the forward, with their force mesh 2x finer per dimension than ours. The harness's 18 min per sim is its host-side
source assembly (not a model cost) -- a production-path rerun would make the full forward comparable to the dynamics number.

**A 2x force mesh "like they use" (same session).** `make_chunk(MF=2)` / `QH_MF=2`: the SHORT-RANGE mesh at dx / 2 (640^3 per chunk,
0.49 Mpc/h), the kernel refit at that spacing; the long range and its force window stay on the lattice mesh. Two variants, sim 0:

| k [h/Mpc] | 1x mesh (above) | 2x short-range mesh, split 7 Mpc/h unchanged (`QH_FL=4`) | 2x mesh with the split halved to 3.5 Mpc/h (`QH_FL=2`: long range F = 2, 512^3) |
|---|---|---|---|
| 0.1-0.2 | -1.8% / 8.7e-5 | -1.9% / 9.3e-5 | -2.6% / 1.5e-4 |
| 0.2-0.3 | -2.9% / 2.8e-4 | -2.8% / 3.3e-4 | -5.0% / 6.4e-4 |
| 0.3-0.5 | -4.5% / 8.2e-4 | -4.1% / 1.0e-3 | -8.3% / 2.4e-3 |
| 0.5-0.75 | -7.7% / 2.3e-3 | -6.9% / 3.0e-3 | -12.1% / 6.7e-3 |
| 1-1.5 | -19% / 1.1e-2 | -16% / 1.4e-2 | -19% / 2.5e-2 |
| 2-3.2 | -48% / 7.8e-2 | -31% / 6.4e-2 | -33% / 8.8e-2 |
| dynamics, 64 chunks, 4 GPUs | 30 s | 169 s (the 7 Mpc/h kernel spans 2x the cells on 8x the cells) | 68 s |

(records `results/quijote_hr_matched_0_b24_g8_mf2.json`, `..._mf2f2.json`; the latter's tag was renamed after the fact.)
* **The finer short-range mesh buys what a finer mesh should at k > 1 (-48 -> -31% at the top band) and NOTHING at k = 0.1-0.5.** The
  0.1-0.5 deficit is not force resolution.
* **Halving the split with the mesh made 0.1-0.5 WORSE, and that fingerprints the long range.** With sigma = 3.5 Mpc/h the long-range
  channel carries 58% of the force at k = 0.3 (11% at sigma = 7); its source is the 2LPT lattice deposited on the LATTICE mesh
  (`lpt_dep`, TSC: `scatter_multi_scan`'s default order, in the mosaic and here) with the deposit window NOT deconvolved: (k dx)^2 / 6 ~ 2.5% at k = 0.4 on a
  1 Mpc/h lattice, x 4.7 growth amplification. At the production split on a 1.95 Mpc/h lattice the Gaussian hides it (LH_LP_ORDER=2
  shifted P by 8e-4 there); at the paper's 1 Mpc/h spacing the same split reaches k ~ 0.3 and the window costs ~1% in P at 0.1-0.2.
  The designed remedy is GRAVITY_SPLIT_SOLVER sec 2.3's S-G compensation -- fit the short-range kernel against the MEASURED long-range
  chain response <R_L(k)> (deposit window included) instead of the bare Gaussian -- which production does not use (S-G0). Not built.
* The remaining candidate for 0.3-0.5 is the step count (12 BullFrog steps were tuned at dx = 1.95; FastPM's 2x arm halves its 0.3-0.5
  deficit from 10 to 40 steps): the 24-step 1x run of sim 0 below.
* **Sim 1 at the 2x short-range mesh, same split (`results/quijote_hr_matched_1_b24_g8_mf2.json`): worse than 1x at EVERY band from
  k = 0.1 to 1 in both statistics** -- P-1 / 1-r 1x -> 2x: 0.1-0.2 -2.6% / 1.2e-4 -> -2.9% / 1.4e-4; 0.2-0.3 -4.3% / 4.1e-4 -> -4.6% /
  4.9e-4; 0.3-0.5 -6.3% / 1.2e-3 -> -7.1% / 1.6e-3; 0.5-0.75 -10.2% / 3.3e-3 -> -11.8% / 4.6e-3; 0.75-1 -15.3% / 7.3e-3 -> -17.2% /
  9.8e-3; only k > 1.5 improves (-36 -> -32%, -56 -> -44% at the top band). Dynamics 198 s (sim 0: 169 s). On sim 0 the 2x mesh had
  gained 0.1-0.8 points of P at 0.3-1 while losing in 1 - r at every band; on the more nonlinear sim 1 it loses in both. **Verdict on
  "the 2x mesh like they use": at our split it is a 6x slower forward that does not move the science band, and the paper's 1% to
  k = 0.4 is not reproduced by their mesh choice alone.** The refined short range sharpens the force where the kernel spans the fine
  cells, but the Gaussian long-range channel (its 2LPT source, its TSC window on the 1 Mpc/h lattice, the 256^3 L0 operator) is the
  same in both runs and carries most of the force where the deficit starts (exp(-k^2 sigma^2 / 2) at sigma = 7 Mpc/h: 94% of the
  force at k = 0.05, 78% at 0.1, 37% at 0.2, 11% at 0.3)

**24 BullFrog steps instead of 12 (sim 0, 1x mesh, `QH_NP=24`, `results/quijote_hr_matched_0_b24_g8_np24.json`): the step count is
NOT the 0.1-0.5 deficit either.** P-1 / 1-r, 12 -> 24 steps: 0.05-0.1 -0.81% / 1.1e-5 -> -0.83% / 1.1e-5; 0.1-0.2 -1.8% / 8.7e-5 ->
-1.8% / 8.6e-5; 0.2-0.3 -2.9% / 2.8e-4 -> -2.9% / 2.6e-4; 0.3-0.5 -4.5% / 8.2e-4 -> -4.3% / 7.1e-4; 0.5-0.75 -7.7% / 2.2e-3 -> -7.1% /
1.8e-3; 0.75-1 -11.9% / 4.8e-3 -> -11.1% / 3.8e-3; 1-1.5 -19.2 -> -18.8%; the top band is slightly WORSE (-48 -> -50%: more steps
resolve more collapse that the 1x mesh then under-forces). Dynamics 48 s (30 s at 12 steps; 0.74 s per chunk). Model field
sigma 5.91, skew +74, max 5629, 1.06% above delta = 10 (12 steps: 5.97 / +75 / 4805 / 1.07%). Doubling the time resolution moves
the science band by < 0.05 points below k = 0.3 and 0.2 points at 0.3-0.5: the BullFrog schedule is converged there, as the dx = 1.95
step sweep (2026-10-15) said. Together with the 2x-mesh runs this leaves the LONG-RANGE channel as the only untested component in the
0.1-0.5 band: its 2LPT-density source (the production design; at z = 0 the 2LPT density itself is low in power by several per cent
at k = 0.1-0.3, and the Poisson solve of it drives 78% / 37% of the force at k = 0.1 / 0.2), its lattice deposit window, and the
L0 operator. The direct test: `QH_LRSRC=evolved` -- the same split, mesh and steps, the long range solved per step from the EVOLVED
core-owned density of every chunk (step-synchronous over the 64 chunks, the chunk state round-tripping through host memory; the
sourcing of a plain PM code and of sCOLA's tile PM, whose only 2LPT part is the boundary potential). Below.

**The long range sourced by the EVOLVED density (sim 0, `QH_LRSRC=evolved`, `results/quijote_hr_matched_0_b24_g8_evsrc.json`):
THE 2LPT-DENSITY SOURCE IS THE 0.1-0.5 DEFICIT.** Same split (sigma 7.03 Mpc/h), same 1x mesh, same 12 steps, same TSC deposit on
the lattice mesh and the same 256^3 L0 operator; the only change is WHAT is deposited: the evolved core-owned particles at each
step's midpoint instead of the 2LPT lattice at the same epoch.

| sim 0, k [h/Mpc] | 0.006-0.025 | 0.025-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | 1.5-2 | 2-3.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production: 2LPT-density long range, P-1 | -0.10% | -0.32% | -0.81% | -1.8% | -2.9% | -4.5% | -7.7% | -11.9% | -19% | -29% | -48% |
| evolved-density long range, P-1 | +0.01% | -0.04% | -0.15% | -0.50% | -1.2% | -2.8% | -6.1% | -10.4% | -18% | -29% | -48% |
| production, 1-r | 1.2e-7 | 1.3e-6 | 1.1e-5 | 8.7e-5 | 2.8e-4 | 8.2e-4 | 2.2e-3 | 4.8e-3 | 1.1e-2 | 2.5e-2 | 7.8e-2 |
| evolved-density, 1-r | 8e-8 | 6.7e-7 | 3.8e-6 | 2.6e-5 | 9.1e-5 | 3.1e-4 | 1.0e-3 | 2.6e-3 | 7.4e-3 | 1.9e-2 | 6.9e-2 |

* The source change removes 80% of the power deficit at k <= 0.1, 72% at 0.1-0.2, 57% at 0.2-0.3, 37% at 0.3-0.5 and 21% at
  0.5-0.75, and cuts 1 - r by 3x across k = 0.05-0.5. Nothing else in this file's sweep moved the band: the 2x mesh and the doubled
  steps changed 0.1-0.3 by < 0.1 points. Model field sigma 6.00, skew +77, max 4532, 1.07% above delta = 10 (2LPT source: 5.97 /
  +75 / 4805) -- the extra power is at the long-mode end, as it must be.
* With the evolved source the forward reads **1% in P to k ~ 0.25, 3% to 0.5, r > 0.999 to k = 0.5-0.75** against Gadget at the
  paper's particle spacing, on a 1x mesh with 12 steps: the same class as the paper's sCOLA-vs-Gadget4 marks (1% to 0.4, r > 0.999 to
  0.6, on a 2x mesh with 10 steps), and ahead of them in r.
* **Why, and why sCOLA does not pay it.** At z = 0 the 2LPT density is low in power by several per cent at k = 0.1-0.3 (it never
  collapses), and the Gaussian split at sigma = 7 Mpc/h hands the 2LPT Poisson solve 78% / 37% / 11% of the force at k = 0.1 / 0.2 /
  0.3 -- in the band where the deficit lives, with the ~4.7x growth amplification of a force error into a z = 0 density error on top.
  sCOLA's long range is ALSO 2LPT (its Dirichlet boundary potential), but its split scale is the TILE: 64 + 2 x 16 = 96 Mpc/h, so 2LPT
  sources only k < 2 pi / 96 = 0.065, where 2LPT is right to a fraction of a per cent; everything inside the tile is the evolved PM.
  Our split at 7 Mpc/h (14 at the production dx = 1.95) puts the 2LPT source two to four times deeper into the nonlinear band than
  theirs. The step-synchronous evolved source is what a plain PM code does; it is not free of communication: each chunk's coarse
  core-owned density must reach its neighbours' long-range windows every step (a nearest-neighbour halo exchange of
  (L / 4)^3 x 4 B = 1.8 MB per C = 256 chunk, 8 MB per C = 512 chunk, per step -- the same coarse-source exchange the lptbc mode's
  allreduce already does ONCE per epoch for the 2LPT deposits, done per step with the evolved deposits instead), and the chunks must
  step in lockstep (they do under pmap when one chunk sits on each GPU; with more chunks than GPUs the state round-trips through the
  host as here: 19 s per step pass for 64 x 0.7 GB, 244 s for the dynamics against 30 s chunk-sequential).
* **Cost of this run (not a model cost, a harness one):** 12 global 256^3 solves 95 s (the 64-window overlap-add into a 1024^3 density on
  GPU 0 dominates; the solve itself is ~1 s), step passes 244 s of which the dynamics is the same 30 s as before and the rest is the
  host <-> device state traffic (86 GB per pass). Forward 568 s with sim 0's compile; `results/quijote_hr_matched_0_b24_g8_evsrc.json`.
  In a one-chunk-per-GPU production layout the extra cost is the per-step coarse exchange and the per-step L0 solve (~1 s each
  per step), i.e. ~10% of a C = 512 forward.
* **What this says about the production design (both `LH_LR=global` and `lptbc` deposit the 2LPT lattice).** At the production spacing
  dx = 1.95 (sigma = 14 Mpc/h) the 2LPT source drives 78% of the force at k = 0.05 and 37% at k = 0.1, where 2LPT is more accurate than
  at 0.1-0.2, so the cost is smaller than here but NOT measured at matched k: the standing dx = 1.95 numbers vs Quijote 512^3 (-1.0% at
  k <= 0.1, -4.7% at 0.1-0.3 for the production long range, table above) are consistent with the same mechanism and the G-vs-A
  operator sensitivity in that table is the same channel. The 2LPT source was chosen so the long range could be precomputed once per
  epoch and the chunks run with no per-step coupling (`lightcone_hmc_mosaic` docstring; "LPT should enable absolute parallelism"). This
  measurement prices that choice at this spacing: ~1.3 / 1.7 / 1.7 points of P at k = 0.1-0.2 / 0.2-0.3 / 0.3-0.5 and 3x in 1 - r.
  The gradient of an evolved-source long range couples the chunks through the coarse density at every step (the standard distributed
  PM adjoint: the cotangent of the coarse density exchanged the same way); the reversible adjoint's structure is unchanged.
* **Sim 1 (sigma_8 0.86, `results/quijote_hr_matched_1_b24_g8_evsrc.json`), the same swap:** P-1 / 1-r, 2LPT source -> evolved
  source: 0.025-0.05 -0.40% / 1.2e-6 -> -0.04% / 4.8e-7; 0.05-0.1 -1.1% / 1.3e-5 -> -0.19% / 2.9e-6; 0.1-0.2 -2.6% / 1.2e-4 -> -0.67% /
  2.3e-5; 0.2-0.3 -4.3% / 4.1e-4 -> -1.7% / 9.5e-5; 0.3-0.5 -6.3% / 1.2e-3 -> -4.0% / 4.2e-4; 0.5-0.75 -10.2% / 3.3e-3 -> -8.4% /
  1.6e-3; 0.75-1 -15.3 -> -13.9%; top band unchanged (-56%). 75 / 61 / 37% of the deficit removed at 0.1-0.2 / 0.2-0.3 / 0.3-0.5 --
  the same fractions as sim 0 -- and 1 - r 4-5x lower through k = 0.5. Model field sigma 8.92, skew +68, max 5427, 1.34% above
  delta = 10 (2LPT source 8.88 / +68 / 6774; truth 13.0 / +105 / 13132). Dynamics 232 s (step passes incl. host traffic), 12 solves 95 s.
* **Next:** (i) the same evolved-source test at dx = 1.95 against Quijote 512^3 (the `bench_codes_matched_ic` data), to price the
  production configuration; (ii) the chunk-local version -- built and run the same night, below; (iii) the exchange version in the
  mosaic for one-chunk-per-GPU layouts -- unnecessary if (ii) holds, and it does.

### The sCOLA-like scheme in our split: the chunk-local Dirichlet window with the chunk's OWN evolved density as its source (2026-10-22, late)

User: "Can we try a split scheme more like what they use as an experiment? We should be able to exactly match their results at
matched cost." What sCOLA does: evolved PM inside the tile + buffer, 2LPT only through the boundary potential. The analogue in our
split, with no new solver: the production `lptbc` geometry (the chunk's coarse Dirichlet window, LR_MARGIN = 12 cells beyond the
potential window, `window_size`, J = 2; here 115^3 coarse, 111^3 interior, 51 Mpc/h beyond the 88^3 potential window) with the
source inside the window replaced by the chunk's own EVOLVED density and the 2LPT density kept beyond it and on the shell. Because
smoothing and restriction are linear this is bookkeeping on the chunk's own data, `QH_LRSRC=local` in `quijote_hr_matched_forward.py`:

    r_window = (global 2LPT coarse source, this epoch)  -  SR(2LPT deposit of the chunk's L^3 lattice)  +  SR(evolved deposit of the same particles at the step midpoint)

with SR = Gaussian smoothing (sigma 7.03 Mpc/h) + quintic Lagrange restriction on a 48-cell-padded (L + 96)^3 mesh (no wrap, as the
mosaic's `PADLR`), then `lpt_bc.local_potential` (2 V + 2 DC) with the global 2LPT potential on the J-shell, then the same
prolongation + 4th-order gradient force window as every other run. The global 2LPT coarse source and potential are per-EPOCH fields
(the production lptbc allreduce, once per epoch, no per-step traffic); the chunk needs nothing else. **No step synchronisation and no
exchange: every chunk runs its 12 steps in one scan, exactly as the production forward does.**

Gates first. (a) Geometry: with the correction off, the local solve of the global source with the global potential on the shell
reproduces the global potential on the 88^3 window to max rel 1.4e-3 (the 2 + 2 Dirichlet solver's own residual; an offset error
would be O(1)). (b) Dynamics with the correction off (`QH_LOCAL_CORR=0`, tag `local0`) vs the production run: P within 2e-5 and 1 - r
within 6e-6 at every band k >= 0.025 (+6e-4 in P in the 142-mode lowest band, the boundary residual) -- the local machinery IS the
production long range to lptbc precision. Dynamics 37 s (30 s with the precomputed global potential: the per-step Dirichlet solves).

**Result, sim 0 (`results/quijote_hr_matched_0_b24_g8_local.json`): the communication-free local scheme reproduces the global
evolved-source run to every printed digit in the science band.**

| sim 0, k [h/Mpc] | 0.006-0.025 | 0.025-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 |
|---|---|---|---|---|---|---|---|---|---|
| production (2LPT source), P-1 | -0.10% | -0.32% | -0.81% | -1.8% | -2.9% | -4.5% | -7.7% | -11.9% | -19.2% |
| evolved source, global per-step solve (exchange), P-1 | +0.01% | -0.04% | -0.15% | -0.50% | -1.23% | -2.82% | -6.07% | -10.4% | -18.1% |
| **evolved source, chunk-LOCAL (no exchange), P-1** | +0.07% | -0.04% | -0.15% | -0.50% | -1.23% | -2.82% | -6.07% | -10.4% | -18.1% |
| production, 1-r | 1.2e-7 | 1.3e-6 | 1.1e-5 | 8.7e-5 | 2.8e-4 | 8.2e-4 | 2.2e-3 | 4.8e-3 | 1.1e-2 |
| evolved, global, 1-r | 8e-8 | 6.7e-7 | 3.8e-6 | 2.6e-5 | 9.1e-5 | 3.1e-4 | 1.0e-3 | 2.6e-3 | 7.4e-3 |
| **evolved, chunk-local, 1-r** | 1.5e-7 | 6.9e-7 | 3.7e-6 | 2.6e-5 | 9.0e-5 | 3.1e-4 | 1.0e-3 | 2.6e-3 | 7.5e-3 |

* The 2LPT far field beyond the chunk's L window (23 Mpc/h of buffer + 51 Mpc/h of margin from the core edge) costs NOTHING
  measurable: the whole gain of the evolved source is inside the chunk's own window. Model field sigma 6.00, skew +77, max 4648,
  1.07% above delta = 10 (global evolved source: 6.00 / +77 / 4532).
* Cost: dynamics 52 s per Gpc^3 on four A100-80GB (0.82 s per C = 256 + 24 chunk; production 30 s, local with the 2LPT source 37 s):
  the per-step work is two TSC deposits of the chunk's 28M particles on the padded 400^3 mesh, the 400^3 Gaussian pass and
  restriction, and the 111^3 Dirichlet solve. The 2LPT deposit could be precomputed per epoch (it is the same for every forward of a
  given IC) and the Gaussian pass of the 2LPT part with it; ~10 s of the 22 s. Unchanged: the once-per-epoch global 2LPT source
  and potential (the lptbc allreduce) and everything in the IC.
* This is the production design's fix: `lptbc` already builds the Dirichlet window, the LPT shell and the smoothed-restricted 2LPT
  source windows; the only addition is the chunk's own evolved deposit in place of its own 2LPT deposit inside the window, done
  inside the chunk's step -- differentiable with the existing pieces (the deposit's custom-VJP scatter, the symmetric fixed-count
  Dirichlet solve), no cross-chunk coupling in the adjoint either. Against the paper's marks at the same particle spacing: 1% in P
  through k = 0.21 (past at 0.25), 3% to 0.39-0.46, r > 0.999 through 0.63 (past at 0.73) on a 1x mesh with 12 steps (theirs 1% to
  0.4, r > 0.999 to 0.6 on a 2x mesh with 10 steps);
  sim 1 and the 2x mesh with this scheme follow below.
* **Sim 1 (`results/quijote_hr_matched_1_b24_g8_local.json`): the same.** Chunk-local vs global evolved source, P-1 / 1-r: 0.05-0.1
  -0.19% / 2.9e-6 vs -0.19% / 2.9e-6; 0.1-0.2 -0.67% / 2.3e-5 vs -0.67% / 2.3e-5; 0.2-0.3 -1.69% / 9.6e-5 vs -1.69% / 9.5e-5; 0.3-0.5
  -4.00% / 4.3e-4 vs -4.00% / 4.2e-4; 0.5-0.75 -8.4% / 1.6e-3 both; lowest band +0.06% vs +0.01% (the boundary residual, 142 modes).
  Production was -1.1 / -2.6 / -4.3 / -6.3%. Dynamics 51 s. Model field 8.92 / +68 / 5422 / 1.34% (global evolved 8.92 / +68 / 5427).
* **2x short-range mesh WITH the local evolved source (sim 0, `QH_MF=2`, `results/quijote_hr_matched_0_b24_g8_mf2_local.json`):
  now the finer mesh pays from k = 0.2 up, and it still costs in 1 - r.** P-1 / 1-r, 1x -> 2x (both local evolved source): 0.05-0.1
  -0.15% / 3.7e-6 -> -0.20% / 3.7e-6; 0.1-0.2 -0.50% / 2.6e-5 -> -0.56% / 2.7e-5; 0.2-0.3 -1.23% / 9.0e-5 -> -1.09% / 1.1e-4;
  0.3-0.5 -2.82% / 3.1e-4 -> -2.41% / 4.4e-4; 0.5-0.75 -6.1% / 1.0e-3 -> -5.3% / 1.6e-3; 0.75-1 -10.4% / 2.6e-3 -> -9.0% / 3.9e-3;
  1-1.5 -18 -> -15%; 2-3.2 -48 -> -31%. Model field sigma 6.79, skew +67, max 3845, 1.22% above delta = 10 (1x 6.00 / +77 / 4648 /
  1.07%; truth 8.16 / +114 / 10757 / 1.2%): the 2x mesh resolves the dense cells the 1x mesh under-forces. Dynamics 128 s on this
  node's A100-80GB (169 s for the 2x run with the 2LPT source on the 40 GB cards; not the same hardware). The 1 - r cost of the 2x
  mesh is the same ~40% at 0.3-0.5 as with the 2LPT source: it is not the long range. The finer mesh adds small-scale, more
  chaotic structure that 12 steps do not place where Gadget does, so P rises toward the truth while r falls -- the step count's
  turn, with the 2x mesh: the 24-step 2x local run below.

**The paper's configuration in our split -- 2x short-range mesh, 24 steps, chunk-local evolved source (sim 0,
`results/quijote_hr_matched_0_b24_g8_mf2_np24_local.json`): their accuracy mark, reached.**

| sim 0, k [h/Mpc] | 0.025-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | 1.5-2 | 2-3.2 | dynamics |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production: 1x, 12 steps, 2LPT long range, P-1 | -0.32% | -0.81% | -1.8% | -2.9% | -4.5% | -7.7% | -11.9% | -19% | -29% | -48% | 30 s |
| 1x, 12 steps, chunk-local evolved source | -0.04% | -0.15% | -0.50% | -1.23% | -2.82% | -6.1% | -10.4% | -18% | -29% | -48% | 52 s |
| 2x, 12 steps, chunk-local evolved source | -0.05% | -0.20% | -0.56% | -1.09% | -2.41% | -5.3% | -9.0% | -15% | -21% | -31% | 128 s |
| **2x, 24 steps, chunk-local evolved source** | **-0.05%** | **-0.18%** | **-0.45%** | **-0.74%** | **-1.34%** | **-2.7%** | **-4.6%** | **-8.1%** | **-13%** | **-25%** | **228 s** |
| production, 1-r | 1.3e-6 | 1.1e-5 | 8.7e-5 | 2.8e-4 | 8.2e-4 | 2.2e-3 | 4.8e-3 | 1.1e-2 | 2.5e-2 | 7.8e-2 | |
| 1x, 12, local, 1-r | 6.9e-7 | 3.7e-6 | 2.6e-5 | 9.0e-5 | 3.1e-4 | 1.0e-3 | 2.6e-3 | 7.5e-3 | 1.9e-2 | 6.9e-2 | |
| 2x, 12, local, 1-r | 6.9e-7 | 3.7e-6 | 2.7e-5 | 1.1e-4 | 4.4e-4 | 1.6e-3 | 3.9e-3 | 9.7e-3 | 2.0e-2 | 5.4e-2 | |
| **2x, 24, local, 1-r** | **6.8e-7** | **3.7e-6** | **2.5e-5** | **8.6e-5** | **2.7e-4** | **7.7e-4** | **1.7e-3** | **4.4e-3** | **1.1e-2** | **3.6e-2** | |

* **1% in P through the narrow shell at k = 0.29 and past it at 0.34 (band averages -0.74% at 0.2-0.3, -1.34% at 0.3-0.5), 3% to
  0.63-0.73, r > 0.999 through 0.63 and past it at 0.73** (the shells are a factor 1.17 apart; "through / past" = the last shell
  within the mark / the first beyond it, `quijote_hr_matched_plot.py`'s crossing rule since 00:30, which ignores shells under 500
  modes) against Gadget-III at z = 0 on the sim's own phases -- the paper's sCOLA-vs-Gadget4 marks (1% to 0.4, r > 0.999 to 0.6,
  on their lightcone to z = 10.9, an easier epoch mix) at the same particle spacing, force mesh and a comparable step count: their
  1% mark is missed by 15-25% in k, their r mark is exceeded by one shell. Model field sigma 7.02, skew +84, max 6310, 1.22% above delta = 10
  (truth 8.16 / +114 / 10757 / 1.2%). Doubling the steps with the 2x mesh restores the phases the finer mesh had cost (1 - r
  2x/12 -> 2x/24: 1.1e-4 -> 8.6e-5 at 0.2-0.3, 4.4e-4 -> 2.7e-4 at 0.3-0.5) and halves the remaining power deficit at k >= 0.3:
  with an evolved long range the forward is step-limited where it was source-limited before, which is why 24 steps did nothing on
  the production run (its deficit was in the source) and does here.
* **Cost, node-seconds per Gpc^3 at the paper's spacing (ours = one 4 x A100-80GB node, theirs = a 128-core CPU node, their
  figures):** our dynamics 228 s (2x, 24 steps, local evolved source; 128 s at 12 steps; 52 s at 1x / 12 steps) plus the per-epoch
  2LPT source + potential stage (~6 s per 8 chunks per 12 epochs in the production mosaic; the harness's 350 + 550 s are its
  single-GPU overlap-add and host traffic, not a model cost) -- call it ~300 s for a full forward at this configuration; sCOLA
  64/16 to a = 1 1340, 192/16 630, lightcone-stopped 650 / 300 (their 2x mesh, 10 steps). **Matched accuracy at 2-4x fewer
  node-seconds, with the gradient available.** Their step count is 10 where ours is 24: BullFrog's steps are not COLA's (COLA
  subtracts the 2LPT trajectory, BullFrog is exact in 2LPT by construction); a 16-step arm would split the difference and was not run.


### The production spacing: Quijote fiducial 512^3 (dx = 1.953, split 14 Mpc/h) with the same variants (2026-10-23, 00:15)

User: "How would this impact time and performance in the 512^3 / Gpc case?" The harness at `QH_RES=512` on the cached Quijote
fiducial-0 arrays (`psi_1` = `gp_grid_512`, own phases; `psi_2` from `gravity_split_quijote`; truth = the CIC-deconvolved z = 0
snapshot; sim dir `fid512`; absolute checks: sigma_8 0.9995 of the band-limited expectation, truth sigma 6.90 / skew +43 / max 2130 /
1.49% above delta = 10), 2 x 2 x 2 chunks of C = 256 + 24 with the 8-cell ghost layer, one A100-80GB node.

| fid512, P/P_Gadget - 1 | 0.025-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 |
|---|---|---|---|---|---|---|---|---|
| production: 1x mesh, 12 steps, 2LPT long range | -0.14% | -0.48% | -1.30% | -2.97% | -6.9% | -14.0% | -23.1% | -39% |
| 1x, 12, chunk-local evolved source | +0.11% | -0.07% | -0.99% | -2.78% | -6.7% | -13.9% | -23.0% | -39% |
| 1x, 24, local | +0.11% | -0.06% | -0.99% | -2.78% | -6.8% | -14.1% | -23.5% | -40% |
| 2x mesh (0.98 Mpc/h), 12, local | +0.03% | -0.10% | -0.31% | -0.97% | -2.57% | -5.7% | -9.9% | -18% |
| **2x mesh, 24, local** | **+0.03%** | **-0.08%** | **-0.24%** | **-0.76%** | **-2.03%** | **-4.7%** | **-8.6%** | **-18%** |
| 1 - r: production | 7.4e-6 | 5.3e-5 | 3.1e-4 | 8.7e-4 | 2.5e-3 | 7.6e-3 | 1.8e-2 | 5.4e-2 |
| 1 - r: 1x, 12, local | 6.9e-6 | 4.8e-5 | 2.8e-4 | 8.0e-4 | 2.4e-3 | 7.2e-3 | 1.8e-2 | 5.2e-2 |
| 1 - r: 2x, 24, local | 7.0e-6 | 5.1e-5 | 3.2e-4 | 9.2e-4 | 2.4e-3 | 6.2e-3 | 1.4e-2 | 3.7e-2 |

* **At dx = 1.95 the 2LPT-sourced long range costs the LOW end only**: the local evolved source takes k = 0.05-0.1 from -0.48% to
  -0.07% and 0.1-0.2 from -1.30% to -0.99%, and leaves 0.2-0.5 alone (-2.97 / -6.9 -> -2.78 / -6.7). With sigma = 14 Mpc/h the 2LPT
  Poisson solve drives 78% of the force at k = 0.05 and 37% at 0.1, where 2LPT is nearly right; the 0.2-0.5 deficit at this spacing
  is the 1.95 Mpc/h force mesh: 24 steps on the 1x mesh change nothing (-0.99 / -2.78 / -6.8), the 2x mesh (0.98 Mpc/h, the HR
  run's 1x) takes 0.1-0.2 / 0.2-0.3 / 0.3-0.5 to -0.31 / -0.97 / -2.57% and 24 steps on it to -0.24 / -0.76 / -2.03%.
* **The phases are set by the particle sampling, not by any of this**: 1 - r at 0.1-0.2 is 2.8-3.2e-4 in every variant (the HR runs
  give 2.6e-5 with the same force structure), so the 512^3 forward's r > 0.999 holds to k ~ 0.3 whatever the mesh and steps. The
  2x / 24 / local 512^3 forward matches the HR 1x / 12 / local forward in P (-0.24 / -0.76 / -2.0 vs -0.50 / -1.23 / -2.8) at 1/8 the
  particles, and trails it 10x in 1 - r.
* **Time at the production spacing (compile-warm repeat, the second group of 4 chunks x 2 = one Gpc^3; `run_chain_fid512_timing.sh`):**

  | fid512, dynamics per Gpc^3 (8 chunks of C = 256 + 24, 4 GPUs) | per Gpc^3 | vs production |
  |---|---|---|
  | production: 1x, 12 steps, precomputed 2LPT long range | 1.8 s | 1 |
  | 1x, 12, chunk-local evolved source | 5.6 s | 3.1x |
  | 2x mesh, 12, local | 12.6 s | 7x |
  | 2x mesh, 24, local | 30 s | 17x |

  The local scheme's extra 3.8 s per Gpc^3 is two deposits of 28M particles on a 400^3 padded mesh, the Gaussian pass and restriction,
  and a 111^3 Dirichlet solve per chunk-step, 96 chunk-steps per Gpc^3; the 2LPT deposit and its smoothing (about half) are the same
  for every forward of a given IC and could be precomputed per epoch. **For the production C = 512 + 32 chunk (one per GPU; forward
  11.0 s = IC 5.9 + 2LPT source 2.3 + dynamics ~2.8, gradient 18.6 s on the 2 x 2 x 1 run of 2026-10-21):** the per-step work scales
  with the particles (6.8x), the padded mesh (672^3 / 400^3 = 4.7x) and the Dirichlet window (191^3 / 111^3 = 5.1x) against 8x fewer
  chunks, so the local evolved source adds an estimated 3-4 s to the forward (11 -> ~15 s, +35%) and 4-6 s to the gradient (18.6 ->
  ~24 s), for the k < 0.2 gain above (-0.48 -> -0.07% at 0.05-0.1, -1.3 -> -1.0% at 0.1-0.2) and nothing at 0.2-0.5. The 2x mesh
  on top is another ~+11 s per Gpc^3 of dynamics (forward ~25 s) for -0.31 / -0.97 / -2.6% at 0.1-0.2 / 0.2-0.3 / 0.3-0.5; with 24
  steps ~+28 s (forward ~45 s) for -0.24 / -0.76 / -2.0%. These are extrapolations from the C = 256 measurements, not C = 512
  measurements.

* **Cost at matched accuracy, the two spacings side by side (dynamics per Gpc^3, one 4 x A100 node):** 1% in P through k = 0.14
  and r > 0.999 to 0.25 for 5.6 s (512^3, local); 1% through 0.28 and r > 0.999 to 0.25 for 30 s (512^3, 2x, 24, local); 1%
  through 0.21 and r > 0.999 through 0.63 for 52 s (1024^3, local); 1% through 0.29 and r > 0.999 through 0.63 for 228 s (1024^3,
  2x, 24, local). sCOLA's claim (1% to 0.4, r > 0.999 to 0.6) needs the 1024^3 particle sampling for the r part -- no 512^3
  configuration reaches r > 0.999 past k ~ 0.3 -- and the 2x mesh + 24 steps for the P part, i.e. ~300 s of node time per Gpc^3 for
  the full forward against their 650 (lightcone-stopped) to 1340 (to a = 1) node-seconds.



### No split at all: the whole force from a Dirichlet Poisson multigrid solve on the chunk mesh with 2LPT boundary values (2026-10-23, 00:25)

User: "Can we try without the split and with LPT BCs and a poisson V-cycle only?" -- the literal sCOLA structure (their DST solve on the
tile with a 2nd-order PT boundary potential), with our multigrid in place of the DST. `QH_LRSRC=nosplit`: per chunk per step, CIC
deposit of the evolved particles + the 2LPT ghost shell on the chunk's open force mesh (Lm = 320, interior 319^3 = 5 x 2^6 - 1, the
form the Dirichlet V-cycle coarsens), `lpt_bc.local_potential` (the production 4th-order operator by defect correction over V-cycles,
`QH_NS_NV` + `QH_NS_NDC` cycles) with the 2LPT potential on the J = 2 shell (the global periodic solve of the UNSMOOTHED, restricted
2LPT density, quintic-prolonged to the fine shell: small-scale boundary errors decay harmonically over the 32 cells of ghost + buffer),
force = -grad4 phi, CIC gather. No Gaussian split, no short-range kernel, no coarse long range. Gate: the no-split acceleration vs the
split one from the same state at step 0, core particles of chunk 0: rms rel 5.2e-3 (the two discretisations' intrinsic difference;
a geometry or sign error is O(1)).

| sim 0, P-1 / 1-r | 0.025-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | dynamics |
|---|---|---|---|---|---|---|---|---|
| split, chunk-local evolved source (1x, 12) | -0.04% / 6.9e-7 | -0.15% / 3.7e-6 | -0.50% / 2.6e-5 | -1.23% / 9.0e-5 | -2.82% / 3.1e-4 | -6.1% / 1.0e-3 | -10.4% / 2.6e-3 | 52 s |
| **no split, 4 V + 4 DC** | -0.37% / 1.7e-5 | -0.47% / 2.5e-5 | -0.62% / 6.9e-5 | -1.28% / 1.9e-4 | -2.86% / 5.5e-4 | -6.1% / 1.6e-3 | -10.5% / 3.8e-3 | 63 s |
| no split, 8 V + 8 DC | -0.38% / 1.7e-5 | -0.47% / 2.5e-5 | -0.62% / 7.0e-5 | -1.28% / 1.9e-4 | -2.86% / 5.6e-4 | -6.1% / 1.6e-3 | -10.5% / 3.8e-3 | ~100 s |

* **Same power as the split from k = 0.2 up (the force mesh and steps are the same), WORSE below it and 2-7x worse in 1 - r at every
  band**: -0.37 / -0.47% at 0.025-0.05 / 0.05-0.1 where the split's local scheme reads -0.04 / -0.15%. **8 + 8 cycles reproduce 4 + 4
  to every printed digit, so this is not solver residual: it is the boundary.** The fine-mesh window's J-shell is 8 + 24 = 32 cells
  = 31 Mpc/h from the core, and its values are the 2LPT potential, which carries the 2LPT density's amplitude error (half a per cent
  at k = 0.05-0.1, more above) on the long modes. A boundary error at wavenumber k decays into the window as exp(-k d): at k = 0.05
  that is 0.21 at the core edge, and the ~4.7x growth amplification of a force error into a z = 0 density error turns a 0.1% potential
  error into the -0.5% in P measured. The split keeps the long range on the COARSE Dirichlet window, whose boundary sits 51 Mpc/h
  beyond the potential window, 82 Mpc/h from the core: exp(-0.05 x 82) = 0.017, 12x less boundary influence, at the cost of a 115^3
  coarse solve instead of fine-mesh cells. Pushing the fine-mesh boundary out that far would cost (82 / 31)^3 ~ 18x the fine cells.
  This is the structural reason to keep the split: the long range's window can be large because it is coarse. (sCOLA's tiles have the
  same structure with the boundary 24 Mpc/h from the core -- the "sub-box bump" they report at k = 2 pi / 96 = 0.065 is this
  boundary term; here it reads -0.4% at 0.025-0.1 with no bump because our window is 312 Mpc/h, not 96.)
* Model field sigma 5.94, skew +77, max 5649, 1.05% above delta = 10 (split local 6.00 / +77 / 4648). Dynamics 63 s per Gpc^3 at
  4 + 4 (a 319^3 Dirichlet multigrid per chunk-step), ~100 s at 8 + 8 (not timed separately; the run overlapped another).
* **2x mesh, 24 steps, no split (`results/quijote_hr_matched_0_b24_g8_mf2_np24_nosplit.json`; 639^3 interior per chunk, 4 + 4;
  force gate vs the split 1.5e-2 rms):**

| sim 0, P-1 / 1-r | 0.025-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | 2-3.2 | dynamics |
|---|---|---|---|---|---|---|---|---|---|---|
| split, local evolved source, 2x, 24 | -0.05% / 6.8e-7 | -0.18% / 3.7e-6 | -0.45% / 2.5e-5 | -0.74% / 8.6e-5 | -1.34% / 2.7e-4 | -2.7% / 7.7e-4 | -4.6% / 1.7e-3 | -8.1% / 4.4e-3 | -25% | 228 s |
| **no split, 2x, 24** | -0.35% / 1.6e-5 | -0.39% / 2.5e-5 | **-0.30% / 6.8e-5** | **-0.51% / 1.8e-4** | **-1.08% / 5.0e-4** | -2.4% / 1.3e-3 | -4.4% / 2.8e-3 | -8.0% / 6.6e-3 | -26% | 480 s |

  * **In P the no-split run is the better one from k = 0.1 to 1 (by 0.15-0.25 points at 0.1-0.5) and the worse one below 0.1 (the
    boundary term, -0.35 / -0.39% vs -0.05 / -0.18%); in 1 - r it is worse at every band, 2x at 0.2-0.5 and 7x at 0.05-0.1.** Model
    field sigma 6.97, skew +84, max 6446, 1.22% above delta = 10 (split 7.02 / +84 / 6310 / 1.22%).
  * The P gain at 0.1-0.5 is a statement about the SPLIT, not about Dirichlet solves: the no-split force has one consistent CIC
    deposit on the 2x mesh, whereas the split's long range is still sourced through the TSC deposit on the 1x lattice mesh with its
    window undeconvolved -- (k dx)^2 / 4 ~ 2-6% of the long-range share at k = 0.3-0.5 -- the GRAVITY_SPLIT_SOLVER sec 2.3 S-G
    compensation item flagged in the 2x-mesh analysis above. The no-split run puts a number on it: ~0.2 points of P at 0.2-0.5.
  * The 1 - r loss at 0.2-0.5 is not the boundary (exp(-0.3 x 31) ~ 1e-4 there): it is the fine-mesh force itself -- the 4th-order FD
    Laplacian + gradient with CIC on the mesh vs the split's fitted isotropic Gaussian-sum kernel -- whose mesh-scale errors move
    particles and decorrelate the intermediate scales through mode coupling. The gate's 1.5e-2 rms force difference (5e-3 at 1x) is
    this term. A plain PM force on a fine mesh is a worse small-scale force than the kernel short range, at 2.1x the cost
    (480 vs 228 s: the 639^3 multigrid per chunk-step).
  * **Verdict on "without the split, LPT BCs, V-cycle only":** it runs, it is gated, and it is not better: equal-to-slightly-better
    power at 0.1-1 (fixable in the split by deconvolving the long-range source window), worse power below 0.1 and worse phases
    everywhere, for twice the time. The split with the chunk-local evolved source keeps the long range's boundary far away on a coarse
    grid and the short range on an isotropic kernel; that combination is what the comparison favours.



### The spec that exceeds sCOLA's marks: mesh x steps with the chunk-local evolved source, 1024^3 (2026-10-23, 00:30-03:00)

User: "Use the time remaining on this node to find what spec we require to exceed COLA's claimed values" (1% in P past k = 0.4,
r > 0.999 past 0.6). All runs sim 0, chunk-local evolved source, `results/quijote_hr_matched_0_b24_g8_*_local.json`; "through /
past" = the last narrow shell within the mark / the first beyond (shells a factor 1.17 apart, >= 500 modes).

| mesh / steps | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 1-r at 0.1-0.2 / 0.2-0.3 / 0.3-0.5 | 1% through/past | r > 0.999 through/past | dynamics |
|---|---|---|---|---|---|---|---|---|
| 1x / 12 | -0.50% | -1.23% | -2.82% | -6.1% | 2.6e-5 / 9.0e-5 / 3.1e-4 | 0.21 / 0.25 | 0.63 / 0.73 | 52 s |
| 1x / 24 | -0.45% | -1.09% | -2.45% | -5.3% | 2.4e-5 / 8.1e-5 / 2.5e-4 | 0.21 / 0.25 | 0.63 / 0.73 | 80 s |
| 2x / 12 | -0.56% | -1.09% | -2.41% | -5.3% | 2.7e-5 / 1.1e-4 / 4.4e-4 | 0.21 / 0.25 | 0.54 / 0.63 | 128 s |
| 2x / 24 | -0.45% | -0.74% | -1.34% | -2.7% | 2.5e-5 / 8.6e-5 / 2.7e-4 | 0.29 / 0.34 | 0.63 / 0.73 | 228 s |
| **2x / 24, 2LPT start a = 0.05 (z = 19)** | **-0.23%** | **-0.34%** | **-0.71%** | **-1.84%** | **2.3e-5 / 8.2e-5 / 2.8e-4** | **0.46 / 0.54** | **0.63 / 0.73** | **228 s** |
| 2x / 48 | -0.42% | -0.65% | -1.06% | -1.96% | 2.4e-5 / 8.3e-5 / 2.45e-4 | 0.34 / 0.39 | 0.73 / 0.85 | 459 s |
| 2x / 24, start a = 0.025 (z = 39) | -0.22% | -0.27% | -0.54% | -1.57% | 3.5e-5 / 1.5e-4 / 4.8e-4 | 0.46 / 0.54 | 0.54 / 0.63 | 229 s |
| 2x / 48 from a = 0.05, 3x / 24 from a = 0.05, sim 1 crosses | (fallback sbatch 60149525, `slurm/quijote_hr_fill.sbatch`) | | | | | | | |

* **The 2LPT start epoch is the biggest lever at this spacing, and it is free.** Starting at a = 0.05 instead of the production
  a = 0.1 halves the power deficit at every band from 0.1 to 1 at the same 24 steps and the same 228 s (0.2-0.3: -0.74 -> -0.34%;
  0.3-0.5: -1.34 -> -0.71%; 0.5-0.75: -2.7 -> -1.84%; 0.75-1: -4.6 -> -3.7%) with 1 - r unchanged (2.5e-5 / 8.6e-5 / 2.7e-4 ->
  2.3e-5 / 8.2e-5 / 2.8e-4). Model field sigma 7.08, skew +82, max 6810, 1.23% above delta = 10. **This exceeds sCOLA's 1% mark**
  (-0.71% at 0.3-0.5 and -1.84% at 0.5-0.75 put the 1% crossing near k = 0.5). The a = 0.1 default was set on dx = 1.95 vs Quijote
  512^3 (2026-10-15, "late start beat a = 0.01 / 16 steps"); at dx = 0.98 the 2LPT truncation error at the start (third order in
  the displacement, 8x smaller for half the growth) is what the late start was paying, and the 24-step schedule has the time
  resolution to use the earlier start. Whether the production spacing also prefers a = 0.05 is tested on fid512 below.
* **At the production spacing (fid512, dx = 1.95) the earlier start is a TRADE on the 1x mesh and a gain on the 2x mesh**
  (`results/quijote_hr_matched_fid512_b24_g8_a0.05*.json`, P-1 / 1-r at 0.1-0.2 / 0.2-0.3 / 0.3-0.5):
  production 1x / 12 / 2LPT source: a = 0.1 -1.30 / -2.97 / -6.9% and 3.1e-4 / 8.7e-4 / 2.5e-3 -> a = 0.05 -1.58 / -3.52 / -7.9% and
  1.6e-4 / 4.8e-4 / 1.8e-3 (worse power, 2x better phases); 1x / 12 / local: -0.99 / -2.78 / -6.7 and 2.8e-4 / 8.0e-4 / 2.4e-3 ->
  -1.32 / -3.36 / -7.8 and 1.3e-4 / 4.2e-4 / 1.7e-3 (the same trade); 2x / 24 / local: -0.24 / -0.76 / -2.03 and 3.2e-4 / 9.2e-4 /
  2.4e-3 -> **-0.05 / -0.33 / -1.27** and 3.9e-4 / 1.2e-3 / 3.0e-3 (power 2-3x closer, phases 20-30% worse). Reading: a late
  2LPT start injects the correct 2LPT power at z = 9 that a 1.95 Mpc/h force mesh is too soft to grow on its own, so on the 1x mesh
  the late start compensates the mesh (the 2026-10-15 conclusion, judged on P) at the price of phases; a finer mesh does not need
  the compensation and the earlier start wins in P. The production default (a = 0.1, 1x, 12 steps) stays; **any configuration with
  a 2x mesh or dx <= 1 should start at a = 0.05**, and the choice should be made on both P and r, never P alone.
* **48 steps from a = 0.1 (459 s): less power than the free earlier start, the best phases.** 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75:
  -0.42 / -0.65 / -1.06 / -1.96% (24 steps: -0.45 / -0.74 / -1.34 / -2.7; 24 steps from a = 0.05: -0.23 / -0.34 / -0.71 / -1.84),
  1 - r 2.4e-5 / 8.3e-5 / 2.45e-4 / 6.5e-4 (24: 2.5e-5 / 8.6e-5 / 2.7e-4 / 7.7e-4; 24 from a = 0.05: 2.3e-5 / 8.2e-5 / 2.8e-4 /
  8.5e-4). Model field sigma 7.05, skew +88, max 6854, 1.22% above delta = 10. Doubling the steps again halves the 0.3-0.5 gap
  (-1.34 -> -1.06) and takes 1 - r at 0.5-0.75 down 16%; the earlier start halves it further for nothing. The two levers are
  independent in what they fix (time resolution of the placed structure vs the 2LPT truncation at the start), so 2x / 48 from
  a = 0.05 is the expected best of this family (queued in the fallback job).
* **a = 0.025 at 24 steps trades the other way: more power (-0.27 / -0.54 / -1.57% at 0.2-0.3 / 0.3-0.5 / 0.5-0.75) but 1 - r 1.5-1.8x
  WORSE than a = 0.05 (1.5e-4 / 4.8e-4 / 1.3e-3 vs 8.2e-5 / 2.8e-4 / 8.5e-4), worse even than a = 0.1.** Model field sigma 7.11,
  skew +80, max 6317, 1.25% above delta = 10. Twice the growth to cover with the same 24 D-uniform steps puts the early steps where
  the small-scale structure forms, and they misplace it: an earlier start needs more steps. At 24 steps the optimum is a = 0.05
  (P halved, r unchanged); 2x / 48 from a = 0.025 and 2x / 36 from a = 0.05 are queued in a second batch job to map the ridge.

* **Mesh and steps interact.** On the 1x mesh, doubling the steps buys 0.14 / 0.37 points at 0.2-0.3 / 0.3-0.5 and 20% in 1 - r; on
  the 2x mesh it buys 0.35 / 1.07 points and takes 1 - r from worse-than-1x back to 1x's level. The finer mesh resolves more
  small-scale (chaotic) structure whose placement needs the time resolution; with 12 steps it adds power but misplaces it (r drops),
  with 24 it is placed. The remaining gap to the 1% mark at 0.4 is 0.3 points at 0.3-0.5; the 2x / 48 run tests whether the step
  count alone closes it, the 3x / 24 run whether the mesh does.
* The 1x / 24 model field: sigma 5.94, skew +78, max 6196, 1.06% above delta = 10.

* What this run is NOT: a lightcone, their Gadget4, or their ICs -- it is the same test the Quijote matched-IC harness has always
  been, now at their resolution and with their long-range structure. The sub-box bump they see at k = 2 pi / 96 = 0.065 has no
  analogue here (the bands at 0.05-0.1 read -0.18%); our tiles are 500 Mpc/h with 23 Mpc/h buffers and 8-cell 2LPT ghosts. -- the finer short-range mesh cannot touch it.

## Exact lightcone crossing and the chunk-wise stop (2026-11-10)

User: "work now on the exact lightcone crossing and accelerating the full lightcone mosaic by chunk-wise timing". Both in
`hyppm/lightcone/lightcone_hmc_mosaic.py` (forward, adjoint and the reverse-pass reconstruction share one weight function, `cross_weights`).

**Crossing rule (`LH_LC_CROSS`, pinned per run as `crossing`; DEFAULT `hermite` for new runs, runs stamped before keep `linear`).** The crossing
used to be solved on the CHORD (x0, p0) -> (x1, p1) of a step. BullFrog's step is drift-kick-drift with drift halves exactly dD / 2 and p = dx/dD
(checked on the schedule). Three rules on the bracket ends, xl = X(t) . (x0, p0, x1, p1), pl = P(t) . (...), t the D-fraction: `linear` (chord),
`dkd` (the integrator's own path, kink at the kick, pl = p0 / p1), `hermite` (the cubic matching positions and velocities at both ends). The
adjoint (`crossing_vjp`) is generic: lambda from the implicit crossing time with d xl/dt, d pl/dt of the rule.
Interpolation error ALONE (`investigations/lc_cross_accuracy.py`, `results/lc_cross_accuracy.json`): one C = 128 open chunk run with 64 steps (PGD
off, observer 500 Mpc/h below), its state kept at the 8- and 16-step boundaries, each rule applied to those exact bracket ends vs the 64-step
crossing (core particles, Mpc/h; the LOS RSD shift itself has rms 3.27):

| rule | steps | position rms / p99 / max | LOS RSD-shift error rms / p99 |
|---|---|---|---|
| linear | 8 | 0.008 / 0.039 / 0.15 | 0.022 / 0.091 |
| dkd | 8 | 0.002 / 0.009 / 0.05 | 0.066 / 0.296 |
| **hermite** | 8 | **0.0004 / 0.001 / 0.01** | **0.005 / 0.017** |
| linear | 16 | 0.003 / 0.016 / 0.05 | 0.009 / 0.039 |
| hermite | 16 | < 0.001 | 0.001 / 0.003 |

The chord was already a ~1%-of-a-cell effect (~1e-3 in P at k ~ 1): exactness here is hygiene, not an accuracy lever. dkd's piecewise-constant
velocity triples the RSD error (and on true bracket ends its path is discontinuous at mid-step). FD gradient gate (`gate_lc_grad_fd_smooth.py`,
LH_OBSZ=-2 so the stop is active): hermite 5.2e-4 / 1.4e-3, linear 5.1e-4 / 8.8e-4 (`results/gate_lc_grad_fd_smooth_lptbc_C256B32_2x2x1_G8_crosshermite_obsz-2.json`
and the linear twin).

**Chunk-wise stop (`LH_LC_STOP`, default 1; exact, not pinned).** A chunk's step k runs only while one of its particles has not crossed (`lax.cond`
per device); the reverse pass skips the same steps (k <= max crossing bracket, recovered from `bb`). The forward's B_k precompute skips epochs the
chunk can no longer reach (`geo_kmax`: r(D_k) >= nearest distance of the chunk mesh to the observer - `LH_LC_MARGIN` 80 Mpc/h), the dynamics stop is
capped there and the driver's existing "never crossed" assertion guards the margin. Gate (`investigations/lc_stop_gate.py`): stop on vs off agrees
to the run-to-run noise floor (same config twice: galaxy 5.1e-6, gradient 4.0e-4 rel; stop on vs off 5.0e-6 / 3.8e-4 at C = 128, 7.5e-6 / 3.3e-4
at C = 512). Production chunk (C = 512 + 24, 1x / 8 + fused in-loop PGD + potential-FoG HEFT, one A100-80GB, warm; `results/lc_stop_gate_c512_*.json`):

| observer | steps run | forward | gradient |
|---|---|---|---|
| inside the tile | 8 | 7.24 s | 15.93 s |
| 1 Gpc/h below | 7 | 7.26 s | 14.60 s |
| 3 Gpc/h below, stop OFF | 8 | 7.28 s | 15.89 s |
| 3 Gpc/h below | 4 | 5.77 s | 10.62 s |
| 4.5 Gpc/h below | 2 | 5.25 s | 8.50 s |

~0.33 s forward and ~1.25 s gradient per step; the forward's remaining ~4.6 s is ICs + painting (step-independent). Full-sky cone to R = 5 Gpc/h at
8 steps from a = 0.1: the tiles need 3.5 of 8 steps on average (44%, incl. an 80 Mpc/h margin; `lightcone_mosaic_cost_model.py` geometry) ->
per tile ~5.8 s forward / ~10.4 s gradient instead of 7.2 / 15.9 (-21% / -35%, fwd + grad -30%): 720 tiles 3.2 GPU-h instead of 4.6 per
forward + gradient. Partial-sky / deep footprints gain more (far tiles), tiles containing the observer nothing. Not done: the backward's B_k
VJP (bwd_end) still runs every epoch (zero cotangent beyond the stop) -- the next ~0.1-0.2 s per skipped epoch. `lightcone_mosaic.py` (the
forward-only reference of `gate_lc_speed_equivalence.py`) keeps the chord: expect ~1e-3-level differences there under the hermite default.

**Production wiring and the precompute adjoint (same day; user: "wire up to production default in forward and grad. Look into the precompute
adjoint savings").** Both switches are module defaults on every path that steps or reverses the N-body: the forward (`dynamics_lc`, used by
`chunk_fwd` and the combined-mode `fwd_c`), the fused backward (`chunk_bwd`) and the lean 3-call backward (`bwd_nbody` / `bwd_end`), all through
`back_lc`; the production driver (`lightcone_map_sharded.py`) stamps `crossing` via `pin_run` (new runs hermite, resumed runs keep theirs). No
production launcher sets `LH_LC_*` or `LH_NP`. The precompute adjoint (`make_prep_vjp`, `LH_PREP_SKIP=1` default, used at all three VJP sites) is now
an epoch-wise scan that accumulates the psi cotangents and skips every epoch whose cotangent is exactly zero (the epochs the stop never stepped).
Gate: skip on vs off at C = 128 (observer 1 Gpc/h off-box) 5.8e-6 galaxy / 3.5e-4 gradient rel = the noise floor; C = 512 vs the stop-off run
1.2e-5 / 3.4e-4. **Savings are small: ~0.045 s per skipped epoch** (C = 512 gradient 10.62 -> 10.48 s at 3 Gpc/h, 8.50 -> 8.23 s at 4.5 Gpc/h;
in-tile 15.93 -> 15.97 s, no cost when nothing is skipped). The B_k adjoint is a deposit + restriction + far-field transpose per epoch, cheap
next to a step's force adjoint (~1.2 s). What is left of a far tile's gradient (8.2 s at 2 of 8 steps) is the step-independent part -- the
FFT-free IC adjoint and the HEFT painting adjoint -- not the dynamics.
