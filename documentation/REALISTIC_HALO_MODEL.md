# REALISTIC_HALO_MODEL.md -- a tracer that meets real data where it is

**Date opened:** 2026-10-01. **Status:** PLAN + execution log (sec 7). **Motivation:** `DESI_BGS_REAL_DATA_TEST.md`
-- the first lightcone MAP on DESI DR1 BGS fits the data well (`r = 0.93` at `k < 0.06`) but does it by shrinking the
initial conditions (IC amplitude in the footprint ~0.8 at `k < 0.06`) and losing 23% of the abundance, because the
tracer has no free parameters and the IC is the only lever. This file is the redesign: what the current tracer is,
exactly; why it fails on BGS; the physics it leaves out; the layered model that replaces it; and the order of work
with a decider per step.

Design principle, one line: **physics in the halo layer (where simulations and theory give strong priors), freedom in
the galaxy layer (where we know little), a bounded remainder for everything else -- and every new freedom LINEAR and
profiled analytically, so it costs no sampler dimensions and takes the bias job away from the ICs.**

---

## 1. The current tracer, exactly (code as of 2026-10-01)

It is a **Lagrangian excursion-set field, not a halo catalogue**: no discrete objects, centres or per-object masses
exist anywhere. Each Lagrangian cell carries a probability of belonging to a collapsed region of each mass; that
weight rides its particle to the lightcone and is deposited.

Code: `hyppm/tracer/halo_surrogate.py` (ladder, gates, peak weight), `hyppm/tracer/hs_collapse_anneal.py:
load_collapse_config` (constants), `hyppm/lightcone/chunk_hmc_mosaic.py:make_chunk` (`prefix`, `level_weight`),
`hyppm/lightcone/lightcone_hmc_mosaic.py:paint` (lightcone RSD + FoG).

0. **Input.** `delta_L(q)` at unit growth on the `dx = 1.953 Mpc/h` lattice of each chunk. On the lightcone every cell
   is first rescaled by its own particle's crossing growth, `delta_L D(a_cross)/D(1)` (`lightcone_hmc_mosaic.py`
   `paint`), i.e. an effective barrier `delta_c / D(z)`.
1. **Mass ladder.** `sigma_l = 0.863 x 1.6^{(l - l_min)/3} Mpc/h` from repeated 3-tap smoothing passes (decimate x2
   once `sigma >= 2` cells); masses by variance matching, `S_l = Var(delta_l) -> M_l`, a factor 1.6 per level. Levels
   -2..13 are computed (`1.9e12 -> 2.6e15 Msun/h`, `results/HS_S0_GATES_res128.json`); **only levels 4-13 are
   painted (`M_l >= 3.7e13`).**
2. **Gate.** `g_l = Phi((delta_l - B_l)/tau_l)`, `B_l = delta_c = 1.686` (flat spherical collapse; SMT rejected in
   HALO_SURROGATE_RESULTS sec 34), `tau_l^2 = sigma_B^2 + S_unres,l` (pooled measured barrier scatter + sub-grid
   variance).
3. **First crossing (cloud-in-cloud).** `p_l = g_l prod_{l' > l} (1 - g_l')` = probability that the cell's LARGEST
   collapsed scale is `l`; log-space, two streaming passes, `log_ndtr` throughout.
4. **Peak weight.** `w_l = p_l Phi(-J1/rms) Phi(J2/rms) Phi(-J3/rms)`, `J` the invariants of the DENSITY Hessian
   `d_i d_j delta_l` -- a smooth "peak, not ridge" factor in [0, 1]. Applied to the deposit only: probabilities still
   close exactly, but **the deposited weight is no longer a count**.
5. **Prolongation / ownership.** Coarse-level weights prolonged to the fine lattice (cubic B-spline, `/8^n`);
   multiplied by the chunk-core ownership mask.
6. **Galaxy weight per particle.** `W(q) = sum_l b_l w_l(q)` with ten FIXED coefficients
   `b = {C4: 60.0, C5: 21.9, C6: 15.1, C7: 9.0, C8: 16.7, C9: 42.6, C10: 60.1, C11: 62.5, C12: 61.9, C13: 68.2}`,
   fitted once (`results/HS_GALRSD_real2_raw_pwhessian_sc_gfsat.json`) to a Quijote z = 0 HOD with
   `log M_min = 13.33`, `n_bar = 3e-4`, `f_sat = 0.30`.
7. **Positions and RSD.** The particle's BullFrog lightcone crossing `(x_l, p_l, D_l)`; redshift space
   `s = x + (p . r_hat) a D'(D) r_hat` (radial).
8. **Fingers of God.** Every particle, at every level, is displaced along `r_hat` by `n_{q,l} sigma_los,l` with
   `sigma_los,l = sqrt(f_sat) sigma_add(M_l) = 0.552 x (2.5 ... 8.2) = 1.39 ... 4.54 Mpc/h`. `sigma_add` was measured
   on z = 0 halo MEMBER particles; it has no redshift dependence. **`n_{q,l}` is ONE FROZEN standard-normal draw per
   particle per level (`PRNGKey(777)`).** (The z = 0 box path uses an exact Gaussian LOS smear instead.)
9. **Deposit + likelihood.** Each level deposited at its displaced positions, summed, chunks overlap-added. Data in
   model units `d = gbar(r)(1 + delta_g)`, `gbar(r)` the model's own expected abundance from prior draws; real-space
   Gaussian noise `sigma^2 = gbar kappa / lambda`; multiscale taper.

**Free quantities: the initial field only.**

## 2. Why it fails on BGS

`DESI_BGS_REAL_DATA_TEST.md` sec 3-4 measures the symptoms (`b_BGS ~ 0.83 b_tracer`; IC shrinkage in the footprint;
abundance 0.72 vs 0.93; FoG too strong expected). The structural reasons underneath:

* **The `b_l` are not physical, so they cannot be reasoned into a new population.** Non-monotone in mass
  (60 -> 9 -> 68); the product of a basis with `cond ~ 3.4e3`, fitted with an objective that is FLAT in the HOD shape
  (HALO_SURROGATE_RESULTS sec 36), while each level's weight spreads over ~2 levels and the level-to-mass mapping is
  compressed 2x (sec 42.2). They encode "how to reproduce one mock's field", not "galaxies per halo of mass M". A new
  sample needs a refit, and the lightcone path has no refit.
* **Abundance is tied to IC amplitude by construction.** The only route to galaxy number is barrier crossings, so
  shrinking the IC to lower the clustering also removes galaxies (measurements 2 and 3 are one mechanism).
* **Redshift.** Only the matter gate evolves. Occupation, `sigma_add` and `f_sat` are z = 0. With fixed `b_l` the
  model behaves as a FIXED-HALO-MASS sample whose bias rises with `nu = delta_c / (sigma D)`.
* **The FoG is frozen noise, not an expectation.** On the lightcone the model's MEAN field contains one random scatter
  pattern the data do not share, applied to every particle as if all were satellites (only scaled by `sqrt(0.3)`). A
  central-dominated BGS sample should have weaker fingers.
* **Noise model fixed** at Poisson x kappa: no freedom for sub-Poisson centrals (halo exclusion), super-Poisson
  satellites, or DESI fibre-assignment incompleteness at small separation.
* **Calibration floor.** Quijote resolves haloes only above ~`10^13` (the HOD sat on the 30-particle floor). For
  BGS-21.5 -- whose host mass scale is, from SDSS `M_r < -21.5` HOD fits, similar (`log M_min ~ 13.3-13.4`; to be
  checked against DESI's own measurements) -- this is probably NOT the main cause, but it blocks fainter samples and is
  why levels 0-3 are computed and never painted.

## 3. The physics it leaves out -- aspherical collapse first

**How asphericity enters today: only indirectly.** (a) As NOISE: `tau_l` absorbs shear-driven barrier scatter as
isotropic randomness -- yet the model holds the deformation tensor of every patch deterministically (`d psi_i / d q_j`
at level `l`) and throws it away. (b) Through the peak weight, which is a DENSITY-curvature criterion, not a tidal
one. (c) Through the PM-advected patch shape at deposit. The barrier has no shear term, so the ladder spans no tidal
direction (HALO_SURROGATE_RESULTS sec 26 states this).

The SMT moving barrier was rightly rejected: vs FoF it applies the wrong POPULATION-AVERAGED shift, and flat `delta_c`
matches SO abundance to `0.987` (sec 48). What is missing is the **per-site** dependence: at fixed `delta_l`, a highly
sheared patch collapses later or not at all. That changes WHICH cells collapse -- tidal bias, knot-vs-filament
preference -- not just how many. Its size grows toward low mass (`nu < 1`), exactly where any ladder extension goes.

Also absent: assembly bias / environment (bias depends on level only); central vs satellite separation, mass- and
z-dependent `f_sat`; velocity bias and a virial `sigma_v(M, z)`; halo exclusion / non-Poisson stochasticity; a
non-collapsed channel (sec 26: `O_1` was load-bearing on dense targets); a small-scale counterterm (profiles,
baryons); survey systematics (fibre assignment).

## 4. The model: four layers

### Layer 1 -- haloes (deterministic physics; nests the current model)

* **Shear-aware barrier** (v3 sec 3.4's amendment A9):
  `z_l = (delta_l - delta_c - kappa_s s_l^2 / delta_c) / tau'_l`, with
  `s_l^2 = (2/3)(I1^2 - 3 I2)` the traceless invariant of the level-`l` deformation tensor `T_ij = -d psi_1,i / d q_j`
  of the SMOOTHED `psi_1` (three extra cascades, central differences, invariants only -- no eigen-solve, no FFT
  beyond what the IC already does). `kappa_s = 0` is today's barrier exactly. `tau'_l` re-measured at fixed
  `(delta, s^2)`: the part of the scatter the shear explains becomes deterministic.
* **Prediction to test:** the 0.4-dex level-to-mass mapping width (sec 42.2) shrinks. Sec 42.4 concluded an accurate
  mapping "needs a different site definition" -- this is one.
* **Halo NUMBER fields.** Normalise each level to a halo number density field `H_l(x)` (drop the peak weight once the
  shear is in, or fix a per-level number normalisation once from a simulation), so occupation numbers mean something.
* **Extend the painted ladder down to levels 0-3**, validated (mass function, bias, mapping width) against Abacus SO
  haloes, which resolve `10^12`, not Quijote.

### Layer 2 -- occupation (galaxy-halo connection; linear, profiled, positive)

* `n_g = sum_l [ N_c(M_l) H_l^c + N_s(M_l) H_l^s ]`, `N_c, N_s` on a smooth 2-3-element B-spline basis in `log M`
  each (replacing ten collinear free numbers), coefficients `>= 0`, solved by NNLS / profiled per stop.
* **Abundance matching per radial shell:** the occupation normalisation is set so the model's `nbar(r)` equals the
  DATA's `nbar(r)` -- an absolute, dimensional anchor (CLAUDE.md READ FIRST), which cuts the amplitude-abundance tie
  and handles z-evolution with no tuned knob.
* These are NUISANCES, not measurements: sec 36 showed the field-level objective cannot resolve HOD shape. That is
  acceptable for a nuisance and must not be reported as an HOD measurement.

### Layer 3 -- velocities

* Centrals: the patch (particle) velocity, optional small velocity bias `alpha_c` (prior centred on 0).
* Satellites: FoG `sigma_v = alpha_v sigma_vir(M, z)`, virial scaling `~ (M E(z))^{1/3}` (`sigma_v_evrard` already in
  `halo_surrogate.py`), one scalar `alpha_v ~ 1`. The effective FoG then follows from `N_s / N_c` -- `gamma` is gone.
* **Deterministic:** deposit the satellite channel at 3 Gauss-Hermite nodes along `r_hat` (`0, +-sqrt(3) sigma`;
  weights `2/3, 1/6, 1/6`) -- the exact expectation through the 5th moment, 3 deposits for the satellite channel only,
  differentiable. Replaces the frozen draws.

### Layer 4 -- misspecification absorbers (profiled, Gaussian priors so they cannot eat the IC)

* `O_1`: the unweighted-matter channel (coefficient `>= 0`) -- galaxies in non-collapsed / below-ladder regions.
* `lap(n_g)`: a local-stencil counterterm (profiles, smoothing, baryons).
* Noise `sigma^2 = (1 + eps_0 + eps_2 k^2) kappa gbar / lambda` (exclusion, satellites).

**Parameter count.** Nonlinear: `kappa_s` (calibrated once on simulations, then fixed / tight prior), `alpha_v`,
optionally `beta` (bias evolution in z). Linear, all profiled: ~4-6 occupation coefficients, `O_1`, the counterterm,
`eps`. Each corresponds to one physical statement. No finite model absorbs ALL unknown physics; what this does is put
the uncertain physics into bounded, identified linear slots instead of letting it leak into the ICs.

## 5. Execution plan and deciders

| Step | What | Decider (absolute, not a ratio) |
|---|---|---|
| **S1** | Baseline diagnostics on the existing endpoint: residual `chi^2`/dof by k band vs the noise model; `b_1` in radial shells of the data vs the model; 3D redshift-space quadrupole (data vs model). Complete the 100-iteration run with the 60% refresh. | Is the fit chasing noise (`chi^2/dof` well below 1 at high k)? Do shell biases drift with `R`? Is model FoG stronger than the data's? |
| **S2** | Layers 2 + 4 on the CURRENT level structure: per-level channels kept separate, `b_l -> sum_j a_j B_j(log M_l)` (positive B-spline basis) times a per-shell abundance normalisation; `O_1`; noise `eps`. Profiled analytically inside the existing Gaussian likelihood. | Mock slab: nuisances return to truth (basis reproduces the fixed `b_l`; normalisation 1; `eps` 0). DESI: IC amplitude in the footprint returns to ~1, abundance gap closes, data `r` unchanged or better. |
| **S3** | Layer 3: central/satellite split, virial `sigma_v(M, z)` x `alpha_v`, Gauss-Hermite FoG. | 3D quadrupole data vs model; native-resolution radial/tangential gradient ratio. |
| **S4** | Layer 1: shear barrier `kappa_s`, number-normalised `H_l`, ladder extended to levels 0-3; validated on Abacus SO haloes (`kappa_s = 0` the control). | Mass function, halo bias, level-to-mass mapping width (sec 42.2 method). |
| **S5** | Misspecification test: fit an Abacus BGS mock whose galaxy physics differs from the calibration (assembly bias, velocity bias, low `f_sat`). | IC amplitude in the footprint ~1, residual `chi^2`/dof ~1. This licenses real-data claims. |

Standing constraints for every step (CLAUDE.md): the absolute startup checks stay (`sigma_8`, evolved skewness); new
nuisances get the prior-arbitrage overlay (IC amplitude in vs out of the footprint is the decider, not `r`); no GPU
work on a node carrying a production arm; host-side diagnostics only on host arrays.

## 6. Implementation notes (where things plug in)

* The per-level weights are already exposed: `chunk_hmc_mosaic.make_chunk` returns `level_weights` / `level_weight`
  (`C_l x per-particle weight x ownership`), and `lightcone_hmc_mosaic.paint` sums `lvl[l]` over levels. Layer 2 needs
  the per-level PAINTED fields `G_l(x)` kept separate (they are summed today), so the likelihood can form
  `g = sum_l c_l G_l` with `c_l = (sum_j a_j B_j(log M_l)) / b_l^{fixed}` and profile `a` in closed form.
* The likelihood in `investigations/lightcone_map_sharded.py` is Gaussian in `g` with an analytic gradient in `g`;
  a linear nuisance vector enters as a small normal-equations solve per evaluation (cross-rank sums of `G_l` inner
  products), and by the envelope theorem the IC gradient at the profiled optimum is the gradient at fixed nuisances.
* Memory: keeping 10 separate level fields multiplies the painted-field storage by 10. Reduce first to the basis
  (`n_basis` fields, `sum_l B_j(log M_l) G_l / b_l`), which is linear and can be accumulated in place.

---

## 7. Execution log

(Entries appended as steps run; each with the run tag, numbers and figures in flat `results/`.)

### 7.1 (2026-10-01) S2 machinery built and verified

* **Code.** `hyppm/lightcone/lightcone_hmc_mosaic.py`: `LH_TRACER_BASIS=J` (J linear hats on the level index, a
  partition of unity over levels 4-13) and `LH_TRACER_MATTER=1` (O_1: core-owned matter at its redshift-space position,
  no FoG). `forward(..., channels=True)` returns the channel stack; the default return is the field at `c0` (hats 1,
  matter 0), so every existing caller is unchanged. `grad_through(..., cvec)` scales the level-`l` cotangent by
  `s_l = sum_j c_j B_j(l)` and adds the matter deposit's VJP. `investigations/lightcone_map_sharded.py`: the
  coefficients are profiled in closed form at every objective evaluation (normal equations over cross-rank sums,
  Gaussian prior `LA_TRACER_PRIOR` (default 0.5) about `c0`, `c >= 0` by active set); `LA_TRACER_FIXED=1` holds them
  at `c0` through the same code path (the control). Each iteration logs `c`; `anneal.json` records `tracer_c`.
* **Gradient checks** (`LA_CHECK=1`, mock plane `LH_NCH=2`, `C = 64`, `B = 32`, float32 model; directional central
  FD vs adjoint):

  | configuration | U0 | rel. error, h = 1e-2 | h = 3e-3 |
  |---|---|---|---|
  | channels off (the default path, through the edited code) | 4.49247906e+05 | 4.6e-3 | 4.3e-4 |
  | 3 hats + O_1, coefficients FIXED at c0 | 4.49247912e+05 | 4.5e-3 | 1.2e-3 |
  | 3 hats + O_1, coefficients PROFILED | 4.13866662e+05 | 1.7e-3 | **1.1e-4** |

  The error falls with `h` as FD truncation should; the profiled objective's gradient (envelope theorem) is right.
  Fixed-c0 channels reproduce the old objective to `1.3e-8` relative (float32 summation order) and its adjoint to
  `2.5e-5`. Profiling lowers U0 by 8% at the (unfitted) Wiener start -- the nuisances are not idle.
* **Runs submitted** (`slurm/lc_map_bgs_tracer_1node.sbatch`, 80 GB node, BGS slab geometry, 100 iterations, 2 chunks
  each): `lcmap_bgs_mock_tracer` (mock, profiled -- the decider), `lcmap_bgs_mock_fixed` (mock, fixed -- the control),
  `lcmap_desi_bgs_tracer` (DESI, profiled); plus `lcmap_desi_bgs_real` resumed to 100 with the 60% refresh (S1).

### 7.2 (2026-10-01) S1 -- diagnostics at the DESI endpoint (`lcmap_desi_bgs_real`, iteration 76)

`LA_DIAG=1 investigations/lightcone_map_sharded.py` (one forward at the saved iterate -> `diag_r0.npz`), then
`investigations/lc_tracer_diagnostics.py lcmap_desi_bgs_real` (CPU). Record `results/lc_tracer_diag_lcmap_desi_bgs_real.json`,
figure `results/lc_tracer_diag_lcmap_desi_bgs_real.png`.

**A trap caught in the diagnostic itself.** `make_desi_bgs_data.py` deposits CIC with no deconvolution or interlacing, so
the data's noise power per mode is `C(k) = prod_i (1 - 2/3 sin^2(k_i dx/2))` times the white level, NOT white: `0.95` at
`k = 0.25`, `0.75` at `0.7`, `0.40` at `1.4`. The first pass subtracted white noise from the data and produced a spurious
high-k deficit; everything below uses the CIC-aliased noise for the data and the white noise for the model's mock. (The
LIKELIHOOD's noise model is white too: a ~10% misspecification at the band edge `k = 0.4`, small but real.)

1. **Residual chi^2/dof, fit - data, divided by the data's own noise level** (estimator null `1.00 +- 0.01` everywhere):

   | k | 0.04 | 0.07 | 0.11 | 0.16 | 0.21 | 0.28 | 0.35 | 0.45 | 0.55 | 0.65 | 0.85 | 1.2 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|
   | chi^2/dof | **1.13** | 0.39 | 0.34 | 0.33 | 0.35 | 0.39 | 0.49 | 0.62 | 0.76 | 0.85 | 0.94 | 0.95 |

   The fit leaves only **33-49% of the noise power at 0.07 < k < 0.4** -- it is fitting the shot noise -- while
   UNDER-fitting the largest scales (1.13 at `k < 0.058`: the amplitude mismatch it cannot absorb). The mock fits
   (7.1's runs) give the honest-MAP reference for this number; until then "overfits" is the reading, not the measurement.
2. **The data's small-scale clustering is far below the model's** (monopole SIGNAL power, noise subtracted, footprint
   window, data / model prior draw): `0.69` at `k = 0.04`, `0.59` (0.07), `0.54` (0.11), `0.47` (0.16), `0.41` (0.21),
   `0.34` (0.28), `0.27` (0.35), `0.20` (0.45), `~0` by `0.65`. **This is the new and most important result: the
   mismatch is strongly SCALE-DEPENDENT**, so it is not a linear-bias offset -- option A's single `b_1` cannot fix it.
   The model's deterministic galaxy field carries a large one-halo-like term (collapsed patches deposited with
   VOLUME/mass weighting times `b_l ~ 15-68`), i.e. many "galaxies" per massive halo; a central-dominated BGS sample is
   close to one galaxy per halo. The same excess small-scale gain is what lets the fit plant noise peaks (item 1), and
   the fit carries it: its own signal power is `0.69-0.77` of the model's at EVERY k, including `k > 0.6`, where the
   data have none.
3. **Radial shells (20 Mpc/h smoothing): `b_data/b_model = 0.76, 0.84, 0.85, 0.85, 0.74`** from 290 to 1090 Mpc/h --
   flat in the interior, low at both radial ends (edge shells; at 40 Mpc/h the largest-scale shells scatter 0.58-0.92 on
   few modes). **The abundance deficit is the same in every shell (fit/data 0.73-0.78)** -- a global effect. Option D
   (bias evolution) is NOT indicated by these data. (Data abundance over the model's `gbar` is `1.00`; the fit's `0.755`.)
4. **Quadrupole** (Yamamoto, radial LOS, `P_2/P_0` of the signal): data `+0.46 / +0.29 / +0.27 / +0.21 / +0.08 / -0.16`
   at `k = 0.07 / 0.11 / 0.16 / 0.21 / 0.28 / 0.35` against the model's `+0.28 / +0.30 / +0.23 / +0.08 / -0.10 / -0.28`:
   the data's quadrupole turns over LATER -- weaker Fingers of God and/or a larger `beta = f/b` (lower bias), both the
   expected direction for a central-dominated sample. One realisation, thin slab: a direction, not yet an amplitude.

**What S1 changes in the plan.**
* The headline failure is the model's EXCESS SMALL-SCALE POWER (mass-weighted occupation), with the large-scale bias
  offset a part of it. **Correction to a first reading:** converting to number-normalised halo fields multiplies each
  level by a CONSTANT (`m_cell / M_l`), so it is already inside S2's span of per-level coefficients -- it is not a
  separate fix, only a better prior centre (`N(M)` rather than `b_l`). What S2 can do is down-weight the massive, rare
  levels that carry the one-halo-like power; what it cannot do is change the spatial pattern WITHIN a level. The 3
  linear hats span only a piecewise-linear `s_l`; the falloff number-weighting implies (`1/M_l`, a factor 1.6 per level,
  ~70 across the ladder) needs the per-level basis (`LH_TRACER_BASIS=10`, i.e. option B, regularised by the prior about
  `c0`). Queue it if the J = 3 runs leave the signal-power ratio (item 2) scale-dependent.
* Every S2/S3 evaluation must report item 2 (signal-power ratio by k) and item 1 against the mock reference: they are
  the absolute, non-ratio-of-fit checks that read the failure directly.
* The FoG direction (item 4) supports S3's central/satellite split; its amplitude needs the mock endpoints for scale.
* Queued in addition (after S1): `lcmap_desi_bgs_tracer10` -- DESI, per-level basis (`LH_TRACER_BASIS=10`) + O_1, same
  prior -- because item 2's scale dependence may exceed what 3 linear hats can reshape.

### 7.3 (2026-10-01) S3 machinery built and verified; runs queued

* **Code** (`LH_TRACER_SPLIT=1`, needs `LH_TRACER_BASIS >= 1`): every hat splits into a CENTRAL channel (redshift-space
  position, no FoG) and a SATELLITE channel deposited at the 3-node Gauss-Hermite expectation of a radial Gaussian
  (nodes `0, +-sqrt(3) sigma`, weights `2/3, 1/6, 1/6`) -- deterministic; the frozen per-particle draws are not used.
  `sigma_sat,l(a) = LH_FOG_ALPHA x sigma_add,l x E(a)^(0.3361 - 1) / a`: the measured z = 0 mass dependence carried to
  the particle's crossing epoch by virial scaling and `v / (aH)` (`+17%` comoving width at z = 0.3), differentiated
  through `D_l`. Reference `c0`: centrals `1 - f_sat`, satellites `f_sat` (`LH_FSAT0 = 0.30`); the mock of a split run
  is generated at that `c0`, so the run tests recovery. Cost: 4 deposits per level instead of 1.
* **Gradient check** (same mock plane as 7.1, 3 hats x 2 + O_1 = 7 channels, profiled): rel. error `2.5e-3` (h = 1e-2),
  **`3.1e-4`** (h = 3e-3) -- converging; the satellite kernel, its epoch factor and the profiling are consistent.
* **Queued** (2 chunks each): `lcmap_desi_bgs_split` (DESI) and `lcmap_bgs_mock_split` (mock). S3 decider: the
  profiled central/satellite split (`f_sat` effective `= sum c_sat / sum c`), the 3D quadrupole (7.2 item 4) and the
  monopole signal-power ratio (7.2 item 2), each against the mock endpoint.

### 7.4 (2026-10-01) Profiling the nuisances from the start of the anneal FAILS on a self-consistent mock

Run `lcmap_1gpc_split` (1 x 1 x 0.25 Gpc/h lightcone, central observer, `n_bar = 3e-4`, mock = the S3 tracer at `c0`,
fit with the same tracer, coefficients profiled from iteration 0; interactive 4 x 40 GB node). Absolute checks passed
(truth `sigma_8 = 0.8357` vs `0.8339`; lightcone matter skew `+27.4`). The profiled coefficients walked AWAY from the
truth as the band opened, monotonically:

| it | k_max | central hats | satellite hats | O_1 |
|---|---|---|---|---|
| (truth c0) | | 0.70 0.70 0.70 | 0.30 0.30 0.30 | 0 |
| 11 | 0.109 | 0.00 0.00 0.19 | 0.46 1.73 0.81 | 0.23 |
| 18 | 0.153 | 0.00 0.00 0.00 | 0.15 1.83 0.70 | 0.45 |
| 29 | 0.226 | 0.00 0.00 0.00 | 0.00 1.31 0.28 | 0.68 |

**Mechanism.** The tblur anneal holds every mode above the current band at a prior draw, so the collapse SITES (which
depend on small-scale `delta_L`) are wrong early on; the collapse channels then decorrelate from the data even at
low k, and the profile moves weight onto O_1, which depends only on the large-scale modes the anneal has already fit.
The IC gradient through the collapse channels is scaled by their coefficients, so shrinking them weakens exactly the
signal that would repair the small scales -- a self-reinforcing failure. Centrals and satellites are also collinear at
low k (they differ only by the FoG kernel), so the split is unidentified until the band reaches FoG scales.

**Fix (now the default): `LA_TRACER_FROM = 0.6`** -- coefficients held at `c0` during the band ramp, profiled from 60%
of the schedule on (band at `k_cap`), with the L-BFGS history reset at the switch. Rerun as `lcmap_1gpc_split2`. The
queued S2/S3 jobs (7.1, 7.3) start after this change and use it. **Open consequence for real data:** during the ramp
the IC absorbs any `c0` mismatch (the old failure), and must give it back once the coefficients free; whether 40% of
the budget suffices is what `lcmap_desi_bgs_tracer` measures (IC amplitude in the footprint before vs after the
switch). A softer alternative if not: a prior width that grows over the ramp instead of a hard switch.

### 7.5 (2026-10-01) Abacus validation: the new model beats HEFT and the production ladder OUT OF SAMPLE

`investigations/abacus_tracer_validation.py` (`build PH` per box, `build_s4 PH` for the shear barrier, `fit TRAIN TEST`).
Records `results/abacus_tracer_val_base9.{json,png}`.

**Setup -- built to answer "does it work on a simulation it was not calibrated on".** AbacusSummit `small_c000_ph30xx`:
500 Mpc/h periodic, 1728^3, `m_p = 2.1e9`, Planck18 -- different code, cosmology and halo finder (CompaSO) from the
Quijote calibration. Galaxies painted at z = 0.2 with a Zheng+07 HOD on CompaSO haloes: centrals at the L2 centre with
its velocity, satellites on randomly drawn 3%-subsample PARTICLES of the host with their own velocities (real profiles
and dispersions); redshift space along z; `n_bar = 3e-4`. Two targets: `bgs` (central-dominated, f_sat 0.07) and `sat`
(f_sat 0.29, the calibration HOD's). Model input: Abacus's own `ic_dens_N576` of the same box, exactly
Fourier-truncated to 256^3 (`dx = 1.953`), unit growth with our growth function in Abacus's cosmology; Zel'dovich
ICs; BullFrog PM to z = 0.2 (float32, CIC -- every model shares this one forward). Absolute checks on every box:
`sigma_8(delta_L) / band-limited expected = 1.010-1.029`, evolved matter skew `+26.6 ... +28.3` vs the cosmology floor
`2.20`. Coefficients of every model fit on TRAIN boxes (`0 < k <= 0.4`), scored on TEST boxes: `P_err / P_shot` per
shell (`P_shot` with the aliased CIC window).

**Result (train 3000, 3002, 3004, 3007, 3011; test 3001, 3003, 3005, 3009 = 0.5 (Gpc/h)^3):**

| target | k | HEFT (5) | SC fixed, production (1) | S2 3 hats + O_1 (4) | S3 3 hats x cen/sat + O_1 (7) | S3 10 hats (21) |
|---|---|---|---|---|---|---|
| bgs | 0.013-0.03 | 0.71 | 0.72 | 0.57 | 0.56 | 0.54 |
| bgs | 0.03-0.05 | 0.67 | 0.66 | 0.52 | 0.51 | 0.50 |
| bgs | 0.1-0.4 | 0.63 | 0.57 | 0.50 | 0.50 | 0.49 |
| sat | 0.013-0.03 | 0.93 | 0.96 | 0.76 | **0.67** | 0.66 |
| sat | 0.03-0.05 | 0.80 | 0.84 | 0.69 | **0.61** | 0.60 |
| sat | 0.1-0.25 | 0.67-0.71 | 0.66-0.69 | 0.64 | **0.62** | 0.61-0.62 |

* **The new model wins everywhere, out of sample, on both targets**: on the BGS-like target `-21%` residual power
  against HEFT and `-12%` against the production ladder at `0.1 < k < 0.4`, and `-20%` at `k < 0.05`. On the
  satellite-rich target `-28%` against HEFT at `k < 0.03` and `-8 to -12%` at `0.05-0.3`.
* **The central/satellite split (S3) is what the satellite-rich target needs** (S2 -> S3: `0.76 -> 0.67` at the lowest
  shell, `0.69 -> 0.61` next), and is neutral on the central-dominated one -- the FoG layer earns its parameters where
  the physics says it should.
* **3 hats suffice**: 10 hats gain `<= 2%`; no out-of-sample penalty either (the fit is well determined at this volume).
* The production ladder with its frozen Quijote coefficients already beats HEFT at `k > 0.1` on `bgs` (`0.57` vs
  `0.63`) but not at large scales or on `sat` -- the frozen mass weighting is the part that does not transfer.
* All residuals are sub-Poisson (`0.5-0.7`), as expected for a halo-exclusion-dominated population.

Caveats: one HOD family; FoG of the targets is the simulation's own (no velocity bias added); the PM is float32 / CIC
(the comparison is between tracers on one forward, not an absolute dynamics claim); per-box consistency in 7.6.

### 7.6 (2026-10-01) S4 preview on Abacus: the shear barrier does NOT help with the measured tau -- not adopted

Same boxes and split as 7.5 (`AV_S4=1`, record `results/abacus_tracer_val_s4_9.{json,png}`): the S3 basis with the
per-site barrier `B_l(q) = delta_c + kappa s_l^2 / delta_c` (tidal `s^2` of each level's own smoothed field; kappa = 0
reproduces the production fields to `6e-5`, float32 scatter order). `tau_l` held at the measured pooled values.

| target | k | S3 (kappa 0) | kappa 0.5 | kappa 1 | kappa 2 |
|---|---|---|---|---|---|
| bgs | 0.013-0.03 | **0.56** | 0.62 | 0.73 | 1.00 |
| bgs | 0.1-0.4 | **0.50** | 0.50-0.51 | 0.53-0.54 | 0.59-0.61 |
| sat | 0.013-0.03 | **0.67** | 0.70 | 0.78 | 1.06 |
| sat | 0.05-0.2 | 0.59-0.62 | **0.58-0.61** | 0.62 | 0.69-0.74 |

Total collapsed weight falls `1.56e7 -> 1.26 / 1.01 / 0.65e7` (kappa 0.5 / 1 / 2): the shear term removes collapse,
and the profiled coefficients cannot restore the lost SPATIAL pattern -- large scales degrade first. kappa = 0.5 is
neutral (+-2% at k > 0.05, worse at k < 0.03); kappa >= 1 is clearly worse. **Reading:** `tau_l` was measured with
the shear scatter INSIDE it, so a deterministic shear term on top double-counts it. The fair S4 test re-measures
`tau` at fixed `(delta_l, s_l^2)` (the C1 measurement binned in `s^2`) and then scans kappa -- not done. Until then
**the barrier stays flat spherical collapse**; S4 drops out of the near-term plan, and the near-term model is S3.

### 7.7 (2026-10-01) Abacus headline, 12 boxes: train 6 / test 6, every test box agrees

Train 3000, 3002, 3004, 3007, 3011, 3013; test 3001, 3003, 3005, 3009, 3012, 3014 (0.75 (Gpc/h)^3 scored; phases
without z = 0.2 haloes or ICs skipped). Record `results/abacus_tracer_val_final12.{json,png}`. Band-averaged residual
power at `0.1 < k <= 0.4`, ratio per TEST BOX (each box's own ratio, so cosmic variance largely cancels), mean +- error:

| target | SC fixed / HEFT | **S3 (7 par) / HEFT** | **S3 / SC fixed** | S3 10 hats (21 par) / SC fixed |
|---|---|---|---|---|
| bgs (f_sat 0.07) | 0.902 +- 0.001 | **0.802 +- 0.002** | **0.889 +- 0.002** | 0.878 +- 0.002 |
| sat (f_sat 0.29) | 0.903 +- 0.002 | **0.865 +- 0.001** | **0.958 +- 0.001** | 0.957 +- 0.004 |

Every one of the six test boxes individually orders the models the same way (per-box ranges: bgs S3/HEFT
0.795-0.809, S3/SC 0.883-0.894; sat S3/HEFT 0.862-0.869, S3/SC 0.954-0.964). Largest scales (`k < 0.03`):
bgs `0.50` (S3) vs `0.67` (HEFT) vs `0.72` (SC fixed); sat `0.66` vs `0.93` vs `0.96`.

**Conclusion for the plan:** on a simulation it was never calibrated on, with galaxies it was never fit to, the new
tracer (S3: profiled mass hats x central/satellite + O_1, flat SC barrier) leaves 20% / 13% less residual power than
HEFT and 11% / 4% less than the production ladder in the science band, and 25-30% less than either at the largest
scales -- on a 7-parameter linear basis, out of sample. The shear barrier (S4) is not part of it (7.6). This is the
model to take to real data, with the profiling schedule of 7.4.

### 7.8 (2026-10-01) 1 Gpc/h lightcone MAP with the S3 tracer (`lcmap_1gpc_split2`): profiling at the MAP absorbs reconstruction error

Same geometry and mock as 7.4 (truth = S3 at `c0`), now with `LA_TRACER_FROM = 0.6`; 100 iterations on the
interactive 4 x 40 GB node (lite mode, ~30-75 s per iteration). Movies:
`/pscratch/sd/c/cjacobus/hyppm_movies/anneal_six_panel_ms_msl_movie_lcmap_1gpc_split2{,_native}.mp4` (35 frames;
native = no galaxy smoothing, FoG visible; the other 8 Mpc/h).

* **Held at c0 to iteration 59** (band ramp): IC reconstruction in the observed sphere (Rao-Blackwellised, narrow
  shells) `r = 0.88 / 0.85 / 0.76 / 0.60 / 0.40 / 0.22` at `k = 0.04 / 0.08 / 0.11 / 0.16 / 0.2 / 0.28`.
* **At the switch the profile jumped away from the truth at once** (`c = 0 0.91 0.32 | 1.19 0.09 0.38 | 0` at
  iteration 60) and ended at `0 1.00 0.12 | 1.41 0 0.10 | 0` (truth `0.7 0.7 0.7 | 0.3 0.3 0.3 | 0`): the low-mass
  weight moves from the central channel to the FoG-smeared satellite channel. Final `r = 0.87 / 0.82 / 0.71 / 0.55 /
  0.38 / 0.24` -- slightly WORSE at `0.08-0.16`, marginally better at `0.28`. The fit's galaxy panel in the movie shows
  the consequence plainly: radial streaks toward the observer everywhere, far stronger than in the target.
* **Mechanism.** With the ICs only partly reconstructed (`r ~ 0.4` at `k = 0.2`), the predicted low-mass collapse sites
  are partly misplaced; a LOS-smeared prediction pays less for a misplaced site than a sharp one, so the profiled
  likelihood prefers the satellite (smeared) channel -- the coefficients become an effective "reconstruction-error
  kernel", not a galaxy-halo connection. This is the generic bias of profiling nuisances at a point estimate of a
  latent field; it was invisible in 7.5-7.7 because there the ICs were TRUE.

**Consequence for the plan (important).** The Abacus validation (true ICs) shows the S3 BASIS is right: calibrated on
simulations it beats HEFT and the production ladder out of sample. Profiling its coefficients INSIDE a MAP is a
different procedure and fails on a self-consistent mock. Options, in order of preference:
1. **Calibrate `c` on simulations with true ICs (as in 7.5-7.7) for a sample matched to the data, and hold it fixed
   (or under a tight prior) in the MAP**; leave only global, well-identified nuisances free (overall amplitude and
   mean abundance -- DESI_BGS option A), which a reconstruction error cannot fake by smoothing.
2. Marginalise the coefficients in the HMC (a sampler integrates over IC uncertainty instead of conditioning on one
   reconstruction), with the S3 basis and a prior from the simulation calibration.
3. Keep profiling but forbid the degenerate direction: tie the central/satellite split per hat (one `f_sat`, prior
   from the simulation) so smoothing cannot be bought by moving weight to satellites.
The queued real-data S2/S3 jobs (7.1, 7.3) profile from 60% with prior width 0.5 and will show this same effect on
DESI; read them as the measurement of it, not as the production configuration.

### 7.9 (2026-10-01) Old ladder vs new tracer on the same 1 Gpc/h lightcone ICs (truth fields, coefficients at c0)

`LA_DIAG=truth` dumps (`lcmap_1gpc_oldtruth`: production ladder, frozen-draw FoG at `sqrt(f_sat) sigma_add`;
`lcmap_1gpc_newtruth`: S3 at `c0` = 70% centrals without FoG + 30% satellites with the Gauss-Hermite FoG at the full,
epoch-scaled `sigma_add`), identical block-keyed truth noise. `investigations/plot_tracer_old_vs_new.py`; figures
`results/tracer_old_vs_new_{slabs,fourier}_lcmap_1gpc_newtruth.png`, record `results/tracer_old_vs_new_lcmap_1gpc_newtruth.json`.

* **Identical at large scales by construction** (same collapse weights, same total per level): `P_new/P_old = 1.000`
  and `r = 1.000` to `k = 0.3`. At 8 Mpc/h the difference is `<~ 0.02` in `delta_g` (a radial ringing pattern from the
  different LOS kernels).
* **They differ only in the FoG layer, at small scales:** `P_new/P_old = 1.02 / 1.06 / 1.14 / 1.31 / 1.58` at
  `k = 0.3 / 0.42 / 0.6 / 0.85 / 1.2`, `r` down to `0.96` at 0.85; quadrupole `P_2/P_0` at `k = 0.42 / 0.6 / 0.85 /
  1.2`: old `-0.51 / -0.90 / -1.30 / -1.64`, new `-0.35 / -0.51 / -0.56 / -0.51` -- the new field keeps sharp central
  cores and puts the elongation only in the satellite fraction, so it is less suppressed along the LOS; real space:
  sigma `6.98` vs `6.18`, skew `15.7` vs `12.6`, max `574` vs `412`. The native zoom shows it directly: compact cores
  with thin radial fingers (new) against uniformly smeared blobs (old).
* This is the S3 change the Abacus validation rewards on the satellite-rich target (7.7) -- and the same channel the
  MAP profile abuses when the ICs are uncertain (7.8).

### 7.10 (2026-10-01) Sample the coefficients, don't profile them: prior + Fisher mass in the HMC

User direction: the parameters cannot be held fixed on real data; they need a prior or another penalty, and a Fisher
mass for the parameters against the phases. The design, stated precisely because the two pieces do different jobs:

* **The posterior does the penalising, not the mass.** 7.8's bias is a property of PROFILING (conditioning the
  coefficients on one IC reconstruction). Sampled jointly, the coefficients' marginal integrates over the IC
  uncertainty, and a PRIOR bounds what galaxy physics they may represent. **The mass only makes the joint sampling
  possible**: the coefficients are constrained by ~10^7 modes (curvature 10^2-10^3 per coordinate in the whitened
  units, measured below), the phases by `F ~ 1` per mode.
* **Parametrisation and prior** (`LA_TRACER_SAMPLE=1`; widths by env): per mass hat `a_j = log(central + satellite)
  ~ N(log t0_j, 0.7)`, `phi_j = logit(satellite fraction) ~ N(logit f_j, 1.0)` with `f_j` RISING with halo mass
  `0.10 -> 0.35 -> 0.60` (satellites live in massive haloes; with true ICs both Abacus samples put only 4-15% of the
  lowest hat in satellites, 7.7 -- exactly the direction the profiled MAP abused, 1.4 vs 0.3), O_1 `c_m ~ N(0, 0.3)`.
  Positivity is built in (exp / logistic).
* **Mass**: dense `M_theta = J^T A J + diag(1/sd^2)` (A = the channel Gram matrix of the current likelihood taper, J =
  dc/dtheta), re-measured whenever the warm-up taper changes during adaptation and FROZEN after it (detailed balance);
  momenta `p_theta ~ N(0, M_theta)`, same leapfrog step as the phases.
* **Checks.** Joint gradient (mock plane `LH_NCH=2`, `C = 64`, theta displaced from the prior mean): x direction
  FD/adjoint `8.5e-2 -> 9.0e-4` (h = 1e-2 -> 3e-3, converging); every theta component `2e-5 - 1.8e-3` (float32). HMC
  smoke (3 trajectories, L = 3): `|dH| <= 0.05`, all accepted; theta mass diagonal at the first warm-up taper `969,
  166, 30.5 | 1.0, 1.1, 1.1 | 1630` (amplitudes and O_1 data-dominated; the satellite fractions prior-dominated at
  that taper -- the regime where profiling ran away).
* **Runs.** `hmc_joint_500` (interactive node, 500 x 500 x 250 Mpc/h mock, L = 8, until the allocation ends: the trend
  of theta during warm-up); `lchmc_1gpc_tracer_sampled` (3 chunks, 80 GB nodes, `slurm/lc_hmc_tracer_1node.sbatch`,
  the 1 Gpc/h mock of 7.8): the decider is that the theta posterior covers `c0` and the realisation shows no radial
  streaking. Only then `GEOM=bgs REAL=1`.

### 7.11 (2026-10-01) Joint HMC, first test: the prior alone does NOT hold during warm-up; theta now held until it ends

`hmc_joint_500` (interactive node, 500 x 500 x 250 Mpc/h mock = S3 at `c0`, L = 8, eps 0.05, 33 trajectories, all in
the multiscale warm-up): theta was sampled from trajectory 0.

| traj | central hats (truth 0.7) | satellite hats (truth 0.3) | O_1 (truth 0) |
|---|---|---|---|
| 0 | 0.88 0.61 0.38 | 0.11 0.36 0.64 | 0.01 |
| 9 | 0.17 0.06 0.15 | 0.33 0.52 0.99 | 0.45 |
| 14 | 0.02 0.01 0.11 | 0.31 0.56 0.90 | 0.57 |
| 32 | 0.00 0.01 0.39 | 0.05 0.78 0.32 | 0.64 |

The same collapse as the profiled MAP (7.4, 7.8). The low-mass amplitude ends `4.4` prior sigma below its centre --
a prior cost of `~10` against likelihood changes of order `10^5`: no prior of plausible width holds this.
**Mechanism:** with its Fisher mass theta equilibrates in a few trajectories to `p(theta | current phases)`; from the
constrained-realisation start the small-scale phases are prior draws, not yet data-consistent, so that conditional IS
the profile -- and once the collapse coefficients reach ~0 the phases lose the gradient that would repair them. The
sampler reproduces the MAP's trap through the conditional, not through any bias of the posterior itself.

**Change (now the default): `LA_TRACER_SAMPLE_FROM` = the end of the warm-up** (`n_warm` accepted trajectories): theta is
held at the prior mean while the phases relax under the warm-up, then sampled with its frozen Fisher mass. Smoke
(`LA_TRACER_SAMPLE_FROM=2`): held exactly for 2 trajectories, then moves smoothly, `|dH| <= 0.05`. The 1 Gpc/h chain
(`lchmc_1gpc_tracer_sampled`, now 6 chunks) runs with it. **The decider is unchanged and still open**: after the
warm-up, does theta stay near `c0` (posterior covering it) once the phases are relaxed, or does it walk off again?
If it walks off, the remaining options are structural rather than a wider/narrower prior: (a) tie the satellite
fraction across hats to one HOD-like curve (one `f_sat` + one slope), removing the per-hat freedom the walk uses;
(b) give the collapse channels' phase gradient a floor independent of their coefficient (reparametrise so the
collapse field's amplitude is not the same number that switches its gradient off); (c) anneal the theta prior width
from tight to nominal over the first post-warm-up trajectories.

### 7.12 (2026-10-02) Joint HMC with theta held through the warm-up (`hmc_joint_500b`) -- interim, 70 trajectories

Fresh 4 x 40 GB node; 500 x 500 x 250 Mpc/h mock (truth = S3 at `c0`), L = 10, eps 0.05, theta held at the prior mean
for the 50-accept warm-up, released at trajectory 51 with its Fisher mass re-measured under the exact likelihood
(diagonal `1.98e5 8.1e4 9.6e3 | 232 752 127 | 6.4e4` -- the satellite fractions are now DATA-dominated, against ~1
under the warm-up taper). Figures: `results/hmc_tracer_posterior_hmc_joint_500b.png` (traces + posterior histograms,
prior, truth), animation `/pscratch/sd/c/cjacobus/hyppm_movies/hmc_tracer_sampling_hmc_joint_500b.mp4` (truth vs
sample ICs and galaxies, the seven parameters as sliders with the truth and the prior band marked);
`investigations/plot_hmc_tracer_sampling.py`.

* **No collapse.** At trajectory 70 (20 after release): weights per hat `1.10 / 0.89 / 0.82` (truth 1), satellite
  fractions `0.52 / 0.20 / 0.33` (truth 0.30), O_1 `-0.12` (truth 0). Compare 7.11 (sampled from trajectory 0):
  weights to ~0 and O_1 to 0.65. The sampled galaxy field looks like the truth's, not like the matter web.
* **Not converged, and the reason is measured.** The traces still trend. The phases barely move per trajectory (the
  realisation's own `r` in the observed region changes in the THIRD decimal over 20 trajectories: `0.245 -> 0.254` at
  k ~ 0.2), while theta re-equilibrates every trajectory with its mass -- so what is sampled is `p(theta | slowly
  moving phases)`, and with the phases only ~25% correlated with the truth at k ~ 0.2 that conditional is tight
  (posterior sd 0.002-0.04) and offset (the low-mass satellite fraction prefers 0.52: the residual pull toward
  smeared low-mass sites). The "truth at N sigma" in the histogram titles is the conditional's width, not a
  calibrated posterior. Running to the allocation's end (~200 trajectories); final numbers below.

**Final (225 trajectories, stopped by the allocation; posterior = the 124 trajectories from release + 50 on).**

| parameter | sampled | truth | trend over the last 100 trajectories |
|---|---|---|---|
| low-mass weight | 1.121 +- 0.007 | 1 | flat |
| mid-mass weight | 0.800 +- 0.020 | 1 | still falling (0.86 -> 0.79) |
| high-mass weight | 0.639 +- 0.035 | 1 | still falling (0.69 -> 0.58) |
| low-mass satellite fraction | 0.446 +- 0.017 | 0.30 | slowly RETURNING (0.52 peak -> 0.42) |
| mid-mass satellite fraction | 0.263 +- 0.014 | 0.30 | mixing around 0.23-0.30 |
| high-mass satellite fraction | 0.129 +- 0.027 | 0.30 | fell from the prior's 0.60 through the truth, flat ~0.1 |
| O_1 | -0.136 +- 0.008 | 0 | flat |

* **Holding theta through the warm-up removes the collapse** (7.11: weights -> 0, O_1 -> +0.65): every coefficient stays
  O(1) and physical, the sampled galaxies look like the truth's, and the low-mass satellite fraction -- the direction
  the profile abused -- turns back toward the truth.
* **It is not a converged posterior, and the remaining error has a structure.** Weight moves from the massive hats to
  the low-mass hat (+12% / -20% / -36%) with a NEGATIVE O_1: at fixed mean abundance and large-scale bias, that is
  a near-degenerate direction of the linear model, and the chain is drifting along it on the timescale of the phases
  (the realisation's IC correlation is still improving: `sqrt(rA)` 0.47 -> 0.49 at k ~ 0.2, 0.33 -> 0.36 at 0.28 over
  the run). The histogram widths (0.007-0.035) are the conditional width given the current phases; the offsets
  (6-18 of those widths) say the phases have not mixed, not that the posterior excludes the truth.
* **Next, in order:** (1) more phase motion per theta update -- longer phase trajectories or several phase-only
  trajectories per joint one (the phases are the bottleneck, theta is not); (2) a prior on the shape of the weight
  across hats (monotone / smooth in log M, as an HOD's N(M) is), which closes the hat-to-hat trade the chain drifts
  along; (3) a longer chain on the 80 GB nodes (`lchmc_1gpc_tracer_sampled`, queued) to measure stationarity.

### 7.13 (2026-10-02) Physical constraints + block schedule (`hmc_joint_500c`): constraints hold, bias remains, and the held warm-up value is the new suspect

Changes (all switchable): `LA_TRACER_PARAM=frac` -- galaxy shares per channel group from a softmax over (3 hats, O_1)
(every share >= 0, O_1 included), satellite fractions built as increments (monotone in halo mass), total mean density
fixed to the reference model's (channel means measured once, frozen); share prior centred on the REFERENCE model's
shares with a deliberate logit offset (+0.4, -0.4, +0.4) (the first attempt centred on equal shares put c ~ 7 on the
high-mass channel: dH = -12 on the first trajectory, restarted); `LA_TRACER_BLOCK=2` (2 phase-only : 1 joint trajectory
after release, Metropolis-within-Gibbs). Mock truth moved INSIDE the constrained space: satellite fractions 0.15 /
0.30 / 0.45, O_1 = 0.2 (`LH_FSAT0`, `LH_TRACER_C0_MAT`). Joint gradient check: theta `7e-5 - 3e-3`, x `1.3e-2 -> 4.5e-3`.
Interruption: `/pscratch` over quota (41.02 / 40 TB, grace expired) killed the run at trajectory 66 mid-checkpoint;
Quijote `latin_hypercube_numpy` realisations 1000-1999 (163 present, ~3 TB) deleted with the user's approval ->
37.96 TB; resumed from the saved state (the movie therefore covers trajectories 66-141 only).

Result at trajectory 141 (released at 51; posterior = trajectories >= 81, 61 samples, ~20 accepted joint moves):

| | low-mass | mid-mass | high-mass | O_1 |
|---|---|---|---|---|
| weight (truth 1) | 1.32 | **0.38** | 1.10 | |
| satellite fraction (truth 0.15 / 0.30 / 0.45) | 0.38 | 0.40 | 0.55 | |
| O_1 (truth 0.2) | | | | 0.125 |

* **The constraints hold as designed**: O_1 stays positive and stable, the satellite fractions stay ordered, the
  total is fixed -- no runaway of any kind. Acceptance of joint trajectories ~0.5-1.0 (theta moves in steps; ~20
  accepted joint moves in 90 trajectories).
* **The bias remains, and its pattern points at the warm-up hold.** The mid-mass weight was HELD at 0.54 (the
  deliberate -0.4 logit offset) for the whole warm-up; the phases relaxed under that model and theta then walked
  further away (0.54 -> 0.38), not back. Same for O_1 (held 0.16, now 0.125 vs truth 0.2). The satellite fractions,
  which do have data leverage after release, are all high but trending DOWN toward the truth over the run (mid 0.44 ->
  0.37, high 0.72 -> 0.52). Reading: the phases absorb whatever tracer model they relaxed under (the IC-absorbs-c0-
  mismatch effect of 7.4), and theta's conditional then reflects those phases. Holding theta at a WRONG value during
  warm-up is therefore not neutral; in 7.12 the held amplitudes happened to equal the truth, which flattered it.
* **Implication for real data**: no prior centre will be the truth there, so the warm-up must not lock the phases to
  one theta. Candidates: (a) during warm-up, sample theta with a TIGHT prior that is relaxed to nominal over the
  warm-up (theta moves slowly, phases never see a frozen wrong model); (b) several restarts / chains from different
  held values -- if they converge to the same theta the result is robust, if they don't, the posterior is still
  prior-shaped in those directions; (c) the smoothness prior on N(M) across hats (7.10 item 2), which ties the mid
  weight to its neighbours and removes the hat-to-hat trade this run drifted along.

### 7.14 (2026-10-02) 10-level "HOD-shape" parametrisation, slow theta, long multiscale warm-up -- and the decisive test

**Changes.** `LH_TRACER_BASIS=10` (one hat per ladder level, x central/satellite, + O_1 = 21 channels) driven by FIVE
distribution parameters, not per-bin values (`LA_TRACER_PARAM=hod`): occupation shape relative to the reference,
`W_l ~ R_l exp(a1 x + a2 x^2)`; satellite fraction a RISING logistic `f = s(b0 + e^beta x)`; O_1 share `>= 0`; total
fixed. `LA_TRACER_WARM=slow`: theta sampled from the start under a prior that widens from 10% to nominal -- first by
accept count (`hmc_joint_500d`), then tied to the multiscale weight on the finest level, `w0`
(`LA_TRACER_WARM_BY=w0`, `hmc_joint_500e`). User instruction: keep the multiscale likelihood during the HMC --
`LA_MSL_NSCALE` 0.06 / 0.04 (warm-up 150 / 100 accepts instead of 50). Mock truth inside the family (reference
shape, satellite fraction 0.11 -> 0.48 over the 10 levels, O_1 = 0.2); prior centres offset on every parameter.
Joint gradient check: theta `2e-5 - 2e-3`, x `2.7e-2 -> 6.9e-3`.

**Runs.** Both reproduced the drift during the coarse multiscale phase: O_1 0.17 -> 0.67 (`500d`, by trajectory 49)
and 0.17 -> 0.84 (`500e`, by 78, with the prior held at 10% width until `w0` rose -- the likelihood pull is ~8-9
tight-prior sigma; a tight prior costs ~40 against likelihood differences of ~10^3), collapse weights falling, the
sampled galaxy field turning matter-like. The longer multiscale warm-up DID speed the phases at large scales
(`500e` IC r in the observed region `0.85 / 0.80 / 0.69 / 0.53 / 0.30` against `0.77 / 0.78 / 0.68 / 0.48 / 0.27` for
`500c` at a comparable point). Figures/movie: `results/hmc_tracer_{posterior,sampling_lastframe}_hmc_joint_500e.png`,
`/pscratch/sd/c/cjacobus/hyppm_movies/hmc_tracer_sampling_hmc_joint_500e.mp4`.

**The decisive test (`LA_DIAG=profile`, `profile_diag_500`): unconstrained least-squares coefficients at the TRUE ICs
vs at the constrained-realisation start, per multiscale level.**

| | O_1 (truth 0.200) | weights, lowest 5 levels (truth 1) | satellite fraction, lowest 3 (truth 0.11 / 0.13 / 0.16) |
|---|---|---|---|
| true ICs, exact likelihood | **0.207** | **1.00 1.02 1.02 0.90 1.03** | **0.11 0.20 0.08** |
| true ICs, coarse levels R = 1.1 ... 18 | 0.211 ... 0.246 | ~1 (high levels degenerate) | -- |
| CR start, exact | **0.722** | -0.10 0.16 -0.30 -0.18 0.24 | -- |
| CR start, coarse levels | 0.93 ... 1.24 | erratic | -- |

* **The model and the likelihood are unbiased, at every multiscale level**: with the true phases the tracer
  coefficients come back at the truth. **The bias is entirely from unconverged small-scale phases**: with phases whose
  small scales are prior draws, the collapse channels carry misplaced-peak stochasticity the data do not share, and
  the conditional of theta prefers the matter channel.
* **The individual high-mass levels are degenerate even at the true ICs** (fitted weights 1.33, 0.05, 2.46, -0.12 on
  levels 7-10): per-level freedom is unidentifiable; a smooth distribution over mass is REQUIRED (the user's
  parametrisation call, confirmed).
* **Where this leaves the method.** theta cannot be inferred until the phases at the collapse scales are converged, and
  those phases converge (peaks planted at the galaxies) only through the collapse channels' gradient -- which requires
  sensible theta. So: (1) hold theta at a SIMULATION-CALIBRATED value (Abacus true-IC fits for a matched sample, 7.7 --
  close to right, unlike an arbitrary prior centre, 7.13) while the phases converge, and release it only when a
  phase-convergence diagnostic passes -- e.g. the profiled theta at the current phases stops moving, or the
  realisation's small-scale `r` with the data plateaus; (2) model the misplaced-peak stochasticity in the noise
  (Layer 4's `eps` scaled with the collapse amplitude), so the likelihood stops rewarding its suppression; (3) the
  `LA_DIAG=profile` test is the standing check: profiled theta at the current phases vs at truth (mock) tells at any
  point whether theta updates can be trusted yet.

### 7.15 (2026-10-02) Calibrated theta, MAP with theta held, then HMC -- what a reconstruction can identify

80 GB node; the 500 x 500 x 250 Mpc/h mock of 7.14 (10-level hod truth, seed 0).

1. **Calibration** (`LA_DIAG=calib`, an independent realisation `LA_SEED=1`, TRUE ICs, the 5-parameter hod fit through
   the fixed-IC quadratic likelihood): theta_cal = `(0.0006, -0.010, -1.089, 0.071, -0.005)` against the truth
   `(0, 0, -1.099, 0, 0)`; c_cal within 1-4% of c0 per channel. With known ICs the shape is very well determined.
2. **MAP anneal with c held at c_cal** (`LA_TRACER_FIXED=1 LA_TRACER_C_HOLD`, `map_held_500`, 100 iterations, ~12 s each):
   the realisation's IC correlation in the observed region `0.95 / 0.92 / 0.86 / 0.75 / 0.51 / 0.27` (k ~ 0.04 ...
   0.28) -- the best reconstruction of the mock so far (HMC states reached ~`0.78 / 0.78 / 0.68 / 0.48 / 0.27`).
3. **The hod fit at the MAP endpoint, by likelihood band** (`LA_CALIB_KMAX=none,0.4,0.3,0.2`; same fit at the true ICs):

| fit at | band | slope / curvature | f_sat lo / hi | O_1 | likelihood |
|---|---|---|---|---|---|
| truth ICs | exact | -0.03 / -0.01 | 0.12 / 0.44 | 0.196 | -3.34e5 |
| truth ICs | k <= 0.4 | -0.01 / -0.02 | 0.09 / 0.55 | 0.200 | -5.10e4 |
| MAP end | exact | 0.41 / -0.92 | 0.92 / 0.92 | 0.79 | -9.0e4 |
| MAP end | **k <= 0.4** | **-0.11 / -0.05** | 0.48 / 0.48 | 0.04 | **-4.94e4** |
| MAP end | k <= 0.3 | -0.04 / 0.22 | 0.34 / 0.34 | 0.00 | |
| (truth) | | 0 / 0 | 0.11 / 0.48 | 0.200 | |

   * Scored on ALL modes the MAP endpoint gives the fully smeared answer: above its k_max = 0.4 its phases are a held
     constrained realisation, and smearing is the least-bad fit to random small-scale structure. **Restricted to the
     band the MAP fit, the reconstruction fits the data as well as the truth does** (-4.94e4 vs -5.10e4), and the
     occupation SHAPE over mass is recovered. The parameters that live at small scales -- the satellite-fraction slope
     and the O_1 / collapse balance -- are NOT identifiable from a k <= 0.4 reconstruction (even at the true ICs the
     slope is only loosely constrained in-band).
4. **HMC from the MAP endpoint** (`hmc_band_500`): band-limited likelihood (`LA_HMC_KMAX=0.4`, multiscale warm-up on
   top), theta started at theta_cal with the prior centred there, the occupation slope / curvature free (sd 1), the
   satellite intercept / slope and O_1 held by a tight calibrated prior (sd 0.05), block schedule 2:1. Step size
   adapted to 0.017-0.05; theta stable near c_cal for ~15 trajectories, then the familiar drift resumes, slowly (O_1
   0.20 -> 0.27 by trajectory 30 through the share normalisation, low-mass centrals 0.89 -> 0.80). Reading: the
   band-limited collapse field still depends on the SMALL-SCALE phases (peak positions set the clustered collapse
   field); the MAP had them tuned (peaks planted at the galaxies), the sampler scatters them (the data barely
   constrain them), the collapse channels partly decorrelate in-band, and theta follows.
   **The closing fix is in the likelihood, not the sampler:** model the stochasticity that unconstrained small-scale
   phases inject into the band-limited tracer field -- an effective noise `sigma^2 = Poisson + eps(c) P_stoch(k)`
   with the stochastic power measured from the collapse channels' variance over small-scale phase draws at fixed
   large scales (Layer 4's term, now with a measured shape). Without it, every sampler that moves the small-scale
   phases will pull theta toward the smoothest channel.

### 7.16 (2026-10-03) The stochastic-noise term: the first joint HMC whose tracer parameters stay near the truth

**Measurement first (`LA_DIAG=stoch`, `results/tracer_stoch_stoch_mapend_500.json`).** At the MAP endpoint, keep the
modes `k <= 0.4`, redraw everything above from the prior (4 draws), forward with c_cal, and measure the across-draw
scatter of the galaxy field per k shell in units of the data's noise per mode:

| k | 0.025-0.06 | 0.06-0.09 | 0.09-0.13 | 0.13-0.18 | 0.18-0.25 | 0.25-0.31 | 0.31-0.40 | 0.40-0.50 |
|---|---|---|---|---|---|---|---|---|
| P_stoch / noise | 0.077 | 0.072 | 0.081 | 0.086 | 0.097 | 0.121 | 0.181 | 0.253 |
| P_data / noise | 22.7 | 11.0 | 7.3 | 5.4 | 3.9 | 3.2 | 2.6 | 2.1 |

Unconstrained small-scale phases change the band-limited tracer field by 8-18% of the noise per mode (11% of the
signal at k = 0.3-0.4); summed over ~10^5 in-band modes, suppressing the collapse amplitude (which scales this as
c^2) is worth ~10^4 in the potential -- the size of every pull seen in 7.11-7.15.

**The term (`LA_STOCH_NOISE=<that json>`).** Per mode the whitened noise variance becomes `1 + lam(c) s(k)`, `s(k)` the
measured table, `lam = (A_coll(c) / A_coll(c_ref))^2` (A_coll = the collapse channels' mean contribution); quadratic
and log-determinant terms, theta gradient through lam, phase cotangent with `W / (1 + lam s)`. Diagonal in k (an
approximation: the footprint makes the true covariance non-diagonal). Joint gradient check: theta `2e-4 - 3e-3`, x
`2.6e-2 -> 5.8e-3` (the usual float32 convergence).

**A/B test** -- identical configuration (start from the held-theta MAP endpoint `map_held_500`; band-limited likelihood
`k <= 0.4` with multiscale warm-up; theta started and prior-centred at theta_cal; occupation slope / curvature free (sd
1), satellite intercept / slope and O_1 tight (sd 0.05); block 2:1), with and without the term:

| traj | O_1: control | O_1: + stochastic term | low-mass central: control | + term |
|---|---|---|---|---|
| 20 | 0.231 | **0.209** | 0.860 | **0.900** |
| 30 | 0.271 | **0.219** | 0.802 | **0.888** |
| 40 | 0.320 | **0.227** | 0.738 | **0.884** |
| truth | 0.200 | | 0.891 | |

Final (`hmc_band_stoch_500`, 120 trajectories, posterior = the 51 after the multiscale warm-up, all on the full
band-limited likelihood; `results/hmc_tracer_posterior_hmc_band_stoch_500.png`, movie
`hyppm_movies/hmc_tracer_sampling_hmc_band_stoch_500.mp4`):

| | occupation slope | curvature | f_sat lowest | f_sat highest | O_1 |
|---|---|---|---|---|---|
| posterior | 0.26 +- 0.02 | 0.35 +- 0.03 | 0.16 +- 0.01 | 0.55 +- 0.02 | **0.227 +- 0.005** |
| truth | 0 | 0 | 0.11 | 0.48 | 0.200 |

with the realisation's IC reconstruction the best of any joint chain: running-mean `sqrt(rA)` `0.94 / 0.92 / 0.87 /
0.77 / 0.59 / 0.40 / 0.21` (vs `0.77 / 0.87 / 0.80 / 0.66 / 0.48 / 0.34 / 0.20` for the CR-start joint HMC of 7.13).

* **The stochastic term removes the dominant pathology**: O_1 within 0.03 of the truth (vs 0.32-0.84 in every
  earlier configuration), the low-mass centrals kept, the satellite fractions within ~0.05-0.07 and ordered, and
  theta does NOT move when the fine multiscale levels enter.
* **Residual**: the occupation shape tilts toward high mass (slope 0.26, curvature 0.35, i.e. the highest-level
  weights ~1.5x the truth) and the low-mass satellite fraction creeps up (0.10 -> 0.18 over the run); the histogram
  widths are still the conditional width given slowly moving phases, so the 4-17 sigma offsets are not calibrated
  posteriors. Candidate causes, in order: the diagonal-in-k approximation of the stochastic covariance; s(k)
  measured once at the MAP endpoint with c_cal (it should scale per channel group, not with one collapse amplitude --
  high-mass channels are the rarest and most stochastic); the 50-trajectory span.
* **Recipe as it stands** (each piece measured above): calibrate theta on simulations with known ICs (7.15) ->
  MAP anneal with theta held there -> measure s(k) at the MAP endpoint -> HMC from the MAP endpoint on the band the
  phases describe, multiscale warm-up, theta = smooth hod shape with the small-scale parameters under a calibrated
  prior, block 2:1, stochastic-noise term. Next: s(k) per channel group (high- vs low-mass), longer chains, then the
  1 Gpc/h mock and DESI.

### 7.17 (2026-10-03) First real-data run of the new tracer: DESI DR1 BGS with an Abacus-calibrated BGS theta held

**Calibration on simulations** (`abacus_tracer_validation.py calib_hod`, `results/tracer_calib_abacus_bgs.json`): the
5-parameter hod shape fit with TRUE ICs on the Abacus BGS-like galaxies (central-dominated HOD, z = 0.2, 6 training
boxes), lightcone reference c0 = (central 0.7, satellite 0.3, O_1 0.1): theta_cal = `(-0.11, +0.91, -1.68, +0.27,
+1.26)` -- satellite fraction rising 0.05 -> 0.41 across the ten levels, an upturned occupation shape, O_1 share
raised. Out of sample (6 test boxes, 0.1 < k <= 0.4): P_err / P_shot **0.512** against 0.582 for the reference c0.

**MAP** (`lcmap_desi_bgs_hod`, same data and slab as `lcmap_desi_bgs_real`: 2 x 2 x 0.25 Gpc/h, 64 chunks, DR1
BGS_BRIGHT-21.5): 10-level hod tracer, theta held at theta_cal (converted to this geometry's coefficients at the start
state: centrals `1.15 0.77 0.56 0.44 0.38 0.36 0.36 0.39 0.46 0.57`, satellites `0.06 ... 0.40`, O_1 0.153); 50-iteration
schedule, 31 completed (40 GB node, ~340 s / iteration + two mass refreshes; stopped by the allocation at the full band
k = 0.40). Absolute checks: model mock sigma_8 0.8332 vs 0.8339, matter skew +22.8.

* **The bias mismatch is gone at the start.** sqrt(P_model / P_data) in the footprint before any fitting: `0.96 /
  1.03 / 0.98 / 0.96` at k = 0.025-0.18, against `1.12 / 1.21 / 1.16 / 1.14` for the old tracer -- the
  `b_BGS ~ 0.83 b_tracer` of DESI_BGS_REAL_DATA_TEST.md sec 3 removed by the simulation calibration, not by the ICs.
* **Endpoint vs the old tracer's endpoint (75 iterations):**

| k shell | 0.025 | 0.058 | 0.093 | 0.133 | 0.18 | 0.25 | 0.31 |
|---|---|---|---|---|---|---|---|
| data r, new (31 it) | 0.93 | 0.95 | 0.93 | 0.91 | 0.87 | 0.82 | 0.74 |
| data r, old (75 it) | 0.93 | 0.95 | 0.94 | 0.92 | 0.89 | 0.85 | 0.78 |
| IC amplitude in footprint, new | **0.97** | **0.93** | **0.89** | 0.83 | 0.79 | 0.80 | 0.86 |
| IC amplitude in footprint, old | 0.90 | 0.87 | 0.83 | 0.80 | 0.78 | 0.79 | 0.85 |

  The same fit quality in less than half the iterations, with LESS IC shrinkage at every low-k shell -- the
  prior-arbitrage failure the old tracer showed on BGS is reduced where it was largest. IC excess kurtosis 0.02,
  amplitude outside the footprint 1.00.
* Movie (native galaxies only, truth panels greyed, footprint outlined):
  `/pscratch/sd/c/cjacobus/hyppm_movies/anneal_six_panel_ms_msl_movie_lcmap_desi_bgs_hod_native.mp4`; side-by-side
  `results/desi_bgs_vs_model_lcmap_desi_bgs_hod_s0.png`; S1 diagnostics `results/lc_tracer_diag_lcmap_desi_bgs_hod.png`.
* Not yet done on real data: the HMC stage (one trajectory on this slab is 15-25 min on a 40 GB node), and freeing the
  identifiable parameters (occupation shape) with the stochastic-noise term (7.16). Both need the 80 GB nodes.
* **S1 diagnostics at the new endpoint** (`results/lc_tracer_diag_lcmap_desi_bgs_hod.{json,png}`, vs 7.2's old-tracer
  endpoint): residual chi^2/dof (data-noise units) `0.56 / 0.49 / 0.46 / 0.47 / 0.50 / 0.57` at k = 0.07-0.35 (old
  `0.39 / 0.34 / 0.33 / 0.35 / 0.39 / 0.49`: less noise fitting, though also fewer iterations); radial-shell
  `b_data / b_model(prior draw)` `0.80 / 0.89 / 0.90 / 0.90 / 0.80` (old `0.76 / 0.84 / 0.85 / 0.85 / 0.74`; the
  mock here is the REFERENCE c0, not the held theta); monopole signal power data / model `0.78 0.68 0.64 0.58 0.54 0.48
  0.43 0.38 0.34` at k = 0.04 ... 0.55 (old `0.69 0.59 0.54 0.47 0.41 0.34 0.27 0.20 ~0`) -- the small-scale excess is
  smaller but still present. **Unchanged: the fit's mean abundance is 0.77 of the data's** (old 0.755): the total is
  fixed to the reference at the START state, and the MAP state has fewer collapsed sites (channel means 1.11 vs 1.30
  at a typical realisation, 7.15) -- the abundance should be anchored to the data's mean directly, not to the
  reference model's.
* Native side-by-side pixel correlation `r = 0.31` at the 1.95 Mpc/h cell (Poisson-dominated sparse data; the
  smoothed comparisons are deliberately not produced, per the user).

### 7.18 (2026-10-03) Real-data HMC submitted (batch)

`slurm/lc_hmc_desi_hod_1node.sbatch`, 6 chained 4-hour chunks (jobs 59286364 ... 59286374), tag `lchmc_desi_bgs_hod`,
logs `results/lc-hmc-bgshod-<jobid>.out`. The 7.15-7.17 recipe on DESI DR1 BGS: start from the frozen MAP endpoint
(`hyppm_runs/desi_bgs_hod_map_endpoint_it31.npy`), band-limited likelihood k <= 0.4 plus a 25-accept multiscale
warm-up, 10-level hod tracer with theta started / prior-centred at the Abacus BGS calibration (occupation slope and
curvature free, sd 1; satellite intercept / slope and O_1 sd 0.05), block 2:1, and the stochastic-noise term with
s(k) measured at the DESI MAP endpoint by the first chunk (`results/tracer_stoch_desi_bgs_hod_mapend.json`). L = 6
(~7-8 min / trajectory expected on one 80 GB node; ~150 trajectories over the chain). Render afterwards with
`plot_hmc_tracer_sampling.py lchmc_desi_bgs_hod` (posterior + sliders; there is no truth on real data, so the
"truth" tick shows the reference c0) and the 6-panel renderer with `SIX_NOTRUTH=1`, native galaxies only.
Check first: the theta traces (does the occupation shape stay near the calibration?), the IC amplitude inside the
footprint (should stay ~0.9-1.0 at k < 0.1), IC kurtosis ~0, and the stochastic-term table.

### 7.19 (2026-10-04) Real-data HMC: batch chain still queued; a short interactive run instead

The 7.18 batch chain had not started after ~19 h (Priority, no start estimate; 12 older superseded jobs queued ahead).
The same configuration was run interactively on a 40 GB node as `lchmc_desi_bgs_hod_int` (L = 4; separate tag so the
batch chain cannot collide with it; the batch chain will reuse the s(k) table this run measured).
* **s(k) at the DESI MAP endpoint** (`results/tracer_stoch_desi_bgs_hod_mapend.json`): P_stoch / noise `0.068 0.068
  0.069 0.072 0.077 0.089 0.121` at k = 0.04 ... 0.35 -- a little below the mock's (0.08-0.18), as expected for a
  central-dominated sample.
* **13 trajectories** (~15 min each; two early rejections while dual averaging overshot, then eps 0.006 -> 0.024,
  acceptance ~0.9-1.0). theta did not move measurably from the Abacus BGS calibration (5 joint moves at small eps);
  IC amplitude in the footprint `0.96 / 0.93 / 0.90 / 0.84 / 0.80` (k = 0.025 ... 0.18) throughout, kurtosis 0.016,
  amplitude outside the footprint 1.01. This is a chain that has barely left the MAP: it shows the sampler is stable
  on the real data with the full recipe, not yet a posterior.
* Movie (native galaxies, truth panels greyed, footprint outlined):
  `/pscratch/sd/c/cjacobus/hyppm_movies/anneal_six_panel_ms_msl_movie_lchmc_desi_bgs_hod_int_native.mp4` (12 frames);
  parameter traces `results/hmc_tracer_posterior_lchmc_desi_bgs_hod_int.png` (the "truth" tick there is the reference
  c0 -- there is no truth on real data).
* 2026-10-04: the 12 superseded queued jobs (6 `hyppm-lc-bgstr` profiled-MAP chunks, 6 `hyppm-lc-hmctr` 1 Gpc chains)
  cancelled at the user's request; the only queued work is the 7.18 chain (jobs 59286364 ... 59286374). **To resume:**
  check `results/lc-hmc-bgshod-*.out`, then render with `plot_hmc_tracer_sampling.py lchmc_desi_bgs_hod` and the
  6-panel renderer (`SIX_NOTRUTH=1`, native galaxies only, footprint contour) as in 7.19.

### 7.20 (2026-10-06) A FoG mixture kernel for HEFT, forward test on Abacus: it works as designed, and the collapse tracer still wins on r(k)

**Question.** Can HEFT's missing Fingers of God be absorbed with few parameters, safely? The existing HEFT dispersion
model (`hyppm/dispersion.py`, `sigma_v(q) = sigma0 sqrt(softplus(1 + c1 O_delta + c2 O_delta2 + cs O_s2)/softplus(1))`,
only ever held at the truth on self-consistent mocks) has two unsafe properties: the width depends on the ICs (a second
IC lever, the prior-arbitrage route), and it smears ALL weight, so `K(k_par) -> 0` and a too-wide sigma demands an
unbounded IC inflation along the LOS. Proposed instead, a central/satellite **mixture** applied to the combined HEFT
weight:

    K(k_par) = (1 - f_s) + f_s exp(-k_par^2 sigma^2 / 2)

Two parameters (`f_s` linear -> profilable; `sigma` one sampled scalar with a virial prior). Guarantees by construction:
`K(0) = 1` (abundance, transverse and `k_par = 0` modes untouched; low-k limit = the EFT `k_par^2` counterterm with its
sign FIXED to suppression); `1 - f_s <= K <= 1` (no mode removed; worst-case IC compensation `1/(1 - f_s)`, LOS modes
only); IC-independent (no new gradient path into the ICs). Production form: 1 central + 3 Gauss-Hermite deposits of the
combined weight along `r_hat` (the S3 machinery). New absolute health check it suggests: IC amplitude ALONG vs ACROSS
the LOS in the footprint, `A_par / A_perp ~ 1` (the isotropic prior is the only thing a wrong FoG can push against).

**Test** (`investigations/abacus_fog_forward.py`, CPU only; the cached 7.5 boxes: Abacus's own ICs -> BullFrog PM ->
redshift space along z, z = 0.2, Abacus HOD galaxies). Coefficients fit on the 7.5 TRAIN boxes (3000, 3002, 3004, 3007,
3011) at `k <= 0.4`, scored on the four TEST boxes 3001, 3003, 3005, 3009 (shell sums pooled first, then ratios).
HEFT + kernel: the 5 bias coefficients profiled at every point of a `(f_s, sigma)` grid (`f_s` 0-0.8 step 0.05; `sigma`
0.5-12 Mpc/h), minimum of the train residual. Kernel applied exactly in Fourier (periodic, plane-parallel -- validation
only). Absolute checks on every test box: `sigma_8 / band-limited 1.019-1.029`, evolved matter skew `+27.3 ... +28.0`
(floor 2.20). Records: `results/abacus_fog_forward_ph{3001,3003,3005,3009}.json`, pooled
`results/abacus_fog_forward_agg.{json,png}`; pictures `results/abacus_fog_forward_{bgs,sat}_ph*.png` (Abacus matter,
Abacus galaxies, the three model fields at the native 1.95 Mpc/h cell, 20 Mpc/h slab, LOS vertical, 150 Mpc/h zoom).

**The kernel recovers the physics it encodes.** One fit (the same train boxes for every test box):

| target | HOD f_sat (test boxes) | fitted f_s | fitted sigma | train chi^2 gain over no FoG |
|---|---|---|---|---|
| sat | 0.283-0.290 | **0.30** | 8 Mpc/h (~650 km/s at z = 0.2) | 3.4% |
| bgs | 0.071-0.075 | 0.05 | 12 (grid edge; irrelevant at this f_s) | 0.06% -- switched off |

**r(k), test boxes pooled** (galaxy data incl. shot noise; bin centres; paired per-box differences have s.e.m.
`<= 0.001` at `k >= 0.1`):

| k | 0.04 | 0.09 | 0.125 | 0.175 | 0.225 | 0.275 | 0.35 | 0.45 |
|---|---|---|---|---|---|---|---|---|
| bgs HEFT | 0.981 | 0.959 | 0.939 | 0.911 | 0.882 | 0.854 | 0.816 | 0.769 |
| bgs HEFT + kernel | 0.981 | 0.959 | 0.940 | 0.911 | 0.882 | 0.855 | 0.817 | 0.770 |
| bgs collapse S3 | **0.986** | **0.968** | **0.952** | **0.930** | **0.907** | **0.887** | **0.854** | **0.814** |
| sat HEFT | 0.986 | 0.971 | 0.953 | 0.928 | 0.899 | 0.871 | 0.828 | 0.777 |
| sat HEFT + kernel | 0.986 | 0.971 | 0.953 | 0.930 | 0.902 | 0.876 | 0.835 | 0.786 |
| sat collapse S3 | **0.987** | **0.973** | **0.956** | **0.936** | **0.912** | **0.890** | **0.854** | **0.810** |

In decorrelation units, `(1 - r)/(1 - r_HEFT)`: the collapse tracer is **0.75-0.80 on bgs at every k** and 0.85-0.94 on
sat; the kernel is 1.00 on bgs and **0.96-0.98 on sat at k >= 0.17** (0.99-1.00 below k = 0.15).

* **The kernel does what it is designed to and no more.** It finds the satellite fraction to within 0.01-0.02, switches
  itself off on a central-dominated sample, and buys ~4% of HEFT's decorrelation on the satellite-rich one, all at
  `k >~ 0.15` where `k sigma >~ 1`.
* **It does not close the gap to the collapse tracer, which is the larger effect on BOTH targets**: on bgs the kernel
  has nothing to do, and the collapse tracer still removes ~20% of HEFT's `1 - r` at every k down to `k = 0.04`. The
  collapse tracer's advantage is the deterministic part of the galaxy field (which cells host galaxies), not FoG.
* **Why the kernel matters for INFERENCE more than r shows: without FoG, HEFT's bias coefficients absorb it** (sat,
  train fit): `b_O1 0.54 -> 1.15`, `b_delta 1.53 -> 1.06`, `b_lap +0.69 -> -0.99` (the isotropic `lap` term was playing
  an anisotropic counterterm, with the wrong sign for FoG), and the lowest shell's residual `P_err/P_shot 1.02 -> 0.68`
  (ph3001). A 30% shift in `b_delta` caused by a small-scale effect is exactly the kind of error that lands on the IC
  amplitude in a field-level chain. bgs coefficients barely move (`b_delta 0.49 -> 0.40` with `f_s = 0.05`).
* The Poisson reference `sqrt(1 - P_shot/P_data)` lies BELOW every model's r (all three tracers are sub-Poisson,
  `P_err/P_shot 0.5-0.73`), so it is not a ceiling and must not be quoted as one.

**Caveats.** One HOD family, no velocity bias in the targets; one kernel fit (the train boxes are shared, so the
identical `(f_s, sigma)` across test boxes is not four independent recoveries); a grid fit, sigma resolved only to
the grid step; plane-parallel Fourier kernel (production would be the Gauss-Hermite deposit along `r_hat`); r is
model-vs-data, and IC bias proper (the Level 1 Fisher-bias propagation `delta x = (F + P)^-1 J^T N^-1 r`, and `A_par /
A_perp`) is not yet measured. **Next:** that Level 1 test for HEFT, HEFT + kernel and S3 on these boxes; a third
target with velocity bias / assembly bias neither model was calibrated on.

### 7.21 (2026-10-06/07) Level 1 Fisher-bias test: harness built, HEFT solves NOT converged -- superseded by 7.26 (converged, exact J v)

**Purpose.** Measure what a tracer's misspecification does to the INFERRED ICs, not to P(k): at the true ICs of an Abacus
box, with coefficients fit on other boxes, the first-order posterior-mode shift is
`dx = (I + J^T N^-1 J)^-1 J^T N^-1 r`, `r = d - m(x_true)`, whitened IC variables, Poisson N, band k <= 0.4.
Harness `investigations/abacus_fisher_bias.py` (full 256^3 forward: Zel'dovich -> BullFrog PM, the 7.5 frozen
schedule -> z-space -> tracer; the differentiable forward reproduces the cached 7.5 fields to 2-3e-4); per k shell
`A_bias = sum Re(dx^ x0^*) / sum |x0^|^2` with data-noise and posterior sigmas (diagonal approximations).

**What went wrong, in order (each a reusable lesson):**
1. `jax.jit` of the whole 256^3 forward captured ~9.5 GB of constants (DISCO-DJ's scatter index lists, per call site):
   ~60 GB host RSS per process, two of four processes died. Fix: eager forward (4.8 GB RSS, 42 s per CG iteration).
2. DISCO-DJ's scatter has only a custom VJP: `jax.jvp` fails; `jax.linear_transpose` of the VJP fails; reverse-over-
   reverse works at 64^3 but runs out of memory at 256^3. J v from a finite difference of the forward was used instead.
3. **CG diverged at 256^3** (relative residual 0.65 -> 23 on HEFT). The FD J v is inconsistent with the exact J^T by
   1.2e-3 (eps = 1e-3, float64; 3.7e-3 at eps = 1e-2 in float32, and float64 alone did NOT help -- the error is FD
   truncation, not precision), and multiplied by the measured shell Fisher (F_k up to ~365 at k = 0.05) it breaks the
   symmetry CG relies on. Of the 24 float64 solves only 5 collapse-tracer solves reached residual <~ 0.05; every HEFT
   solve stalled at 0.5-1.1 and diverged.
4. **Fix built and validated at 64^3, NOT yet run at 256^3:** a plain-JAX CIC scatter / gather in the harness (the
   same node convention, = DISCO-DJ to 1.3e-15 on the forward for all three tracers), giving exact forward mode: dot
   test <Ju, v> vs <u, J^T v> 1.3e-7 / 3.4e-7 / 3.3e-7 (HEFT / HEFT + FoG / S3), CG 0.78 -> 9e-3 in 25 iterations with no
   divergence (`FB_CIC=jnp`, default). The user asked for an adjoint-only alternative (H v by central difference of the
   gradient, which is symmetric to O(eps^2)) -- not built.

**Only converged numbers (collapse tracer S3, preliminary):** band IC amplitude shift -0.9 to -1.4% (boxes 3001 sat /
bgs, 3003 sat / bgs, 3009 bgs) against a data-noise scatter of 0.09-0.10% -- ~10x the noise, 7-9 posterior sigma, larger
at k < 0.05 (-2 to -4%), slightly larger along the LOS. The HEFT / HEFT + FoG comparison the test exists for is open.

### 7.22 (2026-10-06) HEFT + FoG wired into the production forward; first snapshot MAP with it

* **Local operators** (`hyppm/tracer/heft_local.py`; the Fourier basis needs a sharp-k filter and an inverse Laplacian,
  neither available on an open chunk): smoothing by the ladder's own three-tap cascade to `rs = 1/Lambda = 2 dx / pi`;
  O_1, O_delta, O_delta2, O_lap (7-point) from delta_L; O_s2 from central differences of the chunk's smoothed psi1. On a
  random field vs the Fourier basis: corr 0.973 / 0.946 / 0.944 / 0.796 (delta, delta2, s2, lap), std ratio
  0.89 / 0.79 / 0.69 / 0.84 -- a different (Gaussian-smoothed) basis, calibrated with the same function it runs with.
* **Production option** `LH_TRACER=heft` in `hyppm/lightcone/lightcone_hmc_mosaic.py` (default "ladder", byte-identical;
  the snapshot override's asserted replacements still apply): five channels, each deposited through the FoG mixture,
  adjoint wrt (xl, pl, Dl, dL, psi1). Driver gradient gate (`LA_CHECK`, snapshot 3x3x3): rel 3.3e-3 (h = 0.01) /
  1.8e-3 (h = 0.003), the ladder's level.
* **LRG calibration at z = 0.5** (`abacus_heft_local_calib.py`, small boxes 3000-3003 / 3004-3005, true ICs, PERIODIC
  run_no_split forward): FoG fit f_s = 0 (centrals only -- the kernel switches itself off); c = (0.957, 0.754, 0.368,
  -0.303, -3.146); out of sample P_err / P_shot 0.57-0.59 at k = 0.1-0.4 vs the ladder's 0.44.
* **MAP** (`snap_lrg_heft`, the r3fz configuration exactly, its own s(k)): galaxies vs data r 0.98 -> 0.53 (shells
  0.025-0.5), kurtosis -0.01, A outside 1.00-1.04, **but A inside 1.06 / 1.22 / 1.22 / 1.14 at k = 0.025-0.13** (runbook
  range 0.8-1.0; r3fz 1.00 / 1.12 / 1.07 / 0.97), and T(k) = P_x / P_truth 1.08-1.13 at k = 0.04-0.09. Matter r(k) vs the
  Abacus truth (whole cube) is higher than the collapse tracer's at every k (0.936 / 0.942 / 0.885 / 0.820 / 0.661 /
  0.524 vs 0.908 / 0.925 / 0.855 / 0.774 / 0.603 / 0.466 at k = 0.02-0.35), but the amplitude says the gain is bought by
  inflating the ICs: the mock under-predicted the data's clustering by 10-20% at the start (sqrt(P_data / P_mock)
  1.1-1.2). Cause found in 7.23. Figures `results/snapshot_halo_compare_snap_lrg_r3fz_vs_snap_lrg_heft_2x2{,_rho}.pdf`,
  `snapshot_halo_compare_rk_*`, `snapshot_halo_r2_*_snap_lrg_heft*`.

### 7.23 (2026-10-06) HEFT + FoG with a full adjoint; first bias scan -- the periodic calibration does not transfer

* **Production changes** (all opt-in under `LH_TRACER=heft`): the FoG parameters `(f_s, sigma_1)` are a broadcast
  RUNTIME ARGUMENT of the chunk functions (`LH.HEFT_FOG`, no recompile per value); the adjoint returns
  `dU / d(f_s, sigma_1)` (`Mdl["last"]["g_fog"]`); `LH_HEFT_MODE` = `channels` (5, default) / `split` (10: central and
  satellite channels separately, so a fixed-IC fit profiles c AND f_s exactly) / `combined` (1 channel at c0).
* **Validation** (driver `LA_CHECK`, snapshot 3x3x3, FoG ON at f_s = 0.3, sigma_1 = 4): IC gradient 1.5e-3, f_s 1.3e-6,
  sigma_1 3.3e-4 vs central differences. The three modes give the same galaxy field to 7e-6 / 1e-4 (float32).
* **Efficiency** (warm, 3 x A100-80): forward 14.5 / 19.3 / 11.3 s (channels / split / combined), adjoint 24.7-25.8 s in
  every mode (it was already one combined deposit). The dynamics dominate; the tracer is not the lever.
* **Bias scan** (`LA_DIAG=biasscan`, driver; true ICs from `snapshot_halo_post.py eps_true`, round trip corr 0.99974):
  split mode, one forward per sigma_1 on a grid, then for every k_max (the production smoothstep band) the 10 x 10 Gram
  matrix profiles c and f_s exactly; Fisher errors at fixed FoG. LRG cube, LA_STOCH_MAP on: **c_delta = 1.24-1.30 for
  k_max = 0.075-0.5 against 0.754 from the periodic small-box calibration** -- the production mosaic forward at the true
  ICs wants ~1.7x more linear bias. That is the 7.22 IC inflation: with c_delta held at 0.754 the model under-predicts
  the clustering and the MAP pays with the ICs. The quadratic terms drift with k_max (c_delta2 0.23 -> 0.45, c_s2 -0.14
  -> -0.66 over 0.1-0.6); FoG not detected for LRGs (Delta chi^2 <= 2.2). `results/heft_biasscan_heft_biasscan_lrg.png`.
* **Rule this produces:** calibrate tracer coefficients on the forward model the inference RUNS, not on a different one
  at the same dx. The periodic run_no_split and the production mosaic differ by the mosaic's small-scale deficit (T3a).

### 7.24 (2026-10-06) Satellite-rich sample; why the bias terms drift with k_max, and what does and does not stop it

* **Sample** (`investigations/snapshot_satrich_catalog.py`): ph000's own CompaSO haloes (398,851,371 at z = 0.5), the
  NFW-satellite generator of the BGS-like sample (`bgs_hod_nfw.bgs_galaxies`, now with an `hod=` argument, default
  unchanged) with the 7.5 'sat' HOD (0.25, 0.55, 1.05): log M_min 13.161, f_sat 0.256, median satellite sigma_v 470
  km/s, n = 3.0e-4. Cube data 3x3x3 and slab 3x3x1 (`snapshot_halo_map.py data`, 20,008 galaxies in the slab footprint).
* **Scans** at the true ICs, both samples, raw basis and three alternatives, plain band likelihood (no LA_STOCH_MAP),
  same normalisation (gbar = 1.231): `results/heft_biasscan_v2_{LRG,satellite-rich}.png`, both samples overlaid in the
  standard basis `results/heft_biasscan_samples.png`. Satellite-rich, raw basis: c_delta 1.73-1.77 flat over
  k_max = 0.05-0.4; c_1 ~ 0 (LRG ~ 1); c_delta2 0.88 -> 1.12; **FoG strongly detected** (Delta chi^2 12 at k_max = 0.1,
  316 at 0.2, 3450 at 0.4, 9600 at 0.6), f_s 0.49-0.6 above k_max ~ 0.15 (about twice the number fraction: satellites
  sit in the most biased haloes), sigma_1 converging 4.5 -> 3.1 Mpc/h (at z = 0.5, x 1.25: ~4.6 at k_max = 0.4 against the
  generator's median sigma_v -> 5.3 Mpc/h).
* **Basis.** `heft_local.ortho_constants` (cosmology-only Gaussian moments, `results/heft_ortho_constants_abacus.json`:
  <d^2> = 2.392, <s^2> = 1.298, k_sd ~ 0, r_ld = -0.273, seed-stable to 0.4%) and `LH_HEFT_ORTHO`. **The fits in two
  bases are exact linear transforms of each other** (checked to 3 digits at k_max = 0.4, up to one common factor 0.77 =
  the ratio of the driver's gbar for the same five numbers in the two bases -- gbar is computed from the reference
  coefficients): a basis changes the PARAMETRISATION, never the fit.
  * Subtracting the Gaussian means of O_delta2, O_s2 makes c_1 flat (0.914-0.925, satellite-rich): it stops absorbing
    <d^2>, <s^2> whenever c_delta2, c_s2 move. **Adopt** (`results/heft_meansub_constants_abacus.json`).
  * Orthogonalising O_lap against O_delta over the FULL band is counter-productive: at low k, lap - r d ~ -r d, and
    c_delta's error grows 20x (0.64 vs 0.03 at k_max = 0.1). **Do not use.**
* **Priors** N(0, sd = 1, 1, 5) on c_delta2, c_s2, c_lap: act only below k_max ~ 0.1 (mainly c_lap), as designed; the
  low-k swings were inside their error bars. **k^2, k^4 counterterms** on the O_delta channel: flatten c_lap partly
  (-3.98 -> -3.54 at k_max = 0.4, LRG), do not touch c_delta2 / c_s2.
* **The real drift (k_max >~ 0.2) is model error, in every variant.** c_delta2 rises and c_s2 falls from where the
  production forward's matter power drops (T3a: 0.81 at k = 0.2-0.3, 0.70 at 0.3-0.4 of Abacus): the quadratic operators
  add small-scale power and are used to compensate. No basis or prior removes it. It stops only with (a) a dedicated
  scale-dependent nuisance on the matter (the default config's T(k) polynomial), (b) a forward without the deficit, or
  (c) inferring the bias terms at k_max ~ 0.2-0.25, where they plateau, and holding them above that (7.25).

### 7.25 (2026-10-06/07) Does it change the MAP? Satellite-rich slab (3x3x1), r(k) against the Abacus truth

All arms: HEFT + FoG, the r3fz MAP configuration (50 + 14 iterations, freeze `slide`, cap 0.4), no LA_STOCH_MAP unless
stated. **Small-box calibration of the satellite-rich sample** (periodic forward, `AL_SAMPLE=satrich`, out of sample
P_err / P_shot 0.66-0.73): c = (0.018, 1.259, 0.894, -0.179, -2.700), f_s = 0.30, sigma_1 = 6.42 Mpc/h.

| arm | coefficients | r(k) at k = 0.1 / 0.17 / 0.27 / 0.35 | T(0.17) | IC A inside, k ~ 0.06-0.09 | coefficients at the end |
|---|---|---|---|---|---|
| A | held at the small-box calibration | 0.866 / 0.725 / 0.538 / 0.413 | 0.76 | **1.14 / 1.14** | (held) |
| C | profiled, mean-subtracted basis, priors from the scan's k_max wander | **0.883 / 0.757 / 0.555 / 0.430** | 0.70 | 1.01 / 1.01 | c_s2 -1.53, c_lap +5.97 (priors -0.18 +- 0.13, -2.70 +- 0.66: 10-13 sigma) |
| B | profiled, raw basis, isotropic sd 0.5 | 0.869 / 0.733 / 0.540 / 0.423 | 0.65 | 1.06 / 1.03 | c_s2 -1.19, c_lap +1.69 |

* A reproduces the LRG pathology: the periodic calibration's c_delta (1.26) is far below the production forward's (1.77,
  7.24), and the MAP inflates the ICs. C has the best r(k) and healthy amplitudes, but its PROFILED coefficients run 10-13
  prior sigma away -- the data overwhelm the priors once the phases move (the 7.14 mechanism). Profiling during a MAP is
  not safe; the bias terms should be held at values obtained where the phases are known.
* `results/snapshot_rkcmp_heft_exp_satrich.{png,json}`; logs `results/snap-map-hexp_sat_{A_held,C_ortho_prior,B_raw_profiled}.out`.

**Held at the k_max = 0.2 true-IC fit, phase likelihood to 0.7** (user, 2026-10-07; ORACLE-calibrated -- same box as the
data: the result shows what correct held terms achieve, not a blind result). Coefficients from the satellite-rich scan
at k_max = 0.2, raw basis: c = (-0.034 +- 0.035, 1.767 +- 0.018, 0.941 +- 0.019, -0.144 +- 0.051, -4.13 +- 0.58), f_s 0.51
(0.49-0.53), sigma_1 4.54 +- 0.49. New driver option `LA_GBAR_FIX`: the coefficients are relative to the scan's gbar
(1.231); a gbar recomputed from the held coefficients' own draws would rescale them. Model-error variance s(k) measured
at the true ICs for exactly these coefficients (`results/tracer_stoch_satrich_held02_trueIC.json`): s = 0.61 / 0.73 /
0.86 / 1.15 / 1.25 / 1.32 / 1.34 / 1.42 / 1.31 / 1.16 at k = 0.04 ... 0.65; amplitude C = P_md / P_mm 1.00 / 0.99 / 0.97 /
0.94 / 0.88 / 0.84 / 0.76 / 0.64 / 0.49 / 0.40 -- the held model is right at low k and short by up to 60% in cross-power at
k = 0.6-0.7 (the forward's deficit plus terms fitted at 0.2). s(k) down-weights those modes ~2x but cannot remove a
DETERMINISTIC shortfall, which a MAP can try to make up by inflating the free phases through mode coupling: the IC
amplitude inside is the decider, not r(k). Arms, all with LA_STOCH_MAP on that s(k):

| arm | phase likelihood to | free IC modes to | result |
|---|---|---|---|
| D1 | 0.7 | 0.4 | (running) |
| D2 | 0.4 | 0.4 | (queued) |
| D3 | 0.7 | 0.7 | (queued) |

Chain `/pscratch/sd/c/cjacobus/heft_map_held02.sh`; comparison `results/snapshot_rkcmp_heft_exp_satrich_held02.png`.

### 7.26 (2026-10-07) Level 1 at 256^3 with an exact J v: the satellite-rich target, three tracers

**Run.** `investigations/abacus_fisher_bias.py run PH HEFT,HEFT_FoG,S3 sat,bgs` on the four 7.5 test boxes (3001, 3003,
3005, 3009), one per GPU (4 x A100-80): plain-JAX CIC (`FB_CIC=jnp`, exact forward mode), **checkpointed** scatter /
gather (storing the 8 corners' indices and weights of every scatter and gather for the backward pass exhausted 80 GB --
recompute them instead), float32 forward (float64 was only needed by the finite-difference J v), 13 GB per GPU, ~73 s
per CG iteration (S3 ~120 s), 30 CG iterations, the best iterate kept. 64^3 smoke with these settings: forward = DISCO-DJ
to 1.8e-6, dot test 1.1e-5. Tracer coefficients are the 7.20 / 7.5 small-box fits (k <= 0.4, periodic forward), the
HEFT + FoG kernel at its 7.20 fit (f_s 0.30, sigma 8). The earlier finite-difference results are kept as
`results/abacus_fisher_bias_ph*_fd_unconverged.{json,out}`.

**Convergence.** Final relative residual: S3 0.02-0.03; HEFT 0.067-0.090 (best iterate); HEFT + FoG 0.055-0.073. The
band shift was stable to ~4e-4 over the last 5 iterations; the lowest-k shells of the two HEFT solves still moved ~1e-3
per 5 iterations (their low-k shifts may be slightly UNDER-estimated). No divergence anywhere.

**Satellite-rich target, mean of four boxes** (`results/abacus_fisher_bias_rk.{png,pdf,json}`; per box
`results/abacus_fisher_bias_ph{3001,3003,3005,3009}.json`):

| tracer | band A_bias (0 < k <= 0.4) | mean A_bias at k < 0.075 | rms A_bias over shells | rms (A / sigma_noise) | A_par - A_perp |
|---|---|---|---|---|---|
| HEFT | +0.80 to +0.89 % | -1.6 % | **1.33 %** | **5.6** | -1.9 to -2.3 % |
| HEFT + FoG | +0.60 to +0.71 % | -2.7 % | 1.90 % | 7.8 | -0.1 to +0.3 % |
| S3 (collapse) | -1.15 to -1.19 % | -3.0 % | 2.10 % | 8.9 | -0.9 to -1.2 % |

Reconstructed spectra of x = x0 + dx (from the saved shell statistics: r = (1 + A) / sqrt(1 + 2A + rms^2),
P_rec / P_true = 1 + 2A + rms^2): 1 - r(k) is nearly tracer-independent (2e-4 at k = 0.02 rising to ~5e-2 at k ~ 0.25 --
dominated by the response to the data's shot noise, the same for every tracer); P_rec / P_true is 0.93-0.96 at
k < 0.05 (S3 lowest, HEFT highest) and peaks at 1.07 (S3) / 1.15-1.16 (HEFT, HEFT + FoG) at k ~ 0.22. The excess power
at k ~ 0.15-0.3 is mostly the rms term (noise response plus misfit), not the amplitude shift.

* **The tracer with the smallest IC bias is HEFT, not the collapse tracer.** S3 shrinks the IC amplitude COHERENTLY at
  every scale (-3 % at k < 0.075, -1.2 % over the band, 13 noise sigma); HEFT TILTS it (-2 % at k ~ 0.03, +1.5 % at
  k ~ 0.2), so its band average partly cancels -- quote the scale-resolved shift or its rms, never the band mean alone.
  This reverses the ranking by P_err / P_shot (7.5, 7.20), where S3 wins: field-level fit quality and inference bias are
  different questions.
* **The FoG kernel does NOT reduce HEFT's bias overall.** It removes the line-of-sight anisotropy completely
  (A_par - A_perp -2 % -> ~0, the job it was built for), but it deepens the low-k shift (-1.6 % -> -2.7 %): with part of
  the weight smeared along the LOS the model's amplitude drops and the largest IC modes are pulled down to compensate.
  Its band mean falls 22 % only because the low-k and high-k shifts cancel more; the rms rises 1.33 -> 1.90 %.
* **Pre-registered predictions (external review, 2026-10-07): all three fail as stated.** (1) "HEFT without FoG has
  |A_bias| >= S3's": false on every summary. (2) "FoG cuts HEFT's bias on the satellite-rich target by >= 30 %": false
  (band mean -22 %, rms +43 %). (3) "Every tracer is more biased along the LOS": true for HEFT and S3, false for HEFT + FoG.
* **What this does and does not establish.** The forward is the periodic run_no_split at z = 0.2, not the production
  mosaic (7.23: calibrations differ between them), and the coefficients are small-box fits at k <= 0.4, not the k = 0.2
  held terms of 7.25. The ordering is a statement about these tracers as calibrated on this forward. The magnitude is the
  robust part: every tracer biases the band-limited ICs by 1-3 %, 6-13 times the data-noise scatter at (0.5 Gpc/h)^3 --
  to be stated before any phase-inference claim. Next: the BGS-like target (running at the time of writing), and the same
  test on the production forward with held k = 0.2 coefficients.

### 7.27 (2026-10-07) Joint (Omega_m, phases) inference on the small open box: validated, chains submitted (see the update)

*Hand-off summary of 7.27-7.37 (status, current recipe, pitfalls, next steps): `SAMPLING_RESULTS.md`.*

User decisions: small open box with FFT ICs (the sec 32 geometry), Omega_m at FIXED sigma_8 (h, n_s, Omega_b held), joint
HMC started from the truth; validate before short batch jobs. (Production cannot vary Omega_m: its FFT-free IC stencils
are fitted to one P(k) shape and its schedule / growth tables are frozen Python numbers.)

* **Cosmology as data in the open chunk** -- `hyppm/chunked.py`: `run_chunk(..., cosmo_scalars=)` takes the per-step
  cosmology-dependent numbers (schedule weights, D / E at the step midpoint, the warm-start growth ratio, the inflow
  shell's 2LPT factors, the substep deta, the initial-state D / E / dE/dD) as ARRAYS; `chunked.cosmo_step_scalars(cosmo,
  a_ini, schedule)` builds them on the host. Default None = unchanged. Gate `tests/test_w_run_chunk_cosmo_scalars.py`
  (3 tests, PASS; `results/gate_w_run_chunk_cosmo_scalars.json`): table vs default path at the same cosmology 2.4e-13
  (eager, float64 roundoff) and 6-8e-16 (jit); one compiled program serves Omega_m = 0.2885 and 0.3285 (1 cache entry);
  the existing run_chunk gates (test_v_run_chunk_jit) still pass.
* **Harness** `investigations/omega_hmc_open.py` (`validate` / `run`): super-box prior domain, footprint cube, open
  chunk with ghosts and inflow, Option A schedule (tau, deta, m cosmology-INDEPENDENT -- only the weights and growth
  tables vary), HEFT + FoG local tracer HELD (self-consistent mock), Gaussian likelihood per footprint cell. Per-Omega_m
  packs (prior filter sqrt(P/dx^3), schedule table, RSD factor) cached on a 5e-4 lattice and LINEARLY INTERPOLATED (a
  nearest-node pack made U piecewise constant -- fixed before any chain). dU/dOm by central difference (h = 1e-3).
  Joint HMC on (s, Omega_m), diagonal mass 1 + F(k) (one probe) and d2U/dOm2, dual-averaged step, per-chain RNG
  offsets (OM_CHAIN).
* **64^3 super-box (125 Mpc/h, 32^3 footprint): passes.** sigma_8 ratio 0.97, galaxy skew +15.5; dU/ds adjoint vs FD
  3.9e-4 (h = 0.01); dU/dOm converged for h <= 1e-3 (-483); U(Om) at the true phases minimum 0.3243 vs truth 0.3175 with
  sigma(Om | s_true) = 0.0035 (1.9 sigma, one noise realisation); 12-trajectory chain from the truth: |dH| 0.1-1.5 at
  eps ~ 0.04, acceptance 0.3-1, Omega_m moves 0.3175 -> 0.3193 -> 0.3176; 0.34 s per (U, dU/ds, dU/dOm).
* **128^3 super-box (250 Mpc/h, 64^3 footprint, the batch size): FAILS.** (1) dU/ds adjoint vs FD **5.9e-2 / 6.7e-2**
  (h = 0.01 / 0.003) -- the two FD steps agree with each other (-711 / -717), not with the adjoint (-669): a gradient
  error at this geometry (96^3 chunk, 128^3 ghost mesh), not FD noise; not localized. (2) dU/dOm still moving at
  h = 5e-4 (1469 -> 1840 over h = 8e-3 -> 5e-4). (3) sigma(Om | s) = 0.0006: at fixed WHITENED phases Omega_m reshapes
  delta_L everywhere, so it is pinned conditionally while the joint posterior is far wider along a degenerate direction
  (the phases compensating) -- HMC in these coordinates would crawl. Remedy to agree with the user before building:
  move Omega_m at fixed delta_L (Omega_m then enters through the prior's P(k) shape, the growth and the RSD factor), or
  a joint (Omega_m, s-rescaling) proposal. **No batch job submitted.**

**Update (same day): the gradient "error" was the check; the parametrization is fixed; chains submitted.**
* **Gradient localized** (`investigations/omega_gradcheck.py`, per-stage adjoint vs central FD at 128^3): whitening +
  extraction 2.7e-13, local operators 4.7e-13 (exact); dynamics positions 1.0e-2 (h = 1e-3) -> 5.6e-3 (1e-4) -> **1.5e-4
  (1e-5)**, momenta 4.1e-2 -> 6.0e-4, the z-space deposit 3.3e-2 -> 5.3e-3 -> **1.2e-3** (CIC's kink floor). The FD
  converges TO the adjoint as h shrinks: the forward is piecewise linear in the positions (CIC), and the first check
  used h = 1e-2 / 3e-3. Full U at 128^3: 2.0e-3 at h = 1e-5. **No adjoint bug**; the validation now uses h = 1e-4 / 1e-5.
* **Parametrization** (user: move Omega_m at fixed delta_L). Measured conditional width sigma(Om | phases) at 128^3 / 64^3:
  whitened (s fixed) 0.0006 / 0.0035; **centred (delta_L fixed) 0.0003 / 0.0010** -- tighter, because freezing delta_L
  freezes the ~2 million mostly UNOBSERVED super-box modes, whose power spectrum then measures P(k) shape. Each pure
  coordinate pins Omega_m through a different set of modes. **Partially non-centred** (`OM_PARAM=partial`, the default
  for the chains): delta_L(k) = S_fid^a S(Om)^(1-a) u, a_k = F_k / (1 + F_k), F_k the likelihood's shell Fisher at the
  truth (`OM_FISHER_OUT`, one probe: F = 3507 / 398 / 108 / 3.5 at k = 0.05 / 0.1 / 0.2 / 0.4), prior
  1/2 |R^a u|^2 - sum a_k log R_k: **sigma(Om | u) = 0.0018 / 0.0048** (3x / 6x wider than whitened / centred at 128^3),
  profile minimum 0.3179 vs truth 0.3175.
* **Smoke chain at 128^3** (partial, from the truth, 30 trajectories, `omega_hmc_smokep128`): post-warm-up acceptance
  ~0.86, |dH| <= 0.6 at eps 0.014, ~7 s per trajectory; Omega_m 0.3166-0.3185, mean 0.3175 +- 0.0005 over 15.
* **Batch** `slurm/omega_hmc_open.sbatch` (job 59514586, 1 node, 4 independent chains OM_CHAIN 0-3, 2 h, resumable --
  resubmit to extend); logs `results/omega-hmc-p128-chain<k>-<jobid>.out`, states
  `$PSCRATCH/hyppm_runs/omega_hmc_p128/chain<k>/`. Check first: acceptance, dH, Omega_m traces vs 0.3175 (the posterior
  mean need not equal the truth for one noise realisation; across chains it must agree), and the across-chain spread.
* **Debug chains** (`slurm/omega_hmc_open_debug.sbatch`, tag p128dbg, 30 min, L = 10): chain 0 (job 59514955) 203
  trajectories, post-warm-up acceptance 0.78, |dH| median 0.39 / max 2.0, Omega_m 0.3182 +- 0.0010 (halves 0.3180 /
  0.3185); chain 1 (59514956) 201 trajectories, acceptance 0.72, |dH| 0.46 / 1.9, Omega_m 0.3201 +- 0.0030 and DRIFTING
  (halves 0.3176 / 0.3226; U fell from 1179127 at the truth to ~1178491 -- the truth is not the mode for one noise
  realisation). Integrated autocorrelation of Omega_m 20-50 trajectories (ESS 3-8): the mechanics are healthy, the
  marginal in Omega_m is wider than sigma(Om | u) = 0.0018 and mixes slowly at L = 10 (Omega_m moves ~ a quarter of its
  conditional width per trajectory). No conclusion on Omega_m bias from these.
* **Resubmitted** with L = 30 (user): tag `p128L30`, job 59516990 + continuation 59516991 (afterany, resumes);
  logs `results/omega-hmc-p128L30-chain<k>-<jobid>.out`; the earlier L = 10 regular job 59514586 was cancelled before it
  started. Expect ~330 trajectories per chain per 2 h job (~21 s each).
* **Node chains (2026-10-07, interactive, tag `p128L30node`, 4 chains one per GPU, L = 30, partial)** -- state at 20:24,
  ~460 trajectories each: mechanics healthy (post-warm-up acceptance 0.78-0.82, |dH| median 0.31-0.40, max 2.1, no
  divergent trajectories, eps ~0.015), but **the chains have NOT converged**: Omega_m chain means 0.3167 / 0.3272 /
  0.3006 / 0.3229 (sd within chains 0.0035-0.0069; chain 2 still drifting, halves 0.3039 / 0.2972), pooled 0.3168 +-
  0.0113 vs truth 0.3175, **R-hat ~2.5**, integrated autocorrelation 42-80 trajectories, ESS 5-10 per chain. Movie of
  chain 0 with the pooled Omega_m histogram rendered when they stop (`investigations/omega_hmc_movie.py`,
  `/pscratch/sd/c/cjacobus/hyppm_movies/omega_hmc_p128L30node.mp4`).

**Issues, as understood now (2026-10-07):**
1. *The Omega_m marginal is far wider than any conditional.* sigma(Om | phases) = 0.0003 (delta_L held) / 0.0006
   (whitened held) / 0.0018 (partial held); the chains span 0.287-0.334. A 125 Mpc/h footprint at n_bar = 3e-4 with sigma_8
   held carries little shape / growth / RSD information on Omega_m, so a wide marginal is plausible -- the narrow
   conditionals come from the phases compensating along a direction the sampler does not move along directly.
2. *Hence a random walk in Omega_m.* Its momentum scale is set by the conditional curvature (m_Om = d2U/dOm2 at fixed
   phases), so one trajectory moves Omega_m by ~a fraction of 0.0018 while the target is ~0.01 wide: autocorrelation
   tens of trajectories, chains that disagree. No statement about Omega_m bias is possible from these chains.
3. *Expected, not a defect:* for one noise realisation the posterior need not be centred on the truth (the truth is not
   the mode: U fell ~600-3000 below its value at the truth in every chain); the test of unbiasedness is agreement of
   CONVERGED chains with the truth within the posterior width, and ultimately an ensemble of noise realisations.

**Two mixing moves built (`omega_hmc_open.py`, opt-in), validation queued for the end of the node chains:**
* `OM_INTERWEAVE=1` -- after each trajectory, one slice-sampling update of Omega_m with delta_L held ("centred"), then
  one with the whitened field held, the coordinates following, Jacobians included (log |det| of a k-filter = sum over
  modes of log of the filter) (Yu & Meng 2011). **Expectation: modest at best.** Both of these conditionals (0.0003,
  0.0006) are NARROWER than the partial one the HMC already uses; interweaving helps when the two augmentations' moves
  are weakly correlated, and here both are pinned by large numbers of modes. Kept because the user asked for it and it
  is cheap to test.
* `OM_SHEAR=1` -- a linear decorrelating reparametrisation s = s' + c (Om - Om_true), c = -H_ss^-1 H_s,Om (two gradients
  at the start, H_ss ~ the diagonal mass 1 + F(k)), unit Jacobian; m_Om re-measured in the new coordinates.
  **Expectation: the bigger lever** -- the phases follow Omega_m along the compensating direction automatically, so
  sigma(Om | s') should approach the MARGINAL width and Omega_m should move ~that far per trajectory. Risk: c is a
  linearisation at one point (the posterior's Omega_m-phase relation may curve over a 0.01-0.05 range); if so, refresh c
  after warm-up or along the chain.
* Validation runs (`/pscratch/sd/c/cjacobus/omega_mixing_tests.sh`, tags mixshear / mixiw / mixboth, ~25-60
  trajectories each from the truth): decide on (i) sigma(Om | s') in shear coordinates vs 0.0018, (ii) Omega_m
  displacement per trajectory and the autocorrelation after warm-up, (iii) acceptance / dH unchanged. A converged result
  needs either move to cut the autocorrelation to a few trajectories AND several chains agreeing (R-hat < 1.05) --
  then the Omega_m bias test is meaningful.
* **Mixing-move tests (2026-10-07 22:38-23:11, ~40-45 post-warm-up trajectories each from the truth):**
  final node chains (~800 trajectories): R-hat 1.90, ESS 6-13 per chain, pooled 0.3143 +- 0.0116; movies
  `hyppm_movies/omega_hmc_p128L30node{,_chain0}.mp4`. Mean |dOm| per iteration: plain 0.00053 (4 chains, 2997 steps);
  **interweaving 0.00088** (sub-moves centred / whitened 0.00035 / 0.00060), acceptance 0.87, ~17% more wall time per
  iteration -> ~2.4x more Omega_m diffusion per unit time: a modest gain, as predicted; still ~(0.01 / 0.0009)^2 ~ 130
  iterations per independent Omega_m sample. **Shear FAILED**: m_Om' = 9.8e8 (sigma(Om | s') ~ 3e-5, from 0.0018) and
  Omega_m froze. Cause: c = -H_ss^-1 H_s,Om with H_ss approximated as the k-diagonal mass 1 + F(k); the likelihood
  constrains only the footprint, so a k-diagonal inverse spreads c over the whole super-box (rms 2.3 per unit Omega_m in
  every cell) and moving Omega_m drags ~2 million unobserved modes the prior penalises. A correct c needs the true
  (footprint-localised) Gauss-Newton Hessian solved by CG (the Level 1 machinery, 7.26) -- the next thing to build;
  shear + interweave was no better than plain (0.00045). **Recommended next:** CG-solved shear c; keep interweaving on.
* **S3 in the joint harness** (`OM_TRACER=s3`, 2026-10-08): the production ladder / first crossing / peak weight on the
  super-box delta_L, 3 hats x central / satellite (per-level 3-node GH LOS at sigma_add,l) + O_1, the 7.5 satellite-rich
  coefficients. Validated at 128^3: sigma_8 ratio 0.986, galaxy skew +17.2 / max 407; dU/ds adjoint vs FD 2.8e-3
  (h = 1e-5); dU/dOm converged (1253 -> 1264); its own shell Fisher (F = 4931 / 620 / 126 / 1.4 at k = 0.05-0.4,
  `omega_fisher_128_s3.npy`); partial sigma(Om | u) = 0.0016, profile minimum 0.3180; 0.90 s per gradient (HEFT 0.80).
* **Batch jobs replaced** (user): 59516990 / 59516991 (plain L = 30) cancelled; HEFT + interweaving `p128L30iwB`
  59531712 -> 59531713 and S3 + interweaving `s3p128L30iwB` 59531714 -> 59531715 (4 chains each, 2 h + continuation).
* **Apples-to-apples, interweaving vs plain** (node, 4 chains each, identical settings, matched at N = 339 trajectories
  per chain, warm-up 50): R-hat **1.75 vs 2.47**; mean |dOm| per trajectory **0.00094 vs 0.00052**; total ESS 25 vs 23;
  ESS per GPU-hour 2.9 vs 3.1 (26.1 vs 23.6 s per trajectory); acceptance 0.82 vs 0.80; pooled 0.3218 +- 0.0090 vs
  0.3183 +- 0.0104 (truth 0.3175); chain means 0.325 / 0.328 / 0.310 / 0.324 vs 0.318 / 0.327 / 0.303 / 0.325.
  Interweaving brings the chains closer and doubles the per-trajectory Omega_m step, but the ESS per unit cost is
  UNCHANGED -- the autocorrelation is set by the slow joint drift of Omega_m with the phases, which neither move
  addresses. The chains were resumed to ~700 trajectories for a comparison at the plain run's length.
* **CG shear: failed again, root cause found.** The CG for c = -H_ss^-1 H_s,Om DIVERGED at every HVP step tried
  (eps = 1e-3, 1e-2, 3e-2, 1e-1; relative residual growing to 8-80), giving m_Om' = 3e10-7e7 (Omega_m frozen) although c
  is now footprint-localised (rms 5.8 inside / 1.4 outside). Diagnosis: curvature along the CG directions is POSITIVE
  (p.Hp / p.p = 16 -> 4), but the finite-difference Hessian-vector product is ASYMMETRIC -- u.Hv vs v.Hu differ by 9.7% /
  7.6% / 38% at eps = 1e-3 / 1e-2 / 1e-1. The adjoint gradient is only piecewise smooth (CIC deposit / gather kinks),
  so no finite difference of it is a symmetric operator, and CG requires one. **Fix (not yet built):** an EXACT,
  symmetric Gauss-Newton product J^T N^-1 J v with J v by forward mode, i.e. the plain-JAX checkpointed CIC of 7.26
  carried into run_chunk's scatter / gather for this harness (or TSC deposits, which are C^1, if a model change is
  acceptable). Validate the symmetry (dot test) before any chain.

### 7.28 (2026-10-09 .. 10-12) Truth-free starts for the joint (Omega_m, phases) HMC: why they fail, measured

**Question (user).** Run the 7.27 HEFT + FoG joint chains from a TRUTH-FREE start (Wiener start, Omega_m a prior draw per
chain) and compare with the truth-start posterior (p128L30iw: Om 0.3176 +- 0.0100, R-hat 1.28). User hypothesis: a lack of
small-scale power in the start. All runs: 128^3 / 250 Mpc/h super-box, 64^3 footprint, n_bar 3e-4, HEFT + FoG held,
partial parametrisation, interweaving, L = 30; Omega_m start draws 0.2708 / 0.3516 / 0.4144 / 0.3972 (chains 0-3).

**Tools added** (`investigations/omega_hmc_open.py` unless stated):
* `OM_START=wfcr` -- the window-absorbed per-shell Wiener CR (the lightcone driver's recipe); `OM_START=wfcr_pcg` -- the
  masked-PCG Wiener CR: d = M (T e + r) + n, t(k) by least squares on 8 prior draws through the full forward, r stationary
  with its measured spectrum p_res(k), the footprint MEAN kept (only the prior-average galaxy density subtracted),
  filter on u = T e + r, Hoffman-Ribak realisation in the joint (e, r, n) space.
* `OM_MSL=1` -- the runbook sec 4 warm-up (Gaussian multiscale taper, Table D1 over 50 accepts, taper-matched mass from
  LOG-BINNED level curvatures; a per-shell single-probe estimate read <= 1 at k = 0.05 at the 256^3 start against F ~ 9e3),
  `OM_EPS_MAX`, dual averaging restarted at the exact target and frozen after `OM_ADAPT_EXACT`; hist `phase` = "sample".
  Also `OM_MSL_EXACT`, `OM_HOLD_OM`, `OM_HOLD_UNTIL` / `OM_EPS_RELAX`, `OM_MSL_REFRESH`, `OM_MAP_ITERS` (draw-centred MAP
  burn-in, Omega_m profiled on the true target), `OM_SNAP_EVERY`; mode `profile` (diagnostic; uses the truth).
* `investigations/omega_power_diag.py` -- footprint-windowed anatomy per log-k bin of any state: delta_L power whitened by
  the true and by the state's own P_lin, r with the truth's delta_L, galaxy P_model/P_data and r(model, data), chi^2 per
  cell. `investigations/omega_start_compare.py` -- truth-start vs truth-free posteriors and R-hat.
* Results: `results/omega_hmc_start_compare_p128wf.png`, `results/omega_power_diag*.json`, `results/omega_profile_*.json`.

**Findings, in the order measured.**
1. *Plain HMC from the Wiener start* rejects every trajectory (dH 3e4 .. inf): the start is ~4e4 above U(truth).
2. *With the multiscale warm-up* (p128wf, ~600 trajectories per chain) the chains never converge: Om 0.333 / 0.388 /
   0.322 / 0.431 (truth 0.3175), pooled 0.372 +- 0.049, R-hat 2.39 and flat after 250 post-burn trajectories, one chain on
   the 0.45 prior edge; chi^2 per cell 1.0011-1.0019 against 0.9977 for the truth-start chains (~450 nats worse).
3. *Small-scale power was never deficient.* Above k ~ 0.3 every start and chain carries the prior's power at its own
   Omega_m (A_own 0.99-1.01). What the window-absorbed Wiener CR got wrong is the LARGE scales: noise fraction
   g >= 1 - f_obs = 7/8, so data-constrained modes got ~sqrt(7/8) of random noise on top of the mean -- 1.3-2.3x the prior's
   power at k < 0.1 in the footprint. The masked-PCG CR fixes it (A_own 0.88-1.14 at k < 0.07; r with the truth at
   k = 0.045 / 0.07 / 0.1 0.91 / 0.76 / 0.58 against 0.78 / 0.65 / 0.46). Two traps on the way, each measured: a WHITE
   model residual made the filter read the data's non-linear mid-k power as signal (1.3-1.5x power at k 0.15-0.22, 2.4x
   galaxy power); removing the footprint mean let the CR draw the footprint-scale overdensity from the prior (galaxy mean
   1.69 against 1.45, 2x galaxy power).
4. *The multiscale warm-up itself inflates the large scales*: from the corrected start, k < 0.07 power 0.6-1.0 -> 1.2-3.7
   of the prior within 50 accepts while the galaxy mean falls 1.45 -> 1.1 -- and the same with Omega_m HELD
   (p128wfhold). MULTISCALE_RESULTS 8.5's open item (low-shell amplitude drifting under the coarse targets, frozen at the
   exact target), here 2-4x instead of 1.15x. An exact-target relaxation (no coarse stages, capped step, Omega_m held,
   mass refreshed) does NOT inflate (p128wfrelax: 0.66-0.88) -- but its chains still drift (0.414 start -> 0.448).
5. *The drift is not a competing posterior solution.* Profile of the true posterior's U over Omega_m, phases re-optimised
   from the TRUE phases (600 L-BFGS iterations; diagnostic only): U_min = 128,135 / 138,310 / 146,039 / 166,473 at
   Om = 0.3175 / 0.36 / 0.40 / 0.435 -- high Omega_m is disfavoured by 1e4-4e4.
6. *The phases lock Omega_m.* After the phases relax at a held Omega_m, U(Omega_m) at those phases has its minimum AT the
   held value (0.26 from 0.2708, 0.41 from 0.4144; 500-2000 for 0.015 off). Omega_m moves only together with the phases.
   Joint L-BFGS over (phases, Omega_m) from those states moves Om 0.414 -> 0.396 in 400 iterations, but 0.271 -> 0.251:
   AWAY from the truth.
7. *From the Wiener start the phases settle into worse basins.* Phases optimised from the masked-PCG CR, 600 iterations:
   U = 135.5k / 151.7k / 146.9k / 141.7k / 144.2k / 155.7k at Om = 0.2708 / 0.29 / 0.3175 / 0.345 / 0.375 / 0.4144 --
   all 7e3-2.8e4 above the truth basin, not monotone in Omega_m.
8. *...but mostly because 600 iterations is far from converged.* 2000 iterations: Wiener start U = 128,511 / 125,437 /
   152,599 / 132,260 at Om = 0.2708 / 0.3175 / 0.345 / 0.4144; truth start at 0.3175: 125,241. The Wiener start REACHES
   the truth's basin at the true Omega_m (within 196), and the converged truth-free profile has its minimum there. The
   0.345 run is an outlier stuck ~2.7e4 higher -- a 600-iteration run at the same settings had reached 141.7k: GPU scatter
   non-determinism makes L-BFGS trajectories diverge, and some fall into worse basins. Profiles need repeats per point
   (keep the minimum).

**Conclusion.** The truth-free failure is not a power-management problem of the start (fixed: wfcr_pcg), and not only the
warm-up's large-scale inflation (avoidable: exact-target relaxation). It is SLOW, NON-CONVEX relaxation of the phases,
with Omega_m locked to whatever basin the phases are in: the samplers here (hundreds of trajectories, or 150-600
L-BFGS iterations) never got the phases converged, and Omega_m followed the unconverged phases. Converged (2000
iterations), the truth-free profile identifies the right Omega_m. A truth-free recipe that follows: (1) phase MAP at a
coarse Omega_m grid from the masked-PCG Wiener CR, >= 2000 iterations, >= 2 repeats per point, minimum kept; (2) chains
started at the profile's minimum, from its relaxed phases with prior power restored in the unconstrained modes (the
draw-centred prior of runbook 1.5 does this inside the MAP); (3) joint HMC. Not yet run end to end. Other remedies: (a) the runbook sec 1 MAP (tblur band ramp, draw-centred
prior + pCN kicks, refreshed Fisher) with Omega_m held, its endpoint as the HMC start -- the established basin-navigation
method, which the burn-ins here did not use; (b) replica exchange across likelihood temperatures / scales (MULTISCALE plan
Route B), whose stated purpose is moving between such basins; (c) the decorrelating shear with the EXACT Gauss-Newton HVP
(7.27), for mixing along the (phases, Omega_m) valley once in the right basin.

### 7.29 (2026-10-12) One joint posterior with theta free: the shear (phases carried along the valley), built and validated

**User decision.** No chains with the parameter vector fixed; phases and parameters move together in ONE joint posterior,
built for a general parameter vector theta (Omega_m now; bias / FoG / cosmology later). Code:
`hyppm/inference/joint_shear.py` (general P; its docstring holds the method and the upgrade path) and
`investigations/omega_hmc_open.py` (`joint_posterior`, `cg_shear_at`, `ShearAdapter`, mode `shearval`, run options
`OM_START=shear`, `OM_SHEAR_STATE`, `OM_SHEAR_REFRESH`).

**Method.** Sample (s', theta) with s = s' + sum_p C_p (theta_p - theta_ref_p), C_p = -H_ss^-1 H_s,theta_p: a block-
triangular map with unit Jacobian, so the posterior is EXACTLY unchanged (likelihood, prior and their weights untouched);
moving theta at fixed s' carries the phases along the valley. Gradients by the chain rule, dU/dtheta_p =
dU/dtheta_p|_s + <C_p, dU/ds>. C refreshed by CG at the chain's current state between trajectories (a deterministic
reparametrisation of the same target).

**Validation (128^3 open box; results/omega_shearval_*.json):**
* *Gradients.* At typical states (truth; Wiener CR at Om 0.2708 / 0.4144): dU/ds' vs FD 2e-3 / 5e-4 / 2e-3, dU/dtheta vs FD
  1.4e-4 / 3.5e-4 / 4e-4 (h = 1e-5 and 5e-4). At relaxed MAP states with the empirical C the theta check failed (1e-2..10).
* *Symmetry of the Gauss-Newton product* (J v by a central difference of the forward, J^T by the adjoint): asymmetry
  1.6e-5..9e-4 over FD steps 1e-3..1e-5 at every state tested -- against 8-38% for the FD HVP of the gradient (7.27).
* *CG.* Converges to 3e-3..9e-3 in 200 iterations (preconditioner 1/(1+F)) at typical states and at the relaxed truth.
* *What the shear buys.* At the relaxed truth state: theta's local scale at fixed s 0.0009, at fixed s' 0.0065 (the
  sampled posterior: 0.010). The Gauss-Newton Schur complement H_tt - H_ts H_ss^-1 H_st is ~0 (-9.7e3 / -7.4e3 / +4.6e2
  against H_tt ~ 3e5): ~97% of Omega_m's local information can be absorbed by a compensating phase change. theta's mass
  in the sheared coordinates is therefore floored at the posterior scale (1e4), not taken from this estimate.
* *End to end* (Wiener CR at 0.2708 -> CG C -> sheared HMC with C refresh every 3): runs; U 1.219e6 -> 1.201e6 in 6
  trajectories; Omega_m mobile (0.2708 -> 0.234: the unrelaxed-phase tilt still points it down at first).

**Three findings that shaped it (negative results, each measured):**
1. *Empirical C fails.* Differences of warm-started relaxations at theta +- 0.01 (300 L-BFGS iterations each) gave
   C rms ~0.1 per unit Om and left theta's curvature unchanged (2.5e7 vs 3.4e7; 1.1e6 vs 1.3e6): the valley is the badly
   conditioned direction, which short relaxations do not resolve. Information-filtering C (F/(1+F)) removed k ~ 0.3-0.5
   noise but not this.
2. *theta must never be jointly optimised.* Joint L-BFGS over (s', theta) walked Omega_m from the TRUTH to the 0.205 prior
   edge. Decomposed at the endpoint: the Jacobian -sum a log R alone is -5612 lower at 0.205 than at 0.3175 (monotone in
   Omega_m: -3073 at 0.25, +3492 at 0.4144), and the fit is overfitted (chi^2 0.954 per cell vs 0.998 at the truth). The
   joint MODE is not the marginal; theta is sampled from the first trajectory.
3. *Never compute C (or a mass) at a zero-centred MAP.* Unprotected phase optimisation from the Wiener CR forms single-cell
   spikes (s up to 16.7 at std 0.099; delta_L 79 at std 1.0) where the forward is not differentiable: J v grows without
   bound as the FD step shrinks and CG meets p.Hp = -7e17. Compute C at typical states. A Gaussian-approximation draw
   (s' += M^-1/2 xi) belongs only on a mode; on a typical start it doubled the prior-dominated variance (U 1.22e6 -> 2.17e6).

**Next (pending the user):** small-box chains -- 4 truth-free chains (Wiener CR at the prior-draw Omega_m) and 4 truth-start
chains, sheared HMC with C refresh, exact target throughout, theta free; scored on R-hat, ESS per GPU-hour and the
power / chi^2 health of 7.28 against the unsheared truth-start reference (0.3176 +- 0.0100).

### 7.30 (2026-10-12) The joint-shear small-box test: 4 truth-free + 4 truth-start chains, theta free

**Setup** (`investigations/omega_shear_node.sh`, one 4-GPU node, two chains per GPU). 128^3 / 250 Mpc/h open box, 64^3
footprint, n_bar 3e-4, HEFT + FoG held, partial parametrisation, self-consistent mock (truth Om 0.3175).
* `p128shw` (truth-free): each chain starts at the masked-PCG Wiener CR at its prior-draw Omega_m (0.2708 / 0.3516 /
  0.4144 / 0.3972, the same draws as 7.28) with its own CG shear computed there (`shearval`, OM_SV_N0 = 0: no relaxation).
* `p128sht` (truth start): the true phases at 0.3175, one CG shear (chain 0's) shared by all four; chains differ only in
  their HMC random streams.
* Sampler: HMC in (s', Om) with s = s' + C (Om - Om_ref), exact target from the first trajectory (no warm-up stages, no
  hold), L = 30, step from 0.003 by dual averaging over 50 trajectories then frozen, capped at 0.03; theta's mass the
  posterior-scale floor (1e4) or the Schur estimate if larger; interweaving on; C re-solved by CG at the current state every
  25 trajectories; snapshots every 50 (for `omega_power_diag.py` health histories).
* Reference: the unsheared truth-start chains p128L30iw, Om 0.3176 +- 0.0100, R-hat 1.28, ESS 28 over ~700 trajectories.

**Log** (updated as the run proceeds):
* 16:43-16:47 -- shears computed at the five starts (CG 200 iterations, Gauss-Newton product): dot-test asymmetry
  2.6e-6 .. 7.8e-5; CG residual 3.7e-3 (truth) and 4.9e-3 .. 9.2e-3 (Wiener CRs); Schur complement -9.7e3 / -1.4e3 /
  +4.6e2 / -4.4e3 (truth-free chains 0-3) and -7.4e3 (truth) against H_tt ~ 3e5 -- zero within the CG error everywhere,
  so every chain's theta mass sits at the 1e4 floor (sigma 0.010). All 8 chains running by 16:48.
* 17:13 -- STOPPED. Within ~25 trajectories ALL 8 chains, the four truth-start ones included, slid to Om ~ 0.20 (the prior's
  lower edge; truth-free c2 0.414 -> 0.286 and descending): truth start 0.201 / 0.201 / 0.203 / 0.217, truth-free 0.202 /
  0.203 / 0.286 / 0.206. Proposals crossing the edge were rejected and dual averaging collapsed the step to 1e-4 .. 5e-3.
  The truth-start chains reached U ~ 1.170e6, ~9e3 BELOW the truth's own U (posterior samples should sit near it: equal in
  expectation for a linear-Gaussian model), so they were driven, not sampling. At the truth's state the sheared theta
  gradient was +7.3e4 against a typical size of a few hundred. Open: sampler artefact (theta now fast, s' frozen at a
  tiny step, under a non-typical tilt) or a theta-dependence of U inconsistent with the mock (score-identity test next).
* 17:20 -- SCORE IDENTITY at the truth holds: dU/dOm = quadratic -40,917 + Jacobian +40,766 + likelihood +333 = +182,
  against an expected spread ~535 (prior part ~179, likelihood ~503); fresh prior draws give -317 .. +137 (mean -71). U's
  Omega_m dependence is CORRECT -- no model bug. The +7.3e4 was <C, dU/ds>: H_s,theta's PRIOR part, d(K^2 s)/dtheta,
  evaluated at a typical state is proportional to the sample's FLUCTUATIONS, so C contained "rescale the field's
  amplitude"; moving theta at fixed s' then rescaled ~45k a-weighted modes, the quadratic prior term stopped cancelling the
  Jacobian, and theta saw a 4e4-8e4 tilt. C is meant to be the drift of the conditional MEAN.
* 17:25 -- the prior part of H_s,theta, three ways (truth; Wiener CR at 0.2708; at 0.4144):

  | prior part | sheared dU/dOm at the truth | d2U/dOm2 at fixed s' (truth) | Schur complement | C rms |
  |---|---|---|---|---|
  | full (the sample s) | +7.3e4 | -1.0e4 | -7.4e3 / -9.8e3 / -3.9e3 | 0.17 |
  | mean (a o s) | +3.0e4 | 9.0e2 | 2.6e4 / 3.5e4 / 1.7e4 | 0.12 |
  | none (likelihood only) | -3.2e3 | 4.8e4 | 4.9e4 / 6.5e4 / 2.9e4 | 0.053 |

  (unsheared at the truth: dU/dOm +182, d2U/dOm2 ~3e5, sigma 0.0018.) "none" -- C = -H_ss^-1 n J^T dg/dOm, the phase change
  that keeps the predicted galaxy field fixed -- is the new default (OM_SHEAR_PRIOR): tilt 20x smaller than "full", Schur
  consistently positive (sigma 0.004-0.006), theta's scale at fixed s' 2.5x the unsheared. A residual -3.2e3 tilt
  (~7 typical units) remains: C still correlates with the data-constrained fluctuations. The sampler is exact for ANY C;
  what remains to be seen is mixing.
* 17:26 -- relaunched (`omega_shear_node2.sh`), one chain per GPU, prior part "none": truth start p128shtN chains 0-1,
  truth-free p128shwN chains 0 (0.2708) and 2 (0.4144).
* 17:40 -- first ~15 trajectories with C's prior part dropped. Truth start: Om 0.3175 -> 0.337 / 0.329, U 1.179-1.182e6 (the
  truth's typical level: healthy). Truth-free chain 0 (0.2708): Om 0.256 -> 0.331 in 9 trajectories while U fell
  1.216e6 -> 1.192e6 as the phases relaxed -- it found the truth on its own. Truth-free chain 2 (0.4144): went UP to the
  0.45 wall; proposals crossing it were rejected and dual averaging collapsed the step to 2e-4, freezing the phases.
* 17:41 -- WALL REFLECTION (`OM_REFLECT=1`, default): a theta trajectory crossing the flat prior's wall is mirrored
  (position reflected, momentum flipped) -- exact for a box-truncated flat prior (volume-preserving, reversible) -- instead
  of rejected. Chain 2 restarted with it from its shear start (the rejected-at-the-wall run kept as *_noreflect).
* 17:54 -- ~35 trajectories. Truth start: Om 0.3175 -> 0.356 / 0.341 with U steady at the truth's typical level
  (1.180-1.182e6). Truth-free chain 0: 0.271 -> 0.331 -> 0.386, U 1.186e6 (still relaxing). EVERY mobile chain climbs.
  The sampler is exact for any C, so either the Om posterior is broader / higher than the LOCKED unsheared reference
  (0.3176 +- 0.0100) showed, or the chains are in transit; to be settled by where they level off. Shear refreshes at
  trajectory 25 ran cleanly (Schur 3.0e4-4.4e4). Truth-free chain 2 (reflection on) still stalled at 0.449: dH +4..+9 at
  steps -> 0 (an energy error that does not shrink with the step: a non-smooth state, not the wall); replaced on its GPU by
  a third truth-start chain (p128shtN chain 2) so the truth group can give an R-hat.
* 18:17 -- ~80 trajectories (truth start c0, c1), 40 (truth start c2), 70 (truth-free c0). Om: truth start 0.3175 ->
  0.388 / 0.371 / 0.331; truth-free 0.271 -> 0.433. Every chain still climbs; U 1.1787-1.1862e6. Reading it: the sampler is
  exact (unit-Jacobian shear; the C refresh re-expresses the same state; interweaving and reflection preserve the target),
  so a common upward drift says the Om marginal lies above 0.3175 unless the chains are in transit -- i.e. the unsheared
  truth-start "posterior" 0.3176 +- 0.0100 (7.27) may have been the LOCK, not the posterior. U rising with Om is partly
  the Jacobian (+2.7e3 at 0.388) and is not by itself evidence against equilibrium. This conflicts with the 7.28 profile
  ordering (U_min +1e4..+4e4 at Om 0.36-0.435), but a profile omits the Om-dependence of the phase posterior's volume. To be
  settled by where the chains level off and whether they agree; NOT yet a result.
* 18:40 -- health of the sheared chains' snapshots (`omega_power_diag.py`, results/omega_power_diag_hist_shear.json):
  truth start at trajectory 50, Om 0.340 / 0.354: chi^2 per cell 0.9972 / 0.9964 (truth 0.9978), linear power at its own
  Om 0.75-1.08 / 0.86-1.33 (prior level), correlation with the true IC 0.995 / 0.997 at k = 0.07, 0.973 / 0.984 at 0.15,
  0.921 / 0.948 at 0.22. They reach Om 0.34-0.35 KEEPING essentially the true phases and fitting as well as the truth:
  healthy posterior-like states at a different Omega_m. This supports the reading that the Om posterior extends well above
  0.3175 and that 7.27's +-0.010 was the lock's width. Truth-free chain 0 at 0.409 is still unrelaxed (chi^2 1.0256, mid-k
  power 0.60-0.63, r 0.48 at k = 0.15): its Omega_m carries no posterior information yet.
* 20:32 -- END (node limit). `results/omega_shear_compare.{png,json}`: post-warm-up Om (after trajectory 50)

  | group | chains (trajectories) | chain means | pooled |
  |---|---|---|---|
  | unsheared truth start p128L30iw (7.27) | 4 (~790) | 0.316 / 0.324 / 0.309 / 0.322 | 0.318 +- 0.010 |
  | sheared truth start p128shtN | 3 (329 / 374 / 291) | 0.396 / 0.427 / 0.379 | 0.403 +- 0.032 |
  | sheared truth-free p128shwN | 1 (442) | 0.447 | 0.447 +- 0.006 (at the wall) |

  The sheared chains move Omega_m freely -- and EVERY one drifts to the 0.45 prior wall (truth start c1 and truth-free c0
  pinned there; c0 and c2 at 0.37-0.43 and climbing). Three of them (truth start c0, c1; truth-free c0) predate the wall
  reflection and rejected there (dH = +inf).

**Verdict (7.30).** NOT a credible posterior: for a well-specified self-consistent mock the truth (0.3175) must sit inside
the posterior, and the truth's own Omega_m score is typical (0.34 sigma, 17:20). Something in the target or the sampler is
biased, and the unsheared chains' lock (7.28) was hiding it. What is established: the Gauss-Newton CG shear and its
gradients (7.29); C's prior part must be dropped (17:25); the walls must reflect, not reject. What is not: the Omega_m
marginal. Candidate causes, each cheap to isolate on this box:
1. the INTERWEAVING move (its Jacobians check on paper, but under the lock it never made large theta moves) -- rerun the
   sheared truth start with OM_INTERWEAVE=0;
2. the C refresh between trajectories -- OM_SHEAR_REFRESH=0;
3. the target's Omega_m dependence away from the truth (e.g. the linear interpolation of the BullFrog step tables between
   Om lattice nodes; any piece of U that is exact at the lattice nodes but biased between them) -- U at fixed phases across
   a lattice cell, and the score identity at a high-Om typical state;
4. an analytic control: a linear-Gaussian toy with theta in the prior's shape, the same partial parametrisation, Jacobian,
   shear, interweaving and reflection, whose theta marginal is known in closed form (simulation-based calibration);
5. a second mock seed, to separate a systematic pull from a realisation fluke.

### 7.31 (2026-10-12/13) Isolating the drift to the Omega_m prior wall

**Question.** 7.30's sheared chains all drifted to the 0.45 wall although the mock is self-consistent and the truth's score
is typical. Which part of the sampler or the target does it? Tests (one 4-GPU node, `investigations/omega_iso_node.sh`;
all truth start from the p128shtN shear, reflection on, C's prior part dropped, two chains each):
1. `iso_noiw` -- interweaving OFF, C refresh every 25;
2. `iso_noref` -- C refresh OFF, interweaving on;
3. `iso_pure` -- both OFF: plain HMC in the fixed sheared coordinates;
4. the target between Om lattice nodes: U from linearly interpolated packs vs packs built exactly at mid-cell Om;
5. the score along 7.30's chains: dU/dOm at fixed s, decomposed (quadratic prior / Jacobian / likelihood), at the
   snapshots -- in equilibrium its posterior mean is 0;
6. an analytic control (`OM_TOY=1`): the same harness, coordinates, Jacobian, shear, interweaving and reflection with a
   LINEAR forward on a 32^3 box, whose Om marginal is computable exactly (dense Gaussian evidence on the footprint).

**Log:**
* 21:15 -- arms 1-3 launched (6 chains, two per GPU on GPUs 0-2).
* 21:40 -- TEST 4 (`investigations/omega_iso_target.py`, results/omega_iso_target.json): interpolated vs exact packs at
  mid-cell Om 0.300 / 0.318 / 0.350 / 0.400 / 0.440, true phases: U differs by <= 0.003 per part, dU/dOm by <= 0.1 out of
  -5.1e3 .. +2.3e4. The Om-lattice interpolation is NOT the cause.
* 21:40 -- TEST 5: dU/dOm at fixed s over 7.30's snapshots (physical s), decomposed. Mean over the 18 non-initial
  snapshots = +754 +- 124 (6 sigma; equilibrium: 0, whatever the sampler's coordinates). POSITIVE: at the chains' states
  the target wanted Omega_m LOWER (likelihood +164 .. +1261 at the truth-start snapshots; quadratic + Jacobian net
  -100 .. +700) -- yet every chain climbed. The SAMPLER pushed Omega_m up against the target. Suspects, in order: (a) the C
  refresh -- C computed from the CURRENT state, then used for the next kernel: each fixed-C kernel preserves the posterior,
  but a kernel chosen as a function of the current state does not in general (the adaptive-MCMC pitfall); (b) the
  interweaving move; (c) step-size adaptation during the first 50 trajectories. The drift began before the first refresh
  (trajectory 25), so (a) alone cannot be all of it; arms 1-3 separate them.
* 21:45 -- TEST 6 set up (`OM_TOY=1`; `investigations/omega_toy_exact.py`; 32^3, 62.5 Mpc/h, 16^3 footprint, same dx and
  noise). The toy is weakly informative (per-mode Fisher ~0.05 at k ~ 0.1): EXACT marginal Om 0.347 +- 0.068, argmax at
  the 0.45 wall (results/omega_toy_exact_toy.json) -- so the toy itself leans to the wall, and the test is whether the
  sampler reproduces exactly that shape. Toy shear: Gauss-Newton exact for a linear forward (dot-test asymmetry 3e-16;
  gradient checks 1e-8), Schur 155 vs H_tt 162. Four toy chains with the full 7.30 configuration (interweaving on, C refresh
  every 25, reflection, theta mass 150) running on GPU 3, ~70 s per trajectory (host-bound on the busy node).
* 23:30 -- ARMS 1-3 after 125-156 trajectories (Om every 25 trajectories, two chains each):

  | arm | C refresh | interweaving | chain 0 | chain 1 |
  |---|---|---|---|---|
  | iso_noiw | on | off | 0.343 0.342 0.366 0.380 0.388 | 0.330 0.343 0.356 0.379 0.401 |
  | iso_noref | off | on | 0.337 0.328 0.337 0.327 0.323 | 0.322 0.330 0.333 0.337 0.342 |
  | iso_pure | off | off | 0.342 0.318 0.327 0.327 0.321 0.324 | 0.335 0.339 0.336 0.346 0.354 0.349 |

  The sustained climb appears ONLY with the refresh, with or without interweaving; without it the chains hover at
  0.32-0.35 (iso_pure chain 0 returns to the truth after the shared early excursion to ~0.34, which every arm shows in its
  first 25 trajectories -- ordinary mixing). Consistent with suspect (a): C computed from the current state breaks the
  kernel's invariance.
* 23:30 -- TEST 6, toy with the FULL 7.30 configuration (refresh on), 4 chains x ~1300 trajectories (tau ~2, ESS ~2540):
  sampler Om 0.3392 +- 0.0684 vs EXACT 0.3466 +- 0.0684 -- the width right, the distribution shifted 0.007 low (5x the MC
  error of the mean, 0.0014; quartiles 0.284 / 0.347 / 0.398 vs 0.292 / 0.355 / 0.405; top bin 0.113 vs 0.135;
  results/omega_toy_compare_full.json). In a linear model C depends on the state only through the phases, so a weak bias
  here fits the same mechanism. Toy arms with refresh OFF (with / without interweaving) and the score diagnostic on arms
  1-3's snapshots launched.
* 01:31 -- RESOLVED: THE C REFRESH IS THE CAUSE.

  | test | refresh on | refresh off, interweaving on | refresh off, interweaving off |
  |---|---|---|---|
  | toy: offset of the sampled Om mean from the EXACT marginal | -5.7 MC sigma (0.3392 vs 0.3466) | +1.0 (0.3482) | +0.1 (0.3467) |
  | 128^3: mean dU/dOm at fixed s over the arm's snapshots (equilibrium 0) | +624 +- 174 | -133 +- 164 | -25 +- 108 |

  (toy: ESS 2772 / 1588 / 2706, results/omega_toy_compare.json; 128^3: results/omega_iso_score_arms.json.) Re-solving C
  from the CURRENT state makes the next kernel a function of that state; each fixed-C kernel preserves the posterior, the
  state-dependent choice does not (the adaptive-MCMC pitfall). The shear itself, interweaving, wall reflection and the
  target (interpolation to 0.003 in U) are all exonerated: with C fixed the toy reproduces its exact marginal and the
  128^3 chains satisfy the score identity. FIX (`omega_hmc_open.py`): C may be re-solved only for it < OM_SHEAR_REFRESH_UNTIL
  (default the warm-up length), then it is FROZEN -- adapt during warm-up, never during sampling.
* 01:33 -- the fixed recipe on two truth-free chains (p128fix_w: Wiener CR at 0.2708 and 0.4144, C refreshed every 10
  during the first 50 trajectories, then frozen); the valid no-refresh truth-start arms (iso_noref, iso_pure) continue as
  posterior samples until the node ends.
* 03:04 -- END (node limit).
  *Truth start, C FIXED (iso_noref + iso_pure, 4 chains, 354-406 trajectories each):* Om 0.3203 +- 0.0087 /
  0.3374 +- 0.0091 / 0.3220 +- 0.0078 / 0.3385 +- 0.0107 per chain; pooled 0.3295 +- 0.0124 (truth 0.3175, 1 sigma),
  R-hat 1.51, ESS 27; U at the truth's typical level (1.1793-1.1801e6); acceptance 0.77-0.81. A valid posterior consistent
  with the truth -- but the mixing gain over the unsheared chains is SMALL (ESS 27 from ~1500 trajectories vs 25-26 from
  ~2800 unsheared, 7.27): the shear roughly doubles ESS per trajectory, it does not transform it.
  *Truth-free, the fixed recipe (p128fix_w, C refreshed in the first 50 trajectories then frozen):* both chains at the 0.45
  wall -- chain 0 0.255 -> 0.447 (U plateau 1.185e6, ~6e3 above typical), chain 2 0.419 -> 0.449 from the start (U 1.20e6,
  ~2.3e4 above; acceptance 0.33). The refresh bias is gone, but the truth-free problem of 7.28 is not: from the Wiener
  start the phases do not relax to the typical set within ~150 trajectories, and while unrelaxed the theta tilt holds
  Omega_m at the wall.

**Verdict (7.31).** The 7.30 drift was a SAMPLER bug -- re-solving C from the current state during sampling -- now
removed (C frozen after warm-up; `OM_SHEAR_REFRESH_UNTIL`). With it removed, the joint posterior from the truth is
consistent with the truth (0.330 +- 0.012). Still open: (1) truth-free convergence -- the phases' relaxation from the
Wiener start, during which theta is pushed to a wall; (2) mixing -- the shear's gain is ~2x in ESS per trajectory.

### 7.32 (2026-10-13) Truth-free warm starts: the Gaussian evidence for Omega_m, and a phase warm-up

**Built** (`investigations/omega_hmc_open.py`):
* `calibrate_linear()` -- the masked linear model's calibration (t(k), p_res(k), g0 from prior draws through the FULL
  forward), factored out of `wfcr_pcg` and shared.
* mode `evidence` -- the Gaussian evidence of that linear model on an Omega_m grid, d - g0 ~ N(0, C_u + sigma^2) with
  C_u = t^2 + p_res, the footprint taken periodic on its own grid (diagonal in its FFT, so exact and cheap; the same
  calibration seed at every Omega_m), optionally restricted to modes |k| < k_max (`OM_EV_KMAX`).
* the phase warm-up -- `OM_HOLD_UNTIL` (Omega_m held, interweaving off, for the first N trajectories; step adaptation
  restarted at release) inside the warm-up only; every counted sample has theta free.

**Validation on the linear toy:** the periodic-footprint evidence gives Om 0.3438 +- 0.0690 against the DENSE exact
0.3466 +- 0.0684; the log-evidence shape matches the exact one to 0.15-0.19 nats over the whole grid (24 or 48 k bins).

**128^3 evidence** (19 Omega_m values, 8 calibration draws each, ~95 s; results/omega_evidence_p128.json):

  | modes used | footprint modes | Om from the evidence |
  |---|---|---|
  | |k| < 0.10 | 27 | 0.336 +- 0.066 |
  | |k| < 0.15 | 93 | 0.368 +- 0.056 |
  | |k| < 0.20 | 251 | 0.386 +- 0.046 |
  | |k| < 0.30 | 895 | 0.404 +- 0.033 |
  | all | 262,144 | 0.416 +- 0.020 (argmax at the 0.4375 grid edge) |

The large scales, where the linear model holds, agree with the truth; the pull to high Omega_m enters at k >~ 0.15, the
non-linear regime the Gaussian approximation describes worst (the residual's variance p_res grows with Omega_m and trades
against the data's small-scale power). Warm-start prior: the |k| < 0.10 evidence. OPEN: whether the full posterior also
feels a small-scale pull to high Omega_m (7.31's fixed-C truth-start chains gave 0.330 +- 0.012 but with R-hat 1.51).

**Arms launched 09:32** (`investigations/omega_warmstart_node.sh`; C re-solved during the warm-up only, then frozen):
A -- evidence start (Om0 0.2829 / 0.3920, stratified quantiles), no hold, warm-up 50; B -- the 7.28 prior draws
(0.2708 / 0.4144) + hold 100, warm-up 150; C -- evidence start (0.2486 / 0.3129 / 0.3664 / 0.4176) + hold 100, warm-up 150.

**Log:**
* 11:46 -- ~100 trajectories. Arm A (evidence start, NO hold): both chains went to the wall within ~40 trajectories
  (0.283 -> 0.44, 0.392 -> 0.448 and held there for 100), U 1.184-1.190e6 -- a better Om0 alone does not help while the
  phases are unrelaxed. Arms B/C (held): U fell and plateaued at every held Om -- 1.178-1.180e6 at 0.249 / 0.271 / 0.313,
  1.187-1.190e6 at 0.366 / 0.414 / 0.418 (truth 1.1791e6; after removing the Om-dependent Jacobian -sum a log R, the chains
  held near 0.27-0.31 sit at the truth's typical level and the others 3e3-9e3 above). Omega_m released at trajectory 100.
* 12:46 -- after release (~140 trajectories): EVERY held chain climbs -- B0 0.271 -> 0.339, C0 0.249 -> 0.321,
  C1 0.313 -> 0.391, C2 0.366 -> 0.435 (~+0.02 per 10 trajectories), C3 and B1 at the 0.448 wall -- including the chains
  whose phases had relaxed to the truth's typical U. CONFOUND: trajectories 100-150 are still in the warm-up with C
  re-solved every 10, i.e. the non-invariant step of 7.31; the sampler is exact only after C freezes at 150. Two readings to
  separate with the post-150 trajectories: (i) refresh bias again; (ii) the posterior genuinely leans high once the small
  scales count -- the full-k Gaussian evidence (0.416 +- 0.020) points the same way, while 7.31's fixed-C truth-start
  chains stayed at 0.330 +- 0.012 (R-hat 1.51, possibly still locked).
* 13:15 -- the Gaussian evidence for FOUR mock realisations (OM_SEED 0-3, true Om 0.3175 in all;
  results/omega_evidence_p128_seed{1,2,3}.json):

  | seed | |k| < 0.10 | |k| < 0.20 | all k |
  |---|---|---|---|
  | 0 | 0.336 +- 0.066 | 0.386 +- 0.046 | 0.416 +- 0.020 (upper edge) |
  | 1 | 0.261 +- 0.048 | 0.221 +- 0.015 | 0.2125 +- 0.0006 (lower edge) |
  | 2 | 0.368 +- 0.058 | 0.369 +- 0.057 | 0.239 +- 0.015 |
  | 3 | 0.362 +- 0.059 | 0.398 +- 0.038 | 0.426 +- 0.012 (upper edge) |

  The |k| < 0.10 evidence is CALIBRATED: mean 0.332, scatter 0.048 across seeds, against quoted widths 0.05-0.07. Adding
  smaller scales makes it OVERCONFIDENT in a random direction (to either prior edge, sigma down to 0.0006). In this
  approximation the k >~ 0.15 "information" on Omega_m behaves as noise. The warm-start prior stays at |k| < 0.10.
* 13:15 -- PATHOLOGY REVIEW (user prompt: why not the validated multiscale likelihood?). The sampling target is the
  CELL-LEVEL Gaussian chi^2 to k_Nyq ~ 1.6 (0.0022 galaxies per cell, shell Fisher <~ 1 above k ~ 0.4 -- "amplitude without
  phase"), the band production excludes (LIGHTCONE_MAP_RUNBOOK 1.2: cap and band 0.4). Pathologies it brings, each matching
  an observed symptom: (1) cell-scale CIC kinks dominate the highest-k residual -- energy errors that do not shrink with the
  step and step adaptation collapsing to ~0 (B1, C3, A1 here; 7.30 chain 2), the 8-38% FD-HVP asymmetry, spike states;
  (2) in the partial parametrisation the ~2e6 prior-dominated high-k modes are whitened, so a move in Omega_m at fixed s
  rescales their amplitude, and Omega_m's conditional is dominated by a noisy small-scale amplitude statistic in the sector
  the sampler mixes worst (the shear's data-driven C hardly touches it); (3) that statistic is fragile and realisation-
  dependent (the four-seed table); (4) on real data the band is misspecified (Gaussian white noise for Poisson at 0.002 per
  cell; the model untested above 0.4). The validated multiscale work (MULTISCALE_RESULTS 3, 7-8) was on a PERIODIC box
  with the collapse tracer, as a warm-up returning to the cell-level target; my 7.28 use tapered a zero-padded FOOTPRINT
  residual (coarse levels blur the box edge, weakening the large-scale and mean constraint -- a window artefact, not a flaw
  of the multiscale likelihood) and still ended on the cell-level target. PROPOSED: a fixed band-limited target (smoothstep
  taper at k_cap = 0.4, width factor 6, via PO.Tk), validated by gradient checks, the score identity at the truth, the toy
  against its dense exact evidence with the taper, then truth-start vs truth-free chains and a second-seed calibration.
* 14:51 -- END (node limit), ~265-310 trajectories. After C froze at 150 (exact sampler): B0 0.349 -> 0.365 (slow walk),
  C0 0.335 -> 0.350 (stable), C1 0.430 -> 0.405 (drifting DOWN), A0 0.41-0.43 (wandering); A1, B1, C2, C3 stuck at the
  0.445-0.449 wall for 120+ trajectories with the step collapsed.

**Verdict (7.32).** (1) With C frozen the climb STOPS -- no chain moved systematically up after trajectory 150, one moved
down: the post-release climb (trajectories 100-150) was the warm-up refresh again. RULE TIGHTENED: C must be frozen before
theta is RELEASED, not merely before samples are counted (refreshing while theta is held is harmless). (2) A better Om0
alone (arm A) does not help; the phase warm-up does relax the phases to the truth's typical U at a held Om. (3) The
chains still do not agree (0.34-0.36 / ~0.41 / pinned at 0.447); the pinned ones are frozen by step collapse at the wall,
pathology (1) of the review. (4) The Gaussian evidence is calibrated at |k| < 0.10 across four seeds and unreliable beyond.
NEXT: the band-limited target (k_cap 0.4), with C refreshed only while theta is held, then frozen at release.

### 7.33 (2026-10-13) The production band-limited likelihood as the sampling target, with a calibrated warm-up

**User decision.** Sample with the production likelihood; truth-free chains from prior draws in Omega_m; a warm-up with
Omega_m fixed whose length is calibrated so the phases converge; then HMC with C frozen. Open box (the open chunk in its
padded super-box, as throughout 7.27-7.32).

**Target** (`OM_LIK_KCAP=0.4`): the footprint residual weighted in k by smoothstep_taper(k, 0.4, 6.0)^2 -- LIGHTCONE_MAP_RUNBOOK
1.1-1.2, lightcone_map_sharded `W_of` -- 1 below k = 0.163, 0.25 at 0.4, 0 above 0.98; the same likelihood path as PO.Tk.
Made consistent everywhere: the module's Gauss-Newton product takes the taper as the residual metric (`resid_op`), the
joint posterior and the CG shear use the tapered target, and the partial weights / masses use the tapered Fisher
F x W^2 (`omega_fisher_128_k04.npy`: 398 / 99.5 / 1.98 / 0.87 / 4e-4 at k = 0.1 / 0.2 / 0.3 / 0.4 / 0.6).

**Validation at the truth** (`results/omega_shearval_k04val_truth.json`):

  | | full-resolution target (7.29-7.32) | band-limited k_cap 0.4 |
  |---|---|---|
  | Gauss-Newton H_tt | ~3e5 | 1.13e4 |
  | Schur complement H_tt - H_ts H_ss^-1 H_st | ~0 +- 1e4 (97% absorbed by the phases) | 8.8e3 (22% absorbed) |
  | dot-test asymmetry | ~1e-5 | 4e-7 |
  | gradient checks dU/ds' / dU/dtheta | 2e-3 / 3e-4 | 2e-5 / 2e-5 |
  | theta scale at fixed s / fixed s' | 0.0018 / ~0.005 | 0.0094 / 0.0105 |
  | score dU/dOm at the truth | +0.34 sigma | -1.05 sigma (-112 vs spread 107) |

~96% of Omega_m's apparent local information came from k > 0.4 -- the band with no phase information and the CIC kinks.
Under the production target Omega_m is only mildly coupled to the phases, the surface is ~100x smoother, and the score
identity holds.

**Warm-up calibration** (`OM_HOLD_AUTO`): Omega_m held, interweaving off, until the phases' U plateaus -- the mean over the
last 25 trajectories within half a standard deviation of the previous 25, after at least 50, at most 200 -- then the FINAL
CG shear at the relaxed state (theta_ref = the held Omega_m), C FROZEN, the step re-adapted for 50 trajectories, samples
after that. **Launched 15:17** (`investigations/omega_prodlik_node.sh`): truth-free pl_w chains 0-3 from the prior draws
0.2708 / 0.3516 / 0.4144 / 0.3972 (Wiener CR at each), truth-start references pl_t chains 0-1.

**Log:**
* 15:20 -- all 6 chains started (shears solved at each start; theta mass at the 1e4 floor, chain 0's Schur 1.19e4).
* 15:43 -- PHASE CONVERGENCE under the production target is FAST: with Omega_m held, U is flat from trajectory ~5 to 50 at
  1.0500-1.0515e6 (truth-start 1.0486-1.0514e6; the residual offset ~1e3 is mostly the Om-dependent Jacobian at the held
  Om). The plateau rule released all six chains at its minimum, trajectory 49-51 (mean change 77-585 against sd 780-1020).
  Under the full-resolution target the phases had needed 100+ trajectories and never reached the truth's level.
* 15:45-16:00 -- the final shears at release: CG residual 3e-3..5e-3, Schur 4.8e3 .. 1.2e4 (sigma 0.009-0.014), C rms
  ~0.008 per unit Om (20x smaller than on the full-resolution target: the valley is mild); theta mass at the 1e4 floor
  (chain 0 at its Schur 1.19e4).
* 16:30 -- post-release (15-80 trajectories, C frozen): NO climb, NO wall-pinning; chains move both ways, ~0.02-0.04 per 5
  trajectories -- truth start 0.3175 -> 0.322 / 0.330 / 0.319 and 0.277 / 0.259; truth-free 0.271 -> 0.281 / 0.272 / 0.268,
  0.352 -> 0.365 / 0.329 / 0.340, 0.414 -> 0.439 / 0.408 / 0.384 / 0.395 / 0.376, 0.397 -> 0.425 / 0.391 / 0.432 / 0.428 /
  0.414. U stays at the plateau (1.049-1.051e6). The production-likelihood posterior is BROAD (chains span 0.26-0.43),
  consistent with the large-scale evidence (sigma 0.05-0.07) once the cell-scale band's spurious "information" is gone.
* 18:40 -- ~190-415 trajectories. Every chain has drifted DOWN since release: truth start 0.3175 -> ~0.21-0.25 (sample
  means 0.246 +- 0.022 / 0.238 +- 0.019, R-hat between them 1.02); truth-free 0.271 -> 0.225 +- 0.012, 0.352 -> 0.350 +-
  0.029, 0.414 -> 0.292 +- 0.024, 0.397 -> 0.289 +- 0.044. Pooled 0.280 +- 0.045 (truth at 0.8 sigma); R-hat 2.8, ESS ~49.
* 18:55 -- SCORE IDENTITY on the snapshots under the TAPERED target (`omega_iso_target.py` now applies PO.Tk;
  results/omega_prodlik_score.json): released and past adaptation (trajectory >= 125, 37 snapshots, Om 0.212-0.371)
  mean dU/dOm = -10.8 +- 23.3 (0.5 sigma); all truth-free snapshots +0.4 +- 19.4. While HELD (trajectories 25-50, Om fixed
  at its draw) +89.7 +- 28.4 -- the conditional pull toward lower Om that the chains then followed. The released chains
  are in equilibrium with the target: NO sampler bias (cf. +624 +- 174 for the 7.31 refresh bias, +754 +- 124 for 7.30).
  The downward drift is the POSTERIOR: under the production band-limited likelihood, Omega_m for this realisation is broad
  and low (0.280 +- 0.045, mass 0.21-0.35, the prior's 0.2 edge in play). What remains is MIXING, not correctness: Om moves
  ~0.02 per 10 trajectories across a ~0.15-wide posterior.
* 20:57 -- END (node limit; results/omega_prodlik_summary.{png,json}). Truth start: 0.225 +- 0.020 (both chains slid to the
  0.2 wall and stayed; R-hat 1.00, ESS 11); truth-free: 0.271 +- 0.045 (R-hat 1.80; 0.218 / 0.313 / 0.291 / 0.257 per
  chain); all 0.261 +- 0.045 (R-hat 1.99, ESS 60).

**Verdict (7.33).** The truth-start chains at 0.225 +- 0.020 put the truth 4.6 sigma out: NOT a calibrated posterior. The
score identity (18:55) says the sampler samples its target, so the TARGET is biased. Diagnosis: a smooth taper used as a
likelihood WEIGHT is per-mode TEMPERING -- weighting mode k by T_k < 1 is the likelihood of noise variance sigma^2 / T_k,
larger than the true sigma^2. Marginalised over the phases, the Omega_m marginal fits the data's actual variance
S_true + sigma^2 with S(Om) + sigma^2 / T, i.e. with LESS signal than the truth; at fixed sigma_8 a lower Omega_m means less
power at k >~ 0.1 and weaker RSD, so the tapered target pulls Omega_m LOW -- the +90 pull at held states, the slide to the
wall, the 4.6 sigma miss. Production's taper is right for the MAP of the PHASES at fixed cosmology (tempering changes only
the phase posterior's width); for PARAMETER inference it biases every amplitude-like parameter.
**The unbiased band-limit is a PROJECTION:** the footprint's own Fourier modes with |k| < k_max under the exact white-noise
likelihood, U_lik = 0.5 n dx^3 sum_{|k| < k_max} |FFT_fp(g - d)_k|^2 / n. The footprint FFT is orthogonal and the noise
white there, so the retained coefficients are independent with the TRUE variance: the exact likelihood of a data subset --
no tempering, no window-edge effect, and still no cell-scale band. NEXT: (1) the toy -- tapered vs projected vs exact
dense marginals; (2) this protocol (prior-draw starts, Omega_m held until the phases plateau, C frozen at release) with
the projected likelihood; (3) a second mock seed.

### 7.34 (2026-10-13/14) The convolutional multi-scale likelihood: a pooled Haar product, no FFT, no tempering

**User decision.** Coarse-grain at field level by real-space convolution with an iterated kernel (no FFT), as a multi-scale
product of likelihoods on the RSD galaxy field.

**Form, and why this one** (`OM_LIK_POOL=l`, `investigations/omega_hmc_open.py`: `pool2`, `pool_l`, `unpool_l`,
`haar_level_chi2`). The iterated kernel is the 2x2x2 box (convolve + decimate by 2), applied l times. Its Haar
decomposition -- the coarsest block means plus, at each level j, the details (level-j block mean minus its parent's) -- splits
the footprint field into mutually ORTHOGONAL pieces; with white noise their noise is independent, so the full likelihood
FACTORISES EXACTLY into one likelihood per level, each at power 1. Keeping every level from l up is therefore the exact
likelihood of the 2^l-block means at noise sigma^2 / 8^l: U_lik = 0.5 n dx^3 8^l sum_blocks (pool_l r)^2 = 0.5 n dx^3 r^T P_l r
(P_l the block-average projector). Not tempered (7.33's bias needs a power or weight < 1 on a factor), not double counted
(a Doeser product of NESTED levels with powers summing to 1 is both). Block sums are blind to particles crossing cell
boundaries inside a block, so most CIC kinks drop out. l = 2 on this footprint: 16^3 blocks of 7.8 Mpc/h, block Nyquist
k = 0.40 -- the production k_cap.
* GATE (Haar identity): the sum of the per-level chi^2 from l_min up equals the pooled chi^2 at l_min to 1e-16 for
  l_min = 0-3; per-level chi^2 of white noise match their degrees of freedom (level-0 details 225k vs 229k).
* Consistency: the CG shear uses P_l as the residual metric; the partial weights and masses use F x |W_l|^2 (W_l the
  analytic box window; `omega_fisher_128_pool2.npy`: 95% / 82% / 64% / 45% / 14% of F at k = 0.1 / 0.2 / 0.3 / 0.4 / 0.6).

**Validation at the truth** (results/omega_shearval_p2val_truth.json):

  | | full resolution | taper as weight (7.33) | pooled Haar l = 2 |
  |---|---|---|---|
  | GN H_tt | ~3e5 | 1.13e4 | 1.97e4 |
  | Schur complement | ~0 (97% absorbed) | 8.8e3 | 1.32e4 (33% absorbed) |
  | dot-test asymmetry | ~1e-5 | 4e-7 | 3e-6 |
  | gradient checks dU/ds' / dU/dtheta | 2e-3 / 3e-4 | 2e-5 / 2e-5 | 1.3e-4 / 4e-4 |
  | theta scale at fixed s / s' | 0.0018 / ~0.005 | 0.0094 / 0.0105 | 0.0072 / 0.0085 |
  | score at the truth | +0.34 sigma | -1.05 sigma | -0.83 sigma |

Toy exact marginal with the pooled likelihood (l = 1, dense on 8^3 blocks; `omega_toy_exact.py`): Om 0.3377 +- 0.0701.

**Launched 21:43** (`investigations/omega_pool_node.sh`, the 7.33 protocol): 128^3 truth-free pc_w 0-3 from the prior draws
(0.2708 / 0.3516 / 0.4144 / 0.3972), truth-start pc_t 0-1; the toy pc_toy 0-3 (against 0.3377 +- 0.0701); a truth-start chain
on mock SEED 1 (pc_s1t) as a calibration check.

**Log:**
* 23:31 -- TOY PASSES (results/omega_toy_compare_pool1.json): the pooled-likelihood sampler under the full protocol (auto
  hold, final shear at release, C frozen, interweaving, reflection), 4 chains / ESS 59: Om 0.3325 +- 0.0730 vs the EXACT
  pooled marginal 0.3377 +- 0.0701 -- offset -0.5 MC sigma; quantiles 10/25/50/75/90% 0.227 / 0.268 / 0.343 / 0.397 / 0.426
  vs 0.234 / 0.279 / 0.342 / 0.398 / 0.428. 128^3: all 7 chains released (pc_w chain 1 at trajectory 69, the rest at the
  50-trajectory minimum), ~100 trajectories each.
* 01:01 -- 128^3 after ~190 trajectories (s1t 273). Om since release: truth start c0 0.30-0.35 (around the truth), c1
  0.31 -> 0.41 (rising); seed-1 truth start 0.36 -> 0.28-0.30; truth-free c0 0.27 -> 0.37 (rising), c1 0.35 -> 0.448 -> 0.408,
  c2 0.41-0.45, c3 0.43-0.45.
* 01:20 -- SCORE IDENTITY on the pooled target (results/omega_pool_score.json): released and past adaptation (17
  snapshots, Om 0.301-0.443) mean dU/dOm = +1.9 +- 28.5 -- equilibrium; per-snapshot values scatter +-100-250 about zero
  at every Om. Held at the prior draws: -54.7 +- 35.9 (a mild pull to higher Om). With the toy reproducing its exact
  marginal (23:31), the pooled Haar target is UNBIASED and sampled correctly; the spread is the POSTERIOR: for this
  realisation Omega_m spans ~0.30-0.45 under the multi-scale likelihood, the truth inside it. What remains is MIXING: the
  local scale is ~0.009 (Schur 1.3e4) while the marginal is ~0.15 wide, and the chains sit in different parts of it
  (truth-start c0 near 0.32, truth-free at 0.41-0.45; crossings happen -- truth-start c1 0.31 -> 0.41 -- but slowly).
* 03:21 -- END (node limit; results/omega_pool_summary.{png,json}). Samples (after release + 50 adaptation):

  | group | per chain | pooled |
  |---|---|---|
  | truth start (seed 0) | 0.306 +- 0.020 / 0.332 +- 0.032 | 0.319 +- 0.029 (R-hat 1.21, ESS 16) |
  | truth-free from prior draws (seed 0) | 0.355 / 0.423 / 0.415 / 0.431 (+-0.013-0.022) | 0.406 +- 0.035 (R-hat 2.12, ESS 57) |
  | all six (seed 0) | | 0.377 +- 0.053 (R-hat 2.69) |
  | truth start, mock SEED 1 | 0.277 +- 0.015 | |

  U during sampling rises with the chains' Omega_m: truth start 1.0504 / 1.0507e6, truth-free 1.0511 / 1.0520 / 1.0520 /
  1.0521e6 (part of it the Om-dependent Jacobian, so not by itself a basin comparison).

**Verdict (7.34).** (1) The convolutional multi-scale likelihood -- the pooled Haar product, exact per level, power 1 --
is an UNBIASED target: Haar identity to 1e-16; score at the truth -0.83 sigma; the toy reproduces its exact marginal
(-0.5 MC sigma); the 128^3 chains satisfy the score identity after release (+1.9 +- 28.5). (2) From the truth it gives
0.319 +- 0.029 (truth 0.3175) -- the first CALIBRATED-looking 128^3 posterior of this series (7.33's taper gave 0.225 +- 0.020).
(3) The truth-free chains from prior draws settle at 0.36-0.43 and do not mix with the truth-start chains within ~230
samples (R-hat 2.1-2.7). The score identity holds in each region, so this is a MIXING / MULTI-BASIN problem, not a bias:
the joint (phases, Omega_m) posterior has separate regions -- consistent with 7.28's finding that phases from the Wiener
start relax into other basins -- and moves between them are rare (truth-start c1 0.31 -> 0.41 -> back). Whether the
high-Omega_m region carries real posterior mass or is a slowly-escaped basin is NOT yet determined. NEXT: moves between
basins (replica exchange over the multi-scale levels -- the Haar factorisation gives an exact, untempered ladder:
coarser-only likelihoods are exact likelihoods of coarser data -- MULTISCALE plan Route B), longer chains, and SBC over
several seeds (seed 1's truth start sits at 0.277 +- 0.015, 2.7 sigma below the truth: one realisation, not yet a pattern).

### 7.35 (2026-10-14) Gaussian-pyramid multi-scale likelihood: derivative cleanliness and replica exchange

**User decisions.** A Gaussian pyramid instead of Haar; no further cuts on the ladder (all levels, up to k ~ 1); an
experiment with multi-scale mixing; chain histories of the truth-free trials (results/omega_truthfree_histories.png:
7.33 taper and 7.34 Haar -- 7.34's truth-free chains jump to 0.43-0.45 within a few trajectories of release and stay there,
~1.5e3 higher in U than the truth-start chains; healthy steps 0.03-0.05).

**The Gaussian-pyramid likelihood** (`OM_LIK_GPYR=l`; `blur121`, `gpyr_A`, `gpyr_proj_quad`). A_l = (decimate-by-2 o [1,2,1]/4
blur)^l on the footprint (separable, reflect-padded, real space, no FFT). The kernels overlap, so the level-l data's noise
sigma^2 A A^T is CORRELATED and the levels are not orthogonal: a product of per-level diagonal chi^2 would be wrong (and a
product over nested levels double counts). The exact form is the likelihood of the level-l data, U_lik =
0.5 n dx^3 (A r)^T (A A^T)^-1 (A r) = 0.5 n dx^3 r^T P r with P the orthogonal projector onto A's row space; (A A^T)^-1 by CG on
the coarse grid (jax cg = custom_linear_solve, differentiable; A^T by vjp, built in-trace). All levels from l up = level l
(coarser levels are functions of finer ones). Level 1 (blur + decimate to 3.9 Mpc/h, Nyquist 0.8; the next finer level is
the raw cell grid, 1.6) is the target closest to "all levels up to k ~ 1".

**Derivative cleanliness** (`investigations/omega_deriv_clean.py`; results/omega_deriv_clean_*.json; at the truth;
leapfrog |dH| for L = 10 at four steps, the same momentum -- a smooth surface gives slope 2):

  | likelihood | s per gradient | FD rel. error h 1e-2 -> 1e-6 | |dH| at eps 0.04 / 0.02 / 0.01 / 0.005 | slope |
  |---|---|---|---|---|
  | full cell level | 0.64 | 6.2e-2 -> 4.9e-5 | 0.30 / 1.46 / 0.26 / 0.12 | 0.63 |
  | Haar l = 1 | 0.49 | 8.6e-3 -> 5.9e-4 | 0.15 / 0.10 / 0.031 / 0.013 | 1.25 |
  | Gaussian l = 1 | 0.50 | 2.7e-2 -> 1.1e-4 | 0.056 / 0.0067 / 0.016 / 0.0020 | 1.31 |
  | Haar l = 2 | 0.49 | 4.0e-3 -> 2.9e-5 | 0.40 / 0.0071 / 0.011 / 0.0091 | 1.58 |
  | Gaussian l = 2 | 0.50 | 2.1e-3 -> 5.0e-5 | 0.21 / 0.041 / 0.0042 / 0.0011 | 2.60 |
  | Haar l = 3 | 0.49 | 1.3e-3 -> 1.8e-6 | 0.20 / 0.037 / 0.0026 / 0.00056 | 2.92 |
  | Gaussian l = 3 | 0.50 | 8.3e-4 -> 2.0e-7 | 0.18 / 0.014 / 0.0018 / 0.00024 | 3.17 |

The Gaussian pyramid is cleaner than Haar at the same level (l = 2: smooth scaling, |dH| 8x smaller at the smallest step);
the CG solve costs nothing measurable. Level 1 -- the requested target -- is still kinked for both: including scales to
k ~ 1 reintroduces the cell-scale sensitivity at the target. Coarser rungs (2-4) are smooth.

**Replica exchange** (mode `pt`): replicas at levels 1-4 (level 1 = target), each in its own sheared coordinates (C by CG
with ITS projector, at release, frozen), its own mass 1 + F |W_l|^2 and step; Omega_m held for 30 trajectories, 30 of
adaptation; then swaps between neighbouring levels, alternating pairs, exact Metropolis (the shared prior cancels; states
exchanged in physical coordinates). SMOKE: works end to end, but the 1-2 swap log ratio was -3462 -- the ratio is the
difference in the level-1 DETAIL chi^2 between the two states, and level 1 carries ~29k more data values than level 2:
exact neighbouring levels are far too widely spaced to swap. Only the COLDEST replica has to be the target, so tempered
BRIDGES between levels are legitimate in replica exchange (L_2 x (L_1 / L_2)^beta, beta in [0, 1]); they do not bias the cold
chain, unlike tempering the target itself (7.33). The number needed follows from the log-ratio spread at RELAXED states.
**Launched 10:11** (`investigations/omega_gpyr_node.sh`): two truth-free 4-rung ensembles (prior draws 0.414, 0.271; tag
gp_pt) to measure the per-pair log ratios after relaxation; the level-1 target alone under the standard protocol --
truth-free gp_w 1, 2, 3 and truth start gp_t 0.

**Log:**
* 12:07 -- health: all six runs up, no errors. Level-1 chains released at 51-71 (final shear CG 1.4-3e-3); acceptance
  0.39-0.87 (lower than the smoother pooled targets -- level 1 is kinked); Om since release: truth start 0.318 -> ~0.36,
  truth-free 0.352 -> 0.42, 0.414 -> 0.43-0.45, 0.397 -> 0.445-0.449 (wall). Replica exchange: all rungs released at sweep 30;
  coarse rungs move Omega_m more freely; swaps from sweep 60 (~12:25).
* 12:40 -- WHICH SCALES PULL OMEGA_M (`investigations/omega_pull_levels.py`, results/omega_pull_levels.json). The target
  likelihood 0.5 n dx^3 |P_1 r|^2, its projected residual split into Haar levels (orthogonal: the per-level terms sum EXACTLY
  to the target), and the prior's quadratic and Jacobian terms; dU/dOm per term by central differences at fixed phases
  and along each chain's frozen shear. Negative = pull toward HIGHER Omega_m:

  | states | direction | total | prior quad+jac | d0 (k 0.8-1.6) | d1 (0.4-0.8) | d2 (0.2-0.4) | d3 | d4 | d5 | c6 (mean) |
  |---|---|---|---|---|---|---|---|---|---|---|
  | held at prior draws (Om ~0.37, n 12) | fixed s | -877 +- 201 | -125 +- 45 | -258 +- 89 | -444 +- 169 | -86 +- 20 | +38 | +27 | -7 | -23 |
  | truth-free released (Om ~0.43, n 7) | fixed s | -268 +- 69 | -57 +- 48 | -21 | -77 +- 49 | -57 +- 9 | -25 | +3 | -7 | -28 |
  | truth-free released | valley | -320 +- 105 | -511 +- 85 | +110 +- 28 | +76 +- 24 | +22 +- 13 | +2 | 0 | -2 | -17 |
  | truth start released (Om ~0.35, n 3) | valley | -24 +- 284 | -205 +- 115 | +46 | +73 | +53 | +6 | +2 | -2 | +2 |

  (1) At fixed phases the pull to the edge comes from the SMALLEST scales: the d0 + d1 details (k >~ 0.4) carry ~-700 of
  the -877 at the held states; levels at >~15 Mpc/h are neutral. (2) Along the valley -- the direction the chains move -- the
  likelihood pulls Omega_m BACK DOWN at every level and the upward push is the PRIOR term (quadratic + Jacobian, -511 +- 85
  near the wall): moving Omega_m along the data-preserving phase change costs less prior volume at higher Omega_m -- a real
  feature of a weakly constraining posterior (the exact toy's marginal also peaks at the upper wall), not a sampler effect.
  (3) A net upward pull at wall states (-320 +- 105) is what equilibrium with reflecting walls and mass at the upper wall
  produces; it is not by itself a bias signal.
* 12:55 -- REPLICA-EXCHANGE SPACING at relaxed states (two ensembles, ~33 swap attempts, NONE accepted): log ratio
  -7.6e3 .. -8.6e3 for levels 1-2, -4.7e3 .. -4.9e3 for 2-3, -1.7e3 .. -1.9e3 for 3-4 -- the coarser rung's states misfit the
  finer level's details by thousands of nats. With tempered beta-bridges between neighbouring levels the per-gap log ratio
  scales like DeltaE / K^2 for K rungs, so ~sqrt(8e3) ~ 90 rungs for 1-2, ~70 for 2-3, ~43 for 3-4: ~200 replicas, each a full
  forward per step -- not feasible at this data volume. Exact-level replica exchange is ruled out here.
* 12:56 -- STOPPED (user: stop the ladder at level 2 and rerun). Level-1 chains at ~110 trajectories (truth start ~0.36,
  truth-free 0.42-0.45), replica-exchange ensembles at ~70 sweeps.

### 7.36 (2026-10-14) The Gaussian-pyramid ladder stopped at level 2

**User decision.** Stop the ladder at level 2 (the level-2 pyramid projection, k ~ 0.4 -- the production cap, and the rung
with a smooth energy-error scaling in 7.35: slope 2.6) and rerun. Removes the d0 + d1 details that carried the fixed-phase
pull to the edge (7.35, 12:40). **Launched 12:57** (`investigations/omega_gpyr2_node.sh`): standard protocol (auto hold,
min 30 / window 15; final shear at release, C frozen; 30 trajectories of adaptation), truth-free g2_w 0-3 from the prior
draws, truth-start g2_t 0-1; ~2 h of node time left, so the samples will be short.

**Log:**
* 15:07 -- END (node limit; results/omega_g2_summary.{png,json}, omega_truthfree_histories_g2.png). Samples (after release +
  30 adaptation; ~50 per chain for the paired chains, ~190 for the single-GPU ones):

  | chain | start | samples | Om |
  |---|---|---|---|
  | truth start 0 | 0.3175 | 53 | 0.3206 +- 0.0149 |
  | truth start 1 | 0.3175 | 55 | 0.3205 +- 0.0105 |
  | truth-free 0 | 0.2708 | 46 | 0.3217 +- 0.0112 |
  | truth-free 1 | 0.3516 | 48 | 0.4099 +- 0.0220 |
  | truth-free 2 | 0.4144 | 191 | 0.4311 +- 0.0125 |
  | truth-free 3 | 0.3972 | 185 | 0.4313 +- 0.0154 |

  Truth start pooled 0.3206 +- 0.0128 (R-hat 0.99): ON the truth, and narrower than any earlier target. The truth-free chain
  from 0.271 lands on the same value (0.322); the three from >= 0.35 stay at 0.41-0.43 (all-chain R-hat 4.4).
* 15:10 -- SCORE IDENTITY on the level-2 target (results/omega_g2_score_{t,w}.json; omega_iso_target.py now scores the
  Gaussian pyramid -- the 14:35 run had silently used the full cell-level likelihood, +3.4e3, invalid): truth start
  -76 +- 39 (8 snapshots incl. the held ones), truth-free -79 +- 29 (26); truth-free released + adapted only (18 snapshots)
  -28 +- 26. Consistent with equilibrium (a slightly negative mean is expected with mass at the reflecting upper wall).

**Verdict (7.36).** Stopping the ladder at level 2 gives an unbiased, smooth target on which the truth start sits on the
truth (0.3206 +- 0.0128) and a truth-free chain from below reaches the same value. The remaining failure is a TWO-REGION
posterior geometry: chains that start at Omega_m >~ 0.35 settle in a high region (0.41-0.43, against the upper wall) and do
not cross back within ~200 trajectories, while each region satisfies the score identity locally. Whether the high region
holds real posterior mass (a second mode the truth-start chains have not found) or is a metastable basin is open; the
7.35 decomposition says the pull toward it along the valley is the PRIOR-volume term, not the data.

### 7.37 (2026-10-14/15) Longer chains, a larger Omega_m step, and basin hopping: 4 matched pairs

**Setup.** Same target as 7.36 (level-2 Gaussian pyramid, `OM_LIK_GPYR=2`, `omega_fisher_128_pool2.npy`), 4 matched pairs:
the same start, shear state and seeds, with (`g2_hop`) and without (`g2_nohop`) a basin-hop move. Starts below truth: chains
0 (0.271) and 5 (0.256); above: 2 (0.414) and 3 (0.397). Launchers `investigations/omega_hop_node.sh`, `omega_hop_resume.sh`,
`omega_hop_resume2.sh`; histories `results/omega_g2_hop_histories.png`; score `results/omega_iso_target_g2hop.json`.

**Basin hop (`OM_HOP=1`).** After each post-release trajectory, 4 attempts of Omega_m -> Omega_m + Delta at FIXED sheared
phases s' (the physical phases move by C Delta along the frozen shear), |Delta| ~ U(0.03, 0.15), random sign: symmetric,
deterministic, unit Jacobian, so plain Metropolis is exact. **Result: it does not hop.** 16 accepted of ~4,400 attempts
(2,700 in bounds); every accepted jump has |Delta| <= 0.073, almost all 0.03-0.05. Median dU = 13-15 at |Delta| < 0.06 and
114-137 at |Delta| > 0.1 -- quadratic, a CONDITIONAL width sigma ~ 0.008-0.009 at fixed s'. The frozen C is a local
linearisation of a curved valley: a jump of more than ~2 sigma leaves it. A useful hop must move the phases too (tempered
transitions, or a jump + deterministic phase relaxation with its Jacobian), at many times the cost per attempt.

**theta mass.** The first attempt (`OM_MTH_ADAPT`: m_theta = 1/var of the chain's own Omega_m since release, clipped to
only increase the step) changed nothing in 5 of 6 chains: the chain's spread (0.006-0.011) reproduced the release Schur
mass. **Setting the mass from the chain's own spread is circular** -- a chain that moves little measures a small variance and
keeps its small step. Replaced by `OM_MTH_SET=0.03` (m_theta = 1/0.03^2 = 1111, 7-19x smaller than the Schur mass), applied
at trajectories 51-93 to every chain, with 30 more trajectories of step adaptation (`da["adapt_until"]`) before samples.
Acceptance settled at 0.63-0.76 per chain, the leapfrog step still at its 0.05 cap.

**Result (185-225 post-adaptation trajectories per chain):**

| start | no hop: mean / sd / range | hop: mean / sd / range | tau (no hop / hop) |
|---|---|---|---|
| c0 0.271 | 0.330 / 0.015 / 0.287-0.362 | 0.344 / 0.024 / 0.280-0.397 | 13 / 28 |
| c5 0.256 | 0.375 / 0.031 / 0.310-0.448 | 0.378 / 0.040 / 0.292-0.448 | 20 / 21 |
| c2 0.414 | 0.418 / 0.019 / 0.372-0.449 | 0.419 / 0.018 / 0.366-0.449 | 13 / 10 |
| c3 0.397 | 0.414 / 0.022 / 0.353-0.448 | 0.424 / 0.020 / 0.361-0.449 | 23 / 18 |

Pooled: no hop 0.384 (R-hat 2.08), hop 0.391 (R-hat 1.71) -- not converged; ESS 7-21 per chain. Score identity over the
sampling-phase snapshots: hop +10 +- 22, no hop +10 +- 19 (equilibrium 0; including warm-up snapshots -54 +- 25 / -33 +- 23).

**What changed vs 7.36: the two "regions" are connected.** With the 3x larger Omega_m step, the chain-5 pair climbs from
0.256 through the whole range to 0.448 and comes back to 0.29-0.33; the hop chain 0 climbs from 0.28 to 0.40; chains 2-3
dip to 0.35-0.37. The 7.36 picture (chains that start high stay high) was the small step: the posterior along the valley is
one broad, slowly mixing ridge spanning ~0.29-0.45, and it is held against the upper wall (OM_HI = 0.45, every high chain
touches 0.448-0.449). The 7.36 truth-start result (0.3206 +- 0.0128) was also run at the small step and should not be read as
the posterior width. Open: (i) widen the prior box (OM_HI) -- the wall is binding, so the reported means are box-dependent;
(ii) the per-chain ESS (~10 per 200 trajectories at ~70 s each) means a converged marginal needs ~10x more trajectories or a
better Omega_m move; (iii) the hop as built is a ~no-op and is not worth its ~4 extra forwards per trajectory.

**Operational.** The first launch died at 16:04 (2026-10-14) with $PSCRATCH over quota (40.19T / 40T, grace expired); three
`state.npz` and one `shear_C_current.npy` were left truncated. `hyppm_runs/lightcone_plane10` (1.6 TB) deleted with the
user's approval; `omega_hmc_open.py` now writes `state.npz` atomically (temp file + `os.replace`). Pairs were re-matched by
copying one valid pre-release state onto both members; chain 5 restarted from its shear state.

### 7.38 (2026-10-15) Wide prior, then whitened coordinates + likelihood shear (the SAMPLING_RESULTS 9 fix)

Hand-off and full numbers: `SAMPLING_RESULTS.md` sec 9.1 (diagnosis: the partial prior's own Omega_m stiffness from
box-averaged a_k IS the measured Schur) and sec 9.7 (this run). Summary: (1) `g2_wide` (partial, U[0.055, 1.0], 8 chains
from the 7.37 states) reached Om 0.27-0.53 in ~70 trajectories before being stopped. (2) Whitened coordinates
(`OM_PARAM=whitened`, prior U[0.1, 0.7]) with the tight likelihood-only CG shear: V1 pass (truth: sheared curvature 697 vs
1.36e4 partial; Schur 917; start Schurs 400-1400, no longer tracking the prior term), toy pass (0.328 +- 0.067 vs exact
0.338 +- 0.070), 128^3 chains: high starts now come down through the truth, pooled 0.317 +- 0.060 but R-hat 2.22, tau
4-49, Omega_m still ~0.013 per trajectory; score identity -116 +- 26 pooled (transit chains most negative). Not converged;
next: the sandwich mass (9.3 E), then autodiff dU/dOm (9.3 D).

### 7.39 (2026-10-15 evening) Mixing arms on the whitened chains

`SAMPLING_RESULTS.md` secs 9.8 (review) and 9.10 (final arm numbers). The mode diagnostic (`omega_mode_mixing.py`) puts the slow band at k 0.07-0.2. Omega_m
slice moves at fixed s' (tau 27 / 28 trajectories) and a regional mass in s = G z coordinates (outside modes now
decorrelate; tau 23 / 31) leave Omega_m's autocorrelation where it was (baseline 17 / 44). The slow sector is Omega_m
together with the amplitude of the data-constrained band inside the footprint. Measured likelihood window
(`omega_sensitivity_map.py`): 69% of the information inside the footprint, 92.5% within 12 cells. Next: umbrella windows +
MBAR for the marginal; a collective (likelihood-informed subspace / DILI) move as the principled fix.

### 7.40 (2026-10-15/16) HEFT + FoG re-validated and recalibrated on the NEW dynamics (CIC, 2LPT at a = 0.1, 12 steps)

Scripts `investigations/run_heft_recalib_newdyn.sh` (forward gate + scans), `run_heft_validate_newdyn.sh` (held-coefficient
`stoch` at the true ICs; `VAL_ONLY=<tag>`), `run_heft_bgs_newdyn.sh`. Same cube, data, true ICs and driver scan as 7.23-7.25,
one A100 (`LH_NDEV=1`), new run tags (stamped with the new dynamics; the hbs_* ones are TSC / 0.01 / 16).

* **Forward gate** (`snapshot_halo_tests.py fwd`, 3x3x3 cube, `results/gate_snapshot_T2T3_forward_newdyn.json`): T2 sigma_8
  0.8106 vs Abacus band-limited 0.8079 (1.0035, PASS); **T3a P_model / P_Abacus 1.005 / 0.995 / 0.975 / 0.938 / 0.916 /
  0.839** at k = 0.03-0.06 ... 0.3-0.4 (old dynamics, 3x3x1 slab: 0.94 / 1.02 / 0.91 / 0.93 / 0.81 / 0.70), still FAIL on its
  strict 15% only in the last bin; evolved skew +16, max 265. T3b Kaiser 1.581 vs 1.623 (PASS). **Gate fix:** T3b took the
  LAST channel as the redshift-space matter (the ladder's `LH_TRACER_MATTER` convention); under HEFT that is O_lap (mean ~ 0,
  ratio ~1e16) -- it now takes O_1 when `LH.HEFT`.
* **Matter at the true ICs, same slab, new / old dynamics:** P ratio 1.00 / 1.00 / 1.02 / 1.05 / **1.10 / 1.18 / 1.31** at
  k = 0.03 ... 0.2-0.3 / 0.3-0.4 / 0.4-0.6, r >= 0.992 below k = 0.6 -- the T3a deficit shrinking on matched ICs.
* **Bias scans at the true ICs** (`results/heft_biasscan_hbs2_{lrg,sat}_raw.json`, raw basis, split mode). k_max <= 0.15:
  unchanged. **The k_max drift above 0.2 (7.24's model error) is roughly halved** -- LRG, k_max 0.2 -> 0.6: c_1 +6% (old
  +17%), c_delta2 0.26 -> 0.39 (old 0.27 -> 0.46), c_s2 -0.16 -> -0.48 (old -0.18 -> -0.71), c_lap flat ~ -3.3 above 0.3;
  satellite-rich: c_delta2 +10% (old +19%), c_s2 -0.14 -> -0.38 (old -> -0.55), c_lap -2.9 -> -2.1 (old -4.1 -> -3.5), f_s
  0.40-0.46 (old 0.49-0.60), sigma_1 4.69 at k_max 0.2 (old 4.54). FoG: LRG none; satellite-rich 2 dlik 215 at 0.2.
  New k_max = 0.2 coefficients: **LRG c = (0.976, 1.316, 0.262, -0.163, -3.975), f_s 0; satellite-rich c = (-0.025, 1.786,
  0.934, -0.144, -2.881), f_s 0.44, sigma_1 4.69** (gbar 1.231). The FoG adjoint check dU/dsigma_1 at the k_max 0.6 optimum
  is +296 (old +107): not a clean stationarity test, f_s is on a 0.05 grid.
* **Held-coefficient validation at the true ICs** (`results/tracer_stoch_*newdyn*.json`; C = P_md / P_mm, r_raw incl. data
  noise, s = model-error variance / noise):
  * LRG cube, NEW k_max 0.2 coefficients: **C 0.98 / 1.00 / 1.01 / 1.00 / 1.01 / 1.02 / 1.03 / 1.05 / 1.09 / 1.11** at
    k = 0.04 ... 0.65, r_raw 0.969 -> 0.594, s -0.03 to -0.14 below k = 0.3 (sub-Poisson), +0.4 at 0.4-0.7. The periodic
    small-box calibration of 7.22 (old dynamics) had **C 1.21-1.35** at every k -- the 20% amplitude deficit the MAP paid
    for with the ICs. With the OLD k_max 0.2 true-IC coefficients on the new dynamics C is within 0.5-2.5% of the new ones
    (r, s identical): **the fix is the calibration method (7.23's rule), not the dynamics.**
  * Satellite-rich slab: old coefficients / old dynamics, old coefficients / new dynamics, new coefficients / new dynamics
    agree to <= 0.01 in C, r and s at every k (C 1.00 -> 0.76 at k = 0.35 -> 0.41 at 0.65; s +0.6 -> +1.4). The galaxy
    field barely moves (P within 1.3% below k = 0.6) although the matter moves 10-30%: c_1 ~ 0 puts no weight on the plain
    matter channel, and half the weight is FoG-smeared. ~~Its high-k shortfall is the tracer's, not the dynamics'.~~
    **CORRECTED in 7.41:** the shortfall is the 3x3x1 SLAB geometry (periodic across its 250 Mpc/h thickness through
    the data; SNAPSHOT_HALO_MAP Round 2 already records it corrupting the true-IC ceiling). On the whole 3x3x3 cube
    the same sample's held fit gives C 0.98-1.09 and r_raw 0.565 at k = 0.65 (slab: C 0.41, r 0.23). The BGS-like
    slab numbers below carry the same geometry error.
* **BGS-like slab (first production-forward HEFT calibration of a BGS-like sample**; 3x3x1, z = 0.5, the NFW-satellite HOD
  of SNAPSHOT_HALO_MAP.md, ~20k galaxies; `results/heft_biasscan_hbs2_bgs_raw.json`, gbar 0.991): k_max 0.2 **c = (0.718,
  1.017, 0.220, -0.050, -0.176), f_s 0.41 (0.32-0.49), sigma_1 3.44 +- 1.37** (2 dlik 20). Larger drift above 0.2 than the
  other samples (c_lap -0.2 -> +1.6, f_s 0.42 -> 0.71 at k_max >= 0.4). Held, at the true ICs
  (`results/tracer_stoch_bgs_held02_newdyn.json`): C 1.01 / 1.04 / 1.02 / 1.01 / 0.98 / 0.95 at k = 0.04-0.28, then 0.88 /
  0.80 / 0.68 / 0.58 to k = 0.65; r_raw 0.960 -> 0.224; s +0.1 to +0.5. NOT the DESI BGS_ANY population (z ~ 0.1-0.3,
  different HOD): a reference point for its FoG guess (f_s 0.25, sigma_1 4), not a calibration of it.
* **Conclusion.** Calibrations held at k_max ~ 0.2 on the production forward at the true ICs survive the dynamics change on
  both samples; fits that extend above k_max ~ 0.2 must be redone (the drift changed). All of this is ORACLE-calibrated
  (true ICs of the same cube as the data; above 0.2 out of band, not out of sample).

### 7.41 (2026-10-16) HEFT + FoG: out-of-sample check, a BGS_ANY-like calibration, and positivity

All on the new dynamics, production forward, one A100, true ICs of the ph000 cube (eps from `snapshot_lrg_3x3x3_eps_true.npy`).

* **Out of sample (half-split)** (`investigations/run_heft_halfsplit.sh`): the 3x3x3 cube footprint [64, 320)^3 split across the
  LOS into halves A = [64, 192), B = [192, 320) (half-footprint nbar maps; data / meta symlinked). Each half's bias scan
  (`results/heft_biasscan_hbs2_<s>_h{A,B}.json`), each half's k_max = 0.2 fit scored held on BOTH halves
  (`results/tracer_stoch_<s>_fit{A,B}_on{A,B}.json`). **LRG:** the two halves' fits agree once divided by their gbar
  (c / gbar = (0.81, 1.06, 0.20, -0.15, -3.38) and (0.77, 1.09, 0.22, -0.11, -2.94); the whole cube (0.79, 1.07, 0.21,
  -0.13, -3.23)). Scored on the OTHER half, C differs from the half's own fit by <= 2.5% at k <= 0.1 and <= 1% above
  k = 0.3; r_raw and s identical to 3 decimals. The two halves differ from each other by more (C at k = 0.65: 1.08 on A,
  1.15 on B) than either fit does across halves: region scatter, not over-fitting. The 7.40 C ~ 1 holds out of sample.
  (The halves' driver gbar came out 0.99-1.00 against 1.231 for the whole cube, so their absolute s is not comparable
  to 7.40's; own vs cross within a half is.)
  **Satellite-rich** (whole cube, 3x3x3): c / gbar at k_max 0.2 = (-0.004, 1.456, 0.782, -0.191, -1.95) on A and (-0.035,
  1.448, 0.737, -0.048, -2.67) on B, f_s 0.43 / 0.45, sigma_1 4.82 / 4.65. Cross vs own: C within 0.6% at every k, r_raw and
  s identical; C 0.98-1.09 from k = 0.025 to 0.7, r_raw 0.979 -> 0.565 (on the 3x3x1 slab, 7.40: C fell to 0.41 and r to
  0.23 by k = 0.65 -- the slab geometry, not the tracer; see the correction in 7.40). **Rule: score tracers on the whole
  cube, never the periodic slab.**
* **BGS_ANY-like sample** (`investigations/snapshot_bgsany_catalog.py`, `run_heft_bgsany_newdyn.sh`): ph000 z = 0.2 CompaSO
  haloes (BGS_ANY's median depth, R ~ 570 Mpc/h), the 'bgs' NFW-satellite HOD shape, n chosen by MEASURED bias against
  the Abacus z = 0.2 matter (P_gm / P_mm, k <= 0.05): n = 2e-3 / 4e-3 / 8e-3 -> b = 1.37 / **1.255** / 1.17; ATLAS's
  BGS_ANY b_real interpolates to ~1.27 at z = 0.2 -> n = 4e-3 (log M_min 12.13, f_sat 0.150, 32.0 M galaxies; 503k in the
  cube, `snapshot_bgsany_cluster_3x3x3_*`, snapshot at SN_A = 1/1.2 -- `snapshot_halo_map.py data` now takes z from
  SN_A). Scan (`results/heft_biasscan_hbs2_bgsany_raw.json`, gbar 0.992): the most STABLE of all samples -- c_delta 0.19-0.23
  over k_max = 0.05-0.6, c_1 1.35 -> 1.53; **k_max 0.2: c = (1.410, 0.228, -0.181, -0.050, -1.504), f_s 0.41 (0.38-0.43),
  sigma_1 3.08 +- 0.68** (2 dlik 168). Normalised to c_1 = 1: (1, 0.16, -0.13, -0.035, -1.07) -- the DESI BGS_ANY HEFT run
  guessed (1, 0.3, 0, 0, 0), f_s 0.25, sigma_1 4. Held, at the true ICs (`results/tracer_stoch_bgsany_held02_newdyn.json`):
  **C 0.99-1.01 at every k from 0.025 to 0.6 (0.97 at 0.65)**, r_raw 0.993 -> 0.632, s +0.24 -> +1.9. Caveat: one HOD
  family with no assembly or velocity bias, one z, a flux-limited sample stood in for by a mass-threshold one.
* **Positivity** (the BGS_ANY HEFT MAP carved voids where the model's 1 + delta_g < 0): the held models' galaxy field at
  the TRUE ICs, fraction of footprint cells with 1 + delta_g < 0 after Gaussian smoothing R: at the 1.95 Mpc/h cell
  29-62%; R = 3.9: 4.7 / 18.5 / 15.8 / 7.7% (BGS_ANY-like / LRG on the cube; satellite-rich / BGS-like on the 3x3x1 slab, whose geometry error 7.40's correction describes), min 1 + delta -0.12 to
  -0.56; **R = 7.8: 0.15 / 1.2 / 0.44 / 0.35%** (min -0.20 / -0.12 / -0.09 / -0.07); R = 15.6: none (data: never). The truth
  sits only slightly inside the negative region at likelihood scales; the MAP's -9 sigma trough was the optimiser
  moving the ICs to exploit HEFT's signed weights, which a held calibration does not prevent. The collapse tracer is
  non-negative by construction (the user's switch for BGS_ANY, 2026-10-16).

### 7.42 (2026-10-20) HEFT + FoG on a TSC N-body: bias, P(k), r(k) against Abacus at the true ICs

**Why.** SAMPLING_RESULTS 9.13: the leapfrog-limiting stiffness of the joint sampler came from CIC mass assignment in the
N-BODY; TSC (`CH_PM_ORDER=3` in production, `OM_WORDER_NB=3` in the joint harness) removes the kinks. The production
painting was already TSC (`scatter_multi_scan` order 3), so only the dynamics change. **Recipe** = 7.40 / 7.41 exactly
(production forward, 2LPT at a = 0.1, 12 steps, one A100, whole 3x3x3 cube, biasscan at the true ICs, k_max 0.2 row held,
`snapshot_halo_post stoch` scoring), new tags pinned to TSC: `slurm/heft_tsc_calib.sbatch` (run on the interactive node),
`slurm/heft_tsc_rescan.sh` (the LRG / satellite-rich scans in the 7.40 scan environment `snap_env_heft.sh`: the starting
coefficients set gbar = 1.231 and the fitted c scale with it -- a first attempt from the default start gave gbar 0.992 and
was discarded), `investigations/heft_tsc_compare.py` -> `results/heft_tsc_compare.json`; scans
`results/heft_biasscan_hbs3_{lrg,sat,bgsany}_tsc.json`, scores `results/tracer_stoch_{lrg,satrich,bgsany}_held02_{tsc,ciccoef_tsc}.json`,
satellite-rich CIC whole-cube baseline `tracer_stoch_satrich_held02_cube_cic.json` (7.40 had scored it on the slab).

**Matter, forward gate** (`results/snap-fwd-tsc.out` vs `snap-fwd-newdyn.out`): T2 identical (sigma_8 ratio 1.0035, PASS);
T3b Kaiser 1.690 / 1.583 / 1.551 vs 1.623 (PASS, = CIC). T3a P_model / P_Abacus at k = 0.03 / 0.06 / 0.1 / 0.15 / 0.2 / 0.3:
**TSC 1.005 / 0.994 / 0.972 / 0.930 / 0.899 / 0.812, CIC 1.005 / 0.995 / 0.975 / 0.938 / 0.916 / 0.839** -- TSC's smoother force
costs 1-3% more power at k 0.1-0.3 (evolved sigma 1.80 vs 1.88, skew +16.4 vs +16.0, max 257 vs 265). Still FAIL on the strict
last bin, as CIC.

**Bias at k_max 0.2** (c = c_1, c_delta, c_delta2, c_s2, c_lap):

| sample | CIC | TSC |
|---|---|---|
| LRG | (0.976, 1.316, 0.262, -0.163, -3.975), f_s 0 | (0.985, 1.310, 0.254, -0.160, **-4.148**), f_s 0.76 sigma_1 **0.5** |
| satellite-rich | (-0.025, 1.786, 0.934, -0.144, -2.881), f_s 0.44, sigma_1 4.69 | (-0.022, 1.782, 0.933, -0.144, **-3.374**), f_s 0.49, sigma_1 4.55 |
| BGS_ANY-like | (1.410, 0.228, -0.181, -0.050, -1.504), f_s 0.41, sigma_1 3.08 | (1.412, 0.226, -0.182, -0.049, **-1.726**), f_s 0.49, sigma_1 3.00 |

c_1 ... c_s2 move by <= 1-3%; **the Laplacian c_lap absorbs the dynamics change** (-4%, -17%, -15%), with f_s slightly up --
TSC's extra small-scale smoothing is a k^2 term. The LRG "FoG" at sigma_1 = 0.5 Mpc/h is not a finger of God (LRGs are
centrals): a sub-cell Gaussian is another k^2 smoothing, degenerate with c_lap; its r and s are identical to 3 decimals to the
f_s = 0 fit, so hold f_s = 0 for LRGs.

**Held scores at the true ICs** (C = P_md / P_mm, r_raw, s = model-error variance / noise; k = 0.04 ... 0.65):
* *CIC coefficients on TSC dynamics* (the dynamics change alone): C lower by <= 1% at k <= 0.3 and 2-3% at k 0.45-0.65
  (LRG 1.111 -> 1.085 at 0.65; satellite-rich 1.026 -> 0.995; BGS_ANY-like 0.970 -> 0.964); **r_raw and s unchanged to
  <= 0.006 at every k** in all three samples.
* *TSC refit*: C back to within ~1% of the CIC values (LRG 0.986-1.102, satellite-rich 0.990-1.063, BGS_ANY-like
  0.971-1.006), r_raw and s identical to the CIC-coefficients row.
* Satellite-rich on the whole cube (CIC baseline, first time): C 0.99-1.07, r_raw 0.978 -> 0.578, s 0.03-0.68 (the 7.40 slab
  numbers, C 0.41 at 0.65, were the geometry, as 7.41 said).

**Verdict.** TSC does not degrade the tracer: the information content (r, s) is the same, the amplitude shifts by 1-3% at
high k, and a k_max-0.2 refit (c_lap, f_s) restores C ~ 1. Use the TSC rows above for TSC runs (hold f_s = 0 for LRGs); the
CIC rows stay for CIC runs. The matter-level high-k deficit vs Abacus grows by 1-3% (T3a) -- for real-data accuracy this is
the cost of TSC, to be weighed against its sampling benefit (SAMPLING_RESULTS 9.13). Oracle-calibrated (true ICs of the
same cube), as 7.40.

### 7.43 (2026-10-22) The bias terms as a function of k_max on a fine grid: plateau, drift, and the calibration window

**Run.** `slurm/heft_kmax_fine.sh` (interactive 80 GB node, one sample per GPU, ~25 min): the 7.40 biasscan (Abacus true
ICs, production forward, whole 3x3x3 cube) on **21 k_max values, 0.03-0.8** (`LA_SCAN_KMAX`; the grid costs no forwards).
TSC: LRG, satellite-rich, BGS_ANY-like; CIC: LRG. Scan environments as 7.40 / 7.41. Results
`results/heft_biasscan_hbs4_{lrg,sat,bgsany}_tsc_fine.json`, `hbs4_lrg_cic_fine.json`; figure
`figures/heft_bias_kmax_fine.png` (`investigations/heft_bias_kmax_plot.py`: one row per sample, one column per parameter,
1-sigma bands). Errors as stored: c from the profiled Fisher at the best (f_s, sigma_1) -- conditional on them and
noise-only (no model error, no sample variance); f_s its Delta chi^2 = 1 profile range; sigma_1 its profile curvature.

**Shift of each coefficient from its k_max = 0.2 value, in units of the k_max = 0.2 error** (TSC; CIC LRG the same to
~0.3 except where noted):

| k_max | 0.1 | 0.15 | 0.175 | 0.225 | 0.25 | 0.3 | 0.4 | 0.5 | 0.8 |
|---|---|---|---|---|---|---|---|---|---|
| LRG c_1 / c_d / c_d2 / c_s2 / c_lap | +1.0 / -2.4 / -1.4 / +0.1 / -6.6 | +0.1 / -0.8 / -0.8 / +0.5 / -2.5 | 0 / -0.3 / -0.4 / +0.3 / -1.0 | +0.1 / +0.7 / +0.5 / -0.4 / +0.6 | +0.2 / +0.9 / +1.0 / -0.8 / +0.9 | +0.6 / +1.3 / +1.9 / -1.8 / +1.3 | +1.4 / +1.2 / +3.6 / -3.8 / +1.5 | +2.3 / +1.3 / +5.3 / -5.6 / +1.3 | +4.5 / +1.3 / +9.0 / -10.5 / +0.8 |
| satellite-rich | +0.8 / -0.7 / -2.4 / +1.0 / +0.2 | +0.1 / -0.6 / -1.1 / +0.7 / -1.0 | 0 / -0.3 / -0.5 / +0.4 / -0.5 | 0 / +0.3 / +0.5 / -0.4 / +0.4 | +0.1 / +0.4 / +0.9 / -0.7 / +0.7 | +0.3 / +0.8 / +1.8 / -1.5 / +1.0 | +0.6 / +1.4 / +3.3 / -2.8 / +1.4 | +1.2 / -1.5 / +4.3 / -4.1 / +1.2 | +3.1 / -2.0 / +7.6 / -8.0 / +1.4 |
| BGS_ANY-like | -3.0 / -2.7 / +3.2 / +0.3 / -11.7 | -1.8 / -0.6 / +1.9 / +0.1 / -2.9 | -1.0 / -0.2 / +1.0 / +0.1 / -1.0 | +1.1 / 0 / -1.0 / -0.1 / +0.7 | +2.2 / -0.1 / -2.0 / -0.3 / +1.1 | +4.4 / -0.4 / -4.0 / -0.8 / +1.5 | +8.8 / -1.0 / -7.6 / -1.8 / +1.8 | +12.6 / -1.0 / -10.7 / -2.8 / +1.8 | +18.7 / -4.6 / -14.5 / -5.2 / +2.0 |

k_max = 0.2 errors: LRG (0.033, 0.017, 0.019, 0.049, 0.52), satellite-rich (0.035, 0.017, 0.020, 0.051, 0.57), BGS_ANY-like
(0.008, 0.004, 0.004, 0.009, 0.11) -- the dense BGS_ANY-like sample constrains 4-5x better.

**Reading.**
1. **Below k_max ~ 0.125 the terms are unconstrained, not wrong**: the bands are wide and c_lap (a k^2 term) is invisible
   at low k (its shift of -7 to -30 "sigma of 0.2" sits inside its own low-k error).
2. **A plateau at k_max ~ 0.15-0.25**: every coefficient within ~1 sigma of its 0.2 value for LRG and satellite-rich;
   BGS_ANY-like, 4-5x tighter, is within ~1-2 sigma over 0.175-0.225 only.
3. **Above ~0.25-0.3 a systematic run**, the same shape in every sample: **c_delta2 up and c_s2 down together** (they
   trade against each other), c_1 drifts (up for LRG / satellite-rich, strongly for BGS_ANY-like: +19 sigma by 0.8),
   c_lap saturates (LRG ~ -3.3, satellite-rich ~ -2.6, BGS_ANY-like ~ -1.5). This is the second-order HEFT + k^2 model
   failing to describe k > 0.3, with the coefficients absorbing it -- model error, by 5-19 sigma at k_max 0.5-0.8.
4. **TSC vs CIC (LRG)**: identical to k_max ~ 0.3 (shifts agree to 0.1-0.5 sigma); above it CIC's c_delta keeps rising
   (+5.9 sigma by 0.8) while TSC's flattens (+1.3), and TSC's c_1 runs faster (+4.5 vs +2.5) -- the two dynamics differ only
   where the tracer model has already failed.
5. **FoG.** LRG: unconstrained (f_s flips between 0.95 and 0 around 0.15-0.2; sigma_1 meaningless) -- hold f_s = 0.
   Satellite-rich: f_s 0.46-0.51 and sigma_1 4.8 -> 4.1 over 0.15-0.3, then a jump at k_max 0.45 (f_s 0.46 -> 0.55 with
   c_delta switching branch, -3 sigma): a two-branch FoG / c_delta degeneracy. BGS_ANY-like: f_s 0.42-0.53, sigma_1
   2.7-3.3, stable to 0.45.

**Calibration rule from this.** Fit at k_max = 0.2 (the plateau centre), quote a systematic error per coefficient = half
the range over k_max 0.15-0.25 added in quadrature to the statistical error, hold f_s = 0 for centrals-only samples, and do
not use the terms beyond k_max ~ 0.3 (the run is model error). For a likelihood that uses data to k ~ 0.4 (the level-2
pyramid of the joint sampler) this is a misspecification risk on REAL data: the held k_max-0.2 coefficients do not
describe k 0.3-0.4. Not an issue for the self-consistent mocks (data made with the held coefficients). The errors here are
conditional and noise-only; a sample-variance error needs the half-split (7.41) or more boxes.

### 7.44 (2026-10-22) Does a matter-level T(k) flatten the bias running? No

**Question (user, after 7.43).** The bias curves are not plateaus but the turning points of continuously running curves.
If the running is the forward model's power deficit vs Abacus (T3a), correcting the model's matter transfer should
flatten them.

**T(k).** `investigations/heft_tk_measure.py`: T(k) = sqrt(P_Abacus / P_model) of the evolved real-space matter, the forward
gate's saved field (`snap_T3_fields_{tsc,newdyn}.npz`, a random realisation on the 3x3x3 cube, 2x2x2 block means) vs the
Abacus truth cube (500^3 at 3.906), on 21 bins to k 0.8, with the model's EXTRA deposit window at 1.953 (TSC painting,
prod_i sinc^6) divided out (without it the ratio reached 2.7 at k 0.78 -- a window artefact). Fitted as T^2 = 1 + a1 k^2 +
a2 k^4 + a3 k^6 over k >= 0.06 (T(0) = 1 exactly, held flat beyond 0.8). **T = 1.006 / 1.022 / 1.049 / 1.129 / 1.247 at k =
0.1 / 0.2 / 0.3 / 0.5 / 0.8 (TSC N-body); 1.004 / 1.016 / 1.036 / 1.096 / 1.179 (CIC)** (`results/heft_tk_{tsc,cic}.json`,
`$PSCRATCH/hyppm_runs/heft_tk_{tsc,cic}.npy`). **Applied** in the bias scan as `LA_SCAN_TK=<npy>` (lightcone_map_sharded.py,
opt-in, default off): every model channel multiplied by T(|k|) before the fit. Fine-grid rerun `slurm/heft_kmax_tk.sh`
(tags `hbs5_*_tk`), figures `figures/heft_bias_kmax_tk_lrg.png` (LRG with / without T(k)), `heft_bias_kmax_tk_all.png`.

**Result: the curves keep their shapes; the running is redistributed, not removed.** Shift from the k_max 0.2 value in
units of its error, at k_max 0.8, without -> with T(k):
* LRG TSC: c_1 +4.5 -> +7.6, c_delta +1.3 -> -5.1, c_delta2 +9.0 -> +4.4, c_s2 -10.5 -> -9.8, c_lap +0.8 -> +2.2.
* LRG CIC: c_1 +2.5 -> +4.8, c_delta +5.9 -> +1.5, c_delta2 +8.9 -> +5.4, c_s2 -8.9 -> -8.4.
* satellite-rich TSC: c_1 +3.1 -> +8.5, c_delta -2.0 -> -7.0, c_delta2 +7.6 -> 0.0, c_s2 -8.0 -> -6.9.
* BGS_ANY-like TSC: c_1 +18.7 -> +18.5, c_delta -4.6 -> -17.4, c_delta2 -14.5 -> -11.3, c_s2 -5.2 -> -7.0.
The low-k side (k_max < 0.15) is unchanged. What T(k) does change is **c_lap at k_max 0.2, which moves toward zero** (LRG
-4.15 -> -3.38, satellite-rich -3.37 -> -2.49, BGS_ANY-like -1.73 -> -1.40): part of the Laplacian term WAS standing in for
the dynamics' power deficit (a negative c_lap is a k^2 smoothing, T > 1 the opposite). The TSC / CIC difference shrinks with
T(k) only partly.

**Reading.** The coefficient running is not mainly the average amplitude deficit of the forward model. What is left:
(1) a smooth T(k) fixes amplitude only -- the forward's PHASE error at high k (decorrelation from the Abacus matter at the
same ICs) is untouched, and the bias terms may be compensating it (testable: r(k) of model vs Abacus matter at the true
ICs); (2) the second-order HEFT basis is degenerate at high k -- c_1, c_delta, c_delta2, c_s2 trade against each other (with
T(k) the drift moves from c_delta2 into c_delta and c_1), so individual coefficients are not separately meaningful there;
(3) on the low-k side, c_lap (a k^2 term) is unconstrained below ~0.15 and its degeneracy with c_1 / c_delta shapes those
curves. Next: per-shell (differential) fits, and r(k) model-vs-Abacus matter at the true ICs.

### 7.45 (2026-10-22) Per-shell bias fits and the model-vs-Abacus matter r(k): constant bias to k ~ 0.2, then the forward decorrelates

**Matter r(k) at the true ICs** (`investigations/heft_matter_rk.py` -> `results/heft_matter_rk.json`): the production forward's
real-space matter (from the `stoch` runs' saved true-IC fields, whole 3x3x3 cube) vs the Abacus matter of the same cube on the
ATLAS 3.906 voxels (the `snapshot_halo_post.figure2` mapping), P_tt from the cross of the truth's two half-samples:

| k | 0.11 | 0.19 | 0.23 | 0.28 | 0.33 | 0.38 | 0.45 | 0.55 | 0.65 | 0.75 |
|---|---|---|---|---|---|---|---|---|---|---|
| r (TSC N-body) | 0.996 | 0.989 | 0.982 | 0.974 | 0.962 | 0.948 | 0.918 | 0.872 | 0.816 | 0.763 |
| 1 - r^2 | 0.008 | 0.022 | 0.035 | 0.051 | 0.075 | 0.102 | 0.158 | 0.240 | 0.334 | 0.418 |

CIC identical to 0.003 at every k: the decorrelation is the dynamics' resolution / steps, not the mass assignment.
**Registration checked**: shifting the model by +-1 node on any axis lowers r everywhere (e.g. 0.927 -> 0.818-0.869 in the
0.35-0.5 bin), the unshifted field is best. IC round trip 0.99974. **Why the older 1 Gpc forward reached r(0.3) = 0.998
against Quijote (SUMMARY 16.1)**: Quijote is itself a 1.95 Mpc/h-spaced N-body -- a matched-resolution comparison; Abacus
resolves ~0.3 Mpc/h, so at k 0.3-0.8 a 1.95 forward cannot follow its small-scale structure. The amplitude ratios in the JSON
carry a window mismatch at high k; r is the reliable number.

**Per-shell fits** (`LA_SCAN_WEIGHT=shell` in the biasscan, opt-in: each listed value is the upper edge of an independent hard
shell [previous, value), first from `LA_SCAN_SHELL_LO`; `slurm/heft_kshell.sh`, tags `hbs6_*_shell`, figure
`figures/heft_bias_kshell.png` -- its x axis is the shell's upper edge). Values per shell (LRG TSC; +- 1 sigma):
* **k <= 0.2: constant within errors** -- c_1 0.88-1.12 (+-0.1), c_delta 1.13-1.35 (+-0.07-0.1), c_delta2 0.10-0.37,
  c_s2 -0.20..+0.07, c_lap -5..-7 (+-1-4). Satellite-rich and BGS_ANY-like likewise (BGS_ANY-like c_1 1.37-1.43 to k 0.175,
  c_delta2 -0.171..-0.180 to 0.25). The U-shapes / arches of the CUMULATIVE curves (7.43) at low k were the c_lap / c_1 /
  c_delta degeneracy where c_lap is unconstrained, not scale dependence.
* **0.2 < k < 0.4: smooth drift** -- LRG c_1 1.12 -> 1.50, c_s2 -0.2 -> -0.67, c_delta2 0.28 -> 0.42; BGS_ANY-like c_1
  1.49 -> 1.75; satellite-rich c_1 0.19 -> 0.84, c_delta 1.74 -> 1.08.
* **k ~ 0.4-0.5: a break** -- c_1 and c_delta swap (LRG c_1 1.50 -> 0.93 while c_delta 1.04 -> 2.38 by 0.8; BGS_ANY-like
  c_delta 0.08 -> 0.47), where r(k) falls below ~0.92: the basis re-weights onto whichever channel best tracks a forward that
  no longer correlates with the truth. TSC and CIC agree to k ~ 0.4 and differ above (LRG c_1 at 0.8: 0.93 vs 0.73).
* FoG: LRG unconstrained per shell (centrals; hold f_s = 0); satellite-rich f_s 0.50-0.65, sigma_1 4.2-5.0 over 0.1-0.3,
  falling to 2.6 by 0.8; BGS_ANY-like f_s 0.33-0.6, sigma_1 2.6-3.8.

**Verdict.** There is a constant-bias regime, k <~ 0.2, where the forward matches Abacus to r >= 0.99 (1 - r^2 <= 2%); above it
the "bias" tracks the forward's decorrelation (1 - r^2 5% at 0.28, 10% at 0.38, 16% at 0.45) and is not a property of the
galaxies. Calibrate on shells k <= 0.2 (a joint constant fit), and do not use the HEFT model with constant coefficients above
k ~ 0.2-0.25 for parameter inference on real data unless the forward is improved. The next test (user, 2026-10-22): the same r(k)
with the forward at 2x resolution (dx 0.977) -- does the decorrelation, and with it the running, move to higher k?

### 7.46 (2026-10-22) Does 2x resolution move the forward's decorrelation from Abacus to higher k? Partly (~1.2x in k)

**Run.** `investigations/heft_matter_res.py` via `slurm/heft_matter_res.sh` (interactive 80 GB node, one GPU each): the
snapshot production forward of the Abacus TRUE ICs (3x3x3 cube, 750 Mpc/h, TSC N-body, 12 steps from a = 0.1, `LH_LR=global` as
every scan of 7.43-7.45 was stamped) at **dx = 1.953 (F = 1, 384^3) and 0.977 (F = 2, 768^3, chunks C = 256 + B = 64)**, both on
the **FFT IC path** (`LH_IC=fft`, global frame; the FFT-free fits exist only for dx = 1.953). The true delta_L from the 1x stoch
run, Fourier zero-padded at F = 2 (no new modes above the old Nyquist: the test is the DYNAMICS' resolution), inverted to white
noise through the IC map's measured transfer (round trip 0.99990 / 0.99996). r(k) vs the Abacus truth cube on the 3.906 voxels
(window of 2F nodes per axis). Code changes: `CH_DX` in `hyppm/lightcone/chunk_hmc_mosaic.py` (default unchanged);
`hyppm/lightcone/snapshot_overrides.py` override #6 updated to the production adjoint scan that, since 13:58 today, also carries
the open tile's ghost cotangents (every snapshot tool had stopped building) -- **re-run the snapshot gradient gate before the
next snapshot MAP / HMC**. Results `results/heft_matter_res_tsc_f{1,2}_fftic.json`.

| k | 0.11 | 0.19 | 0.23 | 0.28 | 0.33 | 0.38 | 0.45 | 0.55 | 0.65 | 0.75 |
|---|---|---|---|---|---|---|---|---|---|---|
| r, F = 1 (FFT IC) | 0.990 | 0.976 | 0.963 | 0.946 | 0.923 | 0.898 | 0.849 | 0.772 | 0.690 | 0.608 |
| r, F = 2 (FFT IC) | 0.994 | 0.984 | 0.976 | 0.965 | 0.949 | 0.931 | 0.896 | 0.841 | 0.778 | 0.712 |
| 1 - r^2, F = 1 / F = 2 | 0.019 / 0.012 | 0.047 / 0.031 | 0.072 / 0.047 | 0.105 / 0.070 | 0.148 / 0.100 | 0.193 / 0.133 | 0.280 / 0.197 | 0.403 / 0.292 | 0.524 / 0.395 | 0.630 / 0.493 |

Halving dx cuts the decorrelation 1 - r^2 by ~30-35% at every k: the k at which a given r is reached moves out by ~1.2x (F = 1
r 0.946 at 0.28 ~ F = 2 r 0.949 at 0.33). The evolved field is much more nonlinear at F = 2 (sigma 3.42 vs 1.83, skew +31.5 vs
+16.8, max 1127 vs 426). **Resolution helps, but it is not the whole limit.**

**Caveat -- the FFT IC path is not equivalent to production at large scales.** Directly, F = 1 FFT-IC vs the production FFT-free
forward of the same true ICs (the stoch run): power ratio 1.55 at k 0.01-0.03 and r 0.965 there, 0.998-0.994 at 0.03-0.1, and
<= 0.7% apart in power above 0.05; against the Abacus truth the FFT-IC 1x r is lower than the FFT-free 1x r (7.45) at every k
(0.946 vs 0.974 at 0.28; 0.978 vs 0.998 at 0.024). So the 1x-vs-2x comparison is internally consistent (same IC path) but the
ABSOLUTE r carries an FFT-IC-path defect, not understood yet; the production FFT-free numbers of 7.45 remain the reference.
Expected production 2x: roughly 7.45's r with 1 - r^2 cut by ~1/3 (e.g. ~0.983 at 0.28, ~0.945 at 0.45) -- to be measured with
FFT-free ICs refitted at dx 0.977. Open: the FFT IC path's large-scale excess; the bias per-shell test at 2x (8 forwards per
sample, ~1 h each at 768^3) only if worth it after the FFT-free 2x r(k).

### 7.47 (2026-10-22) Matched small-box MAPs, HEFT + FoG vs the S3 collapse tracer: how different are the density fields?

User: "at the standard resolution, matched small-box aperiodic phase inference at fixed cosmology and bias with HEFT vs the S3
collapse tracer; compare the MAP difference between the density fields"; then "run as small 128^3 chunks here on this node" ->
2 x 2 x 2 chunks, both arms at once (2 x A100-40 each).

* **Geometry** (`snapshot_halo_map.py crop`, new): the box = the 500 Mpc/h Abacus LRG cluster cube itself (256^3, dx 1.953,
  C = 128 + 32), footprint = its central 250 Mpc/h (nodes 64-192, **4,545 LRGs**, n_bar 3.0e-4), 125 Mpc/h unobserved margin.
  Files `$PSCRATCH/snapshot_lrg_cluster_2x2x2_{data,nbar,meta}` (meta `cube_node_offset` 0, `footprint_nodes`; post scripts read
  it). Current production dynamics on an open tile: CIC, 2LPT at a = 0.1, 12 steps, `CH_GHOST=8`, `LH_LR=lptbc` (stamped).
* **Matched**: same data, driver (runbook sec 1), seed, schedule (Round 3 r3fz: 50 + 14 settle, freeze `slide`, cap 0.4,
  LA_STOCH_MAP with each tracer's OWN true-IC s(k)), Abacus cosmology; tracer coefficients HELD -- HEFT the 7.40 LRG k_max 0.2
  true-IC fit (gbar 1.231), S3 the monotone-theta coefficients of SNAPSHOT_HALO_MAP Round 2 (`SN_CHOLD`, gbar 0.784). Not equal
  footing: HEFT's fit is oracle (true ICs of this cube, production forward), S3's out of sample (Abacus small boxes) -- it favours
  HEFT. Env `$PSCRATCH/snap_tcmp_env.sh heft|s3`, tags `tcmp_{heft,s3}`, logs `results/snap-{tcmp-check,tcmp-stoch,map-tcmp}_*.out`.
* **Gates.** Driver LA_CHECK on this config: FD vs adjoint 8.3e-3 -> 1.75e-3 (HEFT), 1.0e-2 -> 1.0e-3 (S3) at h = 0.01 -> 0.003
  (converging; the snapshot override's ghost-cotangent update of 7.46 is correct). sigma_8 0.8088 vs Abacus 0.8079; evolved skew
  +15.5, max 172 (absolute). True-IC amplitude C = P_md / P_mm (`results/tracer_stoch_tcmp_{heft,s3}_trueIC.json`): HEFT 0.93 /
  1.01 / 0.97 / 0.95 / 0.95, S3 0.98 / 1.04 / 1.01 / 0.96 / 0.93 at k = 0.04-0.21 -> no rescale. **Both fall above 0.25 (0.59 /
  0.49 at 0.65) where the 3x3x3 cube gave HEFT C ~1.0-1.1: a small-box effect, common to both** (not diagnosed; candidate: the
  500 Mpc/h box lacks the larger modes' bulk displacement relative to the Abacus truth).
* **Runs**: 64 iterations each in ~27 min. Health at the end: kurtosis -0.00 / +0.01, A outside 0.96-1.02 (both), A inside
  0.71-1.15 (S3) / 0.72-1.13 (HEFT) -- both dip below 0.8 in the same shell (k ~ 0.45). Galaxies vs data in the footprint r 0.97-0.98
  -> 0.48-0.53 (shells 0.025-0.5), identical within 0.05. Evolved matter sigma 1.83 both; skew +15.9 / +15.5; max 296 / 244
  (true-IC forward 1.94, +18.3, 487).
* **Scoring** (`investigations/snapshot_tracer_diff.py`): outside the footprint both MAPs carry the SAME seeded prior draw
  (r_ab 0.994 there, r with truth 0.01), so whole-box spectra measure the shared draw -- not usable. k-resolved INSIDE the
  footprint without FFT-ing a crop: band-pass every field over the whole periodic box, real-space moments over the footprint
  cells; `TD_ERODE` drops cells within N coarse (3.9 Mpc/h) cells of the face (edge leakage of the uncorrelated outside: k = 0.06
  r 0.69 -> 0.80 -> 0.92 at erode 0 / 10 / 20; k >= 0.1 nearly unchanged). Headline = erode 10 (40 Mpc/h), evolved matter:

| k | 0.039 | 0.061 | 0.087 | 0.12 | 0.17 | 0.22 | 0.27 | 0.35 | 0.45 | 0.57 | 0.72 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r(S3 MAP, truth) | 0.54 | 0.80 | 0.71 | 0.70 | 0.63 | 0.57 | 0.48 | 0.41 | 0.29 | 0.22 | 0.16 |
| r(HEFT MAP, truth) | 0.53 | 0.80 | 0.70 | 0.75 | 0.68 | 0.62 | 0.55 | 0.44 | 0.29 | 0.18 | 0.08 |
| r(true-IC forward, truth) | 0.99 | 0.99 | 0.98 | 0.98 | 0.96 | 0.94 | 0.92 | 0.87 | 0.79 | 0.68 | 0.52 |
| **r(S3 MAP, HEFT MAP)** | 0.99 | 0.98 | 0.98 | 0.96 | 0.95 | 0.95 | 0.93 | 0.91 | 0.87 | 0.82 | 0.75 |
| **P(HEFT - S3) / P_truth** | 0.025 | 0.040 | 0.060 | 0.086 | 0.084 | 0.084 | 0.095 | 0.10 | 0.12 | 0.11 | 0.09 |
| P_err / P_truth, S3 | 0.94 | 0.39 | 0.73 | 0.60 | 0.71 | 0.78 | 0.89 | 0.95 | 1.06 | 1.06 | 1.03 |
| P_err / P_truth, HEFT | 0.91 | 0.39 | 0.69 | 0.49 | 0.61 | 0.69 | 0.77 | 0.92 | 1.06 | 1.11 | 1.11 |
| A = sqrt(P_MAP / P_truth), S3 / HEFT | 1.02 / 0.98 | 0.99 / 0.94 | 1.18 / 1.12 | 1.00 / 1.00 | 0.96 / 0.96 | 0.89 / 0.89 | 0.83 / 0.83 | 0.76 / 0.77 | 0.66 / 0.67 | 0.54 / 0.55 | 0.40 / 0.42 |

  Real space, 7.8 Mpc/h Gaussian, same interior: r(S3, HEFT) 0.974; r with truth 0.843 (S3) / 0.877 (HEFT). Linear ICs in the
  footprint: r(S3, HEFT) 0.93-0.99 at every k (above 0.4 the held draw is shared by construction); r with the true delta_L 0.78 /
  0.77 at 0.06, 0.59 / 0.68 at 0.12, 0.29 / 0.39 at 0.22.
* **Reading.** (1) **The tracer choice changes the MAP far less than the MAP's own error**: the difference field carries 2.5-12% of
  the truth's power, against 40-110% for either MAP's error -- 6-35x smaller at k <= 0.3; the two MAPs correlate 0.95-0.99 below
  k = 0.2 and 0.82-0.87 at 0.45-0.6. They share the data, the method, the seed and the prior draw where the data are silent, so this
  isolates the tracer's effect on the constrained modes. (2) **Where they differ, HEFT is modestly closer to the truth**: r higher by
  0.04-0.07 at k = 0.12-0.27 in every erosion, real space 0.877 vs 0.843; same amplitudes. One realisation each (paired: same draw),
  and HEFT's calibration is oracle while S3's is out of sample -- the edge is not attributable to the model form. (3) Both reach
  only r ~0.7 at k ~0.1 against a 0.98 ceiling: a 250 Mpc/h footprint with 4.5k galaxies; the 3x3x3 cube runs (whole 500 Mpc/h
  footprint, 38k galaxies) reached ~0.9.
* Figures `figures/snapshot_tracer_diff_tcmp_s3_vs_tcmp_heft{,_erode10,_erode20}.png (data: results/snapshot_tracer_diff_tcmp_s3_vs_tcmp_heft{,_erode10,_erode20}.json)` (slices of truth / S3 / HEFT /
  HEFT - S3 at 7.8 Mpc/h, footprint dashed; r(k), error and difference power). Code changes: `snapshot_halo_map.py crop`;
  `snapshot_halo_post.py` frames sized by `e1_for(B, CH_GHOST)` (the open tile; G = 0 unchanged) and the cube offset from the
  meta (default 64 unchanged).
* **Correction (2026-10-22, same day):** the S3 MAP galaxy panel of the first `snapshot_tracer_fields` figure was painted with the
  ladder's REFERENCE c0, not the held c (`snapshot_halo_post.py fields` used the plain forward; HEFT unaffected -- its held c IS
  its module c0). `fields` now applies `LA_TRACER_C_HOLD` to the channels; tcmp_s3 regenerated, figure re-rendered. Matter fields
  and every number above are unchanged (matter does not depend on c).

### 7.48 (2026-10-22) The same matched comparison on a DENSER sample: BGS_ANY-like (z = 0.2, n = 4e-3)

User: "can we try the same with a denser BGS-like sample?" The 7.41 BGS_ANY-like catalogue (ph000 z = 0.2 CompaSO, 'bgs' NFW HOD,
n = 4e-3, log M_min 12.13, f_sat 0.15), cut to the 7.47 box (`snapshot_bgsany_cluster_2x2x2_*`): **60,632 galaxies** in the 250
Mpc/h footprint (13x the LRGs). Env `$PSCRATCH/snap_tcmp_bgs_env.sh`, tags `tcmpb_{heft,s3}`, logs `results/*tcmpb*`.

* **Truth at z = 0.2** (none existed): `investigations/abacus_cube_truth.py` -- public A-subsample particles (field + halo rv_A,
  68 files, 110 s on 12 CPU workers), REAL space, CIC on the model's own nodes over the cube, two alternate-particle halves.
  sigma 3.28, skew +30.5, max 916, r(h1, h2) 0.9988 (`$PSCRATCH/hyppm_runs/abacus_lrg_cube_map/truth_cube_z0.200_n256.npz`).
  Scoring scripts take it with `TD_TRUTH` (same node averaging as the model).
* **Calibrations.** HEFT: driver biasscan at the true ICs on THIS footprint, k_max 0.2, plain: c = (1.383, 0.189, -0.186, 0.017,
  -2.456), **f_s 0.90 (0.85-0.94)**, sigma_1 4.17, gbar 0.992 -- c as on the whole cube (7.41: 1.41, 0.23, -0.18, -0.05, -1.50) but
  f_s 0.90 vs 0.41 (the small box again?, not diagnosed). **S3: no calibration existed for this sample, and it DEGENERATES.** The
  driver's true-IC theta fit (`LA_DIAG=calib`) ran away (l_m -> +24..39, b0 -> +20: all weight on O_1 matter, all satellites). The
  ESTABLISHED recipe (new `AL_SAMPLE=bgsany` branch of `abacus_lrg_tracer_calib.py`: z = 0.2, n = 4e-3, the same HOD generator;
  6 small boxes, sigma_8 ratio 1.01-1.02, skew ~+27; then the monotone `snapshot_tracer_fit.py`, fsat0 0.30, c0_mat 0.1) ends ON
  ITS BOUNDS: theta = (-2.378, 0, 5, -3.587, 6) -- **O_1 (plain redshift-space matter) share 0.88**, the hats 12% and all satellites
  (f_sat 0.99), held-out P_err/P_shot 1.24 (`results/tracer_calib_abacus_bgsany_z0p2_monotone.json`). The collapse ladder (levels
  4-13 at dx 1.953) does not resolve log M ~ 12.1 hosts; for this sample "S3" is ~ matter + a smeared satellite term. theta -> c on
  this geometry by the driver's own map at the true ICs (new opt-in `SN_THETA_HOLD` in `stoch`), gbar = Ntot 0.934.
* **True-IC amplitude** C: HEFT 0.96 / 1.04 / 1.02 / 1.01 / 1.02 / 1.00 / 0.96, S3 0.98 / 1.05 / 1.01 / 0.98 / 0.93 / 0.86 / 0.76 at
  k = 0.04-0.35. Model error dominates the shot noise for both (s ~ 2, 4.7-5.6 in the lowest shell).
* **MAPs** (7.47 config, 64 iterations, ~29 min each): kurtosis +0.01 both, A outside 0.96-1.03, A inside 0.80-1.15 (HEFT) /
  0.73-1.10 (S3). HEFT galaxies negative in 25.5% of cells (LRG run 61%).
* **Inside the footprint (erode 10), evolved matter vs the z = 0.2 Abacus truth:**

| k | 0.039 | 0.061 | 0.087 | 0.12 | 0.17 | 0.22 | 0.27 | 0.35 | 0.45 | 0.57 |
|---|---|---|---|---|---|---|---|---|---|---|
| r(S3 MAP, truth) | 0.60 | 0.79 | 0.71 | 0.83 | 0.80 | 0.74 | 0.69 | 0.59 | 0.44 | 0.35 |
| r(HEFT MAP, truth) | 0.43 | 0.70 | 0.68 | 0.82 | 0.79 | 0.72 | 0.67 | 0.57 | 0.44 | 0.38 |
| r(true-IC forward, truth) | 0.99 | 0.99 | 0.98 | 0.97 | 0.95 | 0.93 | 0.90 | 0.85 | 0.76 | 0.64 |
| **r(S3 MAP, HEFT MAP)** | 0.82 | 0.93 | 0.91 | 0.96 | 0.94 | 0.93 | 0.90 | 0.89 | 0.83 | 0.79 |
| **P(HEFT - S3) / P_truth** | 0.55 | 0.21 | 0.25 | 0.07 | 0.10 | 0.11 | 0.14 | 0.15 | 0.20 | 0.21 |
| P_err / P_truth, S3 / HEFT | 0.71 / 1.50 | 0.39 / 0.70 | 0.62 / 0.82 | 0.33 / 0.36 | 0.38 / 0.39 | 0.47 / 0.51 | 0.54 / 0.59 | 0.70 / 0.74 | 0.89 / 0.93 | 1.00 / 0.99 |
| A, S3 / HEFT | 0.84 / 1.25 | 0.90 / 1.14 | 1.07 / 1.22 | 0.96 / 0.99 | 0.90 / 0.94 | 0.84 / 0.89 | 0.82 / 0.87 | 0.78 / 0.83 | 0.74 / 0.78 | 0.69 / 0.73 |

  Real space 7.8 Mpc/h: r(S3, HEFT) 0.988, with truth 0.948 / 0.949. ICs: r(S3, HEFT) 0.83 at 0.04, 0.93-0.97 at 0.06-0.35.
* **Reading (SUPERSEDED IN PART by 7.49: the k < 0.1 HEFT inflation in (2) was the Gauss-Hermite FoG kernel).** (1) Denser data -> both MAPs better at k >= 0.1 (r 0.80 at 0.17 vs 0.63-0.68 for the LRGs; real space 0.95 vs
  0.84-0.88), and the two tracers agree as well there as before (difference power 7-15% of the truth at k = 0.1-0.35, 4-5x below
  either MAP's error). (2) **At k < 0.1 they now DIFFER, and HEFT is the worse one**: its large-scale matter is INFLATED (A 1.14-1.25
  at k = 0.04-0.09, error power 0.7-1.5 vs S3's 0.4-0.7, r 0.43 vs 0.60 at 0.04) -- the 7.22 IC-inflation pattern, now with
  HEFT oracle-calibrated, C ~ 1 at the true ICs and the same s(k) machinery as S3; few modes (k < 0.1 in a 250 Mpc/h footprint) and
  one realisation each, not diagnosed. Candidate: HEFT's signed weights / the f_s 0.90 FoG smearing letting the large modes absorb
  small-scale residual (S3 here is ~ positive matter). (3) The tracer comparison is not "HEFT vs a halo model" for this sample: the
  established S3 calibration reduces the collapse tracer to ~88% matter at n = 4e-3 and dx 1.953.
* Figures: `figures/snapshot_tracer_fields_tcmpb_s3_vs_tcmpb_heft.png` (unsmoothed DM / galaxies / true-IC row, z = 0.2 truth
  slab from the new CIC truth), `figures/snapshot_tracer_diff_tcmpb_s3_vs_tcmpb_heft{,_erode10}.png (data: results/snapshot_tracer_diff_tcmpb_s3_vs_tcmpb_heft{,_erode10}.json)`.

### 7.49 (2026-10-22) The mosaic's FoG kernel was TRIPLE-IMAGING (3-node Gauss-Hermite); exact stencil added; 7.48 redone

User, off the 7.48 unsmoothed slices: "Once again the HEFT FoG tracer density has triple images of the no FoG field, not a
continuous blur along LOS. This is categorically wrong." Correct. **The production mosaic (`lightcone_hmc_mosaic.make_lc_chunk`)
deposits every FoG (HEFT f_s part, S3 satellite channels) with a 3-node Gauss-Hermite kernel -- nodes 0, +-sqrt(3) sigma, weights
2/3, 1/6, 1/6** -- the very kernel LADDER_RESULTS sec 11 retired from the periodic pipeline for triple imaging (PAINT_SPEED P4 is its
gate). Exact through the 5th moment, so every P(k) / moment gate passes it; in real space it is three delta functions. At this
run's HEFT sigma ~ 4.2-4.6 Mpc/h (x the epoch factor) the side images sit ~4 cells out.

* **Measured** (`investigations/fog_imaging_check.py`: LOS autocorrelation of the galaxy field in the footprint, which a moment
  statistic cannot replace): GH HEFT true-IC xi_par = 1, .735, .443, **.406, .460**, .340 ... -- a secondary peak at lag 4 cells =
  sqrt(3) sigma (the MAP the same: .388 -> .446); transverse and matter monotone. Exact kernel: 1, .958, .859, .727, .581, .440 ...
  monotone (MAP: 1, .956, .851, .713 ...). S3 here is monotone either way (satellites ~12% of its weight).
* **Fix** (opt-in, `LH_FOG_KERNEL=exact`; default `gh` stays byte-identical for queued runs): `fog_taps` / `fog_dep` in
  `make_lc_chunk` -- the established `hyppm.paint.deposit_los_gauss_exact` construction along the particle's LOS r-hat: taps at
  FIXED offsets j dx, j = -LH_FOG_NCELLS..+LH_FOG_NCELLS (default 10, +-19.5 Mpc/h), weights the cell-integrated Gaussian mass at
  sigma' = sqrt(sigma^2 - dx^2/12) (floor dx/sqrt(48)), renormalised. Wired into the HEFT forward (`heft_sat`, `heft_sat5`; its
  adjoint is autodiff through them), the S3 forward (`paint_s3`, `level_split`) and S3's hand-written adjoint (`paint_vjp_split`:
  sigma now enters the tap WEIGHTS; the epoch-factor cotangent uses dK/dsigma by forward mode). Flat-sky (snapshot) r-hat = an axis:
  then it IS deposit_los_gauss_exact. Gates (driver LA_CHECK, snapshot 2x2x2 BGS_ANY-like, exact kernel): HEFT IC gradient 3.7e-3 ->
  2.9e-3 (h 0.01 -> 0.003), d/dsigma_1 4.3e-4, d/df_s 1.5e-5; S3 (satellites on) 4.7e-3 -> 1.2e-3. Cost: 2 x 10 + 1 = 21 deposits per
  FoG term instead of 3 (the 64-iteration MAP: ~45 vs ~29 min on 2 x A100-40).
* **Recalibration with the exact kernel** (HEFT biasscan, true ICs, this footprint, k_max 0.2): c = (1.381, 0.187, -0.186, 0.019,
  -2.565), **f_s 0.90 (0.85-0.94) unchanged**, sigma_1 4.17 -> 4.57. The high f_s is real for this sample / geometry, not the GH
  artefact. True-IC C now 0.96-1.04 to k = 0.35. S3 (theta held): unchanged within 1e-3.
* **The 7.48 comparison redone with the exact kernel** (tags `tcmpx_{heft,s3}`; health: kurtosis 0.00, A outside 0.96-1.02, A inside
  0.85-1.16 / 0.86-1.11 -- the dips below 0.8 are gone), inside the footprint (erode 10):

| k | 0.039 | 0.061 | 0.087 | 0.12 | 0.17 | 0.22 | 0.27 | 0.35 | 0.45 | 0.57 |
|---|---|---|---|---|---|---|---|---|---|---|
| r(S3 MAP, truth) | 0.62 | 0.80 | 0.71 | 0.82 | 0.79 | 0.74 | 0.69 | 0.59 | 0.44 | 0.35 |
| r(HEFT MAP, truth) | 0.59 | 0.78 | 0.72 | 0.83 | 0.80 | 0.72 | 0.67 | 0.54 | 0.40 | 0.31 |
| **r(S3 MAP, HEFT MAP)** | 0.99 | 0.99 | 0.99 | 0.99 | 0.97 | 0.96 | 0.94 | 0.91 | 0.87 | 0.83 |
| **P(HEFT - S3) / P_truth** | 0.021 | 0.017 | 0.024 | 0.027 | 0.046 | 0.062 | 0.082 | 0.11 | 0.14 | 0.17 |
| P_err / P_truth, S3 / HEFT | 0.67 / 0.73 | 0.37 / 0.41 | 0.62 / 0.61 | 0.34 / 0.33 | 0.38 / 0.38 | 0.46 / 0.50 | 0.54 / 0.59 | 0.68 / 0.77 | 0.91 / 0.97 | 1.01 / 1.05 |
| A, S3 / HEFT | 0.86 / 0.88 | 0.88 / 0.94 | 1.06 / 1.07 | 0.95 / 0.97 | 0.90 / 0.93 | 0.84 / 0.87 | 0.82 / 0.85 | 0.78 / 0.80 | 0.75 / 0.75 | 0.71 / 0.69 |

  Real space 7.8 Mpc/h: r(S3, HEFT) 0.989, with truth 0.949 / 0.946. ICs: r(S3, HEFT) 0.94-0.99 at every k. HEFT galaxies negative in
  20% of cells.
* **CORRECTION to 7.48's reading (2): HEFT's low-k matter inflation (A 1.14-1.25 at k < 0.1, r 0.43 vs 0.60) WAS THE GH KERNEL**,
  not HEFT: with the exact kernel A = 0.88 / 0.94 / 1.07 and the two MAPs agree at k < 0.1 to 2% in power (was 21-55%). A three-image
  kernel puts power at the image spacing that only the large-scale modes can trade against. With a correct kernel the two tracers
  give the SAME matter MAP to r >= 0.97 below k = 0.2, with difference power 8-32x below either MAP's error there; above k ~ 0.3 S3
  is slightly closer to the truth (0.59 vs 0.54 at 0.35). 7.47 (LRG) is unaffected: HEFT f_s = 0 and S3 had no satellites.
* **Exposure (not changed, flagged):** every run with `LH_TRACER=heft` and LH_HEFT_FS > 0, or S3 with satellite weight, used the GH
  kernel -- incl. the DESI BGS_ANY HEFT launchers (`slurm/lc_map_bgsany_2x2x1*`: f_s 0.25, sigma_1 4 -> images ~4 cells out) and
  the bench / stress launchers; the abacus small-box calibrations' own deposits (`hyppm/tracer/heft_local.GH`, the S3 small-box
  path) also still use GH -- S3's bgsany small-box fit above was made with it. Recommended: make `exact` the default for NEW run
  directories, pinned per run in `pm_order.json` like `lr` / `ghost`, and redo the FoG calibrations on it.
* Figures `figures/snapshot_tracer_fields_tcmpx_s3_vs_tcmpx_heft.png`, `figures/snapshot_tracer_diff_tcmpx_s3_vs_tcmpx_heft_erode10.png (data: results/snapshot_tracer_diff_tcmpx_s3_vs_tcmpx_heft_erode10.json)`,
  `results/fog_imaging_check.json`; logs `results/*tcmpx*`.

### 7.50 (2026-10-23) The bias scan with c_1 held at 1 (literature convention)

User: "retry the bias-scan with the first term held constant at 1, as is more typical in the literature". The 7.43 fine scan exactly
(21 k_max 0.03-0.8, true ICs, the same three samples, TSC + one CIC LRG; `slurm/heft_kmax_c1fix.sh`, tags `hbs7_*_c1`) with:
`LA_SCAN_C1FIX=1` (new in `lightcone_map_sharded.py`: c_1 held, c_delta .. c_lap profiled; the full quadratic at the constrained
optimum; conditional errors), the MEAN-SUBTRACTED basis (`LH_HEFT_ORTHO=heft_meansub_constants_abacus.json`, so only O_1 carries the
mean) and the data normalised to mean 1 (`LA_GBAR_FIX=1`, Poisson noise weights): the model is delta_g = (O_1 - 1) + b_delta delta +
b_d2 (d^2 - <d^2>) + b_s2 (s^2 - <s^2>) + b_lap lap delta. Forward stamp: split force, periodic local box, lptbc (7.43: split,
periodic, global -- ~1e-4 in power, far below these errors). **Repair first:** the other session's convf port changed
`make_lc_chunk`'s forward-scan return to `(x, pi, st, FL) if CONVF else (x, pi, st)`; `snapshot_overrides` replacement #1 updated (all
overrides install; snapshot gradient gate under the now-default convf on the open tile: 8.8e-3 -> 5.4e-4 at h 0.01 -> 0.003).

k_max 0.2 (TSC), c_1 = 1 vs the 7.43 free fit converted (c_1' = c_1 + D^2 (c_d2 <d^2> + c_s2 <s^2>), every c / c_1';
`investigations/heft_bias_c1fix_compare.py`, `results/heft_bias_c1fix_vs_free.json`):

| sample | c_delta | c_d2 | c_s2 | c_lap | f_s / sigma_1 |
|---|---|---|---|---|---|
| LRG, c_1 = 1 | 1.056 +- 0.014 | 0.208 +- 0.017 | -0.144 +- 0.043 | -3.35 +- 0.47 | (no FoG: 2 dlik 0.2) |
| LRG, free / c_1' (1.222) | 1.072 | 0.208 | -0.131 | -3.39 | 0 |
| satellite-rich, c_1 = 1 | 1.408 +- 0.015 | 0.766 +- 0.018 | -0.187 +- 0.045 | -2.60 +- 0.51 | 0.49 / 4.57 |
| satellite-rich, free / c_1' (1.187) | 1.502 | 0.786 | -0.122 | -2.84 | 0.49 / 4.5 |
| BGS_ANY-like, c_1 = 1 | 0.245 +- 0.003 | -0.187 +- 0.004 | -0.026 +- 0.009 | -1.78 +- 0.11 | 0.48 / 2.80 |
| BGS_ANY-like, free / c_1' (1.008) | 0.224 | -0.181 | -0.049 | -1.71 | 0.49 / 3.0 |

* **The running with k_max is not an artefact of a free c_1**: with c_1 held, c_d2, c_s2 and c_lap run exactly as before (LRG c_d2
  minimum 0.19 at k_max 0.1 -> 0.35 at 0.8; c_s2 peak -0.13 at 0.15-0.2 -> -0.55 at 0.8), f_s and sigma_1 unchanged. What moves:
  c_1's own extremum at 0.2 (7.43) is gone, and **c_delta now PLATEAUS** above k_max ~0.25-0.3 for LRG (TSC 1.072-1.077 over
  0.3-0.6; CIC keeps rising to 1.13) and BGS_ANY-like (0.245-0.247 over 0.2-0.5); satellite-rich c_delta 1.40-1.43 over 0.1-0.45.
* **Holding c_1 is a reparametrisation for LRG, not for the satellite-rich and BGS_ANY-like samples**: LRG agrees with the converted
  free fit to ~1 sigma; satellite-rich c_delta is 0.09 (6 sigma) lower and c_s2 0.07 lower; BGS_ANY-like c_delta 0.02 (6 sigma)
  higher. In those two the free c_1 (raw ~0 / 1.40) absorbed part of the mean-density / FoG-weight normalisation, which fixing the
  "1" operator's amplitude now forces into c_delta. Use the c_1 = 1 numbers for literature comparisons.
* Figures `figures/heft_bias_kmax_c1fix.png` (the scan, 7.43 layout), `figures/heft_bias_c1fix_vs_free.png` (vs the converted free
  fit); data `results/heft_biasscan_hbs7_*_c1.json`.

### 7.51 (2026-10-30) Chen & Aviles arXiv:2609.35757 ("Can Fingers of God be Resummed?") tested at the field level on the cached Abacus boxes

User: read the paper, "run the two cheap tests on the cached boxes. consider changing the kernel and stochastic shape". The paper:
the redshift-space galaxy field is the real-space field times a single-particle characteristic function W(lambda | x), lambda = k_par;
the common damping templates are its mean-field limit; for an HOD the mean field is W = 1 - f_sat + f_sat W_s (our 7.20 mixture) and,
with the satellite velocity variance S = sigma_u^2 Gamma-distributed over host mass, W_p = (1 + lambda^2 sigma_eff^2 / 2p)^(-p),
p = f_sat / (R_s - f_sat), R_s ~ 2 (a Gaussian matched at leading order is "a much worse fit" to the DESI LRG HOD); the environmental
dependence of W makes every bias coefficient a free function of lambda (the leading term: operator-dependent damping); the stochastic
power acquires an anisotropic term a01 (k mu)^2 / nbar, positive for sub-Poisson (exclusion-dominated) samples. The paper is theory
plus halo model and asks for field-level measurements. Harness `investigations/abacus_fog_wp.py` = the 7.20 protocol (cached 7.5
boxes, 5 HEFT operators x one LOS kernel in Fourier, plane-parallel; kernel + coefficients fit on the 5 train boxes at k <= 0.4,
scored on the 4 test boxes, shell sums pooled first). The kernel depends on k_par only, which takes 129 values on the rfft grid, so the
train Grams are binned once and every kernel family is fit by grid + Nelder-Mead in seconds. CPU only (the node's GPUs carried four
production Omega_m chains). Records `results/abacus_fog_wp.{json,out}`, figures `figures/abacus_fog_wp_{kernels,aniso}.png`.

**Test 1 -- the kernel shape, satellite-rich target (HOD f_sat 0.285):**

| kernel | parameters (fit) | train chi^2 / no-FoG | test P_err/P_shot at k 0.1-0.15 / 0.2-0.25 / 0.3-0.4 / 0.6-0.8 |
|---|---|---|---|
| none (HEFT) | -- | 1.00000 | 0.671 / 0.713 / 0.741 / 0.778 |
| Gaussian mixture (7.20) | f_s **0.286**, sigma 8.69 | 0.96552 | 0.660 / 0.694 / 0.712 / 0.757 |
| W_p (paper Eq. 45) | sigma_eff 5.90, p 0.135 | 0.96570 | 0.659 / 0.694 / 0.712 / 0.762 |
| W_p, p = f_sat/(2 - f_sat) = **0.166** held | sigma_eff 5.19 | 0.96585 | 0.659 / 0.694 / 0.712 / 0.764 |
| central + Gamma satellites | f_s 0.305, sigma_s 8.81, p_s 3.7 | 0.96550 | 0.660 / 0.694 / 0.712 / 0.758 |
| per-operator damping (10 coefficients, one sigma_s 8.71) | damped fraction O_1 -0.38, O_delta +0.53, O_delta2 +0.50, O_s2 -0.24, O_lap +0.34 | 0.96077 | 0.659 / 0.691 / 0.708 / 0.759 |

* **The kernel SHAPE is invisible to the field-level fit**: four families within 4e-4 of each other in train chi^2 and identical on
  the test boxes to the third digit at every k, r(k) identical. The paper's "much worse" Gaussian is the leading-order moment-matched
  one; with sigma free, a Gaussian mixture reproduces the Gamma-mixture's effect over k_par <= 0.4, and is marginally better at
  k = 0.6-0.8. The 3-parameter family itself picks nearly Gaussian satellites (p_s 3.7).
* **Both parametrisations recover the HOD's physics**: the mixture's f_s = 0.286 vs the HOD's 0.285; W_p's free p = 0.135 vs the
  paper's HOD estimate 0.166, and HOLDING p at that estimate costs 1.5e-4 in chi^2 -- a one-parameter kernel as good as the
  two-parameter ones. That is the one place W_p is attractive: it removes the (f_s, sigma) degeneracy direction that ran to f_s = 0.90
  on the BGS_ANY-like small box (7.49).
* Central-dominated target (f_sat 0.072): FoG buys 6e-4 of chi^2, every fit runs to a vanishing kernel (f_s 0.04 at sigma 18); as in
  7.20, nothing to model at k <= 0.4.
* **The paper's leading response term (per-operator damping) is worth 0.5% of chi^2 on the satellite-rich target** (vs 3.5% for the
  mean-field kernel), 14% of the FoG gain, for 5 more linear coefficients; the delta and delta^2 channels come out damped MORE than the
  constant channel (the paper's sign: overdensities host hotter haloes), but the constant channel's negative fraction shows the 10
  coefficients are partly degenerate (O_1 vs O_delta), so this is not a clean measurement of W_delta.

**Test 2 -- anisotropy of the residual, P_err(k, mu) / P_shot on the test boxes, fit over k <= 0.4 as 1 + b0 + b2 k^2 + a01 (k mu)^2:**

| target | model | a01 (pooled +- box scatter / 2) | per box | mu^2 slope per shell, k 0.1-0.15 / 0.2-0.25 / 0.3-0.4 |
|---|---|---|---|---|
| sat | HEFT, no FoG | **+0.67 +- 0.04** | +0.71 +0.65 +0.75 +0.58 | +0.045 / +0.095 / +0.071 |
| sat | Gaussian mixture | **+0.48 +- 0.06** | +0.60 +0.37 +0.58 +0.37 | +0.075 / +0.085 / +0.047 |
| sat | W_p / W_p(p_hod) / Gamma mixture | +0.49 / +0.49 / +0.48 | same | same |
| sat | per-operator damping | **+0.45 +- 0.07** | +0.57 +0.34 +0.55 +0.34 | |
| bgs | all models | -0.13 to -0.15 +- 0.06 | -0.03..-0.05, -0.22..-0.25 | +0.07 / +0.02 / -0.03 (sign changes with k) |

* **The satellite-rich residual IS anisotropic, positively, in every box and every k shell from 0.1 to 0.4** (P_err/P_shot 0.65 at
  mu ~ 0 rising to 0.72-0.79 at mu ~ 0.9 in the 0.25-0.4 shells). The mean-field kernel removes a third of it (0.67 -> 0.48: the
  deterministic part); every kernel shape and the per-operator damping leave the rest (+0.45-0.49). This is the paper's a01 > 0, as
  predicted for a sub-Poisson sample (P_err/P_shot 0.65-0.7 here), and it is stochastic as far as this basis can tell. Size: +7% of
  P_shot at k = 0.3, mu = 1, +12% at k = 0.4 (10-18% of the measured sub-Poisson floor).
* The central-dominated residual has no usable anisotropy (slopes +-0.03 on 0.63 that change sign with k; the global a01 is set by the
  k 0.3-0.4 shells). The paper's exclusion argument predicts positive here too; not seen at this precision.

**Decision (user asked to consider changing the kernel and the stochastic shape):**
1. **Kernel: keep the Gaussian mixture** in production. Nothing at the field level distinguishes the shapes to k = 0.8, the mixture's
   f_s is an interpretable satellite fraction, and the exact-tap deposit already carries it. Offer `W_p` with `p = f_sat / (2 - f_sat)`
   held as the fallback for samples where (f_s, sigma_1) is degenerate (7.49's f_s = 0.90): one parameter, same accuracy.
2. **Stochastic shape: ADD the anisotropic term for satellite-rich samples**, var_k = P_shot (1 + s(k) + a01 (k mu)^2) with a01 ~ +0.5
   measured as here (the `LA_DIAG=stoch` diagnostic gains mu bins; `LA_STOCH_NOISE` rows gain `a01`); a01 = 0 for central-dominated
   samples. Exact in the flat-sky snapshot driver (LOS = an axis); on the lightcone the LOS is radial and the sharded likelihood has no
   global mu, so there only the isotropic average (a01 k^2 / 3, already inside s(k)) is representable -- state this when quoting a
   lightcone result. Not built yet.
3. The paper's expanded basis buys ~0.5% of chi^2 at the field level on this forward at k <= 0.4: the residual floor (0.63-0.7 of
   Poisson) is not FoG. Where its content matters for us is item 2 and the per-particle direction already under discussion (a width per
   particle from its host's mass and environment makes the "free functions of lambda" the forward's own output).

### 7.52 (2026-10-30) HEFT in the EVOLVED Lagrangian deformation tensor: out of sample on 9 Abacus boxes

User: "expand HEFT to higher order in the non-LPT evolved Lagrangian displacement?" -- then "try the simple test here on this
node". The idea: HEFT's operators are polynomials of the LINEAR field on the Lagrangian grid; the forward already produces the
evolved displacement psi(q), so build the same operators (and the collapse-sensitive invariants the linear field cannot express)
from F = d psi / d q of the N-body state instead, and let the fit decide. Nesting: at linear order F_ij = -d_i d_j phi_L, so the
ZA arm reproduces `heft_operators.build_operators` to 1e-14 (checked on a synthetic field; its vorticity is 2e-31). Harness
`investigations/abacus_evolved_ops.py` (stages `build PH` / `ops PH` / `fit TRAIN TEST`, the 7.5 protocol of
`abacus_tracer_validation.py`: AbacusSummit small boxes, 256^3 at dx 1.953, z = 0.2, ZA ICs, `run_no_split_at_s` s = 8, redshift
space along z, CompaSO HOD targets T_bgs (f_sat 0.07) and T_sat (0.285), coefficients fit on ph3000/3002/3004/3007/3011 at
k <= 0.4 with uniform per-mode weight, scored on ph3001/3003/3005/3009, shell sums pooled first). ONE functional `ops_from_psi`
builds both arms: arm L from psi_ZA x D(z) (= HEFT), arm E from the evolved psi; F_ij = d_j psi_i spectrally on the Lagrangian grid
after a filter (lam = sharp-k at k_Nyq/2; g2/g4/g6 = Gaussian R = 2/4/6 Mpc/h), D = -sym F, the 5 HEFT operators (1, tr D, (tr D)^2,
(2/3) I1^2 - 2 I2, laplacian) plus four extras for arm E: I3(F), |antisym F|^2 (Lagrangian vorticity), s3 = the archived
`deformation.py` 3-axis collapse indicator sig(-I1(A)/0.3) sig(I2(A)/0.3) sig(-det A/0.3) on A = I + F (= all three eigenvalues of
A negative: the mass element has turned inside-out along every axis), and mu = 1/sqrt(J^2 + 0.1^2); all mean-subtracted,
deposited at s = 8. CPU only (four production Omega_m chains held the node's GPUs): builds 4950 s on 32 cores / 7100-9700 s at 12
cores x 8 in parallel, ops 80-120 s per box, the 47-model fit on 9 boxes 4 min. State on scratch
(`$PSCRATCH/hyppm_runs/abacus_evolved_ops/ph*_{state,ops}.npz`, 0.9 + 3.3 GB per box), records
`results/abacus_tracer_val_evolved.json`, logs `results/abacus_evolved_ops_{build,ops}_ph*.out`, `_fit_oos.out`, figure
`figures/abacus_evolved_ops_evolved.png` (`abacus_evolved_ops_plot.py _evolved lam`; `_g2.png` for the R = 2 filter; the
one-box in-sample run of the afternoon is `_insample3001`). Every box passes the absolute checks (sigma_8 of delta_L 1.01-1.03 x
the band-limited expectation; evolved skew +26.6..+28.3 vs the cosmology floor 2.2); 15% of the Lagrangian volume has J < 0 at
the lattice scale, 0.57% is s3-collapsed.

**P_err / P_shot on the 4 test boxes (filter lam), shells 0.1-0.15 / 0.2-0.25 / 0.3-0.4 / 0.6-0.8, then the 0.1-0.4 band relative
to HEFT (+- scatter over the 4 boxes) and to the production SC tracer; r at 0.1-0.15 / 0.2-0.25 / 0.3-0.4:**

| target | model (parameters) | P_err/P_shot | band / HEFT | band / SC | r |
|---|---|---|---|---|---|
| bgs | HEFT (5) | 0.63 / 0.63 / 0.63 / 0.67 | 1.000 | 1.107 | 0.939 / 0.882 / 0.816 |
| bgs | SC fixed, production (1) | 0.57 / 0.57 / 0.57 / 0.63 | | 1.000 | 0.945 / 0.895 / 0.836 |
| bgs | S3 ladder, own FoG (7) | 0.50 / 0.50 / 0.51 / 0.58 | | 0.890 | 0.952 / 0.907 / 0.854 |
| bgs | EVOLVED 5 (5) | 0.63 / 0.62 / 0.61 / 0.68 | 0.985 +- 0.002 | 1.090 | 0.939 / 0.884 / 0.820 |
| bgs | **HEFT + s3 (6)** | **0.48 / 0.50 / 0.52 / 0.62** | **0.821 +- 0.004** | 0.909 | **0.954 / 0.907 / 0.849** |
| bgs | HEFT + om2 (6) | 0.54 / 0.55 / 0.57 / 0.65 | 0.889 +- 0.002 | 0.984 | 0.949 / 0.898 / 0.836 |
| bgs | HEFT + I3 (6) | 0.63 / 0.61 / 0.60 / 0.66 | 0.959 | 1.062 | 0.939 / 0.887 / 0.826 |
| bgs | HEFT + mu (6) | 0.63 / 0.62 / 0.62 / 0.66 | 0.985 | 1.091 | 0.940 / 0.884 / 0.819 |
| bgs | HEFT + s3 + mu (7) | 0.48 / 0.50 / 0.52 / 0.62 | 0.814 | 0.901 | 0.954 / 0.908 / 0.850 |
| bgs | HEFT + 4 extras (9) | 0.48 / 0.49 / 0.51 / 0.61 | 0.801 +- 0.004 | 0.887 | 0.954 / 0.909 / 0.853 |
| bgs | EVOLVED 5 + 4 extras (9) | 0.48 / 0.50 / 0.52 / 0.62 | 0.815 | 0.903 | 0.954 / 0.908 / 0.850 |
| bgs | HEFT + evolved delta, s2 + 4 (11) | 0.48 / 0.49 / 0.51 / 0.60 | 0.800 | 0.885 | 0.954 / 0.909 / 0.854 |
| sat | HEFT (5) | 0.67 / 0.71 / 0.74 / 0.78 | 1.000 | 1.104 | 0.953 / 0.899 / 0.828 |
| sat | SC fixed, production (1) | 0.69 / 0.66 / 0.66 / 0.70 | | 1.000 | 0.952 / 0.908 / 0.849 |
| sat | S3 ladder, own FoG (7) | 0.62 / 0.62 / 0.64 / 0.70 | | 0.957 | 0.956 / 0.912 / 0.854 |
| sat | EVOLVED 5 (5) | 0.72 / 0.73 / 0.75 / 0.78 | 1.016 | 1.122 | 0.950 / 0.896 / 0.826 |
| sat | HEFT + s3 (6) | 0.67 / 0.68 / 0.71 / 0.76 | 0.960 +- 0.002 | 1.060 | 0.954 / 0.903 / 0.836 |
| sat | HEFT + om2 (6) | 0.68 / 0.69 / 0.72 / 0.78 | 0.973 | 1.074 | 0.954 / 0.903 / 0.833 |
| sat | HEFT + s3 + mu (7) | 0.66 / 0.67 / 0.70 / 0.76 | 0.944 | 1.042 | 0.954 / 0.905 / 0.839 |
| sat | HEFT + 4 extras (9) | 0.66 / 0.67 / 0.69 / 0.75 | 0.936 +- 0.002 | 1.033 | 0.954 / 0.906 / 0.841 |
| sat | EVOLVED 5 + 4 extras (9) | 0.65 / 0.66 / 0.68 / 0.75 | 0.926 | 1.022 | 0.955 / 0.907 / 0.842 |

* **One operator does the work, and it is the 3-axis collapse indicator of the evolved deformation tensor at the lattice scale.**
  On the central-dominated target HEFT + s3 removes 18% of HEFT's residual power over k = 0.1-0.4 (0.821 +- 0.004 over the test
  boxes), with r 0.882 -> 0.907 at k = 0.2-0.25: within 2% of the S3 collapse ladder's residual (0.909 vs 0.890 of the SC tracer)
  at a sixth of its parameters' machinery (one more linear operator, no barrier, no per-population split, no FoG), and BETTER than
  the ladder below k = 0.075 (0.48-0.51 vs 0.51-0.56). The in-sample one-box numbers of the afternoon (0.49 / 0.52 / 0.53) are
  reproduced out of sample to the second digit. The fitted coefficient is negative (c_s3 = -37 on an operator of mean 0.0057): the
  fit SUBTRACTS weight from Lagrangian volume that has collapsed along all three axes, which the delta_L polynomials paint in
  proportion to mass -- the point-vs-object correction of 49.4 (one central per collapsed region, not one per mass element),
  found by the data in a single linear channel.
* **Which invariant matters is a clean ranking**: s3 alone 0.821, vorticity alone 0.889 (half the gain; it is a smoother proxy
  for the same shell-crossed regions), I3 0.959, 1/|J| 0.985 (nothing); s3 + mu 0.814, all four 0.801 -- the three others add 2% on
  top of s3. Replacing the linear base by the evolved one once the extras are in changes nothing (0.815 vs 0.801; the 11-parameter
  union 0.800): the information is in the collapse indicator, not in evolved versions of delta and s^2.
* **The evolved 5 alone are NOT a better HEFT**: 0.985 of HEFT over the band but WORSE at k < 0.1 (0.81 / 0.74 vs 0.71 / 0.67 in
  the two lowest shells on bgs; 1.30 / 1.03 vs 0.93 / 0.80 on sat) and only level at k >= 0.2. As anticipated in the design
  discussion, the invariants of the unsmoothed evolved F are dominated by the 15% of shell-crossed volume, and the tr D channel
  loses its clean linear-bias content. The change of variable is a resummation of the collapse physics, not a replacement for the
  linear basis.
* **Filter: finest is best.** bgs HEFT + s3 at 0.2-0.25: lam 0.50, g2 0.53, g4 0.58, g6 0.62 (= HEFT). The indicator has to be
  evaluated at the lattice scale (2 dx sharp-k); smoothing psi over 4-6 Mpc/h before differencing erases the collapsed regions that
  carry the signal. (g2 figure: `_g2.png`.)
* **Satellite-rich target: 4-7% at k >= 0.2, nothing at k < 0.1, and the ladder stays ahead.** HEFT + s3 0.960 of HEFT over the
  band, all four 0.936; but 1.05 / 0.86 vs 0.93 / 0.80 in the two lowest shells, because the uniform per-mode weight lets the fit
  trade a handful of low-k modes for the many at 0.2-0.4 (the same weighting artefact as the in-sample run). The S3 ladder's
  margin here (0.957 vs 1.060 of SC) is its own FoG and its cen/sat split -- neither is in any HEFT-type model of this test (no FoG
  anywhere in 7.52), so the comparison on sat is not like for like.

**What this means for the production tracer (not built):** s3 of the evolved deformation tensor is the first single operator
found that closes most of the HEFT-vs-ladder gap on a central-dominated sample at k <= 0.4, and it is cheap in the lightcone
forward: F = d psi / d q needs the final-state displacement in Lagrangian order (the chunk has it), a local stencil gradient on the
Lagrangian grid (no FFT; chunk-local), the three invariants of a 3 x 3 matrix per particle and three sigmoids, deposited as one
more HEFT channel through the existing painting path; the gradient flows through the N-body by the existing adjoint. What is NOT
known: its value on the production forward (the convf mosaic at 1x mesh, 12 steps from a = 0.1, with FoG), where the collapsed
fraction and its shape will differ from this 8-substep run_no_split test; whether the negative coefficient stays stable under
sampling (an operator of mean 0.006 with coefficient -37 is a lever for prior arbitrage if the forward's collapsed fraction drifts
with sigma_8 or Omega_m -- it must be re-run in the biasscan protocol of 7.40 with c_1 held, and bounded); and the sat-target
low-k cost, which a band-balanced weight would remove. The next test is the biasscan rerun on the production forward with the s3
channel added to `heft_local`, HEFT + FoG + s3 against HEFT + FoG, k_max 0.2 and 0.4, both targets.

### 7.53 (2026-10-31) FoG width as a function of halo mass: what the satellites have, what the three models give them, and a density-conditioned per-particle width at the LPT level

User: "what if we merely want to make the FoG kernel better conditioned on the density? Is this something we can achieve through
the addition of one or two parameters at the LPT level?" then "show me samples at the field level of how this would be different
from our current HEFT and compare to S3, I want to see how FoG width is a function of halo mass". Harness
`investigations/abacus_fog_mass.py` (stages `halos`, `scan`, `figs`; CPU, ph3001, the particle state cached by 7.52's `build`;
records `results/abacus_fog_mass*.json` (a main pass and three tagged passes, merged at figure time), logs
`results/abacus_fog_mass_{halos,scan*}.out`, fields `$PSCRATCH/hyppm_runs/abacus_fog_mass/`, figures
`figures/abacus_fog_mass_width.png` (width vs mass, proxies vs mass, the model ranking) and `figures/abacus_fog_mass_slices.png`
(target / HEFT no FoG / HEFT + mixture / HEFT + sigma(q) from delta_L^R / HEFT + sigma(q) from the evolved density / S3, full slab,
160 Mpc/h zoom on the richest cluster, 3 Mpc/h-smoothed residual)).

**The haloes (stage `halos`, 31 s):** CompaSO at z = 0.2 with the subsample-A particles and their UNPACKED PIDs, so every halo has
a Lagrangian centroid q_h on Abacus's own IC lattice. Absolute check: q_h + psi_ev(q_h) (our 256^3 forward's displacement gathered
at q_h) lands on the halo's x_L2com within 0.71 Mpc/h median, 1.31 at 90% (394k haloes with >= 20 subsample particles) -- the IC
phases and the forward are matched to the catalogue at the halo level, not just in P(k). The satellite width per host is the LOS
dispersion of the host's subsample particles (what `hod_galaxies` draws satellite velocities from): it follows the Evrard+08 1D
virial scaling (517 km/s at 1e14, 1121 at 1e15 Msun/h at this epoch) to the line width from 1e12 to 1e15, 16-84% band +-20%.
**Over the HOD's satellites the RMS width is 6.35 Mpc/h (587 km/s), the mean 6.0 -- the field-level mixture fits sigma_1 8.7 (7.51,
train boxes) to 10 (here): the single kernel is 40-60% wider than the satellites' dispersion, i.e. it absorbs more than satellite
motion (the forward's own velocity error at the hosts, 2-halo pairwise velocities).** The S3 ladder's held per-level widths
(2.8-9.2 Mpc/h at level masses 3.7e13-2.6e15) sit at ~0.7x the Evrard line at equal mass; its level mass is a Lagrangian smoothing
mass, not the object's, so this is indicative only.

**The proxies at the particle** (panel 2): p_L = delta_L^R(q) (Gaussian R = 3 Mpc/h on the Lagrangian grid, the LPT-level one) and
p_E = ln(1 + delta) of the evolved density (R = 2 Mpc/h, gathered at the particle's position). At the haloes p_L runs 0.15 -> 3.0
and p_E 0.6 -> 4.0 from 1e12 to 1e15, both with a 16-84% spread of +-0.5 at fixed mass (~0.5 dex in mass at fixed p: the
49.4 mapping width). **Both are roughly LOGARITHMIC in mass**, which fixes the functional form: sigma ~ M^(1/3) means
sigma ~ exp(0.8 p), not sigma^2 linear in p.

**Width models** (stage `scan`, 5 min per model: 40 width bins, one CIC deposit per bin, LOS kernel per bin in Fourier space, exact to
the 5% bin width; in-sample fit of the 5 HEFT coefficients at k <= 0.4 on a (sigma_1, f_s) grid; both targets; the reference rows
reproduce 7.52's in-sample values to the digit). sigma(q) = sigma_1 g(p(q)), satellite channel (1 - f_s) delta + f_s smeared:

| model | sat: band 0.1-0.4 (best sigma_1, f_s) | r 0.2-0.25 / 0.3-0.4 | bgs: band (best) | r 0.2-0.25 / 0.3-0.4 |
|---|---|---|---|---|
| HEFT, no FoG | 0.725 | 0.900 / 0.828 | 0.636 | 0.880 / 0.814 |
| HEFT + mixture (production form) | 0.699 (10, 0.30) | 0.903 / 0.835 | 0.636 (15, 0.10: nothing) | 0.881 / 0.814 |
| HEFT + per-operator damping (10) | 0.696 | 0.903 / 0.836 | 0.635 | 0.881 / 0.814 |
| S3 ladder (7), own FoG | 0.627 | 0.913 / 0.854 | 0.511 | 0.906 / 0.853 |
| SC fixed (1) | 0.658 | 0.908 / 0.848 | 0.574 | 0.893 / 0.834 |
| softplus g^2 = softplus(1 + alpha p)/softplus(1), alpha 0.5-32, p_L or p_E | 0.694-0.698 | 0.904 / 0.836 | 0.635 | 0.881 / 0.815 |
| **exp g = e^(beta p_L), beta 1.5** | **0.655 (0.25, 0.80)** | 0.909 / 0.847 | 0.598 (0.25, 1.00) | 0.890 / 0.827 |
| exp, p_L, beta 1 / 2 | 0.671 / 0.669 | | 0.619 / 0.595 | |
| exp, p_E, beta 1 / 1.5 / 2 | 0.660 / 0.682 / 0.711 | 0.908 / 0.846 (beta 1) | 0.596 / **0.584** / 0.606 | 0.893 / 0.830 (beta 1.5) |

* **The `hyppm/dispersion.py` form (sigma^2 linear in the density) buys nothing at any alpha on either proxy** -- 0.694-0.698 vs the
  mixture's 0.699 on sat, 0.635 vs 0.636 on bgs -- because its dynamic range is sqrt(1 + alpha p): a factor 3 over the mass range
  where the satellites' width spans a factor 10. Not worth reviving, whatever the proxy.
* **The log-linear width sigma = sigma_1 e^(beta p) with ONE shape parameter beats the mixture on both targets**: sat 0.699 -> 0.655
  (60% of the way from the mixture to the ladder), bgs 0.636 -> 0.598 (the mixture gets nothing there; the ladder 0.511). r at
  k 0.3-0.4 0.835 -> 0.847 (ladder 0.854). The LPT-level proxy delta_L^R(q) is as good as the evolved density. The fit drives
  sigma_1 to the grid floor (0.25 Mpc/h) and f_s to 0.8-1.0: **it does not want a mixture at all but ONE population whose width is
  ~0 in the field and grows as e^(beta p) into the clusters** -- "the FoG width is a function of the local Lagrangian density" with
  two parameters (amplitude, slope) replacing (f_s, sigma_1). The floor was hit, so the optimum is not closed (next grid 0.1-0.25).
* **Shape vs truth (panel 1):** the fitted width with beta 1.5, sigma_1 0.25 is 1.1 / 5 / 22 Mpc/h at p = 1 / 2 / 3 (M ~ 1e13 / 1e14 /
  1e15) against the satellites' 2.5 / 5.5 / 12: right in the middle, too narrow below 1e13 and 2x too wide at the top. The field-level
  fit uses the width as a free function of the environment and absorbs what else is wrong in the clusters (the forward's velocities),
  exactly as the mixture's sigma_1 overshoots the satellites' RMS. The 16-84% band of the model's width at fixed mass is a factor
  ~3 (the proxy's mapping width), where the truth's is +-20%: a Lagrangian density cannot say which particle is in which halo.
* **Slices (figure 2):** the richest cluster's finger (y ~ 410, s_z 50-110 in the zoom) is a blob in HEFT without FoG, elongated by
  the mixture uniformly everywhere, elongated selectively in the dense knots by the per-particle width, and most like the target in
  the ladder. The 3 Mpc/h-smoothed residual maps differ little by eye between the FoG variants -- the finger's extent is a
  10-20% effect on a residual dominated by the cluster cores and the sub-Poisson floor; the ranking is in the numbers, not the
  picture.

**What this means.** (1) Yes: one shape parameter at the LPT level conditions the kernel on the density and buys more than the
mixture on both targets -- provided the form is exponential in the smoothed delta_L, not the softplus. (2) It is a per-particle
deposit width, which the exact-tap kernel already supports (`paint.deposit_los_gauss_exact`, differentiable in sigma); p = a 3 Mpc/h
Gaussian of delta_L at the particle's Lagrangian position (one more smoothing of the chunk's delta_L; the IC lever of 7.20 returns
through it: bound beta, keep the A_par / A_perp check); the tap count must cover the widest particles (sigma ~ 20 Mpc/h in clusters:
LH_FOG_NCELLS 10 is 1 sigma there -- cap sigma or raise the count). (3) In-sample on one box with the (sigma_1, f_s, beta) grid: the
7.51 protocol (fit on 5 train boxes, score on 4) is the next step, at 5 min per box per model on CPU. (4) SAMPLING_RESULTS 9.49 (same
day): a FoG kernel calibrated on phases at k <= 0.2 leaves P2 residuals; whichever form is adopted, calibrate it on P0/P2 as well.

### 7.54 (2026-10-31) To what k can the density-conditioned FoG width be trusted against Abacus? Out of sample, k-resolved

User: "Use this node to experiment further with this new kernel definition: To what k can we trust this vs abacus?" Harness
`investigations/abacus_fog_oos.py` (`box PH` on the GPU: the k <= 0.8 modes of the 5 HEFT channels, the ladder, the targets, and
the smeared channel S_n(sigma_1) of every width model on a 17-value sigma_1 grid 0.1-15 Mpc/h, 100 width bins (11% apart), 50 s
per model per box; `fit TRAIN TEST` on CPU: per-shell Grams, so the (sigma_1, f_s) grid is algebra -- 15 s per model; `figs`).
Protocol: the 7.5 / 7.51 one -- coefficients AND the FoG hyperparameters (proxy, beta, sigma_1, f_s) chosen on the five train boxes
at k <= 0.4, scored per shell on the four test boxes to k = 0.8 -- plus the quadrupole of the residual (an anisotropic model
error is the FoG signature; shot noise is isotropic, so this is unbiased) and the model's own P2/P0 against the data's (shot
noise removed from the data's monopole; noisy below k 0.1 where shells hold 20-100 modes). Two hyperparameter criteria:
`band` (pooled residual over k 0.1-0.4, the 7.5 statistic; `results/abacus_fog_oos.json`, `figures/abacus_fog_oos.png`) and
`shells` (equal weight per shell down to k = 0.0126, so the large scales count; `_shells` files). Width models: exp
sigma = sigma_1 e^(beta p) for p = delta_L^R(q), R = 3 (L3) and p = ln(1 + delta_evolved), R = 2 (E2), beta 1 / 1.5 / 2, and a
SATURATING variant (sigma held at its value above p_cap: the virial value) -- the cap was built to cure the low-k damage seen
in-sample and it does NOT (worse band residual, same low-k shells), so the uncapped exponential is what is reported.

**Test-box residual power P_err/P_shot (train/test = 5/4 boxes):**

| model (hyperparameters by `band`) | sat: k < 0.03 / 0.1-0.15 / 0.3-0.4 / 0.6-0.8 | band 0.1-0.4 | r 0.3-0.4 | bgs: same shells | band | r 0.3-0.4 |
|---|---|---|---|---|---|---|
| HEFT, no FoG | 0.93 / 0.67 / 0.74 / 0.78 | 0.729 | 0.828 | 0.71 / 0.63 / 0.63 / 0.67 | 0.628 | 0.816 |
| HEFT + mixture (production; sigma_1 8, f_s 0.30) | 0.77 / 0.66 / 0.71 / 0.76 | 0.703 | 0.835 | 0.73 / 0.63 / 0.63 / 0.67 (sigma_1 3, f_s 0.1: nothing) | 0.628 | 0.816 |
| S3 ladder (7) | 0.67 / 0.62 / 0.64 / 0.70 | 0.632 | 0.854 | 0.56 / 0.50 / 0.51 / 0.58 | 0.505 | 0.854 |
| **exp width, p = delta_L^R, beta 2 (sigma_1 0.1, f_s 0.9 / 1.0)** | 0.77 / 0.64 / 0.66 / 0.74 | **0.655** | 0.848 | 1.06 / 0.61 / 0.58 / 0.67 | **0.579** | 0.832 |
| exp width, p = delta_L^R, beta 1.5 (0.2, 1.0 / 0.25, 0.9) | 0.73 / 0.64 / 0.66 / 0.75 | 0.659 | 0.847 | 0.99 / 0.62 / 0.59 / 0.68 | 0.592 | 0.828 |
| exp width, p = evolved density, beta 1 / 1.5 | 0.75 / 0.65 / 0.67 / 0.73 | 0.664 | 0.846 | 1.01 / 0.58 / 0.57 / 0.64 (beta 1.5) | 0.572 | 0.834 |
| same, hyperparameters by `shells`: L3 beta 2 (0.1, 0.8 / 0.1, 0.4) | 0.75 / 0.64 / 0.66 / 0.73 | 0.655 | 0.848 | 0.76 / 0.61 / 0.60 / 0.65 | 0.600 | 0.826 |
| `shells`: E2 beta 1.5 (0.1, 0.5 / 0.1, 0.3) | 0.78 / 0.66 / 0.67 / 0.73 | 0.669 | 0.845 | 0.75 / 0.60 / 0.59 / 0.65 | 0.591 | 0.828 |

**Residual quadrupole P2_err / P_shot per shell (pooled test boxes, +- box scatter), the FoG signature:** satellite-rich target --
production mixture +0.053 +0.047 +0.057 +0.061 +0.031 at k 0.1-0.15 / 0.15-0.2 / 0.2-0.25 / 0.25-0.3 / 0.3-0.4 (scatter 0.005-0.014:
4-8 sigma, anisotropic from k = 0.1); S3 ladder +0.039 +0.018 +0.017 +0.027 +0.025 (2-5 sigma); exp width L3 beta 1.5: +0.011
-0.003 -0.001 +0.009 +0.006 (within scatter to k = 0.5, then +0.029 +- 0.004 at 0.5-0.6 and +0.050 at 0.6-0.8); L3 beta 2:
isotropic to k 0.5 (band) / 0.6 (shells); E2 beta 1: |P2_err| <= 0.007 at every shell to k = 0.8. Central-dominated target: every
model, HEFT without FoG included, leaves +-0.02-0.09 at 0.1-0.3 (the width models NEGATIVE under `band`: over-damped; +-0.03
under `shells`); nothing is isotropic beyond k 0.1-0.2 at the 1% level there.

* **Where the new kernel is better than the production mixture, out of sample:** on the satellite-rich target at every shell from
  k = 0.05 to 0.8 (band 0.703 -> 0.655: two thirds of the mixture-to-ladder gap; r at 0.3-0.4 0.835 -> 0.848, ladder 0.854), and its
  residual is ISOTROPIC to k = 0.5 (LPT proxy) or 0.8 (evolved proxy) where the mixture's is anisotropic at 5-6% of P_shot from
  k = 0.1 on -- i.e. as far as the field-level residual can tell, the per-particle width is the right FoG to k ~ 0.5, and the
  mixture is wrong from k ~ 0.1. On the central-dominated target it gains 8% of residual power at k >= 0.1 where the mixture gains
  nothing (band 0.628 -> 0.579; ladder 0.505).
* **Where it is not:** (1) under the `band` criterion the fit sets f_s ~ 1 on the central-dominated target and damages k < 0.1
  (residual 0.99-1.06 vs 0.71 in the lowest shell): the model trades the large scales for the band. The saturating cap does not
  fix this; choosing the hyperparameters with equal weight per shell does (f_s 0.3-0.5: low-k shells 0.74-0.76 vs HEFT's 0.71,
  band 0.600 instead of 0.579) -- **the hyperparameters must be chosen with the large scales in the objective**. (2) The model's
  own quadrupole ratio sits 5-10% below the data's at k 0.1-0.3 on the satellite-rich target (the mixture: within 3%), the
  SAMPLING_RESULTS 9.49 lesson again: a width calibrated on the field residual alone biases P2; calibrate it with P0/P2 in the
  objective or sample it. (3) Above k ~ 0.3 every model's r falls below 0.85 and every model's P2/P0 departs from the data's by
  more than 0.1: there the limit is the forward (7.45: it decorrelates from Abacus above k ~ 0.25), not the kernel.

**Answer.** The density-conditioned width is trustworthy as a FoG model -- an isotropic residual, better residual power than the
production mixture at every shell -- to k ~ 0.5 on a satellite-rich sample and to k ~ 0.2 on a central-dominated one, provided its
hyperparameters are chosen with the large scales and the quadrupole in the objective; the whole model (forward + bias + FoG) is
trusted to k ~ 0.25-0.3 by r, as before. The ladder still wins on residual power at every k on both targets (its cen/sat split
and per-level widths), the gap now 0.655 vs 0.632 (sat) and 0.58 vs 0.505 (bgs).

### 7.55 (2026-11-01) The same at 2x resolution: 512^3 particles and mesh (dx 0.98 Mpc/h)

User: "try the same at 2x resolution". `AV_RES=512` switches `abacus_tracer_validation` (and everything built on it) to 512^3 in the
same 500 Mpc/h box; cached files carry `_r512`. The forward (`abacus_evolved_ops.py build`, 8 steps, n_max 8) takes 71-90 s per
box on one A100 (the 256^3 CPU build of 7.52 took 82 min); evolved skew +42.6..+45.3 at dx 0.98 (floor 2.86). Targets are the same
HOD galaxies (same haloes, same seeds) deposited at 512^3; the HEFT operators are rebuilt from psi_ZA on the 512^3 Lagrangian grid at
the k_Nyq/2 cut (now 1.6 h/Mpc) on the device (`abacus_fog_oos.heft_ops_gpu`); the ladder is calibrated at dx 1.95 only and drops
out. Two of nine forwards (ph3007, ph3011) died of GPU memory contention with the channel builds and were not rerun before the
allocation ended, so the split is train ph3000/3002/3004/3009, test ph3001/3003/3005; one width model (exp, p = delta_L^R(q),
R = 3 Mpc/h, beta 1.5), 100 width bins. Records `results/abacus_fog_oos_r512{,_shells}.json`, logs
`results/abacus_fog_oos_fit_r512_*.out`, `abacus_fog_oos_box_ph*_r512.out`, figures `figures/abacus_fog_oos_r512{,_shells}.png`.

| 512^3, hyperparameters by `band` | sat: band 0.1-0.4 | r 0.3-0.4 | isotropic to k | bgs: band | r 0.3-0.4 | isotropic to k |
|---|---|---|---|---|---|---|
| HEFT, no FoG | 0.669 (256^3: 0.729) | 0.845 (0.828) | 0.2 | 0.595 (0.628) | 0.829 (0.816) | 0.1 |
| HEFT + mixture (sigma_1 10, f_s 0.15) | 0.663 (0.703) | 0.847 | 0.15 | 0.595 (0.628; sigma_1 0.1: nothing) | 0.829 | 0.1 |
| HEFT + per-operator damping | 0.660 (0.700) | 0.847 | | 0.589 (0.627) | 0.831 | |
| exp width in delta_L^R, beta 1.5 (sigma_1 0.15, f_s 1.0 / 0.2, 0.9) | **0.639** (0.659) | 0.853 (0.847) | 0.2 (0.5) | **0.576** (0.592) | 0.835 (0.828) | 0.1 |

* **The 2x forward removes most of what the production mixture was doing at 1x.** HEFT without FoG improves from 0.729 to 0.669 on
  the satellite-rich target (0.628 -> 0.595 on bgs): the resolution gain is 2-3x larger than any FoG kernel's. The mixture's gain
  over HEFT shrinks from 0.026 to 0.006 (its f_s drops to 0.15 at sigma_1 10): at 1x the single-width kernel was mostly absorbing
  the forward's velocity error at the hosts (7.53's sigma_1 8-10 vs the satellites' 6.35), not satellite motion.
* **The per-particle width keeps a real gain at 2x**: 0.669 -> 0.639 on sat (4.5%, vs 7% at 1x), 0.595 -> 0.576 on bgs (3%, vs 8%),
  with r at 0.3-0.4 up by 0.006-0.008 -- the part that survives resolution is the FoG physics it carries (width ~ e^(1.5 delta_L^R),
  sigma_1 0.15-0.2, f_s 0.9-1.0, the same shape as at 1x).
* **The isotropy limit on sat drops from k 0.5 to 0.2 at 2x**: with the forward's own velocity error reduced, the residual quadrupole
  the width model leaves at 0.2-0.4 (+0.01-0.02 of P_shot, now resolved against a scatter of ~0.005) is exposed; the mixture's limit
  is 0.15 and HEFT's 0.2. On bgs every model stays at 0.1 as before.
* Both targets' residual floors drop by 0.03-0.06 at 2x at every k (the model has 8x the particles: less of its own sampling noise,
  and better small-scale dynamics), so "trust" by residual power extends: the width model holds 0.63-0.69 of P_shot from k 0.05 to
  0.8 on sat and 0.57-0.64 on bgs, vs 0.64-0.75 / 0.58-0.68 at 1x.

**Reading.** At production resolution (dx 1.95) the FoG kernel is doing two jobs -- satellite dispersion and the forward's missing
host velocities -- and the per-particle width does both better than the mixture; at 2x the second job largely disappears, the mixture
becomes nearly inert, and the per-particle width's remaining 3-4.5% gain is the satellite physics proper. The decision between
"2x mesh" and "a better FoG" for the satellite-rich samples is therefore not either/or: the forward buys 8%, the width 4.5% on top.
Outstanding: the two missing boxes, the evolved-density proxy and the capped forms at 2x, and the multipole-calibrated
hyperparameters (7.54 item 2), all one allocation's work with the GPU build at 90 s per box.
* Under the shell-balanced criterion (`_shells`) at 2x: sat unchanged (width 0.639 with f_s 1.0; mixture 0.665 at sigma_1 3, f_s 0.5),
  but on bgs the width model's hyperparameters collapse to f_s 0.1 (band 0.594 = HEFT): once the large scales count and the forward
  is good, nothing in the central-dominated sample wants a FoG at this resolution.

### 7.56 (2026-11-01) What the forward is missing against Abacus, and the virial kick that supplies it

User: "what would be needed to trust our forward and galaxies up to k = 0.5 on abacus", then "think creatively: how can we resolve
this issue at both 1x and 2x", then "experimentally test and validate 1 here". Three harnesses, all on Abacus's OWN particles (the 3%
subsample A, halo + field files, positions, velocities and the Lagrangian position unpacked from the PID; 155M particles per small
box, shot noise 0.8 (Mpc/h)^3):

**(a) `investigations/abacus_matter_trust.py`: our matter vs Abacus's, 9 boxes pooled, both resolutions** (`results/abacus_matter_trust.json`):

| k shell | real-space r, 1x / 2x | real-space P_ours/P_Abacus, 1x / 2x | redshift-space r, 1x / 2x | redshift-space P ratio, 1x / 2x | (P2/P0)_ours - (P2/P0)_Abacus, 1x / 2x |
|---|---|---|---|---|---|
| 0.1-0.15 | 0.999 / 1.000 | 0.99 / 1.01 | 0.998 / 1.000 | 1.06 / 1.06 | +0.11 / +0.07 |
| 0.2-0.25 | 0.996 / 0.999 | 0.95 / 1.00 | 0.991 / 0.997 | 1.16 / 1.14 | +0.31 / +0.20 |
| 0.3-0.4 | 0.990 / 0.999 | 0.88 / 0.98 | 0.967 / 0.990 | 1.28 / 1.24 | +0.56 / +0.35 |
| 0.4-0.5 | 0.982 / 0.998 | 0.83 / 0.96 | 0.939 / 0.982 | 1.35 / 1.30 | +0.72 / +0.44 |
| 0.6-0.8 | 0.953 / 0.994 | 0.70 / 0.90 | 0.845 / 0.952 | 1.37 / 1.38 | +0.96 / +0.58 |

The real-space forward is trustworthy to k 0.5 at 2x (r 0.998, -4% in power; at 1x r 0.982, -17%). In REDSHIFT space neither
resolution is: +25-35% power at k 0.3-0.5 and a quadrupole ratio +0.35 (2x) / +0.72 (1x) above Abacus's. (The +2% at k < 0.1 in
real space is the known radiation-growth offset of the Abacus ICs.)

**(b) `investigations/abacus_missing_velocity.py`: which LOS velocity is missing, per Lagrangian point** (ph3001; our LOS displacement
D_F(q) gathered at the exact q of each Abacus particle, against its true D_A = v_z/(aH); `results/abacus_missing_velocity_ph3001*.json`):
D_A rms 4.17 Mpc/h; ours 3.54 (1x) / 3.75 (2x); the residual rms 2.39 / 2.31 with correlation 0.82 / 0.835, and the regression slope of
D_A on D_F is 0.97: **the coherent velocity (bulk flows, infall) is right to 3% at 1x already; what is missing is a zero-mean random
component of ~2.4 Mpc/h (~220 km/s) rms, and doubling the resolution removes 7% of it.** Binned by environment at 1x it runs from
0.49 (deepest voids) to 5.2 Mpc/h (the densest 7% of Lagrangian volume, where Abacus moves at 6.2 rms and ours at 4.1): orbital motion
inside haloes, which no affordable PM step count resolves. All four proxies order it monotonically over the factor 10 (delta_L^R,
ln(1 + delta_evolved), the PM's own local velocity spread, the depth of the PM potential well); the virial estimate from the well
depth, sqrt((Phi_8 - Phi)/3), matches the residual with a constant factor 0.65-0.76 across the dense half of the volume (the ladder's
0.7 again); the PM's visible spread under-predicts by 1.4-3x. The 7.55 galaxy width (0.2 e^(1.5 p)) is 10x smaller than the matter's
missing dispersion at the same p: central-dominated galaxies need the host's bulk velocity (which we have), satellites the orbital
dispersion; the fit's single width is the compromise.

**(c) `investigations/abacus_virial_kick.py`: proposal 1 tested on the matter field** -- every particle smeared along the LOS by
sigma_i = alpha sqrt(max(Phi_R(x_i) - Phi(x_i), 0)/3), Phi from OUR evolved density (free on the mesh), applied as the expectation
(binned per-particle Gaussian, the 7.54 machinery) on top of the PM's own redshift-space displacement; alpha and R scanned; scored
against Abacus's redshift-space matter to k 1.5 (`results/abacus_virial_kick_matter_ph3001*.json`). 1x, ph3001; shells 0.1-0.15 /
0.2-0.25 / 0.3-0.4 / 0.4-0.5 / 0.6-0.8:

| kick | r | P_ours/P_Abacus (redshift space) | (P2/P0) difference |
|---|---|---|---|
| none | 0.998 / 0.991 / 0.967 / 0.939 / 0.846 | 1.07 / 1.16 / 1.28 / 1.34 / 1.37 | +0.12 / +0.30 / +0.56 / +0.72 / +0.96 |
| R 8, alpha 0.5 | 0.999 / 0.995 / 0.984 / 0.970 / 0.915 | 1.01 / 1.00 / 0.99 / 0.95 / 0.82 | +0.04 / +0.07 / +0.13 / +0.15 / +0.13 |
| **R 8, alpha 0.6** | 0.999 / 0.996 / 0.985 / 0.972 / 0.921 | 0.99 / 0.95 / 0.90 / 0.86 / 0.71 | **-0.00 / -0.02 / -0.02 / -0.02 / -0.06** |
| R 4, alpha 0.8 | 0.999 / 0.996 / 0.986 / 0.974 / 0.926 | 1.00 / 0.96 / 0.91 / 0.85 / 0.69 | +0.01 / +0.01 / +0.03 / +0.02 / -0.06 |
| real-space ratio at 1x, for reference | | 0.99 / 0.95 / 0.88 / 0.83 / 0.70 | |

* **It works, and it is self-consistent.** With R = 8 Mpc/h and alpha = 0.6 the quadrupole ratio matches Abacus's to +-0.03 at every
  shell from k 0.01 to 0.6 (from +0.56 at 0.3-0.4 without it), r at k 0.4-0.5 rises from 0.939 to 0.972, and the redshift-space power
  ratio becomes EQUAL to the real-space one at every shell (0.99 / 0.95 / 0.90 / 0.86 / 0.71 vs 0.99 / 0.95 / 0.88 / 0.83 / 0.70): the
  velocities are then fully corrected and what remains is the 1x forward's real-space resolution deficit. alpha = 0.6 at R = 8 (or 0.8
  at R = 4) is the same 0.6-0.75 the missing-velocity table gave: one constant, physics-shaped, free on the mesh.
* 68% of particles sit in a well (depth > 0); at R = 8, alpha 0.6 the median kicked width is 1.7 Mpc/h and the 90th percentile 3.2.
* Too much alpha over-damps the monopole before it over-corrects the quadrupole (alpha 0.8-1 at R 8: P ratio 0.75-0.63 at 0.3-0.4);
  R = 16 wants alpha 0.4-0.5 and matches less cleanly: the well depth at 8 Mpc/h is the right lever.
* The 2x version, the galaxy painting with the same width (`FM_RP=8`: the proxy `P8` and the model "HEFT + sigma(P8), vir" in
  `abacus_fog_oos`, sigma_1 = alpha on the standard grid), the full 2x width-model set and the oracle (the galaxy layer on Abacus's own
  particles, `FO_SRC=oracle`) were running at the time of writing and are appended below.

**(c, continued) The virial kick at 2x** (ph3001, 512^3; `results/abacus_virial_kick_matter_ph3001_r512.json`), shells 0.1-0.15 /
0.2-0.25 / 0.3-0.4 / 0.4-0.5 / 0.6-0.8:

| kick | r | P_ours/P_Abacus (redshift space) | (P2/P0) difference |
|---|---|---|---|
| none | 1.000 / 0.997 / 0.990 / 0.982 / 0.952 | 1.07 / 1.14 / 1.24 / 1.30 / 1.38 | +0.08 / +0.20 / +0.35 / +0.44 / +0.58 |
| **R 4, alpha 0.6** | **1.000 / 0.999 / 0.997 / 0.994 / 0.984** | **1.01 / 1.00 / 0.98 / 0.96 / 0.92** | **-0.01 / -0.02 / -0.02 / -0.02 / -0.00** |
| R 4, alpha 0.5 | 1.000 / 0.999 / 0.997 / 0.994 / 0.982 | 1.03 / 1.04 / 1.04 / 1.04 / 1.01 | +0.02 / +0.04 / +0.08 / +0.09 / +0.12 |
| R 8, alpha 0.5 | 1.000 / 0.999 / 0.996 / 0.993 / 0.981 | 1.00 / 0.98 / 0.96 / 0.95 / 0.91 | -0.02 / -0.06 / -0.08 / -0.08 / -0.04 |
| real-space ratio at 2x, for reference | | 1.01 / 1.00 / 0.98 / 0.96 / 0.90 | |

* **At 2x the kick closes the redshift-space forward to k 0.5 and beyond**: with R = 4 Mpc/h, alpha = 0.6, r is 0.997 at 0.3-0.4 and
  0.994 at 0.4-0.5 (0.984 at 0.6-0.8), the quadrupole ratio matches Abacus's to +-0.025 at EVERY shell to k 1.5, and the power ratio
  equals the real-space one at every shell (within 1-2% to k 0.5): the 2x forward's velocities are then right, and its real-space
  power is already right. The constant is the same alpha = 0.6 as at 1x; the smoothing scale halves with the cell (R 8 at dx 1.95,
  R 4 at dx 0.98), i.e. the well depth is read at ~4 cells -- state it as R = 4 dx. 71-73% of particles sit in a well; the median
  kicked width at alpha 0.6 is 1.3 Mpc/h (2x) / 1.7 (1x), the 90th percentile 2.9 / 3.2.
* The answer to "what is needed to trust the forward to k 0.5 against Abacus" is therefore: the 2x mesh for the real-space
  field (7.55, r 0.998, -4%), plus this one-parameter kick for the velocities (r 0.994, -4%, quadrupole +-0.02 at 0.4-0.5). At 1x the
  kick fixes the velocities equally well but the real-space deficit (-17% at 0.4-0.5) remains.

**(d) The oracle: our galaxy layer painted on Abacus's OWN particles** (`abacus_matter_trust.py box` writes `ph*_oracle_r512.npz`: the
same HEFT operators of delta_L gathered at each subsample particle's exact Lagrangian position, deposited at Abacus's redshift-space
positions, the same width models; `FO_SRC=oracle python abacus_fog_oos.py fit`, 512^3 grid, train 5 / test 4;
`results/abacus_fog_oos_r512_oracle.json`, `figures/abacus_fog_oos_r512_oracle.png`). Test band 0.1-0.4:

| galaxy layer on | sat: HEFT | + mixture | + exp width (L3 beta 1.5) | bgs: HEFT | + mixture | + exp width |
|---|---|---|---|---|---|---|
| Abacus's particles (true velocities) | 0.671 | 0.671 (inert) | 0.671 (inert) | 0.614 | 0.614 | 0.613 |
| our 2x forward (7.55) | 0.669 | 0.663 | **0.639** | 0.595 | 0.595 | **0.576** |

* **At 2x the forward is not what limits the galaxy residual at k <= 0.4**: HEFT on Abacus's exact particles leaves the same 0.67 of
  shot noise as on ours. The floor is the galaxy layer (the 5-operator basis and the sub-Poisson stochastic term), as 7.52's s3
  operator and the ladder's cen/sat split already showed.
* **The galaxy FoG is smaller than the matter's.** On Abacus's particles, which carry the full orbital dispersion of the matter, no
  damping kernel helps and our cold forward plus a per-particle width does BETTER (0.639 vs 0.671 on sat, 0.576 vs 0.614 on bgs): a
  central-dominated sample sits at the halo centres with the bulk velocity we already have, and only the satellite fraction needs
  the orbital width. A forward whose particles have the matter's dispersion over-smears the centrals and cannot be undone. So the
  per-particle kick is the right object for the MATTER field (7.56 c) and, applied to a FRACTION f_s of the painted weight, for the
  galaxies -- which is the (alpha, f_s) family tested in the inference run below.

**(e) In an inference context, redshift space: the sampled virial kernel in the P0/P2 likelihood of SAMPLING_RESULTS 9.51.** User:
"try this in an inference context in redshift space next". `fog_sampled.make_vir` (the kernel per particle inside the inference
forward: sigma_i = alpha sqrt(max(Phi_R - Phi, 0)/3) from the forward's own evolved density at the last step, R = 4 cells, one
sampled displacement per particle for a fraction f_s of them, as 9.51's `make`), `cosmo3_pk.py kdirect` with `C3P_KD_VIR=name:alpha,f_s`,
and 9.51's emulator-free statistic: chi^2 of the 216-box Abacus stack (27 Gpc^3, `sat` HOD) and of the 216-box self-mock stack (truth =
the mixture) against the mean of fresh sims at the TRUE cosmology, the 4 HEFT coefficients and the noise amplitude a profiled, the
covariance scaled for the sims' number (72 fresh sims per point here, 2.4 s each on one A100; 864 for 9.51's rows). Logs
`results/cosmo3-vir-kdirect-*.out`, evaluation `results/cosmo3-vir-kdirect-eval2.out`.

| kernel (at the true theta) | Abacus k_max 0.2 (16) | 0.3 (24) | 0.4 (30) | self-mocks 0.2 / 0.3 / 0.4 |
|---|---|---|---|---|
| mixture (sigma 7.5, f_s 0.28), 72-sim control | 17.3 | 38.9 | 130.8 | 10.8 / 19.8 / 31.2 |
| 9.51's best sampled kernel (beta 1, sigma_p 4, f_s 0.62; 864 sims) | 17.4 | **26.2** | 72.1 | 5.9 / 14.9 / 76.7 |
| **virial, alpha 0.6, f_s 0.9** | 22.2 | 38.0 | **55.1** | 15.7 / 52.1 / 93.2 |
| virial, alpha 0.6, f_s 0.85 / 1.0 | 23.1 / 25.8 | 44.9 / 51.6 | 70.6 / 83.9 | |
| virial, alpha 0.5 / 0.7, f_s 1.0 | 40.3 / 68.5 | 133 / 247 | 270 / 397 | |
| virial, alpha 0.4 / 0.3, f_s 1.0 | 161 / 578 | 628 / 1720 | 1494 / 2907 | |
| virial, alpha 0.6, f_s 0.7 / 0.5 | 40.4 / 140 | 143 / 563 | 347 / 1299 | |

* **The matter-calibrated constant is the galaxies' too.** The best virial point is alpha 0.6 (7.56 c's value from the matter field)
  with 90-100% of the painted weight kicked: as good as the production mixture at k_max 0.3 (38.0 vs 38.9) and the best kernel of all
  at k_max 0.4 (55.1 vs 72.1 for 9.51's 3-parameter kernel, 130.8 for the mixture) -- with ONE physical constant and no fit to the
  galaxy data. The self-mock control picks its own mixture (19.8 vs 52), as it must.
* **The statistic is sharp in alpha**: 0.1 either side costs hundreds of chi^2 (the 27 Gpc^3 stack measures P0 to ~0.3%), so a
  small alpha is "no FoG" and catastrophic against a strongly damped sample, and alpha 0.7 over-damps (profiled noise amplitude a
  1.48). In a real chain alpha must be sampled, and its degeneracy with sigma_8 (9.51: the kernel and sigma_8 are strongly
  degenerate) is then the thing to measure. Kicking a random fraction below ~0.85 is much worse than kicking all: the galaxies want
  the matter's dispersion field, scaled down, not a subset of it.
* At k_max 0.3 the 3-parameter sampled kernel of 9.51 still wins (26 vs 38). The virial kernel's one constant leaves ~1% residuals that
  three fitted numbers can absorb; a second parameter (a width floor, or alpha free with R) is the natural extension, and the 2x
  forward in the inference (its real-space deficit is what the coefficients are otherwise absorbing) the next step.

**(f) The same width at the field level, galaxies, 1x** (`FM_RP=8`: proxy `P8` = the well depth at the particle, model "HEFT +
sigma(P8), vir" with sigma_1 = alpha on the standard grid; train 5 / test 4, `results/abacus_fog_oos{,_shells}.json`): sat 0.677
(alpha 0.5, f_s 1.0; mixture 0.703, exp width in delta_L 0.659, ladder 0.632), bgs 0.615 (alpha 0.5, f_s 0.7; mixture 0.628, exp
width 0.592, ladder 0.505). The physically-set width beats the production mixture on both targets with no shape fitted, and the
fitted exponential in delta_L stays ahead by 2-4% of shot noise at the field level -- the fit's freedom buys that; in the P0/P2
inference (e) the ranking is the other way round at k_max 0.4. The 2x version is appended when its chain finishes.
* **Refinement (`results/cosmo3-vir-kdirect-eval3.out`): the minimum is interior and narrow.** Abacus chi^2 at k_max 0.3 / 0.4 with
  f_s 0.9: alpha 0.55 86.6 / 162, **0.6 38.0 / 55.1**, 0.65 60.5 / 101; with f_s 1.0: 0.55 50.3 / 74, 0.6 51.6 / 84, 0.65 121 / 206;
  f_s at alpha 0.6: 0.85 44.9 / 70.6, 0.9 38.0 / 55.1, 0.95 40.8 / 61.8, 1.0 51.6 / 83.9. The 27 Gpc^3 stack pins alpha to
  ~0.60 +- 0.03 at fixed cosmology -- the same number the matter field gave with no galaxies involved -- and prefers 90-95% of the
  weight kicked. (72-sim noise contributes ~+-10 to these chi^2; the ordering is robust to it.)

**(g) Figures, and whether a separate FoG kernel is still needed.** User: "generate plots showing this at the field level vs other
HEFT modes. Do we need the FoG Kernel if this works?" Figures (1x; the 2x versions carry `_r512`): `figures/abacus_fog_oos.png` --
the k-resolved, out-of-sample comparison of every HEFT mode (no FoG, the production mixture, the fitted exponential widths in
delta_L and in the evolved density, the virial kick, the S3 ladder): residual power, r(k), the residual quadrupole and the model's
quadrupole ratio against the data's; `figures/abacus_fog_oos_slices.png` -- the same modes on a test box, out of sample, full slab /
zoom on the richest cluster / smoothed residual (`abacus_fog_oos.py fields PH` builds the real-space fields on the device from the
train-box coefficients and hyperparameters, `slices PH` draws them); `figures/abacus_fog_mass_width.png` -- the width each model
gives a satellite as a function of host mass, now with the virial kick's width at the haloes (purple: the galaxy fit's alpha 0.5
and the matter calibration's 0.6). What the figures show at 1x:

* **The virial kick is the only HEFT mode whose own quadrupole ratio follows Abacus's** (row 4): on the satellite-rich target it
  sits at 0 +- 0.03 from k 0.1 to 0.5 where the fitted widths are 0.1-0.2 low and the mixture and ladder 0.05 high; on the
  central-dominated target it tracks the data to k 0.15 and then departs like the fitted widths. Its residual power lies between
  the mixture and the fitted widths (0.677 vs 0.703 / 0.659 on sat; 0.615 vs 0.628 / 0.592 on bgs), with less damage at k < 0.1
  than the fitted widths (0.85 vs 1.05 of shot noise in the lowest shell on bgs; the mixture 0.73).
* **Its width-mass relation is physics with the forward's resolution error in it** (the width figure): a tight relation (the well
  depth is a much better host-mass proxy than delta_L^R: 16-84% width a factor 1.5 vs 3) that runs 1.5 -> 7 Mpc/h from 1e12 to
  1e15 at alpha 0.6 against the satellites' 1.3 -> 12: the 1x potential wells of massive haloes are too shallow (force resolution),
  so the kick under-damps the richest clusters by ~40% -- which is why the galaxies at 1x prefer the fitted exponential at the field
  level, and why the 2x mesh (deeper wells) is the companion fix.
* The slices show the same picture as 7.53: the finger of the richest cluster is elongated by every FoG mode, the differences
  between them are a 10-20% effect on a residual dominated by the sub-Poisson floor; the ranking is in the numbers.

**Do we still need the FoG kernel?** Not as the primary mechanism, and not as a per-sample fitted object. The evidence: (1) the kick
closes the MATTER redshift-space field to Abacus to k 0.6 (1x) / 1.5 (2x) at the quadrupole with one constant (c); (2) in the P0/P2
inference the same constant on 90-95% of the painted weight equals the production mixture at k_max 0.3 and beats every fitted
kernel at k_max 0.4 (e); (3) the oracle shows the galaxies want the matter's dispersion field scaled down, not a separate kernel
(d); (4) the 9.49 lesson -- the mixture fit to phases leaves a P2 error that biases sigma_8 -- disappears when the damping is
physics-shaped. What the kick does NOT replace: the stochastic term (the sub-Poisson floor and 7.51's (k mu)^2 anisotropy on
satellite-rich samples), the bias basis (7.52's collapse operator, the ladder's cen/sat split: the residual floor is theirs), and
ONE sampled amplitude -- alpha is pinned to 0.60 +- 0.03 by a 27 Gpc^3 stack, so in a chain it is a nuisance parameter with a
physical prior, not a held constant; its degeneracy with sigma_8 is the next measurement. The production recipe this implies for
`LH_TRACER=heft`: replace (f_s, sigma_1) by the per-particle virial width from the chunk's own last-step potential (one gather + the
exact-tap deposit, both existing), a kicked fraction ~0.9 (or the cen/sat split of 7.56 d), alpha sampled around 0.6 with a tight
prior and bounded (the IC lever: Phi depends on the phases), the A_par / A_perp health check kept, and the 2x mesh where the sample's
hosts are massive. Field-level accuracy at k <= 0.4 is then set by the bias layer, not the FoG.

**(f, continued) The galaxies at 2x with every width model, train 5 / test 4** (`results/abacus_fog_oos_r512{,_shells}.json`,
`figures/abacus_fog_oos_r512{,_shells}.png`, `figures/abacus_fog_oos_slices_r512.png`), test band 0.1-0.4 and the isotropy limit:

| model (512^3, `band` criterion) | sat | isotropic to k | bgs | isotropic to k |
|---|---|---|---|---|
| HEFT, no FoG | 0.670 | 0.2 | 0.593 | 0.1 |
| HEFT + mixture (sigma_1 10, f_s 0.15 / inert) | 0.664 | 0.2 | 0.593 | 0.1 |
| exp width in delta_L^R, beta 2 (0.1, 0.7) / beta 1.5 (0.15, 1.0) | **0.639** / 0.641 | 0.3 / 0.4 | 0.564 / 0.575 | 0.1 |
| width from the evolved density, beta 1 (0.2, 0.6) / 1.5 (0.1, 0.3) | 0.645 / 0.649 | 0.4 / 0.5 | 0.574 / **0.557** | 0.1 |
| virial kick, alpha 0.35, f_s 0.9 (sat) / alpha 0.2, f_s 1.0 (bgs) | 0.655 | 0.3 | 0.591 | 0.1 |

* At 2x the virial kick beats the (now inert) mixture on the satellite-rich target by 1.5% of shot noise and is inert on the
  central-dominated one; the fitted widths keep a further 1.5-3%. Its quadrupole ratio is again the closest to Abacus's at
  k 0.3-0.8 on sat (+0.03 at 0.4 vs +0.1 for the mixture, +0.17 at 0.7 vs +0.57). The field-level galaxy fit prefers alpha 0.35
  (sat) / 0.2 (bgs) where the matter wants 0.6 at the same resolution: a central-dominated galaxy sample wants a third to a half of
  the matter's dispersion, the P0/P2 inference (e) the full 0.6 on 90% of the weight -- the two statistics weight the scales
  differently (the field residual is dominated by k 0.2-0.4 modes and the sub-Poisson floor; the multipole stack by the Kaiser
  regime and the k 0.1-0.3 quadrupole). Reconciling them is the multipole-calibration item of 7.54 (2), now with one parameter.

**(h) Wired into the production small-box tracer; a 3-term cosmology chain at fixed phases.** User: "wire the virial kick into
the production tracer and run a chain on a small box here at fixed phases. Sample the 3-term cosmology vector."
`omega_hmc_open.py` gains `OM_FOG_KERNEL=virial` (`OM_VIR_ALPHA` 0.6, `OM_VIR_FS` 0.9, `OM_VIR_RCELLS` 4, `OM_VIR_CAP` 10 Mpc/h): in
`galaxy()` and the bias-marginalised `galaxy_ch()` the (FS, SIG) mixture is replaced by the kick -- the evolved density's potential
at the last step (one deposit, two FFTs), the well depth gathered at each particle, sigma_i = alpha sqrt(depth/3) with a safe branch
at depth <= 0 (the clipped sqrt's derivative is infinite there and made dU/dtheta NaN at the first attempt), applied by SAMPLING
with FROZEN draws (9.51's form, seeded by OM_SEED) so the forward is a deterministic differentiable function of (phases, theta) at
the cost of a plain deposit. Split forward only (the potential is the box's periodic FFT). `cosmo3.py fixed`: the 3-term vector
theta = (omega_m, ln 10^10 A_s, h) at the TRUE phases of OM_DATA_FILE by adaptive random-walk Metropolis (one forward per step,
no gradient; the proposal from the finite-difference curvature of U, then from the chain's own covariance), flat prior in the
cosmo3 box; records `results/cosmo3_fixed_{TAG}.{npz,json}`, logs `results/cosmo3_fixed_ph3001_{virial,mixture}.out`,
`cosmo3_gate_virial.out`. Data: Abacus ph3001, the `sat` HOD, with the 9.45 setup (bias marginalised, mean-1 field, the level-3
pyramid likelihood, OM_ABA_AMP 1.0177), the mixture control at 9.50's multipole-calibrated (f_s 0.30, sigma 7).

* **Gate** (`cosmo3.py gate` with the virial kernel): the theta map unchanged (S_k vs a direct DiscoDJ build 7e-4, sigma_8 back
  exactly); dU/dtheta by the adjoint through the kick against finite differences: omega_m 1.1e-3, ln A_s 1.7e-5, h 3.3e-6.
* **U at the true phases and the fiducial cosmology: virial 8,320,930 vs mixture 8,321,387** -- the physically-set kick fits the
  Abacus galaxy field 457 units of U better than the mixture calibrated on this very sample's multipoles, with nothing fitted.
* The chains were running at the time of writing; their posteriors are appended below.
* **Two operational findings from the launch.** (1) Three forwards resident at once on the shared node (two chains + the gate)
  killed one chain silently: the 57 GB host limit counts every process; run at most two. (2) The ADJOINT through the kick is
  pathologically slow in the chain: `cosmo3.py gate` evaluated dU/dtheta once in ~1 min, but the chain's six-evaluation curvature
  step had produced nothing after 32 min at 100% GPU (the mixture chain's took 100 s) -- the backward pass of the deposit ->
  FFT -> gather chain at every proposal is not the same executable as the gate's and either recompiles or scales badly; the
  virial chain was relaunched with a gradient-free proposal (`C3F_PROP`, the mixture chain's Laplace scales omega_m 0.0052,
  ln A_s 0.082, h 0.012) and adapts from its own covariance after 200 steps. For an HMC port the kick's VJP must be profiled
  (candidates: the 8-corner gather's scatter-add adjoint over 16.8M particles; the frozen-draw multiply is free).
* The mixture control at fixed phases (step 1000 of 1200, second half): Omega_m 0.302 +- 0.013, sigma_8 0.855 +- 0.003, h 0.618 +- 0.026,
  acceptance 0.13 -- with the phases held at the truth the multipole-calibrated mixture puts sigma_8 +0.047 above the fiducial 0.8079,
  the same direction as 9.50's +4.8 sigma, and h 0.055 low.

**The chains (1200 steps each, second half; `results/cosmo3_fixed_fixed_ph3001_{mixture,virial}.{npz,json}`), the full
level-3 pyramid likelihood, true phases, Abacus ph3001 `sat`:**

| kernel | U at the fiducial | U_min | acceptance | Omega_m | sigma_8 | h |
|---|---|---|---|---|---|---|
| fiducial (Abacus c000) | | | | 0.3152 | 0.8079 | 0.6736 |
| mixture (f_s 0.30, sigma 7) | 8,321,387 | 8,320,187 | 0.12 | 0.313 +- 0.010 | 0.858 +- 0.004 | 0.597 +- 0.020 |
| virial kick (alpha 0.6, f_s 0.9) | 8,320,930 | 8,319,726 | 0.07 | 0.298 +- 0.006 | 0.862 +- 0.002 | 0.617 +- 0.010 |

* **The kick fits better everywhere (U lower by 457 at the fiducial, 461 at the minimum) and halves the posterior widths, but it
  does not move sigma_8: both kernels put it at 0.86, 6% above the fiducial, with h 0.06-0.08 low.** The sigma_8 excess is the
  forward's, not the kernel's: at 1x the real-space matter power is 12% low at k 0.3-0.4 and 17% at 0.4-0.5 (7.56 a), the
  full-pyramid likelihood is dominated by exactly those modes, and 12% in power is 6% in sigma_8 -- the number the chains
  return. A FoG kernel cannot supply isotropic small-scale power; the bias coefficients are marginalised with a prior and cannot
  either, so A_s takes it. 9.50's P(k) chains saw the same direction (+4.8 sigma, 0.837) with a looser likelihood.
* The virial chain's acceptance (0.07, ~85 accepted moves) makes its widths rough (a 2-3x overdispersion in the proposal from the
  mixture's scales); the means are stable over the second half.
* **The test this implies, run next in the same allocation: the production band-limited likelihood (`OM_LIK_KCAP=0.25`, the k
  where the 1x forward's real-space power is within 5%), both kernels.** If the sigma_8 offset collapses there, the fixed-phase
  bias is the resolution deficit and the remedy is the 2x mesh (7.56 c: r 0.998, -4% at k 0.5 with the kick), not any kernel.
* The band-limited test could not be run in this allocation: `OM_LIK_KCAP` sets the taper, but the bias-MARGINALISED likelihood
  (`OM_BIAS_MARG=1`, the branch the chains use) returns before the taper is applied, so the two `_k025` chains reproduced the full
  likelihood's U to the digit and were stopped. Applying the taper inside the marginal (or running the fixed-phase chain on the 2x
  forward, 7.55's state at 90 s per box) is the next step; both are an hour's work on a GPU node.
* **The fixed-phase chain on the 2x forward** (user: "run the fixed-phase chain on the 2x forward now"): the chain inputs at 512^3
  (`data_ph3001_sat_r512.npz`: the HOD galaxies deposited at 512^3, the true phases whitened by the 2x model's spectrum; ABSOLUTE
  check sigma(data) 34.0, skew +50, s std 0.993) and `OM_RES=512 OM_NC=512`. The first launch was killed by the shared node's 57 GB
  host limit during compilation: the kick had captured three 512^3-size arrays (1/k^2, the smoothing, the frozen draws) as closure
  constants of the jitted forward, which XLA's lowering copies ("4.31 GB of constants captured") -- CLAUDE.md's memory-hygiene rule
  ("pass band filters as arguments, not closure constants") in a new organ. Fixed by building k^2 from `fftfreq` and the draws from
  a PRNG key INSIDE the trace (no constants; byte-identical values). Relaunched with the 42 minutes left in the allocation.
* **Outcome: not run here.** With the kick's constants gone the 2x chain got through the Posterior's startup (the 2x data file
  loaded, the ABSOLUTE checks passed: sigma_8 ratio 1.004, evolved skew +41.9, the galaxy field's one-point statistics as
  expected) and was then killed again (exit 137) while compiling the marginalised likelihood, whose own captured constants are
  3.2 GB at 512^3 (0.4 GB at 256^3: the pyramid filters, the operators' k-grids) -- the production harness at 512^3 needs the
  host memory of a full node, not a 57 GB shared slice. Everything it needs is in place for a full-node allocation (one A100 is
  enough): the 2x data file `$PSCRATCH/hyppm_runs/abacus_heft_fixed_a1.0177/data_ph3001_sat_r512.npz`, the kernel switch, the
  `fixed` mode. The launch, from `investigations/` with `abacus_heft_chain_env.sh` sourced:

      OM_RES=512 OM_NC=512 AV_RES=512 OM_SEED=0 OM_DATA_FILE=.../data_ph3001_sat_r512.npz OM_FOG_KERNEL=virial OM_VIR_ALPHA=0.6 \
      OM_VIR_FS=0.9 OM_BM_SD=5,0.4,0.2,0.2,1.0 C3F_N=600 C3F_PROP=0.004,0.03,0.015 OM_TAG=fixed_ph3001_virial_r512 python cosmo3.py fixed

  (the 256^3 bias prior OM_BM_MU is centred on the 1x operators' coefficients; at 2x the operators' cut is 1.6 h/Mpc and the
  held-coefficient galaxy mean reads 1.76 instead of 1, so widen or recentre the prior -- or marginalise with a flat one -- before
  reading sigma_8 from that chain). The same run with `OM_FOG_KERNEL=exact OM_FS=0.30 OM_SIG=7` is its mixture control.

**(i) P(k)-only posteriors with S3 and the virial-kicked HEFT.** User: "Run a P(k) only version of the posterior using S3 and
Virial-kicked HEFT". The 9.47 machinery (`cosmo3_pk.py`: one sim per theta on a 3-D Sobol design in (Omega_m, ln sigma_8, h), the
channel cross-multipoles emulated by a degree-4 polynomial, P_l(theta, x, a) a quadratic form in the coefficients, the 216-box
Abacus stack as the target) rerun per tracer: `C3P_VIR_FIXED=0.6,0.9` paints every design sim with the virial kick held at the
matter calibration (`fog_sampled.make_vir`; DIM stays 3), `OM_TRACER=s3` paints the collapse ladder (its own held per-level FoG).
The previous allocation ended OUT_OF_MEMORY at 15:11 (the 512^3 chain of (h)); on the fresh shared node (one A100, 5.9 h): a
5000-sim virial design runs locally (`results/cosmo3-pk-vir-{sims,data,fit,infer-stackA216-k0.2,k0.3}.out`, output
`$PSCRATCH/hyppm_runs/cosmo3_pk_sat_vir`), and the full 12,000-sim designs of both tracers are queued as
`slurm/cosmo3_pk_tracer_1node.sbatch` (jobs 60663271 vir, 60663273 s3, 4 GPUs each, sims -> data -> fit; the vir job also infers).
The S3 inference needs cosmo3_pk's quadratic form generalised from HEFT's 5 + noise channels (4 free coefficients, c_1 from the
mean-1 constraint) to the ladder's 7 + noise (6 free), done below once the local design is running.
* **The quadratic form generalised to K channels** (`cosmo3_pk.chan_setup` / `make_ctil`): K = the galaxy channels of the design
  (HEFT 5, O_1 first; the ladder 7, O_1 last), NX = K - 1 free coefficients, the determined one from the mean-1 constraint; the
  noise channel index, the parameter layout (x, a, e), the prior widths (0.5 per ladder coefficient) and the data stage's fiducial
  x0 (the ladder's 7.5 coefficients from `abacus_fog_forward_ph3001.json`, O_1 dropped) follow from it. Regression: the refit of
  the 28,000-sim six-parameter HEFT design reproduces its recorded held-out statistics to every printed digit
  (`results/cosmo3-pkfog6-fit.out`). The ladder's inference (`infer stackA216`) therefore runs unchanged once job 60663273's sims,
  data and fit have landed; the 9.52/9.53 prior and closure helpers remain HEFT-specific (they index the kernel parameters).
* Status at the time of writing (15:30): the local 5000-sim virial design produces a sim every 2.4 s (done ~18:45, then data,
  fit, and `infer stackA216` at k_max 0.2 and 0.3 with free coefficients, ~19:30); the two 12,000-sim batch jobs are pending.
* **Virial-kicked HEFT, P(k)-only posterior, kernel HELD (alpha 0.6, f_s 0.9), 5000-sim design, the 216-box Abacus stack, free
  coefficients** (`results/cosmo3_pk_vir_stackA216_free_k0.{2,3}.json`; sims took 1.1 s each on one A100):

| k_max (dof) | Omega_m | sigma_8 | h | omega_m | a (noise) | chi^2 at the best point |
|---|---|---|---|---|---|---|
| fiducial | 0.3152 | 0.8079 | 0.6736 | 0.1430 | 1 | |
| 0.2 (16) | 0.3213 +- 0.0042 (+1.5) | 0.8055 +- 0.0181 (-0.1) | 0.6605 +- 0.0062 (-2.1) | 0.1402 +- 0.0030 (-0.9) | 1.20 +- 0.06 | 46.8 |
| 0.3 (24) | 0.3247 +- 0.0036 (+2.6) | 0.8215 +- 0.0066 (+2.1) | 0.6705 +- 0.0059 (-0.5) | 0.1460 +- 0.0020 (+1.5) | 1.25 +- 0.01 | 64.2 |
| 9.50, mixture (multipole-calibrated) 0.3 | 0.3222 +- 0.0034 | 0.8367 +- 0.0060 (+4.8) | 0.6625 +- 0.0053 | | | 31 |
| 9.51, 3-parameter kernel free, 0.3 | 0.3210 +- 0.0038 (+1.5) | 0.818 +- 0.037 (+0.3) | 0.6616 +- 0.0060 (-2.0) | | | 25 |

  sigma_8 moves from +4.8 sigma (the mixture) to +2.1 sigma with the physically-set kernel and no kernel parameter sampled, and is
  unbiased at k_max 0.2 -- but the fit is rejected: chi^2 64 / 24 and 47 / 16, with the noise amplitude profiled to 1.20-1.25 (the
  held kernel over-damps the galaxies, as the oracle (d) and the field-level alpha 0.35-0.5 (f) said it would), so the +-0.0066 on
  sigma_8 is the width of a wrong model, not a measurement. The kernel's amplitude must be sampled: the five-parameter design
  (Omega_m, ln sigma_8, h, alpha, f_s) is the proper P(k) posterior for this tracer (`C3P_VIR5=1`, below).
* **Running the ladder through the P(k) design (traps, for the record):** `omega_hmc_open` asserts at import that the bias-marginal
  prior has one entry per channel (`OM_BM_MU` / `OM_BM_SD`: 7 for S3 -- the 7.5 coefficients 0.828, 0.026, 0.308, 0.028, 1.217, 1.499,
  0.222 with sd 0.5), and that the mean-1 field (`OM_BM_MEAN1=1`, the 9.45 HEFT convention) is HEFT-only: for S3 set
  `OM_BM_MEAN1=0 OM_BM_FIX=`. Neither affects cosmo3_pk (it fits its own coefficients through the K-channel quadratic form); both
  are in `slurm/cosmo3_pk_tracer_1node.sbatch` (job 60668916 resubmitted as the fixed one).
* **Batch jobs, final numbers:** the first submissions used `sbatch --export=TRACER=...`, which exports only that variable, so the
  job's PATH was empty and its `srun bash` died in 5 s (60663271); resubmitted with `--export=ALL,TRACER=...`: **60669233 (vir, held
  kernel), 60669234 (s3), 60669236 (vir5, alpha and f_s free)**, 12,000 sims each on 4 GPUs, sims -> data -> fit (-> infer for the
  HEFT variants). The self-mock control of the held virial tracer (216 mocks at the truth, `infer stackM216`): k_max 0.2 Omega_m
  0.3192 +- 0.0036 (+1.1), sigma_8 0.8080 +- 0.0106 (0.0), h 0.6648 +- 0.0058 (-1.5) -- the pipeline recovers its own truth; k_max 0.3
  and the S3 posterior follow.
* **The held-virial control at k_max 0.3** (`results/cosmo3_pk_vir_stackM216_free_k0.3.json`): Omega_m 0.3186 +- 0.0032 (+1.1),
  sigma_8 0.8058 +- 0.0054 (-0.4), h 0.6668 +- 0.0052 (-1.3), chi^2 30.2 / 24, noise amplitude 0.99 +- 0.02 -- the pipeline
  recovers its own truth with a ~1 and chi^2/dof 1.3 (15.9 / 16 at k_max 0.2). Against the Abacus stack the same model gives
  64 / 24 with a 1.25: the misfit is the held kernel's, not the inference's.
* **S3 ladder, P(k)-only posterior, 5000-sim design (1.3 s per sim), the 216-box Abacus stack, its 6 free coefficients + the noise
  amplitude** (`results/cosmo3_pk_s3_stackA216_free_k0.{2,3}.json`; emulator held-out log P0 within 1e-3 beyond the first bin):

| k_max (dof) | Omega_m | sigma_8 | h | omega_m | a (noise) | chi^2 best | R-hat |
|---|---|---|---|---|---|---|---|
| fiducial | 0.3152 | 0.8079 | 0.6736 | 0.1430 | | | |
| 0.2 (16) | 0.3227 +- 0.0034 (+2.2) | 0.7853 +- 0.0170 (-1.3) | 0.6612 +- 0.0057 (-2.2) | 0.1411 +- 0.0024 (-0.8) | 0.65 +- 0.06 | 23.0 | 1.009 |
| 0.3 (24) | 0.3212 +- 0.0043 (+1.4) | 0.7857 +- 0.0231 (-1.0) | 0.6650 +- 0.0084 (-1.0) | 0.1421 +- 0.0044 (-0.2) | 0.58 +- 0.09 | 34.5 | 1.082 |

  **The ladder gives an unbiased sigma_8 (-1.0 sigma) with chi^2/dof 1.4 at k_max 0.3, with nothing fitted but its linear
  coefficients** -- the first tracer to do so on this stack: the mixture HEFT reads +4.8 sigma at 31/24, the held virial +2.1 at 64/24,
  9.51's free 3-parameter kernel +0.3 at 25/24 but with +-0.037. Its sigma_8 error (+-0.023) is 3.5x the held virial's and 60% of
  the free kernel's: the 6 free coefficients and the noise amplitude carry the kernel freedom the HEFT variants put into (f_s, sigma),
  or do not have. The profiled noise amplitude 0.58-0.65 is physical: the ladder's residual floor is 0.51-0.63 of Poisson (7.52)
  against the HEFT-calibrated OM_NBAR (0.646). R-hat 1.08 at k_max 0.3 (one of four chains 0.003 low in Omega_m): the 6-D
  coefficient space mixes slowly; the self-mock control follows. Omega_m +1.4 to +2.2 sigma and h -1 to -2 sigma are the same offsets
  every tracer shows here (9.47-9.53: the EH-vs-CAMB / IC-amplitude items), not the ladder's.

* **The four tracers as one corner plot** (user: "show as a corner plot"; `investigations/cosmo3_pk_corner_tracers.py`, house style
  `hyppm.plotting.corner`; `figures/cosmo3_pk_corner_tracers_k0.3.{png,pdf}` and `_k0.2`; the first third of every chain discarded as
  the inference does; (Omega_m, sigma_8, h), truth as the dotted cross). What the picture adds to the tables:
  - At k_max 0.3 the Omega_m-h panel is the same tilted ellipse for every tracer, offset from the truth by the same (+0.007, -0.01):
    the common spectrum / IC item of 9.47-9.53, not the tracer. The tracers differ ONLY along sigma_8: mixture 0.837 (tight, high),
    held virial 0.821 (as tight, less high), free kernel bimodal (one of four chains at 0.760, three at 0.833-0.841: the
    sigma_8-kernel degeneracy of 9.51 is a two-basin valley, not a wide Gaussian), ladder 0.786 +- 0.023 with the truth inside 1 sigma
    and a lobe at low Omega_m / low h (one chain; the R-hat 1.08 above).
  - At k_max 0.2 the mixture's fourth chain sits in a second mode at Omega_m 0.236, h 0.849, sigma_8 0.839 (the other three at
    0.323 / 0.663 / 0.832): the multipole-calibrated kernel has an (Omega_m, h) degeneracy at low k_max that the pooled mean
    (0.302 +- 0.038) averages over -- discard that chain when quoting it. The free kernel is again split (0.791 vs 0.853-0.860).
    Virial 0.805 +- 0.018 and ladder 0.785 +- 0.017 both hold the truth; every chain of each agrees.
  Per-chain means (Omega_m / sigma_8 / h, after the burn-in): mixture k0.3 identical to 3 digits across chains; fog6 k0.3 sigma_8
  0.760 / 0.839 / 0.833 / 0.841; s3 k0.3 0.768 / 0.787 / 0.785 / 0.803; mixture k0.2 chain 4 (0.236 / 0.839 / 0.849).

* **S3 self-mock control** (216 mocks drawn from the ladder at the truth with the same seed as the virial control, `mocks 216` then
  `infer stackM216`; `results/cosmo3_pk_s3_stackM216_free_k0.{2,3}.json`, logs `results/cosmo3-pk-s3-{mocks,infer-stackM216-k*}.out`;
  the mocks passed the absolute check: sigma_8(delta_L) ratio 1.0023, evolved skewness +23.0, max delta 496):

| control, k_max (dof) | Omega_m | sigma_8 | h | a (noise) | chi^2 best | R-hat |
|---|---|---|---|---|---|---|
| S3, 0.2 (16) | 0.3189 +- 0.0036 (+1.0) | 0.8006 +- 0.0146 (-0.5) | 0.6645 +- 0.0060 (-1.5) | 1.00 +- 0.03 | 13.0 | 1.002 |
| S3, 0.3 (24) | 0.3195 +- 0.0033 (+1.3) | 0.7961 +- 0.0115 (-1.0) | 0.6672 +- 0.0055 (-1.2) | 0.98 +- 0.02 | 23.1 | 1.000 |
| virial, 0.2 (16) | 0.3192 +- 0.0036 (+1.1) | 0.8080 +- 0.0106 (0.0) | 0.6648 +- 0.0058 (-1.5) | 1.00 +- 0.05 | 15.9 | |
| virial, 0.3 (24) | 0.3186 +- 0.0032 (+1.1) | 0.8058 +- 0.0054 (-0.4) | 0.6668 +- 0.0052 (-1.3) | 0.99 +- 0.02 | 30.2 | |

  Read: (1) **The ladder's -1.0 sigma on Abacus is what it reads on its own self-mock** (0.786 on Abacus, 0.796 on the control, apart
  by 0.010 against a 0.023 error), with the noise amplitude recovered at 1.00 / 0.98, chi^2/dof 0.8-1.0 and R-hat 1.00: the P(k)-only
  ladder pipeline is unbiased in sigma_8 at this volume, and the Abacus result is consistent with that. (2) Both controls (one shared
  noise seed) read Omega_m +1.0 to +1.3 sigma and h -1.2 to -1.5 sigma at the truth, the same direction as the Abacus-stack offsets
  (+1.4 to +2.2 / -1 to -2) -- which asked whether that is realisation scatter or a pipeline bias. Answered by the second seed below.

* **S3 self-mock control, second realisation** (user: "Run the second mock seed on one control"; `C3P_MOCK_SEED=1 C3P_SUFFIX=_s1`, a
  new env of `cosmo3_pk.py` that offsets both the phase and the noise seeds by 100 000 per seed and writes `mocks_s{seed}/`;
  `results/cosmo3_pk_s3_s1_stackM216_free_k0.{2,3}.json`, logs `results/cosmo3-pk-s3-{mocks-s1,infer-stackM216-s1-k*}.out`; 344 s for
  the mocks, 291 / 294 s per fit on the shared node). Same emulator, same starts, no model-error covariance and no k^2 term in either seed
  (`C3P_MODERR` unset, `C3P_K2=0`):

| S3 control, k_max (dof) | Omega_m | sigma_8 | h | a (noise) | chi^2 best | R-hat |
|---|---|---|---|---|---|---|
| seed 0, 0.2 (16) | 0.3189 +- 0.0036 (+1.0) | 0.8006 +- 0.0146 (-0.5) | 0.6645 +- 0.0060 (-1.5) | 1.00 | 13.0 | 1.002 |
| seed 0, 0.3 (24) | 0.3195 +- 0.0033 (+1.3) | 0.7961 +- 0.0115 (-1.0) | 0.6672 +- 0.0055 (-1.2) | 0.98 | 23.1 | 1.000 |
| seed 1, 0.2 (16) | 0.3170 +- 0.0035 (+0.5) | 0.8015 +- 0.0222 (-0.3) | 0.6714 +- 0.0058 (-0.4) | 0.97 | 29.2 | 1.014 |
| seed 1, 0.3 (24) | 0.3184 +- 0.0033 (+1.0) | 0.8243 +- 0.0178 (+0.9) | 0.6746 +- 0.0056 (+0.2) | 0.96 | 43.9 | 1.005 |

  Read: (a) **h is realisation scatter, not a bias**: it flips from -0.009 / -0.006 (seed 0) to -0.002 / +0.001 (seed 1). The Abacus
  stack's h (0.661-0.665, -0.009 to -0.012) sits at the low edge of the controls' scatter (1.5-2 sigma beyond their mean), so it stays a
  mild tension attributable to the spectrum / IC items, not to the ladder. (b) **Omega_m is high in all four control fits** (+0.5 to
  +1.3 sigma, mean +0.0033 over the two independent seeds, ~1.4 sigma of the two-seed mean): a pipeline Omega_m bias of order +0.003
  cannot be excluded at this volume. The Abacus Omega_m (0.3212-0.3247, +0.006 to +0.0095) is 1-2 sigma beyond even that, so about half
  of the Abacus Omega_m offset is at most the pipeline's and the rest is beyond it. (c) **sigma_8 is unbiased**: 0.796 (-1.0) and 0.824
  (+0.9) at k_max 0.3, 0.801 / 0.802 at 0.2. The seed-to-seed spread at 0.3 (0.028) is 1.5-2x the per-fit error, consistent with (e).
  The Abacus 0.786 is at the low edge of that range: the "-1 sigma" reading is a realisation-level statement, not a tension.
  (d) **Correction to the paragraph above**: the sigma_8 posterior WIDTH varies with the realisation (0.0115 to 0.0222 across the four
  control fits, set by where the 6-coefficient degeneracy lands), so the Abacus width (+-0.023) is inside the controls' own range and is
  NOT evidence of a mixing / model-error width; withdraw that reading. (e) **chi^2 is realisation-dependent and high on seed 1** (29/16,
  44/24; p ~ 0.02 / 0.008 if the covariance were right) with no model-error term in the likelihood: at 27 Gpc^3 the stacked data noise
  (~1/15 of one box's) is at or below the emulator's held-out error (log P0 within 1e-3 beyond the first bin), so the quoted errors are
  modestly underestimated and the chi^2 of any one stack cannot be used to rank tracers at the 20-dof level. The 9.53 model-error
  covariance (`C3P_MODERR`) exists for HEFT and is the fix; it has to be built for the ladder's 7 channels before a chi^2 comparison
  at this volume means anything.

### 7.57 (2026-11-02) Potential Gradient Descent (Dai, Feng & Seljak 2018, arXiv:1804.00671) on our forward: power yes, phases no

User: "Read https://arxiv.org/html/1804.00671v1 and consider how this relates to the methods we have tried. Can we improve using this?"

**The paper.** A post-processing correction for fast PM codes (10-40-step FastPM on a 1-2x mesh): after the last step every particle
is displaced ONCE, velocity-free ("infinite viscosity"), along the gradient of a band-passed version of the simulation's own potential,
`S = alpha grad [O_l O_s grad^-2 delta]`, `O_l = exp(-k_l^2 / k^2)` (removes the large-scale force), `O_s = exp(-k^4 / k_s^4)` (removes
mesh artefacts); three parameters `(alpha, k_l, k_s)` fitted to a reference simulation by a Gaussian P(k) likelihood with
`sigma_k = 0.1 P(k)` (deliberately NOT the mode-count error, which would over-weight small scales), with empirical scaling relations in
the mesh spacing Delta and `alpha(a) = alpha_0 a^mu` for `0.3 < Delta < 1` Mpc/h (ours is 1.95 at 1x, outside the fitted range; the
relations put `k_l ~ 1.2-1.5` h/Mpc, i.e. the paper corrects scales above our whole band of interest). Claimed on Illustris-3:
10-step FastPM within 5% of the reference matter power to k = 10, the cross-correlation at the smallest scales up from ~0.80 to ~0.95,
halo profiles of `M > 10^13.5` sharpened; an EGD variant mimics baryonic pressure (not relevant here: our references are DM-only), and
a non-differentiable radial-flow baseline. The authors' own framing: the parameters are "astrophysical nuisance" values, resolution-,
step-count- and redshift-dependent, to be recalibrated whenever any of those change.

**What in this repo is the same object.** (i) The band-passed potential of the paper is the well depth of the virial kick (7.56 c, h):
`Phi_R - Phi = (G_R - 1) Phi` is a Gaussian high-pass of the same potential, read at the same particles; the kick applies it as a
RANDOM line-of-sight velocity width (a stochastic term, modelled in expectation), PGD as a DETERMINISTIC real-space displacement.
(ii) The production T(k) nuisance (SUMMARY 14-16: degree-3 polynomial in `lambda_disc`) is the linear, field-level version of the
same amplitude correction. (iii) The P3M-in-haloes stencil (P3M_HALO_CORRECTION_DESIGN 10-11) is the dynamical, physics-based
alternative: a short-range pair force inside the steps. (iv) The convf short-range Gaussian sum already IS a band-passed potential
(`multilevel_conv`, `short_range_gsum`): a production PGD would be one reweighted short-range pass + one gradient + one gather at the
output epoch, chunk-parallel and FFT-free, with an explicit-transpose VJP -- cost of order one force evaluation, i.e. ~1/12 of the
dynamics. So the question was never cost; it was whether the displacement carries information.

**Measured (harness `investigations/abacus_pgd_test.py matter 3001`, `AV_RES=256|512`; results
`results/abacus_pgd_matter_ph3001{,_r512}.json`; figure `figures/abacus_pgd_test.png`).** The paper's PM displacement applied once to
our cached evolved state of ph3001 (7.56 a: the production dynamics, 2LPT a = 0.1, 12 BullFrog steps, CIC, z = 0.2) with the
potential of our OWN deposit, `S = -alpha grad[O_l O_s phi]`, `grad^2 phi = delta` (this `alpha` multiplies `grad phi` in Mpc/h; the
paper's `alpha_PM = alpha / (1.5 Omega_m)`), scored per shell against the Abacus 3% subsample in REAL space (r and the shot-subtracted
power ratio), 72 combinations at 1x (`k_l` 0.2-0.8, `k_s` 1-3, `alpha` 0.02-0.8; rms displacement 0.1-7 Mpc/h) and 18 at 2x. CPU only
(the node's GPU carried another session's run), 4 + 8 min.

| ph3001, real space | 0.2-0.25 | 0.25-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.8 | 0.8-1 | 1-1.2 |
|---|---|---|---|---|---|---|---|---|
| 1x untouched: P/P_A | 0.948 | 0.924 | 0.886 | 0.832 | 0.781 | 0.707 | 0.615 | 0.530 |
| 1x untouched: 1 - r | 3.4e-3 | 5.6e-3 | 9.9e-3 | 1.75e-2 | 2.7e-2 | 4.7e-2 | 7.9e-2 | 0.120 |
| 1x + PGD k_l 0.35 k_s 1.6 alpha 0.1: P/P_A | 0.990 | 1.000 | 1.016 | 1.029 | 1.032 | 1.016 | 0.985 | 0.959 |
| same: 1 - r | 3.6e-3 | 6.2e-3 | 1.22e-2 | 2.40e-2 | 4.1e-2 | 7.4e-2 | 0.128 | 0.187 |
| 1x + PGD k_l 0.35 k_s 3 alpha 0.05: P/P_A | 0.980 | 0.979 | 0.982 | 0.984 | 0.987 | 0.987 | 0.984 | 0.990 |
| same: 1 - r | 3.5e-3 | 5.9e-3 | 1.09e-2 | 2.04e-2 | 3.3e-2 | 5.9e-2 | 0.102 | 0.153 |
| best 1 - r of all 72 (k_l 0.8, alpha 0.02 = 0.02 Mpc/h rms) | 3.4e-3 | 5.6e-3 | 9.9e-3 | 1.76e-2 | 2.8e-2 | 4.7e-2 | 8.1e-2 | 0.121 |
| 2x untouched: P/P_A | 1.002 | 0.994 | 0.980 | 0.959 | 0.936 | 0.898 | 0.845 | 0.793 |
| 2x untouched: 1 - r | 5.2e-4 | 7.9e-4 | 1.29e-3 | 2.17e-3 | 3.4e-3 | 5.9e-3 | 1.06e-2 | 1.71e-2 |
| 2x + PGD k_l 0.8 k_s 1.6 alpha 0.1: P/P_A | 1.008 | 1.004 | 1.000 | 1.007 | 1.030 | 1.086 | 1.164 | 1.229 |
| same: 1 - r | 6.3e-4 | 1.06e-3 | 2.28e-3 | 5.0e-3 | 9.4e-3 | 1.9e-2 | 3.5e-2 | 5.3e-2 |
| 2x + PGD k_l 0.8 k_s 1.6 alpha 0.05 (mildest): 1 - r | 5.3e-4 | 8.0e-4 | 1.36e-3 | 2.39e-3 | 4.0e-3 | 8.1e-3 | 1.6e-2 | 2.7e-2 |

**Reading.**
1. **PGD restores the POWER completely, at zero cost**: at 1x one displacement of 0.6 Mpc/h rms (k_l 0.35, k_s 1.6, alpha 0.1)
   takes the real-space ratio from 0.89 / 0.83 / 0.78 / 0.71 at 0.3-0.4 / 0.4-0.5 / 0.5-0.6 / 0.6-0.8 to 1.02 / 1.03 / 1.03 / 1.02; a
   gentler one (k_s 3, alpha 0.05) holds it within 2% from k = 0.2 to 1.2. That is far more than the 2x mesh (0.98 / 0.96 at 3x the
   dynamics) or the P3M stencil (+1.5 points at 0.3-0.5 at 4-7x) give in power. The paper's claim reproduces on our forward.
2. **PGD never improves the PHASES, at either resolution, for any of the 90 settings.** The best 1 - r in the whole scan is the
   untouched forward's to three digits (reached only as alpha -> 0); every setting that fixes the power makes 1 - r WORSE (1x: 9.9e-3 ->
   1.1-1.2e-2 at 0.3-0.4, 1.75e-2 -> 2.0-2.4e-2 at 0.4-0.5; 2x: 1.3e-3 -> 2.3e-3 and 2.2e-3 -> 5.0e-3 for the setting that flattens
   the power to k 0.5, and the mildest setting already costs 5-10%). At 2x the optimum alpha is half the 1x one (the finer mesh
   resolves deeper wells) and alpha 0.2 overshoots into decorrelation (1 - r 0.06 at 0.3-0.4). The paper's r gain (0.80 -> 0.95 at
   its smallest scales, 10-step FastPM at k ~ 5-10) does not transfer: our 12-step production run already has r 0.98 at k 0.5, and
   what it lacks there is sub-mesh information the band-passed mesh potential does not contain; moving particles along it adds
   power with the wrong phases.
3. **So PGD is a nonlinear transfer function.** It does for the power exactly what the production T(k) nuisance does linearly, at the
   price of a small phase loss the linear T(k) does not incur, and with the same inference hazard: fitted or sampled `(alpha, k_l,
   k_s)` would absorb the forward's amplitude deficit and open the alpha-sigma_8 direction (the 9.51 kernel-sigma_8 degeneracy again;
   CLAUDE.md "prior arbitrage"). Judged by the standing rule -- k-resolved r, never P alone -- it is not an improvement to the
   forward. Contrast the virial kick, which is the same band-passed potential applied as a stochastic width: that one improved r in
   redshift space (0.939 -> 0.972 at 0.4-0.5, 7.56 c) because the missing orbital motion IS zero-mean random and the kick damps the
   wrongly coherent power; the missing real-space collapse is deterministic and its phases are unknown to the 1x field, so the same
   object applied as a displacement cannot help. The corrections that DO add information are the ones that resolve the sub-mesh
   dynamics: the 2x force mesh (1 - r 2e-3 at 0.4-0.5), the P3M pair force (0.93-0.985 of baseline 1 - r), a learned sub-mesh map
   (map2map, CODE_AUDIT 2026-11-02) -- all of them act during the steps, not once at the end.

**Where PGD could still be used, and where not.** Not in the inference forward (no r gain; a new nuisance direction). Possibly for
products that are scored on one-point or profile statistics rather than phases -- a mock catalogue or an image that should show
NFW-like haloes, a halo finder run on evolved particles (the paper: profiles of `M > 10^13.5` improve, satellites appear at the wrong
positions; P3M 10.9 found the production 1x finds 46% of >= 1e13 haloes) -- and none of our tracers works that way (the S3 ladder
selects in Lagrangian space; HEFT advects operators and absorbs amplitude in its coefficients). The galaxy-level test (HEFT residual
on a PGD-sharpened deposit) was not run: with matter r unchanged there is no mechanism by which r_gg improves. **Verdict: do not
build it. The record now shows the reason, so it does not have to be re-derived.**

**(b) The velocities, from the same potential (user: "this can improve the power spectrum and give us something to motivate our
virial kick. Can we update the velocities in a well-motivated way with PGD too? Show real and redshift space P(k) and r(k) with and
without PGD").** `abacus_pgd_test.py rsd 3001` (`PG_SET=0.35,1.6,0.1`, the power-flattening displacement, |S| 0.59 Mpc/h rms);
`results/abacus_pgd_rsd_ph3001.json`; figure `figures/abacus_pgd_rsd.png`. Two candidate velocity updates from the one band-passed
potential `psi = O_l O_s phi`: COHERENT, the line-of-sight velocity the displacement's own growth implies (`D_extra = nu S_z`, nu
0.5-1 -- the paper's alpha(a) has d ln alpha / d ln a of order -1, so there is no first-principles nu; scanned); VIRIALISED, a random
isotropic dispersion from the well depth at the displaced position, `sigma_i^2 = alpha_v^2 max(-psi(x_i + S_i), 0) / 3` -- the 7.56
kick with the PGD band in place of `Phi_R - Phi` -- applied in expectation (24 equal-count sigma bins, one LOS Gaussian kernel per bin).
Redshift space is our RSD positions `s = x + v_z / (aH)` with the same S added (S is a real-space displacement; the RSD shift is along z
and additive), scored against Abacus's particles in redshift space: the monopole ratio, `(P2/P0)_ours - (P2/P0)_Abacus`, and r.

| ph3001, 1x, z = 0.2 | 0.2-0.25 | 0.25-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.8 |
|---|---|---|---|---|---|---|
| REAL baseline: P / 1-r | 0.948 / 3.4e-3 | 0.924 / 5.6e-3 | 0.886 / 9.9e-3 | 0.832 / 1.7e-2 | 0.781 / 2.7e-2 | 0.707 / 4.6e-2 |
| REAL + PGD: P / 1-r | 0.990 / 3.6e-3 | 1.000 / 6.2e-3 | 1.016 / 1.2e-2 | 1.029 / 2.4e-2 | 1.032 / 4.1e-2 | 1.016 / 7.4e-2 |
| RSD baseline: P0 / dP2 / 1-r | 1.157 / +0.30 / 9.3e-3 | 1.216 / +0.42 / 1.7e-2 | 1.282 / +0.56 / 3.3e-2 | 1.342 / +0.72 / 6.1e-2 | 1.372 / +0.84 / 9.6e-2 | 1.371 / +0.96 / 0.15 |
| RSD + PGD, velocities untouched | 1.160 / +0.24 / 7.7e-3 | 1.241 / +0.32 / 1.4e-2 | 1.353 / +0.42 / 2.9e-2 | 1.490 / +0.52 / 5.7e-2 | 1.605 / +0.61 / 9.4e-2 | 1.716 / +0.68 / 0.16 |
| RSD + PGD + coherent nu 1 | 1.122 / +0.19 / 6.4e-3 | 1.192 / +0.27 / 1.2e-2 | 1.295 / +0.37 / 2.5e-2 | 1.420 / +0.49 / 5.1e-2 | 1.523 / +0.58 / 8.6e-2 | 1.621 / +0.66 / 0.15 |
| **RSD + PGD + virialised, alpha_v = 1** | **0.993 / -0.01 / 4.5e-3** | **0.997 / -0.02 / 7.8e-3** | **1.006 / -0.02 / 1.5e-2** | **1.009 / -0.04 / 2.9e-2** | **1.001 / -0.06 / 5.0e-2** | **0.967 / -0.10 / 8.9e-2** |
| RSD + PGD + virialised, alpha_v 0.8 | 1.045 / +0.07 / 4.7e-3 | 1.068 / +0.09 / 8.3e-3 | 1.099 / +0.11 / 1.6e-2 | 1.127 / +0.11 / 3.2e-2 | 1.138 / +0.11 / 5.5e-2 | 1.121 / +0.08 / 9.7e-2 |
| RSD + PGD + virialised, alpha_v 1.2 | 0.939 / -0.09 / 5.1e-3 | 0.926 / -0.12 / 8.9e-3 | 0.918 / -0.15 / 1.7e-2 | 0.903 / -0.18 / 3.1e-2 | 0.883 / -0.22 / 5.1e-2 | 0.840 / -0.27 / 8.8e-2 |
| RSD, 7.56 kick alone (R 8, alpha 0.6), no PGD | 0.950 / -0.03 / 4.6e-3 | 0.927 / -0.04 / 7.9e-3 | 0.899 / -0.03 / 1.5e-2 | 0.852 / -0.03 / 2.9e-2 | 0.798 / -0.04 / 4.7e-2 | 0.714 / -0.07 / 8.0e-2 |
| RSD + PGD + 7.56 kick (R 8, alpha 0.6) | 0.949 / -0.10 / 5.0e-3 | 0.946 / -0.14 / 8.9e-3 | 0.955 / -0.16 / 1.7e-2 | 0.961 / -0.19 / 3.2e-2 | 0.958 / -0.21 / 5.4e-2 | 0.932 / -0.24 / 9.5e-2 |
| RSD, virialised on the PGD band alpha_v 1, no PGD | 1.002 / +0.08 / 4.8e-3 | 0.990 / +0.11 / 8.2e-3 | 0.963 / +0.14 / 1.5e-2 | 0.913 / +0.17 / 2.8e-2 | 0.853 / +0.17 / 4.6e-2 | 0.759 / +0.13 / 7.8e-2 |

**Reading.**
1. **PGD on its own makes redshift space WORSE in amplitude** (monopole 1.34 -> 1.49 at 0.4-0.5): it adds the missing real-space
   power while the velocities keep the forward's excess coherent RSD power (7.56 a: +25-35% at k 0.3-0.5 from the missing orbital
   dispersion). It trims the quadrupole excess a little (+0.72 -> +0.52) and r a little (6.1e-2 -> 5.7e-2).
2. **The coherent velocity update does almost nothing** (nu = 1: monopole 1.42, quadrupole +0.49, 1 - r 5.1e-2): consistent with
   7.56 b, where the coherent velocity was already right to 3% and the missing piece is zero-mean orbital motion. There is no
   first-principles nu anyway. Discard.
3. **The virialised update from the same potential, with the virial theorem's own coefficient (alpha_v = 1), is the answer**: PGD +
   `sigma_i^2 = -psi(x_i + S_i) / 3` gives the redshift-space monopole within 1% from k 0.2 to 0.6, the quadrupole within +-0.04 to
   k 0.5 (-0.06 at 0.5-0.6), and 1 - r 1.5e-2 / 2.9e-2 at 0.3-0.4 / 0.4-0.5 -- HALF the baseline's (3.3e-2 / 6.1e-2) and EQUAL to the
   7.56 kick's (1.5e-2 / 2.9e-2), which the 7.56 kick reached while leaving the monopole at 0.90 / 0.85. alpha_v 0.8 and 1.2 bracket
   it on both sides in monopole and quadrupole together, so alpha_v = 1 is the optimum, not a coincidence of one statistic. In
   redshift space the PGD displacement costs NOTHING in r: the real-space phase loss of (a) is below the velocity-dispersion damping
   that sets the RSD phases. At 0.1-0.2, 1 - r 1.6e-3 / 4.3e-3 -> 9.4e-4 / 2.3e-3, also equal to the 7.56 kick.
4. **The pieces are not interchangeable**: the 7.56 kick (R 8, alpha 0.6) on top of PGD over-damps (0.96, quadrupole -0.19) because
   the displaced particles sit in deeper R = 8 wells; the PGD-band dispersion WITHOUT the displacement under-damps (0.91, +0.17). The
   displacement and the dispersion have to come from the same band-passed well, read at the displaced position. That is the physical
   model: the collapse the 1x mesh could not follow, as a contraction into the unresolved well plus the virial dispersion of its
   depth -- one potential `psi`, one band `(k_l, k_s)`, one displacement amplitude alpha, NO free velocity amplitude.
5. **What this changes in the verdict of (a).** For the inference forward the quantities that matter are the redshift-space galaxy
   field's P0, P2 and r at k <= 0.5. PGD + virialised velocity leaves r where the 7.56 kick put it and makes P0 / P2 right in absolute
   terms, so the T(k) nuisance and the kick's empirical alpha = 0.6 would both be replaced by one calibrated, physics-shaped correction
   whose only empirical numbers are (k_l, k_s, alpha) = (0.35, 1.6, 0.1) at dx 1.95. Held, not sampled (the prior-arbitrage rule; the
   9.51 kernel-sigma_8 degeneracy). The real-space phase cost of (a) stands and is the price; whether it is visible in the galaxy
   likelihood at k <= 0.3 is the next measurement (the out-of-sample HEFT residual of `abacus_fog_oos` with PGD + the virialised width
   as the FoG model, both targets, then the P(k)-only posterior of 7.56 i with it held). Cost in the mosaic: one reweighted convf
   short-range pass + gradient + gather at each output epoch (the kick already reads a smoothed potential there), VJP by transpose.
6. **Not yet measured**: the 2x state in redshift space (host memory on the shared node with another session's run; the 1x state
   is the production spacing), the galaxy field, and the epoch dependence of (k_l, k_s, alpha) on the lightcone (the paper's alpha(a)).

**(c) Galaxy level, out of sample, HEFT and S3 (user: "Run the galaxy-level out-of-sample test with PGD + virialised width, try both
HEFT and S3").** `abacus_pgd_test.py oos PH` builds, per box and CPU-only (199 s, 11 GB host; the GPU carried another session's run),
the channels on the k <= 0.8 modes at the PGD-displaced redshift-space positions `s + S` (k_l 0.35, k_s 1.6, alpha 0.1): the 5 HEFT
operators (`C_pgd`) and their virialised-width smearing (`S_heft_pgd_vir`, 24 equal-count sigma bins, alpha_v on a 12-value grid
0.5-2.5), the S3 ladder's 3 cen hats + 3 sat hats + O_1 from the per-particle collapse weights of `abacus_tracer_validation.build`
(same barrier, tau, Hessian peak weight, `bvec`) -- the sat hats either with the ladder's OWN per-level widths at the displaced
positions (`lad_sat_own_pgd`) or with the virialised width (`S_lad_pgd_vir`). `oos_fit TRAIN TEST` is the 7.54 protocol verbatim
(hyperparameters by the pooled train residual over k 0.1-0.4, coefficients on the train boxes at k <= 0.4, scored per shell on the
test boxes), train 3000/3002/3004/3007/3011, test 3001/3003/3005/3009; `results/abacus_pgd_oos.json`, figure
`figures/abacus_pgd_oos.png`. The 7.54 references are re-fit in the same run from the same files.

| TEST band P_err/P_shot (k 0.1-0.4) | sat | bgs | sat: residual P2/P_shot at 0.3-0.4 / 0.4-0.5 / 0.5-0.6 / 0.6-0.8 | r(k) sat at 0.3-0.4 / 0.4-0.5 / 0.6-0.8 |
|---|---|---|---|---|
| HEFT, no FoG | 0.729 | 0.628 | +0.048 / +0.001 / -0.027 / -0.048 | 0.828 / 0.777 / 0.675 |
| HEFT + mixture (production) | 0.703 | 0.628 | +0.031 / -0.001 / -0.015 / -0.025 | 0.835 / 0.786 / 0.686 |
| HEFT + 7.56 virial kick (R 8; alpha 0.5, f_s 1.0 / 0.7) | 0.677 | 0.615 | +0.022 / +0.039 / +0.064 / +0.091 | 0.842 / 0.793 / 0.683 |
| HEFT + PGD, no FoG | 0.718 | 0.620 | +0.035 / -0.013 / -0.044 / -0.079 | 0.831 / 0.778 / 0.669 |
| **HEFT + PGD + virialised (alpha_v 1, f_s 0.7 / 0.5)** | **0.678** | **0.611** | **+0.005 / -0.004 / +0.000 / +0.002** | 0.842 / 0.792 / 0.681 |
| S3 ladder, own per-level FoG | 0.632 | 0.505 | +0.025 / +0.019 / +0.021 / +0.026 | 0.854 / 0.810 / 0.717 |
| S3 ladder + PGD, own FoG | 0.632 | 0.502 | +0.021 / +0.004 / -0.004 / -0.016 | 0.854 / 0.808 / 0.708 |
| S3 ladder + PGD + virialised (alpha_v 1.7 / 1.2) | 0.628 | 0.501 | +0.015 / -0.001 / -0.009 / -0.020 | 0.855 / 0.810 / 0.711 |

**Reading.**
1. **Residual power: no gain to speak of.** HEFT + PGD + virialised equals the 7.56 kick on sat (0.678 vs 0.677) and is 0.4% of shot
   noise better on bgs (0.611 vs 0.615); PGD alone buys 1% on either target; the ladder moves by 0.4% at most (0.632 -> 0.628, 0.505 ->
   0.501). r(k) is the 7.56 kick's to the third digit at every shell on both tracers. This is the matter-level result of (a) and (b) seen
   through the tracer: the fitted coefficients were already absorbing the forward's amplitude deficit, and the phases, which set r_gg,
   are not improved by a displacement along the mesh potential. The galaxy residual at k 0.1-0.4 is tracer-model error and
   stochasticity, not the matter amplitude.
2. **Shape of the residual: a real gain, and the thing the test was built to see.** On the satellite-rich target the residual's
   quadrupole with PGD + virialised is ZERO within +-0.005 of shot noise from k 0.3 to 0.8, where the 7.56 kick's grows to +0.04 /
   +0.06 / +0.09 above k 0.4 (the mixture's and the ladder's sit at +0.02-0.03). By the 7.54 criterion (an anisotropic residual = a
   wrong FoG model) the PGD-consistent width is the first HEFT FoG model whose error is isotropic to the edge of the measured range,
   with NO fitted kernel: alpha_v = 1 is chosen on both HEFT targets, the virial coefficient again. The f_s 0.5-0.7 is the un-kicked
   fraction HEFT still wants (the centrals, which the particle-level width over-damps -- the ladder's cen/sat split does this
   structurally and needs no f_s). On bgs the low-k damage of any particle-level width stays (0.86 of shot in the lowest shell vs
   0.71 without FoG), as in 7.56 f.
3. **The ladder prefers a LARGER virial coefficient on its sat hats (1.7 on sat, 1.2 on bgs)** because those hats stand for satellites,
   whose dispersion is the host's, not the per-particle matter dispersion of the PGD band; its own per-level widths do as well. So
   for S3 the displacement is the only part worth carrying (its residual quadrupole at 0.4-0.8 drops from +0.02 to ~0), and even
   that is marginal.
4. **Verdict for the forward.** PGD + virialised width replaces the 7.56 kick at equal residual power and equal r, with a residual that
   is isotropic to k 0.8 instead of 0.4 on satellite-rich samples, at the cost of one more band-passed potential pass -- and with the
   displacement amplitude alpha and the band (k_l, k_s) the only empirical numbers (held). Whether that buys anything in a posterior
   is a P0/P2 question at k_max 0.4-0.5, where the kick's anisotropic residual was the limiting model error (7.54, 7.56 e): the
   `cosmo3_pk` kdirect test with the PGD-consistent FoG held, at k_max 0.3 / 0.4 / 0.5, is the next measurement. At k_max 0.3
   nothing here predicts a change.

**(d) Field level (user: "generate field-level figures showing the impact on DM and galaxy density in real and redshift space").**
`abacus_pgd_test.py fields 3001` + `fields_figs 3001` -> `figures/abacus_pgd_fields_ph3001.png` (fields in
`$OUT3/ph3001_fields_pgd.npz`): a 160 Mpc/h zoom on the richest cluster of the test box, 6 Mpc/h slab, LOS vertical, every panel in
overdensity on one symlog scale per row; columns = Abacus truth / without / with / (with - without, smoothed 2 Mpc/h). Rows: dark
matter real (forward vs forward + PGD) and redshift space (vs forward + PGD + virialised, ONE draw, alpha_v 1); the HOD 'sat' and 'bgs'
galaxies real (HEFT at x vs at x + S, coefficients fit in-box) and redshift space (HEFT + 7.56 kick vs HEFT + PGD + virialised, the
train-box coefficients and hyperparameters of (c), one draw shared by both). The HOD draw was rebuilt with its real-space positions
kept and checked against the 7.5 cache (max |diff| 1e-7). What the picture shows:
* **Real space, matter**: PGD sharpens every filament and knot (red centres in the difference panel) -- except the richest cluster,
  whose core it HOLLOWS (blue centre, red ring): with one global alpha the deepest well's gradient (|S| of several Mpc/h) carries
  particles through the centre. Measured on the whole box: the 2000 densest base cells go 123 -> 167 in 1 + delta (+36%) while the
  single highest cell drops 505 -> 445. This is the overshoot that costs r in (a), localised: a one-shot displacement with a fixed
  coefficient cannot be right for every well depth; a depth-capped alpha (or the paper's O_s at a lower k_s) is the obvious knob,
  untested. The forward's low-density lattice striping (1 particle per cell) is untouched by PGD.
* **Redshift space, matter**: the forward shows the cluster as a compact blob where Abacus shows a 40 Mpc/h finger; forward + PGD +
  virialised draws the finger (mass moved from the centre along the LOS in the difference panel) and the smaller knots along the
  filament likewise -- the quadrupole fix of (b), seen.
* **Galaxies**: the HEFT fields follow the matter: a slight sharpening at x + S in real space (and the same hollowed core), and in
  redshift space a longer, thinner finger with PGD + virialised than with the 7.56 kick on both targets (red along the LOS above and
  below the cluster, blue at its centre) -- the shape change behind the isotropic residual of (c). The truth galaxy panels are the
  HOD's sparse counts (one galaxy per occupied cell saturates the scale); the model panels are the smooth HEFT fields.

**(e) PRD figure, real space, 1x / 2x / 1x + PGD (user: "Generate a figure showing the DM and Galaxy P(k) and r(k) in real space
using our 1x forward, 2x forward, and 1x + PGD. 4-panels. PRD-style").** `abacus_pgd_test.py real_gal 3001` at `AV_RES=256` (1x
and 1x + PGD) and `512` (2x) -> `results/abacus_pgd_real_gal_ph3001{,_r512}.json`: the HEFT model (5 operators at the forward's
real-space positions, coefficients fit in-box at k <= 0.4, no FoG) against the HOD galaxies at their REAL-space positions (the
HOD draw of the 7.5 cache, real positions kept), per shell: P_err / P_shot, r(k), and the Poisson-subtracted model / truth power
ratio. `prd_fig` -> `figures/abacus_pgd_prd_real.{png,pdf}` (house style `hyppm.plotting.style`, 7 x 5.9 in, SERIES blue / orange /
green = 1x / 2x / 1x + PGD, 'sat' solid / 'bgs' dashed): (a) matter P / P_Abacus, (b) matter 1 - r, (c) galaxy P_err / P_shot,
(d) galaxy 1 - r. Panel (c) is the Poisson-subtracted model / truth power ratio (user: "show me the power spectrum ratio, not
error"); it reads above 1 (1.03-1.14 in band on sat, 1.05-1.4 on bgs) for every forward alike because the centrals' noise is
sub-Poisson (the 0.646-of-Poisson floor of the chain env), so 1 / n_bar over-subtracts the truth -- read the three forwards
against each other, not against 1. P_err / P_shot per shell is in the JSON (the 7.57 c statistic).

| real space, ph3001 | sat band P_err/P_shot | bgs band | r_g (sat) at 0.3-0.4 / 0.4-0.5 / 0.6-0.8 | r_m at 0.3-0.4 / 0.4-0.5 |
|---|---|---|---|---|
| 1x forward | 0.656 | 0.633 | 0.894 / 0.877 / 0.839 | 0.990 / 0.983 |
| 2x force mesh | 0.634 | 0.611 | 0.899 / 0.887 / 0.868 | 0.9987 / 0.9978 |
| 1x + PGD | 0.670 | 0.630 | 0.891 / 0.869 / 0.811 | 0.988 / 0.976 |

  Read: in REAL space PGD is slightly WORSE than the untouched 1x forward at the galaxy level (sat +0.014 of shot noise, r_g lower at
  every shell above 0.3, bgs unchanged), while the 2x mesh is better on both targets (-0.022 / -0.022) with r_g 0.01-0.03 higher
  above k 0.4: the real-space phase cost of (a) carries through to the galaxies, and only the information added inside the steps
  (2x) helps. The matter panels are the (a) result on the same axes. This is the real-space half of the story; the redshift-space
  half, where PGD + virialised width earns its place, is (b)-(c).

**(f) Why the galaxy ratio is above 1, and what it has to do with the P(k) chains (user: "None of the galaxy powerspectra align with
the true abacus spectra, why? Could this be part of the reason for the bias and drift in our P(k) chains?").** The HEFT coefficients
are a least-squares fit, so in band P_model = P_HOD - P_err on average and the ratio of (e) is (P_HOD - P_err) / (P_HOD - 1/n_bar):
above 1 by exactly the margin by which the residual is sub-Poisson, times P_shot / P_clustering. The residual is 0.62-0.75 of Poisson
for every model on both samples (RSD, test boxes pooled: sat 0.65-0.78 rising with k, bgs flat at 0.63; real space 1x 0.62-0.77 sat,
0.63-0.66 bgs; 2x 0.62-0.64 / 0.60-0.62), so the offset is largest on the central-dominated sample (less clustering, halo exclusion)
and grows with k. The models carry the clustering power the fit can give them; the Poisson assumption is what does not align. The
chains do NOT subtract Poisson: their stochastic term is a^2 P_e(k) with P_e the mixture-HEFT residual measured on the train boxes
(`abacus_heft_fixed_a1.0177.json`, 0.646 of Poisson at k <= 0.2) and a free. The evidence that the same mismatch is in the chains is
the fitted a: on self-mocks every tracer returns a = 0.97-1.07; on the Abacus stack at k_max 0.3 the mixture needs 1.08, the free
kernel 1.13, the held virial kick 1.24 (chi^2 61/24) and the S3 ladder 0.58 -- the noise term filling or emptying to absorb a k-shaped
mismatch between the model's clustering spectrum and Abacus's (the forward's deficit, (a); each tracer's residual shape differing
from the mixture's P_e). **Test 1, the noise SHAPE freed (the 9.53 k^2 term, `C3P_K2=1`, same chains, `_k2` records):**

| Abacus stack, k_max | held virial: a / e / sigma_8 / chi^2 | S3 ladder: a / e / sigma_8 / chi^2 |
|---|---|---|
| 0.3, e held at 0 | 1.24 / -- / 0.8155 +- 0.007 / 61.2 | 0.58 / -- / 0.786 +- 0.023 / 34.5 |
| 0.3, e free | 1.29 / -0.019 +- 0.007 / 0.828 +- 0.009 / 53.7 | 0.57 / +0.05 +- 0.11 / 0.832 +- 0.042 (R-hat 1.30) / 34.8 |
| 0.2, e held at 0 | 1.18 / -- / 0.799 +- 0.014 / 36.4 | 0.65 / -- / 0.785 +- 0.017 / 23.0 |
| 0.2, e free | 1.10 / +0.08 +- 0.09 / 0.790 +- 0.016 / 37.3 | 0.87 / -0.43 +- 0.13 / 0.845 +- 0.028 / 11.1 |

  Read: for the HEFT + virial chain the noise shape is NOT the explanation -- a stays at +29%, chi^2 stays at 54/24, and the shape
  freedom is spent raising sigma_8 (+2.3 sigma): the clustering model's k-shape is what the data reject. For the ladder the noise shape
  IS load-bearing at k_max 0.2: a negative k^2 term (less stochastic power at higher k) takes chi^2 from 23 to 11/16 and moves sigma_8
  from 0.785 to 0.845 (+1.3 sigma), i.e. the ladder's "-1 sigma, clean chi^2" of 7.56 i is a statement about its assumed noise shape
  (the mixture-HEFT P_e), not about sigma_8; at 0.3 the extra parameter opens a degeneracy the chain does not resolve (R-hat 1.30).
  Each tracer needs its OWN residual spectrum shape in P_e (the ladder's is flatter and lower), or the model-error covariance of 9.53.
  **Test 2, the clustering deficit removed: the chain on the PGD + virialised forward**, whose matter power is flat to k 0.8 (a):
  the other session's `C3P_PGD=1` design (9.62: phi = (Omega_m, ln sigma_8, h, ln alpha), alpha_v 1, f_s 0.7, lognormal prior on alpha
  about 0.1, bias centre = the 7.57 c coefficients) run as a 5000-sim copy on the jupyter node's GPU (`cosmo3_pk_sat_pgdL`, two
  workers, 1.56 s per sim per worker; the 12k batch design 60717946 pending), then data, the design-vs-field-mock gate, the fit and
  the stack chains at k_max 0.3 / 0.2 with and without the k^2 term: appended below when it lands.

  **Result (2026-11-02 17:39; `results/cosmo3_pk_pgdL{,_k2}_stackA216_free_k0.{3,2}.json`, logs `results/cosmo3-pk-pgdL-*.out`,
  design `/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_pgdL`; absolute check at the data stage sigma_8 ratio 1.0023, skew +23;
  emulator held-out log P0 error 0.4% at k 0.094, 0.2% at 0.2, 0.1% at 0.35 against a stacked data error of ~0.5% / 0.3% / 0.2%;
  the 9.62 gate: the design's forward at the truth is 2-4% LOW in P0 at k 0.1-0.35 against the other session's field-level PGD mock on
  the same phases -- the two PGD implementations (`fog_sampled.make_pgd`, sampled kicks, FFT band-pass; the field chain's frozen-draw
  Gaussian-sum form) are not identical and should be reconciled by whoever owns 9.62; it does not touch the Abacus comparison):

| PGD + virialised forward, Abacus stack | Omega_m | sigma_8 | h | alpha | a | e | chi^2 / dof | R-hat |
|---|---|---|---|---|---|---|---|---|
| k_max 0.3 | 0.3288 +- 0.0049 (+2.8) | 0.8735 +- 0.0232 (+2.8) | 0.6716 (-0.2) | 0.032 +- 0.020 | 1.26 | -- | 63.0 / 24 | 1.06 |
| k_max 0.3, k^2 term | 0.3308 +- 0.0049 (+3.2) | 0.8848 +- 0.0188 (+4.1) | 0.6693 (-0.6) | 0.036 +- 0.013 | 1.31 | -0.024 +- 0.010 | 66.8 / 24 | 1.10 |
| k_max 0.2 | 0.3249 +- 0.0041 (+2.4) | 0.8326 +- 0.0116 (+2.1) | 0.6546 (-2.5) | 0.045 +- 0.009 | 1.16 | -- | 36.6 / 16 | 1.00 |
| k_max 0.2, k^2 term | 0.3252 +- 0.0047 (+2.1) | 0.8309 +- 0.0157 (+1.5) | 0.6552 (-2.4) | 0.045 +- 0.012 | 1.12 | +0.05 +- 0.11 | 39.0 / 16 | 1.03 |
| for reference: held virial (7.56 i), 0.3 / 0.2 | 0.3240 / 0.3205 | 0.8155 / 0.7990 | 0.668 / 0.659 | (0.6 kick) | 1.24 / 1.18 | -- | 61.2 / 36.4 | |

  **Reading: the PGD + virialised forward does NOT remove the bias; it is as biased or more.** (1) The chain drives the displacement
  amplitude to alpha = 0.03-0.045, 3-6 sigma below the 0.1 that the matter field (7.57 a) and the galaxy field (7.57 c) both selected
  and 2.4 sigma below the prior centre: the galaxy P0 / P2 at k <= 0.3 do not want the real-space power that PGD supplies. (2) With
  alpha ~ 0 the forward is the plain 1x + the virialised width, and the chain lands where the held-virial chain did -- the same noise
  excess (a 1.16-1.31 vs 1.18-1.24) and the same chi^2 (63-67 / 24, 37-39 / 16 vs 61 / 36) -- with sigma_8 higher still (+2.1 to +4.1
  sigma vs +1.1) because the alpha direction, degenerate with sigma_8 in P(k), lets the sampler trade a small alpha for a large
  sigma_8. The k^2 noise term changes nothing (e -0.02 at 0.3, unconstrained at 0.2). (3) Omega_m +2.1 to +3.2 sigma and h -2.5 sigma
  at k_max 0.2 are the offsets every tracer shows (7.56 i, (f) above). So the k-shaped mismatch the chains absorb into a and sigma_8 is
  NOT the forward's real-space matter deficit -- restoring that power (which is what PGD does, and which the field-level tests
  confirmed at the matter and galaxy level) makes the P(k) posterior worse, not better. What remains on the list for the common
  offsets: the IC amplitude / radiation item (+1.9% in Abacus's sigma_8, hyppm_abacus_s3_pk), the growth and velocity model at
  z = 0.2 against Abacus, the stochastic model's shape per tracer ((f), test 1), and the emulator error at 27 Gpc^3 (9.54-9.56); the
  5000-sim 4-D emulator's 0.4% at k 0.1 is comparable to the stacked data error and inflates chi^2 but cannot make +8% in sigma_8.
  The 12k batch design (60717946) will tighten the emulator; it is not expected to change the sign of any of this.

  **Corner plots (user: "show as a corner plot"; `investigations/cosmo3_pk_corner_pgd.py tracers 0.3|0.2`, `alpha`):**
  `figures/cosmo3_pk_corner_pgd_tracers_k0.{3,2}.{png,pdf}` -- the PGD + virialised chain (green) against the mixture, the held virial
  kick and the S3 ladder in (Omega_m, sigma_8, h); `figures/cosmo3_pk_corner_pgd_alpha.{png,pdf}` -- the PGD chains at k_max 0.3 and
  0.2 in (Omega_m, sigma_8, h, alpha). What the pictures add: (1) at k_max 0.3 the PGD chain sits ABOVE every other tracer in sigma_8
  and Omega_m together, along the same Omega_m-h ridge, with the widest contours; (2) the alpha-sigma_8 panel is the degeneracy: alpha
  pinned at 0.03 with sigma_8 0.87 along a ridge that runs to alpha 0.13 / sigma_8 0.82; (3) the k_max 0.3 posterior is BIMODAL in
  alpha: 3.5% of the samples (one chain, 14% of its steps) sit in a second mode at alpha 0.129, Omega_m 0.318 (+0.6 sigma), sigma_8
  0.823 +- 0.006 (+2.3 sigma), h 0.655 (-2.1 sigma) -- i.e. at the PHYSICAL alpha the forward lands where the held-virial chain did
  (0.816), and the data prefer the alpha ~ 0 mode by the margin of a 3.5% visit rate; at k_max 0.2 no sample reaches alpha > 0.09.
  So the alpha -> 0 result is the data's choice between two modes, not a prior or a start artefact, and neither mode is unbiased.

**(g) Diagnosis: why the chains stay biased (user: "Diagnose why these chains still remain biased").** Three measurements, all on
the Abacus 216-box stack at k_max 0.3 unless stated; new harness switches in `cosmo3_pk.py`: `C3P_PULLS=<json>` (per-bin pulls of the
data against the emulator at a FIXED theta -- default the truth, `C3P_PULLS_PHI`, `C3P_PULLS_ALPHA` -- with (x, a[, e]) profiled under
the chain's own priors; records `results/cosmo3_pk_pulls_{fog,vir,pgdL,pgdLa03,s3}_stackA216_k0.3.json` and the two self-mock
controls `_stackM216_`), and `C3P_ONLY=P0|P2` (one multipole in the likelihood; `_P0only` / `_P2only` records).

*1. The pulls at the true cosmology.* chi^2 with (x, a) profiled: mixture 52, held virial 68, PGD + virialised (alpha 0.1) 89 (alpha
0.032: 117), S3 44 -- against the self-mocks' 25 and 21 (dof 24). The direct-simulation chi^2 of 7.56 e at the same point (no
emulator; `results/cosmo3-vir-kdirect-eval3.out`) is 39 (mixture) / 38 (held virial) / 26 (the best free kernel), so the EMULATOR
adds 13 (mixture, 12k sims) to 30 (virial, 12k) at the truth -- as much as the model error itself -- and the 5000-sim 4-D PGD
emulator more. Two data-vs-model features are common to every tracer and absent from both self-mocks:

| pulls at the truth, k | 0.044 | 0.069 | 0.094 | 0.119 | 0.145 | 0.170 | 0.195 | 0.220 | 0.245 | 0.270 | 0.295 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mixture, ln P0 | +2.3 | +2.0 | +1.3 | -0.6 | +1.7 | -0.5 | -0.0 | -1.0 | +0.3 | +0.5 | +2.3 |
| mixture, P2 | -0.4 | +1.6 | -0.4 | -1.4 | -1.9 | +0.4 | -0.0 | -1.3 | -0.9 | -1.3 | -1.7 |
| held virial, ln P0 | +0.6 | -0.6 | -1.7 | -2.6 | +2.4 | +0.6 | +1.9 | -0.3 | -0.3 | -1.6 | -0.1 |
| held virial, P2 | -0.5 | +0.6 | -1.5 | -2.7 | -3.6 | -0.9 | -1.2 | -2.1 | -0.1 | +0.6 | +1.7 |
| S3 ladder, P2 | -0.8 | +0.4 | -1.8 | -2.3 | -2.7 | +0.7 | +1.4 | -0.1 | +0.5 | +0.5 | -0.2 |
| PGD + virialised (alpha 0.1), P2 | +0.3 | +2.1 | +1.4 | -3.2 | -3.2 | -2.7 | -1.6 | -2.8 | -1.9 | +0.4 | +0.6 |
| virial SELF-MOCK, P2 | -0.6 | -1.2 | -0.4 | -0.4 | -0.1 | +0.9 | -0.9 | +2.0 | +0.8 | -1.1 | -0.4 |

  (i) **The model's quadrupole is too high at k 0.1-0.25**: data - model P2 / P0 averaged over 0.09-0.25 = -0.003 (mixture), -0.007
  (virial), -0.0065 (PGD), -0.0036 (S3) against 0.004 per bin. On this satellite-rich sample P2 / P0 runs from +0.40 at k 0.02 through
  ZERO at k ~0.155 to -0.34 at 0.3 (Kaiser boost against FoG damping), so 0.3-0.7% of P0 is 10-20% of the quadrupole itself where it
  crosses zero: the model's zero-crossing sits at k ~0.16 against the data's ~0.154 -- too little damping (or too much Kaiser) at
  k 0.1-0.15 -- while above k 0.2 the forward's own galaxies (the self-mock) are MORE negative than Abacus's (-0.047..-0.43 vs
  -0.033..-0.34): the k-SHAPE of the quadrupole, i.e. of the FoG damping, differs from Abacus's for every held kernel. (ii) **The HEFT
  monopole is 0.4-1.4% low at k < 0.1** (mixture +2.3 / +2.0 / +1.3 at 0.044-0.094; PGD +2.4 at 0.044) and the 0.119 / 0.145 pair
  wobbles by -2.6 / +2.4 (virial; +1.7..+1.9 at 0.145 on the self-mocks too, so that bin is partly the emulator). The noise amplitude at
  the truth is 1.01 for the mixture (its chain's 1.08 is induced by the theta shift), 1.24 for the virial kick (its own residual
  shape), 0.64 for S3.

*2. One multipole at a time (`C3P_ONLY`).* P0 ALONE gives an unbiased sigma_8 -- mixture 0.815 +- 0.038 (+0.2 sigma, chi^2 10 / 12),
virial 0.813 +- 0.057 (+0.1, 21 / 12) -- six times wider, with Omega_m +1.2..1.6 sigma and h -1.2..-1.5 sigma (the self-mock
controls' own level). P2 ALONE gives sigma_8 0.805 +- 0.021 (mixture) / 0.815 +- 0.014 (virial), also unbiased, Omega_m unconstrained
and h -2.7 sigma (virial). **The +4.8 sigma (mixture) / +1.1 sigma (virial) sigma_8 bias exists ONLY in the combination.** That is
the classic RSD measurement: P0 fixes b^2 sigma_8^2 and P2 the anisotropy beta = f / b; the two lines cross where the model's P2 / P0
says they do, and a 10-20% error in a near-zero quadrupole at k 0.1-0.25 moves the crossing by 3-4% in sigma_8 while each multipole
on its own stays consistent with the truth. Which way it moves depends on the kernel: held virial (too little damping at 0.1-0.15)
+1.1 sigma; its kick freed (vir5, 7.56 i: alpha 0.76, f_s 0.67) -2.6 sigma; the 3-parameter kernel freed (fog6) +0.3 sigma +- 0.037;
the mixture held +4.8 sigma. The sigma_8 of every chain is therefore a statement about its FoG kernel's k-shape, not about the data.

*3. What it is NOT.* Not the forward's real-space matter deficit: PGD removes it and the chain gets worse (f). Not the noise shape
alone: the k^2 term leaves the virial chain unchanged (f, test 1). Not the pipeline: self-mocks are clean to 1 sigma. Not the linear
template above k 0.05 (9.48: CAMB residuals <= 0.9%), though the low-k monopole deficit of (ii) sits exactly where 9.48's remaining
1% lives and where a 216-box stack's error is 0.5%. The common Omega_m / h offset is a separate, milder item: P0 alone already shows
it at the self-mock level (+1.2..1.6 / -1.2..-1.5 sigma; the controls +1.0..1.3 / -1.2..-1.5 on seed 0) and runs along the
omega_m degeneracy (omega_m stays 0.141-0.145 vs 0.143); the combined fit's h -2 sigma comes with the P2 inconsistency (P2 alone:
-2.7 sigma). Candidate physics for the quadrupole shape, with sizes: the smooth-neutrino growth rate of Abacus (header f_growth
0.636 at z = 0.2 vs our LCDM 0.639: +0.5% in f, a third of the effect) and its cb-vs-total sigma_8 (0.8114 vs 0.8079); the forward's
coherent LOS velocity at z = 0.2 (7.56 b: regression slope 0.97, sign uncertain under errors-in-variables); and, the largest and the
one every held kernel shares, the FoG kernel's k-dependence (7.54 found the mixture anisotropic from k 0.1 at the field level).

*4. Where in k it switches on (`results/cosmo3_pk_{fog,vir}_stackA216_free_k0.{1,15}.json`).* At k_max 0.1 BOTH tracers are
unbiased in all three parameters (mixture: Omega_m +0.1, sigma_8 +0.8, h +0.7 sigma, chi^2 6 / 8; virial +-0.1 / +0.4 / +0.7, 6.5 / 8),
with Omega_m +- 0.016 and sigma_8 +- 0.02-0.03. At k_max 0.15 the offsets are already there: mixture Omega_m +2.0, sigma_8 +2.6, h
-2.1 sigma (chi^2 16 / 12); virial +1.4 / +0.9 / -2.7 (19 / 12). So the whole pattern -- the sigma_8 bias AND the common Omega_m / h
offset -- enters through the two bins at k 0.119 and 0.145, exactly where the quadrupole pulls begin (-1.4 / -1.9 mixture, -2.7 /
-3.6 virial), where the monopole wobbles (-2.6 / +2.4 virial) and where the emulator misfits the self-mocks too (+1.7 / +1.9 at 0.145).
Those bins straddle the second BAO peak; the Omega_m-up / h-down direction is the one that moves the BAO scale in h / Mpc at fixed
omega_m, so a BAO-region mismatch (damping or phase of the wiggles in the model's multipoles, or the emulator's smoothing of them)
is the candidate for the common offset, on top of the quadrupole-shape item for sigma_8. A chain with the 0.119 / 0.145 bins masked,
or with the BAO wiggles marginalised, is the direct test (not run).

*What would fix it.* (a) For the posterior as it stands: the 9.53 model-error covariance (the chi^2 excess at the truth IS the
model-error budget; a 2-3 sigma "bias" against statistical errors that ignore it is the expected size), and P0-only or k_max 0.1
where everything is still clean (k_max 0.15 is already not). (b) For the model: a FoG kernel whose k-shape is validated against
Abacus's quadrupole at the 0.3%-of-P0 level over 0.1-0.25 -- the multipole-calibrated hyperparameters of 7.54 chosen with the LOW-k
shells and P2 in the objective, or the kernel sampled with a prior calibrated on other cosmologies (9.52) -- and Abacus's own growth
rate (smooth ncdm) in the forward. (c) For the emulator: the targeted designs of 9.54-9.56, since the global polynomial adds as much
chi^2 at the truth as the model error.
