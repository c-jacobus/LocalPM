# DESI_BGSANY_2x2x1_MAP.md -- lightcone MAP on REAL DESI DR1 BGS_ANY, 2 x 2 x 1 Gpc/h, chunk-local LPT-BC long range, HEFT + FoG

**Date:** 2026-10-15/16. **Run:** tag `lcmap_bgsany_2x2x1`, started interactively on one 40 GB node (nid001500, 6-hour
allocation), continued by `slurm/lc_map_bgsany_2x2x1_1node.sbatch` chunks. **Purpose of this file:** what was run, every
decision and why, the health checks, the result, and how to continue. Operational method: `LIGHTCONE_MAP_RUNBOOK.md`
sec 1 (unchanged, all defaults); the two new ingredients are the chunk-local long range (`LH_LR=lptbc`, first production
use) and the HEFT + FoG tracer on real data (first use on a lightcone with real data).

---

## 1. The volume: ATLAS's BGS_ANY R <= 1 Gpc/h sample

ATLAS's `cg_wiener/configs/desi_dr1_bgsany_r1000_rsd.yaml` (2026-10-14) is the DR1 `BGS_ANY` clustering sample (NGC + SGC,
`WEIGHT`, 18 random files per cap) cut to `z < 0.3661`, i.e. comoving `R <= 1000 Mpc/h` (Planck18): 4.81 M weighted galaxies,
`b_real(z)` 1.43 / 1.21 / 1.32 / 1.40 at z = 0.07 / 0.15 / 0.25 / 0.33 (ATLAS's truth-free shell estimator), solved there
as a BGS-only Wiener map with RSD on (`$B/desi_bgsany_r1000_rsd`, 16 posterior samples). `BGS_ANY` is the flux-limited
sample (3x the galaxies of `BGS_BRIGHT-21.5`, strongly z-dependent bias, no matching mock -- ATLAS's own caveats); the
earlier lightcone real-data runs here (`DESI_BGS_REAL_DATA_TEST.md`, `REALISTIC_HALO_MODEL.md` 7.17-7.19) used
`BGS_BRIGHT-21.5` on a 2 x 2 x 0.25 Gpc/h slab.

**Our volume**: the same transverse extent as the DESI slab and 4x its thickness -- `2000 x 2000 x 1000 Mpc/h`, equatorial
Cartesian axes, observer at the centre (`LH_OBSZ = 0.5`: |z| < 500 Mpc/h), `dx = 1.953 Mpc/h` -> `1024 x 1024 x 512` cells.
That holds the whole R <= 1 Gpc/h sphere within |dec| < 30 deg at R = 1000 and all of it within R < 500.

## 2. Data (`investigations/make_desi_bgs_data.py`, ATLAS gridding)

`MDB_CONFIG=.../desi_dr1_bgsany_r1000_rsd.yaml python make_desi_bgs_data.py 4 2 256 /pscratch/sd/c/cjacobus/desi_bgsany_2x2x1`
(JaxCosmo python, CPU, 182 s; the only change to the script is the `MDB_CONFIG` config override). Exactly the
`DESI_BGS_REAL_DATA_TEST.md` sec 1 recipe: observed redshifts, ATLAS's cached separable selection (cache hit
`BGS_ANY_6966a7220b56b7e5.zarr`), `alpha` over the footprint, `lambda = alpha N_ran`, `kappa = sum w^2 / sum w`, CIC deposit,
data `1 + delta_g = N_g / lambda`, noise density `n_eff = lambda / (kappa dx^3)`.

| quantity | value |
|---|---|
| galaxies inside the volume (weighted) | 4,371,044 of 4.81 M (NGC 3.55 M, SGC 1.26 M) |
| `kappa` | 1.470 |
| footprint fraction of the box / of the mid-plane | 0.193 / 0.516 |
| footprint fraction per R shell (0-500 / 500-800 / 800-1000 Mpc/h) | 0.23 / 0.24-0.27 / 0.29-0.30 |
| mean `n_eff` per R shell (h/Mpc)^3, R = 0-100 ... 900-1000 | 4.6e-2, 2.2e-2, 1.5e-2, 9.7e-3, 7.2e-3, 5.5e-3, 4.0e-3, 2.8e-3, 1.8e-3, 1.1e-3 |
| median `n_eff` over the footprint | 2.4e-3 |

Files: `/pscratch/sd/c/cjacobus/desi_bgsany_2x2x1_{nbar,data}.npy` (2.15 GB each), `_meta.json`; mid-plane footprint
outline for the renderer `/pscratch/sd/c/cjacobus/desi_bgsany_footprint_slice_iz254_258.npy`.

## 3. Configuration and the decisions behind it (`slurm/lc_map_bgsany_2x2x1_1node.sbatch`)

Everything not listed is the runbook default (tblur band to 0.4, draw-centred prior + pCN kicks, Wiener CR start, start
Fisher + refresh at 30% / 60%, L-BFGS, `LA_LS=fwd`, CIC / 2LPT at a = 0.1 / 12 steps, FFT-free ICs).

* **50-iteration schedule (`LA_ITERS=50`: 30-iteration band ramp 0.05 -> 0.4, then 20 held, coefficients profiled from
  iteration 30)**, not the slab's 100 -- 7.17's real-data length. The user asked for a run complete by the morning and the
  regular queue cannot be relied on for a same-night continuation. Measured on this node: one iteration costs ~290 s even
  with the line search accepting its first trial (forward + gradient ~130 s, one forward trial ~60 s, ~100 s of global
  work: diagnostics every 3rd iteration, pCN kick, L-BFGS, 2 GB state write), and each mass refresh (13 one-sided
  gradients) ~28 min. The 4.5 h left after setup hold ~44 iterations plus the two refreshes. History of the choice: launched
  at 100 (killed 4 min in, before the setup cache), relaunched at 60 (setup 2251 s incl. the start Fisher; iterations 0-1 at
  295 / 290 s), then stopped at iteration 2 and RESUMED from its saved state at 50 (23:22; `LA_AUTORESUME`, setup cache and
  `fisher_start.json` reused; the band at iteration 2 is 0.05-0.065 on either schedule, so nothing was redone). A dependent
  continuation chunk (job 59842891, `afterany` this allocation, the same launcher) finishes any iterations the 03:55 guard
  leaves and exits at once if none.
  Trap hit on the way: editing a launcher while a bash process is still executing it makes that bash parse shifted bytes
  (the aborted wrapper printed a 'syntax error' after its python child was killed); harmless here, but copy a launcher
  before editing it under a running job.

* **Layout: 4 x 4 x 2 chunks of C = 256, buffer B = 24, lite device mode** -- NOT 2 x 2 x 1 chunks of C = 512. The
  measured C = 512 chunk needs 65-73 GB on one GPU (GRAVITY_SPLIT_RESULTS "Buffer width with the chunk-local long range");
  this node's A100s have 40 GB. Same physical volume, same dx. A C = 256 + 24 chunk peaks at ~26 GB (lptbc, lite); 32 chunks
  in FULL device mode OOM even on 80 GB (today's `seqC_32`), so the launcher forces `LH_DEVCACHE=lite` for this layout.
  B = 24 is the gated knee with the local long range (errors < 1e-3 to k = 1.2; B = 16 is 3e-3).
* **`LH_LR=lptbc`**: one Dirichlet solve per chunk on its own coarse window, boundary values from the FFT-free IC's
  shared coarse LPT potential -- no global Poisson solve. Gated 2026-10-15 against the global solve (fields P - 1 <= 6e-4,
  1 - r <= 1.4e-5 to k = 0.8, gradient FD-exact); this run is its first production use. The IC's coarse levels are still
  global (the one remaining shared piece).
* **Tracer: HEFT + FoG, `LH_HEFT_MODE=channels`** (user default for new work since 2026-10-06). The 5 local operators
  (O_1, O_delta, O_delta2, O_s2, O_lap) in the MEAN-SUBTRACTED basis (`LH_HEFT_ORTHO=results/heft_meansub_constants_abacus.json`,
  adopted in 7.24: keeps c_1 from absorbing <d^2>, <s^2>), coefficients signed (`LA_TRACER_NONNEG=0`). AS LAUNCHED: held
  at c0 for the first 60% of the schedule and PROFILED after it (the code default `LA_TRACER_FROM=0.6`; 7.4 measured why
  profiling from the start fails), priors sd (0.5, 0.5, 1, 1, 5) about c0 (the 7.24/7.25 arm-C widths). AS FINISHED:
  held at c0 throughout (`LA_TRACER_FIXED=1`, from iteration 37) -- the profiled phase planted peaks, sec 5.
  * `c0 = (1, 0.3, 0, 0, 0)`: linear bias ~1.3, ATLAS's real-space b(z) for this sample. No HEFT calibration exists for a
    BGS_ANY-like population on the production forward (the only `heft_local` calibrations are LRG z = 0.5 and the
    satellite-rich sample, both on the periodic forward, which 7.23 showed does not transfer); the data-driven profile is
    the `DESI_BGS_REAL_DATA_TEST.md` sec 5 option A/B machinery. The startup absolute check `sqrt(P_data / P_mock)` says
    how far c0 is from the data before any fitting.
  * **FoG `f_s = 0.25`, `sigma_1 = 4 Mpc/h`, FIXED -- a guess, stated as such.** Not calibrated for BGS_ANY (7.20: the kernel
    switches itself off on a central-dominated BGS_BRIGHT sample; a flux-limited sample has more satellites). The kernel is
    bounded, `1 - f_s <= K <= 1`, so the worst case is a 1/(1 - f_s) = 1.33x IC compensation on LOS modes with
    k sigma >~ 1 (k >~ 0.25), and nothing at k_par = 0.
* **Noise / footprint**: the data's own `n_eff(x)` through `LH_NBAR_MAP` (footprint enters only through N^-1), real-space
  Gaussian likelihood `sigma^2 = gbar(r) kappa / lambda`.
* Cap and band stay at 0.4 (runbook 1.2) although the data are 10x denser than the slab's at low R: the cap is the
  forward model's validated band, not a noise statement.

## 4. Smoke test on this node (2 x 2 x 1 chunks of C = 256, mock, 4 GPUs, lite mode)

Tag `smoke_bgsany_cfg`: the launcher with `REAL=0 LH_NCH=2 LH_NZ=1 LA_ITERS=2 LA_SMOKE=1 LA_MASS_REFRESH=` (the exact
production environment, 4 chunks, one per GPU, the model's own mock). Exit 0 in 590 s: setup 280 s (3 calibration
forwards, truth + mock, response, Wiener start; cached), iteration 0 in 35 s, iteration 1 in 105 s (band jumped to 0.4 and
the profile ran: the 2-iteration smoke is not a fit). Health: sigma_8 0.8334 vs 0.8340 expected, evolved matter sigma 2.62
skew +22.2 max 476 in the observed region (the READ FIRST absolute checks), realisation IC kurtosis 0.00-0.01, A outside
1.00-1.06, gbar(r) 1.09 / 0.99 / 1.00 at 0.1 / 0.5 / 0.9 R_obs (c0's reference abundance ~1). Peak GPU memory 15-16.5 GB per
device (lite mode; a C = 256 + 24 chunk), so the 40 GB cards carry the 32-chunk layout with headroom (the per-chunk peak
does not grow with the chunk count; the host carries the parked IC windows, ~0.8 GB per chunk).
Note: the lptbc coarse windows (99 coarse cells = 773 Mpc/h) exceed the smoke's 500 Mpc/h thickness and wrap along z (the
driver warns); the production volume is 1000 Mpc/h thick and no window wraps.
Note: the `[tracer]` startup line still prints "prior sigma 0.5 about c0, c >= 0" -- that string is static; the profiled
coefficients at iteration 1 came out signed (`c_delta -0.53`), so `LA_TRACER_NONNEG=0` and `LA_TRACER_PRIOR_SD` are in effect.

## 5. The run (tag `lcmap_bgsany_2x2x1`, one 40 GB node, 4 GPUs, lite mode, started 2026-10-15 22:37)

**Startup (the checks every run must show, runbook sec 6):**
* IC build + 3 calibration forwards: 265 s; gbar(r) 0.98 / 0.98 / 1.00 at 0.1 / 0.5 / 0.9 R_obs; setup cached at ~430 s.
* ABSOLUTE: truth-draw sigma_8 0.8332 vs 0.8340 expected (0.999); lightcone matter in the footprint sigma 2.36, skew +21.3,
  max 649 -- a z ~ 0.2 nonlinear field, not a linear one.
* **Real-data band check** `sqrt(P_data / P_mock)` (data vs the model's own mock at c0 in the same footprint and noise), shells
  0.025 / 0.058 / 0.093 / 0.133 / 0.18 / 0.25 / 0.305 / 0.40 / 0.50 / 0.60-0.70:
  **1.01 0.98 0.99 0.98 0.97 0.97 0.97 0.96 0.94 0.67**. The reference bias ~1.3 reproduces BGS_ANY's clustering
  amplitude to 1-4% across the whole likelihood band before any fitting (the first BGS_BRIGHT run on the old ladder
  started at 0.83, `DESI_BGS_REAL_DATA_TEST.md` sec 3). The 0.6-0.7 shell (noise-dominated, OUTSIDE the k <= 0.4 band)
  has the data at 0.45 of the mock's power: the real sample loses small-scale power the model does not -- the model's
  centrals carry no velocity dispersion beyond the N-body's own, and the fixed FoG (f_s 0.25, 4 Mpc/h) smears only a
  quarter of the weight. A candidate for the next calibration, not for this fit.
* Start Fisher (7 one-sided gradients, ~130 s each): F = 307 / -78 / -57 / -3.8 / +1.66 / -0.17 for the shells
  0.003-0.025 / -0.058 / -0.133 / -0.305 / -0.70 / -2.8. Three non-positive shells below the last positive one (the Wiener
  start is locally non-convex there) were dropped and log-log interpolated, the runbook 1.3 rule; the 30% refresh
  re-measures at the iterate. (The DESI slab's start had one such shell.)
* Memory: GPU peak 24.7 GB (device 0) / 22.5 GB (1-3); host RSS 87 GB.

**Two diagnostic readings that need the right interpretation (seen during the run):**
* The whitened-response calibration at the start (3 calibration draws) came out `R_h = -15` with `S/N 0.00` in the two
  lowest shells (k < 0.02): on this footprint and data the start's response has no large-scale information, so the
  Wiener constrained-realisation start carries none either (model-vs-DESI r at the start 0.32 / 0.42 at k = 0.025-0.09),
  and `g ~ 1` there. Two consequences. (a) The MAP had to BUILD the large scales from the likelihood (it did: r 0.95
  from iteration ~9), with the refreshed Fisher reading F = 1.9e4 -> 6.8e4 at k < 0.005 against 307 at the start.
  (b) The Rao-Blackwellised estimate `x - g xi` over-subtracts a draw the fit has replaced, so the `obs ... A` line
  (estimate vs a prior draw) reads 1.26 / 1.25 / 1.23 at k = 0.025-0.13 while the REALISATION reads 0.96 / 0.96 / 0.93.
  Judge this run on the realisation lines (the runbook's health checks are defined on them; "x - g xi is not a
  calibrated MAP mean under the draw-centred prior" is runbook sec 8's open item). The low-k response calibration on a
  real footprint is an open item below.
* Kurtosis: +0.01 to +0.03 through the band ramp (iterations 0-27), +0.04 at iteration 30 (the first profiled step),
  **+0.27 at iteration 33**. The profiled vector at 30-33: c_1 1.08, c_delta 0.16-0.21, c_delta2 -0.09, c_s2 0.09-0.14,
  c_lap 2.6-2.8 (prior sd 5). Watch item: the k^2 term's coefficient and the IC non-Gaussianity rose together right
  after the profile switched on -- the 7.25 mechanism (profiled bias terms at a MAP absorb reconstruction error) seen
  at the IC level. **Iteration 36: +0.73** (0.04 -> 0.27 -> 0.73 in six profiled iterations; c = 1.08, 0.17, -0.10, 0.15,
  2.73). That is the peak-planting trajectory (the runbook's failures ended at +23 / +42), and the profile is the only
  change at iteration 30 that touches the small-scale IC gradient (the refreshed mass and the kicks are the runbook's;
  the band was already 0.39). **Remedy applied at 02:58 (7.25: hold the bias terms at a MAP): the driver was stopped and
  resumed from its saved state (iteration 37) with `LA_TRACER_FIXED=1`, coefficients HELD at c0 = (1, 0.3, 0, 0, 0)** --
  the reference whose absolute check matched the data to 1-4%. The launcher's default is now `LA_TRACER_FIXED=1`
  (`=0` restores the profiled arm, for the mock twin), and the continuation chunk was resubmitted (job 59848421) so
  the chain is consistent. Whether the held phase relaxes the kurtosis is recorded in the result section.

**Result on this node (iterations 0-40 of 50; the guard stopped the run after iteration 40 at 03:39 with 17 min left; the
continuation chunk 59848421 resumes at 41 when the regular queue runs it).** Per-iteration cost 110-320 s (112 s without a band stop, 240-310 s with
one; the two refreshes ~29 min each); GPU peak 25 GB per device; host RSS 116-149 GB (oscillating, not growing).

| k shell | 0.025-0.058 | -0.093 | -0.133 | -0.18 | -0.25 | -0.305 | -0.40 |
|---|---|---|---|---|---|---|---|
| model galaxies vs DESI, r (it 40) | 0.95 | 0.94 | 0.92 | 0.89 | 0.82 | 0.72 | 0.57 |
| sqrt(P_model / P_data), footprint (it 40) | 0.90 | 0.92 | 0.89 | 0.86 | 0.82 | 0.76 | 0.68 |
| realisation IC amplitude inside the footprint (it 40) | 0.95 | 0.96 | 0.92 | 0.85 | 0.80 | 0.71 | 0.68 |
| realisation IC amplitude outside | 1.01 | 1.01 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Against the BGS_BRIGHT-21.5 slab runs (`DESI_BGS_REAL_DATA_TEST.md` sec 2, 7.17): the same r to k = 0.13, a little
higher at 0.18-0.3 (0.83 / 0.74 vs 0.89 / 0.85 at 75 iterations there; this run is at 39 of 50 and 10x denser at low R),
with the IC amplitude inside the footprint 0.95-0.96 at k < 0.1 (the hod run: 0.97 / 0.93; the old ladder: 0.90 / 0.87)
-- the reference bias 1.3 leaves little for the ICs to absorb at large scales. Mid-band shrinkage 0.68-0.80 at
k = 0.18-0.4 is of the same size as every real-data run so far.

**IC excess kurtosis** (the peak-planting detector): 0.00-0.03 through the band ramp; 0.04 at iteration 30; +0.27 (33) and
+0.73 (36) under the PROFILED coefficients (c_lap 2.7); **+0.51 at 39 and +0.50 at 40 under held c0** -- reversed, then
flattening (the planted small-scale structure is now held by the band-0.4 likelihood and the draw-centred prior at a lower
level; watch the continuation chunk's values). The
profiled phase was the cause, as diagnosed; the chain continues held. The model-space fit did not lose anything from
holding c0: r identical at every shell, galaxy amplitude HIGHER at k > 0.1 (0.90-0.61 vs 0.88-0.47 at the same phases).

**Where the IC non-Gaussianity sits (2026-10-16 morning, `results/four_panel_lcmap_bgsany_2x2x1.png`, from the
iteration-40 frames; `investigations/plot_bgsany_four_panel.py`):** it is LOCAL to the near zone. On the equatorial IC
slab (2 Mpc/h smoothing, units of its own std), inside the footprint by distance from the observer:

| R [Mpc/h] | 0-150 | 150-300 | 300-600 | 600-1000 |
|---|---|---|---|---|
| pixels with abs(delta_L / sigma) > 3 | 5.1% | 2.6% | 0.16% | 0.09% |
| excess kurtosis | +2.4 | +5.8 | +0.36 | +0.09 |
| std of the smoothed slab | 1.52 | 1.30 | 0.93 | 0.87 |

A Gaussian field has 0.27% beyond 3 sigma and kurtosis 0. The saturated -3 sigma / +3 sigma spots visible within
~200 Mpc/h of the observer (the NGC wedge just left of and below it) carry the whole-slab kurtosis; beyond 300 Mpc/h the
ICs are Gaussian. That is where BGS_ANY is densest (n_eff 1e-2 to 5e-2, shot noise 10-50x smaller than at R ~ 1 Gpc/h),
so the likelihood is stiffest there and any small-scale model error (the k = 0.6-0.7 excess, the fixed FoG, a bias that
is really z-dependent) is paid for with the ICs. The observer also sits at the corner of 8 chunks. Decider: the mock twin
(`REAL=0`, same n_eff(x)); if it shows the same near-zone excess the cause is the inference at that density, if not it is
misspecification on the real data. Until then the near-zone ICs (R < 300 Mpc/h) are not to be used.

Figures: `results/four_panel_lcmap_bgsany_2x2x1.png` (IC delta_L, evolved matter, predicted and observed delta_g on the
equatorial slab, observer marked by the Earth symbol), `results/lc_convergence_lcmap_bgsany_2x2x1.png` (r, amplitudes, kurtosis vs iteration; the profiled
excursion is visible as the kurtosis bump after iteration 30), `results/desi_bgs_vs_model_lcmap_bgsany_2x2x1.png` (the
equatorial slab through the observer: DESI BGS_ANY vs the model's galaxy field at the native cell, footprint greyed).
Movie frames are in `/pscratch/sd/c/cjacobus/hyppm_runs/ms_msl_movie_lcmap_bgsany_2x2x1/` (render on a compute node,
sec 6). Logs: `results/lc-bgsany-interactive-nid001500.out` (the three segments of this node's run, each headed by a
`=== ... RESTART` line) and `results/lc-bgsany-<jobid>.out` for the batch chunks.

**Open items this run raised**
1. The start's whitened-response calibration failed at k < 0.02 on this footprint (R_h negative, S/N 0): the Wiener CR
   start had no large-scale information and the RB estimate `x - g xi` is inflated there (sec 5 above). More calibration
   draws (`LH_NCAL`) or a footprint-windowed response are the candidates; the MAP itself recovered the large scales.
2. Profiling the 5 HEFT terms at the MAP plants peaks through the k^2 term (kurtosis x18 in six iterations). The mock
   twin (`REAL=0 LA_TRACER_FIXED=0`) is the decider for whether that is the real data's doing or the profile's; either
   way the production answer stays 7.25's: hold calibrated terms. A BGS_ANY-like HEFT calibration on the production
   forward (c, f_s, sigma_1; `abacus_heft_local_calib.py`-style, on the mosaic, late-start dynamics) does not exist yet.
3. The data's small-scale power is 0.45 of the model's at k = 0.6-0.7 (outside the band): central velocity dispersion /
   stronger FoG for a flux-limited sample -- part of the same calibration.
4. The guard's margin is 2.5 x the longest iteration; the 448 s post-resume iteration (history reset, 4 trials) set it
   to 22 min and cost the last iteration on this node. A resume costs ~11 min (14 GB setup cache reload + compile).

## 7. Morning after (2026-10-16): the voids under the clusters, and the rerun with the production halo model

**User observation on the four-panel figure:** a large void in the model where a huge cluster should be, with an IC
artifact at the same position -- "didn't we solve this problem of over collapse previously?" Measured on the iteration-40
frames (10 Mpc/h smoothing, inside the footprint):

| position (x, y), R [Mpc/h] | data delta_g | model delta_g | model rho_m / rhobar | IC delta_L / sigma (10 Mpc/h) |
|---|---|---|---|---|
| (1087, 1120), R 148 | 5.5 | -0.45 | 0.55 | -0.1 |
| (1126, 1038), R 132 | 4.2 | -0.33 | 0.71 | +0.2 |
| (1052, 1060), R 79 | 3.6 | +0.10 | 0.56 | -3.2 |
| (946, 907), R 107 (deepest model void) | -0.15 | **-1.1** | **0.06** | **-9.2** |

The three densest data regions within 150 Mpc/h are UNDERdense in the model; the deepest model void sits on
average-density data with a -9 sigma IC trough under it and a model galaxy density below -1, which no physical tracer
can produce: the HEFT weight 1 + 0.3 delta_L is NEGATIVE for cell-scale delta_L < -3.5 and the optimiser used that sign
freedom. Tracked across the saved frames, the (946, 907) trough was dug at iterations 9-24 (band 0.15-0.33) with the
coefficients HELD at c0 -- before the profile switched on -- and a new -8 sigma spike at (794, 931) formed at iterations
39-40 under held c0 after the resume. **So sec 5's conclusion that holding c0 fixed the pathology was wrong**: the profile
made the kurtosis worse (the k^2 term adds a second sign lever) but did not cause it, and the whole-slab kurtosis plateau
at 0.50 hid new troughs forming while old ones relaxed.

**Yes, this was solved before -- for the collapse tracer.** SNAPSHOT_HALO_MAP.md (failure 11) and runbook sec 7b: an
unconstrained (U-shaped) hod shape over-predicted galaxies at the most massive objects and the MAP "carved a void at the
biggest cluster; the health checks did not see it". The fix: a MONOTONE, non-negative occupation shape (probit gates in
[0, 1], shares >= 0, curvature a2 <= 0) and gating the tracer with the density table at the target's most massive
objects (T4 / T7) before a run. HEFT has neither property, and the launcher of sec 3 applied neither: the same disease
through a tracer the earlier fix never covered (the near-zone model galaxy power is 2x the data's at k = 0.6-0.7, the
noise there is 10-50x smaller than at 1 Gpc/h, and the cheapest way to delete a core the model over-predicts is a sign
flip of its Lagrangian weight through a deep IC trough; once the matter is evacuated there is no gradient left to
rebuild it).

**Decision (user, 2026-10-16 morning): rerun with the production halo model held at the MONOTONE Abacus-BGS
calibration; cancel the held-c0 HEFT continuation (job 59848421 cancelled; the tag `lcmap_bgsany_2x2x1` stays as the
record of the failure).** Launcher `slurm/lc_map_bgsany_2x2x1_hod_1node.sbatch` = the sec-3 launcher with the tracer block
replaced by 7.17's recipe (`LH_TRACER_BASIS=10 LH_TRACER_MATTER=1 LH_TRACER_SPLIT=1 LH_FSAT0=0.30 LH_TRACER_C0_MAT=0.1`,
`LA_TRACER_SAMPLE=1 LA_TRACER_PARAM=hod LA_TRACER_FIXED=1 LA_TRACER_THETA_HOLD=theta`), theta = the monotone BGS fit
`results/tracer_calib_abacus_bgs_z0p5_monotone.json` (-1.0266, 0, -1.8518, -1.6898, 1.6258; a2 pinned at 0; T4 density
table on the held-out Abacus boxes 1.056 / 0.988 / 0.941 / 0.889 at delta_m < 0 / 0-1 / 1-3 / 3-6, PASS), not 7.17's
upturned z = 0.2 theta (+0.91 curvature, never gated). Caveats, stated: that calibration is at z = 0.5 on a BGS-like HOD
(this sample is z < 0.37, flux-limited); the dynamics are the current defaults (CIC, 2LPT at a = 0.1, 12 steps) while
the calibration was made on the old ones -- the occupation gates are functions of delta_L alone, so the shape should
carry over, but this is asserted, not verified (a monotone refit at z = 0.2 with `snapshot_tracer_fit.py` on the 7.17
training boxes, and T4 under the new dynamics, are the follow-ups).

**Run:** tag `lcmap_bgsany_2x2x1_hod`, started 09:46 on a fresh 6-hour node with four 80 GB GPUs (nid200384), as
**2 x 2 x 1 chunks of C = 512 (+24)** -- the literal layout asked for, one chunk per GPU (the record: the S3 C = 512 chunk
fits one 80 GB GPU after the 2026-10-07 painting rewrite; lptbc at C = 512 peaks 65 GB with HEFT; the two together are
untested, so the first forward and the first gradient are the memory test, with the 4 x 4 x 2 C = 256 layout as the
fallback). Log `results/lc-bgsany-hod-interactive-nid200384.out`. **Memory at C = 512, ladder + lptbc, lite: forwards peak 56 GB per
GPU; the first gradient (start Fisher) peaks 77.9 GB on device 0 and 74.9 GB on the others of 81.9 GB -- it fits, with
~4 GB to spare** (recorded so nobody tries C = 512 with anything heavier on an 80 GB card). Setup: IC build + 3
calibration forwards 532 s (gbar 1.32 / 1.07 / 0.94 at 0.1 / 0.5 / 0.9 R_obs: the collapse tracer's abundance falls
with z, as it should), whitened response at 749 s, first Fisher shell at 1755 s.
**Cost, and an exact speedup made during the run.** The second Fisher shell measured one forward + gradient at
**325 s** (C = 512, 21 channels): ~600 s per iteration, i.e. ~14 of 50 iterations on this node. The driver's objective
took one global FFT PER CHANNEL (21 at 1024 x 1024 x 512, for a Gram matrix that held coefficients never use).
`lightcone_map_sharded.U_only` now takes ONE FFT of the combined field when `LA_TRACER_FIXED=1` and
`LA_TRACER_C_HOLD` are set (equal by linearity; the profiled path is untouched). The driver was restarted on it
after the first run printed its start objective, so the two start U values are the equivalence check: **U = 137022.2 in
both** (and identical start diagnostics); the restarted setup reached the start in 1468 s against 3809 s (Fisher cached).
GPU peak on the restarted run 80.6 GB on device 0 (the 21-channel stack lives there) of 81.9 GB, 77.6 GB on the
others -- the edge of the card; a resume at the 4 x 4 x 2 C = 256 layout (the global state is chunking-independent)
is the fallback if an allocation ever fails.

**Start state under the held monotone theta (the number that decides whether this calibration fits the sample):**
realisation A inside 1.04 / 1.00 / 1.00 / 0.99 / 0.99, outside 0.99-1.00, kurtosis 0.00 (a clean Wiener start); held
c = central 0.98 -> 0.12 and satellite 0.13 -> 0.02 across levels 4-13, O_1 0.20; data r at the start 0.29 / 0.34 / 0.26
/ 0.16 (k = 0.025-0.13; the same as the HEFT run's, the start carries no large-scale information on this footprint);
**model-galaxies-vs-DESI amplitude 1.31 / 1.38 / 1.40 / 1.44 / 1.51 / 1.55 / 1.58 / 1.58 over k = 0.025-0.4.** The
z = 0.5 BGS-like calibration is 1.3-1.6x too biased for flux-limited BGS_ANY (reference shares: 1.4-1.8x, the absolute
check above); the first BGS_BRIGHT run had 1.2x and `DESI_BGS_REAL_DATA_TEST.md` sec 3 records the consequence --
the MAP shrinks the ICs inside the footprint to compensate. This run therefore answers the MECHANISM question (does a
bounded, monotone tracer stop the IC-trough digging under the near-zone clusters?) and NOT the amplitude one; its IC
amplitude inside the footprint is expected low by ~0.65-0.75 at k < 0.1. The amplitude fix is sec 5 of
DESI_BGS_REAL_DATA_TEST.md: a BGS_ANY-like calibration (option E; no flux-limited mock exists -- ATLAS's own caveat)
or a global bias nuisance (option A), neither available this morning.

**Iteration 0** (restarted run): 338 s with two line-search trials; U 137022 -> 79898; data r 0.52 / 0.38 / 0.27 / 0.17
at k = 0.025-0.18 (from 0.29 / 0.34 / 0.26 / 0.16), model amplitude 1.03 / 1.26 / 1.31 / 1.37 / 1.45 (from 1.31 / 1.38 /
1.40 / 1.44 / 1.51), realisation A inside 1.01-1.03, kurtosis +0.03. At ~300 s per iteration plus the 30% refresh the
node reaches iteration ~28-30 (the band's arrival at 0.4) before the 14:49 guard; one continuation chunk in the same
C = 512 configuration (an 80 GB node, `-C gpu&hbm80g`) is queued to start after this allocation ends.

**Mock twin queued** as `REAL=0` chunks of the same launcher at the memory-safe 4 x 4 x 2 C = 256 layout (jobs
59861780 -> 59861781 -> 59861782, chained; tag `lcmap_bgsany_mock_2x2x1_hod`): the model's own mock in the SAME footprint
and n_eff(x). Launcher fix on the way (both launchers): `REAL=0` had dropped `LH_NBAR_MAP` together with `LH_DATA`,
which would have given the default spherical footprint at n_bar 3e-4 instead of the twin; it now keeps the map.

**Result of the hod run (stopped at iteration 22 of 50 at 13:50, user decision):** catastrophic peak planting. IC
excess kurtosis by diagnostic iteration: 0.00, 0.00, 0.03, 0.03, 0.08, **0.80** (it 3), 0.32, 0.67, 1.17, 0.95, 0.65,
0.47, **3.12** (it ~11), 2.08, 2.19, **7.36, 24.8** (it ~15), 24.2, 18.7, 17.1, 16.2, 17.3, 17.4, 16.3 (it 21) -- the
runbook's +23 / +42 failure signatures, with the realisation's IC amplitude inside the footprint 0.96 / 1.00 / **1.22 /
1.56 / 1.39 / 1.22** at k = 0.025-0.25 (above 1 at and above the band: amplitude without phase) while model-vs-data r
reads 0.82 / 0.92 / 0.91 / 0.85 / 0.74 / 0.54 at the same k and the model amplitude is beaten down to 0.86-0.97. A
bounded, monotone tracer did NOT prevent it; it made it ~9x faster than the HEFT run, because this calibration is
1.3-1.6x too clustered for BGS_ANY (U ten times the HEFT run's). **Conclusion: the sign freedom of the HEFT weight was
a lever, not the driver. The driver is the near zone -- data 10-50x denser than at 1 Gpc/h, a model that over-predicts
small-scale galaxy power there, and a Gaussian likelihood that takes those cells at face value.** Per iteration 340 s
(C = 512, 21 channels, stride-1 diagnostics; sec "Cost" above). Tag kept as the record; its continuation and its mock
twin were cancelled.

## 8. The next arm (user decision 13:50, to run on a fresh node): HEFT held at b = 1.3 + ATLAS's BGS_ANY over-dispersion

* **Noise model**: ATLAS adopted an over-dispersion P_eps = 351 (Mpc/h)^3 for this catalogue in its production config
  (`cg_wiener/configs/desi_dr1_3tracer_v6_fz_rsd_g2_bgsany.yaml`, user decision 2026-10-14; the twin's truth value). Our
  driver's noise is ATLAS's (`sigma^2 = gbar kappa / lambda`), so the same term is `n_eff' = 1 / (1 / n_eff + P_eps)` on the
  noise map: built as `/pscratch/sd/c/cjacobus/desi_bgsany_2x2x1_nbar_od351.npy` (+ `_meta.json`), footprint unchanged,
  median n_eff' 1.3e-3; noise variance x 12.8 at R < 150 Mpc/h, x 6.7 at 150-300, x 3.6 at 300-600, x 2.0 at 600-1000 --
  it floors the near zone at ~2.5e-3 and barely touches R ~ 1 Gpc/h. No code change.
* **Tracer**: HEFT held at c0 = (1, 0.3, 0, 0, 0) (`LA_TRACER_FIXED=1`, the launcher default) -- the only tracer that matched
  BGS_ANY's clustering at the start (sqrt(P_data / P_mock) 1.01-0.94 to k = 0.6); FoG as before (f_s 0.25, sigma_1 4,
  a stated guess). The sign freedom remains; the arm tests whether removing its DRIVER is enough.
* **Launch on a fresh 80 GB node** (C = 512, 2 x 2 x 1 chunks; HEFT + lptbc at C = 512 lite peaks 65 GB; the launcher's
  `BGSANY_NBAR` selects the map; `LA_STRIDE=3` as on the slab runs, since with 4 chunks the driver would default to 1):
```bash
cd /global/u1/c/cjacobus/LocalPM
END=$(date -d "$(squeue -j $SLURM_JOB_ID -h -o %e)" +%s)
LAUNCH= LA_END_TIME=$((END - 600)) LH_NCH=2 LH_NZ=1 C=512 B=24 LA_STRIDE=3 \
  BGSANY_NBAR=/pscratch/sd/c/cjacobus/desi_bgsany_2x2x1_nbar_od351.npy TAG=lcmap_bgsany_2x2x1_heft_od \
  nohup bash slurm/lc_map_bgsany_2x2x1_1node.sbatch > results/lc-bgsany-heftod-interactive.out 2>&1 &
# mock twin of the same arm (any GPU node, C = 256 layout), 2 chained chunks:
PREV=; for i in 1 2; do PREV=$(sbatch --parsable ${PREV:+--dependency=afterany:$PREV} --export=ALL,REAL=0,BGSANY_NBAR=/pscratch/sd/c/cjacobus/desi_bgsany_2x2x1_nbar_od351.npy,TAG=lcmap_bgsany_mock_2x2x1_heft_od slurm/lc_map_bgsany_2x2x1_1node.sbatch); done
```
  Expected: setup ~20 min, ~150 s per iteration (HEFT C = 512 fwd + grad ~40 s on the GPUs, the rest host work),
  two refreshes ~13 min each: ~3 h for 50 iterations. Judge it on the realisation's kurtosis (must stay ~0 through the
  ramp -- the HEFT run read 0.03 at iteration 27, the hod run 3.1 at 11) and on the near-zone density table of sec 7.

**Validation before the fit (user: "validate HEFT framework for this tracer", 2026-10-16 14:20, node nid002632, 4 x 40 GB):**
the driver's gradient gate `LA_CHECK=1` on a 2 x 2 x 1 C = 256 mock with exactly the production code path (HEFT channels, mean-
subtracted basis, coefficients held at c0 through `LA_TRACER_C_HOLD`, i.e. the single-FFT objective; lptbc; lite mode; FoG
f_s 0.25, sigma_1 4). Absolute checks sigma_8 0.8334 / 0.8340, skew +22.2. Directional FD of the full objective vs the
adjoint along a white-noise direction: rel 8.8e-2 at h = 0.01, **5.7e-4 at h = 0.003** (the record's float32 floor, 6.9e-4;
the h = 0.01 step on a white-noise direction over-reaches the nonlinear scales, as the lptbc FD gate also found). FoG
parameter gradients: f_s rel 5.0e-6 / 2.0e-5, sigma_1 rel 3.4e-6 / 9.6e-5 at the two steps. PASS. Log
`/pscratch/sd/c/cjacobus/hyppm_runs/check_heft_held.log`.

**Fit launched 14:33 on this 40 GB node as 4 x 4 x 2 chunks of C = 256** (the C = 512 layout of the command above needs 80 GB),
tag `lcmap_bgsany_2x2x1_heft_od`, `BGSANY_NBAR=..._nbar_od351.npy`, coefficients held at c0 = (1, 0.3, 0, 0, 0), stride-3
diagnostics (the 32-chunk default); log `results/lc-bgsany-heftod-interactive-nid002632.out`; guard at 20:06.

## 9. Weekend chain and Monday handoff (set up 2026-10-16 16:10; user away until Monday)

**Running:** `lcmap_bgsany_2x2x1_heft_od` interactively on nid002632 (guard 20:06). Through iteration 15 (band 0.21): IC
excess kurtosis **0.00 at every diagnostic**, realisation A inside 0.94 / 0.92 / 0.82 / 0.74 / 0.81 (k = 0.025-0.18), outside
1.00-1.01, model-vs-DESI r 0.96 / 0.94 / 0.84 / 0.57 / 0.26 at iteration 12; the 30% refresh read F = 5054 in the lowest shell
(the raw-noise run's refresh read 1.9e4 there). ~190-340 s per iteration.

**Interim at iteration 27 (band 0.373, 17:25):** model-vs-DESI r **0.98 / 0.97 / 0.96 / 0.93 / 0.85 / 0.72 / 0.53 / 0.32**
over k = 0.025-0.4 -- better at EVERY scale than the raw-noise HEFT run at the same iteration (0.95 / 0.95 / 0.92 / 0.86 /
0.78 / 0.65 / 0.47 / 0.28); realisation A inside 0.98 / 0.96 / 0.93 / 0.88 / 0.80 / 0.81, outside 1.00, **kurtosis 0.00 at
every diagnostic through 27** (raw-noise run: 0.03 by here; hod run: 3.1 by 11). The start Fisher's lowest shell was
98.6 (raw: 307) and the 30% refresh 5054 (raw: 1.9e4): the near zone no longer dominates the curvature. Expected to
complete on the node ~19:25.

**Queued (all `afterany`, each resumes the tag's state and exits at once if the 50 iterations are done):**
| job | what |
|---|---|
| 59872733 -> 59878365 -> 59878388 | three 4-h GPU chunks of `slurm/lc_map_bgsany_2x2x1_1node.sbatch` (`BGSANY_NBAR` = the od351 map, tag `lcmap_bgsany_2x2x1_heft_od`) |
| 59878390 | CPU post-processing after the last chunk (`slurm/lc_bgsany_post.sbatch`): `results/lc_convergence_<tag>.png`, `results/four_panel_<tag>.png`, `results/desi_bgs_vs_model_<tag>.png`, the six-panel movie in `/pscratch/sd/c/cjacobus/hyppm_movies/`, and **`results/lcmap_bgsany_2x2x1_heft_od_summary.txt`** (every diagnostic line of every log segment + the near-zone IC table) |
| 59872734 -> 59872735 | the mock twin of this arm (`REAL=0`, same od351 map, tag `lcmap_bgsany_mock_2x2x1_heft_od`): the inference-side decider for the near-zone IC pathology |

A waiter on nid002632 also makes the three figures right after the driver exits if the node has >= 9 min left.

**What to read first on Monday** (in this order):
1. `results/lcmap_bgsany_2x2x1_heft_od_summary.txt` (or the logs `results/lc-bgsany-heftod-interactive-nid002632.out` and
   `results/lc-bgsany-<jobid>.out`): the `real r ... | kurt` lines -- the kurtosis must have stayed ~0 through the ramp AND
   the held phase (the first HEFT run: 0.03 at iteration 27 under the raw noise; the hod run: 3.1 at 11, 25 at 15); the
   final `data r` line (the first run ended at 0.95 / 0.94 / 0.92 / 0.89 / 0.82 / 0.72 / 0.57 to k = 0.4).
2. `results/four_panel_lcmap_bgsany_2x2x1_heft_od.png` and the near-zone IC table the post job appends to the summary
   (sec 7's test: with the raw noise, 5.1% of near-zone pixels beyond 3 sigma and kurtosis +2.4 / +5.8 at R < 300 Mpc/h).
   Look at the densest data regions within 150 Mpc/h of the observer: are they clusters in the model now?
3. The mock twin's same lines, if it ran: a clean twin + a dirty real-data run = misspecification on the real data; both
   dirty = the inference at this density.
4. The movie `/pscratch/sd/c/cjacobus/hyppm_movies/anneal_six_panel_ms_msl_movie_lcmap_bgsany_2x2x1_heft_od*.mp4`.

**Still open after this arm, whatever it shows:** the tracer amplitude for a flux-limited sample (no BGS_ANY-like
calibration on the production forward: the HEFT reference b = 1.3 is a bias-matched guess, FoG 0.25 / 4 Mpc/h a guess);
the start's whitened response at k < 0.02 (sec 5); and the over-dispersion floor over-estimates the data's small-scale
scatter (band check 0.85 at k = 0.4 with it, 0.96 without), so the near zone is under-used -- a measured s(k) model-error
term (`LA_STOCH_MAP`) is the finer instrument once a trustworthy MAP endpoint exists to measure it at.

## 10. RESULT (2026-10-16 19:24): the HEFT + over-dispersion arm completed 50 / 50 iterations on one node, clean

`lcmap_bgsany_2x2x1_heft_od`: 4 x 4 x 2 chunks of C = 256 (+24), 4 x A100-40GB, lite mode, LPT-BC long range, HEFT held at
c0 = (1, 0.3, 0, 0, 0) with FoG (0.25, 4 Mpc/h), noise = ATLAS's BGS_ANY over-dispersion floor (P_eps = 351 (Mpc/h)^3) on
the measured n_eff(x), 50-iteration runbook schedule. Wall: setup + start Fisher 25 min, iterations 17,852 s (110-340 s each;
~110 s per forward + gradient with the single-FFT objective), two refreshes ~22 min each; exit 0 at 19:24, 4.9 h after launch.
Logs `results/lc-bgsany-heftod-interactive-nid002632.out`; figures `results/four_panel_lcmap_bgsany_2x2x1_heft_od.png`,
`results/lc_convergence_lcmap_bgsany_2x2x1_heft_od.png`, `results/desi_bgs_vs_model_lcmap_bgsany_2x2x1_heft_od.png`.

| k shell | 0.025-0.058 | -0.093 | -0.133 | -0.18 | -0.25 | -0.305 | -0.40 |
|---|---|---|---|---|---|---|---|
| model galaxies vs DESI, r (it 49) | 0.97 | 0.97 | 0.96 | 0.94 | 0.89 | 0.80 | 0.66 |
| sqrt(P_model / P_data), footprint | 0.93 | 0.93 | 0.90 | 0.87 | 0.83 | 0.77 | 0.71 |
| realisation IC amplitude inside | 0.99 | 0.96 | 0.94 | 0.90 | 0.84 | 0.83 | 0.90 |
| realisation IC amplitude outside | 1.02 | 1.01 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

* **IC excess kurtosis 0.00-0.02 at EVERY diagnostic iteration, 0 through 49** (health check passed for the first time on
  this volume). Near-zone IC table (sec 7's test), R = 0-150 / 150-300 / 300-600 / 600-1000 Mpc/h: pixels beyond 3 sigma
  0.03 / 0.27 / 0.14 / 0.19% (Gaussian 0.27%), excess kurtosis -0.08 / +0.35 / +0.08 / 0.00, std 0.91 / 0.96 / 0.92 / 0.96
  (raw-noise HEFT run: 5.1 / 2.6%, +2.4 / +5.8, std 1.52 / 1.30 in the first two zones).
* **The near-zone clusters** (the four densest data regions of sec 7, 10 Mpc/h smoothing, data / model delta_g, model
  matter): (749, 1128) R 282: 6.2 / 5.8, 4.7; (1126, 1038) R 132: 2.9 / 3.2, 3.7; (1052, 1060) R 79: 2.0 / 2.0, 1.5 --
  reproduced; **(1087, 1120) R 148: 4.1 / -0.1, 0.98 -- still missed** (no artifact there either: IC +0.1 sigma). The
  morning's artifact void at (946, 907) is gone (matter 1.08, IC +0.4 sigma, model 0.33 on data -0.15); the deepest
  near-zone model void is now on a data void ((1174, 1229): data -0.74, model -0.86). Pixel r at 10 Mpc/h: 0.83 at
  R < 150, 0.95 at 150-300 and beyond.
* Against the arms that failed: r is better at every k than the raw-noise HEFT run's endpoint (0.95 / 0.94 / 0.92 / 0.89 /
  0.82 / 0.72 / 0.57) and the IC amplitude inside is higher at k = 0.025-0.13 (0.99 / 0.96 / 0.94 vs 0.95 / 0.96 / 0.92) with
  the same mid-band shrinkage (0.83-0.90 at 0.18-0.4). The galaxy amplitude 0.93 -> 0.71 over the band is the MAP's usual
  shrinkage in data space (the slab runs: 0.98 -> 0.74).

**Three arms on one volume, the lesson:** the near zone of a flux-limited sample (n_eff 1e-2 to 5e-2 at R < 300 Mpc/h,
10-50x the density at 1 Gpc/h) is where a small-scale model error is paid for with the ICs. A tracer with sign freedom
(HEFT) pays by digging troughs; a bounded tracer at the wrong amplitude (the z = 0.5 hod calibration, 1.3-1.6x too clustered)
pays by planting peaks ten times faster; a noise model that admits the model error there (ATLAS's over-dispersion for this
very catalogue) removes the pressure, and the same HEFT reference then fits cleanly. The collapse-tracer fix of
SNAPSHOT_HALO_MAP (monotone shape + massive-object gate) was necessary there but is not what this volume needed.

**Still open:** the one missed near-zone cluster at R = 148 Mpc/h; the tracer amplitude for a flux-limited population (b = 1.3
and the FoG are bias-matched guesses, not a calibration); the over-dispersion floor is conservative (band check 0.85 at
k = 0.4 with it, 0.96 without -- a measured s(k) model-error term is the finer instrument now that a trustworthy endpoint
exists to measure it at); the start's large-scale response (sec 5). Queued: the mock twin (59872734 -> 59872735) as the
inference-side control, the continuation chunks (exit at once) and the CPU post job (figures again, the movie,
`results/lcmap_bgsany_2x2x1_heft_od_summary.txt`).

## 11. Are the ICs Gaussian and consistent? Tests on the whitened field (2026-10-19, user request)

Tool: `investigations/ic_gaussianity_tests.py TAG NBAR.npy [--truth SEED]` (CPU, ~9 min per field at 1024 x 1024 x 512;
`results/ic_gauss_<TAG>.json`). It tests the MAP's whitened IC field x (prior: N(0, 1) iid per cell) against an iid Gaussian
NULL field pushed through the same estimators (which calibrates every window and finite-sample effect): one-point moments
and tail fractions by region (all / the driver's apodised footprint window / well outside / radial zones of the footprint),
excess kurtosis after 4 and 16 Mpc/h smoothing, the windowed IC amplitude A(k) = sqrt(P_x / P_null) inside and outside in
the runbook's shells, the Yamamoto quadrupole P_2 / P_0 of the ICs about the local line of sight inside the footprint
(isotropy; 7.20's A_par / A_perp check), and for a mock r(k) and A(k) against the regenerated block-keyed truth.

**The weekend's mock twin first (`lcmap_bgsany_mock_2x2x1_heft_od`, 50 / 50, jobs 59872734-5):** NOT clean. Kurtosis
0.01-0.02 through iteration ~33, 0.09, 0.46, **73** (~42), 65, 40, 17, 14, 13, 12 (49); IC A inside 1.03 / 1.04 / 1.03 /
0.99 / 0.93 / 0.83 / 0.79, r vs truth 0.87 / 0.86 / 0.76 / 0.63 / 0.42 / 0.21; near-zone table (2 Mpc/h): beyond-3-sigma
0.81 / 2.60 / 0.67 / 0.14%, kurtosis +1.2 / +6.0 / +11.1 / +0.2 at R = 0-150 / 150-300 / 300-600 / 600-1000. The objective
kept FALLING across the jump (1.73e6 at it 40 -> 1.16e6 at 49, lr = 1 throughout): the optimiser found a lower-U state
with planted peaks -- the pathology is a property of the objective at this density, not of real-data misspecification.
Two caveats on the twin: (i) the driver draws the mock noise from the noise map itself, so with the over-dispersed map the
twin's data carry MORE noise than the real data (raw data slab std 1.9e4 in model units from the low-n_eff edge cells;
whitened they are N(0, 1), so the likelihood is consistent, but the twin is a harder problem than reality); (ii) the real
run's held phase ran only 20 iterations at lr = 1 with U falling smoothly -- whether it would have followed is the settle
test below.

**The real run (`lcmap_bgsany_2x2x1_heft_od`, iteration 50), whitened ICs x vs the null:**

| zone | N cells | var x | skew x | exkurt x / null | beyond 3s x / null | beyond 4s x / null | beyond 5s x / null |
|---|---|---|---|---|---|---|---|
| all | 5.4e8 | 0.993 | 0.000 | 0.001 / 0.000 | 2.71e-3 / 2.70e-3 | 6.3e-5 / 6.4e-5 | 5.8e-7 / 5.9e-7 |
| footprint | 8.9e7 | 0.971 | 0.000 | -0.000 / 0.001 | 2.70e-3 / 2.71e-3 | 6.2e-5 / 6.5e-5 | 5.3e-7 / 6.2e-7 |
| outside | 3.3e8 | 1.000 | 0.000 | 0.000 / 0.000 | 2.71e-3 / 2.70e-3 | 6.3e-5 / 6.4e-5 | 6.2e-7 / 6.2e-7 |
| fp R 0-150 | 2.3e5 | 0.979 | -0.005 | 0.013 / -0.009 | 2.86e-3 / 2.58e-3 | 8.7e-5 / 7.4e-5 | 4.4e-6 (1 cell) / 0 |
| fp R 150-300 | 2.5e6 | 0.974 | 0.000 | 0.003 / 0.004 | 2.73e-3 / 2.71e-3 | 6.1e-5 / 6.7e-5 | 0 / 1.2e-6 |
| fp R 300-600 | 2.1e7 | 0.972 | 0.000 | 0.001 / 0.000 | 2.71e-3 / 2.71e-3 | 6.2e-5 / 6.3e-5 | 5.8e-7 / 7.7e-7 |
| fp R 600-1000 | 6.6e7 | 0.971 | 0.001 | -0.001 / 0.001 | 2.70e-3 / 2.71e-3 | 6.2e-5 / 6.5e-5 | 5.2e-7 / 5.5e-7 |

(Gaussian tails 2.70e-3 / 6.33e-5 / 5.73e-7.) **At the cell scale the field is Gaussian in every region, tails included**; the
variance 0.97 inside vs 1.00 outside is the MAP's shrinkage of the constrained modes, not a defect.

Excess kurtosis after smoothing (x | null): at 4 Mpc/h -- all 0.036 | -0.002, footprint 0.066 | -0.005, outside 0.000 |
-0.002, fp R 0-150 **0.44** | -0.06, R 150-300 **0.23** | 0.03, R 300-600 **0.13** | -0.02, R 600-1000 0.04 | -0.00; at
16 Mpc/h everything is within the null's own scatter (the near zone has too few 16 Mpc/h patches to say anything: null
0.54). **So there is a small but real non-Gaussianity at the ~4 Mpc/h scale that grows toward the observer** (0.04 -> 0.13
-> 0.23 -> 0.44 against a null scatter of 0.01-0.06): the same mechanism as the failed runs at a 10-50x smaller amplitude,
invisible to the cell-scale kurtosis the runbook checks (which reads 0.01 here). Outside the footprint and beyond
600 Mpc/h the field is Gaussian at every scale.

Fourier (shells 0.038 ... 0.649): A_inside 0.97 / 0.96 / 0.94 / 0.90 / 0.85 / 0.84 / 0.91 / 0.94 / 0.96 / 0.97 (the MAP's
shrinkage, deepest at k = 0.2-0.3, full power again above the band where only the pCN kicks act); **A_outside 1.02 / 1.00 /
1.00 ... 1.00** (the prior, exactly). Quadrupole P_2 / P_0 of the ICs inside the footprint: x 0.016 / 0.042 / 0.036 /
0.041 / 0.031 / 0.018 / 0.046 / 0.019 / 0.001 / -0.001, null 0.000 / -0.026 / 0.038 / 0.002 / -0.020 / -0.005 / 0.002 /
-0.002 / -0.006 / -0.001: the eight in-band shells are all positive for x (mean 0.031) against a null scatter of ~0.02 per
shell (mean -0.001), **a ~3% line-of-sight anisotropy in the IC power inside the footprint, ~4 sigma when the shells are
pooled** -- the signature 7.20 predicted for a wrong FoG / RSD model (here f_s 0.25, sigma_1 4 Mpc/h are guesses).

**The twin's whitened ICs under the same tests** (`results/ic_gauss_lcmap_bgsany_mock_2x2x1_heft_od.json`; truth = the
regenerated block-keyed draw of seed 0, which reads exkurt 0.000 and Gaussian tails in every zone, A = 1.00 inside and out):

| zone | exkurt x / null | beyond 5s x (Gaussian 5.7e-7) | exkurt at 4 Mpc/h x / null | at 16 Mpc/h x / null |
|---|---|---|---|---|
| all | 0.012 / 0.000 | 1.9e-6 | 37.5 / -0.00 | 11.2 / 0.00 |
| footprint | 0.054 / 0.001 | 6.4e-6 | **219 / -0.01** | 29.7 / -0.01 |
| outside | 0.000 / 0.000 | 6.2e-7 | 0.00 / -0.00 | 0.01 / 0.01 |
| fp R 0-150 | 0.013 / -0.009 | 4.4e-6 | 1.7 / -0.06 | 0.48 / 0.54 |
| fp R 150-300 | **1.70 / 0.004** | **1.8e-4** | **368 / 0.03** | **83.5 / -0.17** |
| fp R 300-600 | 0.015 / -0.000 | 3.8e-6 | 20.9 / -0.02 | 1.45 / -0.07 |
| fp R 600-1000 | -0.000 / 0.001 | 5.8e-7 | 2.5 / -0.00 | 0.30 / 0.02 |

The twin's planted structures are few, large and extended (they dominate the 4 and 16 Mpc/h kurtosis of the whole
footprint while the cell-scale kurtosis stays at 0.05), concentrated at R = 150-300 Mpc/h (the 5-sigma tail there is 310x
Gaussian), with a weaker set at 300-600; outside the footprint the field is exactly Gaussian. A_inside 1.00 / 1.04 / 1.02 /
0.99 / 0.93 / 0.82 / 0.80 / 0.84 / 0.88 / 0.91 (note the deficit ABOVE the band, 0.84-0.91 where the real run reads
0.94-0.97: the pCN-kicked small scales were pulled by the structures), A_outside 1.00; r vs truth inside 0.83 / 0.81 /
0.72 / 0.59 / 0.38 / 0.19 / 0.06 (the DESI-slab mock at n_bar 3e-4: 0.90 / 0.86 / 0.77 / 0.62 / 0.38 / 0.18 / 0.05 -- the
same beyond k = 0.1, lower at the largest scales, where this footprint's start carries no information, sec 5); the IC
quadrupole is erratic (-0.09 ... +0.13), dominated by the structures.

**Verdict so far.** The real run's ICs pass every Gaussianity test at the cell scale and are consistent with the prior
outside the footprint and in Fourier space; two small residuals (a 4 Mpc/h kurtosis of 0.1-0.4 in the near zone, a 3%
line-of-sight quadrupole) are the fingerprints of the same mechanism and of the uncalibrated FoG. The twin shows that
the configuration is NOT robust: the identical pipeline on a Gaussian truth planted large structures at R = 150-300
Mpc/h in its held phase with the objective decreasing, i.e. the MAP objective at this density has lower-U non-Gaussian
states. Whether the real run merely had not reached one is the settle test (next).

**Data-space consistency at the endpoint (the recorded S1 diagnostics, `lc_tracer_diagnostics.py`, one `LA_DIAG=1`
forward each -- note the driver exits at once on a complete run, so the diagnostic forward needs `LA_ITERS=51`; and the
script reads the noise map from `LH_NBAR_MAP`, which must be the run's od351 map). `results/lc_tracer_diag_<tag>.{json,png}`.**

| k shell | 0.058 | 0.093 | 0.133 | 0.18 | 0.25 | 0.305 | 0.40 | 0.50 | 0.60 | 0.70 | 1.0 | 1.4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real: chi2/dof (fit - data) / data-noise reference | 2.00 | 1.12 | 0.84 | 0.76 | 0.81 | 0.94 | 1.07 | 1.14 | 1.11 | 1.05 | 0.89 | 0.71 |
| real: prior draw - data (S/N of two realisations) | 54 | 34 | 20 | 13 | 7.7 | 5.1 | 3.3 | 2.1 | 1.5 | 1.1 | 0.64 | 0.30 |
| twin: chi2/dof (fit - data) / reference | 6.6 | 2.6 | 1.8 | 1.5 | 1.5 | 1.7 | 1.8 | 1.9 | 1.9 | 1.9 | 2.0 | 2.7 |
| real: galaxy P_2/P_0 data / model draw / fit | .37/.33/.45 | .46/.42/.53 | .41/.37/.47 | .37/.31/.43 | .29/.17/.33 | .16/-.00/.17 | -.00/-.19/-.01 | -.32/-.40/-.20 | -.82/-.53/-.31 | -2.1/-.59/-.35 | | |

* **Real run: the residual is consistent with the noise model across k = 0.13-0.7 (0.76-1.14 of the expectation) -- no noise
  chasing** (the first BGS_BRIGHT run read 0.39-0.49 under the raw noise); the lowest band reads 2.0 (the fit under-shoots
  the data's largest-scale amplitude: A_data 0.93 at k < 0.06, sec 10, where the start carried no information, sec 5).
  Radial-shell bias b_data / b_model 0.90 / 1.00 / 0.85 / 1.01 / 1.10 at R = 23-219 ... 806-1002 Mpc/h (20 Mpc/h smoothing):
  the b = 1.3 reference is right on average, with a +-10% z-dependence the lightcone's single coefficient cannot follow
  (ATLAS's shells: 1.43 / 1.21 / 1.32 / 1.40). The fit's abundance 0.78 -> 0.96 of the data's from the inner to the outer
  shell. **Quadrupole: the data's exceeds the model draw's at k = 0.1-0.3 (0.46 vs 0.42, 0.37 vs 0.31, 0.29 vs 0.17) and the
  MAP's exceeds the data's (0.53, 0.43, 0.33)**: the fixed FoG damps the model's quadrupole too early (k ~ 0.2-0.3), and the
  fit reproduces the data's anisotropy by distorting the ICs -- the same thing the IC quadrupole (+3%) says. At k >= 0.5 the
  data's quadrupole is far more negative than the model's (-0.82 vs -0.53 at 0.6): strong small-scale FoG in the data that the
  mixture kernel with f_s 0.25 does not have. Option C's decider (DESI_BGS_REAL_DATA_TEST sec 5): the FoG needs calibrating.
* **Twin: chi2/dof 1.5-2.7 everywhere** -- the fit sits well ABOVE its own noise at every k (the planted structures), and
  6.6 in the lowest band.

**Whitened-data tails (diag files; `h = d / sigma` on the footprint).** Real: std **0.47** (the floor over-estimates the
data's scatter ~4.5x in variance), 15,336 cells above 10 sigma, max 130 -- any galaxy in a cell with expected weighted count
lambda ~ 0.01-0.04 (n_eff ~ 1e-3: the whole outer half of the volume), i.e. sparse-Poisson data under a Gaussian
likelihood, as every lightcone run so far; they carry 10% of the fit's chi2; 102 cells above 30 sigma and 2 above 100 are
the mask-edge cases ATLAS drops (`min_edge_weight`), not dropped by `make_desi_bgs_data.py`. Twin: std 1.04, nothing above
25 sigma: **the twin carries the full inflated noise as real scatter -- twice the whitened noise per cell to over-fit and
~4.5x less constraint than the real data.** The driver draws the mock noise from the likelihood's map; a faithful twin
under an over-dispersion floor needs a separate GENERATION map (the raw, Poisson-level n_eff) from the LIKELIHOOD map (the
floored one) -- a two-map driver option, the next test (BUILT, with CIC-deposited noise: sec 13). Until its run completes the weekend twin is a stress test harder than the
data, and its peak planting is a statement about the objective under 2x more noise, not about the real run.

**Settle test (the real run's endpoint, 10 more iterations at the final band with the prior centre held:**
`LA_SCHED_ITERS=50 LA_ITERS=60` on a copy, tag `lcmap_bgsany_2x2x1_heft_od_settle`; this is SNAPSHOT_HALO_MAP round 2's settle
phase. Trap hit first: resuming with `LA_ITERS=60` ALONE changes the stop schedule, the pCN prior centre is replayed into a
different state and the start objective reads 2.8e8 instead of 5.35e5 -- keep `LA_SCHED_ITERS` at the run's value.)
Start U 535417.7 (exact), then 512k / 478k / 462k / 451k / 440k / 435k / 431k / 427k / 425k / **422.5k** at iteration 59,
100-200 s per iteration without stop work. Model-vs-DESI r **0.98 / 0.98 / 0.97 / 0.95 / 0.91 / 0.85 / 0.73 / 0.56** (from
0.97 / 0.97 / 0.96 / 0.94 / 0.89 / 0.80 / 0.66 / 0.47), kurtosis 0.00-0.01 at every diagnostic, realisation A inside 0.99 /
0.98 / 0.96 / 0.93 / 0.87, outside 1.00-1.02. **The IC suite on the iteration-60 field: the 4 Mpc/h near-zone kurtosis
RELAXED, 0.44 -> 0.07 (R 0-150), 0.23 -> 0.13 (150-300), 0.13 -> 0.10 (300-600), 0.04 -> 0.01 (600-1000), footprint 0.066
-> 0.036; the IC quadrupole fell to a mean of 0.019 over the in-band shells (from 0.031); the footprint variance is 1.000
(from 0.971) with A_inside 0.98 / 0.98 / 0.96 / 0.92 / 0.87 / 0.86 / 0.92 / 0.98 / 1.00 / 1.00; cell-scale moments and tails
Gaussian in every zone.** So the real-data objective's basin at this endpoint is a Gaussian-IC one: more held iterations
make the ICs MORE Gaussian and the fit better, the opposite of what the twin did under its kicked phase.
`lcmap_bgsany_2x2x1_heft_od_settle` (iteration 60) is therefore the endpoint to use from this volume; its figure is
`results/four_panel_lcmap_bgsany_2x2x1_heft_od_settle.png`.

**Twin settle (the same 10 held iterations on the twin's endpoint, tag `lcmap_bgsany_mock_2x2x1_heft_od_settle`):**
kurtosis **12.3 -> 7.0 -> 6.7 -> 5.6 -> 4.5**, U 1.16e6 -> 713k (-39%), r vs truth 0.89 / 0.87 / 0.77 / 0.65 (slightly up), A
inside 1.04 / 1.07 / 1.06 / 1.03 / 0.97, outside 1.00-1.03. **The twin's planted structures are NOT a stable minimum of
its objective: with the prior centre held they drain away (slowly; the drop in U says they were expensive).** They were
sustained by the kicked held phase -- a new prior-centre offset at every stop re-excites a noise-dominated near zone -- on a
problem with twice the real data's whitened noise.

**Verdict of the test campaign (2026-10-19):**
1. The real run's ICs are Gaussian and consistent with the prior: cell-scale moments and tails Gaussian in every region,
   A = 1 outside the footprint, the MAP's expected shrinkage inside, residual chi2/dof ~ 1 in data space. The two small
   residuals (near-zone 4 Mpc/h kurtosis 0.4, a 3% IC quadrupole) both SHRINK under the settle phase (0.07 and 0.019), so
   the basin is a Gaussian-IC one; the quadrupole is the uncalibrated FoG's fingerprint, not an instability.
2. The configuration's weak point is the kicked held phase at this density: on a twin with inflated noise it planted
   structures that the settle phase then removes. **Production recipe for this volume therefore = the 50-iteration schedule
   + a settle phase (`LA_SCHED_ITERS=50 LA_ITERS=60`, or longer), and the endpoint to use is the settled one.** A faithful
   twin (generation noise from the raw map, likelihood from the floored map) remains the right control to build.
3. Still open: the FoG calibration (option C), the mask-edge galaxies (ATLAS's `min_edge_weight`), the near-zone's
   4 Mpc/h residual (0.07 after settling), and a BGS_ANY-like tracer calibration for the amplitude.

## 12. FoG calibration, survey depth and mask edges on this volume (2026-10-19 afternoon)

### 12.1 FoG bias scan at the settled MAP phases (`results/heft_biasscan_biasscan_bgsany_heft_od.json`, 65 min on the node)

`LA_DIAG=biasscan` (REALISTIC_HALO_MODEL 7.23) in split mode at the settled real-data phases (sec 11,
`lcmap_bgsany_2x2x1_heft_od_settle` iteration 60), real data, od351 likelihood map: per `sigma_1` in {0.5, 1, 2, 3, 4,
6, 8} one channels forward (364-633 s each), the 5 HEFT coefficients profiled exactly for every `f_s` on a 96-point
grid, `sigma_1` by a parabola through the three best grid points.

| k_max | c (O_1, O_delta, O_delta2, O_s2, O_lap) | (f_s, sigma_1) optimum | 2 dL of the held (0.25, 4.0) at sigma_1 = 4 | 2 dL vs no FoG |
|---|---|---|---|---|
| 0.10 | 1.059 0.261 0.000 +0.090 -5.00 | (0.24, >= 8, grid edge) | 20 | 122 |
| 0.15 | 1.060 0.269 0.005 +0.078 -2.56 | (0.16, >= 8, grid edge) | 37 | 266 |
| 0.20 | 1.059 0.279 0.020 +0.039 -1.16 | (0.18, 5.7 +- 0.4) | 17 | 492 |
| 0.25 | 1.057 0.289 0.036 -0.015 -0.15 | (0.28, 3.8 +- 0.2) | 0 | 981 |
| 0.30 | 1.055 0.299 0.050 -0.070 +0.62 | (0.42, 2.75 +- 0.14) | 72 | 1981 |
| 0.40 | 1.051 0.311 0.064 -0.160 +1.61 | (0.85, 2.4, see below) | 1130 | 6577 |

(c errors 0.001 / 0.002-0.005 / 0.002-0.008 / 0.004-0.018 / 0.02-0.32; the `prior` variant is identical, the `ct`
variant with k^2, k^4 counterterms on O_delta gives (0.20, 6.3) at k_max 0.2 and (0.39, 2.7) at 0.4.)

* **The linear terms confirm the held c0.** `c_1 = 1.05-1.06`, `c_delta = 0.26-0.31` at every k_max: the held
  `(1, 0.3)` (b ~ 1.3) is within 6% / 10% on the production forward with the real phases. The nonlinear terms are
  small and swing sign with k_max (`c_lap -5 -> +1.6`, `c_s2 +0.09 -> -0.16`): they absorb small-scale mismatch,
  as 7.25 found on Abacus -- holding them at 0 stays the right call.
* **The FoG pair is only calibrated for k_max <= 0.25, and the held guess sits there.** At k_max 0.2 the optimum is
  `(f_s, sigma_1) = (0.18, 5.7 +- 0.4)` and the held `sigma_1 = 4` (f_s re-profiled) costs `2 dL = 17`; at 0.25 it costs
  0. Above that the optimum runs away with k_max -- `(0.42, 2.75)` at 0.3, `(0.85, 2.4)` at 0.4 -- which is the
  single-pair FoG absorbing the model's small-scale anisotropy error (the S1 quadrupole of sec 11: the fixed FoG damps
  too much at k 0.2-0.3 and too little at k >= 0.5; no (f_s, sigma_1) does both). Each value is k_max-dependent, so
  none above 0.25 is a physical calibration. **Decision: keep `(0.25, 4.0)` for the faithful twin (identical to the
  real run, the point of the comparison); `(0.18, 5.7)` from k_max 0.2 is the candidate for the next real-data arm,
  expected to move the fit by 2 dL ~ 17 -- a 4-sigma preference, a per-mille effect on the band.**
* **Caveat on the input phases:** the scan is at the MAP phases fitted UNDER the held guess, so the ICs have partly
  absorbed the FoG mismatch and the scan is biased toward `(0.25, 4)`; the true preference for the k_max 0.2 values
  is at least as strong as measured. A scan at a prior draw's true phases (the twin's truth, `LA_DIAG_X` = its
  block-keyed truth) is the clean version and the one 7.23 used on Abacus.
* **Adjoint check (grid artefact, not a gradient fault):** at the k_max 0.4 optimum `dU/dsigma_1 = +3.4e3`, not 0. The
  profile there is sharply asymmetric (`2 dL = 1548 / 0 / 128` at `sigma_1 = 1 / 2 / 3`), so the parabola through those
  three points puts the vertex at 2.42 with a formal `+- 0.02` that the adjoint contradicts: the minimum lies between
  2 and 2.4 and the grid (spacing 1) cannot place it. At k_max 0.2 the parabola (through 4, 6, 8) is `+- 0.4` and
  shallow (`2 dL = 17 / 0 / 32`), fine for the decision above. The FoG adjoint itself passed this run's gradient gate
  (sec 8: `5e-6 / 3e-6`). A finer `sigma_1` grid around 2-3 is needed before quoting any k_max >= 0.3 value.

**The clean control (14:20-15:00, last 45 min of the node): the same scan at the mock's TRUE phases on the faithful-twin
data** (`biasscan_bgsany_mock2_truth`; mock = sec 13's two-map + CIC noise, truth phases `block_noise(0)` saved as
`/pscratch/sd/c/cjacobus/hyppm_runs/bgsany_mock_truth_x_seed0.npy`; sigma_1 grid 3 / 4 / 6, k_max 0.15-0.3; the mock was
generated with c0 = (1, 0.3, 0, 0, 0), f_s = 0.25, sigma_1 = 4):

| k_max | c recovered | (f_s, sigma_1) recovered | 2 dL vs no FoG |
|---|---|---|---|
| 0.15 | 1.0006 0.302 -0.003 +0.004 +0.02 | (0.26 [0.24, 0.28], 3.7 +- 1.6) | 104 |
| 0.20 | 1.0006 0.301 -0.002 +0.003 +0.02 | (0.25 [0.24, 0.26], 3.86 +- 0.54) | 366 |
| 0.25 | 1.0006 0.301 -0.001 +0.003 +0.01 | (0.25 [0.25, 0.26], 3.86 +- 0.25) | 885 |
| 0.30 | 1.0006 0.301 -0.001 +0.002 +0.01 | (0.25 [0.25, 0.25], 3.89 +- 0.14) | 1683 |

Every coefficient and both FoG parameters come back at their generating values within the quoted errors at EVERY k_max,
with no k_max trend (the counterterm variant also returns its extra terms at ~0). So, with the data's own noise
structure on this footprint: **the estimator is unbiased, and the real data's run-away above k_max 0.25 -- (0.42, 2.75)
at 0.3 against the mock's (0.25, 3.9) -- is model error** (the single-pair FoG + 5-term HEFT not describing the data's
small-scale anisotropy), not a noise or estimator effect. The real data's `c_1 = 1.06` against the mock's `1.0006` says the
held model under-predicts the data's mean galaxy amplitude by ~6% at the held c0 (the profile absorbs it; gbar(r) is the
data's own); `c_delta = 0.28` at k_max 0.2 against the mock's `0.301` is a ~2% lower linear bias than held. The two
scans together are the calibration statement for this sample: hold (1, 0.3, 0, 0, 0) and (0.25, 4.0) -- or the k_max 0.2
real-data values (1.06, 0.28, 0, 0, 0), (0.18, 5.7) -- and keep the likelihood band at or below k_max 0.25 for anything
that depends on the FoG being physical. The twin's phases are the right input for any future scan of a new tracer term. The adjoint at the mock's k_max 0.3 vertex (3.89) is `dU/dsigma_1 = -45` against a profile `2 dL = 40 / 0 / 229` at sigma_1 = 3 / 4 / 6: near-stationary and pointing from the parabola vertex toward the generating 4.0 -- the gradient and the profile agree here, where the real-data k_max 0.4 scan gave +3366 (its sharp, asymmetric profile and the unit grid, sec 12.1 above). Record: `results/heft_biasscan_biasscan_bgsany_mock2_truth.json`.

### 12.2 Survey-depth and mask-edge experiments on the data products (CPU)

(`results/bgsany_depth_overdispersion.json`; whitened data `h = (d - gbar) / sigma_raw` under the RAW noise map, windowed per
radial shell, band power against an iid null through the same window; the S1 script's CIC-aliased pure-noise reference
0.945 ... 0.402 at k = 0.058 ... 1.4 is what pure CIC-deposited Poisson noise gives. A first real-space version of this test
was wrong by construction -- a CIC-deposited Poisson field has ~0.3 of the nominal per-cell variance -- and is not reported.)

| R shell (n_eff) | data / null at k = 0.058 / 0.13 / 0.25 / 0.40 / 0.70 / 1.0 / 1.4 | excess over CIC-Poisson at k = 0.7 / 1.0 / 1.4 as P_eps [(Mpc/h)^3] |
|---|---|---|
| 0-300 (1.8e-2) | 267 / 120 / 39 / 14 / 3.9 / 2.1 / 0.88 | 240 / 141 / 68 |
| 300-600 (6.9e-3) | 133 / 50 / 18 / 7.5 / 2.3 / 1.3 / 0.63 | 301 / 172 / 81 |
| 600-1000 (2.2e-3) | 58 / 20 / 7.6 / 3.4 / 1.3 / 0.86 / 0.46 | 346 / 185 / 70 |

* **Depth.** The small-scale excess over CIC-Poisson, expressed as an over-dispersion, is the SAME in the three depth shells at
  fixed k (240 / 301 / 346 at k = 0.7, 68 / 81 / 70 at k = 1.4): no depth dependence beyond the n_eff scaling the floor already
  has. It still contains clustering signal (P_gg ~ 100-300 (Mpc/h)^3 at k = 0.7-1), so the true over-dispersion is at most the
  k = 1.4 value, ~70-80 (Mpc/h)^3; **ATLAS's 351 is 4-5x that** -- it absorbs clustering signal at k <= 1, which is why the band
  check reads 0.85 at k = 0.4 under it and the fit's residual sits at 0.76-0.94 of the noise at k = 0.13-0.3. The floor that
  matches the data's own scatter is ~80 with a signal-subtracted estimate (ATLAS's scripts/98) still to be made; a run at
  P_eps ~ 100 would be the next arm (more constraint, same mechanism control as 351 only if the near zone stays stable).
* **Fit quality by depth** (whitened fit - data residual / data, per band): at k <= 0.18 the fit captures 94-97% of the data's
  whitened power at R > 300 but only 83-94% at R < 300 (0.17 of the power unexplained at k = 0.058 in the near shell -- the
  global 2.0 chi2/dof in the lowest band is the NEAR zone); at k = 0.4 the unexplained fraction is 0.57 / 0.44 / 0.47.
* **Mask edges.** Cells with expected weighted count lambda < 1e-2 are 13% of the footprint and hold 2.1% of the galaxies
  (ATLAS drops 1.8% of BGS_ANY at mask edges with `min_edge_weight`); they carry 15% of the whitened data's sum of squares
  (sparse-cell spikes) and dropping them lowers the data's band power by 2.8% at k <= 0.3 and 6.6% at k = 1.4 -- a
  near-scale-independent 3% in the band, comparable to the fit's amplitude precision. Cells with lambda < 1e-3 (0.5% of the
  footprint, 480 galaxies) are negligible (1.2% of the whitened sum of squares) but hold the 130-sigma cells. The consistent
  treatment is ATLAS's: drop those galaxies AND zero the footprint there (`make_desi_bgs_data.py` keeps all galaxies on
  lambda > floor); built as data products, NOT run: `desi_bgsany_2x2x1_{nbar,data}_edge1e-2.npy` and
  `..._nbar_edge1e-2_od351.npy` (footprint 0.193 -> 0.167 of the box, 97.9% of the weighted galaxies kept, data mean on
  the kept footprint 1.016 vs 1.024 raw; launcher `BGSANY_DATA=..._data_edge1e-2.npy BGSANY_NBAR=..._nbar_edge1e-2_od351.npy`),
  and the lower-floor map `..._nbar_od100.npy` for a P_eps = 100 arm (`BGSANY_NBAR=`). Each has a `_meta.json`.

## 13. The faithful twin, second attempt (submitted 2026-10-19 13:05 for overnight; tag `lcmap_bgsany_mock2_2x2x1_heft_od`)

The weekend twin (sec 11) was not a faithful twin of the real run in two ways, both now options of the driver and
defaults of the launcher's `REAL=0` branch:

1. **Two noise maps** (`LH_NBAR_GEN`, launcher `BGSANY_NBAR_GEN`): the mock's noise is DRAWN at the raw Poisson-level
   `n_eff(x)` (`desi_bgsany_2x2x1_nbar.npy`) while the likelihood whitens by the floored map (`..._od351.npy`), as the real
   data are. The weekend twin drew its noise from the floored map (whitened std 1.04 against the data's 0.47) and fitted
   Gaussian noise the data do not have. The driver asserts the two maps share a footprint and logs the median ratio of
   generation to likelihood noise variance in the footprint.
2. **CIC-deposited noise** (`LH_NOISE_CIC=1`): the data's shot noise is a Poisson point process deposited with CIC, not
   white per-cell Gaussian noise. Galaxies at positions uniform within a cell give a per-cell variance `(2/3)^3 = 0.296`
   of the nominal `1/(n dx^3)`, nearest-neighbour covariance `(1/6)(2/3)^2` per axis, and the alias-summed power
   `prod_i (2 + cos k_i dx) / 3` (Jing 2005's CIC `C2 = 1 - 2/3 sin^2(k dx/2)` per axis). The driver filters the white
   block-keyed noise by the square root of that spectrum (one global FFT pair, after the `n_eff(x)` scaling). Verified on
   CPU against a direct CIC deposit of Poisson points (`128^3`, 4 per cell): per-cell variance `0.2964` direct vs `0.2968`
   filtered (`0.2963` expected); lag (1,0,0)/(1,1,0)/(1,1,1)/(2,0,0) covariances `+0.0743/+0.0187/+0.0047/+0.0003` direct vs
   `+0.0741/+0.0185/+0.0046/-0.0001` filtered (`+0.0741/+0.0185/+0.0046/0`); shell power from `k/k_Nyq` 0-0.125 to
   0.875-1 `1.035 0.944 0.852 0.724 0.590 0.464 0.357 0.273` direct vs `1.031 0.929 0.839 0.728 0.591 0.467 0.358 0.274`
   filtered. Without it the twin's noise carries 3.4x the data's per-cell scatter and 1.05-1.2x its power in the band
   `k <= 0.4` (the sec 12 CIC-Poisson reference is 0.945 at k = 0.058, 0.85 at k = 0.4). The driver logs the unit noise's
   std in the footprint: `0.544` with CIC, `1.000` white.
   **Order matters, and the first smoke test caught it:** filtering the field AFTER scaling by `sqrt(sig2_gen(x))` gave a
   whitened std of `1568` -- the Gaussian values of sparse cells (`n_eff` clipped to `1e-12` outside the footprint,
   `lambda ~ 1e-5` at its edge, so sigma of order `1e5` and `300` in units of 1 + delta) leak at the 1/6 kernel weight into
   dense neighbours whose own sigma is of order 1. The driver now filters the UNIT noise and scales afterwards: per-cell
   variance `0.296 / (n_eff dx^3)` locally, the CIC correlation everywhere `n_eff` is smooth. At a sharp `n_eff` edge this
   is an approximation on the side the Gaussian likelihood already gets wrong (a Poisson process in a `lambda = 1e-5`
   cell is 0 almost always, a Gaussian never is); the sparse-cell issue is the mask-edge item of sec 12.2.

Everything else is the real run's configuration (sec 8 launcher, od351 likelihood map, held c0, 50-iteration schedule)
plus the settle phase of sec 11 from the start (`LA_SCHED_ITERS=50 LA_ITERS=60`; the schedule is a function of
`LA_SCHED_ITERS`, iterations past it hold the final band and the prior centre). Chain (SLURM env stripped, afterany):
GPU `60009275 -> 60009276 -> 60009277` (`slurm/lc_map_bgsany_2x2x1_1node.sbatch` with `REAL=0 BGSANY_NBAR=..._od351.npy
BGSANY_NBAR_GEN=..._nbar.npy LA_SCHED_ITERS=50 LA_ITERS=60 TAG=lcmap_bgsany_mock2_2x2x1_heft_od`), then the CPU post job
`60009278` (`TRUTH_SEED=0`: figures, movie, summary and the sec 11 IC suite against the block-keyed truth). The two leftover
weekend jobs of the real tag (`59878388`, its post `59878390`; the run was complete and post-processed on 10-16) were
cancelled.

**Smoke test on the node (14:16, tag `smoke_mock2b_bgsany_2x2x1`, `LA_SMOKE=1`):** the two-map line (median generation /
likelihood noise variance in the footprint `0.540`: ATLAS's floor roughly doubles the noise the likelihood assumes at the
median cell), the CIC line (`0.544`), the absolute checks, the Wiener start (realisation kurtosis `+0.01`, A outside
`1.00-1.01`) and iteration 0 (`U 29500`, r rising) all ran through; it then stopped on the driver's wall-clock guard. The
first attempt (filter after scaling) was caught by the CIC line reading `1568`, see above; the chain was still queued, so
it runs the fixed driver.

**Chunk 1 (2026-10-20, started 06:41 after a 17.5 h queue wait, nid008500):** the faithful twin stays Gaussian through
the stretch where the weekend twin broke. IC health against the truth every 3 iterations (the line is printed at the START
of the iteration named; kurtosis / r in the first five shells / A inside, first five shells):

| it | faithful twin kurtosis | r | A inside | weekend twin kurtosis |
|---|---|---|---|---|
| 15 | 0.00 | 0.82 0.75 0.53 0.27 0.09 | 1.02 1.04 1.03 1.03 1.01 | 0.01 (A 1.28 1.18 0.90 0.85 0.85) |
| 21 | 0.05 | 0.89 0.87 0.74 0.55 0.25 | 0.98 1.00 0.96 0.91 0.89 | 0.01 |
| 30 | 0.02 | 0.92 0.91 0.83 0.71 0.45 | 1.00 1.01 0.97 0.92 0.85 | 0.02 |
| 33 | 0.02 | 0.92 0.91 0.84 0.72 0.48 | 1.00 1.02 0.97 0.93 0.86 | 0.09 |
| 36 | 0.02 | 0.92 0.91 0.84 0.73 0.48 | 1.00 1.01 0.97 0.93 0.88 | 0.46 |
| 39 | 0.02 | 0.92 0.91 0.84 0.73 0.49 | 1.00 1.01 0.97 0.93 0.89 | 73 (it 40) |
| 42 | 0.02 | 0.91 0.91 0.84 0.73 0.49 | 1.00 1.01 0.97 0.93 0.89 | 65 (it 43) |

A outside the footprint 1.00-1.02 throughout; U at matched iterations 3.8x below the weekend twin's (the data-like noise).
Chunk 1 stopped on the wall clock after iteration 43 (10:26; kurtosis 0.02, r 0.91 0.91 0.85 0.74 0.50 at its last check);
chunk 2 (`60009276`) had no queue estimate after 6 h, so at 16:47 the chain (`60009276/77/78`) was cancelled and the run resumed
INTERACTIVELY from the saved iteration 44 on an 80 GB node (`results/lc-bgsany-mock2-interactive-nid200320.out`, same launcher env,
`LAUNCH=`), the post steps run on that node afterwards.
The one blip, 0.05 at iterations 21-24, relaxed to 0.02 by 27. (The sentence this paragraph first carried -- "the kicked
held phase does NOT plant structure at the data's noise" -- was written on these cell-scale numbers and is WITHDRAWN below:
the global kurtosis is blind to a compact feature, the same way r(k) is.)

**Completed 2026-10-20 17:48 (60/60; iterations 44-59 interactively on nid200320).** Endpoints, settle phase included:

| | faithful twin (it 60) | weekend twin (settle, it 60) | real run (settle, it 60) |
|---|---|---|---|
| IC kurtosis (cell scale, 3D) | 0.03 | 4.5 | 0.00 |
| r vs truth, shells k = 0.025-0.25 | 0.93 0.92 0.86 0.75 0.52 | 0.89 0.87 0.77 0.65 0.42 | (model-vs-data 0.98 0.98 0.97 0.95 0.91) |
| A inside, 10 shells | 1.01 1.02 0.99 0.96 0.90 0.86 0.90 0.97 0.99 1.00 | 1.04 1.07 1.06 1.03 0.97 0.90 0.89 0.94 0.97 1.00 | 0.99 0.98 0.96 0.93 0.87 0.85 0.91 0.97 0.99 1.00 |
| A outside | 1.00-1.03 | 1.00-1.03 | 1.00-1.02 |
| U, last scheduled -> settled | 571k -> 466k (-18%) | 1128k -> 713k (-37%) | 512k -> 423k (-18%) |

By every runbook health number the faithful twin is the real run's twin: the same amplitude profile shell by shell, the
same -18% settle (the weekend twin's -37% was planted structure draining), kurtosis 0.03.

**But the four-panel figure's IC-slab table (the check that caught the first arm by eye) finds one planted peak**: in the
mid-z slab, 2 Mpc/h smoothed, the 300-600 Mpc/h shell has excess kurtosis `+17.3` (real run `+0.08`, truth slab `+0.05`),
21 pixels above 8 sigma and a maximum of `+20.8 sigma` at cell (458, 332), R = 365 Mpc/h, where the TRUTH IC reads
`+2.3 sigma` (fit - truth `+18.4`); the fit's matter there is 2.4x over-collapsed (5x5 max 99.5 vs the truth's 41.9), the
pixels above 8 sigma span 43 x 254 Mpc/h. The other three shells are Gaussian (kurtosis 0.25 / 0.24 / 0.02, fit - truth
within 5 sigma). Traced through the 23 movie frames (2 Mpc/h slab, max |w| in the footprint / shell kurtosis):
frames 0-6 (iterations 0-17) 5-7 sigma / 0.2-0.5; **frames 7-8 (iterations ~18-21) 16-17.5 sigma / 6-10** -- a first
planting, which is the cell-scale 0.05 blip, and which RELAXED to 10-12 sigma / 2-3 by frame 17 (iteration 43); then
**frames 18-19 (iterations ~47-50) 19.6 -> 27 sigma / 19 -> 43** at (458, 332), decaying to 20.8 / 17 through the settle.
So the kicked held phase at the band's final width plants a compact 20-sigma IC peak on a real 2-sigma one, at
R = 365 (n_eff ~ 5e-3) -- at the data's noise, with the over-dispersion floor on. It is two orders of magnitude smaller
than the weekend twin's (whose 4 Mpc/h kurtosis reached 368 in R 150-300 and 21 in R 300-600 against the real run's
0.23 / 0.13), and invisible to the cell-scale kurtosis, A(k) and r(k): the 3D suite's 4 Mpc/h kurtosis by zone, running
in the post job, is the number that puts it on the same scale as the real run's `0.07 / 0.12 / 0.10` (R 0-150 /
150-300 / 300-600, settled).

**The planted blobs, and what they are not.** Connected regions above 6 sigma in the smoothed footprint slab (array
`[x, y]`, positions in Mpc/h, observer at (1000, 1000)):

| blob | pixels | peak (fit) | truth at peak | (x, y) | R | matter fit / truth (5x5 max) | lambda per cell (9^3 median) | cells to the mask edge | mock data 1 + delta_g (5x5 median / max) |
|---|---|---|---|---|---|---|---|---|---|
| A | 16 | +20.8 | +2.3 | (650, 896) | 365 | 99.5 / 41.9 | 0.17 | 18 | 6.4 / 19.9 |
| B | 11 | +11.3 | +1.3 | (682, 1139) | 347 | 2.1 / 5.9 | 0.17 | 11 | 0.7 / 2.7 |
| C | 7 | +7.1 | +0.7 | (635, 861) | 391 | 5.7 / 8.1 | 0.16 | 32 | 2.4 / 11.2 |
| D | 1 | -6.3 | -1.3 | (666, 1143) | 363 | 0.6 / 2.4 | 0.16 | 13 | 0.6 / 2.7 |

All four sit in one region 350-390 Mpc/h to the left of the observer, in cells with an expected weighted count of
0.16-0.20 (ABOVE the shell's median 0.096; 0.3% of the shell is below 0.01), 11-32 cells from the nearest footprint
boundary: **not the sparse-cell / mask-edge artefact of sec 12.2.** Blob A is a real cluster (truth matter 42, mock
data 1 + delta_g up to 20) that the fit over-collapses to 100 by planting a +20 sigma IC peak on the truth's +2.3; blob B
is a peak planted where the fit's matter is LOWER than the truth's (2.1 vs 5.9). The data there are not noisier than
elsewhere (per-cell sigma of 1 + delta_g ~ 1.3 at that count), so this is the optimiser's peak-planting mode on a
strongly nonlinear knot -- the same class as the first arm's troughs under clusters, two orders of magnitude weaker,
and at the data's noise. Whether it is a stable minimum is the open question: the peak decayed 27 -> 21 sigma over the
nine settle iterations, so the finished run was copied and settled a further 20 iterations
(`lcmap_bgsany_mock2_2x2x1_heft_od_settle80`, `LA_SCHED_ITERS=50 LA_ITERS=80`, interactive on nid200320, log
`results/lc-bgsany-mock2-settle80-nid200320.out`): if blob A drains, the production recipe needs a LONGER settle than
10 iterations; if it stays, it is a local minimum the kicks found and the settle cannot leave.

The same blob finder on the other runs' final mid-z slabs (2 Mpc/h smoothed, by shell: max |w| / pixels above 6 sigma /
blobs) makes the comparison exact:

| run | R 0-150 | R 150-300 | R 300-600 | R 600-1000 |
|---|---|---|---|---|
| real run, it 50 | 3.8 / 0 / 0 | 4.7 / 0 / 0 | 4.8 / 0 / 0 | 4.4 / 0 / 0 |
| real run, settled it 60 | 3.3 / 0 / 0 | 4.3 / 0 / 0 | 5.4 / 0 / 0 | 4.9 / 0 / 0 |
| weekend twin, settled it 60 | 8.6 / 18 / 2 | 8.9 / 16 / 4 | 44.8 / 73 / 6 | 4.1 / 0 / 0 |
| faithful twin, it 60 | 4.1 / 0 / 0 | 4.5 / 0 / 0 | 20.8 / 35 / 4 | 4.3 / 0 / 0 |

The real run has NOTHING above 5.4 sigma anywhere in the slab at either stage; the faithful twin is clean in three
shells and carries the one blob group in 300-600; the weekend twin had blobs in three shells.

**The 3D IC suite on the finished twin (`results/ic_gauss_lcmap_bgsany_mock2_2x2x1_heft_od.json`, iteration 60)** puts
the planting on the real run's scale. Cell scale: Gaussian in every zone (excess kurtosis 0.000-0.012, 3/4/5-sigma tails
equal to the null's and the truth's). Smoothed at 4 Mpc/h, excess kurtosis by zone (null in brackets):

| zone | faithful twin | real run, settled (sec 11) | weekend twin (it 50) |
|---|---|---|---|
| footprint | 0.455 (-0.005) | 0.036 | 219 |
| R 0-150 | 0.155 (-0.06) | 0.074 | 1.7 |
| R 150-300 | 0.135 (0.03) | 0.125 | 368 |
| R 300-600 | **1.546** (-0.02) | 0.100 | 20.9 |
| R 600-1000 | 0.069 (0.00) | -- | -- |

At 16 Mpc/h every zone is within the null's scatter (0.04-0.21 against null 0.17-0.54 in the small near zones). So the
twin's planting is confined to the 300-600 shell, where it is 15x the real run's number and 14x below the weekend
twin's; the near zone, where the weekend twin and the first real arm failed, is as clean as the real run's. Fourier:
A inside 0.99 / 1.02 / 0.98 / 0.96 / 0.90 / 0.86 / 0.91 / 0.98 / 0.99 / 1.00 at k = 0.038-0.65 (the real run's profile
within 0.02 at every shell), A outside 1.00-1.02, r against the truth inside 0.88 / 0.88 / 0.81 / 0.71 / 0.48 / 0.24 /
0.07 at k = 0.038 / 0.073 / 0.11 / 0.155 / 0.21 / 0.28 / 0.35 (zero outside), IC LOS quadrupole within the null
(|P2/P0| <= 0.06 vs null 0.04). This is the honest recovery figure for the real-data configuration on this volume:
r >= 0.8 to k ~ 0.11, 0.7 at 0.155, 0.5 at 0.21, with the band's cap at 0.4 buying nothing beyond k ~ 0.3.

**The extended settle drains the planted peak completely (iterations 60-79 on the copy, 17:55-18:58, U 465.9k ->
444.9k).** Blob A in the smoothed slab, frame by frame (~2.5 iterations per frame; the truth there is +2.3 sigma):

| frame | ~it | A | B | C | max in footprint | 300-600 kurtosis | pixels > 8 / > 6 |
|---|---|---|---|---|---|---|---|
| 22 | 59 | +20.8 | +11.3 | +7.1 | 20.8 | 17.3 | 21 / 35 |
| 24 | 64 | +16.0 | +10.6 | +7.0 | 16.0 | 8.1 | 17 / 35 |
| 25 | 67 | +10.5 | +10.1 | +6.2 | 10.5 | 3.2 | 11 / 31 |
| 26 | 69 | +4.3 | +8.9 | +6.0 | 9.0 | 1.6 | 3 / 16 |
| 27 | 72 | +1.7 | +7.9 | +5.6 | 8.1 | 1.0 | 1 / 11 |
| 28 | 74 | -0.4 | +6.2 | +5.7 | 7.2 | 0.7 | 0 / 9 |
| 30 | 79 | -1.3 | +3.5 | +5.2 | 7.0 | 0.42 | 0 / 3 |

The cluster's matter went from 99.5 back to 43.8 (truth 41.9); B and C are still relaxing (3.5 / 5.2 against the
truth's 1.3 / 0.7), U is still falling at ~0.15% per iteration. So the kicked phase's planting is a transient the held
phase removes -- slowly at first (20.8 -> 16 over five iterations) and then within ten -- and **the 10-iteration settle
of the production recipe (sec 11) is too short: the recipe is now `LA_SCHED_ITERS=50 LA_ITERS=80`** (30 held iterations,
~70 min on one node), with the blob finder above (`max |w|`, pixels above 6 sigma, by shell, on the smoothed footprint slab)
as the gate the cell-scale kurtosis cannot provide -- now built into `plot_bgsany_four_panel.py` (every post job prints
`IC slab BLOB GATE: PASS/FAIL` with the max, the pixels above 6 sigma and the blob count per shell; the twin's iteration-60
frame reads FAIL at 20.4 sigma / 35 pixels / 4 blobs, the real run PASS at <= 5.4). The real run's endpoint was extended the same way
(`lcmap_bgsany_2x2x1_heft_od_settle80`, below).

**The real run's endpoint under the new recipe (`lcmap_bgsany_2x2x1_heft_od_settle80`, iterations 60-79 on a copy of the
settled run, 18:57-19:59 on nid200320, log `results/lc-bgsany-heftod-settle80-nid200320.out`):** U 422.5k -> 407.6k (-3.5%,
still falling at 0.1% per iteration at the end), kurtosis 0.00 throughout, A inside 1.01 1.00 0.99 0.95 0.89 0.86 0.92 0.97
0.99 1.00 (from 0.99 0.98 0.96 0.93 0.87 0.85 0.91 0.97 0.99 1.00 at iteration 60: every constrained shell up by 0.01-0.02),
A outside 1.00-1.02. The smoothed-slab blob finder on its last frame: max |w| 3.4 / 4.2 / 4.2 / 5.2 sigma in the four shells,
nothing above 6 sigma, 300-600 kurtosis 0.14 -> 0.04. **This is the production endpoint for the volume from now on
(iteration 80; its post-processing, four-panel figure and IC suite are under the `_settle80` tag).** The twin at the same
iteration: 3.6 / 4.4 / 7.0 / 4.7, three pixels above 6 sigma left in 300-600 (blobs B and C at 3.5 and 5.2, still relaxing).
Its 3D suite (`results/ic_gauss_lcmap_bgsany_2x2x1_heft_od_settle80.json`): 4 Mpc/h excess kurtosis footprint 0.040,
R 0-150 / 150-300 / 300-600 / 600-1000 = 0.11 / 0.10 / 0.08 / 0.02 (iteration 60: 0.07 / 0.12 / 0.10 / --), 16 Mpc/h within
the null everywhere, A inside 1.00 1.00 0.98 0.94 0.89 0.87 0.92 0.98 0.99 1.00, A outside 1.00-1.02, IC quadrupole
|P2/P0| <= 0.05; four-panel blob gate PASS (max 3.3 / 4.0 / 4.0 / 5.0 sigma, nothing above 6; galaxy pixel r 0.47 against
DESI at 8 Mpc/h smoothing, as at iteration 60).
The twin's iteration-80 suite (`results/ic_gauss_lcmap_bgsany_mock2_2x2x1_heft_od_settle80.json`): 4 Mpc/h kurtosis
footprint 0.14 (from 0.455), R 300-600 0.36 (from 1.55; real run 0.08), near zones 0.13 / 0.08; A inside 1.01 1.04 1.01
0.97 0.90 0.88 0.93 0.98 0.99 1.00; r against the truth 0.89 / 0.88 / 0.82 / 0.71 / 0.49 / 0.24 / 0.07 -- unchanged from
iteration 60 to within 0.01: draining the peak costs nothing in recovery. Blob gate at iteration 80: max 6.8 sigma, 3
pixels in one blob (the relaxing blob C), formally FAIL against the 6-sigma line, 20 iterations from 20.8 sigma; another
10-20 held iterations would clear it. The residual twin-vs-real difference (0.36 vs 0.08 at 4 Mpc/h in 300-600) is this
one relaxing blob.
**Settled on to iteration 100 (`lcmap_bgsany_mock2_2x2x1_heft_od_settle100`, 20:11-21:10): blob gate PASS** (max 3.9 / 4.1 /
4.8 / 4.7 sigma by shell, no pixel above 6, 300-600 slab kurtosis 0.14), U 444.9k -> 438.8k, r against the truth 0.94 /
0.93 / 0.87 / 0.76 / 0.54 (up by 0.01 in the first shells), kurtosis 0.01. So the twin needs ~45 held iterations to pass
the gate cleanly against the real run's 10-30; 30 is the minimum for the recipe, 50 the comfortable value. One watch
item: the twin's largest-scale amplitude inside the footprint creeps up through the long held phase (A in the two lowest
shells 1.01 / 1.02 at 60, 1.02 / 1.04 at 80, 1.04 / 1.05 at 100), while the real run's stays at 1.00-1.01; judge a long
settle on A as well as on the gate.

Also noted: the four-panel and model-vs-data figures report a galaxy pixel correlation of `r = 0.00` for the twin.
That is a DISPLAY artefact of the mock's data panel, not of the fit: the mock's `1 + delta_g` at the footprint's sparse
cells (`lambda ~ 1e-5`) is Gaussian with sigma ~ 300, so the raw slab's pixel statistics (std 7e4, max 5e5) are those
cells; the real data's are Poisson zeros. The likelihood whitens them to O(1). The IC suite's r(k) against the truth is
the statistic to read for the twin.

The twin's r against the truth (0.92 / 0.86 / 0.75 / 0.52 in shells 2-5) is the honest recovery figure for this volume;
the real run's 0.97 / 0.96 / 0.94 / 0.89 are model-vs-data and include the fitted noise.

**What to read in the morning** (`results/lc-bgsany-60009275.out` first): the `[lc] mock noise` line (whitened std
`0.544`), the `[lc] mock noise GENERATED` ratio, then the health checks as in sec 10 -- realisation kurtosis, A inside /
outside, r against the truth by band -- and whether the near-zone structures of the weekend twin (kurtosis 73 at
iteration 42, 12 at 49, draining to 4.5 in the settle phase) recur. If the faithful twin stays Gaussian (kurtosis <= 0.05)
and reaches the real run's r, the real run's recipe is validated on a mock with the data's noise; if it still plants
structure at R 150-300 Mpc/h, the mechanism is the noise-dominated near zone itself (the model's own mock at the data's
noise), not the likelihood's over-dispersion mismatch, and the s(k) model-error term / a higher floor is next. Then
`results/ic_gauss_lcmap_bgsany_mock2_2x2x1_heft_od.json` (sec 11's table, with the truth columns) and
`figures/four_panel_lcmap_bgsany_mock2_2x2x1_heft_od.png`.

### 13.1 Four-panel animations of every chain (2026-10-20 evening; `investigations/plot_bgsany_four_panel_movie.py`)

One movie per chain in `/pscratch/sd/c/cjacobus/hyppm_movies/four_panel_<tag>.mp4` (frames in `four_panel_<tag>/`,
per-frame blob statistics in `four_panel_<tag>_frames.json`; 3 fps, one frame per saved movie frame = every ~2.5
iterations; the latest copy of a chain carries the whole chain's frames). Same four panels and transforms as the still;
the title line carries the iteration, the band's `k_max`, the smoothed IC slab's max `|delta_L / sigma|` in the four
radial shells and the blob gate verdict; every connected region above 6 sigma is circled in the IC panel (lime, with its
peak value), recorded pathology sites are dashed circles in all four panels.

| movie (tag) | chain | what to watch |
|---|---|---|
| `lcmap_bgsany_2x2x1` | arm 1: HEFT profiled then held, raw noise map (sec 7) | troughs dug under the near-zone clusters from iteration ~9, the (946, 907) site, blobs multiplying to 12 by iteration 40 |
| `lcmap_bgsany_2x2x1_hod` | arm 2: monotone hod at the Abacus-BGS calibration (sec 7) | peaks planted under the same clusters, faster (kurtosis 25 by iteration 15) |
| `lcmap_bgsany_2x2x1_heft_od_settle80` | production chain: held b = 1.3 + over-dispersion floor, schedule 50 + settle 30 (secs 8-11, 13) | nothing above 5.4 sigma at any frame, gate PASS throughout |
| `lcmap_bgsany_mock_2x2x1_heft_od_settle` | weekend twin, noise 2x the data's (sec 11) | structures planted at R 150-300 from iteration ~36 (max 45 sigma) AND two evacuated spheres ~100 Mpc/h across in the matter and predicted-galaxy panels at (1200, 1100) and (800, 1050) -- the voids-under-clusters mode of arm 1 (sec 7) on the mock; partly draining in the settle |
| `lcmap_bgsany_mock2_2x2x1_heft_od_settle100` | faithful twin, data-like noise, settle to 100 (sec 13) | the first 16-sigma transient at iterations ~18-21, blob A (+20.8 sigma on a real cluster at R 365) at ~47-50, drained by the held phase |

**Residual variant** (`--panel4 residual`): the fourth panel is predicted minus observed `delta_g`, both smoothed at 8 Mpc/h
inside the footprint (mask-normalised, no leakage across the edge; the smoothing the quoted pixel correlation uses -- a
per-cell difference would only show the Poisson sparsity), cmocean balance over +-1, with the smoothed-field r and the
residual and data rms in the panel title and in `..._resid_frames.json`. Rendered for the production chain:
`four_panel_lcmap_bgsany_2x2x1_heft_od_settle80_resid.mp4`. With `--resid-smooth 0` the difference is taken at the native
cell with no smoothing (asinh stretch over +-10, per-cell pixel r in the title):
`four_panel_lcmap_bgsany_2x2x1_heft_od_settle80_resid0.mp4` -- at the endpoint r = 0.47, residual rms 2.52 against the
data's 2.81, i.e. the Poisson sampling of a 1.95 Mpc/h cell (empty cells read -1, occupied ones +5 to +25) dominates the
per-cell difference, which is why the quoted correlations are defined at 8 Mpc/h.

### 13.2 The observer's neighbourhood at the native cell: `figures/four_panel_zoom_lcmap_bgsany_2x2x1_heft_od_settle80_R200.{png,pdf}` (2026-11-02, user request)

**Why a new frame was needed.** The movie frames (`ms_msl_movie_<tag>/frames.npz`, the input of every four-panel figure
and animation above) store the delta_L and matter slabs as 2 x 2 cell averages (512^2 at 3.91 Mpc/h; the galaxy and
data slabs are native 1024^2). A zoom to |x - x_obs|, |y - y_obs| <= 200 Mpc/h from them is 102 pixels across in the
two upper panels. The native 1.95 Mpc/h cell is the finest information the forward has (one particle per cell, CIC
painting), so "higher resolution" means re-extracting the slabs at the native cell from the endpoint state.

**How (built, gated, 19 min on one 80 GB node):** `lightcone_map_sharded.py` takes `LA_SNAP_ONLY=<name>`: the cached setup,
the resume (state, replayed prior centre, refreshed mass), ONE forward at the saved state (`U_only`, no adjoint), the start
diagnostics and the start frame alone, written to `ms_msl_movie_<tag>_<name>/frames.npz` -- the run's own movie, history
and state are not touched -- then exit; `LA_FRAME_DS=1` makes the movie's `gslab` keep the native cell (default 2 = the
movie's average; `meta.json` records `dx` accordingly). Wrapper `slurm/lc_bgsany_snapshot.sbatch` (debug queue, 30 min;
`LA_SCHED_ITERS=50 LA_ITERS=81`, the run's od351 map); run here through the interactive QOS, which refuses `sbatch` but
takes `salloc ... bash slurm/lc_bgsany_snapshot.sbatch` (started at once; the regular queue quoted four days, debug 2.5 h).
Log `results/lc-bgsany-snap-interactive.out`. Figure: `investigations/plot_bgsany_four_panel_zoom.py TAG MASK [R=200]
[FRAMES=native]`, the conventions of `plot_bgsany_four_panel.py` computed on the FULL slab before the crop (2 Mpc/h
smoothing of delta_L in units of the full slab's std, gbar(r) in 10 Mpc/h rings, asinh stretches and limits as before),
coordinates relative to the observer, footprint outlined on every panel and greyed on the data panel; falls back to the
movie's last frame (and says so in the title) when no native frame exists.

**The snapshot's forward is the run's own, to the gated level:** objective U = 407575.7 against the run's last iteration
407574.9 (2 x 10^-6); model-vs-DESI r 0.98 / 0.98 / 0.97 / 0.95 / 0.92 / 0.85 / 0.74 / 0.58 / 0.41 / 0.07, the run's final
line digit for digit; the 2 x 2 average of the native delta_L slab equals movie frame 30 to 7 x 10^-7 (the ICs are a
deterministic function of the state), the matter slab correlates with it at 0.999995 (max |difference| 0.24 in
rho / rhobar on cells reaching 100). The residual is the lptbc coarse window, which the code has widened since 2026-10-20
(115^3 with 117 Mpc/h beyond the potential window, against 99^3 / 55 Mpc/h in the settle80 chunk) -- the ~1e-4 level
GRAVITY_SPLIT_RESULTS gated for that window. Side effect to know: `pin_run` stamped the run's `pm_order.json` with
`lr lptbc, ghost 0, force split` at startup -- the dynamics this run already had (the 2026-10-16 launcher, periodic tile,
pre-convf force), so a resume behaves as before; any pre-2026-10-23 run gets the same stamps on its next start.

**The figure** (window +-200 Mpc/h = 204 native pixels across in all four panels; 28,647 footprint pixels): the near
zone's clusters, filaments and the FoG fingers of the predicted galaxies pointing at the observer, the DESI galaxies at the
native cell (0.07-0.4 galaxies per cell at n_eff 1e-2 .. 5e-2: a point map), the footprint's NGC / SGC wedges and the
mask-edge gaps. Galaxy panels inside the footprint and the window: pixel correlation r = 0.34 at the native cell (0.47 on
the full slab, sec 13.1's number), 0.87 after 4 Mpc/h smoothing. The coarse-frame fallback of the same window is
indistinguishable in these two numbers (they are set by the native galaxy panels), so the gain is in the delta_L and
matter panels only: 2x finer sampling and the 2 Mpc/h smoothing applied at the cell it was designed for.

## 6. How to continue (the launcher of sec 3 with `BGSANY_NBAR=..._nbar_od351.npy` is the production configuration, sec 10)

**Recipe update 2026-10-20 (sec 13):** run the schedule to 50 and settle to 80 (`LA_SCHED_ITERS=50 LA_ITERS=80`; 100 if the gate
still fails at 80 -- the twin needed ~45 held iterations), and gate the
endpoint on the smoothed-slab blob finder (nothing above ~6 sigma in any shell; the post job's `IC slab BLOB GATE` line) as
well as the runbook health lines.
The real run's production endpoint is `lcmap_bgsany_2x2x1_heft_od_settle80` (iteration 80), not the iteration-60 `_settle` tag.

Plot-tool fixes made for this run (2026-10-16): `plot_lc_convergence.py` marks the mass refreshes at the iterations
recorded in `mass_refresh*.json` (it assumed a 100-iteration schedule); `plot_desi_vs_model.py` takes the data panel's
title from `DVM_LABEL` (it hard-coded BGS_BRIGHT-21.5). Both run on the CPU (`JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=`)
while a driver holds the GPUs.

```bash
# resume / continue in 4-hour chunks (resumes from the tag's state; exits at once when complete):
PREV=; for i in 1 2; do PREV=$(sbatch --parsable ${PREV:+--dependency=afterany:$PREV} slurm/lc_map_bgsany_2x2x1_1node.sbatch); done
# the model's own mock in the same footprint (the nuisance decider):
REAL=0 sbatch slurm/lc_map_bgsany_2x2x1_1node.sbatch
# convergence figure; DESI-vs-model side by side (native cell, no smoothing -- FoG visible); movie:
python investigations/plot_lc_convergence.py lcmap_bgsany_2x2x1
DVM_LABEL="DESI DR1 BGS_ANY" python investigations/plot_desi_vs_model.py lcmap_bgsany_2x2x1 /pscratch/sd/c/cjacobus/desi_bgsany_footprint_slice_iz254_258.npy -1 0
python investigations/plot_bgsany_four_panel.py lcmap_bgsany_2x2x1 /pscratch/sd/c/cjacobus/desi_bgsany_footprint_slice_iz254_258.npy   # 4-panel: IC, matter, predicted / observed delta_g
# native-cell zoom (sec 13.2): first the snapshot frame on a GPU node, then the figure on the CPU
salloc -A nyx_g -C "gpu&hbm80g" -q interactive -N 1 -G 4 -c 128 -t 00:45:00 bash slurm/lc_bgsany_snapshot.sbatch   # TAG=... ; or sbatch (debug queue)
JAX_PLATFORMS=cpu python investigations/plot_bgsany_four_panel_zoom.py lcmap_bgsany_2x2x1_heft_od_settle80 /pscratch/sd/c/cjacobus/desi_bgsany_footprint_slice_iz254_258.npy 200
SIX_NOTRUTH=1 SIX_CONTOUR=/pscratch/sd/c/cjacobus/desi_bgsany_footprint_slice_iz254_258.npy \
  SIX_SET='IC_NORM = "none";ROW_LABELS = ["DESI DR1 BGS_ANY", "FIT"];GAL_TARGET = "data";GAL_SMOOTH_MPC = 0' \
  JAX_PLATFORMS=cpu python investigations/anneal_six_panel_render.py /pscratch/sd/c/cjacobus/hyppm_runs/ms_msl_movie_lcmap_bgsany_2x2x1 movie
```
