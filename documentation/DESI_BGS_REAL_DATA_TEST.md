# DESI_BGS_REAL_DATA_TEST.md -- the first lightcone MAP on real DESI data, and what it says about the halo model

**Date:** 2026-10-01. **Run:** tag `lcmap_desi_bgs_real`, 75 of 100 iterations, one 80 GB node (stopped by the wall
clock; resumable). **Purpose of this file:** the measured result, and the evidence the tracer ("halo model") needs to be
reconsidered and reparametrised before real-data inference is trusted. Operational how-to: `LIGHTCONE_MAP_RUNBOOK.md`
sec 5b; raw record: `GRAVITY_SPLIT_RESULTS.md`, last section.

**Follow-up (2026-10-01):** the redesign this file called for, its diagnostics (S1: residual chi^2, radial-shell bias,
quadrupole, and a strongly scale-dependent small-scale power excess of the model) and the runs testing it are in
`REALISTIC_HALO_MODEL.md`.

---

## 1. What was run

* **Data.** DESI DR1 `BGS_BRIGHT-21.5` clustering catalogs (NGC + SGC, `WEIGHT`, observed redshifts -> redshift
  space), gridded with ATLAS's own `cg_wiener` machinery (`investigations/make_desi_bgs_data.py`): Planck18 comoving
  Mpc/h, equatorial Cartesian axes, the cached separable random selection `N_ran = C_cap(ra,dec) p_cap(R)/R^2`,
  `alpha` over the footprint, `lambda = alpha N_ran`, `kappa = sum w^2 / sum w = 1.376`. Data `1 + delta_g = N_g/lambda`,
  noise density `n_eff = lambda/(kappa dx^3)`.
* **Geometry.** 2 x 2 x 0.25 Gpc/h slab in the equatorial plane, observer at the centre, `dx = 1.953 Mpc/h`,
  8 x 8 x 1 chunks of 250 Mpc/h. 126,844 galaxies, `R = 293-1083 Mpc/h`, footprint 43% of the slab, median
  `n_eff = 2.3e-4 (h/Mpc)^3`.
* **Model and anneal.** Exactly the production lightcone MAP (`LIGHTCONE_MAP_RUNBOOK.md`): FFT-free ICs, split-gravity
  mosaic, lightcone crossing, the collapse tracer with curved-sky RSD + per-level FoG; tblur band to `k = 0.4`,
  draw-centred prior with mode-wise pCN kicks, robust mass refresh. **The tracer had NO free parameters** -- its
  coefficients are the Quijote-calibrated ones (sec 4). Likelihood: real-space Gaussian, `sigma^2 = gbar(r) kappa/lambda`.
* **The data enter in model units** `d = gbar(r) (1 + delta_g)`, `gbar(r)` the model's own expected abundance profile
  from prior draws. The mock machinery still runs on a prior draw for the model's absolute checks (`sigma_8` 0.8332 vs
  0.8339, evolved matter skew +22.8: the model itself is calibrated).

## 2. Results

**Model galaxies against the DESI data inside the footprint** (narrow shells, footprint-apodised, iteration 75):

| k [h/Mpc] | 0.025-0.058 | -0.093 | -0.133 | -0.18 | -0.25 | -0.305 | -0.40 |
|---|---|---|---|---|---|---|---|
| r (model, data) | 0.93 | 0.95 | 0.94 | 0.92 | 0.89 | 0.85 | 0.78 |
| sqrt(P_model / P_data) | 0.98 | 0.96 | 0.93 | 0.90 | 0.86 | 0.81 | 0.74 |

* Smoothed slab, pixel correlation inside the footprint: **0.92 at 20 Mpc/h, 0.89 at 8, 0.79 at 3.** By eye at
  20 Mpc/h the large over- and under-densities correspond one for one.
* Healthy inference mechanics: IC excess kurtosis 0.00 and IC amplitude outside the footprint 1.00 at every iteration;
  the fit improved monotonically as the band opened, as on the mocks.
* Figures: `results/desi_bgs_vs_model_lcmap_desi_bgs_real{_s3,,_s20}.png` (3 / 8 / 20 Mpc/h),
  `results/lc_convergence_lcmap_desi_bgs_real.png`; movies (truth panels greyed)
  `/pscratch/sd/c/cjacobus/hyppm_movies/anneal_six_panel_ms_msl_movie_lcmap_desi_bgs_real{,_native}.mp4`.

**What these numbers do and do not show.** A high model-data `r` shows the fit tracks the data; it cannot show the fit
is RIGHT, and it cannot detect fitting of shot noise (the `sqrt(S/(S+N))` bound applies to the true field, not to an
estimate fitted to the data). The residual `chi^2`/dof by k band against its expectation is the missing test.

## 3. The halo-model mismatch -- four measurements

1. **Clustering amplitude: `b_BGS ~ 0.83 b_tracer`.** Absolute check at startup -- the data's band power against the
   model's own mock in the same footprint. Noise model verified separately: at `k = 0.7-1.4` the data's power equals
   kappa-Poisson x CIC window to 3-9%. At `k < 0.06` the data are 6.5x their noise against 9.4x for the mock, so
   `(b_data/b_model)^2 ~ 0.69`.
2. **The fit absorbs it the only way it can -- by shrinking the initial conditions.** The realisation's IC amplitude
   inside the footprint falls to ~0.8 of a prior draw at `k < 0.06` (outside: 1.00). This is the prior-arbitrage class
   CLAUDE.md warns about, here driven by a tracer-bias mismatch instead of a transfer function.
3. **...which also kills abundance: the fit's mean galaxy density in the footprint is 0.72 against the data's 0.93**
   (model units; 23% low). The mock fit was 10% low (0.82 vs 0.91), so roughly half is inherent to the MAP and half is
   the real-data mismatch. For a collapse tracer, lower IC amplitude means fewer barrier crossings -- amplitude and
   abundance are tied, and the model has no knob that moves one without the other.
4. **Fingers of God.** At native resolution the fit has them (radial/tangential gradient power 0.50; the mock's clean
   truth 0.43). The DESI data read 0.88 -- consistent with Poisson dots dominating a 10 Mpc/h slab at `n ~ 2e-4` (the
   mock's noisy data read 0.94), so FoG strength in the data is NOT yet measured. Expect the model's to be too strong:
   it is calibrated on an HOD with `f_sat = 0.30`, while a luminosity-threshold BGS sample is central-dominated.
   (Rendering note: the 8 Mpc/h smoothing used for the readable movie erases FoG entirely -- 0.50 -> 1.03.)

Smaller, known contributors: the 60% mass refresh was skipped (resume bug, fixed); the data's distances are Planck18,
the model's cosmology its own; 75 of 100 iterations.

## 4. The current halo model, and why it cannot fit this

`hyppm/tracer/hs_collapse_anneal.load_collapse_config()` + `hyppm/lightcone/chunk_hmc_mosaic.py`:

* A 10-level Lagrangian mass ladder (levels 4-13). At each level a probit collapse gate
  `g_l = Phi((delta_l - B_l)/tau_l)` with the **spherical-collapse barrier** `B_l = delta_c` (SC, adopted after SMT
  was measured wrong, HALO_SURROGATE_RESULTS sec 34) and widths `tau_l` from the measured barrier scatter.
* The galaxy field is **`n_g = sum_l b_l O_l`**: each level's gate-weighted particles deposited at their
  redshift-space positions, smeared along the line of sight by `sigma_los,l = gamma * sigma_add,l`
  (`gamma = 0.552`, `sigma_add` 2.5 -> 8.2 Mpc/h with mass).
* **Every number is fixed**, fitted once (`results/HS_GALRSD_real2_raw_pwhessian_sc_gfsat.json`) to a Quijote z = 0
  HOD galaxy sample: `n_bar = 3e-4`, `f_sat = 0.30`, `b_C = {C4: 60.0, C5: 21.9, C6: 15.1, C7: 9.0, C8: 16.7,
  C9: 42.6, C10: 60.1, C11: 62.5, C12: 61.9, C13: 68.2}`.

So the tracer is a specific simulated galaxy population, frozen at z = 0, and the inference has exactly one lever --
the initial conditions -- to reconcile it with a different real population across 0.1 < z < 0.4. Everything in sec 3
is that one lever being pulled to do a bias parameter's job.

## 5. How to parametrise it -- options for the discussion

Ordered from least to most change. Each lists what it fixes and the measurement that decides it.

**A. Global linear bias and abundance nuisances.** `n_g = A_n (1 + b_1 delta_coll) ...` with `b_1` (an overall scale
on the clustering part, i.e. `b_l -> s b_l` around the mean) and `A_n` (mean density) free, sampled or profiled.
Fixes measurements 1-3 directly and decouples amplitude from abundance. Two scalars; analytically profilable in a
Gaussian likelihood. **Decider:** does the IC amplitude inside the footprint return to ~1 and the abundance gap close,
with model-data `r` unchanged or better?

**B. Per-level coefficients as nuisances (the HEFT-style profiled solve the v3 design specified).** Free all ten
`b_l` (or a low-dimensional basis over mass: e.g. `log b_l` linear/quadratic in `log M_l`) and profile them by the
same least-squares solve HEFT uses, at every stop. This is LAGRANGIAN_HALO_SURROGATE_v3's own integration point
(`n_g = sum b_l O_l + sum b_i O_i^HEFT`) -- the lightcone path froze them for speed. Captures a different mass
weighting (a central-dominated BGS sample weights the high-mass levels differently than the `f_sat = 0.3` HOD).
**Decider:** `cond` of the profiled design (HALO_SURROGATE_RESULTS sec 38 measured `3.4e3` under SC) and stability
of the `b_l` across k bands and chunks.

**C. FoG amplitude as a nuisance.** One scalar `gamma` (already the parametrisation, currently fixed at 0.552), or
`f_sat`-like split into a central (no smear) and satellite (smeared) channel. Fixes measurement 4 once FoG strength in
the data is measured. **Decider:** the redshift-space quadrupole / the radial-vs-tangential anisotropy measured in 3D
(not on a thin slab) for data and model.

**D. Redshift evolution of bias.** The lightcone model already evolves the matter; the tracer coefficients are z = 0.
Parametrise `b_1(z) = b_1 (1 + beta (z - z_p))` or per-shell bias. BGS spans `0.1 < z < 0.4` here, where the linear
bias of a luminosity-threshold sample changes by O(10-20%). **Decider:** fit `b_1` in radial shells first (cheap,
diagnostic), adopt a functional form only if the shells disagree.

**E. Recalibrate the tracer to a BGS-like population.** Refit the ten `b_l` (+ `gamma`, barrier unchanged) against a
mock with BGS_BRIGHT-21.5 abundance and clustering (AbacusSummit BGS mocks, or an HOD tuned to the measured
`n(R)`, `b ~ 1.3-1.5`, low `f_sat`). Keeps the inference parameter-free but ties it to that mock's galaxy physics.
**Decider:** absolute check `sqrt(P_data/P_mock)` -> 1 at low k.

**Recommendation for the first iteration:** A + C (three scalars: `b_1`, `A_n`, `gamma`), profiled analytically inside
the existing likelihood -- smallest change, addresses all four measurements, and directly testable on the mock slab
(the nuisances must come back at 1 / 1 / 0.552 there) before touching real data. Then B if the mass weighting shows
in the residuals, D if radial-shell bias fits disagree. E is the alternative if marginalisation proves too expensive.

## 6. Checks to run first, before any new parametrisation

* Residual `chi^2`/dof by k band at the current endpoint (data vs fit), against the noise model -- tells whether the
  fit already chases noise (would argue for fewer, not more, free tracer parameters per mode).
* 3D FoG / quadrupole of data and model -- the decider for option C.
* `b_1` in radial shells of the data (option D's decider) -- cheap, from the existing grid.
* Re-run the real fit to 100 iterations with the 60% refresh (the resume fix) so the baseline is complete.
