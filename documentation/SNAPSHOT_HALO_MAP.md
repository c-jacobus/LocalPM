# SNAPSHOT_HALO_MAP.md -- the production halo model and MAP on a flat-sky snapshot (Abacus LRG cluster cube)

Started 2026-10-05 (user: "rebuild for the flat-sky snapshots with the full halo model; a test suite for Abacus
cosmology, systematics, Fisher; run on the 500 Mpc/h box of the ATLAS figure; record failures; do not impact the
production scripts and verified methods; refer to the runbook"). Method = LIGHTCONE_MAP_RUNBOOK.md section 1, run by
the production driver `investigations/lightcone_map_sharded.py`; the forward is the production
`hyppm/lightcone/lightcone_hmc_mosaic.py` with a runtime snapshot override. Read CLAUDE.md "A THIRD time" first.

## RESULT (2026-10-05, tag `snap_lrg_cluster_mono`)

100 iterations of the runbook MAP (production halo model, monotone LRG theta held, snapshot override, Abacus
cosmology, `LA_FISHER_LOCAL=1`, `LA_GBAR_FLAT=1`), ~50 s/iteration on 3 x A100-40GB. **Runbook health at the end:
realisation kurtosis -0.01, A inside 0.81-1.00, A outside 0.98-1.04 (1.19 in the slab's lowest, few-mode shell).**
Model galaxies vs the LRG data in the footprint: r = 0.98 / 0.98 / 0.96 / 0.95 / 0.93 / 0.90 / 0.84 / 0.72 / 0.57 in the
driver's shells 0.025-0.6. The massive right-edge cluster is reconstructed (the first, U-shaped-theta run carved a void
there -- failure 11).

Scored against the Abacus N-body truth on the cube region inside the slab (r(k), k = 0.013-0.8):
* Wiener (as solved, ATLAS): 0.988 / 0.968 / 0.959 / 0.946 / 0.907 / 0.851 / 0.796 / 0.733 / 0.635 / 0.524 / 0.404 / 0.311
* MAP realisation:           0.925 / 0.876 / 0.910 / 0.891 / 0.827 / 0.741 / 0.650 / 0.555 / 0.414 / 0.277 / 0.168 / 0.094
* forward(true IC), production model (the ceiling): 0.989 / 0.993 / 0.988 / 0.981 / 0.958 / 0.918 / 0.877 / 0.825 /
  0.739 / 0.614 / 0.465 / 0.314
A single realisation is a posterior SAMPLE (r ~ r_mean^2; see hyppm_abacus_lrg_cube_map memory / the earlier map_rb
analysis), so it sits below the Wiener MEAN by construction; a mean needs several seeds (not run: time). The production
chain's own ceiling (forward of the true ICs) is 0.92 at k = 0.17 and 0.74 at k = 0.35 -- lower than the run_chunk
512/Gpc forward's (0.97 at 0.35): the production dynamics' small-scale deficit (T3a, T7).

Products: `results/snapshot_halo_wiener_vs_map_snap_lrg_cluster_mono_2x2{,_rho}.png` (ATLAS 4-panel format: N-body,
galaxies, Wiener, MAP), `results/snapshot_halo_truthfwd_wiener_map_snap_lrg_cluster_mono_2x2{,_rho}.png` (the standing
ceiling figure: N-body, production forward of the TRUE ICs, Wiener, MAP), `..._rk.{png,json}`; movie
`/pscratch/sd/c/cjacobus/hyppm_movies/anneal_six_panel_ms_msl_movie_snap_lrg_cluster_mono_abacustruth.mp4` (35 frames;
target IC / DM panels are the ABACUS truth -- ICs from ic_dens_N576 with a prior draw above k = 0.905, DM from the
A-subsample particle layer -- the renderer's fixed "z = 0" DM title is wrong: the snapshot is z = 0.5).

## How to rerun (any snapshot sample on this cube; ~2.5 h on one 4 x A100-40GB node)

1. **Tracer calibration at z = 0.5 on the Abacus small boxes** (true ICs, out of sample):
   `AL_SAMPLE=<lrg|bgs> python investigations/abacus_lrg_tracer_calib.py build 3000 3001 3002 3003 3004 3005` (GPU,
   ~45 s/box), then the MONOTONE fit `AL_SAMPLE=... AL_FSAT0=... AL_C0_MAT=0.1 python investigations/snapshot_tracer_fit.py
   3000,3001,3002,3003 3004,3005` (CPU; a2 <= 0 -- never the unconstrained calib_hod: failure 11).
2. **Gates** (`investigations/snapshot_halo_tests.py`): `tracer` (T4) and `galaxies` (T6) on the held-out boxes (env
   SN_ZDIR / SN_CAL / SN_TARGET / SN_GATE_SUFFIX), `fwd` (T2 / T3a / T3b) on 3 GPUs; the driver's `LA_CHECK=1` (T5).
3. **Data**: `SN_SAMPLE_NPZ=<catalogue x, v in Abacus coords> SN_OUTP=<prefix> SN_NBAR=<n> python
   investigations/snapshot_halo_map.py data` (ATLAS's own cube membership, NGP onto the model nodes).
4. **Wiener (ATLAS)**: a copy of scripts/123 with the 3D export and the cube PINNED to the LRG figure's (for a catalogue
   not sorted by mass): `$PSCRATCH/atlas/cg_wiener/nbody_box_rsd_bgs/atlas_wf_cluster_bgs.py --cluster-map --root <dir>`
   (JaxCosmo env, CPU) -> `<dir>/lrg_z0.500_maps_cluster.npz` (slices) + `<dir>/wf3d_cluster.npz`.
5. **MAP**: an env file like `/pscratch/sd/c/cjacobus/snap_env{,_bgs}.sh` (LH_NBAR_MAP / LH_DATA / LH_FSAT0 /
   LA_TRACER_THETA_HOLD per sample; `LA_FISHER_LOCAL=1 LA_GBAR_FLAT=1 SN_LOS=1 LH_NCH=3 LH_NZ=1 LH_NDEV=3`) and
   `snap_map{,_bgs}.sh` -> `investigations/snapshot_halo_map.py run 128 32 TAG` (the production driver, overrides
   installed). Watch the runbook health lines AND the movie frames at the biggest cluster (failure 11 was invisible to
   the global health checks).
6. **Post**: `snapshot_halo_post.py fields TAG` (GPU) -> `truefwd TAG` (GPU, T7) -> `figure TAG` -> `movie TAG` (CPU), with
   SN_OUTP / SN_ATLAS_ROOT / SN_WF3D / SN_NOTE for a non-LRG sample.

## BGS-like rerun (2026-10-05, user: "run the same experiment with BGS-like samples"; HOD with satellites chosen)

* **Sample** (`investigations/bgs_hod_nfw.py`, the SAME function for the calibration boxes and ph000): Zheng+07 'bgs'
  (sigma_logM 0.25, log M1 - log Mmin 1.30, alpha 1), n = 3e-4 -> log Mmin 13.081 in both; satellites from NFW (c = 7
  within R200m) with sigma_v = sqrt(G M / (2 a R200m)) per axis (median 446 km/s): f_sat 0.062 (ph000: 2,249,227 centrals
  + 148,891 satellites); RSD along Abacus z. The base-box catalogue came from CompaSO directly (the ATLAS halos.npz has
  no velocities). Footprint: 19,691 galaxies (1.05 x mean). (ATLAS 118's own "BGS" is a centrals-only mass window,
  log M 13.10-13.91, n = 2.05e-4 -- not used.)
* **Tracer** (monotone fit, fsat0 = 0.30, c0_mat = 0.1): theta = (-1.0266, 0, -1.8518, -1.6898, 1.6258) -- a2 pinned at
  its bound 0 (the free fit wants the upturn again); centrals 0.93 -> 0.11 with mass, satellites 0.12 -> 0.02 (share
  12% -> 16%); O_1 0.191; held-out P_err/P_shot **0.546** (reference c0 0.634). `results/tracer_calib_abacus_bgs_z0p5_monotone.json`.
* **T4 (PASS, count-aware)**: pooled held-out model / data 1.056 / 0.988 / 0.941 / 0.889 at delta_m < 0 / 0-1 / 1-3 / 3-6
  (cluster bin ~157 galaxies, tolerance 0.160); strict flat-10% FAIL (recorded). **T6 (PASS)**: C = 1.07 / 1.06 / 1.06 /
  1.04 / 1.03 / 1.00 / 0.98 at k = 0.02 / 0.04 / 0.09 / 0.17 / 0.22 / 0.35 / 0.55; r_raw 0.99 -> 0.84 (0.35); P_err /
  P_Poisson 0.55. `results/gate_snapshot_T{4_tracer,6_galaxies}_bgs.json`.
* **Wiener (ATLAS)** on the BGS data, same cube (278, 433, 183): real-space gain g = 2.161, beta = 0.352, P_exc 0.
  Failures: the first launch placed the cube on the catalogue's FIRST entry (123 assumes a mass-sorted halo list) ->
  pinned to the LRG figure's halo; my 3D-export edit had dropped 123's ideal-solve block (`jl` undefined) -> restored.
* **MAP** (tag `snap_bgs_cluster`, 90 iterations -- time-limited; LRG used 100): runbook health at the end kurtosis
  -0.01, A inside 0.81-1.00, A outside 0.98-1.04 (1.18 lowest shell); galaxies vs data r = 0.98 / 0.98 / 0.97 / 0.96 /
  0.93 / 0.90 / 0.84 / 0.73 / 0.58 (shells 0.025-0.6). No void: the right-edge cluster is reconstructed (checked in the
  frames at iteration 50 and at the end).
* **T7 (production chain, Abacus true ICs, BGS data)**: density table 1.01 / 1.00 / 0.94 / 0.75 (cluster bin ~18
  galaxies); C = 1.03 / 1.06 / 1.05 / 1.00 / 0.94 / 0.87 / 0.81 / 0.70 at k = 0.035-0.35; the right-edge cluster box
  holds 506 model vs 495 data galaxies. `results/gate_snapshot_T7_galaxies_trueIC_production_bgs.json` (its log label
  says "LRG data": hard-coded text; the data are BGS).
* **Scored against the N-body truth** (cube region in the slab, k = 0.013-0.8):
  Wiener 0.992 / 0.967 / 0.959 / 0.945 / 0.901 / 0.849 / 0.789 / 0.725 / 0.632 / 0.520 / 0.405 / 0.312;
  MAP realisation 0.939 / 0.933 / 0.921 / 0.905 / 0.843 / **0.772** / 0.697 / 0.602 / **0.470** / 0.341 / 0.218 / 0.127
  (LRG MAP: 0.741 at k = 0.17, 0.414 at 0.35 -- the BGS realisation is closer to the truth at every k); ceiling as LRG.
* Products: `results/snapshot_halo_{wiener_vs_map,truthfwd_wiener_map}_snap_bgs_cluster_2x2{,_rho}.png`,
  `..._snap_bgs_cluster_rk.{png,json}`, movie
  `/pscratch/sd/c/cjacobus/hyppm_movies/anneal_six_panel_ms_msl_movie_snap_bgs_cluster_abacustruth.mp4` (32 frames).

## Round 2 (2026-10-05, user: "go for 1, 2, 3, 5 -- no need to change the resolution yet; document; figures of the MAP and the posterior mean")

The four changes proposed after round 1 (why a realisation sat well below the true-IC ceiling), all OPT-IN -- no
production default changed (driver backup `$PSCRATCH/hyppm_runs/lightcone_map_sharded.py.bak_2026-10-05_round2`):

1. **Posterior mean, not one realisation** -- `LA_BRANCH=b` (driver, default off): from a converged endpoint, an
   INDEPENDENT prior centre xi' = noise(50000 + b), the iterate moved by the Fisher kick (1 + F_k)^-1 (xi' - xi) inside the
   footprint and the full offset outside (exact for a linear model: it is x*(xi') - x*(xi)), then a settle at the final
   band. Run as a copy of the main run's directory (`$PSCRATCH/snap_branch_r2.sh B NS`). The posterior mean is estimated
   by the average of the evolved fields over realisations (E_xi x*(xi) = the Wiener mean in the linear case); r(k) also
   reports the implied many-draw mean r_real / sqrt(r(real_i, real_j)).
2. **A settle phase** -- no code: `LA_ITERS > LA_SCHED_ITERS` keeps the final band past the schedule (`key_of` clamps), so
   the prior centre stops moving (no kicks) and L-BFGS keeps its history. Round 1 ended one iteration after a kick (U
   alternating ~32k / 36k every iteration at the final band).
3. **The likelihood variance measured at the true ICs** -- `LA_STOCH_MAP=1` + `LA_STOCH_NOISE=<json>` (driver, default off):
   per mode var_k = noise (1 + s(k)) in the MAP objective (`U_only` / `grad_of`, weight W / (1 + s)) and in the Wiener
   start's noise; the HMC's 7.16 term (U_joint) is untouched. s(k) from `snapshot_halo_post.py stoch` (GPU): the production
   forward of the Abacus true ICs in the run's own geometry, residual against the data whitened exactly as the driver
   does (its gbar, `SN_GBAR`), with the true modes kept to k = 0.4 and PRIOR DRAWS above (3 draws: what a MAP iterate
   carries above its band cap). `results/tracer_stoch_snap_lrg_3x3x3_trueIC.json`.
5. **The whole cube** -- `SN_NZ=3` (`snapshot_halo_map.py data`) / `LH_NZ=3`: 3 x 3 x 3 chunks = 750^3 Mpc/h with 125 Mpc/h
   margins on EVERY side, footprint = the 500^3 cube (38,198 LRGs vs 19,601 in the slab), so the footprint no longer
   wraps periodically across a 250 Mpc/h thickness. 3 GPUs (27 chunks), ~3x the slab's cost per iteration.

### The measured s(k) reversed the diagnosis (record this)

The round-1 argument for item 3 was "the MAP fits the data better than the truth does (T7 r_raw 0.58 at k = 0.35), so
the likelihood must be missing model error". **In the whole-cube geometry the truth fits the data far better**: true-IC
galaxies vs data C = P_md / P_mm 1.09 / 1.09 / 1.08 / 1.06 / 1.04 / 1.02 / 1.00 and r_raw 0.98 / 0.97 / 0.95 / 0.93 / 0.90 /
0.86 / 0.82 / 0.75 at k = 0.04 ... 0.45. The slab's T7 decorrelation was a GEOMETRY artifact: the true field cut to a
250 Mpc/h slab and wrapped periodically across its thickness is not a periodic field, so its forward is wrong near the
faces. And the residual at the true ICs is only **0.42-0.59 of the Poisson noise model** (k = 0.03-0.7, driver
normalisation): the halo tracer is SUB-Poisson (the calibration's P_err / P_shot = 0.55, consistent). With prior draws
above k = 0.4 it is 0.60-0.67 at k < 0.3, 0.80 at 0.3-0.4, ~1.0 above. **The likelihood was UNDER-weighting the data by
1.5-1.7x, not missing model error**: s(k) = -0.33 / -0.40 / -0.40 / -0.40 / -0.38 / -0.33 / -0.20 / -0.04 / +0.03 / +0.03 in
the driver's shells 0.025-0.7. (First measurement used the true-IC footprint mean 0.845 as gbar; the driver's draws give
0.786 -- the cluster cube is overdense -- and it whitens AND scales the data by its own: re-measured with SN_GBAR before
the run; failure 13.)

### Round 2 runs and results (tags `snap_lrg_r2`, `snap_lrg_r2_b1`, `snap_lrg_r2_b2`; whole cube, LRG data)

* **Main run** (`$PSCRATCH/snap_map_r2.sh`, LA_SCHED_ITERS=50, LA_ITERS=64): runbook schedule in 50 iterations (25 + 24
  stops), refreshes at 30% / 60%, then **14 settle iterations**. Setup + start Fisher 21 min; ~150 s per scheduled
  iteration, ~77 s per settle iteration on 3 x A100-40GB (27 chunks); 3.3 h in all. **The settle phase worked: U fell
  85.0k -> 53.1k monotonically once the kicks stopped** (round 1 alternated 32k / 36k to the end). Runbook health at the end:
  realisation kurtosis -0.02, A inside 0.85-1.00, A outside 0.99-1.03; galaxies vs data in the footprint r = 0.99 / 0.99 /
  0.98 / 0.98 / 0.96 / 0.94 / 0.88 / 0.77 / 0.62 (driver shells 0.025-0.6).
* **Branch 1** (LA_BRANCH=1, 12 settle iterations): the kick took U 53k -> 173k (the redrawn modes above the band reshuffle
  the collapsed sites: the "exact for a linear model" kick is far from exact for the collapse tracer), recovering to 56.4k
  at the end (main 53.1k), kurtosis -0.01, data r identical to the main run's to 0.01. Branch 2 (same): U 56.6k at the
  end, kurtosis -0.02, A outside 0.99-1.02. All three realisations pass the runbook health checks.

r(k) against the Abacus N-body truth (`results/snapshot_halo_r2_rk_snap_lrg_r2.{png,json}`), k = 0.020 / 0.039 / 0.061 /
0.087 / 0.12 / 0.17 / 0.22 / 0.27 / 0.35 / 0.45 / 0.57 / 0.72, WHOLE CUBE:

| | r(k) |
|---|---|
| Wiener (ATLAS, as solved) | 0.982 0.970 0.961 0.943 0.912 0.856 0.804 0.748 0.652 0.541 0.427 0.326 |
| MAP realisation 0 (main) | 0.843 0.900 0.920 0.903 0.857 0.776 0.684 0.590 0.450 0.308 0.190 0.103 |
| MAP realisation 1 (branch) | 0.864 0.905 0.920 0.911 0.860 0.778 0.685 0.583 0.439 0.299 0.180 0.099 |
| MAP realisation 2 (branch) | 0.868 0.905 0.920 0.908 0.861 0.784 0.680 0.580 0.435 0.298 0.184 0.099 |
| **posterior mean of 3** | 0.870 0.911 0.929 0.918 0.880 0.820 0.750 0.672 0.542 0.397 0.261 0.152 |
| r between realisations (mean of pairs) | 0.962 0.975 0.972 0.964 0.931 0.855 0.744 0.633 0.495 0.363 0.250 0.156 |
| **implied many-draw mean** r_real / sqrt(r_ij) | 0.875 0.915 0.933 0.924 0.891 0.843 0.792 0.734 0.627 0.500 0.369 0.254 |
| forward(true IC), production model (ceiling) | 0.998 0.999 0.998 0.998 0.995 0.989 0.982 0.973 0.951 0.911 0.843 0.753 |

On ROUND 1's footing (the cube's central 250 Mpc/h in Abacus y, same bins): main realisation 0.780 at k = 0.17 / 0.444
at 0.35 (round 1: 0.741 / 0.414), mean of 3 0.822 / 0.534, Wiener 0.851 / 0.635, true-IC ceiling 0.990 / 0.954 (round 1's
slab ceiling 0.918 / 0.739 -- the slab geometry, see above).

**What this says (honest reading).**
1. The four changes moved the realisation up by ~0.03-0.04 in r at k = 0.1-0.35 and the 3-realisation mean by ~0.08-0.12;
   the implied many-draw mean reaches 0.84 / 0.63 at k = 0.17 / 0.35 -- close to, but still BELOW, the Wiener filter
   (0.86 / 0.65) and far below the production model's own true-IC ceiling (0.99 / 0.95). The ceiling is not the limit.
2. **The largest scales are the clearest deficit**: k < 0.05 r 0.84-0.90 and cross-power transfer P_x / P_truth 0.63 /
   0.82, where the Wiener filter has 0.98 / 0.93 and the true-IC forward 1.0 / 1.0. The two realisations agree with EACH
   OTHER there (r_ij 0.96-0.97), so it is a shared, systematic error of the MAP's large-scale modes, not posterior scatter.
   Round 1 had it too (0.925 / 0.876 at the same k in the slab). Candidates, NOT tested: the held tracer coefficients
   (c fixed from the small-box calibration; the cube is overdense, true-IC galaxy mean 0.845 vs the draws' gbar 0.786,
   so a mean-abundance mismatch can be absorbed by the longest modes -- cf. the profiled-cube-mean trap in the Abacus cube
   run, memory hyppm_abacus_lrg_cube_map), and the start Fisher's low-k shells (F 1574 / 472 at k < 0.06 -> a very stiff
   mass there; the 60% refresh did not revisit them strongly).
3. At k > 0.2 the MAP's cross-power transfer falls faster than the Wiener's (0.45 vs 0.55 at 0.27): the realisation's
   small-scale phases are a prior draw constrained only weakly, which a mean of 3 only partly averages away.

Figures: `results/snapshot_halo_r2_wiener_map_mean_snap_lrg_r2_2x2{,_rho}.png` (N-body / Wiener / MAP realisation /
posterior mean), `results/snapshot_halo_r2_truthfwd_wiener_mean_snap_lrg_r2_2x2{,_rho}.png` (standing ceiling figure:
N-body / forward of the true ICs / Wiener / posterior mean), `results/snapshot_halo_r2_rk_snap_lrg_r2.{png,json}`; movie of the
main run `/pscratch/sd/c/cjacobus/hyppm_movies/anneal_six_panel_ms_msl_movie_snap_lrg_r2_abacustruth.mp4` (23 frames).
Rerun: `snap_env_3x3x3.sh`, `snap_map_r2.sh`, `snap_branch_r2.sh B NS`, `snap_chain_r2.sh` (all in `$PSCRATCH`), then
`snapshot_halo_post.py fields TAG` per realisation and `figure2 main,b1,...`.

## Round 3 (2026-10-06, user: "the MAP realisation is still poor -- diagnose why, and whether anything can improve it")

### Diagnosis: the MAP over-fits the shot noise through the IC modes ABOVE its likelihood band

`snapshot_halo_post.py diag` (GPU) evaluates the MAP objective's likelihood term exactly as the driver does (its gbar,
held c, s(k) weights, band smoothstep(0.4, 6)^2) and the per-shell residual / noise, at the Round-2 endpoints and at the
Abacus TRUE ICs (`results/snapshot_r3_diag_r2.json`, `snapshot_r3_diag_swap.json`, logs `results/snap-r3-diag{,-swap}.out`). Shells 0.008 / 0.025
/ 0.058 / 0.093 / 0.133 / 0.18 / 0.25 / 0.305 / 0.40 ...:

| state | likelihood | residual / noise per shell (0.008 ... 0.5) |
|---|---|---|
| MAP realisation 0 | 24.2k | 1.55 0.32 0.19 0.17 0.17 0.19 0.24 0.34 0.49 |
| MAP realisation 1 | 25.3k | 2.02 0.35 0.22 0.18 0.18 0.20 0.25 0.36 0.51 |
| TRUE ICs (to k = 0.8, draw above) | 36.4k | 1.61 0.49 0.44 0.45 0.46 0.46 0.48 0.50 0.54 |
| TRUE ICs <= 0.4 + prior draw above (what a MAP holds) | 55.9k | 1.29 0.66 0.61 0.60 0.61 0.62 0.67 0.80 0.96 |
| MAP <= 0.4 + FRESH draw above | 53.1k | **4.20** 0.83 0.53 0.47 0.49 0.54 0.62 0.79 0.98 |
| MAP <= 0.4 + TRUE modes above | 50.2k | 4.49 0.87 0.49 0.46 0.48 0.51 0.59 0.75 0.90 |
| MAP <= 0.25 + fresh draw above | 97.7k | 6.50 1.27 0.66 0.68 0.73 0.95 1.56 1.67 1.60 |

1. **The MAP fits the data far better than the truth does** (residual 0.17-0.19 of the noise at k = 0.06-0.25 vs the
   truth's 0.44-0.46): it absorbs ~70% of the shot noise. Its IC power is normal (0.88-1.0 of the prior) -- phases, not
   amplitudes. The optimiser is not failing; it finds points the objective prefers to the truth.
2. **The fit lives in the modes ABOVE the band.** Replacing only the MAP's k > 0.4 modes by a fresh draw raises the in-band
   residual to 0.47-0.54 -- the truth's level. Those modes carry no information about the truth (r(eps, true) ~ 0 above
   0.3) but, through the collapse tracer, decide WHICH sites collapse: ~96% of all modes, free under the draw-centred
   prior (freeze off, runbook 1.5), costing little per mode. The optimiser tunes them to put haloes on the noise.
3. **They are co-adapted with the LARGEST modes**: the lowest shell's residual goes 1.55 -> 4.2 when they are redrawn. The
   small-scale pattern sets the collapsed abundance, and the MAP trades it against the k < 0.05 modes -- the low-k
   deficit of Round 2 (IC amplitude 0.75, r 0.78 at k = 0.02 inside the cube).
4. IC-level r of a realisation vs the true delta_L: 0.94 (k = 0.06) / 0.80 (0.12) / 0.65 (0.17) / 0.43 (0.22) / 0.23
   (0.27) / 0.08 (0.35); mean of 3: 0.83 / 0.71 / 0.55 / 0.35 / 0.15 at 0.12-0.35. The evolved matter's r(0.35) = 0.46
   comes from mode coupling to the large scales, not from recovered small-scale ICs.

### Test: hold the modes above the band (LA_FREEZE=slide, LA_KPIN_CAP=0.4), draw-centred prior and kicks unchanged

An existing driver option (no code change): modes above min(k_max, 0.4) are held at the constrained draw and follow the
pCN centre through the kicks, without gradient. NOT the forbidden zero-centred freeze: held modes are a prior DRAW, never
zero. Tag `snap_lrg_r3fz`, otherwise Round 2's main run exactly (3x3x3, LA_STOCH_MAP, 50 + 14 settle). Result below.

## Decisions (user-approved, 2026-10-05)

* **No production file is edited except one opt-in flag.** The snapshot forward, the Abacus cosmology and the IC
  amplitude are installed at RUNTIME by `hyppm/lightcone/snapshot_overrides.py` (entry point
  `investigations/snapshot_halo_map.py`). The footprint-localised Fisher is `LA_FISHER_LOCAL=1` in the driver, default
  OFF (every existing run byte-identical; gated).
* **Geometry**: 750 Mpc/h box = 3 x 3 x 3 chunks of C = 128 (+32), dx = 1.953 (the tracer's calibration dx), the
  ATLAS 500 Mpc/h cluster cube at its centre (125 Mpc/h margin per face); footprint = the cube (n_bar = 3.02e-4 inside,
  0 outside).
* **Tracer**: the production halo model (10 collapse levels x central / satellite + O_1, hod shape), its 5 hod
  parameters calibrated for LRGs at z = 0.5 at the TRUE ICs of the Abacus small boxes (out of sample), the collapse
  barrier and per-level FoG widths kept at their production values.

## How the snapshot override works (snapshot_overrides.py)

Three asserted textual replacements in the production `make_lc_chunk` (no light-shell selection: the final state at
a_end for every particle; a fixed flat-sky LOS axis in `pos_rsd`; the adjoint's cotangent enters at the final state, no
crossing-time term) -- everything else, the tracer painting and its adjoint included, is the production code. Plus:
`M.A_END = 2/3`; the cosmology dict that `build_cosmo()` and the FoG epoch factor read set to Abacus c000; the FFT-free
ICs' amplitude scaled by s = 0.8079 / 0.834 = 0.9687 through the white noise (all four IC entry points, adjoint
included).

**Why an amplitude scale is enough (measured):** P_Abacus(k) / P_Quijote(k) (both Eisenstein-Hu, z = 0) =
0.946 / 0.944 / 0.941 / 0.938 / 0.938 / 0.939 at k = 0.005 / 0.024 / 0.069 / 0.196 / 0.561 / 1.6 -- i.e. s^2 = 0.9384
times a shape within +-0.5%. D(2/3)/D(1) = 0.7689 (Abacus) vs 0.7682 (Quijote). The FFT-free IC stencils are fitted
to the Quijote P(k) (`gauss_fit.load_pk`, ledger fits) and are kept.

## Tracer calibration for LRGs at z = 0.5 (`investigations/abacus_lrg_tracer_calib.py`)

A wrapper of the validated `abacus_tracer_validation.py` (not modified): z = 0.5, target = ATLAS's LRG sample (the
round(n V) most massive CompaSO haloes, centrals only, n = 3.019e-4, RSD along axis 2), products in
`$PSCRATCH/hyppm_runs/abacus_tracer_val_z0p5/`. Boxes small c000 ph3000-3005 (sigma_8 ratio 1.022, evolved skew +23.9:
absolute checks pass). Fit on 3000-3003, scored on 3004-3005:

* theta_cal = (+0.4592, +2.9541, -28.4427, -5.5026, +2.5498) (a1, a2, b0, beta, l_m) -- satellite fraction 0.00 at
  every level (found by the fit, consistent with a centrals-only sample); occupation concentrated at the lowest and
  highest collapse levels; O_1 share 0.147.
* out of sample, P_err / P_shot at k = 0.1-0.4: **0.442** (hod) vs 0.627 (reference c0).
* record: `results/tracer_calib_abacus_lrg.json`.

## Geometry as run (user, 2026-10-05: "to save time can we run 3x3x1?")

3 x 3 x 1 chunks = 750 x 750 x 250 Mpc/h periodic plane (the production DESI-slab geometry), oriented so the ATLAS
figure plane lies in the slab: driver (x, y, z) = Abacus (x, z, y), line of sight = driver y (`SN_LOS=1`). The 9 chunks
run on 3 GPUs (`LH_NDEV=3`; 9 is not a multiple of 4). Data: `investigations/snapshot_halo_map.py data` -- ATLAS's
own cube membership (its 3.906 NGP voxels), then NGP onto the model's nodes at i dx; 19,601 LRG haloes in the footprint
(1.04 x the mean: the cluster region is overdense), 76 (0.4%) lost at the cube's node edge; footprint fraction 0.444.
Files `/pscratch/sd/c/cjacobus/snapshot_lrg_cluster_3x3x1_{nbar,data,meta}`. Env: `/pscratch/sd/c/cjacobus/snap_env.sh`.

## Test suite (gates, before any MAP) -- `investigations/snapshot_halo_tests.py`, JSON `results/gate_snapshot_*.json`

* **T4 tracer density table (PASS, count-aware).** The calibrated production halo model vs the Abacus LRG counts at the
  TRUE ICs of the held-out small boxes, <1 + delta_g> model / data in bins of matter density (7.8 Mpc/h):
  pooled held-out 1.048 / 0.990 / 0.953 / **1.084** at delta_m < 0 / 0-1 / 1-3 / 3-6 (HEFT: 1.04 / 0.98 / 1.05 / 1.45).
  The cluster bin holds ~144 data galaxies (Poisson 0.083), so the tolerance is max(10%, 2 sigma_Poisson) = 0.166. The
  STRICT flat-10%-per-box criterion FAILS on one box (ph3005: 1.19 in the cluster bin, ~75 galaxies, 1.6 sigma) --
  recorded; a flat tolerance on a low-count bin is the cry-wolf trap CLAUDE.md describes.
* **T5 gradient check (PASS).** The driver's own `LA_CHECK=1` on the full configuration (snapshot forward + production
  halo tracer, held theta, 3 x 3 x 1): directional FD vs adjoint rel 2.4e-3 (h = 0.01) -> **8.8e-4** (h = 0.003), joint
  (x, theta) 7.3e-4, the 5 theta derivatives 7.4e-5 .. 1.2e-3. The snapshot adjoint (cotangent at the final state, no
  crossing term) is correct. `results/gate_snapshot_T5_gradient.json`.
* **T2 IC amplitude (PASS, absolute).** sigma_8 of the snapshot model's delta_L = 0.8068 vs ABACUS's band-limited
  0.8077 (ratio 0.9989); IC power / Abacus linear per band 1.022 / 0.985 / 1.010 / 1.009 / 1.002 / 0.999 / 0.999 at
  k = 0.05-0.1 ... 0.8-1.2 (0.908 in the slab's lowest, few-mode band). The amplitude scale s = 0.9687 is exact.
* **T3b Kaiser (PASS).** P_s / P_r matter monopole = **1.620** at k = 0.04-0.07 vs 1 + 2f/3 + f^2/5 = 1.623 (Abacus
  f(z = 0.5) = 0.761): the flat-sky LOS and the velocity factor are right. (1.556 at 0.07-0.1: nonlinear damping.)
* **T3a evolved matter power vs Abacus (FAIL as a strict gate; expected suppression -- user, 2026-10-05).** Model
  (prior draw, block-averaged to the 3.906 lattice) / Abacus FULL 2 Gpc/h box (cross-power of the two A-subsample halves,
  so the subsample's shot noise cancels; its level 1/n ~ 0.8 (Mpc/h)^3 is negligible anyway): 0.94 / 1.02 / 0.91 / 0.93
  / **0.81 / 0.70** at k = 0.03-0.06 / ... / 0.2-0.3 / 0.3-0.4. The ICs are exact (T2), so the deficit is the evolved
  field: the model's mass and force resolution (1 particle per 1.953 Mpc/h cell, mesh-scale force, 16 BullFrog steps)
  against Abacus's 6912^3 particles in 2 Gpc/h. The user: "matter power suppression expected ... account for and
  diagnose, correct if possible, but we do not expect these to agree exactly". The cluster cube itself is within 3% of
  the full box at k >= 0.1 (selection effect small). Diagnosis: A/B on identical ICs, production mosaic vs the validated
  periodic run_no_split at the same dx (running).

* **T6 galaxy field on matched (TRUE) ICs (PASS)** (user: "we care more about this than matter"). The calibrated
  production halo model vs the Abacus LRG field, held-out boxes 3004-3005, redshift space, dx 1.953:
  C = P_md / P_mm = 1.04 / 1.04 / 1.03 / 1.02 / 1.00 / 0.98 at k = 0.02 / 0.09 / 0.17 / 0.27 / 0.35 / 0.55 (1 = the
  model's amplitude matches the data's deterministic part; no noise model needed); r_raw (data noise included)
  0.99 / 0.97 / 0.94 / 0.90 / 0.87 / 0.80; P_err / P_Poisson = 0.44 at k = 0.1-0.4. Caveat: on the validated periodic
  run_no_split forward (the calibration's), not the production mosaic -- whose matter deficit (T3a) the MAP's galaxies
  inherit. `results/gate_snapshot_T6_galaxies.json`.

* **T7 galaxies at the Abacus TRUE ICs in the PRODUCTION chain** (`snapshot_halo_post.py truefwd`). The FFT-free IC
  map (white noise -> delta_L, linear) inverted with its measured k-response K(k) = <dL eps*>/<|eps|^2>: round trip
  corr(FFT-free(eps_true), Abacus delta_L) = **0.99968**, std ratio 0.9997 (eps_true std 1.18). Production halo model
  galaxies vs the LRG data in the footprint, density table model / data at true delta_m < 0 / 0-1 / 1-3 / 3-6:
  U-shaped theta 1.01 / 1.00 / 0.97 / **1.61**; monotone theta 1.02 / 1.00 / 0.92 / 0.79 (~18 data galaxies in that
  bin). C = P_md/P_mm (monotone) 1.05 / 1.06 / 1.02 / 0.96 / 0.89 / 0.83 / 0.72 at k = 0.035-0.35; r_raw 0.98 -> 0.58.
  The production chain decorrelates faster than the periodic run_no_split path (T6: C ~ 1.0, r_raw 0.94 at k = 0.17,
  vs 0.82 here) -- consistent with the production dynamics' small-scale deficit (T3a).
  `results/gate_snapshot_T7_galaxies_trueIC_production.json`.

## Failures and corrections (recorded as they happen)

11. **THE FIRST MAP (tag `snap_lrg_cluster`) CARVED A ~40 Mpc/h VOID AT THE BIGGEST CLUSTER** (seen in the movie dry run
    at iteration ~44; the runbook health checks -- kurtosis +0.01, A in/out ~1 -- did NOT flag it: they are global).
    Cause: the hod fit's curvature a2 = +2.95 made the per-level central weights U-shaped (1.39 at the lowest collapse
    level, 0.11 mid, **3.49 at the top**) -- an upturn the small boxes do not constrain (the monotone a2 <= 0 refit fits
    the held-out boxes as well: P_err/P_shot 0.451 vs 0.442) and that over-predicts galaxies at very massive clusters
    by 61% (T7). The MAP's cheapest repair was to empty the region. Stopped at iteration ~50 (log and frames kept);
    rerun with the monotone theta = (-2.1619, 0, -20.0, -5.0, 2.5126) as tag `snap_lrg_cluster_mono` (user-approved).
    Lesson: a tracer shape fitted on small boxes must be checked at the MOST MASSIVE objects of the target volume (T7's
    density table at the true ICs), and the occupation of a centrals-only sample should be monotone in mass.

8. **T6 first version subtracted POISSON shot noise and gave r > 1** -- LRG haloes (centrals only) are sub-Poisson
   (halo exclusion); replaced by the noise-model-free C = P_md / P_mm.
9. **The A/B diagnosis (production mosaic vs run_no_split on identical ICs) could not run**: it needs a 1-chunk build,
   i.e. the 1-GPU path, which fails (item 6) even with the GPU default device; not pursued further in this session.
10. **MAP start Fisher: one non-positive shell** (F = -205 at k = 0.025-0.058, footprint-local probes): the runbook's
   robustness rule (sec 1.3) drops it and interpolates from the positive neighbours -- the DESI slab showed the same
   (F = -62); watched in the mass refresh.

1. **3 x 3 x 3 chunks rejected by the production build** (`len(chunks) % NDEV == 0`, 27 chunks on 4 GPUs) -- planned
   3 x 3 x 4 instead; superseded by the user's 3 x 3 x 1 slab on 3 GPUs.
2. **T2/T3 harness crashed (device mismatch, CPU vs GPU)** -- my test called `LH.build` without the slab frame the
   driver always passes; fixed by building exactly as `lightcone_map_sharded.main` does (SlabFrame + CPU default
   device). Not a model failure.
3. **T4 strict criterion** -- see above (recorded, count-aware tolerance used).
5. **T3b's first gate design was wrong**: it judged the slab's lowest k shell, which a 250 Mpc/h-thick slab samples
   anisotropically in mu (its monopole is not the isotropic Kaiser average); re-judged in the 0.04-0.07 shell.
6. **The 1-GPU build path breaks in my harness** (LH_NDEV=1: a CPU-committed array meets the device-resident IC shard_map,
   also with LH_DEVCACHE=off) when the CPU default device is set as the driver does; for 1-GPU tests the GPU default is
   kept (production runs use >= 3 GPUs and are unaffected).
7. **A second opt-in flag (user-approved)**: `LA_GBAR_FLAT=1` -- the driver's radial expected-abundance profile gbar(r)
   (lightcone evolution) read 0.38 vs 0.80 in the snapshot (3 draws' cosmic variance in small shells), which would
   double the data weight near the box centre; with the flag the footprint average (0.789) is used everywhere.
4. **The driver's own startup sigma_8 check compares against the QUIJOTE spectrum** (`gauss_fit.load_pk`), so under the
   Abacus amplitude it reads ~0.97 by construction; the absolute check against ABACUS is gate T2.
13. **(Round 2) s(k) first whitened with the wrong gbar.** The stoch stage first used the true-IC galaxies' footprint mean
    (0.845) where the driver uses its calibration draws' (0.786; the cluster cube is overdense): s off by ~0.06. Caught from
    the run's own "[lc] gbar" line during setup; main run killed (PID) in setup, s re-measured with SN_GBAR=0.786, relaunched.
    Also: the round-1 T7 decorrelation (C 0.70 at k = 0.35) was the slab geometry, not the model (see Round 2).
14. **(Round 2) A branch re-derived the held tracer coefficients at its KICKED start.** `LA_TRACER_THETA_HOLD` is converted
    to c through the channel means of the state the run starts from; a resumed branch starts from the kicked endpoint, so
    it got c 1.137 / 0.703 / ... instead of the main run's 1.238 / 0.765 / ... (8% lower amplitude: a different model,
    U 171k after the kick). Killed (PID) after 2 iterations; `snap_branch_r2.sh` now exports the main run's c
    (`LA_TRACER_C_HOLD`, from its log line), which the driver uses as-is.
- ROUND 3 freeze test (snap_lrg_r3fz, 2026-10-06): realisation r 0.908/0.935/0.925/0.905/0.855/0.774/0.689/0.603/0.466 at k 0.020-0.35 (whole cube) vs Round-2 realisation 0.843/0.900/0.920/0.903/0.857/0.776/0.684/0.590/0.450: low-k deficit largely fixed (k=0.02: 0.84->0.91), k>=0.1 unchanged. Diag on the endpoint not run (user halted). Figures results/snapshot_halo_r2_*_snap_lrg_r3fz*.
