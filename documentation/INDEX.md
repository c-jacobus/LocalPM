# Documentation index

Consolidated 2026-10-01. **Kept at the repo root** (essential): `README.md`, `CLAUDE.md` (agent rules + layout),
`LIGHTCONE_MAP_RUNBOOK.md` (current production runbook). **Everything else is here.** Every move and merge is
listed in `../archive/MANIFEST_2026-10-01.tsv`; a full pre-consolidation backup (repo + `.git` + untracked files) is
`/pscratch/sd/c/cjacobus/hyppm_backups/LocalPM_pre_cleanup_2026-10-01.tar.gz`.

Links to `results/p_suite/...` inside these docs refer to figures removed from the working tree (the directory no
longer exists); the 42 that still exist under flat `results/` were repointed. Older figures are recoverable from git
(commit `49ad6b8`) or the backup tarball.

## Live / current

| Topic | Plan / spec | Results / record | Status | Key code |
|---|---|---|---|---|
| Lightcone MAP/HMC on the sharded mosaic | -- | `../LIGHTCONE_MAP_RUNBOOK.md`; measurements in `GRAVITY_SPLIT_RESULTS.md` (lightcone sections) | **ACTIVE (production)** | `investigations/lightcone_map_sharded.py`, `hyppm/lightcone/lightcone_hmc_mosaic.py`, `hyppm/lightcone/chunk_hmc_mosaic.py`, `hyppm/lightcone/shard.py`, `hyppm/lightcone/dist.py`; `slurm/lc_*` |
| Real DESI data: first lightcone MAP on DR1 BGS; halo-model reparametrisation | -- | `DESI_BGS_REAL_DATA_TEST.md` | **OPEN** -> redesign in `REALISTIC_HALO_MODEL.md` | `investigations/make_desi_bgs_data.py`, `investigations/plot_desi_vs_model.py`, `LH_DATA` in `investigations/lightcone_map_sharded.py` |
| Real DESI DR1 BGS_ANY (ATLAS's R <= 1 Gpc/h sample) on a 2 x 2 x 1 Gpc/h volume: chunk-local LPT-BC long range + HEFT + FoG, 40 GB-node layout | -- | `DESI_BGSANY_2x2x1_MAP.md` | **ACTIVE** (2026-10-15: first run, chained) | `slurm/lc_map_bgsany_2x2x1_1node.sbatch`, `investigations/make_desi_bgs_data.py` (`MDB_CONFIG`), `slurm/lc_bgsany_continue_after.sh` |
| Realistic halo model for real data (tracer redesign: layered physics + profiled nuisances) | `REALISTIC_HALO_MODEL.md` (secs 1-6) | `REALISTIC_HALO_MODEL.md` sec 7 (execution log) | **ACTIVE** (Abacus validation done; real-data MAP done 7.17; real-data HMC running 7.18) | tracer channels / hod param / stochastic noise in `hyppm/lightcone/lightcone_hmc_mosaic.py` + `investigations/lightcone_map_sharded.py`; `investigations/{abacus_tracer_validation,lc_tracer_diagnostics,plot_tracer_old_vs_new,plot_hmc_tracer_sampling}.py`; `slurm/lc_hmc_desi_hod_1node.sbatch` |
| Joint (Omega_m, phases) field-level sampling (open 250 Mpc/h box) | -- | `SAMPLING_RESULTS.md` (hand-off: status, recipe, pitfalls, next steps); full log `REALISTIC_HALO_MODEL.md` secs 7.27-7.37 | **ACTIVE** (9.115, 2026-11-12: score compression + SBI gives calibrated unknown-phase posteriors on self-mocks, `investigations/cosmo3_sbi_score*.py`; 9.69: whole-record diagnosis -- cold low-k release = the common upward bias, 3-D sampler uncalibrated, forward deficit -> A_s; 9.70: calibration jobs 60754801-8 queued with reading rules) | `investigations/omega_hmc_open.py`, `hyppm/inference/joint_shear.py`, `investigations/omega_{iso_target,toy_exact,pull_levels,power_diag,chain_histories}.py` |
| Galaxy deposition: ours (HEFT) vs MujicΛ (arXiv:2604.26823) vs Eulerian b1 + b2, matched forward vs Abacus HOD | -- | `GALAXY_DEPOSITION_VS_MUJICLAMBDA.md` (paper summary + verified references, protocol, T / r(k, mu) tables) | DONE 2026-11-13 (one train / test box; HEFT best in real space, tie in redshift space) | `investigations/abacus_deposition_compare.py`, `plot_abacus_deposition_compare.py` |
| Fluid species (stage 1: pressureless Eulerian fluid next to the N-body, shared potential, BullFrog DKD; stage 2: temperature / pressure) | `FLUID_RESULTS.md` sec 5 (stage-2 plan) | `FLUID_RESULTS.md` (gates F1-F3) | **PROTOTYPE** (2026-11-21: conservative, momentum-exact, differentiable; 2nd-order MUSCL default (limiter allowed for the fluid); open ~1.5% low-k amplitude deficit; sec 7 = comparison of all fluid descriptions, SPH on the P3M list included; sec 8 = PM hydro built + vs DiffHydro on Sod / Sedov: loses at shocks, wins on gradient cost; sec 9 = Godunov grid gas = DiffHydro accuracy at 12-15x speed, coupled to DM; sec 10 = Pallas kernels + hand adjoint: full-res gas 1.9x / 2.4x DM-alone; sec 11 = field-level match to RAMSES from identical ICs; sec 12 = stochastic SN + AGN thermal feedback, MD14-calibrated) | `hyppm/fluid/`, `investigations/fluid_gates.py`, `investigations/pmhydro_vs_diffhydro.py`, `investigations/shock_exact.py`, `investigations/gas_cosmo_gates.py`, `investigations/gas_refbench.py`, `investigations/ref_hydro_ics.py`, `investigations/gas_feedback*.py` |
| Split multigrid gravity | `GRAVITY_SPLIT_SOLVER.md` (frozen pre-registration) | `GRAVITY_SPLIT_RESULTS.md` | **ACTIVE** | `hyppm/gravity/split/`, `hyppm/mg.py`, `investigations/gravity_split_*.py` |
| FFT-free IC + 2LPT | `FFT_FREE_IC_LPT.md` | `FFT_FREE_IC_RESULTS.md` (read "Status at a glance") | **ACTIVE** (cost open) | `hyppm/ic/`, `tests/gates/`, `hyppm/ic/fftfree_ic_chunked.py` |
| Multiscale likelihood / HMC warm-up | appended inside `MULTISCALE_RESULTS.md` | `MULTISCALE_RESULTS.md` (sec 8 = HMC defaults) | **ACTIVE** | `hyppm/inference/ms_msl_hmc.py`, `hyppm/inference/ms_blur.py`, `hyppm/lightcone/probe_fisher.py` |
| Lagrangian halo surrogate (collapse tracer) | `LAGRANGIAN_HALO_SURROGATE_v3.md` | `HALO_SURROGATE_RESULTS.md` (to sec 61.5) | **ACTIVE** (feeds production tracer) | `hyppm/tracer/halo_surrogate.py`, `hyppm/tracer/hs_collapse_anneal.py`, `hyppm/tracer/hs_multiscale_lik.py` |
| Sub-mesh pair force in collapsed regions only ("P3M-in-halos": measured `Delta_F` stencil + collapse window + D-time sub-cycle, mesh untouched) | `P3M_HALO_CORRECTION_DESIGN.md` secs 1-9 | sec 10 (Phase 0 DONE 2026-10-30), sec 11 (Phase 1 DONE 2026-11-02: fused Pallas stencil + Eulerian list kernels gated; at the 1x mesh the full-pair list reaches half the 2x-mesh power gain with better phases; cost frontier) | **ACTIVE** (kernels built + gated; list kernel efficiency and the production port next) | reusable: `investigations/short_range_lagrangian.py` (validated `Delta_F`), `archive/investigations/{gated_stencil,deformation,pm_pair_force_calibration,lagrangian_locality_force_weighted}.py`; record: `archive/STENCIL_PM.md`, `archive/HALO_COLLAPSE.md` |
| Phase inference: MAP -> RSD anneal -> HMC | `PHASE_INFERENCE.md` (executed; sec 13 rules cited) | `PHASE_RESULTS.md` (live: summary, "STATE OF THE TRACK", secs 26-32) | **ACTIVE**; secs 18-25 on the 37.8x mock | `investigations/chunk_infer_rsd_smooth.py`, `heft_hmc_*.py` |
| RSD multi-chunk anneal rerun record | -- | `REPRODUCE_RSD_CHUNK_ANNEAL.md` | runbook for PHASE sec 27 | as above |
| Continuous homotopy / ladder | `archive/DESIGN_ladder_and_painting.md` | `LADDER_RESULTS.md` (secs 7-11 = reference recipe) | reference | `hyppm/inference/smooth_step_schedule.py` |
| Paint layer (RSD deposit) | `archive/DESIGN_ladder_and_painting.md` | `PAINT_SPEED.md` | CLOSED, promoted to `hyppm/paint*.py` | `hyppm/paint*.py`, tests P/Q/R |
| Project narrative | -- | `SUMMARY.md` (secs 1-21) | maintained | -- |
| Chronological lab notebook | -- | `RESULTS.md` (frozen 2026-09-20) | historical master log | -- |
| Former full CLAUDE.md (all session narratives) | -- | `archive/CLAUDE_full_2026-10-01.md` | historical, verbatim | -- |
| P3M-in-halos vs PGD on one set of axes; PGD as the production default with a free alpha | -- | `P3M_VS_PGD_2026-11-02.md` | **DONE** (2026-11-02; PGD default `LH_PGD=auto`, pinned) | `hyppm/gravity/pgd.py`, `lightcone_hmc_mosaic.py` (`pgd_shift`, `forward(pgd_alpha=)`, `last['g_pgd']`), `investigations/{gate_pgd_kernel,gate_lc_pgd,pp_pgd_fid512,pp_vs_pgd_plot}.py`; `figures/pp_vs_pgd_pk_r.png` |
| In-loop PGD gain bank replacing T(k) (FFT-free, calibrated + marginalised gains, debiased band terms); physical nuisances; galaxy joint calibration | -- | `P3M_VS_PGD_2026-11-02.md` sec 7-7.3 | **DONE** for the fixed-phase harness (2026-11-06); mosaic port open | `hyppm/gravity/pgd.py` (fit_band_bank, fit_filter_bank), `investigations/pgdband_fixed.py` |
| Code audit: production model vs LNCA / FastPM / pmwd / COLA / COCA / map2map, matched IC + matched hardware | -- | `CODE_AUDIT_2026-11-02.md` (tables, literature, verdict) | **DONE** (2026-11-02) | `investigations/bench_codes_matched_ic.py` (`pos` / `import` modes), `bench_map2map_matched_ic.py`, `bench_import_production_delta.py`, `plot_bench_codes_audit.py`, `slurm/bench_fastpm_cola{,_lcdm}.sbatch`; `figures/bench_codes_audit_pk_r.png` |
| DiffPM rebuild: DISCO-DJ removal inventory, structural changes, shortfalls (distributed mode, remaining FFTs), prune list, order of work | `DIFFPM_REBUILD_PLAN.md`; build log + formats: `DIFFPM_DESIGN.md` (package `diffpm/`) | `CODE_AUDIT_2026-11-02.md` addenda 2026-11-15 / 16 (speed + memory work, IC cascade default, six switches default) | **IN PROGRESS** (2026-11-16: cosmology, BullFrog coefficients, CAMB tables, Config built + gated) | |
| Graded full-sky light cone ("onion"): nested tiers 256 -> 2048 per Gpc/h to R = 5 Gpc/h, forward; right-sized tiers, coarse long-range source, timing protocol, tier-parallel multi-node | -- | `DIFFPM_DESIGN.md` sec 20 - 20.4 | **LIVE** (2026-11-23 .. 26): production layout `graded` | `investigations/onion_forward.py` (options table in its header), `onion_slim_gate.py`, `gate_onion_margin2048.py`, `slurm/onion_{bench_protocol,multinode,tier_timing_80gb}.sbatch` |
| Light-cone code comparison: ours vs DISCO-DJ / pmwd / JaxPM (real runs over the R = 5 Gpc/h volume), FastPM, sCOLA (paper rates), Gadget-4 / RAMSES (measured boxes + per-tier runs), uniform 512 vs nested | -- | `CODE_AUDIT_2026-11-02.md` addenda 2026-11-24 .. 26 | **LIVE** | `investigations/plot_codes_tk_rk.py` (`PLOT_TIMES=combined` -> `code-comp/codes_Tk_rk_matched_times_combined`), `bench_codes_sphere.py`, `tier_cost_ics.py`, `zoom_suite.py` |
| Figure style (PRD house convention) and the corner plot | -- | `FIGURE_STYLE.md` | **LIVE** (2026-10-31) | `hyppm/plotting/{style,corner}.py`, `investigations/plot_cosmo3_corner_prd.py`, `tests/test_plotting_corner.py` |

## Archive (closed, dormant, or superseded lines) -- `archive/`

Each merged file keeps every original document verbatim under an `ORIGINAL FILE:` banner, with its section numbers
unchanged.

| File | Originally | Verdict |
|---|---|---|
| `archive/DESIGN.md` | `DESIGN.md` | Founding Trial-1 spec (order-based split) |
| `archive/LPT_MESH.md` | `SMOOTHED_LPT_MESH.md` + `LPT_MESH_RESULTS.md` | Effective NO-GO |
| `archive/MOVING_MESH.md` | `MOVING_MESH_IMPLEMENTATION.md` + `MOVING_MESH_RESULTS.md` | Dormant; Track A wins promoted; second half = Abacus tiling comparisons |
| `archive/TESSELLATION.md` | `TESSELLATION_AND_FUSION.md` + `TESSELATION_RESULTS.md` | NO-GO (retracted at T10) |
| `archive/STENCIL_PM.md` | `SHORT_RANGE_LAGRANGIAN_STENCIL.md` + `STENCIL_RESULTS.md` | Validated positive, never adopted |
| `archive/HALO_COLLAPSE.md` | `DIFFERENTIABLE_HALO_COLLAPSE.md` + `HALO_RESULTS.md` | Closed; succeeded by the halo surrogate |
| `archive/LOCAL_PRIOR.md` | `LOCAL_PRIOR_IMPLEMENTATION.md` + `LOCAL_PRIOR_PHASE0_CLOSURE.md` + `NEXT_STEPS_2LPT_AND_SAMPLER.md` | Dormant (Phase 0 closed) |
| `archive/HEFT.md` | `HEFT_FORWARD_MODEL.md` + `HEFT_RESULTS.md` | Parked, result banked (SUMMARY sec 13) |
| `archive/ATLAS_WIENER_WARMSTART.md` | same | Closed; lessons ported to the HMC scripts |
| `archive/PHASE_SIDE_PLANS.md` | `NEXT_STEPS_JOINT_SAMPLING.md` + `LEFTFIELD_QUESTIONS.md` | Executed / closed |
| `archive/DESIGN_ladder_and_painting.md` | same | Implemented (see LADDER_RESULTS, PAINT_SPEED) |
| `archive/notes/LIGHTCONE_512_SESSION_NOTES.md` | `investigations/NOTES_*.md` (3) | Session hand-offs |
| `archive/CLEANUP_PLAN_2026-10-01.md` | `CLEANUP_PLAN.md` | The audit behind this consolidation |

## Other docs elsewhere

- `tests/GATE_CONTEXT.md` -- API crib written for gates B/C/E (order split); not a gate guide.

## Code locations after the 2026-10-01 promotion

The production library modules moved from `investigations/` into `hyppm/` with their names unchanged. Older docs
that cite `investigations/<name>.py` for these now mean the paths below. The old file in `investigations/` is an
alias shim.

| Package | Modules |
|---|---|
| `hyppm/lightcone/` | `lightcone_hmc_mosaic`, `lightcone_mosaic`, `lightcone_mosaic_validate`, `chunk_hmc_mosaic`, `shard`, `dist`, `prof`, `probe_fisher` |
| `hyppm/tracer/` | `halo_surrogate`, `hs_collapse_anneal`, `hs_fisher_narrow`, `hs_marginal_noise`, `hs_multiscale_lik` |
| `hyppm/inference/` | `ms_blur`, `ms_msl_analysis`, `ms_msl_hmc`, `heft_bias_profile`, `heft_common`, `heft_diff_forward`, `heft_operators_jax`, `heft_p3_1_bias_vs_phase`, `heft_p3_1_map`, `heft_p3_1_map_improve`, `heft_p3_1_wf_warmstart`, `heft_prior`, `heft_rsd_forward`, `wiener_filter_warmstart`, `fisher_mass_matrix_lib`, `sampler_premise_forward`, `sampler_premise_posterior`, `ladder_schedule`, `smooth_step_schedule` |
| `hyppm/ic/` | `fftfree_ic_chunked`, `local_2lpt` |
| `hyppm/` | `run_no_split_jitted`, `run_no_split_smooth`, `balance_cmaps` |

Callers of the re-export shims `paint_deposit`, `paint_dispersion` and `paint_scatter_multi` now import
`hyppm.paint`, `hyppm.dispersion` and `hyppm.paint_scatter` directly.
| Production halo-model MAP on a flat-sky SNAPSHOT (Abacus LRG cluster cube), test suite, failures | `SNAPSHOT_HALO_MAP.md` | 2026-10-05: done (100 its, health pass); runtime override `hyppm/lightcone/snapshot_overrides.py` |
