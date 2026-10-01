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
| Split multigrid gravity | `GRAVITY_SPLIT_SOLVER.md` (frozen pre-registration) | `GRAVITY_SPLIT_RESULTS.md` | **ACTIVE** | `hyppm/gravity/split/`, `hyppm/mg.py`, `investigations/gravity_split_*.py` |
| FFT-free IC + 2LPT | `FFT_FREE_IC_LPT.md` | `FFT_FREE_IC_RESULTS.md` (read "Status at a glance") | **ACTIVE** (cost open) | `hyppm/ic/`, `tests/gates/`, `hyppm/ic/fftfree_ic_chunked.py` |
| Multiscale likelihood / HMC warm-up | appended inside `MULTISCALE_RESULTS.md` | `MULTISCALE_RESULTS.md` (sec 8 = HMC defaults) | **ACTIVE** | `hyppm/inference/ms_msl_hmc.py`, `hyppm/inference/ms_blur.py`, `hyppm/lightcone/probe_fisher.py` |
| Lagrangian halo surrogate (collapse tracer) | `LAGRANGIAN_HALO_SURROGATE_v3.md` | `HALO_SURROGATE_RESULTS.md` (to sec 61.5) | **ACTIVE** (feeds production tracer) | `hyppm/tracer/halo_surrogate.py`, `hyppm/tracer/hs_collapse_anneal.py`, `hyppm/tracer/hs_multiscale_lik.py` |
| Phase inference: MAP -> RSD anneal -> HMC | `PHASE_INFERENCE.md` (executed; sec 13 rules cited) | `PHASE_RESULTS.md` (live: summary, "STATE OF THE TRACK", secs 26-32) | **ACTIVE**; secs 18-25 on the 37.8x mock | `investigations/chunk_infer_rsd_smooth.py`, `heft_hmc_*.py` |
| RSD multi-chunk anneal rerun record | -- | `REPRODUCE_RSD_CHUNK_ANNEAL.md` | runbook for PHASE sec 27 | as above |
| Continuous homotopy / ladder | `archive/DESIGN_ladder_and_painting.md` | `LADDER_RESULTS.md` (secs 7-11 = reference recipe) | reference | `hyppm/inference/smooth_step_schedule.py` |
| Paint layer (RSD deposit) | `archive/DESIGN_ladder_and_painting.md` | `PAINT_SPEED.md` | CLOSED, promoted to `hyppm/paint*.py` | `hyppm/paint*.py`, tests P/Q/R |
| Project narrative | -- | `SUMMARY.md` (secs 1-21) | maintained | -- |
| Chronological lab notebook | -- | `RESULTS.md` (frozen 2026-09-20) | historical master log | -- |
| Former full CLAUDE.md (all session narratives) | -- | `archive/CLAUDE_full_2026-10-01.md` | historical, verbatim | -- |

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
