> **Executed 2026-10-01** (pass 1 + a second pass over scripts older than one month and unused by recent code; docs consolidated into `documentation/`). See `../INDEX.md` and `../../archive/MANIFEST_2026-10-01.tsv`. Exception: `slurm/lc_hmc_fit.sbatch` was KEPT (a job submitted from it was running).

# Cleanup plan: what to delete, archive, or consolidate (2026-10-01)

Nothing has been deleted or moved. This is a proposal only.

Method: every `.md` doc was read (long ones by structure, verdict and newest sections), and all 1,021 `investigations/*.py` were checked. An AST import graph covered sibling imports, `importlib`, `subprocess` and script references. True last-edit dates came from git and `.pyc` headers, because today's `p_suite` rewrite touched 385 files and their mtimes are no longer reliable. Every slurm script and test was read.

---

## 0. Safety constraints: do these BEFORE any deletion

1. **Commit first; most of the live code is not in git.**
   - The last commit is 2026-09-20.
   - About 1,100 files are untracked, including core modules: `hyppm/{bullfrog,calibration,mg,dispersion,paint*}.py`, `hyppm/gravity/`, `hyppm/ic/`.
   - Also untracked: `tests/test_{p,q,r,s,u,v,w*}.py`, `tests/gates/`, `tests/data/`, all `lc_*` slurm scripts, 25 root docs, and about 500 investigations scripts.
   - A `git clean` or any "untracked = junk" rule would destroy the production lightcone pipeline. Deleting an untracked file is unrecoverable.
   - Recommended sequence:
     1. `git add -A` (the `.gitignore` already excludes the npz/npy dumps).
     2. Commit.
     3. `git tag pre-cleanup-2026-10-01`.
     4. Only then `git rm`.
   - Everything in sections 2-4 then stays recoverable with `git checkout pre-cleanup-2026-10-01 -- <path>`.
2. **175 committed figures are deleted in the working tree and do NOT exist in the new flat `results/`.**
   - The affected locations are `results/gpc_volume*.png`, `results/lightcone/`, `lightcone4*/`, `lightcone_cross_diagnosis/`, `moving_mesh*/`, `lpt_mesh/`, `multiscale_{comparison,slices}.png`, and 117 `p_suite/*` files. They are absent from both `p_suite_overflow` and `hyppm_results` on pscratch.
   - CLAUDE.md cites several of them as evidence (for example `multiscale_comparison.png` and `hyppm_lightcone_radial_5x5_gpc.png`). `results/` currently holds no PNGs at all.
   - Committing the current tree as-is records their deletion. Decide deliberately: either restore the cited ones into the flat `results/` (`git checkout HEAD -- <path>` and then `mv`), or accept their deletion knowing the tag keeps them.
   - The list is in Appendix B.
3. **`HALO_SURROGATE_RESULTS.md` in HEAD is corrupt** (936 NUL bytes, truncated at 6,122 lines). The working copy is clean, with 6,739 lines ending at sec 61.5. Commit the working copy before touching it.
4. **Protected set (do not move or delete): 155 investigations scripts, as computed.**
   - This is the transitive import closure of:
     - this week's entry points: `lightcone_map_sharded`, `lightcone_hmc_mosaic`, `chunk_hmc_mosaic`, `fftfree_ic_chunked`, `shard`, `dist`, `prof`, `probe_fisher`, `ms_*`, `gravity_split_*`, `make_desi_{nbar,bgs_data}`, `test_shard_model`, `test_fftfree_ic_chunked`, and the renderers;
     - every `investigations` module imported by `tests/` or `tests/gates/`: `buffer_width_test`, `local_2lpt`, `ladder_prolong`, `heft_common`, `smooth_step_schedule`, `paint_stochastic`, `gpc512_full_gradient`, `hs_seed`, `hs_s2_headtohead`, `hs_c1_s1`, `collapse_roc`, `heft_operators`;
     - the canonical scripts behind PHASE_RESULTS §26-32, MULTISCALE §8, and CLAUDE.md's current default configuration (`tk_*`, `meshres_budget_speed_test`, `run_no_split_lowmem_pallas`, `bench_pallas_lowmem_gpc`, `quijote_meshres_sweep_run`, `abacus_realphase_wholebox_vs_abacus_res768`).
   - The list is in Appendix A.
   - Section 2's archive set was checked mechanically: **no protected script, test or gate imports any of its 342 files.**
5. **Flat sibling imports.** `investigations/` scripts import each other as flat modules. Moving a script into a subfolder breaks its own imports and those of anything importing it. So "archive" below means **`git rm` after the tag**, not a move into `investigations/attic/`, unless you also add `sys.path` shims.
6. **Do not run any of this cleanup** (or `pytest`) while a production arm is on the GPU node (CLAUDE.md READ FIRST, rule 1).

---

## 1. Delete outright (junk, no information lost)

| Path | Why |
|---|---|
| `#CLAUDE.md#` | Emacs autosave from Sep 3. An older subset of CLAUDE.md (3 lines differ, one a stray escape). Gitignored. |
| `.#CLAUDE.md` | Dangling emacs lock symlink. |
| `.ipynb_checkpoints/` (root, 19 md copies) | Stale copies, including a 1.2 MB RESULTS and an older partial HALO_SURROGATE. Gitignored. |
| `hyppm/.ipynb_checkpoints/` | Aug 21 copies. The `chunked` copy is 211 lines stale. |
| `investigations/.ipynb_checkpoints/` | Checkpoint of the movie-format notebook. The real `anneal_six_panel_format.ipynb` stays, because `anneal_six_panel_render.py` execs it. |
| `investigations/heft_hmc_open.py.bak_nofar` | Stray backup next to the live script. |
| `investigations/__pycache__/`, `tests/__pycache__/`, `tests/gates/__pycache__/`, `.pytest_cache/` | Build artefacts (gitignored). |
| `gate_e4_no_split.json`, `gate_e5_buffer_width.json` (repo root) | Duplicates of `results/gate_e4_no_split.json` / `results/gate_e5_buffer_width.json` (last-digit differences only). |
| `results/heft/` | An empty subdir that breaks the flat-results rule. |
| `investigations/*.npy`, `investigations/joint_summary_t0_s0.json` (12 files, ~0.4 MB) | Run outputs sitting in source. Move them to `/pscratch/sd/c/cjacobus/hyppm_runs/` rather than deleting, in case a script reads them back. |

---

## 2. Archive by `git rm` after the tag (superseded, closed, or negative investigation lines)

**342 scripts across 12 retired lines.** Each line has a written verdict in its results doc, so the code is recoverable from the tag and the conclusions survive in the docs. Add one paragraph to an `ARCHIVED.md` naming the tag and the families.


**Taint note**: if any linear-mock script is KEPT instead of removed, mark it as tainted. `barrier_two_basins.py:64`, `chunk_grad_lowk.py:135`, `openbc_cost_probe.py:52`, `openbc_jit_speedup.py:59` and `verify_step_scan.py:46` still carry `_d * (0.05 / std(_d))`.

### Shell launchers in `investigations/` (46 files)

- **Archive these 39 launchers**, all from 2026-08-04 (`run_bandlimited.sh`, `run_cfl_check.sh`, `run_comp_mask_forward.sh`, `run_debug_*.sh`, `run_granular.sh`, `run_jvp_*.sh`, `run_kband_v{2,3,4}.sh`, `run_kresolved*.sh`, `run_lcore500.sh`, `run_multichunk_*.sh`, `run_reshape_isolated.sh`, `run_seed_*.sh`, `run_test_*.sh`, `run_toy*.sh`, `run_verify_*.sh`, `run_vjp_*.sh`). They are Sherlock wrappers for the debug scripts above, and their logs are already in `archive/early_debug_logs/`.
- **Archive the HEFT joint-sampler workers** `j5_finish.sh`, `j5_worker.sh`, `j6_worker.sh`, `j7_finish.sh`, `j7_worker.sh`, `run_j5.sh`. The J-series is complete (PHASE_RESULTS "NEXT_STEPS execution").
- **Archive** `run_ab256.sh`. It drives two linear-mock harnesses and references a missing `arrier_two_basins.py` (a typo).
- **Archive** `run_all_lightcone_chunks.sh`, `run_all_lightcone_chunks_buffered.sh` and `run_all_lightcone_density_slices.sh`. They belong to the Aug 6-7 first 5x5x1 lightcone demo, which is superseded by the sharded pipeline.

### Root-level scripts (move out of the root)

- **Archive** `run_gpc_volume.py` (order split) and `run_gpc_volume_v2.py` (screened kernelsplit), plus `plot_gpc_slice.py` and `plot_gpc_slice_v2.py` (cited only in RESULTS.md), and `smoke_test.py` (an order-split `driver.run` smoke run).
- **Move to `investigations/`** `run_gpc_volume_v3.py`, `run_gpc_volume_v4.py`, `plot_gpc_slice_v3.py`, `plot_gpc_slice_v4.py`, `plot_closure_check.py` and `plot_multiscale_{comparison,slices}.py`. They back CLAUDE.md's `run_no_split` and multiscale-capacity results. Moving them is safe because they import only `hyppm`; just update `slurm/gpc_volume_hires.sbatch`.

### slurm/

- **Archive the Sherlock-only scripts**, which do not run on Perlmutter: `gate.sbatch`, `activate.sh`, `setup_env.sbatch`, `setup_env.sh`, `gpc_volume_hires.sbatch`, `multi_chunk_meanfix_test.sbatch`, `multi_chunk_resolution_scan.sbatch` and `plot_multi_chunk_resolution_scan.sbatch`. Keep `activate.sh` only after replacing it with a Perlmutter version (`LagrangianCA` conda env); `chunk_infer_512.sbatch` itself says `gate.sbatch` "does NOT work here".
- **Archive the linear-mock drivers** `chunk_infer_512.sbatch` and `nonlinear_band_k06.sbatch`, which ran the 37.8x-invalidated harnesses.
- **Archive the superseded lightcone/HMC launchers**, each replaced by the sharded driver per GRAVITY_SPLIT_RESULTS and LIGHTCONE_MAP_RUNBOOK:
  - `lc_map_anneal.sbatch` and `lc_map_4x4x1_4node.sbatch`: the old 12-stop MSL loop, "NOT the established lightcone MAP".
  - `lc_map_sharded_{1,4}node.sbatch`: replaced by `lc_map_chunk_*` plus `lc_chain.sh`, with auto-resume.
  - `lc_hmc_fit.sbatch` and `lc_hmc_smoke_debug.sbatch`: replaced by `LA_MODE=hmc`.
  - `lightcone_hmc_mosaic.sbatch`: the completed 125 Mpc/h chain.
- **Archive the one-off gates that have already passed**: `lc_shard_debug.sbatch`, `lc_dist_debug.sbatch` and `lc_dev_multinode_test.sbatch`. Their job IDs are recorded in GRAVITY_SPLIT_RESULTS.
- **KEEP**: `lc_chain.sh`, `lc_map_chunk_{1,4}node.sbatch`, `lc_map_desi_2node.sbatch`, `lc_hmc_desi_{1,2}node.sbatch` and `chunk_hmc_mosaic_overnight.sbatch`.

### archive/

- **Low value, redundant with git**: `archive/early_debug_logs/` (47 logs) and `archive/setup_logs/` (Sherlock). They can go once tagged.
- **Keep** `archive/order_split_v1/` until `forcesplit.py` is split (see section 4), then drop it too.

---

## 3. Documentation consolidation (the biggest professionalism win)

There are 37 root `.md` files (about 4.5 MB). Proposed layout:

```
README.md                  short: what it is, current default config, how to run gates, link to docs/INDEX.md
CLAUDE.md                  rules only (~400 lines): READ FIRST (condensed), non-negotiables, conventions/defaults,
                           output locations, Perlmutter environment, "where to look" index
docs/INDEX.md              table: topic -> plan -> results -> status (live/closed/superseded) -> key scripts
docs/runbooks/             LIGHTCONE_MAP_RUNBOOK, REPRODUCE_RSD_CHUNK_ANNEAL
docs/live/                 GRAVITY_SPLIT_RESULTS (+SOLVER spec), FFT_FREE_IC_RESULTS (+LPT plan), MULTISCALE_RESULTS,
                           HALO_SURROGATE_RESULTS (+LAGRANGIAN_HALO_SURROGATE_v3), PHASE_RESULTS (live part), LADDER_RESULTS,
                           PAINT_SPEED, SUMMARY
docs/archive/              everything closed (below), plus RESULTS.md (the chronological lab notebook)
```

| Doc | Verdict | Action |
|---|---|---|
| **CLAUDE.md** (317 KB, loaded into every agent session) | About 85% is session narrative duplicating RESULTS.md. The "Local-precision prior" section also wrongly contains the Abacus/Quijote/sampler work. Its Environment/Workflow sections describe Sherlock. The conventions say `CH_MASS=taper`, but the code default is `probe` (since 09-26). The mesh non-negotiable still says "under active investigation". | Cut to rules plus pointers, and move the narrative to `docs/`. Fix the CH_MASS default, the Perlmutter environment and the mesh-line status. |
| **README.md** | Twelve stale claims, including: "main is current" (all work is on `lpt-smoothed-mesh`), "22 tests", "results/ has PNGs", "run v4 for the headline", "cold-start HMC doesn't work", the Sherlock environment, and no mention of the 30 topic docs, split gravity, FFT-free ICs or the sharded lightcone pipeline. | Rewrite. |
| **RESULTS.md** (1.3 MB) | A chronological log that stopped on Sep 20. Its top summary is still Gate A-E/Sherlock. It has 91 dead `p_suite` links. | Move to `docs/archive/` unchanged, with a dead-link banner and a fixed header. |
| **SUMMARY.md** | The narrative. §12-13 ("where things stand") are stale mid-document. | Keep; replace §12-13 with one current-status section at the top. |
| DESIGN.md | The founding Trial-1 spec. | `docs/archive/` |
| SMOOTHED_LPT_MESH, LPT_MESH_RESULTS | Effective NO-GO. | `docs/archive/` |
| MOVING_MESH_IMPLEMENTATION, MOVING_MESH_RESULTS | Stalled. The second half of RESULTS is actually Abacus tiling work. | `docs/archive/`; split the Abacus half out or add a pointer. |
| TESSELLATION_AND_FUSION, TESSELATION_RESULTS | NO-GO (retracted). | `docs/archive/`; fix the "TESSELATION" spelling. |
| SHORT_RANGE_LAGRANGIAN_STENCIL, STENCIL_RESULTS | Positive but never adopted. | `docs/archive/`, labelled dormant. |
| DIFFERENTIABLE_HALO_COLLAPSE, HALO_RESULTS | Closed; succeeded by the surrogate. | `docs/archive/`; rename to HALO_COLLAPSE_RESULTS to avoid confusion with HALO_SURROGATE_RESULTS. |
| LOCAL_PRIOR_IMPLEMENTATION, LOCAL_PRIOR_PHASE0_CLOSURE, NEXT_STEPS_2LPT_AND_SAMPLER | Dormant (Phase 0 closed, Phase 1 never started). | Merge into one `docs/archive/LOCAL_PRIOR.md`. |
| HEFT_FORWARD_MODEL, HEFT_RESULTS | Parked; the headline is in SUMMARY §13. | `docs/archive/` |
| ATLAS_WIENER_WARMSTART | Closed; its lessons were ported to the HMC scripts. | `docs/archive/` |
| NEXT_STEPS_JOINT_SAMPLING | Executed (PHASE_RESULTS "NEXT_STEPS execution"). | `docs/archive/` |
| LEFTFIELD_QUESTIONS | Closed side note. | `docs/archive/`, unless the questions are still to be sent. |
| DESIGN_ladder_and_painting | Implemented. Its header still says "not yet implemented", and its `hyppm/` layout was never built. | `docs/archive/`; fix the status line. |
| MULTISCALE_LIKELIHOOD | Plan, executed. | Append to MULTISCALE_RESULTS as a short appendix, or archive. |
| PHASE_INFERENCE | Plan, executed. P3.2 is still open, and its §13 rules are still cited. | Lift §13 into CLAUDE.md, then archive. |
| **PHASE_RESULTS** (650 KB) | Live, but §18-25 are on the linear mock, §24.1 is retracted, §25.4 is superseded by §27, and HEADLINE 1 is withdrawn. | Split: archive P0-§25 (lines ~384-8400) and keep the summary, "State of the Track" and §26-32. **Keep the § numbers**, because CLAUDE.md, REPRODUCE and memories cite §26-§32. |
| LADDER_RESULTS | §1-5 are superseded by §9; §7-11 are the reference recipe. | Keep; add a top note. |
| PAINT_SPEED | Closed, promoted into `hyppm/`. §22-23 were on the 37.8x mock. | Keep (or archive); add a taint banner to §22-23. |
| `tests/GATE_CONTEXT.md` | A scratch API crib for gates B/C/E, not the gate guide the README claims it is. | Replace it with a real gate table (see the tests table in section 4). |
| `investigations/NOTES_{512_pk_comparison_RESUME,fused_jit_attempt,ghost_decoupling_512}.md` | Session hand-offs, already folded into CLAUDE.md. | `docs/archive/notes/` |
| Stale `results/p_suite/...` links | 11 in CLAUDE, 91 in RESULTS, 40 in HALO_SURROGATE, 15 in MOVING_MESH, 11 in TESSELATION, 7 in STENCIL, and more in GRAVITY_SPLIT_RESULTS, REPRODUCE, PHASE_RESULTS and MULTISCALE. | Rewrite them to flat `results/` where the file exists, and mark them "(removed)" otherwise. |

---

## 4. Code consolidation (no deletion; structure only)

**`tests/`**: separate the current gates from the superseded architectures so `pytest tests/` means something.
- Move `test_b_ksplit`, `test_c_bullfrog` and `test_e_crosscorr` to `tests/superseded/` or a `@pytest.mark.superseded` marker. These are order-split tests and are known pre-existing failures. Do the same for `test_e2_kernelsplit_crosscorr`, `test_e3_kernelsplit_matched` and `test_b2_kernelsplit_completeness`.
- Rename the duplicate letter `test_w_mg_shared.py` to `test_x_mg_shared.py`.
- `hyppm/gravity/` (the split-gravity flagship) has **no pytest gate**; add one.
- Four current tests (E5, P, Q, S) import `investigations/` modules. Either promote those modules into `hyppm/` or keep them pinned.

**`hyppm/`**: nothing is deletable; all modules are live.
- Split `forcesplit.py`. Move the shared growth/2LPT helpers (`growth_D/E`, `a_of_D`, `psi_2lpt`, used by `driver`/`chunked`) into `hyppm/lpt.py`, and move the order-split force (`hyperbolic_acceleration`, `total_acceleration`, `residual_density`) to `attic/`.
- Group the six flat `paint*.py` files into a `hyppm/paint/` subpackage.
- Update `hyppm/__init__.py`. It exports `forcesplit`/`diagnostics` but not `chunked`, `bullfrog`, `calibration` or `mg`.
- Promotion candidates out of `investigations/`, because production imports them from the lab notebook:
  - the collapse tracer: `halo_surrogate`, `hs_collapse_anneal`, `hs_multiscale_lik`, `hs_marginal_noise`;
  - `local_2lpt`;
  - `chunk_hmc_mosaic`, `shard`, `dist`, `fftfree_ic_chunked`.

**`investigations/` paint shims**: `paint_deposit`, `paint_dispersion` and `paint_scatter_multi` are now thin re-exports of `hyppm/`. Keep them until their 11 importers are switched over.

---

## 5. Tier 2: review later, NOT recommended for removal now

There are 524 investigations scripts outside both the protected set and the section-2 list. They are mostly the historical validation record behind CLAUDE.md/SUMMARY claims, by family:

| Family | Count |
|---|---|
| `abacus_*` | 47 |
| `diagnose_*` | 49 |
| `lightcone_*` (4x1x1/5x5x1 demo era) | 31 |
| `multi_chunk_*`, `buffer_*`, `checkpointed_*` | ~20 |
| `multigrid_*` | 13 |
| `lowk_*` | 10 |
| `quijote_*` | 7 |
| `bench_*` / `profile_*` / `verify_*` | ~35 |
| `staggered_*` / `drp_*` | 9 |

- **`hs_*`**: 86 scripts from the halo-surrogate line, last week; its core feeds production.
- **HEFT renderers and HMC scripts outside the protected closure**: 23.

These are candidates for a second pass once docs are consolidated: for each closed results-doc section, keep the one script that produced its headline number and drop the exploratory siblings. Do **not** remove the `hs_*` ones yet. That line was active within the last 10 days, and `hs_*` runs suffixed `_s60` without `sc` used the wrong barrier (HALO_SURROGATE sec 60.3); someone who knows which ones matter should prune them.

---

## Script lists for section 2
### tessellation/interlacing (NO-GO) (16)

*Why:* TESSELATION_RESULTS T10: production recommendation RETRACTED; SUMMARY 13.2 'definitively closed'.

```
interlacing_deposit.py interlacing_meshres_run.py interlacing_pure_tone_test.py run_no_split_interlaced.py tessellation_deposit.py tessellation_dynamics.py tessellation_dynamics_windowcorr.py tessellation_dynamics_wtet_corrected.py tessellation_force_rms_per_step.py tessellation_g2_plot.py tessellation_gates.py tessellation_meshres_sweep_run.py tessellation_phase0.py tessellation_t10_deficit_vs_truth_growth.py tessellation_window_correction.py tessellation_wtet_analytic.py
```

### smoothed-LPT mesh (effective NO-GO) (22)

*Why:* LPT_MESH_RESULTS 7.3/10.3 decisive negative; MOVING_MESH_IMPLEMENTATION supersedes the brief. The two standing rules it produced already live in CLAUDE.md (`lpt_static_force_symbol_test.py` is KEPT).

```
lpt_frame_integrator_test.py lpt_mesh_adaptive_composition.py lpt_mesh_d3_large_amplitude.py lpt_mesh_d3_pure_tone.py lpt_mesh_d5_cost.py lpt_mesh_deposit.py lpt_mesh_dynamics.py lpt_mesh_eigenclip.py lpt_mesh_eigenclip_diagnose.py lpt_mesh_eigenclip_diagnose2.py lpt_mesh_eigenclip_v2.py lpt_mesh_m2_v2.py lpt_mesh_operator.py lpt_mesh_phase1_gates.py lpt_mesh_targeted_smoothing.py lpt_mesh_true_composition.py lpt_mesh_true_composition_chainrule.py lpt_mesh_viability.py lpt_mesh_viability_v2.py plot_lpt_mesh_dynamics.py plot_lpt_mesh_dynamics_6step.py plot_lpt_mesh_summary.py
```

### moving mesh / Track A (stalled; wins promoted) (11)

*Why:* Track A wins promoted into hyppm (growth_scaled warm start, science_weight refit); MM3b-MM10 never built.

```
eta_rep_sweep.py mm_hessian_operator.py mm_mesh_motion.py plot_mesh_motion_kappa.py test_mesh_motion.py test_mm2_strong_deformation.py track_a_potential_error.py track_a_potential_error_kplot.py track_a_schedule_shape.py track_a_self_correction.py track_a_warm_start_predictor.py
```

### stencil-PM / halo-collapse dynamics arms (closed/dormant) (44)

*Why:* STENCIL_RESULTS / HALO_RESULTS closed; never promoted to hyppm. Label 'validated, dormant' in the archive README (Stencil-PM w=3 was a positive result). `short_range_lagrangian.py` is KEPT (live import).

```
a1_hc3_adaptive_output.py a4_velocity_dispersion.py adaptive_deposit.py adhesion.py gated_stencil.py halo_arm_pk_compare.py halo_arm_pk_compare_maps.py halo_collapse_gates.py halo_model_positions_run.py hc1_id_lagrangian_check.py hc2_roc_run.py mu_calibration_discodj_spectral.py mu_calibration_np_ladder_spectral.py mu_calibration_np_sweep.py mu_calibration_respm_scan_spectral.py mu_calibration_test.py pm_pair_force_fit_composite_ratio.py run_a3_production.py run_a6_production.py run_no_split_discodj_spectral.py s_theta_eps_compare.py s_theta_eps_tradeoff_curve.py s_theta_eps_tradeoff_curve_f025.py s_theta_lh_sweep.py s_theta_lh_sweep_a3.py s_theta_lh_sweep_a3_eps04.py s_theta_lh_sweep_a3_eps_param.py s_theta_lh_sweep_a3_f_eps_param.py s_theta_regress.py s_theta_regress_compare.py stencil_meshres_final_compare.py stencil_meshres_sweep_run.py stencil_meshres_with_best_config.py stencil_particle_tracking.py stencil_pm_driver.py stencil_pm_driver_gated.py stencil_pm_driver_twotier.py stencil_regression_check.py stencil_sr8_final_compare.py stencil_sr8_sweep_compare.py stencil_sr8_sweep_eps_compare.py stencil_sr8_sweep_run.py stencil_strength_diagnostic.py two_tier_stencil.py
```

### run_no_split scan variants (superseded by hyppm.bullfrog.run_steps) (6)

*Why:* CLAUDE.md Conventions: never hand-roll a step loop; `run_steps` replaces these. `run_no_split_scan`/`_scan_coarseinit` are KEPT (needed by abacus_res768_compare).

```
compare_grouped_vs_single_memory.py run_no_split_scan_grouped.py run_no_split_scan_memory.py run_no_split_scan_warmcold.py verify_coarse_init.py verify_grouped_scan.py
```

### early Aug-04 debug/verify/jvp/vjp/multichunk-grad (48)

*Why:* First-two-week debugging of superseded harnesses; launched only by the Aug-04 run_*.sh wrappers; results already in RESULTS.md and archive/early_debug_logs.

```
cfl_chaos_check.py cfl_chaos_compare.py debug_extract_cube.py debug_gate_c.py debug_gate_d.py debug_granular.py debug_ic_comparison.py debug_jax_native_fix.py debug_promotion_mismatch.py debug_real_fn_toy_grid.py debug_reshape_isolated.py debug_toy_extract.py investigate_gate_b_fieldonly.py investigate_gate_b_fieldonly_latestart.py investigate_gate_b_fieldonly_tau0.py investigate_gate_e_gradorder.py investigate_gate_e_respm192.py investigate_gate_e_respm256.py investigate_gate_e_tau0.py jvp_exact_test.py jvp_exterior_test.py kband_gradient_diagnostics.py kband_make_reference.py kband_run_one_b.py lcore_scan_500.py multichunk_grad_aggregate.py multichunk_grad_mono_one.py multichunk_grad_one_chunk.py multichunk_grad_tiled_one.py test_complementary_mask_pair_forward.py test_one_chunk_grad_memory.py verify_checkpointed.py verify_checkpointed_chunked_edit.py verify_checkpointed_cmp.py verify_checkpointed_monolithic.py verify_checkpointed_multichunk.py verify_edge_chunk_vs_monolithic.py verify_multi_chunk_general.py verify_production_kernelsplit.py verify_production_matched.py verify_production_screened.py verify_repeatability.py vjp_bandlimited.py vjp_exterior_test.py vjp_exterior_test_checkpointed.py vjp_exterior_test_complementary.py vjp_kresolved_analysis.py vjp_kresolved_complementary.py
```

### pre-ATLAS cold-start HMC / ATLAS 1Gpc chains (30)

*Why:* Cold starts retired by policy (Wiener-CR start); v3 of the 1 Gpc chain is the canonical record and ATLAS_WIENER_WARMSTART.md is closed. Libraries `wiener_filter_warmstart`, `fisher_mass_matrix_lib`, `hmc_chunked_no_bias` are KEPT.

```
diagnose_hmc_check_f_decompose.py diagnose_hmc_cold_start_fixed.py diagnose_hmc_critique_checks.py diagnose_hmc_gradient.py diagnose_hmc_near_truth.py diagnose_hmc_near_truth2.py hmc_1gpc_build_k_weighted_calibration.py hmc_1gpc_diagnose_mass_matrix_mismatch.py hmc_1gpc_diagnose_model_error.py hmc_1gpc_diagnose_prior_arbitrage.py hmc_1gpc_iteration_once.py hmc_1gpc_iteration_once_v2.py hmc_1gpc_iteration_once_v3.py hmc_1gpc_noisy_data_gate.py hmc_1gpc_noisy_fisher_calib.py hmc_1gpc_noisy_fisher_spotcheck.py hmc_1gpc_refisher_at_current_state.py hmc_1gpc_refisher_at_current_state_full.py hmc_1gpc_verify_analytic_mass.py hmc_1gpc_wf_warmstart.py hmc_1gpc_wf_warmstart_v2.py hmc_1gpc_wf_warmstart_v3.py hmc_chunked_no_bias_v2_fixed_whitening.py hmc_chunked_no_bias_v3_random_init.py hmc_chunked_no_bias_v4_random_movie.py hmc_chunked_no_bias_v4_random_movie_adaptive.py hmc_chunked_no_bias_v4_random_movie_resume.py plot_hmc_chunked_no_bias.py plot_hmc_chunked_no_bias_v2.py plot_hmc_critique_gradient_fix.py
```

### linear-mock chunk_infer era (37.8x bug) (13)

*Why:* Accuracy results invalidated (CLAUDE.md READ FIRST). Several still carry the `0.05/std` line. `chunk_infer_openbc.py` is KEPT (live library).

```
barrier_scan_production.py barrier_two_basins.py chunk_grad_lowk.py chunk_infer_anneal.py chunk_infer_anneal_render.py chunk_infer_galaxy_movie.py chunk_infer_globalpsi.py chunk_infer_openbc_anneal.py chunk_infer_openbc_smooth.py chunk_infer_parallel.py openbc_cost_probe.py openbc_jit_speedup.py verify_step_scan.py
```

### discrete-rung ladder / GH deposit (superseded by continuous homotopy) (16)

*Why:* LADDER_RESULTS sec 9 supersedes sec 5; GH retired sec 11; paint gates passed and the deposit was promoted to hyppm. `ladder_prolong`, `ladder_schedule`, `paint_stochastic` KEPT (tests/live).

```
heft_ladder_rsd_movie.py heft_ladder_rsd_render.py ladder_analyze.py ladder_bias_refit.py ladder_gate_l1_l2.py ladder_gate_l3_physical.py ladder_gate_l3_unit.py ladder_map_500.py ladder_ringing_diag.py ladder_vs_direct.py paint_deposit_compare_fig.py paint_gate_g1.py paint_gate_g2_wideangle.py paint_gate_g4_logdet.py paint_profile_forward.py paint_speed_compare.py
```

### local-prior Phase-0 / sampler-premise runs (dormant) (27)

*Why:* Phase 0 CLOSED, Phase 1 never started; G6 retired the dealiasing cascade. `local_2lpt.py` and `sampler_premise_{forward,hmc,posterior}` KEPT (89/16-21 importers).

```
g6_2lpt_variable.py g6_np_sweep.py local_2lpt_dealiasing_check.py local_2lpt_gates.py local_2lpt_split.py prior_phase0_closure_filter.py prior_phase0_closure_fit.py prior_phase0_closure_report.py prior_phase0_closure_v2.py prior_symbol_fit.py prior_symbol_fit_btb.py prior_symbol_fit_continuum_minimax.py prior_symbol_fit_invariants.py prior_symbol_fit_mpmath_check.py prior_symbol_fit_sos_check.py prior_symbol_fit_sos_e1e2.py prior_symbol_fit_staged.py prior_symbol_fit_stieltjes.py prior_symbol_fit_svd_recipe.py prior_symbol_fit_threelevel.py prior_symbol_fit_threelevel_angular.py prior_symbol_fit_threelevel_combined.py prior_symbol_fit_threelevel_staged.py sampler_premise_matched_kbin.py sampler_premise_run.py sampler_premise_run_v2.py sampler_premise_run_v3_res64.py
```

### HEFT sigma8 program one-offs (parked) (37)

*Why:* HEFT program parked with result banked (PHASE_INFERENCE sec 0; SUMMARY sec 13). `heft_common`, `heft_operators*`, `heft_prior`, `heft_diff_forward`, `heft_rsd_forward`, `heft_bias_profile` KEPT.

```
heft_h0_closure.py heft_h0_gates.py heft_h1_com_error.py heft_h1_error_census.py heft_h3_Di_diagnostic.py heft_h3_fit.py heft_h3_transfer_grid.py heft_h4_rsd.py heft_h4_transfer.py heft_h6_velocity_budget.py heft_h7_convergence.py heft_h7_oracle.py heft_s10_deliverable.py heft_s10_oracle.py heft_s10_realization2.py heft_s11_band_and_oracle2.py heft_s12_mu_wedges.py heft_s12_synthetic_noise.py heft_s12_tracer_dependence.py heft_s12_zdep_analysis.py heft_s12_zdep_analysis_abundance.py heft_s12_zdep_forward_run.py heft_s12_zdep_power_diagnostic.py heft_s12_zdep_prep.py heft_s5_counterterm.py heft_s5_odelta_ladder.py heft_s5_rescore.py heft_s6_h5_pilot.py heft_s6_h5_prep.py heft_s6_leakage_test.py heft_s6_sigma8_precheck.py heft_s7_fiducial_null_test.py heft_s7_fiducial_seed2.py heft_s7_frozen_b_and_leakage.py heft_s7_h4_seed2.py heft_s8_sigma8_bias.py heft_s9_sigma8_reproject.py
```

### HEFT P3.1 diagnostics (one-offs/withdrawn) (41)

*Why:* One-off diagnostics; +666-nat basin claim WITHDRAWN; v5/v6 Fisher-precond diagnosis retracted. `heft_p3_1_{map,map_improve,bias_vs_phase,wf_warmstart}` KEPT (imported by the lightcone chain).

```
heft_p3_1_b1_systematic.py heft_p3_1_barrier_test.py heft_p3_1_basin_interp.py heft_p3_1_basin_mass.py heft_p3_1_basin_params.py heft_p3_1_chain_streaming.py heft_p3_1_config_bench.py heft_p3_1_dense_logdet.py heft_p3_1_flat_direction.py heft_p3_1_hmc_realistic.py heft_p3_1_hmc_typical_set.py heft_p3_1_hvp_epsscan.py heft_p3_1_j4_compare.py heft_p3_1_j5_coverage.py heft_p3_1_j6_recon_basin.py heft_p3_1_joint_sampler.py heft_p3_1_kmax_ladder.py heft_p3_1_line_scan.py heft_p3_1_lpt_recon.py heft_p3_1_marginalize_b.py heft_p3_1_measure_pnoise.py heft_p3_1_noise_model.py heft_p3_1_noiseless_closure.py heft_p3_1_permode_fisher.py heft_p3_1_phase_mechanism.py heft_p3_1_pool_arms.py heft_p3_1_prior_calib.py heft_p3_1_r_decomposition.py heft_p3_1_real_noise.py heft_p3_1_recon_map.py heft_p3_1_recon_null.py heft_p3_1_restricted_map.py heft_p3_1_sampler_prior_gate.py heft_p3_1_shrinkage_gate.py heft_p3_1_truth_perturb.py heft_p3_1_v5_fisher_precond.py heft_p3_1_v6_shell_fisher_probe.py heft_p3_1_wf_anneal.py heft_p3_1_wf_distance.py heft_p3_1_wf_movie.py heft_p3_1_wf_start_test.py
```

### Same-era dependents of the above (they import an archived module, so they go together) (31)

```
buffer_lagrangian_ownership_test.py chunk_grad_memory_probe.py chunk_infer_galaxy_render.py chunk_size_sweep.py eps_soft_lh_cosmology_check.py estimator_two_deliverables.py hmf_lagrangian_cross_match.py hmf_total_mass_check.py momentum_drift_float64_check.py mu_ceiling_and_mass_stratified.py mu_model_vs_model_mass_stratified.py mu_np16_vs_np1024_mass_stratified.py multi_chunk_assembly_grad.py multi_chunk_lagrangian_assembly.py plot_final_states.py pmwd_efficiency_rerun.py run_a2_cic_control.py run_a2_production.py run_a4_production.py run_no_split_adaptive_softening.py run_no_split_adhesion.py run_no_split_production_scan_v2.py run_no_split_production_scan_v3.py seam_vs_buffer.py test_a3_aot_regression.py test_a3_aot_singlestep.py test_aot_gated_stencil.py test_s3_jit_speedup.py test_v3_bisection.py verify_promotion.py verify_v2_driver.py
```

---

## Appendix A: protected investigations scripts (155)

```
abacus_1gpc_config.py abacus_chunked_highres_compare.py abacus_density_reduction.py 
abacus_halo_catalog_ground_truth.py abacus_ic_recovery_test.py abacus_matched_ic_500mpc.py 
abacus_matched_ic_500mpc_openboundary.py abacus_matched_ic_500mpc_openboundary_full2000.py 
abacus_native144_ceiling.py abacus_openboundary_inflow_core.py abacus_realphase_wholebox_vs_abacus_res768.py 
abacus_tiled_extract.py add_truth_dm.py anneal_six_panel_render.py balance_cmaps.py bench_lc_select.py 
bench_no_split_512.py bench_pallas_lowmem_gpc.py buffer_kband_convergence.py buffer_width_test.py 
build_2lpt_ghost_history.py checkpointed_multi_chunk.py chunk_hmc_mosaic.py chunk_infer_galaxy_movie_rsd.py 
chunk_infer_openbc.py chunk_infer_rsd_smooth.py chunk_quijote_forward.py coarse_6gpc_timing.py 
collapse_roc.py compare_cold_starts.py compile_profile_mosaic.py composite_ratio_fit.py 
composite_ratio_refit_general.py dist.py e4_vs_spectral.py fftfree_ic_chunked.py 
fftfree_ic_production_bench.py fftfree_psi2_speed.py fisher_mass_matrix_lib.py gpc512_full_gradient.py 
gravity_split_g0.py gravity_split_g1.py gravity_split_g2_probes.py gravity_split_gpc_grad.py 
gravity_split_quijote.py halo_surrogate.py heft_bias_profile.py heft_common.py heft_diff_forward.py 
heft_hmc_map_vs_mean.py heft_hmc_open.py heft_hmc_open_figure.py heft_hmc_phases.py heft_hmc_render.py 
heft_hmc_window_eval.py heft_hmc_window_map_vs_mean.py heft_hmc_window_mixing.py heft_hmc_window_render.py 
heft_operators.py heft_operators_jax.py heft_p3_1_bias_vs_phase.py heft_p3_1_map.py heft_p3_1_map_improve.py 
heft_p3_1_wf_warmstart.py heft_prior.py heft_rsd_forward.py heft_smooth_ns_movie.py heft_smooth_ns_render2.py 
heft_smooth_ns_render_spaces.py hs_c1_s1.py hs_collapse_anneal.py hs_fisher_narrow.py hs_heldmode_rb.py 
hs_local_pt.py hs_loop_convergence.py hs_marginal_noise.py hs_multiscale_lik.py hs_plot_statplots_style.py 
hs_pt_engine.py hs_s0_gates.py hs_s2_headtohead.py hs_seed.py hs_seed_pm.py kernelsplit.py ladder_prolong.py 
ladder_schedule.py lightcone4_extract.py lightcone4_run_chunk.py lightcone_512_periodic_ablation.py 
lightcone_anneal_collapse.py lightcone_anneal_figure.py lightcone_big.py lightcone_density_slice.py 
lightcone_extract.py lightcone_extract_512.py lightcone_figure.py lightcone_geometry.py 
lightcone_hmc_collapse.py lightcone_hmc_mosaic.py lightcone_map_sharded.py lightcone_mosaic.py 
lightcone_mosaic_validate.py lightcone_plane_render.py lightcone_run_chunk_512_decoupled.py 
lightcone_run_chunk_512_fp32.py lightcone_run_chunk_buffered.py lightcone_selection.py local_2lpt.py 
lpt_static_force_symbol_test.py make_desi_bgs_data.py make_desi_nbar.py max_box_size_test.py memscan_lc.py 
meshres_budget_speed_test.py monolithic_phi_history.py mosaic_traj_analysis.py ms_blur.py ms_msl_analysis.py 
ms_msl_hmc.py multi_chunk_resolution_scan.py multi_chunk_tiling.py option_a_tau_truncation.py 
paint_deposit.py paint_dispersion.py paint_scatter_multi.py paint_stochastic.py pallas_fused_gather.py 
plot_fftfree_vs_fft_ic_z0.py plot_lc_convergence.py probe_fisher.py prof.py profile_lc_grad.py 
quijote_meshres_sweep_run.py quijote_realphase_wholebox_compare.py run_gpc_volume_multiscale.py 
run_no_split_chunked.py run_no_split_jitted.py run_no_split_lowmem_pallas.py run_no_split_production.py 
run_no_split_smooth.py sampler_premise_forward.py sampler_premise_hmc.py sampler_premise_posterior.py 
shard.py short_range_lagrangian.py smooth_step_schedule.py test_fftfree_ic_chunked.py test_shard_model.py 
tk_absorption_aperiodic.py tk_absorption_test.py tk_k03_accuracy.py tk_local_stencil.py 
verify_mode_stable_ics.py whitened_fourier_coords.py wiener_filter_warmstart.py
```

## Appendix B: committed figures deleted in the working tree and not present in flat results/ (175)

```
results/gpc_volume_pk_diagnostics.png
results/gpc_volume_slice.png
results/gpc_volume_v2_pk_diagnostics.png
results/gpc_volume_v2_slice.png
results/gpc_volume_v3_pk_diagnostics.png
results/gpc_volume_v3_res4x_pk_diagnostics.png
results/gpc_volume_v3_res4x_slice.png
results/gpc_volume_v3_slice.png
results/gpc_volume_v4_pk_diagnostics.png
results/gpc_volume_v4_slice.png
results/lightcone/hyppm_lightcone_radial_5x5_gpc.png
results/lightcone/hyppm_lightcone_radial_5x5_gpc_margin.png
results/lightcone/hyppm_lightcone_radial_5x5_gpc_nobuffer.png
results/lightcone/hyppm_lightcone_radial_5x5_gpc_particle_scatter.png
results/lightcone/res512_capacity_density_slice.png
results/lightcone/res512_ghost_decoupled_b100_prodbc_density_slice.png
results/lightcone4/column_profile_comparison.png
results/lightcone4/compare_old_vs_new_edge_slice.png
results/lightcone4/compare_old_vs_new_safe_slice.png
results/lightcone4/margin_fix_comparison.png
results/lightcone4_ringing_diagnosis/aend_resonance.png
results/lightcone4_ringing_diagnosis/decoupling_256_2chunk.png
results/lightcone4_ringing_diagnosis/decoupling_4chunk_small.png
results/lightcone4_ringing_diagnosis/decoupling_postfix.png
results/lightcone4_ringing_diagnosis/lc5_zoom_check.png
results/lightcone4_ringing_diagnosis/openbc_warmstart_fix.png
results/lightcone4_ringing_diagnosis/openbc_warmstart_fix_step2.png
results/lightcone4_ringing_diagnosis/per_chunk_alone.png
results/lightcone4_ringing_diagnosis/raw_2lpt_field.png
results/lightcone4_ringing_diagnosis/raw_2lpt_field_zoom.png
results/lightcone4_ringing_diagnosis/seed_dependence.png
results/lightcone4_ringing_diagnosis/warmstart_sweep.png
results/lightcone4_ringing_diagnosis/wave_temporal_delta.png
results/lightcone4_ringing_diagnosis/wave_temporal_phi.png
results/lightcone4_ringing_diagnosis/zoom_full_marked.png
results/lightcone_cross_diagnosis/ablation_warmstart_compare.png
results/lightcone_cross_diagnosis/chunk02_OLD_periodic_check.png
results/lightcone_cross_diagnosis/ensemble_local_profile.png
results/lightcone_cross_diagnosis/margin_std_vs_r.png
results/lightcone_cross_diagnosis/multi_chunk_raw_check.png
results/lpt_mesh/lpt_mesh_dynamics_6step_pk_rk.png
results/lpt_mesh/lpt_mesh_dynamics_pk_rk.png
results/lpt_mesh/lpt_mesh_summary.png
results/moving_mesh/abacus_res768_vs_384.png
results/moving_mesh/abacus_tiled_density_mosaic.png
results/moving_mesh/abacus_tiled_density_slices_family.png
results/moving_mesh/item0_scan_memory.png
results/moving_mesh/item0_warmcold_grouped_timing.png
results/moving_mesh/mesh_motion_kappa_sweep.png
results/moving_mesh/tiled_vs_abacus_matched_colorscale.png
results/moving_mesh/track_a_potential_error_kplot.png
results/moving_mesh/track_a_schedule_shape.png
results/moving_mesh/track_a_self_correction.png
results/moving_mesh/track_a_warm_start_predictor.png
results/moving_mesh_realphase/abacus_tiled_density_mosaic.png
results/moving_mesh_realphase/abacus_tiled_density_slices_family.png
results/multiscale_comparison.png
results/multiscale_slices.png
results/p_suite/abacus_arbitrage_ratio_vs_T.png
results/p_suite/abacus_bias_ceiling_scan.png
results/p_suite/abacus_chunked_highres_pk_rk.png
results/p_suite/abacus_gpc_chunked_max_res_v2_density.png
results/p_suite/abacus_gpc_chunked_max_res_v2_pk_rk.png
results/p_suite/abacus_ic_convergence.png
results/p_suite/abacus_ic_phase_check_full_k.png
results/p_suite/abacus_ic_recovery_no_bias_real_matter_pk_rk.png
results/p_suite/abacus_joint_param_posterior_corner.png
results/p_suite/abacus_joint_param_posterior_density_slices.png
results/p_suite/abacus_joint_param_posterior_pk_rk.png
results/p_suite/abacus_latetime_convergence.png
results/p_suite/abacus_logpost_trace.png
results/p_suite/abacus_matched_ic_500mpc_corrected_pk_rk.png
results/p_suite/abacus_matched_ic_500mpc_corrections_summary.png
results/p_suite/abacus_matched_ic_500mpc_discodj_pm_compare.png
results/p_suite/abacus_matched_ic_500mpc_final_slice.png
results/p_suite/abacus_matched_ic_500mpc_full_k_diagnosis.png
results/p_suite/abacus_matched_ic_500mpc_ic_slice.png
results/p_suite/abacus_matched_ic_500mpc_openboundary_clean.png
results/p_suite/abacus_matched_ic_500mpc_openboundary_final_slice.png
results/p_suite/abacus_matched_ic_500mpc_openboundary_full2000.png
results/p_suite/abacus_matched_ic_500mpc_openboundary_inflow_sweep.png
results/p_suite/abacus_matched_ic_500mpc_openboundary_pk_rk.png
results/p_suite/abacus_matched_ic_500mpc_pk_rk.png
results/p_suite/abacus_matched_ic_500mpc_tiled_final_slice.png
results/p_suite/abacus_matched_ic_500mpc_tiled_pk_rk.png
results/p_suite/abacus_native144_reconstruction_gate.png
results/p_suite/abacus_realphase_field_level_compare.png
results/p_suite/abacus_realphase_wholebox_res768_fields_and_ratios.png
results/p_suite/abacus_realphase_wholebox_vs_abacus.png
results/p_suite/abacus_realphase_wholebox_vs_abacus_res768.png
results/p_suite/abacus_stochasticity_spectrum.png
results/p_suite/abacus_tiled_pk_comparison.png
results/p_suite/abacus_tiled_realphase_pk_comparison.png
results/p_suite/abacus_tiled_windowed_pk_comparison.png
results/p_suite/abacus_transfer_function_calibration.png
results/p_suite/bufwidth_scan_512_combined_pk.png
results/p_suite/bufwidth_scan_512_fullrange_pk.png
results/p_suite/closure_check.png
results/p_suite/deficit_vs_knyq_collapse.png
results/p_suite/diagnose_abacus_matter_noise.png
results/p_suite/discodj_pm_inference_vs_true_2x2_res128.png
results/p_suite/discodj_pm_recovered_vs_true.png
results/p_suite/discodj_pm_recovered_vs_true_res128.png
results/p_suite/discodj_pm_two_methods_compare.png
results/p_suite/discodj_pm_two_methods_compare_res128.png
results/p_suite/hmc_chunked_no_bias_ic_pk_rk.png
results/p_suite/hmc_chunked_no_bias_ic_slices.png
results/p_suite/hmc_chunked_no_bias_latetime_pk_rk.png
results/p_suite/hmc_chunked_no_bias_latetime_slices.png
results/p_suite/hmc_chunked_no_bias_logpost_trace.png
results/p_suite/hmc_chunked_no_bias_v2_fixed_seed0_ic_pk_rk.png
results/p_suite/hmc_chunked_no_bias_v2_fixed_seed0_ic_slices.png
results/p_suite/hmc_chunked_no_bias_v2_fixed_seed0_latetime_pk_rk.png
results/p_suite/hmc_chunked_no_bias_v2_fixed_seed0_latetime_slices.png
results/p_suite/hmc_chunked_no_bias_v2_fixed_seed0_logpost_trace.png
results/p_suite/hmc_chunked_no_bias_v2_fixed_seed7_ic_pk_rk.png
results/p_suite/hmc_chunked_no_bias_v2_fixed_seed7_ic_slices.png
results/p_suite/hmc_chunked_no_bias_v2_fixed_seed7_latetime_pk_rk.png
results/p_suite/hmc_chunked_no_bias_v2_fixed_seed7_latetime_slices.png
results/p_suite/hmc_chunked_no_bias_v2_fixed_seed7_logpost_trace.png
results/p_suite/hmc_critique_gradient_before_after_fix.png
results/p_suite/lightcone_512_chunk_pk_comparison.png
results/p_suite/lightcone_512_tiled_pk_comparison.png
results/p_suite/lightcone_512_tiled_pk_comparison_sw10.png
results/p_suite/lightcone_512_tiled_vs_2lpt_baseline.png
results/p_suite/lowk_cosmic_variance_control.png
results/p_suite/lowk_deficit_highk_diagnosis.png
results/p_suite/lowk_deficit_periodicity_check.png
results/p_suite/lowk_deficit_production_config_pk_rk.png
results/p_suite/lowk_deficit_production_config_resolution_control.png
results/p_suite/lowk_deficit_window_vs_binning.png
results/p_suite/lpt_mesh_a_end_narrow.json
results/p_suite/lpt_mesh_adaptive_composition_2lpt.json
results/p_suite/lpt_mesh_adaptive_composition_za.json
results/p_suite/lpt_mesh_d3_large_amplitude.json
results/p_suite/lpt_mesh_d3_pure_tone.json
results/p_suite/lpt_mesh_deposit_d1.json
results/p_suite/lpt_mesh_dynamics.json
results/p_suite/lpt_mesh_m2_v2.json
results/p_suite/lpt_mesh_phase1_gates_m2.json
results/p_suite/lpt_mesh_true_composition_2lpt.json
results/p_suite/lpt_mesh_true_composition_za.json
results/p_suite/lpt_mesh_viability.json
results/p_suite/lpt_mesh_viability_a_end_sweep.json
results/p_suite/lpt_mesh_viability_v2.json
results/p_suite/multi_chunk_resolution_scan_128_pk_diagnostics.png
results/p_suite/multi_chunk_resolution_scan_128_slice.png
results/p_suite/multi_chunk_resolution_scan_256_pk_diagnostics.png
results/p_suite/multi_chunk_resolution_scan_256_slice.png
results/p_suite/multi_chunk_resolution_scan_512_pk_diagnostics.png
results/p_suite/multi_chunk_resolution_scan_512_slice.png
results/p_suite/multi_chunk_resolution_scan_combined_pk.png
results/p_suite/multichunk_512_seedcheck_pk_diagnostics.png
results/p_suite/multiscale_matched320_summary.json
results/p_suite/multiscale_matched384_summary.json
results/p_suite/multiscale_mesh512_summary.json
results/p_suite/pmwd_vs_ours_pk_comparison.png
results/p_suite/pmwd_vs_ours_pk_comparison_meshratio1.png
results/p_suite/prior_symbol_fit_phase0.png
results/p_suite/quijote_chunk_finemesh_compare.png
results/p_suite/quijote_meshres_sweep_compare.png
results/p_suite/quijote_np_sweep_compare.png
results/p_suite/quijote_realphase_wholebox_compare.png
results/p_suite/quijote_realphase_wholebox_fields_and_ratios.png
results/p_suite/reconstruction_vs_ceiling.png
results/p_suite/resolution_sweep_1gpc_slices.png
results/p_suite/resolution_sweep_1gpc_spectral_overlay.png
results/p_suite/sampler_premise_res64_partial.log
results/p_suite/synthetic_bias_ic_convergence.png
results/p_suite/synthetic_bias_latetime_convergence.png
results/p_suite/synthetic_bias_logpost_trace.png
results/p_suite/synthetic_nobias_ic_convergence.png
results/p_suite/synthetic_nobias_latetime_convergence.png
results/p_suite/synthetic_nobias_logpost_trace.png
results/p_suite/tk_calibration_residual.png
```
