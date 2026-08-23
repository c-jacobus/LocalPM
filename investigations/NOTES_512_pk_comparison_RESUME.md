# P(k)/r(k) comparison at RES_SUB_CORE=512 -- resume notes (node timing out)

## Goal (user request, this session)
Compare P(k)/r(k) precision of the NEW open-boundary lightcone chunk (ghost-mesh-decoupled,
buffer=100+inflow BC, `lightcone_run_chunk_512_decoupled.py`) against a DISCO-DJ baseline and
pmwd, all at matched res=512/boxsize=1000 Mpc/h. User's clarifications: (1) target = the new
lightcone chunk, not the old monolithic `run_no_split`; (2) pmwd comparison = P(k) SHAPE ONLY
(different seed, not phase-matched) -- matches `compare_pmwd_pk.py`'s existing precedent.

## Status: tasks #1-102 (of this investigation's own numbering) DONE. Only #103 (final plots)
remains, and it is pure post-processing on already-saved .npz files -- no more GPU/dynamics work
needed.

## All data needed for task #103 already exists on $PSCRATCH (survives node swap):

1. **Our chunk** (the actual thing being evaluated):
   `/pscratch/sd/c/cjacobus/hyppm_runs/lightcone_cache_res512/chunk_0_0_lightcone_res512_decoupled_b100_diag.npz`
   - keys: `pos_full` (231,475,544 particles, buffer=100-padded, NOT core-masked -- MUST mask to
     Eulerian `[0,1000)^3` before use), `crossed_full`, `global_offset`, `boxsize_local=1199.219`,
     `buf_cells=51`, `res_local=614`.

2. **Periodic ablation reference** (SAME core kernels as our chunk's own core, run through plain
   periodic `run_no_split`-style dynamics, local FD gradient, float32, N_P=16, isolates the
   chunking/buffer/ghost-decoupling-specific error):
   `/pscratch/sd/c/cjacobus/hyppm_runs/lightcone_cache_res512/periodic_ablation_res512_b100match.npz`
   - keys: `pos` (134,217,728 particles, float32, core-only, NO buffer -- this IS the core, no
     masking needed), `a_final=1.0`, `boxsize=1000.0`, `res_pm=512`, `n_p=16`, `cs=1.0`, `tau`,
     `a_ini=0.02`.

3. **Spectral-gradient reference** (SAME core kernels + SAME BullFrog schedule, but
   DISCO-DJ's own spectral-gradient PM force via `DiscoDJ.evaluate_acceleration(grad_kernel_order=4)`
   instead of our local FD gradient -- phase-matched, isolates the FD-vs-spectral discretization
   systematic, this project's own `e4_vs_spectral.py`-style comparison):
   `/pscratch/sd/c/cjacobus/hyppm_runs/lightcone_cache_res512/spectral_reference_res512_b100match.npz`
   - keys: same shape/convention as #2 above.

4. **pmwd** (P(k) SHAPE ONLY, different seed=42, Planck18, mesh_ratio=1 i.e. matched res=512):
   `/pscratch/sd/c/cjacobus/pmwd_meshratio1/pmwd_1gpc_512_z0_00_56366163.npy`
   - shape (512,512,512,3) float32, positions on a matched 512^3 grid. Companion config json:
     `/global/homes/c/cjacobus/pmwd/pmwd_1gpc_512_56366163.json`.

All three of our own arrays (#1-3) share the EXACT SAME 2LPT realization (super-box seed=0,
`lightcone_extract_512.py`'s own cache) and EXACT SAME BullFrog schedule (N_P=16, CS=1.0, TAU tied
to BOXSIZE_SUPER_PHYSICAL=1000, A_INI=1/50, a_end=1.0) -- so #1 vs #2 and #1 vs #3 and #2 vs #3 are
all genuinely phase-matched, r(k)-comparable pairs. Only pmwd (#4) is NOT phase-matched (different
seed) -- P(k) shape/ratio only for that one, per the user's own explicit choice.

## IMPORTANT decisive negative finding from this session (task #100) -- do NOT redo this path

Tried building a phase-matched fresh DISCO-DJ reference by cropping the super-box's own real-space
potential (`phi_super`, recovered via `DiscoDJ.phi_ini` from a from-scratch `with_ics()` rebuild,
verified bit-identical to the cached IC first) to the core region and injecting it into a fresh
res=512/boxsize=1000 `DiscoDJ` via `with_external_ics(phi=phi_core)` + `with_lpt(n_order=2,
exact_growth=True)`. **This is WRONG and was abandoned**: it re-solves the 2LPT Poisson equation on
a DIFFERENT-boxsize (1000 vs the super-box's own 1351.5625) periodic domain -- a physically
different elliptic problem, not a crop-order rounding difference. Measured: `max|diff gp|=772` vs
`max|gp_local_core|=35` (>20x the signal itself), k<=0.1 `max(1-r)=0.41` -- catastrophic, not a
small systematic. **The fix that replaced it** (successfully used for artifact #3 above):
`DiscoDJ.evaluate_acceleration(psi, method="pm", grad_kernel_order=4, ...)` is a PURE function of
the particle displacement field alone (verified by reading `discodj.nbody.acc.
calc_acc_PM_or_Tree_PM`: it reconstructs its own uniform Lagrangian grid internally from just
`n_part`/`boxsize`, needs NO `dj._ics`/`dj._lpt` state) -- so calling it directly inside a
hand-written BullFrog loop (`lightcone_512_spectral_reference.py`) with `psi = x_mid - q_core`
sidesteps the whole smaller-domain-Poisson-resolve problem entirely. This is the mechanism behind
artifact #3 above and is what worked.

## UPDATE: task #103 script written and LAUNCHED (node was about to time out, ran out of time to
confirm completion). Script: `investigations/lightcone_512_final_pk_comparison.py` (already
written, matches the plan below almost exactly -- read it directly rather than re-deriving).
Launched via `nohup ... &` (PID 656718 on the now-dying node -- irrelevant once the node recycles,
but check first, in case output already exists):
1. Check whether `results/p_suite/lightcone_512_chunk_pk_comparison.png` already exists and has a
   recent timestamp -- if so, the run likely completed; also check for a redirected log file (may
   not survive the node swap since it was under `/tmp/claude-*/.../scratchpad/`, session-specific).
2. If not present/complete, just rerun: `python3 lightcone_512_final_pk_comparison.py` (idempotent,
   ~2-4 min based on the scatter timings observed for tasks #101/#102 above -- no GPU memory risk,
   all four position arrays are loaded/scattered one at a time with 64-way chunking).
3. Needs GPU (scatter uses `discodj.core.scatter_and_gather.scatter`) but is cheap -- any of the 4
   A100s, `CUDA_VISIBLE_DEVICES=<N>`.

## Remaining work (task #103) -- pure post-processing, no dynamics/GPU work needed

Write a new script, e.g. `investigations/lightcone_512_final_pk_comparison.py`:

1. Load #1 (`pos_full`/`crossed_full`/`global_offset`), keep only particles with
   `crossed_full==True` (should be ~100% for this corner chunk) AND `pos_full` inside `[0,1000)^3`
   on all 3 axes (mask to the core -- the buffer region must be excluded). **VERIFIED this session**
   (do not re-derive): `global_offset = [-99.609375, -99.609375, -99.609375]` (=`-buf_cells*DX`,
   `buf_cells=51`, `DX=1.953125`), `pos_full` min/max per axis = `[-164.6,-155.9,-147.8]` to
   `[1157.3,1134.7,1125.0]` -- i.e. `pos_full` is ALREADY in global/box coordinates (its min is
   close to but more negative than `global_offset`, consistent with outward drift beyond the
   buffer's own nominal edge). **Mask directly on `pos_full 
   in [0,1000)` -- do NOT add `global_offset` again**, that would double-shift.
2. Scatter the masked chunk positions onto a 512^3 mesh at boxsize=1000 (CIC, `worder=2`,
   `dtype_num=64`) -> `delta_chunk`.
3. Load #2 and #3's `pos` arrays directly (already core-only, no masking needed), scatter each
   onto their own 512^3/1000 mesh -> `delta_periodic`, `delta_spectral`.
4. Load #4 (pmwd), reshape to `(-1,3)`, scatter onto a 512^3/1000 mesh -> `delta_pmwd`.
5. Use `hyppm.diagnostics.power_spectrum(delta, boxsize)` for P(k) of all four, and
   `hyppm.diagnostics.cross_correlation_coefficient(delta_a, delta_b, boxsize)` for r(k) of the
   THREE phase-matched pairs (chunk-vs-periodic, chunk-vs-spectral, periodic-vs-spectral) -- NOT
   for any pair involving pmwd.
6. Report/plot, per this project's own non-negotiable k-resolved-only convention (CLAUDE.md):
   `1-r(k)` and `P_ratio(k)` restricted to `k <= k_Nyquist/2` (k_Nyquist for res_pm=512/boxsize=1000
   is `pi*512/1000=1.608`, so quote up to `k<=0.804`; separately highlight the `k<0.1` science
   band). For pmwd: P(k) shape/ratio plot only, matching `compare_pmwd_pk.py`'s own style
   (loglog P(k) overlay + ratio-vs-k subplot, `k<0.5` cutoff, note different-seed caveat in the
   title).
7. Save figure(s) to `results/p_suite/` (this project's own established output directory), and a
   printed summary table (k, P values, ratios, 1-r) to console/log for numeric record.
8. Once numbers are in hand, fold the write-up into RESULTS.md/CLAUDE.md/memory per this project's
   own standing documentation convention (only if the user wants that -- confirm scope, though this
   project's history defaults to always documenting).

## Environment gotchas hit this session (don't re-discover these)

- This is NOT the Sherlock cluster CLAUDE.md's "Environment" section describes -- it's NERSC
  (Perlmutter-like), with a **conda** env at `/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA`
  (jax 0.9.0, 4x A100-40GB). Activate via:
  `source /global/common/software/nersc/pe/conda/26.1.0/Miniforge3-25.11.0-1/etc/profile.d/conda.sh && conda activate /pscratch/sd/c/cjacobus/conda-envs/LagrangianCA`
  Do this in the SAME Bash call as any `nohup ... &` background launch -- shell state (conda
  activation) does NOT persist across separate tool calls, and a `cmd1 && cmd2 &` line backgrounds
  the WHOLE chain as one subshell, so a SEPARATE unbackgrounded second launch line in the same
  message will NOT have the activation. Always: `source ... && conda activate ...` then, on
  following lines IN THE SAME CALL, separate `CUDA_VISIBLE_DEVICES=N ... nohup python3 x.py > log 2>&1 &`
  launches (each ends in its own `&`, none chained with `&&` to the activation line after the
  first).
- At 134M particles (matched res=512), `driver.run_no_split`/`run_no_split_chunked.py` (as they
  exist on disk) OOM at float64 even with `chunk_size` threaded through, because DISCO-DJ's own
  `comoving_to_grid_space` runs UNCHUNKED on the full position array before `chunk_size`'s own
  internal `jax.lax.scan` splitting ever applies. Fix used: switch to float32 throughout (matches
  our real chunk driver's own dtype exactly -- not just a memory workaround) AND explicitly `del`
  `q`/`grad_phi_ini`/`grad_inv_mu2` right after `initial_state` (dead weight otherwise, ~9.66GB at
  this scale) -- see `run_no_split_lowmem` in `lightcone_512_periodic_ablation.py`.
- float32 + `subcycle_counts`'s returned `deta_n` (numpy float64 array) -- indexing `deta_n[n]`
  gives a numpy scalar that forces float64 promotion inside `jax.lax.scan` (`field_subcycle`),
  crashing with a carry-dtype-mismatch TypeError. Fix: `deta_n = [float(d) for d in deta_n]`
  (already documented in CLAUDE.md/`run_no_split_fp32.py` -- re-apply, don't re-derive).
- `assert_momentum_conserved`'s default `tol=1e-10` is float64-scoped; disable
  (`check_momentum=False`) at float32/this particle count, matching the real chunk driver's own
  choice (it doesn't check this either).

## Files created this session (all `investigations/`, no `hyppm/` touched)
- `lightcone_512_crop_order_check.py` (task #100, the decisive negative finding above)
- `lightcone_512_periodic_ablation.py` (task #101, contains `run_no_split_lowmem`)
- `lightcone_512_spectral_reference.py` (task #102, contains `run_spectral_reference`)
- This file.
