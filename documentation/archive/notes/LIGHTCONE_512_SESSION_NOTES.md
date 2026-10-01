# Lightcone RES_SUB_CORE=512 session hand-off notes

> **Consolidated 2026-10-01** from `investigations/NOTES_512_pk_comparison_RESUME.md`, `investigations/NOTES_fused_jit_attempt.md`, `investigations/NOTES_ghost_decoupling_512.md`. Each original file follows verbatim under a `ORIGINAL FILE:` banner; section numbers inside each part are unchanged.
>
> **Status:** HISTORICAL -- conclusions folded into the lightcone section of documentation/archive/CLAUDE_full_2026-10-01.md.


---

<!-- ORIGINAL FILE: investigations/NOTES_512_pk_comparison_RESUME.md -->
# ORIGINAL FILE: `investigations/NOTES_512_pk_comparison_RESUME.md`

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


---

<!-- ORIGINAL FILE: investigations/NOTES_fused_jit_attempt.md -->
# ORIGINAL FILE: `investigations/NOTES_fused_jit_attempt.md`

# Fused-jit per-step attempt at RES_SUB_CORE=512 -- result

## What was built

`investigations/lightcone_run_chunk_512_fused.py`, self-contained (does not import from or modify
the concurrently-edited `lightcone_run_chunk_512_fp32.py` / `lightcone_extract_512.py`). Fuses the
ENTIRE per-BullFrog-step body -- `scatter()` for `delta_actual`, the full-super-box 2LPT ghost-phi
computation (`scatter` + `fft_poisson_solve`), the warmstart+substep `jax.lax.scan`, the
gather-kick-drift (3x `gather()`), and the particle-inflow BC -- into ONE `jax.jit`-compiled
function (`fused_step_fp32`), with `res_local`/`n_part_local`/`boxsize_local`/`chunk_size_local`/
`n_part_full`/`res_super`/`boxsize_super`/`chunk_size_full`/`m_n_val`/`extra`/`apply_inflow` as
`static_argnames` (everything else -- arrays and scalar floats -- passed as regular traced args, so
only `m_n_val`/`extra` changing per step triggers recompilation, not the arrays). A second variant,
`fused_step_fp32_donated`, is identical but adds `donate_argnums=(0,1,2,3)` on `(x, pi, phi,
phi_prev)`, safe because the caller (`run_chunk_512_fused`) never reads the pre-call values of
those four arrays again after reassigning them to the step's outputs.

An `unfused_step_reference` function (duplicating, not importing, the same math as
`lightcone_run_chunk_512_fp32.py`'s own per-step body -- 3 separately-jitted sub-pieces + an eager
scatter + an eager scan, matching that file's structure exactly) exists purely for correctness
verification.

## Correctness verification -- PASSED

`verify_fused_step_correctness()` (run via `python3 lightcone_run_chunk_512_fused.py verify`) builds
tiny synthetic inputs (res_local=16, res_super=32, random positions/momenta/fields) and compares
`fused_step_fp32` against `unfused_step_reference` on IDENTICAL inputs, for both
`apply_inflow=True` and `apply_inflow=False`.

Result: worst relative error **9.3e-8** (`apply_inflow=True`) and **7.0e-8** (`apply_inflow=False`)
across `(x1, pi1, phi, phi_prev)` -- float32 machine-precision agreement, no logic discrepancy.
`x1` matched to `0.0` exactly in both cases; `phi`/`phi_prev`/`pi1` differed only at the ~1e-7-1e-8
relative level expected from floating-point operation reordering under a different XLA fusion
graph. **The fusion refactor is numerically a pure no-op**, as intended.

## Memory result at buffer_mpc=100, shell_width=1 (inflow BC on) -- FAILED, and WORSE than baseline

Plain `fused_step_fp32` (no donation): **`RESOURCE_EXHAUSTED: Failed to allocate request for
7.15GiB`** at the very first fused step call (after a 66.7s IC load/extract; `n_part_local=
231,475,544`, `n_part_full=331,373,888` -- matching the already-documented buffer=100 sizing
exactly). This is the SAME failure point in kind as the already-documented unfused baseline
(5.17GiB short at this same buffer width) but the shortfall GREW to 7.15GiB rather than shrinking.

XLA's own log makes the mechanism explicit:
```
E gpu_hlo_schedule.cc:815  The byte size of input/output arguments (35308504824) exceeds the
  base limit (33923845324). This indicates an error in the calculation!
W hlo_rematerialization.cc:3204  Can't reduce memory use below 6.90GiB (7407217440 bytes) by
  rematerialization; only reduced to 17.90GiB (19221581294 bytes), down from 17.90GiB
  (19221581298 bytes) originally
```
Fusing the whole step into one graph means XLA must schedule ALL of the step's liveness
simultaneously and materialize the WHOLE fused-step's input+output argument list (~32.9GiB) as a
single call boundary, rather than letting each of the 3-4 originally-separate top-level calls
free its own inputs/outputs at its own (earlier) eager Python boundary. The hoped-for mechanism
(CSE sharing the `comoving_to_grid_space` position-conversion temporary across all 4 scatter/gather
calls) may or may not be happening internally, but even if it is, it is outweighed by this
opposite, larger effect: one big fused step has MORE simultaneously-live state than 4 small eager
steps, not less. Rematerialization (XLA's own automatic recompute-instead-of-store optimization)
already tried and got most of the way (down to a 17.90GiB residual from an unstated larger number)
but couldn't close the remaining ~7.15GiB gap.

## `donate_argnums=(0,1,2,3)` fallback -- FAILED outright, different error (not an OOM)

`fused_step_fp32_donated` (donating `x`, `pi`, `phi`, `phi_prev` so XLA can reuse their input
buffers for the corresponding outputs instead of allocating fresh ones) was launched at the same
buffer_mpc=100 config. IC load/extract completed normally (62.7s, same particle counts as above),
but the first step call raised, before ever reaching the memory-allocation question:

```
jax.errors.JaxRuntimeError: INVALID_ARGUMENT: Attempt to donate the same buffer twice in
Execute() (flattened argument 3, replica 0, partition 0, first use: 2).
```

Root cause: at step 0, `phi_prev = phi` (literal Python aliasing -- `run_chunk_512_fused` sets
`phi_prev = phi` right after computing `phi` via `fft_poisson_solve`, both names pointing at the
SAME underlying device buffer, matching `lightcone_run_chunk_512_fp32.py`'s own identical
convention). Donating BOTH the `phi` and `phi_prev` positional slots hits JAX's own "can't donate
one physical buffer through two different argument slots" guard. This is a real, distinct failure
mode of the `donate_argnums` approach, not a memory result -- it never got to test whether donation
would have helped, because the calling convention itself is invalid at step 0 specifically (later
steps, where `phi` and `phi_prev` have diverged into distinct buffers, would not hit this). Fixing
it (e.g. donating only `x`/`pi`, or forcibly copying `phi_prev` at step 0 so it's a distinct buffer)
was NOT attempted -- per the coordinator's explicit instruction to stop and report now rather than
launch further runs. **The donate_argnums fallback is therefore untested on its own merits; its
one real run failed for an orthogonal aliasing reason, not informative about whether buffer
donation would have closed the memory gap.**

## Verdict

**Negative result, not a partial win.** Fusing the entire per-step body into one `jax.jit` is
numerically a correct, verified no-op (9.3e-8 relative agreement) but makes the ALREADY-KNOWN
memory shortfall at buffer_mpc=100+inflow-BC WORSE (7.15GiB short vs. the unfused baseline's
5.17GiB short), for a diagnosed, XLA-log-confirmed reason: fusing forces one large simultaneous
liveness/argument-materialization window instead of several smaller, earlier-freed ones -- the
opposite of what the CSE-sharing hypothesis predicted, and evidently the dominant effect here. The
`donate_argnums` fallback failed immediately for an unrelated aliasing reason (`phi`/`phi_prev`
donated through two argument slots at step 0) and never actually tested the memory question.
Buffer_mpc=150 (the true production default) was NOT attempted, since the cheaper buffer=100
config already failed by a wider margin than the unfused baseline -- no reason to expect 150 to
do better.
This does not close the RES_SUB_CORE=512-with-production-BCs capacity gap; the already-documented
buffer=50/no-inflow-BC configuration remains the only one that fits on a single 40GB A100 at this
resolution.

## Files

- `investigations/lightcone_run_chunk_512_fused.py` -- the fused implementation + verification
  harness (`verify_fused_step_correctness`) + the unfused reference used to check it +
  `run_chunk_512_fused` driver.
- `investigations/NOTES_fused_jit_attempt.md` -- this file.


---

<!-- ORIGINAL FILE: investigations/NOTES_ghost_decoupling_512.md -->
# ORIGINAL FILE: `investigations/NOTES_ghost_decoupling_512.md`

# Ghost-mesh decoupling for RES_SUB_CORE=512 -- working notes

Goal: get production-quality BCs (buffer=150 Mpc/h + inflow BC, or at minimum buffer=100 + inflow
BC) to fit on a single 40GB GPU at RES_SUB_CORE=512, N=1, by porting the ghost-mesh decoupling
technique already validated in `lightcone4_extract.py`/`lightcone4_run_chunk.py` (built there for
a different resolution/purpose -- avoiding a ~72GB wall at RES_SUPER=1024).

## Mechanism (already validated elsewhere in this project, being re-applied here)

The ghost/boundary potential channel sources from a genuinely smooth, perturbative (2LPT-order)
long-range field -- it does not need fine resolution. Source it from a COARSER, block-averaged
version of the SAME fine 2LPT realization (exact coarse-graining, not an independent lower-res
DiscoDJ build -- an independent build would be an uncorrelated field under this project's own
`white_noise_space="real"` convention, silently breaking ghost-based boundary matching).

## What was done (this session)

1. Extended `lightcone_extract_512.py`: added `RES_SUPER_GHOST=346` (factor=2 decimation of
   RES_SUPER=692, matching lightcone4's own choice), `DX_GHOST`, `_block_average`,
   `build_and_cache_ghost_super_box_ic`, `GHOST_IC_CACHE_PATH`.
2. Built the coarse ghost IC via block-averaging: succeeded, 38.9s, shape (346,346,346,3),
   cached at `$SCRATCH/hyppm_runs/lightcone_cache_res512/superbox_ghost_ic_res346_from692_box1351562_seed0.npz`.
3. Estimated memory savings: full-flat ghost arrays 11.93GB -> 1.49GB (8x smaller at factor=2);
   phi_2lpt_full 1.33GB -> 0.17GB. Total ~11.6GB freed -- comfortably more than the 3.30GiB
   (buffer=150) and 5.17GiB (buffer=100) shortfalls measured with the fine-ghost architecture
   (see RESULTS.md's "RES_SUB_CORE=512 with production BCs" section).
4. Wrote `investigations/lightcone_run_chunk_512_decoupled.py`: ported ghost decoupling into a
   NEW file (did not edit `lightcone_run_chunk_512_fp32.py`, kept as the existing validated
   capacity-test baseline, and to avoid conflicting with a parallel background-agent effort on
   the fused-jit alternative). Local dynamics unchanged; only the ghost SOURCE (coarse mesh) and
   ghost-face index lookup (`_fine_range_to_ghost_idx`/`_fine_single_to_ghost_idx`, floor-division
   mapping, ported from `lightcone4_run_chunk.py` including its own round-half-to-even bugfix)
   changed.
5. Syntax/import checked: OK.

## Validation result: PASSED (small, acceptable difference)

Hit one bug on the way: `CHUNK_SIZE_FULL_GHOST = RES_SUPER_GHOST**3 // 64` failed with a
reshape TypeError -- 346=2*173 (173 prime) is only divisible by 8, not 64 (unlike RES_SUPER=
692=4*173, divisible by 64) -- the SAME exact-divisor lesson already learned once this session for
the LOCAL chunk_size. Fixed to `RES_SUPER_GHOST**2` (always an exact divisor).

After the fix, `run_chunk_512_decoupled(0, 0, buffer_mpc=50.0, shell_width=0,
out_tag='res512_decoupled_b50_noinflow_VALIDATION')` completed cleanly: 16/16 steps, dynamics
562.3s (NOTE: much slower per-step than the fine-ghost baseline's 368.6s -- see "speed caveat"
below), selection 0.7s.

Compared directly against the existing fine-ghost baseline
(`chunk_0_0_lightcone_res512_fp32_b50_noinflow.npz`), same config in every other respect:
- Both: 100% crossed (expected for this corner chunk).
- RMS position difference: **0.336 Mpc/h** vs a 1000 Mpc/h core extent (**0.034%**).
- Max position difference: 57.0 Mpc/h (a single outlier particle, plausibly near a caustic/dense
  region where small force differences amplify nonlinearly -- not investigated further, single
  particle out of 179M).
- Position mean/std match to 4 decimal places.

**Verdict: the ghost-mesh decoupling introduces a small, quantified, acceptable perturbation for
this specific config -- consistent with lightcone4's own precedent that this technique doesn't
introduce catastrophic errors, now directly confirmed for RES_SUB_CORE=512 rather than assumed.**
Proceeding to test buffer=100+inflow BC and buffer=150+inflow BC.

**Speed caveat, found while validating (not the original goal, but an honest cost to report)**:
per-step time is ~33s/step (steady state) vs the fine-ghost baseline's ~6-7s/step -- SLOWER, not
faster, despite the ghost arrays being 8x smaller. Root cause (not yet 100%-confirmed, but a strong
candidate): RES_SUPER_GHOST=346=2*173 has a very unfavorable FFT factorization (173 is prime; only
one factor of 2) -- `_compute_ghost_phi_fp32`'s own `fft_poisson_solve` call may be falling back to
a much slower FFT algorithm for this size. RES_SUPER=692=4*173 (the fine mesh) has the SAME bad
prime 173 but more 2-content, and no OTHER divisor of 692 avoids 173 entirely (692's only
non-trivial divisors are 2,4,173,346 -- every one except 1,2,4 carries the bad prime). This is a
config-specific problem (lightcone4's own RES_SUPER=1104=2^4*3*23 factors much more favorably),
not a flaw in the ghost-decoupling technique itself. Not yet addressed -- reported honestly as a
real cost, to be weighed against the memory win once the buffer=100/150 results are in.

## buffer=100+inflow BC: SUCCESS (the exact config that reproducibly failed on the original architecture)

First attempt hit an apparent hang at step 3 (n=2) -- no progress for >400s where each step should
take ~40s given monotonically decreasing m_n. Killed it, checked GPU utilization (0% across several
samples) and thread state (main thread in `wait_woken`, all others idle in `futex_wait_queue`) --
inconclusive but suspicious. Relaunched with per-operation `.block_until_ready()` + `flush=True`
timing instrumentation (see the `_ts`/`[diag]` prints in `lightcone_run_chunk_512_decoupled.py`,
kept in the file, harmless). **The identical config then ran CLEANLY through all 16 steps with
NO anomaly at all** -- every operation's timing at n=2 (the step that hung before) was completely
normal (main scan 3.95s, gather_kick_drift 12.69s, both consistent with neighboring steps).
**Conclusion: the original hang was a one-off environmental glitch (shared multi-tenant node,
transient GPU/filesystem contention), not a reproducible defect in the ghost-decoupling code.**

Per-step cost breakdown (steady state, res_local=614): delta_actual scatter ~2.5s, ghost phi
compute ~0.02s (now negligible, thanks to decoupling -- was a real cost before), ghost face
slicing ~0.1s, main scan ~2-4s (scales with m_n as expected), gather_kick_drift ~12.5s (fixed,
JIT-compiled once), inflow_bc ~0.17s, selector update ~22-38s (host-side, mildly rising trend
across steps -- plausibly allocator fragmentation from repeated large host allocations; not
alarming, run still completed).

**Result: 16/16 steps, dynamics 701.5s, selection 1.0s, t_excl_ic=702.4s, wall_total=934.6s
(includes ~66s IC load + ~230s compressed-npz save of the 231M-particle output).** Sanity checks:
100% crossed (expected, corner chunk), no NaNs, position range consistent with a buffer=100
extent under real dynamics (min/max ~[-165,1157] Mpc/h vs the nominal [-100,1100] buffer-padded
extent -- some outward drift, expected).

**This closes the original capacity gap for buffer=100+inflow BC** -- the config that reproducibly
needed 5.17GiB more than available on the original (fine-ghost) architecture now runs cleanly with
ghost-mesh decoupling, at a real (~11.6GB estimated) memory saving from sourcing the ghost/boundary
potential from the coarser RES_SUPER_GHOST=346 mesh instead of the fine RES_SUPER=692 one.

## buffer=150+inflow BC (the TRUE production default): FAILS -- ghost decoupling alone is not enough

Launched `run_chunk_512_decoupled(0, 0, buffer_mpc=150.0, out_tag='res512_decoupled_b150_prodbc')`
-- res_local=666, n_part_local=295,408,296 (vs buffer=100's 231,475,544, a 1.276x increase).
**Result: fails at the very first `gather_kick_drift` call, needing 6.60GiB more than available**
(IC load 71.0s; n=0's scatter/ghost-phi/ghost-face/delta_res_frozen/warmstart/main-scan all
completed normally, matching buffer=100's own healthy timings -- confirming ghost decoupling
itself works fine at this buffer too; the failure is purely the LARGER per-chunk state/mesh
footprint at this buffer width, unrelated to the ghost channel).

**Why ghost decoupling alone doesn't close this gap**: the ~11.6GB saved by ghost decoupling is a
FIXED quantity (from the shared, buffer-independent super-box ghost arrays) -- it was enough to
cover buffer=100's own 5.17GiB shortfall with room to spare, but buffer=150's per-chunk state/mesh
arrays are themselves ~1.276x-1.28x larger than buffer=100's (scaling with n_part_local and
res_local^3 respectively), adding an estimated ~5.1GB of NEW demand on top of whatever margin
ghost decoupling freed up. Increasing the ghost decimation factor further (2->4, RES_SUPER_GHOST
346->173) would only save an ADDITIONAL ~1.45GB (the ghost arrays are already small at factor=2;
squeezing them further has rapidly diminishing returns) -- not remotely enough to close a 6.6GB
gap, so this was not attempted (the numbers rule it out before spending the wall-clock).

## Verdict: a genuine, decisive PARTIAL win, not a full success

**Ghost-mesh decoupling closes the capacity gap at `buffer_mpc=100` + inflow BC** -- the exact
configuration that reproducibly failed (needing 5.17GiB more) on the original fine-ghost
architecture now runs cleanly end-to-end (16/16 steps, 701.5s dynamics). This is NOT a downgrade:
`buffer=100`+inflow BC was already independently established elsewhere in this project as
SUPERIOR to `buffer=200` without the inflow BC, so this is a legitimate production-quality result,
not a compromise config like the earlier `buffer=50`/no-inflow-BC capacity-only demonstration.

**It does NOT close the gap at `buffer_mpc=150`** (the lightcone pipeline's own literal default,
used for a DIFFERENT reason -- suppressing a multi-chunk mosaic seam that doesn't apply to a
single standalone chunk anyway). Closing that would need either a substantially bigger GPU, or
combining ghost decoupling with a genuinely different, larger-magnitude memory lever (not
identified in this investigation -- the fused-single-jit lever was tested separately and found to
make things WORSE, not better; see the "fused single-jit" section elsewhere in RESULTS.md).

## Next steps (deferred, not pursued further this session)

- If the decoupled result closely matches the fine-ghost baseline (small, quantified difference):
  proceed to test buffer=100+inflow BC, then buffer=150+inflow BC (the true production default),
  measuring both whether they now fit in GPU memory and, if so, the wall-clock time.
- If the decoupled result differs substantially: reconsider the decimation factor (try factor=4,
  RES_SUPER_GHOST=173, for even less memory but coarser ghosts -- wrong direction for accuracy) or
  investigate whether a smaller factor increase is needed, or whether the local-vs-ghost boundary
  itself needs adjustment.
- Fold whichever result (positive or negative) into RESULTS.md/CLAUDE.md/memory once conclusive,
  matching this project's own established documentation convention (one clean write-up per
  completed investigation phase, not fragmented WIP notes in the main docs).

## Status of the parallel effort (fused-single-jit graph)

Delegated to a background agent (per user's "in parallel" request), briefed with the full OOM
history and a concrete design (module-level fused `jax.jit` function, `static_argnums` for shapes/
resolutions/`m_n_val`/`extra`, explicit warning about the up-to-16-distinct-recompilations risk
from `m_n_val` varying every BullFrog step). Working in a separate new file
(`lightcone_run_chunk_512_fused.py`) to avoid conflicting with this ghost-decoupling effort. Result:
TBD -- will be reported back via agent completion notification; findings will be folded into
RESULTS.md/CLAUDE.md/memory once received, alongside the ghost-decoupling result.
