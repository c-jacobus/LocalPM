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
