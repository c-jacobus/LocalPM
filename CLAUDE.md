# HYP-PM

Local hyperbolic (damped-wave) gravity solver on DISCO-DJ, used as the forward model for chunked,
non-periodic field-level inference (lightcone MAP/HMC).

**This file is the condensed rule set (consolidated 2026-10-01).** The full previous version is kept verbatim at
`documentation/archive/CLAUDE_full_2026-10-01.md` (3,589 lines): every session narrative, number and derivation
that used to live here is there, or in the topic results files indexed by **`documentation/INDEX.md`**. Bare
doc names below (e.g. `PHASE_RESULTS.md`, `LADDER_RESULTS.md`) refer to files in `documentation/`; closed
lines are merged into `documentation/archive/`. Retired scripts are in `archive/investigations/` (see
`archive/MANIFEST_2026-10-01.tsv` for every move).

---

# READ FIRST -- the amplitude-miscalibration failure, and why a whole test chain could not see it

**A `37.8x` error in the initial-condition amplitude silently invalidated every accuracy claim in
the chunked field-level-inference track, across many sessions, and NOTHING in an extensive,
carefully-built diagnostic suite flagged it.** It was found only when a user looked at a picture
and said the structure looked wrong. This section exists so the next instance catches it in
minutes, not sessions.

## The bug

`investigations/chunk_infer_parallel.py` normalised its truth field with

    dL_true = dL_true * (0.05 / std(dL_true))

and every chunked-MAP script written afterwards copied the line. The cached Quijote unit-growth
`delta_L` has `std = 1.8879` at RES=512, so this divided the universe by `37.8x`. The resulting
mock evolves to `sigma(delta) = 0.058` at z=0 with skewness `+0.21` and `max delta = +0.30` -- a
LINEAR universe. At the true amplitude the same slice gives `sigma(delta) = 7.30`, skewness
`+69.3`, `max delta = +1594`, `1.6%` of cells above `delta = 10`.

## Why every diagnostic missed it -- the reasoning chain, because the mechanism generalises

This is the part worth internalising. The failure was not that the checks were sloppy; it is that
**the entire check suite was built out of RATIOS, and a ratio cannot see a scale error.**

1. **Every acceptance statistic was dimensionless.** `r(k)`, `eta(k)`, `P_ratio`, `T(k)`,
   `1-r` -- all ratios or correlations between a model and a mock. Multiply the input field by any
   constant and, to the extent the dynamics is linear, every one of them is unchanged. The suite
   had no absolute, dimensional quantity anywhere in it.
2. **The mock was self-consistent.** Data was generated with the SAME forward model being fitted,
   so "the truth is a stationary point of the noiseless loss" holds by construction at ANY
   amplitude. `chi^2` therefore could not reveal a wrong amplitude even in principle.
3. **The noise was defined relative to the data** (`sigma = NOISE_FRAC * std(data)`), so the
   signal-to-noise was amplitude-invariant too. This is why the Wiener bound -- the one statistic
   whose entire job is to say whether the data contains the information -- reported `r_W = 1.0000`
   in every single run at every amplitude. **A `r_W` computed from the same miscalibrated mock
   validates the mock against itself.**
4. **The failure mode looked exactly like success.** A near-linear forward model is genuinely easy
   to invert, so the pipeline really was working -- on the wrong problem. `eta = 0.9987`,
   `r(k) >= 0.9988` across a band deliberately pushed past the validated one. Results that are
   "suspiciously good" are the signature, and they were instead read as the architecture being
   sound.
5. **The visual check was deflected by a TRUE statement.** The default animation showed
   `delta_L`, which is Gaussian by construction and smooth at any band. So "no nonlinear structure
   visible" had a ready, correct-sounding explanation -- and when a user raised it, the first two
   responses (band limit; matplotlib resampling a `512^2` array into a 500-pixel axes) were also
   both true, and both not the cause. **A true explanation is not the same as the correct one; when
   an observation has an easy explanation, check the hard one anyway.**
6. **The value was inherited, never re-derived.** `0.05` was copied forward through six scripts.
   Nobody asked what it meant physically, because it never appeared in an equation -- only in a
   normalisation.

## The standing rule this produces

**Every inference or accuracy claim must be preceded by at least one ABSOLUTE, DIMENSIONAL check
of the field against a known physical value -- never a ratio, and never computed from the same
mock it is validating.** Ratios validate self-consistency; only an absolute number validates
calibration. Concretely, print and assert, at startup, before any iteration:

* `sigma_8` of the linear field (should be the cosmology's own, `0.834` for Quijote), and
  `std(delta_L)` at the grid scale against linear theory for that `dx`;
* `sigma(delta)`, skewness and `max(delta)` of the EVOLVED field -- a z=0 density at
  `dx ~ 2 Mpc/h` must be strongly non-Gaussian (skewness of order tens, `max delta` in the
  hundreds-to-thousands, a per-cent-level fraction of cells above `delta = 10`). A z=0 field with
  `skewness ~ 0.2` is not a z=0 field.

`investigations/chunk_infer_parallel.py` (and the archived `chunk_infer_{globalpsi,anneal}.py`) take the IC amplitude from
`CI_/CG_/CA_SIGMA_IC` (default `0` = the field's own true amplitude) and print it at startup, so a
run cannot be silently linear again. **That print is a mitigation, not the rule** -- the rule is
the absolute check above, and it applies to any future mock, not just this one.

### The checks are built and gated -- and the first version of them CRIED WOLF, which matters

`hyppm/calibration.py` + `tests/test_w_amplitude_calibration.py` (7 tests) implement the rule.
Writing them surfaced a second-order trap worth stating, because it is the mechanism by which a
correct check becomes a useless one: **a check that fires on good data gets ignored, which is
exactly how the original bug survived a suite that was nominally watching for it.** The first
version flagged a perfectly correct `RES=64` field. Three fixes, each removing a confound
EXACTLY rather than by loosening a tolerance:

* **Compare `sigma_8` against this grid's own BAND-LIMITED prediction, not the cosmology's full
  number.** `sigma_8` is defined at `R = 8 Mpc/h`; a `dx = 15.6` grid genuinely lacks power that
  contributes to it, so a correct field reads `0.848` at `RES=64` and `0.982` at `RES=512`
  against the full value -- a real deficit, not a miscalibration. Against
  `calibration.expected_sigma_R(p_target_grid, ...)` the same fields read `1.016 / 1.011 / 1.010`
  at `RES=64/256/512`, and the historical bug reads `0.051`. Resolution-independent by
  construction.
* **The band-amplitude tolerance must be mode-count aware.** `sigma_8` is one number dominated by
  `k <~ 0.2` and is blind to a high-k amplitude error, so `calibration.report_band_amplitude`
  checks `P_field/P_target` per k-band -- but the lowest bin has `~150` modes, where the expected
  cosmic-variance scatter is `8-12%`, so a flat `10%` tolerance flags it every time. Tolerance is
  `max(tol, 3 sqrt(2/N_modes))`.
* **A skewness floor must come from the COSMOLOGY, never from the field under test.** This is the
  load-bearing one and the easy mistake: scaling the floor off `std(delta_L)` rescales the
  threshold along with the bug and catches nothing. `calibration.floor_from_target` takes it from
  `build_p_target_grid(res, boxsize)` -- a pure function of grid and cosmology, untouched by the
  field -- as `0.2 * (34/7) * sigma_lin_cell`. Measured on all four available points:
  `RES=512` correct `+69.3` vs floor `1.83` (passes); `RES=512` bugged `+0.21` vs `1.83` (fails);
  `RES=64` correct `+1.52` vs floor `0.81` (passes, the tight end); `RES=64` rescaled `+0.10`
  (fails). A fixed `min_skew = 2` catches the bug but false-positives at `RES=64`; a
  field-derived floor never false-positives and never catches anything.

**Three operational rules the wiring cost four crashed production launches to learn** (full
sequence in PHASE_RESULTS.md sec 21.3):

1. **Do not run GPU work of any kind, tests included, while a production arm is on the node** -- a
   `pytest` run on gates U/V grabbed GPU 0 and killed an arm at iteration 7.
2. **Never hand a `jnp` array to a numpy/host-side diagnostic.** It silently leaves a SECOND
   full-size copy resident on device. Measured with a `jax.live_arrays()` probe: device bytes went
   `cuda:0 = 1.00 -> 2.00 GiB` across the two calibration calls at RES=512. Fix: run the checks on
   the host array BEFORE `jnp.asarray` transfers it (`_d_host = _d * scale`; check; then
   transfer), and `onp.asarray(...)` anything already on device. "It's a numpy function, so it's
   host-side" is NOT sufficient -- what matters is what you pass it.
   **Scope, stated honestly: this wasted 1.00 GiB is real and worth fixing, but it did NOT cause
   the `rc_control` OOMs it was found while chasing.** A probe with every added diagnostic
   disabled (`CA_CALIB=0`, no target-P(k) load, no checks) fails identically. See the open item in
   PHASE_RESULTS.md sec 21.3 -- do not cite this rule as that bug's explanation.
3. **A startup diagnostic must not allocate on the accelerator at all.**
   `build_p_target_grid` is a pure function of `(res, boxsize, cosmology)` but computes on device,
   so it is now cached to `p_target_{RES}_{BOX}.npy` and loaded with numpy (generate once with
   `JAX_PLATFORMS=cpu`). Keep this on structural grounds -- but note it did NOT fix the OOM; rule
   2 was the actual cause, and `build_p_target_grid` was a wrong first diagnosis that happened to
   match the failing allocation's size.

**Method note**: two plausible, size-matching hypotheses were both wrong, each costing a three-hour
relaunch. A ten-line `jax.live_arrays()` probe found the cause on the first try in two minutes.
**When a memory diagnosis is a guess, measure liveness directly before spending a production
launch on it.**

**Honest scope on the evolved-field check**: against a UNIFORM rescale its discriminating power
comes entirely from the floor being cosmology-derived, because a rescaled IC produces a genuinely
self-consistent weakly-nonlinear field whose REDUCED skewness `S_3 = skew/sigma` is correct
(`3.07` at `RES=64` true amplitude, `3.58` for the rescaled mock -- tree-level PT says `S_3` is
amplitude-independent, and it is). `sigma_8` remains the primary gate; the skewness check is a
second, independent line that also catches "the dynamics never ran".

### A real, smaller calibration defect the band check then found immediately

Turned on the truth field, `report_band_amplitude` flagged `P_field/P_target = 0.892` at
`k = 0.516` at `RES=512`, where `sigma_8` reads `1.010`. Root cause, confirmed not guessed:
`chunk_infer_parallel.py` builds `delta_L` as a **2-point central-difference divergence** of
Quijote's `disp_IC`, whose Fourier symbol is `sinc(k dx)`, not `ik`. Computing that symbol's
exact 3D shell average and dividing it out leaves a ratio FLAT at `1.09-1.10` from `k = 0.32` to
`k = 1.51` -- a factor of 5 in `k` over which the deficit itself runs `0.92 -> 0.16`. The symbol
explains the entire `k`-dependence; the residual constant is the field's own `~4.5%` amplitude
offset. (A CIC window fits the numbers roughly too and was the first reading -- it is wrong:
nothing is scattered in that code path.)

**Impact, stated plainly**: at `k <= 0.3` the deficit is at or under a few per cent, so the
`k_max = 0.3` runs are unaffected. At `k = 0.6` -- `k_final` for the nonlinear config -- the truth
field carries `0.81` in power, i.e. `~10%` in amplitude, LESS than the whitened prior assumes it
has. That is a genuine prior/truth mismatch of exactly the "prior arbitrage" class this file
already has a standing rule about, though two orders of magnitude smaller than the `37.8x` bug.
The fix is built and verified but not defaulted: `chunk_infer_parallel.py` takes
`CI_DIV=spectral` (`ik . psi`, cached under its own key `dL_true_{RES}_spectral.npy`, Nyquist
planes zeroed since the symbol is ambiguous there for a real field). On a synthetic Zel'dovich
field with a known `delta` it recovers it to `1.000000` in power at every k and `2.7e-15` in real
space, while the FD path reproduces the measured deficit. Default stays `fd` ONLY because
flipping it invalidates the cache under two running arms. **Use `CI_DIV=spectral` for any new
accuracy claim at `k >= 0.6`.**

## A SECOND failure mode, same session: reinventing instead of reading the record

**The amplitude bug above cost many sessions. The pattern below cost most of one, and it is the
same disease in a different organ: acting before reading what this project had already
established.** Recorded at the user's instruction, after they observed the volume of oversights.

Every item is something the repository ALREADY ANSWERED, in a file whose name says so:

1. **Built the wrong anneal.** Asked for "the anneal", I built discrete `N_P` rungs
   (`1 -> 2 -> 4 -> 8`). LADDER_RESULTS.md sec 7 defines the CONTINUOUS homotopy -- append a step
   at zero length and grow it while the others shrink -- and sec 4 had already MEASURED why the
   discrete version is worse (a discontinuous model change re-settles the optimizer into a worse
   basin). `smooth_step_schedule.py` (now `hyppm/inference/`) was sitting in `investigations/`, built and validated.
2. **Used the wrong taper.** I wrote a linear `15%` taper. The reference uses
   `smoothstep_taper(kmag, k_max, width=6.0)` -- a smoothstep over a FACTOR of 6 in `k`,
   log-centred -- and the record explicitly calls a narrow/hard taper "strictly worse" and names
   `6.0` as "the amendment that fixed the ringing."
3. **Missed the band-opening phase entirely, and then mis-analysed the consequence.** The
   reference's `tslavedfull` holds `s = N_max` and KEEPS OPENING the band from `k_Nyq/4` out to
   the axis Nyquist, because once `s = N_max` the model is exact (`T = 1`) and the `k_Nyq/4` cap
   -- which came from the transfer calibration -- no longer binds. Not knowing this, I concluded
   `k = 0.6` needed `RES=512` and a 64-chunk tiling at "~13 h". **Wrong: `k = 0.6` is reachable
   at `RES=256`, and opening the band costs ZERO compiles** because the filter is applied to the
   assembled residual outside `run_chunk` -- it is data, not a trace constant.
4. **Accepted a compile cost that was 8x larger than necessary.** I documented "12 stops x 8
   chunks x 2 = 192 compiles" as a property of the method. It is not: the per-chunk bounds enter
   `run_chunk` ONLY through `fine_range_to_coarse_idx`, which builds gather INDICES -- data, not
   shapes. Hoisting that out (`chunked.build_ghost_idx`, `run_chunk(ghost_idx=)`) makes one
   compiled function serve every chunk: `24` compiles, verified bit-identical
   (`0.00e+00`) and gated (`tests/test_v_run_chunk_jit.py::test_v4`).
5. **Reported "jarring transitions" as a property of the homotopy.** They were an artifact of MY
   quantization: 12 stops made `k_max` jump `64%` in one step. A continuous anneal has no such
   transitions by construction; and much of the apparent "recovery" was a MEASUREMENT artifact --
   widening the band starts scoring modes that were never fitted, so `r` drops without the fit
   getting worse.
6. **Left the `37.8x` amplitude bug live in `chunk_infer_openbc.py`.** The READ FIRST section
   above was written THIS session, and the very next harness opened still carried
   `_d * (0.05 / onp.std(_d))`. Writing the warning is not the same as applying it.

**The standing rule this produces, and it is not about physics:** before building any machinery
whose name matches something in this repository -- an anneal, a ladder, a taper, a schedule --
**find the existing implementation and read it first.** `LADDER_RESULTS.md`, `PHASE_RESULTS.md`,
`HEFT_RESULTS.md` and their siblings exist precisely so that the calibrations (`k_max(s)` tracking
the measured `T ~ 0.99` boundary), the parameter values (`width = 6.0`, `RAMP_FRAC = 0.60`,
`N_BAND_STOPS = 24`) and the negative results do not have to be rediscovered. Re-deriving them by
guess produces something that LOOKS like the established method, runs for hours, and answers a
different question. Matching an existing implementation is not optional politeness to the record;
it is the difference between a comparison and a coincidence.

**Corollary on cost claims**: I twice reported a performance figure as a property of the problem
when it was a property of my implementation (the `8x` compile multiplier; a projected `13 h`
runtime that rested on both that multiplier and on missing the free band-opening). **Before
quoting a cost as intrinsic, check whether the expensive thing is actually load-bearing.**

## A THIRD time (2026-10-04/05): ANY field-level MAP must use the runbook's method -- not a rebuild

**The established field-level MAP is `LIGHTCONE_MAP_RUNBOOK.md` section 1, implemented in
`investigations/lightcone_map_sharded.py`. It applies to EVERY field-level MAP in this repo -- a snapshot cube, a
sub-volume footprint, a periodic box -- not only to lightcones.** An agent asked for "our MAP" on the Abacus LRG
cube (`investigations/abacus_lrg_cube_map.py`) built a new harness from `heft_hmc_open.py` and the OLD freeze notes
(HALO_SURROGATE_RESULTS secs 54-61), never opened the runbook, and failed three times in one session; each failure
was found by the user looking at a picture. The method it left out, every item a CODE DEFAULT in the driver:

* **Draw-centred prior `0.5 |x - xi|^2`** (`LA_PRIOR=cr`, sec 1.5), with the freeze OFF. A zero-centred prior pulls
  every mode the data do not hold to ZERO; with held draws above a cut it produces exactly the unphysical field
  measured on the failed run: whitened IC power 0.27 / 0.09 of the prior at k = 0.2-0.38 inside the footprint and
  0.02 OUTSIDE it below the cut, full-power noise above it, IC kurtosis +1.1.
* **Mode-wise pCN kicks of xi at every stop** (sec 1.6), the iterate kicked by `g_k = 1/(1 + F_k)` inside the
  footprint and fully outside, so unconstrained modes vary.
* **Wiener constrained-realisation start; a MEASURED finite-difference shell Fisher as the preconditioner, refreshed
  at 30% / 60% with its robustness rules (sec 1.3); the tblur schedule (sec 1.1); cap = band = 0.4 at
  n_bar = 3e-4 (sec 1.2).**
* **The runbook's health checks, gated before any figure** (realisation IC kurtosis within +-0.02, A ~ 1 outside the
  footprint, A 0.8-1.0 and r rising inside). r(k) against the truth CANNOT see this failure -- it is a ratio,
  the same blindness as the 37.8x bug above.

Do not invent replacements when a run misbehaves ("release modes at zero", a re-tuned freeze): each invention in
that session reintroduced a pathology the runbook had already fixed. `hyppm_freeze_unconstrained_modes` in the
auto-memory is HISTORY; the runbook supersedes it.

## What it invalidated, so the record is not misread

Everything ACCURACY-related in `PHASE_RESULTS.md`/`SUMMARY.md` secs 18-19 was measured on the
weakened mock: the `eta` gate passes at RES=256/384/512, `r(k) >= 0.9988` to `k = 0.575`, the
chunk-size accuracy table, and all three anneal-vs-control comparisons. The anneal conclusion is
specifically withdrawn -- the anneal exists to navigate the nonlinear transition, and it was tested
where there was none. Everything COST-related is unaffected, because none of it depends on the
field amplitude: the `lax.scan` step-loop memory fix, the `jax.jit` traceability fix and its
`61x` gradient speedup, the buffer-overhead/chunk-size model, and every memory sweep.


---

## Current architecture and production paths (one paragraph each; details in the linked docs)

- **Gravity: `driver.run_no_split`** (no force split, `cs=c`, hyperbolic relaxation sourced by the CIC density).
  Momentum-exact; matches its matched-operator elliptic reference to `1-r ~ 2e-7`. `apply_correction=True`
  (refit composite ratio, `kernelsplit.refit_composite_ratio`) is recommended for accuracy-sensitive work; the
  default stays `False` because many baselines compare against the uncorrected output. `field_subcycle` hoists the
  zero-mode projection and uses `unroll=8` (unconditional, bit-identical). Validated ONLY as an elliptic
  relaxation scheme (relaxed regime, N_P small) -- the retarded-gravity / Phi-dot thread is CLOSED; do not revisit.
  History: `RESULTS.md`, `SUMMARY.md`; full account in the archived CLAUDE.md.
- **Split multigrid gravity** (`hyppm/gravity/split/`, `hyppm/mg.py`): exact force used by the lightcone mosaic.
  `GRAVITY_SPLIT_SOLVER.md` (frozen spec) / `GRAVITY_SPLIT_RESULTS.md`.
- **Chunked open-boundary forward + gradient: `hyppm.chunked.run_chunk`** -- the single HMC-ready entry point
  (open BC, 2LPT ghosts, particle-inflow BC, ghost-mesh decoupling, `jax.checkpoint`), `jax.jit`-traceable when
  given a pre-resolved `schedule=`. Prefer fewer, bigger chunks (`res_core ~200-256`); keep `res_ghost <= 432-576`
  via `ghost_factor`.
- **Lightcone-native MAP / HMC on the sharded mosaic -- READ `LIGHTCONE_MAP_RUNBOOK.md` (repo root) FIRST.**
  `investigations/lightcone_map_sharded.py`; launch via `slurm/lc_chain.sh` / `lc_map_chunk_{1,4}node.sbatch`,
  DESI runs via `lc_{map,hmc}_desi_*node.sbatch`. Health checks every run must show: realisation kurtosis ~0,
  A outside the footprint ~1, sigma_8 at startup within ~0.1%.
- **Snapshot (flat-sky) MAP with the production halo model**: `documentation/SNAPSHOT_HALO_MAP.md` (runtime overrides
  `hyppm/lightcone/snapshot_overrides.py`, entry `investigations/snapshot_halo_map.py`, gates `snapshot_halo_tests.py`);
  calibrate the tracer with the MONOTONE hod fit and gate it at the target's most massive objects (runbook sec 7b).
- **FFT-free IC + 2LPT** (`hyppm/ic/`, gates `tests/gates/`, ledger `results/ic_gates.json`):
  `FFT_FREE_IC_LPT.md` (plan) / `FFT_FREE_IC_RESULTS.md`. 1LPT + BullFrog is NOT enough (G0) -- 2LPT required.
  Read the results file's "Status at a glance" before touching this code.
- **Collapse tracer / halo surrogate** (`hyppm/tracer/halo_surrogate.py`, `hyppm/tracer/hs_collapse_anneal.py`,
  `hyppm/tracer/hs_multiscale_lik.py`): `LAGRANGIAN_HALO_SURROGATE_v3.md` / `HALO_SURROGATE_RESULTS.md`; HMC warm-up defaults in
  `MULTISCALE_RESULTS.md` sec 8.
- **Tree runtime, wavelet noise parameters, graded lightcone (IN PROGRESS since 2026-11-20): `documentation/DIFFPM_DESIGN.md` section 14**
  (plan, gate table with expected values, user decisions), 14.1 (results as built) and 14.2 (the proposed nested-tier-box harness). Built
  and gated so far, all OPT-IN, no default changed: `LH_TRANSPORT=mpi` (MPI ranks under the existing frames; no jax.distributed),
  `LH_PAINT_LOCAL=1` (a tile paints all its particles and keeps its core cells; fold = crop), `LH_LR_FRAME=1` (long-range source on a
  coarse frame with neighbour exchange) -- together 20.7 / 21.0 -> 12.0 / 15.5 s per tile on the 25-rank C = 512 layer; `HYPPM_IC_IR=1|2`
  (+ `HYPPM_IC_IR_KS`, `HYPPM_IC_IR_EXT`: the IR level, pinned `ic_ir`), the coif3 wavelet transform and parameter layer
  (`hyppm/ic/wavelet.py`, `wavelet_params.py`). Read section 14 before touching the multi-GPU path. **Two gate rules learned there:
  (1) never gate something that uses buffer particles' lines of sight on the periodic lightcone plane with an interior observer (the
  wrap seam flips the LOS: a fake 14% difference) -- use `SNAPSHOT=1`; (2) gate every change of this kind against a reference that takes
  the OTHER code path (two bugs in the fold removal were invisible to same-path comparisons).**
  **Nested tier boxes are the CHOSEN harness structure (user, 2026-11-22: "Continue with the nested boxes") and exist as one model:
  `hyppm/lightcone/nested.py` `Nested([TierSpec, ...])`** (DIFFPM_DESIGN.md 14.3) -- tiers coarse to fine, each the engine on a periodic
  frame in its own settings scope; parameters = the outer tier's noise + each finer tier's wavelet detail coefficients; a finer tier gets
  its noise (`wavelet.synthesize`), its long band (`HYPPM_IC_IR_EXT`: external IR fields from the parent's coarse noise and coarse 2LPT
  source, tapered at its faces) and keeps its box mean; exact gradient (FD-gated at ~1e-6 for 2 and 3 tiers); runs in one process or on
  MPI ranks (`grid=`, `LH_DIST=1 LH_TRANSPORT=mpi`). A tier's output is valid on its box minus an APRON (`Nested.masks`); with the
  nested default IR configuration `ir_lev=1, ks=0.05` (IR lattice 8 dx, since 2026-11-22) the gated aprons are 150 Mpc/h at the 512 tier for matter,
  200 for redshift-space tracers, 250 at the 256 tier (16 dx lattice: ~300 / ~400). Keep the 12-cell taper (6 cells is worse everywhere). Do not rebuild hollow-shell / non-periodic tier machinery. **Small zooms (2026-11-22/23, DIFFPM_DESIGN.md 19): a nested periodic child is UNCORRELATED within ~12 coarse cells of its faces (94 Mpc/h at the 512 tier) at any size; the seamless zoom is BUILT opt-in as an active subset of the fine mosaic on the parent's box (`LH_ZOOM`, `LH_ZOOM_RING`): exact (run-to-run floor) beyond the 31 Mpc/h buffer, exact gradient; its IC still runs on every tile (19.2: take the outside tiles' coarse contributions from the parent next).**
  **Tracer window rule (2026-11-22, DIFFPM_DESIGN.md 14.4-14.5; the standard mosaic, not only nested): a tile deposits on its periodic C + 2 B
  window, so a tracer particle whose redshift-space position leaves it (> B = 16 cells past the core: displacement + RSD + FoG) used to be WRAPPED
  to the tile's far side -- phantom clumps with no matter counterpart, ~1e-5 of the tracer mass, invisible to k-resolved gates.
  `LH_PAINT_NOWRAP=1` is the DEFAULT for new runs (user: "Make NOWRAP default and pin it"; pinned `paint_nowrap`, older runs keep the wrap):
  such a particle is not painted. `LH_PAINT_EXT=1` (opt-in, pinned `paint_ext`; HEFT potential FoG, open tile) deposits the tracer on the
  ghost-extended window L + 2 G and is the exact cure: tilings 8^3 / 4^3 / 2^3 of one box agree with 0 clumps, 0 unpainted mass, the tracer's
  seam error = the matter's; gradient FD 9e-9 / 2.4e-6; block and slab frames on 2 MPI ranks = one process (1.7e-5 / 6e-4). When a tracer field
  differs in a few cells while the matter agrees, look for the window before anything else. Gate: `investigations/gate_paint_window_tilings.py`.
  On a 40 GiB card use `Nested(park=True)` (each tier's planner assumes it has the device alone).**
  **The graded lightcone "onion" (2026-11-23, DIFFPM_DESIGN.md sec 20; `investigations/onion_forward.py`, `plot_onion.py`, `onion_seam_k.py`):
  forward-only stream of nested tiers, one tier at a time, hand-over on disk (`state_tier{i}.npz`, `ON_START` / `ON_LOAD_STATE`: one tier per
  process). Rules it produced: (1) nests of >= 3 tiers MUST chain the long band (`NESTED_CHAIN=1`, default: child = parent's external fields +
  (S_child - S_parent) T * parent noise; the old glue dropped modes longer than the parent's box -- a grandchild uniformly off by the parent
  box's mean overdensity); (2) `HYPPM_IC_IR_KS` is the split scale AT THE 512 TIER -- the engine scales it with dx, so use the SAME value
  (0.05, `ir_lev=1`) at every tier; passing a per-tier physical value put the 2048 tier's split at its IR lattice's Nyquist (wrong field);
  (2b) the two long-band POTENTIALS have their box means removed before the face taper (`NESTED_DEMEAN_PHI=1`, default): with super-box
  modes the constant is large and phi x grad(taper) threw face particles tens of Mpc/h (the onion's 2048 tier was wrong in its outer two tile
  layers; the pilot and the FD gradient gate could not see it -- ALWAYS run the child-vs-parent seam profile of `onion_forward.py` on a new
  nest); (3) very large boxes in one process need `LH_FWD_LEAN=1`, `LH_IC_PARK=0`, `LH_ACTIVE_R` and host-side noise / synthesis; (4) the 256 tier's
  separate BAO level does not fit any GPU at 2560^3 (W-grid fields: 42.6 GiB per device) -- that run used `HYPPM_IC_LEVELS=2` at the root (open
  engineering: host-resident / per-output W-grid fields).** **Production layout and forward cost (2026-11-26, DIFFPM_DESIGN.md 20.2-20.4):**
  `ON_LAYOUT=graded` (512 / 1024 tiers right-sized to 1280^3, gated; the 2048 tier keeps 1536^3 -- 1280^3 fails its gate, 1408 / 1792 OOM the IC
  coarse stage), `LH_LP_COARSE=2` (coarse long-range source; the onion's default, gated to 1e-4 in P; not a global default, not pinned), on 80 GB
  cards `LH_ALLOC=bfc` (the platform allocator was the whole harness overhead) + `LH_FWD_ICW_CACHE_GIB` 30 (45 at the root); one tier per process
  (`ON_STOP_AFTER`). Nested light cone 0.139 GPU-h, uniform 512 0.269 GPU-h vs DISCO-DJ 0.462 (real run). Timing protocol: >= 2 jobs on different
  nodes, three passes, median (`slurm/onion_bench_protocol.sbatch`) -- a single batch record has been 26% off. **Next harness = DIFFPM_DESIGN.md sec 21**
  (light-cone octree of equal blocks, seamless-zoom refinement, block-owned noise, IC recomputed in the backward, Morton cost-weighted placement); its
  step 1 `hyppm/ic/block_noise.py` is gated (forward + gradient) and `ON_BLOCK_NOISE=1` puts the onion's root on it: host peak 198 -> 133 GiB, root pass
  with ICs -39%. An IC server on separate GPUs does NOT relieve device memory (sec 20.6). **Every tier's noise on demand (2026-11-27/28, sec 21.1, `ON_BLOCK_NOISE=1`):** finer tiers are `block_noise.ComposedNoise`
  (coif3 synthesis of the parent's provider + block-owned details), each block made ONCE on an owner GPU and kept (a per-GPU LRU regenerated each
  block ~30x: the engine deals a 2 x 2 group of tiles, one per GPU, so a GPU's consecutive tiles never overlap); gated bit-identical, onion pilot
  1e-14 vs the host path. Tiers 1 / 2 faster than the host array (tile pass 18.7 -> 13.5 / 27.2 -> 20.1 s); the 2048 tier needs the owned store in
  pinned host (`ON_BLOCK_OWNER_GIB=0`: on the GPU the BFC pool cannot place its 22 GiB IC temporary). **The C = 512 tile, 2026-11-28 (sec 21.2):
  `LH_CT_GPU=1` (default: a cotangent on GPU 0 is cut there) + BFC cap 0.755 (the resident layout) -> 2.17 / 3.85 s fwd / grad without ICs (was
  2.38 / 4.86), 3.50 / 5.69 with (was 3.87 / 6.53); profile a GPU job with `BENCH_NSYS=1` + `nsys --capture-range=cudaProfilerApi` before guessing.** R = 5 Gpc/h uniform 512 light cone fwd + grad 1.066 -> 0.675 GPU-h (forward 0.269);
  the graded light cone WITH ICs on on-demand noise 0.436 GPU-h (host-array noise 0.621; sec 21.3). `LH_BK_COARSE=1` (coarse B_k deposit) is
  BUILT, gated (P 5e-5, FD gradient = default), OPT-IN: only -3% forward. Block noise runs on MPI ranks (`LocalView` + `BlockGrad.owned`, gated = the
  array path, sec 21.4). Zoom with IC on zoom + ring only (`LH_ZOOM_ICEXT`): exact with exact outside sums (gate fixed: pass-2 sums need the COMPLETE
  pass-1 sum first); from the parent, pass 1 is exact but the prolonged pass-2 2LPT source is 1.75e-3 off -- not usable yet (sec 21.5).
- **Zoom suite vs multi-resolution N-body codes (2026-11-24, CODE_AUDIT_2026-11-02.md addendum of that date; `investigations/zoom_suite.py`,
  `plot_zoom_suite.py`, `results/zoom_suite.json`, `code-comp/zoom_suite_accuracy_cost.png`):** Quijote fiducial #0 with its own phases, truth =
  its Gadget-III 512^3 snapshot, zoom = the central 500 Mpc/h cube; ours = `Nested([256 tier, 512 tier], snapshot=1.0)` (new option; gradient
  FD-gated with `NG_SNAPSHOT=1.0`) from the WHITENED true phases; Gadget-4 (TreePM, two masses) and RAMSES (AMR) from the same 2LPT state.
  Result: nested = our all-fine run in the science region; with the 2x mesh, power within ~1% to k 0.5 and Gadget-level phases in 3.9 s forward /
  5.4 s gradient on 4 GPUs vs 4484 s (Gadget-4, 80 cores) and 1015 s (RAMSES, 40 cores); above k 0.5 the tree / AMR codes win; our apron wastes
  78-87% of a 500 Mpc/h zoom. **Gadget-4 and RAMSES are CPU codes (no GPU builds): say so in any speed claim. The mosaic's output field is painted
  with TSC -- divide one sinc per axis before comparing with a CIC field (the suite's first numbers were -2 / -5 / -11% too low in power).**
- **RSD multi-chunk anneal** (`chunk_infer_rsd_smooth.py`): `PHASE_RESULTS.md` sec 27, rerun record
  `REPRODUCE_RSD_CHUNK_ANNEAL.md`; two cold starts converge to the same posterior (sec 29). Windowed HMC must use the
  NON-periodic geometry (footprint cube + open chunk + padded super-box, sec 32), never a half-masked periodic box.
- **Fluid species (PROTOTYPE since 2026-11-21, opt-in, periodic box only): `hyppm/fluid/`, `documentation/FLUID_RESULTS.md`.** A
  pressureless Eulerian fluid on the static mesh inside BullFrog's DKD step, sharing the particles' potential; stage 2 adds
  temperature / pressure. Default advection = second-order `muscl` (minmod, kinetic flux on limited face states); never the
  first-order face-velocity fluxes (they bias large-scale power by ~6%, non-converging). OPEN: a ~1.5% large-scale amplitude
  deficit of the fluid that is not time stepping / limiter / Galilean / IC (FLUID_RESULTS sec 6). Stage-2 recommendation (sec 7):
  PM-hydro particles first, then grid HLLC, SPH on the P3M list only if the observable needs resolved halo gas. **Option D (PM hydro,
  `hyppm/fluid/pmhydro.py`) was BUILT and tested against DiffHydro (arXiv:2512.13403) on Sod / Sedov (sec 8): energy-exact,
  cold limit = N-body, gradients cheaper than DiffHydro's, but NOT competitive at shock fronts (Sod 2-5x worse; Sedov does not
  converge: shell / lattice instability).** For shocked hot gas use a Godunov grid (option A + HLLC). Its design lessons: a
  staggered (MAC) mesh (a collocated central gradient rings), and adiabatic work PER PARTICLE (a per-cell rate drives cold
  particles to u < 0). **Then BUILT the Godunov grid (`hyppm/fluid/godunov.py`, split MUSCL-Hancock + HLLC + dual energy,
  `sweep_lean`) and its D-time coupling to the DM (`hyppm/fluid/cosmo_gas.py`, sec 9): DiffHydro-equal shock accuracy at 12-15x
  its speed, gradients verified (float32 van Leer underflow fixed). Cost vs DM alone: gas on the force mesh ~3.8x / 5.4x fwd / grad
  of production DM (over the user's 3x budget); gas on a 2x coarser mesh (`gas_r=2`) ~1.2x / 1.4x (inside), at -1 / -2 / -4% DM
  power at k 0.2 / 0.3 / 0.5 and halved > 1e7 K gas. Open: ~2% low-k gas power bias (grid advection), Jeans test converging
  not passed.** **Since 2026-11-21 evening (secs 10-11): hand-written Pallas sweep kernels (`godunov_pallas`, default on GPU f32; XLA
  hand adjoint `godunov_adj` elsewhere) -> full-resolution gas ~1.9x / 2.4x production DM fwd / grad (inside 3x); coarse gas with
  `gas_src="dmtrace"` halves its DM loss. Field-level vs RAMSES (identical ICs, ext_codes/): with minmod + the 4th-order gradient
  (`pressureless.GRAD_ORDER=4`) DM r = 1.0000 and gas within 1.7% to k 0.5, T within 2%; the "low-k gas bias" is shared by RAMSES
  (grid effect); the earlier cool gas was the 2-point gradient's power loss (gravity, not hydro) -- check the production-force port
  on this benchmark (`investigations/gas_refbench.py`).** **Stochastic thermal feedback (SN + AGN, `hyppm/fluid/feedback.py`, sec 12):
  EAGLE-style fixed-dT events, frozen draws, modes stochastic / soft (DEBIASED by its mean over u) / mean; star formation from the EPS
  conditional collapsed fraction (a density threshold fails at Mpc cells), calibrated to Madau & Dickinson (per spacing). Without
  radiative cooling the EAGLE couplings overheat everything (97% of gas > 1e5 K): use effective eps_SN ~0.03-0.1, eps_rf ~0.0015-0.015
  (matter P -1..-5% at k 0.5); calibration target is an open user decision.** ****Opt-in sub-grid physics (2026-11-21, FLUID_RESULTS sec 14; all `FeedbackParams` fields, default OFF):** radiative cooling + UVB (`hyppm/fluid/cooling.py`: KWH96 equilibrium table, implicit sub-stepped bisection + IFT Newton -> exact gradients, Jeans pressure floor, reionization heat), a momentum-conserving kinetic channel (`eps_kin`, `sn_kin_frac`), excursion-set bubbles and convolution RT (`hyppm/fluid/reionization.py`: FFT-free Gaussian pyramid, kernel fitted to the measured level responses, photon budget exact). Gates `investigations/gas_subgrid_gates.py`. vs CAMELS TNG: cooling + thermal + kinetic gives S(k) 0.960 / 0.936 at k 2 / 4 (TNG 0.941 / 0.865); pressure stays low; RT / bubbles FAIL their absolute checks (reionization at z ~ 2.5, low-z Gamma 50x high: calibration open). Float32: photon rates in 1e50 / s, host-side prefactors (overflow / underflow otherwise). **TNG / CAMELS calibration (FLUID_RESULTS sec 15):** parameter mapping table there; BH accretion follows TOTAL matter in seeded haloes (`agn_switch`, `rho_tot`, `host_log10_mass`), never a gas-density threshold (winds keep gas below it); TNG's nominal AGN efficiencies do NOT transfer to a 100 kpc mesh (BHs 10x lighter than TNG's already empty the haloes); stars / BHs / IGM / UVB calibrated within 2x, but no setting matches S(k) AND gas / pressure together (open). **Multi-code + differentiable sub-grid parameters (FLUID_RESULTS sec 16, 2026-11-22):** CAMELS CV_0 of TNG / SIMBA / Astrid share ONE set of ICs (seed 1) -- compare all three at once (`camels_tng_bench.py truth SUITE`, `camels_multisim.py`); they disagree far more than our residuals (S(k=2) 0.79-0.96), so marginalised sub-grid parameters must span that spread. The parameters are TRACED (`inject(theta=)`, `cosmo_gas.run(theta=)`, wrapper `hyppm/fluid/subgrid_model.py`, gate `investigations/gas_grad_gates.py`: AD = FD to 1e-3 .. 1e-6 for every parameter and the IC). For gradients use mode `mean` (stochastic has zero gradient in p) with the MASS-LOADED kinetic wind (in plain mean mode the event energy cancels: wind speed / burstiness have no effect). Traps: never a hard cut in a selection (use `smooth_window`); safe sqrt at zero; once step constants are traced (the step loop is a lax.scan now, 11x faster compile, bit-identical) form large constant ratios on the host in double; the truth 'pressure' must be the mu-free (gamma-1) rho u (`Pu`), never gas x T_mw. Sub-grid parameters do NOT transfer across resolution: fit at the resolution of use (`camels_fit_subgrid.py`, 256^3: ~35 s / iteration). **The hot-gas problem was TIME STEPS (FLUID_RESULTS sec 17):** at dx 0.1 Mpc/h, 24 BullFrog steps leave halo cores uncollapsed (N-body 0.75 of the DM-only power at k 3.4, hot gas 3-5x short); 96 steps give 0.93 and the codes' hot fraction. Use >= 96 steps there (two-level checkpointing in `cosmo_gas.run`, exact). Tested and NOT the fix (kept opt-in): virial heating, halo-scale wind thermalisation, a PGD nuisance, a 2x force mesh. Diagnose gas with `camels_phase_shocks.py` (identical 1-cell smoothing for every code: particle codes leave CIC cells empty in voids). The prior (`subgrid_prior.py`) covers S(k) / gas of TNG + Astrid, misses pressure for all codes and SIMBA almost entirely (model family). Hydro field-level MAP: `investigations/hydro_map.py` (runbook sec 1 method on the hydro forward), `slurm/hydro_map_4gpu.sbatch` (sec 18). **Cost (sec 19): cooling solver 10x (hoisted interpolation, stacked table, 18 bisections, saved root) + a fused Pallas bisection kernel (`cooling_pallas.py`, COOL_PALLAS auto) -> 256^3 x 96 fwd / grad 8.9 / 49.6 s, 48 GiB, a 256^3 x 96 sub-grid fit iteration 47 s; STEP_REMAT is REQUIRED with feedback (92-158 GiB without); cfl 0.8 is not a lever (gas power +5-9% at k >= 4); the remaining gradient cost is the Godunov backward kernels at their bandwidth limit (checkpoint layout, chunk length, block size, BFC: <= 4%). Multi-resolution MAP 128^3 -> 256^3 via `HM_INIT_FROM` (`slurm/hydro_map_multires.sbatch`).** **Sub-grid posteriors at fixed phases (FLUID_RESULTS sec 20): `hydro_theta_hmc.py` (summary | field likelihood, Newton MAP + Fisher, HMC), `slurm/hydro_theta_hmc.sbatch`, `plot_theta_posteriors.py`; `cosmo_gas.SEG_REMAT` (default) packs short step groups into checkpointed segments -- without it a schedule whose pair count changes step to step OOMs at 256^3 (SIMBA 80.8 -> 58.2 GiB); a hydro gradient's memory follows the number of DISTINCT step groups -- for fast winds use the non-decreasing schedule `cosmo_gas.MONO_SCHED` (SIMBA MAP 110 -> 49 GiB, +13% pairs; on in hydro_theta_hmc / new hydro_map runs, not a global default).** Slope limiters are ALLOWED for the fluid species only (user,
  2026-11-21: "limiter allowed for fluid only")** -- the "no limiters" non-negotiable still holds for the mesh / gravity / everything
  else. Comparison of fluid descriptions (grid FV, SPH on the P3M cell list, HPM, meshless, ...): FLUID_RESULTS.md sec 6.
- **Superseded, kept for reference only:** the order-based split (`forcesplit.py` force path, `driver.run`; Gates
  B/C/E are known pre-existing failures) and the range-based split (`kernelsplit.py`, `run_kernelsplit_*`;
  `hyppm/attic/telescoped_long_channel.py`). Closed research lines (smoothed-LPT mesh, moving mesh, tessellation,
  Stencil-PM, halo-collapse dynamics, local prior, HEFT sigma8, ATLAS 1 Gpc chains) are in `documentation/archive/`.

## Non-negotiables

- **Static regular mesh only.** No mesh deformation, metrics, or limiters (exception: slope limiters inside the FLUID species'
  advection, user 2026-11-21). (The smoothed-LPT / moving-mesh
  exploration that was the scoped exception is CLOSED -- `documentation/archive/LPT_MESH.md`, `MOVING_MESH.md`.)
- **Exact momentum conservation needs gradient and Laplacian simultaneously diagonal in one Fourier basis.** Any
  variable-coefficient / position-dependent force construction loses it regardless of deposit/gather pairing.
  Check every new force with `kernelsplit.assert_momentum_conserved` (periodic) before trusting it dynamically; for
  an open chunk use the periodic-limit check (the nonzero mean force of an open chunk is real tidal pull).
- **Compare a new force architecture against OUR production force** (`hyppm.driver` discrete Laplacian + 2nd-order
  gradient), never DISCO-DJ's differently-configured native PM -- mismatched operator pairs disagree on their own.
- **CIC deposition only; never NUFFT.** Local central-difference gradients for the local/residual force, never a
  spectral derivative. Sanctioned FFTs: the one-off warm start (`driver.fft_poisson_solve`) and the range-split
  long channel; not a license for FFTs elsewhere.
- **Field solver bit-reversible:** every `step` has a `step_inverse` (`hyperbolic.step`/`step_inverse`).
  Single-step reversibility only -- chained multi-step inversion is exponentially unstable (contractive forward
  map); use checkpoint/recompute for gradients, never backward integration.
- **Never feed BullFrog an unsplit retarded force** in the split architectures (breaks ZA consistency).
- **Time:** never use DISCO-DJ's `superconft` for CFL bookkeeping; use `driver.conformal_time_increments`.
- **2LPT kernels** from `dj.with_lpt(n_order=2, exact_growth=True)`, read as `dj._lpt.psi["psi_1"]` /
  `["psi_2_ex"]` (bare). `psi["psi_2"]` already folds in -3/7 -- pairing it with `D2plus(a)` double-applies it.
- **Accuracy claims are k-RESOLVED in the science band, never a real-space scalar** (rel_rms etc. are diagnostics
  only). Within a k-bin, aggregate power/cross-power FIRST, then take ratios -- never per-mode ratios then max.
- **Compare P(k) between fields at their OWN native mesh** (1 particle/cell); bring resolutions together only by
  exact Fourier truncation (`fourier_downsample`), never by oversampling onto a common mesh.
- **Cover the ENTIRE periodic volume** in any accuracy comparison vs ground truth -- never a chunk core vs a cropped
  truth. A hard crop FFT'd as its own periodic box measures a leakage-convolved spectrum.
- **Low-k claims about the chunked architecture need a reference that has the true super-box environment** -- never
  an isolated periodic/spectral sub-box cropped from the same IC.
- **External ground truth (Abacus, Quijote) must use that simulation's OWN IC phases.**
- **Prior arbitrage:** a forward-model transfer T(k) != 1 lets a sampler inflate delta_ini by ~T(k) for cheap
  likelihood gain. The reconstruction-vs-`forward(true IC)` ceiling overlay is a STANDING figure for every
  field-level reconstruction.
- **A fitted operator (or sampled nuisance such as T(k)) must be constrained over the ENTIRE domain it is evaluated
  on** -- accurate where required, bounded everywhere else; taper T(k) to exactly 1 above its band.
- **Divergence checks test raw state (positions/momenta)**, not a derived density -- `scatter` silently casts NaN
  positions to finite cells.
- **Never hand-roll a BullFrog step loop:** use `hyppm.bullfrog.resolve` + `hyppm.bullfrog.run_steps` (scan vs loop
  liveness, schedule resolved outside the trace, per-step scalar dtypes) -- gated by `tests/test_u_bullfrog_loop.py`
  and `tests/test_v_run_chunk_jit.py`.
- **Any field-level MAP or HMC uses `LIGHTCONE_MAP_RUNBOOK.md` section 1's method** (draw-centred prior + pCN kicks,
  WF-CR start, measured/refreshed Fisher mass, tblur, cap/band 0.4, health checks) whatever the geometry -- see "A
  THIRD time" above. Never a freeze on a zero-centred prior; never judge a MAP on r(k) alone.
- **No Eulerian block AMR for the force mesh at the production resolution (user, 2026-11-10: "forgo the AMR ... warn against this").** Tested
  end to end (PM_CONVOLUTION_DESIGN.md "End-to-end AMR emulation vs Quijote" and after; harness `QH_AMR`): a 2LPT-predefined mask is as good as a
  live one, and the r loss of a masked fine-mesh correction comes from SHARP block faces (a one-block ramp fixes it) -- but the fixed version recovers
  only 25-45% of the 2x mesh's power gain while its ramps + operator halo cover >90% of the chunk, i.e. ~1.3x the cost of the FULL 2x mesh. The
  momentum-conserving (source-weighted) form is worse. Do not re-derive this: use 1x / 8 + in-loop PGD (cost) or the full 2x / 16 (accuracy); a
  full 4x mesh pays only at >= 24 steps. Revisit only for a much finer particle spacing where refined regions are a small volume fraction.
- **Before building machinery whose name matches something in this repo** (anneal, ladder, taper, schedule), find
  and read the existing implementation and its results doc first (see READ FIRST above).
- **Multi-GPU:** running independent jobs on several GPUs at once is encouraged; for multi-chunk dispatch use
  `jax.pmap` over device groups, never round-robin `device_put` + `jit` (does not overlap).

## Conventions and defaults

- **Lightcone inference runs chunk-parallel after the ICs on OPEN tiles (since 2026-10-22, user decisions):** `LH_LR=lptbc`
  (chunk-local Dirichlet long range with LPT boundary values; no global solve) is the mosaic default, and the inference driver
  (`lightcone_map_sharded.py`) opens the tile with an 8-cell 2LPT ghost layer (`CH_GHOST=8`; the periodic local box is
  `CH_GHOST=0`). Both are pinned per run directory in `pm_order.json` (`lr`, `ghost`) next to the dynamics; pre-existing runs
  keep global / periodic. The IC halo follows the ghost layer (`fftfree_ic_chunked.e1_for`). Gates and costs:
  GRAVITY_SPLIT_RESULTS "The open tile BUILT" (2026-10-22). Still global after the ICs: the coarse-source allreduce under
  lptbc (a halo exchange is the designed replacement, not built) and the inference layer's distributed FFTs.
  **Known accuracy limit of this design (measured 2026-10-22, matched ICs vs Quijote HR at dx = 0.98):** the long range -- global
  and lptbc alike -- is sourced by the 2LPT lattice density, and that source, not the force mesh (2x mesh: no change) nor the step
  count (24 steps: no change), is the forward's P deficit at k = 0.1-0.5 (-1.8/-2.9/-4.5% at 0.1-0.2/0.2-0.3/0.3-0.5; an
  evolved-density source per step gives -0.5/-1.2/-2.8% and 3x lower 1 - r). Unmeasured at dx = 1.95. **The fix needs no
  exchange and is gated in the harness (`QH_LRSRC=local`, same night): the lptbc Dirichlet window with the chunk's OWN evolved
  deposit as the source inside its window (2LPT beyond and on the shell) matches the global evolved source to every digit on both
  sims; with the paper's 2x mesh and 24 steps it reads 1% in P to k = 0.29-0.34 and r > 0.999 to 0.63-0.73 (sCOLA's marks: 1% to
  0.4, r > 0.999 to 0.6) at 228 s dynamics per Gpc^3. Not yet ported into `lightcone_hmc_mosaic`'s lptbc path.** At the production
  spacing (Quijote fiducial 512^3, dx = 1.95, split 14 Mpc/h) the 2LPT source costs only k < 0.2 (-0.48 -> -0.07% at 0.05-0.1);
  0.2-0.5 there is the 1x force mesh (2x mesh + 24 steps: -0.24 / -0.76 / -2.0%), and 1 - r ~ 3e-4 at 0.1-0.2 in every 512^3
  variant is the particle sampling. Estimated price of the local source on the C = 512 production chunk: forward 11 -> ~15 s,
  gradient 18.6 -> ~24 s (extrapolated from C = 256). **Do not drop the split for a single fine-mesh Dirichlet solve ("no split, LPT
  BCs, V-cycle only", tested 2026-10-23): its 2LPT boundary 31 Mpc/h from the core costs -0.4% in P below k = 0.1 and 2-7x in 1 - r,
  at 2x the time; the split keeps the long-range boundary 82 Mpc/h out on a coarse grid.** **The 2LPT start epoch is the cheapest
  accuracy lever once the mesh is fine enough (2026-10-23): at dx = 0.98 with the 2x mesh and 24 steps, a = 0.05 instead of 0.1
  halves the P deficit at every band 0.1-1 at the same cost with r unchanged (-0.34 / -0.71% at 0.2-0.3 / 0.3-0.5: past sCOLA's 1%
  mark); at dx = 1.95 on the 1x mesh it is a trade (power -0.3 to -1 point, phases 2x better) because the late start injects power
  the soft mesh cannot grow -- the a = 0.1 default stays for 1x / dx = 1.95, and any 2x-mesh or dx <= 1 configuration should start
  at a = 0.05. Judge a start epoch on P AND r.** Harness
  `investigations/quijote_hr_matched_forward.py` (`QH_LRSRC=lpt|evolved|local|nosplit`, `QH_RES=512|1024`, `QH_MF`, `QH_NP`,
  `QH_AINI`); GRAVITY_SPLIT_RESULTS "Matched-IC forward vs Gadget-III" and the sections after it. **Since 2026-10-23 (user) the harness
  default is the convolution-shaped step `QH_LRSRC=convf`** (documentation/PM_CONVOLUTION_DESIGN.md: open multilevel Gaussian-sum
  operator `hyppm/gravity/split/multilevel_conv.py`, evolved long range = per-epoch 2LPT reference B_k + far(own deposit), multilevel
  short range, one deposit / one gather, gradient by an explicit transpose; post-IC fully chunk-parallel). Ported into
  `lightcone_hmc_mosaic` and the DEFAULT since 2026-10-23 (user): `LH_FORCE=auto` = `convf` on the open tile at the 1x mesh, `split`
  (the 2LPT-sourced long range) on the periodic box / MF > 1; pinned per run as `force` (pre-existing runs stay `split`). Gates, physics
  and costs: PM_CONVOLUTION_DESIGN.md "Ported into the lightcone mosaic" (C = 512 chunk: 8.2 / 12.8 s fwd / grad vs split 7.8 / 12.7,
  68.7 GiB peak; +0.3% matter power at k = 0.1-0.2 = the harness's gain vs Quijote). With it the IC pass-2 VJP slab rule
  `LH_IC_VJP_SLABS=1` is default (1330 -> 440 ms per C = 256 window, exact). Under convf the long-range SOURCE is CIC (`LH_LP_ORDER` -> 2:
  consistent with B_k's CIC subtraction, closer to Quijote at every band, 2.4x cheaper scatter) and CIC gathers are block gathers
  (`PG_CIC_BLOCK=1`, values identical): one C = 512 chunk 7.4 / 12.3 s fwd / grad (split 7.8 / 12.7).
  OPT-IN, not default (user, 2026-10-24: document only): `HYPPM_SR_PALLAS=1`, hand-written Pallas/Triton kernels for the convf
  short-range potential (`hyppm/gravity/split/pallas_conv.py`; Mosaic GPU does not compile on sm_80): 1.7x on the fine Gaussian sum,
  scratch halved, -2..-6% end to end, values at float32 roundoff (PM_CONVOLUTION_DESIGN.md "Hand-written short-range kernels").
  Likewise OPT-IN: `SEPCONV_PALLAS=1`, the same kernel in the FFT-free IC's fine synthesis + its transpose (C = 512 synthesis -27%,
  transpose -31%; with both kernels a C = 512 chunk 7.14 / 11.28 s fwd / grad, -4 / -9%; peak +0.7 GiB).
- **The force mesh is EXPLICIT, default 1x; the memory layout fits the hardware (user, 2026-11-05: "The resolution should always be
  specified when these are called, or default 1x, let the memory and other flexible aspects then fit to the hardware"):** `LH_MF=1|2`
  (default 1) or `make_lc_chunk(mf=)`; `LH_MF=auto` is removed and exits. At the given mesh, `build` -> `plan_mem` picks the layout from XLA's
  compiled memory plans vs this device: resident caches + fused backward if they fit (fastest), else the lean layout (caches + noise parked
  in pinned host memory, 3-call backward); `LH_LCCACHE_PARK` / `LH_BWD_SPLIT` = 0 | 1 force it, both exact. **A C = 512 chunk at MF 2 runs
  forward + gradient on one A100-80GB with `LH_ALLOC=platform`** (lean, 24.2 / 44.1 s warm, 70.6 GiB peak). On the HEFT default BFC pool it
  OOMs (fragmentation); the build prints a warning naming the fix. The C = 512 1x production layout is unchanged (resident).
  `LH_FORCE=auto` resolves to `pyr` on the open tile at MF 2 (the convf long range merged into
  `hyppm/gravity/split/pyramid_sr.make_fast`: Gaussian cascade + transfer compensation, Pallas passes, hand-coded adjoints, streamed
  level-0 cascade, one fine gather), `convf` at MF 1. Both pinned per run (`mf`, `force`). Memory switches (default on, each exact; LH_LCCACHE_PARK / LH_BWD_SPLIT are `auto` = chosen by `plan_mem`):
  `LH_PYR_PERCOMP`, `LH_PYR_DG`, `PYR_STREAM`, `LH_QGRAPH`, `LH_LCCACHE_PARK`, `LH_BLC_RECOMP`, `LH_BWD_SPLIT`. **Pair MF 2 with
  `LH_NP=24 CH_A_INI=0.05`** (12 steps from a = 0.1 loses most of the 2x gain; the dynamics defaults were not changed).
  PM_CONVOLUTION_DESIGN.md "Pyramid short range on the 2x mesh" through "LH_MF is explicit"; cross-code: CODE_AUDIT_2026-11-02.md
  "Addendum 2026-11-04".
- **(PGD itself is OFF by default since 2026-11-13 -- see below; this is the kind `LH_PGD=on` builds.) PGD default kind is IN-LOOP since 2026-11-05 (user: "wire this as the default over standard PGD"): `LH_PGD_KIND=loop` = a band-passed
  extra force g S(x_mid) in BullFrog's kick on steps > `LH_PGD_K` 6, g free (default `LH_PGD_G` 0.6, dU/dg from the reverse scan); `post` = the
  original post-hoc displacement; pinned per run (`pgd.kind`). GPU-gated 2026-11-06 at C = 128 (dU/dg 4.8e-3, eps gradient 1.9e-4; C = 512 cost
  not re-measured); free g passed the matter-level Laplace gate (it shrinks theta pulls, never adds bias) but does not replace the calibrated T(k).**
  **Since 2026-11-09 (user: "make this default for In-loop PGD") the loop force is FUSED into the convf field** (one deposit / derivative / gather,
  skipped on g = 0 steps, multilevel kernel: `LH_PGD_FUSE` / `LH_PGD_SKIP0` / `LH_PGD_ML`, all default on): PGD overhead on the dynamics +90% ->
  +19% / +14% (C = 256: 7.4 / 22.4 s per Gpc^3 vs 11.8 / 37.7 unfused, 6.2 / 19.7 off), fields equal to 9e-5, gates pass (P3M_VS_PGD sec 9). 1x convf
  + loop kind only (2x pyramid and the gain bank stay unfused); pinned (`pgd.fuse`): runs stamped before it stay unfused. C = 512 cost / memory not
  yet re-measured.
- **`LH_PGD_KIND=bank` (opt-in, 2026-11-06; P3M_VS_PGD_2026-11-02.md sec 7-8) is the in-loop PGD that REPLACES T(k):** a k-shaped extra gravity
  grad[(sum_j g_j K_j) (*) delta], log-k bands sharing one Gaussian-width set (`hyppm/gravity/pgd.py` fit_band_bank / make_bank_open, FFT-free,
  explicit adjoint), gains a free VECTOR (`forward(pgd_alpha=vector)`, `last["g_pgd"]`), default = the REDUCED 5-band bank at the single-band
  loop's cost; layout pinned (`pgd.bank`). The gains are NEVER free or flat-prior (they then trade against Omega_m / h and add bias, sec 7.1):
  `lightcone_map_sharded` profiles them under the CALIBRATED prior `LA_PGD_PRIOR=results/pgdband_gain_prior.json:<key>` (`matter`, or
  `galaxy_heft_potential` -- galaxy gains must be calibrated jointly with the bias coefficients, never carried from matter, sec 7.3). No band terms
  (retired, SAMPLING_RESULTS 9.88): the remaining theta-direction model error is the parameter-space calibration's job (9.85 / 9.88).
  Displacement-counterterm and growth-history nuisances were tested and do NOT absorb it (sec 7.2).
- **PGD is OFF by default since 2026-11-13 (user: "Take out the in-loop PGD, remove that as default"; it was ON 2026-11-02 .. 11-13):** `LH_PGD=auto`
  = off for a new run at every mesh, `LH_PGD=on` builds it (the in-loop / fused machinery below is kept, opt-in); pinned in `pm_order.json` as `pgd`
  (runs stamped with PGD on keep it). Without it the C = 512 tile's N-body is 2.91 / 12.36 s fwd / grad (with it 3.39 / 13.59). Historical record: band `LH_PGD_KL=0.35`, `LH_PGD_KS=1.6`, FFT-free (`hyppm/gravity/pgd.py`: the Gaussian-sum
  band-passed potential of the chunk's own crossing-position deposit, explicit adjoint), applied in real space before RSD / FoG /
  painting. **alpha is a FREE parameter** (`forward(..., pgd_alpha=)`, `grad_through(..., pgd_alpha=)`, `last["g_pgd"]` = dU/dalpha;
  default `LH_PGD_ALPHA=0.015`, state-dependent: the Abacus z = 0.2 record needs 0.1) -- fit or marginalise it, never hold a value
  calibrated on another state; judge any fit of it with the prior-arbitrage overlay. PGD moves power, never r: it is not a
  substitute for the P3M pair force (`documentation/P3M_VS_PGD_2026-11-02.md`).
- **Lightcone crossing = HERMITE cubic in the step, chunk-wise stop ON (2026-11-10, user: "exact lightcone crossing ... chunk-wise timing"):**
  `LH_LC_CROSS=hermite` (pinned per run as `crossing`; older runs keep the `linear` chord) -- interpolation error at 8 steps 0.0004 vs 0.008 Mpc/h
  in position, 0.005 vs 0.022 in the LOS RSD shift; `LH_LC_STOP=1` -- a chunk stops stepping once all its particles have crossed and skips the
  B_k epochs it cannot reach (`LH_LC_MARGIN` 80 Mpc/h), exact to the noise floor; C = 512 tile 3 / 4.5 Gpc/h from the observer: 5.8 / 10.6 and
  5.3 / 8.2 s fwd / grad vs 7.3 / 15.9; R = 5 full sky ~-30% fwd + grad. The precompute adjoint skips the unstepped epochs too (`LH_PREP_SKIP=1`,
  ~0.05 s per epoch: small). On every forward / backward path by default. GRAVITY_SPLIT_RESULTS "Exact lightcone crossing and the chunk-wise stop".
- **Chunk buffer and the memory planner (2026-11-14):** the production minimum evolved buffer is **B = 16** (2x2x2 gates on the full production
  path: as clean as B = 24 for galaxy, matter and gradient; B = 8 FAILS -- a broadband galaxy seam error from the HEFT operators' halo, not the FoG,
  independent of the LPT input). C = 512 tile B = 16: 6.51 / 10.30 s fwd / bwd vs 6.76 / 15.14 at B = 24. **B = 16 IS THE PRODUCTION DEFAULT for
  new runs since 2026-11-14 (user: "move to buffer=16")**: the driver's buffer argument `auto:X` (all production launchers) = 16 for a new run, the
  stamped value for a stamped run, X (the launcher's old 32 / 24) for an older unstamped run; PINNED per run as `buffer` in pm_order.json
  (`lightcone_map_sharded.resolve_buffer`; an explicit contradicting value is refused). `plan_mem` now takes the lean layout on the BFC pool when the fused backward needs > 0.72 of the free pool
  (`LH_MEM_BFC_BWD_FRAC`): without the in-loop PGD the resident layout OOMed placing a ~40-47 GiB block at B = 16 / 24. CODE_AUDIT_2026-11-02.md
  addendum 2026-11-14.
- **FFT-free fine IC synthesis = the CASCADE form since 2026-11-15 (user: "run the gates on the IC cascade and promote to default if it passes"):**
  `IC_CASCADE=1` (default; `hyppm/ic/sepconv_cascade.py`, switch `sepconv.CASCADE`): the same fitted operator with wide Gaussians built from
  narrower ones and the derivative factored out of the widest kernels, every pass a valid convolution inside the window halo; ~half the
  convolution passes (2298 -> 1187 main, 1424 -> 582 psi_2). Gates re-run on it and passed (`results/ic_gates.json` `*_cascade`: G6 f32 / f64
  psi dP 4.56e-4, G7 exactly 0, G8 2.5e-7, G10 4.98e-4, G11 arm d 1.08e-4 / 3.0e-7 at k <= 0.3). C = 512 chunk 6.2 / 10.3 -> 5.7 / 9.2 s fwd / grad,
  **peak memory 64.8 -> 48.2 GiB** (the model's peak was the IC pass-2 VJP); C = 256 15.5 -> 10.0 GiB. It is a ~5e-5 operator change in psi, not
  roundoff (evolved fields within 3e-5 in P of the original passes), so it is PINNED per run (`pm_order.json` `ic_cascade`; runs made before keep
  `0`, a contradicting IC_CASCADE is refused). `IC_CASCADE=zf` (opt-in) = unconstrained chains with zero-filled far tails: 1085 passes, closer to
  the original (5e-6) but chunk-decomposition-dependent at ~1e-6 (fails G7 as written). CODE_AUDIT_2026-11-02.md addenda 2026-11-15.
- **Six speed switches are DEFAULT since 2026-11-16 (user: "Make the 6 switches above default"), each gated equivalent to the previous path at the
  run-to-run floor, none pinned:** `LH_BLC_BARRIER=1` + `LH_RPRIME=lut` (the reverse scan's per-step crossing recompute, which XLA was duplicating
  into each consumer; lookup-table slope), `LH_INTERP=lut` (lookup-table r(D) / a D'(D) interpolation in the crossing root finder and the RSD shift),
  `PG_PALLAS=auto` + `PG_PALLAS_PAINT=auto` (hand-written Triton READ kernels of `hyppm/pm_pallas.py` for CIC / TSC gathers and deposit VJPs,
  float32, ON only when the backend is a GPU; the atomic scatters stay XLA's -- hand-written ones measured no faster), `LH_FOG_REMAT=0` (the FoG width
  is no longer rematerialised: it was evaluated twice in the paint VJP). Measured at the new defaults: C = 512 tile 6.2 / 10.3 -> 4.67 / 7.75 s
  fwd / grad, peak 52.8 GiB (64.8 before the cascade, 48.2 with the cascade alone: THE KERNELS COST 4.6 GiB at C = 512 -- planar / interleaved
  copies XLA cannot fuse; `PG_PALLAS=0 PG_PALLAS_PAINT=0` gives 48.2 GiB at 5.14 / 8.58 s); C = 256 0.91 / 2.05 -> 0.70 / 1.23 s, 11.2 GiB.
  `PG_PALLAS_GBWD=1` (the gather VJP's position term as a kernel) is OPT-IN: -0.2 s gradient but +10 GiB peak at C = 512. Opt out: `LH_BLC_BARRIER=0 LH_RPRIME=interp LH_INTERP=interp PG_PALLAS=0
  PG_PALLAS_PAINT=0 LH_FOG_REMAT=1`. STILL OPT-IN: `LH_BWD_FCACHE=1` (per-step force-potential cache for the reverse scan: gradient -11..-28%, +5.6 GiB
  at C = 512, 1x convf without in-loop PGD only). CODE_AUDIT_2026-11-02.md addenda 2026-11-15 / 16. **The standalone rebuild ("DiffPM") has started
  (2026-11-16): package `diffpm/` (no DISCO-DJ, no hyppm imports); plan `documentation/DIFFPM_REBUILD_PLAN.md`, choices and formats
  `documentation/DIFFPM_DESIGN.md` -- read both before restructuring anything, and record every new choice / format in the design file.
  v1 scope (user): 128 / 256 / 512 per Gpc/h, 1x and 2x meshes, DM-only basic model with HEFT (potential FoG) and S3 as tracer layers,
  with / without galaxies and with / without ICs, CAMB spectrum tables (`diffpm-pk-1`, written with the JaxCosmo env's python).**
- **Physics inputs = `HYPPM_PHYSICS=diffpm` and a THREE-LEVEL IC for new runs since 2026-11-16 (user: "perform the CAMB kernel refits and
  cosmology and bullfrog engine upgrades simultaneously"; "document these fixes and set as defaults"):** `hyppm/physics.py`. `diffpm` =
  the DiffPM cosmology object + its own BullFrog coefficients (`diffpm/cosmology.py`, `diffpm/bullfrog.py`; growth to 1e-11), the CAMB
  linear spectrum (`diffpm/data/pk_quijote_fiducial_camb_cb.npz`, format `diffpm-pk-1`, written with the JaxCosmo env's python), and IC
  kernels refitted to it per grid spacing (`hyppm/ic/fits_build.py`, cached under `IC_FITS_DIR`); `legacy` = DISCO-DJ object + Eisenstein-Hu +
  `ic_fits.pkl`. **`HYPPM_IC_LEVELS=auto` = 3 at 512 and 256 per Gpc/h** (`hyppm/ic/baolevel.py`: fine + coarse fitted to the BROADBAND, the
  BAO oscillation on its own level at 7.8125 Mpc/h with passband-compensated kernels; `=2` = no BAO level). Both PINNED per run
  (`pm_order.json` `physics`, `ic_levels`; older runs keep `legacy` / 2). Do NOT fit the fine Gaussians to a spectrum with BAO wiggles
  (18 kernels, 41-cell halo), and do NOT leave the oscillation to the coarse level at coarse spacing (256 per Gpc/h: 0.9% in power at
  k = 0.23, 14.5% of the acoustic feature in xi). Gates: production IC vs FFT + CAMB 3.9e-4 / 3.4e-4 at 512 / 256; BAO level reproduces
  99% of the oscillation below k = 0.4 and half of it at 0.4-0.5 (its lattice's Nyquist: the known limit); linear P within 3e-4 and no
  added bispectrum (Q to 1e-4); cost +2.7% / +5% of a forward + gradient, no memory. Stage options: `LH_TRACER=none` (DM only),
  `forward(ic=ic_stage(eps))` + `grad_through(ic_adjoint=False)` (without the IC stage); front end `diffpm.Model(config)`.
  documentation/DIFFPM_DESIGN.md secs 6-8. (The 128 per Gpc/h tier got its BAO level on 2026-11-17: section 9.1.)
- **Engine settings go through `hyppm.settings.ENV`, never `os.environ` (2026-11-17, DiffPM plan item 1; DIFFPM_DESIGN.md section 9):**
  every engine module reads its switches from `ENV` (explicit layer -> environment -> default; writes still reach `os.environ`). A new
  switch in `hyppm/` is `ENV.get("NAME", default)`; `investigations/refactor_settings_layer.py` converts stray `os.environ` reads
  (idempotent). `diffpm.Model(config)` installs the Config with `settings.activate` (the environment is not modified) and
  `model.record()` lists every setting the engine read and where it came from. Several Configs in one process work
  (`settings.new_scope`: each gets its own instances of the engine's modules; bit-identical to separate processes). Other cosmologies
  run end to end: `HYPPM_COSMO_PARAMS` (CosmoParams JSON) + `HYPPM_PK_TABLE` (a `diffpm-pk-1` table of THAT cosmology, checked against
  it), kernel fits cached per (dx, table), pinned per run as `spectrum`; `heft_common.QUIJOTE_COSMO_KWARGS` follows the configuration
  (its name is historical). **DISCO-DJ is optional**: legacy modules import it through `hyppm/_optional.py` (placeholder that raises on
  use); the gate is `tests/diffpm/smoke_no_discodj.py` with `NODJ_BLOCK=1`. **`tests/diffpm/test_cpu_suite.py`** is the portable suite
  (CPU, ~30 min, one subprocess per test): run it after any engine change. The 128 per Gpc/h tier has its BAO level since the same
  date (`HYPPM_IC_LEVELS=auto` = 3 at 512 / 256 / 128; IC vs FFT + CAMB 7e-4 where two levels gave 4.4%).
- **The tiles' one exchange stays (user, 2026-11-18: "keep as is"): the 2LPT long-range source is assembled from the neighbours' deposits.**
  Nothing is exchanged during the N-body / crossing / RSD / painting; what tiles share is the noise halo, the coarse IC fields, the 2LPT
  long-range source (a function of the ICs, all epochs at once, before the first step) and the painted halo at the end. A tile that builds
  that source alone (own deposit + a linear-theory fill from the coarse IC field, `LH_LR_SRCTEST=d:fill`, forward-only experiment switch) is
  wrong by 2e-3 .. 9e-3 in power at k < 0.06 (1e-4 with the exchange); a zero fill is worse (1% and 1 - r 4e-4 at every k). Do not re-derive
  this or try to remove the exchange; the open work is its FORM (a 26-neighbour coarse-shell message instead of the global coarse array +
  allreduce: the tile runtime, rebuild plan step 6). documentation/DIFFPM_DESIGN.md section 11.
- **Multi-node host overhead (2026-11-18/19, user: "get the multi-node hosting working and production ready"):** with > 1 process the IC's
  GLOBAL coarse stages are split over every GPU of the job (`LH_IC_GSPLIT=auto`, `hyppm/ic/coarse_dist.py`; was: every rank evaluated the whole
  global operator) and the halo fold / unfold runs on the GPU (`LH_FOLD_DEV=1`, `shard.*.pre_dev` / `post_dev`); both default, both gated equal
  (2-node gates at the float32 floor in the production slab layout). 25-rank C = 512 layer: 31.9 / 39.6 -> 20.8 / 21.4 s per tile fwd / grad.
  `LA_DRIVER_DEV=gpu` now also works with several processes (OPT-IN until the 4-node comparison is in). **Never build a compiled program that spans
  processes beyond the proven small collectives (dist.allreduce, the frames' ppermute, DistFFT), always fed host arrays** -- a job-wide pmap with a
  psum segfaulted / bad_alloc'd with 8 one-GPU processes. **Never resume a `cp -al` copy of a run directory**: the driver writes state / anneal.json /
  pm_order.json in place. The driver's rank count is still capped at the x-columns of tiles (slab frame). documentation/DIFFPM_DESIGN.md section 13.
- **P3M pair correction, OPT-IN (2026-11-21): `LH_PP=1`** -- **scope (user, 2026-11-22: "The no-P3M particle mesh only should remain unaffected. P3M optional and only for small crops near the origin"): never a default; for small high-resolution crops near the origin; any P3M change must leave the mesh-only path untouched (it does not import p3m)** (= eps 0.15 dx, r_cut 2 dx; pinned per run as "pp"; 1x convf open tile only) with
  `LH_NP=16 CH_A_INI=0.05`: at the 2x mesh's cost it forms the low-mass halo population the 2x mesh misses (fid512: 0.98 vs 0.82 of Quijote's FoF
  haloes) with 2.5-3x better phases; its EXACT adjoint drives HMC like the mesh-only model (do NOT use eps 0.1 dx: chaotic adjoint, tiling-dependent
  gradients; do NOT use the softened adjoint LH_PP_GRAD for HMC: biased). Kernel `hyppm/gravity/p3m.py`; tables `results/pp_pairforce_dx*.json` per
  tier. DIFFPM_DESIGN.md section 15; P3M_HALO_CORRECTION_DESIGN.md sec 14.
- **CUDA robustness + compile-cache hygiene (2026-11-21, defaults; DIFFPM_DESIGN.md section 16):** the Triton CIC / TSC kernels
  (`hyppm/pm_pallas.py`) wrap indices with a FULL modulo -- the one-period wrap made any far-out / non-finite particle state (an HMC
  proposal at a large step) a CUDA_ERROR_ILLEGAL_ADDRESS that kills the process (gate `investigations/gate_kernel_robust.py`); Pallas Triton
  kernels are lowered WITHOUT source locations (`hyppm/jaxcache.py`: they were in the compile-cache key, so editing any file on a kernel's
  call path recompiled everything: 228 -> 65 s build after an unrelated edit); the memory planner is memoised on disk (`LH_PLAN_CACHE`).
  **When a GPU job dies with ILLEGAL_ADDRESS, suspect a hand-written kernel's index range on that state before the cache / donation.**
  **DEFAULT since 2026-11-21 (user: "Set these both on by default"), gated, exact to float32 order, not pinned:** `HYPPM_MG_SYMT=1` (IC
  coarse multigrid VJP = its forward, symmetric V-cycle), `SEPCONV_PALLAS=auto` (= 1 on GPU: with MG_SYMT the C = 512 1x / 8 gradient
  -10%, 7.98 -> 7.06 s), `LH_PP_CACHE=auto` (= on with LH_PP on GPU: the forward's per-step pair acceleration streamed to pinned host, the
  reverse runs the pair VJP only; forward-only calls use a cache-free program: pp16 C = 512 57.0 -> 50.0 s fwd + grad, +37 GB pinned host,
  HMC energy gate identical). Opt out: `HYPPM_MG_SYMT=0 SEPCONV_PALLAS=0 LH_PP_CACHE=0`.
  **P3M at very high resolution (dx ~ 0.2 Mpc/h, DIFFPM_DESIGN.md 16.4):** the pair kernel's grid is a TILE LIST (`PP_TILEGRID=1`, default,
  bit-identical): the old one-program-per-cell grid serialised a 36k-particle cluster core onto one warp (z = 0 pair call 130 -> 11 s).
  **Tiers finer than 1024 per Gpc/h: use `HYPPM_IC_IR=2` + `HYPPM_IC_LEVELS=2`** (the only configuration that passes the IC-vs-FFT gate at
  dx = 0.195: 7e-4 / 3e-6; without the IR level 1.1e-2), on fits built after 2026-11-21 (coarse radius capped in cells, psi_2 basis scaled
  with the tier). Step convergence there is second order and slow: 1% in P to k 0.5 / 2 / ~6 at 32 / 128 / 256 steps (DIFFPM_DESIGN.md
  16.5-16.7). Exact third-law pair pruning is slower on the GPU (atomics). **Pair-kernel speed switches, DEFAULT since 2026-11-22 (user: "make this the default but document the change"; DIFFPM_DESIGN.md sec 18, exact to float32 order, not pinned; opt out `PP_ACC2D=0 PP_DENSE_N=0 PP_MORTON=0 PP_PRUNE=0`; only `LH_PP` runs it -- the mesh-only model never imports p3m):** `PP_ACC2D=1 PP_DENSE_N=16 PP_DENSE_TILE=16x8 PP_MORTON=1 PP_PRUNE=2` -> z = 0 dx 0.195 kernel x2.07 / 1.85 fwd / VJP, end to end (50 Mpc/h, 32 steps) x1.35 / 1.31; at most ~2-3x is possible (30-50% of core candidates are true neighbours). Open: at dx 0.195 to z = 0 repeated gradients differ by 10-70% in norm. **P3M on the 2x mesh is BUILT, OPT-IN (`LH_MF=2 LH_PP=1` = eps
  0.15 dx, r_cut 1.5 dx, its own tile-measured table; 16.8):** better force law beyond 1 dx and HMC-usable gradient, but not a speed lever
  (C = 256: 83 vs 57 s per Gpc^3 for the 1x option; 100 Mpc/h forward 116 vs 134.5 s) and its C = 512 GRADIENT OOMs an A100-80GB: use C = 256.
  **TreePM / gradient chaos (2026-11-22, DIFFPM_DESIGN.md sec 17):** a tree over the split kernel FAILS at our spacing (the split kernel decays
  on ~r_s / 3 at every distance and r_s ~ the mean spacing: no coarse nodes); do not rebuild it. The "chaotic adjoint" at small softening was
  mostly STATE RECONSTRUCTION in the reverse scan -- the pair cache (default) makes eps 0.1 dx gradients reproducible to 3e-4 (r 0.57 without)
  and cuts HMC dH 10x; `LH_STATE_CACHE=1` (exact states, opt-in) measures equal. Level-weighted adjoints (`LH_PP_GW`) are biased and make HMC
  worse at every step: do not damp the tight-pair gradient. A sub-cell tree inside dense cores is the one place a tree pays (17.4, not built).
- **No CIC-window compensation of the short-range force (user, 2026-11-19: "makes this far far worse. gibbs ring is huge, force error
  significantly larger").** One-window compensation (`SR_CICC=1`, opt-in, pinned `sr_cicc`) improved T / r(k) vs Quijote but its point-mass
  force rings to 1.22 / 0.83 x Newton at 1.5 / 2.4 cells and doubles the force error at 1-10 cells. Judge any force-kernel change on the
  force law (`investigations/force_accuracy_codes.py`) as well as on T / r. PM_CONVOLUTION_DESIGN.md "CIC-window compensation".
- **Lightcone chunk N-body mass assignment is CIC** (`CH_PM_ORDER=2`, since 2026-10-08; matches the exact-force
  reference vs Quijote, 1.6-1.8x faster -- GRAVITY_SPLIT_RESULTS "CIC vs TSC"). Run directories are pinned to their
  starting order (`pm_order.json`; unstamped old runs stay TSC); never resume a run under the other order.
- **Default steps per force mesh (user, 2026-11-09: "Make 8 steps with in-loop PGD the 1x default, 2x with no PGD and 16 steps"; PGD removed from
  the 1x default 2026-11-13, see the PGD bullet):** 1x -> `LH_NP` 8 (no PGD since 2026-11-13; 8-tile mosaic vs Quijote -0.9 / -2.8 / -6.7 / -13.7% at
  k 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75); was 8 with the fused in-loop PGD (g 0.6 on the second half of the steps, `LH_PGD_K` = NP // 2); 2x -> 16 steps, `LH_PGD=auto` OFF (g 0.6
  overshoots the 2x mesh by ~3% at k 0.3-0.5); both from 2LPT at a = 0.1. Evidence: P3M_VS_PGD_2026-11-02.md sec 10 (1x converges by 8 steps;
  1x/8 + PGD = 2x/12 power at 1/3 the cost; 2x improves to 16). This SUPERSEDES the 12-step default below and the older "pair MF 2 with LH_NP=24
  CH_A_INI=0.05" advice. An explicit LH_NP wins; a run's pm_order.json stamp beats both (existing runs keep their steps / PGD); the production
  launchers no longer force `LH_NP=${LH_NP:-12}`. Caveat: chosen on one z = 0 box; a lightcone's high-z crossings were not re-checked.
- **Lightcone N-body starts from 2LPT at a = 0.1 (z = 9) with 12 BullFrog steps uniform in D** (`CH_A_INI`, `LH_NP`;
  since 2026-10-15, was a = 0.01 / 16): more accurate vs Quijote AND Abacus at less dynamics; late-dense schedules are
  worse (GRAVITY_SPLIT_RESULTS "Late 2LPT start and step schedules"). `pm_order.json` now pins the whole dynamics
  (order, start, steps; `lightcone_hmc_mosaic.pin_run`); the stamp beats the environment. HEFT + FoG re-validated on it (REALISTIC_HALO_MODEL 7.40: k_max ~ 0.2
  true-IC fits on the production forward survive the change; refit anything that extends above k_max ~ 0.2).
- **Default production/inference configuration:** `BOXSIZE=1000 Mpc/h`, `RES_PARTICLE=512`, `RES_PM=512`, `N_P=8`,
  Pallas fused gather (`block_n=64`), T(k) nuisance as a degree-3 polynomial in `lambda_disc` (radius-3 real-space
  stencil, no FFT). `30.4 s` per 1 Gpc/h forward; `max(1-r)=1.85e-3`, post-T amplitude residual `0.25%` at
  `k<=0.3` vs Quijote. Next rung for more accuracy: `res_pm=768` -- **never `res_pm=1024`** (commensurate with
  `RES_PARTICLE`; measured worse). Prefer `res_pm` non-commensurate with `res_particle`. `res_pm=320` only for
  `k<=0.1` work. Do not truncate the substep budget (`budget_frac`) -- it is set by elapsed time and the saving is
  ~1.08x for a large phase loss. Details: `SUMMARY.md` secs 14-16.
- **The P(k) polynomial emulator is RETIRED (user decision 2026-11-03).** Cosmology from galaxy P0 / P2 on the Abacus boxes uses the
  FIXED-PHASE direct-forward likelihood (`cosmo3_pk.py fixedscan` / `fixedchain`, SAMPLING_RESULTS 9.65-9.66): each box's own whitened
  true phases, one forward per theta per box, coefficients and noise profiled jointly, no sample variance and no interpolation. The
  random-phase stack chains (`infer stackA216` on a global polynomial over the theta box) carried an Omega_m-up / h-down pattern that the
  phase-matched data do not show (9.66); their designs (`cosmo3_pk_sat_*`, 5k-12k sims) are history, the two queued ones were cancelled.
  Model error at the P(k) level is the 9.64 stack-B covariance; kernels are compared at fixed phases.
- **HEFT redshift-space dispersion = the POTENTIAL width, not a FoG kernel (user, 2026-11-05: "adopt the potential-FoG instead of the
  kernel as default"):** each particle moves along the LOS by sigma_i xi_i (frozen draws) with sigma_i = alpha sqrt((D(x_i) - D0)_+ / 3), D the
  forward's own potential-well depth, only particles in wells deeper than D0 dispersed (SAMPLING_RESULTS 9.76, 9.83, 9.84). Periodic harness:
  `omega_hmc_open` `OM_FOG_KERNEL=virial OM_VIR_D0=60 OM_VIR_ALPHA=0.6 OM_VIR_RCELLS=4 OM_VIR_FS=1` (`OM_VIR_D0` unset = the old kick); the galaxy
  harness `cosmo3_gal_env.sh heft` now means this (`heftmix` = the old Gaussian mixture). 9.83's best practice for the in-loop-PGD 1x forward is the
  smooth threshold on PGD's band potential (D0 30, alpha 1.2) or on D_4 (D0 90, alpha 0.75), alpha SAMPLED with theta at the field level, k_max
  <= 0.3. **Ported into the lightcone mosaic and its HEFT DEFAULT since 2026-11-09** (`LH_HEFT_FOG_KIND=auto` -> potential in channels /
  combined mode; mixture in split mode or when LH_HEFT_FS / LH_HEFT_SIG are given; pinned per run as `heft_fog`, older runs keep the mixture):
  sigma_i = alpha sqrt(w softplus((psi_band - D0) / w) / 3), psi_band = PGD's band potential of the chunk's crossing-position deposit (FFT-free
  Gaussian sum, explicit symmetric adjoint, rematerialised), D0 30, w 1.5, alpha `LH_FOG_ALPHA` 1.2 = HEFT_FOG[1] (dU/dalpha in last["g_fog"][1]),
  frozen draws hashed from global lattice coordinates (tiling-invariant). Gates: dU/dalpha 2.5e-3, IC gradient 5e-6 / 1.4e-3; absolute: 14.6% of
  particles dispersed, sigma median 2.7 / rms 3.8 / max 14.5 Mpc/h. **C = 512 + 24 production chunk (1x / 8 steps + fused in-loop PGD + potential-FoG
  HEFT, full model with IC gradient): 8.98 / 12.47 s fwd / grad, 66.7 GiB** (P3M_VS_PGD_2026-11-02.md sec 11).
- **Tracers at other grid spacings (2026-11-16, user: "set new default HEFT values"; "rederive its ladder ... make general"):** HEFT
  coefficients are PER SPACING (the 512-tier values at 256 per Gpc/h are 15-50% off in power at every k: operators smoothed at 2 dx / pi,
  un-centred) -- refit them; the potential-FoG default is per spacing too: D0 / alpha 30 / 1.2 at 512, **10 / 2.2 at 256 per Gpc/h**
  (a tier-to-tier transfer value, not an Abacus calibration; pinned per run as `heft_fog_pot`). The S3 collapse ladder is spacing-general
  (`hs_collapse_anneal.resolved_levels` / `collapse_config`: levels with sigma_l >= 1.131 cells, C_l x 8^(n_dec - n_dec_ref), own
  unresolved variance; identical constants at 512): 9 .. 13 at 256 per Gpc/h, i.e. only M >= 4e14 hosts -- use HEFT for galaxy samples
  there (k <= 0.2). **Ghost shell default = 31.25 Mpc/h: 16 cells at 512 per Gpc/h, 8 at 256 (user, 2026-11-17: "same physical width in both"; was 8 cells
  at 512 / the Mpc/h conversion 4 at 256); buffer and ghost are FLOORED at 8 cells, so 128 per Gpc/h is 8 / 8 (user: its converted 4 / 4 fails the
  mosaic gate at the per-cent level)** -- `Config.ghost_mpc` / `MIN_CELLS` and the driver's `CH_GHOST` default (from `CH_DX`); pinned per run, stamped runs
  keep theirs. Why: the single tile and the mosaic both carry a coherent low-k power error from a thin ghost shell (mosaic vs a wide-ghost
  tile: 512: 5e-4 at 8 cells, 1e-4 at 16; 256: ~2e-3 at 4, 7e-4 at 8, 7e-6 at 16), invisible to a gate whose reference has the same G; cost
  +3-4% at C = 512 (DIFFPM_DESIGN.md 7.1b). Bench / gate scripts that pass `CH_GHOST` explicitly keep what they pass. Do not explain a tier mismatch before reading how the constant is defined (the first S3 reading, "levels are in
  cells", was wrong). documentation/DIFFPM_DESIGN.md 7.1-7.2.
- **HEFT constant coefficient held at 1 (user decision 2026-10-28):** wherever HEFT bias coefficients are marginalised or profiled,
  the coefficient of the constant operator O_1 is HELD at 1 (`omega_hmc_open.py` `OM_BM_FIX` default "0"; `lightcone_map_sharded.py`
  `profile_c` holds channel 0, or 0 + 5 in split mode; opt out with `OM_BM_FIX=` / `LA_HEFT_FIX_C1=0`). Reason: a free constant
  trades against the un-centred delta^2 / s^2 operators and opened an Omega_m - amplitude - bias direction (SAMPLING_RESULTS 9.29).
  Joint Omega_m chains are reported from TRUTH-FREE (WF-CR) starts only (user, 2026-10-28).
- **HMC defaults (user instruction):** every field-level sampler starts from the WIENER constrained realisation
  (`x_WF + sqrt(g) xi`; never the WF mean, never a prior draw -- `hyppm/inference/ms_msl_hmc.py` refuses `START=prior` without
  `MSL_ALLOW_COLD=1`). Multiscale warm-up uses the GAUSSIAN kernel (`CH_KERNEL=gauss`). Mass: `hyppm/lightcone/chunk_hmc_mosaic.py`
  defaults to `CH_MASS=probe` (level Fishers measured by `hyppm/lightcone/probe_fisher.py`, since 2026-09-26) -- the RES=128 taper
  ratio (`CH_MASS=taper`, `MULTISCALE_RESULTS.md` sec 8) does not transfer to larger geometries. Never the fixed
  `1 + W F`.
- **GPU allocator (user decision 2026-10-19):** `LH_ALLOC=auto` = JAX's BFC pool (95%, preallocated) for `LH_TRACER=heft`,
  the platform allocator otherwise (BFC OOMs the S3 collapse tracer at C = 512, B = 32). Set in `lightcone_hmc_mosaic` before
  the backend starts, overriding the launchers' platform export; `LH_ALLOC=platform` to share a GPU between processes.
- Comoving units, conformal time eta in h^-1 Mpc, c = 1, DISCO-DJ normalisation grad^2 phi = delta.
- float64 for gates (`JAX_ENABLE_X64=1`); float32 only for timing/memory benchmarks.
- Field solver functions are pure and jit/scan-able; no global state.
- Gate results are committed as JSON in `results/`, not left on scratch.
- **Memory hygiene** (READ FIRST rules 2-3): never hand a `jnp` array to a host-side diagnostic; startup
  diagnostics must not allocate on device; measure liveness (`jax.live_arrays()`) before guessing at an OOM. Evict
  the previous stop's compiled executables when the schedule advances; pass band filters as arguments, not closure
  constants.

## Output locations (user instructions, 2026-10-01 and 2026-10-23)

**Figures go to `figures/` (repo root, flat), DATA ONLY in `results/`** (user, 2026-10-23: "save figures to a new figures/ folder,
put only data in results from now on"). The figures of 2026-10-20..23 were moved there and the docs repointed; older figures
still in `results/` are historical. Both folders are FLAT, named by topic -- never a subdirectory, never `results/p_suite`
(deleted). Gate JSONs: `results/gate_*.json`, `results/ic_gate_*.json`. Movies and their frames:
`/pscratch/sd/c/cjacobus/hyppm_movies/`. Bulk arrays: `/pscratch/sd/c/cjacobus/hyppm_runs/`. Paths to
**Every figure uses Computer Modern for text and math (user, 2026-11-19: "Go for Computer modern ... use going forward in all figures")**: take the rcParams from `hyppm.plotting.style.prd_rc()` / `use_prd_style()` (cmr10 + `mathtext.fontset = cm`, and it registers matplotlib's bundled CM faces, which this environment's font cache otherwise misses -- the fallback is a silent DejaVu Serif). Never hand-roll a `font.serif` list with Times / DejaVu. Minus signs as math; no italic / bold text face (use math). Verify with `strings f.pdf | grep BaseFont` (no DejaVu). documentation/FIGURE_STYLE.md.
**Code-comparison figures (ours vs DISCO-DJ / JaxPM / pmwd / FastPM / COLA / ...) go to `code-comp/` at the repo root (user, 2026-11-19:
"put future code compare figs there")**, not `figures/`; the earlier ones (`figures/codes_*`) stay where they are. Flat, named by topic.
`results/p_suite/...` in older docs are historical: those files are gone from the working tree (recoverable from
git commit `49ad6b8` and the backup tarball named in `archive/MANIFEST_2026-10-01.tsv`).

## Repository layout

| Path | Contents |
|---|---|
| `hyppm/` | Validated core (driver, hyperbolic, operators, chunked, bullfrog, calibration, kernelsplit, mg, paint*, `gravity/`, `ic/`, `attic/`) **plus the production pipeline promoted on 2026-10-01**: `hyppm/lightcone/` (mosaic forward model, sharding, multi-node sums, probe Fishers), `hyppm/tracer/` (collapse tracer / halo surrogate), `hyppm/inference/` (HEFT forward+prior, MAP/Wiener warm starts, multiscale HMC, schedules), `hyppm/ic/{fftfree_ic_chunked,local_2lpt}.py`, `hyppm/{run_no_split_jitted,run_no_split_smooth,balance_cmaps}.py`. Module names were kept, so `import X` became `from hyppm.<pkg> import X`. |
| `tests/` | pytest gates (`test_*.py`); FFT-free IC gate scripts in `tests/gates/`; golden fixture in `tests/data/`. |
| `investigations/` | Entry-point and experiment scripts (flat; run from this directory). Each promoted module left a small **alias shim** under its old name (`import chunk_hmc_mosaic` returns `hyppm.lightcone.chunk_hmc_mosaic` itself; `python chunk_hmc_mosaic.py ...` still runs its CLI) so queued jobs and old scripts keep working -- new code must import from `hyppm` directly. Do not add new library code here: promote it. |
| `slurm/` | Live Perlmutter launchers only (`lc_*`, `chunk_hmc_mosaic_overnight.sbatch`). |
| `documentation/` | All docs except README/CLAUDE/LIGHTCONE_MAP_RUNBOOK; `INDEX.md` maps topics to docs and status. |
| `archive/` | Retired code: `investigations/` (736 scripts + `launchers/`), `root_scripts/`, `slurm/`, `order_split_v1/`, logs, `stale_copies/`; `MANIFEST_2026-10-01.tsv` lists every move. |
| `results/` | Flat JSON records, gate results and slurm `.out` logs -- data only. |
| `figures/` | Flat figures (PNG/PDF), named by topic (since 2026-10-23). |

Archived scripts import live siblings: to run one, `cd archive/investigations` with
`PYTHONPATH=$HOME/LocalPM/investigations` (or move it back -- the manifest gives the original path).

## Environment (Perlmutter)

- **Python: the project environment is `hyperion` since 2026-11-20 (user: "create a new env on scratch for this entire project called
  hyperion, with what we need but no more ... once ready make note in CLAUDE.md to switch over"):**
  `export PATH=/pscratch/sd/c/cjacobus/conda-envs/hyperion/bin:$PATH`. Same jax 0.9.0 / CUDA 12 / numpy / scipy pins as KALEIDO's
  LagrangianCA, plus camb (spectrum tables no longer need the JaxCosmo env) and mpi4py built against cray-mpich (the tile runtime's
  transport; no jax.distributed needed with it). Recipe: `environment/hyperion_requirements.txt` + `hyperion_freeze.txt`; rebuild mpi4py with
  `MPICC="cc -shared" pip install --no-binary=mpi4py mpi4py`; the project is installed editable (`pip install -e . --no-deps`). Validated:
  CPU suite 15 / 15, the IC / wavelet / MPI gates of DIFFPM_DESIGN.md 14.1, the full-model GPU check. **Use hyperion for all new work and
  new launchers; switch an existing launcher when you touch it** (115 files in `slurm/` still export LagrangianCA; queued chains keep
  running there). NOT in hyperion, on purpose: DISCO-DJ, torch, pmwd, JaxPM, blackjax, jaxopt, numba, pandas -- legacy gates that import
  `discodj` and the code-comparison benches still need LagrangianCA. Add a package to hyperion only when the project's own code needs it,
  and record it in `environment/`. Typical exports: `JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform`.
- Slurm: `-A nyx_g -C gpu&hbm80g -q regular`, 4 GPUs/node; scripts `cd` into `investigations/` before running.
- **Always request the 80 GB A100s (`-C gpu&hbm80g`; every launcher in `slurm/` does, since 2026-10-21).** Plain `-C gpu` can
  land on a 40 GB node, where C = 512 work cannot fit (one chunk peaks at 68.8 GiB; the FFT-free IC pass 2 alone needs 34 GiB
  of temp) and fails with RESOURCE_EXHAUSTED that looks like a memory bug. The jupyter node is 80 GB, so interactive tests
  never show it; check the `[build] ... (GPU NN GiB)` line of a failed batch run first. Cost one session (GRAVITY_SPLIT_RESULTS
  "2 x 2 x 1 Gpc/h, 4 chunks").
- The old Sherlock setup (`slurm/activate.sh`, `gate.sbatch`, module lists, `$GROUP_HOME` venv, the `jax==0.5.3`
  pin) is archived in `archive/slurm/sherlock/` and does NOT work here.

## Workflow

- Never run compute on a login node; use an interactive GPU allocation or sbatch.
- **Do not run GPU work of any kind, tests included, while a production arm is on the node.**
- Each pytest gate writes its JSON result to `results/`. Gates B/C/E (order split) are known pre-existing failures.
- Before any cleanup, remember most recent work may be untracked by git -- never `git clean`.
