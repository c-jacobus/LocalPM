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
- **FFT-free IC + 2LPT** (`hyppm/ic/`, gates `tests/gates/`, ledger `results/ic_gates.json`):
  `FFT_FREE_IC_LPT.md` (plan) / `FFT_FREE_IC_RESULTS.md`. 1LPT + BullFrog is NOT enough (G0) -- 2LPT required.
  Read the results file's "Status at a glance" before touching this code.
- **Collapse tracer / halo surrogate** (`hyppm/tracer/halo_surrogate.py`, `hyppm/tracer/hs_collapse_anneal.py`,
  `hyppm/tracer/hs_multiscale_lik.py`): `LAGRANGIAN_HALO_SURROGATE_v3.md` / `HALO_SURROGATE_RESULTS.md`; HMC warm-up defaults in
  `MULTISCALE_RESULTS.md` sec 8.
- **RSD multi-chunk anneal** (`chunk_infer_rsd_smooth.py`): `PHASE_RESULTS.md` sec 27, rerun record
  `REPRODUCE_RSD_CHUNK_ANNEAL.md`; two cold starts converge to the same posterior (sec 29). Windowed HMC must use the
  NON-periodic geometry (footprint cube + open chunk + padded super-box, sec 32), never a half-masked periodic box.
- **Superseded, kept for reference only:** the order-based split (`forcesplit.py` force path, `driver.run`; Gates
  B/C/E are known pre-existing failures) and the range-based split (`kernelsplit.py`, `run_kernelsplit_*`;
  `hyppm/attic/telescoped_long_channel.py`). Closed research lines (smoothed-LPT mesh, moving mesh, tessellation,
  Stencil-PM, halo-collapse dynamics, local prior, HEFT sigma8, ATLAS 1 Gpc chains) are in `documentation/archive/`.

## Non-negotiables

- **Static regular mesh only.** No mesh deformation, metrics, or limiters. (The smoothed-LPT / moving-mesh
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
- **Before building machinery whose name matches something in this repo** (anneal, ladder, taper, schedule), find
  and read the existing implementation and its results doc first (see READ FIRST above).
- **Multi-GPU:** running independent jobs on several GPUs at once is encouraged; for multi-chunk dispatch use
  `jax.pmap` over device groups, never round-robin `device_put` + `jit` (does not overlap).

## Conventions and defaults

- **Default production/inference configuration:** `BOXSIZE=1000 Mpc/h`, `RES_PARTICLE=512`, `RES_PM=512`, `N_P=8`,
  Pallas fused gather (`block_n=64`), T(k) nuisance as a degree-3 polynomial in `lambda_disc` (radius-3 real-space
  stencil, no FFT). `30.4 s` per 1 Gpc/h forward; `max(1-r)=1.85e-3`, post-T amplitude residual `0.25%` at
  `k<=0.3` vs Quijote. Next rung for more accuracy: `res_pm=768` -- **never `res_pm=1024`** (commensurate with
  `RES_PARTICLE`; measured worse). Prefer `res_pm` non-commensurate with `res_particle`. `res_pm=320` only for
  `k<=0.1` work. Do not truncate the substep budget (`budget_frac`) -- it is set by elapsed time and the saving is
  ~1.08x for a large phase loss. Details: `SUMMARY.md` secs 14-16.
- **HMC defaults (user instruction):** every field-level sampler starts from the WIENER constrained realisation
  (`x_WF + sqrt(g) xi`; never the WF mean, never a prior draw -- `hyppm/inference/ms_msl_hmc.py` refuses `START=prior` without
  `MSL_ALLOW_COLD=1`). Multiscale warm-up uses the GAUSSIAN kernel (`CH_KERNEL=gauss`). Mass: `hyppm/lightcone/chunk_hmc_mosaic.py`
  defaults to `CH_MASS=probe` (level Fishers measured by `hyppm/lightcone/probe_fisher.py`, since 2026-09-26) -- the RES=128 taper
  ratio (`CH_MASS=taper`, `MULTISCALE_RESULTS.md` sec 8) does not transfer to larger geometries. Never the fixed
  `1 + W F`.
- Comoving units, conformal time eta in h^-1 Mpc, c = 1, DISCO-DJ normalisation grad^2 phi = delta.
- float64 for gates (`JAX_ENABLE_X64=1`); float32 only for timing/memory benchmarks.
- Field solver functions are pure and jit/scan-able; no global state.
- Gate results are committed as JSON in `results/`, not left on scratch.
- **Memory hygiene** (READ FIRST rules 2-3): never hand a `jnp` array to a host-side diagnostic; startup
  diagnostics must not allocate on device; measure liveness (`jax.live_arrays()`) before guessing at an OOM. Evict
  the previous stop's compiled executables when the schedule advances; pass band filters as arguments, not closure
  constants.

## Output locations (user instruction, 2026-10-01)

`results/` is FLAT: figures and JSON records directly in it, named by topic -- never a subdirectory, never
`results/p_suite` (deleted). Gate JSONs: `results/gate_*.json`, `results/ic_gate_*.json`. Movies and their frames:
`/pscratch/sd/c/cjacobus/hyppm_movies/`. Bulk arrays: `/pscratch/sd/c/cjacobus/hyppm_runs/`. Paths to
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
| `results/` | Flat JSON records, gate results and slurm `.out` logs. |

Archived scripts import live siblings: to run one, `cd archive/investigations` with
`PYTHONPATH=$HOME/LocalPM/investigations` (or move it back -- the manifest gives the original path).

## Environment (Perlmutter)

- Python: `export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH` (this is what every live sbatch
  does). Typical exports: `JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform`.
- Slurm: `-A nyx_g -C gpu -q regular`, 4 GPUs/node; scripts `cd` into `investigations/` before running.
- The old Sherlock setup (`slurm/activate.sh`, `gate.sbatch`, module lists, `$GROUP_HOME` venv, the `jax==0.5.3`
  pin) is archived in `archive/slurm/sherlock/` and does NOT work here.

## Workflow

- Never run compute on a login node; use an interactive GPU allocation or sbatch.
- **Do not run GPU work of any kind, tests included, while a production arm is on the node.**
- Each pytest gate writes its JSON result to `results/`. Gates B/C/E (order split) are known pre-existing failures.
- Before any cleanup, remember most recent work may be untracked by git -- never `git clean`.
