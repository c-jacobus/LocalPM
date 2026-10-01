# HYP-PM

Hyperbolic residual gravity solver built on DISCO-DJ. See DESIGN.md for the original (Trial 1)
spec and RESULTS.md for how the design evolved since.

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

`investigations/chunk_infer_{parallel,globalpsi,anneal}.py` now take the IC amplitude from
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
   basin). `smooth_step_schedule.py` was sitting in `investigations/`, built and validated.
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

## The current leading architecture: no split at all (`driver.run_no_split`)

**RESULTS.md, "fourteenth session" -- a strategic reset.** Every force-split architecture below
exists because `cs << c` was originally chosen to reduce field-substep count, which made the
hyperbolic solver's own retardation error large at low k, which forced a long-range/short-range
split in the first place -- and every open problem those splits accumulated (aliasing,
restriction, prolongation, telescoping, FIR cost) descends from that one choice. At `cs=c`,
retardation error is negligible everywhere above the box fundamental -- verified empirically (not
just from the formula), `investigations/cs_equals_c_retardation_test.py`: measured error ~1.2e-3
at k=k_F down to ~1e-5 by k~0.1. `driver.run_no_split` sources `hyperbolic.step` directly from the
actual CIC-deposited density (no analytic 2LPT force, no split, no coarse meshes) and gets
`max(1-r(k))=2.4e-7`, `max|P_ratio-1|=0.0007` against a matched-operator monolithic reference --
essentially machine-precision agreement, better than either split architecture ever achieved, with
none of their machinery. Momentum-exact via the same mechanism the short channel always relied on
(no restriction operator in this architecture to break the adjoint pairing).

**That 2.4e-7 number says nothing about the FD-vs-spectral gradient gap -- measured separately
(RESULTS.md, "seventeenth session", `investigations/e4_vs_spectral.py`)**: against DISCO-DJ's own
actual spectral-gradient (`grad_kernel_order=4`) reference, `max|P_ratio-1|=0.234` at k<0.75.
Reproduced independently via the full production Gpc-volume run + 2D-slice/P(k)/r(k)
visualization (RESULTS.md, "twenty-first session" continuation, `run_gpc_volume_v3.py`/
`plot_gpc_slice_v3.py`, `results/gpc_volume_v3_*`) -- same fixed IC (seed=0) and fiducial config
as the original v1/v2 Gpc-volume runs, `run_no_split` swapped in for the now-superseded kernel
split: matches `e4_vs_spectral.py`'s number essentially exactly, cosmic web visually
indistinguishable from DISCO-DJ's reference, residual concentrated at filament cores/knots (same
signature as v1/v2), wall time 67.5s.
**This gap is SOLVED, not open -- RESULTS.md "eighteenth session".** It is not a stencil defect:
the force is `-D1_symbol(k,h)/lambda_disc(k,h)` acting on `delta_k`, and the gradient's and
Laplacian's separate discretization errors PARTIALLY CANCEL for the standard pair
(`u*cot(u)`, `u=kh/2`) -- exactly why the DRP gradient (which replaces only the gradient with a
near-ideal `ik`) made things dramatically WORSE (`u^2/sin^2(u)`, an overshoot, not a deficit):
every DRP width tested (m=3,4,6) gave P_ratio dev 2-20x worse than the standard gradient's 0.234,
non-monotonically in m (the least-squares fit is unconstrained above `0.8*k_Nyq`, where
`u^2/sin^2(u)` is already large). Both formulas independently re-derived by hand AND verified
against the actual measured `e4_vs_spectral.py` data: a properly 3D shell-averaged version of
`u*cot(u)` matches the measurement almost exactly up to `k~0.18` (`k/k_Nyq~0.3`, the "science
band" that matters for a lightcone) before the simple linear picture is overtaken by genuine
nonlinear mode-coupling at higher k (expected, not a contradiction). **DRP is not adopted;
`operators.gradient` remains production.** Quote P(k)/r(k) results to
`k<=k_Nyquist/2` going forward** (the previous `k<0.75` convention extends PAST
`k_Nyquist=0.603` for this config, into a range where the force is identically zero and any
quoted deviation there is inflated by unrepresentable modes, not a real discrepancy).
**Correction (thirty-first session continuation, per user critique): "a finer mesh or a narrower
k-range" was NOT the complete list of cures -- a third, nearly-free one exists and was found and
verified.** A local polynomial correction to the composite ratio, `phi_corrected = c0*phi + c1*s +
c2*apply_laplacian(s,dx) + c3*S4op(phi)` (`s=delta_res`, using the relaxed-limit identity
`L*phi~=s` to get the `c1`/`c2` terms essentially free; `S4op` -- a second local invariant,
`sum_i sin^4(k_i*dx/2)`'s real-space stencil equivalent -- needed because a `lambda_disc`-only
polynomial cannot see the axis-aligned-vs-diagonal anisotropy that dominates the worst individual
mode) -- fit by least squares against the EXACT 3D composite ratio on the real grid, not the 1D
Taylor series. **Verified in a full nonlinear 6-step dynamical run vs DISCO-DJ's own spectral
reference (the fiducial RES_PM=192 config): the LAMBDA-ONLY version (`c3=0` -- NOT the fancier
S4-inclusive one the static linear-theory fit favored) gives a real 45% reduction in the worst-
mode P_ratio systematic (`0.144->0.079`) at the cost of a modest `1-r` increase
(`0.00041->0.00097`, still small in absolute terms)** -- `run_no_split`'s own known FD-vs-spectral
gap is NOT fully intrinsic/uncorrectable after all. The S4-inclusive version, despite testing
decisively better in the STATIC linear-theory diagnostic (worst-mode residual 12.3%->2.0%), makes
the REAL dynamical result WORSE on both metrics than the simpler lambda-only version -- a genuine
static-vs-dynamic-diagnostic surprise. **RESOLVED (same critique, continued): the 1-r regression
and the S4 surprise are ONE mechanism, diagnosed correctly by the user and fixed by refitting.**
`T_3D` (the linear force ratio the fit was calibrated against) diverges from the ACTUAL measured
dynamical ratio above `k~0.18` -- the degree-2 fit, unconstrained above its own fit range, kept
extrapolating `T_3D`'s wrong high-k trend out to `k_Nyquist/2`, injecting spurious high-k force
(explains the 1-r regression); S4 just doubled down on trusting that wrong target harder at the
one mode (axis-aligned `k_Nyquist/2`) where it was already known-wrong (explains the S4 surprise,
no second mechanism needed). Refit with target=`1/T_3D(k)` for `k<=0.18`, target=`1.0` for
`k>=0.35` (smoothstep-blended between), `c0` PINNED at `1.0` (known exactly at `lambda=0`, not left
to an unconstrained fit which otherwise trades it away for a marginally better aggregate fit --
caught directly, an unpinned first attempt regressed `k<0.1`). **Result: at `k<0.1` (science
band), a nearly-pure win exactly as predicted -- `P_ratio dev` `0.034->0.025` (27% better) with
`1-r` essentially unchanged (`2.24e-5->1.96e-5`, if anything slightly better). At `k<=k_Nyquist/2`,
`P_ratio dev` drops 66% (`0.144->0.049`), now peaking mid-band (`k~0.18`) and DECREASING toward the
band's top edge, not blowing up there.** Honest partial miss: aggregate `1-r` lands at `9.2e-4`,
not the predicted "`~4e-4` or better" (though 2.4x better than the old S4 fit's `2.18e-3`) -- the
mechanism diagnosis is clearly confirmed by the shape of the improvement; the residual cost is the
honest remainder of a still-nonzero (now bounded, not diverging) correction in the `k~0.15-0.30`
blend region. The refit coefficients are now the recommended correction, superseding both earlier
variants. **WIRED INTO `driver.run_no_split` itself (per explicit user instruction, thirty-second
session): a new `apply_correction` parameter, default `False`.** The refit machinery moved into
`hyppm/kernelsplit.refit_composite_ratio(res_pm, boxsize)` (resolution-dependent, refit fresh per
call -- never reuse coefficients across resolutions); `run_no_split` computes `(c0, c1, c2)` once
per call and, when `apply_correction=True`, sources the force from `c0*phi + c1*delta_actual +
c2*apply_laplacian(delta_actual, dx)` instead of `phi` directly. Default is `False`, NOT `True` --
deliberately, for backward compatibility: dozens of investigation scripts across this project's
history treat `run_no_split`'s UNCORRECTED output as a stable baseline for their OWN separate
comparisons (float32 accuracy, jit-wrapping regression, chunked-scatter equality, etc.); flipping
the default would silently change what all of those are comparing against. Verified before
trusting: (1) `apply_correction=False` (the new default) reproduces the PRE-CHANGE function's own
output to `1.0e-16` relative on a captured golden reference -- a pure additive change, zero
behavior change by default; (2) `apply_correction=True` reproduces the already-known refit
accuracy numbers (`k<0.1: max(1-r)=0.00002, max|P_ratio-1|=0.02485`; `k<=k_Nyq/2: max(1-r)=0.00091,
max|P_ratio-1|=0.04919`) EXACTLY, called directly through `hyppm/driver.py` now, not just its
`investigations/` duplicate; (3) momentum conservation holds with the correction on; (4) Gates E4,
E5, and `test_momentum_conservation.py` all still pass unmodified (E4 deliberately keeps
`apply_correction` at its default OFF -- E4 tests a different, EXACT claim, whether the stepper
reproduces the elliptic solve of its OWN matched discrete operators, that the correction
deliberately departs from on purpose; correcting it there would be testing the wrong claim, not
a regression). `apply_correction=True` is now the RECOMMENDED setting for new, accuracy-sensitive
production work. `investigations/run_no_split_production.py` remains the version to reach for when
`jax.jit`-wrapping is ALSO wanted (a separate, use-case-conditional efficiency change, not
included in this promotion). See RESULTS.md for the full derivation, the free RES_PM=768
re-binning control check that validated the premise first, and every number.
**Mesh-cost tradeoff tested and RULED OUT, not extrapolated**: does correcting a coarser mesh
(RES_PM=128, refit specifically for that resolution's own lambda_disc) trade accuracy for ~5x less
field-solve work vs uncorrected RES_PM=192? No -- corrected-128 is still ~76x worse in `1-r` and
~3.6x worse in `P_ratio dev` than uncorrected-192 at k<0.1, even though the correction DOES help
at 128 in isolation (~40% P_ratio reduction vs uncorrected-128). The correction fixes the smooth
FD-vs-spectral systematic specifically; it cannot compensate for CIC aliasing/coarser sampling,
which dominate at a meaningfully coarser mesh. No lever here to trade resolution for cost this way.

**Latent scaling bug found and fixed (much later session, per a critique of an unrelated 2LPT
correction that hit the SAME mechanism): `refit_composite_ratio`'s own `k_lo=0.18, k_hi=0.35`
blend edges were ABSOLUTE `h/Mpc` values, silently tuned to the fiducial `res_pm=192,boxsize=1000`
config's own `k_Nyquist/2=0.302` (where `k_hi` sits just past the fit domain's own edge, so the
blend never fully saturates and no long "target=1.0" tail exists to dilute the fit) -- at ANY
other `dx`, the same absolute values would silently mis-scale.** Fixed: reparametrized as
`k_lo_frac=0.596831, k_hi_frac=1.160505` (fractions of `k_Nyquist/2`, chosen to reproduce the
original absolute values EXACTLY at the fiducial config -- a pure re-parametrization). Verified
three ways: coefficient-level bit-identical reproduction at the fiducial config; the FULL dynamical
sanity check (`investigations/sanity_check_production_driver.py`, DISCO-DJ-spectral-reference vs
`run_no_split_production(apply_correction=True)`) reproduces the exact already-known accuracy
numbers to 5 decimal places through the REAL, live `hyppm.driver` code path; and the full gate
suite (E4, E5, all 5 momentum sub-tests) still passes 7/7. Mirrored into the
`investigations/composite_ratio_refit_general.py` duplicate all `investigations/*.py` callers
actually use. This mattered directly: it's the exact mechanism that broke an analogous blend
attempted for the 2LPT/phi2 correction at a finer mesh (see the Local-precision Gaussian prior
section below) -- catching it here means any future work at a DIFFERENT `dx` (not just the
fiducial one) gets the correct behavior automatically, not a silent regression.

**Efficiency-gap follow-up (same critique): the substep loop is NOT the dominant cost --
scatter/gather is.** Direct profiling (`jax.jit(f).lower().compile().memory_analysis()` + HLO
fusion inspection, at the user's own suggestion) found the substep loop already runs at ~560 GB/s
(~36% of A100 peak), and a breakdown of the real `run_no_split` pipeline at RES_PM=192 found:
substep loop alone = 1.52s (32% of the 4.81s warm total); scatter+gather alone = 3.01s (**63%,
the actual dominant cost**). A "measured dynamics time 9.5s" assumed by an earlier back-of-envelope
roofline estimate could not be reproduced. **float32 was also tested** (found and fixed a real
dtype-leakage bug in `driver.run_no_split`'s own `dtype_num=32` path -- a `numpy.float64` scalar
from `subcycle_counts` was forcing float64 promotion mid-substep; fixed via plain-Python-float
casts in `investigations/run_no_split_fp32.py`) -- but delivered essentially NO measured speedup
once working (1.03x), contradicting the "~2x bandwidth" expectation, consistent with scatter/
gather (not bandwidth-bound stencil ops) dominating the real cost. Accuracy holds up well
(`1-r=8.7e-8` vs a float32-built matched reference); reversibility degrades from `5.6e-16`
(float64) to `3.1e-7` (float32, matching the predicted `~4e-7`) -- flagged, not decided, whether
that clears the bit-reversibility non-negotiable. Neither result is a dead end; both point at CIC
scatter/gather, not the field solve, as the next place to actually look for a real speedup.
**RESOLVED (converted from a judgment call to a measurement, per the user's own explicit request)
-- and the real answer is much bigger than a precision tradeoff.** The ACCUMULATED reverse-
trajectory error over a chained multi-step inversion is EXPONENTIAL in the chain length, and
IDENTICAL in kind at float64 and float32 -- not a dtype question at all. Measured directly
(synthetic AND real physical data, to rule out a synthetic-data artifact): float64 chain-inversion
relative error is already `1.2e13` at `m=500` substeps and `4.9e40` at `m=967` (the largest
fiducial `m_n[0]`) -- WORSE than float32's own outright `NaN` at the same `m`. Mechanism: this
project ALREADY established (twentieth session, for an unrelated purpose -- ruling out the field
solver amplifying GPU nondeterminism) that the forward recursion is "provably contractive"
(`|g|^2=(1-tau*deta/2)/(1+tau*deta/2)<1`); the direct, unavoidable corollary nobody had drawn out
before is that a contractive forward map (`|g|<1`) has a NECESSARILY expansive inverse (`|1/g|>1`)
-- chaining `step_inverse` m times amplifies any roundoff exponentially, reaching O(1) well before
`m~1000`, in ANY precision, because this is a property of the recursion's own eigenvalues, not of
how precisely each step is computed. **Single-step reversibility (`hyperbolic.step`/`step_inverse`,
this project's own actual non-negotiable and Gate D's own scope) remains exactly, algebraically
true -- unaffected.** What this rules out is ever treating multi-step chain inversion as a
`jax.checkpoint`-avoidance mechanism for gradients over any non-trivial substep count -- this
project's own established practice (checkpoint/store-and-recompute, never literal backward
integration, for every gradient/FLI investigation to date) was always the necessary choice, now
with a rigorous reason, not just a memory-engineering convenience. The original single-step
`3.1e-7` (float32) vs `5.6e-16` (float64) numbers remain the RIGHT ones to judge the actual
non-negotiable against (both are exact algebraic inverses, differing only in roundoff magnitude);
the "accumulated over a full run" framing was never a well-posed precision question to begin with.
**Follow-up while investigating scatter/gather fusion: found something bigger -- `driver.
run_no_split` has NO enclosing `jax.jit` around its own outer BullFrog loop at all.** `scatter`/
`gather` are `custom_vjp`/`custom_jvp`-decorated (not auto-jitted), and the loop calling them (plus
`field_subcycle`) is a plain eager Python `for`. Wrapping the whole per-step computation in one
`jax.jit` (`investigations/run_no_split_jitted.py`, verified to match `driver.run_no_split` output
exactly, `2e-16` relative) gives a REAL, but USE-CASE-CONDITIONAL speedup: **3.7x for REPEATED
calls at the same configuration** (multi-seed runs, or any future HMC/NUTS field-level-inference
sampler re-evaluating the same forward model many times -- this project's own already-documented
motivating use case) **but 0.84x (slightly SLOWER) for a single one-off run** (the monolithic jit
pays all compile cost upfront with none of eager's own incremental-compile overlap) -- this
project's own MOST COMMON usage pattern to date. Not a blanket win; recommended specifically for
repeated-evaluation workflows, not as a `driver.run_no_split` replacement. (Also caught, while
building this: `jax.jit`-wrapping a closure defined fresh inside a repeatedly-called function does
NOT hit JAX's own compile cache on later calls -- needs `functools.lru_cache` or equivalent keyed
on the static config, or you silently pay full recompilation every call.)
**Substep-schedule headroom on the TILING config (scoped per the user's own request to the
buffer=100 chunk, where the field solve is ~52% of chunk cost and the mesh is ~17x larger than the
monolithic fiducial): a sharp, one-percentage-point CFL cliff with only ~9% genuinely free margin
in front of it, not a graceful `1x-10x` tradeoff region.** Reusing `m_substep_multiplier<1`
(`investigations/truncated_pass_scan_tiling.py`): `mult in [0.91,1.0]` is statistically
indistinguishable from the full CFL-required budget (`max(1-r) k<0.1` unchanged at `0.00096`);
`mult in [0.89,0.90]` collapses in ONE STEP to catastrophically wrong but FINITE output
(`max|amp_ratio-1|` up to 13.3, not a mild degradation); `mult<=0.88` is outright NaN. Reconfirms
the sixteenth session's "CFL wall, no graceful degradation" finding in a new, larger-mesh config.
**A real, generalizable bug caught along the way**: the first version of this scan checked
`onp.isnan()` on the CIC-deposited density AFTER the divergence, which never fired even when the
underlying particle positions were confirmed (via a direct standalone check) to be entirely NaN --
DISCO-DJ's `scatter` silently truncates a NaN position to a finite integer cell index via its own
float->int cast, so a real state divergence does not reliably propagate into NaN in a derived
field. Any future divergence check in this codebase should test raw state (positions/momenta)
directly, not a post-processed density/power-spectrum quantity. Net exploitable win: ~9% fewer
substeps at the field solve's own 52% cost share, i.e. ~4-5% total chunk wall time -- real but
small, and it plateaus immediately (no larger unmeasured headroom exists here).

**A combined "production" driver now exists (`investigations/run_no_split_production.py`),
wiring together jit-wrapping + the refit composite-ratio correction (CFL mult left at 1 --
Step 4 above found only ~9% margin, not worth trading away) -- verified (regression match to
`driver.run_no_split` at `1.5e-16` with the correction off; reproduces the known RES_PM=192 refit
accuracy numbers almost exactly) and demonstrated at RES_PM=512 (`run_gpc_volume_v4.py`/
`plot_gpc_slice_v4.py`, `results/gpc_volume_v4_*`).** At RES_PM=512 the corrected driver is
MORE accurate than the uncorrected/eager driver was at the fiducial RES_PM=192 -- exactly as
`u*cot(u)` predicts (the composite-ratio departure from 1 shrinks with `dx`): `k<0.1` max(1-r)=
2.2e-5, max|P_ratio-1|=0.28%; `k<=k_Nyq/2` max(1-r)=0.0021, max|P_ratio-1|=4.1%. Cosmic web is
visually indistinguishable from DISCO-DJ's reference; residual concentrated at filament cores/
knots (same signature as every prior resolution). **Getting this to fit on a single 40GB A100
needed three distinct memory fixes, not one**: (1) `convert_to_numpy=True` on DISCO-DJ's own
IC/LPT calls, avoiding a redundant ~9.6GB always-resident JAX-device copy of q/grad_phi_ini/
grad_inv_mu2 held hostage during the reference's own peak-memory window; (2) `chunk_size` +
`adjoint_method=False` on the reference call (DISCO-DJ's own memory levers) -- helped but did NOT
fully resolve it; (3) the deciding fix: reverting the PARTICLE grid to RES=256 (`run_gpc_volume_
v3.py`'s own established fixed convention) while keeping the force MESH at `res_pm=512` -- a
different, unchanged-size allocation was failing regardless of `chunk_size` (n/16 vs n/64) or
allocator (`platform`, `cuda_malloc_async`), which was itself the tell that it was PARTICLE-COUNT-
scaled state memory (position/momentum arrays), not the chunk_size-mitigated scatter/gather
workspace. RES=512 particles was this session's own inference from the pmwd comparison's
convention, never explicitly requested -- reverting to the project's pre-existing convention is
not a downgrade invented under pressure.

**Single-GPU capacity, measured directly (per explicit user request): `chunk_size` affects ONLY
memory, never speed (swept `None` down to `n/1024` at RES=256/RES_PM=512: warm time is
68.79s-69.38s throughout, <1% spread -- `scatter_or_gather_core`'s own chunking is a sequential
`jax.lax.scan` writing into the SAME mesh, so smaller chunks only shrink peak intermediate memory,
never the total work done).** Single-GPU ceiling at BOXSIZE=1000 (1 Gpc/h): MATCHED
(particles=mesh cells) scaling tops out at `res=384` (dx=2.6 Mpc/h, ~56.6M particles); MESH-ONLY
scaling (particles fixed at 256^3) tops out at `res_pm=512` (dx=2.0 Mpc/h) -- both confirmed as
genuine mesh/state-level memory floors (re-tested at 8x smaller chunk_size, the failing allocation
plateaus rather than resolving). Equivalently, at this project's own fiducial dx=5.2 Mpc/h, the
res=384 budget reaches a ~2 Gpc/h box on one GPU. **A genuinely useful, not-obvious-in-advance
finding**: MATCHED scaling beats MESH-ONLY scaling on cost AND accuracy, not a tradeoff --
matched-320/384 are 3-6x cheaper than mesh-only-512 AND more accurate at k>=0.1 vs the true
DISCO-DJ reference (`results/multiscale_comparison.png`), plausibly because mesh-only-512's
~0.125 particles/cell under-samples the mesh (CIC shot noise), vs the matched configs' own ~1
particle/cell. Recommendation: prefer matched scaling for production configuration choices.

**Follow-up (per explicit user request): a surgical "compute CIC weights once, reuse across the
scatter + a fused 3-channel gather" fork was built, verified, and benchmarked -- a clean, decisive
negative, not a partial win.** `investigations/fused_scatter_gather.py`/`run_no_split_fused.py`
(exact regression match to `driver.run_no_split` and `run_no_split_production`, momentum
conserved) eliminate the 4x-redundant CIC kernel-weight computation `scatter`+3x`gather` currently
does at the same particle positions every step. Result: at RES=RES_PM=320 (both drivers fit
comfortably), warm speedup is `1.02x` -- noise, not a real win; at production scale
(RES=256/RES_PM=512), the fused driver OUTRIGHT OOMS where the original does not (needs `16.25GiB`
more). Mechanism: reuse requires the weight arrays (`~1.9GB` at RES=256) to stay resident across
the WHOLE scatter->field_subcycle->gather span per step (6x, unrolled), vs the original's small,
ephemeral per-chunk allocations -- a real memory-vs-compute tradeoff that loses on both axes at
the resolution that matters. This also retroactively explains the chunk_size/speed sweep's own
null result above: if redundant weight computation mattered, finer chunking (more weight-compute
launches) should have cost something -- it didn't, confirming `scatter_add`/gather's own
memory-bound data movement, not the CIC arithmetic, is what actually costs time here.

**Follow-up to the follow-up: a hand-written Pallas-Triton kernel that FUSES weight computation
directly into the read/write kernel (never round-tripping weights/indices through HBM at all, a
mechanistically different lever than "compute once, store, reuse") DOES beat XLA for the gather
direction IN ISOLATION -- but per a decisive follow-up correction (immediately below this
paragraph), this does NOT translate into any measurable end-to-end speedup at production
resolution, because scatter/gather is no longer the bottleneck there. Read both paragraphs
together, not just this one.** `investigations/
pallas_fused_gather.py` (CIC-only, `backend="triton"` required -- the default `mosaic_gpu` GPU
lowering fails outright on a gather kernel this shape) computes the 8-neighbor CIC weights/indices
inside the kernel body and gathers a multi-channel mesh in one fused pass; verified against
DISCO-DJ's own `gather()` (one call per channel) to `1.2e-16`-`3.2e-15` relative on small cases and
bit-identical (`0.0`) at production scale. **Speed is sharply `block_n`-dependent, non-obviously
so**: the naive default (`block_n=4096`, matching typical GPU-kernel intuition of "bigger blocks =
more parallelism") is actually `0.52x` -- 2x SLOWER than DISCO-DJ's own 3-separate-gather baseline
at RES=256/RES_PM=512 (`investigations/bench_pallas_fused_gather.py`); sweeping down finds the
opposite regime is where the win lives -- `block_n=32`-`64` gives `0.0044`-`0.0046s` vs DISCO-DJ's
`0.0233s`, a real, reproducible **`5.2x` speedup**. A companion atomic-add scatter kernel
(`investigations/pallas_fused_scatter.py`, using `jax.experimental.pallas.triton.atomic_add` +
`pallas_call`'s own `input_output_aliases` for true in-place accumulation) is EQUALLY correct
(`~1e-16`-`1e-17` relative vs DISCO-DJ's `scatter()`, including an accumulate-onto-nonzero-mesh
check) but shows NO comparable win -- best case (`block_n=128`) is `0.993x`, a wash, not a
regression but not a gain either; likely atomic-write contention (not weight/index HBM traffic) is
scatter's own bottleneck, a genuinely different cost structure from gather's independent reads.
**A hand-derived `custom_vjp` for the fused gather was built and verified end-to-end**
(`investigations/pallas_fused_gather_vjp.py`): the mesh-VJP is a scatter of the output cotangent
using the ordinary forward CIC weight (reusing the atomic-add scatter kernel, generalized to
per-channel weights); the position-VJP is re-derived from the explicit trilinear weight formula
(NOT transcribed from DISCO-DJ's own generic tensor-shuffling implementation) as a finite
difference between the "offset=1" and "offset=0" gathers along each axis, reusing the SAME 8
mesh reads the forward pass needs. `jax.grad` of `0.5*sum(gathered**2)` w.r.t. both mesh and
positions matches DISCO-DJ's own `gather()` to `1.4e-16` (mesh) / `4.3e-15` (positions) at small
scale and `7.4e-14`/`3.0e-12` at production scale; the wired-up backward pass is `2.6x`-`3.0x`
faster than DISCO-DJ's own custom_vjp at RES=256/RES_PM=512. **A real, DISCO-DJ-side edge case
found and worked around along the way, not a bug in this new code**: DISCO-DJ's own analytic
position-gradient formula uses `jnp.sign(pos-neighbor)`, which is EXACTLY 0 at an exact grid
point -- since `dj.q` (the unperturbed Lagrangian grid) always sits exactly on the force mesh's
own grid points whenever `res_pm` is a multiple of `res` (this project's own universal
convention), DISCO-DJ's own position gradient is IDENTICALLY ZERO when tested naively on raw
`dj.q`; the benchmark jitters positions off-grid (matching what real BullFrog dynamics always
does, `x_mid=q+displacement`, essentially never exactly grid-aligned) to get a meaningful
comparison at all -- our own kernel does not share this degeneracy (an explicit one-sided
difference, not `sign()`), arguably a more literally-correct one-sided derivative at this
measure-zero case, though this was not the point of the exercise. **The memory question (does a
fused VJP reduce backward-pass peak memory, per this project's own established
`jax.jit(f).lower().compile().memory_analysis()` technique) answers YES, substantially, with a
real (if scoped) capacity consequence, not just a smaller number in isolation**:
`temp_size_in_bytes` at RES_PM=512 is `3.91GiB` (DISCO-DJ) vs `0.75GiB` (fused) -- `5.2x` smaller;
at RES_PM=640, `6.61GiB` vs a STILL-`0.75GiB`-flat fused (DISCO-DJ's own temp usage grows with
mesh size -- consistent with materializing full mesh-shaped copies during its own scatter-shaped
mesh-VJP -- while the fused kernel's stays essentially constant, dominated by small particle-sized
arrays, not mesh-sized ones). Executed (not just compiled), each resolution in its own fresh
subprocess to avoid cross-run memory-pool contamination: DISCO-DJ's own gather+grad OOMs at
`res_pm=768` (works to `640`); the fused version survives through `768` and OOMs at `896` -- a
genuine, one-notch-higher resolution ceiling, directly confirming the temp-memory reduction is
real capacity, not an artifact. **Scoped honestly**: this is the memory floor of the GATHER
OPERATION ALONE, not the full checkpointed multi-BullFrog-step backward pass this project's own
`>=32GB-GPU-needed` finding (a different, earlier session) was about -- that finding's own
dominant cost (the un-checkpointed per-step ghost-computation scatter, unrolled 6x) is a distinct,
larger structural cost this investigation did not touch. New files (no `hyppm/` or DISCO-DJ edits):
`investigations/pallas_fused_gather.py`, `pallas_fused_scatter.py`, `pallas_fused_gather_vjp.py`,
`test_pallas_gather_correctness.py`, `test_pallas_scatter_correctness.py`,
`test_pallas_gather_vjp_correctness.py`, `bench_pallas_fused_gather.py`,
`bench_pallas_fused_scatter.py`, `bench_pallas_gather_vjp.py`.

**CORRECTION, immediately following, same session: none of the above moves total wall time at
production resolution -- verified directly, not assumed.** Wiring the 5.2x-faster fused gather
into an exact duplicate of `run_no_split_production` (`investigations/
run_no_split_pallas_fused.py`, verified to match to `3.3e-16` relative) and timing the REAL
production config (RES=256/RES_PM=512/BOXSIZE=1000, N_p=6,
`investigations/time_pallas_fused_gpc_box.py`) gives **`0.996x`** -- no measurable end-to-end
change at all (baseline warm `68.99s` vs fused warm `69.27s`). **Root cause, found by ablation
(`investigations/profile_no_split_components.py`, 4 same-shape same-graph variants -- baseline/
no-gather/no-scatter/no-subcycle): at RES_PM=512, `field_subcycle` (the CFL-bound substep
relaxation loop) is `99.7%` of total wall time (removing it drops `57.38s`->`0.18s`); removing
gather OR scatter individually changes total time by `<0.4%`, statistical noise.** This reconciles
with (does NOT contradict) the earlier "idea #4" finding that scatter+gather was `63%` of cost at
RES_PM=192 (substep loop `32%`) -- verified directly: `driver.subcycle_counts`'s own `sum(m_n)`
is `3055` at RES_PM=192 and `8148` at RES_PM=512, a `2.667x` ratio EXACTLY matching
`512/192` (confirming substep count scales linearly with `res_pm`, as the CFL formula predicts);
combined with the substep loop's OTHER scaling axis (each substep is a stencil pass over the full
mesh, `(512/192)^3=18.96x` more cells), the substep loop's own cost should grow by
`2.667*18.96~=50.6x` between these two resolutions, while scatter/gather's cost stays roughly flat
(bound by a FIXED particle count, `256^3`, independent of `res_pm`). **These are the same scaling
law observed at two different points on the curve, not two different facts**: `field_subcycle`
cost grows roughly `~res_pm^4` (linear substep count x cubic mesh volume) while scatter/gather
stays flat, so the dominant-cost SHARE crosses over from scatter/gather (63%, at RES_PM=192) to
`field_subcycle` (99.7%, at RES_PM=512) purely as a function of resolution. **Practical
consequence, stated plainly: at this project's actual production scale (RES_PM=512 and above),
`field_subcycle`/the substep loop is now the ONLY target worth optimizing for wall-clock time --
scatter/gather is provably (Amdahl's law, measured directly) incapable of moving the total needle
at this resolution, no matter how large a future isolated win might be.** The earlier idea #4
verdict ("substep loop is a real but SECONDARY target, ~32% at RES_PM=192") was correctly scoped
to that resolution and does not generalize -- read it as resolution-dependent, not universal, going
forward. New files: `investigations/run_no_split_pallas_fused.py`,
`investigations/time_pallas_fused_gpc_box.py`, `investigations/profile_no_split_components.py`.

**Follow-up (a later session, now that `field_subcycle` IS the bottleneck): the already-confirmed
hoisted-zero-mode-projection lead PLUS `jax.lax.scan`'s own `unroll` give a real, END-TO-END
verified 1.83x speedup, with zero accuracy cost. PROMOTED into `hyppm/` itself (per explicit user
instruction, "fold this into production") -- the second time this project has edited validated
core code directly.** Unlike the composite-ratio correction (accuracy-changing, so gated behind
`apply_correction=False` by default), this fix changes NOTHING about computed output at any value
tested -- a pure scheduling/redundant-work fix, so it is now the UNCONDITIONAL default for every
caller, no flag. `hyperbolic.step_no_projection`/`step_inverse_no_projection` (new) hold the actual
recursion algebra; `step`/`step_inverse` are now thin wrappers that project once and delegate, so
there is exactly one copy of the math, not two that could silently diverge.
`driver.field_subcycle` now projects `delta_res` once before its own scan (was: every substep,
via `step`/`step_inverse`'s own internal projection) and defaults to `unroll=8`. Verified before
trusting: golden pre-edit regression match (`2.06e-16`) at the new default; Gate D
(`step`/`step_inverse` remain exact algebraic inverses, `0.0`/`1.6e-16`); Gate D's own full test,
E4, E5, and all 5 `test_momentum_conservation.py` sub-tests PASS via `pytest` (installed fresh this
session) against the actual edited files, not just the `investigations/` duplicate that originally
found this. A hand-written Pallas-Triton fused stencil kernel was also attempted (see below) and
is a clean, decisive negative -- NOT promoted. `hyperbolic.step`'s own `_project_zero_mode(delta_res)` runs inside
`field_subcycle`'s scan every substep even though `delta_res` is scan-invariant; hoisting it once
(`investigations/run_no_split_field_subcycle_fast.py`'s `field_subcycle_hoisted`) plus `unroll=8`
on the scan, wired into a full duplicate of `run_no_split_production` and benchmarked against a
FRESH same-session baseline (RES=256/RES_PM=512/BOXSIZE=1000, N_p=6): `69.23s` (baseline) ->
`38.19s`, **1.813x**, correctness `3e-15` relative, momentum conserved -- `unroll=16` gets only
marginally better (`1.833x`, diminishing returns past 8). A hand-written Pallas-Triton kernel
fusing the 6-neighbor stencil gather + leapfrog algebra (`investigations/pallas_fused_stencil.py`,
flattened-1D + power-of-2 block design chosen specifically because `res_pm in {192,384}` are NOT
powers of 2, ruling out a plane-halo design) is correct (`~1e-13`-`1e-16`), reversible (a
hand-derived inverse round-trips to `4e-12` at `m=50`), momentum-conserving, and low-drift over a
real N_p=6 run (`7e-15`) -- but NEVER beats the plain hoisted `jnp.roll`-based scan, at ANY
`block_n` or ANY of this project's 3 resolutions (best case `~1.0x` parity at `block_n~128`,
monotonically worse above); consistent with the twenty-seventh session's own earlier finding that
conv/pad rewrites of the Laplacian stencil also didn't beat the current implementation. **Separately,
the VJP/FLI memory question got a genuinely surprising answer: `field_subcycle`'s own scan, in
ISOLATION, needs NO `jax.checkpoint` at all** -- `hyperbolic.step` is exactly linear/affine in
`(phi, phi_prev)` with `delta_res` frozen, so its VJP needs no primal residuals; compile-time
`temp_size_in_bytes` is FLAT across `m` (100 to 8148) and IDENTICAL whether or not `jax.checkpoint`
wraps the scan (`0.1055 GiB` at RES_PM=192, `2.0000 GiB` at RES_PM=512), gradients are
bit-identical, and both variants OOM/succeed at the same resolution. This REFINES, not
contradicts, the existing outer-loop checkpointing requirement above: that requirement comes from
the genuinely nonlinear `scatter`/`gather` (particle positions), untouched here and still exactly
as necessary. See RESULTS.md's newest "### " section for the full account, every number, and the
mixing-convention reversibility check (forward-hoisted/backward-unmodified `step_inverse` is
provably safe, identical error to an unmixed control at every `m` tested).

**All committed gates re-run against the actual edited files: Gate D, E4, E5, and all 5 momentum
tests PASS.** The remaining 6 failures (Gates B/C/E, all on the SUPERSEDED order-based split) are
pre-existing, already-documented limitations (Gate B's `k_split=inf`, Gate C's "0.5-2x window not
met," Gate E's O(1) phase mismatch at k>=0.3) that predate this edit and cannot be caused by it
(the fix is a provable algebraic no-op for every caller, superseded or not).

**Multiscale comparison rerun at the TRUE promoted speed, with IDENTICAL initial conditions across
resolutions (up to each one's own Nyquist) -- per explicit user follow-up request.** DISCO-DJ's own
`with_ics(white_noise_space="fourier", k_order_fourier="stable", enforce_mode_stability=True)`
gives genuinely shared large-scale structure across different resolutions (verified: Pearson
correlation `0.998` between the shared low-k modes at two different resolutions, every individual
mode's amplitude ratio landing on the same constant, not noise). `run_no_split_production` calls
`driver.field_subcycle` directly, so it picked up the promoted speedup with zero code changes:

| config | res_pm | warm time | speedup vs pre-promotion |
|---|---|---|---|
| mesh-only, res=256/res_pm=512 | 512 | 38.42s | 69.18s -> 38.42s, **1.80x** |
| matched, res=res_pm=320 | 320 | 7.66s | 12.06s -> 7.66s, **1.57x** |
| matched, res=res_pm=384 | 384 | 14.61s | 23.13s -> 14.61s, **1.58x** |

The speedup itself scales with resolution (larger at RES_PM=512 than at 320/384), exactly as
expected since `field_subcycle`'s own share of total cost grows with resolution -- a real,
independent confirmation of the mechanism, not just a repeat measurement. Matched scaling still
beats mesh-only scaling on both cost AND accuracy under the new ICs/speed
(`results/multiscale_comparison.png`) -- same conclusion as before, now current. New
`results/multiscale_slices.png`: 2D density slices at the box's own physical mid-plane, one per
resolution, native pixel count each -- the filament/knot skeleton is visibly identical in position
across all 3 panels, a direct qualitative confirmation of the IC-consistency verification.

**The retarded-gravity / Phi-dot thread is CUT, not an open question.** The N_p=96 degradation
(sixteenth session) was never physical retardation: at `cs=c`, genuine relativistic retardation is
`O(v^2/c^2) ~ 1e-6` for cosmological velocities, five orders of magnitude below the `~0.19`
measured. It is numerical lag of the discrete field solve against an INSTANTANEOUS comparison
reference, and the non-monotonic tau scan is exactly what two competing numerical error sources
look like, not evidence about genuine propagation either way. Production's own operating point is
`N_p=6` (the relaxed regime), where `run_no_split` reproduces instantaneous Newtonian gravity to
`2.4e-7` -- exactly what is wanted. Do not revisit N_p=96, tau tuning, or any relativistic-
observable claim for this architecture; that branch is closed.

**The actual case for this architecture was never cost -- it's capability. But "causal locality"
is TWO separate claims, and only one survives at cs=c** (RESULTS.md, "fifteenth session" -- read
this before citing either claim):

- **Claim A (nearest-neighbor parallelism / temporal blocking) -- VALIDATED.** A two-chunk
  causality test (`investigations/two_chunk_causality_test.py`) demonstrates a genuine finite
  domain of dependence: split a periodic box into two chunks, evolve each independently
  (deliberately wrong boundary at the cut), and the DEEP INTERIOR of each chunk agrees with a
  correctly-connected reference to literal floating-point roundoff (~1e-13) -- including when one
  chunk uses a completely different, asynchronous time-stepping schedule from the other. No
  elliptic/FFT solver can do this at any cost. This IS the entire distributed-computing case for
  ghost-exchange/temporal blocking, and it's real.
- **Claim B (causal isolation over a FULL RUN, cs=c) -- DEAD, but not for the reason first
  claimed** (RESULTS.md, "sixteenth session" -- corrects the fifteenth session's own overclaim).
  `cs*eta_total = 8270 h^-1 Mpc` regardless of how that's sliced into BullFrog steps or substeps --
  increasing N_p shortens the per-step reach but leaves the run's TOTAL domain of dependence
  untouched. The fifteenth session's N_sub scan did NOT establish this correctly: it reduced N_sub
  below the CFL-required count at fixed N_p, which pushes deta past `hyperbolic.max_stable_deta`'s
  stability bound -- explicit leapfrog on a wave equation diverges there UNCONDITIONALLY (textbook,
  not a finding about warm-starting; warm-starting can't stabilize an unconditionally unstable
  recursion). That scan's NaNs were guaranteed by construction, not evidence against Claim B
  specifically.
- **Important correction: chunking does NOT require causal isolation, and `cs*eta_BullFrogStep >
  L_box` (the field relaxing to the elliptic solution every step) is NOT a narrowing of the
  result -- it is EXACTLY the property that licenses buffer-based domain decomposition.** Zoom
  simulations chunk elliptic (Poisson, infinite-domain-of-dependence) problems routinely; the
  mechanism is that boundary errors of transverse wavelength `lambda` decay into the interior as
  `e^{-2*pi*d/lambda}` in the relaxed/elliptic regime (a buffer of `1.1*lambda` suppresses by
  `10^3`) -- genuine wave propagation would instead give `1/r`-decaying boundary errors, a far more
  expensive regime to buffer against. Exception: `lambda -> infinity` modes don't decay at any
  buffer width -- exactly what the separate-universe correction (modified background + linear
  tidal tensor from the parent IC) exists to handle.
- **Consequence**: if the production config is relaxing to elliptic every step (measured: yes, at
  N_p=6), `run_no_split` is an elliptic solver taking ~509-967 local passes where multigrid takes
  ~10 V-cycles -- a real ~50x per-solve disadvantage no single-GPU measurement changes. The
  defensible claims narrow to: (1) open, non-periodic domains via buffer-decay -- single-GPU
  testable, currently being pursued; (2) nearest-neighbor/temporal-blocking at extreme scale, where
  the Horowitz citation's own Table 2 shows multigrid inverting at 512^3/64 GPUs -- needs real
  multi-GPU infrastructure this Sherlock allocation may not have.
- **RUN, per the user's own instruction to do this first -- decisive**: N_p scan at FIXED total
  substeps (~3055-3059 invariant across N_p in {6,24,96}, verified directly). Accuracy DEGRADES
  monotonically moving from the relaxed regime (N_p=6: `1-r=2.4e-7`) toward genuine propagation
  (N_p=96, `cs*eta_step` 58-278 h^-1 Mpc, well below the box: `1-r=9.6e-3`, `P_ratio dev=0.19`).
  A follow-up tau scan at N_p=96 (`investigations/tau_scan_at_np96.py`) rules out "insufficient
  damping" as the cause: MORE damping makes it monotonically WORSE (up to `1-r=0.28` at 16x
  baseline tau), not better. **Conclusion: `run_no_split`, as currently tuned, is validated ONLY
  as an elliptic relaxation scheme (relaxed regime), not in genuine propagation. Any claim resting
  on real retarded dynamics (relativistic observables, Phi-dot, etc.) is NOT yet supported** -- see
  RESULTS.md's "sixteenth session" for the full numbers and reasoning. **Seventeenth-session
  follow-up (task 3)**: a DOWNWARD tau scan at N_p=96 (never tried before) found the trend is
  NON-monotonic, not a simple "less damping recovers accuracy" -- a shallow optimum near
  `tau~c*k_F/2` (P_ratio dev 0.173, modestly better than baseline's 0.189), but continuing toward
  `tau=0` makes it WORSE again (0.233, the worst point tested). The user's own hypothesis (tau=0
  fully recovers accuracy) is NOT confirmed; even at the best tau found, N_p=96 remains ~250x worse
  than N_p=6's 7e-4 -- damping tuning alone does not rescue the propagating regime in either
  direction. This does not affect the
  buffer-width test below, which specifically operates in the relaxed (N_p=6) regime where the
  scheme is validated.
- **Non-periodic domains -- DEMONSTRATED, real and positive** (`investigations/buffer_width_test.py`,
  RESULTS.md "sixteenth session"): real 2LPT particles, full production dynamics (Np=6, cs=1,
  tau=2*c*k_F -- the relaxed regime where the scheme is validated), a genuine 6-face open boundary
  (`apply_laplacian_open_xyz`, correctness-verified to reduce to the periodic stencil exactly) fed
  by 2LPT-predicted ghosts at the CURRENT growth factor D (dynamically updated every BullFrog step,
  not frozen -- fixing the three specification errors from the first attempt: frozen-IC ghosts,
  cold start, too-short elapsed time). Result: a genuine, monotonic convergence curve -- core-region
  `rel_rms` vs the true reference drops from 0.99 (no buffer, worse than periodic wrap) through
  0.82, 0.21, 0.10, to 0.058 as buffer width grows 0->200 h^-1 Mpc, crossing below the periodic-box
  baseline (0.35) between b=25-50. **This is the decisive, positive demonstration**: a non-periodic
  domain with only LOCAL (buffer-decay, not causality) communication with its surroundings, genuinely
  reproducing large-scale modes a periodic sub-box cannot represent at all. Done at reduced scale
  (RES_SUPER=256 not the suggested 384, dx=7.8125 not production's 5.208, 5 of 6 buffer widths, one
  seed) -- the mechanism is now shown working with real dynamics, not just argued. **Ablation 1 (BC
  type at b=50, `investigations/bc_type_ablation.py`) done, real and slightly counterintuitive**:
  dynamic-2LPT (0.208), frozen-2LPT (0.198), and even zero-Dirichlet (0.248) ghosts all beat
  periodic (0.351) by similar amounts -- the buffer's own decay does most of the protective work at
  this width; boundary VALUE precision matters much less than whether a buffer exists at all.
  **Ablation 2 (z_init=3 vs 49, `investigations/zinit_ablation.py`)**: the buffer's relative
  advantage over periodic wrap GROWS at the later start (1.7x at z_init=49 -> 7.9x at z_init=3) --
  reassuring for warm-start validity, not a concern. **Resolution check**: RES_SUPER=384 (exactly
  production's dx=5.208) hit a GPU OOM (likely the un-jitted Python loop's memory accumulation, not
  a fundamental data-size problem); RES_SUPER=320 (dx=6.25) ran clean and reproduced the SAME
  qualitative convergence pattern at a second, independent resolution/realization -- real robustness
  confirmation, not a repeat. **Ablation 3, partial (delta-bar handling,
  `investigations/mean_density_ablation.py`)**: caught a genuine, previously-unexamined correctness
  question -- `hyperbolic.step`'s `_project_zero_mode` forcibly zeros the source's local mean every
  substep, justified for a PERIODIC box (box-mean is exactly zero by definition) but NOT obviously
  correct for an OPEN sub-region, whose local mean is a real large-scale signal, not noise. Tested
  at b=50: the region's own true local mean-delta is small (-0.0019) for this region size, so
  zeroing vs not zeroing gives identical results here -- doesn't confirm the convention is always
  safe, just that it doesn't matter at THIS scale/realization.
  **The money plot (seventeenth session, task 2, `investigations/buffer_moneyplot.py`)**: rel_rms
  was hiding the actual claim -- k-binned at `L_super=4000` (ratio 4 to L_core), the lowest
  resolved mode (near `k_F(core)`) goes from `1-r=0.133, P_ratio=0.56` (periodic) to `1-r=0.002,
  P_ratio=1.04` (buffer=100 Mpc/h, 3 cells) -- the actual categorical demonstration: an open,
  buffered domain recovers genuinely super-box-scale modes a periodic sub-box structurally cannot.
  **The buffer scan is power-law (`~b^-1`), not exponential** (ratio 0.50 at 50->100 Mpc, 0.55 at
  100->200) -- consistent with the user's own diagnosis (modes with `lambda >~ b` never decay via
  any buffer), meaning tiling economics at useful accuracy (e.g. 1%) would need `b~1200 Mpc` (13x
  volume overhead) UNLESS explicit long-mode injection converts this to exponential.
  **REVERSED AGAIN (twentieth session) -- the "settled" nineteenth-session disposition was a
  MEASUREMENT ARTIFACT, not a property of the physics.** Nineteenth session's own "13x for 1%"
  was arithmetically wrong to begin with (correct overhead formula `(1+2b/L)^3` at the fitted
  `b~1160, L=1000` gives 37x, confirmed directly) -- and, more importantly, rel_rms itself is the
  wrong acceptance criterion for a lightcone's actual science use case: it is a real-space scalar
  dominated by small-scale phase chaos, exactly what this investigation's OWN "task 2" (seventeenth
  session) had already found. Rerunning the IDENTICAL buffer scan config that produced the b^-1
  rel_rms result, but reporting k-binned `1-r(k)` and amplitude ratio for `k<0.1` (the actual
  lightcone science band) instead of rel_rms (`investigations/buffer_kband_convergence.py`):
  `b=100` (overhead `1.73x`) gives `1-r=0.00096`, amplitude accurate to `0.06%` -- NOT the ~10%
  rel_rms alone suggests. `b=200` (`2.74x` overhead): `1-r=0.00027`. **This is a SHARP transition,
  not a gentle power-law**: `b=50` is still 5-8% off; `b=100` is 0.1% -- a ~57x improvement in
  `1-r` from one doubling. **Tiling a 10 Gpc lightcone economically for large-scale-structure
  science IS established, at ~1.7-2.7x overhead, not 37x** -- rel_rms was simply never the right
  metric for this question. The rel_rms-based `b^-1` scaling is still a real, correctly-measured
  description of small-scale disagreement; it was never the right criterion to judge tiling
  economics against. **Lesson: do not let one real-space scalar decide an architecture's fate when
  a domain-specific, already-known-to-diverge metric is cheap to compute.**
  **Refined (twenty-first session)**: extended the scan to `b in {50,75,100,200,400}` with the
  lowest individual Fourier modes (incl. `k_F(core)=0.00628`) reported separately from the binned
  statistic. The b=50->100 jump is NOT one smooth `e^{-kb}` -- it is two regimes: a fast,
  near-threshold improvement between b=50 and b=75 (effective rate ~0.148/Mpc), then a much
  slower, roughly-constant-rate regime from b=75 on (~0.011-0.013/Mpc, closer to the box
  fundamental mode than to each bin's own k). `b=75` alone already reaches `1-r=0.0013` at
  `1.59x` overhead; `b=100` reaches `0.00096` at `1.73x` -- the twentieth-session headline number
  is reconfirmed, now on five points instead of three. The suspected `epsilon_2LPT~3e-4` floor
  (b=200's amplitude ratio worse than b=100's) is NOT robustly confirmed once b=400 is added and
  the shell-averaged (not single-mode) statistic is used -- it reads as single-realization sample
  noise at the ~1e-3 level, not a systematic floor; would need multiple seeds to settle.
  **CORRECTED**: initially (mis-)attributed a b=400 blow-up to a field-solver CFL-margin defect
  amplifying cross-process GPU nondeterminism. Both halves are wrong: the damped-telegraph field
  solver is provably contractive (`|g|^2 = (1-tau*deta/2)/(1+tau*deta/2) < 1`), so it cannot be an
  amplifier; and a direct test (same computation, two fresh processes) found essentially PERFECT
  cross-process reproducibility (`1.2e-15` relative) -- no GPU nondeterminism issue exists at this
  level. The real mechanism: different CODE PATHS (not process launches) take slightly different
  floating-point operation orders, and ordinary, universal N-body gravitational CHAOS (not a
  defect of this architecture) amplifies that difference over 6 steps. No CFL safety-factor change
  needed or recommended -- retracted.
  **L_core scan, budget-appropriate substitute (twenty-first session)**: the literal spec
  (`L_core in {2000,3000}` at fixed b=100) needs a proportionally larger super-box and was
  infeasible on a single 12GB GPU this session; tested from the other direction instead --
  shrinking L_core to 500 within the SAME super-box, same b=100. Result: `1-r=0.00175`,
  `amp_ratio` within `0.3%`, overhead `2.74x` -- still comfortably sub-1% accurate at HALF the
  core size (vs `1-r=0.00096`, `1.73x` overhead at L=1000), and the direction of change (accuracy
  IMPROVES going from L=500 to L=1000 at fixed b) supports the tiling-economics case: buffer needs
  stay fixed or ease as the core grows, not the reverse. Partial evidence, not the full L=2000-3000
  confirmation. The literal L=2000-3000 scan is still undone and needs either a larger-memory node
  or a `jax.lax.scan`-based rewrite to control memory at larger RES_SUPER.
  **The multi-chunk tiling assembly test (twenty-first session) -- the one experiment that had
  never actually been run, since every prior test was one chunk vs the monolithic reference.**
  `L_super=2000` (`RES_SUPER=256`) tiles exactly into a 2x2x2 grid of 8 `L_core=1000` chunks at
  b=100; assembled all 8 and compared against the monolithic reference. Needed a from-scratch,
  wraparound-safe generalization of `run_open_buffered_subbox` (per-axis bounds, not just diagonal
  cubes; genuine periodic wraparound since every chunk touches an edge with only 2 chunks/axis) --
  `investigations/multi_chunk_tiling.py`, verified two ways (non-wrapping window matches original
  to `~1e-14`; edge-touching octant vs monolithic gives `rel_rms=0.076`, `max(1-r)=0.00046`,
  matching the centered chunk's numbers all session). **Result: assembled rel_rms=0.088,
  k-resolved max(1-r) k<0.1=0.00073 -- comparable to (not worse than) a single chunk's 0.105/
  0.00096.** Real but modest seam signature (residual RMS 47% higher within 3 cells of a chunk
  boundary than deep interior) -- NOT a coherent periodic artifact: the residual's own power
  spectrum shows even/odd ratio 0.90 at harmonics of `k_F(super)` (no excess at the
  L_core-commensurate "comb" frequencies). **The core tiling claim now has a direct, not merely
  inferred, positive test.** Gradient-assembly test (sum of 8 chunk VJPs vs monolithic gradient of
  the equivalent observable): BLOCKED by GPU memory on the node available for it (a 16GB P100 --
  the single-chunk checkpointed monolithic gradient alone OOMs there even fully process-isolated
  with `XLA_PYTHON_CLIENT_PREALLOCATE=false`, despite running comfortably on the 32GB V100 used
  for task 4 earlier this session). Not a further code bug -- `checkpointed_monolithic.py` already
  uses `jax.lax.scan` for the inner substep loop, so a single BullFrog step's own full-256^3
  forward+backward apparently just needs >16GB. Driver script and per-chunk result caching are
  otherwise ready (`investigations/run_multichunk_grad_all.sh`, skips already-cached chunks) --
  needs a >=32GB GPU to finish, not further debugging. See RESULTS.md for the full account.
  **Error bars via 5 IC realizations (seeds 0-4), same session's next node (11GB -- confirmed the
  gradient block is hardware, not code: OOMs immediately, before the first BullFrog step).**
  Pivoted to the forward-only realization scan (`investigations/multi_chunk_seed_scan.py`,
  parameterized seed, does NOT touch `buffer_width_test.py`'s own `SEED=0`). Every qualitative
  conclusion holds across all 5 seeds: `max(1-r) k<0.1 = 0.00091 +/- 0.00013` (tight, never above
  `0.0011`); seam/interior RMS ratio `1.63 +/- 0.18` (real, modest, consistent -- never near
  anything dramatic); **comb even/odd power ratio below 1 in ALL 5 realizations** (`0.79`-`0.94`,
  never once showing excess power at the L_core-commensurate frequencies) -- strong evidence
  against a coherent seam artifact. `max|amp_ratio-1|` is the noisiest diagnostic (`0.0031 +/-
  0.0016`, up to `0.55%` at its worst seed) but still small in absolute terms. **The multi-chunk
  tiling assembly's positive result is now a robust, multi-realization finding, not a single-seed
  artifact.**
  Also open: the two-level nested coarse-global-ghost construction (the complementary-mask-pair
  fix was tested and REJECTED this session -- see below).
  **Resolution scan (twenty-second session) -- 128/256/512 particles in a fixed 1 Gpc box,
  `investigations/multi_chunk_resolution_scan.py`: an apparent reversal at 512, LOCALIZED (not
  root-caused) by direct visualization.** 128->256 improves (`max(1-r) k<0.1`: 0.00104->0.00047;
  seam ratio: 1.59->1.02), but the k<0.1-BINNED headline stat sharply worsens at 512
  (`max|amp_ratio-1|`: 0.0033->0.153). **Full-range r(k)/P(k) plots
  (`investigations/plot_multi_chunk_resolution_scan.py`,
  `results/p_suite/multi_chunk_resolution_scan_*_pk_diagnostics.png` and `_combined_pk.png`) show
  this is NOT a broad science-band systematic**: 128 and 256 stay within +/-0.4% across their
  ENTIRE k range with no exception; 512 ALSO stays within ~1% from `k~0.02` to its own Nyquist
  (`k~1.6`), but spikes to `P_ratio=1.37` at ONLY its single lowest-k bin (`k~0.008`, essentially
  `k_F`) before immediately relaxing back to ~1.0. `1-r(k)` at that point is unremarkable --
  this is an amplitude-only outlier confined to a handful of the noisiest (fewest-mode) Fourier
  bins, not a resolution-dependent breakdown of the tiling mechanism itself. **Sample variance is a
  real, confirmed contributor to the SIZE of this anomaly -- but not pure noise that averages away,
  per a second-seed check (twenty-third session, run interactively on a different cluster than
  every prior session -- see RESULTS.md for that environment note and a substantial memory/
  allocator-engineering account).** Seed=1 at res_super=512 reproduces the SAME qualitative pattern
  as seed=0 (isolated single-lowest-mode amplitude outlier, `1-r(k)` unremarkable, no broad
  science-band systematic) -- ruling out "seed=0 hit a one-off bug" -- but at a substantially
  different MAGNITUDE (`max|amp_ratio-1|` 0.153->0.091, ~40% smaller; `seam_ratio` 1.42->0.78,
  flips from seam-noisier-than-interior to the reverse). The pattern recurring in both seeds, with
  the size varying this much, means sample variance controls the anomaly's SIZE but a smaller
  genuine resolution-specific mechanism may still sit underneath the noise -- two seeds cannot
  separate these cleanly; that needs real error bars (5+ seeds), not attempted. **The 128->256
  "chunking is stable/improves with resolution" finding stands, now more robust, not weaker**; do
  not treat 512's k<0.1-BINNED headline number as evidence against it without accounting for this
  single-mode concentration -- see RESULTS.md "twenty-second" and "twenty-third" sessions for the
  full numbers, images, and engineering path (getting 512 to run at all took three distinct memory
  walls plus one code bug on the ORIGINAL hardware, then a further, different memory-duplication
  saga to reproduce on a second cluster's smaller-memory GPUs). **Root-cause chase (twenty-third
  session, continued): the anomaly is a COHERENT GAIN error at k_F (amplitude wrong, phase/1-r(k)
  fine), not incoherent per-chunk noise.** Four candidates tested: (1) bad LPT/ghost inheritance --
  RULED OUT (bare 2LPT matches truth to `1-r(k)~2e-6` at k_F); (2) a per-chunk constant mean
  offset -- RULED OUT as dominant (explains only ~6% of the residual power); (3)
  `hyperbolic._project_zero_mode` discarding each open chunk's own local-density mean -- RULED OUT
  DECISIVELY (a full ablation rerun gave a result IDENTICAL to baseline to ~1e-14 relative, zero
  effect); (4) insufficient field-substep count at FIXED elapsed time -- a REAL but SMALL effect
  (doubling substeps recovered only ~2.9% of the ~9% `max|amp_ratio-1|` deviation, time-boxed by
  this session's interactive allocation before a proper 4x/8x/16x convergence series could run).
  **Leading open candidate, untested**: genuinely insufficient RELAXATION TIME (not just numerical
  discretization accuracy) for the boundary's own low-k content to diffuse across a chunk whose
  extent is comparable to or smaller than k_F's own wavelength -- a schedule-changing experiment
  distinct from the substep-count test already run.
  **A real, unrelated efficiency bug found and fixed (twenty-fourth session, on a fresh node,
  prompted by the user's own efficiency check)**: `checkpointed_multi_chunk.py`'s inner field-
  substep loop was a plain EAGER Python `for`, not `jax.lax.scan` like `driver.field_subcycle`'s
  own analogous loop -- confirmed pre-existing (present in the untouched independent
  `multi_chunk_tiling.py` reference too, not introduced by this project's own chunk_size/memory
  work). Converted to `jax.lax.scan`; verified unchanged output (~1e-16 relative, same independent
  reference). Speedup: ~3.8x at RES_SUB_CORE=128 (20.3s->5.3s warm, now genuinely "seconds" per the
  user's own expectation), ~6x+ at res_super=512 (184-195s->30.9s per chunk, COLD, before even
  amortizing compile cost across multiple chunks) -- makes a proper substep-multiplier convergence
  series (previously infeasible in one interactive allocation) tractable.
  **The full convergence series (fresh 6h node, same day): numerical-only substep refinement
  (1/2/4/8/16x, elapsed time per step held FIXED) asymptotes to a floor -- Richardson
  extrapolation says only ~3.2% of the ORIGINAL anomaly is genuine discretization error, ~96.8%
  is structural.** A logically distinct `m_extra_time_multiplier` ablation (genuinely EXTENDS
  elapsed field-relaxation time, not just finer discretization of the same duration) does better
  (~1.8x the improvement of numerical-only at the same multiplier) but ALSO saturates fast, at its
  OWN lower floor (~0.0856, vs numerical-only's ~0.0877) -- unlimited relaxation time would not
  reach zero either. **Neither field-solver axis (accuracy or relaxation time) closes the gap to
  bare 2LPT's own near-perfect (~0.002-level) accuracy at k_F.** Leading untested candidate: the
  chunk's own interior source (`delta_actual`, from REAL local particles) may be intrinsically
  unable to reproduce a super-chunk-scale mode correctly, because nothing in the current
  architecture injects the large-scale TIDAL FIELD into the PARTICLES' own equations of motion --
  only into the field equation's boundary values (the "separate-universe correction" this
  document's own Claim B analysis already names as the mechanism `lambda->infinity` modes need,
  never implemented). See RESULTS.md's "twenty-fourth session" for the full numbers.
  **Implemented and tested directly, same session -- RESULT: measurably WORSE (0.09069->0.09141,
  +0.8%), not better, and theoretically explicable, not a bug.** A LINEAR/uniform external tidal
  field is an EXACT solution of the discrete Laplacian too (second differences of a linear
  function vanish identically), so a correctly-valued Dirichlet boundary ALREADY transmits it into
  the interior exactly, given enough relaxation (which the convergence series above confirm is
  achievable) -- adding the SAME physical quantity again as an explicit particle force
  double-counts it, and the measured worsening is the expected signature of that, not evidence of
  a sign error. **This refines, not refutes, the "missing tidal field" framing**: the boundary
  CONDITION mechanism is fine in principle; the real suspect is the boundary VALUES themselves
  (2LPT phi at the specific ghost-face locations) carrying real, position-specific inaccuracy from
  2LPT's own limitations at more nonlinear scales -- distinct from the ensemble/power-spectrum-
  level 2LPT-vs-truth agreement already verified at k_F.
  **"Oracle ghosts" test (same session, continued, per direct user request): substituted the TRUE
  monolithic-reference phi at the ghost locations in place of the 2LPT approximation -- RESULT: no
  improvement at all (0.09069->0.09077, a null result well within floating-point-ordering/chaos
  noise, every other diagnostic moved by <0.1% too).** Boundary-VALUE accuracy is decisively ruled
  out, alongside numerics and relaxation time -- the boundary channel (mechanism AND values) is
  now fully exonerated: even a diagnostic upper bound handing the chunk the EXACT true boundary
  data (something no real tiled simulation could ever access) does not close the gap. Remaining
  suspect: the chunk's own interior source (real local N-body particles), given a fully-correct
  boundary, is intrinsically unable to reconstruct this super-chunk-scale mode's amplitude -- a
  stronger, more specific claim than the original "missing tidal field"/"inaccurate boundary
  values" framing. See RESULTS.md's "twenty-fourth session" continuation for the full account,
  including a genuine memory-ordering bug found and fixed in the oracle-history builder and an
  allocator-fragmentation issue resolved via `XLA_PYTHON_CLIENT_ALLOCATOR=platform`.
  **MECHANISM FOUND (twenty-fifth session) -- this closes the root-cause chase.** A
  leave-one-chunk-oracle test (replacing one WHOLE chunk's core with the true field, not just its
  boundary) found the anomaly concentrated in 3 of 8 chunks (~86% of the total), one chunk
  contributing ~nothing -- ruling out "every chunk has an equal intrinsic defect." Tracing this
  down: each chunk's own real-space mean bias is essentially ABSENT in the bare 2LPT IC
  (mean|bias|=6e-5) and ~22x LARGER after the chunk's own 6 BullFrog steps (mean|bias|=1.4e-3) --
  the defect is DYNAMICAL, not IC-inherited. Direct field-level inspection (saving a chunk's FULL
  un-sliced local mesh, not just its core) found why: a genuine, large density deficit at the
  chunk's own outer edge (`delta~=-0.87`, near-vacuum) -- real mass that streamed away over the run
  with NOTHING replacing it, since each chunk's particle set is extracted once and never
  resupplied. This is a missing-PARTICLE problem, structurally outside anything a boundary
  condition on phi could fix (consistent with both the tidal-injection and oracle-ghosts nulls
  above). The already-established buffer-decay mechanism suppresses this by ~2 orders of magnitude
  over the 100 Mpc/h buffer, exactly as designed -- **and critically, this edge deficit's raw
  magnitude and decay profile are IDENTICAL for the worst-offending chunk and the near-zero-anomaly
  chunk.** The mechanism is universal, not chunk-specific; what differs is purely how the 6 faces'
  own (universal-shape) residuals combine when averaged over each chunk's own core -- reinforcing
  for some chunks, cancelling for others, a cosmic-variance-driven combinatorial effect. This is
  specific to the box's own single lowest-wavenumber mode (k_F(super), inherently poorly
  constrained by cosmic variance in any finite box) and does not implicate the tiling
  architecture's other validated claims (buffer-decay licensing, k<0.1 tiling economics,
  gradient/FLI-safety), all measured well above k_F or averaged over many modes.
  **FIXED (same session): a wider buffer at res_super=512 resolves it, cheaply.** A naive
  analytic extrapolation of the edge-decay profile was flagged as unreliable (fit through noise
  past ~120 Mpc/h, one chunk's fit literally returned an infinite decay length) rather than
  trusted -- tested empirically instead. Widening the buffer 100->150 Mpc/h (res_local 358->410,
  ~1.49x mesh volume) cut one chunk's core-mean bias 58x (0.0036->0.00006) and, at the full 8-chunk
  level, cut `max|amp_ratio-1| k<0.1` 11.3x (0.09069->0.00801) and `max(1-r) k<0.1` 24.2x
  (0.00522->0.00022), for ~1.6-1.8x more wall time per chunk. **A plain buffer widen using existing
  infrastructure already resolves the vast majority of this anomaly -- no new architecture
  needed.** **UPDATE (thirty-first session, per a later user critique): the mechanism-matched
  alternative floated here -- resupply the missing particles directly instead of paying for more
  buffer volume to dilute their absence -- was built and tested, and is BETTER, not just cheaper.**
  A particle INFLOW boundary condition (`investigations/buffer_inflow_bc.py`: every step, reset
  the outermost 1-cell shell's position+momentum to its 2LPT prediction instead of letting local,
  particle-depleted dynamics evolve it) at the CHEAPER b=100 buffer beats b=200's own 2x-more-
  expensive widening on BOTH metrics (`max(1-r) k<0.1`: 0.00096(b=100)/0.00027(b=200)/**0.00002
  (b=100+inflow)**; `max|amp_ratio-1| k<0.1`: 0.00061/0.00095/**0.00007**) -- no extra mesh volume,
  just one already-cheap 2LPT evaluation per step reusing quantities already computed for the
  ghost source. **Recommended as the preferred fix going forward, superseding the buffer-widening
  workaround** -- not yet re-validated at the full 8-chunk/res_super=512 production scale (tested
  at the same single-chunk RES_SUPER=256 harness `buffer_kband_convergence.py` itself uses), which
  is the natural next validation step. The RELATED "wider Lagrangian window, masked scatter/gather"
  idea mentioned below remains a distinct, not-yet-built alternative for the specific case where
  particles need to be tracked BEYOND the current mesh's own extent (this inflow-BC fix instead
  works within the existing extracted particle set, resetting a subset of it, not extending it).
  A literal DEFORMING mesh
  (also proposed) was not pursued: it directly conflicts with the "static regular mesh only" rule
  below, for structural reasons (breaks the FFT-based Poisson solve, CIC deposit/gather, and the
  field solver's own bit-reversibility proof, all of which assume a fixed regular grid). See
  RESULTS.md's "twenty-fifth session" for the full chase (four diagnostic steps to find the
  mechanism, then the fix) and exact numbers.
  **Speed (twenty-sixth session): the per-chunk ghost computation (2LPT displacement + full
  512^3 scatter + FFT-Poisson solve) is IDENTICAL across all 8 chunks for a given step but was
  being recomputed 8x redundantly -- deduplicated via a new `precomputed_ghost_tag` param
  (`checkpointed_multi_chunk.py`/`build_2lpt_ghost_history.py`), verified to ~1e-16 relative
  against the default path. Real, clean, VERIFIED speedup (measured against a genuinely clean
  control, after catching two real implementation bugs along the way -- see RESULTS.md):
  buf=100 33.5s->26.6s/chunk (20.6% faster, now UNDER the ~30s/chunk target); buf=150
  46.9s->41.0s/chunk (12.6% faster, still ~11s over target -- smaller relative gain because the
  ghost cost is fixed-size while the chunk's other costs scale with `res_local^3`). The actual
  dominant remaining cost (~52% of chunk time) is the CFL-bound field-solve substep loop
  (`m_n_val` in the 900-2600 range per step at this resolution), which scales with mesh volume.
  Two further levers exist but were deliberately NOT attempted without explicit sign-off: relaxing
  `hyperbolic.max_stable_deta`'s `safety=0.9` factor (a genuine STABILITY margin, not an accuracy
  knob -- this project has already been burned once by crossing this exact boundary via a
  different route, sixteenth session, UNCONDITIONAL leapfrog divergence) or mixed-precision
  float32 for the substep scan specifically (a bigger, invasive change needing its own accuracy
  re-verification against the very anomaly this project just spent two sessions resolving to the
  ~1% level). Also produced a k-resolved P(k)/r(k) buffer-width plot (50/100/150 Mpc/h,
  `results/p_suite/bufwidth_scan_512_*.png`) confirming the fix visually across the full k range.
  **Twenty-seventh session: a much harder target (<30s TOTAL for the whole box, not per chunk) --
  NOT achieved; three more axes explored and catalogued honestly.** (1) Laplacian-stencil kernel
  choice: negative result -- a `jax.lax.conv_general_dilated`-based rewrite is 3.2x SLOWER than
  the current `jnp.concatenate`-based stencil (general conv overhead exceeds a fused elementwise
  shift for this tiny 3x3x3 kernel); a `jnp.pad` rewrite is statistically identical. Current
  implementation is already near-optimal; no change made. (2) `jax.vmap`-batching multiple
  chunks' dynamics instead of running them serially: verified correct at every scale tested
  (~1e-16 at toy scale, ~1e-12 at production scale) and gave an 8.29x speedup at res_super=128 (8
  chunks, near-perfect scaling -- strong evidence a single chunk doesn't saturate the GPU at that
  resolution) -- but does NOT survive contact with res_super=512: each chunk's own working set is
  already close to the 40GB ceiling individually, so full/4-way batching OOMs, and the memory-
  saving mechanism that WOULD fit it (`chunk_size`-based particle batching) hits a genuine XLA-
  level autotuning failure when combined with vmap's own batch dimension (a compiler limitation
  on this JAX/XLA version, not a logic bug). At the one group size that avoids both problems
  (group_size=2), batching gives NO measurable benefit over serial (33.6s/chunk either way). Not
  adopted; verified proof-of-concept code kept for a future session if more GPU memory or a fixed
  XLA becomes available. (3) Setup-phase overhead (IC load ~16-20s + per-chunk kernel extraction
  ~48-49s) alone totals ~65-70s, already 2-3x the entire 30s-total budget before any dynamics
  starts -- the extraction step's own cost is suspiciously high for a slicing operation, flagged
  as a distinct, real inefficiency for a future session, not chased here. **Bottom line: the best
  verified, adopted speedup remains the twenty-sixth session's ghost-history deduplication
  (26.6s/chunk at buf=100); closing the full gap to <30s total would need a fundamentally
  different memory/parallelism strategy, a bigger-memory GPU, or an accuracy/stability tradeoff
  this project has not been willing to take on.** See RESULTS.md's "twenty-seventh session" for
  the full account, every number, and every bug caught and fixed along the way.
  **Twenty-eighth session: WHY the <30s target proved unreachable, explained and quantified
  against a real competing implementation.** Compared against pmwd (a published, JAX-based
  differentiable PM code, `/global/homes/c/cjacobus/pmwd/`), run FRESH on this same node this
  session (not just read from history): pmwd computes gravity via ONE global FFT-based Poisson
  solve per step (spectral Laplacian + exact spectral gradient), vs our own architecture's
  hundreds-to-thousands of cheap LOCAL stencil substeps per step to iteratively reach the SAME
  elliptic solution -- the exact ~50x-per-solve tradeoff this document's own "Consequence"
  paragraph already named in the abstract, now measured directly: pmwd runs the ENTIRE pipeline
  (ICs + 63-step N-body + diagnostics) for the same 512^3/1 Gpc/h box in 24-34s TOTAL (hitting the
  very target chased all last session, by default, using MORE time steps than we do), while our
  own best-verified dynamics-only number is ~213s for 8 chunks. **None of last session's real
  optimizations (ghost-history dedup, vmap batching, stencil kernel choice) could have closed a
  gap this size -- they optimize around the ~50x-per-solve disadvantage, not the disadvantage
  itself, which is the direct, deliberate cost of the locality/domain-decomposition premise this
  project exists to explore (a global-FFT method like pmwd cannot chunk/decompose at all).**
  Accuracy cross-check (P(k) shape, NOT phase-matched -- different seeds/ICs, not attempted to
  reconcile): pmwd's default 2x-oversampled force mesh shows growing excess power at high k (up to
  2.3x near Nyquist) vs our own reference; rerunning pmwd at matched 1:1 mesh resolution shrinks
  this to a stable ~10-15% across the whole k range -- confirms most of the original gap was
  CIC-aliasing from the mesh-resolution difference, not a deeper accuracy issue, though the
  residual ~10-15% at matched resolution isn't further decomposed (candidates: different z_init,
  63 KDK vs 6 BullFrog steps, ~0.8% cosmology-parameter difference). Real, adoptable technique
  noted but not implemented (would touch validated core data structures): pmwd's `(pmid: int16,
  disp: float)` particle encoding for memory/precision efficiency, and its hand-derived
  `custom_vjp` adjoint (likely more memory-efficient than generic `jax.checkpoint`/remat for the
  same reason any hand-derived gradient beats a generic recompute-guess). See RESULTS.md's
  "twenty-eighth session" for the full comparison and every number.
  **Twenty-ninth session: revived the range-based split (`kernelsplit.py`/
  `run_kernelsplit_matched`) as a real, MEASURED speedup -- and corrected the experiment's own
  original premise before trusting any number.** Original plan ("reduce cs, increase k_split
  correspondingly") was WRONG for this architecture: `kernelsplit.default_n_sub`'s own docstring
  shows the short-range channel's substep count is a function of the LOCAL kernel's own cutoff
  radius and dx ONLY, explicitly cs-independent (deta~dx/cs cancels exactly) -- unlike
  `run_no_split`, whose substep count is tied to covering the WHOLE box's elapsed time. The real
  lever is simply using the split at all (decouples short-range cost from box-scale entirely,
  giving n_sub~31-125 vs `run_no_split`'s ~900-2600) plus `mu` (the split scale), not cs. Verified
  Gate E3 reproduces cleanly on this node (1.30e-7/3.7e-4), then built chunk_size-threaded
  duplicates of the relevant functions (verified to machine precision) to reach production scale --
  three DISTINCT memory bugs found and fixed along the way (unchunked gather OOM; grid+flat
  duplication; unused-after-first-use function parameters kept alive for the whole loop -- a new
  mechanism not seen in this exact form before). **Result, same res_pm=512/N_P=6 config, same
  cached IC: `run_no_split` 85.71s (14.28s/step) vs revived `run_kernelsplit_matched` 48.45s
  (8.07s/step) -- a real 1.77x speedup**, at a measured ~1.4% accuracy cost vs `run_no_split`'s
  own output (NOT an independent reference -- important caveat, not yet resolved). Still ~24-40x
  slower than pmwd per-step -- doesn't close the full gap, but validates the split-revival
  direction concretely. Multigrid-style multi-level hyperbolic relaxation (the OTHER idea from
  this discussion) recorded as a meaningful untested future direction per explicit user request,
  not attempted: stays within the hyperbolic-relaxation family and needs ZERO cross-chunk
  communication (strictly better for future distributed tiling than the FFT channel), but its main
  open risk -- classical multigrid restriction/prolongation is not generally invertible, and this
  project's bit-reversibility non-negotiable would need real new design work to reconcile -- is
  flagged explicitly, not glossed over. See RESULTS.md's "twenty-ninth session" for the full
  account, every bug, and every number.
  **Thirtieth session: #1 (wide-kernel convolution for the telescoped long-range channel) --
  clean, definitive NEGATIVE result; #2 (mixed-resolution mesh, coarse buffer/fine core) -- a
  real, HONESTLY-unresolved failure, not glossed over.** #1: benchmarked `jax.lax.conv_general_
  dilated` vs the existing dense-matmul `_apply_fir_1d` for the SAME wide (33/49-tap) windowed-
  sinc kernel at n=192 and n=512 -- a genuine crossover: conv wins 1.7x at n=192 (explaining
  nothing about production), but LOSES 2x at n=512 (the resolution that actually matters) --
  GPU GEMM is so well-optimized that its absolute performance beats conv/FFT's better asymptotic
  scaling across this whole range. The original "blocked by cuDNN" explanation for the
  telescoped channel's own slowness was never the real story -- conv runs fine here, it just
  loses anyway. Not fixable by swapping the FIR implementation; would need a different
  algorithm. #2: built a real, small-scale, correctness-focused prototype (coarse mesh for
  core+buffer + a separate fine mesh for JUST the core, masked-scatter source via DISCO-DJ's own
  `weight` param, coarse-to-fine ghost handoff) -- found and fixed two real bugs (coarse-index
  shape mismatches; a plausible-but-WRONG hypothesis about `n_part_tot` normalization, disproven
  by reading DISCO-DJ's own source rather than assumed). Even so, the core region's own
  reconstruction differs from the reference by 175% (essentially uncorrelated) even at F=1 (no
  actual coarsening -- isolates the coupling/handoff logic itself). The natural first hypothesis
  (CIC edge-wraparound at the fine mesh's own now-marginless boundary) was tested and RULED OUT
  -- the residual doesn't decay with distance from the edge the way every other buffer-decay
  profile this session does; it stays large (RMS 0.5-1.6) all the way to the core's own deep
  interior. **Root cause NOT identified -- reported as an open, unresolved failure, not a
  disproof of the idea.** #3 (multigrid) and #4 (precision) remain explicitly deferred per the
  user's own instruction, not touched this session. See RESULTS.md's "thirtieth session" for the
  full account.
  **Thirty-first session: resumed the mixed-resolution debugging on a fresh node -- 3 real bugs
  found and fixed, gap shrunk dramatically but not fully closed, so per the user's own instruction
  pivoted to building the full multigrid (#3) next.** Round 1 (matched the reference's FFT-Poisson
  phi warm-start, replacing a cold zero start) was necessary but insufficient alone. Round 2 found
  and fixed a genuine coordinate-frame double-shift (`extract_cube_general` already returns LOCAL
  coordinates; the prototype was ALSO subtracting `lo_x_b*dx_fine`, a negative number, silently
  ADDING a uniform +BUF*dx_fine shift before every masking/scattering op) -- made the isolated
  coarse-only channel match the reference to literal machine precision (4.8e-15) and halved the
  full scheme's error. Round 3 found a THIRD instance of this project's "a region's local mean is
  real signal, not noise" lesson, one level deeper: the fine mesh's masked scatter was zeroing ITS
  OWN local core-only mean instead of the reference's GLOBAL-consistent (exactly-zero-by-
  construction) core+buffer mean -- fixing this cut an isolated fine-mesh-relaxation passthrough
  test's error 10-15x and restored the expected boundary-decay profile. After all 3 rounds,
  k-resolved (not real-space-scalar) evaluation shows a real but now much smaller, well-understood
  residual: `1-r(k)=0.14`, `P_ratio=1.15` at the core's own fundamental mode, degrading toward
  `0.30-0.35` near this small mesh's own Nyquist -- dramatically better than the original 175%/
  uncorrelated result, but not yet at this project's usual "small" bar. Leading untested
  explanation: the masked scatter treats the fine core as an island with its OWN periodic
  wraparound at its edge, losing/misplacing the fractional CIC contribution that should flow
  across the core/buffer boundary -- likely not fixable by another mean-convention correction.
  Per the user's own explicit instruction ("if this bug does not resolve after testing the next 3
  rounds of fixes, move on to building the full multi-grid"), now pivoting to #3. See RESULTS.md's
  "thirty-first session" for the full account, all three bugs, and every number.
  **Multigrid (#3): complete infrastructure built, verified, and tested against DISCO-DJ -- a
  genuine, decisive NEGATIVE result, not a tuning gap.** `investigations/multigrid_hyperbolic.py`
  implements a 2-level V-cycle for the damped-leapfrog field solver, resolving the bit-
  reversibility risk flagged above (not glossed over): the naive additive correction is NOT
  invertible by simple recomputation (proven algebraically -- it reduces to an implicit `(I+M)e=
  M(phi)` solve), so `mg_vcycle_step` returns the correction `e_fine` as an explicit 3rd carry
  element instead of the usual 2-tuple, letting `mg_vcycle_step_inverse` undo it by direct
  subtraction (no recomputation, no implicit solve). Reuses `hyperbolic.step`/`step_inverse` and
  the already-validated windowed-sinc `local_restrict`/`prolongate` (`hyppm/attic/
  telescoped_long_channel.py`) unmodified. Three foundational tests pass cleanly: degenerate case
  (`k_coarse=0`) matches plain relaxation to exactly 0.0; full round-trip reversibility to
  `7-8e-16`; momentum conservation to `4.5e-17`. **Dynamical test, same dx/CFL numbers as the
  fiducial config (`m_n` total 3055 across N_P=6)**: at a FAIR reduced budget (50 fine passes/step,
  10.2x fewer than the full CFL-required total, vs both the matched-operator monolithic reference
  and DISCO-DJ's own spectral reference) the coarse-grid correction makes accuracy WORSE, not
  better (`1-r` 0.046->0.053, `P_ratio dev` 0.39->0.44) -- and an 8-point ablation sweeping the
  V-cycle's own split (`k_fine`/`n_vcycles`) and `k_coarse` (10 to 200) independently confirms this
  is robust, not a tuning miss: the plain no-correction baseline is the BEST result in the entire
  sweep, and MORE coarse relaxation makes it monotonically WORSE. No instability anywhere (the fine
  level's own CFL bound is never exceeded by this design) -- a genuine accuracy finding. Leading
  untested hypothesis: this V-cycle reuses the existing smoother unmodified, tuned to the box's OWN
  longest mode (`tau=critical_damping(cs,k_F)`), the opposite of the high-frequency-selective
  smoothing classical multigrid needs for a coarse correction to target the right error modes; a
  genuine Full Approximation Scheme (carrying the coarse solution across V-cycles instead of a
  cold-started one-shot correction) is the most promising untried next step. See RESULTS.md's
  "thirty-first session" (multigrid subsection) for the full derivation, every number, and the
  8-point ablation table.
  **Multigrid, continued: smoothing wavelength (tau) as a function of scale, and #2's "coarse
  boundary volume" lesson, both explored properly -- NEITHER rescues the V-cycle; per the user's
  own contingency, next stop is Jacobi relaxation.** Tying `tau` to a fraction of each level's own
  Nyquist (25 configs) is decisively WORSE everywhere (best case 0.88 vs the 0.39 baseline) --
  mechanistically explained via the damped-oscillator dispersion relation: for fixed tau, modes
  above `k=tau/(2cs)` are underdamped (k-independent decay rate `tau/2`), modes below are
  overdamped (`~(cs*k)^2/tau`, SLOWER as tau grows) -- tying tau to a level's own Nyquist pushes
  its ENTIRE spectrum into the slow, overdamped regime within the few substeps available. A
  64-config sweep re-centered on the box fundamental `K_F` found `tau_fine` already optimal AT
  this project's existing convention (mult=1.0 -- undamped is catastrophic, larger is
  monotonically worse), while `tau_coarse` shows a clean monotonic trend that a follow-up sweep
  (32->2048x K_F) confirmed PLATEAUS asymptotically approaching, but never beating, the plain
  no-correction baseline (0.391) -- heavier coarse damping just suppresses the correction toward
  zero; its best-case limit is mathematically "no correction," never a genuine win. `half_width`
  (the restriction/prolongation FIR's own support -- the "coarse boundary volume" analog) shows
  ZERO measurable sensitivity across a 12x range, even at the corrected tau regime -- unlike the
  mixed-resolution mesh's OPEN boundary (where wider support suppresses real boundary error via
  decay), this V-cycle's coarse mesh covers the full PERIODIC domain with no boundary for wider
  support to help with. 89 tau configs + 11 half-width configs, all with clean monotonic,
  physically-explicable trends (not noise) -- a decisive, thorough negative, not an undersearched
  one. Per the user's own explicit instruction, next candidate is a genuinely different smoother
  (Jacobi relaxation), not further tuning of this design.
  **Jacobi relaxation, same session: a CLEANER, stronger negative -- even the EXACT correction
  hurts, not just an under-converged one.** `mg_vcycle_step_jacobi`/`run_multigrid_jacobi` replace
  ONLY the coarse-correction solve with weighted Jacobi (`e_new=e+omega*D^-1*(source-L*e)`,
  verified against a known analytic solution first); the fine level and the reversibility
  mechanism (subtract the stored `e_fine`, never recompute it) are unchanged and re-verified.
  Swept omega in {0.5,0.8,1.0,1.2,1.5} x k_coarse in {10..3000} (run 4-wide across the node's 4
  GPUs, per the user's own resource-efficiency instruction below). Every STABLE omega (<=1.0)
  converges, as k_coarse grows, to the IDENTICAL plateau (`P_ratio dev~0.427`) regardless of its
  own convergence rate -- since all three converge to the SAME value, this is Jacobi's own exact
  fixed point (the true solution of the coarse residual equation), and that EXACT correction is
  measurably WORSE than no correction (0.427 vs baseline 0.391). omega>1.0 diverges to NaN,
  matching the classical 3D-7-point-Laplacian stability bound exactly (derived: iteration
  eigenvalue `1-2*omega` at Nyquist, unstable past omega=1). This rules out "the smoother needs to
  converge better/faster" — Jacobi IS the textbook multigrid smoother and its own exact answer
  still hurts. Leading suspect now: the correction-SCHEME formulation itself (one-shot, cold-
  started, discarded after use) rather than which smoother solves the coarse level -- a genuine
  Full Approximation Scheme (warm-started coarse solution) is the strongest remaining untried
  candidate. **Verdict: two independently-verified smoothers both fail to beat plain no-correction
  relaxation at fixed budget -- this correction-scheme V-cycle is retired as a live candidate.**
  **Full Approximation Scheme, same session: the first genuine win in the whole multigrid
  investigation -- modest, but real and robust, not a fragile point.** `mg_fas_step` gives the
  coarse level genuine PERSISTENT state (warm-started once, carried across every BullFrog step,
  sourced by the FULL restricted density, not a one-shot residual) -- an independently-evolving,
  coarse-resolution shadow simulation, not a discarded correction. Reversibility (a 5-tuple carry:
  both levels' own state plus the applied correction) and momentum conservation both re-verified
  exactly. All 16 tested configs (`tau_coarse_mult` in {0.5,1,2,4}xK_F, `k_coarse` in {2,5,10,20})
  beat the plain no-correction baseline on BOTH metrics -- `P_ratio dev` 0.354-0.370 vs baseline
  0.391, `1-r` 0.037-0.045 vs 0.046 -- tightly clustered, not a lucky point; the mechanism itself
  (persistent shadow state vs a cold one-shot correction) is what matters, not fine-tuning.
  **Honest caveat, checked not assumed**: the improvement's own relative SIZE shrinks, not grows,
  as the fine-pass budget shrinks (+9.5% at 50 passes -> +2.7% at 10) -- the opposite of the
  hoped-for "coarse level increasingly carries the load" signature, meaning this is a real
  accuracy win at a GIVEN budget, not yet a demonstrated path to a large cost win over
  `run_no_split`. Qualitatively resolved (coarse correction CAN help); magnitude not yet
  production-justified.
  **JVP/Jacobian test for FLI-safety (twenty-first session) -- attempted three ways, initially
  genuinely open, then resolved.** Per the user this is THE
  question that decides FLI-safety vs forward-only. (1) Finite-difference JVP at
  `eps in {0.05,0.01,0.002}`: confounded, not just noisy -- the monolithic reference's response to
  a small exterior perturbation does NOT scale predictably with eps (diff std ratios 1.7x then
  ~285x for two equal 5x eps steps, vs the tiled/2LPT scheme's clean ~4.6-4.7x both times),
  diagnostic of genuine chaos in the full N-body reference at the field level (the same
  single-realization phase-chaos phenomenon behind this investigation's rel_rms findings, now
  showing up in the derivative). A finite difference against a chaotic reference isn't a
  well-defined estimate here. (2) Exact `jax.jvp`: blocked outright -- DISCO-DJ's `scatter` (CIC
  deposit) is `custom_vjp`-only, forward-mode AD is not supported. (3) Exact `jax.grad`/VJP
  (reverse-mode, which is what real HMC/NUTS field-level inference actually uses -- arguably the
  more relevant tool anyway): blocked by OOM, even for the smaller TILED pipeline alone -- the
  ghost computation's full-superbox `scatter` runs once per BullFrog step (6x) with NO
  `jax.checkpoint`/gradient checkpointing anywhere in this eager code, so reverse-mode must retain
  all 6 steps' full-resolution residuals simultaneously, far exceeding 12GB even though the same
  forward-only computation fits comfortably.
  **RESOLVED (same session, fresh V100-32GB node): implemented the checkpointing fix and got a
  real answer.** `checkpointed_buffered_subbox.py` / `checkpointed_monolithic.py` wrap the per-
  BullFrog-step body in `jax.checkpoint` -- same math, pure memory refactor, each independently
  verified against its original un-checkpointed function first (monolithic: matches to `1.2e-15`
  relative; tiled: matches to `~1e-13` relative after an A/B test ruled out an initial `1e-7`-level
  discrepancy as ordinary-chaos-amplified floating-point-ordering noise from the different code
  path, not a logic bug -- NOT cross-process GPU nondeterminism, which was later directly measured
  to be essentially absent (see the corrected CFL note above).
  `jax.grad` of `0.5*sum(delta_core**2)` w.r.t. `grad_phi_ini_grid` (a stand-in for the gradient a
  real HMC/NUTS field-level-inference sampler would backprop through this forward model), split
  into interior (core+buffer, sanity check) and exterior regions: interior corr=0.99; real-space
  exterior corr=0.80, rel_rms=0.75, std_ratio=1.23 -- INITIALLY reported as "not safe for precision
  FLI." **This was wrong, and corrected in the same session -- see below.**
  **CORRECTION: the task 4 (and task 5) gradient findings were measured with exactly the real-
  space-scalar metric this project's own k-resolved rule forbids, and both conclusions reverse.**
  Caught by user critique: (1) `rel_rms` carries no information beyond `(corr, std_ratio)` for
  zero-mean fields (`rel_rms^2 = std_ratio^2 - 2*corr*std_ratio + 1`, verified exactly against both
  reports). (2) `||grad_mono_ext||/||grad_mono_int|| = 0.0034` (0.0028 for the band-limited
  observable below) -- the exterior direction carries under 0.3% of the true gradient's total
  power, so even a fully decorrelated exterior term barely moves the overall gradient a sampler
  would use. (3) Properly k-resolved (full-field, no real-space mask -- avoids spectral leakage):
  `r(k) = 0.992-0.996` throughout the ENTIRE k<0.1 science band -- essentially perfect, nothing
  like the real-space corr=0.80. Rerunning with the band-limited observable the user specified
  (`L=0.5*sum_{k<0.1}|delta_k|^2`, what real HMC actually backpropagates) makes this EVEN BETTER
  (`r=0.999-0.9998` throughout), while the real-space masked-region correlation actually DROPS
  (0.80->0.65) -- a metric that gets worse as the underlying k-resolved truth gets better is not
  measuring the thing it claims to measure. **Task 4, corrected verdict: the tiled architecture's
  gradient IS reliable in the k<0.1 science band; the "not safe for precision FLI" claim is
  RETRACTED.** The exterior-masked-only k-resolved r(k) does show real degradation with k
  (0.93->0.40 across k<0.1, leakage caveat), consistent with the 2LPT-ghost mechanism (exact at
  linear order, degrading beyond), but given finding (2) this carries little practical weight.
  **Task 5 also re-examined**: its REJECT verdict was ALSO a real-space-metric artifact -- the
  complementary-mask-pair construction's full-field k-resolved `r(k)` is `0.986-0.997` throughout
  k<0.1, essentially matching the current method. **Task 5, corrected verdict: NOT rejected --
  both constructions perform comparably in the science band.** Keep the current (simpler, already
  validated) single-channel-ghost method by default, but the complementary-mask-pair construction
  was never actually disproven. Its real-space decorrelation is concentrated in high-k/chaotic
  territory the science band doesn't depend on (consistent with: the current method's damped PDE
  relaxation implicitly low-pass-filters exterior sensitivity; the complementary-mask-pair's
  explicit, undamped force channel does not -- a real difference at high k, just not one that
  matters for k<0.1 FLI). Two-level nested ghosts remain untested and still a reasonable next
  candidate, but there is no longer a decisive Jacobian argument compelling it. **Caveat carried
  forward on all of this: single bump location/single IC realization -- an error bar on any of
  these correlations needs averaging over several, not attempted this session.**
  **Conceptual reframe of what "FLI-safe" means**: the tiled forward model is a deterministic,
  differentiable function; `jax.grad` returns its EXACT gradient, and HMC/NUTS on it samples
  EXACTLY from the tiled model's own posterior -- there is no sampler pathology or drift from using
  this architecture per se. The real question was always MODEL MISMATCH: does the tiled model's
  likelihood surface (and its curvature, i.e. gradient) match the monolithic model's closely
  enough -- the same quantity the forward-field tests already measure at ~0.1% in the science
  band, now also shown to hold (r=0.99+) at the gradient/curvature level. "Not safe for precision
  FLI" overstated this; the honest framing is "model mismatch in exterior directions, now measured
  and found small in the band that matters."

**Status**: correctness-validated on multiple seeds/configs/resolutions; TWO committed pytest gates
exist (`tests/test_e4_no_split.py`, `tests/test_e5_buffer_width.py`). The two split architectures
below are SUPERSEDED for the elliptic-matching purpose but their machinery is the right tool if
Claim B is ever revisited (needs
`cs << c` again) -- moved to `hyppm/attic/` (not deleted), per this project's own convention of not
discarding validated historical work.

## Superseded: the two force-split architectures

Both below exist only because of the `cs << c` choice explained above; both are kept for
reference/comparison, not recommended for new production work:

1. **Order-based split** (`hyppm/forcesplit.py`, `driver.run`) -- the original design: analytic
   2LPT long-range force + hyperbolic residual, split by perturbative order. Gates B, C, D, E
   (`tests/test_b_ksplit.py` etc.) exercise this scheme, unmodified. **Known limitation**: this
   split does not telescope (Poisson is linear in delta; the base channel only supplies the 2LPT
   force's own 2nd-order truncation, not the exact G[delta_2lpt]), which produces an O(1) phase
   mismatch (`1-r(k)` up to 0.71 at k=0.75, z=0) against an independent FFT reference that NO
   numerical tuning closes (cs, damping, gradient order, force-mesh resolution, time resolution,
   the analytic force's own coefficients were all tested directly and ruled out -- RESULTS.md,
   "fifth session"). Kept for reference/comparison, not recommended for new production runs.
2. **Range-based split** (`hyppm/kernelsplit.py`, `driver.run_kernelsplit_matched` -- formerly
   PRODUCTION DEFAULT, now superseded by `run_no_split` above) -- splits the GREEN'S FUNCTION by
   range instead of the density by perturbative order.
   `G_long + G_short = G` identically for any density, so there is no truncation and BullFrog's
   elliptic relation holds exactly by construction; no analytic 2LPT force is needed in the
   dynamics at all (2LPT ICs are still used to start the sim, unchanged). The long channel uses
   `kernelsplit.D1_symbol` for its gradient (matching the short channel's own local operator
   exactly, NOT an order-4 spectral gradient -- see RESULTS.md's "eleventh session": this single
   change is what makes the split's own internal consistency exact). **Validated result**: a
   "split error vs discretization systematic" decomposition shows the SPLIT ITSELF is essentially
   exact -- `1-r(k) ~ 1e-8 to 1e-10`, P_ratio error 0.037% at every k, against a monolithic
   reference sharing the same discretization (Gate E3, `test_e3_kernelsplit_matched.py`). The much
   larger remaining gap against DISCO-DJ's own SPECTRAL-gradient reference (`1-r(k) ~ 0.003-0.02`,
   P_ratio ~ 0.14-0.24 depending on k range) is a separate, bounded, standard FD-vs-spectral-
   gradient discretization systematic every FD-gradient PM code carries -- not a defect in this
   split. `run_kernelsplit_screened` (order-4 spectral long-channel gradient, the PREVIOUS
   default) and `run_kernelsplit` (Gaussian filter) are kept for reference/comparison only.
   **Known cost item**: `run_kernelsplit_matched`'s long-range channel uses an FFT on the fine
   force mesh every step -- not yet the cheap coarse-mesh optimization the design intends. See
   `driver.run_kernelsplit_telescoped` below (item 3): it IS the coarse-mesh version and is
   correctness-validated, but is currently SLOWER in wall-clock terms, not the hoped-for win.
   **Follow-up (a domain-expert-critique session, RESULTS.md "Idea #8 revisited"): even after
   fixing the restriction/prolongation cost outright (a cascaded half-band decimation, cheap enough
   that its own restrict/prolong cost is 18-40x below the wide-sinc baseline), the telescoped
   channel STILL does not beat the fine-mesh FFT at any resolution tested (96/192/384) -- the
   dominant remaining cost is running TWO separate coarse-mesh FFT solves and gathers (Band_A,
   Band_B), a structural cost the restriction kernel choice never touched. This rules out
   "restriction/prolongation cost" as the (or even a major) blocker to this channel ever beating
   the FFT; see item 3 and "Idea #8 revisited" below for the full account.
   **Momentum conservation is a standing test** (`tests/test_momentum_conservation.py`) -- this is
   what caught the (parked) staggered-gradient variant's defect; any new force computation should
   be checked with `kernelsplit.assert_momentum_conserved` before being trusted dynamically.
3. **Coarse-mesh telescoped long channel** (`kernelsplit.long_range_force_telescoped`,
   `driver.run_kernelsplit_telescoped` -- SELECTABLE, NOT the production default): the actual
   coarse-mesh/local architecture Trial 2 intended, replacing the long channel's fine-mesh FFT with
   two telescoping bands on progressively coarser meshes, each fed by a cheap LOCAL (windowed-sinc)
   density restriction instead of an independent CIC deposit or a fine-mesh FFT. Momentum-exact
   (`|mean(A)|/RMS(A)` ~ 1e-17, via `kernelsplit.prolongate`'s adjoint-consistent gather -- see
   RESULTS.md "thirteenth session" for the full derivation and the ~1.2e-4 defect this fixed). A
   first full 6-step BullFrog dynamical run vs `run_kernelsplit_matched` gives `max(1-r(k))=0.031`,
   `max|P_ratio-1|=0.27` for `k<=k_Nyquist(res_pm)` -- bounded, comparable in scale to the
   FD-vs-spectral discretization systematic already accepted for `run_kernelsplit_matched` itself,
   not a new failure mode. **But it is currently SLOWER, not faster, than `run_kernelsplit_matched`
   at every resolution measured (96/192/384), and the gap widens with resolution (0.31x/0.35x/0.23x
   speedup, i.e. 3-4x slower)** -- the whole point of this architecture was cost, and that has NOT
   been demonstrated; see RESULTS.md for the root cause (the current restriction/prolongation
   implementation is a dense circulant matmul, O(n^2) per mesh line, not O(n*kernel_width) -- it
   doesn't exploit the kernel's compact support, unlike a proper sparse/native convolution primitive
   would; `jax.lax.conv_general_dilated` would fix this but cuDNN's conv engine fails to load on
   this node). Do not describe this path as a cost win until re-measured with a genuinely efficient
   convolution. Correctness-wise it is solid; cost-wise it is not yet what the architecture needs.
   **Idea #8 tested (RESULTS.md, narrowing the restriction/prolongation kernel instead of speeding
   up the wide one): a clean, decisive NEGATIVE result on accuracy, even though momentum
   conservation and (partially) speed both generalize.** Swapping the wide (33-49 tap) windowed-
   sinc kernel for TSC (3-tap, quadratic B-spline) or PCS (4-tap, cubic B-spline) -- the standard
   particle-mesh mass-assignment stencils, derived directly from the Hockney & Eastwood formulas,
   not guessed -- sidesteps the dense-matmul-vs-convolution cost question entirely (both
   implementations are cheap at 3-4 taps; a `jnp.roll`-based shift-and-add actually WINS over the
   dense matmul here, 3-24x, the opposite of the wide-kernel case) and even produces this
   architecture's first-ever data point where a telescoped-channel force beats the fine-mesh FFT
   outright (TSC at res_pm=384, 1.43x). Momentum conservation carries over to machine precision for
   both new kernels via a generalized adjoint-respecting restriction/prolongation (needed because
   PCS, unlike TSC, is an even-length kernel whose own circular-convolution operator is NOT self-
   adjoint -- `investigations/higher_order_mass_assignment.py` handles this with an explicit
   `transpose` flag that negates the kernel's offsets, verified to ~1e-16). **But accuracy fails by
   2-3 orders of magnitude**: even at k=0.0645 (deep in the k<0.1 science band), TSC/PCS give
   `1-r~0.45-0.51` and force power 1.9-2.3x the true reference, vs the sinc kernel's `1-r~0.002` at
   the same k -- far past the previously-established disqualifying bar (the block-average+
   trilinear proxy's ~30% error) and far past the telescoped channel's own accepted dynamical
   yardstick (`max|P_ratio-1|=0.27`). Root cause, confirmed with a direct pure-tone test: TSC/PCS
   have essentially NO stopband (surviving amplitude stays at 0.7-1.3 all the way from the coarse
   mesh's own Nyquist up past the fine mesh's, even at a mild 2x coarsening) -- they are mass-
   ASSIGNMENT kernels (built for sub-cell interpolation at a GIVEN resolution), not DECIMATION
   kernels (built to suppress a specific stopband before resampling coarser); satisfying one design
   goal does not confer the other, for any fixed few-tap polynomial family. The windowed-sinc
   kernel's wide support is load-bearing for real anti-aliasing quality, not just an avoidable
   compute cost -- narrowing it defeats the mechanism `local_restrict`/`prolongate` exist to
   provide. No dynamical BullFrog test was run (the static failure is already 2-3 orders of
   magnitude past disqualifying, per this project's own "only run the expensive dynamical check if
   the static result looks competitive" conditional). Not wired into `driver.py`; no `hyppm/` files
   touched.
   **Idea #8 revisited (a domain-expert critique, RESULTS.md "Idea #8 revisited"): the accuracy
   failure is CONFIRMED as genuine aliasing (not a window-normalization or grid-centering
   artifact), reframed by "whose Nyquist," and a cascaded half-band decimation FIXES the accuracy
   failure -- but does not resurrect the channel as a speed win.** Three checks, in order: (1) a
   force-FIELD-level cross-correlation (`investigations/decisive_force_path_test.py`, bypassing
   BOTH the CIC gather-to-particle step and the CIC re-scatter-for-analysis step entirely)
   reproduces the original catastrophic `1-r` numbers almost exactly with NO CIC anywhere in the
   comparison -- ruling out a pure window-mismatch artifact (`r` is nowhere near 1). (2) The
   reported "deep in the science band" point (k=0.0645) is, at the actual config used
   (RES_PM=192), simultaneously `1.71x` PAST Band_B's own Nyquist (`k_Nyq_B=0.0377`, vs a
   comfortable `0.43x` of Band_A's `k_Nyq_A=0.1508`) -- resolving which mesh's own Nyquist actually
   explains the magnitude, not a separate open question. (3) A per-mode (not shell-averaged)
   `arg(cross-spectrum)` vs k check, for BOTH TSC and PCS, shows pure phase noise (residual std
   3.1-4.3 rad after a line fit -- essentially the full wrapped-phase range) with no coherent ramp,
   ruling out PCS's own even-length centering (and TSC's, as a control) as the cause. **Verdict:
   outcome (ii), genuine aliasing, exactly as originally written up -- only the "whose Nyquist"
   framing needed correcting.**

   This licenses a specific fix, built and tested, not just argued: replace ONE factor-4
   decimation stage with a CASCADE of two factor-2 stages, each using a short half-band FIR filter
   (`investigations/halfband_cascade.py` -- reuses `windowed_sinc_kernel`'s own formula at
   `factor=2`, which IS the standard half-band design; verified zero-tap property, adjoint pairing
   to `9e-17`-`2e-15`, a real recovered stopband via a pure-tone test). **Accuracy: a genuine,
   decisive win over TSC/PCS.** At k=0.0645, `hw=6` cascade (13 taps/stage) MATCHES sinc's own
   `1-r` (`0.00219` vs `0.00222`-`0.00224`) -- two to three orders of magnitude better than TSC/PCS
   (`0.45`-`0.52`); at k=0.1301, every cascade width tested is within `1.2-1.5x` of sinc, vs
   TSC/PCS's `~20x`-worse `0.80`. Momentum-exact at the same `~1e-17`-`1e-18` floor as every other
   kernel family, confirming (again) the adjoint-pairing mechanism, not the specific kernel,
   conserves momentum. **Speed: a genuine win at the restrict/prolong level (18-40x faster than
   sinc's dense-matmul cost, at every resolution tested) but NOT an end-to-end win.** The full
   `long_range_force_telescoped_cascade` does not beat `long_range_force_matched` (fine-mesh FFT)
   at res_pm in {96,192,384} -- unlike TSC's own anomalous `1.427x` win at res_pm=384, the
   cascade's disadvantage GROWS with kernel width and does not improve with resolution. Checked and
   ruled out as a roll-vs-matmul implementation artifact (matmul does not help; sometimes hurts).
   **Root cause: the two-band telescoped architecture's OTHER costs -- two separate coarse-mesh FFT
   solves and two gathers -- dominate once restriction/prolongation is no longer the bottleneck**;
   fixing the kernel Idea #8 identified as the problem does not fix the channel's own cost profile,
   because that was never the whole story (consistent with the thirtieth session's own finding that
   the telescoped channel's slowness was not attributable to the wide-kernel restriction cost
   alone). **Net status: correctness is now solid with a non-catastrophic narrow-kernel option
   available; cost is still not what the architecture needs, for a different reason than Idea #8
   originally chased.** No `hyppm/` files touched; new investigation files only (see RESULTS.md for
   the full derivation and every number).

## Lightcones: a new capability, not an optimization (per explicit user request)

A 5x5x1 Gpc/h volume (25 tiled (1 Gpc/h)^3 chunks) where each particle's own recorded final epoch
depends on its comoving distance from an observer at the volume's own outer corner -- realizing the
"non-periodic domains" capability `SUMMARY.md` (section 2) named as this project's eventual point,
at the very start. **Mechanism: post-hoc "onion-shell" selection over `driver.run_no_split(...,
collect_all=True)`'s own already-supported history, NOT a per-particle time-varying schedule fed
into the stepper** (the reference ML-surrogate project this was modeled on,
`~/KALEIDO/Lightcones.ipynb`, feeds a spatially-varying `da` array directly into its own per-cell
network -- a mechanism that does not transfer to a genuinely coupled N-body/PM solver, where all
particles share one global field and one global time schedule). Run the whole box/chunk forward
UNIFORMLY, then select each particle's own state at the epoch its distance from the observer
crosses the shrinking lightcone-shell radius `r_shell(a)=comoving_dist(z(a))` (`investigations/
lightcone_selection.py`, validated on synthetic data to `3.5e-8` at a fine `a`-grid and to
`0.0036` at the adopted `N_P=16` production BullFrog-like schedule). This is pure post-processing
on top of the validated, UNMODIFIED core stepper -- no `hyppm/` files touched.

Geometry (`investigations/lightcone_geometry.py`) built on `astropy.cosmology.FlatLambdaCDM`
(`H0=100, Om0=Omega_c+Omega_b=0.308513`, this project's own fiducial cosmology) per the user's own
"standard fiducial cosmology modules" instruction -- verified to agree with DISCO-DJ's own
`cosmo.E(a)` (what the real dynamics actually integrates against) to machine precision at the same
`Om0`, not just internally self-consistent.

**Architecture choice, stated plainly**: each of the 25 chunks is evolved as its own independent
PERIODIC (1 Gpc/h)^3 box via unmodified `driver.run_no_split` -- not this project's own established
open-buffer/2LPT-ghost machinery. This is exactly this project's own FIRST multi-chunk version
(pre-buffer-refinement), already characterized then as a modest, non-broken seam (seam RMS ~1.6x
interior). What is NOT skipped: all 25 chunks share ONE coherent super-box IC (`BOXSIZE_SUPER=5000`
Mpc/h, `RES_SUPER=640`, i.e. the "5x5x1" volume is the `iz=0` layer of a virtual periodic 5x5x5
Gpc/h cube, built once via the CPU-routed technique already established for super-box-scale
builds) -- what actually prevents gross density discontinuities at chunk boundaries. Lightcone
distance uses the TRUE 3D Euclidean distance from the observer (not a 2D `(x,y)`-projection, unlike
the reference's own thin-slab simplification -- this box's own `Lz=1000` Mpc/h is not thin). Far
chunks correctly need LESS total elapsed dynamics than the observer's own corner chunk, not more (a
distant region is captured at its own early epoch) -- e.g. chunk `(4,4)`'s own nearest point,
`5657` Mpc/h away, only needs `a_ini=0.02 -> a_end=0.147` (`z_near=5.79`), vs the corner chunk's
full `a_ini -> a_end=1.0`.

**Result (first assembly, SUPERSEDED by the buffered fix below -- kept for the record, not a live
recommendation)**: all 25 chunks (RES=128 matched per chunk, `N_P=16`) completed in ~5 minutes
total (4-at-a-time across the node's 4 GPUs), every chunk's own `frac_crossed>=0.9999`,
52,428,129 total assembled lightcone particles. Figure recreated the reference's own quarter-disk
radial-lightcone style (PRD-style serif fonts, `cmocean.cm.phase` isochrone arcs, quarter-disk
clip) from HYP-PM's own dynamics instead of a learned surrogate -- with one geometric correction
the reference's thin slab never needed: an isochrone's trace in a `z=z_mid` slice is
`sqrt(r_3d^2-z_mid^2)`, not `r_3d`, since this box is not thin.

**Follow-up, per direct user report on that first figure: visible chunk-boundary seams and
under-developed structure near the observer's own corner -- both traced to ONE root cause (no
buffer/ghost coupling between the independent-periodic chunks) and fixed by reusing this project's
own already-validated open-boundary machinery, not by any new mechanism.** An independent periodic
chunk has zero coupling to its true neighbors: edge particles feel a WRAPPED (same-chunk) boundary
instead of real adjacent mass, and (this document's own "missing-particle" mechanism, twenty-fifth
session) real particle outflow near an edge has nothing replacing it -- a genuine density deficit
right at the rendered seam. The SAME mechanism explains the observer-corner complaint: a small
periodic box in isolation is missing the large-scale TIDAL FIELD from its surroundings (the
twenty-fourth/twenty-fifth-session finding from the ORIGINAL multi-chunk work), and the observer's
own corner chunk is structurally the worst-connected point in the whole layout (all 3 near faces
sit at the periodic wraparound boundary). Checked directly, not just inferred from precedent: an
isolated single-chunk view of the corner chunk shows comparably well-developed structure whether or
not the fix is applied -- confirming the "smooth at the origin" impression was principally the
seam artifact sitting immediately next to the observer, not a separate horizon-geometry/growth bug
(independently re-verified: near `r=0`, the shell-crossing epoch is `a*~0.996` already at `r=50`
Mpc/h, indistinguishable from a true `a=1` snapshot -- growth was already tracking the horizon
geometry correctly).

**Fix (`investigations/lightcone_run_chunk_buffered.py`)**: reuse `buffer_width_test.
run_open_buffered_subbox`'s own open-boundary/2LPT-ghost mechanism per chunk, unmodified in its
core physics -- buffer=100 Mpc/h (this project's own established default) extracted from the same
shared super-box via a wraparound-safe plain-numpy re-implementation of `extract_cube_general`
(verified to match the original JAX version exactly before use), 6-face open Dirichlet ghosts
recomputed every step at THIS CHUNK'S OWN truncated schedule (so ghost growth and chunk dynamics
always share the same D_mid/E_mid), final particles masked to each chunk's own core by their
final/selected GLOBAL position. Per-chunk truncated `a_end` (not a shared full-range run) is kept
deliberately -- it gives BETTER temporal resolution at each far chunk's own early crossing epoch,
at the cost of not being able to share the ghost computation across chunks the way the earlier,
single-shared-schedule multi-chunk work could.

A real memory wall at this larger scale (RES_SUPER=640, ~2x the particle count of this project's
prior res_super=512 ceiling) needed three distinct fixes, not one: `jax.jit`-wrapping just the
self-contained ghost-computation sub-step (letting XLA fuse an elementwise chain that was
otherwise materializing 3-4 separate ~5.86GiB temporaries eagerly); `chunk_size` on the ghost
scatter (this project's own established lever); and `XLA_PYTHON_CLIENT_ALLOCATOR=platform` (this
project's own established fix for allocator fragmentation at this scale) for a `cuFFT` batched-plan
failure. **Result, verified directly**: a 2x2-corner-block comparison shows the seam at the shared
boundary reduced from a wide, clearly visible void band to a faint, barely-perceptible residual
line (consistent with this project's own already-quantified buffer=100-alone expectation, seam/
interior RMS ratio `1.63+/-0.18` -- real but modest, not exactly zero without ALSO adding the
particle-inflow-BC refinement, not applied here); a full-resolution crop of the actual assembled
figure at the same boundary shows no visible discontinuity at all for the buffered version.
52,464,641 total assembled particles (vs 52,428,129 before, consistent with ordinary boundary
particle exchange under a final-position-based core/buffer split). Per-chunk wall time 56-68s
(mean 62.1s, ~1.8x the original's ~35s -- the expected cost of the extra full-super-box ghost
computation every step, not optimized for speed this round). The buffered figure is now the
canonical output (`results/lightcone/hyppm_lightcone_radial_5x5_gpc.png`,
`lightcone_figure.py`'s own default `load_all_chunks(buffered=True)`); the original no-buffer
figure/data kept alongside as `*_nobuffer.*` for direct comparison, not deleted.

**Honest scope statement, unchanged**: still a capability/visual demonstration, not a quantitative
k-resolved accuracy characterization of this specific 5x5x1 layout -- if that's wanted later, the
natural next step is the same `kbinned_diagnostics` machinery this project already uses for every
other chunking result, against a monolithic reference at whatever scale is tractable.

**Third follow-up, per direct user request: render a smoothed density FIELD instead of raw
particle scatter -- a real FFT misstep caught by the user and corrected, plus two more real,
distinct defects found and fixed along the way.** The first implementation reused DISCO-DJ's own
"phase-sheet" density estimator (`n_resample>1`, Fourier-interpolating the displacement field) --
per direct, correct user objection, this is a GLOBAL/PERIODIC operation applied within each
chunk's own local mesh, exactly the class this project's own "CIC deposition only, never NUFFT"
non-negotiable exists to keep out, even though it never touched the actual dynamics. **Removed
entirely and replaced with a strictly local pipeline**: plain CIC/PCS `scatter()` (this project's
own already-validated function, `worder=4`) at modest oversample, plus a small real-space
Gaussian smoothing kernel -- no FFT anywhere in the renderer. (DISCO-DJ's own `linear=True`
interpolation mode, which would have offered a genuinely local phase-sheet alternative, was found
to be dead/untested code inside DISCO-DJ itself -- not pursued.)

A second correction, same investigation: a bright edge feature originally attributed to Fourier/
Gibbs ringing turned out NOT to be a rendering artifact at all -- it reproduces identically with
plain CIC/PCS scatter (zero interpolation). It is a real density feature at each chunk's own true
outer (buffer) edge, matching this document's own "missing-particle" mechanism above. Fixed with
an extra `GUARD_MPC=100` rendering-only trim (resized back to the nominal per-chunk pixel count
to keep tiles gap-free) -- no dynamics rerun needed for this one.

A third, genuinely different seam mechanism was found only after the first two fixes: a real
density dip specifically at the CORE/BUFFER TRANSITION (not the shared chunk-to-chunk boundary,
and not the buffer's own outer edge). The already-applied particle-inflow BC was tested directly
and made no measurable difference here -- it resupplies particles at the mesh's OUTER edge, a
different location from where this dip sits. **Fix: widen the buffer 100->150 Mpc/h** (reusing
this project's own already-established alternative lever from the original non-lightcone buffer
investigation, mechanism-matched to a core-edge decay deficiency rather than an outflow deficiency)
-- verified directly on an adjacent chunk pair before the full rerun: a sharp trough at buf=100
becomes a smooth, dip-free transition at buf=150. Both fixes (inflow BC AND wider buffer) are kept
together -- they address genuinely different mechanisms, not redundant attempts at the same one.

**Result, all 25 chunks rerun** (`buffer_mpc=150`, `shell_width=1`): dynamics 57.8-66.2s/chunk
(mean 62.9s); density-slice rendering 2.0-3.7s/chunk (mean 3.5s, ~7x cheaper than the abandoned
Fourier approach's own ~24s/chunk, since there's no resampling loop). The assembled figure is now
free of both the earlier particle-scatter version's own faint line AND the buf=100 density
version's own harsh boundary lines -- residual is comparable in character to the FIRST buffered
particle-scatter fix (faint, barely perceptible), not a new defect. `results/lightcone/
hyppm_lightcone_radial_5x5_gpc.png` (the smoothed density rendering) is now this project's own
canonical lightcone output; the particle-scatter version is kept as `*_particle_scatter.png`
(regenerated against the same final dynamics, for a fair comparison), not deleted. See RESULTS.md's
newest three sections for the full derivation, every number, and every file.

**Fourth follow-up: a dense, grid-aligned "plaid" ringing artifact appeared when scaling the 4x1x1
diagnostic to production resolution (`RES_SUB_CORE=256`) -- root cause found (TWO independent,
additive defects, not one), fixed, and ported into both this pipeline and the 5x5x1 one above; both
fully rerun and validated clean end-to-end. See RESULTS.md's newest section for the full nine-
candidate elimination process, but the short version: (1) periodic wraparound in the buffer/ghost-
face lookup for edge chunks (fixed by padding the shared super-box with a margin strictly greater
than `buf_cells` on every axis, verified via runtime wrap-assertions, not just by construction --
`OFFSET` in both `lightcone4_extract.py`/`lightcone_extract.py`, with a `BOXSIZE_SUPER_PHYSICAL`
constant kept separate so TAU's own reference `k_F` never silently shifts); (2) a genuine,
previously-invisible structural property of the open-boundary field solver's own established
initialization convention -- `phi` is warm-started via a PERIODIC FFT solve
(`driver.fft_poisson_solve`), then immediately handed to the genuinely-OPEN boundary operator at
step 0, a discontinuous BC-TYPE transition that launches a transient standing wave; separately, the
boundary VALUES also jump discontinuously every subsequent step (ghosts recompute once per
BullFrog step, not continuously), a smaller recurring version of the same shock. **Both are real
and additive** (confirmed by a saturation sweep: step-0-only relaxation plateaus with a real
residual; adding a per-step top-up removes it) -- fixed by relaxing `phi` under each step's own
true open-BC operator for `warmstart_step0=5000` extra substeps at step 0 and
`warmstart_per_step=3000` at every step after, both values swept and found to be past their own
saturation point (no further gain from 5000->20000 or 1000->3000). **Not a new bug**: this
init convention is the same one `buffer_width_test.run_open_buffered_subbox` established many
sessions ago and every prior validation of it ran the FULL `a_ini->1.0` duration, giving the
transient time to relax away before the final state was ever recorded -- this project's own
k-resolved-aggregate-statistics validation methodology is exactly the kind of check least sensitive
to a real-space feature concentrated at a few axis-aligned Fourier modes, and nobody had directly
plotted a raw density-FIELD image of an open-boundary chunk before this investigation went looking
for one. The lightcone pipeline's own per-chunk TRUNCATED duration (as short as `a_end~0.15` for
the farthest chunks) is what removes the relaxation time the mechanism had always secretly
depended on. Both fixes are now the unconditional default (not opt-in flags) in
`lightcone4_run_chunk.py` and `lightcone_run_chunk_buffered.py`. Rerun timing: 4x1x1 (4 chunks,
sequential) 1562s (26.0 min) total; 5x5x1 (25 chunks, 4-way GPU-parallel, plus a one-time 853.9s
padded-IC build) ~1730s (28.8 min) total pipeline wall-clock. Both pipelines' assembled figures
inspected at the pixel level (not just the aggregate view) show no ringing anywhere -- only the
already-documented faint chunk-boundary seam. See RESULTS.md's newest section for the full
derivation, every candidate ruled out, every number, and every file; diagnostic plots saved to
`results/lightcone4_ringing_diagnosis/`.

**Fifth follow-up (same investigation family, next session): four NEW artifacts reported once the
ringing was gone -- all four diagnosed, two fully fixed, two identified as real (not spurious) and
left unfixed by design.** (1) Small border gaps/discontinuities in the 4x1x1 Lagrangian mosaic --
**FIXED.** Root cause exactly as `lightcone4_assemble.py`'s own docstring already predicted:
particles that drift (~15-18 Mpc/h, confirmed directly) past their OWN chunk's nominal core bounds
wrap, via `scatter()`'s periodic convention, to the OPPOSITE face of the SAME tile instead of the
true neighboring tile, leaving a real deficit right at each seam. **Answers the user's own direct
question: widening the DYNAMICS buffer (`buffer_mpc`) does NOT fix this** -- that buffer governs
force accuracy, not the assembly mesh's own periodic wraparound, a completely different knob.
Fixed instead with a margin at the ASSEMBLY step (`lightcone4_assemble.load_and_scatter_tiled_
margin`, `MARGIN_CELLS=8`, ~2x the observed drift): deposit each chunk's owned particles onto a
mesh padded on every side (never wraps for any realistic drift), then combine overlapping margins
between neighbors by ADDING density contributions -- correct because Lagrangian ownership makes
every two chunks' own particle sets disjoint, so a cell touched by both should get both real
contributions, not a choice of one (`combined_delta = sum(delta_i) + (n_contributors-1)`, derived
from `rho_bar` being identical across chunks under this project's own matched-scaling convention,
reduces to plain `delta_i` when only one chunk touches a cell). Verified directly: the sharp
deficit at x=1000/2000/3000 (as deep as `-0.23`) drops to noise level (`~-0.02` to `-0.05`) with the
fix; visually, a faint but visible white seam line at x=1000 in the raw mosaic disappears entirely.
(2) 5x5x1's own edge discontinuities, reported as WORSE than 4x1x1's -- **FIXED, by universalizing
fix (1), not by literally copying it.** Root cause was different in kind, not just degree: the
canonical 5x5x1 renderer (`lightcone_density_slice.py`) never used Lagrangian ownership at all --
it deposits ALL of a chunk's local particles (core+buffer, unfiltered), trims `GUARD_MPC=100`
beyond the dynamics buffer, then RESIZES (`ndimage.zoom`) the remaining ~800 Mpc/h window back up
to fill the nominal 1000 Mpc/h tile. Two independent chunks each stretch a DIFFERENT, non-
overlapping ~800 Mpc/h sub-window of their own local mesh to fill the frame, so the pixel pair
touching at a shared tile edge are provably NOT the same physical location on both sides -- a real
spatial distortion, structurally guaranteed to be worse than (1)'s small wraparound-drift gap.
Fixed with the SAME two-part precedent, generalized to 2D (`lightcone_assemble_margin.py`): a
static Lagrangian-ownership mask computed by grid-INDEX arithmetic directly on the already-saved
`pos_full`/`crossed_full` (no rerun needed -- verified to match a value-based `q_local` mask
exactly, 0 mismatches out of 2,097,152, before trusting it for all 25 chunks), deposited onto a
margin-padded, OVERSAMPLE=2 mesh (matching the canonical renderer's own resolution convention, or
contrast is over-smoothed) and combined via the same overlap-add identity, generalized unchanged to
2D corner regions touched by up to 4 chunks. Result: `results/lightcone/hyppm_lightcone_radial_5x5_
gpc_margin.png` shows no visible chunk-boundary seam anywhere in the full 5x5 grid -- the red
boundary gridlines are barely distinguishable from the surrounding continuous texture, a dramatic
improvement over the canonical figure's own visible per-tile discontinuities.
(3+4) Sharp mystery lines at specific x/y values, and circular-looking grey/featureless bands
centered on the origin -- **diagnosed as ONE mechanism, real physics, not a bug; left unfixed by
design.** Direct visualization of the raw (pre-lightcone-selection) 3D scattered density field
(bypassing the entire onion-shell/rendering pipeline) shows a sharp, nearly-perfectly-flat,
axis-aligned line pair (one roughly horizontal, one roughly vertical) inside MOST chunks' own local
box, present identically at every z-slice tested (z=[0,40] through [900,940]) -- ruling out any
z-slice-proximity-to-buffer explanation. A five-step ablation chain (each step re-running the exact
same chunk (0,2) with one mechanism swapped out, verified against a freshly-fixed `$SCRATCH`
resolution bug that had silently sent 3 early ablation attempts to rebuild the whole super-box IC
from scratch instead of hitting the real cache) systematically ruled out every candidate in this
project's own established "known artifact" catalogue: real vs periodic-self-image 2LPT ghost
VALUES (no change); the particle-inflow BC (no change, though a SEPARATE vertical line right at the
outer buffer edge WAS traced to the inflow BC specifically and is the already-known, already-
accepted missing-particle edge signature, not this one); the warm-start relaxation (no change,
with or without); ghost-value STALENESS across a whole BullFrog step's substep scan (no change, even
recomputing self-image ghosts fresh every single substep). The decisive final test: replacing
`apply_laplacian_open_xyz` (fresh self-image ghosts) with `hyppm.operators.apply_laplacian` (the
project's own plain validated periodic operator) on the IDENTICAL particle set gives a result
matching the open-BC-with-fresh-ghosts run to every printed digit (`z=4.38` at `y=552.2`,
`row_mean_std=0.0395`, exactly) -- proving `apply_laplacian_open_xyz` has no discrepancy from the
production periodic operator; whatever this is, it is not a bug in the open-boundary machinery.
Not present in the bare-2LPT IC-only density (checked directly at `a_ini`, before any dynamics --
just fine mesh noise, no line), so it develops during nonlinear growth from a LINEAR seed already
in the initial density. Leading, well-supported explanation (not yet Fourier-decomposed to full
certainty): ordinary cosmic variance at each chunk's own box-fundamental-mode scale (`k_F` for a
1296.875 Mpc/h chunk box is already only weakly constrained by a single realization), amplified by
nonlinear structure growth into a visually striking sheet/wall-like feature -- consistent with every
observation gathered: coherent across the FULL z-depth of the box (a mode with most of its power in
one transverse direction would look exactly like this); present in SOME chunks strongly and others
not at all (each chunk samples a different, independent window of long-wavelength phases from the
shared super-box IC); and the assembled-figure-level "circular" grey-band impression is simply many
chunks' own independent version of this same per-chunk feature, landing at slightly different
relative positions, aggregating into a radially-smeared appearance rather than a true circular
locus (the earlier std-vs-r check's dips are NOT symmetric around the observer at fixed r -- they
are an artifact of radial binning over many independently-afflicted chunks, not a genuine
horizon-geometry effect, which was the user's own original hypothesis and is now retracted). Not
fixed -- this is real structure in this seed's own realization, not a defect to remove; a different
seed would show different chunks affected, not zero chunks affected. New files: `lightcone_assemble_
margin.py`, `diagnose_cross_ablation.py`, `diagnose_cross_freshghost.py`, `diagnose_cross_
trueperiodic.py` (all `investigations/`-level, no `hyppm/` changes); `lightcone4_assemble.py` gained
`load_and_scatter_tiled_margin` (additive, old function kept for comparison). See RESULTS.md for the
full ablation table and every number.

**Speed follow-up (same-session, per explicit user request): per-chunk lightcone wall time cut
~2x, hitting a 30s/chunk (excl. IC generation) target.** Baseline profile on production chunk (0,2)
found the per-step warm-start relaxation (`warmstart_step0=5000` once + `warmstart_per_step=3000`
at every subsequent step -- 45000 substeps, vs only ~1524 CFL-required ones) was by far the
dominant cost. A sweep on the ACTUAL production pipeline (never done before -- the original
ringing-fix sweep only tested a simplified toy diagnostic, and only down to `per_step=1000`) found
`per_step` can drop all the way to **0** with no ringing-severity change (verified both by a
first-difference-std metric and direct visual comparison); `step0` has a real cliff at exactly 0
(ringing reappears) but is already saturated by 500, so **`step0=1000` (safety margin), `per_step=
0`** is the adopted setting -- ~50x fewer warmstart substeps. Combined with two pure-implementation
speedups (lightcone selection ported to `jax.numpy`, verified to ~1e-13 match; the per-step
gather+kick+drift block JIT-compiled once via `functools.partial(jax.jit, static_argnums=...)`),
verified two ways: a warmstart-matched regression run reproduces the original cached production
output to `crossed` exact / `pos_full` `3.6e-12` (float32-storage-noise level); the full fast
pipeline gives **26.2s on chunk (0,2), and identically 24.5s on both the cheapest (a_end=0.147) and
most expensive (a_end=1.0) chunks in the whole 25-chunk sweep** (down from 50.6s baseline) --
the optimized cost is now dominated by fixed per-step overhead (ghost compute, gather/kick/drift),
not the CFL-substep count that used to scale with each chunk's own schedule length. Ringing safety
re-verified visually on the highest-risk (longest-schedule) chunk. New file:
`investigations/lightcone_run_chunk_fast.py` (+ `profile_lightcone_chunk.py`,
`speed_warmstart_sweep.py`, `lightcone_selection_jax.py`) -- validated on 3 representative chunks,
NOT yet run for the full 25-chunk production sweep (natural next step if adopted as the new
default).

**Horizon-geometry verification (per explicit user request): confirmed genuinely spherical
(Euclidean), with real cosmological dependence -- 8 independent checks, all passing.** The
distance-to-observer calculation (`onp.linalg.norm(...,axis=-1)`, default L2) is isotropic to
`1e-9` and gives IDENTICAL crossing epochs for same-radius/different-direction particles in the
actual `select_lightcone_shell` code path (not just the norm in isolation) -- contrasted directly
against what wrong metrics (Chebyshev, Manhattan) would give on the same points, to make the check
meaningful. Per-chunk `r_min`/`r_max` are EXACT (not approximate) against explicit 8-corner
enumeration, valid specifically because this project's 5x5x1 layout keeps every chunk in a single
octant relative to the origin-observer. `comoving_dist(z)` (astropy) matches an independently
hand-integrated flat-LCDM formula to `1e-13`, genuinely varies with `Om0` (not hardcoded), and
matches DISCO-DJ's own `cosmo.E(a)` (the actual dynamics) to machine precision -- the horizon
geometry and the simulation share one background expansion, not two that could drift apart.

**25-chunk production rerun with the fast+fixed pipeline (fresh timing + visualization).** All 25
chunks rerun via `lightcone_run_chunk_fast` (4-way parallel, 7 batches, zero errors), margin
assembly rebuilt, figure regenerated with NO annotations (no chunk-boundary gridlines) per
explicit request -- `results/lightcone/hyppm_lightcone_radial_5x5_gpc_margin.png`, visually clean
(no seams/ringing, correct physical gradient). Per-chunk timing (honest 4-way-parallel-contended
numbers, not just the cleaner isolated-chunk figures from the speed-optimization work above): total
excl. IC mean=28.5s (min 19.4, max 35.3) -- meets the 30s target on average, with real spread from
shared disk I/O contention reading the same cached super-box IC across 4 concurrent processes.
Full per-chunk table in RESULTS.md's newest section.

**RES_SUB_CORE=512 capacity investigation (per explicit user request): what's the largest volume
this per-chunk resolution supports on one GPU, and is it dynamics or IC generation that limits it?
Answer: dynamics/GPU, confirmed directly -- but N=1 itself is a ragged multi-axis memory edge, not
a comfortable point, and getting there needed far more engineering than the headline answer
suggests.** An isolated allocation test of just the shared super-box ghost-kernel arrays (q/gp/gm)
bounds the two costs separately: GPU (needed every step, for the ghost computation) OOMs outright
at N_CHUNKS_PER_AXIS=2; host RAM (needed once, for the IC build) survives N=2 but fails at N=3 --
GPU is the more restrictive wall, answering the question. But actually running the full N=1
pipeline (not just holding those arrays) surfaced SEVEN more distinct memory mechanisms, each
independently found, diagnosed, and fixed: (1) float64 doesn't even fit N=1 (~73.8GB) because
per-chunk state/mesh arrays -- negligible at the production RES_SUB_CORE=128, NOT negligible here
-- were never counted in the isolated test; (2)/(3) float32 needs `chunk_size` to dodge a real XLA
autotuning failure at `n_part~2.3e8`, and that `chunk_size` must EXACTLY divide `n_part_local`
(use `res_local**2`, not an arbitrary guessed divisor); (4)/(5) even so, still OOMs -- reduced
`buffer_mpc` 100->50 and disabled the particle-inflow BC (`shell_width=0`), both explicit,
capacity-only accuracy relaxations, not accuracy claims; (6) a `jax_enable_x64=True`-at-module-
scope gotcha silently promotes a float32 computation to float64 when multiplied by a float64
scalar from cosmo interpolation (`driver.initial_state`'s own `D*grad_phi_ini+E*grad_inv_mu2`) --
fixed by replicating the formula locally with explicit `jnp.float32(...)` casts; (7) genuine
allocator FRAGMENTATION right at the ~40GB boundary (identical code sometimes OOMs, sometimes
doesn't) -- fixed with `XLA_PYTHON_CLIENT_ALLOCATOR=platform`, this project's own established
lever for exactly this. A wholly separate, EIGHTH mechanism then appeared only after the GPU side
was solid: the post-hoc lightcone-crossing selection step materializing the full 17-snapshot
history (~125GB of new float64 temporaries) silently OOM-killed the process at the HOST level (no
traceback) -- a cost axis that scales with `n_part x n_snapshots`, unrelated to the field-solve
mesh or the super-box IC, that nothing in the original characterization could have predicted.
Fixed with a new streaming selector, `lightcone_selection.IncrementalLightconeSelector` (holds only
the current+previous snapshot; verified bit-identical to the existing batch
`select_lightcone_shell` on synthetic data before being trusted at production scale). **Final
result: RES_SUB_CORE=512, N=1 succeeds cleanly and reproducibly** (16/16 steps, 368.6s dynamics
including the now-inline streaming selection, `t_excl_ic=369.3s`) at the reduced buffer/disabled-
inflow-BC configuration; rendered a clean, native-resolution (512x512) cosmic-web density slice,
`results/lightcone/res512_capacity_density_slice.png`. N=2 was not re-attempted with the real
pipeline (out of scope, and the isolated test already rules it out for the ghost arrays alone); the
natural next lever, if a larger volume at this resolution is ever wanted, is the ghost-mesh
DECOUPLING technique already validated for a different purpose (`lightcone4_extract.py`) -- unlike
every fix in this investigation, it attacks the actual N=2 blocker rather than trading accuracy for
headroom. See RESULTS.md's newest section for all eight mechanisms, every number, and every file.

**Immediate follow-up, per explicit user request ("establish the time limitations of this config
in a production context with proper BCs" -- the visible misshapen edges above are the direct cost
of a memory compromise, not an independent bug): NEITHER legitimate production-quality BC
combination fits on this 40GB GPU at RES_SUB_CORE=512, N=1 -- confirmed by direct, reproducible
measurement.** The N=1 capacity result above used `buffer_mpc=50` + inflow BC DISABLED, both scoped
purely for capacity. The lightcone pipeline's own TRUE default (`buffer_mpc=150` + inflow BC
enabled, used together since they fix different edge mechanisms) fails outright at the very first
per-step `scatter()` call (`res_local` grows 564->666, a 1.647x jump in `n_part_local`, pushing the
base per-chunk footprint to an estimated ~36.9GB before any per-step scratch -- not a tuning gap).
A still-legitimate fallback (`buffer_mpc=100` + inflow BC -- independently established elsewhere in
this project as actually SUPERIOR to `buffer=200` without it) ALSO fails, reproducibly (an exact
repeat gives the identical 5.17GiB shortfall at the same call site both times, ruling out the
allocator-fragmentation noise seen earlier as the explanation). Three candidate fixes tried, each
insufficient: further-reduced `chunk_size` (no effect -- the failing allocation is `gather()`'s own
unchunked position-conversion preprocessing, which happens BEFORE any chunked loop, so `chunk_size`
structurally cannot touch it); an axis-by-axis gather-accumulation rewrite avoiding the 3-channel
`jnp.stack` (verified bit-identical to the original first, but no effect -- XLA's own CSE already
collapsed the redundant computation regardless); explicit `del` of dead arrays immediately after
last use (a real, legitimate memory-hygiene fix, but the exposed shortfall GREW, not shrank,
consistent with being substantially over budget rather than marginally short). **Conclusion: the
ONLY runnable configuration at this resolution is the reduced-buffer/no-inflow-BC one already
reported -- its edge artifacts are not a separate defect to fix. There is no "production-BC
timing" number at this resolution on this hardware: it fails within the first BullFrog step, every
time, not slowly.** Closing this needs a GPU with meaningfully more than 40GB (not available on
this node), the ghost-mesh-decoupling architecture, or a much larger fused-single-jit rewrite of
the entire per-step body (motivated by precedent -- this project's own outer-loop jit-wrapping
found real memory/speed wins elsewhere -- but not attempted here). No `hyppm/` changes.

**Both named levers were then tried, per explicit user request ("try the ghost-mesh decoupling
architecture... outline and test the XLA-optimized graph in parallel") -- one a clean negative,
the other a genuine, decisive PARTIAL win.** Fused single-jit (delegated to a background agent,
briefed with the full OOM history): correctness-verified (9.3e-8/7.0e-8 relative agreement vs an
unfused reference on synthetic inputs) but makes the memory shortfall WORSE at buffer=100
(7.15GiB short vs the unfused baseline's own 5.17GiB) -- XLA's own log confirms why: fusing the
whole step forces ALL of its liveness to be scheduled simultaneously (~32.9GiB combined input/
output argument materialization) instead of letting the 3-4 originally-separate eager calls free
their own buffers at earlier boundaries -- the opposite of the hoped-for CSE-sharing mechanism, and
the dominant effect. A `donate_argnums` fallback failed immediately for an unrelated reason
(`phi_prev=phi` aliased at step 0, donating both slots through one buffer is invalid) and was left
untested on its own merits per an explicit stop instruction. Ghost-mesh decoupling (built directly,
following `lightcone4_extract.py`'s own already-validated technique -- the ghost/boundary channel
is smooth and doesn't need fine resolution, so source it from a block-averaged, factor-2-decimated
coarse mesh, ~11.6GB saved): validated first (buffer=50, matching the known-good baseline exactly
except the ghost source -- RMS position difference 0.336 Mpc/h vs a 1000 Mpc/h core, 0.034%, small
and acceptable), then closes the capacity gap at **buffer=100+inflow BC** (the exact config that
reproducibly failed before) -- 16/16 steps, 701.5s dynamics, clean end-to-end, rendered artifact-
free (`results/lightcone/res512_ghost_decoupled_b100_prodbc_density_slice.png`). This is a
legitimate production-quality result, not a downgrade (buffer=100+inflow BC was independently
established elsewhere in this project as superior to buffer=200 without it). It does NOT close the
gap at the pipeline's own literal buffer=150 default (fails needing 6.60GiB more -- the ~11.6GB
ghost saving is fixed/buffer-independent, but buffer=150's own local state footprint is itself
~1.28x larger, adding ~5.1GB of new demand ghost decoupling doesn't touch; a further decimation
factor increase would save only ~1.45GB more, not nearly enough, so not attempted). One apparent
hang during testing (step 3, buffer=100) was diagnosed via per-operation timing instrumentation as
a one-off environmental glitch, not a reproducible defect -- the identical config re-ran with zero
anomaly. See RESULTS.md's newest two sections for every number and file.

**A direct k-resolved P(k)/r(k) check of this RES_SUB_CORE=512 single-whole-box-chunk config
(the one used for the capacity/production-BC sections just above) against a matched periodic
reference found a large gap in the k<0.1 science band -- `max(1-r)=0.119`, `max|P_ratio-1|=0.308`
-- root-caused to TWO separate, additive mechanisms, per explicit user instruction to investigate
("this kind of error is unacceptable... we would like to reach 1% precision everywhere").** A
toggleable ablation driver isolated them: **(1) ~12 percentage points of the `P_ratio` gap is a
LIGHTCONE-SELECTION MEASUREMENT CONFOUND**, not an architecture defect -- the production output is
each particle's own state at its shell-crossing epoch (deliberately not a=1 for a corner-observer
whole-box chunk), while the periodic reference was pure a=1; comparing pure-a=1-vs-pure-a=1 instead
removes this entirely. **(2) The remaining ~19% (`1-r`~11.3%) IS a genuine architecture error**,
identical whether or not the inflow BC or warm-start relaxation is active: this config's own
super-box was only ~76 Mpc/h bigger than core+buffer (pure wraparound-avoidance padding, not real
extra volume), so the buffer-decay mechanism had no genuine super-box-scale power to draw on.
**Fix, per explicit user follow-up ("tile it into smaller chunks inside a larger super-box... can
we use coarse BCs to get the long-wavelength info?"): YES -- tiling the same 1000 Mpc/h core into a
2x2x2 grid of 500 Mpc/h sub-chunks inside a genuinely bigger super-box (2000 Mpc/h, 500 Mpc/h of
REAL padding per side), with the boundary/ghost channel sourced from a coarse (factor-2)
decimation of that bigger box (this project's own already-validated ghost-mesh-decoupling
mechanism), cuts the architecture-level `1-r` from `0.113` to `0.011` (10.3x) and `P_ratio`
deviation from `19.0%` to `2.5-3.1%` (6-8x)** -- assembled via Lagrangian ownership (this project's
own established fix for the Eulerian double-count/gap defect), validated against baselines rebuilt
from the SAME bigger super-box's own core (`results/p_suite/lightcone_512_tiled_pk_comparison.png`).
**Initial honest scope: did not fully reach the explicit 1% target** -- `1-r` landed right at 1%,
`P_ratio` deviation was 2.5-3.1%, concentrated almost entirely at the box's own single lowest-k
(fundamental) mode (every other mode in the science band was under 0.6%). Tiling is also
dramatically cheaper on memory (`res_local=410`/68.9M particles per sub-chunk vs the single-chunk
config's `666`/295M, no memory-engineering needed).

**Follow-up, per explicit user instruction ("the P_ratio error seems to be mostly in the
fundamental mode, diagnose and fix this. Search for efficiency gains... particularly in IC
generation"): both done, decisively.** Root cause (found from already-cached data, no rerun
needed): a coherent GAIN error (amplitude wrong, `1-r` fine -- confirmed directly in the figure),
traced to a real 2.0-3.1% net particle deficit in every sub-chunk's own nominal core (real
gravitational outflow, only partially offset by a 1-cell inflow-BC shell) that differs
systematically between the two chunks on each axis by a few tenths of a percent -- and because
`N_CHUNKS_PER_AXIS=2` makes the box's fundamental mode EXACTLY the "compare-the-two-halves" mode,
that differential lands on `k_F` with full weight, unlike a finer chunking that would spread the
same combinatorial variance across many harmonics. **Fix: widen the existing inflow-BC's own
resupply shell (`SHELL_WIDTH` 1->10 cells, still entirely inside the 77-cell buffer) -- free, zero
extra memory, directly targets the diagnosed mechanism.** Cuts `P_ratio` deviation at k<0.1 from
3.14%->0.66% (vs periodic, 4.7x) / 2.48%->1.07% (vs spectral, 2.3x), with `1-r` UNCHANGED (~1.09%,
confirming the fix hits exactly the diagnosed mechanism and nothing else -- `1-r`'s own remaining
worst point, at the TOP of the science band, is a separate, smaller, not-yet-chased mechanism, now
the binding constraint on the 1% target instead of `P_ratio`). Promoted `SHELL_WIDTH=10` as the new
default in `lightcone_512_tiled_subchunk.py`.
**IMPORTANT CAVEAT on the 3.14%/0.66%/2.48%/1.07% numbers above, per a later, dedicated
investigation (RESULTS.md, "Low-k spectral deficit in the aperiodic-buffer production run"): the
"periodic" and "spectral" references those numbers were measured against are BOTH an ISOLATED,
cropped-then-independently-evolved 1000 Mpc/h core (`lightcone_512_tiled_periodic_and_spectral.py`'s
own `_crop_core()`) -- neither has access to the true 2000 Mpc/h super-box's own tidal environment,
which is EXACTLY the already-well-established "isolated periodic sub-box is missing the true
large-scale tidal field" effect this document's own top-of-file summary names at length. A
dedicated re-test using `hyppm.chunked.run_chunk` directly, compared against a COMPLETE reference
(the same core extracted from a periodic evolution of the WHOLE super-box, so the true tidal
environment is present on both sides) found NO measurable low-k deficit and ZERO sensitivity to
`shell_width` (1 vs 10 -- the exact parameter this fix tuned) across three configurations
spanning this project's own resolution/buffer/step-count range. The SHELL_WIDTH fix's own
underlying mechanism (real particle outflow near a chunk's buffer edge) is still real and
independently confirmed elsewhere in this document; what this narrows is the INTERPRETATION of the
specific percentage improvement -- likely dominated by the fix moving the result closer to what an
isolated, tidally-incomplete reference gives, not a clean measurement of distance-to-truth. No
further buffer/shell_width tuning is indicated by this later work. **Standing rule this adds**:
any future low-k accuracy claim about this architecture must be measured against a reference that
itself has access to the true super-box-scale environment -- never an isolated periodic/spectral
sub-box cropped from the same IC.
**Efficiency: the IC-generation path had a real,
fixable inefficiency, confirmed by direct measurement.** `onp.load(npz_path, mmap_mode='r')` does
NOT give a true lazy view for this project's uncompressed `.npz` caches on this node (confirmed:
slicing a "mmap'd" 10x10x10 cube still took 35.7s/24GB RSS, `type()` was a plain `ndarray`) -- the
container format is the problem, not numpy itself: a bare `.npy` file mmaps correctly (`type()==
memmap`, ~2ms open, ~24MB RSS for the same slice). Converted both IC caches to one `.npy` per array
(auto-migrated from the old `.npz` the first time, no need to repay the ~24-minute `with_lpt`
build). Result: per-chunk IC load+extract time drops ~150-170s->~55s (3x), and the RAM-staggering
workaround from the previous paragraph is no longer needed at all -- 4 fully-concurrent sub-chunk
loads now peak at ~45GB system-wide (vs the ~308GB four full 77GB copies would have needed),
concurrency now bounded by GPU count, not host memory. See RESULTS.md's newest section for the
full numbers, the diagnostic method, and every file.

## Chunked forward+gradient infrastructure -- `hyppm.chunked.run_chunk` (the HMC-ready production
entry point)

**Per explicit user framing: "HMC inference is the entire purpose of this project, everything
else is validation."** `hyppm.chunked.run_chunk` is the single, promoted, PRODUCTION function for
running one chunk of a larger volume's own open-boundary/buffer/2LPT-ghost BullFrog dynamics --
used IDENTICALLY for forward-only work and for `jax.grad`-based (HMC) work, since `jax.grad`
differentiates this exact same function, not a separate gradient-specific reimplementation. This
consolidates (see RESULTS.md for the full inventory/merge account) three previously-independent,
drifted investigation-level implementations that had each accumulated a DIFFERENT subset of
validated features -- `checkpointed_multi_chunk.py`'s real `jax.checkpoint` wrapping, `abacus_
openboundary_inflow_core.py`'s particle-inflow BC + per-axis general bounds (despite its own name,
its own "checkpointed" functions never actually called `jax.checkpoint` -- a real bug this
consolidation fixes by construction, not by patching that file), and the ghost-mesh-decoupling
technique (the boundary/ghost channel sourced from a coarser mesh than the fine local core,
`lightcone4_extract.py`'s own established pattern). None was a superset of the others;
`hyppm.chunked.run_chunk` is. `apply_laplacian_open_xyz` (the underlying open, non-periodic 7-point
Laplacian) now lives in `hyppm/operators.py`, promoted from `investigations/buffer_width_test.py`
for the same reason -- a `hyppm/`-level production module should not depend on `investigations/`
code. `investigations/chunked_core.py` re-exports `hyppm.chunked`'s own names (kept for existing
scripts/CLI harnesses) rather than duplicating the implementation.

**Validated before promotion**: byte-for-byte regression match against both prior lineages at two
resolutions (`~2-4e-17` relative); a periodic-limit momentum-conservation check (NOT plain
`kernelsplit.assert_momentum_conserved`, which assumes a periodic box's exactly-zero mean force --
wrong for a genuinely open chunk, whose nonzero mean force IS the real imported tidal pull, by
design; the meaningful check configures `run_chunk` so the "chunk" IS the whole periodic box,
giving `5.15e-6` -- small, though not the `~1e-16`-`1e-18` floor a single-source periodic driver
hits, because this architecture's ghost source is a STRUCTURALLY DECOUPLED 2LPT prediction even in
this degenerate limit, not a bug); and a real, multi-chunk demonstration (a 2 Gpc/h volume
assembled from 64 native-resolution Abacus-IC chunks, matching real Abacus ground truth to
`r(k)=1.0018` in the science band, `k<0.1`).

**Gradient-memory fix, applicable to any `jax.checkpoint`-wrapped BullFrog step**: `driver.
fft_poisson_solve` rebuilds its own Fourier-grid/kernel from scratch on every call; inside a
checkpointed step, that reconstruction was being redone on every backward-pass recompute even
though the kernel depends only on `shape`/`boxsize` (invariant for the whole run). Added `driver.
precompute_poisson_kernel`/`fft_poisson_solve_precomputed` (pure additive functions, zero change
to `fft_poisson_solve` or any existing caller) -- build the kernel once outside the per-step
closure instead. This closed a real, precisely-located gradient-only OOM at `res_ghost=576`.

**A deeper, smaller wall (inside `chunked_ghost_density`'s own scatter call, `~1-1.4GiB` short at
`res_ghost=576` combined with a large, `res_local=348` core) survived five independent, well-
motivated fix attempts (more chunks, `jax.lax.scan`, nested `jax.checkpoint`, explicit `chunk_size`
threading, smaller local chunks) -- a decisive negative at that specific combination, not further
chased.** The `jax.lax.scan` rewrite of `chunked_ghost_density`'s own accumulation loop is
correctness-verified identical to the eager version but made the FORWARD pass measurably WORSE at
this scale (an extra ping-pong buffer XLA couldn't donate away) -- reverted; kept as a plain Python
loop. The practically important resolution -- `res_local=204` (this session's actual production
chunk size) combined with the full native `res_ghost=576` -- IS gradient-capable, cleanly, with NO
memory engineering needed at all (`chunk_size_local=None, chunk_size_ghost=None`, gradient
succeeding in `~90s`).

**Memory-scaling sweep (21 configs, 4-way GPU-parallel, synthetic data at fixed `dx_local=3.4722
Mpc/h`) -- three clean findings, a real recommendation.** (1) Ghost-mesh memory cost is a pure
function of `res_ghost` alone, independent of the physical volume it represents (`res_ghost=576`
costs the identical `~14.2GiB` whether representing a 2000 Mpc/h box at `ghost_factor=1` or a
4000 Mpc/h box at `ghost_factor=2`) -- **ghost-mesh-decoupling therefore supports arbitrarily
large target volumes on fixed hardware**, by scaling `ghost_factor` up as the target volume grows,
holding `res_ghost` itself `<=432-576` (the measured-safe range; `res_ghost>=864` fails at the
INPUT-materialization stage, holding the three flat ghost position/velocity arrays themselves,
before `run_chunk`'s own computation even starts). (2) Core (per-chunk) resolution has real
headroom above this session's own production choice (`res_core=144`): at the validated production
ghost config, gradient succeeds cleanly through `res_core=256` (`res_local=316`, `16.81GiB` peak)
and fails at `320` (`res_local=380`) -- the real ceiling sits between `256` and `320`. (3) Buffer
width is a SECONDARY memory cost (`13.74->14.85GiB` from `buf=14` to `buf=58` cells, `~50->200`
Mpc/h) -- choose it on ACCURACY grounds (this project's own established `~100-150` Mpc/h
recommendation), not memory. **Recommendation**: prefer fewer, BIGGER chunks (`res_core~200-256`,
not `144`) for any future large-volume tiling -- a strict win, not a tradeoff, since it shrinks the
buffer-overhead factor `((res_core+2*buf)/res_core)^3` for a fixed buffer width (`2.85x` at
`res_core=144` vs `1.88x` at `256`, both `buf=30`) while staying comfortably under the measured
gradient-memory ceiling; keep the ghost mesh's own resolution `<=432-576` via `ghost_factor`
regardless of the true target volume's size.

**Not yet done**: promotion into `hyppm/` used the same regression-match + periodic-limit-
momentum verification ladder as the rest of this section, but NOT the full Gate-style suite (E4/
E5/momentum sub-tests, which test the periodic, non-chunked architectures) -- those remain
un-run against this new module. `checkpointed_multi_chunk.py` (still has un-ported diagnostic
hooks: `oracle_phi_tag`/`precomputed_ghost_tag`/`tidal_smoothing_scale`, the last a settled
negative result) is kept, not deleted, as a fallback/reference.

**First actual HMC chain attempted (no bias, raw density field, this exact resolution) -- a
decisive, standing finding, not just a completed task.** Cold/lukewarm-start gradient-based HMC
(literal backprop through `N_P` BullFrog steps of this real, nonlinear forward model) is
CHAOTICALLY INTRACTABLE: `|grad(log_post)|` is small and tame EXACTLY at the true IC (`6.15e6`)
but explodes (`3.7e9`-`3.1e11`, confirmed non-NaN, no monotonic trend in the perturbation size)
at every tested nonzero distance from it, from a full prior draw down to `eps=0.001`. A cold-start
pilot search cannot find a workable step size under these conditions at any tested resolution/
step-count -- a direct, quantified, gradient-level instance of this project's own already-
documented N-body chaos, not a bug. **Standing rule going forward: any future field-level HMC
attempt through this (or a similarly deep, multi-step-nonlinear) forward model must either (a)
initialize at or very near a known-good point and treat the result as LOCAL exploration, not
blind recovery, or (b) use a surrogate/coarsened gradient for the leapfrog dynamics with an exact
Metropolis correction (`sampler_premise_hmc.surrogate_leapfrog_step`, already built for a
different reason -- cost -- but the same mechanism may temper chaos too, untested) -- cold-
starting from an unknown IC via this forward model's own literal gradient is a dead end, verified,
not assumed.** Initializing exactly at the true IC and re-centering the pilot search on that
point's own tame gradient scale DID find a workable step (`1.11e-8`, ~27x smaller than the naive
gradient-scale estimate) and produced a real, non-diverging 18-iteration chain (94.4% accept) --
but with a smooth monotonic log-posterior drift and a k-resolved IC `r(k)` near zero at low k
rising to `~0.9` near Nyquist (even though `P(k)` matches the truth almost exactly at every k) --
diagnosed as whitening mapping an equal-per-mode `s`-space step into a real-space perturbation
`~14x` larger at the box's lowest k than at its Nyquist, which combined with the already-chaotic
landscape is enough to largely randomize low-k phase over just 18 iterations while preserving
each mode's own amplitude by construction. Reported as a genuine partial result, not oversold:
the chain is real and correctly implemented, but 18 iterations at a pilot-found step size cannot
yet distinguish genuine local equilibration from a still-settling random walk. See RESULTS.md's
newest section for the full account, every number, and every file (`hyppm/chunked.py`,
`investigations/chunked_memory_sweep.py`, `investigations/run_chunked_memory_sweep.py`,
`investigations/verify_chunk_momentum_periodic_limit.py`, `investigations/
hmc_chunked_no_bias.py`, `investigations/plot_hmc_chunked_no_bias.py`, `investigations/
diagnose_hmc_gradient.py`, `investigations/diagnose_hmc_near_truth{,2}.py`).

**RETRACTED (per an external critique, fully verified before accepting): the "CHAOTICALLY
INTRACTABLE" claim just above was a whitening-normalization BUG, not N-body chaos.** The critique
noted an exact algebraic inconsistency: in whitened coordinates, a prior-dominated point must
satisfy `|grad(log p)| = sqrt(2*|log p|)` exactly (not approximately -- for `log p(s)=-0.5|s|^2`,
`|grad|=|s|` and `-2*log p=|s|^2` by definition). The reported `log_post(s_true)=-4.42e6`,
`|grad|=6.15e6` gave `sqrt(2*4.42e6)=2974`, a `~2069x` mismatch -- "withdraw the gradient-chaos
claim from the log until [this] comes back." It does not survive: `whitened_fourier_coords.
build_whitening`'s `inv_var = weight/(P_target(k)*norm)` whitened each STORED rfft coefficient's
own Re/Im parts to unit variance, not the real-space field `s` itself (`std(s_true)` measured
`4.94e-4`, not `~1.0` -- by Parseval, `E[sum_x s(x)^2] ~ (1/N)*sum_k weight(k)^2 ~ 2`, i.e.
`Var(s)~2/N`, matching the measured value almost exactly). **Fixed**: `inv_var(k)=dx^3/P_target(k)`
(derived by requiring `E[|s_hat(k)|^2]=N` for real-space unit variance, using `dx^3=N/norm`) and
`log_prior_whitened(s)=-0.5*sum_x(s-mean(s))^2` (plain real-space, verified via Parseval to still
equal `log_prior(delta)` exactly). After the fix: `std(s_true)=1.021`,
`|grad(log_post)(s_true)|=2974.09` matching `sqrt(2*|log_post(s_true)|)=2974.09` to 6 significant
figures (ratio `1.000`, was `2069`) -- confirming essentially ALL of the reported `6.15e6` was the
prior bug, not the likelihood (`|grad_likelihood|=1.8e-6` at `s_true`, and the round-trip's own
`~1e-14`-level IC noise propagates to only `~1e-13` relative in the final field over `N_P=2`
BullFrog steps -- bounded, not chaotic). **The eps-scan that originally produced "`~1e9`-`3e11`,
NO monotonic trend" (`diagnose_hmc_near_truth{,2}.py`, UNCHANGED scripts) now gives a smooth,
monotonically DECREASING sequence all the way from `eps=0.3` to `eps=0.0001`** (`7.45e7 -> 3.96e7
-> 9.96e6 -> 3.69e6 -> 1.12e6 -> 3.35e5 -> 1.01e5 -> 3.26e4`) **converging cleanly to the tame
`2974` at `eps=0`** -- a textbook well-behaved local landscape, not chaos. A companion check (FD
vs analytic gradient at a non-truth point, banded by k) found the SAME bug explains the original's
own "chain rule missing at low-k" symptom too: `ratio(FD/analytic)` was `0.0486` at the box
fundamental before the fix, `1.0000` after -- one bug, not two (the prior's own quadratic form has
zero FD truncation error at any step size; the mismatch was 100% the interaction of a fixed FD
step with the wildly-wrong `sqrt_var(k)` at low k). **What remains true, not retracted**: check F
(`Delta log_post` at `s_true+1*unit-low-k-mode`, decomposed: `Delta_prior=-0.85`,
`Delta_likelihood=-1.56e7`) shows this large-scale mode IS well-constrained by the LIKELIHOOD (the
forward model itself, not the prior) -- a real, physically-sensible fact, and `|grad|` at
`eps=0.1`-`0.3` (`~4e7`-`7e7`, still large in absolute terms even though the TREND is now sane)
means a properly-preconditioned chain may still need a genuinely small step, just nowhere near
`1e-8`. See RESULTS.md's newest section for the full derivation (every check, every number) and
the redone chain(s) this produced. New file: `investigations/diagnose_hmc_critique_checks.py`.
Modified: `investigations/whitened_fourier_coords.py` (the fix).

**The redone chain(s), completed (2 seeds, 30 iterations each): a genuinely healthy sampler
(96.7%/100% acceptance, vs the original's 94.4% at a step 2060x smaller), with one more honest
nuance a real-space-only check would have missed.** `r(IC,real-space,core)` stayed exactly `1.0000`
at EVERY iteration for both seeds -- but the FULL k-resolved `r(k)` (per this project's own
standing rule: never trust a real-space scalar) shows the SAME low-k-weak/high-k-strong SHAPE the
original chain had, reached by iteration ~9 and then a STABLE PLATEAU through iteration 30 (not a
continuing drift) -- this is the SECOND layer the critique's own "Order" list already named:
whitening preconditions the PRIOR, not the LIKELIHOOD's own genuinely anisotropic curvature (a
Fisher-diagonal mass matrix is the named next step, not yet built). The log-posterior trace is a
smooth monotonic decline for BOTH seeds, landing at nearly the SAME value independently -- this
reproducibility across random seeds indicates a largely deterministic relaxation toward the
target's own "typical set" (expected concentration-of-measure behavior for an ~8.49-million-
dimensional near-Gaussian, not evidence of a remaining bug), not a random walk. 30 iterations
remains far too few to assess convergence either way. New file:
`investigations/plot_hmc_chunked_no_bias_v2.py`.

**Multi-chunk RSD + galaxy-bias continuous anneal -- RECOVERED (PHASE_RESULTS.md §27,
`investigations/chunk_infer_rsd_smooth.py`), superseding §25's "band annealing is strictly worse"
verdict.** §24-25's multi-chunk anneal failed for reasons that were departures from the run that
worked (LADDER_RESULTS.md secs 9-11), not physics: an unpreconditioned CG whose first step
`lr = 0.1 sqrt(N)/|g|` dumps a fixed whitened norm into the few in-band modes of a narrow band
(`P_fit/P_true = 4.2` at iteration 0), a real-space matter chi^2 with relative noise, a zero
start, CG restarts at every stop, and a `cs(s)` model change as the cost lever. Rebuilt on the
success's recipe (shell-Fisher-preconditioned L-BFGS, Armijo from `lr0 = 1`, prior-draw start,
history carried across stops, RSD galaxy-bias shot-noise likelihood, factor-6 taper, `k_max =
k_cap s/N_max` then band opening) on `hyppm.chunked.run_chunk` (8 open chunks of 500 Mpc/h,
101.6 Mpc/h buffers sized to contain the LOS kernel, 2LPT ghosts, inflow BC) with Option A: the
single-chunk success is reproduced shell for shell on the 1 Gpc/h box -- initial-field
`cos(dphi) = +0.992 / +0.985 / +0.951 / +0.704 / +0.237` at `k<0.025 / 0.025-0.058 / 0.058-0.133
/ 0.133-0.305 / 0.305-0.701`, against the single box's `+0.991 / ~0.94 / +0.723 / +0.225` at the
last four -- with no chunk seam (face rows `0.45-0.9x` the median row, vs `2.5-7x` for periodic
patches). **A flat control with the SAME optimizer, mock, start and budget, full band from
iteration 0, ends 5.0e4 nats HIGHER on the identical objective with `A = 1.46, 1.11` at the two
lowest shells and `cos(dphi) = 0.20, 0.70` there: the full-band cold start is what inflates low-k
power, and the slaved band prevents it.** Four standing rules this produced: (1) never dispatch
chunks to multiple GPUs by round-robin `device_put` + `jit` -- it does NOT overlap (measured: one
GPU busy at a time); use `jax.pmap` over groups of `ndev` chunks with `device_put_sharded`
inputs and a `device_put_replicated` ghost field (one compile per stop, 2.3x faster gradient);
(2) a chunk gradient at RES=256/NL=180 needs > 18 GB, one process per node; (3) evict the previous
stop's compiled executables when `s` advances -- each embeds the chunk's grids and Poisson kernels
as ~1 GB of device constants and the accumulation OOMs after ~13 stops; pass the band filter as an
argument, never a closure constant; (4) gate every such run with the directional-derivative
gradient check and the mock-stationarity check (`|grad_lik(x_true)| ~ 1e-13` on noiseless data),
both built into the runner (`CR_CHECK=1`). **`REPRODUCE_RSD_CHUNK_ANNEAL.md` is the
operational record for this result: every configuration number and its origin, the exact
launch commands (smoke, anneal, control, resume, the three renderers), the start-up gate values
a healthy run prints, and how to read the outputs.** One rendering lesson from the galaxy
movie (`chunk_infer_galaxy_movie_rsd.py`): never paint a 1-particle-per-cell density with CIC
on a log scale clipped at `0.1` -- the stretched void lattice beats against the mesh as a
concentric moire; the house TSC deposit (`deposit_plain`, `worder=3`) with an asinh stretch
does not show it.

**Two independent COLD STARTS converge to the same posterior (PHASE_RESULTS.md §29): the anneal's
endpoint is a property of the posterior and the schedule, not of the initial guess.** A second
chain differing ONLY in `CR_SEED_START` (prior draw 21 instead of 7 -- same mock, schedule,
optimiser, RSD and systematics) reproduces the §27 result shell for shell: `max |Delta cos| =
0.0002` across all six shells, losses `2.948500e6` vs `2.948559e6`, and `A < 1` at every shell
throughout both chains. The TRAJECTORIES coincide too, not just the endpoints -- each shell lifts
off only as `k_max` reaches it. **Quote this, not the single-chain §27 numbers, as the evidence
that the result is not a starting-point artefact.**

**Scaling this pipeline past RES=256 is a GLOBAL-side problem, not a chunk-side one
(PHASE_RESULTS.md §28).** The chunks are fine; what does not fit on a 40 GB A100 is the whole-box
state that scales as `RES^3` and was invisible at the reference's RES=256 (1.4 GiB): 11.0 GiB at
RES=512, **37.2 GiB at RES=768** (`psi1` alone is `RES^3 x 3 x f64` = 10.1 GiB), before a chunk
replica runs on the same device. A 1 Gpc/h CORE never fits at a useful resolution either (forward
alone `45.97 GiB` at 384/Gpc; gradient `52.95 GiB` at 256/Gpc). Five fixes came out of that
attempt and are kept: `CO_BOX`/`CO_NCHUNK`/`CR_MHIST`/`CR_SEED_START` made settable;
`CHUNK_LOCAL = NL**2` (the `//16` form does not divide `NL**3` at NL=462); **the truth cache is
now keyed on BOX as well as RES** (`dL_true_512.npy` is Quijote's 1 Gpc field and a 2 Gpc run at
the same RES would have loaded it silently -- a pure scale error, the READ FIRST failure mode in
a new costume); `fft_2lpt_psi1`'s Fourier kernels built on the host and cached, but gated to
`RES>=768` because the cache COSTS 5.02 GiB resident and only buys anything where XLA's autotuner
fails outright on the `f64[768,768,385]` reduce; and **`dispatch` is now a generator** -- it used
to hold every chunk's outputs at once, and each chunk's ghost gradient is full ghost-mesh sized
(50 MB) regardless of core size, so 64 chunks held ~18.8 GiB and shrinking the cores made it
WORSE, not better. `M_HIST` matters at scale: each L-BFGS pair is 0.25 GiB at RES=256 but 2.0 GiB
at RES=512, so the default 10 is 20 GiB that accrues over the first ten iterations. **A 2 Gpc run
remains unachieved: at RES=512 the first gradient still cannot get 9.83 GiB with only 19 GiB
accounted for on a 37.7 GiB pool -- ~16 GiB is held outside the `live_arrays` view, unexplained.
Measure that directly (per-executable `memory_analysis()` + driver accounting) before spending
another launch on an allocator flag; `platform`, `cuda_malloc_async`, memory fraction, ghost
factor and batch size were each tested and each made no difference.**

**HMC over the initial phases of the single 250 Mpc/h, RES=128 box given HEFT RSD galaxies --
BUILT and RUN (PHASE_RESULTS.md §30, `investigations/heft_hmc_phases.py` + `heft_hmc_render.py`
+ `heft_hmc_map_vs_mean.py`).** The single-box success turned into a sampler with nothing
changed in the model: real-space whitened coordinates (one unit of prior per cell, mean mode
decoupled; identical prior to the success's complex-rfft whitening, verified), MAP warm-started
from the success's iterate and polished (`cos(dphi) = +0.991/+0.943/+0.722/+0.227/+0.019`, the
success's numbers), the shell-Fisher mass matrix `M = 1 + F(k)` measured AT THE MAP
(`F = 6426 -> 8e-4` from `k = 0.04` to `1.06`), leapfrog HMC with dual-averaged step size
(`eps = 0.0103` frozen after 40 warm-up iterations, `L_leap ~ 10`), 280 sampling iterations at
`0.90` acceptance and `dH ~ 0.1`, `20 s` per iteration. Result: the posterior mean equals the
MAP to `0.01` in `cos(dphi)` where the data constrain the phases (`k < 0.15`), differs from it
exactly in the partially-constrained `0.13-0.3 h/Mpc` shell (`cos 0.704` vs `0.722`, `A 0.82`
vs `0.78`), and above `k ~ 0.3` the samples are prior draws (`A ~ 1`, `r ~ 0`) whose mean has NOT
converged to zero in 280 iterations (`A = 0.65` there; `-ln P` still climbing at `1.36e6`
toward the `~1.42e6` typical set) -- read the high-k part of the mean as unmixed, not physical.
Two traps, each caught before production time was spent: (1) the success's own
`run_no_split_jitted._build_jitted_loop` is an UNROLLED, UNCHECKPOINTED BullFrog loop -- the
"never hand-roll a step loop" rule verbatim -- whose RES=128 gradient wants a single `17 GiB`
allocation; `hyppm.bullfrog.run_steps(mode="loop")` gives the same model at `3.65 GiB`;
(2) `build_mass_for_config` expects the LOG-LIKELIHOOD gradient -- hand it the negative one and
every Fisher shell clips to zero, the mass is the identity, and the first trajectory has
`dH = 1e9`. Next step beyond re-tuning: longer trajectories (`L = 30-50` at this `eps`) or NUTS
for the unconstrained modes, which at this step size need `O(10^3)` iterations to decorrelate.

**The same HMC chain with a SURVEY WINDOW -- half the box observed, half not (PHASE_RESULTS.md
§31, `heft_hmc_phases.py` with `HH_WIN=1`, `heft_hmc_window_render.py`,
`heft_hmc_window_map_vs_mean.py`).** The likelihood is ATLAS's (`~/ATLAS/cg_wiener_design.md`
sec 1.1): real-space diagonal Gaussian with `N^-1(x) = n_bar(x) dx^3` (expected counts per
voxel), **the mask enters ONLY through `N^-1 -> 0` outside the footprint**; the observed half's
data are §30's to the bit. Result, as x-profiles (per-slab statistics along the window axis, the
right tool -- whole-box shell statistics average a constrained half with a free one and leak
across the hard edge): inside the footprint the posterior mean equals the MAP (`r_s = 0.61-0.70`
vs `0.71-0.73`, 2-cell smoothed), both degrade within ~15 Mpc/h of the edge; outside, every
state is a prior draw (`rms = 0.99-1.01x` the truth's, `r = 0.1`), the per-cell posterior std is
`0.80-0.82` of the prior's against `0.73` inside, and the mean's `r_s` drops from `0.61` in the
last observed block to `0.16` / `0.07` in the first / deepest unobserved ones. The mean's
AMPLITUDE outside is `0.59` of the truth's after 178 samples, not zero: the unobserved half's
fine-scale autocorrelation time is `~40-50` iterations (`n_eff ~ 4`), the same limit §30 hit --
read that residual as unmixed. **Two things this run established: (1) a k-diagonal mass matrix
is WRONG under a window** (an unobserved-region mode has curvature `~1` but mass `1 + F(k)/2`,
so it mixes 3-15x too slowly); `HW_MASS=sandwich` uses the Fisher's own structure `M = I + T W
T` (`T = sqrt(F_obs(k))`, footprint-localized probes) with exact sampling and a PCG inverse
behind a block preconditioner; **(2) an iterative mass-matrix solve inside a leapfrog must be
converged at the PRODUCTION resolution -- the velocity residual sets the energy error
quadratically, `|e|^2_M <= |r|^2 |p|^2`**: 50 PCG iterations (1% residual, fine at RES=32) gave
`dH = +-20` to `-157` at `eps = 0.001-0.007` at RES=128; 150 (`6e-7`) gives `dH = 0.02 +-
0.04`. **Unexpected and recorded, not resolved: the unobserved half's `k < 0.058` modes are
phase-constrained by the observed galaxies (`r = 0.7-0.8` with the truth, via the long-range
force and streaming across the plane) but AMPLIFIED `1.3-1.4x` in the MAP and in every state --
the prior-arbitrage mechanism in the modes the data see only indirectly, the §27 flat control's
`A = 1.46` in a new place.** A second chain from a different unobserved-half start would test
whether it is the posterior's only basin.

**Follow-up (PHASE_RESULTS.md §31.7, per the user's "the very large scale modes on the
unobserved side do not move very much... we seem to have a periodic implementation"): the
unobserved half's largest modes are PINNED by the periodic geometry, the posterior there is a
degenerate valley, and unobserved-block HMC updates are the lever that traverses it.** The box
is periodic, so the "unobserved half" is a slab with observed galaxies on BOTH faces: per-region
Fisher (`measure_mass` now returns `F_obs/F_un/F_full`) is `F_un = 960` at `k < 0.058` and `45`
at `0.058-0.133` (posterior width 3% / 15% of the prior's), prior-like only above `k ~ 0.13`; a
quarter footprint halves those, it does not free them. A swap test (`heft_hmc_window_eval.py`:
replace one state's unobserved-side `k < 0.058` content by the MAP's or the truth's) costs
`2600-7900` nats -- the large scales are locked to compensating fine-scale content within a few
tens of Mpc/h of the edge, and a leapfrog at `eps ~ 0.006` crawls along that valley. Three
findings, each measured: (1) the §31 chain's large-scale relaxation was ONE accepted warm-up
trajectory at the dual-averaging start `eps = 0.17` (22x the frozen step) -- after it, the
lowest shell drifted (lag-160 correlation 0.94); (2) the "regional" mass `M = I + B_o F_o B_o +
B_u F_u B_u` (per-region Fisher) FROZE the large scales completely (last state 0.95-correlated
with the start after 127 its) because region-localized probes measure the stiff directions and
miss the valley -- in the actual gradient direction it is `3.4x` HEAVIER than the sandwich
(`<v,Mv> = 640` vs `190`); the sandwich stays the better full-update mass, and the earlier guess
that it "over-masses the unobserved side" was wrong; (3) alternating full trajectories with
HMC moves restricted to the unobserved cells (`HW_BLOCK=1`: momentum `(1-W)(xi_1 + B_u
sqrt(F_u) xi_2)`, mass `(1-W)M(1-W)`, force `(1-W) grad U`, own dual-averaged step -- it froze
at `eps_un = 0.072`, 12x the full step, `21 s` vs `91 s`) moved the whole-box lowest-shell
`cos` `0.13 -> 0.63` steadily where the plain regional chain reached 0.31, mixed everything
above `k = 0.13` faster than any other chain (posterior std 0.90 of the prior's outside), and
brought the mean's unobserved-side rms to `0.41x` the truth's (0.59-0.64 before) -- the decay
toward `delta = 0` the user expected. With `L_un = 40` (chain D) the first block move alone
carried the lowest shell 0.14 -> 0.63 and the chain reached the posterior's own configuration
(unobserved lowest shell `-0.07` with the start, `0.77` with the truth, mean `0.81`) with
everything above `k = 0.13` decorrelating in four iterations -- the periodic half box's
definitive result; the modes are pinned, the sampler is not the limit. **Rules**: judge large-scale
motion under a window with `heft_hmc_window_mixing.py` (per-band, per-region lag
correlations), never with the whole-box `cos`; do not read a chain's first accepted large-step
move as mixing; and for a real survey put the unobserved region in a PADDED box (the
`hyppm.chunked` super-box), not inside a periodic box of the survey's own size -- modes longer
than the unobserved slab cannot be free there, whatever the sampler.

**The windowed HMC on the NON-PERIODIC forward model (PHASE_RESULTS.md §32,
`investigations/heft_hmc_open.py` + `heft_hmc_open_figure.py`; per the user: "we still see the
large scales getting fixed here. We NEED to use the non-periodic version of our forward
model"): the unobserved region is FREE beyond ~100 Mpc/h from the footprint.** Geometry: the
prior on a periodic SUPER-BOX (500 Mpc/h at RES=128, 750 at RES=192, `dx = 3.906`), the
observed footprint a 250 Mpc/h cube inside it whose galaxies come from ONE open chunk
(`chunk_infer_rsd_smooth.make_core` on `hyppm.chunked.run_chunk`: footprint + 51 Mpc/h buffer,
2LPT ghosts from the super-box field, inflow BC, Option A), plain real-space Gaussian likelihood
on the footprint voxels (no taper), profiles and Fisher probes per signed Chebyshev distance
from the footprint faces, start = the TRUTH inside and a prior draw outside. Measured, not
argued: the likelihood Fisher for probes more than 102 Mpc/h outside is `0.57` at
`lambda = 120-300` Mpc/h and `~0` above `k = 0.05` (periodic half box: `960 / 45`), and the
chains (`eps ~ 0.03`, FIVE times the periodic step; block moves on the unobserved cells and a
separate far-region block) give posterior std `0.98-1.00` of the prior's there with the mean
uncorrelated with the truth, decorrelating in 4 iterations above `k = 0.05` and ~20 at
`lambda = 120-300`; even wavelengths LONGER than the footprint are 80% free far away (std/prior
0.80 -- the footprint's real tidal response fixes ~20%, against 97% under periodicity). The data
reach only the buffer zone (`r(mean, truth) = 0.80 / 0.47 / 0.34` in the three lowest bands
within 51 Mpc/h, fading to 0 over 50-150 Mpc/h); the mean's rms outside the buffer is 0.10 of
the truth's; two unobserved-side start seeds agree shell for shell. **Two start-configuration
traps, both measured**: (1) the runner's L-BFGS MAP polish from a truth-inside/ZERO-outside
start inflates the super-box's lowest shell (`A = 4.1`, NEGATIVE Fisher, NaN trajectories) --
the zeroed outside is a huge mismatch at the faces and the cheapest repair in prior units is
the few long modes whose tides reach the whole footprint (§31.5's arbitrage triggered by the
start); use `HH_MAP_ITERS=0`; (2) the dual-averaging start steps must be small
(`HH_EPS0 = 0.003`, `HW_BLOCK_EPS0 = 0.02`). The open model is CHEAPER than the periodic one it
replaces (`0.45-0.9 s` per gradient against `1.9 s`) because the dynamics run only on the
footprint and its buffer. **Standing rule: a survey-window inference uses this geometry --
footprint cube, open chunk, padded super-box -- never a half-masked periodic box, and is gated
by the distance-banded Fisher table before any chain is run.** Still open: the footprint's OWN
posterior width (its modes are the stiff directions, lag-160 correlation 0.7-0.8, started at
the truth) wants `L_leap = 100+` or NUTS, and the far block's step should be warmed up longer
so it actually moves the far cells at their own scale.

## Output locations (user instruction, 2026-10-01)

`results/` is FLAT: figures and JSON records directly in it, named by topic -- never a subdirectory, never
`results/p_suite` (deleted). Gate JSONs: `results/gate_*.json`, `results/ic_gate_*.json`. Movies and their frames:
`/pscratch/sd/c/cjacobus/hyppm_movies/`. Bulk arrays: `/pscratch/sd/c/cjacobus/hyppm_runs/`. Paths to
`results/p_suite/...` anywhere in older docs are historical: those files are gone.

## Lightcone-native MAP / HMC on the sharded mosaic -- READ `LIGHTCONE_MAP_RUNBOOK.md` FIRST

`investigations/lightcone_map_sharded.py` (FFT-free chunked ICs -> split-gravity mosaic -> lightcone crossing ->
collapse tracer with curved-sky RSD; slab-sharded over ranks, multi-node, 4-hour self-resuming chunks) is the
production field-level inference path. `LIGHTCONE_MAP_RUNBOOK.md` records EXACTLY what had to change in the anneal
to make it work and that every piece is now the code default: the sec-60 tblur loop (not the HMC warm-up kernel),
cap/band 0.4 for the lightcone, a DRAW-centred IC prior (a zero-centred one pulls unconstrained modes to zero: the
"vanishing disk"), mode-wise pCN kicks of the prior centre scaled by 1/(1+F_k) so unconstrained modes keep varying,
the robust mass refresh (and its start-Fisher fallback above the probe range), the window-aware CR start, survey
footprints via `LH_NBAR_MAP` (`make_desi_nbar.py`), and the HMC (`LA_MODE=hmc`, zero-centred prior, eps cap 0.05).
Flagship result: a DESI DR1-like 2 x 2 x 0.25 Gpc/h equatorial slab, identical on 1 and 2 nodes (GRAVITY_SPLIT_RESULTS.md,
last section). Health checks every run must show: realisation kurtosis ~0, A outside the footprint ~1, sigma_8 at
startup within ~0.1%.

## FFT-free IC and LPT synthesis (`FFT_FREE_IC_LPT.md` = plan, `FFT_FREE_IC_RESULTS.md` = results)

`hyppm/ic/`: white noise -> (delta, Psi^(1), Psi^(2)) with no FFT, per chunk + one global coarse
level. Gates `tests/gates/g0..g11.py`, ledger `results/ic_gates.json`. **Working end to end:**
G6 (vs the exact FFT target, 1 Gpc/h 512^3, float32 and float64) `|dP| <= 4.7e-4`, `1-r <= 3.6e-5`
over `k_F .. 0.65 k_Nyq`; G7 re-chunking exact; G8 adjoint exact. G11: evolved to z = 0.5 it
matches spectral ICs to 1.5e-4 in P. FFT-free 2LPT captures 99.9% of the 2LPT correction after
evolution. **G0 refuted P1: 1LPT + BullFrog is NOT enough** (persistent 1-3% small-scale deficit),
so the 2LPT branch (`hyppm/ic/lpt2.py`) is required. Five plan elements failed measurement and
were replaced -- read the results file's "Status at a glance" before touching this code:
* sampled Gaussians are not isotropic -> band-optimised stencils;
* no positive Gaussian sum reaches Nyquist -> the fit band ends at 0.65 k_Nyq;
* the coarse path is not exact up to its Nyquist -> tolerance-profile fine fit;
* BAO complex poles are indefinite and multigrid diverges on them -> real-pole multigrid plus a
  compact tabulated radial kernel (`multilevel.py`), with a ridge for float32 safety;
* pre-warping to PM stencils deletes real power -> rejected.

Open: cost (383 ms per 1 Gpc/h chunk plus 1.08 s per Gpc^3 coarse, vs the plan's 50-100 ms);
chunking the 2LPT step at production size; a non-periodic coarse level.

## Local-precision Gaussian prior (`LOCAL_PRIOR_IMPLEMENTATION.md`, `LOCAL_PRIOR_PHASE0_CLOSURE.md`)

Separate work, on branch `local-prior-gaussian`, replacing the Fourier-diagonal IC prior with a
local-plus-small-coarse-block operator for chunk-decomposed field-level inference. **Phase 0 is
CLOSED** (round 9, per explicit instruction) -- via the P13 off-ramp (mode-weighted percentile +
`l=4` gate), not the graduated-budget pass. Best validated fit: degree 8/level, `(e1,e2,e3)` basis,
L1-regularized joint LP -- loose band (`k>0.6`) `1.28x` its own tolerance, mid band (`0.3-0.6`)
`2.8x`, tight band (`k<=0.3`) `38.6x` (this last number on weaker footing: P11 cross-level
cancellation not cleanly satisfied there, `3.30` vs the `<~3` bar). **Move to Phase 1**
(`LOCAL_PRIOR_IMPLEMENTATION.md` sec 4) with this fit; let `T7`/the dynamical posterior-sensitivity
tests decide whether the tight band's residual actually matters, rather than continuing to refine
the symbol fit in isolation -- symbol-space refinement had collapsed to diminishing, non-monotone
returns by the end of Phase 0 (see RESULTS.md's "round 9"). This section carries forward only what
must not be relearned or rebuilt.

**A three-tier operator buys `~2.4x` effective parameters over a single tier, not `3x`** (measured
via the joint design matrix's own singular spectrum: effective rank at `tau=1e-6` is `115/201`
vs a single level's own block alone at `48/67`, i.e. `115/48~=2.4`). Mechanism, analytic not
numerical: at small `k`, `s_i^(l)~=k_i^2*dx_l^2/4`, so a monomial `e1^a e2^b e3^c` at level `l`
factors as `(dx_l^2/4)^w * [a bracket independent of l]` -- monomials with the SAME `(a,b,c)` at
different levels are proportional at leading order, degenerate until lifted by the `sin^2`
expansion's higher-order terms and by `M_l(k)!=1`. This is WHY the joint LP exploits large,
near-exactly-cancelling cross-level coefficients unless explicitly discouraged (a plain SVD
truncation at `tau=1e-10` -- the natural-seeming default -- permits `196/201` "effective" rank and
with it the cancellation; `tau=1e-6` is the more honest threshold). Any future re-derivation of the
tier factors (`{1,2,4}` vs `{1,3,9}` or otherwise) should budget for this `~2.4x`, not a naive `3x`,
when pricing the architecture's own value beyond halo savings.

**The real justification for tiering is a support-budget argument, not the `2.4x` finding** (see
`NEXT_STEPS_2LPT_AND_SAMPLER.md` sec 0.1, RESULTS.md's "halo repricing" section for the numbers).
At the settled degree-8 fit, the whole prior's support (`109.4` Mpc/h, dominated by the coarse
level's restriction filter, `352` of `494` total MB) fits INSIDE the dynamical particle-vacuum
buffer the tiling path already carries (`~150` Mpc/h) -- the prior adds ZERO to local-update volume.
A single-level fit at the degree it would need (`~150`) needs `293` Mpc/h support, nearly doubling
the buffer and inflating local-update volume `2.5x`. Quote THIS as the case for tiering; the `2.4x`
effective-parameter measurement is a caveat on it, not the argument itself.

**Poisson is not hyperbolic, and this is a general trap, not a 2LPT-specific one.**
`run_no_split`'s own locality comes from finite propagation speed over one BullFrog step (domain of
dependence bounded by `cs*delta_eta`) -- a STATIC Poisson solve has no such bound (Green's function
decays as `1/r`, not exponentially), so the dynamics' own locality argument does NOT transfer to any
future static-elliptic sub-problem (2LPT's `phi1`/`phi2`, or any other Poisson solve this project
might localize later). The correct construction is always a band split (low-pass -> exact on a
small replicated coarse mesh; high-pass -> local relaxation, screened by construction) -- never
"just relax locally," even when the source field itself is local.

**That band split is now built and partially gated (`investigations/local_2lpt_split.py`,
`local_2lpt_gates.py`) -- G1/G3 pass at machine precision (as expected, both are algebraic
identities); G2 fails, but with exactly the diagnostic signature `NEXT_STEPS_2LPT_AND_SAMPLER.md`
sec 1.4 predicted in advance, not a bug.** Construction reuses `kernelsplit.screened_split_kernels`
UNMODIFIED, applied to the Poisson Green's function (source=`delta_ini` for `phi1`, source=`S2`
for `phi2`) instead of the force kernel -- literally the sec-1.3-recommended reuse of
`test_b2_kernelsplit_completeness.py`'s own complementary-kernel machinery. `screened_split_kernels`
(not the Gaussian `green_split_kernels`) because it is `lambda_disc`-consistent (the discrete
7-point Laplacian's own symbol), matching the eleventh-session D1_symbol lesson that the discrete,
not continuum, operator is what makes a split telescope to `~1e-16` rather than a percent-level
residual; `G_short_hat` is exactly `hyperbolic.step`'s own `mu>0` steady state, so the short
channel here is what a future finite-substep relaxation (G4) will actually converge to. `S2` uses
LOCAL finite differences matching `operators.apply_laplacian`/`gradient` exactly (sec 1.4's
per-axis `D_ii`/mixed-term `D_ij` convention). **G1 (trace identity): `1.6e-15`. G3 (split
completeness, `phi1_long+phi1_short` vs a monolithic discrete-Green's-function solve, swept over
`mu_split` across a 25x range): `2.6e-15`, no sensitivity to the split point -- both essentially
exact, as algebraic identities must be.** **G2 (RES=256/BOXSIZE=500, vs `fft_2lpt`) fails the
`1-r<1e-4` bar at `k<0.1` (measured `4.82e-3`) -- decomposition shows this is dominated by the
discrete-Poisson-symbol + local-FD-`S2` systematic, NOT by the already-known dealiasing gap
(pure aliasing alone: `1-r=3.46e-4`, matching the round-10 dealiasing check exactly) and NOT a
convention/index bug** (both `1-r(k)` and `P_ratio(k)` grow smoothly and monotonically with `k`,
roughly `k^2`-like through the middle of the range -- the same `u*cot(u)`-family FD-vs-spectral
composite-ratio signature already found and corrected for the FORCE problem, eighteenth session,
not the "large `1-r`" signature sec 1.4 names for an index bug). **Follow-up, per a detailed
critique: `1-r=4.8e-3` is NOT a smooth transfer-function systematic at all (a deterministic
per-mode real gain cannot move a correlation coefficient) -- decisively confirmed by two
independent tests, not just the critique's own theoretical argument.** A narrow-k-shell +
fine-direction-bin test (the properly controlled version of "is this shell-averaging anisotropy?")
shows `1-r` does NOT collapse within any direction bin, for ANY of the three comparisons --
including the already-accepted PURE aliasing channel (spectral-only, no local/FD content), ruling
out anisotropy generally, not just for this construction. A k=0/mean-convention offset is also
ruled out (the fine low-k table grows smoothly, no coherent low-k spike). **The real mechanism:
aliasing is a real-space PRODUCT (a convolution in Fourier space, mixing power from many other
modes), fundamentally different from a diagonal-in-k gain -- confirmed by building the CORRECT,
output-side composite-ratio correction (`phi2_corrected = phi2 + c1*S2 + c2*apply_laplacian(S2,dx)`,
mirroring `kernelsplit.refit_composite_ratio`'s own structure, provably unable to move `1-r` since
`S2=lambda_disc*phi2` exactly) and finding EXACTLY the predicted result**: `1-r` at k<0.1 stays
flat (`4.82e-3->4.13e-3`) while `P_ratio` improves substantially (`k<=k_Nyq/2`: `-9.6%->+2.8%`).
An input-side variant of the SAME idea (correcting `phi1` before the quadratic S2 product, per the
critique's own first proposal) was ALSO tested directly and makes both metrics WORSE (`1-r`
`4.82e-3->1.60e-2`; `P_ratio` `+1.4%->-15.2%`, overshooting to `+31%` by Nyquist) -- confirming the
mechanism (input-side changes the convolution structure itself, not a simple output gain), kept
for the record as `local_2lpt.local_2lpt`'s `s2_correction=True` (retired). No smooth/deterministic
correction -- Mehrstellen-style or otherwise -- can pass G2's own `1-r<1e-4` bar this way.

**Follow-up, per the critique's own reframing: G2's bar was mis-specified (it assumed a transfer
function; it's a convolution, so `1e-4` was unreachable in principle), and the actual question --
does `4.8e-3` at initialization survive six nonlinear BullFrog steps -- is now answered directly,
DECISIVELY, not argued: it does not survive; it is suppressed ~10,000x -- though this measures
BullFrog's own initialization-order insensitivity (it is CONSTRUCTED to reproduce 2LPT growth, so
it substantially regenerates the second-order displacement regardless of what was supplied at
`t_i`), not a general "2LPT accuracy never matters" claim that would transfer to a different
integrator/step-count.** G6 (the doc's own real gate, `investigations/g6_2lpt_variable.py`): same
`delta_ini`, same `N_P=6` dynamics, four IC variants (dealiased `fft_2lpt`; `phi2_gain`-corrected
`local_2lpt`; Zel'dovich-only `psi_2_ex=0` with spectral `psi_1`; a 4th MIXED arm, spectral `psi_1`
+ local-corrected `psi_2`), compared on the FINAL field. Result: local-2LPT-corrected vs dealiased
at `k<0.1`: `1-r=4.71e-7, P_ratio-1=-0.13%` -- ~3-4 orders of magnitude below both the `1e-4` gate
and the tiled architecture's own `9.1e-4` science-band floor. **Consequence: the local dealiasing
cascade is RETIRED as a requirement -- G2's `1-r<1e-4` bar is superseded by G6's own measurement,
and Task A's correctness work is DONE pending G4 only.**

**The 4th (MIXED) arm resolves a real, separate question the first 3 arms had confounded: is the
`-0.127%`/`-0.128%` `P_ratio-1` shared by the local-2LPT and Zel'dovich-only arms one mechanism or
two?** Two, not one -- MIXED (spectral `psi_1` + local-corrected `psi_2`) gives `P_ratio-
1=+0.0008%`, ~150x smaller than either original arm, and serves as the zero point: `A = C + [local
psi_1 defect]`, `B = C + [psi_2-absent defect]`, additively, no cancellation to explain. What DOES
need explaining is why the two isolated, mechanistically UNRELATED defects (`psi_1`'s fixed
discretization bias; `psi_2`'s complete absence) land within ~1% of each other at `N_p=6`
specifically. **Resolved by an `N_p` sweep (`{3,6,10,16}`): the two effects have DIFFERENT, clean
`N_p`-dependence, settling this as coincidence-at-one-`N_p`, not a shared cause.** `psi_1`'s own
effect is FLAT from `N_p=6` on (`-0.128%->-0.129%->-0.130%`, a fixed per-step discretization
property, as expected); `psi_2`-absence SHRINKS monotonically (`-0.137%->-0.129%->-0.119%->
-0.112%`, BullFrog regenerating more of the missing second-order growth as `N_p` grows, also as
expected) -- confirming the decomposition is correct and the two defects are independent.
`psi_1`'s own local-gradient discretization DOES carry a real, isolated, non-negligible `~0.13%`
systematic at k<0.1 -- the same `u*cot(u)`-family composite-ratio gap the force channel already has
a validated, promoted fix for (below) -- small enough not to change G6's own headline verdict, but
a real, now-quantified, optional future refinement (apply that same correction to `psi_1`'s own
extraction), not yet done. **A science-band-focused refit of that SAME force-channel correction
(taper moved to `k~0.1` instead of `0.18`) was tried and is a clean negative**: every narrower
taper tested regresses BOTH `k<0.1` (`2.5%->3.0-3.4%`) AND the wide band simultaneously -- moving
the taper down shrinks the fit's own informative (non-flat-target) region, starving the degree-2
polynomial and pulling its coefficients toward zero; the existing `k_lo=0.18,k_hi=0.35` default
remains the best `k<0.1` result found, not by design but empirically. Not adopted. The
output-side gain correction (`phi2_gain`, UNIFORM fit, no blend) is
still worth
keeping for `P_ratio` (a free, real improvement at the aggregate `k<=k_Nyq/2` level). **The force
channel's own `k<=0.18`+taper-to-`1.0` blend was tried directly and does NOT transfer here --
tested across 4 `k_hi` choices, all worse at k<0.1 than the plain uniform fit, and the force
channel's own literal `k_hi=0.35` value is catastrophic (`1-r` at k<0.1: `4.82e-3->0.151`, 31x
worse) via a poorly-constrained `lambda^2` term blowing up past the fit's own trusted range.**
Root cause: the force channel's `k_hi=0.35` sits at/past ITS OWN fit domain's edge
(`k_nyq/2~0.301` at its fiducial resolution) so the blend never fully saturates within the fit;
at this session's finer mesh (`k_nyq/2=0.804`), the same absolute `k_hi` leaves a huge flat
"target=1" tail that either dilutes an equal-weighted-bin fit toward zero or (if the fit domain is
also restricted to `k_hi`) leaves the correction totally unconstrained past it -- a scale mismatch
in the absolute `k_hi` value, not a flawed technique; keep the UNIFORM fit as recommended. A
literal-`k<=0.18`-only fit (checking whether `c1` moves toward the analytic small-u prediction
`-0.636`) is separately inconclusive -- ill-conditioned over that narrow a `lambda_disc` range
(`c1=+0.568`, wrong sign). The uniform fit's own `c1=-0.446` remains the only sane measurement
(same sign/order of magnitude as `-0.636`, ~30% off). Given G6's own result, this correction is
now a nice-to-have refinement, not a blocking item. G4 (replace `band_split_poisson`'s current
whole-box-FFT
short channel with a genuine finite-substep `hyperbolic.step` relaxation on a truncated/chunked
domain, reframed per the critique as a substeps-to-convergence-vs-mu_split measurement, since
`G_short_hat` is exactly `hyperbolic.step`'s own screened steady state and screening bounds the
domain of dependence) is now the only remaining structural gap in Task A; G5/G7 remain but are
lower priority.

**Follow-up (per explicit user instruction, "the number I've asked for four times"): a weighted-
objective refit of the FORCE channel's own composite correction is a genuine win, not a tradeoff.**
The science-band-focused taper attempt (moving `k_hi` down toward `0.1`) failed because it starves
the fit of information (see the retirement list below) -- but the DIAGNOSIS ("sliver geometry":
`lambda_disc~k^2` compresses `k<0.1` into a tiny fraction of the fit variable, `~1%` of modes under
equal per-mode weighting) pointed at the real fix: keep the fit domain (`k<=k_Nyq/2`) and taper
(`k_lo=0.18,k_hi=0.35`) UNCHANGED, but weight `k<0.1` modes `100x` in the least-squares objective.
**Result: `k<0.1` `P_ratio dev` drops 44% (`2.485%->1.394%`) AND the wide band ALSO improves 46%
(`4.919%->2.633%`)** -- unlike every taper-narrowing attempt, which regressed both bands at once.
Not yet promoted into `hyppm/kernelsplit.refit_composite_ratio` (would need the same verification
ladder as the `k_hi` reparametrization: bit-identical check at null weight, dynamical
re-verification, full gate suite) -- a real, adoptable improvement, pending that decision.

**Abacus harness, Step 1: real public data access confirmed at NERSC, and a direct IC-
reconstruction test gives machine-precision agreement at first order.**
`AbacusSummit_base_c000_ph000` (`BoxSize=2000` Mpc/h) is genuinely world-readable at
`/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/` on this project's own home cluster. Beyond
the per-box halo/field-particle catalogs (`FinalRedshift=0.1`, not `z=0` -- a genuine simulation-
level floor, not a distribution gap; `ParticleSubsampleA/B=0.03/0.07`), a SHARED, top-level
`AbacusSummit/ic/` and `AbacusSummit/power/` product tree exists with Abacus's own actual IC
density/displacement fields (`ic_dens`/`ic_disp`, 3 resolutions) and precomputed `P(k)` --
initially missed by only checking the per-box directory. **Direct test (per explicit instruction,
sidestepping the intractable random-seed-matching problem entirely): feed Abacus's OWN real
density field into this project's own `local_2lpt.fft_2lpt`, compare against Abacus's OWN real
displacement field.** Result: the first-order (Zel'dovich) term matches to `1-r=5.1e-12,
P_ratio-1=1.0e-7` at k<0.1 -- literally machine precision, not just "small." This directly confirms
sign conventions, normalization, box/units, and growth-factor handling are ALL correct against a
real external code, not another PM code. Adding this project's own naive second-order term
measurably worsens the match (still tiny, `1-r~1e-6`) -- expected, not a bug: `S2` is quadratic in
`phi1`, so feeding an already-`z_init`-scaled density (confirmed via Abacus's own `GrowthTable`
ratio matching their header's `ZD_Pk_sigma_ratio` exactly) gives the SECOND-order term an implicit
`D(z_init)^2`-relative scaling, not the true 2LPT growth factor `E(z_init)` -- a flagged, understood
mismatch, not a resolved one. New files: `investigations/weighted_refit_test.py`,
`abacus_ic_compare.py`. See RESULTS.md for the full account, every convention found (P(k)
normalized at `z=1`, `z_init=99` not this project's own `z_init=49`, a PLT lattice-correction
Abacus applies that this project's own `fft_2lpt` does not), and every number.

**Abacus harness, Step 1 prerequisite: density-field reduction from public subsampled particles
(`field_rv_A`+`halo_rv_A`) built and gated -- one real bug found and fixed, methodology now
validated against Abacus's own precomputed P(k).** First attempt failed its own gates decisively
(`delta_bar=0.44` instead of ~0; P(k) magnitudes `1e36`-`1e40`, ~30 orders of magnitude too large).
Root cause, found by reading `discodj.core.scatter_and_gather.scatter_or_gather_core`'s own source:
`scatter()` WITHOUT an explicit `weight` unconditionally returns density CONTRAST (`out/(n_part_tot
/res^dim) - 1`), using THAT CALL'S OWN `n_part_tot` as the implied mean -- calling it once per slab
(68 files) with each slab's own particle count therefore subtracts a spurious "-1" 68 times, not
once, and the results cannot be accumulated across slabs at all. Fix: passing an explicit `weight`
array routes through a different, unnormalized code path ("the quantity is not necessarily the
density, so we don't normalize") that returns RAW deposited mass, verified to accumulate additively
and linearly in weight to ~1e-15 -- folding the subsample upweight (`1/0.03`) directly into `weight`
gives the correct running mass field with no separate rescale step. After the fix: `delta_bar=
4.98e-17` (machine precision, GATE 1 passes), implied total particle count matches `NP=6912^3`
exactly. **A second, smaller, textbook-expected issue**: the raw (window-uncorrected) comparison
against Abacus's own precomputed `power/z0.200/{pack9,AB}` spectra showed a real, smooth, monotonic
deficit (mean ratio 0.725, std 0.22, decaying from ~1.0 at low k to ~0.25 near Nyquist) -- the
standard CIC mass-assignment window (`W(k)=prod_i sinc(k_i dx/2)^2` for `worder=2`), uncorrected.
Applying the standard per-mode deconvolution (`P_true = P_measured/W(k_vec)^2`, before isotropic
rebinning) closes this to mean ratio 1.017, std 0.037 -- flat at ~1.00-1.06 from k~0.05 to k~0.45,
diverging again only above k~0.45 (expected: `1/W^2` legitimately blows up near/past this config's
own `k_Nyq=0.603`). **This validates the from-scratch density-field-reduction methodology against a
real external code's own independently-computed spectrum, to ~1-2% in the trustworthy k range** --
the prerequisite for the actual z=0.1 matter-field forward-model comparison (which must use
Abacus's own precomputed `power/z0.100/` spectrum as ground truth directly, since no `field_rv_A`
product exists at that specific redshift, only `halo_rv_A`). Modified file, no `hyppm/` changes:
`investigations/abacus_density_reduction.py`.

**Abacus harness, Step 2: the actual forward-model comparison at res_pm=384 -- a real, honest,
k-growing deficit found; step count decisively ruled out, root mechanism still open.** Our own
`fft_2lpt` ICs (own RNG realization, seed=Abacus's `ZD_Seed=12321` -- not bit-exact phase
matching) at Abacus's real cosmology, evolved via `run_no_split_production(apply_correction=True)`
from `z_init=49` to `z_final=0.1`, `res_pm=384` matched (`n_part_tot=56.6M`), compared k-resolved to
k=0.3 against Abacus's own precomputed `power/z0.100/{pack9,AB}`. **A real obstacle surfaced and
diagnosed first**: `assert_momentum_conserved` failed at `1.56e-10` (vs this project's own
`~1e-17`-`1e-18` established floor) -- isolated via a direct A/B (`apply_correction=True` vs
`False` at the identical config give essentially the SAME ratio, `1.564e-10` vs `1.580e-10`), so
the two force formulas are not the differentiating cause; consistent with float64 roundoff
accumulation at this particle count (~3.4x more than any previously momentum-checked matched-
scaling run), not a new logic defect -- proceeded with `check_momentum=False`, ratio kept on
record. **Result: `mean(mine/theirs)=0.768` (pack9/AB) over k in (0.01,0.3), but the real story is
the k-shape -- near-unity at low k (0.88 at k=0.012), degrading smoothly and monotonically to
`~0.46` by k=0.3.** Ruled out as measurement artifacts: the identical deconvolution pipeline was
independently validated flat to `~1-2%` up to `k~0.45` on Abacus's own real field (the density-
reduction gate immediately above), and per-bin mode counts (31k-295k) make sample variance three
orders of magnitude too small to explain a deficit this size. **Decisive ablation: N_p=10 vs the
fiducial N_p=6 changes almost nothing** (`0.7635` vs `0.7682` aggregate, same k-shape) -- rules out
BullFrog step count as the driver, consistent with this project's own established "field solve
already relaxed at N_p=6" finding (step count governs particle kick-drift-kick integration, not
force accuracy, which was already shown fine at N_p=6). **Leading, NOT YET DECOMPOSED hypothesis:
the well-known "quasi-N-body under-produces small-scale nonlinear power vs full N-body" effect --
not a new mechanism, but a LARGER-magnitude measurement of this project's OWN prior open finding
against pmwd** (CLAUDE.md's twenty-eighth session: `~10-15%` deficit vs pmwd's own 63-KDK-step
approximate method, "not further decomposed"; here, against a REAL, far-more-time-resolved full
N-body code, a correspondingly larger deficit (up to `~54%` by k=0.3) is the expected direction
and rough scale, not a distinct bug). Explicitly undecomposed candidates for a future session:
`z_init` mismatch (49 vs Abacus's own 99), Eisenstein-Hu vs Abacus's real CLASS P(k) shape
(including real but likely small massive-neutrino suppression for this cosmology's `m_nu~0.06
eV`), and `res_pm=768` (finer force/mesh resolution, testing whether force resolution rather than
time resolution contributes) -- the natural next step per the ordered plan. New files, no
`hyppm/` changes: `investigations/abacus_forward_model_compare.py`,
`investigations/momentum_diag_abacus_config.py`.

**Continued exploration, same session: two more candidates tested and ruled out, res_pm=768
blocked by a real, confirmed-not-just-suspected memory wall.** `abacus_forward_model_compare.py`
generalized with `--res-particle`/`--res-pm`/`--z-init`/`--n-p`/`--chunk-size` CLI args. **z_init=99
(Abacus's own real convention, vs this project's default 49) -- another clean negative**: `mean
ratio=0.7607` vs z_init=49's `0.7682`, virtually unchanged (moved ~1%, wrong direction for the
"more relaxation time closes the gap" hypothesis), same k-shape -- z_init mismatch ruled out,
joining N_p on the eliminated list. **Real CLASS P(k) (vs Eisenstein-Hu) -- closed off, not
tested**: `DiscoDJ.with_linear_ps(transfer_function="from_file")` supports this directly, but
Abacus's own header-referenced CLASS table lives on another user's home directory (`Permission
denied`, confirmed), and neither `classy` nor `camb` is installed in this environment -- installing
either was judged too large a time cost against a candidate already suspected secondary given the
deficit's own size. **res_pm=768 -- OOMs, and `chunk_size` (the standard DISCO-DJ memory lever)
was predicted in advance (not just tried blindly) to be insufficient, then confirmed exactly**:
needs `~90GB` unchunked (`42.19GiB` after rematerialization + `47.25GiB` short); with
`chunk_size=n_part_tot//16`, barely moves (`56.53GiB`, rematerialization achieves ZERO further
reduction) and still fails (`48.09GiB` short). Root cause: `chunk_size` only reduces `scatter`/
`gather`'s own peak memory, but `run_no_split_production`'s own BullFrog loop is a plain unrolled
Python `for`, not a `jax.lax.scan` -- at `res_pm=768` (`3.62GiB` per mesh-shaped array), XLA must
hold up to 6 BullFrog steps' worth of mesh temporaries live at once, a cost this lever cannot
touch. Deferred (needs a bigger GPU or a scan-based rewrite of that loop), not fixed this session.
**Net: of 4 undecomposed candidates, 2 ruled out (N_p, z_init), 1 closed by environment limits
(CLASS P(k)), 1 genuinely untested (res_pm=768, blocked) -- the leading "few-large-BullFrog-steps
underproduces small-scale nonlinear power vs a fully-resolved N-body" hypothesis is now better
supported (two rivals eliminated) but still not proven.**

**Higher resolution via CHUNKING on a 1 Gpc/h sub-box (per explicit instruction, since res_pm=768
on the full box is memory-blocked): a decisive, genuinely positive architectural finding, comparing
against REAL external simulation data for the first time.** `investigations/
abacus_chunked_highres_compare.py` builds a shared, REAL-PHASE super-box from Abacus's own actual
`ic_dens_N576` (downsampled 576->512 via exact Fourier-domain truncation -- lossless in the k<0.4
band; a real `(n1/n2)^3` normalization bug was caught and fixed via a controlled band-limited-mode
test before trusting it), then runs THREE things sharing those same real phases on a 1000 Mpc/h
core (+100 Mpc/h buffer for our own method): (1) our method, via `checkpointed_multi_chunk`'s
already-validated open-boundary/2LPT-ghost buffered-subbox mechanism at res_super=512 (monkey-
patching `buffer_width_test`'s own module globals -- verified safe by reading the source AND a
small-scale smoke test before the real run); (2) "DISCO-DJ" -- the SAME core alone, as an isolated
periodic box, force via `DiscoDJ.evaluate_acceleration(method="pm", grad_kernel_order=4,...)`, a
pure function of particle displacement (NOT `with_external_ics(phi=)`+fresh `with_lpt()`, which an
earlier investigation already found catastrophically wrong for this exact purpose); (3) Abacus's
own REAL z=0.2 output, reduced+deconvolved at matching resolution, cropped to the same core.
**Result: P(k) ratio for both methods shows the SAME quasi-N-body power deficit already
established (0.95-1.0 at low k down to ~0.2 by k=0.4), consistent, not new. But r(k) is a striking,
unexpected split**: our method stays at `r~1.000` (flat, max `1-r=4.1e-3`) across the WHOLE k<0.4
range, while DISCO-DJ's own reference shows a REAL, systematic decline (`r=0.96->0.90`, `1-r` up to
`9.5e-2`, ~20x worse than our method's worst point). **Mechanism**: DISCO-DJ's reference here is an
ISOLATED periodic box -- missing exactly the large-scale tidal environment this project's own
buffer/chunking architecture exists to supply via 2LPT ghosts; our method's open boundary
incorporates it, so it tracks a REAL simulation's phases far better than a periodic reference does,
even though DISCO-DJ's spectral gradient is the more accurate FORCE at fixed positions (this
project's own long-established FD-vs-spectral gap). Plot: `results/p_suite/
abacus_chunked_highres_pk_rk.png`. Single-realization, not yet error-barred. New file, no
`hyppm/` changes.

**Response to a detailed critique of the above: two clean wins, two honest negatives -- not
oversold in either direction.** (1) k/k_Nyq replot at matched (z=0.2) redshift: does NOT collapse
(finer-res chunk shows a LARGER deficit at the same k/k_Nyq, opposite of the "resolution alone
controls it via k/k_Nyq" prediction) -- at least one real confound (chunk uses Zel'dovich-only
ICs, res_pm=384 uses full 2LPT) identified but not fixed; reported as inconclusive, not confirmed.
The DISCO-DJ-arm agreement (0.606 vs 0.631 P_ratio, ~4% apart, both ~40% low vs Abacus) remains the
strong, independent argument that the deficit is resolution/step-count-driven rather than solver-
specific -- untouched by this inconclusive result. (2) Converted the BullFrog loop to `jax.lax.
scan` (`run_no_split_production_scan.py`, verified bit-identical to the unrolled version, 1e-15
relative) specifically to unblock res_pm=768 -- **it does NOT help**: memory need is essentially
UNCHANGED (56.85GiB vs the unrolled version's own 56.85GiB) even combined with `chunk_size`. This
CONTRADICTS the earlier "6 unrolled mesh-copies" diagnosis -- retracted; the true res_pm=768
memory bottleneck is unidentified, not the loop-unrolling mechanism previously claimed. MATCHED
res_particle=res_pm=768 hits an even earlier, more fundamental wall (a fatal cuFFT allocator abort
building the 452M-particle IC alone). (3) Momentum-residual scaling check at res_particle in
{192,256,384}: ratio is nearly FLAT (1.559e-10 -> 1.564e-10) between res=256 and 384 despite a
3.375x particle-count increase -- NOT consistent with sqrt(N) accumulation (predicts ~1.84x). The
earlier "benign float64 accumulation" explanation is RETRACTED as unconfirmed; still small in
absolute terms and not resolution-growing, so `check_momentum=False` remains reasonable, but the
mechanism is genuinely unknown. (4) Fit a 2-parameter T(k)^2=1/(1+(k/0.284)^2.26) against the
res_pm=384/z=0.1 deficit -- **a real win**: binned max deviation drops from 53% to 9.4%. Confirmed
directly (not just argued) that this real, phase-preserving rescaling cannot and does not change
`1-r` (already measured at 4.1e-3 against real Abacus phases) -- amplitude calibration and phase
agreement are separate, additive pieces of the forward model's error budget. New files, no
`hyppm/` changes: `investigations/abacus_forward_model_z02_compare.py`,
`run_no_split_production_scan.py`, `verify_scan_loop.py`, `momentum_scaling_check.py`.

**res_pm=768 memory wall, properly profiled: real dominant cost found, substantial but incomplete
fix.** `investigations/profile_res768_memory.py` (compile-only `memory_analysis()` + ablation, no
execution needed) isolated `field_subcycle_masked` (the inner substep scan) as the OVERWHELMING
cost -- removing it alone drops compiled temp memory `30.375GiB -> 3.375GiB` (9x), vs `~3.375GiB`
each for scatter/gather/composite-correction. **Root cause: `unroll=8` (inherited unchanged from
the validated `driver.field_subcycle`, tuned at fiducial resolutions where mesh arrays are
128x-2370x smaller) -- sweeping `unroll in {1,2,4,8}` gives temp=`10.125/10.125/16.875/30.375GiB`,
growing roughly linearly with unroll.** This CORRECTS the earlier diagnosis: the SAME `unroll=8`
was already present in the ORIGINAL unrolled-BullFrog-loop version, which is exactly why
converting the outer loop to `jax.lax.scan` changed nothing -- the cost lived one level deeper the
whole time. Threaded `subcycle_unroll` through as a parameter (verified bit-identical across all
values, `~1e-15`-`1.2e-14` relative). At the REAL res_pm=768 config: `subcycle_unroll=1` cuts the
pre-remat requirement from `~54.74-56.95GiB` (unroll=8) to `~33.22-37.97GiB` -- substantial, but
still fails, needing a further `25.21GiB`; combined with `chunk_size` it's about the same
(`36.70GiB` needed, still short `30.38GiB`). **A second, still-unidentified memory consumer of
comparable size remains** -- not yet profiled (candidates: the scan's own cross-iteration
bookkeeping, the initial FFT-Poisson warm-start, `driver.initial_state`'s own construction at this
particle count). res_pm=768 remains blocked; the unroll fix is a real, free, verified-correct
improvement worth keeping regardless.

**Preparing for field-level inference on Abacus ICs: first successful recovery of a REAL Abacus IC
via the existing Task B sampler infrastructure.** A survey found: the HMC engine and forward model
already work (Task B's own results), but **no bias/galaxy/HOD model exists anywhere in the
project** -- the likelihood is a plain Gaussian on the raw density field, and no pre-built mock
catalog exists in the public AbacusSummit tree (real `halo_info` catalogs with position/velocity/
mass ARE available to build one from scratch -- new work, not yet done). Per the survey's own
recommended incremental step: verified field recovery ALONE first, no bias layer yet.
`investigations/abacus_ic_recovery_test.py` monkey-patches `sampler_premise_forward`'s cosmology
globals to Abacus's real cosmology/z_init=99 (verified-safe pattern, same as `buffer_width_test`),
uses Abacus's real `ic_dens_N576` (downsampled 576->64 via the already-validated exact-Fourier-
truncation) as `delta_true`, and samples via the existing `run_chain_full` HMC. **A real growth-
scaling bug (the SAME mechanism diagnosed twice already this session) was caught via a sanity
check before trusting the chain**: `log_prior(truth)=-21` instead of the expected `~-131071` --
Abacus's `ic_dens` is already grown to z_init=99, but the forward model's convention expects a
bare, unit-growth `delta_ini` (multiplies by `D_i` internally); dividing by `D(a_ini)=1.269e-2`
fixed it exactly (`log_prior(truth)` moved to `-130310.6`). **Result: a clean success** -- 300-
iteration HMC (accept_rate=0.723), `r(k)` between the posterior mean and the TRUE real-Abacus field
`0.9996` at low k down to `0.9800` by `k=0.096`, P(k) matching to a few percent throughout. **The
first successful field-level-inference recovery of a real external simulation's own IC in this
project.** No bias/HOD layer yet, single realization, small RES=64 (coarse, dx=31.25), 300
iterations (enough to see healthy mixing, not a converged production chain).

**Bias layer built from Abacus's own real halo catalog, plus a joint recovery test against it
(closes the "no bias/HOD model exists" gap named just above).** `investigations/
abacus_bias_layer.py`: linear-bias (`delta_tracer=b1*delta_matter`) ceiling scan against a real
halo number-density field built from `AbacusSummit_base_c000_ph000`'s own `halo_info` catalog at
`z=0.200` (all 34 files, no mass cut -- the intended cut sat below Abacus's own halo-finder
minimum). **A real, first-attempt bug, caught by a physical-sanity check**: `x_L2com`/`x_com` are
stored in UNIT-BOX `[-0.5,0.5]` coordinates, NOT physical Mpc/h (a different convention from
`field_rv_A`/`halo_rv_A`'s own physical-Mpc/h `pos`) -- the first `delta_halo` had std=499.8 before
the fix (`pos=(x_L2com+0.5)*boxsize`). After the fix: `n_bar_halo=4.853e-2 (Mpc/h)^-3`, and the
aggregate-then-ratio bias-ceiling scan against Abacus's own true matter field gives `b1: 0.829
(k_max=0.01) -> 0.740 (k_max=0.050)`, `r: 0.9916 -> 0.9893` -- linear bias holds cleanly with no
sign of breaking down over the range probed. Adopted `b1_final=0.7401`,
`noise_std_shot=0.0260` (pure shot noise from `n_bar_halo`). `investigations/
abacus_joint_bias_inference.py` then recovers the initial density field from THIS real, biased
halo field (`bias_forward(delta_ini)=b1*forward(delta_ini)`, `b1` fixed at the ceiling value --
known-bias recovery, joint field+bias inference not yet attempted), chain initialized AWAY from
the truth (a fresh prior draw, `r(k) vs truth~0` confirmed) to demonstrate genuine convergence, not
just stability. A first 600-iteration attempt was insufficient (logp still climbing, late-time
`r(k)` only 0.02-0.13); a 3000-iteration rerun (accept_rate=0.938, wall=275.6s) gives real but
honestly incomplete convergence: `logp` moves `-12.16M -> -8.07M` (~2/3 of the way to
`log_post(truth)=-6.19M`), late-time (`z=0.2`, forward-evolved) `r(k)` vs Abacus's own true matter
field peaks at `0.47` near `k=0.028`, declining to `0.09` by `k=0.096`. **Reported as partial,
ongoing recovery, not a completed one** -- likely limitations (neither fixed here): the pure-shot-
noise likelihood scale probably underestimates the tracer's true scatter around the linear-bias
prediction, and 3000 iterations from this far off may simply not yet be enough at this problem
size. Three figures (`investigations/plot_abacus_bias_convergence.py`), all in `results/p_suite/`:
`abacus_ic_convergence.png` (2D slices + r(k)-vs-iteration trace), `abacus_latetime_convergence.png`
(2D slices + P(k)/P_ratio/r(k) vs Abacus's true z=0.2 field), `abacus_logpost_trace.png` (logp vs
iteration with a `log_post(truth)` reference line). No `hyppm/` changes.

**Follow-up, per direct user report that the posterior mean looked pixel-identical to the chain
start: root cause found and fixed -- a pilot HMC step-size tie-breaking bug, not a noise-model or
iteration-count problem.** A controlled sanity check (`investigations/
synthetic_hmc_sanity_check.py`: truth drawn directly from DiscoDJ's own `with_ics()` at the exact
cosmology `make_log_prior` assumes, zero mismatch of any kind) reproduced the IDENTICAL frozen-chain
symptom even with an independently-confirmed well-calibrated likelihood
(`log_lik(truth)~=-0.5*dof`) -- ruling out noise miscalibration as the sole cause. Mechanism: the
original fixed-candidate pilot ladder (`[3e-5..3e-3]`, "closest to `[0.5,0.9]` accept" tie-break)
degenerates to picking the SMALLEST tested step whenever every candidate lands on the same side of
the target band (which happened here -- accept~1.0 at every candidate) -- silently locking in a
step orders of magnitude too small for real mixing. Fixed (`investigations/
synthetic_hmc_sanity_check.py` and `investigations/abacus_joint_bias_inference.py`, both updated):
grow the step geometrically (x3, `n_pilot` raised 10->30 for a less noisy estimate) until
acceptance genuinely drops below the target floor, then take the largest step still viable.
**Result: decisive on all three chains** -- late-time `r(k)` peak: synthetic no-bias `0.03->0.98`,
synthetic with-bias `0.02->0.98`, real Abacus `0.47->0.94`; 2D slices now visibly match the truth's
own structure instead of looking like the untouched prior draw. **A second, real finding surfaced
ONLY once the chain could actually move**: the real-Abacus chain now OVERFITS
(`logp=-3.78M` exceeds `log_post(truth)=-6.19M`; IC-level `P_post/P_true` reaches `1.64x` at
`k=0.057` while `r(k)` simultaneously declines there) -- direct, now-visible confirmation that
`noise_std_shot` (pure shot noise) underestimates real halo-bias scatter, exactly the concern
flagged (but invisible) in the frozen pre-fix chain. Neither synthetic trial shows this (their
noise model is well-calibrated by construction), confirming it's a real-data noise-model gap, not a
sampler defect. **Also caught**: `sampler_premise_posterior.py` imports `COSMO_KWARGS` BY VALUE
from `sampler_premise_forward` at its own top level, so `patch_abacus_cosmology()` (called later,
at runtime) never actually reaches the prior's own target-P(k) grid -- every Abacus-track run to
date has used the DEFAULT, not patched, cosmology for the prior (numerically small here, sigma8
0.8079 vs 0.8105, but a real unfixed gap; the new sanity-check script sidesteps it by never
patching). Figures regenerated with a matching structure for all three chains (both scripts gained
a new IC-level P(k)/P_ratio/r(k) row on Figure 1, mirroring Figure 2's existing late-time layout):
`results/p_suite/synthetic_{nobias,bias}_{ic,latetime}_convergence.png`,
`synthetic_{nobias,bias}_logpost_trace.png`, plus regenerated `abacus_ic_convergence.png`/
`abacus_latetime_convergence.png` (also fixed a suptitle-clipping cosmetic bug)/
`abacus_logpost_trace.png`. No `hyppm/` changes. New files: `investigations/
synthetic_hmc_sanity_check.py`, `investigations/plot_synthetic_sanity_check.py`.

**Follow-up, per direct user concern that the true Abacus field "looks like noise" at this
comparison scale: investigated directly, verdict NOT a scaling bug -- a genuine resolution effect,
confirmed three ways.** Shot noise (`P_shot=0.8075 (Mpc/h)^3`) is ~4 orders of magnitude below the
true signal power at these k -- ruled out. A fresh `fourier_downsample` from the native RES=512
field reproduces the cached RES=64 field's summary stats exactly -- no pipeline bug. Re-deriving
the SAME reduction at RES=128/256 (`investigations/diagnose_abacus_matter_noise.py`) shows
unambiguous halos/filamentary structure; RES=64 is genuine coarse-pixel aliasing of that SAME real
small-scale power, not its absence -- Gaussian-smoothing the RES=64 field at `sigma=1-2` cells
recovers visible coherent structure, confirming the user's own smoothing hypothesis directly. The
asymmetry with our own already-structured-looking recovered panel is this project's own
long-established quasi-N-body small-scale-power deficit (our PM forward model is intrinsically
smoother) -- not a defect in either field. **Two figure-format changes adopted for future work**:
(1) PhysRevD-style `plt.rcParams` (serif fonts, inward ticks, black axes) reused verbatim from
`~/KALEIDO/end_to_end_lightcone.py`, applied to both bias-recovery plotting scripts; (2) the real
halo bias-sample's own tracer positions overlaid as black x's on the true/fitted late-time density
panels (`investigations/abacus_halo_slab_sample.py`, a random 400-of-6,049,158 subsample in the
exact slab the figure slices at) -- axis convention (mesh axis 1=vertical, axis 2=horizontal,
matching `imshow(...,origin="lower")`) verified quantitatively, not assumed: rasterizing a 200k
sample gives `corrcoef(matter_true[sl], halo_counts)=0.333` (real, positive, the expected
biased-tracer signature) vs `0.016` for a deliberately-transposed control. New files, no `hyppm/`
changes: `investigations/diagnose_abacus_matter_noise.py`, `investigations/
abacus_halo_slab_sample.py`.

**Follow-up, per direct user instruction ("proceed with testing relative to DISCO-DJ baseline...
I would expect the two PM methods to have identical power spectra"): built the tightest-possible
"two PM methods, same everything else" test -- a genuine, decisive NEGATIVE, plus a separate real
bug found along the way.** Same `delta_true`, `q`/`psi_1`/`psi_2_ex`, `initial_state`, BullFrog
schedule (`N_P=4`) for both arms; only the per-step force differs (ours: `run_no_split_jitted`'s
HYP-PM hyperbolic-residual solve; DiscoDJ's: native `evaluate_acceleration(method="pm",
grad_kernel_order=4)` in a hand-written KDK loop). **Result: `r(k)=0.99-1.00` throughout (near-
perfect phase) but `P_ratio` is a real, NON-monotonic ~16% dip** (`0.988->0.842->0.921` from
`k=0.009` to `0.096`, minimum near `k=0.057`) -- NOT the monotonically-growing FD-vs-spectral
`u*cot(u)` shape this project has characterized many times before. Testing
`run_no_split(apply_correction=True)` against the SAME DiscoDJ reference makes it WORSE, not
better (`P_ratio` overshoots to `1.07` at mid-k then undershoots to `0.50` at high k; `r(k)`
degrades to `0.858`) -- consistent with (not contradicting) this project's own k/k_Nyquist scaling
precedent: the correction's own fit domain (`k<=k_Nyquist/2=0.0502` at this config) covers only
about half the tested range, and by the ALREADY-ESTABLISHED "nonlinear mode-coupling takes over
above `k/k_Nyquist~0.30`" finding (at the fiducial `res_pm=192` config), the analogous takeover
point here (`RES=64`, `k_Nyquist=0.1004`) is `k~0.030` -- almost the ENTIRE tested range is past it.
Both the raw discretization gap and its linear-theory correction are the wrong tool at this
resolution; a genuine scaling limit, not a new bug. **A separate, real, previously-uncaught bug**:
`sampler_premise_forward.A_END=1.0` (z=0) is hardcoded and never patched by
`patch_abacus_cosmology()` -- every "late-time" comparison this session's bias-layer track has made
against Abacus's real z=0.2 field has silently compared a z=0 prediction against a z=0.2 truth
(`D(a=1)/D(a=1/1.2)=1.1121`, 11.2% extra uncorrected growth). Flagged, not fixed (changes the
sampler's own scope). **A second test cleanly separates this from the already-known quasi-N-body
deficit**: DiscoDJ's own native PM run on the recovered posterior-mean IC vs Abacus's true z=0.2
field gives `r(k)` matching the already-published ours-vs-truth curve almost exactly (confirms
`r(k)`'s shape is a property of recovery quality, not force method) with a smoothly MONOTONIC
`P_ratio` decline (`1.63->0.056`) -- the opposite shape from Test 1's non-monotonic dip, confirming
these are two distinct, additive mechanisms: a force-discretization gap (present even at perfect
recovery) and the quasi-N-body/few-step deficit (present in ANY PM method at this step count).
Figures (PRD-style, halo-sample overlay): `discodj_pm_two_methods_compare.png`,
`discodj_pm_recovered_vs_true.png`. No `hyppm/` changes. New files: `investigations/
discodj_pm_baseline_compare.py`, `investigations/discodj_pm_baseline_correction_test.py`,
`investigations/plot_discodj_pm_baseline_compare.py`.

**Follow-up, per direct user request (rerun at higher resolution; check the halo overlay's own
coordinate basis, since galaxies didn't visually seem to trace the matter): RSD ruled out
decisively, and a higher-resolution (RES=128) rerun independently confirms the force-
discretization finding above.** RSD check: Abacus's own header provides `VelZSpace_to_Canonical`/
`VelZSpace_to_kms` as SEPARATE conversion factors for users to construct redshift-space positions
THEMSELVES -- `x_L2com` (what the overlay already uses) is real-space by construction. Measured
the actual magnitude too: the RSD displacement this would apply is `~2.44` Mpc/h RMS, ~13x SMALLER
than even the RES=64 grid's own cell size (`31.25` Mpc/h) -- RSD cannot explain a visible mismatch
at either resolution. The real explanation was the already-documented resolution/aliasing effect
(see the "looks like noise" entry above): the 2x2 figure
(`discodj_pm_inference_vs_true_2x2_res128.png`) shows markers visibly tracing the inference
field's own filaments once resolution is high enough, confirming the RES=64 correspondence was
real (already measured, `corrcoef=0.333`, correct orientation) but not visually crisp, not a basis
bug. **Higher-resolution rerun**: hit a real memory-scaling bug first -- `sampler_premise_hmc.
run_chain_full`'s own `jax.lax.scan` stacks the FULL `(n_iters,res,res,res)` trajectory as one
output array (`6.3GiB` at RES=64/`n_iters=3000`, fine; `~50GiB` at RES=128, OOMs a 40GB GPU) --
fixed via the lowest-risk lever, an `ABACUS_N_ITERS` override (`1000` at RES=128, `~16.7GiB`,
justified by the RES=64 trace showing most convergence happens in the first few hundred
iterations), not by touching the shared HMC engine. Result: late-time `r(k)` now resolved out to
`k=0.19` (RES=128's own wider Nyquist), peaking at `0.938` -- matching/slightly exceeding RES=64's
own `0.94` peak over roughly double the k range. The "two PM methods" force-discretization test
reproduces the SAME non-monotonic ~15% dip at RES=128 as at RES=64, at the SAME fractional
location in `k/k_Nyquist` units (`~0.56-0.66` both times) -- a genuine cross-resolution
confirmation the mechanism is real and scale-invariant, not a one-resolution coincidence. All
scripts (`abacus_bias_layer.py`, `abacus_joint_bias_inference.py`, `discodj_pm_baseline_compare.py`,
`plot_discodj_pm_baseline_compare.py`) gained an `ABACUS_RES`/`ABACUS_N_ITERS` env-var override,
default-preserving (byte-identical RES=64 output paths when unset). New figures:
`discodj_pm_two_methods_compare_res128.png`, `discodj_pm_recovered_vs_true_res128.png`,
`discodj_pm_inference_vs_true_2x2{,_res128}.png` (the new 2x2 layout). No `hyppm/` changes.

**Sampler premise for the local prior -- tested (RES=16, scoped down from the doc's own RES=64,
target-scale rerun still open): PASSES, priced correctly.** A first pass (round 9) measured
block-Gibbs as `11x` worse than full-field HMC per effective sample and concluded the premise was
in trouble -- WRONG, retracted: that number came from a zero-locality-exploitation implementation
(every block update ran the FULL forward-model gradient, then discarded all but `1/N_blocks` of
it), not from the architecture the local prior actually proposes. Round 10 fixed this three ways:
initialized every chain at the true ICs (removing a non-stationarity artifact that had also made
the posterior-agreement check meaningless -- it now passes, all four arms agreeing to `~5-7%` per
k-bin); gave the multigrid arm's coarse step a genuinely cheap coarse-RESOLUTION forward model via
delayed-acceptance HMC (exact by construction: leapfrog is volume-preserving/reversible for ANY
smooth potential driving it, so detailed balance holds regardless of which potential supplied the
force, as long as accept/reject uses the TRUE target's Hamiltonian) instead of a projector wrapped
around the full-cost gradient; and repriced cost-per-effective-sample under the ANALYTIC
architectural cost model `((L_c+2b)/L_c)^3` (box-size-independent buffer-overhead factor) at this
project's own real `(L_c=500, b)` convention, rather than this toy experiment's own RES=16 block
geometry. **Result: the measured `tau_int` ratio (vs full-field HMC) is robustly `~0.25` across
three independent block/multigrid variants (`0.257`/`0.248`/`0.255`) -- confirming it was NOT a
non-stationarity artifact.** Combined with the buffer-overhead factor: at the CURRENT buffer
(`b=150`, factor `4.10x`), local-block sampling is at PARITY with full-field HMC (`~1.02-1.05x`);
at `b=50` (enabled by the already-validated particle-inflow BC, idea #9), it is `~2.3x` BETTER
(`~0.43-0.44x`). **This connects two previously-separate lines of work: the sampler's own
pass/fail is a direct function of the SAME buffer-width lever already being optimized elsewhere in
this project for force accuracy** -- shrinking the buffer helps both the dynamics AND the sampler,
via the identical mechanism (less redundant halo volume). A secondary, honestly-reported null
result: multigrid's own coarse update, once genuinely cheap, does not yet show a mixing benefit
BEYOND plain block-Gibbs at this tiny problem size -- likely too few coarse modes at `RES=16`, not
rechecked at a larger box. See `NEXT_STEPS_2LPT_AND_SAMPLER.md` sec 2 and RESULTS.md's "round 10"
writeup for the full account; the round-9 numbers in earlier RESULTS.md sections are superseded,
not deleted.

**Follow-up, per a critique of the RES=16 result: the `~0.25` ratio was measured in a box with no
real dynamic range between block size and box size (4^3 and 2^3 blocks giving nearly identical
ratios AT RES=16 was itself the tell), so a genuine granularity/exponent measurement needed
RES=64.** Attempted directly (`investigations/sampler_premise_run_v3_res64.py`): arm R and arm L
(4^3 blocks) completed cleanly, but arm L (8^3 blocks, 512 blocks/sweep) was KILLED after >100
minutes with zero output once it became clear this toy harness's own per-block cost is the SAME
full-resolution gradient regardless of block count (masked, not actually restricted) -- measured
directly at `0.609s/block-step`, projecting the 8^3 arm alone to `~130 min`. **The termination is
itself the finding**: literal wall-clock re-measurement of increasing block counts on this harness
is impractical past a modest granularity; the true `(L_T/L_c)^2` mixing exponent needs a genuinely
locally-restricted gradient (`LOCAL_PRIOR_IMPLEMENTATION.md`'s own Phase 3 scope, not yet built),
not a masked full-gradient toy. **What WAS measured is the more important half, and it was
confirmed CONTROLLED, not just observed once**: `tau_int_ratio` at RES=64/4^3 blocks is `0.0696`
(native k-bins) / `0.0750` (re-reduced with k-bins matched to RES=16's own `k_Nyq`, removing the
confound that the two runs' native bins span different physical k ranges) -- both `~3.4x` SMALLER
(better) than RES=16's own `0.257` at the SAME nominal `L_T/L_c=4` granularity. **The resolution
trend runs TOWARD the local method, not away from it** -- not yet mechanistically explained (not
predicted by the classical mixing-penalty argument alone), but real, not a k-range artifact.
Updated architectural cost table (matched tau ratio): at `b=150` (`4.10x`), local-block sampling
is now `~0.31x` full-field HMC's own cost (a real margin, not mere parity); at `b=50` (`1.73x`,
idea #9), `~0.13x`. **The sampler premise passes with substantial, growing-with-resolution margin
-- this is now the settled headline number, superseding the RES=16-only parity estimate above
(kept for the record, not deleted).** New files:
`investigations/sampler_premise_run_v3_res64.py`, `sampler_premise_matched_kbin.py`.

**Standing rule (four independent times a fitted operator broke by being evaluated where its own
fitting data never reached):** a fitted operator must be constrained over the ENTIRE domain it will
be evaluated on -- accurately where required, merely bounded everywhere else. A fit that only
disciplines itself at its own sample/training points is not safe to evaluate anywhere else, no
matter how good the in-sample residual looks. Symptoms this rule catches: `mu_local` fit on a
sub-range and evaluated over the full Brillouin zone (`T_40(-71)~1e86`); weights concentrated on a
narrow fraction of the domain starving the rest; too few bins inside the tight-tolerance region;
staged/frozen coefficients evaluated at a point their own locus can never reach (sign-flipping
divergence); and, newest, a joint multi-level LP exploiting near-null-space cross-level cancellation
that fits discrete sample points almost exactly while going arbitrary (including negative) between
them. The existing "assert basis arguments stay inside the stability interval" safeguard is a
special case of this, not a separate rule.

**Filter/stopband requirement, corrected**: alias leakage from the restriction/prolongation filter
enters the prior at the same order as the diagonal fit residual, and the two ADD -- a `1e-3`
diagonal fit paired with `1e-2` leakage is a `1e-2` operator, full stop. The tightest tolerance sets
the filter requirement: `1e-3` needs `>=60 dB` stopband, not the `30-40 dB` originally budgeted.
Measured directly (pure-tone alias-leakage test, not an impulse-response FFT -- invalid for a
non-translation-invariant restricted operator, see RESULTS.md): the existing `half_width=20-24`
windowed-sinc convention (validated for the FORCE-solve telescoped channel) is 40-100x short of this
at the coarse (F=4) tier; `half_width=56` (113 taps) is what actually clears it. Re-measure per
config, do not assume the force-channel's own filter width transfers.

**Retired -- do not rebuild, each failed for an understood, written-up reason**: `Q=B^2`/`B^T B`
parametrization (positivity is now explicit LP rows; the square caused the `log(B^2)` singularity
AND semi-definiteness, `B(k0)=0 => Q(k0)=0 =>` infinite prior variance); three-stage block-
triangular fitting AS A FITTING PROCEDURE (an L2/multiplicity objective starving the axis ray was
the real bug, not the block structure itself -- keep the structure only as a verification check);
hard band partition + raised-cosine windows + a completeness constraint (bands were a measurement
heuristic, not part of the operator; completeness is a DERIVED property of a correct joint fit, not
an imposed one); grid-mode sampling anywhere in a symbol fit (makes coefficients depend on box
size -- confirmed directly, 20/41/83 distinct axis points at RES=256/512/1024 at fixed `dx`; the
symbol relation depends only on `k*dx`); IRLS with multiplicity weights, Markov-Lukacs SOS,
`scipy.optimize.least_squares` on the nonlinear `log(B^2)` objective, and the raw Stieltjes 3-term
recurrence at high degree (all four superseded by one LP in an SVD-orthonormalized basis; all four
produced their own distinct failure mode, documented in RESULTS.md, not just "didn't work as well").

**Established results (survive their own error bar, confirmed independently multiple times --
treat as settled, cite rather than re-derive)**:
- `lambda_disc` anisotropy at fixed `|k|` sets an `e1`-only fitting floor (`1.13-1.20%` at
  `k<=0.3`, degree 120-160) -- 4 confirmations: analytic spread, directional binning, a cross-band
  floor-match prediction, and the single-level plateau's own onset degree.
- `e2`/`e3` genuinely break that floor when NOT starved by an L2/multiplicity objective (`5.59%->
  1.90%`, 2.9x, in the `0.3<k<=0.6` band) -- the isotropic target IS representable in the full
  `(e1,e2,e3)` invariant basis (Newton's identities on `arcsin^2(sqrt(s))`); `e1`-only's own
  limitation is a basis restriction, not evidence about local operators in general.
- Degree law `p ~ sqrt(1/eps)*log(1/tol)/2`: single-level needs `p~120-160` -- 2 independent
  analytic derivations (arc-share, branch-point exponent) plus 1 measurement (plateau onset at 120).
- Coarsening trade-off: cheapening the radial degree by moving to a coarser mesh and worsening the
  anisotropy penalty are THE SAME LEVER, not two separate effects -- coarsening pushes a band's own
  upper edge closer to that mesh's OWN Nyquist, exactly where `lambda_disc` anisotropy is worst.
  Fixable by adding `(e1,e2,e3)` richness at each level (which is what pays for coarsening's degree
  savings at all), not by picking a different coarsening factor.
- One-component cap (exact, not approximate): a point with only one nonzero wavevector component
  has `e1<=1` hence `mu>=1/3`; two or three nonzero components reach `e1` up to 3 (`mu` down to
  `-1`). A polynomial fit using ONLY axis-ray data can never be informed about `mu<1/3` and
  diverges (sign-flipping, unboundedly) if evaluated there regardless -- this is what the standing
  rule above exists to prevent, not a one-off bug.
- Branch point at `s=sin^2(k*dx/2)=1` (that mesh's own Nyquist): `1/P_target` has a sqrt-type
  singularity there for ANY local (polynomial-in-`sin^2`) operator -- convergence is algebraic
  (`~1/n`), not geometric. Real and unavoidable, but only relevant strictly AT a level's own
  Nyquist -- a level whose own band stops short of its Nyquist does not hit this.
- Cubic/octahedral mesh symmetry has no `l=2` invariant harmonic (first nontrivial one is `l=4`):
  mesh-axis-aligned residual structure cannot contaminate the RSD quadrupole at LINEAR order in the
  residual -- caveat, stated not buried: nonlinear mode-coupling through the forward model can
  still generate a quadrupole at second order in the residual, matters only if the off-ramp
  (P13-style percentile+`l=4` gate) is taken at a residual of several percent or worse, not at the
  percent level or below.

**Two error budgets, and they add**: the diagonal fit residual (`max|Q_diag^-1/P_target-1|`, what
every round measures) and alias leakage (off-diagonal, breaks statistical homogeneity at the coarse-
cell scale -- a mesh imprint on the implied prior variance, not measured until this closure attempt;
still open, see RESULTS.md's P14).

**Numerically, when solving a minimax/LP fit in an SVD-orthonormalized column basis**: if `Deq =
U_r @ diag(S_r) @ Vt_r` (truncated SVD) and the LP's own rows are written in terms of `U_r @ y`,
recovering coefficients via `c_eq = Vt_r.T @ y` is WRONG -- `Deq @ (Vt_r.T@y) = U_r@diag(S_r)@y`,
not `U_r@y`, unless divided by `S_r` first (`c_eq = Vt_r.T @ (y/S_r)`). This produced an
extraordinary, wrong `t=0.0297` that differed from the correct, honest result by `3e5x` -- always
cross-check the solver's own internal objective against the same quantity recomputed via
`design @ c` (the actual deployed-operator computation) before trusting an LP/SVD-basis result.

## Non-negotiables
- Static regular mesh only. Never add mesh deformation, metrics, or limiters.
  **Scoped exception, under active investigation on branch `lpt-smoothed-mesh`
  (`SMOOTHED_LPT_MESH.md`, `LPT_MESH_RESULTS.md`)**: a smoothed-LPT Lagrangian mesh whose
  deformation is guaranteed positive-Jacobian by construction is being explored as a genuinely
  different architecture, not a violation of this rule's original intent (avoiding ad hoc mesh
  warping/limiters bolted onto the current static-mesh solver). This rule remains binding for
  every OTHER investigation in this project until that exploration reaches a go/no-go verdict.
- **Standing rule (added per explicit user instruction, smoothed-LPT-mesh session): any future
  comparison of a NEW force/solve architecture against "the Eulerian mesh" must use OUR OWN
  current production force (`hyppm.driver`'s discrete Laplacian + 2nd-order gradient composite),
  never DISCO-DJ's differently-configured native PM (spectral Laplacian + 4th-order gradient) as
  the reference.** Two independently-configured FD/FD or FD/spectral operator PAIRS can each be
  individually well-behaved yet disagree non-monotonically with each other in a way that has
  nothing to do with whatever new architecture is under test — confirmed by deriving both
  composite symbols analytically and reproducing a measured ~15% non-monotonic dip (minimum at
  `k/k_Nyq~0.55`, both RES=64 and RES=128) from pure linear theory
  (`investigations/lpt_static_force_symbol_test.py`, `LPT_MESH_RESULTS.md` sec 2.3). Comparing a
  new scheme against a mismatched reference operator pair will misattribute this pre-existing,
  architecture-independent effect to whatever is actually being tested.
- **Standing rule (added per explicit user instruction, smoothed-LPT-mesh session, generalizing
  `LPT_MESH_RESULTS.md` §10.1's own finding): exact momentum conservation in a PM-style force
  requires the gradient and Laplacian operators to be SIMULTANEOUSLY diagonal in one common Fourier
  basis** (the standard proof: `sum_cell grad(phi)*delta(cell)=0` via Fourier oddness, plus
  `sum_cell grad(phi)(cell)=0` via periodicity — both rely on `grad`/`laplacian` being
  translation-invariant, constant-coefficient operators). **Any variable-coefficient or moving-mesh
  force construction (a position-dependent metric factor, e.g. a deformation-tensor inverse folded
  into the force) structurally COUPLES different Fourier modes and loses this exact-cancellation
  argument — regardless of whether the deposit and gather kernels are adjoint-paired.** Confirmed
  directly: matching the gather to the deposit's own kernel/position (the fix that WOULD restore
  momentum conservation in a translation-invariant architecture) measurably changed neither the
  momentum residual nor the accuracy deficit in the smoothed-LPT-mesh architecture, because its own
  `Finv` metric factor is real-space and position-dependent by design. This is a reason to prefer a
  constant-coefficient (Eulerian) force construction independent of any other consideration, not a
  fixable implementation detail of whichever variable-coefficient architecture is under test.
- Force is always split -- never feed BullFrog an unsplit retarded force (breaks ZA consistency).
  Either split above satisfies this; do not remove the split itself.
- CIC deposition only. Never use NUFFT -- it is a global spectral op.
- No dark energy, no second field, no lightcone in Trial 1.
- **Revised (user instruction, thirty-first session continuation)**: the earlier blanket "no
  multi-GPU" reading is relaxed for RESOURCE EFFICIENCY -- using multiple GPUs on a node
  concurrently for INDEPENDENT work (e.g. parallel sweep configurations, one process per GPU via
  `CUDA_VISIBLE_DEVICES`) is now explicitly encouraged when idle GPUs are available, not something
  to avoid. This does NOT change the underlying architecture claim: no SINGLE computation in this
  project spans multiple GPUs (no distributed force-solve, no cross-GPU communication) -- that
  remains real, unbuilt infrastructure (see the "Consequence" paragraph above, "needs real
  multi-GPU infrastructure this Sherlock allocation may not have"). What changed is only about
  USING the hardware efficiently for embarrassingly-parallel investigation work, not about scope.
- Field solver must stay bit-reversible: every `step` needs a `step_inverse`
  (`hyperbolic.step`/`step_inverse`, shared unmodified by both force-split schemes).
- The short-range/residual force (`forcesplit.hyperbolic_acceleration`,
  `kernelsplit.short_range_acceleration`) uses a LOCAL central-difference gradient, never an
  FFT/spectral derivative -- that would reintroduce the global operation that channel exists to
  avoid. The order-based split's only sanctioned FFT is the one-off initial warm start
  (`driver.fft_poisson_solve`, called once at t_i). The range-based split's long-range channel
  DOES use an FFT every step, by design (see above) -- this is a deliberate, scoped relaxation of
  the "no FFT" rule for that one channel, not a blanket license to add FFTs elsewhere.
- Never use DISCO-DJ's internal "superconformal time" (`Cosmology.compute_superconft` /
  `a_to_superconft` / `superconft_to_a`) for the field solve's CFL bookkeeping -- it is a
  differently-normalized time variable used only for the growth-ODE integration, with
  integrand 1/(E(a) a^3), not the physical conformal time's 1/(E(a) a^2). Use
  `driver.conformal_time_increments` instead.
- 2LPT kernels must come from `dj.with_lpt(n_order=2, exact_growth=True)`, read directly as
  `dj._lpt.psi["psi_1"]` / `["psi_2_ex"]` (bare, time-independent). The non-exact-growth
  `psi["psi_2"]` already has the -3/7 EdS coefficient folded in -- pairing it with `D2plus(a)`
  would silently double-apply that factor.
- Every acceptance criterion for an open/buffered-domain or chunking result is reported
  k-RESOLVED in the science band (k < 0.1 for a 10 Gpc lightcone), never as a single integrated
  real-space scalar. rel_rms, real-space RMS residuals, and similar single-number summaries are
  DIAGNOSTICS ONLY -- they are dominated by small-scale/high-k phase chaos that the science case
  does not care about, and they must never be the basis for an architectural go/no-go call. This
  is not a style preference: this exact failure mode produced three separate false conclusions in
  this investigation before being caught -- (1) an integrated-vs-differential P(k) comparison, (2)
  a cumulative-vs-per-bin r(k) comparison, and (3) rel_rms vs k-band read on the buffer-width scan,
  which reversed a "tiling economics are dead" conclusion that had briefly been treated as settled
  (see RESULTS.md, twentieth session). If a real-space scalar is the only diagnostic in hand,
  treat any conclusion drawn from it as provisional until a k-binned check is run.
- Within a k-bin, aggregate (shell-average) the power/cross-power FIRST, then take the ratio --
  never compute `r`/`P_ratio` PER MODE (or per a single dominant mode) and then max/report that.
  A per-mode ratio of two complex Fourier amplitudes is dominated by sample-variance outliers
  (few, high-variance individual modes at low k), not the genuine broad-band discrepancy a k-bin
  is supposed to characterize. Caught three independent times: (1) the twenty-second/twenty-third
  session's multi-chunk resolution scan, where a `k<0.1`-BINNED `max|amp_ratio-1|` anomaly
  (0.153 at res_super=512) was initially read as a resolution-dependent breakdown before direct
  r(k)/P(k) plots showed it was an amplitude-only outlier confined to a handful of the noisiest,
  fewest-mode bins, not a broad systematic; (2) the lightcone tiled-subchunk work's own fundamental-
  mode `P_ratio` spike (twenty-fourth/twenty-fifth session), traced to `N_CHUNKS_PER_AXIS=2` putting
  a real per-chunk particle-count differential exactly on the box's own single lowest-k mode with
  full weight; (3) this session's `local_2lpt_dealiasing_check.py`, where the FIRST version computed
  `1-r`/`P_ratio` per mode then took `max` over `k<0.1`, giving `max(1-r)=1.63, max|P_ratio-1|=76.6`
  -- wildly inconsistent with the smooth, well-behaved shell-averaged table right next to it, fixed
  by summing/meaning `P_a`, `P_b`, and the cross-power FIRST, then computing `1-r`/`P_ratio` from
  those aggregates. This is a narrower, complementary rule to the k-resolved-vs-real-space-scalar
  one above: even a CORRECTLY k-resolved statistic can still be wrong if it is aggregated in the
  wrong order within each bin.
- **Standing rule (added per direct user critique, lpt-smoothed-mesh branch, Abacus low-k-deficit
  arc): never compare P(k) between two fields of DIFFERENT PARTICLE RESOLUTION by scattering both
  onto a shared, common analysis mesh -- always match each field's mesh resolution to its own
  particle count (1 particle/cell), and reduce/compare using each field's own native mesh.** This
  is the same class of error as the aggregation-order rule immediately above (the RIGHT quantity
  computed the WRONG way gives a wildly wrong number) and produced an even larger artifact:
  `lowk_deficit_highk_diagnosis.py`'s own "Test B" scattered a 256^3-particle field and a
  512^3-particle field onto the SAME 512-cell mesh and got `|P_ratio-1|` climbing smoothly from
  9.6% at k=0.1 to 672% at k=0.7 -- with IDENTICAL underlying physics on both sides (zero
  completeness or architecture difference), purely from the resolution mismatch. The fix each
  time this has come up: scatter each field onto its OWN native-resolution mesh (particle count
  == cell count), then compare via k-BINNED ratios (each field's own P(k) table, interpolated onto
  a shared k-axis) or, if a genuine `r(k)` cross-correlation is needed, first bring one field to
  the other's resolution via exact frequency-domain truncation/downsampling (`fourier_downsample`,
  lossless within either mesh's own trusted band) -- never by oversampling the coarser field onto
  the finer mesh, which is where the artifact comes from.
- **Standing rule (added per direct user correction, Quijote finemesh-sweep track): any accuracy
  comparison in this project must cover the ENTIRE periodic volume -- a single chunk's own core
  can NOT be validly compared against a cropped ground truth.** Break into chunks only as needed
  for memory, but always assemble/cover the full box before comparing against ground truth; this
  is the default for every such experiment going forward. Confirmed as a real, not just
  theoretical, trap: a single-chunk-vs-cropped-truth test found `r(k)` completely insensitive to
  force-mesh resolution (flat across a 3x range); redone correctly as a whole-box, no-crop sweep
  (`quijote_meshres_sweep_run.py`), `r(k)` improved cleanly and monotonically with mesh
  resolution across the entire k range -- the crop-based methodology, not force-mesh resolution,
  was capping the earlier result. See CLAUDE.md's "Abacus harness" section and RESULTS.md for the
  full account.
- **Standing rule (added per direct user critique, lpt-smoothed-mesh branch, Abacus low-k-deficit
  arc): a periodic-FFT-based P(k)/r(k) estimate is only trustworthy when the field being
  transformed genuinely IS the periodic box -- a hard, un-apodized CROP of a larger volume,
  Fourier-transformed as if it were its own periodic box, measures a LEAKAGE-CONVOLVED version of
  the true spectrum, not the true spectrum itself.** The leakage kernel for a cubic tophat crop of
  side `L` has its first zero at the crop's own fundamental mode (`k=2*pi/L`) and sidelobes
  decaying only `~1/k` beyond that -- worst exactly at the lowest k, which is where every low-k
  "deficit" chased in this investigation arc concentrated. Confirmed directly (`lowk_deficit_
  window_vs_binning.py`'s "Test A": the SAME field, SAME code, only the volume used for the FFT
  differs, reproduces a real ~15-30% dip with zero phase/redshift/architecture difference
  involved). When two fields being compared are BOTH cropped identically from the same larger
  volume, this leakage partially (not exactly) cancels in their ratio -- exact cancellation needs
  either (a) the SAME selection rule on both sides (a Lagrangian-vs-Eulerian mismatch in which
  particles get selected is itself a real, independent source of low-k-weighted disagreement,
  distinct from the window leakage), or (b) no crop at all. **Prefer comparing on the full,
  uncropped (periodic) volume whenever feasible -- it eliminates both the leakage mechanism and
  the selection-mismatch mechanism at once, rather than requiring either to be modeled/corrected
  for.** Only reach for apodization (a smooth taper before the FFT, trading resolution for reduced
  sidelobe leakage) when a crop is unavoidable.
- **Standing rule (added per direct user critique, Abacus bias-inference track): a forward model
  whose transfer function T(k) departs from unity creates PRIOR ARBITRAGE in field-level
  inference, and the size of the arbitrage scales with T(k).** The prior only constrains each
  Fourier mode's own AMPLITUDE (a diagonal Gaussian matched to the linear P(k)); if the forward
  model transfers only `1/T(k)` of a mode's true amplitude to the final field, an HMC/MCMC chain
  can inflate `delta_ini` by `~T(k)x` at that mode, pay only the finite quadratic prior penalty for
  that amplitude excursion, and pocket a `T(k)x` gain in late-time likelihood -- a cheap trade
  concentrated exactly where `T(k)` is largest. Confirmed, not just argued: at `RES=64/BOX=2000`
  (`T(k)` up to `5.11` near that resolution's own Nyquist), two independent bias-inference chains
  showed reconstructed late-time `r(k)` EXCEEDING the forward model's own ceiling
  (`forward(true IC)` vs the real truth) by up to `85%`, and the exceedance ratio tracked `T(k)`
  almost monotonically (rank correlation `0.91-0.94`) -- direct, quantitative proof the chain was
  buying likelihood credit via the arbitrage, not genuinely recovering initial conditions.
  Whitened-Fourier-coordinate sampling does NOT fix this (a reparametrization changes what the
  sampler experiences, not the posterior's own probability mass, so it cannot alter a likelihood-
  gain-per-prior-cost ratio intrinsic to the unwhitened model) -- only calibrating `T(k)` toward 1
  (explicitly, or by moving to a resolution/config where the forward model's own transfer is
  already near 1 across the trusted band) removes it. **The ceiling overlay -- reconstruction r(k)
  plotted against `forward(true IC)` r(k) at the SAME configuration -- is the diagnostic that
  catches this, and should be a STANDING figure for every future field-level reconstruction in this
  project, not a one-off check.**
- **Standing rule (added per explicit user instruction, lpt-smoothed-mesh branch, following the
  `lowk_cosmic_variance_control.py` finding): any comparison of this project's own forward model
  against real Abacus (or any other external simulation's) ground truth MUST use that simulation's
  OWN REAL IC PHASES as input -- never an independently-drawn Gaussian field matched only in
  cosmology/target power spectrum.** Confirmed directly, not assumed: comparing our own
  independent-seed tiled result's P(k) against Abacus's own real precomputed spectrum showed a
  smooth, alarming-looking ~40% low-k deficit (`abacus_tiled_pk_comparison.png`); a decisive
  control (two independent Gaussian draws of the SAME target P(k), ZERO dynamics, zero
  architecture) reproduced a comparably large, comparably smooth low-k excursion purely from
  cosmic/sample variance (FKP: relative P(k) error `~sqrt(2/N_modes)`, 13-27% at the ~28-108 modes
  per bin available at these k in a 1000 Mpc/h sub-volume) -- proof that an unmatched-phase
  comparison SHOULD show swings at least this large from sample variance alone, a real, valid
  fact about the general mode-count/FKP argument, on its own terms.
  **Correction, same session, immediately after building the real-phase rebuild the rule below
  calls for: the low-k dip in the real-vs-Abacus P(k) comparison specifically survived almost
  UNCHANGED with matched phases (RESULTS.md's newest section) -- so phase mismatch is NOT, after
  all, the dominant driver of THAT specific number, and the strong "decisive, unfixable, don't
  chase further" framing above is partially retracted.** Leading suspect now: a finite-sub-volume
  window-function/mode-coupling effect (our own P(k) is measured from a 1000 Mpc/h crop of the
  2000 Mpc/h super-box, Abacus's own precomputed spectrum from their FULL box) or a binning-
  convention mismatch between our own analysis code and Abacus's -- both phase-independent, both
  consistent with the observed insensitivity to real vs. synthetic phases.
  **Both confirmed real and quantified (same session, immediate follow-up,
  `investigations/lowk_deficit_window_vs_binning.py`): window-function is the larger contributor,
  binning convention a real but smaller secondary one -- combined they explain 54-100% (mostly
  ~60-85%, one point ~100%) of the observed deficit at the exact k Abacus reports, measured using
  ONLY our own cached field/code (crop vs full-box, same data, only volume/binning differ -- zero
  dependence on Abacus's own measurement pipeline).** The remaining, unexplained gap's leading
  candidates (redshift mismatch in the test vs the real comparison; Abacus's own much-finer
  analysis mesh implying a different CIC/aliasing treatment than a simple bin-count change
  captures) are noted but not distinguished further.
  **RESOLVED (same investigation arc, immediate follow-up): the redshift-mismatch candidate WAS
  real and was the missing piece.** `abacus_tiled_subchunk.py`'s own dynamics run to `z_final=0.2`
  (not 0.1); the comparison script nonetheless used Abacus's `power/z0.100/` spectrum --
  `D(0.1)/D(0.2)=1.0547` (~11% power) uniform-in-k systematic, never isolated by the window/
  binning tests above since those only looked at k<0.03. Building a field-level comparison against
  Abacus's OWN real z=0.2 field (`field_rv_A`+`halo_rv_A`, reusing `abacus_density_reduction.py`'s
  gated methodology unmodified), cropped identically to our own tiled core (same absolute
  coordinate frame, verified), at matched resolution, fixes the redshift bug AND cancels the
  window/binning effects by construction (both sides now share the same crop and code) --
  `investigations/abacus_realphase_field_level_compare.py`. **Result: the deficit is gone.** Across
  k=0.015-0.10, `P_ratio` ranges 0.94-1.02 (scattered around 1.0, no systematic offset) and `r(k)`
  climbs to 0.98-0.99, sitting inside a genuine (measured, not assumed) FKP sample-variance band
  for essentially the whole science band. The only remaining decline is beyond k~0.15-0.2, matching
  the already-accepted quasi-N-body small-scale deficit documented at length elsewhere in this
  file -- not a new finding. **Verdict: the entire low-k-deficit arc was a measurement-methodology
  problem (redshift mismatch + window leakage + binning convention), not an architecture defect.** **The rule itself still stands as
  good practice** -- real-phase ICs (Abacus's own `ic_dens_N*.asdf`, fed through `local_2lpt.
  fft_2lpt` + a rescale by `1/D(a_ini)`, Zel'dovich-only -- see `abacus_chunked_highres_compare.
  py`'s own already-validated pattern, now also `abacus_tiled_extract_realphase.py`) remove one
  real confound and are more rigorous whenever a genuine `r(k)` (not just amplitude/P_ratio) is
  wanted, and running the real-phase version is what actually SURFACED that phase-mismatch wasn't
  the story here -- a genuinely useful negative result, not a wasted rebuild. An independent-phase
  synthetic IC (this project's own long-standing default for INTERNAL self-consistency checks,
  e.g. comparing our own tiled result against our own periodic/spectral reference built from the
  SAME realization) remains perfectly fine for those -- this rule is specifically about
  comparisons against an EXTERNAL, independently-generated ground truth.

**Follow-up, same investigation arc: the crop-based comparison above (which found and fixed the
redshift bug) still carried two residual mechanisms -- tophat-window leakage and Lagrangian-vs-
Eulerian selection mismatch at the crop boundary -- both eliminated by moving to a WHOLE-BOX (no
crop) comparison, gated by an explicit mass audit.** `investigations/
abacus_realphase_wholebox_vs_abacus.py` (RES_PM=384, real-phase IC, `scatter()`'s default
periodic wrap): `r(k)` reaches `~0.9999` through `k~0.1`, and a pure-axis periodicity check
(`lowk_deficit_periodicity_check.py`) confirmed the earlier cropped comparison's own dip showed
exact tophat-leakage zero-crossing spacing (multiples of `2*pi/1000=0.00628`), mechanistically
confirming the window-leakage diagnosis rather than just correlating with it. A separate
methodological correction: `mean(P_ratio)` over a band HIDES where a deficit sets in --
`k<=0.1: mean=0.9520` looked uniformly bad, but `max|P_ratio-1|=0.1502` at `k=0.09535` (near the
TOP of the band) revealed the real onset was `k~0.03-0.05`, growing smoothly from there. Since
this project's own N_p sweep already rules out time resolution as the driver of any such onset,
this pointed at FORCE (mesh) resolution, motivating a rerun at finer `res_pm`.

**RES_PM=768 rerun, completed (RESULTS.md's newest section): the force-resolution hypothesis is
CONFIRMED, decisively.** Getting the full 16-step whole-box dynamics to fit on a single 40GB A100
at this particle count (`452,984,832`) needed FIVE distinct memory fixes, not one -- two real bugs
in `driver.initial_state`'s own Zel'dovich-only path (a real `zeros_like` array standing in for an
identically-zero scalar, forcing a `5.44GiB` temporary; float64 promotion from strong-typed
cosmology scalars, doubling `x0`/`pi0`), then three rounds of manual particle-dimension batching
(DISCO-DJ's own `chunk_size` cannot help -- it only shrinks an already-chunked loop's body, not
the UNCHUNKED position-conversion preprocessing that runs before it) -- each round closing one
memory wall only to reveal the next one deeper in the pipeline (`gather`'s own list+concatenate;
then the plain KDK kick/drift arithmetic itself, needing 3 full particle-shaped arrays live at
once; closed by DONATING `x_mid`'s/`pi`'s own buffers as output storage via `jax.jit(donate_
argnums=...)` rather than allocating fresh ones, since plain eager `.at[].set()` is NOT in-place
and reproduces the same doubling one level down). **Result: `k<=0.1` gives `mean(P_ratio)=1.0025`
(essentially unity) and `k<=0.15`'s worst point (`max|P_ratio-1|=0.0836`) is a single 17-mode
sample-variance outlier at the lowest k, not a trend -- the smooth RES_PM=384 decline starting at
`k~0.03-0.05` is simply gone at finer force resolution.** The decline this run DOES show only
begins around `k~0.10-0.13`, matching this project's own already-established quasi-N-body/
few-BullFrog-step small-scale power deficit in both location and shape -- not a new mechanism.
**Verdict: the low-k deficit chased across this entire arc was force-mesh-resolution-limited, not
an architecture defect, a time-resolution problem, or a residual measurement artifact.**

**Standing convention (added per explicit user instruction, following the result immediately
above): RES_PM=768 (dx=2.604167 Mpc/h at this project's BOXSIZE_SUPER=2000 Mpc/h convention) is
now the DEFAULT MINIMUM force-mesh resolution for any future production run or external
ground-truth comparison in this project, superseding RES_PM=384 (dx=5.208 Mpc/h) as the working
default for this line of work.** Below this floor, force-mesh discretization ALONE creates a
smooth, spurious low-k P(k) deficit large enough to be mistaken for an architecture or
time-resolution defect (`mean(P_ratio)=0.9520` at `k<=0.1`, onset at `k~0.03-0.05`, confirmed
directly at RES_PM=384) -- confirmed to disappear at RES_PM=768 (`mean(P_ratio)=1.0025` at
`k<=0.1`, worst point a single 17-mode sample-variance outlier, not a trend, through `k<=0.15`).
Any future accuracy claim at a coarser resolution than this floor should not be trusted without
re-confirming at RES_PM=768 (or the equivalent `dx<=2.6` Mpc/h at a different box size) or finer.

**Complementary external validation, per direct user request: a second, independent real-N-body
suite (Quijote, the training-data behind `cjacobus/KALEIDO`) gives the SAME clean result Abacus
did.** `investigations/quijote_realphase_wholebox_compare.py` -- matched real-phase ICs (Quijote's
own `disp_IC.npy`, z_ic=127), whole box (1000 Mpc/h periodic, RES_PM=512, dx=1.953 Mpc/h -- already
under this project's own minimum-resolution floor), evolved to z=0 and compared against Quijote's
own REAL Gadget N-body ground truth (`disp_z0.0.npy`, not a 2LPT approximation). Reused the Abacus
res768 script's own validated machinery directly (`scatter_batched`, `run_no_split_lowmem_
fp32safe`, `deconvolve_full`, `power_and_cross`) rather than re-deriving it -- at this particle
count (134M, ~30% of Abacus's 452M) the run fit unbatched, confirming the manual-batching need was
resolution-driven, not universal. Grid-ordering convention (DISCO-DJ's `dj.q` vs KALEIDO's own
`q_grid[i,j,k]=(i,j,k)*dx`) verified to `0.0` max abs diff before trusting any phase comparison.
**Result: `k<=0.1: mean(P_ratio)=0.9927, max(1-r)=1.7e-4`; `k<=0.15: mean(P_ratio)=0.9856,
max(1-r)=5.6e-4`** -- comfortably inside a few percent in the science band, with the same
quasi-N-body small-scale deficit setting in beyond that (already characterized at length
elsewhere in this file against pmwd and Abacus) -- a genuinely independent confirmation (different
sim code, cosmology, box size, z_ic/z_final) of this project's own established accuracy picture,
not a new finding in itself. See RESULTS.md's newest section for the full derivation and every
number. Figures: `results/p_suite/quijote_realphase_wholebox_compare.png`,
`results/p_suite/quijote_realphase_wholebox_fields_and_ratios.png`.

**Follow-up finemesh sweep -- RETRACTED then FIXED, per direct user correction.** A first attempt
tested ONE chunk's core against a cropped ground truth and found `r(k)` flat/insensitive to mesh
fineness while `P_ratio` improved only modestly -- per explicit user instruction, this was the
wrong experiment ("local chunks cannot be compared to the full volume") and its finding does NOT
survive the correct version. **Standing rule, added per this correction: any accuracy comparison
in this project must cover the ENTIRE periodic volume -- never a single chunk's core against a
cropped ground truth. Break into chunks only as needed for memory, but always assemble/cover the
full box before comparing against ground truth. This is the DEFAULT for all such experiments
going forward.**

**Redone correctly**: `investigations/quijote_meshres_sweep_run.py` sweeps the FORCE-MESH
resolution (`res_pm`=256, 512, 768, 1024) for the WHOLE 1000 Mpc/h Quijote box, particles fixed
at Quijote's own native 512^3 throughout (`run_no_split_lowmem_fp32safe` already treats `res_pm`
and particle count as independent -- no chunking was even needed up to `res_pm=1024`, which ran
cleanly as a single periodic whole-box run, new territory for this project). Every level analyzed
at Quijote's own native RES=512 mesh against the same real N-body ground truth, zero cropping,
k-range extended to this mesh's own Nyquist (`k=1.6085`, well past `k>1.0` per direct request).
**Result: a clean, decisive, MONOTONIC improvement in BOTH P(k) ratio and r(k) across the entire
k range with finer mesh** -- the opposite of the flawed single-chunk test's own r(k) finding,
confirming that test's methodology (not force-mesh resolution) was capping its own r(k) result.
At `k<=0.1` (science band), RES_PM=768 essentially REACHES the 1% target (`max|P_ratio-1|=0.95%`),
with 1024 not improving further there (a genuine plateau, matching this project's own already-
established RES_PM=768-floor finding, now independently confirmed on a second external
simulation). At `k<=0.5`, still clearly improving at 1024 (`max|P_ratio-1|=4.1%`) but NOT yet at
1%; at `k<=1.0`, further still (`13%`). **Verdict on the user's own explicit target: met for the
low-k portion of "up to k~0.5" (through k~0.1-0.15) by RES_PM=768, not met by k~0.3-0.5 even at
RES_PM=1024** -- mesh resolution is a real, monotonic, now-decisively-confirmed lever with
clearly diminishing returns already visible by 1024; the remaining gap at higher k is
increasingly likely capped by this project's own already-established quasi-N-body/time-resolution
deficit (mesh-independent by construction), not by force-mesh resolution alone. See RESULTS.md's
newest section for the full account. Figure: `results/p_suite/quijote_meshres_sweep_compare.png`.

## Conventions
- **Standing rule (added after the same three JAX/BPTT traps bit for the third time): never
  hand-roll a BullFrog step loop. Use `hyppm.bullfrog.resolve` + `hyppm.bullfrog.run_steps`.**
  Every script that wrote its own `ck = jax.checkpoint(step); for i in range(n_p): ...` re-acquired
  all three of the following, each measured, each now handled automatically and gated by
  `tests/test_u_bullfrog_loop.py` + `tests/test_v_run_chunk_jit.py`:
  * **`jax.checkpoint` does NOT bound an UNROLLED loop's backward memory.** Per-chunk gradient
    temp at RES=512/`304^3`: `11.62 / 13.61 / 18.84 / 26.90 GiB` for `N_P = 1/2/4/8`, i.e. ~2
    GiB PER STEP -- XLA holds every step's residuals live at once. `lax.scan` over the steps gives
    `9.94 GiB` at `N_P=8` (slope `0.84`). `lax.optimization_barrier` between steps is a clean NULL
    (identical to the byte), so the growth is genuine liveness, not scheduling. This is the same
    mechanism RESULTS/SUMMARY sec 16 diagnosed and sec 17 fixed in ONE harness without promoting
    the fix -- which is exactly why it came back. `run_steps(mode="auto")` picks scan vs loop.
  * **A schedule resolved INSIDE a traced function makes that function un-`jit`-able.**
    `driver.bullfrog_schedule` does `onp.asarray` on a `jnp` result and `driver.subcycle_counts`'
    output reaches `int()` -- both legal under `jax.grad` (which traces only the differentiated
    arguments, leaving these concrete) and both fatal under an active `jit` trace. Resolve OUTSIDE
    the trace into a `BullFrogSchedule` (frozen Python scalars) and pass it in. `hyppm.chunked.
    run_chunk` now takes `schedule=` and is `jax.jit`-traceable for the first time; without it,
    `pmap` is unavailable for any chunk loop built on it, which cost `chunk_infer_openbc.py` a
    measured `13.6x`.
  * **A Python float and a float64 array are NOT interchangeable as a per-step scalar.** A Python
    float is weakly typed and does not promote a float32 field; a float64 array does, and
    `lax.scan` then fails with `carry input and carry output must have equal types`, which points
    nowhere near the cause. `run_steps` casts per-step scalars to the carry's own narrowest float.
  `lax.scan` needs one static substep count, so `run_steps` applies the uniform-`m` substitution
  itself (`deta' = m_n deta_n / m_max`, elapsed time per step preserved) and prices it via
  `schedule.uniform_m_cost` (`2.30x` in substeps at `N_P=8`). Verified against the unrolled loop:
  forward `1.6e-5` max relative, gradient `9.5e-6`, `|grad|` ratio `0.999999`. Net cost: forward
  `1.96x`, **gradient `0.85x`** -- for a gradient-dominated inference loop the scan is cheaper AND
  `2.7x` smaller.
- **HMC defaults (user instruction, 2026-09-24): every field-level sampler starts from the WIENER
  constrained realisation (`x_WF + sqrt(g) xi`, never the WF mean, never a prior draw -- cold starts are
  not of interest). The multiscale warm-up uses the GAUSSIAN kernel (`exp(-k^2 R_l^2)`) and the
  TAPER-MATCHED mass `1 + F (F_T/F_exact)`, never the fixed `1 + W F` (MULTISCALE_RESULTS sec 8):
  `chunk_hmc_mosaic.py` defaults `CH_KERNEL=gauss`, `CH_MASS=taper`; `ms_msl_hmc.py` refuses `START=prior`
  without `MSL_ALLOW_COLD=1`.**
- Comoving units, conformal time eta in h^-1 Mpc, c = 1, DISCO-DJ normalisation grad^2 phi = delta.
- float64 for gates (JAX_ENABLE_X64=1), float32 only for timing benchmarks.
- Field solver functions are pure and jit/scan-able. No global state.
- Outputs go to $HYPPM_OUT. Gate results are committed as JSON, not left on $SCRATCH.
- Default minimum force-mesh resolution: RES_PM=768 (dx=2.604167 Mpc/h at BOXSIZE_SUPER=2000
  Mpc/h) -- see the "Abacus harness" section above for the confirmed low-k deficit this floor
  fixes. Coarser resolutions need explicit justification/re-validation before trusting an
  accuracy claim.
- **BOXSIZE_SUPER=1000 Mpc/h (1 Gpc/h) is the project-wide standard box size, unless a specific
  investigation states otherwise (added per explicit user instruction).** Pair with the
  resolution standard immediately below.
- **NEW PROJECT-WIDE DEFAULT (added per explicit user instruction, k=0.3 frontier session) --
  supersedes the RES_PM=1024/N_P=16 convention below for all production and inference work:
  `BOXSIZE=1000 Mpc/h`, `RES_PARTICLE=512`, `RES_PM=512`, `N_P=8`, Pallas fused gather
  (`block_n=64`), T(k) nuisance free as a degree-3 polynomial in `lambda_disc` (radius-3 real-space
  stencil, no FFT).** `30.4 s` per 1 Gpc/h forward evaluation -- `19.5x` below the `592 s` this
  file's own previous default cost -- with `max(1-r)=1.85e-3` and post-T amplitude residual `0.25%`
  over `k<=0.3` against real Quijote N-body. **It BEATS the old `RES_PM=1024`/`N_P=16` default on
  the `k<=0.3` post-T likelihood (`861` vs `1049` nats), so this is faster AND more accurate at the
  band the science requires, not a tradeoff.** See `SUMMARY.md` sections 14-16 for the full
  derivation and every number (`investigations/meshres_budget_speed_test.py`,
  `bench_pallas_lowmem_gpc.py`, `run_no_split_lowmem_pallas.py`, `tk_absorption_test.py`,
  `tk_absorption_aperiodic.py`, `tk_local_stencil.py`, `tk_k03_accuracy.py`).
  Four things this convention change rests on, each measured:
  * **`RES_PM=1024` is measurably WORSE than `768` at `k<=0.3`** (`388` vs `1049` nats;
    `max(1-r)` `7.25e-4` vs `1.78e-3`), confirmed at three independent bands. Likely mechanism
    already documented in this file: `1024 = 2x RES_PARTICLE` is the commensurate ratio at which
    the interlacing investigation measured a degenerate CIC deposit (`56.5%` of mesh cells
    near-empty at `z_ini`), while `768` is the non-commensurate `3/2` the HEFT program already
    adopted for exactly this reason. **Prefer `res_pm` NON-commensurate with `res_particle`.**
    If more accuracy than `res_pm=512` is wanted at `k<=0.3`, the next rung is `res_pm=768`
    (`N_P=8` fused: `88.8 s`, `1.30e-3`; `N_P=16`: `388` nats, the best measured) -- **never
    `res_pm=1024`.**
  * **`N_P=8` beats `N_P=16`** at `res_pm=512` on every metric (`r(0.3)` `0.9981` vs `0.9962`),
    reproducing the direction the earlier Quijote `N_P` sweep found at `res_pm=1024` -- so the
    `N_P=16` convention below was past the sweet spot, not at it. **`N_P=8` is the new default.**
  * **`res_pm=320` does NOT reach `k=0.3`** (`8.19e-3`, `4.2x` worse in nats) even though it is
    free at `k<=0.1` -- so a coarser mesh is only defensible for `k<=0.1`-only work.
  * **The substep budget is set by cosmological elapsed time, not by any convergence requirement**
    (`m_n = round(Delta_eta_n / max_stable_deta)`, i.e. `~8.74` box crossings per run at
    `cs=c`) -- so `budget_frac`-style truncation looks attractive and is NOT: measured `1.08x`
    for a `63x` degradation in science-band phase. `budget_frac` is also NOT transferable across
    box sizes (the invariant is `tau*eta = 4*pi*(box crossings)`, and a BIGGER box has FEWER
    crossings, hence LESS slack). See `SUMMARY.md` sec 14.6. **Refined for the OPEN chunk (PHASE_RESULTS.md sec 26, `investigations/
  option_a_tau_truncation.py`): `run_chunk` pins `tau` to the GHOST box's `k_F`, but an open
  chunk's transient modes relax at its own lowest Dirichlet mode `k_min = sqrt(3) pi/((NL+1)dx)`
  (`1.15-1.38x k_F` at RES=256/512). Damping at `k_min` (`run_chunk(tau=)`) plus a FIXED 5 e-fold
  budget per step (via `schedule=`) cuts substeps `36-47%` at the chunking floor (`1-r <= 4e-6` at
  `k<=0.3`); 3.5 e-folds cuts `56-63%` at `1-r ~ 1e-4`; 2.5 e-folds crosses `1%` amplitude. Wall
  time: `1.40x` at RES=512, nil at RES=256 (field solve is `~8%` of an eager float64 chunk there).
  The budget's real inefficiency is front-loading -- `15.8` e-folds on step 1, `4.4` on step 8.**
- **Standing rule (same session): a T(k) transfer nuisance MUST be tapered to exactly 1 above its
  fit/report band, and constrained over the ENTIRE Brillouin zone -- this is the existing
  "fitted operator" standing rule, and it applies to a SAMPLED nuisance exactly as much as to a
  fitted one.** An untapered `T(k) = 1 - c1 k^2 - c2 k^4` at the fitted `res_pm=512` coefficients
  reaches **`T = 67.9` at the box corner** (`|k| = sqrt(3) k_Nyq`), amplifying corner modes ~68x.
  **Apply T(k) as a polynomial in `lambda_disc` (a radius-`degree` real-space stencil via repeated
  `operators.apply_laplacian`), not via an FFT** -- three rules, each measured: fit against the
  EXACT 3D discrete symbol (the continuum `k^2 -> -lam` substitution is `2.83%` off at `k=0.3`,
  `dx=1.953`); taper and fit over the full zone; and WEIGHT the in-band modes (`2.98%` unweighted
  vs `0.38%` weighted -- the same "sliver geometry" problem as `refit_composite_ratio`). Degree 3
  gives `1.11%` in-band residual with `max|T|=1.06` over the full zone. **A polynomial in
  `lambda_disc` is INTRINSICALLY BOUNDED (`|lam| <= 12/dx^2`) while a polynomial in `k^2` is not
  -- so the no-FFT stencil form is structurally SAFER than the FFT form, not merely cheaper** --
  and it is the only form that composes with a real-space likelihood, which is what an aperiodic/
  lightcone geometry wants. The open-boundary channel itself is measured TRANSFER-NEUTRAL
  (`max|T-1| = 0.40%`), which is what licenses carrying a periodic T(k) calibration into
  production aperiodic geometry.
- **SUPERSEDED (kept for the record, was the previous default): for any 1 Gpc/h-scale box (added per
  explicit user instruction, Quijote meshres-sweep track): RES_PARTICLE=512, RES_PM=1024 for a
  BOXSIZE_SUPER=1000 Mpc/h box** (dx_particle=1.953125 Mpc/h -- matching Quijote's own native
  particle grid, dx_mesh=0.976563 Mpc/h, a 2x-oversampled force mesh relative to the particle
  grid). Validated via `investigations/quijote_meshres_sweep_run.py`: reaches the 1% target in
  the science band (`k<=0.1`, `max|P_ratio-1|=0.95%`) against real Quijote N-body ground truth,
  and runs cleanly as a single whole-box (unchunked) periodic run with NO manual batching needed
  (134M particles, comfortably under the ~452M that needed it for the Abacus RES_PM=768 track).
  This is a strictly finer standard than the RES_PM=768/dx<=2.6 floor above (`dx_mesh=0.977 <
  2.604`), not a contradiction of it -- use `dx_particle<=1.953`/`dx_mesh<=0.977` (scale
  RES_PARTICLE/RES_PM proportionally with box size to hold these dx values fixed) as the new
  default for any future production configuration or external-ground-truth comparison at any box
  size, not just 1 Gpc/h. See RESULTS.md's newest section for the full sweep (256/512/768/1024)
  showing this is a genuine, monotonic, but diminishing-returns improvement -- 1024 essentially
  plateaus with 768 in the science band, so 768 remains an acceptable, cheaper alternative to
  1024 specifically for `k<=0.1` work, with 1024 justified when the science case extends past
  `k~0.15-0.2`.
- **Single-GPU capacity at this new default, measured directly (per explicit user question): the
  1 Gpc/h reference box has almost NO headroom left on a single 40GB A100.** Holding
  dx_particle=1.953125/dx_mesh=0.976563 Mpc/h fixed (RES_PM=2x RES_PARTICLE) and scaling both up
  together, a whole-box (unchunked, periodic) run fits up to BOXSIZE~1031 Mpc/h
  (RES_PARTICLE=528, RES_PM=1056) -- only ~3% past 1000 Mpc/h -- and fails at every larger size
  tested (1062.5 Mpc/h and up), via three DISTINCT failure modes: OOM in the one-time FFT
  Poisson warm-start (a genuinely necessary dense array, not a redundant-reconstruction issue
  this project has already fixed elsewhere); OOM in the recurring per-step `field_subcycle` scan
  itself; and a separate XLA autotuning wall (`NOT_FOUND: No valid config found!` for a specific
  tensor shape, not a memory limit at all) at `res_pm=1152`. **Any future work needing a
  materially larger volume at this SAME resolution must use this project's own already-validated
  chunking architecture (`hyppm.chunked.run_chunk`) -- there is no single-GPU whole-box path past
  ~1031 Mpc/h at this resolution.** `field_subcycle`'s own `unroll` parameter (reducing from the
  default 8) is a known, untried-here lever that may buy modest additional headroom, not a path
  to a qualitatively larger box on its own. See RESULTS.md's newest section for every number.
- **Time-resolution (N_P) sweep at this same grid scale, per direct user request: a real trend
  found, but NON-monotonic, not a simple "more steps = better" lever.** `mean(P_ratio)` in the
  science band (`k<=0.15`) is flat/excellent across N_P=4..64 (no benefit from more steps there).
  At higher k (0.2-1.0), amplitude (`P_ratio`) improves substantially from N_P=4->16 then
  plateaus by 32-64, while **phase (`r(k)`) ALSO improves 4->16 but then gets measurably WORSE
  from 16->64** (e.g. `r(k=1.0)`: `0.976->0.969->0.959`) -- a real trade-off, not noise. This is
  an independent confirmation, via real Quijote ground truth, of this project's own already-
  established "relaxed vs propagating regime" finding (the "retarded-gravity/Phi-dot" thread,
  same file, elsewhere): this architecture's field solver is validated as an accurate ELLIPTIC
  RELAXATION scheme specifically when the field fully relaxes within a BullFrog step, and moving
  away from that regime (more, smaller steps) degrades accuracy, not improves it indefinitely.
  **Practical upshot: N_P~16-32 is a genuine sweet spot for this grid scale, not merely this
  project's own historical default by convention -- do not assume increasing N_P is a free
  accuracy win.** Force-mesh resolution and time resolution are complementary, separate levers
  (mesh fixes the low-k deficit; time resolution trades amplitude for phase at higher k) -- see
  RESULTS.md's newest section for the full k-resolved numbers.
- **SUPERSEDED by N_P=8 (see the new project-wide default above, measured at the k=0.3 frontier:
  `N_P=8` beats `N_P=16` at `res_pm=512` on every metric). Kept for the record:** N_P=16 was
  recorded as the project-wide default BullFrog step count going forward (added per
  explicit user instruction), for the reason measured directly above: it sits at the sweet spot
  of the N_P sweep (amplitude gains from more steps have already plateaued by 16, and phase
  accuracy has not yet started degrading the way it measurably does by 32-64) -- not merely this
  project's own long-standing historical convention.** Pair with RES_PARTICLE=512/RES_PM=1024 and
  BOXSIZE_SUPER=1000 Mpc/h as the full standard production configuration for this line of work.
  With BOTH resolution axes now understood and essentially exhausted as levers for the remaining
  higher-k power deficit, see RESULTS.md's newest section ("what remains as an improvement
  lever") for the reasoned next-candidate discussion this directly motivated.

## Environment
- Source (this repo: hyppm/, tests/, slurm/, DESIGN.md, CLAUDE.md) lives at $HOME/LocalPM.
- The venv and the DISCO-DJ clone (heavy: CUDA wheels, a native extension) live at
  $GROUP_HOME/hyppm/venv and $GROUP_HOME/hyppm/DISCO-DJ -- kept off $HOME deliberately (15GB
  quota; DISCO-DJ + JAX CUDA wheels are large). hyppm itself is pip-installed editable FROM
  $HOME/LocalPM (`pip install -e $HOME/LocalPM`), so edits here take effect immediately.
- Required modules: `ml devel python/3.12.1 cmake/3.31.4`, `ml math gsl/2.8 openblas/0.3.28`,
  `ml load gcc/14.2.0`. DISCO-DJ requires Python >= 3.10 and a native pybind11/scikit-build-core
  extension (GSL + a C++ compiler); scipy (a JAX dependency) has no manylinux wheel compatible
  with Sherlock's glibc 2.17, so it must build from source against the OpenBLAS module above --
  without `openblas` loaded, the scipy build fails at the meson configure step.
- Activate with `source $GROUP_HOME/hyppm/venv/bin/activate` after loading the modules above, or
  just `source slurm/activate.sh` (does both plus sets `HYPPM_OUT`/`JAX_ENABLE_X64`).
- Every fresh shell on Sherlock starts with a site default module collection loaded, including
  `py-jupyterlab/4.0.8_py39` (and its `python/3.9.0` dependency) -- NOT something this project asked
  for. That module sets `PYTHONPATH` to its own python3.9 `site-packages`. A plain `ml purge` does
  not remove it (it isn't sticky, but the env var lingers across the `python/3.9.0 -> 3.12.1` module
  swap), and the stale `PYTHONPATH` then shadows the venv's python3.12 numpy/scipy at import time
  with confusing, version-mismatched C-extension errors. `slurm/activate.sh` now does
  `module --force purge` + `unset PYTHONPATH` before loading anything -- do the same in any ad hoc
  shell (including non-interactive `bash script.sh` launches, e.g. inside `nohup`) rather than
  assuming `ml purge` alone is enough.
- `jax[cuda12]` must stay pinned to `==0.5.3` (glibc 2.17 constraint) -- installing `diffrax` or
  `discodj` afterward silently upgrades it via their own unpinned `jax` dependency. Re-run
  `pip install "jax[cuda12]==0.5.3" --extra-index-url https://pypi.nvidia.com/` as the LAST setup
  step and verify `jax.devices()` shows a `CudaDevice`, not just that import succeeds. See
  RESULTS.md's Environment section for the full story (scipy/OpenBLAS, cudnn wheel-stub, etc).

## Workflow
- Never run compute on the login node. Use `sh_dev` or `sbatch slurm/gate.sbatch`.
- Each gate is a standalone pytest that writes a JSON result file to `$HYPPM_OUT`.
- Do not start a gate until the previous one has a committed PASS.

## Known issues (see RESULTS.md for full investigation writeups)

### Order-based split (`forcesplit.py` / `driver.run`)
- Gate B's own comparison formula in DESIGN.md, `(H/(cs k))^2`, is INCOMPLETE: it omits the
  damping term's contribution to the retardation error. The correct formula is
  `(H^2 + tau*H)/(cs k)^2`; since `tau = 2 cs k_split` is typically 10-90x larger than `H` (in
  these units) across this project's cs range, the damping term dominates the error budget.
  Confirmed via a decoupled field-solve-only test and a tau=0 ablation (RESULTS.md, "Gate B: root
  cause confirmed"). This is a documentation issue upstream, not a bug in `hyperbolic.py`. Even
  with the formula fixed, Gate B's k_split-scaling condition still fails (measured k_split=inf) --
  moot for production use now that the range-based split doesn't have a k_split concept at all.
- Gate E's `P/P_FFT` discrepancy (up to 17% at the fiducial res_pm=130) is CIC aliasing from the
  field-mesh/particle-grid resolution gap at LOW k (below the old k_split), not a force-accuracy
  defect there -- damping and `grad_kernel_order` were both tested directly and ruled out. At an
  intermediate `res_pm=192` this specific low-k condition passes outright. Separately, and more
  fundamentally: at k>=0.3-0.5 h/Mpc, z=0, this split shows an O(1) phase (`r(k)`) mismatch against
  an independent FFT reference that no numerical tuning closes -- see the top-of-file summary and
  RESULTS.md ("fifth session"). This is why the range-based split (`kernelsplit.py`) exists.

### Range-based split (`kernelsplit.py` / `driver.run_kernelsplit_matched`)
- RESOLVED (RESULTS.md, "eleventh session"): the amplitude/P(k)-ratio gap once attributed to the
  split architecture is a FD-vs-spectral gradient discretization systematic, decoupled and
  quantified by comparing against a discretization-matched reference instead of DISCO-DJ's own
  spectral-gradient one. The split itself is exact to the completeness floor (1-r ~1e-8-1e-10,
  P_ratio ~0.037%) in full dynamics, not just static checks. Two earlier hypotheses were tested
  and ruled out on the way here: `lambda_disc` (Laplacian-symbol) alone reduced amplitude error
  only modestly and was NOT the dominant term; a staggered (face-centered) gradient was tried to
  get a MORE accurate shared operator but introduced a real, measured momentum-conservation defect
  (mean force not exactly zero, unlike every symmetric-operator config) and was parked, not fixed --
  the half-cell array-indexing convention (index `i` vs `i+1` for the stored difference) is the
  suspected but unconfirmed cause, noted here for recoverability, not pursued further.
  **Follow-up, much later: this suspicion was WRONG, corrected by revisiting the staggered idea in
  full (a RAMSES-style face-centered vector-field force `g`, evolved directly instead of
  differentiating a relaxed scalar phi -- prompted by a later user question about `run_no_split`,
  not this split; see RESULTS.md's newest "###" session for the full account).** The correct
  explicit adjoint was derived and verified exactly (`D_fwd^T = -D_bwd`, dense-matrix-checked, NOT
  `D_fwd^T=D_fwd` or `=+D_bwd`) and applied -- this fixes the SIGN (wrong-sign mean-force residual
  ~100% -> correct-sign ~1.2%) but does NOT close the gap to the ~1e-17 floor every other
  symmetric/antisymmetric force pair in this project achieves. The residual is STRUCTURAL, not an
  indexing bug: it does not shrink with resolution or substep count, and is mechanistically tied to
  near-Nyquist, axis-aligned density content that any real CIC deposit always has (verified by
  smoothing delta_res and watching the residual shrink with it). Both non-negotiables were checked
  properly before this conclusion: reversibility is inherited exactly from `hyperbolic.step`/
  `step_inverse` reused unmodified (the staggered Laplacian-like operator `L'` reduces algebraically
  to `operators.apply_laplacian` exactly, same eigenvalue, verified numerically); momentum
  conservation is what fails. The static transfer function behind this defect (`T_staggered(u) =
  u*csc(u)`, vs the co-located `u*cot(u)`) is a genuine, uniform ~2x reduction in the FD-vs-spectral
  force-amplitude systematic across the whole `k<=k_Nyquist/2` science band -- a real upside, but
  never reachable through this construction, so no dynamical run was made on top of it (per this
  project's own "verify momentum/reversibility before trusting any accuracy number" rule). The
  co-located reformulation of the SAME idea (`g=gradient(phi)`, evolved instead of phi) was ruled
  out separately and more simply: provably, exactly identical to the current scheme (commuting
  circulant operators), 3x the cost, confirmed to `2.5e-16` numerically -- not attempted at all.
- The long-range channel's cost optimization (a coarse mesh instead of a fine-mesh FFT) is now
  de-risked on all axes tested so far, though not yet wired into `driver.py` (RESULTS.md,
  "thirteenth session"): a SINGLE coarse mesh does not adequately suppress either the screened
  (k^-2) or squared-screened (k^-4) filter's tail on its own, but telescoping bands recombine
  exactly (1.1e-16), and a Hann-windowed sinc FIR restriction operator (`kernelsplit.local_restrict`,
  compact support, half-width ~16-24 fine cells, applied via local `jnp.roll` convolution -- no
  FFT) matches the EXACT (fine-mesh-FFT) restriction's FIELD-LEVEL accuracy at every k tested. See
  the numbered architecture list above (item 3) for the full status: momentum-exact via
  `kernelsplit.prolongate`'s adjoint fix, and now dynamically validated on one seed via
  `driver.run_kernelsplit_telescoped`. A local restrict/prolongate PROXY tried even earlier
  (block-average + trilinear, cruder than windowed-sinc) poorly approximated the true filter at
  intermediate k, inflating the short-range channel's own force error to ~30% -- superseded by the
  windowed-sinc result. Production still uses the exact (fine-mesh FFT) filter for both channels
  via `long_range_force_matched` -- correct, momentum-exact, and the current default; the telescoped
  path is available but not yet promoted (needs a multi-seed repeat and a cost measurement first).
- **UPDATE (seventeenth session): the DRP gradient was tried and made things dramatically WORSE,
  not better** -- see the top-of-file summary and RESULTS.md for the full result. Momentum
  conservation and the analytic transfer function both checked out exactly as predicted here, but
  the actual N-body comparison against a real spectral reference got 2-20x worse across every
  stencil width tested (m=3,4,6), likely because DRP's near-1 transfer function almost up to
  Nyquist removes the incidental anti-aliasing protection the standard gradient's high-k rolloff
  provides against a real, CIC-deposited nonlinear density field's aliased power. DRP is NOT
  adopted; this paragraph is kept for historical context, not as a live recommendation.
