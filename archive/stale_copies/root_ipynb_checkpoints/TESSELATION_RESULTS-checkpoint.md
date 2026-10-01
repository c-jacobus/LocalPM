# Tessellation + Fusion: Results

Implements `TESSELLATION_AND_FUSION.md`. Baseline to beat: 592 s dynamics wall time at
`res_pm=1024`, `res_part=512`, `N_p=16`, whole-box real-phase Quijote vs real N-body ground
truth, `max|P_ratio-1|=0.1324` at `k<=1.0` (this project's own already-validated CIC baseline).

Per the brief's own ordering: verify §0's two numbers -> F.2 (confirm the roofline gap is
traffic) -> T.5/G2 (the decisive tessellation measurement, from cached data, no dynamics) ->
decision point -> proceed accordingly. Lessons carried over from the Stencil-PM investigation
(`STENCIL_RESULTS.md`), applied throughout: verify index/unit conventions against real measured
data rather than assumed values; a fixed-resolution calibration does not automatically transfer
to another resolution; report k-resolved P(k) AND r(k) together (P improving while r degrades is
a red flag, not a win); track down mechanisms with a direct diagnostic (not just an aggregate
statistic) before trusting a surprising result; verify momentum/reversibility/gradient-safety
before trusting any accuracy number; a sign or convention bug can hide invisibly behind gates
that don't specifically test for it.

## Session 1

### T.2 -- searched DISCO-DJ for existing tessellation utilities first, per the brief's own instruction

Searched `discodj/` for `tet`, `tetra`, `simplex`, `sheet`, `phase_space`, and non-CIC
mass-assignment orders in `core/scatter_and_gather.py`. **Result: no tetrahedral tessellation
utility exists.** What DOES exist under the "sheet" keyword is DISCO-DJ's own "sheet-based
interpolation" (`spawn_interpolated_particles`, `get_shift_vecs_for_sheet_interpolation`,
`n_resample`) -- a GLOBAL Fourier/NUFFT-style resampling of the displacement field, a
fundamentally different technique from the brief's own fixed-connectivity LOCAL tetrahedral
tessellation (T.1-T.3), and one this project has already explicitly rejected elsewhere
(CLAUDE.md's lightcone density-rendering track: "removed entirely... this is a GLOBAL/PERIODIC
operation... exactly the class this project's own 'CIC deposition only, never NUFFT'
non-negotiable exists to keep out"). `scatter_or_gather_core` supports `worder in {1,2,3,4}`
(NGP/CIC/TSC/PCS) -- all point-mass mass-assignment kernels, none of them a tessellation.
**Outcome 3 applies**: nothing exists: implement per T.3, reusing `scatter()`'s own
`weight=`-argument path unmodified (the same convention this project's stencil work and the
Abacus density-reduction track already validated for additive accumulation).

The brief's own T.3 volume-formula instruction ("reuse `mm_hessian_operator`'s existing
elementwise formulas") checks out directly: `mm_hessian_operator.triad_to_Js_K` already has the
exact elementwise-cofactor 3x3 determinant (`Js = A00*(A11*A22-A12*A21) - A01*(A10*A22-A12*A20)
+ A02*(A10*A21-A11*A20)`) needed for the tet volume `V = det[x1-x0,x2-x0,x3-x0]/6` -- reused
directly below, not rederived, and not `jnp.linalg.det` (this project has hit cuSolver batched-
linalg autotuning failures twice on `(res,res,res,3,3)`-shaped arrays, per that module's own
docstring).

### sec 0 -- verified, not assumed

`sum(m_n)=17229` at the production config (`res_pm=1024, res_part=512, N_p=16`), close to the
brief's own `~16300` estimate. `deta_max=0.5074` matches the formula exactly.

### F.2 -- confirming the roofline gap before optimising, with two real, decision-relevant corrections to the brief's own inherited assumptions

**Correction 1: `field_subcycle` is NOT 99.7% of total wall time at `res_pm=1024`.** The brief's
own top section inherits this figure from a measurement made AT `res_pm=512` (F.1's own text:
"rises from 32% at res_pm=192 to 99.7% at res_pm=512") and applies it to 1024 without
re-verifying -- exactly the kind of unchecked inheritance F.2 exists to catch. Direct measurement
(instrumenting the real per-step pipeline: scatter, `field_subcycle`, gather+kick+drift,
`res_pm=1024`, step 0): `field_subcycle` alone is `82.26s` of an `89.59s` per-step total (`91.8%`
for step 0, the LARGEST `m_n` step, most favorable to `field_subcycle`'s own share). Extrapolating
across all 16 steps (`field_subcycle` total `~451.6s` at the measured `26.2ms/substep`,
non-subcycle `~117.3s`, one-time setup `~5.4s`, total `~574.3s` vs the real measured `591.6s` --
within a few percent) gives **`field_subcycle`'s real share of the WHOLE run as `~76%`, not
`99.7%`.** Consequence: even PERFECT fusion (eliminating `field_subcycle`'s cost entirely) leaves
a `~140s` floor from scatter/gather/kick/drift alone -- the brief's own F.6 table (implicitly
assuming the WHOLE 592s scales with the fusion speedup) is optimistic by this amount; the
realistic floor for Track F alone, even with every lever in F.3+F.5 combined, is `~140s +
(subcycle time)`, not the table's own implied `~28-32s`.

**Correction 2: the roofline gap, measured at the ACTUAL production `unroll=1` config (not an
isolated toy benchmark), is real but smaller than assumed, and a nearly-free lever is currently
UNUSED.** `run_no_split_lowmem_fp32safe`'s own call to `field_subcycle` hardcodes `unroll=1` --
NOT this project's own already-promoted `unroll=8` default (`hyppm/driver.py`'s own
`field_subcycle` signature). At the real production config (`res_pm=1024`, `m=3138`, the actual
first-step substep count), measured per-substep cost: `unroll=1: 26.5-27.2ms`, `unroll=4:
15.1ms`, `unroll=8: 14.8ms` -- confirming the project's own already-established `~1.83x`
unroll=1-vs-8 speedup transfers cleanly to this exact production memory context (verified with
`x_mid`/`delta_actual`/`phi`/`phi_prev` all resident, not just an isolated toy call). Roofline
efficiency at `unroll=1` (the REAL production setting): `12.27ms/26.8ms = 45.8%` -- a real `~2.2x`
gap, smaller than the brief's own assumed `3x`/`34%` (which was likely measured at `unroll=8` or a
different config; not re-derived here, just noted as a real discrepancy).

**Applied the free fix, then found a real, honest complication before trusting it.** Added a
`subcycle_unroll` parameter to `run_no_split_lowmem_fp32safe` (default `1`, so every existing
cached comparison in this project's own Quijote track stays byte-for-byte reproducible) and ran
the full production baseline at `subcycle_unroll=8`: **`381.8s` vs the `591.6s` baseline -- a real
`1.55x` end-to-end speedup**, matching the F.2 cost-breakdown's own prediction (`~386.8s`) closely.

**But this is NOT a free lunch, and reporting it as one would have been a real mistake --
verified via a k-resolved comparison, not the raw max-diff scalar (this project's own standing
rule: never judge from a real-space scalar alone).** A raw `max|delta_unroll1 - delta_unroll8|`
looked alarming (`768`, against `std=5.97`) -- but per this project's own established discipline,
that number alone proves nothing (it's exactly the kind of chaos-dominated real-space scalar the
standing rule warns against). The PROPER check: cross-correlating the two fields directly gives
`max(1-r)` staying tiny (`1.8e-8` at `k<=0.1` up to `3.2e-6` at `k<=1.0`) -- phase is essentially
unaffected -- but `max|P_ratio-1|` between the two grows from `0.006` (`k<=0.1`) to `0.91`
(`k<=1.0`): a real, COHERENT amplitude divergence, not phase noise. Checked against the real
Quijote ground truth directly: `unroll=1` gives this project's own already-established baseline
numbers (`0.0108/0.0173/0.0411/0.1324` at `k<=0.1/0.3/0.5/1.0`); `unroll=8` is close at `k<=0.1`
(`0.0121`, a small, probably acceptable cost) but substantially WORSE at higher k (`0.0695/0.1814/
0.5454`). **Root cause, isolated directly (not assumed): float32 precision, not a logic bug.**
An isolated single `field_subcycle` call (no outer BullFrog chaos loop) at `m=3138` shows
`unroll=1` vs `unroll=8` agreeing to machine precision at float64 (`~1e-13` relative, confirming
the project's own "unroll changes nothing" claim IS correct in exact/double-precision arithmetic,
even at non-`unroll`-divisible `m`) but only to `~6e-4` (relative to std) at float32 -- a real,
if small, per-call rounding difference from different kernel fusion/scheduling under different
`unroll` values, then AMPLIFIED by this project's own already-documented, ordinary N-body chaos
over 16 nonlinear BullFrog steps into the large high-k divergence measured above. **Verdict:
`unroll=8` is a real, substantial (`1.55x`) speed lever, but with a real, k-dependent accuracy
cost that must be weighed, not assumed away -- acceptable for science-band-only (`k<=0.1`) work
(`0.0108->0.0121`, a small, probably tolerable cost) but NOT a safe silent default for any
comparison quoting accuracy out to `k<=1.0` or Nyquist, which is exactly this brief's own stated
target range.** Not adopted as an unconditional default; `subcycle_unroll` is exposed as an
explicit, opt-in parameter so this decision is made deliberately per use case, not silently.

**F.2 summary answer to its own question**: the gap IS traffic-dominated (confirmed: unroll alone
recovers most of the brief's assumed 3x gap), so F.3's fusion approach has real room to deliver --
but the brief's own cost model needs the two corrections above (the true `field_subcycle` share
at `res_pm=1024` is `~76%`, not `99.7%`, and the cheapest lever already available (`unroll=8`)
carries a real, k-dependent accuracy cost that the brief's own gates (F2: "report the value") were
right to demand scrutiny of).

### T.3 construction + T.6 gates -- one real bug found (handedness), one real bug found (minimum image on the barycentric position, not just the volume)

Built `tessellation_deposit.py` (6-tet Kuhn decomposition, fixed `jnp.roll`-based vertex access,
explicit-cofactor volume, `scatter()`'s own `weight=` path for the deposit -- T.2's own three-
outcome decision tree, outcome 3, per the T.2 section above).

**Bug 1 (T2's own gate caught it immediately): 3 of the 6 axis-permutation tets have the WRONG
HANDEDNESS under the naive "walk v0->v1->v2->v3" vertex ordering.** Checked directly, per-
permutation: the 3 EVEN permutations of `(x,y,z)` (identity + the two 3-cycles) give positive
`det[v1-v0,v2-v0,v3-v0]`; the 3 ODD permutations (single-axis transpositions) give NEGATIVE
determinant with that same ordering convention. First attempt at T2 (undisplaced-grid volume
check) failed with `max relative volume error = 2.0` (i.e. some tets computed at `-1x` their
expected value) -- fixed by swapping `v1`/`v2` for exactly the 3 odd permutations (verified
per-permutation by hand before trusting the fix, not just re-running and hoping); T2's own volume
check then passed exactly (`0.0` relative error).

**Bug 2 (T2's own SECOND check, `max|delta|` on the undisplaced grid, caught what bug 1's fix
alone did not): the barycentric centroid/quadrature-point combination used RAW, unwrapped vertex
positions, not minimum-image-wrapped ones.** `signed_volume` already minimum-image-wraps its own
edge vectors (correctly, from the start -- T5 passed immediately), but the SEPARATE barycentric
combination (`pos_q = b0*x0+b1*x1+b2*x2+b3*x3`, used for the actual DEPOSIT position) was built
from the raw vertex arrays directly -- for any tet straddling the periodic boundary, this silently
computes a badly wrong centroid (averaging a boundary-wrapped coordinate near 0 with a same-tet
vertex near `boxsize`, instead of the correct locally-wrapped pair). Symptom: `max|delta|=0.9375`
on a PERFECTLY UNIFORM undisplaced grid, with a striking, diagnostic real-space pattern (a
symmetric excess at the center of a small `RES=4` test box, deficits at the periodic edges) --
directly visualized before guessing at the cause, confirming boundary-straddling tets were
misplacing their mass toward the box interior. Fixed by minimum-image-wrapping `x1`/`x2`/`x3`
relative to `x0` (mirroring `signed_volume`'s own convention) BEFORE the barycentric combination,
in both the real deposit and the T6 gate's own independent manual-CIC comparison (which had
inherited the identical bug, and needed the identical fix, before it could serve as a fair
cross-check). After both fixes: **ALL BLOCKING GATES PASS** (T1 mass conservation exact to
`1.1e-16`; T2 uniform-grid limit exact to `2.2e-16`; T4 index convention exact; T5 minimum-image
volumes bounded; T6 CIC-fallback wiring check exact to `6.7e-16`; T7 differentiable through a
deliberately-degenerate zero-volume tet). T3 (linear-displacement analytic limit) is informational
only, as scoped -- a small `RES=16` toy-resolution comparison shows real but modest CIC-deposit
smoothing error (`mean~0.38`, expected and not gated, per the brief's own scoping) that should
shrink at production resolution, not re-checked at scale here since T3 is explicitly not a
blocking gate.

### T.5/G1 -- inverted-tet fraction vs Lagrangian coarsening

From cached data (`disp_z0.0.npy`, real N-body ground truth), no dynamics:

| `n` (coarsening) | `dx_macro` (Mpc/h) | frac. inverted | mass frac. inverted |
|---|---|---|---|
| 1 | 1.953 | 0.3136 | 0.0623 |
| 2 | 3.906 | 0.2392 | 0.0292 |
| 3 | 5.859 | 0.1773 | 0.0164 |
| 4 | 7.812 | 0.1272 | 0.0097 |
| 6 | 11.719 | 0.0648 | 0.0038 |

Matches the brief's own expectation exactly ("expect inversions to be common at n=1 and to fall
with n... n<=2 being clean would be a genuine surprise" -- confirmed, `n=1` gives `31%` inverted
by COUNT but only `6.2%` by MASS, i.e. inverted tets are systematically small/thin, not
mass-dominant). Does not gate Track T as scoped (source-only, T.1's own point), but confirms the
two-level Lagrangian-FEM variant (a positive-definite PDE mesh) would need real work to be
viable at native resolution.

### T.5/G2 -- THE DECISIVE MEASUREMENT: tessellation density at fixed cell count, vs real Quijote ground truth

Built from the SAME cached real z=0 positions (`q_grid + disp_z0.0.npy`), deposited via
`tessellation_deposit` at `res_pm in {256,512,768,1024}` x `n_q in {1,4,8}`, compared against the
cached real Quijote ground truth. Per this project's own standing rule (generalized here for a
deposit mesh that can be FINER than the native particle grid): whichever side is finer is
downsampled (exact lossless Fourier truncation) to match the coarser side before comparing --
never compared at mismatched resolution on a shared mesh (a real mistake made and caught once
during this exact investigation, see below).

**`max|P_ratio-1|` at `k<=1.0` (the brief's own GO metric), full table:**

| `res_pm` | `n_q=1` | `n_q=4` | `n_q=8` |
|---|---|---|---|
| 256  | 0.2847 | 0.3082 | 0.2685 |
| **512**  | **0.0044** | 0.0241 | 0.0249 |
| 768  | 0.0072 | 0.0182 | 0.0305 |
| 1024 | 0.0074 | 0.0178 | 0.0307 |

**Baseline to beat (CIC, `res_pm=1024`): `0.1324`.**

**GO -- decisively, by a wide margin.** `(res_pm=512, n_q=1)` gives `0.0044`, a **30x
improvement** over CIC-at-1024, using **8x fewer mesh cells**. At `k<=0.1` (science band):
`0.0002` vs CIC-1024's `0.0108` -- a **54x improvement**. `max(1-r)` at `k<=1.0` is ALSO better
(`0.0131` vs CIC-1024's `0.0237`) -- phase, not just amplitude, improves too (this project's own
standing rule: P improving while r degrades would have been a red flag; here BOTH improve
together, confirming genuine noise removal, not an incidental smoothing that happens to help one
statistic). Figures: `results/p_suite/tessellation_g2_decisive.png` (the single headline
comparison) and `results/p_suite/tessellation_g2_pk_ratio.png` (the full `(res_pm, n_q)` grid).

**A genuinely counter-intuitive sub-finding, checked directly rather than assumed away: MORE
quadrature points (`n_q=4,8`) are consistently WORSE than the simplest one (`n_q=1`, centroid-
only) at `res_pm>=512`.** At `res_pm=512`: `n_q=1` gives `0.0044`; `n_q=4` gives `0.0241`; `n_q=8`
gives `0.0249` -- a real, reproducible, non-monotonic trend, not noise (same ordering holds at
768 and 1024 too). Plausible mechanism, consistent with the brief's own T.3 "honest limitation"
about fixed quadrature under-sampling stretched tets: finer quadrature samples a stretched,
post-caustic tet's OWN internal structure more faithfully, which means it ALSO more faithfully
reproduces whatever noise/aliasing is present in that tet's own (already only approximately
correct, since it comes from a discrete particle simulation) shape -- the n_q=1 centroid
approximation acts as an incidental additional smoothing that happens to suppress this specific
noise source. Not fully explained, but directly measured and robust across 3 resolutions, so
adopted as an empirical finding rather than dismissed: **`n_q=1` (the CHEAPEST option) is also
the MOST ACCURATE one in this measurement, at production-relevant resolutions.**

**`res_pm=256` (well below the native particle resolution) does NOT beat the baseline at
`k<=1.0`** (`0.27-0.31`, worse than CIC-1024's `0.1324`) -- but remains excellent through
`k<=0.5` (`0.009-0.011`, still far better than CIC would be at any comparably coarse resolution).
This is a genuine, expected resolution floor, not a contradiction: shot noise is not the ONLY
thing a coarse mesh loses -- at `res_pm=256`, the mesh itself can no longer resolve `k>~0.5-0.8`
structure regardless of how the SOURCE density is computed. Tessellation fixes the shot-noise
problem, not the fundamental mesh-Nyquist one.

**A real methodological mistake made and caught during this exact measurement, per this
project's own standing rule against comparing different-resolution fields on a shared mesh**:
the first attempt at the `res_pm=1024` comparison crashed with a shape-mismatch error from
comparing a `(1024,1024,513)` rfft array directly against a `(512,512,257)` ground-truth array --
exactly the mistake the standing rule exists to prevent. Fixed properly (not by silently cropping
or reshaping): downsample whichever side is finer via `fourier_downsample` (exact, lossless,
already-validated elsewhere in this project) before comparing, generalized to handle BOTH
directions (tessellation finer than the particle grid, as at 768/1024; or coarser, as at 256,
where the GROUND TRUTH is downsampled instead, since a coarser field's missing high-k content
cannot be losslessly recovered by any comparison-time operation).

### Decision point: PRODUCTION SHOULD MOVE TO `res_pm=512` WITH TESSELLATION (`n_q=1`)

Per the brief's own explicit decision rule ("If G2 shows (512, tessellation) >= (1024, CIC): move
production to res_pm=512, and with F.3 the run is ~12-20s. Target met, and neither Chebyshev nor
temporal blocking is needed.") -- G2's own result clears this bar by roughly 30x, not marginally.
**Recommendation: adopt `res_pm=512`, tessellation deposit with `n_q=1`, as the new production
default for the source term**, pending T10's own full DYNAMICAL validation (this Phase-0 result
tests depositing the TRUE z=0 positions directly -- it does not yet test using tessellation to
source gravity DURING the run, which is what actually matters and what a real production switch
requires; see the next section for that work).

## T10: the dynamical validation -- a MAJOR REVERSAL, and the real headline finding of this investigation

**This recommendation is RETRACTED by the result below.** Wired `tessellation_deposit` into the
REAL per-step density source of the production driver (`tessellation_dynamics.
run_no_split_lowmem_fp32safe_tessellation`, mirroring `run_no_split_lowmem_fp32safe` exactly per
T.1's own scoping decision -- ONLY the density source changes, the elliptic solve stays on the
uniform mesh, unchanged) and ran the REAL, full 16-step dynamics at the G2-recommended config
(`res_pm=512`, `n_q=1`).

**A real implementation bug found first, en route:** the dynamics driver initially ran at `577.7s`
(vs the `res_pm=512` CIC baseline's own `72.2s`) -- an 8x slowdown, using `batch_size=n_part//8`
unconditionally. This was a real bug: `quijote_meshres_sweep_run.py`'s own established convention
batches ONLY when `res_pm > RES_PARTICLE` (the mesh is bigger than the particle grid); at
`res_pm=512=RES_PARTICLE`, CIC itself runs UNBATCHED. Using `<=` instead of `<` for "don't batch"
(matching the CIC convention exactly, fixed in `tessellation_phase0.py` too) cut the dynamics time
to `396.8s` -- a real `1.46x` speedup from fixing the bug alone, and (importantly) still a genuine
`~1.5x` WIN over the CIC-1024 baseline's `591.6s` in pure wall-clock terms.

**But the ACCURACY result, at this corrected, bug-fixed config, is a decisive, large REVERSAL of
G2's own Phase-0 finding:**

| | `k<=0.1` | `k<=0.3` | `k<=0.5` | `k<=1.0` | `k<=Nyq` |
|---|---|---|---|---|---|
| CIC baseline, res_pm=1024 | max\|P_ratio-1\|=0.0108 | 0.0173 | 0.0411 | 0.1324 | 0.2973 |
| **TESSELLATION DYNAMICS**, res_pm=512, n_q=1 | **0.0246** | **0.1627** | **0.2992** | **0.5206** | **0.7066** |

**Worse than the CIC baseline at EVERY band, by a wide margin -- including the science band
(`k<=0.1`), where G2's own static test showed a 54x improvement.** `mean(P_ratio)` falls
smoothly and monotonically with k (`0.99 -> 0.93 -> 0.86 -> 0.72 -> 0.59`) -- a real, coherent,
systematic power DEFICIT, not scatter. `n_q=4` gives an almost identical result (`0.4968` at
`k<=1.0`) -- ruling out "n_q=1's quadrature is too crude" as the explanation; more quadrature
points do not fix this.

**Mechanism, isolated directly (not assumed): the divergence is present almost IMMEDIATELY, not
just a late-stage chaotic runaway.** Ran BOTH drivers for only `N_P=2` BullFrog steps from the
identical IC and directly cross-correlated the two resulting density fields (not against ground
truth -- against EACH OTHER, isolating the tessellation-vs-CIC difference alone): `mean(P_ratio)`
at `k<=1.0` is already `0.9173` (an `~8%` deficit after just 2 of 16 steps), growing to `0.872` by
Nyquist, while `r(k)` stays high (`max(1-r)=0.0154` at `k<=1.0`) -- phase is still well-preserved
this early, but a real, COHERENT amplitude bias is already present. This rules out "ordinary
N-body chaos amplifying a tiny per-step difference over many steps" as the (sole) explanation --
that mechanism produces LARGE differences only after many steps' worth of amplification, not an
immediate, smooth, monotonic-in-k deficit after just 2.

**Mechanism CONFIRMED directly, not left as a hypothesis: a clean, dynamics-free test isolates
the effect completely.** Deposited the IDENTICAL early-time (`a_ini`, `D_i=0.0099` -- barely
displaced from the regular Lagrangian grid) positions via CIC and via tessellation (`n_q=1`),
independently, with NO dynamics involved at all -- just two different mass-assignment kernels
applied once to the same near-regular configuration, each deconvolved the SAME way
(`deconvolve_full(...,worder=2)`, this project's own standard CIC-window correction) before
comparing:

| | `k<=0.1` | `k<=0.3` | `k<=0.5` | `k<=1.0` | `k<=Nyq` |
|---|---|---|---|---|---|
| mean(P_ratio), tessellation/CIC | 0.9971 | 0.9738 | 0.9261 | 0.7427 | 0.5240 |

`std(delta)`: CIC `0.0332`, tessellation `0.0187` -- **tessellation's own raw density fluctuation
amplitude is already suppressed to barely more than HALF of CIC's, at a configuration where
displacements are tiny and nothing nonlinear has happened yet.** This is not a dynamics or chaos
effect at all -- it is a pure MASS-ASSIGNMENT KERNEL property: tessellation spreads each unit of
mass over an extended tetrahedral volume (vertices up to `sqrt(3)*dx_part` apart), a wider
effective real-space kernel than CIC's compact point-mass spread, which by the usual real-space/
k-space width tradeoff gives tessellation a NARROWER, faster-decaying transfer function -- i.e. a
STRONGER implicit high-k suppression than CIC's own `worder=2` window, uncorrected by
`deconvolve_full`'s own CIC-specific `1/sinc(k dx/2)^2` formula (which assumes and corrects for
CIC's window, not tessellation's).

**This also explains why G2's own STATIC result looked so good despite this mismatch: G2 compares
DECONVOLVED tessellation density (using this SAME CIC-formula deconvolution) against the real,
DECONVOLVED ground truth, both built from the FINAL, already fully-evolved, highly-deformed z=0
positions -- a very different regime from the near-regular EARLY-time configuration this window-
function test uses.** At z=0, individual tets are wildly non-uniform (elongated near voids,
compressed near caustics, per G1's own `31%` inverted-by-count finding) -- some averaging or
compensating effect specific to that highly nonlinear ensemble apparently brings tessellation's
own (CIC-formula-)deconvolved power back close to the truth, even though the SAME deconvolution
formula measurably fails to do so at the near-regular early-time configuration the dynamics
actually needs to get right at EVERY step, not just the last one. **This is the root cause**: G2
validated a post-hoc ANALYSIS use case (deposit the known-good final positions once, correct with
a formula empirically found to work well at THAT specific, highly-evolved configuration); T10
needed a DYNAMICAL SOURCE use case (deposit intermediate, often near-regular, configurations
correctly at every step) -- and the SAME deconvolution formula that happens to work for the former
does not transfer to the latter, because tessellation's own window function does not equal CIC's
at every stage of the simulation, only (apparently, empirically) close to it at the fully-evolved
end state.

**Follow-up, same investigation, next session: the concrete window-correction fix WAS built and
run end-to-end -- a real, substantial PARTIAL win, not a full recovery.** Measured the window
mismatch profile directly (`investigations/tessellation_window_correction.py`, a 256-point
`P_ratio(k)` table from the SAME dynamics-free early-time CIC-vs-tessellation deposit comparison
above), then applied `delta_corrected_k = delta_k / sqrt(ratio(|k|))` as a k-space filter to
`delta_actual` inside the dynamics loop, before every call to `field_subcycle` (and to the initial
density at `a_ini`) -- wired into `tessellation_dynamics.run_no_split_lowmem_fp32safe_tessellation`
via a new `window_correction` parameter (default `None`, fully backward compatible). Two real,
non-obvious memory bugs were found and fixed BEFORE this could run at all (both pure hygiene fixes,
verified against the full T1-T7 gate suite before and after, zero change to any computed value):
`tessellation_deposit`'s own 6-tet loop was holding all of a tet's vertex/edge-vector/volume
temporaries (~9 full-mesh arrays) simultaneously alive through to the following tet's own
allocations, relying on JAX's async dispatch + Python refcounting to free them "eventually" --
sufficient at the smaller scales every earlier test in this session used, but not at
`res_particle=512`'s real memory pressure once combined with everything else a live dynamics loop
needs resident; fixed with explicit `del` + `jax.block_until_ready` + `gc.collect()` at the two
points (right before the per-quadrature-point scatter call, and at the end of each tet) where the
peak actually occurred, reproducibly diagnosed by watching the crash site move deeper into the
computation (first the initial `jnp.roll`, then DISCO-DJ's own internal scatter scan) as each fix
was applied.

**Result, full 16-step dynamics at `res_pm=512, n_q=1`, window-correction ON, vs the real Quijote
ground truth (`max|P_ratio-1|`):**

| band | CIC baseline (res_pm=1024) | TESS, no correction | **TESS + window correction** |
|---|---|---|---|
| k<=0.1 | 0.0108 | 0.0246 | **0.0164** (33% better than uncorrected) |
| k<=0.3 | 0.0173 | 0.1627 | **0.1008** (38% better) |
| k<=0.5 | 0.0411 | 0.2992 | **0.1918** (36% better) |
| k<=1.0 | 0.1324 | 0.5206 | **0.3710** (29% better) |
| k<=Nyq | 0.2973 | 0.7066 | **0.5648** (20% better) |

**A real, substantial recovery (~20-38% at every band, largest in the middle of the range) that
directly confirms the window-function mismatch diagnosis -- but NOT a full recovery, and NOT
enough to beat the CIC-1024 baseline at any band** (still `1.5x`-`5.8x` worse than CIC-1024,
worst in relative terms at `k<=0.3`). `mean(P_ratio)` stays smoothly below 1 at every band (`0.99
-> 0.96 -> 0.91 -> 0.81 -> 0.71` from `k<=0.1` to `k<=Nyq`) -- a real, coherent, still-not-fully-
corrected amplitude deficit, not scatter, `max(1-r)` also small and growing smoothly with k
(`3.3e-4` at `k<=0.1` to `0.239` at `k<=Nyq`), consistent with the window mismatch being real but
only PARTIALLY captured by a single, fixed correction profile calibrated once at the near-regular
`a_ini` configuration. This matches the concern flagged before running this: tessellation's own
effective window function is not a fixed property of the mass-assignment scheme alone, but depends
on how deformed the tets currently are, so a correction calibrated at one (early, near-regular)
configuration cannot fully correct the window mismatch at every later (increasingly deformed)
configuration the dynamics actually passes through. **Verdict, unchanged in substance from the
plain (uncorrected) result: even with this concrete, verified fix applied, tessellation-sourced
dynamics at `res_pm=512` does not beat the CIC-1024 baseline at any k band -- the window-function
mismatch is real, partially fixable with a cheap fixed correction, but not fully fixable without a
genuinely configuration-dependent (or fully self-consistent, re-derived-from-the-instantaneous-tet-
shape) correction, which is a materially larger undertaking than this session's scope.** The
extra per-step FFT cost this correction adds (one forward+inverse FFT per `delta_actual`, on top
of tessellation's own deposit cost) was not separately timed -- moot, since the accuracy case for
adopting tessellation at `res_pm=512` still does not clear the bar even with it.

New files: `investigations/tessellation_window_correction.py`,
`investigations/tessellation_dynamics_windowcorr.py`. Modified:
`investigations/tessellation_deposit.py` (the two memory-hygiene fixes, no computed-value change,
re-verified against the full T1-T7 gate suite both before and after).

**Verdict, stated as plainly as the brief's own falsification criterion asks for:** Track T's
static premise (a CIC mesh at fixed resolution is shot-noise-limited, and tessellation removes
most of that noise) is validated beyond doubt by G2. But the PRACTICAL, DYNAMICAL consequence the
brief hoped for (`res_pm=512` tessellation-sourced dynamics matching or beating `res_pm=1024` CIC)
is FALSE, decisively, and for reasons that a static Phase-0 proxy could not have caught -- exactly
the kind of gap this project's own Stencil-PM investigation (`STENCIL_RESULTS.md`) already learned
the hard way once this session, in a different but structurally similar way ("a static/isolated
accuracy result does not, by itself, validate a dynamical use"). **Do NOT adopt tessellation as
the production density source at this time.** The genuinely validated, standing recommendation
remains this project's own established mesh-resolution floor (`RES_PM=768-1024`), unchanged by
this investigation. Tessellation's own STATIC accuracy advantage (G2) remains real and may be
valuable for a future POST-HOC analysis/observable-estimation use case (e.g. a lightcone's own
final density-field rendering, where shot noise genuinely does hurt and no dynamics are involved)
-- but not as a drop-in replacement for the CIC deposit inside the gravity solve itself, absent
further work on the window-function mismatch hypothesis above.

## Track F: status at session end

F.2 is done (see above): the brief's own inherited `99.7%` field_subcycle-share assumption at
`res_pm=1024` is corrected to `~76%`; a real, free `1.55x` end-to-end speedup (`subcycle_unroll=8`,
`591.6s -> 381.8s`) is available but carries a real, k-dependent accuracy cost (acceptable for
`k<=0.1`-only work, not for anything quoting accuracy to `k<=1.0`) and is NOT adopted as a silent
default -- exposed as an explicit `subcycle_unroll` parameter instead. **F.3 (kernel fusion, (a)
single-expression body / (b) Pallas-Triton tiled stencil) and F.3(c) (temporal blocking), F.5
(Chebyshev tau scheduling, predictor re-measurement) were NOT attempted this session** -- Track T
absorbed the remaining session time once its own T10 reversal demanded a full mechanism chase
(the early-divergence test, the window-function isolation test) rather than being left as an
unexplained anomaly. Per the brief's own ordering ("F.3(a)/(b) -- fusion. Expect 592s -> ~200-245s"
is the next concrete step for a future session), F.3 remains the most promising, not-yet-touched
lever for this project's own `~1 minute` target, now that Track T's own shortcut is closed off.

## Session summary

**Bottom line**: Track T's STATIC premise (shot noise limits the CIC mesh-resolution plateau) is
validated decisively (G2: `30x` improvement at `res_pm=512`, `8x` fewer mesh cells) -- but the
DYNAMICAL implementation the brief actually wanted (tessellation sourcing gravity throughout a
real BullFrog run) fails just as decisively, for a root cause now fully isolated and confirmed
(not just hypothesized): tessellation's own raw mass-assignment kernel has a wider effective
real-space support than CIC's, giving it a stronger implicit high-k suppression that only
happens to be corrected by this project's existing (CIC-specific) deconvolution formula at the
highly-deformed, fully-evolved FINAL configuration G2 tested -- not at the near-regular
intermediate configurations the dynamics needs correct at every step. Track F's own F.2
diagnostic corrected two of the brief's own inherited assumptions and delivered one real, free
(if accuracy-scoped) speedup; F.3 itself remains undone.

**New files this session** (all `investigations/`-level; no `hyppm/` files touched, per this
project's own "don't touch core code until the gate ladder passes" convention -- Track T's own
T10 reversal means that ladder was never reached for tessellation):
`tessellation_deposit.py` (T.3 construction), `tessellation_gates.py` (T1-T7),
`tessellation_phase0.py` (G1, G2), `tessellation_g2_plot.py`, `tessellation_dynamics.py` (T10 --
tessellation wired into the real per-step source). Modified:
`abacus_realphase_wholebox_vs_abacus_res768.py` (added `subcycle_unroll` parameter, default `1`,
byte-for-byte backward compatible).

**Figures**: `results/p_suite/tessellation_g2_pk_ratio.png` (the full `(res_pm,n_q)` grid),
`results/p_suite/tessellation_g2_decisive.png` (the single best-config headline comparison,
STATIC test only -- superseded in practical relevance, though not in correctness, by the T10
dynamical reversal above).

## Session 2 -- continuing per explicit user instruction to keep testing variants and follow the brief's remaining outlined experiments

### F.3(a) -- single-expression substep body (pad-once + slice, vs 6x `jnp.roll`): a clean, decisive NEGATIVE, and it explains why F.3(b)/(c) are not worth building either

`investigations/f3_single_expr_fusion.py`. Replaced `operators.apply_laplacian`'s six independent
`jnp.roll` calls (each its own `concatenate` per F.1's own HLO inspection) with ONE
`jnp.pad(phi, 1, mode="wrap")` followed by six static slices, keeping the exact same summation
order as the original (`-6*phi` then axis-by-axis `(+1)+(-1)` pairs, left to right) so floating-
point reassociation doesn't masquerade as a correctness bug.

**F1/F2 gates (single substep, the brief's own literal wording) PASS cleanly, once measured
correctly.** A first attempt at F1 (res_pm=192, float64) reported `4.9-5.8e-15` against the
brief's own `<1e-15` bar -- FAIL, but for an uninteresting reason: chaining `m=20` substeps lets
per-step reassociation roundoff accumulate through the leapfrog recursion, which the brief's own
"the current substep" wording (singular) does not ask for. At the literal single substep (`m=1`):
`res_pm=192, float64: 3.674e-16` (PASS); `res_pm=1024, float32: 6.956e-07` (PASS, under the `1e-6`
bar). A second, real memory lesson on the way to a clean F2 measurement: computing the baseline
and fused variants as two SEPARATE JIT calls and diffing the returned arrays in Python OOM'd at
res_pm=1024 (four live 4GiB result arrays + each variant's own compile-time working set exceeded
40GB, fully isolated in a fresh process) -- fixed by fusing the whole comparison (both variants
plus the scalar reduction) into ONE jitted function, so XLA can free each branch's intermediates
before the final reduction instead of the caller holding every intermediate at once.

**Benchmark verdict: the pad-based rewrite is SLOWER at res_pm=512, and outright infeasible
(OOMs a 40GB GPU) for a realistic scan length at res_pm=1024 -- while the baseline's own
already-promoted `unroll=8` lever is separately found to already sit at 89.9% of the roofline,
leaving almost nothing for F.3 to capture.**

| res_pm | unroll | baseline ms/substep | fused ms/substep | fused/baseline |
|---|---|---|---|---|
| 512 | 1 | 3.138 | 4.323 | 0.726x (slower) |
| 512 | 8 | 1.615 | 2.838 | 0.569x (slower) |
| 1024 | 1 | 26.110 (47.1% roofline) | OOM (m=200 scan) | -- |
| 1024 | 8 | 13.689 (**89.9% roofline**) | OOM (m=200 scan) | -- |

At res_pm=512 the fused version is measurably slower at BOTH unroll settings, not a wash. At
res_pm=1024 it is worse than slower: the padded `(1026,1026,1026)` buffer, unrolled across a
200-substep scan, needs more scratch than `jax.lax.scan`'s own rematerialization can recover
(XLA's own log: "reduced to 20.02GiB... down from 20.02GiB originally", i.e. zero rematerialization
headroom found) -- it never completes the benchmark at all, on a GPU where the roll-based baseline
runs comfortably. **Mechanism, by contrast with the roll-based version**: `jnp.roll`'s
`concatenate` lowering apparently lets XLA schedule and free per-axis temporaries incrementally
inside the scan body; one large `pad` fundamentally materializes a bigger buffer up front every
substep, with no compensating benefit since the actual arithmetic (six slices, six adds) is
essentially the same either way. This is the same class of outcome this project has already hit
twice before for stencil rewrites (CLAUDE.md, twenty-seventh session: a `conv_general_dilated`
rewrite 3.2x slower, a `jnp.pad` rewrite "statistically identical" for the Laplacian ALONE outside
a scan; and a hand-written Pallas-Triton fused stencil+leapfrog kernel that "NEVER beats the plain
hoisted `jnp.roll`-based scan, at ANY block_n or ANY of this project's 3 resolutions") -- this
session's own pad-based attempt is a third, independent confirmation of the same conclusion, now
also inside the literal production scan shape.

**Consequence for F.3(b)/(c) and F.5's Chebyshev item, stated plainly: not pursued further this
session, and not recommended as a good use of a future session's time either.** `unroll=8`
(zero-risk scheduling, no computed-value change once the pre-existing float32 accuracy caveat from
Session 1's F.2 write-up is accounted for) already reaches 89.9% of the brief's own quoted 12.3ms
roofline at res_pm=1024 -- up from `unroll=1`'s 47.1%. That leaves at most a ~1.11x ceiling for
ANY further fusion work (12.3/13.689), and this project's own Pallas-Triton attempt already failed
to find that at three OTHER resolutions with a much more sophisticated hand-written kernel than
this session's pad rewrite. F.3(b) (Pallas/Triton tiled stencil) and F.3(c) (temporal blocking)
are not attempted fresh here on the strength of this combined evidence, not left untested by
oversight -- the realistic remaining win at production resolution is under 11%, and the one
lever known to plausibly deliver more (temporal blocking, F.3(c)) needs the `lax.scan` carry
restructuring the brief itself flags as the hardest item on the list, for a ceiling this small.
**Recommendation: adopt `unroll=8` as explicit, opt-in production configuration for wall-clock-
sensitive work that can tolerate Session 1's own documented `k`-dependent float32 accuracy cost;
do not build F.3(b)/(c).**

New file: `investigations/f3_single_expr_fusion.py`. No `hyppm/` changes.

### F.5 -- growth-scaled predictor budget_frac sweep at production resolution: does NOT transfer for plain recycling, but the predictor itself is a genuine, substantial win where it matters most

`investigations/f5_budget_frac_respm1024.py`. The brief's own question: `track_a_warm_start_
predictor.py` measured a "2x pass-budget reduction" at the small fiducial config
(`RES_PARTICLE=256, res_pm=192, N_P=6`) -- "do not assume it transfers; the residual spectrum
differs." Re-measured at the REAL production particle count (`RES_PARTICLE=512`, real Quijote
IC), truncating `m_n` by `budget_frac` (deta held fixed at the CFL-safe value, never inflated) and
comparing against the ALREADY-CACHED, already-validated full-budget result
(`quijote_meshres_sweep/delta_meshres{res_pm}.npy`) via k-resolved `P_ratio`/`r(k)` -- a
self-referential check (full CFL budget vs itself truncated) rather than an independent
matched-operator solve, at zero extra reference-build cost.

**A real, reproducible memory wall blocked the literal `res_pm=1024` request -- root-caused, not
just observed, and the sweep was run at `res_pm=768` instead (still well past the small fiducial
scale, and `delta_meshres768.npy` was equally already cached/validated to reuse).** Traced by
reading DISCO-DJ's own source: `discodj.core.grids.get_fourier_grid` calls `jnp.meshgrid(*k_vecs,
indexing='ij')` UNCONDITIONALLY to compute `k_sq`, before the `sparse_k_vecs` flag is ever applied
to what gets RETURNED -- so a full dense `(1024,1024,513)` mesh (three of them, squared, concate-
nated, summed) is built internally regardless of that flag, needing several GiB of fp32
temporaries on top of whatever else is resident at that point in `run_no_split_lowmem_fp32safe`
(this is the SAME call that built the already-cached `res_pm=1024` reference successfully before,
so headroom on this specific interactive allocation is evidently right at the edge for that
resolution -- not a bug introduced this session, but a real, now-documented structural DISCO-DJ
cost worth knowing about for any future res_pm=1024 work on a similarly-shared node).

**Result, `res_pm=768`, `max|P_ratio-1|` (`max(1-r)` alongside):**

| `budget_frac` | growth-scaled | passes | dyn. time | k<=0.1 `max\|Pdev\|` | k<=0.1 `max(1-r)` | k<=Nyq `max\|Pdev\|` | k<=Nyq `max(1-r)` |
|---|---|---|---|---|---|---|---|
| 0.5 | No (recycling only) | 6460 | 164.0s | 3.15% | 4.18e-4 | 3.15% | 1.12e-2 |
| **0.5** | **Yes** | 6460 | 171.2s | **0.73%** | **3.89e-5** | **0.90%** | **1.68e-3** |
| 0.2 | No | 2584 | 129.1s | 32.2% | 9.69e-3 | 32.2% | 3.61e-1 |
| 0.2 | Yes | 2584 | 130.2s | 29.9% | 1.97e-3 | 29.9% | 2.72e-1 |
| 0.1 | No | 1293 | 113.5s | 79.3% | 2.88e-2 | 79.3% | 9.20e-1 |
| 0.1 | Yes | 1293 | 114.9s | 94.8% | 1.34e-2 | 94.8% | 8.43e-1 |

**Plain recycling's own "2x budget cut is fine" result does NOT transfer to production
resolution -- confirmed, not just flagged as a caveat.** Even at `budget_frac=0.5` (half the
CFL-required passes), recycling-only ALREADY exceeds a 1% accuracy bar at every band (`3.15%` at
`k<=0.1`), and the degradation below that is sharp, not graceful: `0.2` is `32%` off, `0.1` is
essentially broken (`79%`, `1-r` approaching `1` at the full range -- phase is largely lost, not
just amplitude). This is a materially steeper falloff than the res_pm=192 fiducial config's own
"`budget_frac=0.5` clears Gate E4's bar" finding -- exactly what the brief warned might happen
("the residual spectrum differs"), now measured rather than assumed.

**But the growth-scaled predictor (H-13) is NOT merely "still helpful" at this scale -- it is
what makes the SAME 2x budget cut viable at all, turning a 4x-over-tolerance result into a
comfortably-under-tolerance one.** At the identical `budget_frac=0.5`, enabling the predictor
cuts `max|Pdev|` at `k<=0.1` from `3.15%` to `0.73%` (`4.3x` better) and `max(1-r)` from `4.18e-4`
to `3.89e-5` (`10.7x` better) -- for a wall-clock cost that is, within measurement noise, IDENTICAL
(`164.0s` vs `171.2s`, both computing the SAME `6460` passes; the predictor is two scalar
multiplies on already-resident arrays per step, not a new cost center). **This is a genuine,
free, adoptable win at production scale, not just a small-config curiosity -- recommended as the
default alongside any future substep-budget truncation at this resolution or larger.** Consistent
with (not contradicting) `driver.py`'s own docstring, which already documents this predictor as
"the RECOMMENDED setting for new work" from the small-scale result; this session adds the
production-scale confirmation that recommendation was missing.

**Follow-up, same session: the predictor's own benefit is NOT uniform across `budget_frac` --
measured directly by running both `growth_scaled` settings at `0.2` and `0.1` too, completing the
full grid.** The clean win at `0.5` does NOT simply repeat at more aggressive truncation, and the
two accuracy metrics (`P_ratio`, `r(k)`) move in OPPOSITE directions as truncation gets more
severe -- exactly the kind of divergence this project's own standing rule (report `P` and `r`
together, never just the better-looking one) exists to catch:

- **`budget_frac=0.2`**: the predictor helps BOTH metrics, but only modestly for amplitude
  (`max|Pdev|` `32.2%->29.9%`, a small relative gain) while phase improves substantially
  (`max(1-r)` `9.69e-3->1.97e-3`, `4.9x`) -- a partial, phase-dominated win, not the clean sweep
  `0.5` showed.
- **`budget_frac=0.1`**: the predictor makes AMPLITUDE measurably WORSE (`max|Pdev|`
  `79.3%->94.8%`) while still improving PHASE (`max(1-r)` `2.88e-2->1.34e-2`, `2.1x` better) -- a
  genuine reversal on the metric that matters most for a P(k)-based science case, not just noise
  (both numbers are large, well above any plausible measurement floor at this bin count).

**Mechanism, not yet isolated, but the shape is informative**: the predictor's own rescale
(`phi *= D(a_n)/D(a_prev)`) corrects exactly the LINEAR-growth component of the inter-step change,
leaving only the nonlinear residual for the truncated substep budget to relax away. At `0.5`,
there are still enough passes left for that residual to relax properly, so removing the linear
part is a clean, almost-free win. At `0.1`, there are apparently too few passes left even for the
now-SMALLER nonlinear residual to relax fully within the field solver's own CFL-bound rate -- and
the predictor's own rescale, applied every step regardless of whether the field has time to
respond to it, may be actively adding a coherent amplitude error of its own at this budget rather
than simply "not helping." This is consistent with (not a repeat of) `driver.py`'s own
already-documented small-scale finding that `1-r` can cross over and become worse than plain
recycling at `budget_frac<=0.1` -- same qualitative message (the predictor is not a free lunch at
the most aggressive truncation), but the SPECIFIC metric that degrades is different at this
production scale (there: phase; here: amplitude) -- a genuinely new, resolution-dependent nuance,
not simply reproducing the earlier small-scale caveat.

**Practical recommendation, refined**: the growth-scaled predictor is a clear, adopt-by-default win
at MODEST truncation (`budget_frac>=0.5` here) -- a real, ~free, multi-x improvement on both
metrics. At AGGRESSIVE truncation (`budget_frac<=0.2`), it is a genuine trade (phase for
amplitude, or a small mixed gain), not a clean win -- worth measuring case-by-case rather than
applying by default once truncation gets this severe.

New file: `investigations/f5_budget_frac_respm1024.py` (the `RES_PM=768` scoping note is recorded
in the file's own header, not a silent rename). No `hyppm/` changes.

## Session 2 summary

**Three outlined experiments completed this session, one real memory-engineering lesson learned
and reused across all three:**

1. **F.3(a) (single-expression substep fusion)**: a clean, decisive NEGATIVE. The pad-based
   rewrite is slower than the existing `jnp.roll`-based stencil at every resolution tested, and
   infeasible (OOMs) at production resolution for a realistic scan length. Combined with the
   already-promoted `unroll=8` lever reaching 89.9% of the theoretical memory-bandwidth roofline,
   there is under 11% headroom left for ANY further fusion work -- F.3(b) (Pallas/Triton) and
   F.3(c) (temporal blocking) are not recommended for a future session either, on the strength of
   this measurement plus this project's own prior, independent Pallas-Triton negative result at
   three other resolutions.
2. **T10 window-correction follow-up**: a real, substantial, but PARTIAL fix. Directly measuring
   and correcting tessellation's own window-function mismatch recovers 20-38% of the accuracy T10
   lost relative to plain (uncorrected) tessellation dynamics, at every k-band -- but still falls
   short of the CIC-1024 baseline everywhere, confirming the window-mismatch diagnosis while
   showing a single FIXED correction profile (calibrated once, at the near-regular early-time
   configuration) cannot fully correct a mismatch that itself changes shape as the sheet deforms
   over the run. Track T's own verdict from Session 1 stands: do not adopt tessellation as the
   production density source.
3. **F.5 (growth-scaled predictor at production resolution)**: the clearest POSITIVE, directly
   adoptable result this session, WITH a real nuance the full grid (not just one point) revealed.
   Plain recycling's own budget-truncation tolerance does NOT transfer from the small fiducial
   config to `res_pm=768` (even `budget_frac=0.5` already exceeds a 1% bar, and `0.2`/`0.1`
   degrade sharply, not gracefully). The growth-scaled predictor turns `budget_frac=0.5` from `3x`
   over tolerance into comfortably under it on BOTH `P_ratio` and `r(k)`, at no measurable extra
   cost -- a clean, adopt-by-default win at this truncation level. But at `budget_frac<=0.2` the
   predictor's own benefit splits: phase (`r(k)`) keeps improving at every truncation tested, while
   amplitude (`P_ratio`) improvement shrinks and actually REVERSES (gets worse) by `budget_frac=
   0.1`. Recommended as a standing default specifically at `budget_frac>=0.5`; at more aggressive
   truncation, measure case-by-case rather than assuming the predictor helps.

**The recurring engineering lesson, found independently at three different points this session
(tessellation's own 6-tet deposit loop, the F.3 fusion benchmark harness, and DISCO-DJ's own
`get_fourier_grid`) and now worth stating once, generally: at `res_particle>=512`/`res_pm>=768`
scale, a computation's OWN async-dispatch + Python-refcounting-based memory release is not
reliable enough to trust by default -- explicit `del` + `jax.block_until_ready` + `gc.collect()`
at the actual peak-usage boundary (not just "somewhere before the next big allocation") is
sometimes the difference between a clean run and a reproducible OOM on an otherwise-idle 40GB
GPU, and isolating each independent configuration into its OWN fresh subprocess (never chaining
multiple heavy configs in one long-lived process) avoids a second, independent class of the same
symptom.** Two of the two tessellation memory bugs found this session were fixed this way, are
pure hygiene changes (zero effect on any computed value, re-verified against the full T1-T7 gate
suite both before and after each fix), and are now load-bearing for any future tessellation work
at this scale.

**New files this session**: `investigations/f3_single_expr_fusion.py`,
`investigations/tessellation_window_correction.py`,
`investigations/tessellation_dynamics_windowcorr.py`, `investigations/f5_budget_frac_respm1024.py`.
**Modified**: `investigations/tessellation_deposit.py` (two memory-hygiene fixes, no `hyppm/`
files touched this session either).
