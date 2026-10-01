> **Status note (2026-10-01 docs consolidation):** Secs 1-5 (discrete N_s rungs) are superseded by sec 9; Gauss-Hermite deposit retired in sec 11. Secs 7-11 (continuous homotopy, band slaved to s) are the reference recipe.

# Results: `DESIGN_ladder_and_painting.md` Part I (step/RES ladder) + Part II sec 6 (velocity deposit)

Goal, set by the user: **the same target as `heft_map_latetime_movie.py` -- recover the z=0
late-time field on a 250 Mpc/h, RES=128 segment and animate it, truth and fit at full resolution
with no smoothing -- but using the design's method instead of the `k_max` ladder at fixed
resolution.**

Everything here is `investigations/`-level, NOT `hyppm/`, per sec 0.1's explicit merge gate
("neither part should be merged to the production path ahead of the `S_theta` measurement").
Module split follows sec 10's layout, different root.

**Bottom line, stated first.** The method runs end to end and the animation exists. On the
design's own cost metric the resolution ladder is a clear win (**0.235x** the direct solve's
cost-weighted forward-model evaluations, against a `< 0.5x` bar). On the thing the exercise is
actually for -- recovering the field -- **it loses to a direct solve in every k shell**, and it
introduces a visible Gibbs artefact that a direct solve does not have. Both problems are traced
to measurements, not impressions: Gate L3's physical arm fails, and the ringing scale tracks the
likelihood taper's band edge. A step-count-only ladder avoids the ringing entirely but costs
`0.749x` (fails the bar) and does not recover more.

---

## 1. What the gates said before the run

Run in the design's own order (sec 11). Three of five pass; the two failures are informative.

### Gate L3.1 -- prolongation, unit level: **PASS** (`ladder_gate_l3_unit.py`)

Round-trip on retained modes `0.0` exactly; `|x|^2` preserved to `0.0`; the coarse Nyquist planes
(2032 entries, all nonzero in the coarse field) are dropped, not embedded; the prolonged field is
a valid rfft of a real field (`3.0e-16`) and reproduces the coarse field's retained content
(`4.8e-16`).

**One convention bug found, and it is a real one.** sec 3.2 states the invariant two ways -- "`|s_fine|^2`
equals `|s_coarse|^2` mode-for-mode" and "scale by `(N_f/N_c)^3` if the FFT convention is
unnormalized". Both are true, **of different variables**, and conflating them is the trap. In the
WHITENED variable prolongation is the exact identity (the two `res^3` factors cancel); in an
unnormalized rfft of a physical field the `(N_f/N_c)^3` is required. `ladder_prolong.py` carries
both as separate functions. Separately, the `k=0` mode is routed as an identity by
`heft_prior.x_hat_to_s_hat` at BOTH resolutions, so it alone does not pick up the physical
scaling -- leaving it free costs `2.1e-6` relative in this very test. `delta_L` has zero mean by
construction and `k=0` is excluded from the prior, so the ladder pins it. After pinning, `4.8e-16`.

**Cost of the design's own instruction, measured:** dropping the coarse Nyquist planes discards
**4.65%** of the coarse field's power (`sigma` 1.319 -> 1.296). Correct, and worth knowing.

### Gate G1 -- deposit kernel and quadrature: **PASS** (`paint_gate_g1.py`)

Max over (k-shell x mu-wedge) bins of `|sqrt(P_GH/P_exact) - 1|`, against the exact Fourier
Gaussian damping, bar `2.0e-3`:

| sigma/dx | n_q=3 | n_q=5 | n_q=7 | n_q=9 | n_q=11 |
|---|---|---|---|---|---|
| 0.5 | 3.1e-05 | 1.3e-04 | 1.7e-04 | 1.8e-04 | 1.8e-04 |
| 1.0 | 5.0e-04 | 1.0e-04 | 3.1e-05 | 9.8e-06 | 3.2e-05 |
| **1.5** | 5.6e-03 | **9.8e-06** | 1.2e-04 | 1.6e-04 | 1.5e-04 |
| 2.0 | 3.4e-02 | 4.1e-04 | 7.3e-05 | 3.3e-05 | 8.1e-05 |
| 4.0 | 5.2e+00 | 6.5e-01 | 2.8e-02 | 9.6e-04 | 2.0e-04 |

The production point is `sigma/dx = 1.54` (`sigma_v = 300` km/s at z=0 is 3.00 Mpc/h), where
`n_q = 5` suffices; the design's default `n_q = 7` was used, with margin. `n_q >= 9` is needed by
`sigma/dx = 4`. Mass is conserved to `0.0`-`2e-16` everywhere.

**Two statistics corrections, both in the test rather than the kernel** -- a first version of this
gate reported FAIL on both:
* the centroid must be measured **circularly**. GH nodes reach `sqrt(2) t_max sigma` = 29 Mpc/h at
  `sigma/dx=4`, so mass genuinely wraps in a periodic box, and a naive `sum(z rho)/sum(rho)` reads
  a wrapped particle as having moved `-L`. It reported a **constant 0.5 dx** shift at every `n_q`
  and every `sigma` -- the constancy is what gave it away as a grid-convention error (DISCO-DJ puts
  grid point `i` at `i*dx`, not at the cell centre).
* the design's bar is "< 0.2% in `P(k,mu)`", a BINNED power statistic. A per-mode
  `|GH_k - ref_k|/|ref_k|` is the ratio-before-aggregating error this project's standing rule
  forbids; it reported `1e-1` for a kernel whose binned error is `1e-6`.

**One documented deviation.** The centroid bar is specified as `< 1e-6 dx`; measured is `2e-5 dx`
(single particle) / `4e-5 dx` equivalent (binned coherent phase) -- two independent estimators
agreeing, so real. It is not kernel asymmetry: placing the particle exactly ON a grid node gives
`0.0` and at a half-cell `3.6e-15 dx`, at every `n_q`. The GH nodes are exactly symmetric; the TSC
deposit of the `+delta` and `-delta` images onto a grid that is not symmetric about a generic
particle position is not. **`1e-6 dx` is unreachable by any grid deposit at generic positions, at
any `n_q`** -- a property of mass assignment, not of this kernel. Operational bar set at `1e-3 dx`,
cleared by 2 orders of magnitude, and ~5 orders below the RSD displacements it could bias.

### Gates L1 and L2 -- **the step axis is empty in this architecture** (`ladder_gate_l1_l2.py`)

`N_s in {2,4,8,16}` at `N_g=128`, identical ICs, statistics on `delta_g^s` and on `v_par`.

| | 1-r (k<0.1) | \|dP\| (k<0.1) | sigma(v_par) | \|ratio-1\| |
|---|---|---|---|---|
| N_s=2 | 3.37e-05 | 9.40e-03 | 299.67 km/s | 1.80e-02 |
| N_s=4 | 3.28e-06 | 1.45e-03 | 297.24 km/s | **9.72e-03 <- N_s\*** |
| N_s=8 | 9.58e-07 | 1.59e-03 | 295.54 km/s | 3.93e-03 |
| N_s=16 | — | — | 294.38 km/s | 0 |

**L1 PASS, with the deliverable being a floor rather than a verdict.** The precondition sec 1.2
cares about -- the stepper reducing to 1LPT at low k -- holds *emphatically*: phase agreement is
`3.4e-05` even at `N_s=2`. It is the AMPLITUDE that sets the floor (`0.94%` at `N_s=2` against a
`0.5%` bar), so **the minimum L1-clean `N_s` is 4**. (An earlier version of this gate reported
FAIL by testing the smallest `N_s` in the sweep, which answers a different question.)

**L2 PASS: `N_s* = 4`**, with `1-r(delta_g^s; 4, 16) = 8.3e-04` below `k_max` (bar `1e-3`).

**These two numbers coincide, and that is the finding: the step axis has NO annealing range
here.** The design's rung table anneals `N_s` 4->8->16->32 because it assumes a stepper still
needing 32 steps at the final rung. BullFrog is 2LPT-exact by construction and is converged by 4.
Every rung of the resolution ladder therefore runs at `N_s = 4`, and Part I reduces to its
resolution axis. *(Incidental: the previous animation's `N_BULLFROG_STEPS = 2` carries a ~0.9%
amplitude error at `k<0.1` by this measurement.)*

### Gate L3 -- physical arm: **FAIL, decisively** (`ladder_gate_l3_physical.py`)

Same physical IC (prolonged), coarse rung vs final rung, inside the coarse rung's own active band
`k < k_Nyq/R_nyq` with `R_nyq = 4`:

| | worst 1-r | worst \|P_ratio-1\| | window-deconvolved | window alone |
|---|---|---|---|---|
| N_g=32 vs 128 (band k<0.1005) | 2.2e-03 | **26.8%** | 17.9% | 11.1% |
| N_g=64 vs 128 (band k<0.2011) | 2.3e-03 | **15.7%** | 7.5% | 8.9% |

Bars are `1e-3` and `1e-2`. The design asserts `R_nyq = 4` puts the active band "where CIC
aliasing and the force-kernel anisotropy of a PM solver are both well below the 0.5% level". At
this configuration they are **50x** that.

The failure is almost **pure amplitude**: phases agree to `1-r <= 2.2e-3`, and of the 26.8%/15.7%
deficit the analytic TSC window accounts for 33%/52%; the remainder is force resolution and
nonlinear growth, which no convention fix removes. To meet the design's own 1% bar this
configuration needs `R_nyq ~ 18-20`, not 4 -- at which point a mesh able to FIT a band is ~4.5x
finer per axis than the design assumes (~90x more expensive per rung) and the ladder's cost
advantage is gone.

**Why this is worse here than the design expects, and it is structural:** sec 2.2 requires
`eps_soft` held fixed in Mpc/h across rungs. A mesh PM force has no `eps_soft` knob -- softening
is implicit in `dx` -- so the small-scale force law genuinely does change between rungs and there
is nothing to hold fixed. `R_nyq` is the only thing containing that, and the measurement says 4
does not.

**What Gate L3's failure predicts, and the prediction was wrong.** An amplitude-deficient model
fit against fixed data can buy likelihood by inflating the field -- this project's standing rule
on `T(k)` prior arbitrage. Measured (`ladder_analyze.py`), the recovered initial field's amplitude
ratio at the coarsest rung's exit is `A = 0.953` in the lowest shell and `0.654` in the next --
**below** 1, not above. At `rms noise = 5.5x rms signal` the prior's shrinkage dominates any
likelihood-driven inflation. Reported because it was predicted and did not happen.

---

## 2. The run, and the animation

`investigations/heft_ladder_rsd_movie.py` (runner) + `heft_ladder_rsd_render.py` (renderer).
`L = 250` h^-1Mpc, final RES=128, z=0, DESI-LRG shot noise, 210 iterations, cold start.
`R_L = 3.906` h^-1Mpc (`= 2 dx_final`) held INVARIANT; `n_q = 7`; plane-parallel LOS (a periodic
box has no observer, and `los_hat` enters through the same per-particle argument a lightcone
would use). Rungs `N_s=4` throughout, `N_g` 32->64->128, `k_max` 0.1005->0.2011->0.4021.

**Outputs** (`results/p_suite/`): `heft_ladder_rsd_res128_L250_z0.mp4` (105 frames),
`..._widetaper.mp4` (101), `..._step.mp4` (109), each with a `_final.png`. The fit panel is drawn
at **each rung's own native mesh** with nearest-neighbour interpolation on a fixed physical
extent, so the animation shows the mesh actually refining rather than hiding it.

**The data is NOT the same field the previous animation fitted**, and the per-shell numbers are
not comparable to it: `var(delta_g^s) = 14.58` against the real-space `48.85`, because the LOS
dispersion kernel and the fixed `R_L` operator smoothing both suppress small scales. At the same
`n_bar` that makes `noise_frac = 30.7` (rms noise **5.54x** rms signal) against the previous run's
9.16 (3.03x). This is a harder problem, by construction.

### Two protocol corrections the run forced

**sec 3.4's refit is undefined at rung 0** and meaningless if run there anyway: conditioning on a
cold-start random draw returned `O_delta = -1.51`, `O_lap = -91.2` (true `+0.80`, `+0.10`). Rung 0
starts from nominal coefficients; the refit runs at every subsequent rung entry. The refit is also
solved for the CORRECTION to a warm start in the well-conditioned subspace (truncated SVD) rather
than as a plain solve -- inside a narrow band the `nabla^2 delta_L` operator has almost no support
(the taper just removed it), so its coefficient is not determined by the data the rung can see, and
a plain solve answers an underdetermined question with a large number. Since sec 3.4 calls the
refit a *warm-start convenience*, the implementation also checks that it is one: if it raises the
entry objective relative to carrying the previous coefficients, it is rejected. (It was kept at
both transitions, by small margins.)

**sec 3.3's `tau_jump` test, as literally specified, measures the wrong thing.** It compares
`f_exit(rung i)` with `f_entry(rung i+1)` -- objectives over DIFFERENT bands. Widening `k_max`
adds modes to the sum, so `f_entry` exceeds `f_exit` essentially always. Measured: **+21.4 and
+25.3**, tripping `tau_jump = 0.25` at every transition and, per sec 3.3, demanding backtracking
and extra rungs. Holding the BAND fixed and changing only resolution/step count -- re-evaluating
the previous rung's own band with the new rung's forward model at the prolonged point -- gives
**-0.083 and +0.002**: the transitions are not merely non-damaging, the first is an improvement.
sec 3.3's prescribed response (halve `Delta k_max`) also does not target the cause, which is the
coefficients, not the band increment.

### Gate L4 -- fixed-point continuity: **PASS**

`d_i(band) = ||x*_{i+1} - prolong(x*_i)||_band / ||x*_i||_band`, shared modes:

| band [h/Mpc] | d_0 (32->64) | d_1 (64->128) |
|---|---|---|
| 0.020-0.040 | 0.1181 | 0.0129 |
| 0.040-0.080 | 0.1707 | 0.0482 |
| 0.080-0.160 | 1.6236 | 0.1461 |

For bands fully inside `k_max(rung 0)`, `d_1/d_0 = 0.109, 0.282` against a `< 0.5` bar. **PASS** --
the ladder is moving through one basin, not between basins.

---

## 3. The ringing, and what it is (user-reported, then measured)

The animation shows unambiguous Gibbs-like ringing after each resolution transition.

**Mechanism.** At a rung's exit the recovered `delta_L` is sharply band-limited: the taper removes
likelihood support above `k_max*sqrt(w)` and the prior then drives every unsupported mode to
exactly zero. With the design's taper (`Delta ln k` = 0.25-0.30, a factor 1.28-1.35 in k) that edge
is very nearly a hard spectral cut, and a hard cut in k is a sinc convolution in real space.
Prolongation preserves it exactly; the finer rung then RESOLVES it, which is why it appears right
after a transition.

**Measured** (`ladder_ringing_diag.py`; depth of the first negative lobe of the slice's radial
autocorrelation, against the truth's own `-0.0046` at 107 Mpc/h):

| | rung 0 exit | rung 1 exit | rung 2 exit (final) |
|---|---|---|---|
| resolution ladder, taper `dlnk` 0.25-0.30 | **-0.1073 (23.3x)** at 117 Mpc/h | -0.0353 (7.7x) at 58.6 | -0.0158 (3.42x) |
| resolution ladder, **taper `dlnk` = 1.79** | -0.0972 (21.1x) at 117 Mpc/h | -0.0197 (4.3x) at 97.7 | **-0.0087 (1.89x)** |
| step-only ladder (no resolution change) | -0.0105 (2.27x) | -0.0133 (2.9x) | -0.0151 (3.28x) |
| direct solve at final config | — | — | -0.0106 (2.30x) |

**The ringing scale halves as the band edge doubles** (117 -> 58.6 Mpc/h as `k_edge` goes
0.117 -> 0.234), which is the signature of a spectral cut and not of anything else. The step-only
ladder, which never changes resolution and therefore never truncates, **never shows the large
lobe at all** -- an independent confirmation of the mechanism.

### Amendment tested: widen the taper

The design specifies `Delta ln k` = 0.20-0.30. This project's own record (`PHASE_RESULTS.md`)
measures a factor-6 taper (`Delta ln k = 1.79`) as stable across 6 seeds where a hard mask is
unstable (`r[worst] -> -0.211`). Re-running the identical ladder with the taper widened to 1.79
and nothing else changed: **final ringing `3.42x -> 1.89x`, now BELOW the direct solve's `2.30x`**,
at identical cost (`0.233x` vs `0.235x`). The amendment works.

**It does not fix the phase deficit** -- see below. Ringing and accuracy are separate problems
here, and it is worth saying so rather than letting one fix imply the other.

Two further amendments named but not run: seed newly-opened modes with a prior draw instead of
zeros (removes the edge entirely, at the cost of noise the optimizer must remove); and give each
rung a `T(k)` transfer nuisance absorbing the coarse mesh's amplitude deficit, which is the
mechanism-matched fix for the Gate L3 failure and for which this project already has machinery.

---

## 4. Gate L5 -- does the ladder pay for itself? Cost yes, accuracy no

Four arms, same mock, same noise realization, same final band, same 210-iteration budget, same
cold-start seed convention. Final per-shell `cos(dphi)` of the recovered INITIAL field:

| shell [h/Mpc] | res ladder | res ladder + wide taper | step-only ladder | **direct** |
|---|---|---|---|---|
| 0.025-0.058 | +0.9834 | +0.9845 | +0.9742 | **+0.9868** |
| 0.058-0.133 | +0.9283 | +0.9225 | +0.9302 | **+0.9305** |
| 0.133-0.305 | +0.6695 | +0.6652 | +0.6720 | **+0.6803** |
| 0.305-0.701 | +0.1396 | +0.1066 | +0.1366 | **+0.2017** |
| 0.701-1.610 | -0.0042 | +0.0123 | -0.0061 | +0.0007 |

| arm | cost-weighted fwd evals | vs direct | wall | vs direct |
|---|---|---|---|---|
| resolution ladder | 227.4 | **0.235x** | 2093s | 0.91x |
| resolution ladder + wide taper | 225.8 | **0.233x** | 2022s | 0.88x |
| step-only ladder | 725.4 | 0.749x | 2535s | 1.11x |
| direct at final config | 968.0 | 1.000x | 2294s | 1.00x |

**The direct solve wins on phase in every shell**, decisively so at `0.305-0.701` (0.202 against
0.107-0.140). The user's read of the animation is correct and this is the quantitative form of it.

**The resolution ladder's cost advantage is real but does not reach wall clock.** `0.235x` on
forward-model work becomes `0.91x` in wall time, because the coarse rungs are dominated by fixed
per-iteration overhead -- Python dispatch over the `n_q=7` deposit loop and the fine-grid
diagnostics -- rather than by the forward model the ladder makes cheap. A ladder can only pay in
wall clock if the coarse rungs are also cheap in overhead, which needs the deposit loop fused or
jitted end to end.

**Why the ladder lands worse.** Two separable causes, both measured:
1. **The final rung is starved.** sec 3.5 gives it 17% of the budget -- 38 gradients against the
   direct arm's 213. The `0.305-0.701` shell is opened only at the last rung and is the hardest,
   so it is exactly the shell that cannot converge in 38 iterations.
2. **The coarse rungs are not the same model** (Gate L3: 16-27% amplitude deficit at their own
   `k_max`), so the fixed point they hand up is biased, and sec 1.2's premise for the whole
   construction -- "coarse rungs are *the same model* at the scales currently being fit" -- is
   measurably false at `R_nyq = 4`.

Note that Gate L4 passes while L5 fails, and they are not in conflict: L4 measures whether the
fixed point moves *continuously* across transitions (it does), not whether the sequence lands in
the *better* basin (it does not). **L4 is not a sufficient go/no-go on its own.**

### The step-count-only ladder, specifically

`N_s` 1->2->4 at `N_g=128` fixed (`k_max` fixed at 0.4021, so this ladder does no band annealing
at all). It behaves exactly as Gates L1/L2 imply:

* **No ringing, ever** -- confirming the resolution transition as the ringing's cause.
* **It costs `0.749x`, failing the `< 0.5x` bar**, and this is structural, not tuning: the CFL
  substep budget is set by elapsed conformal time, so total field substeps are independent of
  `N_s` (CLAUDE.md records `sum(m_n)` as 5385 vs 5386 at `N_P` 16 vs 8). Only the per-step
  scatter/gather/deposit traffic scales with `N_s`, so a coarse `N_s` rung is barely cheaper.
* **It loses phase during the run, not at the transitions.** Every transition is exactly
  continuous (worst single-transition change `0.0000`), but the `0.305-0.701` shell peaks at
  `+0.2090` inside the `N_s=1` rung and ends at `+0.1366` -- a `0.072` loss incurred while the
  `N_s=2` rung re-settles. `N_s = 1` and `2` are below Gate L1's clean floor of 4, i.e. they are
  the biased surrogates sec 1.2 forbids, and the warm start they hand up leads to a *different,
  worse* `N_s=4` optimum than a cold start reaches (0.137 against direct's 0.202).

---

## 5. Recommendations

1. **Do not anneal `N_s` in this architecture.** Gates L1+L2 leave no clean range (floor 4,
   `N_s*` 4), and the cost model says the axis was never going to pay anyway.
2. **Widen the taper to `Delta ln k ~ 1.8`**, not the specified 0.20-0.30. Free, removes most of
   the ringing, and matches this project's own measured experience.
3. **Re-derive `R_nyq` from Gate L3 rather than assuming 4.** At 4 the coarse rungs carry a
   16-27% amplitude error inside their own active band. Either raise `R_nyq` (to ~18-20, which
   removes the cost advantage) or -- better, and mechanism-matched -- give each rung a `T(k)`
   transfer nuisance to absorb it. The error is almost pure amplitude (phase `1-r <= 2.2e-3`),
   which is exactly the object `T(k)` machinery already handles here.
4. **Re-balance sec 3.5's budget toward the final rung** before judging the ladder again. 17% is
   not enough for the shell that is only opened at the last rung.
5. Until 3 and 4 are done, **a direct solve at the final configuration is the better estimator**
   at this configuration, and the ladder's `0.235x` forward-model saving does not convert into
   wall-clock saving without fusing the deposit loop.

## 6. Files

New, all `investigations/`: `ladder_schedule.py`, `ladder_prolong.py`, `ladder_bias_refit.py`,
`ladder_gate_l3_unit.py`, `ladder_gate_l1_l2.py`, `ladder_gate_l3_physical.py`,
`ladder_analyze.py`, `ladder_vs_direct.py`, `ladder_ringing_diag.py`, `paint_deposit.py`,
`paint_dispersion.py`, `paint_gate_g1.py`, `heft_rsd_forward.py`, `heft_ladder_rsd_movie.py`,
`heft_ladder_rsd_render.py`. No `hyppm/` files touched.

---

## 7. Smooth `N_s` homotopy -- built and validated, NOT yet run (node expired)

Per the user: rather than jumping `N_s` 1 -> 2 -> 4, **append a short step at the end of the
schedule, let it grow while the others shrink until all are equal, then repeat -- continuously,
while inference runs.** The motivation is exactly what sec 4 measured: a discontinuous model
change re-settles the optimizer into a worse basin.

**Parameterization** (`investigations/smooth_step_schedule.py`). One scalar `s` in `[1, N_max]`,
`N = floor(s)`, `t = s - N`, lengths in the integrator's own internal variable `D`:

    interval i < N :  (1 - t/(N+1)) / N      (existing steps, shrinking)
    interval N     :  t/(N+1)                (the new step, growing from zero)

`t=0` is `N` equal steps plus a zero-length one; `t=1` is `N+1` equal steps, which is the `t=0`
state of the next `N`. Continuous in `s` by construction, and `s` integer is the standard
schedule.

**Validation, all passing:**

| check | result |
|---|---|
| fractions sum to 1 at every `s` | `1.000000000000` |
| `s` integer reproduces `driver.bullfrog_schedule` (alpha, beta, ddrift1, ddrift2, all_a, all_D) | **`0.00e+00`** -- bit-identical, N=1,2,3,4 |
| `run_no_split_at_s(s=N)` vs `run_no_split_jitted(N)` | `1.1e-16`-`6.8e-16` (pos), `1.9e-15`-`3.1e-15` (pi) |
| continuity of particle positions across the integer boundary `s=2` (rms \|dx\| per `ds=0.05`) | 0.0256, 0.0257, 0.0075, 0.0075 Mpc/h -- **no jump** |
| total field-substep budget along the whole path | **exactly 8614 at every `s`** |

Two honest notes on that table. The path is **C0, not C1**: crossing an integer `s` the rate of
change drops ~3.4x, because each new step is born at zero length -- a corner in the path, not a
jump in it, which is what a homotopy needs. And the invariant substep budget re-confirms that
`N_s` is not a cost lever here: the homotopy is an ACCURACY/conditioning device, not a cheap one.

**Two implementation facts that shaped the runner** (`heft_smooth_ns_movie.py`):
* `s` must be **quantized**. `_build_jitted_loop` bakes the per-step substep counts into the
  trace, so every distinct `s` costs one XLA compile -- `n_stops` compiles (default 25), not one
  per iteration. This is the real limit on "smooth", and it is a compile-time limit, not physics.
* the L-BFGS **curvature history is carried across an `s` change**, not reset. A continuation
  method's premise is that the objective barely moves between stops; resetting every few
  iterations would cripple the optimizer. Every step is still Armijo-checked against the current
  objective, so a stale pair can cost a line-search halving but cannot produce an uphill move.

`N_g` and `k_max` are held at the final values throughout, so there is no prolongation and no
spectral truncation -- the Gibbs mechanism of sec 3 is structurally absent. The taper is held at
the sec 3 amendment (`Delta ln k = 1.79`). `s` ramps over the first 60% of the budget and is then
HELD at `N_max`, so the true model gets a real budget -- directly addressing the starved-final-rung
failure of sec 4.

**Status: smoke-tested end to end at RES=32** (6 iterations, 3 stops, 62 s, correct behaviour and
output). The production run at RES=128 needs ~40 minutes and the allocation expired first, so
**there is no result to report yet** -- only validated machinery. To run:

    python3 heft_smooth_ns_movie.py 210 3.0e-4 4 7 25       # ~40 min on one A100
    python3 heft_ladder_rsd_render.py /pscratch/sd/c/cjacobus/hyppm_runs/smooth_ns_movie _smooth
    python3 ladder_ringing_diag.py smooth && python3 ladder_vs_direct.py

The comparison it is set up to make, against the arms already measured: does a continuous path
to `N_s=4` reach the direct solve's `cos(dphi) = +0.202` at `0.305-0.701`, where the discrete
step ladder lost to `+0.137`?

---

## 8. Part II completion: the stochastic sector (sec 7) and wide-angle (sec 6.4)

A clarification first, because it shaped what "try with RSD" meant here: **RSD has been active in
every run in this file.** `heft_rsd_forward.py` carries sec 6's redshift-space shift
(`x^s = x + (v.n/aH) n`, which collapses to `a (dD/da) (pi.n) n` -- no `H0` and no `E(a)` survive,
so the RSD amplitude is set entirely by the growth rate) and sec 6's per-particle LOS dispersion
deposit. `delta_g^s` in every figure and number is a redshift-space field, with
`sigma(v_par) = 297` km/s and Gauss-Hermite `n_q = 7`. What was scoped out, and is now done, is
sec 7 (the one-halo term as noise) and sec 6.4 (local LOS / wide angle).

### Gate G4's log-det unit test (sec 7.3): **PASS**, with a sharper result than specified

`paint_stochastic.py` implements `P_stoch(k,mu) = (1/n_bar)[1 + A_1h |u(k;r_s)|^2 D(k mu
sigma_1h)]`; `paint_gate_g4_logdet.py` is the test sec 7.3 demands. The design predicts that
omitting the log-determinant leaves `A_1h` "visibly biased". **It is worse than biased: the
objective has no minimum at all.** Without the log-det the objective is `sum_k w |r_k|^2 / P(k)`,
monotonically decreasing in `A_1h` at every mode -- shown directly by evaluating it along `A_1h`
(`1.84e5` at `A_1h=0.5` falling to `1.48` at `1e6`), and confirmed by the fit running to `inf` in
all 6 realizations. With the log-det the objective has an interior minimum and all three
parameters come back:

| | A_1h | r_s [Mpc/h] | sigma_1h [Mpc/h] |
|---|---|---|---|
| truth | 2.5 | 1.0 | 4.0 |
| **with log-det** (6 seeds) | **2.4883 +- 0.0272** | 1.0037 +- 0.0072 | 4.0 +- 0.1 |
| without log-det | inf | 0 | 0 |

`A_1h` bias is `-0.0117`, i.e. `-1.05 sigma` of the mean -- **unbiased**.

**A real unit bug found in my own implementation, worth recording because it is the kind this
project keeps paying for.** `D(k mu sigma_1h)` forms a dimensionless product, so `sigma_1h` must
be a LENGTH in the units of `1/k` (comoving Mpc/h) -- but the design's config block quotes it in
km/s (`sigma_1h_kms: 400.0`). Passing `400` directly makes `D` run down to `1.9e-5` instead of
`0.16`, suppressing the one-halo term almost everywhere and leaving the parameter unidentifiable
by construction; the first run of this gate returned `r_s -> 0` and `sigma_1h -> 9e12` for exactly
that reason. The parameter is now named `sigma_1h_mpch`, and `paint_dispersion.kms_to_mpch` does
the conversion at the call site.

**And a finding about Gate G4's own criteria.** The gate asks for "recovered `r_s` physically
plausible (~0.1-0.3 Mpc/h)". Measured identifiability of the profile factor over this grid's
whole Brillouin zone:

| r_s [Mpc/h] | modulation of `u^2` |
|---|---|
| 0.2 | 13.9% |
| 0.5 | 54.7% |
| 1.0 | 88.4% |
| 2.0 | 98.7% |

At the design's own quoted range, `u(k; r_s)` is within ~7-14% of 1 everywhere, so **`r_s` is
only marginally identifiable at `dx = 3.9` Mpc/h and that criterion is not checkable at this
resolution.** The test therefore uses `r_s = 1.0` Mpc/h, so that it measures the log-det question
rather than a degeneracy. A production fit of `r_s` in the design's range needs a finer analysis
mesh than this, or it will report whatever the prior/starting point implies.

### Gate G2 (sec 6.4): the wide-angle number

`paint_gate_g2_wideangle.py`. Dynamics run ONCE (RES=128, `N_s=8`); only the shift and the
deposit differ between arms, so nothing else can contaminate the comparison. Local-LOS uses
`los_hat = (x - x_obs)/|x - x_obs|` per particle for BOTH the redshift-space shift and the
dispersion smearing -- the same `deposit_los_dispersion` call, with an `(n,3)` argument instead of
a `(3,)` one, which is sec 6.4's actual claim: wide angle is free, not a second implementation.
Multipoles measured against the global `z` axis in both arms (10 k-bins x 8 mu-bins, `k < 0.402`).

| half-angle | R_obs [Mpc/h] | max dP_0/P_0 | max dP_2/P_0 | max dP_4/P_0 | dP_2/P_0 at k~0.1 |
|---|---|---|---|---|---|
| 5 deg | 1428.8 | 0.0040 | 0.0147 | 0.0176 | -0.0001 |
| 15 deg | 466.5 | 0.0145 | 0.0865 | 0.1233 | -0.0101 |
| 30 deg | 216.5 | 0.0296 | 0.2367 | 0.3292 | -0.0384 |
| 45 deg | 125.0 | 0.0409 | 0.4052 | 0.5096 | -0.0773 |

The quadrupole and hexadecapole are far more affected than the monopole (which stays under 4.1%
even at 45 deg), exactly as sec 9 anticipates. At the design's own `>= 30 deg` test point the
plane-parallel approximation misstates the quadrupole by up to **24% of `P_0`**.

**Statistics note, since it changes the numbers you would quote:** these are differences
normalized by `P_0`, not `P_2` ratios. `P_2` passes through zero, so `P_2^loc/P_2^glob - 1` has a
near-zero denominator and reports `0.20/0.68/1.47/2.24` for the same four rows -- the
ratio-before-aggregating pathology again, in a new place. Quote multipole errors against `P_0`.

**Scope, stated plainly:** a periodic box with an observer inside it is not a self-consistent
lightcone (the deposit still wraps, and no evolution along the lightcone is applied). This
measures the angular treatment of the deposit kernel alone, holding the dynamics fixed, which is
the quantity sec 6.4's claim is about -- not a lightcone forecast.

---

## 9. Continuous `N_s` homotopy to `N_s = 8`: it works, but only with the band slaved to `s`

The construction of sec 7, run for real at `N_s_max = 8` (7 unit intervals, so a much longer path
than the 1->4 the machinery was first validated on). Schedule validation extends cleanly: exact
against `driver.bullfrog_schedule` at every integer `s` up to 8 (`<= 1.6e-15`), and the total
field-substep budget is invariant at **8614 +- 1 across all 43 stops** -- re-confirming that this
is an accuracy/conditioning device, not a cost lever.

Five arms, all sharing the mock, the noise realization, the taper (`Delta ln k = 1.79`), the
preconditioner (built at the final model and band), the cold-start seed and the 240-iteration
budget. `N_g = 128` and the deposit are identical throughout, so there is no prolongation and no
spectral truncation anywhere -- the Gibbs mechanism of sec 3 is structurally absent. Final
per-shell `cos(dphi)` of the recovered initial field:

| shell [h/Mpc] | fixed `s`=8 (control) | smooth, 43 stops | + history reset/stop | + 15 stops | **smooth + `k_max` slaved to `s`** |
|---|---|---|---|---|---|
| 0.025-0.058 | +0.9118 | +0.4107 | +0.4468 | +0.3647 | **+0.9882** |
| 0.058-0.133 | +0.8759 | +0.3408 | +0.3087 | +0.3824 | **+0.9431** |
| 0.133-0.305 | +0.6433 | +0.1256 | +0.0853 | +0.1098 | **+0.7373** |
| 0.305-0.701 | +0.0914 | -0.0070 | +0.0087 | -0.0028 | **+0.2760** |
| 0.701-1.610 | -0.0004 | +0.0013 | +0.0010 | -0.0024 | +0.0116 |
| `-lnP` | 8.774e+03 | 7.636e+04 | 9.179e+04 | 7.451e+04 | **7.493e+03** |
| fit rms (truth 3.846) | 3.331 | 8.380 | 12.134 | 10.440 | 3.228 |
| wall [s] | 2470 | 3544 | 3081 | 2455 | 3568 |
| schedule compiles | 1 | 43 | 43 | 15 | 43 |

### The naive homotopy fails, and it is neither the optimizer nor the ramp rate

With the band held at the final `k_max`, the smooth path is **catastrophically worse than not
doing it**: `cos(dphi)` 0.41/0.34/0.13 against the control's 0.91/0.88/0.64, and `-lnP` 8.7x
worse. The field froze -- `r[unw]` moved 0.1437 -> 0.1388 over 190 iterations while full-length
steps were being accepted.

Two candidate explanations were tested rather than argued, and **both are ruled out**:
* **stale L-BFGS curvature.** With 3.4 iterations per stop, every pair in a 10-deep history spans
  a model change. Resetting the history at each stop changes nothing (0.4468 vs 0.4107 in the
  best shell, and a *worse* `-lnP`).
* **ramp too fast.** 15 stops instead of 43 gives 9.6 iterations per stop. Also nothing (0.3647).

### The real mechanism: the step axis creates a transfer deficit, and that is prior arbitrage

Measured transfer of the `s`-step model against the `s=8` model the data was generated with,
`T = sqrt(P_s/P_8)`:

| k band | T(s=1) | T(s=2) | T(s=4) |
|---|---|---|---|
| 0.025-0.042 | 0.9935 | 0.9979 | 0.9996 |
| 0.071-0.120 | 0.9516 | 0.9887 | 0.9985 |
| 0.201-0.338 | 0.8075 | 0.9652 | 0.9986 |
| 0.338-0.569 | 0.6840 | 0.9563 | 1.0037 |
| 0.569-0.956 | **0.5138** | 0.9342 | 1.0147 |
| 0.956-1.608 | **0.3663** | 0.9175 | 1.0359 |

The taper's support reaches `k ~ 0.985`, so at `s=1` the model **under-transfers by a factor 2
inside the fitted band**. This project's standing rule on `T(k)` prior arbitrage says exactly what
happens next: the MAP inflates `delta_L` by `~1/T` at those modes, pays only the finite quadratic
prior penalty and pockets the likelihood gain. The measured fit rms confirms it -- **8.4 to 12.1
against the truth's 3.846**, i.e. the failing arms' fields carry 2-3x too much power, which is the
pixel-level speckle visible in the animation. As `s` grows the inflation becomes wrong, and
nothing recovers it within the budget.

**The design walked into this by treating the axes asymmetrically.** sec 1.1 calls `N_s` a "pure
high-k homotopy" with "~zero" low-k error -- both true, and both the reason annealing it against a
FIXED high-k band is the worst possible configuration. `k_max` is slaved to `N_g` (sec 2.1) but
nothing slaves it to `N_s`.

### The fix, and the first arm in this whole investigation to beat a direct solve

Slave the band to the step count the same way: `k_max(s) = k_final * s / N_max`, which tracks the
measured `T ~ 0.99` boundary (0.05, 0.10, 0.20, 0.40 at `s` = 1, 2, 4, 8) and lands exactly on the
production band at `s = N_max`. Nothing else changed.

**Result: better than the fixed-`s` control in every shell, and at a lower objective** -- `+0.9882
/ +0.9431 / +0.7373 / +0.2760` against `+0.9118 / +0.8759 / +0.6433 / +0.0914`, with `-lnP` 7493
against 8774. The `0.305-0.701` shell, which every earlier arm in this file lost, comes back at
`+0.276` -- 3.0x the control. Fit rms 3.228 against the truth's 3.846 (the control's 3.331), so
the amplitude runaway is gone. The ringing lobe is `-0.0122` against the control's `-0.0114`,
i.e. indistinguishable, as expected with no resolution transition.

**Cost, stated honestly: this is 1.44x the control's wall time** (3568 s vs 2470 s) -- 43 XLA
compiles, since `_build_jitted_loop` bakes the substep counts into the trace, plus 43 re-anchor
evaluations. The substep budget is invariant, so the homotopy buys accuracy at a cost, not for
free. Whether 1.44x is worth `cos(dphi)` 0.091 -> 0.276 in the hardest shell is a judgement call,
but it is the first configuration in this investigation where the continuation earns its place at
all.

### Animations

* `results/p_suite/heft_smooth_ns_res128_L250_z0_kmax_slaved.mp4` -- **the headline**, 121 frames.
* `results/p_suite/heft_smooth_ns_res128_L250_z0.mp4` -- the fixed-band arm, kept as the
  diagnostic: the speckle IS the prior arbitrage, visible directly.

Both show the mechanism as a deforming schedule bar (step lengths as segments of a unit bar, the
newly-appended one highlighted) with `s` overplotted on a twin axis, so "a step appears, grows
while the others shrink, and the process repeats" is legible rather than inferred.

### Revised recommendation (supersedes sec 5 item 1)

sec 5 said "do not anneal `N_s` in this architecture", on the basis that Gates L1/L2 leave no
clean range and the cost model says the axis cannot pay. The first half stands -- `N_s < 4` IS a
biased surrogate, exactly as L1 measured. What is now clear is that **being a biased surrogate is
usable, provided the fitted band is restricted to where that bias is small.** The rule that covers
both axes: **slave `k_max` to whatever makes the current model differ from the production one --
mesh, step count, or both -- and verify it by measuring `T(k)` rather than assuming a
sufficiency factor.** `R_nyq = 4` failed that test on the resolution axis (sec 1); `k_final * s /
N_max` passes it on the step axis.

---

## 10. Letting `k_max` run out to the Nyquist: a large win on the OBSERVED field, none on the target

Section 9's slaving rule stops the band at `k_cap = k_Nyq/4 = 0.402`, which came from the
transfer calibration (`T(k;s) ~ 0.99`). Once `s` reaches the production step count that cap no
longer binds -- the model is exact at `s = N_max` by construction, `T = 1` at every `k` -- so
nothing licenses stopping there. Two-phase schedule: phase 1 anneals `s` with `k_max` slaved to
it (identical to sec 9), then phase 2 holds `s = 8` and keeps OPENING the band from `0.402` out
to the axis Nyquist `1.608` in 24 stops. 66 XLA compiles total, 3751 s.

**On the late-time redshift-space field -- the quantity the likelihood is written on and the
figure's top row shows -- this is a large, unambiguous improvement:**

| k | ΔT/T capped | ΔT/T full | r capped | r full |
|---|---|---|---|---|
| 0.101 | -0.032 | +0.036 | 0.959 | 0.956 |
| 0.295 | -0.139 | **-0.032** | 0.886 | 0.902 |
| 0.452 | -0.238 | **-0.038** | 0.813 | 0.883 |
| 0.693 | -0.363 | **-0.081** | 0.679 | 0.862 |
| 1.064 | -0.496 | **-0.174** | 0.433 | **0.781** |
| 1.633 | -0.444 | -0.157 | 0.182 | **0.607** |
| 2.506 | -0.439 | -0.179 | -0.009 | 0.218 |

`ΔT/T` stays inside `+-4%` out to `k ~ 0.56` and never worse than `-18%` anywhere, against `-50%`
by `k ~ 1.06` for the capped band; `r(k)` holds `0.78` at `k = 1.06` where the capped run has
already fallen to `0.43`. The fit panel visibly resolves filaments the capped version smooths away.

**On the INITIAL field -- the actual inference target -- it buys essentially nothing:**

| k | r_ini capped | r_ini full |
|---|---|---|
| 0.028 | 0.983 | 0.985 |
| 0.101 | 0.881 | 0.872 |
| 0.238 | 0.549 | 0.557 |
| 0.365 | 0.234 | 0.248 |
| 0.560 | 0.039 | 0.059 |
| 0.859 | 0.004 | 0.007 |

Differences are `<= 0.015` at every `k`, and both arms reach `~0` by `k ~ 0.6`. Per-shell
`cos(dphi)` shows a small REDISTRIBUTION rather than a gain: better in the lowest shell
(`+0.9913` vs `+0.9882`) and the top (`+0.0188` vs `+0.0116`), slightly worse at `0.133-0.305`
(`+0.7229` vs `+0.7373`) and at `0.305-0.701` (`+0.2251` vs `+0.2760`).

**Interpretation, and it is the `F(k)=1` ceiling doing the work.** At this tracer density the
ceiling sits at `k ~ 0.456`; above it there is no information about `delta_L` to recover, so
opening the band past it cannot improve the reconstruction and can only add noise-dominated modes
for the MAP to partially absorb -- which is what the small `0.13-0.70` degradation is. What the
extra band DOES do is let the model reproduce the observed field's own small-scale power, because
the likelihood now constrains it there. **So the two questions have different answers and should
be quoted separately: extend the band if the goal is a faithful forward-model fit to the observed
field; stop at the ceiling if the goal is the initial conditions.** This is the same trade the
`k_max`-ladder's full-`k` rung showed in sec 3, now measured with the amplitude and phase split
apart rather than as a single `cos(dphi)` number.

### Figures

Both animations are rendered in the `~/KALEIDO/Stat_Plots.ipynb` house style (serif/Times,
`mathtext.fontset="cm"`, inward ticks on all four sides, `axes.linewidth=1.2`, frameless
legends), at 2000 px wide, dpi 200, with the panel geometry built from explicit inch-based axes
rectangles rather than a GridSpec.

* `results/p_suite/heft_smooth_ns_2x2_res128_L250_z0_fullband.mp4` -- 2x2: density slices on top
  (truth | fit, native 128^2 px, shared asinh scale, no colorbar), `Delta T/T` and `r(k)` below
  on a log-`k` axis with the moving `k_max`, the taper edge and the `F(k)=1` ceiling marked.
  `Delta T/T = sqrt(P_fit/P_true) - 1` over a `+-50%` range.
* `results/p_suite/heft_smooth_ns_spaces_res128_L250_z0.mp4` -- 2x2 of fields only: real-space
  `delta_g` on top, redshift-space `delta_g^s` below, truth | fit in columns, one asinh scale per
  row.

**A layout note worth keeping.** A GridSpec cannot make an `aspect="equal"` image share left and
right edges with a plot axes below it: matplotlib shrinks the image axes inside its cell to make
the box square, so the drawn edges stop lining up with the panel underneath. Setting the top row's
HEIGHT equal to the column WIDTH in inches makes the box square by construction, so `aspect` never
resizes anything -- which fixes the alignment AND the resolution at the same time (825 px across
for 128 data pixels, against ~510 px in the GridSpec version).

---

## 11. The LOS deposit was TRIPLY IMAGING every structure -- Gauss-Hermite retired

Reported directly off the rendered slices: walls and filaments appearing three times over, one
unmoved and one shifted each way along the line of sight, with no visible large-scale bulk
distortion. Both halves of that observation were right, and they have different causes.

### The triple image: Gauss-Hermite nodes resolved as discrete copies

sec 6.2 makes GH quadrature the primary deposit. At `n_q = 7` the nodes and weights are

| t_i | -2.652 | -1.674 | -0.816 | 0 | +0.816 | +1.674 | +2.652 |
|---|---|---|---|---|---|---|---|
| w_i/sqrt(pi) | 0.00055 | 0.03076 | 0.24012 | **0.45714** | 0.24012 | 0.03076 | 0.00055 |

and the deposit places mass at `sqrt(2) sigma t_i`. At this run's median `sigma_x = 2.606` Mpc/h
with `dx = 1.953`, that is offsets `0` and `+-1.54` cells for the three dominant nodes, which
carry **93.7%** of the mass: **one unmoved image plus a symmetric pair**, exactly as reported.

**Raising `n_q` does not fix it.** GH node spacing near zero goes as `pi sigma / sqrt(n_q)`, so
merging the images into a smooth kernel needs `n_q > 18` at the MEDIAN `sigma` and `n_q > 350` at
the maximum (`sigma_x` reaches 11.7 Mpc/h = 6.0 cells here). Measured directly on a single
particle's deposited LOS profile:

| sigma [cells] | GH n_q=7 peak | GH n_q=21 peak | exact peak | GH n_q=7 ragged | GH n_q=21 ragged | exact ragged |
|---|---|---|---|---|---|---|
| 1.33 | 0.3429 | 0.2798 | 0.2814 | 1.015 | 0.433 | 0.442 |
| 3.30 | 0.3429 | 0.2027 | 0.1195 | 1.667 | 1.594 | 0.088 |
| 5.98 | 0.3429 | 0.2027 | 0.0669 | 1.667 | 1.667 | 0.028 |

(`ragged` = `max|2nd difference|/peak` along the LOS profile; a smooth kernel is ~0.)
**The decisive number is the peak column: GH's kernel peak is 0.3429 at EVERY sigma.** A kernel
whose peak does not fall as the width grows is not smoothing -- it is making copies. The exact
stencil's peak falls as `1/sigma` (0.281, 0.120, 0.067), as a Gaussian must.

**Why Gate G1 passed it anyway, and this is the lesson.** G1's criterion is `P(k,mu)`, a
second-moment statistic, and GH is *constructed* to match the Gaussian's moments -- it scored
`3e-5` there while applying a kernel of seven delta functions. **A moment/spectrum test cannot
see a real-space morphology failure.** The gate now also reports the single-particle raggedness
and the peak-vs-sigma scaling, which is what would have caught this.

### The fix: an exact cell-integrated Gaussian stencil (sec 6.2's own option (a))

`paint_deposit.deposit_los_gauss_exact`. Put the nodes on the MESH rather than on the
quadrature's abscissae: offsets at exact integer multiples of `dx`, each weighted by the exact
Gaussian mass in that cell,

    w_j(sigma) = 1/2 [ erf((j dx + dx/2)/(sqrt2 sigma')) - erf((j dx - dx/2)/(sqrt2 sigma')) ]

renormalized per particle so truncation conserves mass exactly. Consecutive nodes are one cell
apart and the TSC kernel (support ~1.5 cells) overlaps them, so no images are possible at any
`sigma`; as `sigma -> 0` the weights collapse to `j=0` and the plain deposit is recovered exactly.
`erf` is smooth, so it stays differentiable in `sigma_x`, which sec 6.3 needs.

**One correction was required to make it accurate as well as smooth.** Binning the Gaussian into
cells convolves it with a top-hat, giving `sigma_eff^2 = sigma^2 + dx^2/12` -- a real systematic
that put the first version **1.3e-2** off the exact Fourier damping in `P(k,mu)` (against GH's
`3e-5`), matching the predicted `1 - exp(-k^2 mu^2 dx^2/24)` at `k_max` exactly. Using the
narrowed `sigma' = sqrt(sigma^2 - dx^2/12)` inside the erf makes the BINNED result carry the
requested width. After that:

| sigma/dx | GH n_q=7 | exact + deconvolution |
|---|---|---|
| 0.5 | 1.7e-04 | 5.5e-03 (floor: kernel narrower than a cell) |
| 1.0 | 3.1e-05 | **4.5e-05** |
| 1.5 | 1.2e-04 | **4.3e-05** |
| 2.0 | 7.3e-05 | **4.0e-05** |
| 4.0 | **2.8e-02** | **1.9e-04** |

So the exact stencil is now better than GH on BOTH criteria at the production `sigma/dx = 1.33`
and above -- and GH's own `P(k,mu)` accuracy collapses at `sigma/dx = 4`, which its `n_q`
selection table (sec 8) already flagged but which no production run had been checked against.
Cost: `2 n_cells + 1 = 33` scatters instead of 7, i.e. 3.4 s against 0.74 s per deposit at
RES=128/2.1M particles -- roughly `+20%` on a forward evaluation. **GH is retired as the
production deposit; it is kept as the validation reference it is good at being.**

Independent confirmation the fix is live: `var(delta_g^s)` falls from `14.202` to `12.744` when
the stencil is swapped in at fixed everything else. GH was not smoothing, so it left variance the
real kernel removes.

### "No large-scale bulk distortion": Kaiser IS there, at the right amplitude

This half of the report is a visualization limit rather than a defect, but it needed measuring
rather than asserting. `f = a dD/da = 0.5295`; the HEFT bias gives `b_E ~ 1.8` (matching
`heft_common.B_E_REFERENCE_LOW_K = 1.73-1.80`), so `beta = 0.294` and linear Kaiser predicts a
monopole boost `1 + 2beta/3 + beta^2/5 = 1.213`. Measured `P_0^s/P_0^r` at the two lowest k bins:
**1.195 and 1.238** -- agreement at the ~2% level. `P_2/P_0` is larger in redshift space than in
real space at every low-k bin (0.468 vs 0.316 at `k = 0.032`) and turns negative beyond
`k ~ 0.2` as FoG damping takes over, which is the expected shape.

So the bulk distortion is present at the correct amplitude. It does not read off a single 2D
slice because it is a coherent ~1.5-cell compression -- a statistical anisotropy in the
quadrupole, not a local morphological feature the way FoG is. The `P_2/P_0` ratio itself is noisy
in a single 250 Mpc realization (the real-space value should be 0 and measures 0.32-0.94 at the
lowest bins, pure sample variance at 13-45 modes), so **quote the monopole boost, not the
quadrupole ratio, as the Kaiser evidence at this box size.**

### Slice plane: a third, separate error in the figure itself

The first version of the real-vs-redshift figure sliced `[:, :, zc]`, the TRANSVERSE x-y plane,
which puts the line of sight perpendicular to the page -- so both the coherent shift and the FoG
move mass into and out of the slice and neither can appear at all. The correct view is
`[:, yc, :]`, the x-z plane with the LOS vertical. The runner now stores both planes (`f*`/`g*`
transverse, `h*`/`j*` LOS-vertical) and the spaces renderer uses the latter.

### Final figures, on the corrected deposit

Both re-rendered from a fresh 200-iteration run with the exact stencil
(`hyppm_runs/smooth_ns_movie_tslavedfull_fix`, 51 frames, 66 schedule compiles, 7061 s):

* `results/p_suite/heft_smooth_ns_2x2_res128_L250_z0_fix.mp4` -- slices + `Delta T/T` + `r(k)`.
* `results/p_suite/heft_smooth_ns_spaces_res128_L250_z0_fix.mp4` -- real vs redshift space, fields
  only, on the LOS-containing plane. The Fingers of God are now continuous vertical elongation
  rather than discrete copies.

**Cost of the correct kernel, recorded honestly**: an L-BFGS iteration went from 15 s
(Gauss-Hermite, `n_q=7`) to 46 s at `n_cells=16`, because the deposit's VJP now dominates the
gradient -- 33 scatter-VJPs instead of 7. Reduced to `n_cells=10` (21 scatters; `+-19.5` Mpc/h,
i.e. `7.5 sigma` at the median `sigma_x`, `3.0 sigma` at its p99) and the snapshot stride to 4,
giving 35 s/iteration. **So a correct redshift-space deposit costs roughly 2.3x a Gauss-Hermite
one at this configuration** -- worth knowing before this is priced into a production sampler,
where it multiplies every gradient.
