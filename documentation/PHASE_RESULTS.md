> **Status note (2026-10-01 docs consolidation):** ACTIVE record, but large parts are superseded *inside* this file: every chunked-MAP accuracy number in secs 18-25 was measured on the 37.8x-weakened (linear) mock (see CLAUDE.md READ FIRST) -- cost results stand; sec 24.1 is retracted by 24.0; sec 25.4's 'band annealing is strictly worse' is superseded by sec 27; HEADLINE 1 (+666 nats) is WITHDRAWN. The live part is the executive summary, 'STATE OF THE TRACK', and secs 26-32.

# PHASE_RESULTS.md

Implements `PHASE_INFERENCE.md`. Tracks the phase-inference program (initial-condition
recovery at fixed cosmology, HEFT forward model, MAP first) from the strategic pivot onward.
`HEFT_FORWARD_MODEL.md`/`HEFT_RESULTS.md` are inputs here, not touched by this document.
CHEFT (halo-collapse machinery, PHASE_INFERENCE.md sec 9) is explicitly out of scope for this
whole track per direct instruction — every result below uses the raw (no-collapse) Eulerian
bias-operator fields, R1's route.

All new code in `investigations/heft_diff_forward.py`, `heft_operators_jax.py`,
`heft_p1_*.py`. No `hyppm/` files touched.

## Executive summary

**P1.1 (the pivot test): PASS.** A working, verified, end-to-end differentiable HEFT forward
model now exists in this codebase for the first time — confirmed by direct grep that no prior
gradient work existed here at all. Reverse-mode `jax.grad` matches central finite differences to
`max_rel_err=6.5e-5` across 20 IC modes (both real and imaginary parts, 40 probes total),
clearing the `1e-4` gate with margin. Along the way, the specific risk PHASE_INFERENCE.md itself
flagged in advance ("the deposit is the most likely culprit — scatter operations have subtle
gradient behaviour") was directly tested and cleared: the gradient w.r.t. particle displacement
through the TSC scatter/deposit matches finite differences to `~1e-7`–`1e-9`.

**A real methodological catch along the way, not glossed over**: the FIRST run of the P1.1 gate,
at the literal `eps=1e-4` a naive reading of the spec suggests, FAILED (`max_rel_err=6.5e-3`).
Diagnosed via an eps-scan (this project's own standing "verify before trusting" practice) rather
than accepted or dismissed: the failures were concentrated entirely at small-signal (mode, part)
probes, and the error grew MONOTONICALLY as `eps` shrank from `1e-2` to `1e-7`, with no
truncation-error floor visible anywhere in that range — the unambiguous signature of float64
cancellation noise in the finite-difference estimate itself, not a gradient defect. Re-run at
`eps=1e-2` (still far below where central-difference truncation error would matter) passes
cleanly. **Standing lesson for this program**: a single fixed `eps` is not safe for a finite-
difference gradient gate when probed modes span a wide range of signal magnitudes; scan `eps`
before trusting any FD-vs-analytic mismatch as a bug.

**P2.3, re-tested at production strength: separability holds even under a real, non-polynomial
deficit.** The original P2.3 injected a mild `T_inj(k)=1-3*k^2` (`T=0.81` at Nyquist); re-injecting
this project's own already-measured production quasi-N-body deficit (`T(k)^2=1/(1+(k/0.284)^2.26)`,
`T=0.75` at the same Nyquist, and NOT in the 2-parameter fitting family at all) still recovers a
sharp, ~200x-cost-penalized peak in `(c1,c2)`, with `b_i` staying close to true at the peak. The
transfer-nuisance/amplitude separability this whole track's fixed-cosmology strategy rests on is
now demonstrated at realistic strength, not just a toy regime.

**P3.1's stall: ROOT-CAUSED to a sign error, and the MAP fit now works.** `x_hat` is complex, and
`jax.grad` returns the CONJUGATE Wirtinger derivative — so the descent direction is `-conj(g)`,
not `-g`. Every optimizer in this program (v1–v8) used `-g`, which descends on the real parts and
**ascends on the imaginary ones** — roughly half the degrees of freedom in whitened rfft space.
Verified directly: `df/da` matches `+Re(g)` and `df/db` matches `−Im(g)` to ratio `1.0000` at every
probed mode, and `f(x−lr·g)` *increases* at every step size while `f(x−lr·conj(g))` decreases. This
explains, in one stroke, why eight variants with wildly different preconditioners all failed
identically, and why smaller learning rates only slowed the divergence. **An earlier section of
this document diagnosed off-diagonal curvature instead; that diagnosis is retracted in place.**
With the fix, every run is monotone, and two further earlier findings fall with it — Obstacle 2's
"near-noiseless likelihood pathology" was the same bug, and the P3.1 gate turns out to be
well-posed only at `noise_frac<=1e-6` (measured: starting the optimizer *at* the truth, it walks
away to a 19%-better posterior point at `1e-4`, but stays put and PASSES the gate at `1e-6`).

**The gate P1.1 never covered**: P1.1 validates gradient COMPONENTS against finite differences,
picking the best-matching sign per probe; assembling them into a descent DIRECTION is a separate
claim that was never tested. A gradient gate is not an optimizer gate — now enforced on every run.

**MAP from a truth-free (Wiener-filter) start hits a genuine MULTIMODALITY wall — the most
consequential result in this track.** Starting from the ATLAS Wiener filter, MAP improves on it in
every k-shell (`A[modew]` `0.499 → 0.951`, restoring most of the WF's characteristic shrinkage;
`r[modew]` `0.761 → 0.945`) but plateaus at `r[unw]=0.880`. Three candidate explanations were
tested and two are cleanly EXCLUDED: iteration budget (a `√κ`-scaled annealing schedule over 5
decades of noise reaches the identical point to ~4 decimals via a completely different trajectory)
and gradient/HVP accuracy (FD Hessian-vector products are exact to `5e-12` over a 1000× eps range).
The third is CONFIRMED: interpolating from the converged plateau to the truth shows a **barrier
rising to 2.18× the plateau's own `−ln P`** — a genuine distinct local optimum. The basin is
committed within the FIRST annealing stage, so continuation cannot escape it. **Consequence: MAP
from a realistic, truth-free start is not guaranteed to find the truth's basin, and no optimizer
budget or preconditioner fixes that** — which argues for sampling (HMC can cross such a barrier)
or a better initializer, not for more optimization effort.

**HEADLINE 1 -- MAP IS THE WRONG ESTIMATOR, and the reason is now PARAMETER BIAS rather than
basin mass.** Profiling the bias coefficients and the transfer nuisance at the true field recovers
every parameter to `<= 2 sigma` with the nuisance in the interior of its scan; doing the same at
either basin MAP gives parameters wrong by `50-113 sigma`, with `b_delta2` sign-flipped and `b_lap`
running to `-14`/`-20` against a true `0.1`. That is the Neyman-Scott pathology: profiling out a
`262,144`-dimensional nuisance field and then estimating five parameters at the profiled point is
biased without bound, because the field MAP absorbs structure belonging to `(b, T)`. **The earlier
basin-mass version of this headline (`+666` nats favouring a worse-phase basin) is WITHDRAWN** --
dense Hessian assembly at RES=16 shows the diagonal-in-shells `log det` estimator that produced it
carries a systematic `6.5x` larger than the effect. The estimator conclusion is unchanged and now
rests on a direct measurement instead: MAP cannot be used for parameter inference, the field must
be marginalized, and `exp(-1528)` means vanilla HMC cannot leave its starting basin either.
**Superseded phrasing kept below for the record:** At realistic DESI LRG noise
the truth-start and recon-start MAPs differ by `27` percentage points in shell-1 `cos(dphi)`. A
Hessian-vector product plus a line scan (see the dedicated section below) show these are **two
genuine local minima separated by a `1528`-nat barrier**, NOT a flat direction: curvature along the
connecting direction is `+14.8` and `+6.4` at the endpoints against a prior floor of `1`, and
`-lnP` peaks `+1577` between them. **An earlier version of this headline read the pair as a flat
direction on the strength of their `0.037%` `-lnP` difference; that percentage framing was the
error** -- `48.7` nats is `0.037%` of `1.3e5` but a local odds ratio of `10^21`, so nats, not
percentages, are the unit for comparing solutions. The estimator conclusion survives and is
strengthened: MAP returns whichever basin it was initialized into, `exp(-1528)` means vanilla HMC
cannot leave its own starting basin either, and **the deepest basin found so far (`120` nats below
the truth-start basin) has WORSE shell-1 phase, `0.737` versus `0.998`.** Two further independent inversions confirm the two quantities are not
monotonically related (WFRECON has the best phase of any deployable arm in 4/5 shells with a `27%`
WORSE `-lnP`; and at RES=32 the cold and initialized ladders agree to FOUR decimals in shells 3-5
while differing 34 points in shell 1). **This document reaches "MAP is insufficient" twice by
independent routes -- the barrier test and this one -- and the second route is the stronger,
because a barrier can be escaped by a better initializer whereas a flat direction cannot be
escaped at all.** Consequence for the programme: the deliverable is the posterior MEAN plus its
SPREAD, which is what one would report anyway, and the estimator must be a sampler. Every reported
arm must carry BOTH `-lnP` and per-shell phase; neither determines the other.

**HEADLINE 0 -- RESOLVED: MARGINALIZING THE FIELD REMOVES THE PARAMETER BIAS. This is the
track's outcome and it supersedes the framing of HEADLINE 1 below.** Profiling the
`262,144`-dimensional field at its MAP and then estimating the five bias coefficients gives them
wrong by `50-113 sigma`, with sign flips and `b_lap` at `-28.3` against a true `0.1`. Sampling the
field jointly with the transfer nuisance `(c1, c2)` while marginalizing `b` analytically gives, on
the same data and from the same start:

| operator | profiled | **marginalized** | true |
|---|---|---|---|
| `b_1` | `-3.4 sd` | `0.97810 +/- 0.02016` -> **`1.09 sd`** | `1.0` |
| `b_delta` | `-2.6 sd` | `0.81480 +/- 0.03371` -> **`0.44 sd`** | `0.8` |
| `b_delta2` | `-43.4 sd` | `0.23909 +/- 0.02108` -> `2.89 sd` | `0.3` |
| `b_s2` | `+9.5 sd` | `0.16555 +/- 0.07156` -> **`0.48 sd`** | `0.2` |
| `b_lap` | `-102.9 sd` | `0.00028 +/- 0.42281` -> **`0.24 sd`** | `0.1` |

Four of five parameters land inside `1 sigma`; `b_lap` improves by `429x` in sigma and `b_delta2`
by `15x`. **So the deliverable is a marginalized parameter posterior, the field is a nuisance, and
the estimator question that occupied this document is settled: neither MAP nor a within-basin
posterior mean of the FIELD is the answer; the answer is the marginal over it.** Gates J0-J3, B2g
and B3g all pass.

**J4 and J5 have both since returned, and both FAIL. Neither retracts anything above; together
they bound it precisely.** Read the three results as one statement:

* **The estimator is right.** Unbiased over `30` independent realizations (every pull mean within
  `2.0 se`, `b` means within `1.5%` of truth) and its NOISE-induced variance is calibrated to
  `0.5%` over `500` fixed-truth realizations (pull widths `0.951-1.003`).
* **The error bars are too small for the field-dominated parameters.** J5 at `N=30` on a corrected
  mock: `b_1` -- the one noise-dominated parameter -- is exactly calibrated (width `1.023`), while
  `b_delta2`, `b_s2` and `b_lap` under-cover by `1.6-2.0x` (`5.0-7.6 se` above `1`).
* **Basin identity is the demonstrated mechanism of the right kind.** J4: three chains, identical
  data, all equilibrated, disagreeing by up to `4.14 sigma` on exactly `b_delta2` and `b_s2`. The
  arms are NOT equally wrong -- the reconstruction-initialized basin puts all five parameters within
  `1.55 sigma`, against `6.35` (ladder) and `9.33` (MAP descended from the TRUTH field). The
  quantitative attribution does not close, though: `1/sqrt(1-f)` from J4's between-basin shares
  predicts `1.62/3.33/2.58/1.44` against J5's measured `1.311/1.858/1.643/1.975`.

So the deliverable is a marginalized posterior **plus a treatment of the basin -- and as of J7,
NOTHING TRIED SO FAR SUPPLIES ONE.** Three starts fail (truth `0.43` but not deployable;
reconstruction `0.03`; reconstruction+MAP `0.00`) and the only deployable pool fails too (`0.20`,
means `12-14 se` off). The pools that looked good (`0.90`, `0.83`) both contain the truth arm and
are diagnostics, not estimators. The sharper statement the numbers support: **every data-derived
start lands in a region biased the SAME way**, on the same three field-dominated parameters and
with the same sign, because the reconstruction and its MAP carry essentially no mode-weighted low-`k`
phase (`r[modew] = 0.025-0.038`). That is not a pick-the-right-basin problem; it is a systematic
shared by everything the data alone can construct, and it points at basin-crossing SAMPLING rather
than at another start. Detail below. J6 tested the cheap option and it FAILS: starting from the reconstruction ALONE is worse than starting
from the truth field on every axis -- biased (`b_lap` pull mean `+3.80`), under-covering to `3.96`,
and recovering all five parameters within `2 sigma` in `1` realization out of `30` against `13/30`.
It also corrects a piece of reasoning committed to earlier here: J4's winning arm was
`recon -> MAP -> displace`, and dropping the MAP step on the strength of "MAP is the wrong
estimator" is what broke the pipeline. So basin SELECTION currently has no supported candidate --
the one start that has ever looked good (`1.55 sigma`, J4's RECONMAP) rests on a single realization
and is now the next thing to run at `N=30`. Basin MARGINALIZATION is the only mechanism with
multi-realization evidence: pooling repairs the worst width from `3.96` to `1.02`, at `k` times the
cost and with a centre only as good as the worst arm in the pool.

**A by-product of J6 worth its own line: HEADLINE 1's anti-correlation is now a 30-realization
paired measurement, not an anecdote.** The recon arm reaches a LOWER `-lnP` than the truth-start arm
in `21/30` realizations (mean gap `-109` nats, and `135` nats below the TRUE field on average) while
having the worse worst-parameter pull in `25/30`. Paired:
`Spearman r(delta -lnP, delta worst|pull|) = -0.446, p = 0.0136`; sign test `20/30`, `p = 0.049`.
**The arm that fits better has the worse parameters**, measured on sampled posteriors across
realizations.

**One correction underneath all of this, found late and worth reading before the numbers above.**
`heft_prior.draw_prior_s_hat` produced arrays that were not any real field's rfft, halving the
power on the `kz in {0, Nyq}` planes -- `1.56%` of total prior power but a `22%` deficit in shell 1.
The mock's truth field was therefore NOT a draw from the inference prior (`6.2 sigma` atypical),
which retracts this document's earlier exclusion of that exact candidate. Fixed and re-gated; J5
was rerun from scratch on the corrected mock, and the rerun is what shows `b_1`'s under-coverage
was the bug (`1.516 -> 1.023`) while the other three survive it.

**CORRECTION to the error bars in that table, and it was my own estimator, not the model.** The
first version of this table quoted `b_1` at `0.97810 +/- 0.00503 -> 4.36 sigma` and called it a
precision artefact. Both halves were wrong. `bs[:, i]` in the sampler is the CONDITIONAL posterior
mean of `b_i` at each field sample, so `bs.std()` is only the between-sample scatter. The law of
total variance says

    Var[b] = Var[E[b|x]] + E[Var[b|x]],

and the second term was computed at every single sample by `b_conditional` and then **discarded** --
the sampler bound it to a variable named `bsd` and never used it. Including it moves `b_1` from
`0.00503` to `0.02016` and from `4.36 sigma` to `1.09 sigma`; the other four move much less, because
the dropped term is largest exactly where the conditional posterior is wide relative to how far the
field moves the estimate. `b_1` is the extreme case: `O_1` is `ones_like(delta_Lf)` ADVECTED, i.e.
the matter density field, so `b_1` is the overall amplitude, which the field barely moves and the
noise sets almost entirely. Fixed in `heft_p3_1_joint_sampler.py`, which now reports `sd_betw`,
`sd_cond` and `sd_TOT` side by side plus the variance split, and saves `joint_bsd_s*.npy`.

**The `4.36 sigma` was then diagnosed a second way, because the critique's own reading of it was
that it looked SYSTEMATIC rather than imprecise, and that reading deserved a real test rather than
an argument.** The evidence for a systematic was a coincidence: J2 (marginalized, at the true
field) gave `0.97749 +/- 0.01952` and A.2 (the joint chain) gave `0.97810`, central values agreeing
to `0.06%` and both `2.2%` low -- and since `T(k) = 1 - c1 k^2 - c2 k^4` has no constant term, a
scale-independent amplitude offset cannot be absorbed by the sampled nuisance and must land
entirely on `b_1`. That last step is correct. The inference from the coincidence is not, for a
reason that is obvious once stated: **J2 and A.2 share the same noise realization and the same
truth field.** J2 is exactly the conditional posterior at `s_true`, and A.2's field samples hover
near `s_true`, so the two MUST agree. Two measurements of the same draw agreeing says nothing about
whether that draw is typical.

`investigations/heft_p3_1_b1_systematic.py` settles it in two parts, run at the A.2 configuration
(`RES=64`, `BOXSIZE=200`, `budget_frac=0.2`, `n_bar=3e-4`) -- verified to BE that configuration by
reproducing J2's `0.97749` to five decimals on the same seed, after a first attempt at
`BOXSIZE=500`/`budget_frac=1.0` gave `0.99518 +/- 0.00513` and did not correspond to the number
under test at all. The sd ratio is the tell and it is exact: `0.01952/0.00513 = 3.81` against
`(500/200)^{3/2} = 3.95`, i.e. the same measurement at two noise levels.

*Part 1, the configuration assertion the critique asked for, in a sharper form than a config diff.*
The mock is `forward(s_true) = sum_i b_true_i dep_i`, composed in REAL space with no `T(k)`; the
fit's model at `(c1, c2) = (0, 0)` is `sum_i b_i irfftn(T_k rfftn(dep_i))` with `T_k == 1`. These
are the same expression, so on NOISELESS data the normal equations must return `b_true` exactly.
They do: worst relative error `1.46e-13` (`b_1` itself `7.3e-15`), and
`max|forward(s_true) - sum_i b_true_i dep_i| = 1.79e-12` against an rms of `3.89`. The whitening
round trip `x2s(s2x(s_true))`, which is part of the mock-vs-fit path because the mock uses `s_true`
directly while the fit's operators come from the round-tripped field, is **bit-identical** (`0.0`).
`budget_frac`, `mask_frac`, cosmology, `A_END`, `LAM`, `WORDER`, `N_BULLFROG_STEPS` and the
`<O>` subtractions are single-sourced module constants that both paths close over, so there is no
second value anywhere to differ. **No scale-independent amplitude offset exists to land on `b_1`.**

*Part 2, fixed truth and 40 independent noise realizations,* `b` marginalized exactly each time (no
chain, no equilibration -- `marginalize_b` is closed-form):

| operator | mean over noise | scatter (measured) | mean sd (predicted) | true | pull mean | pull sd | operator variance |
|---|---|---|---|---|---|---|---|
| `b_1` | `+1.001485` | `0.019649` | `0.019522` | `1.0` | `+0.076` | `1.006` | `1.800e+00` |
| `b_delta` | `+0.800158` | `0.015364` | `0.020411` | `0.8` | `+0.008` | `0.753` | `4.922e+00` |
| `b_delta2` | `+0.298919` | `0.007192` | `0.007606` | `0.3` | `-0.142` | `0.945` | `1.325e+01` |
| `b_s2` | `+0.204398` | `0.022022` | `0.021323` | `0.2` | `+0.206` | `1.033` | `1.110e+00` |
| `b_lap` | `+0.102929` | `0.065317` | `0.075169` | `0.1` | `+0.039` | `0.869` | `1.303e-01` |

**Extended to `N = 500`, which settles the one loose end above.** The per-realization cost here is
only an `rfftn` and a `5x5` solve -- `dep_true` is computed once, outside the loop -- so `500`
realizations cost essentially nothing beyond the single forward pass, and were run on CPU while J5
occupied the GPUs (reproducing seed 1000's `0.977503` bit-for-bit against the GPU run, a free
platform cross-check):

| operator | mean over noise | scatter | predicted sd | pull mean | pull sd (`N=500`) | pull sd (`N=40`) |
|---|---|---|---|---|---|---|
| `b_1` | `+1.000582` | `0.019424` | `0.019522` | `+0.030` | `0.995` | `1.006` |
| `b_delta` | `+0.800003` | `0.020307` | `0.020411` | `+0.000` | **`0.995`** | `0.753` |
| `b_delta2` | `+0.299705` | `0.007616` | `0.007606` | `-0.039` | `1.001` | `0.945` |
| `b_s2` | `+0.201273` | `0.021439` | `0.021323` | `+0.060` | `1.005` | `1.033` |
| `b_lap` | `+0.098570` | `0.071624` | `0.075169` | `-0.019` | `0.953` | `0.869` |

`b_1`'s mean is `1.000582 +/- 0.000869`, **`0.67` standard errors from the truth**. All five pull
means sit within `+/-0.06` and all five widths within `0.95-1.01`, against `se(width) = 0.032` at
this `N`. **So the marginalized `b` posterior is exactly calibrated at the true field, and the
`b_delta` over-coverage flagged at `N=40` was a fluctuation** -- `0.753 -> 0.995`, precisely as its
own `2.2 sigma` deviation implied. That watch item is retired rather than carried into J5, which
matters because J5 at `N=30` would never have had the power to resolve it: the useful move was to
notice that the expensive part of this test is amortized and simply buy `12x` more realizations.

At `N=40` the same numbers read `1.001485 +/- 0.003107`, i.e. `0.48` standard errors -- consistent,
and the larger run is quoted above. Seed 1000, the realization every quoted number in this
document was measured on, gives `0.977503`: an ordinary `1.15 sigma` low draw. The predicted error
bar is calibrated (measured scatter `0.019649` vs predicted `0.019522`, ratio `1.006`; pull width
`1.006`), and all five pull means sit within `+/-0.21`. **So `b_1` carries no systematic, the
headline table has no systematic in it, and the `2.2%` offset was one unlucky noise draw seen
twice.** `b_delta`'s `N=40` pull width of `0.753` was briefly flagged here as possible
over-coverage (`2.2 sigma` from `1.0` at that sample size); the `N=500` table above resolves it as a
fluctuation (`0.995`) and it is not carried forward.

Per the critique's standing rule, the operator variance is quoted alongside every `n sigma` above:
these are all measured at the TRUE field, where no shell is power-suppressed, so the sigmas ARE
comparable here -- the rule bites for numbers measured at a MAP, which is why Item 2's `50-113
sigma` were themselves understated.

Two mechanism findings underneath this, both of which required separating power from phase: `b_lap`
was POWER-driven -- the MAP has essentially no power above `k ~ 0.3` (`0.227 -> 0.0003` per dof
against the truth's `1.0`) and `O_lap ∝ k^2 delta` is built from exactly those scales -- so
typical-set field samples fix it outright. `b_delta2` was PHASE-driven (correcting the power alone
does not move it), and marginalizing recovers most of it anyway by averaging over phase
realizations, which no single-field diagnostic could have shown. An earlier attribution of both to
the `T(k)` degeneracy was **wrong**: `b_lap` is still `-102.9 sigma` with `c1` forced to zero.

**HEADLINE 2 -- THE PLACEHOLDER/REALISTIC BOUNDARY, which organizes everything else here.** Real
DESI-like tracer noise (`Var(delta) = 1/(n_bar dx^3)`) is `2.3x`-`1161x` LOOSER than the
`noise_frac = 1e-1` placeholder against which every optimization result in this document was
measured. At realistic LRG noise, checked across seeds: the taper and the hard band mask differ by
`0.008%`, an initializer and a truth start by `0.037-0.95%`, and the hard-mask ladder's cross-seed
spread collapses from `172%` to `0.19%`. **SCOPED, per the correction section below: what dissolves
at realistic noise is the `-lnP` SPREAD ACROSS STARTS and the hard mask's cross-seed variance -- NOT
the existence of distinct basins.** Separate local minima with `1528`-nat barriers and up to `27`
phase points of difference survive at realistic noise, so the band ladder remains the operative
basin-selection mechanism rather than becoming obsolete. The claim that the multimodality is
wholly a placeholder artefact was itself inferred from `-lnP` percentages -- the metric HEADLINE 1
says does not determine phase -- and is partially retracted. `F ∝ 1/noise_var`
is now VERIFIED exact (4 decimals, 20 cells, over a `1161x` noise span), placing the `F(k) = 1`
phase-recoverability ceiling at `0.673`/`0.467`/`0.386`/`0.226` h/Mpc for BGS/ELG/LRG/QSO-like
densities under a POISSON assumption, and dropping `kappa` by `30x` (LRG) to `438x` (QSO).
**Updated with a MEASUREMENT of the actual stochasticity** (AbacusSummit `M > 1e13` halos at
`z=0.2`, `n_bar = 3.899e-4`): the sample is SUB-Poissonian (`alpha0 = 0.66`, arm A / `0.56` after
removing `delta^2` and `s^2`) and its `P_eps` DECREASES with `k` (`p_eps2 < 0` in every mass cut and
both estimators), both of which push the ceiling UP -- **`0.386 -> 0.456` h/Mpc, an `18%`
improvement**, of which `+4%` is the sample's true density and `+13%` the sub-Poissonian amplitude
and negative slope. So the Poisson noise used throughout this document was pessimistic, and
`k_max ~ 0.456` is the number the target configuration should use.
**The `F(k)=1` ceiling is also ROBUST to getting the noise model wrong**: the measured
`d lnF/d lnk = -6.31` at the crossing means the reach scales as `A^(1/6.31)` under a uniform noise
rescale, so a `2x` amplitude error moves it `11%` and the `p_eps2` sign ambiguity `~1%`. The
stochasticity model therefore controls per-shell FIDELITY near the limit (a `2x` amplitude error
costs the outermost usable shell `27%` of its retained amplitude), not the reach number. At realistic noise the binding
constraint is that INFORMATION CEILING, not the optimizer. **Build for the ceiling, not for the
landscape** -- which makes the noise model, not the forward model, the thing whose accuracy now
determines the science reach.

**The initializer/ladder programme, honestly framed.** An earlier framing here read it as
"solving a problem the realistic likelihood does not pose"; the multimodality measurement below
does not support that, because basin selection still matters at realistic noise -- it just stops
showing up in `-lnP` percentages. Read what follows as (i) a characterization of the placeholder
regime's much larger effects, (ii) the durable methodological contribution (the six-realization
variance protocol), and (iii) a basin-selection mechanism that is still needed.

**The initializer problem, reframed twice in one session -- and the second reframing is the useful
one.** (1) A reconstruction initializer WAS built and does beat the Wiener filter's per-shell
`cos(dphi)` -- but only the variant built entirely FROM the Wiener filter rather than from the data:
the raw-data version wins 5/5 shells at three resolutions on NOISELESS data and collapses to 0/5 on
noise-dominated data, because `Psi ~ i k/k^2 delta` hands white measurement noise a `1/k^2`
displacement power, worst exactly at the low `k` the displacement lives at. Carried at the WF's own
amplitudes (never tuned on a scalar -- that mistake cost three separate arms) it closes `79.3%` of
the WF-to-truth `-lnP` gap and beats the WF's phase in shells 2-5. (2) **But the `k_max` LADDER,
from a COLD start with no information at all, closes `93.2%` of the same gap and beats the
WF-initialized MAP by `39%` on `-lnP` and on phase in shells 3-5** -- with `CARRY OK` at every
stage (every inherited shell's `med|dphi|` improved monotonically, never merely held). Combining
the two (ladder FROM the WFRECON start) is better still, and adding a TAPER in place of the hard
band mask -- the single most valuable change tested this session -- gives the track's best
deployable result: `-lnP = 2.0914e4`, closing `95.2%` of the WF-to-truth gap, with
`cos(dphi) = 0.793/0.978/0.954/0.858/0.539` against the truth start's
`1.000/1.000/0.996/0.926/0.577`. **A wide enough taper makes the initializer redundant**: a COLD
tapered ladder lands `0.4-1.4%` behind that and beats it in shell 1 at one of two seeds. The taper
width saturates by `~6`; an equal-budget control (240 cold iterations at full `k`, matching the
ladder's 4x60) reaches only `5.6376e4`, so the ladder's advantage is the band schedule and not the
iteration count. **Verified across SIX truth realizations, and the taper's real value is VARIANCE
rather than the mean: the tapered ladder lands within a `13%` total range across seeds
(`1.953-2.211e4`, sd `4.2%`) while the hard mask spans `172%` (`2.481-6.750e4`, sd `46.3%`) -- an
`11x` difference in relative spread -- and the hard mask produced 7 CARRY failures across 4 of its
6 runs to the taper's 0 in all six.** The `15-71%` mean advantage is a symptom of averaging over
the hard mask's failures; the finding is that the taper makes the ladder RELIABLE, which is what a
method used for inference actually needs. Corollary: **the hard-mask numbers elsewhere in this
document are single draws from a wide distribution and should not be compared at face value.**

**Scoped restatement of the above, for the ladder/taper block specifically**: every lever in it
matters only in the tight-likelihood regime (see HEADLINE 2). The durable contribution from that
work is not the ladder or the taper but the METHOD -- a six-realization protocol that distinguishes
a real improvement from a lucky draw, and which found that the hard mask's apparent competitiveness
was an artefact of single-seed reporting. That protocol is what should be applied to every future
arm in this programme, including the sampling work that now supersedes the MAP work it evaluated.

**The P3.1 gate itself needs restating**: `r>0.999`/`|A−1|<1e-3` asks the MAP to EQUAL the truth,
which is only correct as `noise_frac → 0` — at finite noise the MAP is *supposed* to be shrunk. The
testable form is "does the MAP sit where the model predicts," and implementing it produced a second
finding: measured shrinkage exceeds the mean-diagonal-Fisher prediction by **150–2920×**, because a
Hutchinson probe measures the MEAN eigenvalue while shrinkage `E[1/(1+λ)]` is dominated by the
SMALLEST (Jensen). The gate's form is right; its predicted value must not come from a mean.

**Sampling, and a survey window (§30-§32, the newest sections).** The single-box HEFT RSD success
became an HMC posterior over the initial phases (§30: shell-Fisher mass at the MAP, mean = MAP at
`k < 0.15`, prior draws above `k ~ 0.3`). With half the PERIODIC box masked (§31, ATLAS's
mask-through-`N^-1` likelihood) the observed side is constrained and the unobserved side is
prior-like on small scales, but its largest modes are PINNED by the periodic geometry (unobserved
slab with data on both faces: per-region Fisher `960 / 45` at `k < 0.058 / 0.058-0.133`, a
degenerate valley costing `2600-7900` nats to cross, §31.7); unobserved-block HMC moves with long
trajectories take a chain to that pinned configuration and mix everything else, so the sampler is
not the limit there -- the geometry is. **On the NON-PERIODIC forward model (§32: a 250 Mpc/h
footprint cube inside a 500-750 Mpc/h super-box, galaxies from one open `run_chunk` with 2LPT
ghosts) the unobserved region more than ~100 Mpc/h from the footprint is FREE at every wavelength
shorter than the footprint** (far-region Fisher `0.57 / ~0`, posterior std `0.98-1.00` of the
prior's, mean uncorrelated with the truth, decorrelating in 4-20 iterations at a step five times
the periodic chain's), wavelengths longer than the footprint are 80% free, the data reach only
the ~50 Mpc/h buffer zone, and two unobserved-side starts agree shell for shell. **Standing rule:
a survey-window inference uses §32's geometry, gated by the distance-banded Fisher table, never a
half-masked periodic box.**

## P0 — compute

Not started. P0.1 (`s3` fusion) and P0.2 (gradient checkpointing) are true optimizations, needed
only at the production scale (`RES_PARTICLE=512`/`RES_PM=768`) this document's own P1.1 test
deliberately avoided. Not blocking anything done so far.

## P1 — end-to-end gradient validation

### Survey (pre-P1.1): what existed, what didn't

Before writing anything new, surveyed the existing HEFT forward-model code
(`heft_common.py`, `heft_operators.py`, `heft_forward_run.py`,
`abacus_realphase_wholebox_vs_abacus_res768.py`) to find the actual assembled pieces and confirm
PHASE_INFERENCE.md's own claim ("nothing in this program has ever taken a gradient through the
full chain"). Confirmed true by direct grep (`jax\.grad|jax\.value_and_grad|jax\.checkpoint|jax\.
remat` across every `heft_*.py`: zero matches).

Found: no single differentiable forward-model function existed. The production pipeline
(`heft_forward_run.py`) is five pieces glued together for a specific, non-differentiable use
case (build once, cache to disk, discard gradients):

1. IC → linear field: reads a CACHED real-Quijote-phase `gp_grid_512.npy` from disk — never a
   function of an arbitrary trial field.
2. Dynamics: `run_no_split_lowmem_fp32safe` — a memory-engineered variant of the project's
   `hyppm.driver.run_no_split`, carrying `jax.block_until_ready`/`gc.collect()`/Python-level
   `assert`s on traced values throughout (all needed for its own 452M-particle production use
   case, all incompatible with being differentiated as written).
3. Bias operators (`heft_operators.build_operators`): pure numpy, not JAX at all.
4. Advection/deposit (`heft_operators.advect_operators`): already JAX + `discodj`'s
   `custom_vjp`-differentiable `scatter`, EXCEPT the final line casts the result to numpy
   (`onp.asarray(mesh)`), which alone blocks any gradient from flowing through it.
5. Composite (linear combination of operators by bias coefficients): not written as reusable
   code anywhere; assembled inline, ad hoc, in each results script.

Also found: a genuinely reusable, ALREADY-VALIDATED building block from a different investigation
track in this same repo — `local_2lpt.fft_2lpt(delta_ini, boxsize)`, a pure-JAX, differentiable
`delta_ini -> (psi_1, psi_2_ex)` Zel'dovich/2LPT map, confirmed elsewhere in this project to match
`DiscoDJ`'s own `dj._lpt.psi["psi_1"]`/`["psi_2_ex"]` to floating-point roundoff. This closed the
"differentiable IC -> displacement" gap without writing anything new.

### Built and verified: `heft_operators_jax.py`

Mechanical JAX ports of the two numpy/cast-blocked pieces above, each verified against the
production numpy version on a random field before being trusted in any gradient chain
(`heft_p1_verify_operators_jax.py`, `heft_p1_verify_advect_jax.py`, RES=8-32, CPU):

| piece | forward value vs numpy | `jax.grad` vs FD |
|---|---|---|
| `build_operators_jax` (5 bias operators) | max rel diff `~4e-16` to `2e-15` | mean/max FD rel err `9e-8`–`7e-6` (3 random voxels) |
| `advect_operators_jax` (TSC advect/deposit) | max rel diff `~3e-16` to `1e-15` | grad w.r.t. **particle displacement** `psi`: FD rel err `1e-7`–`1e-9` (4 random particles/components) |

The `advect_operators_jax` check is the more important of the two: PHASE_INFERENCE.md's own P1.2
names the deposit as "the most likely culprit" for a gradient bug, specifically because scatter
operations can have subtle position-gradient behavior. Tested directly, not assumed — cleared.

### Built: `heft_diff_forward.py` — the first end-to-end differentiable HEFT forward model

```
s_hat (rfft coeffs)
  --irfft-->            delta_L
  --fft_2lpt-->         psi_1                      (Zel'dovich; psi_2_ex unused, grad_inv_mu2=0)
  --hyppm.driver.run_no_split-->   x_final, pi      (BullFrog dynamics, check_momentum=False)
  --(x_final - q)-->    psi_total                  (no periodic wrap; see caveat below)
delta_L --build_operators_jax-->  5 Lagrangian bias operator fields
(ops, psi_total) --advect_operators_jax-->  5 deposited Eulerian fields
  --composite (fixed b_i)-->      d_g
  --Gaussian log-likelihood (fixed noise)-->  lnL
```

Uses `hyppm.driver.run_no_split` (the project's current, validated, "pure and jit/scan-able"
no-split architecture), **not** `run_no_split_lowmem_fp32safe` — same underlying physics, but the
lowmem variant's memory-engineering instrumentation would need stripping before it could be
differentiated at all, and none of that engineering is needed at the small scale this test runs
at. Test config: `RES=16`, `BOXSIZE=200 Mpc/h` (not the production `512`/`1000`/`768` — a
correctness check, not a production run), `N_BULLFROG_STEPS=2`, Quijote fiducial cosmology via
`heft_common.build_cosmo()`.

**Known, deliberate simplification, flagged not hidden**: `psi_total` skips `heft_common.wrap_pm`
(the project's own minimum-image periodic wrap, `d - boxsize*round(d/boxsize)`), whose `round()`
is not differentiable at the wrap boundary. Safe at this test's tiny displacement scale (no
particle approaches half the box size); will need addressing before any production-scale test
where wrapping is actually exercised.

### P1.1 gate: the finite-difference check, and the eps-tuning catch

`heft_p1_1_fd_gate.py`: 20 random `s_hat` (rfft) modes, both real and imaginary parts (40 probes),
`jax.value_and_grad(loglik)` vs central finite differences.

**Sign-convention discovery (empirical, not assumed)**: rather than trust a recalled JAX
convention for `grad` of a real-valued function of a complex input, every probe tested BOTH
`+/-Re(grad)` and `+/-Im(grad)` against each perturbation direction and reported the best match.
Result, consistent across all 40 probes with zero exceptions: real-part perturbation matches
`+Re(grad)`; imaginary-part perturbation matches `-Im(grad)`. Used as the fixed convention from
here on.

**First run, `eps=1e-4`: FAIL**, `max_rel_err=6.5e-3`. Every large-signal probe (`|FD|` from
`~0.03` to `~30`) already passed by 2-6 orders of margin (`1e-6`–`1e-8`); every failure was at a
SMALL-signal probe (`|FD| ~ 1e-4`–`3e-3`).

**Diagnostic, `heft_p1_1_eps_scan.py`**: re-probed the 3 worst-offending (mode, part) pairs at
`eps in {1e-2, ..., 1e-7}`. All 3 show the same pattern — error monotonically WORSENS as `eps`
shrinks (e.g. mode `(8,2,0)` real part: rel err `3.2e-5` at `eps=1e-2` -> `1.8` at `eps=1e-7`),
with no truncation-error floor visible anywhere in this range. This is the textbook signature of
float64 cancellation noise dominating the FD estimate for a small true derivative computed as a
tiny difference of two `~1e4`-magnitude log-likelihood evaluations — not a sign of a broken
analytic gradient.

**Re-run, `eps=1e-2`: PASS.** `max_rel_err=6.501e-5` across all 40 probes (worst 3 probes from
the failed run now at `2.6e-7`–`4.3e-5`) — comfortably under the `1e-4` gate, with every other
probe unchanged (still `1e-8`-`1e-10`, confirming the larger `eps` did not introduce new
truncation error at the large-signal end).

**Verdict, stated per PHASE_INFERENCE.md sec 13's own rule** ("a metric must have an analytically
known limit, checked before use"): the analytic limit for a correct gradient is exact agreement
with a sufficiently-precise finite difference; the noiseless limit was reachable (`eps=1e-2`) and
the gate passes there. P1.1 is **PASS**, not provisional.

## P3 — MAP on a self-consistent mock

### P3.1 — noiseless closure: three real engineering obstacles hit and fixed, in order

First real OPTIMIZATION run in this program (P1/P2 only ever checked gradients/likelihood
values). Whitened variable `x_hat` (P2.2), Adam (`optax`), starting from a fresh
`draw_prior_s_hat` draw (not near truth -- tests genuine optimization).

**Obstacle 1 -- jit/trace crash.** First attempt wrapped `jax.value_and_grad` in an outer
`jax.jit` for speed. Crashed immediately: `hyppm.driver.run_no_split`'s own `bullfrog_schedule`
calls `onp.asarray()` internally, which fails on a traced (abstract) value under an ENCLOSING
jit -- `run_no_split` was never designed to be entered from inside an outer jit. Every earlier
P1/P2 script in this program called `jax.grad` unwrapped and worked; reverted to that pattern.

**Obstacle 2 -- optimizer divergence from a too-sharp likelihood.** With the jit removed but
`noise_var` set to `Var(d_target)*1e-6` (an attempt at literally "noiseless"), the loss DIVERGED
(`4.4e9 -> 5.7e9` over 20 iterations, `mean_r(k)` stuck near 0). Root cause: this recreates,
almost exactly, the near-noiseless-likelihood pathology a DIFFERENT investigation track in this
same session already diagnosed at length (a genuinely near-zero noise level makes the likelihood
razor-sharp/near-degenerate -- not a well-posed optimization landscape). Fixed by reading P3.1's
own "no shot noise" as "no ADDITIONAL Poisson noise on top of a declared precision" (that
additional degradation is P3.2's job) rather than literally zero variance -- reused the SAME
SNR~1 placeholder already validated in the corrected P1.3 check, lowered the learning rate
(`0.05->3e-3`), and added `optax.clip_by_global_norm` as a standard safeguard against the
already-measured (P1.3) 1e4x anisotropy in likelihood curvature across k-shells.

**Obstacle 3 -- host memory crash from uncompiled repeated calls.** With obstacles 1-2 fixed, the
loss decreased cleanly through iteration ~30 (`6422->6390`), then started WORSENING again
(`6390->6411` by iteration 50, `r(k)` still creeping toward truth throughout) -- a second,
milder instability -- before an outright crash at iteration 51 (`LLVM compilation error: Cannot
allocate memory`). Checked node memory directly before assuming anything about the cause: `203GiB
free of 251GiB` -- NOT a system-wide crunch. Root cause: `jax.grad` was calling the plain
(un-jitted) `hyppm.driver.run_no_split` fresh, EAGERLY, on every one of 50+ iterations -- each
call triggers its own XLA/LLVM compilation that is never reused, accumulating compiled-artifact
memory inside the single long-lived Python process (a per-process, not system-wide, resource
exhaustion). **Fixed by swapping in `investigations.run_no_split_jitted.run_no_split_jitted`**
-- an exact, `functools.lru_cache`-cached, jit-compiled duplicate of `driver.run_no_split` already
built and speed-verified (`~3.8x`) in a DIFFERENT investigation track in this project, computing
the (non-differentiable) schedule OUTSIDE the jitted region so it doesn't hit obstacle 1's own
trap. **Re-verified the P1.1 gate still passes after this swap** (regression check, not assumed):
`max_rel_err=2.8e-5` (even tighter than the original `6.5e-5`, consistent noise-level variation,
not a real difference) -- confirms the swap changes nothing about correctness, only compilation
behavior. `heft_diff_forward.py`'s `make_forward`/`make_forward_deposited` now use this jitted
version by default.

**Obstacle 4 -- Adam itself is the wrong tool here, not just its hyperparameters.** Re-ran with
the jitted forward model (confirms speedup: `~3.5s/iter` vs `~9.2s/iter` on CPU unjitted, roughly
matching the already-measured `~3.8x`) and a cosine-decay LR schedule targeting Obstacle 2's own
"finds a minimum then drifts away" pattern. **Same qualitative failure, slightly worse**: loss
again bottoms out near iteration 30 (`6389.9`) and again rises monotonically after
(`6456` by iteration 70, vs `6411` at iteration 50 in the fixed-LR run) -- the cosine schedule
decays too slowly over `N_ITERS=300` to have meaningfully lowered the LR by iteration 30-70,
where the instability actually lives. **This is the third time hitting essentially the same
wall with three different fixed-schedule variants (LR=0.05, LR=3e-3 fixed, LR=3e-3 cosine-
decayed) -- no longer read as a hyperparameter-tuning problem.** The real cause is almost
certainly the SAME anisotropy P1.3 already measured directly: likelihood curvature spans `~1e4x`
across k-shells even at this declared noise level, and a single SCALAR step size (however
scheduled) cannot simultaneously be small enough for the stiffest (low-k) directions and large
enough to make real progress in the softest (high-k) ones -- Adam's own per-parameter adaptive
scaling operates per rfft-voxel, not per k-shell, and does not appear to be resolving this on its
own within the iteration counts tried.

**Well-motivated next step, NOT yet built**: a Fisher-diagonal mass/preconditioner for the
optimizer step, mirroring the pattern a DIFFERENT investigation track in this same session
already built and validated for HMC (`fisher_mass_matrix_lib.measure_fisher_diagonal`/
`build_mass_hat`: central-FD curvature probes at a handful of k values, log-log-interpolated
onto the full grid, used to precondition the step). Not a direct import -- that library's own
`diagonal_mode` probes a REAL-valued `(res,res,res)` array; this program's own `x_hat` is complex
rfft-space `(res,res,res//2+1)`, so the probing direction needs adapting, not just the function
reused verbatim. Flagged as the clear, well-precedented fix; not attempted yet in this session.

## Standing lessons this program adds

- **Scan `eps` before trusting a failed FD-vs-analytic gradient gate.** A single fixed step size
  is not safe across modes/parameters spanning a wide range of true-derivative magnitudes — see
  the P1.1 catch above. Applies to every future finite-difference check in this program (P2, P3).
- **Reuse before rebuilding, across investigation tracks in the same repo.** `local_2lpt.fft_2lpt`
  (built for a different program) closed P1's "differentiable Zel'dovich step" gap outright;
  checked for reusable pieces before writing anything new.

### P1.3 — gradient-norm sanity

`heft_p1_3_gradient_norm_sanity.py`: `P_lin(k)` built via the same DiscoDJ pattern already
established and empirically verified elsewhere in this project (`sampler_premise_posterior.
build_p_target_grid`'s own `with_linear_ps(transfer_function="Eisenstein-Hu").
evaluate_linear_ps(a=1.0, k)`, `Var(delta_hat(k))=P(k)*res^6/boxsize^3` convention) -- rebuilt
locally with `heft_common.QUIJOTE_COSMO_KWARGS` rather than imported directly, since the original
is hardcoded to a different investigation track's own cosmology (exactly the cross-track
cosmology-mismatch bug that file's own docstring warns about). `log_prior(s_hat) = -0.5*sum(
weight*|s_hat|^2/(P_lin*norm))`; `jax.grad` of both prior and likelihood at the same `s_hat_start`
used in P1.1, aggregated (`sum|grad|^2`, per this project's own "aggregate before ratioing" rule)
in 8 log-spaced k-shells spanning `[k_F, k_Nyq]=[0.031, 0.252]` at this test's scale.

**Result: the LIKELIHOOD dominates the PRIOR by 7-12 orders of magnitude, at every single
k-shell** (ratio `3.5e7` at the highest-k shell to `1.3e12` at the lowest; total `1.78e8`). This
is not the specific failure mode P1.3 warns about ("if the prior term dominates everywhere, the
data is not informing the reconstruction") -- it is that pattern's mirror image.

**Two confounds identified before drawing any conclusion, both inherited from P1.1's own
deliberately-arbitrary toy setup, neither a property of the forward model or gradient
machinery**:
1. P1.1's `noise_var` was picked as `5% of Var(d_target) + 1e-6` -- a convenient scalar for
   defining SOME loss to finite-difference-check, not a physically-motivated noise level (real
   shot noise, `P2.1`'s own `1/n̄`, is not yet built). An artificially tiny noise level makes any
   likelihood arbitrarily sharp/dominant by construction.
2. P1.1's test field (`delta_L_true`/`delta_L_start`) was a plain `N(0, 0.05^2)` per-voxel draw,
   NOT actually sampled from the `P_lin(k)` grid this P1.3 check builds -- the two are not
   apples-to-apples, and an amplitude mismatch between them would also skew this ratio.

**Verdict: not yet a finding about the real problem's own prior/likelihood balance -- a proper
version of this check (field drawn from the true prior, declared shot-noise-level noise model)
is naturally P2's own job** (P2.1's likelihood, P2.2's whitened prior), not a P1.3 blocker. P1.3's
own stated purpose (catch a gross, order-of-magnitude MIS-SCALING) is satisfied: nothing here
looks like a units/normalization bug, and the one thing P1.3 explicitly warns about (prior
swamping the likelihood everywhere) is directly ruled out.

P1.2 (stage-by-stage localization) not needed, P1.1 already passed end-to-end. P1.4 (CHEFT
collapse differentiability) out of scope per this whole track's own CHEFT exclusion. **P1 is
therefore complete pending the production-scale re-run this document's own P0 section still owes
(P0.1/P0.2 needed before any full RES_PARTICLE=512/RES_PM=768 gradient check).**

## P2 — likelihood and prior

### P2.2 — the whitened prior

`heft_prior.py`: `log_prior(delta) = -0.5*sum_k weight(k)*|rfft(delta)_k|^2/(P_lin(k)*norm)`
(the SAME already-empirically-validated formula/convention as `sampler_premise_posterior.
make_log_prior`, rebuilt locally with `heft_common.QUIJOTE_COSMO_KWARGS` rather than imported, to
avoid that file's own documented cross-track cosmology-mismatch trap). Whitened variable
`x_hat = s_hat * sqrt(inv_var(k))`, `log_prior_whitened(x_hat) = -0.5*sum|x_hat|^2` -- unit
Gaussian, identity mass matrix, per P2.2's own literal spec. Also provides `draw_prior_s_hat`, a
genuine `P_lin(k)`-consistent mock-field sampler (needed for P3, and to fix a P1.3 confound —
see below).

Verified (`heft_p2_2_verify_prior.py`, RES=16, BOXSIZE=200, Quijote fiducial cosmology):

| check | result |
|---|---|
| round-trip (`s_hat -> x_hat -> s_hat`) | exact, `0.0` |
| `P(k)` normalization (200 realizations, 5 k-bins) | `0.978`–`1.009` (Monte-Carlo noise at this sample size, not a defect) |
| chi-square sanity, `E[-2*log_prior]` vs `dof=4095` | ratio `0.9989` |

All three pass cleanly. The chi-square check also confirms, at this resolution, that
`sampler_premise_posterior`'s own known, explicitly-accepted approximation (treating the full
`kz∈{0,Nyquist}` planes as weight=1 rather than handling only the true self-conjugate corner
points specially) remains negligible here too — inherited, not re-derived.

### P1.3, redone properly with the P2.2 prior — the earlier confound resolved

PHASE_RESULTS.md's own P1.3 section flagged two confounds in that check's likelihood-dominates-
by-1e8x result: an arbitrary, artificially tiny noise level, and a test field not actually drawn
from `P_lin(k)`. Redone (`heft_p1_3_gradient_norm_sanity.py`, updated) with `draw_prior_s_hat` for
both the target-generating field and the start field, and `noise_var` raised from `5%` to `100%`
of `Var(d_target)` (SNR~1 per pixel, still a declared placeholder — P2.1's own real shot-noise
model is not yet built — but no longer artificially tiny by construction).

**Result: a clean, monotonic, physically sensible k-dependence.** The likelihood/prior gradient-
power ratio falls smoothly from `~1.05e4` at the lowest k-shell (`k=0.031-0.041`) to `~1.68` at
the highest (`k=0.194-0.252`, near this small box's own Nyquist) — likelihood still dominates
everywhere tested, but the margin shrinks by 4 orders of magnitude toward high k. This is exactly
the textbook Wiener-filter signature (PHASE_INFERENCE.md's own sec 1.3 `r_W(k)` formula): well-
measured, high-signal-to-noise low-k modes are data-dominated, and the prior becomes
progressively more important as signal-to-noise degrades toward small scales. **Neither of
P1.3's own two named failure modes is present anywhere in this k-range** (prior swamping the
likelihood everywhere; a flat, k-independent ratio that would suggest a units/scaling bug) — this
is now a real, meaningful, unconfounded P1.3 result, not just a "nothing looks broken" gate pass.

| k-shell | lik/prior ratio |
|---|---|
| 0.031–0.041 | 1.05e4 |
| 0.041–0.053 | 1.14e4 |
| 0.053–0.069 | 2.15e3 |
| 0.069–0.089 | 1.34e3 |
| 0.089–0.115 | 2.52e2 |
| 0.115–0.150 | 4.68e1 |
| 0.150–0.194 | 6.91 |
| 0.194–0.252 | 1.68 |

**P1 is now fully complete** (P1.1 pass, P1.2 not needed, P1.3 pass with a physically
interpretable result, P1.4 out of scope), pending only the production-scale re-verification that
depends on P0 (not yet started).

### P2.1 — analytic bias profiling (the likelihood's own composite/nuisance mechanism)

PHASE_INFERENCE.md sec2 names "`b_i` enter linearly -> analytic least-squares profiling at every
likelihood evaluation" as an already-established asset -- true for the existing FORWARD-ONLY
validation pipeline (`heft_h3_fit.py`'s own per-k-bin `onp.linalg.lstsq`/`solve` calls), but that
code is plain numpy, not differentiable, and profiles per-k-bin rather than as an in-line step of
a differentiable likelihood. Built the differentiable version needed for MAP/HMC:
`heft_bias_profile.profile_bias_and_loglik` -- weighted normal equations
(`jnp.linalg.solve`, real-space Gaussian convention matching `heft_diff_forward`'s own), fully
differentiable w.r.t. everything upstream (the deposited operator fields, hence `s`). Added
`heft_diff_forward.make_forward_deposited` (stops before the fixed-bias composite step,
returning the 5 per-operator deposited fields the profiler consumes) alongside the existing
fixed-bias `make_forward`, not in place of it.

Verified (`heft_p2_1_verify_bias_profile.py`, same RES=16/BOXSIZE=200 test config, a genuine
`draw_prior_s_hat`-drawn mock target with known bias `{O_1:1.0, O_delta:0.8, O_delta2:0.3,
O_s2:0.2, O_lap:0.1}`):

- **Noiseless-recovery check (the analytic limit, checked before trusting the metric per sec13's
  own rule)**: profiling `b_hat` at `s_hat=s_true` recovers every coefficient to `4e-16`-`1e-12`
  relative error; `loglik` there is `-8.8e-27` (exactly zero, as it must be for exact recovery).
- **Gradient check** (`jax.grad` of the PROFILED log-likelihood -- a materially different
  computational graph than P1.1's own fixed-bias forward, since it now includes an internal
  `lstsq` solve -- vs finite differences, 8 modes/16 probes, `eps=1e-2` per the P1.1 lesson):
  **15/16 probes pass with `1e-6`-`1e-10` relative error.** The 1 nominal failure is at mode
  index `(0,8,8)` -- the mode sitting at the SIMULTANEOUS `ky`- and `kz`-Nyquist corner at this
  resolution -- where both the FD value (`2.3e-11`) and the analytic gradient (`3.4e-18`) are
  independently at the float64 noise floor, not a real discrepancy (both are ~13 orders of
  magnitude below every other probed gradient at this same `s_hat`). Not chased further with an
  eps-scan (unlike the earlier P1.1 catch) since the near-zero magnitude on BOTH sides is already
  unambiguous, not a case of one large, one small value disagreeing.

**Verdict: the analytic bias-profiling mechanism is verified, exact at the noiseless limit, and
differentiable.** Still needed for a complete P2.1: the declared/measured noise model
(`P_n(k)+1/n̄`, currently a flat placeholder) -- built next alongside P2.3, below.

### P2.1 (Fourier-space) + P2.3 — the `T(k)` transfer nuisance, and its separability from amplitude

Built the Fourier-space version of the likelihood P2.1 is actually specified in
(`heft_bias_profile_fourier.py`): `M(k) = T(k;c1,c2) * sum_i b_i*d_i(k)`,
`T(k;c1,c2) = 1 - c1*k^2 - c2*k^4` (matching P2.3's own literal injection test, `T_inj(k)=
1-c*k^2`, generalized to the "two or three parameters" PHASE_INFERENCE.md sec2 specifies). For
FIXED `(c1,c2)`, the composite is still linear in `b_i` (a `T`-rescaled design matrix), so `b_i`
are still analytically profiled via the same weighted normal equations, now operating on rfft
coefficients. Noise model: still a declared flat placeholder (real P_n(k) not yet wired in).

**P2.3 test** (`heft_p2_3_verify_T_separability.py`): built a mock target by applying a KNOWN
`T_inj(k) = 1 - 3*k^2` (a real, substantial deficit at this test's k-range: `T_inj` from `~0.997`
at the lowest k down to `~0.81` near Nyquist) to the true composite model, at `s_hat=s_true`,
known bias `{O_1:1.0, O_delta:0.8, O_delta2:0.3, O_s2:0.2, O_lap:0.1}`. Grid-searched `c1` over
`[0,6]` (13 points, `c2=0` fixed), profiling `b_i` analytically at each point (only 2 forward
dynamics calls needed total -- the grid itself is 13 cheap linear solves on the same cached
deposited fields, not 13 more dynamics runs).

**Result: a clean, sharply peaked, unimodal log-likelihood curve in `c1`, maximized EXACTLY at
the injected value** (`best c1=3.000`, injected `3.0`; `loglik` there `=-3.0e-23`, i.e. exactly
zero -- perfect noiseless recovery). **The profiled bias vector at the recovered `c1` matches
the true bias to `8.9e-16` relative error** -- every coefficient, machine precision. Away from
the peak the likelihood degrades substantially and smoothly (`loglik=-1941` at `c1=0`, `-2743` at
`c1=6`) even though `b_i` is free to compensate at every grid point -- if `T` and amplitude were
degenerate, a wrong `c1` would cost little (the free bias would absorb it); instead it costs a
lot. **This is a direct, decisive confirmation that `T(k)` and the bias amplitude are separable**
at this configuration, exactly what sec1.1's own argument was betting on ("at fixed cosmology
there is no σ8 to confuse a transfer nuisance with").

**Honest scope**: this is a fixed-`s` (not jointly-optimized), noiseless, single-field test --
the full question (joint MAP over `s`, `b`, `T` under real noise, sec1.1's own P3.4) is not yet
answered, only its simplest, cleanest sub-case. A strong, positive first signal, not the final
word.

### P2.4 — degeneracy audit (quick pass)

The P2.3 grid IS a 1D slice of exactly the nuisance-block conditioning P2.4 asks about. The
curve's own curvature at the peak (`loglik` dropping ~60 from `c1=3.0` to `c1=2.5`, i.e. a
half-width of order `0.1-0.2` in `c1` at this noise level) confirms `c1` is well-constrained, not
flat, at this configuration -- consistent with the separability finding above, not a new result.
A full P2.4 (the JOINT Hessian/conditioning of the whole `(c1,c2,b_1..b_5)` block, not just a 1D
slice through `c1`) is deferred to when `c2` is actually turned on and real noise is used --
doing it properly on today's noiseless, `c2=0`-fixed setup would not be a meaningful conditioning
number (the likelihood is exactly zero at truth, an unrepresentative, singular limit for a
Hessian-based audit).

## A production-code fix, and a follow-up session responding to an external critique

Two small, unrelated fixes first. **`wrap_pm_diff`** (`heft_common.py`): the plain `wrap_pm`
(`d - boxsize*onp.round(d/boxsize)`) is not differentiable and errors outright on a JAX tracer.
Added a `jax.lax.stop_gradient`-based differentiable version -- exact in VALUE (identical formula)
and exact in GRADIENT everywhere except a measure-zero set (the wrap is a piecewise-constant shift
by an integer multiple of `boxsize`; only the shift count itself is non-differentiable, and that's
exactly what gets `stop_gradient`ed). Wired into `heft_diff_forward.make_forward`/
`make_forward_deposited` unconditionally -- a verified no-op at this small test's own scale (fresh
regression check: `heft_p1_1_fd_gate.py` still passes after the change), but it removes a real
blocker for reusing this exact forward model at production scale, where displacements DO exceed
`+/-boxsize/2`.

**P2.3 v2 -- separability re-tested at PRODUCTION-STRENGTH `T(k)`, not the original toy
`1-3*k^2`.** The original P2.3 injected `T_inj(k)=1-3*k^2`, reaching only `T=0.81` at this small
box's own Nyquist -- a real but mild deficit. This project's OWN already-established production
quasi-N-body deficit fit (CLAUDE.md, Abacus track: `T(k)^2=1/(1+(k/0.284)^2.26)`, fit against a
REAL `res_pm=384/z=0.1` measurement vs Abacus ground truth) is both stronger (`T=0.75` at this same
Nyquist) and, critically, NOT in the fitting model's own polynomial family at all (`heft_bias_
profile_fourier.transfer_T` is `1-c1*k^2-c2*k^4`) -- an honest, model-misspecified test, closer to
what a real production likelihood would face. `heft_p2_3_v2_production_strength.py`: injected
`T_prod(k)=sqrt(1/(1+(k/0.284)^2.26))` directly (bypassing the polynomial family for the injection
itself), then grid-searched the FULL 2-parameter `(c1,c2)` model (both "live" this time, not
`c2=0` fixed) against it, profiling `b_i` analytically at each grid point as before.

**Result: a clean, strong confirmation, even under this harder, non-polynomial, production-
strength deficit.** Best fit `(c1,c2)=(5.0,-20.0)`, `loglik=-28.7` there (vs `-3e-23` for the
original in-family test -- nonzero here precisely BECAUSE the true `T` is not exactly
representable by the fitting family, exactly as expected, not a bug); the fitted `T(k;c1,c2)`
matches the true `T_prod(k)` to `max|T_fit-T_prod|=0.0099` across the whole tested range --
tight, given the family mismatch. Profiled bias at the recovered point: `O_1=1.0000` (exact),
`O_delta=0.8065`, `O_delta2=0.2992`, `O_s2=0.2025` (all within a few percent of true), `O_lap=
0.3243` (true `0.1` -- the most degenerate operator, absorbing most of the residual model-
misspecification error, consistent with it being the smallest/least-constrained bias term).
**Separability itself is decisively confirmed, not just approximately true**: the loglik slice
along `c1` (at `c2` fixed to its best value, `b_i` re-profiled at every point) is `-5795` at
`c1=0`, `-1795` at `c1=2.5`, `-28.7` at the peak (`c1=5.0`), `-1599` at `c1=7.5`, `-8767` at
`c1=10` -- a sharp, ~200x cost penalty for a modest excursion away from the true `c1`, with `b_i`
free to compensate at every point. **This directly answers the critique this section responds to
("the cosmology dependence was the problem, and at fixed cosmology there's no sigma8 to confuse it
with -- re-run at an injected T matching the measured production deficit before treating
separability as established at production strength"): it is now established at that strength, not
just the original mild regime.**

### P3.1 Obstacle 4, continued: the Fisher-preconditioner attempt, and why it does NOT (yet) fix
the stall -- four independent variants tried, all diverge, with a specific, well-supported reason

> **RETRACTED IN FULL by the next section ("Root cause: the complex-gradient convention").** The
> off-diagonal-curvature diagnosis this section reaches is WRONG. The real cause is a sign error:
> `x_hat` is complex, `jax.grad` returns the CONJUGATE Wirtinger derivative, and every optimizer
> here stepped along `-g` instead of `-conj(g)` -- descending on the real parts while ASCENDING on
> the imaginary ones. The measurements in this section are all real and are kept as the record of
> how the bug was cornered (they are what made a conditioning explanation untenable and forced the
> search elsewhere), but do not cite this section's CONCLUSION. Read the next section instead.

The well-motivated fix flagged above -- precondition the optimizer step with a k-dependent
`mass(k)`, mirroring `fisher_mass_matrix_lib`'s own HMC mass-matrix pattern -- was built and
tested four different ways this session, per an external critique's own explicit, ordered
suggestion (try the free thing first; if it only half-works, build the real probe). **All four
diverge, including two that measure genuine curvature exactly at the true optimum** -- a real,
informative negative result, not a wasted afternoon: it rules out the specific mechanism the
critique proposed (across-shell anisotropy alone) as the FULL explanation, and points at something
structurally deeper.

**v5 -- `mass(k) = 1 + ratio(k)` directly from P1.3's own already-measured table** (the "free,
already measured" first attempt, exactly as suggested). Built via `fisher_mass_matrix_lib.
build_mass_hat` fed P1.3's own 8 shell-center/ratio pairs (reusing that library's log-log
interpolation machinery unmodified -- only the probing convention needed adapting, not the whole
mass-matrix pipeline). At the suggested Newton scale (`lr=1.0`), diverges catastrophically within
25 iterations (loss `6422 -> 1.06e5`, `mean_r(k)` pinned near `-0.098`, i.e. barely moving at all
while loss explodes). A single UNCLIPPED Newton step (`lr=1`) barely moves `r(k)` in any shell
(diagnostic script, per-shell before/after) despite a large raw-to-preconditioned gradient-norm
reduction (`512 -> 29`); 20 unclipped steps at a much smaller `lr=0.2` reach NaN. **Diagnosis: P1.3's
own ratio(k) was measured at `s_hat_start`, a FRESH prior draw FAR from the truth -- gradient
MAGNITUDE there conflates true curvature with distance-from-optimum, exactly the mechanism the
critique itself named** ("early on those are correlated... near a minimum the gradient goes to
zero in well-converged directions while curvature stays high"). `mass(k)` built this way isn't a
curvature estimate at all near the optimum; it's inflated by ~2 orders of magnitude by the
distance term.

**v6 -- a genuine shell-wise Fisher probe, adapted from `fisher_mass_matrix_lib.
measure_fisher_diagonal`**, per the critique's own explicit design ("the probing direction needs
to be a shell, not a voxel: perturb all modes in a k-shell coherently, measure the curvature").
`heft_p3_1_v6_shell_fisher_probe.py`: `v_shell = mask/sqrt(n_shell)` (real, unit-norm, IN-PHASE
across every mode in the shell), central-FD Hessian-vector-product of `grad(log_likelihood)`
measured AT `s_hat=s_hat_true` (the true optimum -- not a far-away point, unlike v5), using this
program's own established `+Re(grad)` real-perturbation convention. **Measured Fisher_lik(k) is
~100x SMALLER than v5's own ratio(k) at low k** (`130` vs `1.05e4` at the lowest shell, `0.28` vs
`1.68` at the highest) -- direct, quantitative confirmation of the v5 diagnosis: distance-from-
optimum was indeed inflating the earlier proxy by ~2 orders of magnitude. Despite this much
gentler, genuinely-measured mass(k) (range `[1, 131]`, not `[1, 11286]`), the FULL 300-iteration
cold-start run still diverges outright (`A(k)` reaching `2.0-8.3` across all 5 reported shells,
GATE FAIL) -- and, more tellingly, a WARM-start check (`x_hat = x_hat_true` + a modest `N(0,0.3^2)`
perturbation, i.e. starting at `mean_r(k)~0.95`, already very close to truth, with curvature
measured at exactly that neighborhood) diverges too: `mean_r(k)` declines monotonically from
`0.947` to `0.701` (`lr=0.3`, 59 iters) and to `0.921` (`lr=0.1`, 40 iters) -- slower at smaller
`lr`, but never turning around toward truth at any `lr` tested. **This rules out "cold start
through a highly nonlinear model" as the explanation** (this project's own Abacus-HMC precedent
for that exact failure mode, CLAUDE.md's "First actual HMC chain attempted" section, does not
apply here: that failure was specifically about gradients exploding far from truth; here the
divergence happens even immediately next to truth, with curvature measured right there).

**v7 -- same probe, RANDOM-SIGN (Rademacher) instead of coherent/in-phase.** A methodological
concern about v6's own probe: an IN-PHASE combination of many different k-VECTORS at the same
`|k|` is not a "generic" mode of that shell -- via the inverse FFT it is a Dirichlet/Bessel-kernel-
like function, SHARPLY PEAKED near the real-space origin (every mode adds constructively at
`r=0`), an atypical, singular direction to probe curvature along. Redid the measurement with a
Hutchinson-style random-sign probe (`v_shell` = random `+-1/sqrt(n)` on the shell mask) --
statistically representative of the shell's own subspace, not a coherent spike. **Measured Fisher
values are close to v6's own** (`128` vs `130` at lowest k, `0.28` vs `0.28` at highest -- the
coherence choice barely matters here), and the SAME warm-start divergence recurs almost identically
(`mean_r(k)`: `0.946->0.612` at `lr=0.5`, `0.946->0.851` at `lr=0.2`, both over 39-40 iterations).
**The coherent-probe hypothesis is ruled out as the cause -- both constructions agree and both
fail the same way.**

**v8 -- Fisher-preconditioned Adam** (layering Adam's own per-COORDINATE adaptive scaling ON TOP
of the shell preconditioner, rather than removing Adam entirely as v5-v7 did): tests whether Adam
can mop up whatever RESIDUAL, within-shell anisotropy a per-shell-scalar mass misses, now that the
preconditioner has already removed the gross ~500x across-shell range. **Worse, not better**: at
the SAME warm start, `lr=0.1` diverges FASTER than plain preconditioned GD (`mean_r(k)`: `0.941->
0.131` over 59 iterations, reaching loss `9.0e5`); `lr=0.03` also diverges (`0.946->0.522` over 50
iterations). Confirms the critique's own diagnosis of Adam's failure mode operates even on an
already-preconditioned, much-more-homogeneous gradient signal -- Adam's own adaptivity is not a
safe thing to add back once a manual preconditioner is already doing the heavy lifting.

**An eps-scan on the Fisher measurement itself rules out "the FD probe is measuring nonlinear
response, not true local curvature" as the explanation.** At both the lowest-k shell (n=5 modes)
and the highest-k shell (n=580 modes), `Fisher_lik(k)` measured via central FD is IDENTICAL to 5
significant figures across a 100x range of `eps` (`3e-2` down to `3e-4`); the directional gradient
at the center is `~1e-14`-`1e-16` (correctly zero, confirming `s_hat_true` really is the noiseless
optimum) and grows perfectly LINEARLY and antisymmetrically in `eps` on either side -- textbook
clean quadratic local behavior, no FD artifact. **The per-shell diagonal curvature IS accurately
measured; the problem is not measurement error.**

**Leading, well-motivated diagnosis (not yet directly confirmed by decomposing the Hessian, but
consistent with every observation above): genuine OFF-DIAGONAL (cross-mode) curvature that no
per-shell (or even per-voxel, via Adam) DIAGONAL preconditioner can represent, regardless of how
accurately its own diagonal entries are measured.** This forward model's own bias operators
include `O_delta2` and `O_s2` -- EXPLICITLY QUADRATIC functions of the linear field `delta_L` (and
hence of `s_hat`) -- plus a genuinely nonlinear multi-step gravitational dynamics step in between.
Both mechanisms generate real cross-terms in the Hessian of the log-likelihood: perturbing two
DIFFERENT k-modes SIMULTANEOUSLY changes a quadratic bias term by an amount proportional to their
PRODUCT, a contribution no single-mode or single-shell probe (which perturbs one direction at a
time, holding all others fixed) can see. A simultaneous, full-vector preconditioned step -- moving
every mode at once by an amount calibrated to ITS OWN isolated diagonal curvature -- can still
badly overshoot along whatever specific COMBINATION of modes the true (non-diagonal) Hessian is
stiffest in, exactly the observed signature (loss grows fastest exactly when many modes are moving
together, i.e. later in a run / at larger `lr`, not in the first, most diagonal-dominated step).

**A natural alternative -- `optax.lbfgs` (quasi-Newton, builds curvature INCLUDING off-diagonal
structure from gradient/step history, no manual mass matrix needed) -- was tried and is BLOCKED by
a known, structural incompatibility, not a new bug.** `optax.lbfgs`'s own internal line search
wraps `value_fn` calls in `jax.lax.cond`, which hits EXACTLY the same `TracerArrayConversionError`
this program's own Obstacle 1 already diagnosed: `driver.bullfrog_schedule`'s `onp.asarray()` call
cannot handle a traced value from an ENCLOSING trace. Obstacle 1's own fix (drop the outer
`jax.jit`, call `jax.grad` unwrapped) works for a plain top-level gradient call but does not help
here, since `lax.cond` is a trace boundary of the exact same kind, introduced by `optax` itself,
not by anything under this program's control. Using `optax.lbfgs` (or any line-search-based
quasi-Newton method from a library that wraps the objective in `lax.cond`/`lax.while_loop`) would
need a deeper restructuring of `run_no_split_jitted` -- precomputing and caching the BullFrog
schedule fully outside of ANY possible enclosing trace, not just the specific one this program
happens to construct -- not attempted this session.

**Net verdict**: the critique's own two-step plan (cheap ratio-based preconditioner, then a real
shell-wise Fisher probe if needed) was followed exactly, and BOTH steps were tried, plus two
follow-ups (random-phase probe, Adam-on-top) the plan didn't anticipate needing. All four diverge.
This is not evidence the critique's diagnosis (P1.3's ~6000x across-shell anisotropy) was WRONG --
that anisotropy is real and independently confirmed multiple times -- but it is evidence that
fixing it alone is INSUFFICIENT, because a second, independent mechanism (off-diagonal curvature
from the model's own quadratic bias operators and nonlinear dynamics) is also present and a purely
diagonal preconditioner cannot address it. **P3.1's actual MAP convergence remains open.** The
most promising untried directions, in rough order of implementation cost: (1) a genuine (not
line-search-based) manual L-BFGS two-loop recursion, avoiding `lax.cond` entirely by staying in
plain eager Python between iterations (buildable, moderate effort); (2) a proper Gauss-Newton/
generalized-Fisher preconditioner that includes at least the KNOWN quadratic-operator cross-terms
analytically (rather than treating the whole model as a black box); (3) much smaller, unpreconditioned
steps with many more iterations, accepting slow convergence as the price of avoiding the
off-diagonal instability entirely; (4) starting even closer to truth (annealing the noise level
up from near-exact recovery, a standard continuation/homotopy strategy) so the effective
excursion any single step needs to cover shrinks. New files this section:
`heft_p3_1_v5_fisher_precond.py`, `heft_p3_1_v6_shell_fisher_probe.py`, `heft_p2_3_v2_production_
strength.py` (promoted from `/tmp` scratch); v7/v8/v9 diagnostics and the eps-scan remain as
scratch-directory scripts (not promoted to `investigations/`, since none is a positive result to
build on -- their numbers are fully reported above).

## ROOT CAUSE: the complex-gradient convention. P3.1's stall was a sign error, not conditioning.

**Everything the previous section concluded about off-diagonal curvature is retracted. The
optimizer was ascending on half the parameters.**

The previous section's own data is what made a conditioning explanation untenable, and an external
critique put the argument in its sharpest form: within a small neighbourhood of a quadratic
minimum, gradient descent with ANY positive-definite preconditioner and a small enough `lr` must
decrease the objective. Off-diagonal curvature can make convergence slow, oscillatory, or require
`lr < 2/lambda_max(M^-1 H)` -- **it cannot make the loss increase at arbitrarily small `lr`.** Yet
v6/v7 diverged monotonically from a WARM start (`mean_r=0.947`, curvature probed at exactly that
point, eps-scan-verified quadratic, gradient at the centre `~1e-14`) at `lr=0.5`, `0.3`, `0.2` AND
`0.1` -- all declining, only at different speeds. That is the signature of a step pointing the
wrong way, not of bad conditioning.

**The bug.** `x_hat` is a COMPLEX array. For a real-valued `f` of a complex argument, `jax.grad`
returns the CONJUGATE Wirtinger derivative. Verified empirically here rather than taken from any
doc (`p3_1_v10_conj_test.py`, central FD of each part at four separate modes):

| quantity | ratio to analytic |
|---|---|
| `df/da` (real-part perturbation) vs `Re(g)` | `+1.0000` at all 4 modes |
| `df/db` (imag-part perturbation) vs `Im(g)` | `-1.0000` at all 4 modes |

So the true real gradient, as a complex number, is `conj(g)`, and the steepest-DESCENT direction is
`-conj(g)`. Every optimizer in this program -- v1-v4 (Adam) and v5-v8 (preconditioned) -- stepped
along `-g`, which descends correctly on the REAL parts and **ascends on the IMAGINARY parts**. In
whitened rfft space roughly half the degrees of freedom are imaginary parts. Measured directly at
the warm-start point:

| `lr` | `f(x - lr*g)` | `f(x - lr*conj(g))` |
|---|---|---|
| `1e-6` | `+4.31e-3` (worse) | `-2.83e-2` (better) |
| `1e-5` | `+4.32e-2` (worse) | `-2.83e-1` (better) |
| `1e-4` | `+4.40e-1` (worse) | `-2.82e0` (better) |

**This explains every observation across all eight variants in one stroke**: why they all fail
identically despite very different `mass(k)` (a preconditioner rescales a step but cannot fix its
direction); why smaller `lr` only slowed the divergence without ever turning it around (a half-
ascent has no stable step size); and why v1-v4's Adam runs "found a minimum near iteration 30 then
rose monotonically" (the real half dominates while far from the optimum, then the growing
imaginary-half error takes over).

**A subtlety worth keeping, because it defeats the obvious gate.** The critique proposed testing
the directional derivative and concluding "if the slope is positive, the direction is wrong, full
stop." At this point that test gives a FALSE PASS: the PRECONDITIONED naive direction `g/mass` had
a *negative* predicted slope (`-2.150e2`, measured `-2.148e2`, ratio `0.999`), while
`conj(g)/mass` gave `-4.392e3` -- a 20x steeper, and *guaranteed*-sign, descent. The reason is
structural: the naive direction's slope is `-Re(sum(g^2/mass))`, whose sign is not guaranteed and
which flips as the optimizer moves, whereas the correct direction gives `-sum(|g|^2/mass) < 0`
identically, for any positive `mass`. **A single directional-derivative check is necessary but not
sufficient; the analytic form of the slope is what actually settles it.**

**Why the P1.1 gate never caught this.** P1.1 validates gradient COMPONENTS against finite
differences, determining the best-matching sign convention PER PROBE (it tries all of
`+Re/-Re/+Im/-Im` and reports the best match). Assembling those signed components into a descent
DIRECTION is a separate step that was never gated. `heft_p3_1_map.assert_descent_direction` is that
missing gate and now runs on every invocation -- it compares the analytic slope
`-sum(|g|^2/mass)` against a finite difference of the objective along the actual step, and refuses
to run the optimizer if they disagree or if the slope is not negative.

**Standing lesson this program adds (a general one, not specific to this bug): a gradient gate is
not an optimizer gate.** Any future differentiable model in this project with COMPLEX parameters
must gate the assembled step direction, not just the gradient components -- the two are different
claims, and this project passed the first while failing the second for eight optimizer variants
across two sessions.

### With the direction fixed: P3.1's MAP fit works

`investigations/heft_p3_1_map.py` (new): `-conj(g)` steps, the shell-wise Fisher diagonal as
preconditioner, Armijo backtracking in plain eager Python, and both a preconditioned-steepest-
descent and a hand-written L-BFGS two-loop mode. Every prior divergence is gone -- **every run
below is monotone**, from cold starts, warm starts, and at both noise levels.

**Two more of this program's own earlier diagnoses fall as collateral.**

- **Obstacle 2 ("near-noiseless likelihood pathology") is RETRACTED.** That diagnosis -- that
  `noise_var = Var*1e-6` created a "razor-sharp/near-degenerate" likelihood and diverged -- was
  measured with the broken direction. With `conj`, `noise_frac=1e-6` descends monotonically and is
  not merely benign but REQUIRED (see below). Small declared noise was never the problem.
- **The "P3.1 gate is failing" framing was itself wrong at the noise level being used.** The gate
  (`r>0.999`, `|A-1|<1e-3`) is a statement about the MAP equalling the truth, which is only true
  when the likelihood dominates the prior enough. At `noise_frac=1e-4` it does not.

**The decisive experiment: start the optimizer EXACTLY at the truth and see whether it stays.**

| `noise_frac` | `loss(x_true)` | loss after 30-40 L-BFGS iters | `mean_r(k)` | verdict |
|---|---|---|---|---|
| `1e-4` | `2055.4` | `1658.9` (**19% lower**) | `1.000000 -> 0.9995` | MAP is NOT the truth |
| `1e-6` | `2055.4` | `2053.7` (0.08% lower) | `1.000000` (all shells) | MAP **IS** the truth |

At `noise_frac=1e-4` the optimizer walks away from `s_true` and finds a strictly better posterior
point -- so the optimizer is right and the target was wrong. The departure is textbook Wiener
shrinkage, monotone in `k`, worst exactly where the Fisher is weakest:
`A(k) = 0.9989, 0.9974, 0.9983, 0.9925, 0.9848` from lowest to highest shell.

At `noise_frac=1e-6` the truth is stable to the gate's own tolerance and **the gate PASSES**:
`r(k)=1.000000` in all five shells with `A(k)` drifting only to `0.99987` in the worst. The
shrinkage scales linearly with the declared noise exactly as predicted (1.5% at `1e-4` ->
`1.3e-4` at `1e-6`, a factor `~115` for a `100x` noise reduction). **`noise_frac<=1e-6` is
therefore the regime in which P3.1's own gate is well-posed at this configuration** -- a
quantitative statement the program did not previously have, and a prerequisite for reading any
P3.1 gate result.

**What `mean_r(k)` means in the tables below (stated because it matters, and because the obvious
reading is wrong).** All `r` values here are over 5 log-spaced k-shells spanning `k_F` to
`k_Nyquist` of THIS SMALL TEST BOX -- `k = 0.031` to `0.251 h/Mpc` (RES=16, BOXSIZE=200 Mpc/h), NOT
a production science band. Within each shell `r` is aggregated correctly (shell-summed cross-power
over the sqrt of shell-summed autos, per this project's own aggregate-before-ratioing rule). But
`mean_r(k)` is the UNWEIGHTED mean ACROSS those shells, so the lowest shell (13 modes) counts
equally with the highest (797 modes) -- it over-weights low `k` relative to mode count, and it
hides the worst shell, which is what the gate actually tests (the gate requires EVERY shell to
pass). Reporting now prints all three (`r[unw]`, `r[modew]`, `r[worst]`); for the headline results:

| result | unweighted | mode-weighted | worst shell |
|---|---|---|---|
| Wiener filter alone (truth-free start) | `0.7727` | `0.7614` | `0.7021` (lowest k) |
| at-truth, `noise_frac=1e-4`, after 40 iters | `0.9995` | `0.9984` | `0.9977` (highest k) |
| at-truth, `noise_frac=1e-6`, after 30 iters | `1.000000` | `1.000000` | `1.000000` |

**Recovery from a displaced start (the actual MAP fit).** Warm start `x_true + N(0,0.3^2)`
(`mean_r=0.947`), `noise_frac=1e-6`:

| optimizer | iterations | loss | `mean_r(k)` |
|---|---|---|---|
| start | -- | `2.88e8` | `0.9469` |
| preconditioned steepest descent | 120 | `1.08e4`* | `0.9887`* |
| L-BFGS (`m=10`) | 30 | `4.92e6` | `0.9726` |
| L-BFGS (`m=10`) | 170 | `3.69e4` | `0.9867` |

(*the steepest-descent row is at `noise_frac=1e-4`, its own best case.) Cold start (a fresh prior
draw, `mean_r=0.068`) also descends monotonically and reaches `mean_r~0.37` at `noise_frac=1e-4`
in 80 L-BFGS iterations -- real progress from an uninformed start, not convergence.

**Two L-BFGS implementation bugs, found and fixed by measurement, worth recording** because the
first version was 84x WORSE than plain descent: (1) the textbook scaling `gamma = <s,y>/<y,y>`
assumes `H0 = I`; with `H0 = diag(1/mass)` already carrying real curvature information it
mis-scales the step by whatever the diagonal already supplies (here up to `~1e6`) -- the correct
generalization is `gamma = <s,y>/<y, H0 y>`. (2) A quasi-Newton method must try the UNIT step
first each iteration; carrying a grown `lr0` across iterations (correct for steepest descent)
systematically oversteps and poisons the stored curvature pairs. After both fixes, L-BFGS at
iteration 40 reaches loss `2754` vs plain descent's `1.68e4` (6x better) and the broken version's
`2.31e5` (84x better). Also required: all inner products must be the REAL inner product
`Re(sum(conj(u)*v))`, the same complex-vs-real trap as the headline bug one level down.

**Honest scope on the MAP fit.** From a displaced start the fit converges monotonically and
reaches `r~0.987`, still improving slowly, but has NOT been driven all the way to the `r>0.999`
gate within the iteration budgets run here -- the remaining gap is a convergence-RATE problem
(condition number `~1e8` at `noise_frac=1e-6`), which is exactly what off-diagonal curvature
legitimately does once the direction is correct. The at-truth test proves the target is reachable
in principle; closing the last `~1%` is an optimizer-efficiency task, not a correctness one.

**Two further methods tried, both honest negatives at this scale.** (1) **Noise annealing /
homotopy** (`1e-1 -> 1e-2 -> ... -> 1e-6`, each stage warm-started from the last, Fisher rescaled
per stage for free): follows the expected path -- `A(k)` recovers monotonically `0.68 -> 0.89 ->
0.96 -> 0.965 -> 0.967` as the noise tightens -- but plateaus at `mean_r~0.966`, WORSE than simply
running L-BFGS at the target noise, because 60 iterations per stage is too few. (2) **Newton-CG**
with FD Hessian-vector products (theoretically the right tool: at small noise this is a ZERO-
RESIDUAL nonlinear least-squares problem, where Newton/Gauss-Newton converges quadratically, and
the diagonal Fisher is exactly `diag(J^T J)/noise_var`, the natural CG preconditioner): descends
correctly but is `~10x` SLOWER per unit wall-clock than L-BFGS, because forward-mode AD is
unavailable (DISCO-DJ's `scatter` is `custom_vjp`-only) so every HVP costs two full gradient
evaluations and CG needs 15-25 of them per Newton step. A real result about this codebase's
constraints, not about the algorithm. (A sign-convention slip in the first Newton-CG version --
solving `H p = -G` while reusing a descent test written for `x - lr*z` -- inverted the guard and
made it reject every good Newton direction; fixed by solving `H z = G` so both routines share one
convention. The same class of error as the headline bug, caught the same way.)

### `run_no_split_jitted.freeze_schedule` -- unblocking externally-traced optimizers

`driver.bullfrog_schedule` ends in `onp.asarray(...)`, which raises `TracerArrayConversionError`
whenever ANY trace is active -- including one a LIBRARY constructs around our objective (`optax`'s
own line search wraps it in `jax.lax.cond`). This program's Obstacle 1 fix ("drop the outer
`jax.jit`") only removes traces WE construct, so it does not help. Added `freeze_schedule`: the
schedule depends on nothing traced (`cosmo, a_ini, a_end, n_steps, dx, cs, safety, dtype`), so it
is computed once and memoized as plain Python scalars, after which no `jnp` op or `onp.asarray`
runs on the hot path at all.

Verified: **regression against the unmodified `driver.run_no_split` is `1.02e-16` relative** (and
`a_final` bit-identical) -- a pure memoization, zero behaviour change. **Honest partial result on
the capability it was meant to unlock**: it removes the FIRST blocker but not all of them -- a
`lax.cond`-wrapped call now gets past `bullfrog_schedule` and fails later, on a different
`ConcretizationTypeError` (`float()` applied to a traced `float32` scalar somewhere in the
cosmology-dependent part of the forward model). Fully unblocking `optax.lbfgs` would need that
second site (and any others) frozen the same way -- an audit not done here, and not on the critical
path, since the hand-written L-BFGS stays in eager Python and needs none of it. The
`freeze_schedule` change is worth keeping on its own merits regardless.

New files: `investigations/heft_p3_1_map.py` (the MAP driver: descent gate, backtracking,
preconditioned descent, L-BFGS, Newton-CG, noise annealing). Modified: `investigations/
run_no_split_jitted.py` (adds `freeze_schedule`, regression-verified `1.02e-16`).

### MAP from an ATLAS Wiener-filter warm start -- the truth-free version of the test

Every warm start above is `x_hat_true + noise`, which requires knowing the answer. A Wiener filter
does not: it is computable from the DATA ALONE, so "WF -> MAP" is a real inference workflow, and it
connects this program to this project's own ATLAS x LocalPM integration
(`ATLAS_WIENER_WARMSTART.md`, `wiener_filter_warmstart.py`, ported from `~/ATLAS/cg_wiener`).

**One adaptation was needed, and it is a real physical difference, not a porting detail.** ATLAS's
operator takes a SCALAR gain `f` (there `b1*D(z_obs)`; in the raw-density port, `D(a_end)`) because
its observable responds to the initial field with one overall factor at linear order. The HEFT
composite does not: `d_g = sum_i b_i*O_i` mixes operators with genuinely different scale dependence
(`O_lap` alone carries an explicit `k^2`), so its linear response is k-DEPENDENT and a single
scalar would misweight the filter. The response is therefore CALIBRATED rather than assumed, and
calibrated the way a real pipeline does it -- on an INDEPENDENT prior draw, never on the data's own
truth: `T(k) = <d_cal conj(s_cal)>/<|s_cal|^2>` and `N_eff(k) = <|d_cal - T s_cal|^2>`, both
aggregated within each k-shell before ratioing. `N_eff` absorbs the model's own nonlinearity, which
here dominates the declared measurement noise by orders of magnitude. The filter is then
`s_WF(k) = T(k)S(k)/(T(k)^2 S(k) + N_eff(k)) * d(k)`.

**Verified, not asserted, that this IS ATLAS's own filter**: in the scalar-gain/uniform-noise limit
the diagonal form must equal what `solve_wiener_filter`'s PCG returns, and it does to `5.6e-16`
relative, with both limiting cases clean (infinite SNR -> `d/gain` to `1.5e-14`; zero SNR -> `0`).
The units are the trap worth recording: ATLAS's `S_grid`/`ninv_scalar` are REAL-SPACE variance
quantities while the diagonal form is written per RFFT COEFFICIENT, and for a real field on
`n=res^3` cells `mean|x_hat(k)|^2 = n*Var(x)` -- so the two differ by exactly `n`. (Its PCG
"converging in 1 iteration" is correct, not suspicious: for a fully diagonal system the mean-noise
preconditioner is the exact inverse.)

**Result** (`noise_frac=1e-6`, 250 L-BFGS iterations, nothing about the truth used anywhere):

| k-shell [h/Mpc] | modes | r(k) | A(k) | cosdphi(k) |
|---|---|---|---|---|
| 0.0314-0.0476 | 13 | 0.788271 | 0.776856 | 0.957060 |
| 0.0476-0.0722 | 25 | 0.791865 | 0.781961 | 0.927597 |
| 0.0722-0.1095 | 69 | 0.935387 | 0.930220 | 0.976400 |
| 0.1095-0.1659 | 246 | 0.924966 | 0.931373 | 0.977809 |
| 0.1659-0.2516 | 797 | 0.958964 | 0.967418 | 0.984908 |

GATE: **FAIL**. But MAP improves on the Wiener filter in EVERY shell, and the amplitude story is
the striking one:

| statistic | Wiener filter (start) | MAP from WF |
|---|---|---|
| `r` unweighted / mode-weighted / worst | `0.7727` / `0.7614` / `0.7021` | `0.8799` / `0.9447` / `0.7883` |
| `A` unweighted / mode-weighted / worst | `0.5398` / `0.4994` / `0.3138` | `0.8776` / `0.9513` / `0.7769` |

The WF is biased low by `30-69%` per shell -- which is what a Wiener filter DOES, shrinking toward
the prior mean where SNR is poor -- and MAP restores amplitude to within `3-22%`, best at high k.
The `r` gain is likewise largest at high k (`+0.21` in the top shell, `+0.09` in the lowest),
consistent with the likelihood having the most modes to constrain there and the WF having had the
least signal to work with.

**Honest scope**: this is NOT converged. Final loss is `2.72e5` against `~2055` at the truth --
still `~130x` above, and still falling steadily at the last iteration (a 300-iteration repeat
reproduces the same table and the same still-descending loss). The gate failure here is an
optimizer-BUDGET statement, not a statement about the model or the warm start. Note also that the
truth-perturbed starts reach `r~0.987-0.9985` because they begin in the right basin, whereas the WF
start (`r~0.77`) is a genuinely different and much harder point -- the two are not comparable as
"how well does MAP work," only as "how far does a given budget get from a given start."

Animation of the convergence (301 frames, truth vs reconstruction slice, per-shell `r(k)` against
the WF reference, and the loss trace): `results/p_suite/heft_p3_1_wf_map_convergence.mp4`.
New files: `investigations/heft_p3_1_wf_warmstart.py`, `investigations/heft_p3_1_wf_movie.py`
(`run` stage captures snapshots, `movie` stage renders the mp4). `heft_p3_1_map.run_map_lbfgs`
gained an optional `on_iter` snapshot hook (additive; `None` => no behaviour change) and now
reports `r[unw]`/`r[modew]`/`r[worst]` rather than a single mean.

### Why the WF->MAP fit plateaus: budget, conditioning, or multimodality? All three tested.

The WF->MAP fit above reaches `r[unw]=0.880` and stops improving while its loss is still visibly
falling -- the classic ambiguity between "needs more iterations," "is badly conditioned," and "is
stuck in the wrong optimum." Each was tested directly. **The answer is the third**, and the first
two are cleanly excluded rather than merely argued against.

Common configuration for everything below: `RES=16`, `BOXSIZE=200 Mpc/h`, so the 5 report shells
span `k = 0.0314` to `0.2516 h/Mpc`; `r`/`A` aggregated within a shell before ratioing;
`r[unw]`/`r[modew]`/`r[worst]` = unweighted mean over shells / mode-count-weighted mean / worst
shell. Mode counts per shell: 13, 25, 69, 246, 797 (1150 total).

#### The direct WF->MAP trajectory (baseline for everything that follows)

`noise_frac=1e-6`, L-BFGS from the ATLAS Wiener filter, 250 iterations:

| iteration | loss | `r[unw]` |
|---|---|---|
| 0 | `2.938e8` | `0.773445` |
| 40 | `2.571e6` | `0.868876` |
| 80 | `7.509e5` | `0.877385` |
| 120 | `4.428e5` | `0.879066` |
| 160 | `3.592e5` | `0.879574` |
| 200 | `3.192e5` | `0.879788` |
| 240 | `2.838e5` | `0.879888` |
| 249 | `2.721e5` | `0.879891` |

The trend is the whole problem in one table: the loss falls by a further `~30%` between iterations
120 and 249 while `r` moves only `+0.0008`. The optimizer is doing real work in directions that do
not improve agreement with the truth.

#### Test 1 -- budget. A sqrt(kappa)-scaled annealing schedule. Result: NO effect on `r`.

`kappa ~ S(k)/noise_var` is set by the DECLARED NOISE (`~1.3e3` at `noise_frac=1e-1`, rising a
decade per decade to `~1.3e8` at `1e-6`; these are the measured `max(mass_hat)` values printed by
the run). A CG/quasi-Newton method needs `~sqrt(kappa)` iterations, so the earlier flat
60-per-stage anneal was far below what the tight stages required.

**Arithmetic correction worth stating explicitly**: `sqrt(kappa)` scaling means `sqrt(10) = 3.16x`
more iterations PER DECADE of noise reduction, not `10x`. (`10x`/decade is `kappa`-scaling, the
rate for plain gradient descent; the `(sqrt(k)-1)/(sqrt(k)+1)` per-iteration contraction is the CG
rate and implies the square root.) This also keeps the schedule affordable -- `3.16x`/decade over
5 decades is `~300x` the base budget, not `~1e5x`.

`heft_p3_1_wf_anneal.py`, stages `1e-1 -> 1e-6`, budget `= 8/sqrt(noise_frac/1e-1)` iterations per
stage (8, 25, 80, 253, 800, ...), Fisher/preconditioner rescaled exactly per stage (free, since
the likelihood Hessian scales as `1/noise_var`):

| stage | kappa | iters | `r[unw]` | `r[modew]` | `r[worst]` | `A[unw]` | `A[modew]` | `A[worst]` |
|---|---|---|---|---|---|---|---|---|
| WF start | -- | -- | `0.772674` | `0.761418` | `0.702138` | `0.539756` | `0.499447` | `0.313797` |
| after `1e-1` | `1.28e3` | 8 | `0.859450` | `0.899243` | `0.786089` | `0.752492` | `0.740487` | `0.676120` |
| after `1e-2` | `1.28e4` | 25 | `0.876943` | `0.939493` | `0.787623` | `0.833851` | `0.886045` | `0.740297` |
| after `1e-3` | `1.28e5` | 80 | `0.879978` | `0.944789` | `0.788371` | `0.872356` | `0.942124` | `0.774912` |
| after `1e-4` | `1.28e6` | 253 | `0.879957` | `0.944693` | `0.788305` | `0.877631` | `0.950272` | `0.778442` |

**Two trends matter here.** (i) `r` is FROZEN from the `1e-3` stage onward -- `0.879978`,
`0.879957`, and `0.879851` at the `1e-5` stage: unchanged in the 4th decimal across three further
decades of noise tightening, with budgets scaled as `sqrt(kappa)` throughout. (ii) `A` keeps
improving over the same range (`A[modew]`: `0.9421 -> 0.9503`), so the optimizer is NOT stalled --
it is still meaningfully moving, just not toward the truth in phase.

**And the annealed path lands where the brute-force path landed.** Direct L-BFGS at fixed
`noise_frac=1e-6`: `r[unw]=0.879891`, `r[modew]=0.944530`, `r[worst]=0.788395`. Annealed:
`0.879957 / 0.944693 / 0.788305`. **Two completely different optimization trajectories -- one at
fixed tight noise for 250 iterations, one traversing 5 decades of noise with ~1150 iterations --
agree to roughly 4 decimal places.** A budget-limited run given a better-matched schedule would
land somewhere different and better. This one does not. **Budget is excluded.**

#### Test 2 -- conditioning. Newton-CG's prerequisite: is the FD Hessian-vector product accurate?

The case for Newton-CG is that at small declared noise the posterior is likelihood-dominated and
the likelihood is a ZERO-RESIDUAL nonlinear least-squares problem, where Newton converges
quadratically with a `kappa`-INDEPENDENT iteration count -- ~4 Newton steps at 15-25 CG iterations
and 2 gradient evaluations per HVP is `~200` gradient evaluations, against L-BFGS's `~1e4` at
`kappa=1e8`. That case rests on the FD HVP being accurate, so it was eps-scanned first (the same
discipline already applied to the shell-Fisher probe), at two points, `v` a fixed Rademacher unit
vector:

| eps | `v^T H v` AT TRUTH | rel. change | `v^T H v` DISPLACED (`|dx|~0.3`) | rel. change |
|---|---|---|---|---|
| `1e-1` | `1.50954415e6` | -- | `1.56766380e6` | -- |
| `3e-2` | `1.50954345e6` | `4.65e-7` | `1.56768789e6` | `1.54e-5` |
| `1e-2` | `1.50954339e6` | `4.09e-8` | `1.56769386e6` | `3.80e-6` |
| `3e-3` | `1.50954338e6` | `4.65e-9` | `1.56769385e6` | `4.70e-9` |
| `1e-3` | `1.50954338e6` | `4.07e-10` | `1.56769385e6` | `4.11e-10` |
| `3e-4` | `1.50954338e6` | `4.21e-11` | `1.56769385e6` | `5.47e-11` |
| `1e-4` | `1.50954338e6` | `5.21e-12` | `1.56769385e6` | `4.31e-11` |

**The HVP is essentially exact** -- stable to `5.2e-12` relative over a 1000x eps range at the
truth, and to `4.1e-10` for `eps <= 3e-3` at a displaced point (the `1.5e-5` at `eps=1e-1` is real
third-order curvature over a large probe, not noise). The `eps=1e-2` default in use sits
comfortably inside the flat region. **So gradient/HVP noise is excluded as a limitation**; a
Newton-CG implementation is limited only by its own arithmetic. Measured separately, Newton-CG
descends correctly but costs `~10x` more wall-clock per unit progress than L-BFGS here, because
forward-mode AD is unavailable (DISCO-DJ's `scatter` is `custom_vjp`-only) so each HVP costs two
full gradient evaluations.

#### Test 3 -- multimodality. Barrier tests along the straight line to the truth. Result: A BARRIER.

Getting this test right took two attempts, and the first is instructive because it looked
conclusive and answered the wrong question.

**Attempt 1, from the WF START to the truth** (`noise_frac=1e-4`, 21 points): MONOTONE DECREASING
throughout, `2.988393e6` at `t=0` falling smoothly through `7.08e5` at `t=0.50` to `2.055e3` at
`t=1`. No hump anywhere. Read naively this says "no barrier, so the plateau must be a convergence
problem." **But the plateau is not the start** -- the start is at loss `2.99e6`, the plateau at
`~2.95e3`, the truth at `2.06e3`. The relevant question is whether the PLATEAU is separated from
the truth. (One thing attempt 1 does establish: a single straight-line move from the WF start
toward the truth would reach `2055`, BETTER than the `2951` the full optimizer actually attains.)

**Attempt 2, from the CONVERGED PLATEAU to the truth** (200 L-BFGS iterations from the WF start to
reach the plateau, then interpolate), `noise_frac=1e-4`:

| `t` | `f(x_plateau + t*(x_true - x_plateau))` | | `t` | `f` |
|---|---|---|---|---|
| 0.00 | `2.95128763e3` | | 0.55 | `6.20528012e3` |
| 0.05 | `3.09711114e3` | | 0.60 | `5.86793383e3` |
| 0.10 | `3.47000380e3` | | 0.65 | `5.40292533e3` |
| 0.15 | `3.97974885e3` | | 0.70 | `4.83902690e3` |
| 0.20 | `4.54902866e3` | | 0.75 | `4.21372898e3` |
| 0.25 | `5.11295367e3` | | 0.80 | `3.57296605e3` |
| 0.30 | `5.61860593e3` | | 0.85 | `2.97085886e3` |
| 0.35 | `6.02459745e3` | | 0.90 | `2.46946711e3` |
| 0.40 | `6.30066335e3` | | 0.95 | `2.13855972e3` |
| 0.45 | **`6.42726298e3`** (max) | | 1.00 | `2.05539979e3` |
| 0.50 | `6.39520340e3` | | | |

**A clear ridge**: the path rises to `6427` at `t=0.45`, `2.18x` above the plateau (`2951`) and
`3.13x` above the truth (`2055`). `f(plateau)=2.951288e3` vs `f(truth)=2.055400e3`, so the plateau
is a strictly worse optimum, and `|grad|` there is `3.718e2` (small but not zero -- the run had not
fully converged, which only makes the plateau's own loss an upper bound).

**Caveat carried on every number in this subsection**: because `|grad(plateau)|` is not zero, the
plateau's `2951` is an UPPER bound and the true gap to `2055` may be smaller than stated. This does
not touch the conclusion -- the ridge at `6427` is `2.18x` above the plateau either way -- but the
`2951` and the `2.18x` should both be read as "at the point 200 L-BFGS iterations reach," not "at
the exact local minimum."

**An apparent paradox worth resolving explicitly, since it looks like an inconsistency between the
two attempts.** Attempt 1 says the straight line from the WF START to the truth is monotone
downhill, passing through values BETTER than `2951` (it crosses that level between `t=0.95` and
`t=1.00`). Attempt 2 says the optimizer, run from that same start at that same noise, converges to
`2951`. So the optimizer ends up worse than points lying on a line it could have walked. There is
no contradiction: that line is only drawable if `x_true` is known, and a descent method follows
the local gradient, not a chord to the answer. The descent path curves away from the chord early
and lands in a basin whose floor is separated from the truth. But it does mean the two tests are
probing different geometry, and the mechanism question -- WHERE the path commits -- is answered by
the loose-noise scan below rather than by either attempt at `1e-4`.

**A detail that defeats the obvious shortcut**: the directional derivative AT the plateau along
`(x_true - x_plateau)` is NEGATIVE, `-5.880781e-1` (normalized) -- the truth direction is
INFINITESIMALLY downhill -- yet the path has already turned upward by `t=0.05`. The linear term is
overwhelmed by curvature almost immediately. **So "does the gradient point toward the truth?" is
NOT a usable test of basin membership here**; only the finite-path interpolation settles it.

#### The actual mechanism: at loose noise the posterior's mode is a DIFFERENT FIELD, and
continuation tracks it faithfully

The first reading of the annealing data was "the basin is committed in the first stage" -- true
descriptively (`r[worst]` is `0.786089` after 8 iterations at `noise_frac=1e-1`, already the
plateau's `0.788305`), but it implies the optimizer made an error in that stage. **It did not.**
Two straight-line scans at `noise_frac=1e-1`, the stage where the choice is made, settle this.

**First, a consistency check that makes cross-noise comparison clean**: `f(truth) = 2.055400e3` at
EVERY noise level tested (`1e-1`, `1e-4` identically). That is exactly right and worth stating --
at `s_true` the likelihood residual is identically zero by construction, so the likelihood term
vanishes regardless of `noise_var` and the objective there is PURE PRIOR, `0.5*sum|x_true|^2`. The
truth's own `-ln P` is therefore a fixed reference point across the whole noise ladder.

**Scan A -- from the WF start to the truth at `noise_frac=1e-1`**: NOT monotone, but there is no
ridge: the maximum is at `t=0` (the start, `3.264e3`) and the path falls to an INTERIOR MINIMUM of
`1.427e3` at `t=0.60-0.65` before rising to `2.055e3` at the truth. The interior minimum is the
signature of prior shrinkage -- at weak likelihood the best point along this line is a partially
shrunk field, not the truth.

**Scan B -- from the CONVERGED `1e-1` optimum to the truth** (120 L-BFGS iterations from the WF
start; `|grad| = 6.66e-5`, i.e. genuinely converged, unlike the `1e-4` plateau's `3.72e2`):

| `t` | `f` | | `t` | `f` |
|---|---|---|---|---|
| 0.00 | `6.87212689e2` | | 0.55 | `1.10896040e3` |
| 0.10 | `7.01744947e2` | | 0.65 | `1.27266864e3` |
| 0.20 | `7.44695916e2` | | 0.75 | `1.46277237e3` |
| 0.30 | `8.15255584e2` | | 0.85 | `1.67949765e3` |
| 0.40 | `9.12819458e2` | | 0.95 | `1.92323547e3` |
| 0.50 | `1.03698072e3` | | 1.00 | `2.05539979e3` |

**MONOTONE INCREASING, all the way.** The directional derivative toward the truth is `+3.58e-7`
(uphill). There is no barrier because there is no descent to find: **from the loose-noise optimum,
the truth is uphill along the entire path.**

**So the loose-noise optimizer did not fail -- it succeeded.** At `noise_frac=1e-1` the posterior's
mode genuinely is a shrunk, partially-decorrelated field with `-ln P = 687.2`, versus the truth's
`2055.4`: the mode is a factor `2.99` BETTER than the truth, and the optimizer converged to it to
`|grad|~1e-4`. That is the correct answer to the question posed at that noise level.

**And it is not merely a rescaled truth** -- but the argument originally given for that was WRONG,
and the correction is important enough to have its own subsection below. The original claim was:
"a pure amplitude shrinkage `x = c*x_true` would have `r = 1` exactly, so `r[worst]=0.786933` means
the phases differ." **That inference is invalid.** `r = 1` holds for a pure shrinkage only PER
MODE; the reported `r` is aggregated over a k-SHELL, and shell aggregation of a VARYING shrinkage
factor drives `r` below 1 by Cauchy-Schwarz even with perfect phases. See
"`r[worst]` is not a phase statistic" below -- a phase-perfect linear control reproduces
`r[worst]=0.79`. Phase error in the full model IS real, but it is a sub-dominant contributor and it
comes specifically from the quadratic bias operators.

**This is the real mechanism, and it is a statement about the posterior rather than the
optimizer**: continuation tracks a mode continuously, the loose-noise mode is a genuinely different
field from the truth, and its continuation does NOT connect to the truth's mode as the noise
tightens. The annealing assumption -- that the mode at loose noise deforms smoothly into the mode
containing the truth -- is simply false here. Increasing any stage's budget cannot repair that, and
neither can starting looser.

**The frozen-phase signature.** `r[worst]` across the entire `sqrt(kappa)` ladder and both
optimizers: `0.786089` (after `1e-1`), `0.787623` (`1e-2`), `0.788371` (`1e-3`), `0.788305`
(`1e-4`), `0.788395` (direct L-BFGS at `1e-6`). **Phase agreement is set in the first loose stage
and never improves by more than `0.3%` thereafter, across five decades of noise.** Every later
stage is fixing AMPLITUDE (`A[modew]`: `0.740 -> 0.886 -> 0.942 -> 0.950`), not phase.

**Prediction, and it is CONFIRMED**: starting the anneal LOOSER cannot help, because a looser first
stage is MORE prior-dominated (closer to zero), not closer to the truth's phases. Running from
`noise_frac=1e3` (`heft_p3_1_wf_anneal.py 1e-4 6 10 1e3 120`), with `r[worst]` tracked against the
`0.788` plateau value as the escape criterion:

| stage | `r[unw]` | `r[modew]` | `r[worst]` | `A[modew]` | escaped? |
|---|---|---|---|---|---|
| after `1e+3` | `0.742928` | `0.680423` | `0.656917` | `0.002701` | no |
| after `1e+2` | `0.731915` | `0.666380` | `0.642979` | `0.026565` | no |
| after `1e+1` | `0.774992` | `0.715470` | `0.682514` | `0.140183` | no |
| after `1e+0` | `0.831267` | `0.822705` | `0.783314` | `0.408475` | no |
| after `1e-1` | `0.865284` | `0.910226` | **`0.786933`** | `0.719520` | no |
| after `1e-2` | `0.878477` | `0.941698` | `0.788158` | `0.889828` | no |

At `1e+3` the field is essentially annihilated (`A[modew]=0.002701`) while phase partially survives
(`r[unw]=0.742928`); `A` then recovers monotonically as the noise tightens. But `r[worst]` never
exceeds the plateau value. **The decisive number is the `1e-1` row: `r[worst]=0.786933`, identical
to SIX DECIMALS to what the optimizer reaches at `1e-1` starting directly from the Wiener filter
(`0.786933`, Scan B above).** Two entry points four orders of magnitude apart in starting noise
converge to the same `1e-1` mode. **That mode is an attractor of the loose-noise posterior, not an
artifact of where the continuation begins** -- which is exactly why no choice of starting noise can
route around it.

#### RETIRED: the `r > 0.999` gate. It is unreachable in principle at these shell widths.

**This supersedes the earlier "restate the gate" section**, which proposed keeping `r>0.999` and
merely reinterpreting when it applies. That does not go far enough. The Cauchy-Schwarz result below
means `r_shell < 1` for a PHASE-PERFECT estimator whenever the Wiener factor `c(k)` varies within a
shell -- so the gate is unreachable **at any noise level, by any estimator**, unless `c(k)` happens
to be constant across each shell. It is a SHELL-WIDTH artifact, not a quality criterion.

Quantitatively, the deficit is fully accounted for by dispersion alone. For a phase-perfect
estimator `r_amp = <a>/sqrt(<a^2>) = 1/sqrt(1 + (sd(a)/<a>)^2)` identically. Arm C's lowest shell
has `sd(a)/<a> = 0.6885`, giving `1/sqrt(1.4740) = 0.8236` against a measured `r_amp = 0.823651` --
agreement to four digits, from shell width alone, with zero phase error. **Reaching `r > 0.999`
would require `sd(a)/<a> < 0.045`, i.e. a Wiener factor essentially constant within every shell.**

A further consequence worth stating because it affects comparability: **narrowing the shells raises
`r` mechanically, with no change whatsoever in reconstruction quality.** Any `r` quoted without its
binning is not comparable to any other `r`.

**Adopted replacement set**, all four basis-clean with known ideal limits, phase and amplitude
reported SEPARATELY rather than conflated:

| statistic | measures | ideal |
|---|---|---|
| `cos(dphi)` | phase agreement, amplitude-weighted | `1` |
| `med\|dphi\|` | phase agreement, robust to outlier modes | `0` |
| `<a>` | mean amplitude ratio (the Wiener shrinkage itself) | `1` |
| `sd(a)/<a>` | within-shell amplitude dispersion | `0` |

`r` and `r_amp` may still be reported for continuity with earlier numbers, but **no gate or
go/no-go decision in this program should rest on shell-aggregated `r` again.** Note that the
WF->MAP headline was already partly quoted in the right terms: `A[modew]` `0.499 -> 0.951` is an
amplitude statement and stands; the `r` figures alongside it were the misleading half.

#### `r[worst]` is NOT a phase statistic -- and the test box is nearly linear. Two corrections.

The interpretation above rests on `r[worst]=0.787` meaning "wrong phases," and on the forward
model's nonlinearity being the cause. **Both deserved testing rather than assertion, because this
test box is nearly LINEAR**: `RES=16`, `BOXSIZE=200` gives `dx=12.5 Mpc/h` and `k_Nyq=0.2516`, so
the whole 5-shell band sits at or below the onset of nonlinearity. **Measured directly (not
assumed): RMS displacement is `4.167 Mpc/h` = `0.333` of a cell.** Advection is nearly a no-op and
the quadratic operators are perturbative. In that regime one expects nearly pure amplitude
shrinkage -- so `0.787` needed explaining.

**Three self-consistent arms** (`heft_p3_1_phase_mechanism.py`; the mock is REGENERATED with the
same bias the model uses, so this tests mechanism, not misspecification), all at `noise_frac=1e-1`,
all started from the same fresh prior draw:

| arm | description | `-lnP` | `r[unw]` | `r[modew]` | `r[worst]` |
|---|---|---|---|---|---|
| C | no quadratic bias, NO advection (`psi=0`) -- exactly linear, k-diagonal | `8.933e2` | `0.883202` | `0.950307` | `0.790546` |
| B | no quadratic bias, full advection | `7.733e2` | `0.880927` | `0.942187` | `0.792207` |
| A | full bias + advection (standard config) | `9.220e2` | `0.774588` | `0.752507` | `0.723557` |

**Arm C is a test of the test**: a model exactly linear and k-diagonal in `delta_L` has a MAP that
is a per-mode REAL rescaling of `s_true`, so it CANNOT contain phase error. It returned
`r[worst]=0.790546` -- essentially the full model's `0.787`. **That falsifies the reasoning, not the
code.** The missing arithmetic: with `s_MAP(k) = c(k) s_true(k)`, `c` real positive,

    r_shell = sum(c*w) / sqrt(sum(c^2*w) * sum(w)),   w = |s_true|^2

which by Cauchy-Schwarz is `<= 1` with equality **iff `c(k)` is CONSTANT across the shell**. The
Wiener factor `c = F/(1+F)` varies strongly WITHIN a broad log-spaced shell because
`F ~ R(k)^2 P_lin(k)/noise_var` and `P_lin` spans orders of magnitude. **`r_shell < 1` is therefore
EXPECTED for a perfectly phase-preserving estimator**, and the deficit measures within-shell
amplitude DISPERSION.

**Decomposition** (`heft_p3_1_r_decomposition.py`), writing `a(k)=|s_MAP|/|s_true|`,
`phi(k)=arg(s_MAP)-arg(s_true)`, `w=|s_true|^2`; `r_amp` is `r` recomputed with phases forced to
zero (same `a(k)`), so `r` vs `r_amp` separates the two effects:

*Arm C -- linear, k-diagonal null control:*

| k-shell | `r` | `r_amp` | `cos(dphi)` | `<a>` | `sd(a)/<a>` | `med\|dphi\|` |
|---|---|---|---|---|---|---|
| 0.031-0.048 | `0.790562` | `0.823651` | `0.959826` | `0.6474` | `0.6885` | **`0.0000`** |
| 0.048-0.072 | `0.792485` | `0.853807` | `0.928178` | `0.6732` | `0.6097` | **`0.0000`** |
| 0.072-0.110 | `0.937247` | `0.954831` | `0.981584` | `0.8868` | `0.3112` | **`0.0000`** |
| 0.110-0.166 | `0.930655` | `0.946488` | `0.983271` | `0.8536` | `0.3410` | **`0.0000`** |
| 0.166-0.252 | `0.965059` | `0.974855` | `0.989951` | `0.8350` | `0.2286` | **`0.0000`** |

**The median per-mode phase difference is EXACTLY ZERO in every shell** -- the estimator is
phase-preserving, exactly as the k-diagonal argument requires, confirming the analytic reasoning
once the right statistic is used. Yet `r_amp` is only `0.82-0.97`, driven by within-shell amplitude
dispersion reaching `sd(a)/<a> = 0.69`.

*Arm A -- full bias + advection:*

| k-shell | `r` | `r_amp` | `cos(dphi)` | `<a>` | `sd(a)/<a>` | `med\|dphi\|` |
|---|---|---|---|---|---|---|
| 0.031-0.048 | `0.738852` | `0.811872` | `0.910060` | `0.6737` | `0.7191` | `0.1461` |
| 0.048-0.072 | `0.734011` | `0.841214` | `0.872562` | `0.6063` | `0.6428` | `0.2767` |
| 0.072-0.110 | `0.856629` | `0.938962` | `0.912316` | `0.8362` | `0.3664` | `0.2845` |
| 0.110-0.166 | `0.819669` | `0.907121` | `0.903595` | `0.7553` | `0.4640` | `0.3512` |
| 0.166-0.252 | `0.723536` | `0.886803` | `0.815892` | `0.7016` | `0.5211` | `0.5224` |

**CORRECTION 1 -- what `r[worst]~0.79` actually measures.** It is dominated by within-shell
amplitude dispersion, not phase. A phase-perfect estimator reproduces it. **`r` aggregated over
broad log-spaced shells is the WRONG statistic for reading phase agreement**; `cos(dphi)` and
`med|dphi|` are the right ones, and this program has been over-reading `r` throughout. Quantifying
the split for the full model: amplitude dispersion accounts for `1.00 -> ~0.81-0.97` (`r_amp`), and
phase for the remaining `r_amp -> r`, i.e. roughly a `0.07-0.16` further reduction -- **amplitude
dispersion is the larger contributor by about 3x.**

**CORRECTION 2 -- phase error IS real, and it is the QUADRATIC BIAS OPERATORS, not advection.**
Arm C vs arm B (`0.790546` vs `0.792207`) shows advection contributes essentially NOTHING at this
resolution -- exactly as `0.333` cells of displacement predicts. Arm B vs arm A (`0.792207` vs
`0.723557`) isolates the quadratic operators `O_delta2`/`O_s2` as the whole of the difference. And
the decomposition confirms it is genuinely phase: `med|dphi|` goes from EXACTLY `0` (arm C) to
`0.146 -> 0.522` radians (arm A), **growing monotonically with `k`** -- the physically sensible
trend for a nonlinear mechanism, and internal evidence that the attribution is right. So the
original claim "the forward model's nonlinearity rearranges phase" survives in substance, but it is
specifically the quadratic BIAS, it is sub-dominant to amplitude dispersion, and the argument
originally offered for it (`r != 1` implies phase error) was invalid.

**CORRECTION 3 -- the "unique attractor" claim is RETRACTED.** The claim was that the `1e-1` mode is
"an attractor of the loose-noise posterior, not an artifact of initialization," based on two runs
agreeing to six decimals (`r[worst]=0.786933`). **Those two runs shared the same starting field.**
Both `heft_p3_1_wf_anneal.py` (from `noise_frac=1e3`) and the direct `1e-1` run begin at the SAME
Wiener-filter point; they differed only in the NOISE LADDER. So the agreement shows the ladder does
not matter -- a real but much weaker result -- not that the mode is independent of initialization.
The arms above settle the stronger question directly: **arm A is the same model at the same noise
started from a fresh PRIOR DRAW, and it reaches `r[worst]=0.723557` at `-lnP=9.220e2`, versus
`0.786933` at `-lnP=6.872e2` from the WF start.** Different initializations reach genuinely
different optima, and the WF start finds a better one. **Initialization does matter**, which
strengthens rather than weakens the multimodality picture while removing an overclaim from it.

**And they are genuinely DIFFERENT BASINS, not the same basin entered at different depths** --
which was the last gap in the multimodality argument, since the two endpoints differ in `-lnP` and
the earlier barrier test had only ever been run from the WF-derived one. Converging both and
interpolating BETWEEN THE TWO CONVERGED POINTS (`heft_p3_1_basin_interp.py`, `noise_frac=1e-1`,
200 L-BFGS iterations each):

| `t` | `f` | | `t` | `f` |
|---|---|---|---|---|
| 0.00 (prior-draw opt) | `9.21408678e2` | | 0.55 | `1.14933239e3` |
| 0.10 | `9.55849495e2` | | 0.65 | `1.07005989e3` |
| 0.20 | `1.03132123e3` | | 0.75 | `9.46343805e2` |
| 0.30 | `1.11031021e3` | | 0.85 | `8.07748571e2` |
| 0.40 | `1.16276179e3` | | 0.95 | `7.04137415e2` |
| 0.45 | **`1.17213795e3`** (max) | | 1.00 (WF opt) | `6.87212689e2` |

**A ridge at `t=0.45` reaching `1.172e3` -- `1.27x` above the higher endpoint and `1.71x` above the
WF optimum.** So this is a SECOND, INDEPENDENT instance of multimodality, established between two
points neither of which was involved in the original plateau/barrier test.

*Convergence caveat*: the WF optimum is converged to `|grad|=9.38e-7` (a true stationary point);
the prior-draw optimum only to `|grad|=1.44`. So the `t=0` endpoint could descend further -- but
the ridge sits `1.27x` above BOTH endpoints, so further descent at `t=0` cannot remove it along
this line.

**This turns a retraction into a positive result, and it is one the ATLAS integration should get
credit for**: the Wiener filter does not merely provide a WARM start, it provides a BETTER BASIN.
Same model, same noise, same optimizer, same budget -- the WF start reaches `-lnP=687.2` while a
fresh prior draw reaches `921.4`, a factor `1.34` worse in posterior density, separated by a real
barrier. **The linear estimator is doing genuine work that the optimizer cannot do for itself.**

**What survives all three corrections**: the barrier measurement itself (a ridge at `2.18x` the
plateau, from a converged point), the budget and HVP exclusions, and the finding that descent from
a truth-free start does not reach the truth's basin. Those are statements about `-lnP` values and
about method, and none of them depend on reading `r` as a phase statistic.

**What this redirects effort toward**: the fix must be a better STARTING POINT, not a better path
or budget. But note the near-linear caveat now applies to the PHYSICAL conclusion: at `0.333` cells
of displacement, a 2LPT/Zel'dovich reconstruction is nearly the same object as the linear Wiener
filter, so testing it HERE would likely produce an uninformative null. **The phase mechanism is
measurable at this resolution (it is the quadratic bias, and it is real), but any claim about
whether a Lagrangian initializer helps needs a genuinely nonlinear box** -- `RES=32` at the same
`BOXSIZE=200` (`dx=6.25`, `k_Nyq=0.503`, displacement ~0.67 cells) is the natural step, keeping
`k_F` fixed so the existing low-k shells stay comparable.

**Consequence for the program, stated plainly: MAP from a realistic, truth-free start is not
guaranteed to find the truth's basin, and no optimizer budget or preconditioner fixes that.** The
Wiener filter -- the standard, defensible linear estimator, and the one this project's own ATLAS
integration exists to provide -- lands in the attraction region of a different, strictly worse
optimum. This is a property of the P3.1 posterior, not of the optimizer.

**Candidate responses, one now under test:**
- *Anneal from a much LOOSER noise.* As `noise_frac -> inf` the posterior tends to the PRIOR, which
  is unimodal with its mode at 0, so a continuation begun there has no wrong mode to commit to in
  its first stage. Under test (`heft_p3_1_wf_anneal.py` now takes the loosest stage as an argument;
  started at `noise_frac=1e3`). Early behaviour is exactly as designed: after the `1e3` stage the
  prior has won almost completely (`A[modew]=0.002701`, i.e. the field is pulled to ~0) while phase
  information partially survives (`r[unw]=0.742928`), and `A` then grows back as the noise tightens
  (`A[modew]=0.026565` after the `1e2` stage). Whether it ends in the truth's basin is the open
  question.
- *Sampling rather than optimization -- but NOT because HMC "crosses" this barrier.* An earlier
  draft of this section claimed a `~3.5e3` barrier in `-ln P` "is exactly what HMC exists to
  cross." **That is wrong and is retracted.** Metropolis acceptance goes as `exp(-Delta H)`, and
  `exp(-3.5e3)` is zero to any precision -- HMC tunnels through a ridge of this height no more than
  gradient descent climbs it. What sampling actually changes is the PROBLEM: HMC explores the
  typical set rather than descending to a mode, so from a start already in the right region it
  never needs to tunnel at all. The mechanism that genuinely crosses barriers is SIMULATED
  TEMPERING along a noise ladder -- the sampling analogue of the annealing already built here, and
  a natural reuse of the same `noise_frac` stages.
- *A better initializer than the linear WF -- the highest-value option, because the basin is
  committed in the first stage.* The Wiener filter is the LINEAR estimator (mode-diagonal in k);
  the natural next rung is a 2LPT/Zel'dovich reconstruction, backward-evolving the observed field
  under the forward model's own low-order inverse. That starts far closer in PHASE than any
  mode-diagonal linear filter can, and this project already has `local_2lpt.fft_2lpt`
  differentiable and validated (it is what P1 was built on), so the machinery is in hand.

#### WITHDRAWN: the shrinkage-gate discrepancy, its sub-linear scaling, and the "aggregation
explains it" unification. All three were unconverged-optimizer artifacts.

> **Read this box before the section below.** The section reports a `150-2920x` gap between measured
> and predicted MAP shrinkage, a sub-linear two-noise scaling, and (in the follow-up) a claim that
> shell AGGREGATION explains the whole thing. **All three are withdrawn.** The measurements are
> real; the interpretation was not. They are kept in place because the way they failed is the
> useful part.
>
> **The order-of-magnitude check that breaks them**: aggregation cannot push `<a>` below the
> SMALLEST per-mode `c(k) = F/(1+F)` in a shell. With shell-mean `F ~ 1.4e5`, every mode would need
> `c > 0.99999` unless `F` spans 4-5 decades WITHIN a shell -- across a shell covering a factor
> ~1.5 in `k`, over which `P_lin` varies by ~3x. Independently: the optimizer reached `-lnP = 1411`
> where `f(truth) = 2055` is pure prior, and `c^2 * 2055 <= 1411` forces `c <~ 0.83`, nowhere near
> `F/(1+F) ~ 1 - 1e-5`.
>
> **The measurement that settles it** (`heft_p3_1_permode_fisher.py`): per-mode `F(k)` measured
> directly by finite-differencing INDIVIDUAL modes on the linear, k-diagonal arm C (exact for a
> quadratic model), at `noise_frac=1e-4`:
>
> | k-shell | `F_min` | `F_med` | `F_max` | log10 spread | `1-<c>` EXACT | `1-A_pred` | `1-A_meas` (400 it) |
> |---|---|---|---|---|---|---|---|
> | 0.031-0.048 | `1.27e5` | `1.79e5` | `3.58e5` | `0.45` | `5.79e-6` | `6.90e-6` | `6.21e-2` |
> | 0.048-0.072 | `7.94e4` | `1.24e5` | `2.06e5` | `0.41` | `1.03e-5` | `1.10e-5` | `1.43e-1` |
> | 0.072-0.110 | `3.99e4` | `7.98e4` | `1.40e5` | `0.55` | `1.23e-5` | `1.17e-5` | `6.08e-2` |
> | 0.110-0.166 | `1.14e4` | `2.70e4` | `5.75e4` | `0.70` | `4.96e-5` | `3.35e-5` | `6.73e-2` |
> | 0.166-0.252 | `3.39e3` | `5.58e3` | `1.16e4` | `0.54` | `1.73e-4` | `1.28e-4` | `3.32e-2` |
>
> `1-<c>` is the EXACT shell-aggregated MAP displacement for arm C, computed from the per-mode
> `F(k)` with **no optimizer in the loop** -- it is what the MAP's amplitude MUST be. The within-
> shell spread is `0.41-0.70` in log10 (a factor `2.5-5`), NOT the 4-5 decades aggregation would
> require, and consequently `1-<c>` differs from `1-A_pred` by **less than a factor 2**. Aggregation
> is a real but negligible effect here.
>
> **The measured `1-A_meas` is `10^3-10^4` times larger than BOTH.** It is therefore not the MAP's
> displacement at all -- it is how far a truncated optimizer travelled from its start. With
> `kappa ~ 1e6-1e8`, L-BFGS needs `~sqrt(kappa) = 1e3-1e4` iterations; the gate runs used 400, i.e.
> `3-25x` short. The trajectory table below shows this directly: `r[worst]` slides monotonically
> `1.000 -> 0.9686` over 400 iterations while the loss falls `2054 -> 1411`, with neither flattening.
>
> **This also kills the sub-linear scaling as evidence.** The tighter-noise problem is stiffer, so a
> fixed 400-iteration budget covers a smaller fraction of its distance-to-MAP; measured displacement
> then grows more slowly with noise than the true MAP displacement does -- sub-linearly, in every
> shell, worst where conditioning is worst. That is exactly the observed pattern. **The artifact and
> the claimed signal have the same signature, so the two-noise test cannot distinguish them**, and
> my earlier argument that under-convergence would "strengthen" the finding was backwards: it
> under-measures `1-A` at the TIGHTER noise, which IS the sub-linearity.
>
> **What this leaves**: the restated gate's FORM (compare the MAP against its analytically predicted
> shrinkage) is still right and is now exactly computable for a k-diagonal model without any Lanczos
> or Krylov machinery. What is withdrawn is every NUMBER derived from the truncated runs, and the
> claim that aggregation explains them.

#### The gate, restated so it is testable at finite noise -- and a 150-2920x discrepancy
#### [SUPERSEDED -- see the withdrawal box immediately above]

The gate as written (`r>0.999`, `|A-1|<1e-3`) is a NOISELESS-RECOVERY criterion: it asks the MAP to
EQUAL the truth. At any nonzero declared noise the MAP is SUPPOSED to differ from the truth by the
prior's shrinkage, so this gate can only pass in the `noise_frac -> 0` limit, and a "FAIL" at finite
noise carries no information about whether anything is wrong. The testable restatement: **does the
MAP sit where the model analytically predicts?** In the whitened variable the prior has unit
curvature per real dof and the likelihood has curvature `F(k)`, with the likelihood's peak exactly
at `x_true` (zero residual by construction), so

    (1 + F(k)) x_MAP = F(k) x_true   =>   A_pred(k) = F(k)/(1+F(k)),   1 - A_pred = 1/(1+F(k))

`heft_p3_1_shrinkage_gate.py` measures `F(k)` on the SAME shells the gate reports on (Rademacher/
Hutchinson probe, central FD, at `s_true`, `eps=1e-2`) rather than interpolating the 8-shell
preconditioner probe, so the comparison is like-for-like:

| k-shell | modes | `F(k)` | `A_pred` | `1-A_pred` |
|---|---|---|---|---|
| 0.0314-0.0476 | 13 | `3.92385e5` | `0.999997451` | `2.5485e-6` |
| 0.0476-0.0722 | 25 | `2.20340e5` | `0.999995462` | `4.5384e-6` |
| 0.0722-0.1095 | 69 | `1.39981e5` | `0.999992856` | `7.1438e-6` |
| 0.1095-0.1659 | 246 | `2.73692e4` | `0.999963464` | `3.6536e-5` |
| 0.1659-0.2516 | 797 | `4.34413e3` | `0.999769857` | `2.3014e-4` |

`F(k)` falls monotonically with `k` by a factor `~90` across the band -- the expected Wiener
behaviour (least information where the signal is weakest). Running L-BFGS from the truth toward the
MAP at `noise_frac=1e-4` for 400 iterations:

| iteration | loss | `r[unw]` | `r[modew]` | `r[worst]` |
|---|---|---|---|---|
| 0 | `2.054e3` | `1.000000` | `1.000000` | `1.000000` |
| 40 | `1.656e3` | `0.999488` | `0.998349` | `0.997688` |
| 80 | `1.515e3` | `0.998440` | `0.994979` | `0.992982` |
| 120 | `1.457e3` | `0.997489` | `0.991976` | `0.988833` |
| 160 | `1.433e3` | `0.996624` | `0.989331` | `0.985236` |
| 200 | `1.424e3` | `0.995897` | `0.987207` | `0.982416` |
| 240 | `1.419e3` | `0.995225` | `0.985349` | `0.980028` |
| 280 | `1.417e3` | `0.994550` | `0.983598` | `0.977864` |
| 320 | `1.415e3` | `0.993721` | `0.981566` | `0.975451` |
| 360 | `1.413e3` | `0.992559` | `0.978919` | `0.972478` |
| 399 | `1.411e3` | `0.990852` | `0.975273` | `0.968602` |

The trend is monotone in both quantities: loss falls `2054 -> 1411` while `r[worst]` falls
`1.000000 -> 0.968602`, and BOTH are still moving at iteration 399. Final comparison:

| k-shell | modes | `A_meas` | `A_pred` | `1-A_meas` | `1-A_pred` | ratio |
|---|---|---|---|---|---|---|
| 0.0314-0.0476 | 13 | `0.99534362` | `0.99999745` | `4.6564e-3` | `2.5485e-6` | **1827.1** |
| 0.0476-0.0722 | 25 | `0.98674593` | `0.99999546` | `1.3254e-2` | `4.5384e-6` | **2920.4** |
| 0.0722-0.1095 | 69 | `0.99020612` | `0.99999286` | `9.7939e-3` | `7.1438e-6` | **1371.0** |
| 0.1095-0.1659 | 246 | `0.95473871` | `0.99996346` | `4.5261e-2` | `3.6536e-5` | **1238.8** |
| 0.1659-0.2516 | 797 | `0.96546776` | `0.99976986` | `3.4532e-2` | `2.3014e-4` | **150.0** |

**The MAP is displaced from the truth by 150-2920x MORE than the mean-diagonal Fisher predicts**,
and the discrepancy shrinks monotonically with `k` (1827, 2920, 1371, 1239, 150) -- i.e. the
prediction is worst exactly where `F` is largest. Because the run was still descending, `1-A_meas`
is a LOWER bound and every ratio is a lower bound too.

**Leading explanation, NOT yet directly verified: the shell-MEAN Fisher is the wrong summary,
because shrinkage is dominated by the SMALLEST eigenvalues while the mean is dominated by the
largest.** A Hutchinson probe measures `trace/N`, i.e. the MEAN eigenvalue over the shell (the
trace is basis-independent, so this is exactly the mean eigenvalue, not merely the mean of the
diagonal in some basis). But the displacement is `E[1/(1+lambda)]` over the shell's eigenvalue
SPECTRUM, and `1/(1+lambda)` is convex, so by Jensen `E[1/(1+lambda)] >= 1/(1+E[lambda])` -- with a
broad spectrum the true shrinkage can exceed the mean-Fisher prediction by orders of magnitude.
Quantitatively, a handful of weakly-constrained directions per shell (`lambda ~ 1e2` against a shell
mean of `~4e5`) reproduces the observed ratios. That the discrepancy is largest where `F` is largest
is consistent: the stiffest shells have the widest dynamic range between their stiffest and softest
directions. **This is the same within-shell/off-diagonal heterogeneity that surfaced earlier in
this investigation, now with a number attached** -- and it is also why a diagonal preconditioner
only partly helps.

**The explanation is now CONFIRMED, without needing Lanczos, by a two-noise-level scaling test.**
The two candidate readings make opposite predictions about how measured shrinkage scales with the
declared noise. Mean-Fisher-with-a-wrong-normalization: shrinkage `~ 1/F ~ noise_var`, i.e. STRICTLY
LINEAR -- a 100x noise change must give a 100x shrinkage change. Soft-direction saturation: any
directions with `lambda <~ 1` are prior-dominated at BOTH noise levels and contribute a
noise-INDEPENDENT floor, so the scaling must be SUB-LINEAR. Repeating the gate at
`noise_frac=1e-2` (100x looser than the `1e-4` run above, 400 L-BFGS iterations each):

| k-shell | modes | `1-A_meas` @`1e-2` | `1-A_meas` @`1e-4` | MEASURED ratio | PREDICTED ratio | meas/pred @`1e-2` | meas/pred @`1e-4` |
|---|---|---|---|---|---|---|---|
| 0.031-0.048 | 13 | `2.0084e-1` | `4.6564e-3` | **43.13** | `100.0` | `788` | `1827` |
| 0.048-0.072 | 25 | `2.3438e-1` | `1.3254e-2` | **17.68** | `100.0` | `517` | `2920` |
| 0.072-0.110 | 69 | `8.8500e-2` | `9.7939e-3` | **9.04** | `99.9` | `124` | `1371` |
| 0.110-0.166 | 246 | `1.0380e-1` | `4.5261e-2` | **2.29** | `99.6` | `28.5` | `1239` |
| 0.166-0.252 | 797 | `1.0657e-1` | `3.4532e-2` | **3.09** | `97.8` | `4.7` | `150` |

**The prediction scales by exactly 100x (as it must, being linear in `noise_var`); the measurement
scales by only 2.3-43x.** Strongly sub-linear, in every shell. Equivalently, the meas/pred
discrepancy GROWS as the noise tightens -- mean `292x` at `1e-2` rising to `1501x` at `1e-4` --
which is precisely what a fixed, noise-independent floor does against a prediction that keeps
shrinking linearly. **This confirms the soft-direction/eigenvalue-spectrum explanation and rules
out a simple normalization error in the mean-Fisher picture.**

The sub-linearity is strongest at HIGH `k` (shells 4-5 scale by only `2.29x` and `3.09x`), which is
where `F` is smallest and therefore where the largest fraction of directions sit at
`lambda <~ 1` -- internally consistent with the mechanism.

*Caveat*: neither run was fully converged (both still descending at iteration 400), so both
`1-A_meas` values are LOWER bounds. The conclusion rests on their ratio, which would require the
two runs to be biased in opposite directions to overturn; and under-convergence at the tighter
noise (the slower, stiffer problem) would make the measured ratio even more sub-linear, i.e.
strengthen rather than weaken the finding.

**Consequence for the restated gate: the FORM is right and the predicted value must not be
computed from a mean Fisher** -- doing so under-predicts shrinkage by 2-3 orders of magnitude here.

**FOLLOW-UP that simplifies the explanation: running the same gate on the LINEAR, k-DIAGONAL null
control (arm C) shows the discrepancy is essentially ALL shell aggregation -- no separate
"off-diagonal soft direction" mechanism is needed.** Arm C has no off-diagonal structure whatsoever
(its Hessian eigenvectors ARE the Fourier modes), yet at `noise_frac=1e-4` it gives:

| k-shell | modes | `F(k)` | `1-A_meas` | `1-A_pred` | ratio |
|---|---|---|---|---|---|
| 0.031-0.048 | 13 | `1.44825e5` | `6.2091e-2` | `6.9048e-6` | **8992** |
| 0.048-0.072 | 25 | `9.09855e4` | `1.4338e-1` | `1.0991e-5` | **13045** |
| 0.072-0.110 | 69 | `8.53568e4` | `6.0779e-2` | `1.1715e-5` | **5188** |
| 0.110-0.166 | 246 | `2.98191e4` | `6.7284e-2` | `3.3534e-5` | **2006** |
| 0.166-0.252 | 797 | `7.80245e3` | `3.3225e-2` | `1.2815e-4` | **259** |

**The null control's discrepancy (259-13045x) is as large as or LARGER than the full model's
(150-2920x).** Since arm C is exactly k-diagonal, this rules out off-diagonal/rotated
soft-direction structure as a necessary ingredient.

**The unification**: for a k-diagonal model, "the eigenvalue spectrum within a shell" and "the
variation of `F(k)` within a shell" are THE SAME THING -- the eigenvalues simply ARE the per-mode
`F(k)`. So what earlier sections of this document described as two mechanisms (Jensen on shell
aggregation, and an off-diagonal soft-direction spectrum) are one: **`F(k)` varies by orders of
magnitude within each broad log-spaced shell, and no shell MEAN can represent it.** That single
statement also explains the sub-linear two-noise scaling above -- the modes at the low-`F` end of a
shell are prior-dominated at BOTH noise levels and contribute a noise-independent floor -- so the
scaling test and this one agree on one mechanism rather than two.

**Practical consequence**: a correct predictor needs `E[1/(1+F(k))]` evaluated over the shell's own
`F(k)` DISTRIBUTION, which is directly computable from the per-mode `F(k)` without any Lanczos
machinery for a k-diagonal model. **Lanczos is therefore demoted further** -- it would only be
needed to establish whether the FULL model's Hessian carries genuinely non-Fourier eigenvectors,
which is now a separate and much less urgent question, since aggregation alone already accounts for
the discrepancy.

#### Summary of what is now excluded, established, and open

**Excluded as explanations for the WF->MAP plateau**: iteration budget (a `sqrt(kappa)`-scaled
schedule reaches the identical point to 4 decimals via a completely different trajectory);
gradient/HVP accuracy (exact to `5e-12` over a 1000x eps range); and a naive reading of the
gradient direction (which points toward the truth at the plateau and is nonetheless useless).

**Established**: the plateau is a genuine distinct local optimum, separated from the truth's basin
by a ridge `2.18x` above it in `-ln P`; the basin is committed within the first annealing stage;
MAP from a Wiener-filter start therefore cannot reach the truth by descent at any budget.

**Also established since**: a prior-dominated continuation (`noise_frac=1e3`) does NOT avoid the
wrong mode -- it reaches the same `1e-1` optimum (`r[worst]=0.786933`) as a run started directly at
the WF. **CAREFUL about what that does and does not show**: both runs begin at the SAME Wiener
field and differ only in the NOISE LADDER, so it establishes that the ladder does not matter, NOT
that the mode is initialization-independent. The stronger statement is FALSE -- a fresh prior draw
reaches a different, worse optimum (`-lnP=921.4` vs `687.2`), and the two are separated by a real
ridge (`1.27x` above both endpoints). **Initialization changes the basin.** See Correction 3.

**Also established**: `initialization quality is worth a factor 1.34 in posterior density` --
the Wiener filter provides a better BASIN, not merely a warm start, which is a positive result for
the ATLAS integration.

**WITHDRAWN since** (see the withdrawal box): the `150-2920x` shrinkage-gate discrepancy, its
sub-linear two-noise scaling, and the claim that shell aggregation explained them. Direct per-mode
`F(k)` measurement shows the within-shell spread is only `0.41-0.70` decades, aggregation shifts the
prediction by `<2x`, and the exact MAP displacement (`1-<c> = 5.8e-6` to `1.7e-4`) is `10^3-10^4`
times SMALLER than what the truncated 400-iteration runs measured. Those runs were `3-25x` short of
the `~sqrt(kappa)` iterations required.

**Open**: a converged shrinkage-gate measurement (for arm C this needs no optimizer at all -- the
k-diagonal MAP is available in closed form from the per-mode `F(k)`; for the full model it needs a
budget scan at `1600`/`6400` iterations to demonstrate a plateau); whether a 2LPT/Zel'dovich
initializer helps, which **cannot be tested at this resolution** because advection contributes
essentially nothing here (`0.790546 -> 0.792207`, arm C vs B) and a Lagrangian initializer's whole
advantage is undoing advection -- `RES=32` at fixed `BOXSIZE=200` is the prerequisite; and simulated
tempering along the noise ladder as the barrier-crossing sampling analogue of the annealing built
here. NOTE that plain HMC is NOT such a mechanism -- see the retraction above.

**A durability line worth drawing across this whole section**: every result that survived scrutiny
is either `-lnP`-based (the `2.18x` plateau ridge, the `1.27x` basin ridge, the WF-vs-prior-draw
`687` vs `921`) or method-based (the budget exclusion via two-trajectory agreement, the HVP eps-scan,
the descent-direction gate). **Every result that had to be withdrawn or restated was expressed
through shell-aggregated `r` or through a truncated optimizer's displacement.** That is a clean
line, and the arms are what made it visible.

New files this section: `investigations/heft_p3_1_wf_anneal.py` (sqrt(kappa)-scaled anneal with a
configurable loosest stage, plus a Newton-CG endgame), `investigations/heft_p3_1_shrinkage_gate.py`
(the restated gate). `heft_p3_1_map` now reports `A(k)` alongside `r(k)` as a co-primary statistic,
since the WF->MAP amplitude restoration (`A[modew]` `0.499 -> 0.951`) is the strongest truth-free
result in this track and was previously buried under a gate failure.

### Does the POSTERIOR contain the truth's phases? HMC on the typical set says NO at this noise.

Every result above measures where DESCENT goes. But `s_true` is a TYPICAL PRIOR DRAW, and in high
dimensions a typical draw is not the mode of a Gaussian -- the mode is at zero and a typical draw
sits at `-ln P ~ d_eff/2`. So "the MAP is more shrunk than the truth" is the ORDINARY
high-dimensional statement, and `f(truth)=2055 > f(mode)=687` is what SHOULD happen rather than a
pathology. The question inference actually asks is whether the POSTERIOR CONCENTRATES on fields
with high agreement to the truth -- a sampling question needing no barrier crossing.

`heft_p3_1_hmc_typical_set.py`: HMC in the whitened variable from the converged `noise_frac=1e-1`
mode, diagonal mass `M(k)=1+F(k)`, TRUE gradient `conj(g)`, real inner products throughout,
`n_leap=10`, pilot-selected `eps=6.4e-2`, 120 samples, acceptance `0.983`, first 40 discarded:

| quantity | mode | typical set (mean +/- std) | posterior mean | truth |
|---|---|---|---|---|
| `-lnP` | `687.2` | `2749.5` | -- | `2055.4` |
| `A[unw]` | `0.759` | `0.831 +/- 0.004` | -- | `1.0` |
| `r[unw]` | `0.865` | `0.809 +/- 0.003` | `0.853` | `1.0` |
| `r[modew]` | `0.910` | `0.756 +/- 0.009` | `0.877` | `1.0` |
| `r[worst]` | `0.787` | `0.708 +/- 0.013` | `0.785` | `1.0` |

The chain leaves the mode within ~10 samples and settles at `-lnP ~ 2.75e3`, ABOVE the truth's
`2055.4` -- confirming directly that the mode sits far in the tail and that the truth, which
satisfies the likelihood exactly, is BETTER than a typical posterior sample. **But the typical set
does NOT have higher agreement with the truth than the mode**: `A` improves (`0.759 -> 0.831`,
toward 1) while `r[worst]` DROPS (`0.787 -> 0.708`). The posterior mean recovers roughly to the
mode's value (`r[worst]=0.785`).

**Verdict: at this noise the posterior genuinely does not contain the truth's phases -- MAP was not
the wrong estimator.** Honest scope: `noise_frac=1e-1` is a very weak likelihood, so this verges on
"there is little information at 1e-1" and does NOT transfer to tight noise. The same test at
`1e-6` is the one that would bear on the P3.1 regime, and was not run.

### RES=128 at dx=0.25 Mpc/h: attempted, and the CONFIGURATION is the finding

Per instruction, the resolution was raised to `RES=128` with `dx=0.25 Mpc/h`, i.e.
`BOXSIZE=32 Mpc/h`. `heft_diff_forward` now reads `HEFT_RES`/`HEFT_BOXSIZE` from the environment so
the whole script family is re-pointable, and `heft_p3_1_map.build_mass_for_config` MEASURES the
preconditioner Fisher at whatever config is active (the hardcoded `_FISHER_VALS_REF` table is
specific to `RES=16/BOXSIZE=200` and is meaningless elsewhere -- using it would have silently
produced a garbage preconditioner).

**Cost is workable** (`heft_p3_1_config_bench.py`): `67,297` CFL substeps (the substep count is
`cs*Delta_eta/dx` with `Delta_eta ~ 8270 Mpc/h` set by COSMOLOGY, not box size, so it scales as
`1/dx` however small the box), `1.4e11` field-solve cell-updates per forward eval, `3.83s` warm
forward, `10.87s` warm gradient, `~27s` per L-BFGS iteration, `~54 min` per 120-iteration run.

**The physical regime is what was wanted**: RMS displacement `3.4925 Mpc/h` = **`13.970` cells**,
versus `0.333` cells at the default config -- a `42x` increase, so advection now dominates instead
of doing nothing.

**But the linear field at this configuration is not a physical initial condition.** Measured
`sigma(delta_L)` for a genuine `P_lin(k)`-consistent draw at `a=1` normalization:

| config | `dx` | `sigma(delta_L)` | `min(delta_L)` | `k_Nyq` |
|---|---|---|---|---|
| RES=16, BOX=200 | `12.50` | `0.932` | `-3.62` | `0.251` |
| RES=32, BOX=200 | `6.250` | `1.462` | `-6.69` | `0.503` |
| RES=64, BOX=200 | `3.125` | `2.090` | `-10.30` | `1.005` |
| **RES=128, BOX=32** | **`0.250`** | **`5.026`** | **`-24.82`** | **`12.566`** |

`delta_L = -24.8` is not a density perturbation in any meaningful sense (`delta > -1` is required),
so the 2LPT displacement built from it produces wholesale shell crossing and a 2-step BullFrog on
top of that is not a forward model whose optimization geometry is interpretable. **The driver is
the small BOX, not the fine cells**: `k_F = 0.196 h/Mpc` means there are no large-scale modes to
carry the field while power is integrated all the way to `k = 12.6`.

**Three-arm result at this config** (120 L-BFGS iterations each, `noise_frac=1e-1`, fresh
prior-draw start, config-measured preconditioner):

| arm | `-lnP` | `r[unw]` | `r[modew]` | `r[worst]` |
|---|---|---|---|---|
| C: no quad, NO advection | `5.121e5` | `0.890185` | `0.985464` | `0.630749` |
| B: no quad, full advection | `5.317e6` | `0.070548` | `0.000555` | `-0.026755` |
| A: full bias + advection | `4.815e6` | `0.070576` | `0.001852` | `-0.028507` |

**Both arms with dynamics collapse to `r ~ 0` -- no phase recovery whatsoever -- while the
no-advection control still works.** And the per-shell tables show a specific, interpretable
signature: at `r ~ 0`, `A(k)` is nonetheless `0.94-1.07` across shells (arm A: `0.941`, `0.985`,
`1.002`, `0.984`). **The reconstruction reproduces the AMPLITUDE almost exactly while retaining
ZERO phase information.** That is the expected outcome when the forward model has been driven into
a regime where phase information is effectively destroyed (or the landscape is chaotic enough that
the optimizer finds a field matching the statistics but not the realization).

**Verdict: this is a real measurement of an unphysical configuration, not an informative answer to
the inference question.** It does NOT establish anything about whether MAP works in a genuinely
nonlinear but physical regime, and it should not be cited as such. It does add one clean, quotable
observation -- the `r ~ 0` with `A ~ 1` signature, i.e. amplitude survives where phase does not.

**Recommended configuration for the actual test: `RES=64` at `BOXSIZE=200`** -- `dx=3.125`,
`sigma(delta_L)=2.09`, `k_Nyq=1.005`, and ~`1.3` cells of displacement (`4x` the default, so
advection genuinely matters) while keeping `k_F=0.031` FIXED so every low-k shell stays directly
comparable to all the numbers above. `RES=32` (`0.67` cells, `sigma=1.46`) is the cheaper fallback.
Keeping `dx=0.25` while enlarging the box to fix `sigma` would need `RES>=800` at `BOXSIZE=200`,
which is far beyond what this test needs.

#### Starting AT the truth at RES=128: the phase loss is confined to the TOP k-shell

The cold-start collapse (`r~0`, `A~1`) leaves two readings: the truth is a good point the optimizer
cannot FIND, or the landscape does not favour the truth at all. Starting exactly on the truth
separates them (`heft_p3_1_truth_perturb.py`, `noise_frac=1e-1`, 120 L-BFGS iterations, three
starts). **The answer is neither, cleanly: the truth is retained almost perfectly at every scale
except the top shell.**

First, two checks that make the rest trustworthy. `-lnP(truth) = 1.048566e6` equals the pure-prior
value `0.5*sum|x_true|^2` to all printed digits, confirming the residual is exactly zero at the
truth. And the descent gate at the start passes with ratio `1.0000`.

Second, **the measured Fisher at RES=128 is a GENUINE local curvature, not a chaos artifact** --
important, because `F = 9.58e7` at the lowest shell is enormous and would otherwise be suspect.
An eps-scan (`heft_p3_1_hvp_epsscan.py`) at both extreme shells:

| eps | `F` (lowest shell, n=38) | rel change | `F` (top shell, n=510263) | rel change |
|---|---|---|---|---|
| `1e-1` | `9.179443e7` | -- | `6.309079e1` | -- |
| `3e-2` | `9.548254e7` | `4.02e-2` | `6.309085e1` | `8.59e-7` |
| `1e-2` | `9.582105e7` | `3.55e-3` | `6.309086e1` | `1.90e-7` |
| `3e-3` | `9.586048e7` | `4.12e-4` | `6.309086e1` | `4.69e-8` |
| `1e-3` | `9.586386e7` | `3.52e-5` | `6.309086e1` | `8.98e-9` |
| `3e-4` | `9.586424e7` | `4.03e-6` | `6.309086e1` | `1.34e-10` |
| `1e-4` | `9.586428e7` | `4.15e-7` | `6.309086e1` | `5.95e-10` |

Both converge monotonically. The full-model Fisher spans `9.59e7` (lowest shell) to `63.1` (top
shell) -- a range of `1.5e6`, versus `1469 -> 19.7` for the unadvected control. **Advection raises
the likelihood's stiffness by ~5 orders of magnitude at large scales**, which is the quantitative
statement of "14 cells of displacement makes the model violently sensitive to the ICs."

**Final state, starting EXACTLY at the truth** (`-lnP: 1.048566e6 -> 4.233038e5`):

| k-shell | modes | `r` | `cos(dphi)` | `<a>` | `sd(a)/<a>` | `med\|dphi\|` |
|---|---|---|---|---|---|---|
| 0.196-0.451 | 38 | `1.000000` | `1.000000` | `1.000067` | `0.0002` | `0.0002` |
| 0.451-1.037 | 315 | `0.999997` | `0.999999` | `1.001113` | `0.0018` | `0.0015` |
| 1.037-2.382 | 3627 | `0.999908` | `0.999957` | `1.005182` | `0.0099` | `0.0079` |
| 2.382-5.474 | 42679 | `0.997159` | `0.998620` | `1.008161` | `0.0541` | `0.0453` |
| **5.474-12.58** | **510263** | **`0.912576`** | **`0.955112`** | **`0.751163`** | `0.3089` | **`0.2736`** |

**Four of five shells keep the truth essentially perfectly** -- `med|dphi|` from `0.0002` to
`0.045` radians, `<a>` within `0.8%` of 1. **All of the damage is in the top shell**
(`k > 5.5 h/Mpc`), where the optimizer shrinks amplitude to `<a>=0.751` and scrambles phase
(`med|dphi| = 0.274` rad). That shell holds `510263/556922 = 91.6%` of all modes, which is why it
dominates `r[modew]` and made the earlier mode-weighted numbers look uniformly bad.

The trade is legible in `-lnP`: shrinking the top shell to `a=0.751` releases roughly
`0.436 * 0.916 * 1.0486e6 ~ 4.2e5` of prior penalty, and the observed total drop is `6.25e5` -- the
same order. **The optimizer is buying a large prior gain at the cost of the smallest scales, and
leaving everything else on the truth.**

**Perturbed starts show the same structure, degrading smoothly with distance:**

| start | `-lnP` final | `r` shells 1-4 | `r` top shell | `med\|dphi\|` top shell |
|---|---|---|---|---|
| exactly truth | `4.233e5` | `1.000, 1.000, 1.000, 0.997` | `0.913` | `0.274` |
| truth + `0.1` | `1.158e6` | `0.996, 0.996, 0.994, 0.975` | `0.757` | `0.540` |
| truth + `0.3` | `2.269e6` | `0.952, 0.956, 0.956, 0.931` | `0.641` | `0.710` |
| cold (prior draw) | `4.815e6` | `~0` at EVERY shell | `~0` | -- |

**This is the answer to "what is going on with the phases."** Large-scale phase is recoverable and
robust -- it survives a `0.3` perturbation with `r ~ 0.95`. Small-scale phase (`k > 5.5 h/Mpc`) is
lost even starting from the exact truth, which is physically sensible: that is where 14 cells of
displacement destroys the correspondence between initial and final field. And the cold start's
`r ~ 0` **at every shell, including the large scales that a warm start recovers perfectly**, is
therefore a SEARCH/BASIN failure, not a statement that the information is absent -- consistent with
the RES=16 finding that initialization changes the basin, but with a far larger effect here.

**A correction to this script's own automated verdict**: it prints "the optimizer WALKS AWAY from
the truth and loses phase" based on a single threshold on the WORST shell (`med|dphi| > 0.05`).
That is too coarse and is misleading -- the worst shell is the only one that degrades. The
scale-resolved table above is the result; the one-line verdict should be ignored.

#### RES=64 / BOXSIZE=200 -- the config the physical conclusions should rest on, and it OVERTURNS
the RES=16 attribution

`RES=64` at the ORIGINAL `BOXSIZE=200` is the right test config for a reason easy to undervalue:
`k_F` stays at `0.0314`, so every shell is directly comparable to all the RES=16 numbers above
rather than a fresh binning. Measured: `dx=3.125`, `sigma(delta_L)=2.09`, `k_Nyq=1.005`, **RMS
displacement `6.956 Mpc/h` = `2.226` cells** (vs `0.333` at RES=16, `13.97` at the unphysical
RES=128), `5,384` CFL substeps, `4.34s` warm gradient, `~22 min` per 120-iteration run.

**Three arms at RES=64** (`noise_frac=1e-1`, prior-draw start, config-measured preconditioner):

| arm | `-lnP` | `r[unw]` | `r[modew]` | `r[worst]` |
|---|---|---|---|---|
| C: no quad, NO advection | `5.491e4` | `0.906165` | `0.978123` | `0.693488` |
| B: no quad, full advection | `7.914e4` | `0.514689` | `0.175136` | `0.133936` |
| A: full bias + advection | `9.169e4` | `0.114173` | `0.009366` | `-0.000940` |

**Compare the two resolutions directly** (`r[modew]`, same statistic, same shells):

| step | RES=16 (0.333 cells) | RES=64 (2.226 cells) |
|---|---|---|
| C -> B (ADD ADVECTION) | `0.950 -> 0.942` (nothing) | **`0.978 -> 0.175`** (dominant) |
| B -> A (ADD QUADRATIC BIAS) | `0.942 -> 0.753` (the whole effect) | `0.175 -> 0.009` (further) |

**CORRECTION 2 IS RESOLUTION-SCOPED AND ITS HEADLINE DOES NOT GENERALIZE.** That section concluded
"phase error comes from the QUADRATIC BIAS operators, not advection," on the strength of arm C vs B
differing by `0.002` at RES=16. True AT RES=16, and an artifact of `0.333` cells of displacement --
advection cannot matter when particles do not move. At `2.226` cells **advection is the dominant
term by far** (`0.978 -> 0.175`), with the quadratic bias adding further damage on top. Read the
RES=16 attribution as "at sub-cell displacement only the bias nonlinearity is left," NOT as a
statement about the model in general.

**Truth-perturbation ladder at RES=64** (final; `-lnP(truth) = 1.313574e5`):

| start | `-lnP` final | `r` by shell (`k_F` -> `k_Nyq`) | `med\|dphi\|` top shell |
|---|---|---|---|
| exactly truth | `1.992e4` | `1.000, 1.000, 0.996, 0.926, 0.577` | `0.772` |
| truth + `0.1` | `2.008e4` | `0.997, 0.997, 0.995, 0.927, 0.578` | `0.768` |
| truth + `0.3` | `2.127e4` | `0.972, 0.971, 0.977, 0.881, 0.498` | `0.905` |
| cold (prior draw) | `9.169e4` | `~0` at every shell | -- |

**`pert=0.0` and `pert=0.1` converge to essentially the SAME point** -- `r` agreeing to ~3 decimals
in EVERY shell, `-lnP` within `0.8%`. That is a genuine basin of attraction with radius somewhere
between `0.1` and `0.3` in whitened units, and **it gives the 2LPT-initializer test a quantitative
success criterion it did not previously have: does a 2LPT reconstruction land inside that radius?**

#### The unifying answer: phase retention per shell tracks that shell's FISHER INFORMATION

Across configurations the scale structure is the same, and it is not mysterious:

| config | top-shell `F` | top-shell `<a>` | top-shell `r` | `med\|dphi\|` |
|---|---|---|---|---|
| RES=128 | `63.1` | `0.751` | `0.913` | `0.274` |
| RES=64 | `~1.01` | `0.295` | `0.577` | `0.772` |

Where `F >> 1` the likelihood dominates and phase is retained essentially perfectly; where `F ~ 1`
prior and likelihood are comparable, the posterior LEGITIMATELY shrinks those modes
(`c = F/(1+F) ~ 0.5`) and phase degrades with it. **The "phase loss" is Bayesian inference behaving
correctly at low signal-to-noise, not a pathology of the forward model.**

**The band-limit test confirms the constrained scales are not being propped up by the unconstrained
ones.** Re-running the RES=128 truth start with the likelihood cut at `k_max=5` (keeping `35,514`
of `1,064,960` modes, `3.33%`):

| k-shell | `r` | `cos(dphi)` | `<a>` | `med\|dphi\|` |
|---|---|---|---|---|
| 0.196-0.451 | `0.999999` | `1.000000` | `0.999776` | `0.0012` |
| 0.451-1.037 | `0.999963` | `0.999982` | `0.999868` | `0.0056` |
| 1.037-2.382 | `0.999017` | `0.999524` | `0.999282` | `0.0272` |
| 2.382-5.474 (STRADDLES `k_max`) | `0.937521` | `0.977921` | `0.768545` | `0.1923` |
| 5.474-12.58 (OUTSIDE the likelihood) | `0.205521` | `0.266760` | `0.194694` | `1.2600` |

Shells 1-3, entirely inside the band, are recovered as well as with the FULL likelihood
(`0.999999/0.999963/0.999017` vs `1.000000/0.999997/0.999908`). Shell 4 straddles the cut and
degrades as it must; shell 5, now entirely unconstrained, is driven toward zero by the prior
(`<a>=0.195`) exactly as it should be. **So the top shell was NOT a sink protecting the rest --
removing it leaves the well-constrained scales unchanged.** The honest headline is the first
branch: *phase is recoverable everywhere the likelihood actually constrains it, and degrades
smoothly as `F(k)` approaches unity.*

#### CORRECTED: there is no sharp "basin radius" between 0.1 and 0.3 -- the transition is near 0.7

An earlier paragraph above concluded, from starts at `{0.0, 0.1, 0.3}`, that `pert=0.0` and `0.1`
"converge to essentially the SAME point" while `0.3` lands elsewhere, and inferred a basin radius
between `0.1` and `0.3`. **Bisecting it shows that was an artifact of coarse sampling.** With
`{0.15, 0.20, 0.25}` filled in, the degradation is SMOOTH and monotonic -- `0.0` and `0.1` only
looked identical because the curve is flat there:

| start `pert` | `-lnP` final | top-shell `r` | shell-2 `r` |
|---|---|---|---|
| `0.0` | `1.992e4` | `0.577` | `1.000` |
| `0.10` | `2.008e4` | `0.578` | `0.997` |
| `0.15` | `2.027e4` | `0.567` | `0.993` |
| `0.20` | `2.048e4` | `0.547` | `0.988` |
| `0.25` | `2.083e4` | `0.529` | `0.980` |
| `0.30` | `2.127e4` | `0.498` | `0.971` |
| `0.50` | `2.494e4` | `0.328` | -- |
| `0.70` | `3.569e4` | `0.168` | -- |
| **`1.00`** | **`1.174e5`** | `0.160` | -- |
| cold (`1.395`) | `9.169e4` | `~0` | `~0` |

**The real transition is between `0.7` and `1.0`**: `-lnP` rises gently `1.99e4 -> 3.57e4` across
`0.0 -> 0.7` (a factor 1.8 over the whole range), then JUMPS to `1.17e5` at `pert=1.0` (a further
factor 3.3 in one step). **So the usable initializer radius is `~0.7` in whitened units, not
`0.1-0.3`.** This is the same lesson as the shell-aggregation and truncated-optimizer episodes:
three sample points suggested structure that finer sampling dissolved.

#### The Wiener filter measured on that scale -- and why L2 distance CANNOT rank initializers

`heft_p3_1_wf_distance.py` places candidate starts on the perturbation scale via
`equivalent pert = |x0 - x_true| / sqrt(2*N_modes)` (the perturbation convention is
`p = (N(0,1)+iN(0,1))*pert`, so `E|p|^2 = 2*pert^2` per mode; a fresh prior draw sits at
`sqrt(2) ~ 1.414`):

| start | `\|x0-x_true\|` | equivalent pert |
|---|---|---|
| truth | `0` | `0.0000` |
| **Wiener filter** | `5.11343e2` | **`0.9835`** |
| **zero (the prior's own mode)** | `5.12557e2` | **`0.9858`** |
| cold prior draw | `7.25281e2` | `1.3949` |

**The WF is indistinguishable from ZERO on this metric** -- because it shrinks so hard
(`<a> = 0.58, 0.72, 0.44, 0.10, 0.0075` by shell) that `|x_WF - x_true| ~ |x_true|`, regardless of
its phases. **So whitened L2 distance is AMPLITUDE-DOMINATED and cannot rank initializers**, and
the plan of "measure the WF's distance and compare it to the radius" would have given a badly
misleading answer. The WF does carry real phase information (`cos(dphi) = 0.79, 0.95, 0.73` in the
lowest three shells) that the distance metric is blind to.

**Measured by OUTCOME instead, the WF is worth about `0.25` of effective distance.** Running the
optimizer from each start at RES=64:

| start | equiv pert | final `-lnP` | final `r` by shell |
|---|---|---|---|
| truth | `0.000` | `1.992e4` | `1.000, 1.000, 0.996, 0.926, 0.577` |
| `pert=0.7` | `0.700` | `3.569e4` | -- (top shell `0.168`) |
| **Wiener filter** | `0.984` | **`4.038e4`** | **`0.638, 0.862, 0.784, 0.579, 0.229`** |
| `pert=1.0` | `1.000` | `1.174e5` | -- (top shell `0.160`) |
| cold | `1.395` | `9.169e4` | `~0` at every shell |

The WF sits at L2 distance `0.98` but performs like a `~0.7-0.75` perturbation (`4.04e4` vs
`3.57e4`), NOT like the `pert=1.0` run at the same distance (`1.17e5`). **Its phase content buys
roughly `0.25` of effective distance** -- and it lands just inside the transition, which is exactly
why WF->MAP works at all while a cold start does not.

#### Amplitude-matching the Wiener filter makes it dramatically WORSE -- its shrinkage is protective

If the WF's problem were only its shrinkage, rescaling each shell's amplitude to match the truth
(phases untouched -- a free operation adding no information) should help. **It does the opposite.**

| variant | equiv pert | final `-lnP` |
|---|---|---|
| WF as-is | `0.9835` | `4.038e4` |
| WF amplitude-matched | `1.2038` | **`4.428e5`** (11x WORSE) |

Two things to note. First, amplitude-matching moves the start FARTHER away (`0.98 -> 1.20`) --
boosting amplitude along wrong phases increases the distance, a second demonstration that the L2
metric is measuring the wrong thing. Second, the optimizer never recovers: WFAMP's `r` is
essentially unchanged from its own start (`0.638 -> 0.638`, `0.849 -> 0.852`, `0.617 -> 0.621`,
`0.225 -> 0.218`, `0.009 -> 0.021`) and it ends `11x` worse in `-lnP` than the un-rescaled WF.

**So the Wiener filter's shrinkage is not a defect to be corrected -- it is the correct response to
its own phase quality, and overriding it is actively harmful.** The consequence for the initializer
programme is specific: **a better initializer must supply better PHASES; adding amplitude is worse
than useless.** That is a direct, quantitative target for the 2LPT reconstruction, and a prediction
that any "de-shrink the WF" idea will fail.

#### CORRECTED AGAIN: there is NO transition at all. The "sharp jump near 0.7-1.0" was an
amplitude-inflation artifact of the perturbation construction.

The section above replaced a claimed basin radius of `0.1-0.3` with a "usable radius `~0.7`, with a
jump at `pert=1.0`." **That is also wrong, and for a reason internal to how the ladder was built.**

Two clues forced the recheck. (i) A cold prior draw at distance `1.395` scored `9.169e4`, BETTER
than `pert=1.0` at distance `1.000` (`1.174e5`) -- non-monotone in distance. (ii) A second
perturbation seed at the same distance moved `-lnP` by `31%` at `pert=0.7` (`3.569e4` vs `4.663e4`).

**The cause is the additive construction.** `x0 = x_true + N(0,pert^2)` gives per-component
variance `1 + pert^2`, so at `pert=1.0` the start is `sqrt(2)` too large in AMPLITUDE and carries
`2x` the prior penalty before the optimizer does anything. A cold prior draw, by contrast, is a
VALID prior sample with correct amplitude. So the ladder conflated "distance from truth" with
"wrong overall amplitude," and the apparent jump was the latter.

**Redone with a NORM-PRESERVING ladder** -- `x0 = sqrt(1-a^2) x_true + a x_rand`, which keeps
`|x0|` statistically equal to `|x_true|` for every `a`, interpolates truth (`a=0`) to a cold draw
(`a=1`), and reduces to `equivalent pert ~ a` at small `a`:

| `a` | equiv pert | `-lnP` final (norm-preserving) | additive `-lnP` at same distance | `cos(dphi)` worst |
|---|---|---|---|---|
| `0.0` | `0.000` | `1.992e4` | `1.992e4` | -- |
| `0.3` | `0.299` | `2.099e4` | `2.127e4` | `0.658` |
| `0.5` | `0.511` | `2.384e4` | `2.494e4` | `0.465` |
| `0.7` | `0.746` | `3.258e4` | `3.569e4` | `0.212` |
| `0.9` | `1.048` | `5.475e4` | **`1.174e5`** | `0.079` |
| `1.0` (cold) | `1.395` | `9.19e4` | `9.19e4` | `~0` |

**The two ladders agree everywhere EXCEPT at large distance**, precisely where the amplitude
inflation bites (`5.475e4` vs `1.174e5` at `a=0.9`). And the norm-preserving sequence is SMOOTH
AND MONOTONE from the truth all the way to a cold prior draw -- `1.99e4 -> 2.10e4 -> 2.38e4 ->
3.26e4 -> 5.47e4 -> 9.19e4`, roughly doubling every `~0.35` in `a`, **with no jump and no basin
edge anywhere.**

**So the correct statement is: initializer quality translates CONTINUOUSLY into result quality
across the entire range from the truth to an uninformed start.** There is no threshold an
initializer must clear. That is a more useful conclusion than a radius, because it means *any*
improvement in phase quality buys a proportionate improvement in the result -- the WF at effective
`~0.72` sits on a smooth curve, and a better-phased start moves along it rather than needing to
cross a boundary.

**STANDING RULE this promotes (fifth instance in this programme).** Coarse or confounded sampling
has now suggested structure that finer/cleaner sampling dissolved five times: the shell-aggregated
reading of `r`; the truncated-optimizer shrinkage numbers; the resolution-scoped Correction 2; the
"basin radius `0.1-0.3`"; and now the "sharp transition near `0.7`". **Never infer a threshold from
three points when the underlying quantity is expected to be smooth, and always check that the
sampling construction itself does not vary a second quantity** (here, amplitude) alongside the one
being swept.

#### A `k_max` LADDER has somewhere to stand: at `k_max=0.1` a COLD start recovers the large scales

The noise-annealing continuation failed for a specific reason -- the loose-noise posterior mode is a
genuinely different field, so homotopy tracked the wrong mode from stage one. A `k_max` ladder is a
different continuation with a cleaner mechanism: at small `k_max` the problem is nearly LINEAR
(advection has little to act on within the band) and should be close to unimodal. But that only
helps if the FIRST stage's basin is wide enough to capture a cold start, which sits at equivalent
`pert = 1.395` -- roughly double the full-`k` usable radius. **Tested directly, and it is.**

Cold start (fresh prior draw, `pert = 1.3949`), RES=64, likelihood band-limited to `k_max = 0.1`
(keeping just `92` of `135,168` modes, `0.07%`), against the SAME cold start at full `k_max`:

| k-shell | modes | `cos(dphi)` @ `k_max=0.1` | `med\|dphi\|` | `cos(dphi)` @ FULL `k` | `med\|dphi\|` |
|---|---|---|---|---|---|
| 0.031-0.063 | 22 | **`0.878497`** | **`0.0972`** | `0.359878` | `1.3633` |
| 0.063-0.126 | 130 | **`0.930994`** | **`0.3247`** | `0.094713` | `1.5089` |
| 0.126-0.252 | 1000 | `0.015449` (outside band) | `1.5406` | `0.214085` | `1.2663` |
| 0.252-0.503 | 7784 | `-0.008752` (outside band) | `1.5889` | `0.092100` | `1.4653` |
| 0.503-1.006 | 61632 | `-0.000720` (outside band) | `1.5805` | `-0.001219` | `1.5625` |

**Inside the band the cold start recovers phase well (`cos(dphi) = 0.878`, `0.931`) where the full
likelihood gets essentially nothing (`0.360`, `0.095`).** Shells outside `k_max` are unconstrained
and correctly collapse to `<a> ~ 2e-4` under the prior. A `pert=1.0` start at the same `k_max`
behaves comparably (`0.933`, `0.898`), so the result is not specific to one start.

**This validates the `k_max`-ladder strategy where noise annealing failed**, and the mechanism is
clear: band-limiting removes the nonlinear/advective modes that create the multimodality, leaving a
problem whose basin is wide enough for an uninformed start. The ladder's later stages then have a
warm start to inherit. NOT yet tested: whether stepping `k_max` upward actually carries the solution
(each stage's basin must contain the previous stage's answer), which is the obvious next experiment
and is cheap now that the machinery is config- and band-limit-portable.

New files: `investigations/heft_p3_1_truth_perturb.py` (optional `k_max` band-limited likelihood,
cold-start mode, and perturbation seed), `heft_p3_1_wf_distance.py`, `heft_p3_1_wf_start_test.py`,
`heft_p3_1_hvp_epsscan.py`,
`investigations/heft_p3_1_hmc_typical_set.py`, `heft_p3_1_config_bench.py`,
`heft_p3_1_permode_fisher.py`, `heft_p3_1_basin_interp.py`, `heft_p3_1_barrier_test.py`,
`heft_p3_1_r_decomposition.py`, `heft_p3_1_phase_mechanism.py`. Modified: `heft_diff_forward.py`
(env-configurable `RES`/`BOXSIZE`), `heft_p3_1_map.py` (`build_mass_for_config`, `on_iter` hook,
three-statistic reporting), `heft_p3_1_shrinkage_gate.py` (arm selector).

---

## Answering the two open questions: the basin radius, and whether a reconstruction beats the WF

Two questions were left open. The first was already answered by the correction above and is
restated here only because the answer inverts what the question presumed. The second needed the
initializer built, which is what this session did.

### Question 1 — did the `pert ∈ {0.8, 0.9}` bisection sharpen the basin radius? No: it dissolved it.

The bisection was run, and what it found was a confound in the ladder's own construction rather
than a sharper radius. The additive ladder `x_0 = x_true + N(0, pert^2)` has per-component variance
`1 + pert^2`, so at `pert = 1.0` the start carries `2x` the prior penalty before the optimizer takes
a step -- which is why a cold prior draw at the LARGER distance `1.395` scored BETTER (`9.19e4`)
than `pert = 1.0` (`1.174e5`). Redone norm-preserving (`x_0 = sqrt(1-a^2) x_true + a x_rand`, which
holds `|x_0|` fixed and interpolates truth -> cold draw), the curve is smooth and monotone with no
jump anywhere: `1.99e4 -> 2.10 -> 2.38 -> 3.26 -> 5.47 -> 9.19e4`.

**There is no threshold, so there is no radius for a better initializer to clear.** This changes
what an initializer has to accomplish: it does not need to reach a basin, it needs to move along a
continuous curve, and any phase improvement buys a proportionate improvement in the result. That
makes the second question the operative one, and lowers the bar it has to clear.

### Question 2 — does a reconstruction's phase quality beat the Wiener filter's? Yes, in all 5 shells.

Scored on PHASE ONLY, before spending any optimizer time, for two reasons already established here:
amplitude-matching the WF made the fit `11x` WORSE (so an initializer whose advantage is amplitude
will fail), and `cos(dphi)` is invariant under any real positive rescaling (so the score needs no
growth-factor or bias normalization at all). `investigations/heft_p3_1_lpt_recon.py`.

The estimator is the standard grid-based reconstruction: compute the Zel'dovich displacement the
observed field implies, `Psi(k) = i k/k^2 delta_s(k)` with `delta_s` Gaussian-smoothed at scale `R`,
then place the observed mass at the grid with weight `(1+delta_obs)`, displace it by `-alpha Psi`,
and re-deposit. At RES=64/BOXSIZE=200, `R = 6.25` Mpc/h, `alpha = 0.4`:

| k-shell | modes | raw data | **Wiener filter** | **RECON** | med\|dphi\| raw | med\|dphi\| RECON |
|---|---|---|---|---|---|---|
| 0.031-0.063 | 22 | `0.7835` | `0.7876` | **`0.7889`** | `0.2129` | **`0.1830`** |
| 0.063-0.126 | 130 | `0.9498` | `0.9512` | **`0.9516`** | `0.2402` | **`0.2034`** |
| 0.126-0.252 | 1000 | `0.6988` | `0.7340` | **`0.8754`** | `0.7218` | **`0.3847`** |
| 0.252-0.503 | 7784 | `0.2440` | `0.3408` | **`0.6021`** | `1.3430` | **`0.8910`** |
| 0.503-1.006 | 61632 | `0.0078` | `0.0140` | **`0.1380`** | `1.5620` | **`1.4476`** |

The gain is concentrated where it matters most -- the shells the WF barely constrains. Shell 4
goes `0.341 -> 0.602` (`1.77x`), shell 5 `0.014 -> 0.138` (`9.9x`), and the unweighted `med|dphi|`
in shell 3 nearly halves (`0.722 -> 0.385`). A slightly different operating point (`R = 4.6875`,
`alpha = 0.3`) is marginally better in the middle (`0.793, 0.969, 0.884, 0.593, 0.113`); the result
is not sensitive to fine tuning of either parameter, but it IS sensitive to `alpha` past `~0.45`
(see the amplitude finding below).

#### Two null controls, because the statistic is gameable and this track has been bitten before

`cos(dphi)` as measured here is `sum a_m a_t cos(phi) / sum a_m a_t` -- AMPLITUDE-WEIGHTED. An
operation that merely boosts the amplitude of modes whose phases already happen to agree raises it
with no new information, and the displacement IS a nonlinear resampling of mass. This track already
retracted a set of conclusions once for trusting a shell-aggregated statistic (`r` misused as a
phase statistic, caught by the arm-C null), so the controls were run before anything was built on
this. `investigations/heft_p3_1_recon_null.py`: the identical pipeline with a displacement carrying
NO information about `delta_obs` -- (a) `Psi` with its Fourier phases randomized (per-mode
amplitudes, and hence the displacement power spectrum and RMS, preserved exactly) and (b) a fresh
Gaussian field matched to `Psi`'s own power, three seeds each.

| shell | raw | NULL mean (6 seeds) | NULL sd | **RECON** | `(RECON-null)/sd` |
|---|---|---|---|---|---|
| 1 | `0.7835` | `0.7076` | `0.0585` | `0.7889` | `1.4` |
| 2 | `0.9498` | `0.8705` | `0.0144` | `0.9516` | `5.6` |
| 3 | `0.6988` | `0.6125` | `0.0443` | `0.8754` | `5.9` |
| 4 | `0.2440` | `0.1834` | `0.0273` | `0.6021` | `15.3` |
| 5 | `0.0078` | `0.0039` | `0.0036` | `0.1380` | `37.1` |

**Both nulls DEGRADE the statistic below the raw field in every shell** -- displacing and
re-depositing at random destroys phase, as it should -- and the unweighted `med|dphi|` moves the
same way (null `0.618, 0.475, 0.858, 1.402, 1.569`, i.e. worse than raw in every shell, versus
RECON's uniformly better values in the table above). So the gain is genuine information recovery,
not amplitude-weighting artefact, and it is not an artefact of the deposit operation either.

#### The mechanism is NOT un-advection -- established by an oracle that fails

The natural reading of a reconstruction is "undo the advection," and at RES=64 advection is what
destroys phase (arm C -> B costs `cos(dphi) 0.978 -> 0.175`). That reading is wrong here, and the
test that shows it is the strongest arm available: undo the EXACT displacement the forward model
actually applied. `psi_total` was extracted by rerunning `make_forward`'s own dynamics block, and
un-advected correctly -- `advect_operators_jax` scatters a value stored at Lagrangian `q` onto the
mesh at `q + psi(q)`, so the exact inverse is a GATHER of the observed mesh at `q + psi(q)`, not a
scatter by `-psi`. (This distinction is load-bearing, not cosmetic: `psi` is indexed by Lagrangian
coordinate, so a scatter-by-`-psi` applies each displacement at the wrong location. The first
version of this arm made exactly that error and scored `0.509, 0.413, 0.228, 0.285, 0.113` -- the
corrected gather scores `0.608, 0.792, 0.608, 0.443, 0.081`, a large difference that prices the
indexing approximation alone with the displacement held exact.)

| arm | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|
| raw data | `0.7835` | `0.9498` | `0.6988` | `0.2440` | `0.0078` |
| ORACLE un-advect, exact `psi`, gather | `0.6077` | `0.7921` | `0.6079` | `0.4430` | `0.0809` |
| same exact `psi`, scatter by `-psi` | `0.5085` | `0.4132` | `0.2281` | `0.2849` | `0.1125` |
| ORACLE gather, `alpha=0.1` | `0.7796` | `0.9455` | `0.7038` | `0.2742` | `0.0164` |
| deployable RECON | `0.7889` | `0.9516` | `0.8754` | `0.6021` | `0.1380` |

**Exactly un-advecting is WORSE than doing nothing at low `k`** (`0.608` vs `0.784`, `0.792` vs
`0.950`), the oracle's own `alpha` scan improves monotonically as `alpha -> 0` (i.e. its best
setting is no un-advection at all), and the DEPLOYABLE estimator beats the oracle in every shell.
So the advection damage is not invertible by un-advection -- it destroys information rather than
merely displacing it -- and whatever the deployable estimator is doing, it is not this.

A mechanism control narrows what it IS doing. To first order in the displacement, a weighted deposit
gives `delta_new ~= delta_obs - div(u) - div(delta_obs u)` with `u = -alpha Psi` and
`div Psi = -delta_s`, i.e. `delta_obs - alpha delta_s` plus a quadratic coupling term. The first two
terms are a per-mode REAL rescale and cannot move `cos(dphi)` at all, so the gain has to come from
the nonlinear part. Replacing the `(1+delta)` weight with `1` (which removes the `div(delta u)`
term) gives `-0.7844, -0.9634, -0.8612, -0.5530, -0.0021` at `alpha=0.2`: **the same MAGNITUDE as
the weighted version, with a global sign flip** (expected -- uniform weight leaves
`delta_new ~= -alpha delta_s`, a negative multiple of the observed field). A global sign is a real
rescale and phase-irrelevant, so the honest conclusion is narrower than the hypothesis that
prompted the test: **the `(1+delta)` mass weighting is NOT the source of the gain.** What remains is
the displacement-induced nonlinear resampling itself, present identically in both arms -- the
higher-order terms of the deposit, which are quadratic in `delta_obs` and evidently cancel part of
the forward model's own nonlinear contamination. Not decomposed further.

#### Matching the true displacement in L2 is the WRONG objective -- a second instance of a known lesson

`alpha` was also set by regression against the true displacement (`alpha_reg = <Psi_hat . Psi_true>
/ |Psi_hat|^2`), the choice that minimizes displacement error. It is catastrophic:

| `R` | `alpha_reg` | `corr(Psi_hat, Psi_true)` | `cos(dphi)` at `alpha_reg` | best scanned `alpha` |
|---|---|---|---|---|
| 1.5625 | `0.4094` | `0.8214` | `0.617, -0.357, -0.242, 0.053, 0.029` | `~0.15` |
| 3.125 | `0.4749` | `0.8645` | `0.218, -0.306, 0.221, 0.442, 0.081` | `~0.20-0.25` |
| 6.25 | `0.5787` | `0.8851` | `-0.594, 0.049, 0.833, 0.647, 0.139` | `~0.40` |
| 12.5 | `0.7038` | `0.8090` | `-0.569, 0.928, 0.852, 0.499, 0.097` | `~0.5-0.6` |

The displacement-optimal `alpha` drives the two lowest shells to strong ANTI-correlation, while the
phase-optimal `alpha` is roughly half of it. This is the same lesson the WF amplitude-matching test
taught (over-correction is destructive, under-correction is protective), now in a second, unrelated
parametrization -- and a third instance of the broader pattern that an L2 distance cannot rank
initializers for this problem.

New files: `investigations/heft_p3_1_lpt_recon.py`, `investigations/heft_p3_1_recon_null.py`,
`investigations/heft_p3_1_recon_map.py`.

---

## Real tracer noise at `1/n_bar`: where `F(k) = 1` actually falls, and how much of the conditioning
## fight was self-inflicted

Every number in this track was measured at `noise_var = noise_frac * Var(d_target)`, a placeholder
with no tracer attached. Since this track's central result is that phase retention tracks the
likelihood Fisher per real degree of freedom -- and the whitened prior contributes exactly unit
curvature per real dof, so `F(k) = 1` is where the likelihood stops dominating the prior -- the
phase-recoverability ceiling had never been placed at a real survey's noise level.
`investigations/heft_p3_1_real_noise.py`.

Shot noise derived rather than assumed: for a Poisson tracer of mean density `n_bar` on a grid of
spacing `dx`, the expected count per cell is `N_bar = n_bar dx^3` and `delta = (N - N_bar)/N_bar`
has per-voxel variance `Var(delta) = 1/N_bar = 1/(n_bar dx^3)`. Equivalently a shot-noise POWER
`P_shot = 1/n_bar` in `(Mpc/h)^3`, related by the same `dx^3` factor that produced a real `res^3`
units error in the Wiener-filter port earlier in this track (caught then by cross-checking against
ATLAS's PCG).

At RES=64/BOXSIZE=200 (`dx = 3.125`, `dx^3 = 30.518`), `Var(d_target) = 14.110`:

| tracer | `n_bar` (h/Mpc)^3 | `N_per_cell` | `noise_var` | vs the `1e-1` placeholder |
|---|---|---|---|---|
| placeholder | -- | -- | `1.4110` | `1.0000` |
| DESI BGS-like | `1.0e-2` | `3.05e-1` | `3.2768` | `2.32x` |
| DESI ELG-like | `1.0e-3` | `3.05e-2` | `32.768` | `23.2x` |
| DESI LRG-like | `3.0e-4` | `9.16e-3` | `109.23` | `77.4x` |
| DESI QSO-like | `2.0e-5` | `6.10e-4` | `1638.4` | `1161x` |

**Real DESI-like noise at this resolution is 2.3x to 1161x LOOSER than the placeholder** -- the
placeholder was, if anything, an optimistic data set, not a pessimistic one.

### `F ∝ 1/noise_var` is now verified, not assumed

The whole reading above rests on `F` scaling inversely with the noise variance (exact at zero
residual, where only the Gauss-Newton term survives). That had never been tested across a wide
range. `F(k)` was probed DIRECTLY at each noise level with the same Rademacher/Hutchinson estimator
used everywhere else in this track, and separately PREDICTED by rescaling the placeholder's own `F`:

| shell | modes | placeholder | BGS | ELG | LRG | QSO | measured/predicted (all 4 levels) |
|---|---|---|---|---|---|---|---|
| 0.031-0.063 | 22 | `1.6393e5` | `7.0588e4` | `7.0588e3` | `2.1176e3` | `1.4118e2` | `1.0000` |
| 0.063-0.126 | 130 | `3.2978e4` | `1.4201e4` | `1.4201e3` | `4.2602e2` | `2.8402e1` | `1.0000` |
| 0.126-0.252 | 1000 | `3.7267e3` | `1.6047e3` | `1.6047e2` | `4.8142e1` | `3.2095e0` | `1.0000` |
| 0.252-0.503 | 7784 | `1.2932e2` | `5.5687e1` | `5.5687e0` | `1.6706e0` | `1.1137e-1` | `1.0000` |
| 0.503-1.006 | 61632 | `1.6332e0` | `7.0326e-1` | `7.0326e-2` | `2.1098e-2` | `1.4065e-3` | `1.0000` |

Exact to 4 decimal places in all 20 cells, across a `1161x` span in `noise_var`. This is a real
check that happened to pass rather than a formality: it licenses reading off any noise level's own
`F` from a single probe, which is what makes the ceiling below cheap to compute for any survey.

### The phase-recoverability ceiling, and the conditioning

| tracer | `F(k) = 1` crossing | in `k_Nyq` units | `kappa(1+F)` | vs placeholder |
|---|---|---|---|---|
| placeholder | `F > 1` in every shell | -- | `6.2255e4` | `1.0x` |
| DESI BGS-like | `0.6729` h/Mpc | `0.669` | `4.1444e4` | `1.5x` better |
| DESI ELG-like | `0.4670` h/Mpc | `0.465` | `6.5960e3` | `9.4x` better |
| DESI LRG-like | `0.3858` h/Mpc | `0.384` | `2.0749e3` | `30x` better |
| DESI QSO-like | `0.2262` h/Mpc | `0.225` | `1.4198e2` | `438x` better |

**The conditioning hypothesis is confirmed: `kappa` falls by 1.5 to 2.6 orders of magnitude at
real tracer noise.** At LRG-like density the problem is `30x` better conditioned than every
optimization in this track was run against, and at QSO-like density `438x`. Since `sqrt(kappa)` sets
the iteration count for a well-preconditioned method, that is a `5.5x` and `21x` reduction in
required iterations respectively -- a substantial part of this track's conditioning fight was
self-inflicted by the placeholder.

**But the two halves of that result are the same fact, and the write-up should not sell one without
the other.** `kappa` improves precisely BECAUSE more of `k`-space falls below `F = 1` and is
absorbed by the prior's unit curvature floor, which flattens the curvature spectrum. Looser noise
buys conditioning by giving up information: the ceiling moves DOWN in `k` (`0.673 -> 0.226` across
this range). The honest statement is that at DESI LRG-like density, phase is recoverable to
`k ~ 0.39` h/Mpc and the optimization to get there is `30x` better conditioned than assumed -- not
that real noise makes the problem easier in general.

New file: `investigations/heft_p3_1_real_noise.py`. `investigations/heft_p3_1_recon_map.py` accepts
`nbar=<value>` in place of a bare `noise_frac` so any MAP run in this family can be repeated at a
real tracer density.

### The recon-beats-WF result at a second resolution, and the un-advection trend that explains it

This track has already had one mechanism conclusion flip between resolutions (advection versus
quadratic bias), so `heft_p3_1_lpt_recon.py` was made resolution-portable -- the Wiener filter is
now COMPUTED in-script via `build_wf_start` rather than read from a hardcoded RES=64 table (the
RES=64 values are still printed as a cross-check when run at that config, and they reproduce).

At RES=32/BOXSIZE=200 (`dx = 6.25`, true `|psi_total|` RMS `= 5.446` Mpc/h `= 0.871` cells):

| k-shell | raw | Wiener filter | **RECON** (`R=6.25, alpha=0.4`) |
|---|---|---|---|
| 0.031-0.055 | `0.8853` | `0.8762` | **`0.9009`** |
| 0.055-0.095 | `0.9432` | `0.9428` | **`0.9523`** |
| 0.095-0.166 | `0.8587` | `0.8598` | **`0.9347`** |
| 0.166-0.289 | `0.6414` | `0.6519` | **`0.8694`** |
| 0.289-0.503 | `0.2976` | `0.3057` | **`0.5170`** |

**RECON beats the WF in 5/5 shells at RES=32 as well** (shell 4 `0.652 -> 0.869`, shell 5
`0.306 -> 0.517`). A separate observation worth recording: at RES=32 **the Wiener filter adds
essentially nothing over the raw field** (`0.876` vs `0.885` in shell 1 -- marginally WORSE), so its
value is confined to the finer configurations where advection has actually done damage, while the
recon improves on the raw field at both resolutions.

The un-advection oracle shows the SAME sign pattern at both resolutions, which is what makes the
mechanism reading coherent rather than resolution-scoped:

| config | `psi` RMS (cells) | ORACLE vs raw, shells 1-3 | ORACLE vs raw, shells 4-5 |
|---|---|---|---|
| RES=32 | `0.871` | worse (`0.744/0.878/0.811` vs `0.885/0.943/0.859`) | BETTER (`0.767/0.501` vs `0.641/0.298`) |
| RES=64 | `2.226` | worse (`0.608/0.792/0.608` vs `0.784/0.950/0.699`) | BETTER (`0.443/0.081` vs `0.244/0.008`) |

**Exact un-advection recovers small-scale phase and corrupts large-scale phase, at both
resolutions** -- and in both cases the deployable estimator beats the oracle in EVERY shell
(RES=32: `0.901/0.952/0.935/0.869/0.517`; RES=64: `0.789/0.952/0.875/0.602/0.138`). An operation
that has access to the exact displacement being beaten, in every shell, by one that estimates the
displacement from the data is not doing what its name says; it remains the case that whatever the
deployable estimator gains, it does not gain by inverting advection.

Adding RES=128/BOXSIZE=200 (`dx = 1.5625`, `psi` RMS `= 4.847` cells) makes it a three-point trend,
and every part of the picture holds:

| config | `psi` RMS (cells) | WF, 5 shells | **RECON**, 5 shells | best `(R, alpha)` |
|---|---|---|---|---|
| RES=32 | `0.871` | `0.876 0.943 0.860 0.652 0.306` | **`0.901 0.952 0.935 0.869 0.517`** | `(6.25, 0.40)` |
| RES=64 | `2.226` | `0.788 0.951 0.734 0.341 0.014` | **`0.789 0.952 0.875 0.602 0.138`** | `(6.25, 0.40)` |
| RES=128 | `4.847` | `0.768 0.884 0.547 0.106 0.002` | **`0.810 0.925 0.720 0.225 0.007`** | `(3.125, 0.25)` |

**RECON beats the WF in 5/5 shells at all three resolutions.** Two clean monotone trends across
the three configs, both tracking the displacement measured in CELLS rather than in Mpc/h:

* **The phase-optimal `alpha` shrinks as the displacement grows** (`0.40 -> 0.40 -> 0.25`), and so
  does the `alpha` at which the two lowest shells flip to anti-correlation. The regression-optimal
  `alpha` (which matches the true displacement in L2) sits roughly `1.5-2x` above the phase-optimal
  one at every resolution -- so the "under-correct, never over-correct" rule is not a RES=64 artefact.
* **The oracle's helps/hurts crossover moves DOWN in shell index as `psi` grows in cells**: exact
  un-advection hurts shells 1-3 and helps 4-5 at RES=32 (`0.87` cells) and RES=64 (`2.23` cells),
  and hurts only shells 1-2 while helping 3-5 at RES=128 (`4.85` cells). Un-advection helps
  wherever advection actually moved structure by an appreciable fraction of a cell and hurts where
  it did not, which is the physically expected shape and explains why the single-resolution reading
  ("un-advection is simply wrong here") needed this qualification.

The deployable estimator still beats the exact-displacement oracle in EVERY shell at all three
resolutions, so the central negative conclusion is unchanged and is now resolution-robust: the gain
is not inversion of advection.

---

## Running the MAP from the recon start: the initializer works, and then real noise makes the whole
## initializer problem mostly go away

### At the placeholder noise, the recon start closes half the gap on `-lnP` -- and LOSES phase anyway

`investigations/heft_p3_1_recon_map.py`, RES=64, `noise_frac = 1e-1`, 120 L-BFGS iterations,
identical machinery and settings to the WF arm. The recon's global scale is arbitrary (it absorbs
`alpha`, the effective bias, and the growth factor), so it is set by a 1-D scan minimizing `-lnP` at
the start -- which uses only the DATA, so the initializer stays deployable, unlike the retired
WF-AMP diagnostic that had to be told the true shell amplitudes.

| arm | start `-lnP` | final `-lnP` | gap to truth-start closed |
|---|---|---|---|
| truth start | `1.31e5` | `1.992e4` | -- |
| WF start | `2.512e6` | `4.038e4` | -- |
| **RECON start** | **`9.521e5`** | **`3.023e4`** | **`49.6%`** |
| WF-AMP (retired diagnostic) | `1.112e7` | `4.428e5` | worse than either |

The recon start begins `2.6x` lower in `-lnP` than the WF start and ends `25%` lower, closing
half the WF-to-truth gap. On `-lnP` the prediction held exactly as the continuity result implied.

**On phase it did not, and this is the session's most important caveat:**

| arm | final `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|
| WF FINAL | `4.038e4` | `0.7867` | `0.9575` | **`0.8702`** | **`0.6926`** | **`0.3169`** |
| RECON FINAL | **`3.023e4`** | **`0.8008`** | **`0.9679`** | `0.8285` | `0.5146` | `0.1080` |
| RECON START (for reference) | `9.521e5` | `0.7889` | `0.9516` | `0.8754` | `0.6021` | `0.1380` |

Two things are wrong with the naive reading at once. **First, the arm with the better `-lnP` has the
WORSE phase above `k = 0.126`** (`0.515` vs `0.693` in shell 4, `0.108` vs `0.317` in shell 5) --
so `-lnP` is not a proxy for phase fidelity at this noise level, and a `25%` `-lnP` improvement
bought a `26%` phase REGRESSION in shell 4. **Second, the optimizer DEGRADED its own starting
phases in shells 3-5** (`0.875 -> 0.828`, `0.602 -> 0.515`, and shell 5 recovering only to `0.108`
from a start of `0.138`): the reconstruction was a BETTER phase estimator at `k > 0.126` than the
MAP it initializes. This matters for the durability line recorded earlier in this document
("everything that survived is `-lnP`-based") -- `-lnP` is durable as a measure of what the
optimizer is doing, but it is now demonstrated NOT to track the quantity this program exists to
infer.

The two starts differ in amplitude as well as phase (the `-lnP`-optimal global scale shrinks the
recon hard: start `<a> = 0.059, 0.120, 0.231, 0.253, 0.128` versus the WF's `0.583, 0.725, 0.443,
0.101, 0.007`), so this comparison alone cannot attribute the difference to either. A controlled arm
carrying the recon's PHASES on the WF's OWN per-shell amplitude profile -- deployable-equivalent,
since it matches the WF's amplitudes rather than the truth's -- isolates it, and is reported below.

### At real DESI LRG noise, the initializer stops mattering: `0.95%` apart from starting at the truth

The same comparison rerun at `n_bar = 3e-4` (h/Mpc)^3, i.e. `noise_var = 109.23`, `77.4x` looser than
the placeholder and the realistic value for this tracer:

| arm | start `-lnP` | start equiv. pert | final `-lnP` |
|---|---|---|---|
| truth start | `1.3136e5` | `0.0000` | `2.8586e3` |
| **RECON start** | `1.5381e4` | `0.9832` | **`2.8857e3`** |

**`0.95%` apart.** For comparison, the same two arms at the placeholder noise are `52%` apart
(`1.992e4` vs `3.023e4`). Per shell:

| shell | `F(k)` at LRG | truth-start `cos(dphi)` | RECON-start `cos(dphi)` | truth `<a>` | RECON `<a>` |
|---|---|---|---|---|---|
| 0.031-0.063 | `2.118e3` | `0.9987` | `0.7981` | `0.9925` | `0.3998` |
| 0.063-0.126 | `4.260e2` | `0.9870` | `0.9688` | `0.9667` | `0.8433` |
| 0.126-0.252 | `4.814e1` | `0.9276` | `0.9203` | `0.7252` | `0.7268` |
| 0.252-0.503 | `1.671e0` | `0.7531` | `0.7337` | `0.3052` | `0.3060` |
| 0.503-1.006 | `2.110e-2` | `0.3336` | `0.3087` | `0.0286` | `0.0288` |

**Shells 2-5 agree to within `0.8-7.5%` on phase and to 3 significant figures on amplitude**
(`0.7252/0.7268`, `0.3052/0.3060`, `0.0286/0.0288`), from a truth-free start nearly as far away in
L2 as a cold prior draw. Only shell 1 -- 22 modes, the statistically noisiest -- differs materially,
and there the recon start is still under-amplified (`<a> = 0.40` vs `0.99`).

**This reframes a large part of this track.** The multimodality, the basin hunting, the barrier
test, the noise annealing, the `k_max` ladder -- all of it was motivated by an optimization
landscape measured at a placeholder likelihood `77x` tighter than the tracer it is meant to
represent. At the realistic noise level the landscape is benign enough that a truth-free
initializer reaches the truth-start's own answer to within `1%`. The conditioning half of this was
already predicted (`kappa` falls `30x` at LRG density); that the MULTIMODALITY largely dissolves
too was not, and is the stronger result.

### The `F(k)`-based shrinkage picture, now checked quantitatively rather than qualitatively

For a linear-Gaussian problem the MAP shrinkage per real dof is exactly `<a> = F/(1+F)`. Against the
truth-start `<a>` measured at LRG noise:

| shell | `F` | predicted `F/(1+F)` | measured `<a>` | ratio |
|---|---|---|---|---|
| 1 | `2.118e3` | `0.99953` | `0.9925` | `0.993` |
| 2 | `4.260e2` | `0.99766` | `0.9667` | `0.969` |
| 3 | `4.814e1` | `0.97965` | `0.7252` | `0.740` |
| 4 | `1.671e0` | `0.62563` | `0.3052` | `0.488` |
| 5 | `2.110e-2` | `0.02066` | `0.0286` | `1.384` |

The two ends match well (`0.993`, `0.969` at the top; `1.38` on a very small number at the bottom)
and the middle shells are `1.4-2x` MORE shrunk than the linear prediction -- the expected direction
for a nonlinear forward model, whose effective per-mode information is lower than the Gauss-Newton
Fisher of a locally-linearized model suggests. So the `F`-based reading is quantitatively right at
the extremes and directionally right in between, which is the honest characterization; it is not an
exact shrinkage law.

### The controlled arm: the phase advantage DOES translate -- the `-lnP`-optimal scale was the bug

The plain RECON arm's phase regression above `k = 0.126` is attributable to its amplitude, not its
phases. The controlled arm carries the recon's PHASES on the WF's OWN per-shell amplitude profile
(deployable-equivalent -- it matches the WF's amplitudes, which are available without the truth,
never the truth's, which is what made the retired WF-AMP arm a diagnostic only), leaving phase as
the sole difference from the WF arm. RES=64, `noise_frac = 1e-1`, 120 iterations, same machinery:

| arm | final `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 | WF-to-truth gap closed |
|---|---|---|---|---|---|---|---|
| truth start | `1.992e4` | `1.000` | `1.000` | `0.996` | `0.926` | `0.577` | -- |
| **RECON + WF amplitudes** | **`2.416e4`** | `0.7879` | **`0.9647`** | **`0.9167`** | **`0.7601`** | **`0.3915`** | **`79.3%`** |
| RECON, `-lnP`-optimal scale | `3.023e4` | `0.8008` | `0.9679` | `0.8285` | `0.5146` | `0.1080` | `49.6%` |
| WF start | `4.038e4` | `0.7867` | `0.9575` | `0.8702` | `0.6926` | `0.3169` | `0%` |

**The controlled arm wins on `-lnP` AND on phase in every shell it should.** It closes `79.3%` of
the WF-to-truth `-lnP` gap (versus `49.6%` for the plain recon), beats the WF's phase in all of
shells 2-5 (`0.965/0.917/0.760/0.392` vs `0.957/0.870/0.693/0.317`), and the unweighted `med|dphi|`
agrees (`0.189/0.306/0.627/1.238` vs the WF's `0.214/0.429/0.707/1.335`). Shell 1 is a tie
(`0.7879` vs `0.7867`, 22 modes).

So the earlier caveat needs narrowing rather than standing as written: **`-lnP` and phase are not
misaligned in general -- they were misaligned for one arm because that arm's amplitude was chosen
badly.** Setting the initializer's global scale by minimizing `-lnP` AT THE START over-shrinks it
(`<a> = 0.059, 0.120, 0.231, 0.253, 0.128`), and the optimizer never recovers the lost high-`k`
phase; carrying the same phases at a sane amplitude (`0.574, 0.692, 0.411, 0.104, 0.007`) both
lowers the final `-lnP` by `20%` and raises phase everywhere. The continuity result therefore
stands: better initializer phase does buy a better result, provided the amplitude is not ruined in
the process.

**This is the third independent instance of the same pattern in this track**, and it is now worth
stating as a rule rather than an observation: for this problem, choosing an initializer's amplitude
by optimizing ANY scalar objective -- the true displacement in L2 (the regression-`alpha` result),
the truth's own shell amplitudes (the WF-AMP result, `11x` worse), or the posterior itself at the
start (this result) -- degrades the phase that actually matters. **Under-correct the amplitude, and
never tune it on a scalar.** The WF's own shrinkage profile, which is not optimal for anything in
particular, has now outperformed all three tuned alternatives.

---

## A gap closed: the data had never actually been noisy, and it changes two conclusions

Every run in this track -- including every result above -- used `d_target = forward(s_true)`
EXACTLY, with the noise entering only through the likelihood's assumed variance. That is a
legitimate posterior to study, but it is not the realistic case, and at real tracer noise the
difference is not small: at `n_bar = 3e-4` the assumed `noise_var = 109.23` exceeds
`Var(d_target) = 14.11` by `7.7x`, so a genuine realization makes the data noise-dominated per
voxel (measured per-voxel SNR `0.1292`). `heft_p3_1_recon_map.py` gained a `noise_seed` argument and
`heft_p3_1_lpt_recon.py` an `HEFT_NBAR` env var; the noiseless convention is preserved as the
default so every earlier number remains reproducible.

### The reconstruction initializer's advantage does NOT survive noise -- and the mechanism is structural

Re-scoring the initializers on noise-dominated data at RES=64:

| variant | sh1 | sh2 | sh3 | sh4 | sh5 | beats WF |
|---|---|---|---|---|---|---|
| raw data | `0.7134` | `0.9189` | `0.6106` | `0.1731` | `0.0021` | -- |
| Wiener filter | `0.7235` | `0.9204` | `0.6485` | `0.2576` | `0.0090` | -- |
| RECON, raw-sourced `Psi` (best of 12) | `0.4611` | `0.9165` | `0.6351` | `0.2051` | `0.0050` | **0/5** |
| RECON, WF-sourced `Psi`, raw deposit | `0.6261` | `0.9070` | `0.6354` | `0.2102` | `0.0061` | **0/5** |
| **RECON, fully WF-based** (`R=12.5, a=0.6`) | **`0.7423`** | **`0.9277`** | **`0.7282`** | **`0.3616`** | **`0.0264`** | **5/5** |

The raw-sourced estimator that beat the WF in 5/5 shells at three resolutions on noiseless data
**collapses to 0/5 on realistic data**, with every variant driving the two lowest shells to strong
ANTI-correlation at `alpha >= 0.4`. The mechanism is structural rather than a tuning failure:
`Psi = i k/k^2 delta` maps WHITE measurement noise into a displacement with power `~1/k^2`, so the
noise in the estimated displacement is worst exactly at the LOW `k` where the displacement itself
lives -- and smoothing at scale `R` cannot help, because it suppresses high `k`, not low `k`. The
Wiener filter degrades only mildly over the same change (`0.788/0.951/0.734/0.341/0.014` ->
`0.724/0.920/0.649/0.258/0.009`) precisely because it is noise-weighted by construction.

**The repair works, and it took two steps, not one.** Sourcing `Psi` from the WF's linear-field
estimate instead of the raw field is both the noise fix and the physically correct construction (the
Zel'dovich displacement is a functional of the LINEAR field, which is what the WF estimates) -- but
alone it only lifts shell 1 from `0.461` to `0.626`, still short of the WF's `0.724`. The remaining
leak is the DEPOSITED WEIGHT `(1 + delta_obs)`, which at SNR `0.13` is mostly noise, and which the
`clip(w, 0, None)` that keeps mass non-negative then RECTIFIES -- turning symmetric noise into a
positive bias. Depositing the WF field too removes the last raw-data path, and the fully WF-based
reconstruction beats the WF in **5/5 shells** on noisy data (shell 3 `0.649 -> 0.728`, shell 4
`0.258 -> 0.362`, shell 5 `0.009 -> 0.026`). Its phase-optimal `alpha` moves UP (`0.4 -> 0.6`),
consistent with the WF field being shrunk, so a larger prefactor is needed for the same physical
displacement.

**So the answer to "does a reconstruction's phase beat the Wiener filter's" is yes, but the
deployable estimator is a reconstruction OF the Wiener filter, not of the data.** The raw-data
version is an artefact of scoring on noiseless data -- which flatters any estimator that
DIFFERENTIATES the data, and `Psi ~ i k/k^2 delta` is one. Recording that as a standing trap: this
track's noiseless-data convention systematically favours derivative-based estimators, and any
initializer comparison made under it must be re-scored with a real noise realization before being
believed.

### At realistic noise the MAP has near-flat directions along which phase varies a lot

The truth-start versus recon-start comparison at `n_bar = 3e-4` WITH a real noise realization:

| | `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|
| truth start | `1.307974e5` | `0.9977` | `0.9801` | `0.8505` | `0.5071` | `0.0918` |
| RECON start | `1.308453e5` | `0.7272` | `0.9419` | `0.7909` | `0.4411` | `0.0588` |
| difference | **`0.037%`** | `27 pts` | `3.8 pts` | `6.0 pts` | `6.6 pts` | `3.3 pts` |

Amplitudes agree to 3 significant figures in shells 3-5 (`0.869/0.849`, `0.441/0.448`,
`0.0780/0.0767`). **Two points that differ by `0.037%` in the objective differ by 27 percentage
points in shell-1 phase.** This is the cleanest statement of the `-lnP`-versus-phase issue in this
document: at realistic noise the posterior has near-flat directions along which the quantity this
program exists to infer varies substantially, so **MAP alone cannot pin phase no matter how well it
is optimized or preconditioned** -- the initializer's imprint persists because the objective cannot
distinguish it away. That is an argument for sampling (to characterize the flat directions) or for a
better initializer, and specifically NOT for more optimization effort, which is the same conclusion
the barrier test reached by a completely different route.

The noise realization also costs real information, as it must: the truth-start's own phase drops
from `0.999/0.987/0.928/0.753/0.334` (noiseless) to `0.998/0.980/0.851/0.507/0.092` (noisy) --
so the earlier noiseless LRG numbers are an upper bound, not a forecast. And the MAP now
OVERFITS the realization (`<a> = 0.999, 1.009, 0.869, 0.441, 0.078`, with shell 2 above 1 and every
shell above its noiseless counterpart), which the `F/(1+F)` shrinkage law does not describe -- that
law was derived for the noiseless-data posterior and should not be quoted for the realistic one.

---

## The `k_max` ladder: each stage DOES carry the previous stage's answer, and a COLD start beats the
## Wiener-filter-initialized MAP

The band-limited result showed a cold start recovers phase well inside `k_max = 0.1` where the
full-`k` likelihood gets nothing. What made it only a strategy rather than a result was the
untested step: **each stage's basin has to contain the previous stage's answer.** If stage `n+1`
walks away from what stage `n` found, the ladder has no more reach than a cold start at stage `n+1`.
`investigations/heft_p3_1_kmax_ladder.py`, RES=64, `noise_frac = 1e-1`, cold start (equivalent
`pert = 1.3949`), ladder `k_max = 0.1 -> 0.2 -> 0.4 -> full`, 60 L-BFGS iterations per stage.

The instrumentation follows the L-1 design's own prescription, since that design has the same shape
and the same failure mode: **all modes are re-fit jointly at every stage (initialize, never freeze)**
-- no mode is held fixed once included, each stage optimizes the full field and only changes what
the likelihood can see -- and **`med|dphi|` is reported on the ALREADY-INCLUDED shells at every
stage**, not just the newly added ones, because a stage that improves its new shells while quietly
degrading the shells it inherited is tracking a wrong branch and that is invisible if only the
newest band is reported.

| stage | `k_max` | modes | stage `-lnP` | full-`k` `-lnP` | `cos(dphi)` by shell | carry |
|---|---|---|---|---|---|---|
| 1 | `0.1` | `92` (0.07%) | `6.857e2` | `2.298e6` | `0.751 0.574 0.100 0.005 0.008` | -- |
| 2 | `0.2` | `587` (0.43%) | `1.304e3` | `1.397e6` | `0.766 0.904 0.618 0.034 -0.000` | **OK** |
| 3 | `0.4` | `4,609` (3.41%) | `5.531e3` | `2.298e5` | `0.764 0.905 0.886 0.584 0.024` | **OK** |
| 4 | full | `135,168` | `2.481e4` | **`2.481e4`** | **`0.764 0.906 0.900 0.745 0.334`** | **OK** |

**CARRY OK at every stage, and the stronger statement holds too: every inherited shell's
`med|dphi|` IMPROVED monotonically at every stage**, never merely held. Shell 1 goes
`0.484 -> 0.427 -> 0.412 -> 0.408`, shell 2 `0.663 -> 0.273 -> 0.267 -> 0.267`, shell 3
`1.473 -> 0.779 -> 0.364 -> 0.333`. No stage traded an inherited shell for a new one, so there is no
wrong-branch tracking anywhere in the ladder. **This validates the `k_max`-ladder strategy end to
end and de-risks the L-1 rung design, whose joint-refit/taper/instrumentation prescription is the
one tested here.**

The endpoint is the headline:

| arm | information used | final full-`k` `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|---|
| truth start | the truth | `1.992e4` | `1.000` | `1.000` | `0.996` | `0.926` | `0.577` |
| RECON + WF amplitudes | data | `2.416e4` | `0.788` | `0.965` | `0.917` | `0.760` | `0.392` |
| **`k_max` ladder, COLD start** | **none** | **`2.481e4`** | `0.764` | `0.906` | **`0.900`** | **`0.745`** | **`0.334`** |
| WF start | data | `4.038e4` | `0.787` | `0.957` | `0.870` | `0.693` | `0.317` |
| cold start, full `k`, no ladder | none | `9.19e4` | `0.360` | `0.095` | `0.214` | `0.092` | `-0.001` |

**A cold start with NO information reaches `2.481e4`, closing `93.2%` of the cold-to-truth gap, and
BEATS the Wiener-filter-initialized MAP by `39%` on `-lnP` -- while also beating it on phase in
shells 3, 4 and 5** (`0.900/0.745/0.334` versus `0.870/0.693/0.317`), trailing it only in the two
lowest shells. It lands within `2.7%` on `-lnP` of the best initializer this session produced.

**This substantially reframes the initializer problem.** The barrier test established that MAP from
a truth-free start commits to a wrong basin that no budget or preconditioner escapes, and the
implied remedy was a better initializer. The ladder shows the alternative remedy works and is
cheaper: **change the OBJECTIVE's band rather than the starting point.** Band-limiting removes the
nonlinear/advective modes that create the multimodality, and once the low-`k` phases are fixed the
wider bands inherit rather than re-search. An initializer and a ladder are not competing answers --
the best result available would combine them -- but if only one is built, the ladder needs no
estimator, no calibration, and no truth, and it outperforms the estimator that took this session to
build and validate.

New file: `investigations/heft_p3_1_kmax_ladder.py`.

### The deployable initializer, and a second `-lnP`-versus-phase inversion

`heft_p3_1_recon_map.py` gained a `WFRECON` start: the fully WF-based reconstruction (displacement
AND deposited mass from the WF's own linear-field estimate, never from the raw data), carried at the
WF's own per-shell amplitudes -- amplitude NOT tuned on a scalar objective, per the rule three
earlier arms established. Run at RES=64 with `R = 12.5`, `alpha = 0.6` (the noisy-data optimum).

**At the placeholder noise (`noise_frac = 1e-1`), all deployable arms plus the references:**

| arm | final `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|
| truth start | `1.992e4` | `1.000` | `1.000` | `0.996` | `0.926` | `0.577` |
| RECON + WF amplitudes | **`2.416e4`** | `0.788` | `0.965` | **`0.917`** | `0.760` | `0.392` |
| `k_max` ladder, cold | `2.481e4` | `0.764` | `0.906` | `0.900` | `0.745` | `0.334` |
| **WFRECON** | `3.066e4` | **`0.793`** | **`0.972`** | `0.915` | **`0.776`** | **`0.434`** |
| RECON, `-lnP`-optimal scale | `3.023e4` | `0.801` | `0.968` | `0.828` | `0.515` | `0.108` |
| WF start | `4.038e4` | `0.787` | `0.957` | `0.870` | `0.693` | `0.317` |

**WFRECON has the best PHASE of any deployable arm in 4 of 5 shells while having a `27%` WORSE
`-lnP` than RECON+WF-amplitudes.** Shell 5 is `0.434` versus `0.392` (`11%` better) and shell 4
`0.776` versus `0.760`, yet its objective is `3.066e4` versus `2.416e4`. This is the second
independent inversion in this session and it settles the question raised earlier: the two quantities
are genuinely not monotonically related for this problem, and the earlier narrowing ("they were
misaligned for one arm because that arm's amplitude was chosen badly") was too generous. Both
statements are needed: a badly chosen amplitude makes the misalignment much worse, and even with
amplitudes chosen identically the ranking on `-lnP` and the ranking on phase still differ.
**Any future arm in this program must be reported on BOTH; neither alone determines the other.**

**At realistic noise (`n_bar = 3e-4` plus a real noise realization):**

| arm | information | final `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|---|
| truth start | the truth | `1.307974e5` | `0.9977` | `0.9801` | `0.8505` | `0.5071` | `0.0918` |
| **WFRECON** | data | **`1.306772e5`** | **`0.7371`** | **`0.9472`** | `0.8046` | **`0.4693`** | **`0.0820`** |
| RECON (raw-sourced) | data | `1.308453e5` | `0.7272` | `0.9419` | `0.7909` | `0.4411` | `0.0588` |
| WF start | data | `1.314114e5` | `0.7172` | `0.9394` | `0.8050` | `0.4538` | `0.0760` |

**WFRECON reaches a LOWER `-lnP` than starting at the truth** (`1.30677e5` vs `1.30797e5`, `0.09%`
better) -- unsurprising at this noise level, since the MAP is not the truth, but worth stating
plainly: the deployable initializer finds a better posterior point than the truth-initialized run
does. It also beats the WF on phase in 4 of 5 shells (shell 3 is a tie) and beats the raw-sourced
recon in all 5, confirming the noiseless-data ranking was the artefact and this one is the real
ordering. Among deployable arms it is the closest to the truth-start's phase in shells 3-5
(`0.805/0.469/0.082` versus `0.851/0.507/0.092`, within `6-11%`); the `27`-point shell-1 gap to the
truth start persists for every deployable arm, which is the flat-direction result above and not
something a better initializer has closed.

**Recommendation for the next stage of this program**: use the `k_max` ladder for `-lnP` (best
objective from no information at all, and it needs no noise model) and WFRECON as the initializer
when phase at high `k` is what matters (best deployable phase in 4/5 shells at both noise levels).
They are complementary and have not yet been combined -- running the ladder FROM the WFRECON start
is the obvious next experiment and is cheap, since both are built and both are config- and
noise-portable.

### The ladder at realistic noise: best deployable PHASE in all five shells, from a cold start

The ladder's own deployability had to be checked against real noise for the same reason the
reconstruction's did -- band-limiting is a statement about which modes the likelihood sees, and at
realistic noise the low-`k` band the ladder depends on is where a white realization has the least
relative power, so the strategy could plausibly get better OR worse. Rerun at `n_bar = 3e-4` with a
real noise realization (per-voxel SNR `0.1292`), cold start, same ladder and budget. All arms at
that same configuration:

| arm | information | final `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|---|
| truth start | the truth | `1.307974e5` | `0.9977` | `0.9801` | `0.8505` | `0.5071` | `0.0918` |
| WFRECON | data | **`1.306772e5`** | `0.7371` | `0.9472` | `0.8046` | `0.4693` | `0.0820` |
| **`k_max` ladder, COLD** | **none** | `1.307469e5` | **`0.7803`** | **`0.9503`** | **`0.8144`** | **`0.4735`** | **`0.0869`** |
| RECON (raw-sourced) | data | `1.308453e5` | `0.7272` | `0.9419` | `0.7909` | `0.4411` | `0.0588` |
| WF start | data | `1.314114e5` | `0.7172` | `0.9394` | `0.8050` | `0.4538` | `0.0760` |

**The ladder from a cold start has the best phase of every deployable arm in ALL FIVE shells**, and
is second on `-lnP` by `0.05%` (also beating the truth start's own `-lnP`, as WFRECON does). In
shells 2-5 it comes within `3-8%` of the truth start (`0.950/0.814/0.474/0.087` versus
`0.980/0.851/0.507/0.092`); the shell-1 gap (`0.780` vs `0.998`) persists, but it is much smaller
than WFRECON's (`0.737`) and every other deployable arm's. So the ladder is not merely competitive
at realistic noise -- **it is the best truth-free result in this track on the quantity the program
exists to infer, and it uses no estimator, no calibration, no noise model, and no truth.**

**One honest blemish, reported because the instrumentation exists to catch exactly this**: at stage
3 the carry check FAILED marginally on shell 1 (`med|dphi|` `0.3095 -> 0.3313`, a `0.022` rad
degradation against a `0.02` threshold). It recovered by stage 4 (`0.2899`, the best value the run
reached) and no other shell or stage degraded at either noise level. A `0.022` rad exceedance on a
22-mode shell is not evidence of wrong-branch tracking, but the check firing at all at realistic
noise -- where it never fired at the placeholder noise -- means the carry property is tighter here
and should be instrumented on any future ladder rather than assumed from the placeholder result.

### Combining the ladder with the WFRECON start: the best result in this track -- and a correction

**A premature conclusion, corrected in place.** Running the ladder FROM the WFRECON initializer was
first judged unsuccessful from a stage-1 transient: at `k_max = 0.1` (92 of 135,168 modes)
`r[worst]` goes NEGATIVE (`-0.211` at the placeholder noise, `-0.068` at LRG), because the `99.93%`
of modes OUTSIDE the first stage's band are unconstrained by the band-limited likelihood and the
prior pulls them toward zero -- the early stages really do erase the high-`k` information the
initializer supplies. **That erasure is real but it does not decide the outcome, and the finished
runs invert the reading.** The transient was diagnosed correctly and the conclusion drawn from it
was wrong; the lesson is this track's own standing one, in a new place -- do not call a multi-stage
run from an intermediate stage.

At the placeholder noise (`noise_frac = 1e-1`), every arm at RES=64:

| arm | information | final `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|---|
| truth start | the truth | `1.992e4` | `1.000` | `1.000` | `0.996` | `0.926` | `0.577` |
| **ladder FROM WFRECON** | data | **`2.150e4`** | **`0.800`** | **`0.978`** | **`0.950`** | **`0.845`** | **`0.522`** |
| RECON + WF amplitudes | data | `2.416e4` | `0.788` | `0.965` | `0.917` | `0.760` | `0.392` |
| ladder, cold | none | `2.481e4` | `0.764` | `0.906` | `0.900` | `0.745` | `0.334` |
| WFRECON | data | `3.066e4` | `0.793` | `0.972` | `0.915` | `0.776` | `0.434` |
| WF start | data | `4.038e4` | `0.787` | `0.957` | `0.870` | `0.693` | `0.317` |

**The combination is the best deployable arm on `-lnP` AND on phase in all five shells** -- it
closes `92.3%` of the WF-to-truth `-lnP` gap and reaches `91%` and `90%` of the truth start's own
phase in the two hardest shells (`0.845` vs `0.926`; `0.522` vs `0.577`), where the WF-initialized
MAP reaches `75%` and `55%`. `CARRY OK` at every stage. The two remedies ARE additive after all,
and by a wide margin: the ladder alone gives `2.481e4`, the initializer alone `3.066e4`, together
`2.150e4`. The stage-1 erasure costs something real, and starting the ladder higher or tapering
rather than hard-masking (the taper-over-`~1.5`-in-`k` prescription the L-1 design already calls
for, which this independently motivates) should recover part of it -- untested.

At realistic noise (`n_bar = 3e-4` with a real realization) the same combination adds essentially
nothing:

| arm | final `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|
| truth start | `1.307974e5` | `0.9977` | `0.9801` | `0.8505` | `0.5071` | `0.0918` |
| ladder FROM WFRECON | `1.307399e5` | `0.7407` | `0.9505` | `0.8155` | `0.4748` | `0.0873` |
| ladder, cold | `1.307469e5` | **`0.7803`** | `0.9503` | `0.8144` | `0.4735` | `0.0869` |

`0.005%` apart on `-lnP`, identical to 3 decimals on phase in shells 2-5, and the COLD ladder is
materially BETTER in shell 1 (`0.780` vs `0.741`). This is the same conclusion the initializer
comparison reached at this noise level, now for the ladder too, and it is the cleanest single
statement of the session's central reframing: **the initializer matters when the landscape is
multimodal, and at realistic tracer noise the landscape is not multimodal enough for it to matter.**
Everything this track spent on basin hunting was a real response to a real difficulty that the
placeholder likelihood created.

**Where this leaves the program.** For work at realistic noise, use the `k_max` ladder from a cold
start: it is the best truth-free result on phase in every shell, beats the truth start's own
`-lnP`, and needs no estimator, calibration, noise model, or truth. Build the initializer only for
regimes with a genuinely tight likelihood, where the combination is worth `92.3%` of the gap. And
report `-lnP` and per-shell phase together in every future arm -- two independent inversions this
session showed neither determines the other.

New files this session: `investigations/heft_p3_1_lpt_recon.py`,
`investigations/heft_p3_1_recon_null.py`, `investigations/heft_p3_1_recon_map.py`,
`investigations/heft_p3_1_real_noise.py`, `investigations/heft_p3_1_kmax_ladder.py`.

### Fixing the stage-1 erasure: the taper works, and so does simply not starting so narrow

Both repairs the erasure diagnosis implied were tested. `heft_p3_1_kmax_ladder.py` gained
`make_loglik_taper` -- a smoothstep window in `log k` spanning a factor `width` in `k` centred on
`k_max`, applied to the RESIDUAL so mode `k` carries likelihood weight `W(k)^2` instead of a hard
0/1 mask; `width = 1.5` is the L-1 rung design's own prescription. The second repair is simply
dropping the too-narrow first rung (`k_max` ladder `0.2 -> 0.4 -> full` instead of
`0.1 -> 0.2 -> 0.4 -> full`), which is also `25%` less compute.

Complete ranking at RES=64, `noise_frac = 1e-1`, 60 iters/stage:

| arm | information | final `-lnP` | gap closed | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|---|---|
| truth start | the truth | `1.992e4` | -- | `1.000` | `1.000` | `0.996` | `0.926` | `0.577` |
| **taper ladder FROM WFRECON** | data | **`2.1188e4`** | **`93.8%`** | **`0.8002`** | **`0.9779`** | **`0.9517`** | **`0.8507`** | **`0.5311`** |
| hard-mask ladder from `0.2`, WFRECON | data | `2.1390e4` | `92.8%` | `0.7997` | `0.9781` | `0.9503` | `0.8470` | `0.5260` |
| hard-mask ladder from `0.1`, WFRECON | data | `2.1500e4` | `92.3%` | `0.8001` | `0.9781` | `0.9498` | `0.8450` | `0.5218` |
| **taper ladder, COLD** | **none** | **`2.3177e4`** | `85.9%` | `0.7908` | `0.9124` | `0.9109` | `0.7807` | `0.3850` |
| RECON + WF amplitudes | data | `2.4163e4` | `79.3%` | `0.7880` | `0.9650` | `0.9170` | `0.7600` | `0.3920` |
| hard-mask ladder, COLD | none | `2.4812e4` | `76.2%` | `0.7639` | `0.9064` | `0.8996` | `0.7445` | `0.3341` |
| WFRECON | data | `3.0656e4` | `47.5%` | `0.7928` | `0.9723` | `0.9145` | `0.7762` | `0.4335` |
| WF start | data | `4.038e4` | `0%` | `0.7867` | `0.9575` | `0.8702` | `0.6926` | `0.3169` |

**The taper is a free, unambiguous win in BOTH configurations, and it is the only change tested this
session that improved every metric at once.** From the WFRECON start it gives the best deployable
result in the track (`2.1188e4`, `93.8%` of the gap, best phase in all five shells, zero carry
failures). From a COLD start it improves the hard-mask ladder in EVERY shell -- shell 5
`0.334 -> 0.385` (`15%`), shell 4 `0.745 -> 0.781` -- and cuts `-lnP` by `6.6%`
(`2.481e4 -> 2.318e4`), which is enough to move the cold ladder ahead of the best hard-mask
initializer arm (`2.4163e4`). **So the L-1 design's taper-over-`~1.5`-in-`k` prescription is now
supported by a direct measurement in this codebase rather than adopted on principle.**

Dropping the narrowest rung is a smaller but also-free win (`2.150e4 -> 2.139e4`, marginally better
phase, `25%` less compute, and no erasure transient at all). The two fixes address the same
mechanism and were not combined; a tapered ladder starting at `k_max = 0.2` is the configuration to
try first next.

**A methodological note this session earned twice.** The erasure was called a failure of the
combination from a stage-1 transient, and then the taper was called a fix from an
iteration-10 transient (`r[worst] = -0.011` versus `-0.211`) that had reverted to `-0.195` by
iteration 30 -- the taper delays the erasure within a stage rather than preventing it, and only the
finished run shows it still ends better. Both readings were wrong in the same way. **Do not evaluate
a multi-stage or long-running optimization from an intermediate state; the transient and the
endpoint routinely disagree in sign.** That is the sixth entry in this document's running list of
conclusions that finer/complete sampling dissolved, and the first where the confound was time
rather than parameter spacing.

### The taper WIDTH is a strong lever, and a wide enough taper replaces the initializer

Scanning the taper width from a COLD start at RES=64, `noise_frac = 1e-1`, ladder
`0.1 -> 0.2 -> 0.4 -> full`, 60 iters/stage:

| taper width | final `-lnP` | gap closed | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|---|
| `1.0` (hard mask) | `2.4812e4` | `76.2%` | `0.7639` | `0.9064` | `0.8996` | `0.7445` | `0.3341` |
| `1.5` | `2.3177e4` | `85.9%` | `0.7908` | `0.9124` | `0.9109` | `0.7807` | `0.3850` |
| **`3.0`** | **`2.1454e4`** | **`92.5%`** | **`0.8236`** | **`0.9422`** | **`0.9382`** | **`0.8381`** | **`0.4975`** |

**Monotone and large: a factor-3 taper from a COLD start closes `92.5%` of the WF-to-truth gap and
beats EVERY initializer-based arm in this document except the two that also use the ladder.** At
`2.1454e4` it essentially matches the hard-mask ladder started from the WFRECON initializer
(`2.1390e4`), and it does so with no estimator, no calibration, no noise model, and no truth
whatsoever.

The mechanism reading is confirmed by WHERE the gain lands: shell 1 improves most in relative terms
(`0.764 -> 0.791 -> 0.824`), and shell 1 is precisely the shell the initializer was needed for --
the one where the objective is nearly flat and every arm's low-`k` phase was set by its start.
**A wide taper substitutes for the initializer because it stops the narrow early stages from
zeroing the modes the initializer would have supplied**, which is the same mechanism as the erasure
finding, seen from the other side. The best combined arm (taper `1.5` + start at `k_max = 0.2` +
WFRECON, `-lnP = 2.1170e4`, `93.9%`, `cos(dphi) = 0.800/0.978/0.952/0.852/0.532`, 3 stages) still
edges it out overall, but the cold width-`3.0` ladder actually BEATS that arm in shell 1
(`0.824` vs `0.800`).

**(The width was extended to `6.0` and `12.0` below and SATURATES there, so `3.0` was not the
optimum but the remaining headroom past `~6` is only ~0.4%.)**

At realistic noise the taper adds nothing, consistent with everything else measured there: cold
ladder with taper `1.5` at `n_bar = 3e-4` gives `-lnP = 1.307460e5` and
`cos(dphi) = 0.788/0.951/0.818/0.478/0.087` versus the hard mask's `1.307469e5` and
`0.780/0.950/0.814/0.474/0.087` -- a `0.0007%` difference. Every lever tested this session
(initializer, initializer quality, ladder, taper, taper width) is worth a great deal at the
placeholder noise and essentially nothing at realistic tracer noise.

### The ladder at RES=32: the initializer's ONLY lasting effect is on the lowest shell

Rerunning the ladder at RES=32 (`dx = 6.25`) gives the cleanest available statement of the
flat-direction result, because at this resolution the two arms separate on exactly one axis:

| arm | final `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|
| ladder, COLD | `3.918643e3` | `0.6143` | `0.9132` | `0.9590` | `0.9464` | `0.8314` |
| ladder FROM WFRECON | `3.914965e3` | **`0.9526`** | `0.9679` | `0.9590` | `0.9462` | `0.8312` |

**Shells 3-5 agree to four decimal places (`0.9590/0.9590`, `0.9462/0.9464`, `0.8312/0.8314`) and
`-lnP` differs by `0.09%`, while shell 1 differs by 34 percentage points (`0.614 -> 0.953`).** The
initializer's entire lasting contribution is to the single lowest shell -- the 17-mode shell where
the objective is nearly flat and cannot distinguish. This is the same pattern seen at RES=64 and at
realistic noise, now isolated cleanly enough to state as a rule: **the ladder determines phase
wherever the likelihood constrains it, and the initializer determines phase only where the
likelihood does not.** They are not competing methods; they cover disjoint parts of `k`-space, which
is why combining them wins and why the combination's gain is concentrated at low `k`.

(One marginal carry failure occurred in the RES=32 WFRECON-started run, of the same character and
size as the realistic-noise one; the cold RES=32 run had none. Both recovered by the final stage.)

### The taper width saturates, and the equal-budget control confirms the ladder is not buying budget

Extending the width scan (COLD start, ladder `0.1 -> 0.2 -> 0.4 -> full`, 60 iters/stage):

| taper width | final `-lnP` | gap closed | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|---|
| `1.0` (hard mask) | `2.4812e4` | `76.2%` | `0.7639` | `0.9064` | `0.8996` | `0.7445` | `0.3341` |
| `1.5` | `2.3177e4` | `85.9%` | `0.7908` | `0.9124` | `0.9109` | `0.7807` | `0.3850` |
| `3.0` | `2.1454e4` | `92.5%` | `0.8236` | `0.9422` | `0.9382` | `0.8381` | `0.4975` |
| `6.0` | `2.1072e4` | `94.4%` | **`0.8265`** | `0.9461` | `0.9437` | `0.8506` | `0.5222` |
| `12.0` | **`2.0992e4`** | **`94.8%`** | `0.8236` | `0.9463` | `0.9458` | `0.8544` | `0.5271` |

**It saturates.** The large gains run out by width `~6` (`2.1454 -> 2.1072 -> 2.0992e4`, the last
step worth only `0.4%`), so the earlier "lower bound, still improving" caveat is now resolved: the
lever is real, bounded, and essentially exhausted at `width ~ 6`. That is a genuine plateau rather
than a trend cut short by the scan's edge.

**With a wide enough taper the initializer becomes unnecessary.** The best arm overall is
taper `6.0` + start at `k_max = 0.2` + WFRECON (`-lnP = 2.0914e4`, `95.2%` of the gap,
`cos(dphi) = 0.793/0.978/0.954/0.858/0.539`) -- but the COLD width-`12` ladder lands `0.4%` behind
it (`2.0992e4`) and BEATS it in shell 1 (`0.824` vs `0.793`), the one shell the initializer existed
to fix. Every deployable arm built this session is now within a few tenths of a percent of every
other, and none of them needs the truth.

**The equal-budget control, which should have been run earlier.** The ladder spends 4 stages x 60 =
240 L-BFGS iterations, so a cold start given 240 iterations at full `k` is the matched control:

| arm | total iterations | final `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|---|
| cold, full `k`, 120 iters | 120 | `9.19e4` | `0.360` | `0.095` | `0.214` | `0.092` | `-0.001` |
| **cold, full `k`, 240 iters** | **240** | **`5.6376e4`** | `0.3988` | `0.2476` | `0.4620` | `0.1962` | `0.0034` |
| **ladder (taper 12), cold** | **240** | **`2.0992e4`** | `0.8236` | `0.9463` | `0.9458` | `0.8544` | `0.5271` |

Doubling the plain cold budget IS worth something real (`9.19e4 -> 5.64e4`, so the 120-iteration
cold number quoted throughout this document was under-converged and should be read as such) -- but
**at identical total budget the ladder is `2.7x` better on `-lnP` and between `2x` and `150x`
better on per-shell phase.** The ladder's advantage is the band schedule, not the iteration count.
This is the control that the barrier test's `sqrt(kappa)`-annealing exclusion did for budget on the
WF start, now done for the ladder on a cold start, and it comes out the same way.

### Replication on an independent truth realization (seed 7)

Every headline number above rests on one truth realization (`rng(0)`). `HEFT_TRUTH_SEED` was added
to `heft_p3_1_kmax_ladder.py`, `heft_p3_1_recon_map.py` and `heft_p3_1_lpt_recon.py`, and the three
load-bearing claims were rerun at seed 7 -- with the WF arm given 240 iterations so it matches the
ladder's 4x60 total budget, which the seed-0 comparison had not done.

| arm (all 240 total iterations) | `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|
| **taper-6 ladder, COLD** | **`2.2107e4`** | `0.8818` | **`0.9701`** | **`0.9475`** | **`0.8387`** | **`0.5035`** |
| hard-mask ladder, COLD | `2.6237e4` | `0.7789` | `0.9368` | `0.9114` | `0.7356` | `0.3249` |
| WF start | `3.5432e4` | **`0.9523`** | `0.9366` | `0.8874` | `0.7301` | `0.3883` |

**All three claims replicate, and two of them quantitatively:**

1. **The taper beats the hard mask by `15.7%` on `-lnP` at seed 7, versus `15.1%` at seed 0**
   (`2.4812e4 -> 2.1072e4`), and beats it in all five shells at both seeds. The single most
   valuable change of the session is not a one-realization effect.
2. **The cold ladder beats the WF-initialized MAP at equal budget by `37.6%` at seed 7, versus
   `39%` at seed 0**, and on phase in shells 2-5 at both. Two independent realizations agreeing to
   ~1.4 percentage points on a `~38%` margin is a real result, not a fluctuation.
3. The reconstruction beats the Wiener filter on `cos(dphi)` in **5/5 shells at seed 7** as well
   (raw `0.962/0.922/0.718/0.235/0.006`, WF `0.957/0.927/0.745/0.345/0.012`, best recon
   `0.963/0.967/0.906/0.661/0.032`), now confirmed across three resolutions and two realizations.

**And the one thing that does NOT replicate is exactly the flat direction, which is the point.**
At seed 7 the WF start WINS shell 1 (`0.952` vs the cold ladder's `0.882`) whereas at seed 0 it
lost it (`0.787` vs `0.824`); seed 7's raw-data shell-1 `cos(dphi)` is `0.962` against seed 0's
`0.784`. Shell 1 holds 22 modes, the objective is nearly flat along it, and its value is set by
whatever the run started from plus realization luck -- so **shell-1 phase is the one quantity in
this table that should never be quoted from a single realization.** Shells 2-5, where the
likelihood actually constrains, are stable across both seeds and across every arm ordering.

### Three realizations: the ORDERING is invariant, the MARGIN SIZE is not

A third truth realization (seed 13) was added, all arms at 240 total L-BFGS iterations (the WF arm
given 240 rather than 120, so the budget matches the ladder's 4x60 -- the seed-0 WF number below is
the 120-iteration one, which is under-converged, so its margin is the least reliable of the three):

| seed | WF start | hard-mask ladder, cold | **taper-6 ladder, cold** | taper gain | ladder-vs-WF gain |
|---|---|---|---|---|---|
| 0 | `4.038e4` (120 it) | `2.4812e4` | **`2.1072e4`** | `15.1%` | `39%` |
| 7 | `3.5432e4` | `2.6237e4` | **`2.2107e4`** | `15.7%` | `37.6%` |
| 13 | `6.5885e4` | `3.2564e4` | **`2.0706e4`** | `36.4%` | `68.6%` |

Per-shell `cos(dphi)` for the two extremes:

| seed | arm | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|
| 13 | taper-6 ladder, cold | `0.8424` | `0.9221` | `0.9339` | `0.7852` | `0.4346` |
| 13 | hard-mask ladder, cold | `0.7414` | `0.8383` | `0.8370` | `0.5737` | `0.1705` |
| 13 | WF start (240 it) | `0.8852` | `0.8895` | `0.7510` | `0.5573` | `0.2310` |

**The sign and the ordering are identical at all three realizations -- taper-6 ladder < hard-mask
ladder < WF start on `-lnP`, and the taper wins every shell against the hard mask at every seed --
but the margins vary by more than a factor of two** (`15.1%`/`15.7%`/`36.4%` for the taper;
`38-69%` for ladder-versus-WF). Seed 13 is simply a harder realization for the WF start
(`6.59e4` versus `3.54-4.04e4`), which inflates both margins at once. **So the conclusions are
robust and the specific percentages are not: quote the ordering, and quote margins as ranges over
realizations rather than as the single-seed numbers that appear earlier in this document.**

**One further robustness advantage of the taper, visible only across seeds**: at the placeholder
noise the hard-mask ladder produced 7 carry failures across 4 of its 6 runs while the tapered
ladder produced **zero in all six**. The taper does not merely improve the endpoint -- in this
regime it removes the wrong-branch-tracking risk the carry check exists to detect, which is the
property that matters most for extending this to an L-1-style rung ladder where each stage costs a
full forward-model rebuild. **Scoped honestly: this holds at the placeholder noise, NOT at
realistic noise, where both arms produce carry failures (see the realistic-noise section below).**

The best-arm result also replicates: taper-6 + start at `k_max = 0.2` + WFRECON gives `2.1796e4` at
seed 7 (versus `2.0914e4` at seed 0), and is `1.4%` better than the cold tapered ladder at seed 7
(`0.4%` at seed 0) -- confirming that once the taper is wide, the initializer's remaining
contribution is small and concentrated in shell 1 (`0.977` versus the cold ladder's `0.882`).

### Six realizations: the taper's real value is VARIANCE, not the mean

Extending to six independent truth realizations makes the pattern unmistakable, and it is not the
one the earlier "15-36% better" framing described. Cold-start ladders,
`k_max = 0.1 -> 0.2 -> 0.4 -> full`, 60 iters/stage, RES=64, `noise_frac = 1e-1`:

| seed | hard-mask `-lnP` | hard CARRY fails | **taper-6 `-lnP`** | taper CARRY fails | taper gain |
|---|---|---|---|---|---|
| 0 | `2.4812e4` | 0 | **`2.1072e4`** | 0 | `15.1%` |
| 7 | `2.6237e4` | 0 | **`2.2107e4`** | 0 | `15.7%` |
| 13 | `3.2564e4` | 2 | **`2.0706e4`** | 0 | `36.4%` |
| 23 | `5.0586e4` | 3 | **`2.1679e4`** | 0 | `57.1%` |
| 31 | `2.5313e4` | 1 | **`2.0999e4`** | 0 | `17.0%` |
| 41 | `6.7501e4` | 1 | **`1.9531e4`** | 0 | `71.1%` |
| | mean `3.784e4`, **sd `46.3%`** | **7 total, 4/6 seeds** | mean `2.102e4`, **sd `4.2%`** | **0 total, 0/6 seeds** | `15-71%` |

**The tapered ladder is stable across realizations (`1.953-2.211e4`, sd `4.2%`) while the hard-mask
ladder is not (`2.481-6.750e4`, sd `46.3%`, a `172%` spread from best to worst) -- an `11x`
difference in relative spread.** The taper's mean advantage (`15-71%`) is almost entirely an
artefact of averaging over the hard mask's failures: on the two seeds where the hard mask happened
to work well it was only `~15%` behind, and on the two worst it was `57-71%` behind. **The hard mask
produced 7 carry failures across 4 of its 6 runs; the taper produced ZERO in all six.** At seed 23
the hard-mask run's shell-1 `med|dphi|` actually GREW in the final stage (`+0.0631`) -- the exact
signature of the wrong-branch tracking the carry check was built to detect.

**So the correct statement of the session's most valuable change is: the taper makes the ladder
RELIABLE, and reliability is what it buys.** A method whose result varies by a factor of `2.7`
depending on the realization is not usable for inference regardless of its best case; one that
lands within `13%` across six independent realizations is. This supersedes the "quote margins as
ranges" advice recorded earlier -- the margin range is real, but it is a symptom, and the variance
is the finding. It also means **the hard-mask ladder numbers quoted throughout this document are
single draws from a wide distribution and should not be compared to anything at face value**; the
tapered ones are reproducible to a few percent.

### RES=128: budget-limited, and reported as such

The same taper-versus-hard-mask comparison at RES=128 (`dx = 1.5625`, `1,064,960` modes, 8x RES=64)
at 30 iters/stage: taper `-lnP = 2.3516e6` versus hard mask `2.9060e6`, with the taper better in
all five shells (`0.349/0.146/0.108/0.003/0.002` versus `0.343/0.101/0.064/-0.001/0.000`) and 0
versus 1 carry failures. **The sign agrees with every other configuration, but neither arm is
remotely converged and this is NOT a RES=128 result.** The `-lnP` values sit two orders of
magnitude above the RES=64 scale, and the final stage's `d med|dphi|` values are `~0.001-0.006` in
every shell -- the run is not moving. At 8x the modes and a quarter the per-stage budget this was
under-provisioned by roughly `30x`; a usable RES=128 ladder needs `~250+` iterations per stage
(`~2.5` GPU-hours per arm at this configuration), which is the natural next run rather than
anything to conclude from here. Reported so the attempt is on the record and not silently repeated.

### Realistic noise, checked across seeds: the single-seed conclusion was right, and one claim was not

The earlier finding that "at realistic noise the taper adds nothing" rested on ONE realization --
exactly the kind of number the variance result above shows is unreliable. Rerun at `n_bar = 3e-4`
with a real noise realization at three seeds:

| seed | taper-6 `-lnP` | hard-mask `-lnP` | difference | taper CARRY fails | hard CARRY fails |
|---|---|---|---|---|---|
| 0 | `1.307460e5` | `1.307469e5` | `-0.0007%` | 0 | 1 |
| 7 | `1.306335e5` | `1.306236e5` | `+0.008%` | 2 | 2 |
| 13 | `1.308674e5` | `1.308575e5` | `+0.008%` | 0 | 1 |

**The single-seed conclusion survives: the taper genuinely adds nothing at realistic noise**, at
all three seeds, and the hard mask is very slightly BETTER at two of them. Per-shell phase is
indistinguishable (seed 7: taper `0.959/0.931/0.805/0.461/0.090` versus hard
`0.961/0.931/0.802/0.463/0.092`). The check confirmed the claim rather than overturning it.

**But it does correct an overclaim.** "The taper produced zero carry failures at every seed and
configuration tested" was true at the placeholder noise across six realizations, and is FALSE at
realistic noise -- seed 7's tapered run produced two, the same as its hard-mask counterpart. The
taper's carry-failure immunity is specific to the tight-likelihood regime, not a general property.
Corrected in place above.

**And it adds the cleanest available statement of why the hard mask is fragile at all.** Its
`-lnP` spread across seeds is `172%` at the placeholder noise and `0.19%` at realistic noise
(`1.3062-1.3087e5`) -- **the hard-mask ladder is unstable ONLY in the tight-likelihood regime.**
That is the same boundary every other lever in this session respects: the multimodality that makes
band scheduling matter, that makes the initializer matter, that makes the taper matter, and that
makes the hard mask fragile, is one phenomenon, and it is a property of the placeholder likelihood
rather than of the inference problem DESI actually poses. At realistic tracer noise all of these
methods converge to the same answer to within a fraction of a percent, and the binding constraint
is the `F(k) = 1` information ceiling (`0.386` h/Mpc at LRG density), not the optimizer.

---

## The 27-point gap is NOT a flat direction: it is residual multimodality at REALISTIC noise.
## Two of this document's own headline claims are corrected here, one of them by its own rule.

The `27`-percentage-point shell-1 phase gap between the truth-start and recon-start MAPs at
realistic LRG noise was read (in this document, and in the critique that prompted the test) as
evidence of a near-flat posterior direction, hence that MAP is the wrong estimator. **That reading
is wrong.** One Hessian-vector product plus one line scan settle it.
`investigations/heft_p3_1_flat_direction.py`, `investigations/heft_p3_1_line_scan.py`.

Conventions first, because the whole track once turned on getting one of them wrong: the real
gradient is `G = conj(jax.grad(U))`, the directional derivative along `v` is `_ip(G,v)`, and
`H v = (G(x+eps v) - G(x-eps v))/(2 eps)` with `curvature = _ip(v, Hv)` at `_ip(v,v)=1`. In
whitened coordinates `U = 0.5 sum|x|^2 - loglik`, so the PRIOR contributes exactly unit curvature
along any unit direction and every curvature below is already in "prior floor = 1" units.
**Calibration gate: the prior-only objective gives `0.9999990` along a random unit direction** --
checked before any physical number, so a convention slip cannot masquerade as a flat direction.

### The measurement

| quantity | value |
|---|---|
| `-lnP` (truth-start basin) | `1.30798032e5` |
| `-lnP` (recon-start basin) | `1.30846705e5`  (`+48.67` nats) |
| `\|dx\|` between them (whitened) | `59.77` |
| curvature along `d` at truth endpoint | **`+14.76`** |
| curvature along `d` at midpoint | **`-20.98`** |
| curvature along `d` at recon endpoint | **`+6.43`** |
| curvature implied by the gap, `2 dU/\|dx\|^2` | `0.0272` |
| `G.d` at truth / recon | `-0.217` / `+3.674` |

`eps`-stable to 4 digits over `1e-1 -> 1e-3`. The endpoint curvatures exceed the gap-implied
curvature by `240-540x` and the midpoint curvature is NEGATIVE -- so these are not two points on a
common quadratic valley floor. The line scan says exactly what that means:

| `t` | `-lnP - U(truth)` | | `t` | `-lnP - U(truth)` |
|---|---|---|---|---|
| `-0.05` | `+62.97` | | `0.45` | **`+1577.07` (peak)** |
| `0.00` | `0.00` (truth) | | `0.55` | `+1351.75` |
| `+0.05` | `+53.13` | | `0.95` | `+67.95` |
| `0.20` | `+392.70` | | `1.00` | `+48.67` (recon) |
| `0.30` | `+814.64` | | `1.05` | `+86.15` |

**`-lnP` rises steeply from BOTH endpoints and peaks at `+1577` in between: two genuine local
minima separated by a barrier of `1528` nats above the shallower one.** Both endpoints are real
minima along this direction (`U` rises going outward too, `+63` at `t=-0.05` and `+37` above recon
at `t=1.05`), and the small negative `G.d` at the truth end is swamped by the positive curvature
within `t~0.01` (predicted `-0.65 + 66 = +65` at `t=0.05`, measured `+53`, consistent).

Nowhere is the direction flat. Per-shell reference curvatures at the truth endpoint, alongside the
shell decomposition of `d` itself:

| shell | `\|d\|^2` fraction | curvature, random direction | curvature, along `d` |
|---|---|---|---|
| 1 `0.031-0.063` | `0.0048` | `3375-3903` | `1787` |
| 2 `0.063-0.126` | `0.0102` | `534-610` | `316` |
| 3 `0.126-0.252` | `0.1425` | `41-48` | `41` |
| 4 `0.252-0.503` | `0.5617` | `2.83-2.86` | `17.2` |
| 5 `0.503-1.006` | `0.2743` | -- | -- |
| random GLOBAL | -- | `2.34-2.67` | `6.43-14.76` |

Two things worth keeping. **The connecting direction is NOT shell-1 dominated** -- only `0.48%` of
`|d|^2` sits there, with `84%` in shells 4-5 -- so "the gap is in shell 1" was true of the
STATISTIC and false of the displacement: shell 1 has 22 modes and small amplitudes, so a tiny
displacement moves its phase statistic a long way. And **shell 1 is enormously stiff along `d`
(`1787x` the prior floor)**, consistent with its measured `F = 2118`, which is the opposite of flat.

### Correction 1: the percentage framing was the error, and it is the error this document warns about

`48.67` nats is `0.037%` of `1.308e5`. Reporting it as the percentage is what made two distinct
local minima look like one indistinguishable point. In log-posterior terms `48.67` nats is a local
odds ratio of `10^21`, `120` nats is `10^52`, and the `1528`-nat barrier is `10^664`. **Percentages
of a large absolute `-lnP` are not a meaningful unit for comparing solutions; nats are.** Every
"essentially identical / `0.037%` apart / the initializer stops mattering" statement earlier in
this document that rests on such a percentage is hereby qualified: the arms at realistic noise
differ by **hundreds of nats** (WF `1.314114e5`, recon `1.308453e5`, truth-start `1.307974e5`,
ladder-cold `1.307469e5`, WFRECON `1.306772e5` -- a span of `734` nats), which is not a tie.

Stated with the caveat it needs: the `-lnP` fluctuation across a typical set in this dimension is
`~sqrt(n_real/2) = 368` nats, so differences of `50-120` nats between two POINTS are inside the
spread of typical draws. But that is the wrong comparison for two local MINIMA: basin posterior
MASS goes as `exp(-U_min)/sqrt(det H)`, and the Hessian determinants have NOT been measured here.
**So the depth ORDERING is measured and the mass ordering is not established** -- a gap that a
Laplace-approximation determinant estimate would close and which is not attempted.

### Correction 2: "the multimodality is a placeholder artefact" is PARTIALLY RETRACTED

HEADLINE 2 above claims the multimodality that motivated the barrier test and the ladder is a
property of the placeholder likelihood. **What actually dissolves at realistic noise is the `-lnP`
SPREAD ACROSS STARTS and the hard-mask ladder's cross-seed variance -- not the existence of
distinct basins.** At realistic noise there are still separate local minima with a `1528`-nat
barrier between them and up to `27` phase points of difference. The earlier conclusion was drawn
from `-lnP` percentages, i.e. **from the very metric this document establishes does not determine
phase** -- a self-consistent error, and the reason it survived several rounds of checking.

### Correction 3: which means the ladder is NOT obsolete -- it is the basin-selection mechanism

The honest framing agreed in the previous round -- "the ladder and taper solve a problem the
realistic likelihood does not pose" -- **does not survive this measurement.** Basin selection still
matters at realistic noise; it simply stops showing up in the `-lnP` percentages and keeps showing
up in phase. Band-limiting removes the nonlinear/advective modes that CREATE the extra basins, so
the ladder is precisely a basin-selection mechanism, and it is the one thing measured here that
addresses the actual obstacle. Its variance result stands on its own terms as well.

### Consequence: sampling alone does NOT fix this either

`exp(-1528)` is zero for any practical purpose, so **vanilla HMC cannot leave the basin it starts
in** -- it will faithfully characterize one mode and report its spread as the uncertainty, which
would be wrong by up to `27` phase points depending on where it was initialized. The pivot to
sampling is still right for what it does (a within-basin posterior mean and spread is the correct
estimator, and the flat-direction argument for it was wrong but the multimodality argument for it
is stronger), but it must be paired with basin selection -- the ladder, or tempering, which this
document's own barrier analysis already identified as the mechanism that crosses barriers HMC
cannot. Two chains started from the two basins are running as a direct test of the non-mixing
prediction; **if they fail to mix, that is a confirmation, not a sampler defect.**

### The open question this leaves, sharply

For the truth-vs-recon pair, depth and phase AGREE: the truth's basin is `48.67` nats DEEPER and
has far better phase (`0.998` vs `0.728` in shell 1). But **WFRECON reached `1.306772e5`, which is
`120` nats DEEPER than the truth-start basin, with WORSE shell-1 phase (`0.737` vs `0.998`)** --
same objective, same data, same noise realization, so directly comparable. So the deepest basin
found so far does NOT contain the truth's phases. That is the same conclusion the earlier
typical-set test reached at placeholder noise, now at realistic noise and via depth rather than
sampling, and it is the question that matters most: **is the posterior's preferred basin genuinely
the wrong one (a model/noise misspecification, which no estimator fixes), or has the search simply
not found the truth's basin from a truth-free start?** A Laplace determinant comparison of the two
basins is the cheap next measurement, and it is not done.

### Which basin holds more posterior MASS -- and why the answer flips exactly at the `F(k)=1` ceiling

Depth does not rank basins: under the Laplace approximation `log Z = -U_min - 0.5 log det H`, so a
shallower basin wins if it is wider, and with `n_real = 270,336` the width term is a sum over a
quarter-million dofs that can trivially swamp a `48`-nat depth difference. Measured with the same
shell-wise Hutchinson Fisher probe used throughout, evaluated AT EACH BASIN, with **five probe
seeds paired across the two basins** (common probe directions, so the difference is paired and far
less noisy than two independent estimates). `investigations/heft_p3_1_basin_mass.py`.

**A sign error, caught and corrected.** The first version of that script subtracted the width term
instead of adding it, and reported that the mass favoured the TRUTH basin. `log Z_R - log Z_T =
-dU + 0.5 (logdet_T - logdet_R)`; the physical check that catches it is that the RECON basin has
SMALLER high-`k` Fisher (`0.0141` vs `0.0207` in the top shell), hence smaller `det H`, hence it is
WIDER, hence it must hold MORE mass -- the opposite of what the buggy version said.

| shell | `n_real` | `F` (truth basin) | `F` (recon basin) | `d logdet` | `sd` (5 seeds) |
|---|---|---|---|---|---|
| 1 `0.031-0.063` | `44` | `2.906e3` | `2.804e3` | `+1.51` | `0.23` |
| 2 `0.063-0.126` | `260` | `4.559e2` | `4.303e2` | `+15.03` | `2.56` |
| 3 `0.126-0.252` | `2000` | `4.415e1` | `4.278e1` | `+61.95` | `42.75` |
| 4 `0.252-0.503` | `15568` | `1.720e0` | `1.623e0` | `+562.88` | `207.41` |
| 5 `0.503-1.006` | `123264` | `2.066e-2` | `1.415e-2` | `+788.44` | `115.68` |

    depth term   -dU                =  -48.67 nats
    width term   +0.5 d logdet(H)   = +714.90 nats
    log Z(RECON) - log Z(TRUTH)     = +666.23 +/- 155.82 nats   (4.3 sigma, all 5 seeds positive)

**WITHDRAWN -- see the dense-log-det validation below: the estimator's own systematic is `6.5x`
this effect. The paragraph is kept for the record of how it was reached.** Taken over the full
band, the posterior mass favours the WORSE-PHASE basin by `~666` nats. Read
alone that is the pessimistic result -- a preference no choice of estimator repairs, because it is a
statement about the model, the noise and the data rather than about optimization or sampling.

**But the mechanism localizes it, and the localization is the useful result.** Repeating the sum
over progressively wider inference bands:

| inference band | `k_max` | `F` at the band edge | `log Z(RECON)-log Z(TRUTH)` | prefers |
|---|---|---|---|---|
| shells 1-1 | `0.063` | `2906` | `-47.9 +/- 0.1` | TRUTH (better phase) |
| shells 1-2 | `0.126` | `456` | `-40.4 +/- 1.3` | TRUTH |
| shells 1-3 | `0.252` | `44.2` | `-9.4 +/- 21.4` | no significant preference |
| shells 1-4 | `0.503` | `1.72` | `+272.0 +/- 105.9` | **RECON (worse phase)** |
| shells 1-5 | `1.006` | `0.021` | `+666.2 +/- 120.7` | **RECON** |

**The preference for the wrong basin is generated ENTIRELY by modes at and above the `F(k) = 1`
ceiling.** `94.5%` of the log-det difference comes from shells 4-5, i.e. from `138,832` of the
`141,136` real dofs in the band -- the modes that by definition of the ceiling carry VOLUME but
essentially no INFORMATION. The flip happens in shell 4, which straddles the measured ceiling
(`0.3858` h/Mpc). Below the ceiling the mass comparison is consistent with no preference
(`-9.4 +/- 21.4`) and never favours the worse-phase basin.

This is an Occam-factor effect with a concrete consequence: **inferring modes you have no
information about is not merely wasteful, it actively corrupts the basin ranking**, because the
posterior rewards the solution that leaves those modes closer to the prior. Three things seemed to
follow. **NOTE: items 1 and 2 below are RETRACTED by the measurement in the next section --
band-limiting the LIKELIHOOD costs a factor `~9` of the Fisher even deep inside the band, because
high-`k` DATA carries information about low-`k` PARAMETERS through mode coupling. The volume
argument applies to the parameters inferred, not to the data fitted; the two need opposite
treatment. Read them together.**

1. **Band-limiting to the `F(k)=1` ceiling is part of the ESTIMATOR, not just a search device or an
   efficiency measure.** The target configuration should infer modes below `k ~ 0.386` at LRG
   density and treat the rest as unconstrained by construction -- and the reason is now
   quantitative rather than aesthetic.
2. **The `k_max` ladder is doubly vindicated**: it selects the basin during search AND, if its final
   stage stops at the ceiling instead of going to full `k`, it removes the volume term that
   misranks the basins. Every ladder run in this document instead ended at FULL `k`, which is
   precisely the configuration that inherits the `+666`-nat pathology -- so the recommended final
   stage should be `k_max ~ ceiling`, not `full`, and no run here has tested that.
3. **The pessimistic reading is retired.** "The posterior prefers a basin without the truth's
   phases" is true of the full-band posterior and false of the band-limited one. What remains is a
   SEARCH problem -- finding the better basin from a truth-free start -- which is what the ladder
   already does well, rather than a model-misspecification problem that nothing could fix.

Caveat, stated because this track retracted a conclusion built on a Hutchinson mean once before:
`log det` needs `mean(log lambda)` while the probe measures `log(mean lambda)`, so each basin's
width is Jensen-biased upward and only the paired difference is well conditioned. The bias is
second-order where it matters most -- shell 5 has `F ~ 0.02`, so `log(1+F) ~ F` and the correction
is `O(F^2) ~ 25` nats against a `788`-nat term -- but shell 4 (`F ~ 1.7`) is genuinely nonlinear and
its `+563 +/- 207` is the least trustworthy entry. Dropping shell 4 entirely still leaves
`+345` nats favouring RECON on the shell-5 term alone, so the sign of the full-band result does not
depend on it.

### Testing recommendation 2: a ladder that STOPS at the ceiling instead of going to full `k`

Every ladder run in this document ended its final stage at full `k`, which is the configuration
that inherits the `+666`-nat volume pathology. Rerun at realistic LRG noise with the final stage at
the measured ceiling (`k_max = 0.386`, taper `6`, cold start, `4,145` of `135,168` modes = `3.07%`):

| arm | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|
| truth-start MAP (reference) | `0.998` | `0.980` | `0.851` | `0.507` | `0.096` |
| ladder to FULL `k` (taper 1.5, cold) | `0.788` | `0.951` | `0.818` | `0.478` | `0.087` |
| **ladder to the CEILING (taper 6, cold)** | `0.783` | `0.949` | `0.810` | **`0.497`** | `0.065` |

`CARRY OK` at every stage, zero carry failures. **Terminating at the ceiling costs essentially
nothing in the constrained shells** (`0.783/0.949/0.810` versus `0.788/0.951/0.818`), is slightly
better in shell 4 (`0.497` versus `0.478`), and correctly leaves shell 5 largely unconstrained
(`0.065`) rather than fitting noise there.

**But it does NOT improve the recovered phase, and that is the honest and important nuance.** The
shell-1 gap to the truth basin persists undiminished (`0.783` versus `0.998`). The volume pathology
identified above corrupts the BASIN MASS RANKING -- and hence anything a sampler's stationary
distribution or a model comparison would say -- but it does not change which basin a given descent
trajectory finds, because the ladder's basin selection is done by its LOW-`k` stages and the final
stage's bandwidth is irrelevant to that. So the two results compose as follows, and neither
substitutes for the other:

* band-limiting to the ceiling is necessary for the POSTERIOR to rank basins correctly (worth
  `~666` nats), and is free in fidelity terms -- so adopt it;
* it is not sufficient for SEARCH to find the truth's basin, which remains the open problem, with
  the shell-1 phase gap (`0.78` versus `1.00`) as its measure.

### Sampler conditioning at realistic noise: a positive incidental result

The two-chain HMC test is still in its pilot phase at the time of writing, but the pilot itself
carries information: with the measured Fisher mass matrix, acceptance remains `1.00` all the way
from `eps = 1e-4` to `eps = 6.4e-3` at `L = 8` -- six doublings without degradation. **The
realistic-noise posterior is very well conditioned for a preconditioned sampler**, which is the
independent confirmation the `kappa` reduction (`30x` at LRG density) predicted, and it means the
step-size search rather than the sampler is the cost. The non-mixing prediction from the
`1528`-nat barrier remains to be confirmed by the chains themselves.

### The two-chain HMC test: non-mixing CONFIRMED, and a single chain reports a tight WRONG answer

Two chains, one started from each converged MAP endpoint at realistic LRG noise, Fisher mass matrix
measured at the live noise level (not the hardcoded RES=16 table the older typical-set script uses),
`L = 8`, 60 samples, 40 kept. `investigations/heft_p3_1_hmc_realistic.py`. Both chose
`eps = 2.56e-2` and both accepted at `0.467`.

| shell | chain from TRUTH basin | chain from RECON basin | separation |
|---|---|---|---|
| 1 `0.031-0.063` | `0.8020 +/- 0.0012`  `[0.8005, 0.8046]` | `0.7283 +/- 0.0023`  `[0.7239, 0.7312]` | **~30 sd, CIs disjoint** |
| 2 `0.063-0.126` | `0.9627 +/- 0.0003` | `0.9418 +/- 0.0005` | ~40 sd |
| 3 `0.126-0.252` | `0.8447 +/- 0.0024` | `0.7872 +/- 0.0026` | ~23 sd |
| 4 `0.252-0.503` | `0.3873 +/- 0.0239` | `0.3370 +/- 0.0215` | ~2 sd |
| 5 `0.503-1.006` | `0.0163 +/- 0.0027` | `0.0106 +/- 0.0018` | ~2 sd |

**The 95% credible intervals do not overlap in any of the three well-constrained shells, and the
between-chain difference is 20-40 within-chain standard deviations.** The practically important
consequence, stated plainly: **a single chain reports a TIGHT credible interval around a WRONG
answer** -- `0.728 +/- 0.002` when the other basin says `0.802` -- so the within-mode posterior
spread drastically UNDERSTATES the real uncertainty whenever the posterior is multimodal and the
sampler cannot cross. That is a stronger warning than "MAP is the wrong estimator": the naive fix
(quote the posterior mean and its spread) produces overconfidence rather than honesty.

**Scoped honestly on what this does and does not establish.** With `eps*L = 0.205` per step and 60
steps, the chains random-walk `~1.6` in whitened distance against a basin separation of `|dx| =
59.8`, so they are far too short to demonstrate a mixing FAILURE on their own. What settles the
mechanism is `exp(-1528)`, which no chain length repairs; the chains confirm the behaviour is what
the barrier predicts and quantify the resulting overconfidence, which is the number that matters.

**One more finding, and it cuts against the naive pivot.** The truth-basin chain's shell-1 phase
DROPS from the MAP's `0.998` to the posterior mean's `0.802`. The mode's excellent low-`k` phase is
a property of the MODE, not of its basin's posterior mass -- so **in this basin the posterior mean
has WORSE phase than the MAP**, and "switch from MAP to the posterior mean" is not by itself an
improvement in the quantity we care about. (The same effect appeared in the earlier typical-set test
at placeholder noise; it is the ordinary high-dimensional statement that a typical draw is not the
mode.) The estimator question is therefore genuinely open rather than settled in favour of sampling:
what is wanted is the posterior mean of a correctly BAND-LIMITED posterior in the CORRECT basin,
and the three ingredients (band limit, basin selection, sampling) have now each been measured
separately and never yet combined.

Incidental positive: acceptance held at `1.00` from `eps = 1e-4` through `6.4e-3` -- six doublings
without degradation -- so the Fisher-preconditioned realistic-noise posterior is very well
conditioned, the independent confirmation the `30x` `kappa` reduction predicted.

---

## LEFTfield: dropped as a dependency, kept as a collaboration

Per explicit direction, and the results support it. The headline use was a low-`Lambda` rung as an
initializer; the cold-start ladder closes `93.2%` of the WF-to-truth gap by itself, beats the
WF-initialized MAP by `39%`, and at realistic noise the initializer moves shell 1 the WRONG way.
3LPT went with it, having only ever been an initializer improvement. Of what remained:

* **The stochasticity model is a functional form and two numbers, not a codebase** -- and it is
  better MEASURED on the mock we actually run than imported for someone else's tracer definition.
  Measured below.
* **The `Lambda`-convergence protocol was independently reinvented here.** The `CARRY OK` check
  (every shell already inside the previous stage's band must not degrade in `med|dphi|`) is a
  **per-shell, phase-resolved analogue of the standard EFT requirement that results be
  `Lambda`-independent** -- sharper than the usual scalar form, since it localizes which scales
  moved, and already validated across six realizations (7 failures for the hard mask, 0 for the
  taper). Recorded here as the equivalence so the write-up can say so.
* **Cross-validation remains the one real reason** and is a conversation, not a dependency: their
  run on our mock, or a comparison of published numbers, once a sampling result exists. Worth
  having precisely because the two load-bearing claims (`-lnP` does not determine phase; the
  placeholder/realistic boundary) were reached through a long chain of corrections -- this document
  records the conj-gradient sign error, `r`-as-a-phase-statistic, the noiseless-data specification,
  the shrinkage-gate withdrawal, two basin-radius corrections, the flat-direction misreading, the
  percentage-versus-nats framing error, and a Laplace sign error. An external check on the final
  numbers is worth more here than in a track with a cleaner history.

The argument for keeping the stack clean is also specific rather than general: this project's most
expensive recurring failure mode is convention mismatch between components (`k_hi` absolute versus
`k_Nyquist`-relative, `COSMO_KWARGS` imported by value, the tessellation window's `dx`, the
`mean|x_hat|^2 = n Var` whitening factor), and a foreign periodic-box LPT forward model with its
own convention system is surface area for exactly that class of bug. `LEFTFIELD_QUESTIONS.md` is
accordingly cut to the two calibration questions worth asking a collaborator.


---

## Measuring `P_eps(k)` on our own mock, and what it does to the ceiling

The `F(k) = 1` crossing is now the binding constraint on this programme's reach, and it is set
entirely by the noise -- so the noise model deserves attention, but as a MEASUREMENT rather than an
import: fitted stochasticity values from an external pipeline would be for that pipeline's tracer
definition, not for the sample we actually run on. Measured from AbacusSummit
`base_c000_ph000` halos at `z = 0.200` against the already-gated `z = 0.2` matter-field reduction,
RES=256 / BOX=2000 (`dx = 7.812`, `k_Nyq = 0.402`), all 34 `halo_info` slabs in one pass filling
five mass cuts simultaneously. `investigations/heft_p3_1_measure_pnoise.py`.

Two estimators, because the standard one answers a slightly different question than the likelihood
asks:

* **arm A** -- `P_err(k) = P_hh - |P_hm|^2/P_mm`, shell-averaged (aggregate the powers FIRST, then
  ratio -- this repo's standing rule). Removes all LINEAR response to `delta_m`, so any
  higher-order bias contribution leaks in: an UPPER BOUND on `P_eps`.
* **arm B** -- the same residual after a per-shell least-squares projection onto
  `{delta_m, delta^2, s^2}` via the operators' cross-power matrix. Bounds how much of arm A is
  nonlinear-bias leakage. (Eulerian operators from the nonlinear `delta_m`, whereas the HEFT model
  builds its operators from the LINEAR field and advects them -- so this is a leakage diagnostic,
  not a drop-in noise model for that likelihood.)

The CIC assignment window is deconvolved from every halo field before comparison, since the matter
field is already deconvolved and skipping it would make a pure window artefact look like
stochasticity.

| mass cut (Msun/h) | `n_bar` | `1/n_bar` | `alpha0` (A) | `p_eps2` (A) | `alpha0` (B) | `p_eps2` (B) |
|---|---|---|---|---|---|---|
| `4.22e10` | `4.853e-2` | `20.6` | `7.528` | `-36.64` | `4.211` | `-10.28` |
| `1.00e12` | `4.203e-3` | `237.9` | `2.070` | `-11.03` | `1.200` | `-3.43` |
| `3.00e12` | `1.417e-3` | `705.7` | `1.152` | `-5.30` | `0.759` | `-1.89` |
| **`1.00e13`** | **`3.899e-4`** | **`2564.7`** | **`0.663`** | **`-2.096`** | **`0.560`** | **`-1.197`** |
| `3.00e13` | `1.003e-4` | `9967.8` | `0.592` | `-1.709` | `0.583` | `-1.721` |

`alpha0 = n_bar P_eps0` (Poisson = 1) and `p_eps2 = n_bar P_eps2` at `k_ref = 1 h/Mpc`. The
`M > 1e13` cut lands at `n_bar = 3.899e-4`, essentially the DESI-LRG-like density we have been
assuming, so it is the row to use.

**Three measured facts, all of which move the ceiling the same way.**

1. **The stochasticity is SUB-POISSONIAN for the LRG-like sample: `alpha0 = 0.66` (arm A) /
   `0.56` (arm B)**, i.e. 34-44% below Poisson. That is the halo-exclusion signature, and it means
   the pure-Poisson noise this track has used throughout was PESSIMISTIC. `alpha0` falls
   monotonically with mass cut (`7.53 -> 0.59`), crossing 1 near `n_bar ~ 1.4e-3`: the low-mass
   samples are strongly super-Poissonian (nonlinear-bias-dominated), the massive ones
   exclusion-dominated.
2. **`P_eps` DECREASES with `k`** -- `p_eps2` is negative in every row and both arms. In ratio
   terms `P_eps/(1/n_bar)` falls from `0.68` at `k ~ 0.02` to `0.45` by `k ~ 0.3` (arm A) and
   `0.56 -> 0.42` (arm B). So the answer to the sign question that motivated asking anyone: for
   this sample it is the sign that pushes the ceiling UP.
3. **Nonlinear-bias leakage is `20.8%`** at low `k` (arm A over arm B), so the standard
   `P_hh - P_hm^2/P_mm` estimator overstates the stochasticity by about a fifth for this sample.
   The two arms nearly converge by `k ~ 0.3` (`0.447` vs `0.420`), which is the region that sets
   the ceiling -- so the leakage does not materially affect the reach.

### The ceiling, recomputed

Propagating the measured `P_eps(k)` through the verified `F ∝ 1/noise_var` scaling
(`noise_var = P_eps(k)/dx^3`), holding `P_eps` flat above the measured range:

| noise model | `F(k)=1` crossing | vs assumed |
|---|---|---|
| assumed throughout this document: Poisson at `n_bar = 3e-4` | `0.3859` | `1.000x` |
| Poisson at the MEASURED `n_bar = 3.899e-4` | `0.4022` | `1.042x` |
| **MEASURED `P_eps`, arm A (upper bound)** | **`0.4558`** | **`1.181x`** |
| MEASURED `P_eps`, arm B | `0.4571` | `1.185x` |

**The ceiling moves from `0.386` to `~0.456` h/Mpc, an `18%` improvement** -- `+4%` from the
sample's actual density and `+13%` from the sub-Poissonian amplitude plus the negative slope. Arms
A and B agree to `0.3%`, so the leakage ambiguity does not matter here. **The target configuration
should therefore use `k_max ~ 0.456`, not `0.386`**, and the number now rests on a measurement of
the sample rather than on a Poisson assumption.

### A fit-domain error caught in this file, of a class this project has a standing rule about

The first fit used `k < 0.5 k_Nyq = 0.201`, which gives `p_eps2 = -4.54` for arm A -- and that fit
**passes through `P_eps = 0` at `k = 0.388`, essentially exactly where the ceiling sits.** Extending
the fit to the full measured range halves the slope (`-2.10`) and moves the zero crossing out to
`k = 0.562`. This is the standing rule -- *a fitted operator must be constrained over the entire
domain it will be evaluated on* -- in its fourth or fifth instance, and the reason it bit is that
the measured `P_err(k)` FLATTENS above `k ~ 0.25` (`1147` at `k=0.294`, `1167` at `k=0.365`) while a
single `k^2` term can only keep falling. **Consequence recorded in the code: `fit_p_eps` now
reports the zero crossing on every fit and flags it when it lands inside the evaluation range, and
the per-shell TABLE rather than the two-parameter fit is what should be used near the ceiling.**
The ceiling numbers above use the interpolated table, not the fit, for exactly this reason.


---

## CORRECTION: band-limiting the LIKELIHOOD is not the fix. I conflated the data modes with the
## parameter modes, and they need opposite treatment.

The previous section concluded that band-limiting to the `F(k)=1` ceiling is "part of the
estimator", on the strength of the Laplace result that modes above the ceiling contribute `~666`
nats of pure volume and misrank the basins. Testing it exposed the error. Measuring the shell-wise
Fisher under a tapered (`k_max = 0.456`, width 6) likelihood versus the full-`k` likelihood, at the
identical field:

| shell | `k_c` | `F` (full-`k` likelihood) | `F` (tapered likelihood) | ratio |
|---|---|---|---|---|
| 1 | `0.0444` | `2.074e3` | `2.349e2` | `8.83` |
| 2 | `0.0889` | `4.250e2` | `5.580e1` | `7.62` |
| 3 | `0.1778` | `4.801e1` | `7.383e0` | `6.50` |
| 4 | `0.3557` | `1.629e0` | `2.363e-1` | `6.90` |
| **`F(k)=1` crossing** | | **`0.3845`** | **`0.2660`** | |

**Tapering the likelihood costs a factor `~9` of the Fisher even in shell 1, which sits deep inside
the band** (the taper's `W = 1` there to machine precision), and the effective ceiling RECEDES from
`0.385` to `0.266`. The mechanism is mode coupling: in a nonlinear forward model a perturbation to
a low-`k` initial mode imprints on the data at ALL `k`, so a large share of the information about
low-`k` PARAMETERS is carried by HIGH-`k` DATA. Throwing away that data throws away that
information. The band limit is self-defeating applied this way.

**The distinction I missed.** There are two different sets and they need opposite treatment:

* **the DATA modes entering the likelihood** -- these carry information about low-`k` parameters
  through coupling, so they should be kept to full `k`. Restricting them is what the taper does and
  what costs the factor 9.
* **the PARAMETER modes being inferred** -- these are what contribute the Laplace volume that
  misranks basins. Restricting THESE is what the `+666`-nat result actually argues for.

The `k_max` ladder restricts the data modes, which is right for its actual job (removing the
nonlinear/advective couplings that create extra basins during SEARCH) and wrong as a final
estimator. So **recommendations 1 and 2 of the previous section are retracted as stated**: the
ceiling is the right place to stop REPORTING and, plausibly, to stop INFERRING, but not the right
place to stop FITTING.

**What this leaves genuinely open, with the options and their costs, none of them tested.** Fixing
the above-ceiling parameters to zero removes the volume but MISSPECIFIES the forward model (the true
field has small-scale power, and by the same coupling argument its absence changes the prediction at
all `k`). Marginalizing them keeps the model right and reintroduces the volume. Keeping them and
simply never using `-lnP` to compare across configurations is the conservative option and may be
the correct one, since the basin-mass difference measured earlier is a genuine feature of the
posterior rather than an artefact -- the recon basin really is wider. Which of the three is right is
not settled by anything measured here.

**Consistency check that the ladder results are unaffected.** The ceiling-terminated ladder
(`0.783/0.949/0.810/0.497/0.065`) and the full-`k` ladder (`0.788/0.951/0.818/0.478/0.087`) reach
essentially the same phase in the constrained shells despite the final stage carrying `~9x` less
information -- because the ladder's basin selection is done by its LOW-`k` stages, and by the final
stage there is nothing left to select. So this correction changes the recommended ESTIMATOR, not
any measured ladder number.

### An attempted fix -- restrict the PARAMETERS, keep the DATA. **SUPERSEDED by the restricted
### re-minimization two sections below: it reduces the volume preference ~150x but does NOT reverse
### it, and the `-9 +/- 21` number here used an inconsistent depth term.**

The correction above left three options open. One of them is already computed and works, and I
missed it because I had labelled the same table differently.

The cumulative basin-mass table -- "shells 1..n", giving `-9 +/- 21` nats at `k < 0.2515` versus
`+666 +/- 156` over the full band -- was computed with the **FULL-`k` likelihood Fisher measured at
each basin**, summing `n_real log(1+F)` only over the shells included. That is exactly the Laplace
width of the sub-block for an inference in which the above-band modes are NOT free parameters while
the likelihood still sees all the data. **So it is the parameter-restriction calculation, not a
likelihood-restriction one**, and it says the volume pathology disappears when the PARAMETERS are
restricted:

| what is restricted | volume pathology | Fisher cost |
|---|---|---|
| the DATA in the likelihood (tapered `k_max`) | not addressed | **`~9x` loss, even in shell 1** |
| the PARAMETERS inferred (`k < 0.25`) | width term `714.9 -> 39.2` nats, stops dominating | none -- the likelihood is untouched |

**The two operations are not substitutes and only one of them is wanted.** Restricting the
parameters costs no information because the likelihood still fits all the data; it merely declines
to infer modes about which the data says nothing, which is precisely the Occam volume that
misranked the basins. Restricting the data destroys the coupling through which high-`k`
measurements constrain low-`k` modes.

**Three caveats, and the first one means "already measured" is too strong for the `-9 +/- 21`
number specifically.** (1) The DEPTH term in that table is `dU = -48.67` taken from the FULL
minimizations. A properly parameter-restricted comparison would re-minimize with the above-band
modes held fixed, and the restricted minima are generally shallower and differently ordered. That
matters exactly where it flips: at `k < 0.25` the width term is `0.5 x 78.5 = 39.2` nats against a
depth term of `48.67`, i.e. the two are COMPARABLE there, so the crossover point depends on the
term I did not recompute. **What is unambiguously measured is that the width term shrinks by
`~18x` (`714.9 -> 39.2` nats) when the parameters are restricted to `k < 0.25`, and therefore stops
dominating** -- the `+666` pathology is a width effect and the width effect is removed. The precise
crossover band, and which basin wins below it, is NOT established. (2) Fixing above-band parameters
at zero rather than marginalizing them misspecifies the forward model, since by the same coupling
argument the absence of small-scale power changes the prediction at all `k`. (3) The
diagonal-in-shells `log det` ignores in-band/out-of-band Hessian coupling, which the
flat-direction test showed is not negligible (shell 4's curvature along `d` was `17.2` against
`2.8` for a random direction in the same shell). All three point the same way: the direction of the
effect is solid and consistent across every band in the cumulative table, the crossover number is
not, and settling it needs a restricted re-minimization rather than a Laplace estimate.

### Resolution robustness of the measured `P_eps` and the ceiling

Repeated at RES=384 / BOX=2000 (`dx = 5.208`, `k_Nyq = 0.603`), which reaches `k = 0.543` and
therefore measures `P_eps` DIRECTLY at the `F(k)=1` crossing rather than extrapolating a flat tail
into it:

| quantity (LRG-like row, `M > 1e13`) | RES=256 | RES=384 | agreement |
|---|---|---|---|
| `alpha0` arm A | `0.663` | `0.657` | `0.9%` |
| `alpha0` arm B | `0.560` | `0.558` | `0.4%` |
| `P_eps/(1/n_bar)` at the ceiling | `0.447` (extrap.) | **`0.441` (measured)** | `1.3%` |
| `F(k)=1` crossing, arm A | `0.4558` | **`0.4545`** | `0.3%` |
| `F(k)=1` crossing, arm B | `0.4571` | **`0.4595`** | `0.5%` |
| `p_eps2` arm A | `-2.10` | `-0.97` | **`2.2x` -- fit-range dependent** |

**`alpha0` and the ceiling are resolution-robust to under `1%`; `p_eps2` is not**, and the reason is
the one already flagged: a single `k^2` term cannot represent both the decline at low `k` and the
flattening above `k ~ 0.25`, so its fitted value depends on how much of the flat region the fit
range includes (RES=384's wider range covers more of it and gives a shallower slope). That is a
property of the two-parameter FORM, not a disagreement between the measurements -- the underlying
`P_err(k)` tables agree shell by shell. **So `alpha0 ~ 0.66` (A) / `0.56` (B) and
`k_ceiling ~ 0.456` are quotable; a single `p_eps2` value is not, and the per-shell table is what
should be used.** If a two-parameter form is needed for a likelihood, it should be fitted over the
band it will be evaluated on and its positivity checked, which `fit_p_eps` now reports.

### Empirical confirmation: the band-limited likelihood measurably degrades the SAMPLED phase

Two chains from the SAME start (the ceiling-terminated ladder solution), differing only in whether
the likelihood is band-limited at `k_max = 0.456` (taper 6) or kept at full `k`. RES=64, realistic
LRG noise with a real realization, `L = 8`, 60 samples, 40 kept, Fisher mass measured separately
for each likelihood. `investigations/heft_p3_1_hmc_realistic.py` with `HMC_KMAX`.

| | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|
| the shared START (ladder to the ceiling) | `0.7828` | `0.9489` | `0.8165` | `0.5005` | `0.0808` |
| posterior mean, **full-`k` likelihood** | `0.7465` | **`0.9496`** | **`0.8097`** | **`0.3119`** | **`0.0066`** |
| posterior mean, **band-limited likelihood** | **`0.7477`** | `0.9440` | `0.7870` | `0.2100` | `-0.0004` |
| within-chain sd, full-`k` | `0.0009` | `0.0006` | `0.0057` | `0.0204` | `0.0016` |
| within-chain sd, band-limited | `0.0035` | `0.0013` | `0.0083` | `0.0151` | `0.0015` |

**The band-limited chain is worse in shells 2-5, and the gap is far larger than either chain's own
posterior spread** -- shell 4 is `0.2100` versus `0.3119`, a difference of `0.102` against within-chain
sds of `0.015-0.020`, i.e. `~6 sd`. Shell 3 is `0.7870` versus `0.8097` (`~4 sd`). Shell 1 is a tie
within noise. **This is the empirical version of the Fisher measurement**: the band-limited
likelihood has `6.9x` less information in shell 4, so its posterior shrinks that shell toward the
prior and the phase goes with it (`<a>` in shell 4: `0.411` full-`k` versus `0.469` band-limited --
and the band-limited value is *larger*, so the loss is genuinely phase, not amplitude). Acceptance
was `0.850` (band-limited, `eps = 1.6e-2`) and `0.200` (full-`k`, `eps = 3.2e-2`); the full-`k`
chain's low acceptance makes its numbers the more conservative of the two, which strengthens rather
than weakens the direction of the result.

**And both chains lose phase relative to their shared start**, most sharply in shell 4
(`0.5005 -> 0.3119` full-`k`, `-> 0.2100` band-limited). That is the same effect already seen in the
truth-basin chain (MAP `0.998 -> ` posterior mean `0.802` in shell 1): **the mode's phase is better
than its basin's posterior mass in the shells near the information limit, so replacing MAP with the
posterior mean costs phase there.** Both estimators are "correct" for what they estimate; the point
is that neither is a free improvement on the other, and any final result has to say which it quotes
and why. Reported here rather than resolved.

Method note, since this session earned the lesson twice: these are the FINISHED runs. The
band-limited chain's `it = 20` snapshot showed shell 4 at `0.239` and its `it = 40` snapshot
`0.194`, versus the final posterior mean `0.210` -- a non-monotone trajectory whose intermediate
values would have supported a slightly different magnitude of claim.

A pilot bug was also fixed while setting these up, and it is worth recording because it is the
same failure mode that once froze the Abacus bias chains: the step-size pilot grew geometrically
from `1e-4` and, if no candidate ever fell below the acceptance floor, fell back to a hardcoded
`eps = 1e-5` -- i.e. it could silently run a chain three orders of magnitude too small. It now
seeds from a supplied scale, walks DOWN as well as up, and ABORTS rather than substituting a
constant if no viable step exists in either direction.

### The restricted re-minimization, and a third correction: parameter restriction REDUCES the
### volume preference but does NOT reverse it -- and it is not free either

The caveat attached to the previous section (that its depth term came from UNRESTRICTED
minimizations, and that at the band where the sign flips the depth and width terms are comparable)
turns out to have been the decisive objection. Doing it properly -- re-minimizing with the
above-band modes held at zero while the likelihood keeps ALL the data, 80 L-BFGS iterations per
basin per band -- flips the conclusion. `investigations/heft_p3_1_restricted_map.py`.

| band `k <` | in-band modes | depth TRUTH | depth RECON | `dU_restr` | `0.5 dlogdet` | `dlogZ` | favours |
|---|---|---|---|---|---|---|---|
| unrestricted | `135,168` | `1.307980e5` | `1.308467e5` | `+48.67` | `+714.90` | `+666.2 +/- 156` | RECON |
| `0.5031` | `8,937` | `1.313029e5` | `1.312185e5` | `-84.34` | `+320.69` | `+405.0` | RECON |
| `0.2515` | `1,153` | `1.350535e5` | `1.350883e5` | `+34.76` | `+39.25` | **`+4.5 +/- ~21`** | not significant |
| `0.1257` | `153` | `1.434739e5` | `1.434699e5` | `-3.96` | `+8.27` | `+12.2 +/- ~1.3` | RECON |

**The restricted depth difference does not keep the sign the unrestricted one had.** At `k < 0.1257`
and `k < 0.5031` the RECON basin's restricted minimum is actually the DEEPER one (`-3.96` and
`-84.34` nats), which is why the previous section's `-9 +/- 21` -- computed with `dU = +48.67`
throughout -- was wrong. **So the honest result is that parameter restriction REDUCES the
preference for the worse-phase basin by two to three orders of magnitude (`+666` to `+4.5` nats at
`k < 0.2515`, where it is no longer distinguishable from zero given the probe scatter) but never
reverses it into a preference for the truth's basin.** "The fix was already measured" is retracted;
what is measured is a large reduction, not a fix.

**And parameter restriction has its own cost, which the same run exposes.** Holding the above-band
modes at zero misspecifies the forward model -- the caveat carried since C6 -- and the size is not
small. Restricted phases at `k < 0.5031`:

| | sh1 | sh2 | sh3 | sh4 |
|---|---|---|---|---|
| TRUTH basin, unrestricted | `0.9979` | `0.9808` | `0.8521` | `0.5084` |
| TRUTH basin, restricted to `k < 0.5031` | **`0.7905`** | `0.9538` | `0.8441` | `0.4970` |
| RECON basin, restricted to `k < 0.5031` | `0.7292` | `0.9388` | `0.8011` | `0.4618` |

**Shell 1 falls from `0.998` to `0.791` for the truth basin** -- a `21`-point loss in the
best-constrained shell, from zeroing modes at `k > 0.5` that are nearly unconstrained by the data.
That is the coupling argument again, now measured in the other direction: absent small-scale power
changes the prediction at all `k`, so "profile the uninformative modes at the prior mean" is not a
free simplification. The truth basin retains better phase than the recon basin at every band, which
is consistent throughout; what neither restriction does is make the posterior prefer it.

**Where this leaves the estimator question, stated as the open problem it is rather than as a
recommendation.** Three treatments have now been measured and all three cost something:

* full band, full likelihood -- the posterior prefers the worse-phase basin by `~666` nats;
* band-limited LIKELIHOOD -- loses a factor `~9` of Fisher and `~6 sd` of shell-4 sampled phase;
* restricted PARAMETERS (profiled at zero) -- reduces the volume preference by `~150x` but does not
  reverse it, and costs `21` points of shell-1 phase to model misspecification.

The untested fourth option is marginalizing the above-band modes rather than profiling them at
zero, which keeps the model right and by construction restores some of the volume -- the question
is how much, and that is one Laplace estimate away rather than settled. **The conservative reading,
and the one I would carry into a paper: quote the band-limited RESULT (report phase only where
`F(k) > 1`) while FITTING and INFERRING at full `k`, and do not use `-lnP` to rank solutions across
configurations with different mode content.** That is the only combination of the four whose cost
has not been measured to be large.


---

## Items 1-2 of the calibration-paradox order: (a) excluded, and item 2 answers something bigger
## than it was asked

The `+666`-nat basin-mass result is inconsistent with a self-consistent mock. `d = forward(s_true)
+ n` with `s_true` drawn from the inference prior makes `s_true` a draw from `P(s|d)`; descent from
a point in a basin lands in that basin, so `s_true` is IN the truth basin; and a posterior draw
cannot sit in a region holding `e^-666` of the mass. So an input is wrong. Four candidates, ordered
by cost: (a) `s_true` is not a prior draw, (b) the Laplace estimate is wrong, (c) there are many
basins rather than two, (d) genuine misspecification.

### Item 1: (a) is EXCLUDED -- `s_true` is a properly calibrated prior draw

`investigations/heft_p3_1_prior_calib.py`. In whitened coordinates `-2 log_prior(x)` must equal the
number of independent real dofs, `RES^3 = 262,144`, with relative scatter `sqrt(2/RES^3) = 0.0028`:

    -2*log_prior(s_true) / RES^3  =  1.002177     ->  0.8 sigma
    five fresh draws from draw()  =  0.9955 - 0.9996  (mean 0.99787, sd 0.00161)

Per shell, against the exact dof count (`2*n_w2 + n_w1`, since `heft_prior` sets `weight = 2`
everywhere except the `kz in {0, Nyquist}` planes where it is `1` and `draw` forces `im = 0`
there -- and `2*126,976 + 8,192 = 262,144` exactly), `s_true` tracks the fresh-draw controls shell
by shell, with the low-`k` shells scattering as their 5-21 entries demand. **So `draw()` and
`lpw()` are mutually calibrated and the `COSMO_KWARGS`-class explanation is ruled out.**

(A normalization wrinkle worth recording because it looked like a 2.8% deficit at first: dividing
by `2` uniformly instead of by the weight-aware dof count understates the divisor by the Hermitian
factor `1.03125`, which made every shell read `~0.972` while the global read `1.002`. Same number,
wrong normalization -- fixed, and the fixed version is what is quoted above.)

### Item 2: the basins DO disagree on the parameters -- but the dominant effect is that profiling
### the field at ALL biases them by 50-100 sigma

`investigations/heft_p3_1_basin_params.py`: profile the bias coefficients `b_i` analytically
(weighted normal equations, covariance `[Re(X^H W X)]^-1` with the exact Hermitian-weighted
`inv_var_k = w_H/(RES^3 nv)`) and scan the transfer nuisance `T(k) = 1 - c1 k^2 - c2 k^4`, at three
fields: the true field and the two basin MAPs.

| field | profiled loglik | best `(c1,c2)` | `b_1` | `b_delta` | `b_delta2` | `b_s2` | `b_lap` |
|---|---|---|---|---|---|---|---|
| **`s_true`** | `-1.30853e5` | **`(0, 0)` interior** | `0.977` | `0.828` | `0.292` | `0.199` | `0.250` |
| | | | `-1.2 sd` | `+1.4 sd` | `-1.0 sd` | `-0.1 sd` | `+2.0 sd` |
| TRUTH-basin MAP | `-1.20775e5` | `(-1, 0)` | `0.998` | `0.509` | `-0.418` | `0.783` | `-20.14` |
| | | | `-0.1 sd` | `-12.4 sd` | `-68.0 sd` | `+31.0 sd` | `-107 sd` |
| RECON-basin MAP | `-1.19660e5` | `(-3, 0.3)` edge | `1.001` | `0.671` | `-0.652` | `0.310` | `-13.92` |
| | | | `+0.0 sd` | `-5.8 sd` | `-100.7 sd` | `+3.8 sd` | `-113 sd` |

True values: `1.0, 0.8, 0.3, 0.2, 0.1`.

**At the true field every bias is recovered to `<= 2 sigma` with the transfer nuisance sitting at
`(0,0)` in the INTERIOR of a grid spanning `[-3,3] x [-1,1]`. At either MAP the biases are wrong by
`50-113 sigma`, `b_delta2` flips sign, `b_lap` runs to `-14` or `-20` against a true `0.1`, and the
nuisance runs toward the grid edge -- further as the grid is widened.** Verified against a
one-sided-grid artefact: the first run used `c1 in [0, 0.4]` and every arm selected `c1 = 0`, the
grid edge, which given the known `b_lap`-`c1` degeneracy (both are `k^2`-shaped; this program's own
P2.4 audit flagged the pair) was forcing the `k^2` freedom into `b_lap`. Widening to `[-3, 3]` did
not rescue the MAPs -- it let them fit better (`loglik -1.2077e5 -> -1.1966e5`) while the biases got
WORSE, which is the signature of an unbounded trade rather than a grid boundary.

**This is the Neyman-Scott / profile-likelihood pathology, and it is enormous here.** Profiling out
a `262,144`-dimensional nuisance field and then estimating five low-dimensional parameters at the
profiled point is biased, because the field MAP absorbs structure that belongs to `(b, T)` and the
parameters then compensate without bound. The MAP has `~10,000` nats better likelihood than the
truth and `50-113 sigma` worse parameters; the truth has worse likelihood and unbiased parameters.
**So the answer to "does the basin difference matter for the science" is: yes (`up to 27.6 sigma`
between basins, grid-dependent), but it is second-order next to the fact that field-MAP profiling
is catastrophically biased regardless of basin.**

**Which makes the reframe right for a stronger reason than the one proposed.** "The field is a
nuisance to be marginalized, not the deliverable" is correct -- not because the field-level
multimodality washes out of the parameters, but because **profiling the field cannot be used for
parameter inference at all, and marginalization is the only route.** That also predicts, without
having measured it, that a marginalized parameter posterior may be insensitive to which basin the
chain sits in, since both basins are atypical points that marginalization does not visit
preferentially. That prediction is exactly what the coverage test would settle, and it is now the
most valuable thing to run.

Caveat kept: these are profiled at a FIXED field, which is the cheap screen, and it was decisive
only because it failed. The marginalized version is what the sampling machinery is for. A
consistency cross-check that the numbers are the right ones: `loglik(s_true) = -1.30853e5` plus
`log_prior(s_true) = -1.31357e5` gives `-lnP(s_true) = 2.622e5`, matching the value the
flat-direction run reported independently, and `1.31e5` above the MAPs is `~d/2` for
`d = 262,144` -- i.e. the truth sits at exactly the `-lnP` a typical draw from a `d`-dimensional
Gaussian should, which is the calibration property the whole argument rests on, now verified
numerically rather than assumed.

### Item 3: the ladder is essentially DETERMINISTIC -- and there are at least three basins

Four independent cold starts (`COLD_SEED` 11/18/25/32), same taper-6 ladder, realistic LRG noise,
zero carry failures in all four:

| cold seed | final `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|
| 11 | `1.307438e5` | `0.7322` | `0.9533` | `0.8215` | `0.4803` | `0.0873` |
| 18 | `1.307516e5` | `0.7512` | `0.9532` | `0.8224` | `0.4819` | `0.0875` |
| 25 | `1.307412e5` | `0.7362` | `0.9534` | `0.8210` | `0.4795` | `0.0872` |
| 32 | `1.307453e5` | `0.7506` | `0.9530` | `0.8215` | `0.4805` | `0.0874` |
| spread | **`10.4` nats** | `0.019` | `0.0004` | `0.0014` | `0.0024` | `0.0003` |

**Shells 2-5 agree to three or four decimal places across four independent cold starts, and the
objective to `10.4` nats out of `1.3e5`.** The ladder does not sample a basin population -- it
converges to one solution essentially deterministically, with the only real variation in the
22-mode lowest shell. So the answer to (c) is NOT "dozens of comparable basins reached at random".

**But it does reveal a THIRD basin, and it is the deepest one found.** Ordered by depth:

| solution | `-lnP` | sh1 | sh2 | sh3 | sh4 | sh5 |
|---|---|---|---|---|---|---|
| **ladder (all four seeds)** | **`1.30742e5`** | `0.73-0.75` | `0.953` | `0.822` | `0.480` | `0.087` |
| truth-start MAP | `1.307980e5` | `0.998` | `0.981` | `0.852` | `0.508` | `0.096` |
| recon-start MAP | `1.308467e5` | `0.728` | `0.942` | `0.790` | `0.441` | `0.058` |

The ladder basin is `~56` nats DEEPER than the truth basin and `~104` deeper than the recon basin,
with phase strictly between them -- better than recon in every shell, worse than the truth in every
shell. So the two-basin mass comparison was ranking two of at least three, and it was not ranking
the deepest.

### Item 4: the `+666` is WITHDRAWN -- it is smaller than the estimator's own systematic

`investigations/heft_p3_1_dense_logdet.py`. At RES=16 the physical subspace has `4096` real dofs,
so the Hessian can be assembled densely (`8192` central-difference gradient pairs) and its
log-determinant computed exactly from the eigenvalues. Gate first: the prior-only Hessian's
dense-FD log det matches an independent exact-linear construction to `6.4e-5` relative.

Two errors in the first version of this test, both caught and both material:

* **the shells covered only `2105` of `4096` dofs.** `|k|` on the rfft grid reaches
  `sqrt(3) k_Nyq` at the cube CORNERS, and edges ending at `k_Nyq` omit half the modes -- which
  appeared as a spurious `-13,727`-nat "coupling error" that was mostly just the missing dofs. A
  `sum(ndof)` versus `RES^3` coverage gate now runs on every invocation.
* **a single Rademacher probe per shell** put the estimate BELOW the exact block log det, which is
  impossible for a mean-eigenvalue estimator by Jensen. That contradiction was the tell; eight
  probes per shell fixed it.

Corrected, with full coverage:

    exact log det H                                  = 32155.480   (4096 dofs, 7.850 nats/dof)
    diagonal-in-shells estimate                      = 32222.989
    sum of exact per-shell BLOCK log dets             = 36398.144

    Jensen error   (estimate - block sum)  =  -4175.2 nats  = 13.0% of log det
    coupling error (block sum - full)      =  +4242.7 nats  = 13.2% of log det
    TOTAL estimator error                  =    +67.5 nats  =  0.21% of log det

**The estimator is accurate to `0.21%` -- but only by a near-cancellation of two independent `13%`
errors, and that is fatal for the `+666`.** Scaling the per-dof error to the resolution the basin
comparison was measured at:

| quantity | value |
|---|---|
| implied RES=64 log det (`7.850 x 262,144`) | `2.058e6` nats |
| the claimed basin effect, `+666` nats | `0.0324%` of it |
| the estimator's own absolute error, `0.21%` | `~4,321` nats |
| **ratio (estimator error / claimed effect)** | **`6.5x`** |

**So `+666 +/- 156` nats is a factor of `6.5` SMALLER than the systematic error of the estimator
that produced it, and it is withdrawn as a measurement.** The `+666` would only be meaningful if
the estimator's `13%`/`13%` cancellation held between the two basins to better than one part in
seven, and there is no reason it should -- the cancellation is coincidental, not structural, and it
depends on the eigenvalue spread and the coupling pattern, both of which differ between basins.
Measuring the differential bias would need dense assembly at two genuine basins, which RES=16
cannot supply because it is not multimodal.

### Resolution of the calibration paradox

The paradox was real and its resolution is (b): **the `+666` was never a measurement.** Taking the
four candidates in the order they were ranked:

* **(a) `s_true` not a prior draw -- reported EXCLUDED here, and that was WRONG. It is true.
  See "A bug in the prior draw" below.** The test run was
  `-2 log_prior/RES^3 = 1.002177`, `0.8 sigma`, plus
  `-lnP(s_true) - -lnP(MAP) = 1.31e5 = d/2` for `d = 262,144`. Both numbers are right and both were
  computed on the UNPROJECTED `x`. The forward model uses `irfftn(s_hat)`, which silently projects,
  and the EFFECTIVE truth field reads `0.983` -- `6.2 sigma` low, not `0.8`. The cause is a real
  bug in `draw_prior_s_hat`, which produced an array that is not any real field's rfft. So this
  candidate was live the whole time and the exclusion above is retracted.
* **(b) the Laplace estimate wrong -- CONFIRMED, and it is the answer.** Estimator systematic
  `6.5x` the claimed effect.
* **(c) many basins -- partly true and it compounds (b).** At least three basins exist and the mass
  comparison ranked two of them, neither the deepest; but the ladder finds its basin
  deterministically, so this is not a random-basin-lottery picture.
* **(d) genuine misspecification -- not reached, and not needed.**

**Consequently every conclusion in this document that rests on the `+666` is withdrawn**: that the
posterior prefers the worse-phase basin, that inferring above-ceiling modes "actively corrupts the
basin ranking", and the Occam-volume reading of the `k_max` ceiling. What SURVIVES independently of
it, because each was measured directly rather than through the Laplace estimate, is: the
`1528`-nat barrier and the two-basin non-mixing; the `~9x` Fisher cost of band-limiting the
LIKELIHOOD and its `~6 sd` sampled-phase penalty; the `50-113 sigma` parameter bias from profiling
the field at its MAP; and the ladder's determinism and depth advantage. The estimator-based
argument for restricting inferred parameters loses its evidential basis and should be treated as
untested rather than as measured.


---

# NEXT_STEPS_JOINT_SAMPLING execution

## A.0 -- parameter profiling at the LADDER basin: 3 of 5 recovered, not the predicted 50-100 sigma

The prediction was "comparable to the other MAPs". It is not: **the ladder basin recovers three of
the five bias parameters to within `~2 sigma`**, and it is the only MAP-like field that recovers
`b_delta` (the one the truth-basin MAP gets wrong by `-12.4 sigma`). All four cold seeds agree
closely, so this is a property of the basin rather than of a run.
`investigations/heft_p3_1_basin_params.py` gained `BP_EXTRA` (`label=path`) to profile arbitrary
saved fields, and `BP_CMP_A`/`BP_CMP_B` to choose the pair compared.

| field | `loglik` | best `(c1,c2)` | `b_1` | `b_delta` | `b_delta2` | `b_s2` | `b_lap` | recovered |
|---|---|---|---|---|---|---|---|---|
| `s_true` | `-1.30853e5` | `(0, 0)` | `-1.2 sd` | `+1.4 sd` | `-1.0 sd` | `-0.1 sd` | `+2.0 sd` | **5/5** |
| **ladder, seed 11** | `-1.19522e5` | `(-3, 0.3)` | `-0.4 sd` | `+1.1 sd` | `-105.2 sd` | `-1.4 sd` | `-113.1 sd` | **3/5** |
| **ladder, seed 18** | `-1.19443e5` | `(-3, 0.3)` | `-0.5 sd` | `+2.3 sd` | `-106.2 sd` | `-1.7 sd` | `-113.3 sd` | **3/5** |
| **ladder, seed 25** | `-1.19552e5` | `(-3, 0.3)` | `-0.3 sd` | `+0.7 sd` | `-105.4 sd` | `-1.4 sd` | `-113.0 sd` | **3/5** |
| **ladder, seed 32** | `-1.19515e5` | `(-3, 0.3)` | `-0.4 sd` | `+1.1 sd` | `-105.4 sd` | `-1.4 sd` | `-113.2 sd` | **3/5** |
| truth-basin MAP | `-1.20775e5` | `(-1, 0)` | `-0.1 sd` | `-12.4 sd` | `-68.0 sd` | `+31.0 sd` | `-107.4 sd` | 1/5 |
| recon-basin MAP | `-1.19660e5` | `(-3, 0.3)` | `+0.0 sd` | `-5.8 sd` | `-100.7 sd` | `+3.8 sd` | `-112.9 sd` | 1/5 |

**Grid convergence checked, and this matters because the narrower run flagged an edge.** With
`c1 in [-3,3] x c2 in [-1,1]` every MAP-like field selected `(-3, 0.3)` -- the corner -- which looked
like an unconverged profile. Widening ten-fold to `c1 in [-30,30] x c2 in [-10,10]` returns the
**identical** selections (`(0,0)` for `s_true`, `(-1,0)` for the truth basin, `(-3,0.3)` for the
recon and ladder basins) with no edge warning. So the profiles are genuine interior optima and the
earlier edge coincidence was just the narrow grid's corner landing on the optimum.

**Reading, and why it is chase-worthy rather than a confirmation.** The two failures are exactly
the operators that trade against the transfer function: `O_lap` is `-k^2 delta` in Fourier, so
`T(k) b_delta delta` contains a `-c1 k^2 b_delta delta` piece that is `O_lap`-shaped, and the model
at a shrunk MAP field wants `T > 1` at high `k` (`c1 = -3` gives `T = 1 + 3k^2`) plus a large
negative `b_lap` to compensate for power the field is missing. The parameters that survive
(`b_1`, `b_delta`, `b_s2`) are the ones not degenerate with that shape.

So the estimator argument does change, in the direction the document anticipated: **the ladder is
not merely deeper and more reproducible than the other MAPs, it is materially less biased on the
parameters that are not `k^2`-degenerate.** What it does not do is fix `b_delta2` and `b_lap`, and
those are precisely the directions that A.1/A.2 address -- marginalizing `b` analytically and
SAMPLING `(c1, c2)` instead of profiling them is the correct treatment for a degenerate pair, and
these numbers are the concrete before-picture to compare the marginalized posterior against.

**J0: PASS** (the row exists, with a seed-to-seed error bar and a grid-convergence check).

## B.2 -- streaming chain accumulator: B2g PASS, memory 29x smaller, and faster

`investigations/heft_p3_1_chain_streaming.py`. Running sum and sum-of-squares accumulated inside
the scan; only `n_iters/thin` snapshots emitted. Implemented as a NESTED scan (outer over blocks,
inner over `thin` steps) for two reasons: a `lax.scan` output must have a static shape so
"emit every 30th" is only expressible that way, AND the nesting makes the accumulation a depth-2
tree reduction. That second point is load-bearing for the gate -- a naive sequential sum over 3000
float64 terms has a random-walk rounding floor of `~sqrt(3000)*eps = 1.22e-14`, i.e. right ON the
`1e-14` gate, which would make a pass a coin flip. The tree reduction's floor is `~3.4e-15`.

Gated against an ANALYTIC anisotropic Gaussian rather than the forward model, deliberately: the
accumulator's arithmetic is independent of the target, so a cheap target isolates the thing under
test and lets the specified RES=64/3000 comparison run in seconds.

| | stacked (current) | streaming | 
|---|---|---|
| wall time | `2.0 s` | **`1.2 s`** |
| `xs` / snapshots | `(3000,64,64,64)` = `5.859 GiB` | `(100,64,64,64)` = `0.195 GiB` |
| compiled output | `5.859 GiB` | **`0.199 GiB`** |
| compiled temp | `0.008 GiB` | `0.012 GiB` |
| mean, max abs diff | -- | `5.551e-16` (relative `5.125e-16`) |
| var, max abs diff | -- | `3.109e-15` (relative `7.011e-16`) |
| accept flags | -- | **bit-identical** |

**B2g PASS: relative mean error `5.125e-16` against a `1e-14` gate** -- and better than even the
tree floor, because the block errors partly cancel. The accept flags being bit-identical is the
stronger statement: both implementations run the *same* chain, so this is an accumulator swap and
not a re-derivation. Streaming is also `1.7x` FASTER, from the reduced memory traffic.

At the target RES=128/3000 the stacked output alone is `46.9 GiB`; streaming at `thin=30` emits
`1.56 GiB`. **The blocking constraint on A.3 is removed and chain length is now free.**

## A.1 -- analytic `b` marginalization: J1 and J2 both PASS

`investigations/heft_p3_1_marginalize_b.py`. Exact Gaussian marginal with a proper prior
`N(b; mu_p, Sigma_p)`:
`log Z_b = loglik(b_hat) - 0.5 log det(I + Sigma_p A) - 0.5 c`, with
`c = b_hat^T A b_hat + mu_p^T P mu_p - b_post^T A_post b_post`. `b_hat` and `A` come from the SAME
construction the existing `profile_bias_and_loglik_fourier` uses -- verified to `0.000e+00` on both
`b_hat` and `loglik` -- so J1 is a reduction test on one code path, not agreement between two
implementations of the same formula.

**J1 PASS** -- delta-prior limit at `mu_p = b_hat`:

| `sigma_p` | `log Z_b - loglik(b_hat)` | relative |
|---|---|---|
| `1e-2` | `-1.338e0` | `1.02e-5` |
| `1e-4` | `-2.665e-4` | `2.04e-9` |
| `1e-6` | `-2.664e-8` | `2.04e-13` |
| `1e-8` | `+0.000e0` | **`0.000e0`** |

The deviation falls by `1e4` per factor `100` in `sigma_p`, i.e. exactly the `O(sigma_p^2)` the
algebra predicts -- so the limit is being approached at the right RATE, not just reached, which a
single tight-prior evaluation would not have shown. The other exact identity (flat-prior limit
`-> loglik(b_hat) + 0.5 log det(2 pi A^-1)`) is separately checked and converges to `3.3e-16`;
an implementation can satisfy one limit and fail the other, so both are gated.

**J2 PASS** -- marginalized posterior at the TRUE field, wide proper prior (`sd = 10`):

| operator | `b_post` | `sd` | true | `n sigma` |
|---|---|---|---|---|
| `O_1` | `+0.97749` | `0.01952` | `1.000` | `1.15` |
| `O_delta` | `+0.82799` | `0.02041` | `0.800` | `1.37` |
| `O_delta2` | `+0.29236` | `0.00761` | `0.300` | `1.00` |
| `O_s2` | `+0.19891` | `0.02132` | `0.200` | `0.05` |
| `O_lap` | `+0.24998` | `0.07517` | `0.100` | `2.00` |

Item 2's `<= 2 sigma` result reproduced in marginalized form, worst `2.00 sigma` on `O_lap`.

The posterior correlation matrix quantifies the degeneracy the plan flags: `b_delta`-`b_lap` is
`+0.573` and `b_1`-`b_delta` is `-0.704`. Strong but not near-singular, so within the `b` block the
`k^2` trade is a correlated direction rather than a flat one -- **the genuinely flat direction
involves `c1`, which is exactly why A.2 must SAMPLE `(c1, c2)` rather than grid or profile them.**

## B.3 -- the truncated-pass curve, measured; and a 33x acceleration that dwarfs it

### The dominant lever turned out not to be in the plan: jitting the chain gradient, 33x, free

The `mask_frac` fix recorded above (`build_operators_jax` no longer does a concrete-value read for
a diagnostic) makes the entire differentiable forward model `jax.jit`-able for the first time.
Applied to the sampler's `value_and_grad`, at RES=64:

| | steady-state gradient | 8,000-gradient chain |
|---|---|---|
| un-jitted (after warm-up) | `3.995 s` | `8.88 h` |
| **jitted** | **`0.1219 s`** | **`0.27 h`** |
| speedup | **`33x`** | |

Value bit-identical, gradient matching the un-jitted result to `3.46e-14`. **This is larger than
every accuracy-trading lever in the acceleration plan combined, and it costs nothing** -- so it is
applied unconditionally in `heft_p3_1_hmc_realistic.py` rather than gated. The honest baseline
matters here: a naive first-call timing gives `14.95 s` and a `129x` speedup, but that includes
tracing; the steady-state figure is `3.995 s` and `33x`, and that is what a chain actually pays.

### The truncated-pass accuracy curve, which the plan noted had never been measured

`budget_frac` added additively to `freeze_schedule` / `run_no_split_jitted` (keyed into the schedule
cache) and read from `HEFT_BUDGET_FRAC` by `heft_diff_forward`. **It scales the substep COUNT `m_n`
and leaves `deta_n` at its CFL-safe value**, so the field solve is UNDER-RELAXED rather than
unstable. That is a different knob from the earlier `m_substep_multiplier` scan, which scaled
`deta` to cover the same elapsed time in fewer passes and therefore crossed
`hyperbolic.max_stable_deta` -- that one has a hard cliff at `mult ~ 0.89` and is NaN below `0.88`.
Truncating passes trades accuracy; inflating `deta` trades stability, and only the first is usable.
Regression: at `budget_frac = 1.0`, `m_n` is bit-identical to `m_n_full` and `-lnP(s_true) =
2.6221273e5` reproduces the pre-change `2.622127e5` to its recorded precision.

| `budget_frac` | `sum m_n` | rel rms error | `d chi^2` | **`d loglik` (nats)** | verdict |
|---|---|---|---|---|---|
| `1.0` | `5384` | `0` | `0` | `0` | reference |
| `0.5` | `2692` | `5.53e-7` | `1.0e-8` | `~0` | negligible |
| `0.3` | `1615` | `8.02e-5` | `2.2e-4` | `~0` | negligible |
| **`0.2`** | **`1077`** | `1.02e-3` | `3.5e-2` | **`0.017`** | **SAFE** |
| `0.1` | `539` | `2.05e-2` | `1.42e1` | `7.1` | marginal |
| `0.05` | `269` | `1.42e-1` | `6.87e2` | `344` | NOT SAFE |
| `0.02` | `107` | `4.95e-1` | `8.31e3` | `4153` | NOT SAFE |

**The acceptance criterion is stated in NATS, per this session's own standing rule, and it is what
makes the answer sharp.** The solver's own error shifts the log-likelihood by
`0.5 * sum(delta^2)/nv`; since `48.67` nats is an odds ratio of `10^21`, the bar is `<< 1` nat. That
gives `budget_frac = 0.2`. **A percentage criterion would have been badly misleading in both
directions here**: `bf = 0.05`'s `14%` relative rms sounds tolerable and is a `344`-nat likelihood
shift, while `bf = 0.2`'s `0.1%` is `0.017` nats.

**B3g PASS, confirmed independently by the chains.** Four 60-sample chains from the ladder start at
`budget_frac in {1.0, 0.5, 0.3, 0.2}` give **identical** sampled per-shell posterior means
(`0.7519 / 0.9529 / 0.8179 / 0.3627 / 0.0105`) and identical acceptance (`0.867`) -- identical to
four decimal places, far inside the `0.0009-0.02` within-chain sd the gate allows. (An earlier
reading of these chains as "suspiciously identical, possibly a stale cache" was wrong: the budget
was taking effect -- the low-`bf` chains visibly ran ahead -- and the outputs coincide simply
because the forward-model differences are orders of magnitude below the chain's reporting
precision. The direct forward-output measurement above is what settles it.)

### Compound effect

| lever | gradient cost at RES=64 | cumulative |
|---|---|---|
| baseline, un-jitted | `3.995 s` | `1x` |
| + jit | `0.1306 s` | `31x` |
| + `budget_frac = 0.2` | **`0.0580 s`** | **`69x`** |

`budget_frac` alone contributes `2.25x` on top of jit -- not the naive `5x` from the substep count,
because scatter/gather and the rest of the per-step work do not scale with `m_n`. That matches the
plan's `2-2.5x` estimate. **An 8,000-gradient chain is now `~8` minutes rather than `~8.9` hours,
so the acceleration prerequisite for A.3 is met with room to spare and the remaining
accuracy-trading levers (B.4 `res_pm < res_part`, B.5 `N_p` reduction) are no longer needed to
make coverage affordable.** They remain available if RES=128 binds.

**B3g: PASS at `budget_frac = 0.2`.**

## Revised-order item 1 -- the free discriminator: BOTH failing parameters fail for reasons I
## attributed wrongly, and they fail for DIFFERENT reasons from each other

The write-up attributed `b_delta2` and `b_lap` to the transfer-function degeneracy, deriving it for
`b_lap` (`T(k) b_delta delta` contains `-c1 k^2 b_delta delta`, which is `O_lap`-shaped). Forcing
`(c1,c2) = (0,0)` at the ladder field tests that directly, and it fails:

| field | `(c1,c2)` | `b_1` | `b_delta` | `b_delta2` | `b_s2` | `b_lap` |
|---|---|---|---|---|---|---|
| `s_true` | `(0,0)` | `-1.2 sd` | `+1.4 sd` | **`-1.0 sd`** | `-0.1 sd` | **`+2.0 sd`** |
| ladder | free `(-3, 0.3)` | `-0.4 sd` | `+0.7 sd` | `-105 sd` | `-1.4 sd` | `-113 sd` |
| ladder | **`(0,0)` forced** | `-3.4 sd` | `-2.6 sd` | **`-43.4 sd`** | `+9.5 sd` | **`-102.9 sd`** |

**`b_lap` is still `-102.9 sigma` with `c1` forced to zero** (`b_lap = -28.3` against a true `0.1`),
so the `k^2` degeneracy I derived does not explain it. And freeing `c1` turns out to trade against
`b_s2` (`+9.5 sd -> -1.4 sd`) and `b_delta` (`-2.6 sd -> +0.7 sd`), not against `b_lap` at all --
the opposite of the attribution. **My mechanism claim was wrong; the derivation was correct
algebra applied to the wrong pair.**

### The real mechanism, separated by construction

Two diagnostic fields isolate POWER from PHASE. `PRIOR` is a fresh prior draw (exactly correct
per-shell power by construction, random phases). `LADPOW` is the ladder field with each shell
rescaled to unit per-dof whitened power (ladder phases, corrected power). First, the ladder field's
own power, which is the thing that turns out to matter:

| `k` range | `s_true` | ladder | prior |
|---|---|---|---|
| `0.117-0.167` | `0.920` | `0.862` | `0.988` |
| `0.234-0.327` | `1.001` | `0.559` | `1.003` |
| `0.327-0.457` | `1.019` | **`0.227`** | `1.015` |
| `0.457-0.639` | `1.006` | **`0.049`** | `1.006` |
| `0.639-0.893` | `1.000` | **`0.005`** | `0.998` |
| `0.893-1.247` | `1.002` | **`0.0003`** | `0.997` |

**Above `k ~ 0.3` the MAP field has essentially no power** -- it is shrunk to the prior mean, exactly
as the `F(k) = 1` ceiling says it should be. Then:

| field | power | phases | `b_delta2` | `b_lap` (value) | `b_s2` |
|---|---|---|---|---|---|
| `s_true` | correct | correct | `-1.0 sd` | `+2.0 sd` (`+0.25`) | `-0.1 sd` |
| PRIOR | correct | random | `-31.4 sd` (`+0.066`) | `-15.2 sd` (**`-1.03`**) | `-15.5 sd` |
| LADPOW | corrected | ladder | **`-118 sd`** (`-0.414`) | `-68.0 sd` (**`-3.36`**) | `+48.8 sd` |
| ladder | shrunk | ladder | `-43.4 sd` (`-0.432`) | `-102.9 sd` (**`-28.3`**) | `+9.5 sd` |

* **`b_lap` is POWER-driven.** Its magnitude falls `28.3 -> 3.36` (`8.4x`) when the ladder's power
  alone is corrected, and to `1.03` at a correct-power prior draw; its error bar simultaneously
  falls `0.276 -> 0.074`, matching the truth field's `0.075`. `O_lap = ∇²delta ∝ k^2 delta` is built
  almost entirely from the scales the MAP has emptied, so the operator is near-zero and its
  coefficient is both unconstrained and used as a compensator.
* **`b_delta2` is PHASE-driven.** Correcting the power does not help at all (`-0.432 -> -0.414`);
  it is the ladder's specific phase structure that biases it, and a random-phase prior draw is
  actually closer to the truth (`+0.066`). `O_delta2 = delta^2` depends on mode COUPLINGS, so it is
  sensitive to phase in a way no linear operator is.

**A secondary warning the same table carries: the shrunk MAP's inflated error bars MASK bias.**
`b_s2` reads `+9.5 sigma` at the ladder and `+48.8 sigma` at LADPOW -- not because the bias grew
(`0.707 -> 0.683`) but because the error bar shrank `0.0536 -> 0.0099` once the operator had power.
So `sigma`-deviations quoted at a shrunk field UNDERSTATE the problem.

### Consequence: A.2's scope revised, exactly as the discriminator was meant to decide

Sampling `(c1, c2)` was justified as the right treatment for a degenerate pair. That justification
does not hold: neither failing parameter is transfer-degenerate. What the diagnostic DOES support is
that **`b_lap` will be fixed by sampling the FIELD**, because typical-set samples carry the correct
small-scale power that the MAP lacks -- so A.2's field half is the cure, and it is the essential
half. **`b_delta2` will only be fixed to the extent the sampled phases are correct, and the
barrier/basin results say they will not be.** So the honest prognosis is that A.2 delivers an
approximately unbiased `b_1`, `b_delta`, `b_s2`, `b_lap` and leaves `b_delta2` biased -- which is a
result worth having, and it is much better to know it before building than after.

`(c1, c2)` should still be sampled rather than gridded or profiled -- the correlation matrix puts
the flat direction there and `b_delta-b_lap` at `+0.573` is correlated but not singular -- but the
reason is now "because profiling any nuisance is what Neyman-Scott punishes", not "because it fixes
these two".

**LADPOW caveat**: rescaling `|x|` per shell while keeping phases produces a field that is not a
draw from anything, so its absolute `b` values are not meaningful. The DIRECTION of change under
the intervention is what the test uses, and that is well defined.

## Revised-order item 2 -- RES=128/BOX=500 warm gradient: extrapolation confirmed to 1.21x

Jitted, `budget_frac = 0.2`, `dx = 3.906`, `k_Nyq = 0.804`, substeps `861` of `4307`:

| quantity | value |
|---|---|
| forward (cold) | `11.2 s` |
| jit compile | `13.9 s` |
| **warm jitted gradient** | **`0.4480 s`** |
| `res^4/L` extrapolation from RES=64/BOX=200's `0.0580 s` | `0.3712 s` |
| measured / predicted | **`1.21x`** |

**The scaling holds through the jitted path**, so the configuration constraint is indeed gone and
development can happen directly at the target RES=128/BOX=500. An 8,000-gradient chain is `1.00 h`.

**One budget correction to the plan's sizing, though.** `N = 30` with `3` chains per realization at
`8,000` gradients is `89.6` GPU-hours -- `22.4 h` wall on this node's four GPUs, so an
overnight-plus run rather than an overnight one. Three ways to land it inside a night, in order of
preference: `2` chains per realization instead of `3` (the two most distinct basins already
bracket the spread) at `500` samples x `8` leapfrog = `4,000` gradients gives `29.9` GPU-hours =
**`7.5 h` wall on four GPUs**, which is comfortable. Recorded here rather than silently choosing,
since chain length and chain count both affect what the coverage number means.

## Revised-order item 3 (A.2) -- joint sampler built; two findings before J3 can be quoted

`investigations/heft_p3_1_joint_sampler.py`. State `(x_hat, c1, c2)`; `b` marginalized analytically
via A.1's exact Gaussian integral, so it never enters the chain and its conditional posterior is
available in closed form at every field sample. Target
`U = -[log_prior(x) + log Z_b(x,c1,c2) + log_prior_c(c1,c2)]`.

### The explicit `(c1,c2)` mass block was worth measuring -- a diagonal guess would have been wrong

Measured as a `2x2` by central differences rather than assumed diagonal, per the plan:

    H_c = [[4.3877e3, 5.0641e3], [5.0641e3, 6.6589e3]]
    eigenvalues (333.4, 10713.2), condition number 32.1
    |H01| / sqrt(H00 H11) = 0.9369

**A `94%` correlation between `c1` and `c2`.** So the nuisance block is strongly non-diagonal and a
diagonal mass would have crippled mixing in exactly the direction the plan flagged. The field-block
Fisher is essentially unchanged by marginalizing `b` (`2.062e3 / 4.236e2 / 4.772e1 / 1.615e0 /
2.034e-2` versus `2.074e3 / 4.250e2 / 4.801e1 / 1.629e0 / 2.134e-2` unmarginalized), so the two
blocks decouple cleanly and only the nuisance block needed the care.

### Finding 1: the first chain was NOT equilibrated, and its J3 "FAIL" was a transient

A 200-sample chain from the ladder MAP reported `c1 = -0.0710 +/- 0.0114` and
`c2 = +0.0283 +/- 0.0057`, both excluding zero at `5-6 sigma`, i.e. **J3 FAIL**. That is not
interpretable: `-lnP` rose MONOTONICALLY across the whole run (`1.249e5 -> 1.974e5`, never
levelling) at acceptance `0.98`. A chain started at a MAP has to climb to the typical set, a
distance of `~d/2 = 1.3e5` nats at this resolution, and quoting a posterior mid-climb reports where
the chain happens to be, not where the posterior is. **An equilibration check is now built into the
script** -- it compares the first and last thirds of the kept `-lnP` trace and refuses to quote J3
if the drift exceeds twice its own scatter.

### Finding 2: started from the TRUTH field instead, `(c1,c2)` contains zero immediately

Running a second chain from the truth field brackets equilibration from the other side rather than
approaching it from below twice:

| chain | iteration | `-lnP` | `(c1, c2)` |
|---|---|---|---|
| from the ladder MAP | 200 | `1.977e5` (still climbing) | `(-0.094, +0.036)` |
| **from the truth field** | 180 | **`2.618e5`** (vs the truth's own `2.622e5`) | **`(+0.002, -0.011)`** |

**The truth-started chain sits at the typical set and its nuisance posterior contains `(0,0)`.** So
the MAP-started chain's apparent `(c1,c2)` bias is a property of the shrunk-field region it is
still traversing, and J3 should pass once either chain equilibrates. Both are now running at 1400
samples with a 900-sample burn-in.

**A sizing consequence for A.3/A.4 worth carrying forward: initializing a chain at a MAP is
expensive, not free.** The MAP is `~d/2` nats from the typical set and the chain must climb all of
it before its posterior is meaningful, which at these step sizes took more than 200 samples to get
halfway. For the coverage study the burn-in has to be budgeted against that climb, or the start
should be displaced into the typical set deliberately -- the ladder solution plus a prior-draw
perturbation would begin where the posterior actually lives.

### Provisional b posterior (from the un-equilibrated chain, quoted only as a direction of travel)

Marginalization moves every parameter a long way in the right direction even mid-climb:

| operator | profiled at the ladder, `(0,0)` | marginalized (un-equilibrated) | true |
|---|---|---|---|
| `b_delta2` | `-0.432` (`-43.4 sd`) | **`+0.028`** (`12.4 sd`) | `0.3` |
| `b_lap` | `-28.32` (`-102.9 sd`) | **`-6.66`** (`4.27 sd`) | `0.1` |
| `b_s2` | `+0.707` (`+9.5 sd`) | `+0.238` (`2.18 sd`) | `0.2` |

`b_lap`'s value improves `4.3x` and `b_delta2` recovers its SIGN. These are not quotable numbers --
the chain had not equilibrated and the sd's are autocorrelation-limited -- but the direction is
consistent with the revised-scope prediction: field sampling restores the small-scale power that
`b_lap` was compensating for.

### An implementation fix worth recording: one gradient call, not two

The first version called `grad(argnums=0)` and `grad(argnums=(1,2))` separately, running the entire
forward model twice per leapfrog step for gradients that come from the same backward pass.
Combining them into `value_and_grad(argnums=(0,1,2))` is a clean `2x` -- measured at `200` samples
in `108 s` versus `241 s`.

### J3 PASS, and the headline: marginalization FIXES the Neyman-Scott bias

Both 1400-sample chains completed. The equilibration guard did its job -- it passed one chain and
refused the other:

| chain | `-lnP` drift vs scatter | equilibrated | J3 |
|---|---|---|---|
| from the TRUTH field | `+384` vs `391` | **yes** | **PASS** |
| from the ladder MAP | `+2547` vs `1133` | no | refused (correctly) |

The MAP-started chain reached `-lnP = 2.581e5` against the typical `2.62e5` -- `97%` of the climb --
and the drift test still calls it moving, which is the right call: its `(c1,c2)` reads
`(-0.241 +/- 0.043, +0.071 +/- 0.028)`, excluding zero, purely because it is still traversing the
shrunk-field region. Had the guard not been added after the first 200-sample run, this would have
been reported as a second, independent J3 failure.

**J3 PASS on the equilibrated chain:**

    c1 = -0.06198 +/- 0.06138   95% [-0.17818, +0.06101]   contains 0, interior to the sampled range
    c2 = +0.02038 +/- 0.04640   95% [-0.06052, +0.11537]   contains 0, interior to the sampled range

### The marginalized `b` posterior versus the profiled values, same field, same data

The `sd` column below is CORRECTED to the full marginal, `sqrt(Var[E[b|x]] + E[Var[b|x]])`. The
version first written here used only the between-sample term, which is `98%` too small for `b_1`;
see the correction under HEADLINE 0. The `sd_betw` values are kept in their own column so the size
of that error stays visible rather than being quietly overwritten.

| operator | profiled at the ladder MAP | `sd_betw` (as first quoted) | **marginalized, full sd** | true | improvement |
|---|---|---|---|---|---|
| `b_1` | `-3.4 sd` | `0.00503` -> `4.36 sd` | `+0.97810 +/- 0.02016` -> **`1.09 sd`** | `1.0` | -- |
| `b_delta` | `-2.6 sd` | `0.02683` -> `0.55 sd` | `+0.81480 +/- 0.03371` -> **`0.44 sd`** | `0.8` | `5.9x` |
| `b_delta2` | `-43.4 sd` (`-0.432`) | `0.01966` -> `3.10 sd` | `+0.23909 +/- 0.02108` -> **`2.89 sd`** | `0.3` | **`15x`** |
| `b_s2` | `+9.5 sd` | `0.06831` -> `0.50 sd` | `+0.16555 +/- 0.07156` -> **`0.48 sd`** | `0.2` | `20x` |
| `b_lap` | `-102.9 sd` (`-28.32`) | `0.41607` -> `0.24 sd` | `+0.00028 +/- 0.42281` -> **`0.24 sd`** | `0.1` | **`429x`** |

**This is the result the track was built toward.** Profiling the field gave biases of
`50-113 sigma` with sign flips and `b_lap` at `-28` against a true `0.1`; marginalizing the field
and the bias coefficients gives `0.24-2.89 sigma`, with `b_lap` at `+0.0003`. The Neyman-Scott
pathology is not merely mitigated, it is removed for four of five parameters -- and `b_delta2`, the
fifth, is `2.89 sigma` from a `20%` value error rather than anything resembling the profiled
`-43.4 sigma`.

**Scope this table carefully in light of J4, which came later.** These numbers are from ONE chain in
ONE basin (the ladder/basin-probe field). J4 subsequently ran three basins on the same data and
found they disagree by up to `4.14 sigma`, with this basin's `b_delta2` at `6.35 sigma` from the
truth when started from the basin field itself and displaced. So the table above should be read as
"marginalization removes Neyman-Scott", which it does, and NOT as "these are the parameter values" --
the basin is still a live choice at the `4 sigma` level. The reconstruction-initialized basin gives
all five within `1.55 sigma`; see the J4 section.

**Against the revised-scope prediction, which was right in one direction and too pessimistic in the
other.** `b_lap` was diagnosed as POWER-driven and predicted to be fixed by field sampling: it goes
`-102.9 sigma -> 0.24 sigma`, confirmed exactly. `b_delta2` was diagnosed as PHASE-driven and
predicted to stay biased at the `~100 sigma` level: it goes `-43.4 sigma -> 3.10 sigma`, so the
prediction's mechanism was right (it is the only parameter besides `b_1` still outside `1 sigma`)
but its magnitude was far too pessimistic. Marginalizing over the field averages over many phase
realizations, which recovers most of what any single field's phases lose -- an effect the
single-field diagnostic could not have shown.

**`b_1`'s `4.36 sigma` is WITHDRAWN -- see the correction under HEADLINE 0.** The error bar was
the between-sample scatter only, missing `E[Var[b|x]]`; the correct marginal is `0.02016` and the
correct figure is `1.09 sigma`. Independently confirmed on a fresh chain, where the variance split
is printed directly: `b_1`'s between-sample fraction is `0.02`, i.e. `98%` of its variance is
conditional (`sd_betw = 0.00287`, `sd_cond = 0.01931`), so a between-only quote reads `7.07 sigma`
where the answer is `1.04 sigma`. And a fixed-truth, 40-noise-realization test at the A.2
configuration puts `b_1`'s mean at `1.001485 +/- 0.003107`, `0.48` standard errors from the truth:
there is no systematic. `b_delta2`'s `3.10 -> 2.89 sigma` (a `20%` value error) is the real
remaining outlier.

### Gate status after this item

| gate | status |
|---|---|
| J0 -- ladder-basin profiling reported | **PASS** |
| J1 -- analytic `b` marginal reduces to the profile | **PASS** (`0.000e0`, `O(sigma_p^2)` rate) |
| J2 -- marginalized `b` contains the truth at the true field | **PASS** (worst `2.00 sigma`) |
| J3 -- `(c1,c2)` posterior contains `(0,0)`, interior | **PASS** |
| B2g -- streaming accumulator | **PASS** (`5.1e-16`) |
| B3g -- substep budget | **PASS** at `budget_frac = 0.2` |
| J4 -- three-chain parameter overlap | **in flight** (first attempt invalid -- see below) |
| J5 -- coverage, `N` realizations | after J4 |

**Blocking issue for J4/J5, now quantified rather than anticipated.** A chain started at a MAP must
climb `~d/2 = 1.31e5` nats to reach the typical set, and `1400` samples at this step size got
`97%` of the way without passing the drift test. J4 needs several equilibrated chains from
DIFFERENT basins, so every one of them pays that climb. The fix is to displace each start into the
typical set before sampling -- the basin's field plus a prior-draw perturbation preserves which
basin it is in while starting where the posterior actually lives. That is the next thing to build,
and it is what makes J4 and the `N=30` coverage study affordable.

## Shell-selective typical-set displacement, and why the isotropic version invalidated J4

The isotropic top-up above was built and run, and it produced two fully equilibrated J4 chains that
**cannot be read as J4**. Recording why, because the failure is instructive and it was predicted in
advance by the critique rather than discovered from the output.

The isotropic version topped every shell up to unit per-dof power, adding `sqrt(max(0, 1 - v))`
times a prior draw. At shell 1 the MAP's per-dof power is `v = 0.46-0.53`, so the coefficient is
`a = 0.66-0.69`: a large random-phase injection into *the most constrained modes in the problem*.
Basin identity is carried by exactly those modes. So each chain's start was no longer in the basin
it was labelled with, and any comparison between chains measures the injected phases rather than
the basins. The critique put it exactly right before any of this was run: an isotropic displacement
big enough to reach the typical set needs `pert ~ 1.0`, which is precisely where basin identity had
already been MEASURED to break down.

The output confirms it rather than merely being consistent with it. Both chains equilibrated
(`|drift| < 2 scatter`) and both PASS J3, and their `b` posteriors then disagree with each other far
outside either one's error bar:

| operator | LAD start | RECONMAP start | true | disagreement |
|---|---|---|---|---|
| `b_1` | `0.97418 +/- 0.00651` | `0.98027 +/- 0.00612` | `1.0` | consistent |
| `b_delta` | `0.81634 +/- 0.02324` | `0.77848 +/- 0.03301` | `0.8` | consistent |
| `b_delta2` | `0.16223 +/- 0.02108` | `0.26844 +/- 0.02392` | `0.3` | `3.3 sigma` apart |
| `b_s2` | `0.24871 +/- 0.04374` | `0.71201 +/- 0.02263` | `0.2` | `9.4 sigma` apart |
| `b_lap` | `-0.36720 +/- 0.14701` | `-0.73226 +/- 0.16964` | `0.1` | `1.6 sigma` apart |

(`sd` here is between-sample only, the bug corrected under HEADLINE 0; the totals do not change the
picture -- with the measured `sd_cond` folded in, `b_1` becomes `1.27` and `0.98 sigma`, i.e. FINE
in both chains, while `b_s2` stays at `17.7 sigma` in the RECONMAP arm and `b_delta2` at `6.2` in
the LAD arm.) Two chains whose starts have had their shell-1 phase randomized are not two basins,
so **`b_s2` differing by `9.4 sigma` between them is not a J4 result and is not quoted as one.**

### The replacement, and its three gates

`heft_p3_1_joint_sampler.py`'s `JS_TOPUP=shell` freezes the constrained shells outright and fills
only the prior-dominated ones -- `JS_FREEZE_SHELLS=2` by default, chosen from this document's own
power table rather than tuned. At the TRUTHMAP start:

```
[ 0.0000, 0.0628)  shell 1           v= 0.5269  FROZEN (ndof 33)
[ 0.0628, 0.1257)  shell 2           v= 0.9661  FROZEN (ndof 224)
[ 0.1257, 0.2515)  shell 3           v= 0.8941 -> add 0.3254 ->  0.9908  (ndof 1852)
[ 0.2515, 0.5031)  shell 4           v= 0.2563 -> add 0.8624 ->  0.9870  (ndof 14968)
[ 0.5031, 1.0063)  shell 5           v= 0.0086 -> add 0.9957 ->  1.0006  (ndof 120825)
[ 1.0063, 1.7414)  corners (>k_Nyq)  v= 0.0002 -> add 0.9999 ->  0.9960  (ndof 124242)
```

Shell 2 needing essentially nothing (`v = 0.9661`) is the quantitative statement that freezing it
costs nothing, and shell 1 at `v = 0.53` is what the isotropic version was destroying.

**Two things the gates caught, both of them mine.**

*The corner modes are half the grid and are pure prior.* `kmag` reaches `sqrt(3) k_Nyq` at the cube
corners while `k_edges` stops at `k_Nyq`, and `mask_frac = 0.5189` says only `51.9%` of the rfft
grid lies inside the Nyquist sphere. The operators are sharp-k filtered at `LAM = k_Nyq`, so the
`124,242` real dofs above it are **unconstrained by the likelihood entirely** -- leaving them at the
MAP's shrunken values would make the prior gate unreachable no matter what the resolved shells did.
They get their own bin. The coverage assertion then failed at `262143` vs `262144`: exactly one dof,
the DC mode, which sits BELOW `k_edges[0]` and fell through a bin set keyed on `k_edges` alone. It
now goes in the frozen bin, where it belongs -- it is the field's mean, the most constrained mode
there is. This is the third time in this track that a shell set has silently failed to partition the
dofs, after the dense-log-det test's `2105/4096` faked a `13,727`-nat coupling error.

*The prior-calibration gate's target is NOT `1.000`, and hard-coding it failed a good displacement.*
**RETRACTED -- this entire sub-finding was an artefact of the prior-draw bug documented below, and
the target IS `1.000`.** What follows is kept because the reasoning was the route to finding the
bug, but do not carry the conclusion forward. `project = rfftn(irfftn(.))` is idempotent (measured,
`2.8e-15`) and appeared not to be the identity: on the `kz in {0, Nyq}` planes the rfft
representation is redundant, and the projection replaces each such mode by its average with the
conjugate of its partner, which halves that region's power **for a field not already
Hermitian-consistent there**. That last clause is the whole story -- a VALID prior draw is already
Hermitian-consistent, so the projection does nothing to it. The `1.6%` loss measured below was
`draw_prior_s_hat` producing invalid arrays, not a property of the subspace. With the draw fixed,
the live gate now reads `unprojected truth 0.99719, projected truth 0.99719` -- identical -- and the
reference is `1.00003 +/- 0.00251`. The numbers below are the buggy-draw measurements:

| field | `-2 log_prior / RES^3` |
|---|---|
| `s2x(s_true)` | `1.00218` |
| `project(s2x(s_true))` | `0.98614` |
| 8 projected prior draws | `0.98444 +/- 0.00252` |

The conclusion drawn at the time -- that "the subspace's own typical per-dof prior power is
`0.9844`, not `1.0`" -- **is wrong.** `0.9844` was the power of a PROJECTED INVALID draw, and the
projected subspace's typical power is `1.000`. The standing note originally recorded here ("any
prior-calibration check applied to a sampler field must use the projected reference") is therefore
also withdrawn: with a valid draw there is no difference between the projected and unprojected
reference, as the live gate now shows to five decimals.

What survives, and is the reason this detour was worth anything: **calibrating the gate from draws
rather than from an analytic constant is still the right design** -- not because the analytic
constant was wrong, but because a self-calibrating gate compares like with like and therefore
DISAGREES with the chain when the draws are broken, which is exactly how the bug surfaced. A gate
hard-coded to `1.000` would have passed the fixed draw and passed the buggy chain-vs-analytic
comparison too, and the invalid draw would still be in place.

All three gates pass at the TRUTHMAP start:

| gate | result |
|---|---|
| dof coverage partitions `RES^3` | **PASS** (`262144` vs `262144`, exact) |
| prior power vs projected reference | **PASS** (`0.98293` vs `0.98444 +/- 0.00252`, dev `0.0015` vs tol `0.0083`) |
| shell-1 phase unchanged | **PASS** (`max|dphase| = 4.0e-15` rad, `max|dx| = 8.9e-16`) |

The third gate is the one that matters for J4: shell-1 phase is bit-identical before and after, so
basin identity is preserved by construction *and* verified, rather than assumed.

### Three more defects the gates exposed once the displacement was applied at a DIFFERENT start

The version above passes at a MAP start and **fails at a typical-set start** -- which is exactly
what J5 needs, since each coverage realization begins at its own truth field. Running it there
turned up three distinct bugs, and the first was silently hiding the other two.

*The per-shell power was measured WITHOUT the Hermitian weight, and the `1.0` target was a
factor-of-two coincidence.* The top-up computed `v = sum |x|^2 / ndof` while `ndof = sum wH`: an
unweighted numerator over a weighted denominator. In this normalization the weighted per-dof power
of a typical field is `~2`, not `1`, so the unweighted `v` read `~0.95-0.99` and a hard-coded target
of `1.0` looked right. It was right by accident, and only at starts where the existing power was low
enough that the coefficient `a` came out large regardless. Both are now weighted consistently, and
the per-shell targets are **calibrated from projected prior draws** instead of assumed:
`1.4745, 1.7681, 1.8854, 1.9455, 1.9652, 1.9412` across the six bins -- not one of them `1.0`, and
no two equal, since the projection's effect varies by shell. The added draw is projected too
(`pr = project(s2x(draw(...)))`) so it lives in the subspace the chain inhabits rather than
injecting power the projection then partly removes.

The consequence at a typical-set start is direct: the pre-fix displacement read
`-2 log_prior/RES^3 = 0.99932` against the projected reference `0.98444 +/- 0.00252`, a **`5.9`-sd
overshoot**, and `0.98266 + sum(a^2) = 0.998` accounts for it exactly -- the top-up was "correcting"
a projection artefact. Post-fix it reads `0.98458`, deviation `0.00014` against tolerance `0.00829`,
and `-lnP` after displacement lands at `2.6064e5` against a typical scale of `2.611e5` (pre-fix:
`2.6378e5`).

*The shell-1 phase gate reported a bit-identical field as a FAIL.* It read
`max|dphase| = 6.283e+00` rad -- exactly `2 pi` -- with `max|dx| = 1.332e-15`. `onp.angle` returns
`(-pi, pi]`, so two numerically identical complex numbers near `+/-pi` differ by `2 pi` in raw
angle. Fixed by wrapping (`angle(new * conj(old))` is wrapped by construction); now reads
`2.2e-15` rad.

### A single-point step-size pilot cannot serve a chain that moves

Two separate failures, both measured rather than anticipated.

The first J4 relaunch's TRUTHMAP arm sat at acceptance `0.04` with `(c1,c2)` frozen for hundreds of
iterations while its siblings ran at `0.96-0.97`. The cause was the pilot: its acceptance walk was
**non-monotonic** -- `1.00, 0.80, 0.60, 1.00, 1.00, 0.60, 0.00` -- and the ladder, which doubles
while acceptance clears `0.5`, walked through the dip and chose `eps = 0.256`, eight times what both
siblings chose from the same seed. With `n = 5` pilot samples the outcomes are quantized to
`{0, .2, .4, .6, .8, 1}` and a TRUE acceptance of `0.35` still passes `>= 3/5` about `24%` of the
time, so this is expected to happen rather than bad luck. Fixed with `n = 20` plus a **confirmation
re-measure** on a fresh key stream, which then caught a real fluke in flight: the RECONMAP arm's
walk chose `0.256`, the confirmation read `0.45`, and it stepped down to `0.128` (confirmed `0.90`).

That was still not enough, because **a pilot only ever probes the start.** These chains begin at a
displaced start near `-lnP = 2.66e5` and descend toward the typical set at `~2.61e5`, and the
curvature changes on the way down. The three arms went from `0.57/0.71/0.90` acceptance at the start
to `0.03/0.29/0.36` by iteration `480`, the worst effectively frozen. So the sampler now adapts
`log eps` by multiplicative Robbins-Monro toward a target acceptance during burn-in and **freezes it
at `it == burn`** -- valid because burn samples are discarded and the kept phase runs at one fixed
step, so detailed balance holds for exactly the samples the posterior is computed from. The trace
confirms the pilot's choice was ~3x too large:

```
[adapt] it=  19 recent acc=0.55 -> eps=2.3778e-01
[adapt] it=  39 recent acc=0.05 -> eps=1.7363e-01
[adapt] it=  59 recent acc=0.35 -> eps=1.4701e-01
[adapt] it=  99 recent acc=0.20 -> eps=9.9254e-02
[adapt] it= 139 recent acc=0.65 -> eps=9.2808e-02
```

All three arms settle at `eps ~ 0.082-0.086` with kept-phase acceptance `0.65-0.69` against the
`0.70` target. Reported acceptance is now split into all-iterations and kept-phase, the latter being
the one that means anything.

This is the same class of defect as the pilot tie-breaking bug recorded in `CLAUDE.md` for
`abacus_joint_bias_inference.py`, inverted: that one degenerated to the smallest step in the
ladder, this one to a step far too large. **The general lesson: a step size validated at one point
of a posterior is not validated for a chain that travels, and no amount of care in a
single-point pilot substitutes for adaptation.**

## Standing rules and lessons this session promotes

**Standing rule: an `n sigma` quoted at a field with suppressed power is not comparable across
fields -- quote the value AND the operator's own variance alongside it, or the sigma means nothing.**
At the ladder MAP, per-dof power above `k ~ 0.3` is `0.0003` against the truth's `1.0`, so an
operator built from those scales (`O_lap ∝ k^2 delta`) has a tiny variance there and its error bar
shrinks with it: the same absolute value error reads as far more sigma than it would at the truth
field. Two consequences, in opposite directions. It means Item 2's profiled `50-113 sigma` were
themselves **understated** as a description of parameter error -- the error bars they were divided
by were computed at a power-suppressed field. And it means the marginalized table's sigmas ARE
comparable to each other, because they are all measured where no shell is suppressed. Every table
in this document from here on carries the operator variance next to the sigma.

**Lesson: a single-field intervention test bounds what marginalization will fix from BELOW, not
from above.** The revised-order item-1 discriminator corrected the power of ONE field and asked
which parameters moved: `b_lap` moved (`28.3 -> 1.03`), `b_delta2` did not (`-0.432 -> -0.414`).
The conclusion drawn was that `b_delta2` is phase-driven and would therefore survive marginalization
-- and the prediction's mechanism was right while its magnitude was far too pessimistic
(`b_delta2` came back at `2.89 sigma`, not the predicted near-total failure). The reason is
structural, not a mis-measurement: fixing one field's power tells you what that field's power was
costing, whereas marginalizing averages over many phase realizations as well, and the averaging
recovers phase-driven error that no single field can exhibit. So a single-field intervention is a
valid LOWER bound on the benefit and gives no upper bound at all. This is the fourth time in this
track that a single-field diagnostic has under-predicted an ensemble result.

**Lesson: the law of total variance is not optional when the nuisance is marginalized
conditionally.** Any scheme that integrates a parameter block analytically at each sample of an
outer block reports `E[b|x]` per sample, and the marginal variance is then `Var[E[b|x]] +
E[Var[b|x]]`. Quoting the first term alone is not a small correction: for `b_1` it was `98%` of the
variance, turning `1.09 sigma` into `4.36 sigma` and producing a spurious systematic that then
survived a round of interpretation. The tell was available and was missed: the "systematic" agreed
to `0.06%` with a measurement made on the SAME noise realization, which is what consistency looks
like, not what a systematic looks like.

**Lesson: prior-calibration gates must be evaluated on the subspace the sampler actually inhabits.**
`project = rfftn(irfftn(.))` is idempotent but not the identity, and it removes `1.6%` of the
whitened prior's power by forcing the imaginary parts to zero on the `kz in {0, Nyq}` planes.
`-2 log_prior / RES^3` therefore reads `1.002` on the unprojected field and `0.984` on the projected
one, and a gate hard-coded to `1.000` failed a displacement that was in fact `0.65 sd` from correct.
Calibrate such a gate from projected draws rather than from the analytic target.

**Standing rule: pooling recentres only when the arms STRADDLE the truth.** The law of total
variance repairs an interval WIDTH whenever the arms disagree, and that is unconditional -- but it
does nothing to the CENTRE except average it. If every arm is biased the same way, the between-arm
variance never sees the bias, the pooled width still comes out near `1`, and the pooled mean
inherits the common bias in full. Measured: the `t,r` and `t,m` pools recover all five parameters
within `2 sigma` in `0.90` and `0.87` of realizations, while the `r,m` pool -- the only one of the
three that does not contain an arm needing the truth -- manages `0.20` with pooled means `12-14 se`
from zero. **A pooled result must therefore be reported with its per-arm bias signs, not just its
width**, or a scheme that only works because one arm is unbiased will read as a general fix.

**Standing rule: label every multi-arm estimator DEPLOYABLE or DIAGNOSTIC, in the output itself.**
An arm started at the truth field is not available on real data, so any combination containing it
bounds what a pipeline could achieve rather than being one. This distinction was clear when the
`k=2` pooled block was written and was still lost a few paragraphs later, where the `0.90` was
offered as evidence that basin marginalization works. `heft_p3_1_pool_arms.py` now prints
`DEPLOYABLE -- a real estimator` or `a DIAGNOSTIC only (one arm needs the answer)` on every run, so
the distinction cannot be dropped between measuring and quoting.

**Lesson: coherent failure across independent-looking methods is evidence of a shared cause, not
of three separate problems.** Three starts failed -- truth-field, reconstruction, reconstruction+MAP
-- and the temptation each time was to treat the next one as a fresh attempt. They fail on the SAME
three parameters (`b_delta2`, `b_s2`, `b_lap`), with the SAME sign, and the two data-derived ones
fail together in the pool for exactly that reason. The shared cause was measurable upstream the
whole time and was not looked at until the third failure: `r[modew] = 0.025-0.038` for both
data-derived starts, i.e. neither carries mode-weighted low-`k` phase information. **When method
`n+1` fails the same way as methods `1..n`, measure what they have in common before building
method `n+2`.**

**Two implementation results worth keeping.** `jax.value_and_grad(U, argnums=(0, 1, 2))` returns all
three blocks' gradients from one backward pass; the first version called `grad(argnums=0)` and
`grad(argnums=(1,2))` separately and ran the whole forward model twice per leapfrog step, so this is
a clean `2x` (200 samples, `241s -> 108s`). And the `(c1, c2)` mass block is `92-94%` correlated
off-diagonal (`|H01|/sqrt(|H00 H11|) = 0.9242`), so the diagonal guess a two-parameter block invites
would have been badly wrong -- measuring the `2x2` explicitly was worth it. Its eigenvalues at the
reference field are `(271.3, 7592.7)`, a condition number of `28`, and it is INDEFINITE at a
typical-set field (`(-117.4, +284.1)`), which is why the mass matrix uses SoftAbs at the reference
field rather than a spectrum shift -- a shift drove the smallest eigenvalue to `~1e-8`, made
`Mc_inv ~ 1e8`, and rejected every proposal at every step size down to `3.1e-5`.

## J4 -- FAIL, and the failure is the most useful result in this section: one basin is RIGHT

Three chains, three different basins, the same data and the same noise realization, each started at
its basin's field and displaced into the typical set by the shell-selective displacement (so
shell-1 phase is bit-identical to its start and basin identity is verified, not assumed). All three
equilibrated, all three PASS J3, kept-phase acceptance `0.72-0.75`.

| operator | true | LAD (basin probe cs25) | TRUTHMAP | RECONMAP |
|---|---|---|---|---|
| `b_1` | `+1.000` | `+0.97593 +/- 0.02023` | `+0.97444 +/- 0.02038` | `+0.97877 +/- 0.02037` |
| `b_delta` | `+0.800` | `+0.78809 +/- 0.03193` | `+0.77638 +/- 0.03301` | `+0.85757 +/- 0.03713` |
| `b_delta2` | `+0.300` | `+0.15124 +/- 0.02342` | `+0.11639 +/- 0.01967` | `+0.25977 +/- 0.02848` |
| `b_s2` | `+0.200` | `+0.07177 +/- 0.06887` | `-0.12933 +/- 0.05576` | `+0.24018 +/- 0.09954` |
| `b_lap` | `+0.100` | `-0.67451 +/- 0.37861` | `-0.44487 +/- 0.40305` | `+0.15935 +/- 0.44745` |

**J4 FAILS on its own criterion.** The worst pairwise separation of the quoted intervals is
`4.14 sigma` (`b_delta2`, TRUTHMAP vs RECONMAP), with `b_s2` at `3.24 sigma`, against a gate of
`3.0`. And that test is *conservative* -- all three chains share one data realization, so their
conditional variances are a common constant rather than independent, and including that common part
in the denominator of a DIFFERENCE inflates it. The real disagreement is larger than `4.14`.

**What is NOT measured here, and why.** The comparison script implements a second, sharper
statistic -- the difference in means against each chain's Monte-Carlo standard error
`sd_betw/sqrt(n_eff)`, with `n_eff` from the measured integrated autocorrelation time -- which is
the proper test of whether two chains sample the same distribution at all. It could not be
evaluated for these runs: the three arms deliberately share one truth seed AND one noise seed
(differing only in start file), so before `JS_TAG` existed they raced on a single set of `.npy`
outputs and only the last writer survived. The per-arm LOGS were unaffected, which is why criterion
(a) is sound, but the per-arm `b` traces needed for `n_eff` are gone. `JS_TAG` fixes this for future
runs; re-running the three arms to recover criterion (b) was not worth preempting J5's `N=30`
coverage study for, since criterion (a) already returns a FAIL and criterion (b) can only make the
disagreement look larger, not smaller. Recorded as a known gap rather than quietly omitted.

**But the arms are not equally wrong, and that is the finding.** Distance from the truth, in units
of each arm's own full marginal:

| operator | LAD | TRUTHMAP | **RECONMAP** |
|---|---|---|---|
| `b_1` | `1.19` | `1.25` | `1.04` |
| `b_delta` | `0.37` | `0.72` | `1.55` |
| `b_delta2` | `6.35` | `9.33` | **`1.41`** |
| `b_s2` | `1.86` | `5.91` | **`0.40`** |
| `b_lap` | `2.05` | `1.35` | **`0.13`** |
| **worst** | `6.35` | `9.33` | **`1.55`** |

**The reconstruction-initialized basin gives every one of the five parameters within `1.55 sigma`.**
That is a good posterior by any standard, and it is the deliverable this track was after. The other
two basins are `6.4` and `9.3 sigma` off, and both fail on the same operator (`b_delta2`).

Three things follow, and the third is the uncomfortable one.

*The reconstruction initializer's value is now established on PARAMETERS, which is the quantity
that ships -- and NOT because its field is closer to the truth.* It was already settled that a
Wiener-filter-based 2LPT reconstruction start beats the alternatives `5/5` at three resolutions and
two seeds, measured on FIELD phase. It was tempting to read J4 as the same result measured on
parameters. **That reading is wrong, and the arms' own phase table refutes it:**

| shell | LAD | TRUTHMAP | RECONMAP |
|---|---|---|---|
| 1 | `0.7738` | **`0.7866`** | `0.7538` |
| 2 | `0.9343` | **`0.9351`** | `0.9287` |
| 3 | `0.7228` | **`0.7328`** | `0.7084` |
| 4 | `0.2357` | **`0.2426`** | `0.2313` |
| 5 | `0.0110` | **`0.0111`** | `0.0101` |
| **worst parameter** | `6.35 sigma` | `9.33 sigma` | **`1.55 sigma`** |

RECONMAP has the **lowest** `cos(dphi)` in every single shell and the **best** parameters;
TRUTHMAP has the highest in every shell and the worst parameters. The ordering is perfectly
anti-correlated, `5/5` shells, across all three arms. So this is the fifth instance of this track's
recurring lesson and its sharpest form yet: field proximity does not merely fail to predict
parameter accuracy here, it is ANTI-ordered with it.

Two cautions on how hard to push that. The phase differences between arms are small in absolute
terms (`~4%` in shell 1, `~9%` in shell 5) while the parameter differences are a factor of `6`, so
the honest reading is that **the arms' fields are nearly indistinguishable in shell-averaged phase
and that statistic therefore cannot explain the parameter spread in either direction** -- the
anti-ordering is real but its magnitude is too small to be the mechanism. And with three arms, a
perfect ordering in one shell is a `1/6` coincidence; the five shells are correlated, so `5/5` is
not five independent confirmations.

What the parameters actually depend on is the DEPOSITED OPERATORS, and `O_delta2` and `O_s2` are
quadratic in the field -- they are sensitive to higher-order phase structure that a shell-averaged
`cos(dphi)` does not see at all. That is consistent with the mechanism split established earlier by
intervention (`b_delta2` is phase-driven, `b_lap` power-driven) and it sharpens it: `b_delta2` is
driven by phase structure the per-shell phase diagnostic cannot measure. **Which means the
reconstruction's advantage here is not yet explained, and should not be reported as though the
field-phase result explains it.**

*The MAP reached by descending from the TRUTH field is the WORST basin of the three (`9.33 sigma`).*
This is HEADLINE 1 restated in its sharpest form: it is not merely that the MAP is a biased
estimator of the field, it is that even *starting from the true field* and descending, you land in a
basin whose marginalized parameters are the worst of those tested. Starting at the truth buys
nothing if you then minimize.

*Marginalization removes Neyman-Scott but does NOT remove basin sensitivity, and the two were being
conflated.* HEADLINE 0 stands exactly as measured -- profiling gives `50-113 sigma`, marginalizing
gives `1-9 sigma`, and in the right basin `<= 1.55 sigma`. What J4 adds is that the residual spread
is not noise: `b_delta2` moves by `4.1 sigma` and `b_s2` by `3.2 sigma` purely as a function of
which basin the chain occupies. So the pipeline needs a basin-selection step that is *verified*, not
assumed, and the recon initializer is the current candidate. The `k_max` ladder is NOT confirmed as
that mechanism by this test -- the ladder/basin-probe arm is `6.35 sigma` off, worse than the recon
arm on every problem operator -- though the arm here starts from a saved basin probe rather than a
full ladder run, so this bounds the ladder's performance rather than measuring it.

### An independent confirmation from J5's first realization

J5's realizations start at their OWN truth field (displaced), which is a fourth start condition, and
the first completed one (truth seed 23) recovers `b_delta2 = +0.29747` against a true `0.300`, pull
`-0.12`. That is the operator that fails at `6.4-9.3 sigma` in the LAD and TRUTHMAP basins. A chain
that genuinely sits at the truth's own typical set therefore has no `b_delta2` problem at all --
which is direct evidence that the J4 arms' failure is basin occupancy and not a defect in the
forward model, the marginalization, or the operator itself.

That realization also shows the variance decomposition doing real work, and it splits along exactly
the power/phase line established earlier: `b_1` is noise-dominated (`sd_betw = 0.00606`,
`sd_cond = 0.01946`, so `91%` conditional) while `b_lap` is field-dominated (`sd_betw = 0.28088`,
`sd_cond = 0.07578`, so `93%` between-sample). The two operators whose mechanisms were separated by
intervention are separated again, for free, by the variance split -- and a between-only error bar
would have been wrong by `3.2x` on `b_1` and nearly right on `b_lap`.

### Gate status

| gate | status |
|---|---|
| J0 -- ladder-basin profiling reported | **PASS** |
| J1 -- analytic `b` marginal reduces to the profile | **PASS** (`0.000e0`) |
| J2 -- marginalized `b` contains the truth at the true field | **PASS** (worst `2.00 sigma`) |
| J3 -- `(c1,c2)` posterior contains `(0,0)`, interior | **PASS** (all three J4 arms) |
| B2g / B3g | **PASS** |
| **J4 -- parameter agreement across basins** | **FAIL** (`4.14 sigma`; RECONMAP alone is `<= 1.55`) |
| J5 -- coverage, `N = 30` realizations | **running** (4-way GPU-parallel, ~19 min/realization) |

*(The table above is the status as of the J4 write-up and is SUPERSEDED -- J5 and J6 have both
since completed and both FAIL, and the mock they ran against was corrected in between. The current
table is at the end of the J5 section; do not read this one as live.)*

The honest summary of the track at this point: **the estimator question is settled (marginalize,
don't profile) and the error bars are now correct and verified calibrated; the open question is
basin selection, which J4 has just shown is worth up to `4 sigma` and is not solved by
marginalization.**

## What J4's failure calls for next: the reconstruction AS the basin-selection step

J4 relocated the open problem. The estimator question is closed (marginalize, don't profile) and the
error bars are now correct and verified calibrated, but which basin the chain occupies is worth up
to `4.14 sigma` and marginalization does not fix it. J4 also named the candidate answer: the
reconstruction-initialized basin is the only one of three whose parameters all land within
`1.55 sigma`.

So the pipeline that J4's own numbers imply is: **reconstruct, displace to the typical set, sample,
marginalize** -- with no MAP descent anywhere in it. That last clause matters and is not
cosmetic: the arm that descends to a MAP *from the true field* is the worst basin tested
(`9.33 sigma`), so a MAP step is not a neutral convenience for finding a basin, it is actively
harmful. J4 tested reconstruction-then-MAP; what should be tested is reconstruction alone.

`JS_START_MODE=recon` is built for this. It constructs the start directly from the reconstruction
(`build_wf_start` -> Wiener-filtered field -> Zel'dovich displacement -> `deposit_undisplaced`),
then applies the same shell-selective displacement, and it does NOT re-scan the reconstruction's
hyperparameters: it uses `WFFULL R=12.5 a=0.6`, the arm the phase scan already selected **at this
exact configuration** (`RES=64`, `BOXSIZE=200`, `n_bar=3e-4`, per-voxel SNR `0.129`), where it beat
the Wiener filter in `5/5` shells. Reusing a different configuration's winner would repeat this
track's own recurring mistake: the noiseless scan's winner is `R=6.25`, and the raw-data-sourced
arms collapse outright at this noise level, so the choice is regime-specific and not transferable.

One construction detail that is load-bearing rather than incidental. A reconstruction supplies
**phase**, not amplitude -- its score is explicitly phase-based and invariant under any positive
rescaling -- so its power in the frozen shells is arbitrary. Freezing it as-is would start the
chain off the typical set in precisely the shells that carry basin identity, and the prior gate
would (correctly) fail. So the frozen shells are **rescaled** to the calibrated per-shell target
rather than left alone or randomized: a pure positive rescale fixes the power while leaving every
phase bit-identical. The shell-1 gate then still verifies the phase claim exactly, because
`angle(new * conj(old))` is invariant under a positive rescale -- only the `max|dx|` half of that
gate is relaxed, and only when the rescale is deliberate.

### The smoke test earned its keep: a real bug in the displacement coefficient

Running the recon start at `RES=16` on CPU (while J5 occupied the GPUs) failed the prior gate at
`1.58194` against a reference of `0.92699 +/- 0.01833`, with **every filled shell overshooting** --
shell 3 landing at `2.7844` against a target of `1.7285`. The cause is a real error in the
displacement coefficient, not in the recon start:

    a = sqrt(v_ref - v)          # assumes the prior draw has UNIT per-dof power
    a = sqrt((v_ref - v)/v_pr)   # correct: v_pr is the draw's OWN measured power

`pr` is a *projected prior draw*, so its per-dof power in this normalization is `v_pr ~ v_ref ~ 1.75`,
not `1`. The first form therefore adds `a^2 v_pr = (v_ref - v) v_ref`, overshooting by a factor of
`v_ref`. The arithmetic closes exactly: at `v = 0.1314`, `v + (v_ref - v) v_ref = 2.891` against
`2.7844` measured (the residual being the cross-term, which averages to zero). `v_pr` is now
measured per shell, so the correction assumes nothing. Post-fix every shell lands within `~0.06` of
its target and the gate reads `0.95125`, deviation `0.02425` against tolerance `0.06629`.

**Why this was invisible until a different start was tried, and what it does and does not
invalidate.** The error is proportional to `a^2 = (v_ref - v)/v_pr`, so it vanishes as `v -> v_ref`
-- and at a truth-field start `v` is already `~v_ref`, making `a ~ 0.12` and the overshoot
second-order. Checked rather than assumed:

* **J4's arms are unaffected and stand.** They ran the earlier form (unweighted `v`, hard target
  `1.0`, unprojected `pr`), in which two separate errors nearly cancel -- the added power comes out
  `(1 - v) x 0.98` in the unweighted measure, i.e. `~0.98`, which is right. Their prior gate passed
  at `0.98293` vs `0.98444`, and the gate is the operative check, not the derivation.
* **J5's in-flight realizations are unaffected.** They start at their own truth field, and the
  measured prior-gate deviation on the first completed realization is `0.017x tolerance`. The J5
  aggregator now greps every realization's own log for all three start gates and reports any
  failure separately rather than averaging it in -- the same discipline already applied to
  equilibration.

A hardcoded `1.3e5` in the "typical scale" reference printed next to `-lnP` was also fixed: it is
the `RES=64` likelihood floor and was simply wrong at any other resolution, which is exactly the
kind of wrong number that misleads a later reader when it sits beside a real one. It now prints
`d/2` and `-lnP` at the true field.

### The J6 aggregator is validated against both a positive and a null control

A test that has only ever been run on real data of unknown answer is not a test yet, so the J6
aggregator was checked on synthetic summaries with a KNOWN answer, in both directions -- a positive
control (does it find an effect that is really there?) and a null control (does it stay quiet when
there is none?). Running only the first would leave the failure mode that matters unmeasured.

*Positive control*: ten paired realizations with a deliberate `+1.2 sigma` shift injected on
`O_delta2` alone. Recovered at `+1.643` and `6.31` standard errors, with the other four parameters
at `d/se = 1.30, 0.22, -0.01, 0.51` -- consistent with zero. The per-realization table correctly
shows `O_delta2` dominating the recon arm's worst parameter in `6/10` realizations, and the
`2 sigma` recovery fractions separate (`0.50` recon vs `0.90` truth).

*Null control*: ten genuinely paired realizations -- both arms sharing the realization's own common
component, as the real J6 does -- with no injected shift. Worst paired shift `0.055`, all five
`d/se` within `+/-1.3`, verdict "matches".

The two controls also **quantify why the pairing is worth the arrangement**: `se(d)` is `0.02-0.04`
in the genuinely-paired null and `0.25-0.54` in the positive control's independently-drawn arms, a
roughly `10x` difference in sensitivity. So the real J6, where the same truth field and the same
noise realization are used for both arms, will be considerably sharper than an unpaired comparison
of two independent seed sets -- which, given that per-realization pull scatter is `~1` and the
effect being looked for is comparable, is the difference between a measurement and noise.

### J6 now answers three questions, two of them added because J5's partial read changed the stakes

When J6 was designed it asked one thing: does the reconstruction find the good basin reliably?
J5's under-coverage signal makes two more questions live, and both are answerable from the same
runs at zero extra compute.

*Is either start correctly calibrated?* Per-arm pull mean and width across realizations. A width
near `1` means that start's error bars are honest. If BOTH arms come back wide, the under-coverage
is a property of single-basin sampling regardless of where it begins -- which would point at basin
MARGINALIZATION rather than basin SELECTION as the necessary fix.

*Does pooling repair coverage?* Every paired realization already has two chains from two different
starts, which is exactly the pooling ingredient, so the `k=2` version of the law-of-total-variance
fix can be evaluated across ALL paired realizations rather than on the single realization J4's
three arms provided. **Scope, stated plainly: pooling the recon arm with the TRUTH arm is a
diagnostic of whether pooling repairs coverage, not a deployable estimator** -- one of the two arms
needs the answer. A deployable version pools `k` chains from `k` data-derived starts; this bounds
what that would give and tests the mechanism, without standing in for it.

Both additions are validated on controls with known answers, in both directions:

| control | construction | single-arm width | pooled width | between-share |
|---|---|---|---|---|
| null | paired arms, no basin offset | `1.005` | `1.036` | `0.00-0.01` |
| positive | per-arm basin offset, sd `1.5 sigma` | `1.48-1.80` (predicted `1.80`) | `0.73-1.15` | `0.44-0.53` |

The null correctly leaves the width alone (nothing to repair); the positive correctly recovers the
constructed under-coverage and pulls it back toward `1`. The between-share reading `0.44-0.53`
against a nominal `0.69` is the expected Jensen skew of a `1`-dof estimate inside a nonlinear ratio,
not an error -- and it is the same reason a pooled width slightly BELOW `1` is expected with `k=2`,
which the output says explicitly so the third digit is not over-read.

Status: built, gated, verified structurally at `RES=16`, aggregator validated on four controls
(two for the paired-difference test, two for the pooling test). **Not yet run at the production
configuration, so nothing is claimed for it.** The test it enables, once J5 frees the hardware, is
the one that would actually license the pipeline: N realizations, each with a fresh truth and fresh
noise, started from the reconstruction alone, asking whether the good basin is found *reliably*
rather than once. J4 established that a good basin exists and that the reconstruction reached it on
one realization; that is not the same claim.

## J5 in progress: an under-coverage signal that is J4's basin failure seen a second way

**`N = 9` of 30 at the time of writing, which is below this test's own verdict threshold of 20, so
none of the following is a J5 verdict.** It is recorded because the pattern is already coherent and
it changes what the finished study is expected to say.

| operator | `b` scatter | mean `sd_tot` | pull mean | pull sd | **betw-only pull sd** |
|---|---|---|---|---|---|
| `b_1` | `0.02908` | `0.02027` | `+0.305` | `1.516` | **`5.188`** |
| `b_delta` | `0.04970` | `0.03212` | `-0.611` | `1.654` | `2.122` |
| `b_delta2` | `0.02965` | `0.02406` | `-0.417` | `1.338` | `1.420` |
| `b_s2` | `0.04308` | `0.05799` | `-0.639` | `0.938` | `1.043` |
| `b_lap` | `0.55722` | `0.27149` | `+0.688` | `2.286` | `2.431` |

All nine realizations equilibrated, all nine pass J3, all nine pass the three start gates
(worst prior-gate deviation `0.895x` tolerance), acceptance `0.62-0.73`.

**The law-of-total-variance fix is confirmed independently, with the field sampled.** `b_1`'s
between-only pull width is `5.188` against `1.516` on the full marginal -- a `3.4x` difference,
measured across nine independent realizations rather than derived from the algebra. Whatever else
this table says, quoting `bs.std()` alone would have been wrong by that factor.

**Four of five widths exceed `1`, and that is NOT what the fixed-truth test found.** At `N=500`
with `s_true` held fixed the widths were `0.995-1.005`; here, with the truth field varying too,
they are `1.34-2.29` (`se(width) = 0.236` at `N=9`, so `b_lap`'s `2.286` is `5.4 sigma` above `1`
and `b_delta`'s `1.654` is `2.8 sigma`). The two results are not in conflict -- they are measuring
different things, and the difference localizes the problem:

* Holding the field at the truth and varying only the noise tests whether `cov_post` correctly
  describes the NOISE-induced variance. It does, exactly.
* Letting the field vary tests whether the chain's `Var[E[b|x]]` correctly describes the
  FIELD-induced variance. It does not -- it is too small.

**A chain that under-estimates its own field-induced spread is qualitatively what J4 measured
directly** -- three chains from three basins on identical data disagreeing by up to `4.14 sigma`
means the field posterior contains structure an individual chain never visits, so the within-chain
between-sample scatter cannot see it.

**I wrote here, before testing it, that "J4 and this J5 signal are one finding measured two ways".
That is too strong and the quantitative test refutes it.** If a single chain's only missing variance
component were J4's between-basin spread, the pull width would be `1/sqrt(1 - f)` with `f` the
between-basin share of the pooled variance. Checked against the measurement:

| operator | `f` (from J4) | predicted width | J5 measured | agrees? |
|---|---|---|---|---|
| `b_1` | `0.01` | `1.01` | `1.516` | no |
| `b_delta` | `0.62` | `1.62` | `1.654` | **yes** |
| `b_delta2` | `0.91` | `3.33` | `1.338` | no |
| `b_s2` | `0.85` | `2.58` | `0.938` | no |
| `b_lap` | `0.52` | `1.44` | `2.286` | no |

One of five, allowing `2 se(width)`. The mechanism is qualitatively right -- a single chain does
omit a real variance component, and the direction of the error is correct in four of five cases --
but the arithmetic does not close, and the reasons are structural rather than statistical noise
alone. The dominant one: **J4's three arms and J5's realizations sample DIFFERENT basin
populations.** J5's chains each start in their own realization's truth basin, so the variance they
omit is the offset between that basin's conditional mean and the full posterior mean -- not the
spread among LAD, TRUTHMAP and RECONMAP, which are three particular starting points chosen for J4
and not a sample from the posterior's basin measure at all. Secondary reasons: `f` is built from a
`3`-basin variance (`2` dof, so its own `90%` interval spans roughly `0.3x` to `8x`), and `N=9`
gives `se(width) = 0.236`.

So the defensible statement is the weaker one: **the marginalized estimate is unbiased but a
single-basin chain's error bar is too small, and J4 shows basin identity is a real and unmarginalized
nuisance -- without the two being the same measurement.** `b_lap` being both the most field-driven
parameter (`~93%` between-sample at a typical realization) and the most under-covered (`2.286`) is
suggestive of the mechanism, but `b_s2` runs the other way, so it is not a mechanism claim.

### Pooling across basins fixes the coverage, and needs no basin identification

If the basin index is an unmarginalized nuisance, the honest thing is to marginalize it too -- by
the same law of total variance, one level up from the `b` block:

    Var[b] = E_basin[Var[b|basin]] + Var_basin[E[b|basin]]

Applied to J4's three arms (same data, same noise, three basins), free from already-completed runs:

| operator | pooled mean | `sd_within` | `sd_between-basin` | `sd_pooled` | true | **n sigma pooled** | best single arm | worst |
|---|---|---|---|---|---|---|---|---|
| `b_1` | `+0.97638` | `0.02033` | `0.00220` | `0.02045` | `1.0` | `1.16` | `1.04` | `1.25` |
| `b_delta` | `+0.80735` | `0.03410` | `0.04389` | `0.05558` | `0.8` | `0.13` | `0.37` | `1.55` |
| `b_delta2` | `+0.17580` | `0.02413` | `0.07478` | `0.07857` | `0.3` | `1.58` | `1.41` | `9.33` |
| `b_s2` | `+0.06087` | `0.07694` | `0.18500` | `0.20036` | `0.2` | `0.69` | `0.40` | `5.91` |
| `b_lap` | `-0.32001` | `0.41069` | `0.43072` | `0.59514` | `0.1` | `0.71` | `0.13` | `2.05` |

**Worst parameter pooled: `1.58 sigma`** -- matching the best single arm's `1.55` while requiring no
knowledge of which basin is correct, against `9.33` for the worst arm. That last clause is the whole
point: "use the RECONMAP arm" only works if you already know the recon basin is the good one, which
on real data you do not. Pooling is agnostic. For the three problem operators, `52-91%` of the
pooled variance is between-basin, which is a direct measurement of how much a single chain omits.

**Two honest limitations.** Pooling inflates the error bar; it does not RECENTER the estimate, so a
parameter whose basin means all sit on the same side of the truth stays biased and merely acquires
a bar wide enough to cover it -- `b_delta2` is exactly this case (all three basins low: `0.116`,
`0.151`, `0.260` against `0.300`), covered at `1.58 sigma` only because the bar grew to `0.0786`.
That is honest coverage at poor precision, not a recovered parameter. And the between-basin term
here rests on `3` basins, i.e. `2` dof, so `sd_pooled` is itself badly determined; a deployable
version needs more basins per realization, which is a real cost (`k` chains rather than one) and is
the natural thing to price next.

What this means for the deliverable, stated now so the finished J5 is read correctly: if the
pattern survives to `N=30`, **the marginalized posterior is unbiased but a single-basin chain's
error bars are too small**, and there are now two candidate fixes rather than one -- basin
SELECTION (J6: does the reconstruction find the good basin reliably?) or basin MARGINALIZATION
(pool `k` chains per realization, measured above to reach `1.58 sigma` with no basin knowledge
required). The second is more robust and more expensive; the first is cheap and, if J6 comes back
positive, sufficient. Neither would be a reason to distrust the marginalization itself, which the
`N=500` fixed-truth test calibrates to `0.5%`.

## A correctness gate on the sampler itself, which this track had never run

Every fix made to the joint sampler in this document is PERIPHERAL to its core: the mass matrix's
reference point, the step-size pilot and its adaptation, the start point, the displacement
coefficient, the reported error bar. None of them would catch an error in the leapfrog integrator,
the complex-gradient convention (`jax.grad` returns the CONJUGATE Wirtinger derivative, so descent
is `-conj(g)` and a missing conjugation is a silent, plausible-looking bug), the
`rfftn(irfftn(.))` projection, the mass-matrix application, or the accept/reject. **A sampler can be
wrong in any of those ways and still produce chains that equilibrate, pass a drift test, and report
sensible-looking posteriors** -- which is precisely the position this track has been in, and it is
worth stating plainly that the machinery underneath every sampled number here had not been
validated against anything with a known answer.

`JS_PRIOR_ONLY=1` drops `log_Z_b` from the target, leaving

    p(x, c1, c2)  ~  exp(lpw(x)) * N(c1; 0, sigma_c^2) * N(c2; 0, sigma_c^2)

which is known in closed form, while every other line of the sampler runs exactly as in production.
So this validates the REAL code path rather than a reimplementation. `heft_p3_1_sampler_prior_gate.py`
makes three checks in increasing sharpness: the `(c1,c2)` marginals against `N(0, sigma_c^2)` and
their mutual independence; the total field prior power against independent projected prior draws;
and the **per-shell** per-dof power, shell by shell. The third is the sharp one, because a
mis-scaled mass matrix or a gradient-convention error confined to part of `k`-space can land the
TOTAL power correctly while distributing it wrongly across scales -- and the production field mass
is explicitly `k`-dependent, so a `k`-dependent error is simultaneously the most likely failure and
the one a scalar diagnostic cannot see.

Two immediate confirmations arrived before the gate itself ran, both free:

* `H_c`, the finite-difference nuisance Hessian, comes back as eigenvalues `[1.0, 1.0]` with
  off-diagonal correlation `0.0000` -- exactly `1/sigma_c^2 * I`, the analytic answer for
  `-log N(0,1)`. The finite-difference machinery that measures the `(c1,c2)` mass block in
  production is therefore correct, which had been assumed rather than checked.
* `-lnP` at the truth-field start is `1.292551e5` against `RES^3/2 = 131072`, a ratio of `0.9861` --
  matching the independently measured projected-truth per-dof prior power to four digits, which
  cross-validates the projection finding from a completely different direction.

**A weakness in the first version of this gate, caught before trusting it.** Starting the chain at
the truth field starts it AT the target, since the truth field is itself a prior draw. A sampler bug
that simply FROZE the field would then pass the power checks trivially. "Preserves the target" and
"converges to the target" are different claims and only the second is worth having, so a second arm
starts from a deliberately wrong field -- `0.5x` amplitude, i.e. per-dof prior power `0.2465`
against the correct `0.9844`, four times too low -- and must climb back. That is the arm that
actually tests convergence.

What this gate does NOT do, stated so it is not over-read: the likelihood is switched off, so it
says nothing about `log_Z_b` -- the analytic `b` marginalization, which has its own gates J1 (exact
reduction to the profile) and the `N=500` fixed-truth calibration. What it rules out is an error in
the sampling machinery shared by every sampled result in this document.

## A bug in the prior draw: the mock's truth field was not a draw from the inference prior

The sampler correctness gate returned **FAIL** on its field checks -- chain total prior power
`1.000082` against a projected-prior reference of `0.983997`, `z = +24.3`, and per-shell `z` up to
`+10.3`. Chasing it found the failure was in the REFERENCE, and behind that a genuine bug in
`heft_prior.draw_prior_s_hat` that has been in every experiment in this track.

### The bug

`draw_prior_s_hat` built `x_hat = re + 1j*im` entry by entry and then applied

    im = onp.where(weight == 1.0, 0.0, im)   # "boundary modes: real-valued, 1 dof"

The comment is true only for the EIGHT self-conjugate points (`kx, ky, kz` each in `{0, Nyq}`). On
the `kz in {0, Nyq}` PLANES the correct constraint is Hermitian symmetry within the plane,
`x(-kx, -ky) = conj(x(kx, ky))`, which leaves the imaginary part free almost everywhere. Zeroing it
produces an array that is not any real field's rfft, and `irfftn` then silently keeps only the even
part. Measured, plane by plane:

| region | `max|proj(x) - x| / max|x|` | power ratio under projection | entries |
|---|---|---|---|
| `kz` interior | `4.8e-16` (correct) | `1.0000` | `126,976` |
| `kz = 0` | `6.8e-01` | **`0.4932`** | `4,096` |
| `kz = Nyq` | `7.1e-01` | **`0.4919`** | `4,096` |

The draw's boundary planes are purely real (`max|Im| = 0.000`) where a genuine real field's rfft has
`max|Im| = 1185`. Half the power on `8192` of `262144` dofs is `1.56%` of the total, which accounts
exactly for `1.000 -> 0.985`.

### Why it matters more than 1.56% suggests

The `kz = 0` plane contains the longest-wavelength modes, so the deficit is concentrated at low `k`:
**shell 1's per-dof power came out `1.49` against `1.91` for a correct draw, a `22%` deficit.** It
also imposed an unphysical exact parity symmetry -- forcing the `kz = 0` plane purely real makes the
`z`-averaged density field even under `(x, y) -> (-x, -y)`.

**This retracts the exclusion of candidate (a).** The critique's own test was
`2 log_prior(s_true)/n_real = -1.000` within `+/-0.0027`, and it was run and reported as passing at
`1.002`. That number is correct for the UNPROJECTED `x` -- and the forward model uses
`irfftn(s_hat)`, so the field the data is actually generated from is the projected one, which reads
`0.983`. Against a `chi^2` with `262143` dof (`sd/mean = sqrt(2/262143) = 0.00276`) that is
**`6.2 sigma` low, not `0.8 sigma`**. The right array was available and the wrong one was measured.

### The fix, and three gates on it

Generate in real space and transform -- `rfftn` of a real field is Hermitian-valid by definition,
so this construction cannot get the constraint wrong. Normalization: for `g ~ N(0,1)` i.i.d. real,
`E|rfftn(g)_k|^2 = res^3`, so `x = rfftn(g) sqrt(weight/res^3)` gives `E|x_k|^2 = weight` and hence
`E[-2 log_prior] = sum(weight) = res^3` exactly -- one unit of prior per real degree of freedom.

| gate | before | after |
|---|---|---|
| valid rfft of a real field (`max|proj-id|/max|x|`) | `0.51-0.63` | **`4.8e-16`** |
| `-2 log_prior/RES^3` | `1.0008` unprojected / `0.9852` projected | **`1.000407 +/- 0.000490`, projection a no-op to `4.4e-16`** |
| per-shell profile vs the CHAIN | `z` up to `10.3` | **`z = -0.28, +1.12, +2.04, -1.52, +1.68`** |

The third gate is the decisive one: the fixed draw now AGREES with what the sampler equilibrates
to, which confirms both that the chain was right all along and that the fix is the right fix. The
sampler correctness gate's FAIL was a wrong reference, and CHECK 1 -- the `(c1,c2)` marginals,
`sd = 0.9997` and `1.0412` against `1.0`, correlation `z = -1.08` -- passed on the first run and
still does.

### What it does and does not invalidate, checked rather than assumed

*Unaffected.* The configuration assertion still passes, and in fact tightens:
`max|forward(s_true) - sum_i b_true_i dep_i|` goes from `1.79e-12` to **exactly `0.000e+00`**,
because there is no longer a projection discrepancy hidden inside the truth field. The `N = 500`
fixed-truth noise calibration is essentially unchanged -- pull widths
`1.003 / 0.996 / 0.976 / 0.998 / 0.951` against the previous
`0.995 / 0.995 / 1.001 / 1.005 / 0.953`, all pull means within `+/-0.06`. That is exactly what
should happen: that test conditions on whatever truth field it is handed and varies only the noise,
so a mock which is atypical UNDER THE PRIOR cannot bias it.

*The mock really did change.* `rms(d_clean)` goes `3.887 -> 4.394` (`+13%`) and the operator
variances rise `20-30%` (`O_1`: `1.800 -> 2.329`), consistent with shell 1's restored `22%`.

*At risk, and being rerun.* **J5.** Coverage is only a well-posed calibration statement if the
truths are drawn from the prior; if they are not, the statistic measures prior/truth mismatch
instead. J5 was `13/30` through with the buggy mock, so those realizations could not answer the
question they were run for -- stopped, archived under `buggy_draw_j5/` rather than deleted, and
relaunched over all `30` seeds with the fixed draw.

**And this supplies a second candidate explanation for J5's under-coverage, which weakens the
reading offered earlier.** The partial J5 read (widths `1.3-2.3`) was attributed to basin
non-mixing. A truth field `6.2 sigma` atypical under the prior would ALSO produce under-coverage, by
pulling the posterior toward the prior's typical set and away from the truth -- and the effect is
largest at low `k`, where the deficit is. The rerun discriminates: widths near `1` mean the bug was
the cause and the basin reading was wrong; widths still wide mean basin non-mixing survives as the
explanation. That reading should not have been offered as confidently as it was before this
alternative was on the table.

### The lesson, which is the same one this track keeps relearning

The gate that found this was the first check in the whole track run against a target with a KNOWN
answer. Every previous fix to this sampler was peripheral -- mass matrix, step size, start point,
error bar -- and a chain can equilibrate, pass a drift test, and report a plausible posterior with a
6-sigma-atypical mock and an invalid prior draw underneath it. **A quantity that is never compared
against a closed-form answer is not validated, however many times it has been used.**

## J5 -- COMPLETE at N=30 on the fixed mock: FAIL, and it splits the diagnosis cleanly

Thirty realizations, each a fresh truth field AND fresh noise, each started at its own truth field
displaced into the typical set, `b` marginalized analytically at every field sample. All thirty
equilibrated, all thirty pass the three start gates (worst prior-gate deviation `0.694x` tolerance),
acceptance `0.64-0.77`. Four of thirty fail J3, which is recorded below rather than dropped.

| operator | `b` mean | `b` scatter | mean `sd_tot` | pull mean | pull sd | verdict | betw-only pull sd |
|---|---|---|---|---|---|---|---|
| `b_1` | `+1.00293` | `0.02036` | `0.02034` | `+0.143` | **`1.023`** | **OK** | `3.586` |
| `b_delta` | `+0.79889` | `0.04449` | `0.03504` | `-0.026` | `1.311` | OK | `1.624` |
| `b_delta2` | `+0.29518` | `0.04426` | `0.02503` | `-0.209` | `1.858` | **UNDER-COVERS** | `1.963` |
| `b_s2` | `+0.17702` | `0.09998` | `0.06598` | `-0.317` | `1.643` | **UNDER-COVERS** | `1.755` |
| `b_lap` | `+0.18178` | `0.47986` | `0.30620` | `+0.369` | `1.975` | **UNDER-COVERS** | `2.096` |

`se(mean) = 0.183`, `se(width) = 0.129` at this `N`.

**The estimator is UNBIASED.** Every pull mean is within `+/-0.37`, i.e. at most `2.0 se`, and the
`b` means sit within `1.5%` of truth for all five parameters (`b_lap`'s `+0.182` against `0.100` is
`0.37 se` on a parameter whose marginal is `0.306` wide). Combined with the `N=500` fixed-truth
calibration, **the marginalized estimator is correct in its central value and correct in its
noise-induced variance.** That is the part of the deliverable that is now settled.

**The error bars are too small for three of five parameters.** `b_delta2` at `1.858`, `b_lap` at
`1.975` and `b_s2` at `1.643` are `6.7`, `7.6` and `5.0` standard errors above `1.0`. The empirical
interval coverage says the same thing without any distributional assumption -- fraction of
realizations with `|z| < 1`, against a nominal `0.683`:

| operator | `|z|<1` | `|z|<2` |
|---|---|---|
| `b_1` | `0.700` (nominal `0.683`) | `0.933` (nominal `0.954`) |
| `b_delta` | `0.600` | `0.867` |
| `b_delta2` | `0.400` | `0.767` |
| `b_s2` | `0.533` | `0.767` |
| `b_lap` | `0.433` | `0.667` |

### The prior-draw bug WAS responsible for part of it, and the rerun says which part

This is exactly the discrimination the rerun was set up to make, and it answers on both sides:

| operator | between-basin share `f` (J4) | `N=9`, BUGGY prior | `N=30`, FIXED prior | `1/sqrt(1-f)` |
|---|---|---|---|---|
| `b_1` | `0.01` | `1.516` | **`1.023`** | `1.01` |
| `b_delta` | `0.62` | `1.654` | `1.311` | `1.62` |
| `b_delta2` | `0.91` | `1.338` | `1.858` | `3.33` |
| `b_s2` | `0.85` | `0.938` | `1.643` | `2.58` |
| `b_lap` | `0.52` | `2.286` | `1.975` | `1.44` |

**`b_1`'s under-coverage was the bug.** It goes `1.516 -> 1.023`, i.e. from wide to exactly
calibrated, and `b_1` is the parameter the invalid draw should have hurt most: it is the overall
amplitude of the advected matter density, so it is the one most exposed to a `22%` power deficit in
shell 1. Its empirical `|z| < 1` fraction is now `0.700` against a nominal `0.683`.

**The other three survive the fix, so basin non-mixing (or something else field-related) is real.**
`b_delta2`, `b_s2` and `b_lap` still under-cover at `5-7.6 se` with a correct mock, a correct prior
draw, and a sampler validated against a closed-form target. The under-coverage is not an artefact.

### What the split does and does not license

The qualitative pattern is clean and it is the useful statement: **the one noise-dominated parameter
is exactly calibrated, and the three field-dominated ones are not.** `b_1`'s variance is `~91%`
conditional (noise-driven) at a typical realization; the three that fail are the ones whose variance
is dominated by the between-sample (field-driven) term. A missing FIELD-related variance component
is therefore the right shape of explanation, and basin non-mixing is a mechanism of exactly that
shape -- J4 measured three chains on identical data disagreeing by up to `4.14 sigma` on precisely
`b_delta2` and `b_s2`, the two worst offenders here.

**But the quantitative attribution still does not close, and it should not be asserted.** If J4's
between-basin spread were the whole missing component, the width would be `1/sqrt(1-f)`: predicted
`1.62 / 3.33 / 2.58 / 1.44` against measured `1.311 / 1.858 / 1.643 / 1.975`. One of five agrees
within `2 se` (`b_1`, trivially, since both are `~1`). The rank correlation between `f` and the
measured width is `Spearman r = +0.40, p = 0.51` on five points -- not significant. Two structural
reasons, both stated earlier and both still applying: J4's three arms are three particular starting
points rather than a sample from the posterior's basin measure, and `f` rests on a `3`-basin
variance with `2` dof. So the defensible claim is **"a field-related variance component is missing,
and basin non-mixing is a demonstrated mechanism of the right kind and magnitude class"** -- not
"the under-coverage equals the between-basin variance".

### Gate status

| gate | status |
|---|---|
| J0 -- ladder-basin profiling reported | **PASS** |
| J1 -- analytic `b` marginal reduces to the profile | **PASS** (`0.000e0`) |
| J2 -- marginalized `b` contains the truth at the true field | **PASS** |
| J3 -- `(c1,c2)` contains `(0,0)`, interior | **PASS** on `26/30` J5 realizations and all three J4 arms |
| B2g / B3g | **PASS** |
| sampler correctness (prior-only target) | **PASS** on CHECK 1; the field checks' FAIL was a wrong reference and found the prior-draw bug |
| `N=500` fixed-truth noise calibration | **PASS** (pull widths `0.951-1.003`) |
| **J4 -- parameter agreement across basins** | **FAIL** (`4.14 sigma`; RECONMAP alone `<= 1.55`) |
| **J5 -- coverage, `N=30`, fixed mock** | **FAIL** (`b_delta2`, `b_s2`, `b_lap` under-cover `1.6-2.0x`; `b_1` calibrated) |
| **J6 -- reconstruction alone as the start, `N=30` paired** | **FAIL** (biased AND under-covering; `1/30` within `2 sigma` vs `13/30` from the truth start) |
| **J7 -- reconstruction + MAP descent, `N=30` paired** | **FAIL** (`0/30` within `2 sigma`; J4's `1.55 sigma` was one lucky realization) |
| **deployable pooling (`r,m`, no truth arm)** | **FAIL** (`0.20` within `2 sigma`; pooled means `12-14 se` off, both arms biased the same way) |

### Where this leaves the deliverable

Three things are settled: **marginalize, don't profile** (the headline, `50-113 sigma -> 1-3`); the
marginalized estimator is **unbiased** over 30 independent realizations; and its **noise**-induced
variance is calibrated to `0.5%` over 500. One thing is not: a single-basin chain's error bar is too
small for the field-dominated parameters, by a factor of `1.6-2.0`.

Two candidate fixes are on the table, and J4 already priced both. Basin **selection** -- if the
reconstruction reliably finds the good basin, a single chain from it suffices; J6 is testing exactly
this and is the cheap option. Basin **marginalization** -- pool `k` chains per realization by the
law of total variance, measured on J4's three arms to reach `1.58 sigma` worst-parameter with no
basin knowledge required; more robust, `k` times the cost. J6's `k=2` pooled block will give the
first multi-realization read on the second option as a by-product.

## J6 -- the reconstruction is NOT a reliable basin-selection step, and it corrects my own reasoning

Thirty realizations, paired seed-for-seed with J5 (same truth field, same noise), differing only in
the start: J5 begins at the realization's own truth field, J6 at the RECONSTRUCTION alone. All sixty
chains equilibrated; all pass their start gates. The result is not close.

| operator | recon pull mean | recon width | truth pull mean | truth width | paired `d` | `d/se` |
|---|---|---|---|---|---|---|
| `b_1` | `+0.275` | `1.042` | `+0.143` | `1.023` | `+0.132` | `6.17` |
| `b_delta` | `+0.214` | `2.037` | `-0.026` | `1.311` | `+0.240` | `0.67` |
| `b_delta2` | `+2.761` | `3.543` | `-0.209` | `1.858` | `+2.970` | `4.93` |
| `b_s2` | `+1.301` | `2.922` | `-0.317` | `1.643` | `+1.618` | `3.07` |
| `b_lap` | `+3.802` | `3.959` | `+0.369` | `1.975` | `+3.434` | `5.13` |

Fraction of realizations recovering ALL FIVE parameters within `2 sigma`: **`0.03` from the
reconstruction (one realization in thirty) against `0.43` from the truth field.** Within `3 sigma`:
`0.20` against `0.67`. The reconstruction start is biased (`b_lap` pull mean `+3.80`,
`b_delta2` `+2.76`) as well as badly under-covering (widths to `3.96`).

**This corrects a piece of reasoning I committed to earlier in this document.** J4 found the
RECONMAP arm best (`1.55 sigma` worst parameter) and the arm descended to a MAP from the TRUTH field
worst (`9.33`), and I concluded from that pairing that "a MAP step is not a neutral convenience for
finding a basin, it is actively harmful", then deliberately built J6 with no MAP descent at all.
Two errors in that. First, **J4's RECONMAP was `N=1`** and could not carry the weight I put on it.
Second, and more importantly, J4's winning arm was `reconstruction -> MAP descent -> displace ->
sample`, while J6 tested `reconstruction -> displace -> sample`. **Those are different pipelines and
I substituted one for the other on the strength of a slogan.** What J6 shows is that for the
reconstruction the MAP descent is not the harmful part -- removing it is what breaks the pipeline.

### The chains are not under-converged; they fit BETTER and recover WORSE

The obvious objection is that the recon chains simply had further to travel and ran out of samples.
They did not. Measured against each realization's own true field:

* The recon arm's kept-phase `-lnP` sits `135.8` nats BELOW the true field's on average, and below
  it in `18/30` realizations. It descended past the truth, not short of it.
* The recon arm reaches a LOWER `-lnP` than the truth-start arm in `21/30` realizations (mean gap
  `-109.3` nats) while having the WORSE worst-parameter pull in `25/30` (mean worst `|pull|` `5.85`
  against `2.43`).

So **the arm that achieves the better posterior density is the arm with the worse parameters**, and
the paired differences make it quantitative:

    Spearman r( delta(-lnP) , delta(worst |pull|) ) = -0.446,  p = 0.0136,  n = 30
    recon fits better AND recovers worse in 20/30 realizations,  binomial p = 0.049

This is HEADLINE 1's central finding -- `-lnP` anti-correlated with parameter accuracy -- promoted
from a single pair of MAPs to a `30`-realization paired measurement of SAMPLED posteriors.
Quoted honestly: `p = 0.014` (rank) and `p = 0.049` (sign) are real but not overwhelming evidence,
and the effect is a tendency across realizations, not a law that holds in every one (`21/30`,
`25/30`, `20/30`).

### Pooling repairs the width but not the centre

The `k = 2` pooled block (recon + truth arms, a mechanism test and NOT a deployable estimator, since
one arm needs the answer):

| operator | pooled mean | pooled width | recon width | truth width | between-share |
|---|---|---|---|---|---|
| `b_1` | `+0.206` | `1.023` | `1.042` | `1.023` | `0.02` |
| `b_delta` | `+0.111` | `0.930` | `2.037` | `1.311` | `0.44` |
| `b_delta2` | `+0.507` | `0.765` | `3.543` | `1.858` | `0.78` |
| `b_s2` | `+0.219` | `0.790` | `2.922` | `1.643` | `0.65` |
| `b_lap` | `+0.530` | `0.828` | `3.959` | `1.975` | `0.75` |

Worst width `3.959 -> 1.023`. **Pooling repairs the coverage decisively** -- and the between-share
of `0.65-0.78` on the three problem operators is a direct measurement of how much variance a single
chain omits. But the pooled MEANS for `b_delta2` (`+0.507`) and `b_lap` (`+0.530`) are `2.8` and
`2.9 se` from zero: pooling inflates the interval enough to cover the truth while the central value
is dragged by the bad arm. That is honest coverage at degraded precision and a biased centre, not a
solved estimator -- the same caveat as the `k=3` single-realization demo, now with `30` realizations
behind it.

### Where this leaves basin selection

Three starts have now been tested at `N=30` or on a single realization:

| start | worst-parameter behaviour | evidence |
|---|---|---|
| truth field, displaced | unbiased; under-covers `1.6-2.0x` on 3 of 5 | `N=30` (J5) |
| reconstruction alone, displaced | biased; under-covers up to `4x`; `1/30` within `2 sigma` | `N=30` (J6) |
| reconstruction -> MAP -> displaced | all five within `1.55 sigma` | **`N=1`** (J4) |

The third is the only one that has ever looked good, and it is the one with a single realization
behind it. **That is the next thing to run**, and it is the honest reading of J4 + J6 together: not
"the reconstruction selects the basin" (J6 refutes that) and not "MAP descent is harmful" (J6
refutes that too, for this start), but that the combination J4 happened to test is untested at
scale. Until it is run over `30` realizations, basin SELECTION has no supported candidate, and basin
MARGINALIZATION -- pooling, which demonstrably repairs the width -- is the only mechanism with
multi-realization evidence behind it, at the cost of `k` chains and a centre that is only as good as
the worst arm in the pool.

## J7 -- `recon -> MAP -> displace`, and a blind spot the build exposed in my own gate

J6 leaves exactly one start untested at scale: the pipeline J4's best arm actually used. J7 runs it
over the same `30` paired seeds, built so that it differs from J6 in **exactly one step** -- the
L-BFGS descent -- by using the same WFFULL reconstruction rather than J4's raw-data one. The
J7-vs-J6 paired difference therefore isolates the MAP descent instead of confounding it with a
change of reconstruction, and J7-vs-J5 keeps the comparison against the truth start.

Two implementation notes worth keeping. `run_map_lbfgs` takes the RAW `jax.value_and_grad` and
conjugates internally (`G = jnp.conj(g)`), so handing it an already-conjugated gradient
double-conjugates and sends the descent uphill -- caught by matching how
`heft_p3_1_flat_direction` calls it rather than by reasoning about the convention. And the
reconstruction's arbitrary overall scale is fixed by the same amplitude scan that file uses before
descending, since L-BFGS started at the wrong scale spends its first iterations recovering it
(measured `c = 0.208` at `RES=16`).

### The smoke test found that the global prior gate has a blind spot

At `RES=16` the `reconmap` start passed every gate while being badly wrong where it mattered:

```
shell 1  v= 0.0081 (tgt 1.4333)  FROZEN
shell 2  v= 0.0126 (tgt 1.5930)  FROZEN
GATE prior calibration: -2 log_prior/RES^3 = 1.00297  ...  -> PASS
```

A MAP shrinks the field toward the prior mean wherever the data does not constrain it, so after the
descent the two frozen shells held about `1%` of their target power -- and the chain would have
started with essentially **no low-`k` structure at all**, in precisely the shells that carry basin
identity. The global gate passed anyway, and correctly so on its own terms: shells 1-2 are `57` of
`4096` dofs, about `1.4%`, so a total-power statistic cannot see a defect confined to them.

**This is the same class of error as the `k`-resolved rule this project already enforces
elsewhere** -- a single aggregate number hiding a defect concentrated in a small, important part of
the domain. Two fixes: `JS_RESCALE_FROZEN` now defaults ON for `reconmap` as well as `recon` (a
MAP's amplitude is shrunken for the same reason a reconstruction's is arbitrary -- in both cases
PHASE is what freezing is meant to preserve, and a positive rescale leaves every phase
bit-identical), and a new **per-shell frozen-shell gate** checks each frozen shell against its own
target with a `4 sqrt(2/ndof)` tolerance, so this can never silently pass again.

Checked rather than assumed: **neither J5 nor J6 is affected.** J5's truth start has shell 1 at
`1.187` and `1.851` against a target of `1.646` (tolerance `1.62` at `ndof = 33`), and J6 rescaled
its frozen shells by construction (measured factors `2.05` and `1.58`). The defect was confined to
the `reconmap` path, which had not yet run at scale. No reruns.

## Pooling as a deployable estimator: the tool, and what the arms so far say

`heft_p3_1_pool_arms.py` generalizes J6's `k=2` pooled block to an arbitrary set of arms, because
the distinction that matters is not how many arms are pooled but **whether any of them needs the
answer**:

| arm tag | start | deployable? |
|---|---|---|
| `t` | truth field (J5) | **no** -- needs the truth; the best-case reference |
| `r` | reconstruction (J6) | yes |
| `m` | reconstruction -> MAP (J7) | yes |

So `--arms t,r` is a diagnostic and `--arms r,m` is a real estimator. The script labels which it is
rather than leaving the reader to work it out, and reports the pooled MEAN alongside the pooled
width, because pooling inflates an interval without recentring it and a width-only report would
present a biased estimator as a fixed one.

**The `t,r` pool, from completed runs:**

| operator | `t` mean / width | `r` mean / width | POOL mean / width | between-share |
|---|---|---|---|---|
| `b_1` | `+0.143 / 1.023` | `+0.275 / 1.042` | `+0.206 / 1.023` | `0.02` |
| `b_delta` | `-0.026 / 1.311` | `+0.214 / 2.037` | `+0.111 / 0.930` | `0.44` |
| `b_delta2` | `-0.209 / 1.858` | `+2.761 / 3.543` | `+0.507 / 0.765` | `0.78` |
| `b_s2` | `-0.317 / 1.643` | `+1.301 / 2.922` | `+0.219 / 0.790` | `0.65` |
| `b_lap` | `+0.369 / 1.975` | `+3.802 / 3.959` | `+0.530 / 0.828` | `0.75` |

Fraction of realizations recovering ALL FIVE parameters within `2 sigma`: **`0.90` pooled**, against
`0.43` for the truth start alone and `0.03` for the reconstruction alone; within `3 sigma`, `1.00`.
That is a large effect -- `27/30` realizations, from two arms of which one recovers `13/30` and the
other `1/30`.

**Read together with the pooled means, which are the catch.** `b_delta2` at `+0.507` and `b_lap` at
`+0.530` are `2.8` and `2.9 se` from zero, so the pooled estimator is biased even though it covers.
The mechanism is visible in the same row: the between-arm share of the pooled variance is
`0.65-0.78` for exactly those parameters, i.e. the interval is wide because the two arms disagree,
and it covers the truth by being wide rather than by being centred. **Pooling trades precision for
coverage.** For a parameter whose two arms straddle the truth (`b_delta`, `b_s2`) the trade is
favourable; for one where both arms sit on the same side it inflates the bar without fixing the
centre.

This is a diagnostic pool, not an estimator, since the `t` arm uses the truth. The deployable
question -- what does `r,m` give, pooling two starts that both use only the data -- is answerable
the moment J7 lands, at no extra compute, and is the specific thing to look at first when it does.

**It landed, and the answer is NO -- see the J7 section. Correcting the framing in this section
before anyone reads the `0.90` as encouraging: it is not evidence for a deployable pooling scheme,
because the arm supplying the correct centre is the one that needs the truth.** The `r,m` pool
gives `0.20`. Pooling recentres only when the arms STRADDLE the truth, and the two deployable arms
are biased in the same direction.

### J7 interim at `N = 12` of 30: the MAP arm is failing too, and J4's `1.55 sigma` does not survive

Not a verdict -- `se(width) = 0.204`, `se(mean) = 0.289` at this `N` -- but the direction is not
marginal:

| operator | truth start (`t`) mean / width | recon->MAP (`m`) mean / width |
|---|---|---|
| `b_1` | `+0.032 / 1.310` | `+0.197 / 1.308` |
| `b_delta` | `-0.213 / 1.246` | `-1.024 / 1.576` |
| `b_delta2` | `-0.159 / 1.794` | **`+4.646` / `2.836`** |
| `b_s2` | `-0.146 / 1.644` | **`+2.893` / `2.012`** |
| `b_lap` | `+0.820 / 2.081` | `+2.233 / 2.667` |

**Fraction recovering all five within `2 sigma`: `0.00` for `recon -> MAP` (`0/12`)**, against `0.33`
for the truth start. The reconstruction alone managed `1/30`. So the MAP arm is not rescuing the
reconstruction; it is if anything worse, and `b_delta2` at `+4.65` with a width of `2.84` means the
realizations are consistently high rather than scattered.

**J4's RECONMAP result (`1.55 sigma`, all five parameters) therefore looks like a lucky single
realization.** That was the reading forced by J6 already -- `N=1` could not carry the weight -- and
J7 is now measuring it directly. Two arms differ between J4 and J7 (raw-data vs WFFULL
reconstruction) so this is not a strict reproduction, but the failure is far too large to be
attributed to the reconstruction variant.

**A hypothesis of mine, tested and withdrawn.** Seeing `b_delta2` biased in the MAP arm, I proposed
that the L-BFGS descent degrades the field's phase, having read `r[modew]` falling across iterations
`60-100` of one chain. Measured properly across the whole descent for every completed realization,
phase slightly IMPROVES (`3/4` improve, mean `+0.00265`) while the loss halves. The mechanism is not
degradation. The relevant number is the absolute one: `r[modew]` is `0.025-0.038` at both ends of
the descent, i.e. **neither the reconstruction nor its MAP has meaningful mode-weighted phase
agreement with the truth in the first place** -- there is nothing for a descent to preserve or
destroy, and a chain started there stays in a region the truth does not occupy.

**Where this points, stated before the last 18 realizations land so it is not a post-hoc story.**
Three starts have now been tried and all three fail: the truth field (unbiased but under-covering,
and not deployable anyway), the reconstruction (`1/30`), and the reconstruction's MAP (`0/12`). If
that holds to `N = 30`, **basin SELECTION has no candidate and the honest conclusion is that no
choice of START fixes this** -- which makes basin MARGINALIZATION the only mechanism with evidence
behind it. The pooled arms keep saying the same thing: `t,r` gives `0.90` within `2 sigma`, `t,m`
gives `0.83`, against `0.33-0.43` for the best single arm. The deployable `r,m` pool is the number
that decides whether that is shippable, and it needs the full 30.

## J7 -- FAIL, and with it the deployable pooling scheme: no start and no data-only pool works

`recon -> MAP -> displace`, **complete at `N = 30`**. All equilibrated, no errors. Pull mean /
pull width per arm, all three on the same 30 paired realizations:

| operator | truth start (`t`) | reconstruction (`r`) | **recon -> MAP (`m`)** |
|---|---|---|---|
| `b_1` | `+0.143 / 1.023` | `+0.275 / 1.042` | `+0.284 / 1.044` |
| `b_delta` | `-0.026 / 1.311` | `+0.214 / 2.037` | `-0.789 / 1.431` |
| `b_delta2` | `-0.209 / 1.858` | `+2.761 / 3.543` | `+4.499 / 2.710` |
| `b_s2` | `-0.317 / 1.643` | `+1.301 / 2.922` | `+2.773 / 2.025` |
| `b_lap` | `+0.369 / 1.975` | `+3.802 / 3.959` | `+3.377 / 2.981` |
| **all five within `2 sigma`** | `0.43` | `0.03` | **`0.00`** |

**Three starts, three failures.** The MAP descent does not rescue the reconstruction -- `0/30`
realizations recover all five parameters, against `1/30` without it. Note that the MAP arm's
WIDTHS are the best of the three data-derived numbers (`1.04-2.98` against the reconstruction's
`1.04-3.96`) while its MEANS are the worst (`+4.50` on `b_delta2`): the descent tightens the
posterior around a wronger place, which is the same trade `-lnP` has made at every level of this
track. **J4's `1.55 sigma` RECONMAP was
a single lucky realization**, exactly as J6 forced and J7 now measures.

### The deployable pool fails too, and for a reason worth stating precisely

| pool | contains the truth arm? | all five within `2 sigma` | within `3 sigma` |
|---|---|---|---|
| `t,r` | yes -- diagnostic | `0.90` | `1.00` |
| `t,m` | yes -- diagnostic | `0.87` | `0.97` |
| `t,r,m` | yes -- diagnostic | `0.83` | `1.00` |
| **`r,m`** | **no -- deployable** | **`0.20`** | **`0.33`** |

The deployable pool's means are `+0.279 / -0.196 / +2.203 / +1.311 / +2.550`, i.e. `12 se` and
`14 se` from zero for `b_delta2` and `b_lap` (`se(mean) = 0.183` at `N=30`). Adding a third arm does
not help either: `t,r,m` reaches `0.83`, no better than the two-arm diagnostic pools, because the
two extra arms it adds are the two that agree with each other and disagree with the truth. **Pooling recentres
only when the arms STRADDLE the truth.** Both deployable arms are biased the same way -- `b_delta2`
`+2.60` and `+4.45`, `b_lap` `+3.92` and `+3.31` -- so the between-arm variance never sees the bias
and the pooled centre inherits it. The `t,r` and `t,m` pools looked good precisely because the truth
arm is unbiased and drags the average back; that is not a property any deployable pool has.

**This corrects a claim made earlier in this document.** After J6 I wrote that basin
MARGINALIZATION was "the only mechanism with multi-realization evidence behind it". The evidence was
`t,r` and `t,m` -- both containing the arm that needs the answer. That was not evidence for a
deployable scheme and should not have been offered as one.

### What is actually established, and what is now open

Settled, and none of it is weakened by the above: **marginalize, don't profile** (`50-113 sigma ->
1-3`); the marginalized estimator is **unbiased** over 30 realizations from a truth-field start; its
**noise**-induced variance is calibrated to `0.5%` over 500; and the sampler machinery reproduces a
closed-form target.

Open, and now sharper than "basin selection is unsolved": **every data-derived start tested lands in
a region biased the SAME way**, and the pooled and per-arm numbers agree on which parameters
(`b_delta2`, `b_s2`, `b_lap` -- the field-dominated three) and which sign (all positive). A common
bias across independent-looking starts is not a basin-choice problem in the sense of picking the
right one from several; it is a systematic shared by everything the data alone can construct. The
measured cause is visible upstream: `r[modew]` for both the reconstruction and its MAP is
`0.025-0.038`, i.e. **the data-derived starts carry essentially no mode-weighted low-`k` phase
information**, so the chain begins in a region the truth does not occupy and 600 kept samples do not
leave it.

That reframes the next step. Not "try another start" -- three have failed and they fail together --
but either (i) a reconstruction that actually supplies low-`k` phase (the current one does not), or
(ii) sampling that genuinely crosses basins rather than being placed in one (tempering, or a
`k_max` ladder whose output is verified rather than assumed), or (iii) accepting the bias as a
measured, calibratable systematic rather than trying to remove it by initialization. Only (ii)
attacks the mechanism the evidence actually points at.

## STATE OF THE TRACK -- consolidated

This document is long and its findings were built in an order that no longer matches their
importance. This section is the current state; where it disagrees with anything above, it wins.

### What is established

| claim | evidence | strength |
|---|---|---|
| **Marginalize the field, do not profile it.** | Profiling a `262,144`-dim field then estimating 5 parameters gives `50-113 sigma` errors with sign flips (`b_lap` at `-28.3` against a true `0.1`); marginalizing gives `0.24-2.89 sigma` on the same data. | Large, reproduced, mechanism understood (Neyman-Scott). |
| The marginalized estimator is **unbiased**. | `N=30` independent realizations from a truth-field start: every pull mean within `2.0 se`, all `b` means within `1.5%` of truth. | Direct, `N=30`. |
| Its **noise-induced** variance is calibrated. | `N=500` fixed-truth noise realizations: pull widths `0.951-1.003`, pull means within `+/-0.06`. | Direct, `N=500`. |
| The **sampler machinery is correct**. | Prior-only target known in closed form: `(c1,c2)` marginals `N(0,1)` to `sd = 0.9997/1.0412`, correlation `z = -1.08`; `H_c` eigenvalues exactly `[1,1]`. | Closed-form check through the real code path. |
| `b_i` error bars need **both** variance terms. | `Var[b] = Var[E[b|x]] + E[Var[b|x]]`; the second was `98%` of `b_1`'s. Between-only reads `3.586` where the total reads `1.023` at `N=30`. | Measured two ways. |

### What is NOT established, and is the blocking problem

**A single-basin chain's error bars are too small for the field-dominated parameters, and nothing
tried removes it.** J5 (`N=30`, corrected mock): `b_delta2`, `b_s2`, `b_lap` under-cover by
`1.6-2.0x` (`5.0-7.6 se`), while `b_1` -- the one noise-dominated parameter -- is exactly calibrated
at `1.023`.

Everything tried against it, with its measured result:

| approach | all five within `2 sigma` | verdict |
|---|---|---|
| truth-field start | `0.43` | best available, but NOT deployable |
| reconstruction start | `0.03` | FAIL |
| reconstruction -> MAP start | `0.00` | FAIL |
| pool `t,r` | `0.90` | DIAGNOSTIC only -- contains the truth arm |
| pool `t,m` | `0.87` | DIAGNOSTIC only |
| pool `t,r,m` | `0.83` | DIAGNOSTIC only -- a third arm does not help |
| **pool `r,m`** | **`0.20`** | **FAIL -- the only deployable pool** |

*(All figures `N = 30`, complete.)*

### The diagnosis the numbers actually support

The three starts do not fail independently. They fail on the same three parameters (`b_delta2`,
`b_s2`, `b_lap` -- exactly the field-dominated ones), with the same sign (all positive), and the two
data-derived arms therefore fail together when pooled, because **pooling recentres only when arms
straddle the truth**. The shared cause is measurable upstream and was available long before the
third failure: `r[modew] = 0.025-0.038` for both the reconstruction and its MAP, i.e. **no
data-derived start carries meaningful mode-weighted low-`k` phase information.** A chain placed
there stays there -- 600 kept samples do not cross a `1528`-nat barrier.

So this is not "choose the right basin from several". It is a systematic shared by everything the
data alone can currently construct.

### What to try next, in the order the evidence supports

1. **Basin-crossing SAMPLING**, not another start. Tempering, or the `k_max` ladder used as a
   sampler rather than an initializer with its output verified. This is the only option that
   attacks the measured mechanism (a chain that cannot leave where it is placed) rather than
   working around it.
2. **A reconstruction that supplies low-`k` phase.** The current one does not (`r[modew] ~ 0.03`),
   and its `5/5`-shell win over the Wiener filter was measured on a phase statistic that evidently
   does not translate into the modes the parameters need.
3. **Treat the bias as a calibratable systematic.** It is stable in sign and location across 30
   realizations and two independent starts, which is what a correctable systematic looks like. This
   is the fallback if 1 and 2 fail, not a first resort.

### Corrections this session made to its own earlier claims

Recorded together because the pattern matters more than any single one: candidate (a) un-excluded
(`s_true` really was not a prior draw -- measured on the unprojected array); the "projected subspace
target is `0.984` not `1.000`" sub-finding retracted (an artefact of the prior-draw bug);
`b_1`'s `4.36 sigma` withdrawn (dropped conditional-variance term); "field proximity predicts
parameter accuracy here" retracted (the arms are anti-ordered); "MAP descent is actively harmful"
retracted (removing it is what broke J6); "the descent degrades phase" retracted (it slightly
improves it -- a mid-descent window read as the whole); and "basin marginalization is the only
mechanism with multi-realization evidence" retracted (that evidence came from pools containing the
truth arm). **Six of the seven were caught by a measurement that was cheap and available before the
claim was made.**

## A candidate mechanism for the shared positive bias, from the k=0.3 frontier session's T(k) work

The consolidated state above leaves one blocking problem: **every data-derived start lands in a
region biased the SAME way, on the same three field-dominated parameters (`b_delta2`, `b_s2`,
`b_lap`), with the same sign (positive)**, and the measured upstream cause is that no data-derived
start carries mode-weighted low-`k` phase (`r[modew] ~ 0.03`). This section adds a SECOND,
independent defect that is real, is a violation of this project's own standing rule, and predicts
exactly which parameters fail -- found while establishing the new production default (`SUMMARY.md`
sec 16.2).

### The defect

`heft_p3_1_joint_sampler.py:67` builds the transfer nuisance as

```python
T_k = 1.0 - c1 * kmag_j ** 2 - c2 * kmag_j ** 4
```

applied over the FULL mesh, **untapered and unbounded**. `kmag` reaches `sqrt(3) k_Nyq` at the cube
corners -- the sampler's own comment at line 253 says so -- and `heft_diff_forward.LAM = pi*RES/
BOXSIZE`, i.e. the sharp-`k` filter sits AT this mesh's own Nyquist, so nothing is filtered in
practice (`mask_frac = 0.5189`, the sphere/cube volume fraction). At `RES=64`/`BOXSIZE=200`
(`k_Nyq = 1.0053`, corner `1.7412`, and the `F(k)=1` information ceiling at `0.456`):

| `(c1,c2)` | `T(0.456)` | `T(k_Nyq)` | `T(corner)` | source |
|---|---|---|---|---|
| `(0, 0)` | 1.000 | 1.000 | 1.000 | truth |
| `(-1, 0)` | 1.208 | 2.011 | 4.032 | truth-basin MAP (C9) |
| `(-3, 0.3)` | 1.611 | 3.726 | 7.338 | recon-basin MAP (C9) |

**Both reported basin MAPs sit at nuisance values that amplify the band ABOVE the information
ceiling by 2-7x.** This is the standing "a fitted operator must be constrained over the ENTIRE
domain it will be evaluated on" rule, violated by a SAMPLED nuisance -- which is worse than the
fitted case, because the sampler actively explores the region rather than landing in it once. The
same rule, measured independently at the production config, put the untapered polynomial at
`T = 67.9` at the box corner (`SUMMARY.md` sec 16.2).

### The prediction, and it is testable without a chain

`heft_operators_jax` sharp-`k` filters the LINEAR field (`mask = kmag <= lam`), so `O_1` and
`O_delta` are band-limited at `Lambda`. But `O_delta2` and `O_s2` are real-space PRODUCTS of that
field: squaring convolves the spectrum, so they carry genuine power out to `2*Lambda`. And `O_lap`
is `k^2`-weighted, pushing its power high. **So the operators exposed to the amplified,
uninformative band should be exactly `O_delta2`, `O_s2`, `O_lap` -- the three that fail -- while
`O_1` (band-limited, noise-dominated) should be untouched, which is exactly the one that is
calibrated.**

Measured (`investigations/heft_tk_taper_diagnosis.py`, static, no chain, Gaussian field with the
correct linear `P(k)`):

| operator | frac `P` above ceiling | frac `P` above `Lambda` | `<T>` at `(-1,0)` | `<T>` at `(-3,0.3)` | J5 pull width |
|---|---|---|---|---|---|
| `O_delta` | 57.11% | **0.00%** | 1.349 | 1.986 | 1.311 |
| `O_s2` | 73.80% | **19.46%** | 1.597 | 2.619 | 1.643 |
| `O_delta2` | 80.52% | **18.48%** | 1.620 | 2.689 | 1.858 |
| `O_lap` | 97.81% | 0.00% | 1.713 | 2.972 | 1.975 |

**The prediction holds on both halves.** Only the two quadratic operators carry power above
`Lambda` (`18-19%`), confirming the squaring/convolution mechanism directly. And the
power-weighted mean amplification the nuisance applies to each operator **rank-orders the J5
under-coverage widths exactly, 4 of 4**: `O_delta` (1.986 -> 1.311) `< O_s2` (2.619 -> 1.643)
`< O_delta2` (2.689 -> 1.858) `< O_lap` (2.972 -> 1.975).

### Honest scope -- this is a candidate, not a demonstrated cause

Three limitations, stated rather than buried:

1. **A 4-of-4 rank agreement is `p ~ 0.042` under a random-permutation null.** Suggestive, not
   decisive, on four points.
2. **It is CONFOUNDED with the existing explanation, not independent of it.** An operator with more
   high-`k` power is *both* more amplified by the untapered nuisance *and* more sensitive to the
   field -- i.e. more "field-dominated". So the rank agreement is equally consistent with the
   already-established "the field-dominated parameters under-cover" reading. The two hypotheses
   make the same prediction about WHICH parameters fail; they differ only in whether the
   nuisance's unbounded high-`k` action contributes to the MAGNITUDE.
3. **The discriminating experiment was not run** -- the allocation ended. It is cheap and specific
   (below).

### The discriminating test, specified for the next session

**Taper the nuisance and re-measure coverage; nothing else changes.** Replace line 67 with a
target held polynomial below the information ceiling and smoothstepped to exactly 1 above it,

```python
u   = jnp.clip((kmag_j - K_LO) / (K_HI - K_LO), 0.0, 1.0)     # K_LO=0.456, K_HI~0.7
T_k = (1 - u*u*(3 - 2*u)) * (1.0 - c1*kmag_j**2 - c2*kmag_j**4) + u*u*(3 - 2*u)
```

then re-run J5 (truth start) and J7 (`recon -> MAP`) at `N=30` on the same seeds. Three outcomes,
all informative:

* **Under-coverage shrinks toward 1 and the `b_delta2`/`b_s2`/`b_lap` bias shrinks** -> the
  unbounded nuisance was a real contributor; fix it and re-price everything downstream.
* **Nothing moves** -> the nuisance is innocent, the bias is entirely the smooth-start mechanism
  the consolidated state already identifies, and this section should be marked closed.
* **Coverage gets worse** -> the nuisance was doing real work in that band, which would itself be
  a finding about how much of the fit's freedom lives above the ceiling.

Expected to be cheap: J5/J7 are `~600` kept samples at `RES=64`, already scripted and already
run once at these seeds, and the change is three lines in one function.

**Two related recommendations that are independent of how that test comes out**, both from
`SUMMARY.md` sec 16.2 and both measured there:

* **Keep the polynomial family, do not switch to `T^2 = 1/(1+(k/k0)^n)`.** The nuisance must be
  able to represent `T > 1` and `T < 1`; the power-law form is structurally one-sided and fails
  outright (`9.7%` misfit) where the required transfer exceeds 1 -- which, per the table above, is
  exactly the regime both basin MAPs occupy.
* **If the nuisance is ever applied in the aperiodic/lightcone geometry, apply it as a polynomial
  in `lambda_disc` (a radius-`degree` real-space stencil), not via an FFT.** Besides needing no
  FFT, a polynomial in `lambda_disc` is INTRINSICALLY BOUNDED (`|lam| <= 12/dx^2`) while a
  polynomial in `k^2` is not -- the same coefficients that reach `67.9` at the corner spectrally
  reach `10.8` as a stencil. That property would have bounded this defect automatically.

## Is the MAP failure about FITTING THE BIAS, or about the PHASES? Neither -- it is the quadratic
## bias OPERATORS, with their coefficients known exactly

Asked directly: "is the MAP issue to do with fitting the bias parameters or the phases? can we fix
bias and fit phase?" The answer has a half that is readable from the code and a half that needed a
measurement, and they point the same way.

### Half of it is in the code, and it retires the question as posed

`heft_p3_1_map.py:424` builds `forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END,
TRUE_BIAS)` and line 429 builds `d_target` from that SAME function.
`heft_p3_1_kmax_ladder.py:89` does the identical thing. So **every phase result in this track --
the two basins, the `1528`-nat barrier, `r[modew] ~ 0.03`, the ladder numbers -- was already
measured with the bias vector FIXED AT ITS EXACT TRUE VALUE, for both the mock and the fit.**
"Fix bias and fit phase" is not an untried idea; it is the configuration the MAP driver has always
run, and the phase failure is fully present in it. Only `heft_p3_1_joint_sampler.py` (the J-series
coverage track) ever marginalizes `b`.

### The measurement: ablate the OPERATORS, with the coefficients exact in every arm

`investigations/heft_p3_1_bias_vs_phase.py`, RES=64/BOXSIZE=200, `noise_frac=1e-1`, REAL injected
noise, identical cold start and identical 250-iteration L-BFGS budget in every arm; the bias preset
is applied to BOTH mock and fit so the coefficients are exactly known and bias-fitting is never the
variable. `bfit` is the control that does vary it: same full-bias mock, but `b` profiled
analytically in the fit.

`cos(dphi)` per `k`-shell at the MAP (1.0 = perfect phase):

| arm | 0.031-0.063 | 0.063-0.126 | 0.126-0.251 | 0.251-0.503 | 0.503-1.006 |
|---|---|---|---|---|---|
| full bias, `b` FIXED at truth | 0.3646 | **0.0558** | 0.2848 | 0.0809 | -0.0022 |
| full bias, `b` PROFILED in fit | 0.3618 | **-0.0043** | 0.1671 | 0.0325 | -0.0012 |
| quadratics OFF (`b_delta2=b_s2=0`) | 0.8498 | **0.9696** | 0.8848 | 0.5098 | 0.1835 |
| pure matter (`O_1` only) | 0.9822 | **0.9960** | 0.9213 | 0.6888 | 0.2923 |
| (identical cold start) | 0.3391 | -0.0660 | 0.0756 | -0.0140 | -0.0034 |

`med|dphi|` [rad] at the MAP (0 = perfect, `pi/2 ~ 1.571` = random):

| arm | 0.031-0.063 | 0.063-0.126 | 0.126-0.251 | 0.251-0.503 | 0.503-1.006 |
|---|---|---|---|---|---|
| full, `b` fixed | 1.3931 | 1.4927 | 1.2237 | 1.4654 | 1.5756 |
| full, `b` profiled | 1.3980 | 1.5074 | 1.4252 | 1.5402 | 1.5664 |
| quadratics OFF | 0.6084 | **0.2355** | 0.3841 | 0.9756 | 1.4472 |
| pure matter | **0.0816** | **0.0661** | 0.3143 | 0.7298 | 1.4136 |

**Three findings, in order of consequence.**

**(1) Fitting the bias is not the obstacle -- and freeing it makes phase slightly WORSE, not
better.** `bfit` is at or below `full` in every one of the five shells (`-0.004` vs `0.056` in the
best-measured shell), while reaching a substantially LOWER `-lnP` (`1.139e5` vs `1.770e5`). Giving
the fit five extra degrees of freedom buys real likelihood and zero phase. That is this document's
own HEADLINE-1 anti-correlation reproduced *within a single controlled pair* rather than across
initializers.

**(2) The quadratic operators ARE the obstacle, and the effect is enormous.** With coefficients
known exactly in both arms, zeroing `b_delta2` and `b_s2` moves the best-measured shell from
`cos(dphi) = 0.056` to `0.970` -- a `17x` improvement -- and `med|dphi|` from `1.49` rad
(indistinguishable from random) to `0.24` rad. Pure matter reaches `0.996` and `0.066` rad. The
progression `full -> linear -> matter` is monotone in every shell and was monotone at every one of
the ~25 logged checkpoints along the trajectory, not just at the endpoint.

**Mechanism, and it is structural rather than numerical.** `O_delta2` and `O_s2` are QUADRATIC in
the field, so the data depends on `s` quadratically and the likelihood is QUARTIC -- generically
multimodal -- whereas the linear-operator model gives a likelihood that is quadratic in `s` and
therefore has one basin. Squaring is also insensitive to the field's sign at leading order, which
is a genuine loss of phase information, not a conditioning problem an optimizer can work around.
This supplies the mechanism behind two results this document already had but could not explain:
established item (c) ("phase error comes from the quadratic bias operators, not advection") and the
`k_max` ladder's effectiveness -- the quadratic operators carry most of their power at high `k`
(measured separately: `80.5%` of `O_delta2`'s power above `k=0.456`, and they are the ONLY
operators with power above `Lambda`), so band-limiting suppresses the quadratic contribution
preferentially rather than merely "removing couplings that create extra basins".

**(3) Every arm OVERFITS, and the problem is exactly determined.** `frac of the start->truth -lnP
gap closed` is `1.035 / 1.113 / 1.040 / 1.046` -- all above 1, i.e. all four arms drive `-lnP`
BELOW its value at the true field. The reason is structural: at RES=64 there are `262,144` data
voxels and `262,144` Hermitian-constrained field degrees of freedom, so **the inverse problem is
exactly determined**, and with injected noise the MAP can drive the residual toward zero with only
the prior resisting. The arm that overfits most (`bfit`, `1.113`) has the worst phase.

**A scale that has been mis-set throughout this track, and it follows from the same arithmetic.**
`noise_frac=1e-1` is the placeholder every result here was measured at. Real DESI shot noise is
`Var(delta) = 1/(n_bar dx^3)`, which at this configuration (`dx = 3.125` Mpc/h, `var_d = 18.31`)
gives `noise_frac = 1.79` (BGS) / `3.58` (ELG) / **`5.97` (LRG)** / `89.5` (QSO) -- i.e. the
placeholder is **~60x tighter than real LRG noise**. That is consistent with, and quantifies, this
document's own earlier finding that real tracer noise is `2.3x-1161x` looser; and it explains why
overfitting is possible at all in the placeholder regime.

### Answering the question as asked

* **Is it the bias parameters or the phases?** Neither. It is the quadratic bias OPERATORS. Their
  coefficients being known exactly does not help, and estimating them is not what breaks.
* **Can we fix bias and fit phase?** We already do -- and it fails. What works is removing (or
  suppressing) the quadratic operators from the objective, which is a statement about the model's
  functional form, not about parameter estimation.

The deployable form of that is not "delete the quadratic operators" -- real tracers have them, and
the data does too. It is to reach the correct basin under an objective that is unimodal, then
refine under the correct model: either band-limit (the `k_max` ladder, which suppresses the
quadratic power preferentially) or deliberately misspecify the FIT's bias model for one stage
(`heft_p3_1_map_improve.py`'s `linfirst`), then finish under the full model. Both are truth-free.
Results for those, and for the realistic-noise scale, follow in the next section.

New files: `investigations/heft_p3_1_bias_vs_phase.py`, `heft_bias_vs_phase_compare.py`,
`heft_p3_1_map_improve.py`. JSON: `results/p_suite/heft_bias_vs_phase_{full,bfit,linear,matter}_
res64_nf0.1.json` and `heft_bias_vs_phase_summary_res64_nf0.1.json`.

## Improving MAP phase recovery: three levers measured against the same mock, and the biggest one
## is a scale that was set wrong

`investigations/heft_p3_1_map_improve.py`. Every arm shares the mock, the cold start, the
preconditioner construction and the metrics with the ablation above (imported via
`build_problem`, not re-derived), so `cos(dphi)` is directly comparable at equal budget. A
Parseval/Hermitian-weight gate asserts the band-limited Fourier likelihood reproduces the
real-space one exactly at `W == 1` (`2e-16`) before any arm runs.

`cos(dphi)` at the MAP, 250 L-BFGS iterations unless stated:

| arm | 0.031-0.063 | 0.063-0.126 | 0.126-0.251 | 0.251-0.503 | 0.503-1.006 |
|---|---|---|---|---|---|
| **TIGHT placeholder, `noise_frac=0.1`** | | | | | |
| baseline L-BFGS 250 | 0.3646 | 0.0558 | 0.2848 | 0.0809 | -0.0022 |
| budget `n=1000` (4x) | 0.4364 | 0.4340 | 0.5960 | 0.1765 | -0.0016 |
| `linfirst-linear` | 0.5822 | 0.7881 | 0.6988 | 0.2757 | 0.0133 |
| `linfirst-matter` | 0.7721 | 0.9346 | 0.8251 | 0.3414 | 0.0059 |
| **`ladder` (k_max + taper 6)** | **0.8868** | **0.9588** | **0.8873** | **0.6332** | **0.1763** |
| **REALISTIC DESI-LRG, `noise_frac=5.966`** | | | | | |
| plain L-BFGS 250, no remedy | 0.7446 | 0.8522 | 0.7186 | 0.2903 | 0.0273 |
| **`ladder` (k_max + taper 6)** | **0.9714** | 0.9476 | 0.8383 | 0.4630 | 0.0796 |
| (identical cold start) | 0.3391 | -0.0660 | 0.0756 | -0.0140 | -0.0034 |

**(1) The single largest lever is not an algorithm -- it is using the right noise level.** Plain
L-BFGS, unchanged, goes from `cos(dphi) = 0.056` to **`0.852`** in the best-measured shell purely
by moving from the `noise_frac=0.1` placeholder to real DESI-LRG shot noise (`5.966`, derived
above from `1/(n_bar dx^3)`). That is a `15x` improvement from correcting a number, with no
change to the optimizer, the start, or the objective's form. **Every MAP difficulty this track has
chased -- basins, barriers, initializers -- was measured in a regime ~60x tighter than the
inference problem DESI actually poses.** This confirms, on the PHASE channel and with real
injected noise, what C2/C5 could only assert through `-lnP` (and what C4 correctly cautioned was
not the whole story: the remedies still help at realistic noise, they are just no longer the
difference between working and not working).

**(2) Budget is a real but weak lever, so the plateau is only partly a truncation artefact.**
`r[unw]` along the `n=1000` trajectory: `0.129` at 250, `0.182` at 460, `0.227` at 690, and
`cos(dphi)` in shell 2 reaches `0.434` at 1000 -- genuinely improving, roughly logarithmically in
iteration count, and consistent with the `sqrt(kappa) ~ 1e3-1e4` estimate. But the ladder reaches
`0.959` at **one quarter** the budget. So the honest statement is that the objective's minimizer is
being approached slowly AND is not where the truth is; more iterations cannot substitute for
fixing the objective.

**(3) Both mechanism-matched remedies work, and neither stage destroys what an earlier stage
found.** The stage traces are the point:

```
ladder (nf=0.1)      k_max=0.20  0.8861 0.9543 0.8417 0.3527 0.0183   -lnP_full=5.326e+05
                     k_max=0.40  0.8877 0.9581 0.8830 0.5999 0.1067   -lnP_full=2.034e+05
                     full-k      0.8868 0.9588 0.8873 0.6332 0.1763   -lnP_full=1.433e+05
linfirst-matter      1-matter    0.7810 0.9354 0.8167 0.3460 0.0155   -lnP_full=5.626e+06
                     2-full      0.7721 0.9346 0.8251 0.3414 0.0059   -lnP_full=1.948e+05
```

In every multi-stage arm the later stages HOLD the low-`k` phase to 3-4 decimals while improving
the higher shells and dropping `-lnP_full` by one to two orders of magnitude. **The full, correct
model does not undo the phase that a band-limited or deliberately-misspecified stage found** --
which is what makes both schemes deployable rather than merely diagnostic. (`linfirst`'s stage-1
`-lnP_full = 5.6e6` is far WORSE than the cold start's `2.7e6`, since a misspecified model is not
trying to minimize the full objective; its value is entirely in where it lands, not in what it
scores. Another instance of `-lnP` and phase measuring different things.)

**(4) `linfirst` confirms the ablation's causal claim in the direction that matters.** Stage-1
model quality predicts final phase in exactly the order the ablation measured: `matter` (0.935)
beats `linear` (0.788) beats none (0.056), mirroring the ablation's `matter > linear > full`. The
remedy works *because* the diagnosed mechanism is real, not by coincidence.

**Recommended MAP configuration**, on this evidence: **realistic noise + the `k_max` ladder with a
taper** -- `cos(dphi) = 0.971 / 0.948 / 0.838` in the three well-measured shells, from a cold
start, with bias fixed and no initializer, no truth, and no extra budget. `linfirst-matter` is the
fallback where a band-limited likelihood is undesirable (C6: restricting the DATA costs `~9x`
Fisher), since it restricts the MODEL for one stage instead of the data, and reaches `0.935`.

**A bug of this session's own making, recorded because it is the same class the log already
warns about.** Both `linfirst` variants first wrote to `heft_map_improve_linfirst_n250_res64_
nf0.1.json` -- the filename keyed on mode/iterations/resolution/noise but NOT on the stage-1 bias
preset -- so the later-finishing `matter` run silently overwrote the `linear` one. This is C18
("concurrent arms differing only in their START must have distinct output tags") in a new
disguise, caught only because the two rows in the summary table were implausibly similar. Fixed
(`stage1_arm` is now in both the filename and the JSON) and both arms rerun from scratch; the
numbers above are from the reruns.

New files: `investigations/heft_p3_1_map_improve.py`, `heft_map_improve_compare.py`. JSON:
`results/p_suite/heft_map_improve_{budget_n1000,budget_n250_nf5.966,ladder_n250_nf0.1,
ladder_n250_nf5.966,linfirst-linear,linfirst-matter}*.json`.

### The recommended configuration, run properly: 4 truth realizations, and it is reproducible

`realistic DESI-LRG noise (noise_frac=5.966) + k_max ladder with taper width 6`, cold start, bias
fixed, no initializer, 250 L-BFGS iterations. Four independent truth realizations (seeds 0-3, each
with its own noise realization, `HEFT_TRUTH_SEED` threaded through `build_problem` and into the
output filename). `investigations/heft_ladder_seed_summary.py`.

`cos(dphi)` at the MAP:

| seed | 0.031-0.063 | 0.063-0.126 | 0.126-0.251 | 0.251-0.503 | 0.503-1.006 |
|---|---|---|---|---|---|
| 0 | 0.9714 | 0.9476 | 0.8383 | 0.4630 | 0.0796 |
| 1 | 0.9839 | 0.9683 | 0.8648 | 0.5204 | 0.1078 |
| 2 | 0.9896 | 0.9461 | 0.8400 | 0.4760 | 0.0994 |
| 3 | 0.9913 | 0.9535 | 0.8284 | 0.4604 | 0.1012 |
| **mean** | **0.9841** | **0.9539** | **0.8429** | 0.4799 | 0.0970 |
| sd | 0.0090 | 0.0101 | 0.0155 | 0.0278 | 0.0122 |
| **sd/mean** | **0.91%** | **1.06%** | **1.83%** | 5.80% | 12.54% |

**Reproducible to ~1% across realizations in the three well-measured shells** (full range
`max-min` is `2.0% / 2.3% / 4.3%`). That is the property that matters and the one this track's own
history says to check: with a hard mask the recorded cross-seed spread was `172%` with seven carry
failures across four of six runs; with the taper it was `4.2%` with none. This measurement
reproduces that conclusion independently, at realistic noise rather than the placeholder, on a
different statistic (`cos(dphi)` rather than `-lnP`).

**CARRY passes in all four seeds, and every transition is an IMPROVEMENT rather than merely a
non-degradation.** Worst per-shell change across each stage boundary, restricted to shells already
inside the earlier stage's own band:

```
seed 0   CARRY OK   +0.0181  +0.0011
seed 1   CARRY OK   +0.0058  +0.0028
seed 2   CARRY OK   +0.0054  -0.0000
seed 3   CARRY OK   +0.0037  +0.0012
```

No stage ever takes back low-`k` phase won by an earlier one -- the single worst number across all
four seeds and both transitions is `-0.0000`. This is the per-shell, phase-resolved analogue of
the standard EFT `Lambda`-independence test that this program uses in place of the scalar form,
and it is what licenses reading the final full-`k` answer as the ladder's answer rather than as an
artefact of where the schedule stopped.

**Headline for the recommended configuration**: `cos(dphi) = 0.984 / 0.954 / 0.843` (mean over 4
seeds) in the three well-measured shells, equivalently `med|dphi| = 0.16 / 0.27 / 0.49` rad at
seed 0 -- from a cold start, with no initializer, no truth, no tuned budget, and bias fixed. The
baseline it replaces, plain L-BFGS at the placeholder noise, gives `0.365 / 0.056 / 0.285`.
Above the `F(k) = 1` information ceiling (`k ~ 0.456`) the recovery falls away as it must
(`0.48` and `0.097` in the top two shells, with the largest cross-seed scatter, `5.8%` and
`12.5%`) -- which is the expected signature of running out of information rather than of an
optimizer failure, and is where this program's own rule says to stop quoting phase.

**Per-stage budget is NOT a lever, and the measurement explains why the full-`k` budget was.** A
`n=750` run of the same configuration (250 iterations per rung instead of 83) shows each rung
converging long before its budget is spent -- stage 2's own trace:

```
it=30  loss=3.844788e+03  r[unw]=0.582215
it=50  loss=3.844428e+03  r[unw]=0.582712
it=70  loss=3.844401e+03  r[unw]=0.582791
it=80  loss=3.844400e+03  r[unw]=0.582787     <- flat to 6 significant figures
```

**A band-limited rung converges in ~60-70 L-BFGS iterations.** The plain full-`k` objective, by
contrast, was still climbing at 1000 (`r[unw]` `0.129 -> 0.182 -> 0.227` at 250/460/690). That
contrast is a direct measurement of how much better-conditioned the band-limited objective is, and
it means the `250`-iteration ladder (83/rung) is already at its per-rung optimum: **the ladder's
benefit is entirely the SCHEDULE, not the budget.** Practically, the recommended configuration
costs ~3 x 70 = ~210 gradient evaluations, not the 1000+ the `sqrt(kappa)` argument would demand
of the unladdered objective -- so it is both more accurate AND cheaper than the baseline it
replaces.

### Convergence animation

`results/p_suite/heft_map_convergence_res64_lrgnoise.mp4` (151 frames, h264, 12.6 s) plus a
final-frame PNG. Truth vs the live MAP estimate side by side, with the per-shell `cos(dphi)`
traces and the ladder rung boundaries marked. Produced by
`investigations/heft_map_convergence_movie.py` (adds an `on_iter` snapshot callback to the
already-validated ladder run -- `run_map_lbfgs` exposes the hook, so the optimization itself is
unchanged) and `heft_map_convergence_render.py`.

**Scope, because the request was for production scale.** This is the config where the result is
actually validated -- `RES=64`, `L=200` h^-1Mpc, realistic DESI-LRG shot noise, bias fixed, cold
start, 150 iterations. **A genuine 1 Gpc/h RES=512 MAP is ~26 GPU-hours** by
`PHASE_INFERENCE.md` sec 4's own arithmetic (~190 s per gradient at production resolution x ~500
iterations) and was not attempted; the allocation had ~50 minutes left.

**One rendering decision that is a correctness point, not cosmetics**: both field panels are
low-passed in 2D at `k = 0.456` h/Mpc, the `F(k)=1` information ceiling. The raw truth at this
resolution is dominated by high-`k` power the MAP provably cannot recover, so showing it
unfiltered beside a band-limited estimate compares two different things and makes a correct
result look like a failure. The signed `delta_ini` is also rendered on a DIVERGING map with a
neutral midpoint (not sequential, not rainbow), since it is a signed quantity.

## Late-time (z=0) MAP animation at 250 Mpc/h, RES=128 -- and a CARRY failure on the top rung

The previous animation showed the INITIAL field at `RES=64`/`L=200`. This one is the request's
own configuration: a smaller box at finer resolution (`L=250` h^-1Mpc, `RES=128`,
`dx=1.953` h^-1Mpc -- the project's standard particle spacing), snapshotting the **late-time
field at `z=0`** (`forward(s)`, not the IC) at **full native resolution with no smoothing**,
truth and fit on one shared colour scale.

`investigations/heft_map_latetime_movie.py` (runner) + `heft_map_latetime_render.py` (renderer).
Output: `results/p_suite/heft_map_latetime_res128_L250_z0.mp4` (361 frames, h264, 1574x924,
30.1 s) plus `..._final.png`. One forward = 13.9 s; the full 3-rung / 360-iteration run took
4690 s (78 min) on one A100.

**Noise is the physical one, and at this cell size it dominates.** `noise_var = 1/(n_bar dx^3)`
at `n_bar = 3.0e-4` gives `447.4` against `var(delta_g) = 48.85` -- `noise_frac = 9.16`, i.e.
**rms noise is 3.03x rms signal per voxel**. (At `L=200`/`RES=64` the same `n_bar` gave 5.97; the
ratio is pure `dx^3`.) Ladder: `k_max = 0.320, 0.640, full-k`, 120 iterations each, smoothstep
taper, bias fixed at truth, cold start.

### Result

Per-shell `cos(dphi)` on the initial field, at the end of each rung:

| shell [h/Mpc] | after `k_max=0.320` | after `0.640` | after full-k | best over run |
|---|---|---|---|---|
| 0.025-0.058 | +0.9875 | +0.9889 | **+0.9893** | +0.9893 (final) |
| 0.058-0.133 | +0.9439 | +0.9596 | **+0.9594** | +0.9601 (it 214) |
| 0.133-0.305 | +0.7871 | +0.8229 | **+0.8198** | +0.8304 (it 278) |
| 0.305-0.701 | +0.3526 | +0.4072 | **+0.3531** | +0.4089 (it 213) |
| 0.701-1.610 | +0.0065 | +0.0372 | **+0.0402** | +0.0444 (it 253) |

`-lnP`: `2.337e6` (start) -> `1.117e6` -> `1.072e6` -> `1.0478e6`, monotone throughout. Final
residual rms (fit minus clean truth, `z=0`) is `2.53` against a signal rms of `6.99`.

**The recovery tracks the `F(k)=1` information ceiling almost exactly.** At this density the
ceiling sits at `k ~ 0.456` h/Mpc: the three shells entirely below it come back at `0.99/0.96/
0.82`, the shell that STRADDLES it (`0.305-0.701`) lands at `0.35-0.41`, and the shell entirely
above it (`0.701-1.610`) is `0.04` -- consistent with there being essentially nothing there to
recover, not with the optimizer failing. This is the clearest single-figure statement of that
ceiling the track has produced.

### The top rung FAILS the CARRY test -- the first time in this track

**Opening full-`k` gives back everything rung 2 won at `0.305-0.701`: `0.4072 -> 0.3531`
(`-0.054`), landing essentially back at rung 1's own `0.3526`.** `0.133-0.305` also slips
(`0.8235 -> 0.8198`). Meanwhile the only shell full-`k` improves is `0.701-1.610`, by `+0.003` --
a shell that is above the information ceiling and therefore, by the ceiling argument above, is
noise. `-lnP` still falls monotonically, so this is not an optimizer defect: the objective is
genuinely being reduced, by spending phase accuracy in a band the data constrains to buy fit in a
band it does not.

This is a real, quantified instance of exactly what the `k_max` ladder exists to prevent, and it
contradicts the 4-seed result recorded above ("CARRY OK in all 4, every transition an
improvement") -- so the correct reading of that earlier result is **scoped, not general**. The
difference is the SIZE of the final jump: there, the top rung was near the ceiling; here it jumps
`0.640 -> 1.610` (2.5x, and 3.5x past the ceiling) in one step.

**Recommendation for this configuration: stop the ladder at `k_max = 0.640`, or insert a rung
between `0.64` and Nyquist rather than jumping to full-`k`.** Stated as a rule: a ladder rung
whose band lies mostly above the `F(k)=1` ceiling should not be run at all -- it has no
information to add and measurably costs phase accuracy below the ceiling. The animation's
convergence panel shows this directly: the orange (`0.305-0.701`) trace visibly steps DOWN at the
third dashed rung boundary.

### Rendering decisions (different from the IC animation, and deliberately so)

* **No smoothing, both panels, full 128^2 native pixels** -- as asked, and correct here: the
  `z=0` field is the quantity the likelihood is written on, so the honest view is unfiltered. (The
  earlier IC animation low-passed at the ceiling for the opposite and equally specific reason: the
  MAP provably cannot recover the IC above it, so an unfiltered comparison there would have shown
  two different things.)
* **Sequential single-hue ramp on an asinh stretch**, not the IC animation's diverging map: the
  `z=0` field is a magnitude (`min -1.27`, `max 311.7`, **skew 22.8**), so a linear scale shows
  only the brightest knots and a diverging map has no meaningful midpoint. The ramp was verified
  strictly monotone in `L*` (`98.1 -> 19.6`, minimum step `7.5`).
* **Shared colour scale** across truth and fit, or the comparison the figure exists to make is
  void.

**Environment note worth keeping**: the system `ffmpeg` on this node (`/usr/bin/ffmpeg`, 3.4.2)
is built `--disable-encoders` with **h264 explicitly excluded**, so matplotlib's default
`FFMpegWriter` fails with an opaque `BrokenPipeError` + `CalledProcessError`. The renderer now
points `matplotlib.rcParams["animation.ffmpeg_path"]` at a conda-provided full build
(`/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg`, has `libx264`). Any future mp4
work on this machine needs the same redirect.

---

# The estimator, written down explicitly -- and measured at production scale

Three facts already in the record jointly determine what the estimator has to be, and the
consequence had not been drawn:

1. the posterior **mean** is worse than the **mode** in phase -- the truth-basin chain's shell-1
   phase *drops* from `0.998` at the mode to `0.802` at the posterior mean (`SUMMARY.md:792`);
2. `-lnP` is **anti-correlated** with parameter accuracy over the relevant range -- 30-realization
   paired measurement, Spearman `-0.446`, `p = 0.014`; the better-fitting arm has the worse
   worst-parameter pull in `25/30` (`PHASE_RESULTS.md:170`);
3. marginalizing the `b_i` is **closed-form**, because they enter the model linearly
   (`SUMMARY.md:783`, `heft_p3_1_marginalize_b.py`).

(1) and (2) together say something sharper than "use a good estimator": they say **one point
estimate cannot serve both deliverables.** A quantity that is best at the mode and a quantity
that is systematically *worse* where `-lnP` is *better* are not both readable off the same point.
So: two estimators, one per deliverable.

(Two numbers in that record read like a contradiction and are not: `25/30` is the count where the
better-fitting arm had the worse worst-parameter pull; `20/30` is the paired sign test on
`delta -lnP` vs `delta worst|pull|`. Different statistics, both reported, no conflict.)

## The specification

**Deliverable A -- cosmology (parameters).** Report the MARGINAL posterior. `b` is integrated
analytically; the field is integrated by sampling. Never a point estimate of the field, and never
a `-lnP`-selected one.

    p(theta | d)  ~  p(theta) * INT d(delta_L)  p(delta_L)  Z_b(theta, delta_L, d)

    Z_b  =  INT db  N(b; mu_p, Sigma_p)  N( d ; sum_c b_c X_c(delta_L, theta) , sigma^2 )

with, for `A = X^T W X`, `Atb = X^T W d`, `b_hat = A^-1 Atb`, `P = Sigma_p^-1`:

    A_post = A + P                         cov_post = A_post^-1
    b_post = cov_post (A b_hat + P mu_p)
    c      = b_hat^T A b_hat + mu_p^T P mu_p - b_post^T A_post b_post
    ln Z_b = loglik(b_hat) - 0.5 ln det(I + Sigma_p A) - 0.5 c

Exact, not an expansion: the forward model applies the HEFT weight as a PER-PARTICLE weight at
the final deposit only, so

    model(delta_L, b)  =  sum_c b_c X_c(delta_L),   X_c = scatter( x(delta_L), O_c(delta_L) )

is *exactly* linear in `b` at fixed `delta_L` -- the dynamics and the operators do not involve
`b`. The `-0.5 ln det(I + Sigma_p A)` is precisely the volume term profiling throws away, and
throwing it away is Neyman-Scott.

**Deliverable B -- reconstruction (the field).** Report the **MODE**, scored with `eta(k)`.
Fact (1) is the whole argument: the posterior mean is a worse reconstruction than the mode, by
`0.998 -> 0.802` in shell-1 phase, because averaging over the posterior averages over phase.
`eta(k) = r(k)/r_W(k)` is what makes the number interpretable; absolute `r` is not
(`PHASE_INFERENCE.md` sec 8).

With white real-space noise (`W = I/sigma^2`) the entire normal-equations step is a real-space
contraction -- no FFT anywhere. That is not just convenient: it is what lets this estimator
compose with the aperiodic/lightcone geometry the project is building toward.

## The production-scale measurement, and it is much more severe than the toy

`investigations/estimator_two_deliverables.py`. Everything on the estimator to date is at
`RES=64 / BOX=200`. Here the same algebra runs on the production configuration -- `512^3` over
1 Gpc/h, eight 500 Mpc/h cores, `N_P=8` -- at two field points: the TRUE field (calibration) and
the cold-start chunked-MAP field (the Neyman-Scott case). Same mock, same `sigma`, same forward
model as the inference itself; the five channel maps are deposited separately and verified to sum
back to the single-channel forward (`8.0e-5` max-relative, float32 dynamics, not a bug).

| | `O_1` | `O_delta` | `O_delta2` | `O_s2` | `O_lap` |
|---|---|---|---|---|---|
| truth | 1.0 | 0.8 | 0.3 | 0.2 | 0.1 |
| **`b_hat` at the TRUE field** | 1.0000 | 0.8000 | 0.3005 | 0.1995 | 0.0999 |
| pull | +0.28 | -1.43 | +2.35 | -0.59 | -0.79 |
| **`b_hat` at the MAP field** | 1.0004 | 0.2604 | **-0.9573** | 0.5963 | **-21.2647** |
| pull | **+883** | **-18,930** | **-2,124** | **+199** | **-49,509** |

**At the true field the estimator is calibrated** -- all five parameters within `2.35 sigma`, so
the normal equations, the weighting and the mock are all correct and nothing here is an artifact
of the construction.

**At the MAP field, profiling is off by up to `49,509 sigma`.** At `RES=64` the same pathology was
`50-113 sigma`. It did not stay the same size; it got **~440x worse in sigma**, and the mechanism
is visible in the numbers: `b_lap` lands at **`-21.26`** here against **`-20`** reported at
`RES=64` -- essentially the SAME biased VALUE -- while `sigma(b_lap)` shrank with the volume. The
field-profiling bias is a property of the profiling, not of the sample size, so it does not
average down, and the error bar that would have to cover it shrinks as `1/sqrt(V)`.

**Stated plainly: Neyman-Scott does not get better with more data. It gets catastrophically worse,
and production scale is where it is worst.** This is the strongest available argument for the
two-estimator split, and it is now measured rather than inferred from a toy.

The degeneracy structure explains which parameter is hit hardest: `corr(b_delta, b_lap) = +0.732`
at the true field, and `b_lap` -- the most degenerate direction, with `cond(A) = 2.4e6` -- is the
one that flips sign.

## An honest qualification: marginalizing `b` is free, but it is not the fix

Running the closed-form marginal at the same two points, with a weak Gaussian prior
(`Sigma_p = diag((max(|b|,0.1))^2)`):

| | volume term `-0.5 ln det(I + Sigma_p A)` | `|b_post - b_hat|` |
|---|---|---|
| at the truth field | `-45.41` nats | `3.0e-6` |
| at the MAP field | `-41.37` nats | `4.1e-4` |

Both terms are negligible against a likelihood of order `10^8` nats, and marginalizing moves `b`
by `4e-4` while the bias to be removed is order `21`. **Marginalizing `b` at a FIXED wrong field
does essentially nothing.** That is not a contradiction of the recorded result that
marginalization fixes the parameters (four of five inside `1 sigma`, `b_lap` improved `429x`) --
that result marginalized `b` *while sampling the field*. The correct statement, and the one the
estimator spec above encodes, is:

> the `b_i` are marginalized analytically because it is exact and removes five dimensions and
> their mutual degeneracies from the chain for free; **the FIELD is the dominant nuisance and must
> still be integrated.** `heft_p3_1_marginalize_b.py`'s own docstring says exactly this and the
> production-scale numbers now confirm it quantitatively.

## What this does and does not take off the critical path

**Off the critical path: cold-start field HMC as a requirement for either deliverable.**
Deliverable B wants the MODE, which the chunked MAP already produces from a cold start -- that
route is built, works, and is now scored with `eta(k)`. Deliverable A wants the field integrated,
but it may be integrated starting FROM deliverable B's mode. That is exactly escape hatch (a) this
project already committed to in writing -- "initialize at or very near a known-good point and treat
the result as LOCAL exploration" -- and deliverable B is what supplies the known-good point. The
scope reduction the user identified is real.

**Still on the critical path, and made sharper rather than removed:** a MAP-warm-started chain is
only a valid integrator of the field if there is no second basin for it to be trapped in. The
two-estimator split converts "can HMC find the right answer from nowhere?" -- which the record
answers no -- into "is the MAP's basin the right one?", which is the barrier question. That is why
the barrier test below is the load-bearing measurement, not an independent curiosity.

---

# Wiring `run_chunk` into the chunked MAP -- and, first, exactly which mode is broken

## The `eta` gate at RES=512: it "passes", and the pass is a binning artifact

The RES=512 chunked MAP (`N_P=8`, eight 500 Mpc/h cores, 16 iterations, 4 GPUs) was run with the
`eta(k)` instrumentation in place. Its verdict:

    min eta(k<0.3) = 0.9607   PASS        (RES=256 had given 0.7361  FAIL)

That looks like the low-`k` problem went away at production resolution. **It did not.** Two things
are wrong with reading it that way.

**(1) The bins are not the same.** `k_max = k_Nyq/4` doubles from `0.201` to `0.402` between the
two runs and the 12 bins are linear in `k`, so RES=512's lowest bin is twice as wide
(`[0.0063, 0.0393]` against `[0.0063, 0.0225]`) and holds roughly `8x` more modes. The bad modes
are diluted, not fixed.

**(2) The shell never converges in either run.** `eta` at the lowest shell across the 16 RES=512
iterations:

    +0.989 +0.119 +0.898 -0.222 +0.984 +0.985 +0.948 +0.075 +0.946 +0.899 +0.767 +0.408
    +0.920 +0.848 +0.974 +0.961

It swings over the full range `[-0.22, +0.99]` and lands at `0.961` by accident of where the run
stopped. A gate passed by an oscillating statistic is not passed.

Re-binned identically at both resolutions (shells of integer `k_F`, so the same physical modes on
both sides; `r_W = 0.9998-1.0000` throughout, so `eta ~ r` and the comparison is fair):

| `k` | `lambda` | modes | `r` (RES=256) | `r` (RES=512) |
|---|---|---|---|---|
| `0.00628` = `k_F` | 1000 Mpc/h | 13 | 0.9971 | 0.9997 |
| `0.01257` = `2 k_F` | 500 Mpc/h | 37 | **0.6344** | **0.6337** |
| `0.01885` = `3 k_F` | 333 Mpc/h | 57 | 0.7700 | 0.9690 |
| `0.02513` | 250 Mpc/h | 121 | 0.9984 | 0.9863 |
| `>= 0.0346` | | | 0.998-1.000 | 0.986-1.000 |

**The deficit at `2 k_F` is `0.6344` against `0.6337` -- identical to `0.1%` at two resolutions.**

## Which modes, exactly: `(2,0,0)` and essentially nothing else

`investigations/lowk_mode_table.py` groups the lowest modes by integer wavevector signature
`(|n_x|,|n_y|,|n_z|)` -- the natural invariant of the cubic symmetry, and resolution-independent,
unlike a linear-in-`k` shell binning. For the RES=512 reconstruction:

| `(|n|)` | `|k|` | `lambda` | modes | `r` | `T = sqrt(P/P_true)` |
|---|---|---|---|---|---|
| `(1,0,0)` | 0.00628 | 1000.0 | 5 | 0.9966 | 1.0371 |
| `(1,1,0)` | 0.00889 | 707.1 | 8 | 0.9999 | 0.9960 |
| `(1,1,1)` | 0.01088 | 577.4 | 4 | 1.0000 | 1.0106 |
| **`(2,0,0)`** | **0.01257** | **500.0** | **5** | **-0.2946** | **2.3346** |
| `(2,1,0)` | 0.01405 | 447.2 | 16 | 0.8906 | 0.8964 |
| `(2,1,1)` | 0.01539 | 408.2 | 12 | 0.9872 | 0.8525 |
| `(2,2,0)` | 0.01777 | 353.6 | 8 | 0.8152 | 1.1073 |
| `(3,0,0)` | 0.01885 | 333.3 | 5 | 0.9848 | 0.8872 |
| `(3,1,0)` -- `(3,3,3)` | 0.0199-0.0327 | 316-192 | 4-24 | 0.999-1.000 | 0.95-1.00 |

**The box fundamental `(1,0,0)` is recovered at `r = 0.9966`. It was never the problem.** The
problem is `(2,0,0)` and its permutations: `r = -0.29` -- anti-correlated, i.e. the reconstruction
carries this mode with the WRONG SIGN -- at `2.33x` the correct amplitude. `lambda = 500` Mpc/h is
exactly the core size, and `(2,0,0)` is exactly the axis-aligned mode with one full period per
core. Everything with a transverse component (`(1,1,0)`, `(1,1,1)`, `(2,1,1)`, `(3,1,1)`) is fine.

**This corrects a claim made earlier in this track.** The failure was reported there as "entirely
the box fundamental". It is not the box fundamental; it is the core-commensurate axis modes. The
distinction matters because the two point at different fixes.

## It is in the GRADIENT, independently of any optimizer

`chunk_grad_lowk.py` compares the chunked gradient to the monolithic one at the same point, with
no optimization involved at all:

| buffer | patch | `r(g_chunk, g_mono)` at `k~0.012` | `|g_chunk|/|g_mono|` |
|---|---|---|---|
| 8 (562 Mpc/h patch) | 144 | 0.7330 | 1.9963 |
| 32 (750 Mpc/h patch) | 192 | **0.5790** | **2.4633** |
| 64 (patch = whole box) | 256 | 0.9986 | 1.0087 |

At `buf=64` the "chunk" is the entire box and the assembly is exact (`r = 0.999`, amplitude
`1.009`) -- so the machinery is right and it is the decomposition, not the bookkeeping, that is
wrong. At a real buffer the gradient at `2 k_F` is only `~0.58` correlated with the truth and
`2.5x` too large. An over-amplified, mis-aimed gradient overshooting through zero is exactly what
`r = -0.29` with `T = 2.33` looks like, and exactly what the oscillating `eta` trace looks like
iteration by iteration.

## The hypothesis it suggested (kept because the A/B only half-confirms it)

The suspect is not the buffered-periodic DYNAMICS but the two ELLIPTIC solves performed INSIDE
each patch, on the patch treated as its own periodic box:

    psi1 = fft_2lpt_psi1(dL_patch, BOX_L)              inverse Laplacian on the patch
    ops  = build_operators_jax(dL_patch, BOX_L, lam)   sharp-k filter, tidal and Laplacian terms

`CLAUDE.md`'s own standing rule says a buffer cannot protect either: *"Poisson is not hyperbolic...
a STATIC Poisson solve has no [finite domain of dependence] (Green's function decays as `1/r`, not
exponentially), so the dynamics' own locality argument does NOT transfer to any static-elliptic
sub-problem (2LPT's `phi1`/`phi2`)."* A global `(2,0,0)` mode restricted to a patch is not
patch-periodic, so the patch's periodic Green's function returns the wrong displacement, and
unlike a boundary error in the hyperbolic channel that error does not decay inward. `(1,0,0)`
survives because adjacent cores see opposite phase and their errors partly cancel; `(2,0,0)` has
one period per core, so every core makes the same error coherently.

That reasoning is sound as far as it goes, and the A/B below confirms the CONDITIONING half of it
-- patch-local elliptic solves really are measurably worse -- while refuting the strong version:
the mode is not unrecoverable, it is slow and unstable. Read this paragraph as the motivation for
the experiment, not as its conclusion.

## The two candidate fixes, and the controlled A/B

`investigations/chunk_infer_openbc.py` -- the literal wiring of `hyppm.chunked.run_chunk` into the
inference loop: open Dirichlet boundaries with 2LPT ghost faces sourced from the whole box, a
particle-inflow BC, and all three global quantities computed once on the whole box and sliced per
chunk (`psi1_glob`, the HEFT weight `W_glob`, and the decimated ghost displacement). Built,
validated end-to-end at RES=64, and expensive.

`investigations/chunk_infer_globalpsi.py` -- the ablation that isolates WHICH half of that change
matters. The dynamics stay buffered-PERIODIC, bit-for-bit the same stepper, same schedule, same
buffer, same `pmap` decomposition, same mock protocol; the ONLY change is that both elliptic
solves move to the whole box and each chunk gets its slice. It costs what the status quo costs.

### The A/B, and it retracts the diagnosis above

`RES=256`, eight 500 Mpc/h cores, `N_P=8`, **30** iterations, identical mock and noise
(`sigma = 0.004312` in both arms):

| elliptic domain | final `-lnP` | `eta(k<0.3)` final | `r((2,0,0))` | `r((3,0,0))` |
|---|---|---|---|---|
| patch (status quo) | `7.121e7` | 0.9938 **PASS** | 0.9947 | 0.9726 |
| whole box | `6.775e7` | 0.9876 **PASS** | 0.9990 | 0.9995 |

**Both PASS, so the `r((2,0,0)) = -0.2946` recorded above is an UNDER-ITERATION artifact, not
structural blindness.** The saved RES=512 reconstruction had 16 iterations; run to 30, even the
patch-local pipeline recovers that mode at `r = 0.9947`. A RES=64 run of the same comparison had
already hinted at this -- both arms reach `r((2,0,0)) >= 0.9996` there in 40 iterations -- and
the RES=256 A/B confirms it. **The structural-blindness reading is withdrawn.**

What survives, and it is still the thing to fix: the lowest shell **oscillates violently in both
arms and never settles**, so a single-iterate `eta` is a stopping-point lottery. Per-iteration
`min eta(k<0.3)` over the 30 iterations:

    patch:   +0.99 -0.93 +0.99 +0.95 +0.96 -0.02 +0.99 +0.95 +0.92 +0.24 +0.97 +0.87 +0.82
             +0.07 +0.91 +0.61 +0.96 +0.88 +0.75 +0.98 +1.00 +0.99 +0.90 +0.90 +0.95 +0.94
             +0.98 +0.96 +0.54 +0.99
    global:  +0.99 -0.97 +0.99 +0.99 +0.99 +0.52 +0.97 -0.81 +0.99 +0.91 +0.97 -0.51 +0.99
             +0.94 +0.96 -0.32 +0.99 +0.91 +1.00 +0.99 +0.98 +0.78 +0.99 +0.98 +0.96 +1.00
             +1.00 +1.00 +0.98 +0.99

The patch-local arm dips to `+0.54` one iteration before its reported `0.9938`; the RES=512 run's
recorded `0.9607 PASS` sat five iterations after a `+0.408`. Both "passes" are coin flips.

The whole-box elliptic solves are still a real improvement -- the late-window minimum is `0.7792`
against `0.5427`, half as many failing iterations, and better low-`k` phase -- but they do not fix
the oscillation on their own. They are also **cost-neutral, not cheaper**: 30 iterations take
`745 s` patch-local against `734 s` whole-box. (An earlier draft of this section claimed `2.3x`
cheaper. That was a misreading -- `chunk_infer_parallel.py` prints a CUMULATIVE per-iteration
time while `chunk_infer_globalpsi.py` prints a per-iteration one. Building the operators once on
a volume `8x` larger is a wash against building them eight times on a patch, which in hindsight
is the expected answer.) The next two sections find what does.

## Two implementation findings from the wiring

**`hyppm.chunked.run_chunk` is not `jax.jit`-traceable.** Under an active `jit` trace every `jnp`
operation yields a tracer even on concrete inputs, and `run_chunk` internally calls
`kernelsplit.refit_composite_ratio` (which does `onp.asarray` on a `jnp` result) and
`driver.bullfrog_schedule` / `driver.conformal_time_increments` (whose values are then passed to
`int()`/`float()`). `jax.grad` alone is fine -- it traces only the differentiated arguments, so
those schedule quantities stay concrete -- which is why every previous `run_chunk` gradient in
this project worked and why this had never surfaced. It matters now because it rules out `pmap`
for the chunk loop.

Half of it is fixed: `run_chunk` gained a purely additive `correction_coeffs=None` parameter
(`hyppm/chunked.py`), letting a jitted caller resolve the composite-ratio fit once outside the
trace and pass three Python floats in; `None` reproduces the previous behaviour exactly. Making
the SCHEDULE injectable the same way is the remaining piece and is the obvious next small change
to this module.

**The chunk loop runs eagerly, spread across GPUs by device commitment.** With `pmap` unavailable,
each chunk's inputs are `device_put` to its own GPU and every host read is deferred to the end of
the sweep, so JAX's asynchronous dispatch overlaps the eight chunks across the node's four GPUs.
Eager costs little because all the heavy inner work -- the substep relaxation -- is already inside
`lax.scan`. The line search evaluates the loss FORWARD-ONLY on rejected trials and pays for a
backward pass only on the accepted step, which at this cost per gradient is the difference between
a tractable and an intractable experiment.

---

# Does the 1528-nat two-basin barrier survive at production scale? NO.

`PHASE_RESULTS.md` measured the barrier at `RES=64 / BOX=200`: a line scan between the
truth-basin and recon-basin minima found `-lnP` peaking `+1577` in between, i.e. two genuine local
minima separated by `1528` nats above the shallower one. That number carries a lot of this
track's weight -- `exp(-1528)` is why vanilla HMC cannot leave whichever basin it starts in, which
is why MAP-for-parameters is disqualified and why two chains give disjoint CIs. It had never been
tested anywhere else, and there were three specific reasons it might not transfer: `BOX=200` at
`cs=c` is `43.7` box crossings against `8.74` at `L=1000`; the noise-to-signal ratio per mode is
different; and `RES=64` has `~64x` fewer modes than `RES=256`.

## First attempt, and why it was the wrong experiment

`investigations/barrier_scan_production.py` line-scans `-lnP` between the TRUE field and the saved
cold-start chunked MAP, using the same domain-decomposed likelihood the inference used. It
reproduces that likelihood exactly: at `t = 1` the RES=512 scan returns `-lnP = 1.821126e+09`
against the inference run's own recorded final loss of `1.821126e+09`, to every printed digit --
a useful confirmation that the scan harness and the inference evaluate the same function.

| | `-lnP(truth)` | `-lnP(saved MAP)` | between |
|---|---|---|---|
| RES=256, `N_P=4` | `8.390268e6` | `1.244618e8` | monotonic |
| RES=256, `N_P=8` | `8.390270e6` | `1.206768e8` | monotonic |
| RES=512, `N_P=8` | `6.711145e7` | `1.821126e9` | monotonic |

**The saved reconstruction is not a local minimum.** Its `-lnP` is `14-27x` the truth's, and the
line to the truth is downhill all the way -- the cold start had simply not finished descending in
16 iterations. (`-lnP(truth) = 8.39e6` is `0.5 N` for `N = 256^3` and `6.71e7` is `0.5 N` for
`N = 512^3`, exactly as a chi-squared at the truth should be, so the truth endpoint is right and
it is the other endpoint that is not a minimum.) Scanning from a point still on a slope measures
the slope. Useful negative, wrong experiment.

## The faithful version

`investigations/barrier_two_basins.py` reproduces the original structure: two MAP arms on the SAME
data, `arm C` from `s = 0` (cold, what a real analysis has) and `arm T` from `s = d2s(delta_L)`
(the oracle basin), both run to convergence with the identical optimizer, then a line scan between
the two converged points, extended past both ends so each can be checked minimal ALONG the scan
direction rather than merely an endpoint of the segment.

Steepest descent could not do this -- the cold arm has to fall by a factor `~55` on a
`16.8`-million-dimensional badly conditioned problem and was still descending steeply at the
budget, which is exactly how the first attempt went wrong. Both arms use Polak-Ribiere+ nonlinear
CG with a growing/backtracking line search and restarts every 50 iterations, 200 iterations each.

## Result: ONE basin. The line between them is monotonically downhill.

    converged:  cold  -lnP = 8.678625e6
                truth -lnP = 7.527979e6        (cold - truth = +1.1506e6)
    |s_cold - s_truth| = 94.945                (|s_truth| = 101.2)

| `t` | `-lnP` | | `t` | `-lnP` |
|---|---|---|---|---|
| -0.2500 | 7.564661e6 | | +0.5000 | 7.843921e6 |
| -0.1250 | 7.530101e6 | | +0.6250 | 8.003945e6 |
| **-0.0625** | **7.524978e6** | | +0.7500 | 8.196465e6 |
| **0.0000** (truth arm) | **7.527976e6** | | +0.8750 | 8.421333e6 |
| +0.0625 | 7.539132e6 | | **+1.0000** (cold arm) | **8.678627e6** |
| +0.2500 | 7.621109e6 | | +1.1250 | 8.968414e6 |
| +0.3750 | 7.716299e6 | | +1.2500 | 9.290560e6 |

    peak between   = 8.545936e6 at t = 0.938   (BELOW the shallower endpoint)
    BARRIER above the shallower minimum = -1.3269e5 nats
    monotonic between the endpoints: True  ->  ONE basin

**There is no barrier at production scale.** `-lnP` falls monotonically over the entire segment
from the cold arm's point to the truth arm's; the "peak in between" is simply the value nearest
the cold endpoint, `1.33e5` nats BELOW it. The two endpoints behave differently past their own
ends, and that difference is the substance of the result:

* the truth arm IS a minimum along the direction -- `-lnP` rises going out to `t = +0.0625` and
  also rises going back past `t = -0.125`, with the turning point at `t ~ -0.07`, essentially on
  top of it;
* the cold arm is NOT -- continuing past `t = 1` the energy keeps rising (`8.819e6` at `1.0625`),
  so the only downhill direction along this line points at the truth basin.

The cold arm **stalled**; it did not converge into a separate basin. Its gradient norm was small
(`|g| = 3.7e5`) and its line search could no longer make progress, yet a straight line to a point
`1.15e6` nats deeper is downhill the whole way. That is a conditioning failure, not a topological
one -- and the optimizer study in the next section identifies exactly the ill-conditioned
directions responsible, and fixes them.

## What this changes

**The `1528`-nat barrier does not transfer from `RES=64 / BOX=200` to `256^3 / 1 Gpc/h.** The
project's single largest correctness risk -- "a single chain reports a tight credible interval
around a wrong answer, and `exp(-1528)` means it can never escape" -- is not reproduced at
production scale on this measurement. Combined with the estimator section above, the consequence
is direct: a field chain warm-started from the MAP is not obviously trapped, which is the exact
condition deliverable A needed.

**Scope, stated plainly.** This is one realization, one noise seed, and a STRAIGHT-LINE scan --
the same criterion the `RES=64` experiment used, so the comparison is like-for-like, but a line
scan cannot exclude a barrier along some other path between the two points. The two arms also
differ by `1.15e6` nats in depth, so the cold start does end up in a materially worse place than
the oracle start; what has been ruled out is that a *barrier* is what keeps it there. The
mechanism that actually keeps it there is measured next.

---

# The low-`k` instability is the OPTIMIZER, and the fix is already in this project's own record

The barrier scan says the cold arm STALLED rather than falling into a second basin: small gradient
norm, no line-search progress, yet a straight line to a point `1.15e6` nats deeper is downhill the
whole way. That is a conditioning failure, and `chunk_grad_lowk.py` says where it lives -- the
chunked gradient at `k ~ 2 k_F` is only `0.58` correlated with the monolithic one and `2.5x` too
large in amplitude. The whitening preconditions the PRIOR; nothing preconditions the likelihood's
own badly-scaled long-wavelength directions.

## Two levers, measured as a 2x2 and then some

Same mock, same noise seed, same truth, same buffer, `RES=256`, `N_P=8`, 30 iterations, eight
500 Mpc/h cores. `elliptic` is where the 2LPT and HEFT-operator solves are done (inside each
periodic patch, as `chunk_infer_parallel.py` does, or on the whole box); `opt` is the optimizer.
`min last10` is the minimum of `min eta(k<0.3)` over the final ten iterations -- the statistic
that matters, because the final-iterate value is a lottery when the shell oscillates. `#<0.9`
counts iterations whose `eta` would have FAILED the gate.

| elliptic | optimizer | final `-lnP` | `eta` final | **`eta` min last10** | `#<0.9` of 30 |
|---|---|---|---|---|---|
| patch | steepest descent *(the status quo)* | `7.121e7` | 0.9938 | **0.5427** | 12 |
| patch | CG (Polak-Ribiere+) | `1.961e7` | 0.9997 | **0.7569** | 12 |
| global | steepest descent | `6.775e7` | 0.9876 | **0.7792** | 6 |
| global | CG | `1.358e7` | 0.9987 | **0.9474** | 4 |
| global | **L-BFGS (m=10)** | **`1.057e7`** | 0.9944 | **0.9749** | 5 |
| global | Adam, `lr = 0.02` | `1.162e9` | 0.1712 | **-0.1016** | 30 |
| global | Adam, `lr = 0.002` | `2.386e7` | 0.9926 | **0.9834** | 6 |

**The optimizer is the dominant lever: a factor `6.7` in the objective** (`7.12e7 -> 1.06e7`)
between the status quo and L-BFGS at the same iteration count. Steepest descent with a
multiplicative line search is simply the wrong tool on a problem this badly conditioned, and every
chunked-MAP number in this project to date was produced with it.

**The elliptic domain is a real second lever, and it is not redundant with the first.** At fixed
optimizer it roughly halves the count of failing iterations (`12 -> 6` under steepest descent,
`12 -> 4` under CG) and moves the late-window minimum (`0.5427 -> 0.7792`, `0.7569 -> 0.9474`).
It is cost-neutral, not cheaper: 30 iterations take `745 s` patch-local against `734 s`
whole-box. Building the operators once on a volume `8x` larger is a wash against building them
eight times on a patch.

**Cost, so the objective column is read correctly.** Every arm takes essentially the same time
per iteration (`663-745 s` for 30 iterations) EXCEPT L-BFGS, which takes `959 s` because it
evaluates the gradient at the accepted point in addition to the line-search trials. At equal WALL
TIME rather than equal iterations, CG and L-BFGS are a tie -- L-BFGS reaches `1.383e7` at the
iteration where its clock matches CG's final `1.358e7`. The `6.7x` gap over steepest descent is
real at either accounting; the gap between CG and L-BFGS is not.

**Adam is a clean cautionary result rather than a failure of the method.** At a scale-free-looking
`lr = 0.02` it diverges outright -- `-lnP = 1.16e9`, `eta` negative, `T((2,0,0)) = 11.1` at its
worst -- and at `lr = 0.002` it is perfectly serviceable and has the SECOND-most-stable late
window of anything tested (`0.9834`). A method with no line search has no protection against
exactly the over-amplified low-`k` direction that is the problem here; the two runs differ only
in one number.

**Retraction of a mid-session claim.** Earlier in this session the `r((2,0,0)) = -0.2946`,
`T = 2.33` recorded for the 16-iteration RES=512 run was read as structural blindness of the
periodic patch to core-commensurate axis modes. It is not. Run for 30 iterations the patch-local
pipeline recovers that mode (`r = 0.9947`), and with CG it reaches `r = 0.9989`. What is real is
that the direction is badly conditioned, that the recorded value was taken at an arbitrary point
of a violent oscillation, and that the periodic-patch elliptic solve makes the conditioning
measurably worse. The structural-blindness reading was wrong and is withdrawn.

**Standing consequence for how `eta` is reported.** In every configuration the lowest shell
oscillates for tens of iterations, so a single-iterate `eta` is not a measurement of the pipeline.
Report `eta` as a minimum over a late window (the last ten iterations here), and treat a
final-iterate pass with a bad late-window minimum as a failure, not a pass. The RES=512 run's
recorded `min eta(k<0.3) = 0.9607 PASS` is exactly such a case: its lowest shell had been at
`+0.408` five iterations earlier.

---

# The step / `k_max` anneal, applied here: the anneal does NOT pay, and the BAND does

`LADDER_RESULTS.md` sec 9 had already settled how to anneal in this project, and its conclusion is
a rule rather than a result:

> **slave `k_max` to whatever makes the current model differ from the production one -- mesh, step
> count, or both -- and verify it by measuring `T(k)` rather than assuming a sufficiency factor.**

There, annealing the BullFrog step count `s` from 1 to 8 against a FIXED production band was
catastrophically worse than not annealing (`cos(dphi)` `0.41/0.34/0.13` against the fixed-`s`
control's `0.91/0.88/0.64`), because a coarse-`s` model under-transfers (`T(s=1) = 0.51` at
`k ~ 0.7`, `0.37` near Nyquist) and this project's standing `T(k)` prior-arbitrage rule then says
the MAP will inflate `delta_L` by `~1/T` there, pay the finite quadratic prior penalty and pocket
the likelihood gain. Slaving the band, `k_max(s) = k_final * s / N_max`, fixed it and produced the
first arm in that investigation to BEAT a direct solve.

`investigations/chunk_infer_anneal.py` ports that construction to the chunked MAP. The chunked
chi^2 is a real-space sum over disjoint cores, so the band is applied to the ASSEMBLED global
residual instead,

    -2 lnL  =  || F_kmax ( M(delta_L) - d ) ||^2 / sigma^2 ,     M = assembled core models

with a smoothstep taper (a hard cut rings, as sec 3 of that file measured). The cores stay
independent and couple only through one global filter; the gradient is `F^2 (M - d)/sigma^2`
sliced back onto each core. Two `pmap` sweeps per evaluation -- forward to build `M`, then
`grad(sum(model * cotangent))` per chunk, which IS the VJP -- because eight backward tapes do not
fit at once and recomputing the forward is the cheaper side of that trade.

## Step 1: measure `T(k; s)`, as the rule requires. It is ~1, so there is nothing to anneal.

`T(k; s) = sqrt(P_s / P_{N_max})` at the truth field, `RES=256`, 1 Gpc/h, production band
`k_final = k_Nyq/4 = 0.2011`:

| rung | band `k <= k_final s/8` | `T` in band | `T` at `k_final` |
|---|---|---|---|
| `s=1` | 0.0251 | 1.0022 | 1.1048 |
| `s=2` | 0.0503 | 1.0019 - 1.0042 | 1.0576 |
| `s=4` | 0.1005 | 1.0008 - 1.0074 | 1.0248 |

**The transfer deficit that made the anneal necessary at `RES=128 / L=250` is absent here.** There,
`T(s=1)` fell to `0.37`; here it is `1.002` in band and never worse than `1.10` even at the full
production band edge. The reason is not subtle -- this configuration's band is a much smaller
fraction of Nyquist in a 4x larger box, and `CLAUDE.md`'s own `N_P` sweep already recorded that
`mean(P_ratio)` in the science band is "flat/excellent across `N_P = 4..64`". A coarse rung here
is therefore not a cheaper approximation to an easier problem; it is the SAME problem with a
needlessly narrow band.

## Step 2: run it anyway, against an equal-iteration control

Both arms: `RES=256`, eight 500 Mpc/h cores, whole-box elliptic solves, L-BFGS, 60 iterations,
identical mock and noise seed, identical band-limited likelihood at the final rung.

| | rungs | final `-lnP` | `eta(k<0.3)` final | min over last 10 | wall |
|---|---|---|---|---|---|
| **anneal** | `s = 1,2,4,8` @ `10,10,10,30` | `4.878e5` | 0.9986 | 0.9981 | 672 s |
| **control** | `s = 8` @ `60` | **`1.102e5`** | **1.0000** | **0.9998** | 717 s |

**The control wins by `4.4x` in the objective at essentially the same cost.** Per-mode recovery at
the final iterate:

| `(|n|)` | `lambda` | anneal `r` | anneal `T` | control `r` | control `T` |
|---|---|---|---|---|---|
| `(1,0,0)` | 1000 | 0.9984 | 1.0140 | **0.9999** | 1.0038 |
| `(1,1,0)` | 707 | 0.9997 | 0.9979 | **1.0000** | 0.9991 |
| `(1,1,1)` | 577 | 0.9996 | 1.0003 | **1.0000** | 0.9974 |
| `(2,0,0)` | 500 | 0.9962 | 0.9918 | **1.0000** | 0.9977 |
| `(2,1,0)` | 447 | 0.9981 | 1.0065 | **1.0000** | 1.0007 |
| `(2,1,1)` | 408 | 0.9937 | 1.0000 | **1.0000** | 1.0035 |
| `(2,2,0)` | 354 | 0.9989 | 0.9969 | **1.0000** | 1.0031 |

Both are good; the anneal is uniformly slightly worse, and it got there having spent 30 of its 60
iterations constraining only `k < 0.1`. **This is sec 9's rule returning a correct "do not anneal
here", for a measured reason rather than an assumed one** -- and it is worth noting that the same
rule would have caught the `RES=128` failure in advance, had `T(k; s)` been measured first.

## Step 3: the finding that matters -- the BAND-LIMITED LIKELIHOOD is the fix

The control arm above is not just "the anneal's control". It is the same configuration as the
best unbanded run (whole-box elliptic, L-BFGS, `RES=256`, `N_P=8`) with ONE change: the likelihood
is restricted to `k <= k_Nyq/4` instead of being a full real-space chi^2. That change removes the
low-`k` oscillation completely.

| likelihood | `eta` min over last 10 | iterations with `eta < 0.9` | worst per-mode `r` |
|---|---|---|---|
| full real-space chi^2 | 0.9749 | 5 of 30 | 0.9681 at `(1,0,0)` |
| **band-limited, `k <= k_Nyq/4`** | **0.9998** | **2 of 60** (both in the first five) | **0.9999** |

The `eta` trace tells the story directly. Unbanded, the lowest shell swings for the whole run.
Band-limited:

    +0.99 +0.98 +0.98 +0.85 +0.65 +0.99 +1.00 +0.99 +0.98 +0.94 +1.00 +1.00 ... +1.00

-- one early transient at iterations 4-5 and then flat at `1.00` for fifty consecutive iterations.

**The mechanism is this project's own standing `T(k)` prior-arbitrage rule, applied to the band
rather than to a nuisance parameter.** An unbanded chi^2 asks the MAP to fit residual at `k` where
the forward model's own transfer is not 1 and its phase accuracy is degraded -- outside the band
where `R_nyq = 4` was validated. The chain buys likelihood there by inflating `delta_L`, and
because the forward model is nonlinear that inflation couples back down and destabilises the
long-wavelength directions. Restricting the likelihood to the band the forward model is actually
validated in removes the arbitrage at its source. Every chunked-MAP result in this project before
this section used an unbanded real-space chi^2.

## Recommended configuration for the chunked MAP

1. **Band-limit the likelihood to `k <= k_Nyq/4`** (this project's own `R_nyq = 4` convention),
   applied to the assembled global residual with a smoothstep taper. This is the single biggest
   effect measured here.
2. **L-BFGS** (`m = 10`) with a growing/backtracking line search; CG is a close second and Adam is
   fine at `lr ~ 0.002` but has no protection against a mis-scaled direction.
3. **Whole-box elliptic solves**, sliced per chunk -- a real second-order improvement in
   conditioning, at the same wall-clock cost as rebuilding them inside every patch.
4. **Do not anneal the step count** at this configuration, and do not take that on faith at any
   other: measure `T(k; s)` first. It costs one forward sweep per rung.
5. **Report `eta` as a minimum over a late window**, never a single final iterate.

---

# Production-scale confirmation, and consolidated state of the chunked MAP

## The recommended configuration, at `RES=384` / 1 Gpc/h

`investigations/chunk_infer_anneal.py`, `CA_RES=384 CA_RUNGS=8 CA_ITERS=30 CA_OPT=lbfgs
CA_F32=1 CA_CHUNK=150000`, four GPUs, eight 500 Mpc/h cores, `N_P=8`, band-limited to
`k <= k_Nyq/4 = 0.3016`, whole-box elliptic solves, L-BFGS:

    GATE eta(k) >= 0.90 for k < 0.3 :  min = 0.9997   PASS
    min eta over the last ten iterations = 0.9976
    iterations with eta < 0.9: 3 of 30, all within the first eleven
    30 iterations in 811 s (25 s/iteration), r_W = 1.0000 across the band

`eta` per iteration:

    +0.99 +0.95 +0.96 +0.84 +0.99 +0.99 +0.83 +0.99 +0.99 +0.98 +0.86 +1.00 +1.00 +1.00 +0.99
    +0.98 +1.00 +1.00 +1.00 +0.97 +1.00 +1.00 +1.00 +1.00 +1.00 +1.00 +1.00 +1.00 +1.00 +1.00

Per integer wavevector at the final iterate:

| `(|n|)` | `lambda` [Mpc/h] | modes | `r` | `T` |
|---|---|---|---|---|
| `(1,0,0)` | 1000.0 | 5 | **1.0000** | 0.9934 |
| `(1,1,0)` | 707.1 | 8 | 0.9995 | 0.9761 |
| `(1,1,1)` | 577.4 | 4 | 0.9999 | 1.0002 |
| `(2,0,0)` | 500.0 | 5 | **0.9999** | 0.9874 |
| `(2,1,0)` | 447.2 | 16 | 0.9997 | 1.0235 |
| `(2,1,1)` | 408.2 | 12 | 0.9987 | 0.9814 |
| `(2,2,0)` | 353.6 | 8 | 0.9995 | 0.9655 |
| `(3,0,0)` | 333.3 | 5 | **1.0000** | 1.0127 |
| `(3,1,0)` -- `(3,1,1)` | 316-302 | 12-16 | 0.9999-1.0000 | 0.99-1.00 |

`(2,0,0)` -- the mode that read as `r = -0.2946`, `T = 2.33` at the start of this session -- is
recovered at `r = 0.9999` with `T = 0.9874`, and the whole low-`k` sector sits between `0.9987`
and `1.0000` in phase and within `3.5%` in amplitude. The transient in the first eleven iterations
is the only remaining instability, and it never recurs.

**Memory, stated because it constrains the next step.** `RES=512` OOMs in this configuration: the
whole-box elliptic fields and a `320^3` patch backward tape do not fit on the same device.
Casting those fields to float32 (`CA_F32=1` -- the dynamics is float32 already, so nothing
downstream loses precision), `chunk_size = 150000` and
`XLA_PYTHON_CLIENT_ALLOCATOR=platform` together make `RES=384` fit with room; `RES=512` needs
either the ghost-mesh-decoupling treatment or the global fields held off the replica devices.

## Consolidated

Four things were asked for; here is where each landed.

**(1) Wire `run_chunk` into the chunked MAP.** Built (`chunk_infer_openbc.py`), validated
end-to-end at RES=64, and in the process found that `hyppm.chunked.run_chunk` is not
`jax.jit`-traceable at all -- only `jax.grad`-traceable -- which had never surfaced because every
prior use differentiated without jitting. `run_chunk` gained a purely additive
`correction_coeffs` parameter that fixes half of it. But the controlled A/B says the open boundary
is **not** what the low-`k` problem needed: the elliptic-solve DOMAIN is the part that matters,
and moving those two solves to the whole box (`chunk_infer_globalpsi.py`) captures it at the same
cost as the status quo.

**(2) Does the 1528-nat barrier survive at production scale?** **No.** Two CG-converged arms at
`256^3` / 1 Gpc/h, cold and truth-started, are separated by a monotonically downhill line -- the
peak between them sits `1.33e5` nats BELOW the shallower endpoint. The cold arm stalls rather than
occupying a second basin.

**(3) Write down the estimator.** Two estimators for two deliverables: marginalized posteriors
(with `b` integrated in closed form) for cosmology, the field MODE scored with `eta(k)` for
reconstruction. Production-scale measurement shows field-profiling bias reaching **49,509 sigma**
(against `50-113 sigma` at `RES=64`) with `b_lap = -21.26` -- Neyman-Scott gets worse with more
data, not better -- and that marginalizing `b` at a fixed field moves it by `4e-4`, so the field
remains the dominant nuisance.

**(4) Why the low-`k` shell was unstable, and the fix.** Not structural blindness (that reading is
retracted). It is conditioning, and two levers fix it, measured:

| change | effect |
|---|---|
| steepest descent -> **L-BFGS** | `6.7x` lower objective at equal iterations |
| patch-local -> **whole-box elliptic solves** | half as many failing iterations, same wall cost |
| full chi^2 -> **band-limited to `k <= k_Nyq/4`** | oscillation gone: `eta` min over last 10 `0.9749 -> 0.9998` |
| step-count anneal | **does not pay here** -- `T(k;s) ~ 1.002` in band, nothing to anneal |

The band restriction is the largest single effect and it is this project's own standing `T(k)`
prior-arbitrage rule applied to the likelihood's support rather than to a nuisance parameter: an
unbanded chi^2 asks the MAP to fit residual where the forward model's transfer is not 1, the chain
buys likelihood there by inflating `delta_L`, and the nonlinear forward model couples that back
down into the long-wavelength directions. Every chunked-MAP result in this project before this
session used an unbanded real-space chi^2 and a line-searched steepest descent.

## What is now open

* `RES=512` in the recommended configuration -- a memory problem with two named routes, not a
  physics one.
* `PHASE_INFERENCE.md` P3.2: Poisson noise at `n_bar = 1.5e-4`. Everything above has `r_W = 1.0000`
  across the band, so the gate is strong as a pipeline test and says nothing about performance
  where the Wiener bound is far below unity, which is the regime real data lives in.
* The barrier result is one realization, one seed, one straight-line scan. It is the same
  criterion the `RES=64` measurement used, so the comparison is like-for-like, but a second seed
  would be cheap insurance on a conclusion this load-bearing.
* Whether the open boundary (`chunk_infer_openbc.py`) buys anything once the band and the
  optimizer are fixed. It was built for a problem that turned out to have a cheaper cause; its
  value now is an open question rather than a settled one.

---

# CG + the `k_max` anneal at RES=384, and the open-BC chunked forward tested carefully

Three things, run together: the anneal repeated with CG (cleaner than L-BFGS, and the two were a
tie at equal wall time) at production resolution; animations in the house style; and the first
real test of `hyppm.chunked.run_chunk` inside the inference loop.

## 1. The anneal loses again, at a second resolution and with a second optimizer

`investigations/chunk_infer_anneal.py`, `RES=384` / 1 Gpc/h, eight 500 Mpc/h cores, `N_P=8`,
whole-box elliptic solves, band-limited likelihood, **CG**, 60 iterations, identical mock and
noise seed:

| | rungs | final `-lnP` | `eta(k<0.3)` final | min over last 10 | wall |
|---|---|---|---|---|---|
| anneal | `s = 1,2,4,8` @ `10,10,10,30` | `7.508e6` | 0.9935 | 0.9727 | 2580 s |
| **control** | `s = 8` @ `60` | **`1.746e6`** | **1.0000** | **0.9981** | 2807 s |

`4.3x` in the objective, against `4.4x` for the same comparison at `RES=256` with L-BFGS. Per
integer wavevector at the final iterate:

| `(|n|)` | `lambda` | anneal `r` | anneal `T` | control `r` | control `T` |
|---|---|---|---|---|---|
| `(1,0,0)` | 1000.0 | 0.9836 | 0.9150 | **1.0000** | 1.0039 |
| `(1,1,0)` | 707.1 | 0.9997 | 0.9952 | **1.0000** | 0.9989 |
| `(1,1,1)` | 577.4 | 0.9982 | 1.0409 | **1.0000** | 1.0007 |
| `(2,0,0)` | 500.0 | 0.9832 | 0.9749 | **1.0000** | 0.9993 |
| `(2,1,0)` | 447.2 | 0.9767 | 1.0064 | **1.0000** | 1.0013 |
| `(2,1,1)` | 408.2 | 0.9916 | 1.0094 | **1.0000** | 0.9997 |
| `(2,2,0)` | 353.6 | 0.9924 | 1.0389 | **1.0000** | 0.9975 |
| `(2,2,1)` | 333.3 | 0.9777 | 1.0604 | **1.0000** | 1.0014 |
| `(2,2,2)` | 288.7 | 0.9987 | 1.0262 | **1.0000** | 1.0005 |

**The control recovers every low-`|n|` mode at `r = 1.0000` with amplitudes inside `0.4%`.** That
is the best chunked-MAP reconstruction this project has produced, and the configuration is the one
recommended in the previous section with CG substituted for L-BFGS.

### Why, measured rather than argued -- twice

The transfer check at `RES=384` reproduces `RES=256` almost exactly: `T(k; s) = 1.0013` (`s=1`),
`1.0010-1.0039` (`s=2`), `1.0008-1.0072` (`s=4`) INSIDE each rung's band, and `1.105 / 1.058 /
1.025` at the full production band edge. **There is no step-axis transfer deficit to exploit at
1 Gpc/h**, so a coarse rung is not a cheaper approximation to an easier problem -- it is the same
problem with a narrower band, and the iterations spent there are simply iterations not spent on
the real objective.

Worth noting the SIGN: at `LADDER_RESULTS.md` sec 9's configuration the coarse-`s` model
UNDER-transferred (`T(s=1) = 0.51` at `k ~ 0.7`, `0.37` near Nyquist), which is what created the
prior arbitrage the band slaving fixed. Here it slightly OVER-transfers (`1.105` at the band
edge), consistent with `CLAUDE.md`'s own `N_P` sweep finding that amplitude improves from `N_P=4`
to `16` and plateaus. Same rule, opposite sign, same verdict: do not anneal without measuring.

### The rung transitions themselves cost something

In-band `eta` for the annealed arm across its 60 iterations shows the damage arriving at each
transition, not between them:

    rung 0 (s=1): +1.00 x10                        clean
    rung 1 (s=2): +0.95 +0.99 +0.99 +1.00 ...      small dip on entry
    rung 2 (s=4): +0.94 +0.72 +0.71 +0.76 +0.84 +0.91 +0.97 +1.00 +1.00 +1.00
    rung 3 (s=8): +0.66 +0.99 +1.00 +0.99 +0.81 +0.88 +0.89 +0.84 +0.83 +0.99 ...

Each time the band opens, the converged solution is suddenly wrong at the newly admitted modes and
CG's conjugacy is stale; the arm spends several iterations recovering `eta` it already had. The
control's in-band trace has two dips in the first six iterations and then sits at `+1.00` for the
last forty. **The anneal is not merely unnecessary here -- the transitions are actively
destructive**, which is the mirror image of sec 9's result, where the transitions were the only
thing making the path work.

### Animations

`investigations/chunk_infer_anneal_render.py`, house style (2x2, inch-placed panels, `Delta T/T`
on a symmetric scale, log-`k`, faded history, PRD serif). One addition, and it is the point of
animating an anneal: **the fitted band moves.** Everything above the current `k_max` is shaded out
and the marker slides right as the rungs advance, so "the model is only asked about modes it can
reproduce, and the ask widens" is visible rather than inferred -- the same device sec 9 used for
its schedule bar. The bottom-right panel plots `eta(k)` rather than bare `r(k)`, per
`PHASE_INFERENCE.md` sec 8.

* `chunk_infer_cg384anneal.{gif,webm}` -- the anneal, where the shaded band retreats in four steps.
* `chunk_infer_cg384control.{gif,webm}` -- the recommended configuration; `eta` flat at `1.00`
  across the whole band and `Delta T/T` flat at zero, with the early transient visible in the
  faded history.

(`libx264` is not built into this node's `ffmpeg`; VP9/`webm` plus the GIF are written instead of
`mp4`. Cosmetic, but it changes the file extension every other animation in this project uses.)

## 2. The open-BC chunked forward in the inference loop: it works, and it is 13.6x too slow

`investigations/chunk_infer_openbc.py` at `RES=128` / 1 Gpc/h, eight 500 Mpc/h cores, `N_P=8`,
CG, open Dirichlet boundaries with whole-box 2LPT ghosts on a factor-2 decimated mesh, particle
inflow BC, `warmstart_step0 = 1000`:

| iteration | `-lnP` | `min eta(k<0.3)` | wall |
|---|---|---|---|
| 0 | `5.517e7` | 0.9799 | 622 s |
| 1 | `5.397e7` | 0.9853 | 694 s |
| 2 | `3.137e7` | 0.9822 | 410 s |
| 3 | `2.279e7` | 0.9504 | 398 s |

**It converges, and it reaches `eta ~ 0.98` on the first iteration.** Nothing structural is wrong
with the wiring. But at `~400-700 s` per iteration against `~4 s` for the buffered-periodic patch
at the same resolution, it cannot be run to convergence, and this comparison is the honest reason
to prefer the periodic patch today.

### Where the cost goes, attributed rather than guessed

`investigations/openbc_cost_probe.py` times ONE chunk's forward with one thing changed at a time,
on an otherwise idle GPU:

| configuration | forward |
|---|---|
| `run_chunk`, production defaults | 6.95 s |
| `warmstart_step0 = 0` | 6.93 s |
| inflow BC off (`shell_width = 0`) | 7.19 s |
| both off | 6.95 s |
| **buffered-periodic patch (jitted, float32)** | **0.51 s** |

    open-BC / periodic forward ratio = 13.6x
    warm-start share  =  0.2%          inflow-BC share  =  -3.5% (i.e. nil)

**Neither of the two features that look expensive costs anything measurable.** The `1000` extra
open-BC relaxation substeps are `0.2%`; the particle-inflow BC is inside the noise. The entire
`13.6x` is the structural remainder: float64 throughout (the periodic patch is float32),
DISCO-DJ's `scatter`/`gather` instead of the project's fused scanned primitives, a whole-box
2LPT-ghost scatter plus FFT Poisson solve once per BullFrog step, and -- the one that gates all
the others -- **`run_chunk` cannot be `jax.jit`-wrapped**, so none of it fuses and `pmap` is
unavailable for the chunk loop.

That last point makes the fix concrete rather than open-ended: `run_chunk` calls
`kernelsplit.refit_composite_ratio`, `driver.bullfrog_schedule` and
`driver.conformal_time_increments` internally and all three convert `jnp` results to numpy or
Python scalars, which is legal under `jax.grad` but not under an active `jit` trace.
`correction_coeffs` (added this session) fixes the first. Making the SCHEDULE injectable the same
way would make the whole function jittable, which is the prerequisite for every other saving here.

### Issues found while testing, recorded

1. **`run_chunk` is `jax.grad`-traceable but not `jax.jit`-traceable.** Root cause of the cost
   above; half fixed via `correction_coeffs`, the schedule is the remaining half.
2. **The open-BC arm uses an UNBANDED real-space chi^2**, because it was written before the band
   finding. Its `eta` numbers are therefore not directly comparable to the banded runs above, and
   retrofitting the band needs the assemble/cotangent restructure `chunk_infer_anneal.py` uses.
   Stated so the `0.95-0.98` is not read against the control's `1.0000`.
3. **The first cost probe was contention-polluted** and gave a warm-start share of `17%` with a
   `9.0x` ratio; rerun on an idle GPU it is `0.2%` and `13.6x`. Per-feature timings on a shared
   GPU are not measurements.
4. **A `$HOME` quota wall** killed one arm mid-save earlier in this session. Bulky field output now
   goes to `$SCRATCH` with symlinks from `results/`.
5. **`dL_true_{128,384}.npy` had to be built** (exact Fourier truncation of the cached 512 field)
   -- the truth cache only held 64/256/512.
6. **RES=512 does not fit** in the banded whole-box-elliptic configuration; `RES=384` needs
   `CA_F32=1`, `chunk_size = 150000` and `XLA_PYTHON_CLIENT_ALLOCATOR=platform` together.
7. The stale queued batch job (`58247220`) would have run the superseded unbanded/steepest-descent
   script and was cancelled.

## Recommendation, unchanged and now confirmed at RES=384 with CG

Band-limited likelihood at `k <= k_Nyq/4`, whole-box elliptic solves, nonlinear CG, fixed
`N_P = 8`, no anneal. `eta(k<0.3) = 1.0000`, every low-`k` mode at `r = 1.0000`. The open boundary
is a correctness improvement with no demonstrated benefit at this configuration and a `13.6x`
cost; revisit it once `run_chunk` is jittable, or in a geometry where the periodic patch is
genuinely inadmissible (a real lightcone), which is where it was always meant to go.

---

# Pushing the band to `k = 0.6`, and promoting the BullFrog loop so this stops recurring

Every band-limited result above sits at `k_max = k_Nyq/4` -- the validated 1%-phase band, and also
deep enough in the quasi-linear regime that the reconstructions look Gaussian, because at those
scales they ARE. `CA_KMAX` now overrides that convention deliberately. At `RES=384` / 1 Gpc/h,
`k = 0.6` is `0.497 k_Nyq`; at `RES=512` it is `0.373 k_Nyq`.

## 1. The anneal loses a THIRD time -- and this time there was something to anneal

The `k=0.3` sections attributed the anneal's failure to there being no step-axis surrogate bias to
exploit (`T(k;s) = 1.002-1.007` in band). At `k = 0.6` that is no longer true:

| rung | band | `T` in band | **`T` at `k = 0.6`** |
|---|---|---|---|
| `s=1` | 0.0750 | 1.0024 | **1.2773** |
| `s=2` | 0.1500 | 1.0015-1.0138 | **1.1086** |
| `s=4` | 0.3000 | -- | **1.0374** |

A `27.7%` over-transfer at the band edge is exactly the kind of surrogate bias `LADDER_RESULTS.md`
sec 9's band slaving exists to protect against. The anneal still loses, `RES=384`, CG, 60
iterations each, identical mock:

| | final `-lnP` | `eta(k<0.3)` final | min over last 10 | wall |
|---|---|---|---|---|
| anneal `s=1,2,4,8` | `4.468e7` | 0.9999 | 0.9797 | 2596 s |
| **control `s=8`** | **`1.140e7`** | 0.9999 | **0.9925** | 2658 s |

`3.9x` in the objective, against `4.3x` at `k=0.3`/RES=384 and `4.4x` at `k=0.3`/RES=256.
**This corrects the earlier attribution.** The anneal does not fail for want of a transfer deficit
to exploit -- it fails because the rung transitions themselves cost more than the deficit is
worth. Three configurations, two resolutions, two optimizers, two bands, same verdict.

## 2. The control at `k = 0.6`: `r(k) >= 0.9966` into the nonlinear regime

`r(k)` against the true initial field at the final iterate:

| `k` | 0.03 | 0.13 | 0.23 | 0.33 | 0.43 | 0.53 |
|---|---|---|---|---|---|---|
| `r` | 1.0000 | 1.0000 | 0.9999 | 0.9996 | 0.9990 | **0.9966** |

Phase agreement better than `0.997` out to `k = 0.53`, i.e. `10-12 Mpc/h` wavelengths, using a
band `2x` past this project's own validated `R_nyq = 4` convention. The `T(k)` cost of leaving
that band is real but confined to the taper: `Delta T/T` is flat at zero through `k ~ 0.4` and
falls to `-0.24` only in the outermost bin, where the smoothstep is already rolling the likelihood
off.

## 3. Animations

`investigations/chunk_infer_anneal_render.py` gained two things this round. The bottom-right panel
now plots the **true `r(k)`** rather than `eta(k)`: with `r_W = 1.0000` across this band the two
are numerically the same curve, and `r` is the one a reader can interpret without also being told
the bound. And a second field mode was added, because the panel that was being shown could never
have displayed what it was being asked for:

> the field being inferred is `delta_L`, the INITIAL field, which is Gaussian by construction. It
> looks smooth at any band because it is smooth. Nonlinear structure lives in the EVOLVED field.

So `FIELD="model"` renders the noisy `z=0` data against the forward-evolved model at the current
iterate, which does show filaments and knots, and shows them matching. Four animations, in
`results/p_suite/`:

* `chunk_infer_nl384control_model.webm` -- **the headline**: data vs model at `k_max = 0.6`,
  visibly nonlinear, `r(k)` flat at 1.00 across the band.
* `chunk_infer_nl384control_dl.webm` -- the same run in initial-field space.
* `chunk_infer_nl384anneal_{model,dl}.webm` -- the annealed arm, where the shaded band retreats in
  four steps and the rung transitions are visible as jumps in both panels.

(A first attempt at the model mode rendered a solid block: the HEFT-weighted density has mean `~1`
and a zero-centred colour scale saturates it. It plots the contrast about the data's own mean.)

## 4. `hyppm/bullfrog.py` -- the three traps that kept recurring, fixed once

Three separate failures in this session traced to the same place: every script hand-rolls its own
BullFrog step loop, and each one re-inherits the same defects.

**Trap 1: the unrolled loop leaks memory through `jax.checkpoint`.** Measured compile-only
(`investigations/chunk_grad_memory_probe.py`) at `RES=512` / `304^3` patches -- per-chunk gradient
temp:

| `N_P` | unrolled loop | + `optimization_barrier` | **`lax.scan`** |
|---|---|---|---|
| 1 | 11.62 GiB | 11.62 GiB | 8.27 GiB |
| 2 | 13.61 | 13.61 | 4.92 |
| 4 | 18.84 | 18.84 | 6.59 |
| 8 | **26.90** | **26.90** | **9.94** |
| slope | ~2 GiB/step | ~2 GiB/step | 0.84 GiB/step |

`2.7x` at `N_P=8`. **The barrier is a clean null -- identical to the byte at every `N_P` -- so the
growth is genuine liveness, not XLA scheduling.** `SUMMARY.md` sec 16 diagnosed this mechanism
once ("it grew only because the loop was an unrolled Python `for`") and sec 17 fixed it in one
harness; the fix was never promoted, so every subsequent script re-acquired the bug. That is what
made `RES=512` impossible: both `k=0.6` arms died with an identical `Failed to allocate 16.33 GiB`,
and the annealed one ran `N_P = 1, 2, 4` cleanly before dying on entering `N_P = 8`.

**Trap 2: a schedule resolved inside a traced function makes it un-`jit`-able.**
`driver.bullfrog_schedule` calls `onp.asarray` on a `jnp` result and `driver.subcycle_counts`'
output reaches `int()`. Both are fine under `jax.grad`, which traces only the differentiated
arguments and leaves these concrete; both raise under `jit`, where every `jnp` op yields a tracer.
This is why `hyppm.chunked.run_chunk` was `grad`-traceable but not `jit`-traceable, which is why
`chunk_infer_openbc.py` had to run its chunk loop eagerly instead of under `pmap`, which is a
large part of why that arm measured `13.6x` slower.

**Trap 3: a Python float and a float64 array are not interchangeable.** In an unrolled loop
`deta_n[i]` is a Python float -- weakly typed, does not promote a float32 field. As a `lax.scan`
input it must be a real array, and a float64 one silently promotes the carry; the scan then fails
with `carry input and carry output must have equal types`, a message pointing nowhere near the
cause.

`hyppm/bullfrog.py` handles all three:

    sched = bullfrog.resolve(cosmo, a_ini, 1.0, n_p, dx, cs)   # Python scalars, crosses a trace
    carry = bullfrog.run_steps(sched, carry0, body, mode="auto")

`BullFrogSchedule` is frozen Python scalars, so a function taking one is jit-safe by construction;
`run_chunk` now accepts `schedule=` and **is `jax.jit`-traceable for the first time**.
`run_steps` chooses `lax.scan` or the unrolled loop, applies the uniform-`m` substitution itself
when a scan needs one (there is no way to ask for a scan and silently get a wrong substep count),
prices it up front via `schedule.uniform_m_cost`, and casts the per-step scalars to the carry's own
narrowest float so trap 3 cannot recur.

**The uniform-`m` substitution, verified rather than inherited** (`verify_step_scan.py`,
`RES=128`, `N_P=8`): forward `1.6e-5` max relative, gradient `9.5e-6`, `|grad|` ratio `0.999999`,
correlation `0.99999994`. Cost: forward `1.96x` (the substep count really does rise `2.30x`), but
**gradient `0.85x`** -- the scan's backward beats eight unrolled checkpointed backward passes. For
an inference loop, which is gradient-dominated, the scan is cheaper AND `2.7x` smaller.

**Gated**, each test pinned to a failure this project actually hit:
`tests/test_u_bullfrog_loop.py` (5 tests: schedule fidelity and elapsed-time preservation; jit
traceability; scan-vs-loop forward and gradient; the dtype trap; and the memory SLOPE, so the
2 GiB/step leak cannot return silently) and `tests/test_v_run_chunk_jit.py` (3 tests: a golden
value pinning the default `run_chunk` path, jit-with-schedule agreeing with eager, and an explicit
xfail documenting that jit without a schedule still fails). All 8 pass.

## 5. What chunk size is best at `k = 0.6`, and for multi-Gpc boxes

The substep count per chunk is set by `dx` and elapsed time (`8614` at `RES=512`, `N_P=8`) and is
**independent of chunk size**, so the only chunk-size cost is buffer overhead,
`(1 + 2b/L_core)^3`. Against that, per-chunk gradient memory scales as `NL^3` and sets the
LARGEST chunk that fits. Compile-only sweep at `RES=512` / 1 Gpc/h, physical buffer held at
`46.9 Mpc/h`, per-chunk budget `38 - 6 = 32 GiB` (the whole-box elliptic fields, the assembled
model, the cotangent and the data are resident too):

| `N_chunk` | `L_core` | `NL` | overhead | loop | **scan** | fits? |
|---|---|---|---|---|---|---|
| 1 | 1000 Mpc | 560 | 1.308x | 173.40 GiB | 67.39 GiB | no |
| **2** | **500 Mpc** | **304** | **1.675x** | 27.74 GiB | **10.78 GiB** | **yes** |
| 4 | 250 Mpc | 176 | 2.600x | 5.40 GiB | 2.11 GiB | yes |
| 8 | 125 Mpc | 112 | 5.359x | 1.40 GiB | 0.64 GiB | yes |

**`N_chunk = 2`, i.e. 500 Mpc/h cores, is optimal, and the answer does not change with box size.**
At fixed `dx` a multi-Gpc box keeps 500 Mpc/h cores and simply has more of them, so the buffer
overhead stays at `1.675x` and cost scales exactly with volume:

| box | RES | `N_chunk` | cores | overhead | cost / gradient |
|---|---|---|---|---|---|
| 1 Gpc/h | 512 | 2 | 8 | 1.675x | 1x |
| 2 Gpc/h | 1024 | 4 | 64 | 1.675x | 8x |
| 4 Gpc/h | 2048 | 8 | 512 | 1.675x | 64x |
| 10 Gpc/h | 5120 | 20 | 8000 | 1.675x | 1000x |

Two honest caveats. The loop's nominal `27.74 GiB` would also "fit" the `32 GiB` budget on paper,
and it did not -- the real run failed on a `16.33 GiB` peak allocation. So the scan's value here
is not that it changes the optimal chunk count at this buffer, it is that it makes that chunk
count actually run, with `3x` headroom instead of none. And the overhead is strongly buffer-
dependent: at `b = 100 Mpc/h` the same 500 Mpc/h core costs `2.74x` rather than `1.675x`, so the
buffer width is the more valuable knob to shrink -- which is a question about accuracy, measured
next.

### The accuracy half: chunk size moves the LOW-`k` end only, and bigger is better there too

Three decompositions, `RES=384`, `k_max = 0.6`, CG, compared at matched iteration 19:

| decomposition | buffer | overhead | `-lnP` | `eta(k<0.3)` | `r(0.03)` | `r(0.18)` | `r(0.48)` |
|---|---|---|---|---|---|---|---|
| 8 cores of 500 Mpc/h | 83 Mpc/h | 2.370x | `2.346e8` | 0.9729 | 0.9728 | 0.9997 | 0.9894 |
| **8 cores of 500 Mpc/h** | **42 Mpc/h** | **1.588x** | **`2.086e8`** | **0.9803** | 0.9820 | 0.9997 | 0.9894 |
| 64 cores of 250 Mpc/h | 83 Mpc/h | 4.630x | `2.595e8` | **0.8257 FAIL** | 0.8257 | 0.9999 | 0.9921 |

**Chunk size is irrelevant above `k ~ 0.18` and decisive below it.** All three agree to
`0.9985-0.9999` at `k = 0.18` and to `~0.989` at `k = 0.48`; they differ only at the lowest shell,
where the 250 Mpc/h cores fail the gate outright (`0.8257`). That is the expected place for a
decomposition to hurt -- long-wavelength fidelity -- and it means the `k = 0.6` band itself imposes
no chunk-size requirement at all. **So there is no cost/accuracy trade-off to balance: bigger
cores are better on both axes**, which is the same direction `CLAUDE.md` already recommends,
now measured in the band where nonlinear structure lives.

**The buffer can be thinned.** Halving it (`83 -> 42 Mpc/h`) costs nothing measurable at this band
-- `eta` `0.9729 -> 0.9803`, the same `r(k)` everywhere above the lowest shell -- while saving
`1.49x` in cells. Since overhead is `(1 + 2b/L_core)^3`, buffer width is the cheaper knob than
core size, and at `k = 0.6` it has room.

**The cost model is confirmed directly**: the two 1-GPU arms differ only in decomposition, and
`6657 s / 2163 s = 3.08x` against a predicted overhead ratio of `4.630/1.588 = 2.92x`.

**Two confounds, stated because they make the other wall-time comparisons invalid.** The
`buf 83` reference ran on 2 GPUs with the UNROLLED step loop; the other two ran on 1 GPU with the
SCAN loop (which costs `1.96x` in the forward). Only the two 1-GPU/scan arms are comparable to
each other on time, and only those are quoted above. And all three are 20-iteration comparisons:
the lowest shell is the slowest-converging direction in every run in this file, so part of the
`0.8257` may be convergence rather than a floor -- the ordering is robust, the magnitude at that
one shell is not.

### Recommendation for a multi-Gpc box at `k = 0.6`

Largest core that fits -- **500 Mpc/h at `dx = 1.953`, with the `lax.scan` step loop** (`10.78 GiB`
per chunk gradient, against `27.74` unrolled, which does not survive the real run) -- with a
**thin buffer, `~40-50 Mpc/h`**. Overhead `1.59x`, independent of box size; the box gets more
cores, not bigger ones, so cost scales exactly with volume. Do not go below 500 Mpc/h cores to
save memory: it costs `2.9x` in wall time and breaks the lowest shell.

## 6. RES=512 at `k = 0.6` -- the run the loop fix made possible

The configuration that OOM'd twice with the unrolled step loop (identical
`Failed to allocate 16.33 GiB` in both arms), rerun with `CA_STEP_LOOP=scan`, `304^3` patches,
CG, 60 iterations, 2 GPUs:

    GATE eta(k) >= 0.90 for k < 0.3 :  min = 0.9987   PASS
    min eta over the last ten iterations = 0.9844      60 iterations in 10859 s

| `k` | 0.031 | 0.130 | 0.229 | 0.328 | 0.427 | 0.526 | **0.575** |
|---|---|---|---|---|---|---|---|
| `r(k)` | 0.9987 | 1.0000 | 0.9999 | 0.9999 | 0.9997 | 0.9994 | **0.9988** |
| `Delta T/T` | +0.2% | +0.3% | -1.5% | +0.0% | -2.6% | +0.4% | -3.0% |

**`r(k) >= 0.9988` across the ENTIRE band out to `k = 0.575`, with amplitudes inside `3%`.** This
is the best reconstruction this project has produced, at production resolution, on a band chosen
to contain nonlinear structure rather than to avoid it. It is also strictly better than the same
band at `RES=384` (`r(0.53)`: `0.9994` vs `0.9966`), which is the expected direction --
`k = 0.6` is `0.373 k_Nyq` at 512 against `0.497` at 384, so the deposit and the force mesh are
both further from their own Nyquist.

Two things are worth separating here. The `lax.scan` step loop did not make this result more
accurate; it made it **exist**. And the result itself says the `R_nyq = 4` convention is
conservative for RECONSTRUCTION specifically: the forward model's own transfer degrades past it
(which is why the convention exists for accuracy claims against N-body), but a band-limited MAP
run out to `0.373 k_Nyq` still recovers phase to better than `0.999`. Those are different claims
about the same number and only the second one is being made.

Animations: `results/p_suite/chunk_infer_nl512scan_{dl,model}.webm`.

---

# The mock was a LINEAR universe: every chunked-MAP number above is measured on a 37.8x-weakened IC

Reported after a direct user challenge ("I still see no non-linear structure in these animations")
that turned out not to be about rendering at all.

## The bug

`chunk_infer_parallel.py` normalises its truth field with

    dL_true = dL_true * (0.05 / std(dL_true))

and every chunked-MAP script in this track inherited the line. The cached Quijote unit-growth
`delta_L` has `std = 1.8879` at RES=512, so that rescale **divides the real universe by `37.8x`**.

| | `sigma(delta)` at z=0 | skewness | `max delta` | cells with `delta > 10` |
|---|---|---|---|---|
| `sigma_IC = 0.05` (every run above) | 0.058 | +0.21 | +0.30 | 0.000% |
| **true amplitude** | **7.30** | **+69.3** | **+1594** | **1.635%** |

The rescaled mock is a linear universe. It has no halos, no sharp filaments and no voids because
at that amplitude none can form -- confirmed visually at native resolution with no interpolation,
no resampling and no smoothing anywhere in the path
(`results/p_suite/ic_amplitude_zoom_comparison.png`, `investigations/chunk_infer_zoom_render.py`):
the same 250 Mpc/h window, same slice, `128^2` cells at `dx = 1.95 Mpc/h`, 4 device pixels per
cell, is blobby and Gaussian on the left and a cosmic web on the right.

## What it invalidates

**Every `eta` gate pass and every `r(k)` in the sections above was measured on a forward model
that was very nearly linear, and a near-linear forward model is far easier to invert than the real
one.** Rerunning the identical configuration (`RES=512`, `k_max = 0.6`, CG, scan step loop,
whole-box elliptic solves) at the true amplitude:

    GATE eta(k) >= 0.90 for k < 0.3 :  min = 0.2514   FAIL        (linear mock: 0.9987 PASS)
    r(k) = 0.906 at k=0.031,  0.157 at k=0.328,  0.008 at k=0.575  (linear mock: >= 0.9988 throughout)

So the headline `r(k) >= 0.9988 across the entire band to k = 0.575` does NOT stand as a statement
about this pipeline on a realistic field. It stands only as a statement about a linear one. The
same is true of the `eta` gate passes at RES=256/384/512, the anneal-vs-control comparisons, and
the chunk-size accuracy table -- all of them were run on the weakened mock. The COST results
(memory, the `lax.scan` step loop, the jit speedup, the buffer-overhead model) are unaffected: they
do not depend on the field's amplitude.

One candidate explanation was tested and ruled out rather than assumed: the Gaussian likelihood is
NOT mis-specified by the heavy tail in an obvious way -- the chi-squared share of the worst cells
is identical in the two mocks (`1.3%` in the top `0.1%` of cells, `8.5%` in the top `1%`), because
the residual at the truth is Gaussian by construction in both. The difficulty is the forward
model's own nonlinearity, not the noise model.

## Fixed, and made the default

All three inference scripts now take the IC amplitude from an environment variable defaulting to
the field's OWN amplitude (`CA_SIGMA_IC` / `CI_SIGMA_IC` / `CG_SIGMA_IC`, `0` = true); setting
`0.05` reproduces the old near-linear behaviour for comparison. Each prints the amplitude it is
using at startup, so a run can no longer be silently linear.

## The animation that would have caught this

`investigations/chunk_infer_ic_z0_render.py` puts both fields in ONE frame -- truth `delta_L` and
the reconstruction on top, the z=0 data and the forward model below -- instead of the previous
renderers' separate `dl` and `model` files. Looking only at the `dl` animation shows a field that
is Gaussian by construction and smooth at any band, which is exactly the observation that should
have prompted this check much earlier. Each row carries its own stretch (`log10(1+delta)` for the
density, symmetric linear for `delta_L`), and nothing is interpolated or resampled.

At the true amplitude, iteration 29, 250 Mpc/h zoom: the truth `delta_L` has structure at every
scale and the reconstruction has recovered a handful of the largest peaks; the z=0 data is a
filamentary web with real shot-noise speckle (at `dx = 1.95 Mpc/h` with `512^3` particles many
cells are genuinely empty) and the forward model has found the brightest filaments and nothing
else. That is what `r = 0.906 / 0.157 / 0.008` looks like.

## Where this leaves the track

The pipeline's ENGINEERING is in good shape and independently verified. Its ACCURACY on a
realistic field is now an open question with one data point: 30 cold-start CG iterations at true
amplitude reach `eta = 0.25`, with the objective still falling steadily when the budget ran out
(`1.700e9 -> 1.562e9` over the last ten iterations). That is consistent with "nowhere near
converged" and does not yet distinguish it from "this configuration cannot converge". A longer run
inside the VALIDATED band (`k_max = 0.3`, i.e. `R_nyq = 4` rather than the deliberately-past-it
`0.6`) is the right next measurement, and is running.

---

# §21. The calibration checks, and the smaller defect they immediately found

Two things came out of building `hyppm/calibration.py` properly rather than declaring the rule and
moving on. The first is a methodology point about the checks themselves; the second is a real, if
much smaller, calibration defect in the truth field that the checks caught on their first run.

## 21.1 A check that cries wolf is a check that gets ignored

The first version of the module flagged a perfectly correct `RES=64` field on both of its tests:

```
IC amplitude: cached std=0.8362, scale=1 -> std=0.8362  (TRUE amplitude)
WARNING: AMPLITUDE MISCALIBRATION -- sigma_8 = 0.7073 vs cosmology 0.8340 (ratio 0.8480)
WARNING: mock at z=0 has skewness +1.52 < 2.0: this is a LINEAR field
```

Neither warning was real. `sigma_8` is defined at `R = 8 Mpc/h` and a `dx = 15.6 Mpc/h` grid
genuinely lacks power that contributes to it; skewness scales with the linear amplitude at the
cell scale, which varies by more than `2x` across this project's resolutions. This matters more
than a cosmetic annoyance: the whole reason the `37.8x` bug survived is that its warnings were
indistinguishable from ordinary noise in a suite nobody had reason to trust on any single line.
A gate with false positives at half the resolutions in use reproduces that failure exactly.

Three fixes, each removing the confound rather than widening a tolerance:

**(a) Band-limited reference for `sigma_8`.** Compare against what THIS grid's own target `P(k)`
predicts (`calibration.expected_sigma_R`), not the cosmology's full number:

| RES | measured `sigma_8` | full `sigma_8` ref | **band-limited ref** | ratio (full) | **ratio (band-limited)** |
|---|---|---|---|---|---|
| 64  | 0.7073 | 0.8340 | 0.6962 | 0.848 | **1.0159** |
| 256 | 0.8185 | 0.8340 | 0.8098 | 0.982 | **1.0107** |
| 512 | 0.8187 | 0.8340 | 0.8105 | 0.982 | **1.0101** |

Resolution-independent by construction. The historical bug still reads `0.051`, so the `20x`
discrimination is untouched.

**(b) Mode-count-aware band tolerance.** `sigma_8` is one number dominated by `k <~ 0.2`; a
high-k amplitude error passes it. `report_band_amplitude` checks `P_field/P_target` per k-band,
but the lowest bin has `~150` modes where the expected scatter is `sqrt(2/N) ~ 8-12%` -- a flat
`10%` tolerance flags cosmic variance every time (`RES=64` lowest bin: ratio `1.192`, `147`
modes, a `~1.6 sigma` fluctuation). Tolerance is `max(tol, 3 sqrt(2/N_modes))`.

**(c) The skewness floor must come from the cosmology, not the field.** This is the load-bearing
one, and the obvious implementation is wrong: scaling the floor off `std(delta_L)` rescales the
threshold along with the bug and catches nothing. `calibration.floor_from_target` takes it from
`build_p_target_grid(res, boxsize)` -- a pure function of grid and cosmology, which never touches
the field under test -- as `0.2 * S3_TREE * sigma_lin_cell` with `S3_TREE = 34/7`:

| case | skew | floor | verdict |
|---|---|---|---|
| `RES=512` correct  | `+69.3` | 1.83 | passes, `38x` margin |
| `RES=512` bugged   | `+0.21` | 1.83 | **fails, as it must** |
| `RES=64` correct   | `+1.52` | 0.81 | passes, `1.9x` margin (tight end) |
| `RES=64` rescaled  | `+0.10` | 0.81 | **fails** |

A fixed `min_skew = 2` catches the bug but false-positives at `RES=64`; a field-derived floor
never false-positives and never catches anything. Only the cosmology-derived floor does both.

**Honest scope.** Against a UNIFORM rescale, the evolved-field check's discriminating power comes
entirely from (c), because a rescaled IC produces a genuinely self-consistent weakly-nonlinear
field whose REDUCED skewness is correct: `S_3 = skew/sigma` is `3.07` for the `RES=64` true field
and `3.58` for the rescaled mock. Tree-level PT says `S_3` is amplitude-independent, and it is.
`sigma_8` is the primary gate; the skewness check is an independent second line that also catches
"the dynamics never ran". Gated by `tests/test_w_amplitude_calibration.py`, 7 tests, all passing.

## 21.2 What the band check found on its first run: a `sinc(k dx)` deficit in the truth field

Turned on `dL_true_512`, the band check flagged `P_field/P_target = 0.892` at `k = 0.516`, where
`sigma_8` reads a clean `1.010`. This is real. `investigations/chunk_infer_parallel.py:169-174`
builds the truth as a **2-point central-difference divergence** of Quijote's `disp_IC`:

```python
d += (onp.roll(disp[..., a], -1, axis=a) - onp.roll(disp[..., a], 1, axis=a)) / (2 * (BOX / 512))
```

whose Fourier symbol is `sinc(k dx)`, not `ik`. Confirmed rather than guessed -- computing that
symbol's exact 3D shell average on the grid and dividing it out:

| `k` | measured `P_f/P_t` | FD symbol `<T^2>` | measured / FD |
|---|---|---|---|
| 0.150 | 1.0330 | 0.9817 | 1.0523 |
| 0.323 | 1.0012 | 0.9212 | 1.0869 |
| 0.516 | 0.8924 | 0.8130 | 1.0976 |
| 0.713 | 0.7383 | 0.6723 | 1.0981 |
| 0.912 | 0.5698 | 0.5189 | 1.0981 |
| 1.112 | 0.4069 | 0.3718 | 1.0945 |
| 1.312 | 0.2683 | 0.2455 | 1.0930 |
| 1.512 | 0.1617 | 0.1481 | 1.0919 |

The last column is **flat at `1.09-1.10` across a factor of 5 in `k`**, over which the deficit
itself runs `0.92 -> 0.16`. The FD symbol accounts for the entire `k`-dependence; the residual
constant is the field's own `~4.5%` amplitude offset, consistent with the low-k bins reading
`1.03` and `sigma_8` reading `1.010`. (A CIC mass-assignment window fits the numbers roughly and
was the first reading -- it is wrong: nothing is scattered anywhere in that code path.)

**Impact, stated plainly and not inflated.** At `k <= 0.3` the deficit is at or under a few per
cent, so every `k_max = 0.3` run -- including both currently-running arms -- is unaffected. At
`k = 0.6`, `k_final` for the nonlinear config, the truth field carries `0.81` in power, i.e.
`~10%` in amplitude, LESS than the whitened prior assumes. That is a genuine prior/truth mismatch
of the "prior arbitrage" class CLAUDE.md already carries a standing rule about, and it is two
orders of magnitude smaller than the `37.8x` bug -- a calibration refinement, not a second
invalidation.

**Built and verified, but not made the default.** `chunk_infer_parallel.py` now takes
`CI_DIV=spectral`, which computes `ik . psi` instead and caches under its OWN key
(`dL_true_{RES}_spectral.npy`), so the two never collide and switching costs no rebuild of the
other. Verified on a synthetic Zel'dovich field with a KNOWN `delta`: the spectral path recovers
it to `1.000000` in power at every k and `2.7e-15` in real space, while the FD path reproduces
the deficit (`0.97 -> 0.16` across the band, matching the `0.1617` measured on the real field at
the top bin almost exactly -- an independent confirmation of both the diagnosis and the fix). The
`ik` symbol is ambiguous at a Nyquist plane for a real field, so those planes are zeroed
explicitly; that is `0.6%` of modes, all at `k_Nyq = 1.61`, far above `k_max <= 0.6`.

Default is left at `fd` ONLY because flipping it invalidates `dL_true_*.npy` under two running
arms. **Use `CI_DIV=spectral` for any new accuracy claim at `k >= 0.6`.**

## 21.3 A startup diagnostic OOM'd the production run it was meant to protect

Wiring the checks in cost three crashed launches of the `rc_control` arm, which is worth recording
because the mechanism is general and the first diagnosis was wrong.

The first crash (iteration 7) was self-inflicted in an obvious way: running `pytest` on gates U/V
grabbed GPU 0 while a production job was using it. That is the already-known "per-feature timings
on a shared GPU are not measurements" rule in its harsher form -- **do not run GPU work of any
kind, including tests, while a production arm is on the node.**

Crashes two through four all landed at `build_operators_jax` in iteration 0 with
`RESOURCE_EXHAUSTED ... allocate 1.00GiB`. **The first two diagnoses were both wrong, and the
sequence is worth recording because the wrongness had a shape.**

*Wrong diagnosis 1*: the block calls `whitened_fourier_coords.build_p_target_grid`, which is a
pure function of `(res, boxsize, cosmology)` but computes on device (two `res^2 x (res/2+1)`
float64 `jnp` arrays, `1.08 GiB` at RES=512, plus a DiscoDJ object's own buffers). Plausible, and
the size even matched. An explicit `.delete()` on the returned arrays did not fix it.

*Wrong diagnosis 2*: so cache the quantity to disk and skip the device computation entirely. That
is a genuinely better structure and it is kept -- `p_target_{RES}_{BOX}.npy`, generated once with
`JAX_PLATFORMS=cpu` -- but **it did not fix the OOM either.** Crash four was identical.

*What it actually was*, measured rather than reasoned: a `jax.live_arrays()` probe printed around
the block showed device bytes going **`cuda:0 = 1.00 GiB` before the checks to `2.00 GiB` after**
-- exactly the 1.00 GiB the allocator then failed to find. The calibration functions are numpy,
and they were being handed `dL_true`, which is a **`jnp` array**. Passing a device array to a
host-side numpy diagnostic leaves a second full-size copy resident. The field is `512^3` float64:
`1.00 GiB`, once for the device original and once more for the diagnostic's view of it.

**Fix**: run the checks on the host array *before* it is transferred --

```python
_d_host = _d * scale                 # numpy, host
cal.assert_linear_amplitude(_d_host, ...)
cal.report_band_amplitude(_d_host, ...)
dL_true = jnp.asarray(_d_host)       # device transfer AFTER the checks
del _d_host
```

and `onp.asarray(model_clean)` for the evolved-field check, which had the identical trap.

**Standing rule this adds**: a diagnostic that runs before the main loop must not allocate on the
accelerator -- and "numpy function, therefore host-side" is NOT sufficient to guarantee that. If
it is handed a device array it will silently double that array's residency. Pass host arrays to
host-side checks explicitly, and if a diagnostic needs a quantity that is a pure function of the
run's own static configuration, cache it to disk rather than computing it on device.

### 21.3b The OOM itself is UNRESOLVED, and the doubling above was not its cause

**Correction, and the reason this subsection exists separately: the `1.00 GiB` doubling is real
and worth fixing on its own merits, but it does NOT explain the `rc_control` failures.** Seven
measured probes, all at `RES=512 / N_chunk=2 / k_max=0.3` on two otherwise-idle A100-40GB:

| probe | change | result |
|---|---|---|
| `probe_on` | calibration on, device array passed | OOM, `2.00 GiB` live |
| `probe_fix` | checks moved to the host array | OOM, `1.00 GiB` live |
| `probe_alloc` | `XLA_PYTHON_CLIENT_ALLOCATOR=platform` | OOM |
| `probe_memfrac` | `XLA_PYTHON_CLIENT_MEM_FRACTION=.95` | OOM |
| `probe_off` | amplitude + band checks skipped | OOM |
| `probe_ramp` | cheap `N_P=1` warm-up rung first | **OOM at `N_P=1`** |
| `probe_bare` | `CA_CALIB=0` -- every addition disabled | OOM |

Every one fails the same way: `6.50 GiB` live on `cuda:0`, then a `1.00 GiB` request refused
inside `build_operators_jax`'s FFT, during the FIRST `value_grad`. Meanwhile `rc_anneal` -- the
same script, the same `RES=512 / k_max=0.3 / N_P=8` computation, launched before these edits and
still running -- executes it fine on its own GPU pair at `35989 MiB`.

What the probes DO establish, and these are real findings:

* **The added diagnostics are exonerated.** `probe_bare` disables all of them and fails
  identically. Do not attribute this bug to the calibration work.
* **It is not the step count, the anneal ramp, or anything `N_P`-dependent.** `probe_ramp` failed
  at `N_P=1`, the cheapest configuration there is. The memory is spent in `global_pieces`, which
  builds the `512^3` tidal tensor under `jax.vjp` and is `N_P`-INDEPENDENT by construction.
* **It is not the allocator or the preallocation cap.** Both the platform allocator (no pool) and
  a raised `MEM_FRACTION` fail, so "BFC fragmentation" is not sufficient either.
* **It dies before any multi-device work.** GPU 1 sits at `433 MiB` while GPU 0 holds `30791 MiB`
  (exactly the 75% default) -- the failure is in the single-device global block, with roughly
  `24 GiB` of its own pool unused, which is not a simple capacity story.

The HLO peak WAS then measured (compile-only, no execution, `RES=512` float64), and it deepens
the puzzle rather than resolving it: `build_operators_jax` needs **`7.51 GiB`** for its gradient
(`temp 6.51` + `out 0.50` + `arg 0.50`) and `7.52 GiB` forward (`temp 4.02` + `out 3.00` +
`arg 0.50`). That is `N_P`-independent, consistent with `probe_ramp` dying at `N_P=1` -- but it
also **rules out "this block alone exceeds the card."** Live globals (`6.50`) plus this (`7.51`)
plus the assembled `M` and cotangent is on the order of `16-20 GiB`, comfortably inside the
`30791 MiB` pool the process actually held. So the refusal is not a straightforward capacity
story, and BFC fragmentation does not cover it either, since the platform allocator (no pool at
all) fails too.

Unexplained: why a fresh process refuses a `1.00 GiB` allocation with roughly `24 GiB` of its own
pool free, while a long-lived process doing the identical computation holds `35989 MiB` and
proceeds. Next things to try, none attempted: run on a fully idle node with all four GPUs
(removes the competing process and halves the per-device chunk load); `CA_F32=1`, which the script
already supports and which halves this block's cost; or an HLO `memory_analysis()` of the WHOLE
`value_grad` rather than this one block, which is the obvious remaining gap -- the `7.51 GiB`
above is the piece the traceback names, not the peak of the function that actually fails.

**Method note, which is the real lesson of this whole subsection**: FIVE plausible,
well-motivated hypotheses were advanced and disproved here -- `build_p_target_grid`, the
disk-cache, the device-array doubling, allocator fragmentation, and the preallocation cap -- and
the first three each cost a multi-hour relaunch before being tested. The cheap instruments (a
ten-line `jax.live_arrays()` probe; a two-minute `CA_CALIB=0` A/B; `CA_ITERS=2` instead of `60`)
settled each question in minutes and should have come first, every time. **When a memory
diagnosis is a guess, measure before spending a production launch on it -- and build the A/B
switch before the third guess, not after the sixth.**

---

# §22. The chunk-face seam in the MAP harness: measured, and structurally explained

Raised from a rendered figure (the `z=0` density of a reconstruction shows a bright cross at the
`x = y = 500` chunk faces), then chased quantitatively rather than tuned away. Two things came out
of it, one cosmetic and one structural.

## 22.1 The metric

On the `z=0` density slab, `d[i] = mean_y |rho[i+1,y] - rho[i,y]|`, reported as
`d(face) / median(d)`. A ratio of `1` means the face is indistinguishable from anywhere else in
the box. The RATIO, not the raw value, because a smoother field has smaller differences
everywhere and raw numbers are not comparable between a truth field and a band-limited fit.
`investigations/seam_vs_buffer.py`, one buffer per process (`CA_BUF` is read at import).

## 22.2 It is a buffer-width effect, monotonically

Reconstruction field, `RES=256`, `N_chunk=2`, `L_core = 500 Mpc/h`:

| buffer | 46.9 Mpc/h | 70.3 | 101.6 | 125.0 |
|---|---|---|---|---|
| seam/interior, x | 6.999 | 5.291 | 3.511 | 2.501 |
| seam/interior, y | 8.362 | 6.006 | 3.986 | 3.003 |
| interior `\|d rho\|` | 0.0328 | 0.0334 | 0.0336 | 0.0341 |

The interior baseline is flat to `4%` across the sweep, so the ratio falls because the SEAM
shrinks, not because the reference moves. The decay is roughly `1/b`: reaching `ratio ~ 1` would
need `b ~ 300 Mpc/h`, an overhead of `(1 + 2b/L_core)^3 = 10.6x`.

## 22.3 Why it is conspicuous in the fit and not in the truth -- two separate reasons

|  | interior `\|d rho\|` | seam/interior | excess `= (ratio-1) x interior` |
|---|---|---|---|
| truth, `b=46.9` | 0.2023 | 1.330 | 0.067 |
| truth, `b=125`  | 0.2016 | 1.063 | 0.013 |
| fit, `b=46.9`   | 0.0328 | 6.999 | 0.197 |
| fit, `b=125`    | 0.0341 | 2.501 | 0.051 |

**(a) Contrast.** The fit's interior variation is `6x` smaller than the truth's, because the MAP
is band-limited (`P_fit/P_true = 0.0000` above `k = 0.32`). The identical defect is therefore
glaring against a smooth reconstruction and nearly invisible against a structure-rich truth --
which is why the artefact reads as a property of the FIT row.

**(b) It really is worse in the fit, by `3x` in absolute excess.** Not only a contrast effect.
The reconstruction's power sits at the largest scales (zero above `k = 0.32`, and only `28%` of
the truth's power even at `k = 0.05-0.1`), and long-wavelength modes are exactly what a small
patch reproduces worst -- this file's own Claim-B analysis already names `lambda -> infinity` as
the case no buffer width suppresses.

## 22.4 The structural cause: these patches are buffered-PERIODIC, not open

`chunk_infer_anneal.make_patch_dynamics` evolves each patch as a PERIODIC box of side
`BOX_L = NL * DX` -- `scatter_multi_scan(..., NL, BOX_L, ...)` and `gather_multi(..., NL, BOX_L,
...)` both wrap on `BOX_L`. **Each chunk's boundary therefore sees its own opposite face, not its
neighbour: the chunks are not communicating at all, and the buffer only dilutes the resulting
error.** This harness does not use `hyppm.chunked.run_chunk`'s open-BC + 2LPT-ghost +
particle-inflow machinery, which is this project's validated answer to exactly this problem and
which was measured elsewhere in this file to beat buffer-widening outright (`b=100` + inflow BC
better than `b=200` without it, on both `1-r` and `max|amp_ratio-1|`).

**Recommendation**: switch the MAP patch forward to the open-BC path rather than paying `10.6x`
volume for a buffer wide enough to hide a periodic wrap. Not done -- it changes the model the
inference differentiates, so it needs the usual regression ladder first, and both running arms
use the current path.

---

# §23. The CONTINUOUS anneal, on the open-boundary forward

## 23.1 Two different things are called "the anneal", and I built the wrong one first

* **Discrete rungs** -- jump `N_P` `1 -> 2 -> 4 -> 8`, each jump a discontinuous change of the
  model the optimizer is descending (`chunk_infer_anneal.py`,
  `chunk_infer_openbc_anneal.py`). LADDER_RESULTS.md sec 4 already measured the cost of exactly
  this: a discontinuous model change re-settles the optimizer into a worse basin.
* **Continuous homotopy** (LADDER_RESULTS.md sec 7, `smooth_step_schedule.py`) -- append a short
  step at the END of the schedule and let it grow while the others shrink until all are equal,
  then repeat. One scalar `s` in `[1, N_max]`, `N = floor(s)`, `t = s - N`:

      interval i < N :  (1 - t/(N+1)) / N     (existing steps, shrinking)
      interval N     :  t/(N+1)               (the new step, growing from zero)

`chunk_infer_openbc_smooth.py` is the second one, on the open-BC forward, with `k_max` slaved to
the SAME continuous `s` (`k_max(s) = k_final * s / N_max`) so the band moves continuously with the
model instead of stepping when it steps.

## 23.2 Schedule validation, at the production geometry

| check | result |
|---|---|
| integer `s` reproduces `bullfrog.resolve` (alpha, beta, ddrift1/2, all_a, all_D) | **`0.00e+00`**, `n = 1,2,4,8` |
| a new step is born and grows across `s = 2` | `[0.500, 0.500]` -> `[0.483, 0.483, 0.033]` |
| total field-substep budget along the path | invariant, `4307` at every `s` |

The realized `s` path at `N_max=8`, `N_STOPS=12` (fractions of the elapsed `D` interval):

    s=1.00  [1.000]
    s=1.64  [0.682, 0.318]
    s=2.27  [0.455, 0.455, 0.091]
    s=2.91  [0.348, 0.348, 0.303]
    ...
    s=8.00  [0.125 x 8]

`resolve_smooth` mirrors `bullfrog.resolve` with two substitutions: `bullfrog_schedule_smooth`
for the weights at fractional `s`, and `subcycle_counts_minfree` for the substep counts (the
`min_m >= 4` assertion is relaxed to `1` because the newly-appended step starts at ~zero length BY
CONSTRUCTION -- the assertion would fire on the intended state, not on an error; the CFL bound
itself is untouched).

## 23.3 The cost of continuity is COMPILE TIME, and it is not small

`run_chunk` bakes per-step substep counts into its trace, so each distinct `s` costs one XLA
compile of 8 per-chunk forwards plus 8 gradients. Measured at `RES=256`, `NL=192`:

**Per-iteration cost scales with `s`**, because `s` IS the number of BullFrog steps being
differentiated -- measured, `78 s/iteration` for the anneal at `s=1` (one step) against
`127 s/iteration` for the flat control at `s=8`. The first iteration at each new `s` additionally
pays that `s`'s compile: `348 s` at `s=1`, `512 s` at `s=8`.

These pull in opposite directions and the net is NOT obvious in advance: the anneal pays ~12
compiles instead of 1, but spends much of its budget on cheap low-`s` iterations the control
never gets. A first estimate assuming a common `78 s` steady state put the anneal `0.8 h` behind;
that estimate was wrong, because it took the anneal's own `s=1` rate for the control's. The real
totals are recorded below once both arms finish -- **the honest version of this table is measured,
not projected**, and the projection is left here only to mark the error.

## 23.4 How the comparison must be read

While `s < N_max` the anneal's band is NARROWER, so its in-band `r(k)` is measured on an easier
problem and is NOT comparable to the control's. `plot_smooth_vs_flat.py` therefore reports
`min_k r(k)` over the FULL final band for both arms at every iteration, and greys out the loss
trace wherever `s < N_max` because the two arms are not descending the same functional there.

Results pending -- both arms running at `RES=256`, open BC, buffer `125 Mpc/h`, true amplitude,
60 iterations each.

---

# 24. The anneal's first run was broken by MY optimizer change, and the substep question has an answer

Two things settled here, one a self-inflicted failure and one a real result. They are written up
together because the second is what makes the first worth fixing rather than abandoning.

## 24.0 RETRACTION, written after 24.1-24.4 and left in front of them deliberately

**24.1 below attributes the anneal's low-k amplitude inflation to the conjugate-gradient carry.
That attribution is WRONG and is retracted.** The carry is a genuine bug and the fix is kept
(a CG state is only meaningful within one objective), but it is not what produced the inflation.

The disproof is one number. Re-running the anneal with the carry FIXED still gives
`P_fit/P_true = 4.218` at `0.01-0.02` at **iteration 0** -- before any `(s, k_max)` change has
occurred, i.e. on the code path both arms share and where no carry is possible. The flat control,
same code, same `sv = 0` start, same step-size heuristic, gives `0.377` at its own iteration 0.
The arms differ at iteration 0 only in `k_max` (0.0503 vs 0.6) and `s` (2 vs 8).

**How I got it wrong, because the mechanism is the interesting part:** I called the flat control a
"controlled A/B" for the carry. It is not. The flat arm differs from the anneal in the carry
branch AND in the band schedule AND in the step count -- three differences, one contrast. I read
a real correlation (only the anneal takes the carry branch; only the anneal inflates) as
identification. **This is exactly the failure this repository already has a standing rule about,
committed while writing up an instance of it.** The fixed-bin measurement was right; the causal
claim attached to it was not licensed by the data I had.

**What is actually established:**
* the inflation is present from iteration 0 and is linked to BAND WIDTH or step count, not to the
  carry;
* it GROWS over iterations in the anneal (to `6.8` by iteration 10) and does not in the flat arm;
* the healthy-MAP shrinkage signature in 24.4 (`P < 1` everywhere) stands, and so does its use as
  a cheap standing check -- that part never depended on the causal claim.

**Leading candidate, NOT confirmed:** the initial step size is
`lr = 0.1*sqrt(sv.size)/|g|`, which fixes the first step's TOTAL whitened norm at `0.1*sqrt(N)`
independent of how many modes the band actually constrains -- nominally `9.28` per mode of
in-band amplitude at `k_max = 0.0503` against the prior's `1.0`, versus `0.239` at `k_max = 0.6`.
**But that model over-predicts the measured it-0 power ratio by ~100x** (predicted `1506`,
measured `11.2`), because the gradient is not uniform across the band and the line search
backtracks. Direction right, magnitude unexplained; it is a hypothesis, not a diagnosis, and the
step-size heuristic has NOT been changed on the strength of it -- doing so would also break
comparability with the already-completed flat control.

**The decisive experiment is the `k_max`-only arm** (`CS_KONLY=1`, section 25), which holds
`s = N_MAX` and anneals only the band. If its iteration 0 reads `~4.2` it is band width; if it
reads `~0.38` it is the step count. That arm was requested independently and settles this for
free, which is why no further restart was spent guessing.

**IT READS `4.218`. Band width, decisively.** The `k_max`-only arm runs `s = 8` -- the flat
control's own step count -- with `k_max = 0.0503` -- the anneal's own band -- and its iteration 0
reproduces the ANNEAL, not the control, on every fixed bin:

| bin | 0.01-0.02 | 0.02-0.05 | 0.05-0.10 | 0.10-0.20 |
|---|---|---|---|---|
| full anneal (`s=2`) `r` / `P` | +0.991 / **4.218** | +0.829 / 1.061 | +0.568 / 0.007 | +0.203 / 0.000 |
| `k_max`-only (`s=8`) `r` / `P` | +0.991 / **4.218** | +0.829 / 1.061 | +0.568 / 0.007 | +0.203 / 0.000 |
| flat control (`s=8`, `k=0.6`) | +0.991 / **0.377** | +0.953 / 0.194 | +0.878 / 0.054 | +0.588 / 0.008 |

Not merely similar -- identical to every printed digit, across two runs with DIFFERENT forward
models (`s=2, cs=0.25` vs `s=8, cs=1`) and different losses (`5.052e6` vs `5.138e6`), so these
are genuinely separate computations and not an accounting artifact.

**Why identical, and why that is a consistency check rather than a puzzle**: at iteration 0,
`sv = 0`, so the forward model is being linearised about a ZERO initial density. BullFrog is
constructed to reproduce linear/2LPT growth EXACTLY at any step count -- this project's own
long-standing premise -- so the Jacobian at `dL = 0` is the same linear growth operator whatever
`s` is. Step count cannot matter at the first step, and it does not. The band is the only thing
left that differs, and it accounts for the whole effect.

**Consequence for the step-size hypothesis**: it is now the surviving candidate rather than one
of two. It remains UNCONFIRMED in magnitude (the simple dof model over-predicts ~100x), but the
alternative it was competing with is eliminated. The indicated fix is a band-aware initial step
-- scale the first step by the dof the band actually constrains, not by `sv.size` -- calibrated
so the full-band case is unchanged, which would leave the completed flat control valid. NOT
attempted here: both anneal arms were already running the comparison that was asked for, and
changing the optimizer mid-comparison would have destroyed it.

## 24.1 The failure: carrying conjugate-gradient state across a change of objective

**(Read 24.0 first: the causal attribution in this section is retracted. The bug and the fix are
real; the claim that it caused the low-k inflation is not.)**

`chunk_infer_openbc_smooth.py` advanced `(s, k_max)` at nearly every iteration, and on each change
it re-evaluated `f` on the new objective but CARRIED the search direction `d` and left the stored
gradient `g`/`gg` at their values from the OLD objective. The comment justifying this argued that
the line search Armijo-checks every trial against the true new objective, so a stale direction
"can cost a halving but cannot produce an uphill move."

**That reasoning is true about the loss and irrelevant to the failure.** The loss did descend the
whole time. It descended toward an amplitude-inflated optimum.

Measured directly, on FIXED k-bins (never a widening band -- the widening-band statistic
`min_{k<k_max} r(k)` cannot distinguish a degrading fit from newly-admitted unfitted modes, which
is why the run's own log looked merely disappointing rather than broken):

| bin (h/Mpc) | modes | anneal `r` it 0 -> 16 | anneal `P_fit/P_true` it 0 -> 16 | flat control `r` it 0 -> 16 |
|---|---|---|---|---|
| 0.01-0.02 | 91 | **+0.99 -> +0.04** | **4.2 -> 6.0** | +0.99 -> +0.85 |
| 0.02-0.05 | 1056 | **+0.83 -> +0.48** | **1.06 -> 2.85** | +0.95 -> +0.91 |
| 0.05-0.10 | 7688 | +0.57 -> +0.79 | 0.007 -> 0.88 | +0.88 -> +0.88 |

Low-k power inflating 3-7x while `r` collapses is the **prior arbitrage** signature this project
already has a standing rule about -- and it happened INSIDE the band being fitted, not outside it.
The flat control, running the same optimizer code on the same data, holds `r = 0.85-0.91` in the
same fixed bins; it never takes the carry branch, because its `(s, k_max)` never changes. That is
the controlled A/B, and it points at the carry, not at the homotopy.

**Why the carry is wrong, stated once so it is not re-optimized away:** a conjugate-gradient state
is only meaningful within ONE objective. `beta` differences two gradients, and `d` is conjugate
with respect to the curvature that produced them. Across a change of `(s, k_max)` both are mixing
two different forward models. The fix is the standard one -- restart from steepest descent on the
new objective -- and it costs one extra gradient at each of the ~49 stops.

**The part worth internalising**: I introduced this change to remove a cost asymmetry (the anneal
was paying ~2 gradients per iteration against the control's 1, which would have shown up as a
property of the method in a cost comparison). The concern was legitimate. The fix traded
correctness for it, and the write-up asserted a safety property (`cannot produce an uphill move`)
that was true, load-bearing-sounding, and about the wrong quantity. **A guarantee about the loss
is not a guarantee about the estimate** -- an inflated-amplitude solution is a perfectly good
descent direction for a likelihood whose prior is the only thing objecting.

## 24.2 The real result: the substep budget, and the only lever that moves it

The premise behind `N_s` annealing -- that low-`s` rungs are cheap -- is **false as stated**. The
field-substep budget is INVARIANT along the homotopy: `m_n = round(Delta_eta_n / deta_max)` sums to
`eta_total / deta_max` however the elapsed conformal time is sliced. Measured: **4307 substeps at
every `s` from 2 to 8**, at both RES=128 and RES=256. This is the direct answer to "why is the
anneal taking longer" -- the `N_p` steps make nothing faster by themselves.

Two routes to making a rung genuinely cheaper, both measured:

**Route A -- fewer, longer substeps at fixed `cs`** (`m_substep_multiplier < 1`, the literal
"fixed substeps per BullFrog step" idea): **NON-FINITE at every multiplier and every `N_p`.** This
is a CFL violation by construction and is not rescued by `N_p` being small: `deta_max ~
safety*dx/(cs*sqrt(3))` depends only on `dx` and `cs` and knows nothing about the step count.

**Route B -- reduce `cs`**: `deta_max ~ 1/cs`, so the budget shrinks in exact proportion, with no
CFL violation at all. How far `cs` may be cut is set by RELAXATION, not stability: the chunk's
field must still reach the elliptic solution within one BullFrog step, `cs * Delta_eta_step >~
L_box`, i.e. `cs >~ L*N_p/eta_total = 0.1209*N_p` at this box. The rule `cs = N_p/N_MAX` sits 3%
above that bound, which is exactly what makes the speedup `8/s` and not something weaker.

**Verified at PRODUCTION resolution (RES=256, dx=3.906), not extrapolated** -- the criterion is
dx-independent by derivation, which is precisely the kind of plausible extrapolation that has
burned this project before, so it was measured at the resolution it will be used at:

| `N_p` | `cs = N_p/8` | substeps | speedup | `k<0.1` max(1-r) | max&#124;P_ratio-1&#124; |
|---|---|---|---|---|---|
| 2 | 0.25 | 1077 | **4.0x** | 2.5e-07 | 9.1e-04 |
| 4 | 0.50 | 2153 | **2.0x** | 2.2e-07 | 4.2e-04 |

and one notch BELOW the threshold degrades sharply (`N_p=4, cs=0.25`, i.e. 0.52x the bound:
`k<0.1` max(1-r) -> 2.3e-05, ~100x worse; `N_p=2, cs=0.125`: 1.3e-04), confirming the bound sits
where the derivation puts it rather than being a loose fit to a smooth curve.

Wired in as `cs_of_s` (`CS_CSSLAVE=1`, default on). `ceil(s)` is used because at fractional `s`
the binding step is the longest one, set by the number of FULL intervals; the newly-appended
interval starts at ~zero length and cannot relax at any `cs`, but contributes ~nothing to the
dynamics by construction. **Phase 2 holds `s = N_MAX`, so `cs` returns to `1` there and the
endpoint model is IDENTICAL to the flat control's** -- the comparison stays controlled.

## 24.3 The honest cost, which is much smaller than `8/s` suggests

`8/s` is the per-rung speedup and it is real, but it must not be quoted as the anneal's speedup.
On this 60-iteration schedule:

* `s = 2` rung: **4.0x** on the field solve
* whole anneal: **1.25x** -- because 24 of 60 iterations are phase 2 at `s = N_MAX` by
  construction, and phase 1 has already climbed to `cs = 1` by iteration ~32.

Against that 1.25x, the correctness fix in 24.1 costs one extra gradient at ~49 of 60 iterations.
**Net, the anneal is still MORE expensive per iteration than the flat control, not less.** Its
case has to be made on the quality of the solution it reaches, not on cost -- which is the
opposite of the framing it was launched under, and is worth stating plainly rather than leaving
the `8/s` number to imply otherwise.

## 24.4 The flat control's completed run, and the shrinkage signature (independent of 24.1)

60 iterations, `s = 8`, `k_max = 0.6` throughout, `RES=256`, open BC, buffer `125 Mpc/h`, true
amplitude. Wall 5707 s (95 min), final loss `2.045e8`. Final `r(k)`:

| k | 0.0097 | 0.0229 | 0.0538 | 0.0951 | 0.1681 | 0.2973 | 0.5256 |
|---|---|---|---|---|---|---|---|
| `r(k)` | +0.931 | +0.948 | +0.924 | +0.853 | +0.621 | +0.233 | +0.012 |

and on the same fixed bins used in 24.1, at its final iteration:

| bin | 0.01-0.02 | 0.02-0.05 | 0.05-0.10 | 0.10-0.20 | 0.20-0.40 | 0.40-0.60 |
|---|---|---|---|---|---|---|
| `r` | +0.915 | +0.927 | +0.891 | +0.679 | +0.271 | +0.021 |
| `P_fit/P_true` | 0.187 | 0.581 | 0.592 | 0.168 | 0.012 | 0.000 |

**`P_fit/P_true < 1` everywhere is the CORRECT behaviour and is the independent confirmation.** A
MAP of a Gaussian posterior is a Wiener-like shrinkage estimate: it deliberately under-predicts
power wherever the per-mode SNR is below 1, trading amplitude for phase. Good `r` with suppressed
`P` is exactly the signature of a healthy MAP.

The anneal does the OPPOSITE -- `P_fit/P_true` of 2.9 and 6.0 at `k < 0.05` with `r` collapsing,
and `4.218` already at iteration 0 with the carry fixed. A MAP cannot legitimately produce MORE
power than the truth at a mode it is fitting poorly; that combination is only reachable by buying
likelihood with prior-penalised amplitude. **This identifies WHICH arm is unhealthy without
reference to the truth's phases -- it does not identify WHY** (see 24.0; the `why` is still open).

**Use this as a standing cheap check on any future MAP run in this project**: print
`P_fit/P_true` per k-bin alongside `r(k)`. `P > 1` at a bin where `r` is poor is a red flag for
prior arbitrage, and it is visible from the fit and the target power alone -- no comparison
against a second method required.

---

# §26. Option A: damp at the chunk's own Dirichlet mode and truncate to a fixed e-fold count

Per direct user question ("do the waves need to propagate to the full edges of the box, or only a
certain fixed length, given that 2LPT handles the long-range force?"), tested the cheapest form of
the answer before any structural change. `investigations/option_a_tau_truncation.py`; results in
`results/p_suite/option_a_tau_truncation_{256,512}.json`; fields under
`$PSCRATCH/hyppm_runs/option_a/`. One additive kwarg on `hyppm.chunked.run_chunk`: `tau=None`
(default byte-identical to before; an explicit value overrides the damping). The substep count
was injected through the existing `schedule=` path with a FIXED `m_n` and `deta_n` at the CFL
bound, so no other code changed.

## 24.1 What the budget actually is, restated with the real numbers

`driver.subcycle_counts` gives `m_n = Delta_eta_n / deta_CFL`. Because BullFrog steps uniformly
in `D` and conformal time per step shrinks toward late times, the budget is heavily FRONT-LOADED:
at `N_P=8` the per-step counts are `[1239, 661, 515, 440, 394, 365, 349, 344]` at RES=256 and
exactly `2x` that at RES=512 (`8614` total). In e-folds of relaxation at today's `tau = 2 cs
k_F(ghost box)`, that is `15.8` on the first (linear, easy) step and `4.4` on the last (most
nonlinear) step. The budget is spent where it is least needed.

`run_chunk` pins `tau` to the GHOST box's `k_F`. But an open chunk's transient modes satisfy
homogeneous Dirichlet conditions on the LOCAL mesh, whose lowest eigenmode is `k_min = sqrt(3)
pi / ((NL+1) dx)`: `1.15x k_F` at RES=256 (`NL=192`, buffer 125 Mpc/h) and `1.38x` at RES=512
(`NL=320`, buffer 62.5 Mpc/h). Critical damping at `k_min` raises every mode's decay rate by
that factor. Combined with the growth-scaled warm start (already `run_chunk`'s default, so only
the NONLINEAR part of the inter-step change needs relaxing), a fixed e-fold count can replace the
elapsed-time budget outright.

## 24.2 The runs

Open-BC chunked forward exactly as `chunk_infer_openbc.py` builds it (8 cores of 500 Mpc/h, 2LPT
ghosts on a factor-2 mesh, inflow BC `shell=10`, `warmstart_step0=1000`, `N_P=8`, float64, no
composite correction), Quijote IC at its TRUE amplitude (calibration check passes, `sigma_8` ratio
`1.011`), all 8 chunks assembled to the WHOLE box, compared k-resolved (shell-aggregate first)
against V0 = today's model, and at RES=256 also against a monolithic periodic `run_no_split` at
the same mesh/IC/operators (the chunking floor). One idle A100 (GPU 3) on a node with two
production arms on GPUs 0-2, so timings carry CPU/IO contention.

## 24.3 Results

RES=256 (`dx=3.9`), all arms vs V0, `max` over the band:

| arm | substeps | s/chunk | `1-r` k<=0.1 | `1-r` k<=0.3 | `1-r` k<=0.6 | `|dP|` k<=0.6 |
|---|---|---|---|---|---|---|
| V0 `tau_0`, full budget | 4307 | 8.6 | 0 | 0 | 0 | 0 |
| V1 `tau_A`, full budget | 4307 | 8.8 | 1.6e-9 | 6.5e-9 | 2.3e-8 | 1.4e-5 |
| `tau_A`, 7 e-folds (m=478) | 3824 | 8.7 | 2.4e-8 | 8.4e-8 | 3.0e-7 | 6.2e-5 |
| **`tau_A`, 5 e-folds (m=342)** | **2736** | 8.4 | 5.5e-7 | 1.8e-6 | 7.2e-6 | 7.3e-4 |
| `tau_A`, 3.5 e-folds (m=239) | 1912 | 9.0 | 2.8e-5 | 9.0e-5 | 2.7e-4 | 1.8e-3 |
| `tau_A`, 2.5 e-folds (m=171) | 1368 | 8.5 | 1.9e-4 | 6.5e-4 | 2.0e-3 | 1.2e-2 |
| `tau_A`, 1.5 e-folds (m=103) | 824 | 8.5 | 1.2e-3 | 4.4e-3 | 1.3e-2 | 8.3e-2 |
| CTRL `tau_0`, m=342 (4.4 e-folds) | 2736 | 8.8 | 2.1e-6 | 5.8e-6 | 2.3e-5 | 1.3e-3 |

Against the monolithic periodic solve, V0 itself sits at `1-r = 5.2e-6 / 3.8e-5 / 2.1e-4` at
`k<=0.1 / 0.3 / 0.6` and `|dP| = 5.5e-4`. The 5 e-fold arm lands at `5.5e-6 / 4.0e-5 / 2.2e-4`,
i.e. AT the chunking floor; 3.5 e-folds at `3.3e-5 / 1.3e-4 / 4.8e-4`, about `3x` the floor.

RES=512 (`dx=1.95`, the anneal's production geometry), vs V0:

| arm | substeps | s/chunk | speedup | `1-r` k<=0.1 | `1-r` k<=0.3 | `1-r` k<=0.6 | `|dP|` k<=0.6 |
|---|---|---|---|---|---|---|---|
| V0 `tau_0`, full budget | 8614 | 21.2 | 1.00x | 0 | 0 | 0 | 0 |
| V1 `tau_A`, full budget | 8614 | 21.3 | 1.00x | 3.9e-9 | 1.8e-8 | 6.6e-8 | 8.5e-5 |
| **`tau_A`, 5 e-folds (m=568)** | **4544** | **15.1** | **1.40x** | 1.7e-6 | 3.6e-6 | 1.4e-5 | 2.2e-3 |
| `tau_A`, 3.5 e-folds (m=398) | 3184 | 13.2 | 1.61x | 3.2e-5 | 1.2e-4 | 3.4e-4 | 2.0e-3 |
| `tau_A`, 2.5 e-folds (m=284) | 2272 | 12.5 | 1.70x | 2.3e-4 | 8.1e-4 | 2.4e-3 | 1.4e-2 |

The `|dP|` of the 5 and 3.5 e-fold arms is confined to the two lowest bins (`0.9978` at
`k=0.014`, 21 modes; `0.998` at `k=0.029`); from `k=0.1` to the Nyquist `P_ratio` is `1.0000` to
four decimals. The slowest-relaxing modes are the chunk's longest ones, and the growth-scaled
predictor does not cover the change in the boundary VALUES, so a small low-k gain deficit is the
expected residual of a short budget.

## 24.4 What it does and does not buy

* **The retune is a pure win at equal cost.** `tau_A` at the full budget is numerically
  indistinguishable from today (`1-r ~ 1e-8`), and at equal substeps (CTRL vs the 5 e-fold arm)
  it improves `1-r` by `3x` and `|dP|` by `2x`. Nothing is traded away.
* **5 e-folds at `tau_A` is admissible at both resolutions**: `36%` (RES=256) and `47%`
  (RES=512) fewer substeps at the chunking floor, `1-r <= 4e-6` at `k<=0.3`. **3.5 e-folds**
  (`56%` / `63%` fewer) costs `1-r ~ 1e-4` at `k<=0.3`, three times the floor and still an order
  of magnitude inside the anneal's own `eta`/`r` gates; **2.5 e-folds** crosses `1%` in amplitude
  and is where the cliff is. The cliff is gradual in e-folds, not a hard wall.
* **Wall time follows the field solve's SHARE, which is resolution-dependent**: `~8%` of a
  float64 eager forward chunk at RES=256 (no measurable change, `8.4-9.0 s`), `~60%` at RES=512
  (`1.40x` at 5 e-folds, `1.61x` at 3.5). Amdahl caps Option A at `~2.5x` at RES=512 with this
  particle path; the eager DISCO-DJ scatter/gather in float64 is what remains, the same
  `13.6x`-vs-periodic-patch remainder §19 attributed.
* **For the continuous anneal this also removes two structural nuisances**: the substep count no
  longer depends on step length, so a newborn zero-length step needs no `min_m` exemption and a
  new `s` no longer forces a new compile through `m_n`; and the cost of the field solve becomes
  proportional to `s` rather than invariant along the path.
* **It does NOT make the propagation length a fixed number.** The field still has to relax the
  chunk's own longest Dirichlet modes, so the budget scales with the LOCAL mesh size; the
  box-independent version (a screened fine channel with the long-range part supplied
  volumetrically, `SUMMARY.md` sec 14.4) is a different architecture and was not built here.

## 24.5 Follow-ups, not done

`warmstart_step0=1000` is now `18-22%` of the truncated budgets and was left at today's value for
a clean comparison; at `tau_A` the same relaxation depth costs `1000 / 1.15-1.38` substeps, and
§19's own sweep found `step0` saturated by 500 at `tau_0`. The gradient path was not timed. A
`6 e-fold` arm at RES=512 would reproduce V0's own last-step relaxation depth exactly at `37%`
fewer substeps. None of this changes the anneal's own results, which were all run at the full
budget.

---

# 25. Three arms, two controlled contrasts: annealing costs ~55% more time and buys nothing

Requested directly: "try an anneal in `k_max` only, not step number, compare time and convergence
rates." Adding that third arm turns a two-way comparison with three confounded differences into
two clean one-variable contrasts.

| arm | `s` | `k_max` | XLA compiles | substeps/iter |
|---|---|---|---|---|
| `sm_flat` (control) | `8` throughout | `0.6` throughout | 2 | 4307 |
| `sm_anneal` (full) | ramps `2 -> 8` | slaved to `s`, then opens | 50 | 1077 -> 4307 (`cs(s)`) |
| `sm_konly` (band only) | `8` throughout | path IDENTICAL to `sm_anneal` | 2 | 4307 |

`konly` vs `flat` isolates the BAND schedule; `anneal` vs `konly` isolates the STEP-COUNT ramp.
All 60 iterations, `RES=256`, 1 Gpc/h, open BC, buffer 125 Mpc/h, true amplitude, 2 GPUs each,
uncontended.

## 25.1 Time -- decisive, and the cost is not where it looks like it should be

| arm | total | mean/iter | median/iter | min | max |
|---|---|---|---|---|---|
| `sm_flat` | **93.5 min** | 93.5 s | **81.5 s** | 81 s | 259 s |
| `sm_anneal` | **145.4 min** | 145.4 s | **147.4 s** | **39 s** | 243 s |
| `sm_konly` | **143.9 min** | 143.9 s | **147.3 s** | 81 s | 260 s |

**Both annealed arms cost ~1.55x the control.** Three readings, each of which corrects a natural
guess:

1. **The dominant cost is the CG restart, not compiles and not substeps.** Median iteration is
   `147 s` for BOTH annealed arms against the control's `81.5 s` -- a `1.80x` ratio, which is what
   one extra gradient per iteration looks like in a gradient-dominated loop. A stop occurs at
   nearly every iteration in both arms, so both pay it at nearly every iteration. This is the
   correctness cost from 24.1 and it is unavoidable for any continuation.
2. **`sm_anneal`'s 48 extra compiles and its `cs(s)` substep saving very nearly cancel.**
   `145.4` vs `143.9 s` mean -- within `1%` of each other, despite one arm doing 50 XLA compiles
   and the other 2, and one running as few as 1077 substeps where the other always runs 4307.
   Neither of the two cost structures people would reach for first is the lever.
3. **`cs(s)` is real and visible, just not decisive**: the cheapest `sm_anneal` iteration is
   `39 s` against `sm_konly`'s `81 s` -- the `8/s` rule (section 24.2) working at low `s`. It
   cannot rescue the arm because 24 of 60 iterations are at `s = N_MAX` by construction and the
   extra gradient outweighs it.

## 25.2 Convergence -- all three arms end at the SAME objective, so the comparison is exact

At iteration 59 every arm is evaluating `s = 8, k_max = 0.6`. Final loss is therefore directly
comparable, not merely suggestive:

| arm | final loss | vs control | wall |
|---|---|---|---|
| `sm_flat` | **2.045e8** | -- | 93.5 min |
| `sm_anneal` | 2.741e8 | **+34%** | +55% |
| `sm_konly` | 2.937e8 | **+44%** | +54% |

Final `r(k)`, and this is where the shape matters more than the summary:

| k | 0.0097 | 0.0172 | 0.0304 | 0.0538 | 0.0715 | 0.0951 | 0.1265 | 0.1681 | 0.2236 | 0.2973 |
|---|---|---|---|---|---|---|---|---|---|---|
| `sm_flat` | **+0.931** | **+0.943** | **+0.927** | **+0.924** | +0.907 | +0.853 | +0.769 | **+0.621** | **+0.430** | +0.233 |
| `sm_anneal` | -0.005 | +0.396 | +0.713 | +0.870 | +0.900 | **+0.875** | **+0.779** | +0.596 | +0.392 | +0.190 |
| `sm_konly` | +0.287 | +0.635 | +0.811 | +0.901 | **+0.910** | +0.871 | +0.769 | +0.593 | +0.411 | **+0.242** |

Mean `r` over `k < 0.1`: **flat `+0.895`**, `konly +0.713`, `anneal +0.598`.

**The damage is confined to `k < 0.05` and is severe** (`r = 0.93 -> 0.00` at the box fundamental
for the full anneal). **Above `k ~ 0.07` the three arms are indistinguishable** -- the annealed
arms lead by at most `+0.02` in a narrow window around `k ~ 0.09-0.13` and trail again above
`k ~ 0.15`. There is no band in which annealing wins by an amount worth `55%` more wall time.

**This is the opposite of the anneal's stated purpose.** The anneal exists to navigate the
nonlinear transition -- to reach HIGH k. It does not help at high k, and it wrecks low k.

## 25.3 What the two contrasts separate

* **Band schedule (`konly` vs `flat`) does the bulk of the harm**: `r(k<0.1)` `0.895 -> 0.713`,
  and final `P_fit/P_true` at `0.01-0.02` goes `0.187` (correct MAP shrinkage) `-> 1.387`
  (inflated). Holding the step count fixed does not save it.
* **The step-count ramp (`anneal` vs `konly`) adds a second, smaller harm on top**: `0.713 ->
  0.598`, and `P` at `0.01-0.02` `1.387 -> 2.091`. Note this contradicts nothing in 24.0 -- the
  two arms are IDENTICAL at iteration 0 (where BullFrog's linear-growth exactness makes `s`
  irrelevant) and separate only afterwards.
* **Neither inflation is transient.** Both arms had `k < 0.05` inside their band for the entire
  run and neither walked the amplitude back: `P` at `0.01-0.02` plateaus by iteration ~20 and is
  flat to iteration 59 (`2.09` for `anneal`, `1.39` for `konly`). The optimizer is stuck in the
  basin the narrow-band start put it in. **This is exactly the mechanism LADDER_RESULTS sec 4
  already measured for the DISCRETE step ladder -- a model change re-settling the optimizer into a
  worse basin -- now shown to apply to the BAND, continuously annealed, which the record did not
  anticipate.**

## 25.4 Standing conclusion, and the one thing that could overturn it

**As currently implemented, band annealing is strictly worse than no annealing on this problem:
+55% wall time, +34-44% final loss on the identical objective, and a catastrophic low-k penalty,
for no measurable high-k gain.** Do not adopt it, and do not quote the `8/s` substep rule as
making it viable -- 25.1 shows that saving is real and still loses.

**The single untested thing that could change this verdict** is the surviving hypothesis from
24.0: the initial step size, `lr = 0.1*sqrt(sv.size)/|g|`, fixes the first step's TOTAL whitened
norm regardless of how many modes the band constrains, so a narrow band concentrates it and
overshoots. Every arm's `r` at `k = 0.0172` collapses at iteration ~2 and only the wide-band arm
recovers, which is the signature that would be expected. A band-aware initial step -- scaled by
the dof the band actually constrains, and calibrated so the full-band case is UNCHANGED (which
keeps `sm_flat` valid as the control, no rerun needed) -- is the one experiment that could make
annealing competitive. Until it is run, the verdict above stands on measurement.

---

# §27. The multi-chunk RSD + galaxy-bias continuous anneal, rebuilt on the recipe that worked

Per direct instruction after §24-25 ("the investigation ... has failed ... find the results from the
earlier continuous homotopy anneal which succeeded in getting non-linear phases ... reattempt this
with the above acceleration ... use continuous annealing and full RSD+galaxy bias ... proper
aperiodic buffers ... extend to multi-chunk inference"). `investigations/chunk_infer_rsd_smooth.py`;
outputs under `$PSCRATCH/hyppm_runs/rsd_smooth_{prod256,flat256}/`; animations in
`results/p_suite/heft_smooth_ns_{2x2,spaces}_res256_L1000_z0_rsdchunk_*.mp4`.

## 27.1 What the earlier success was, stated so it can be matched rather than approximated

LADDER_RESULTS.md secs 9-11, `heft_smooth_ns_movie.py` mode `tslavedfull`, single periodic box,
`L=250`, `RES=128` (`dx=1.95`), z=0, HEFT bias `ARMS["full"]` + LOS dispersion, shot-noise
likelihood at `n_bar=3e-4`, band-limited in Fourier space with the factor-6 smoothstep taper.
Continuous `s: 1 -> 8` over the first 60% of the budget in 25 quantized stops with
`k_max = k_cap s/N_max` (`k_cap = k_Nyq/4`), then `s` held and the band opened to the axis Nyquist
in 24 stops. **Preconditioned L-BFGS**: shell-wise likelihood Fisher measured at the final model and
capped band by Rademacher probes (`build_mass_for_config`), two-loop recursion, Armijo backtracking
from `lr0 = 1`, curvature history CARRIED across stops (a reset was tested and found irrelevant),
prior-draw cold start. Result: per-shell `cos(dphi)` of the initial field `+0.988 / +0.943 / +0.737
/ +0.276` at `0.025-0.058 / 0.058-0.133 / 0.133-0.305 / 0.305-0.701`, against `+0.912 / +0.876 /
+0.643 / +0.091` for the fixed-`s` control -- the `0.305-0.701` shell is the "nonlinear phases"
the instruction refers to.

## 27.2 Failure modes of the §24-25 attempt, each a departure from that recipe

Recorded as the instruction asked, and each is avoided BY CONSTRUCTION in the rebuild:

1. **Optimizer.** Unpreconditioned nonlinear CG with a first step `lr = 0.1 sqrt(N)/|g|`. That
   heuristic fixes the first step's total whitened norm regardless of how many modes the band
   admits, so a narrow band concentrates it into the few in-band modes: `P_fit/P_true = 4.2` at
   iteration 0, before any schedule change (§24.0), never recovered (§25.3). The success's mass
   matrix scales every shell by the curvature the likelihood actually has there, and Armijo from
   `lr0 = 1` in preconditioned units cannot overshoot a narrow band.
2. **Likelihood.** A real-space matter-density chi^2 with `sigma = 10% std(model)`: not the
   science model, and a noise level that scales with the mock. The rebuild uses the RSD galaxy
   field with Gaussian shot noise `1/(n_bar dx^3)`.
3. **Start.** Zero. The success starts from a prior draw.
4. **Stops.** CG restarted at every `(s, k_max)` change: one extra gradient at ~49 of 60
   iterations, the dominant cost in §25.1. L-BFGS history carried, as the success.
5. **Cost lever.** `cs(s) = s/N_max` slaving, a genuine model change at low `s` (retardation error
   `~1/cs^2`). Option A's fixed per-step budget makes low-`s` rungs cheap at `cs = 1`.
6. **Geometry.** The first anneal harness used buffered-PERIODIC patches (§22.4). Here: open
   chunks (`run_chunk`), and the buffer sized to contain the LOS kernel's own extent
   (`assert BUF > N_CELLS`), since the core crop is applied after the LOS convolution.
7. **Diagnostics.** A widening-band `min r(k)` cannot separate a degrading fit from newly admitted
   unfitted modes. Fixed physical shells (the success's own), `cos(dphi)`, `r`, `A = sqrt(P_fit/
   P_true)` per shell, and the §24.4 standing check (`P < 1` where `r` is poor).

Two implementation traps found in the rebuild itself, neither in the record before:

8. **Round-robin `device_put` + `jit` across four GPUs does NOT overlap.** Measured on this node
   (scratch `dispatch_overlap_test.py`): pure jitted calls on two devices overlap (0.15 s for two
   vs 0.15 s for one), but interleaving a `device_put` with each dispatch serializes them (0.49 s),
   and staging every transfer first restores overlap (0.16 s). The §19/§25 harness inherited this
   pattern and its "the 8 chunks overlap across the node's GPUs" claim was never measured;
   `nvidia-smi` sampling during the first production attempt here showed exactly one GPU busy at
   any instant. `jax.pmap` over groups of `ndev` chunks (`device_put_sharded` inputs,
   `device_put_replicated` ghost field) fixes it and compiles ONCE per stop instead of once per
   device. Verified numerically inert: identical mock variance, gradient check and iteration
   losses to the jit path.
9. **One chunk gradient needs more than 18 GB at RES=256 / NL=180**: two processes at 45% each
   OOM on a 9.92 GiB allocation inside the gradient. One process per node at a time.

## 27.3 The run

Geometry: `256^3` / 1 Gpc/h, `2x2x2` cores of 500 Mpc/h, buffer 26 cells = 101.6 Mpc/h
(`NL = 180`), ghost mesh decimated x2 (`128^3`), inflow BC shell 10, `warmstart_step0 = 1000`,
Quijote cached linear field at its TRUE amplitude (sigma_8 ratio 1.011 against the grid's own
band-limited prediction). Option A: `tau = 0.01539` (1.225x the ghost-box value), `m = 321`
substeps per step (5 e-folds), so a rung at `s` costs `ceil(s) x 321` substeps against the
elapsed-time budget's invariant 4307. LOS kernel `+-12` cells (`47 Mpc/h`, the success's physical
extent); `sigma_x` median 2.79 Mpc/h (0.71 cells), p99 5.1, max 8.9. Mock at `s = 8` with the same
forward; evolved real-space galaxy field skewness +20.3, max 544, 1.15% of cells above 10 --
strongly nonlinear. Noise/signal rms 2.98 (the success: comparable). Gates before iterating:
gradient check (analytic vs finite-difference directional derivative) `7e-5` relative;
`|grad_lik(x_true)| = 4e-13` on the noiseless data (the mock is a stationary point). Schedule: 160
iterations, `s: 1 -> 8` over 96 iterations in 20 stops with `k_max = 0.201 s/8`, then the band
`0.201 -> 0.804` (axis Nyquist) in 16 stops over 64 iterations. A flat control (`s = 8`,
`k_max = 0.804` throughout, same mock/noise/mass/start) run afterwards on the same GPUs.


## 27.4 Results: the earlier success is recovered on eight open chunks, and the flat control fails

Both arms: identical mock, noise, prior draw, mass matrix and budget (160 iterations); the anneal
pays 20 compile stops (`53 min` total, `13.5 s` median per iteration, `64 s` at a stop) against
the control's one (`36 min`). Both end on the IDENTICAL objective (`s = 8`, `k_max = 0.804`), so
the final loss is directly comparable.

Per-shell `cos(dphi)` of the recovered INITIAL field (the success's own shells), final iterate:

| shell [h/Mpc] | k_F-0.025 | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 | 0.701-0.804 |
|---|---|---|---|---|---|---|
| **anneal (8 open chunks, RES=256, L=1000)** | **+0.992** | **+0.985** | **+0.951** | **+0.704** | **+0.237** | +0.002 |
| flat control (same everything, full band from it 0) | +0.195 | +0.700 | +0.815 | +0.447 | +0.069 | -0.000 |
| earlier success, single periodic box, RES=128, L=250, full band (sec 10) | -- | +0.991 | ~+0.94 | +0.723 | +0.225 | -- |
| earlier success, capped band (sec 9) | -- | +0.988 | +0.943 | +0.737 | +0.276 | -- |

**The nonlinear shell comes back at `+0.237`, against `+0.225` (full band) and `+0.276` (capped)
for the single-chunk success -- on a 1 Gpc/h box assembled from eight genuinely open chunks at
twice the cell size.** The shells below it match to `0.01-0.02`. This is the result the
instruction asked to recover, now multi-chunk.

Per-shell amplitude ratio `A = sqrt(P_fit/P_true)` (the §24.4 health check) and `r`:

| arm | `A` by shell | `r` by shell |
|---|---|---|
| anneal | 0.94, 0.94, 0.90, 0.66, 0.17, 0.00 | 0.982, 0.971, 0.912, 0.596, 0.118, 0.001 |
| flat | **1.46, 1.11**, 0.95, 0.69, 0.17, 0.01 | 0.169, 0.609, 0.728, 0.357, 0.035, 0.000 |

The anneal shrinks everywhere (`A < 1` at every shell, falling with `k` exactly where `r` falls):
a healthy MAP. The control INFLATES the two lowest shells (`1.46x`, `1.11x`) while `r` there is
`0.17` and `0.61`; at iteration 19 it was already at `A = 1.17, 1.68, 2.12, 1.72` with `r ~ 0`,
and 140 further iterations only walked it back to `1.46`. Final loss: anneal `2.9485e6`, control
`2.9988e6` -- the anneal is `5.0e4` nats LOWER on the same objective, so this is not a different
basin of comparable depth, it is a worse one.

k-binned, shell-aggregated-first, on the assembled whole box:

| k | 0.009 | 0.031 | 0.065 | 0.135 | 0.283 | 0.462 | 0.755 |
|---|---|---|---|---|---|---|---|
| anneal `r` late-time `delta_g^s` | 0.993 | 0.990 | 0.981 | 0.957 | 0.911 | 0.874 | 0.837 |
| anneal `P_fit/P_true` late-time | 0.79 | 0.95 | 0.95 | 0.91 | 0.84 | 0.79 | 0.75 |
| anneal `r` initial `delta_L` | 0.984 | 0.978 | 0.957 | 0.841 | 0.372 | 0.037 | 0.001 |
| control `r` late-time | 0.04 | 0.88 | 0.94 | 0.93 | 0.88 | 0.85 | 0.81 |
| control `r` initial | -0.25 | 0.40 | 0.77 | 0.62 | 0.16 | 0.01 | 0.00 |
| control `P_fit/P_true` initial | **1.93** | **1.41** | 1.02 | 0.77 | 0.25 | 0.00 | 0.00 |

**What the control settles.** §25 concluded "band annealing is strictly worse than no annealing"
from a comparison in which BOTH arms ran an unpreconditioned CG whose first step was mis-scaled
for a narrow band. With that confound removed, the sign of the result reverses: the full-band
cold start is the arm that inflates low-`k` power and never recovers, and the slaved band is
what prevents it -- the same mechanism sec 9 measured on the single box (`T(k;s)` under-transfer
inviting inflation), now from the other side (`T = 1` but the noise-dominated high-`k` modes
admitted at iteration 0 pull the first preconditioned steps into a basin the low-`k` modes do
not leave). The healthy-MAP shrinkage check from §24.4 identifies which arm is unhealthy from
the fit alone, as it did there.

**Seam check** (§22.1's metric on the final slice, chunk faces at `x, y = 500`): mean
`|rho[i+1]-rho[i]|` on the face rows relative to the median row is `0.45-0.61` (x) and
`0.77-0.89` (y) for the fit, `0.53-0.60` / `0.78-0.91` for the truth, i.e. the faces are
indistinguishable from any interior row (the periodic patches of §22 read `2.5-7.0`). The
assembled fit panel of the animation shows no discontinuity at the chunk boundaries.

**Honest scope.** One realization, fixed known bias and dispersion parameters (as the success),
a self-consistent mock (the forward model IS the data's model, so this measures the inference,
not the forward model's own fidelity to N-body -- that is the record's separate, already-measured
question), and the cached Quijote linear field carries the READ-FIRST section's own
finite-difference `sinc(k dx)` deficit near its Nyquist (the whitened prior reads `0.67` per dof
at RES=256 against `0.97` at RES=64), which only weakens the prior at `k > 0.3`. The `A`-column
of the anneal is `0.94` at the two lowest shells rather than `1.00`: consistent with the
`0.79-0.95` late-time `P_fit/P_true` at `k < 0.03`, i.e. the sample-variance-limited lowest bins
of a single realization, not a systematic (the truth's own `-2 log_prior/dof` at those shells is
what the prior is shrinking toward).

## 27.5 Animations

House style (`heft_smooth_ns_render2.py`, `heft_smooth_ns_render_spaces.py`, unchanged -- the run
writes their exact input format), all in `results/p_suite/`:

* `heft_smooth_ns_2x2_res256_L1000_z0_rsdchunk_anneal.mp4` -- truth | fit `delta_g^s` slices,
  `Delta T/T` and `r(k)` below with the moving `k_max`; 41 frames along the whole homotopy.
* `heft_smooth_ns_spaces_res256_L1000_z0_rsdchunk_anneal.mp4` -- real vs redshift space, LOS in
  the plane: Fingers of God as continuous vertical elongations, truth and fit.
* the same two for the flat control (`_rsdchunk_flat`), and `heft_rsdchunk_anneal_galaxy_movie.
  mp4` (`chunk_infer_galaxy_movie_rsd.py`: IC slab | `rho/rho_bar` | RSD galaxy catalogue,
  target row vs fit row, one frame per snapshot). At the final frame the fit's IC slab, matter
  density and RSD catalogue trace the target's filaments feature for feature.
  **Rebuilt (2026-09-14, per direct user report of "odd artifacts in the density").** The first
  version (`chunk_infer_galaxy_movie.py`, `GR_OPENBC=1`, webm) painted its matter column as a
  CIC deposit of the 256^3 particles onto the 256^3 mesh shown as `log10(rho/rho_bar)` on a
  greyscale clipped at 0.1, and every void carried a concentric moire in BOTH rows. The
  mechanism is the rendering, not the forward: with exactly one particle per cell, a stretched
  Lagrangian lattice in a void beats against the mesh (a ~20% cell-to-cell alternation), and a
  log scale that bottoms out at `0.1` shows that at full contrast. The house renderers never
  show it because their fields are TSC-deposited (`hyppm.paint.deposit_plain`, `worder=3`) and
  asinh-stretched, which puts all of `rho/rho_bar in [0, 1]` into a tenth of the colour range.
  The rebuilt movie uses that deposit and stretch (asinh, the `SEQ` colormap, the TARGET's own
  scale shared with the FIT row), and the moire is gone. Two further alignments while at it: the
  frames are now forwarded with the run's OWN Option A schedule and `tau` under the same pmap
  dispatch (the first version re-ran the full-CFL-budget `run_chunk` with the ghost-box `tau`),
  and the RSD catalogue carries the model's per-tracer LOS dispersion (`N(0, sigma_x)` per
  galaxy; rms 3.05 Mpc/h, against the coherent shift's 2.91). The fit is no longer tapered in
  real space: the band limit is a factor-6 smoothstep, not a hard cutoff, and the house movies
  show the untapered fit. The earlier "faint mesh-scale ripple ... a property of that rendering
  forward" reading above is superseded: it was the deposit and the stretch, and it is fixed.
  Reproduction: `REPRODUCE_RSD_CHUNK_ANNEAL.md`.

## 27.6 Cost, and what Option A bought here

Field substeps per forward: `ceil(s) x 321` (`321` at `s = 1`, `2568` at `s = 8`) against the
elapsed-time budget's invariant `4307` -- so the ramp's early rungs really are cheap, without the
`cs(s)` model change. At this geometry the field solve is not the dominant cost (§26), so the
per-iteration wall time is set by the eight chunk forwards/gradients and the deposit:
`13.5 s` per iteration with pmap overlap, against `~30 s` per gradient alone with the serialized
dispatch the §19-25 harness inherited. Compile stops: `20 x ~50 s`. The anneal's `+17 min` over
the control is entirely those compiles; making the per-step BullFrog scalars traced data instead
of Python constants would remove them and allow a genuinely continuous `s` -- not done.

Files: `investigations/chunk_infer_rsd_smooth.py` (runner; `CR_MODE=flat` for the control,
`CR_RESUME_IT` to continue from a snapshot, `CR_CHECK=1` for the gradient/stationarity gates);
`results/p_suite/*rsdchunk_{anneal,flat}*`; run directories
`$PSCRATCH/hyppm_runs/rsd_smooth_{prod256,flat256}` (`frames.npz`, `meta.json`, `history.json`,
`dL3d_*.npy`, `dL_final.npy`, `dL_true.npy`). No `hyppm/` change beyond §26's additive `tau=`.

---

# 28. Scaling the RSD chunk anneal to 2 Gpc/h: what fits, what does not, and five real fixes

Attempt to rerun §27's multi-chunk RSD+bias anneal on a 2000 Mpc/h box. **The inference does not
yet run at 2 Gpc on a 40 GB A100**; this section records the measured limits and the fixes made,
so the next attempt starts from facts rather than from the same five discoveries.

## 28.1 The chunk side is fine; the GLOBAL side is the constraint

Per-chunk compiled memory (`memory_analysis()`, confirmed by execution), one chunk:

| core | dx | NL | RES_GH | forward | gradient | runs? |
|---|---|---|---|---|---|---|
| 500 Mpc/h @ 256/Gpc (§27 reference) | 3.906 | 180 | 128 | 2.58 | **10.56** | yes, 3.86 s warm |
| 1 Gpc @ 384/Gpc | 2.604 | 462 | 384 | **45.97** | -- | no (forward alone over) |
| 1 Gpc @ 384/Gpc, `GF=4` | 2.604 | 462 | 192 | **40.35** | -- | no |
| 500 Mpc/h @ 384/Gpc | 2.604 | 270 | 192 | 8.74 | **35.12** | yes, 17.09 s warm |
| 1 Gpc @ 256/Gpc | 3.906 | 308 | 256 | 13.63 | **52.95** | no |

**A 1 Gpc CORE does not fit at any useful resolution** -- over budget at 384/Gpc before the
gradient exists, and over budget at 256/Gpc once it does. Ghost-mesh decoupling moves 46 -> 40
GiB, not enough. The largest core that runs at 384/Gpc is 500 Mpc/h.

But the binding constraint turned out not to be the chunk at all. Whole-box arrays resident on
the one device that also runs a chunk replica:

| config | globals on device 0 |
|---|---|
| §27 reference, RES=256 | **1.4 GiB** |
| 2 Gpc @ 256/Gpc, RES=512 | **11.0 GiB** |
| 2 Gpc @ 384/Gpc, RES=768 | **37.2 GiB** (the entire card) |

`psi1` alone is `RES^3 x 3 x f64` = 10.1 GiB at RES=768. The pipeline keeps several such fields
because at RES=256 they are 0.12-0.38 GiB each. **This is why 2 Gpc @ 384/Gpc is impossible here
regardless of chunking**, and it is independent of `GHOST_FACTOR` and of the allocator.

## 28.2 Five real fixes, each measured (keep these regardless of what is run next)

1. **`CO_BOX` / `CO_NCHUNK` were hardcoded** (1000.0, 2). Now settable.
2. **`CHUNK_LOCAL = NL**3 // 16` does not divide `NL**3`** at NL=462 (it happens to at NL=180).
   Now `NL**2`, exact at any NL. This is the divisibility trap CLAUDE.md already records.
3. **The truth cache key carried no box size.** `dL_true_512.npy` is Quijote's 1 Gpc field; a
   2 Gpc run at RES=512 would have loaded it silently -- a pure scale error, invisible to every
   ratio-based diagnostic, i.e. the READ FIRST failure mode in a new costume. `CO.truth_path()`
   now keys on both, keeping the historical name for 1 Gpc so no existing cache is invalidated.
4. **`fft_2lpt_psi1` rebuilt its Fourier kernels on device every call.** At 768^3 XLA's autotuner
   fails outright on the `f64[768,768,385]` reduce (`NOT_FOUND: No valid config found!` -- a
   COMPILER limit, the same wall CLAUDE.md records at `res_pm=1152`). Now built on the host and
   cached, verified **bit-identical (0.0)** in float64 -- but gated to `RES >= 768`, because the
   cache COSTS 5.02 GiB resident and only buys anything where the autotuner fails.
5. **`dispatch` accumulated every chunk's outputs before returning.** Each chunk's ghost gradient
   `dG` is full ghost-mesh sized (50 MB) regardless of core size, so 64 chunks held ~18.8 GiB and
   512 chunks would hold ~57 GB -- which is why SHRINKING the cores made things worse, not
   better. Now a generator, so each group is consumed and freed before the next is dispatched.

Plus three memory reductions that are correct on their own terms: freeing the truth-side mock
intermediates (`P_t/W_t/S_t/G_t`, 9 GiB -- they exist only to build `d_target`), `jax.checkpoint`
on `build_operators_jax` (`s2` is quadratic in six 512^3 operators, so a plain `vjp` keeps all six
as residuals), and moving the gradient accumulators and the global `P/W/S` to the host (they are
only ever CUT into per-chunk patches). `M_HIST` is now settable: each L-BFGS pair is 0.25 GiB at
RES=256 but **2.0 GiB at RES=512**, so the default 10 pairs is 20 GiB that accumulates over the
first ten iterations -- a guaranteed later OOM even if start-up fits.

Device-0 residency fell **29.19 -> 18.95 GiB** across these.

## 28.3 The wall that remains, stated honestly

At 2 Gpc / RES=512 / 64 chunks of 500 Mpc/h, start-up gates all pass and the MOCK BUILDS
(`var(delta_g^s) = 6.451`, rms noise/signal `2.94`, against the reference's `6.297` / `2.98`) --
the forward works. The first gradient then fails to allocate 9.83 GiB.

**This is not explained.** `jax.live_arrays()` reports 18.95 GiB on device 0 against a 37.7 GiB
pool, so the request should fit with ~9 GiB to spare. Ruled out by direct test, not by argument:
allocator choice (`platform`, `cuda_malloc_async`), memory fraction (`.92`, `.95`), ghost factor
(2, 3, 4), scatter/gather batch size, the `dispatch` accumulation above, and stale processes
(all four GPUs measured idle at 0 MiB). Shrinking the cores to 250 Mpc/h drops the request to
2.81 GiB and it STILL fails -- which is the strongest clue: device 0 genuinely has under 2.81 GiB
free while `live_arrays` accounts for only 19 GiB, so **~16 GiB is held by something outside the
live-array view** (compiled executable constants/workspaces are the leading suspect, unverified).

**Do not spend another launch guessing at this.** The next step is to measure the gap directly --
`compiled.memory_analysis()` per pmap executable plus the driver's own `nvidia-smi` accounting
during a run -- rather than to try another allocator flag.

---

# 29. Two cold starts land on the same posterior: the anneal's endpoint does not depend on where the walk began

§27 established that the multi-chunk RSD+bias anneal recovers the initial field on 8 open chunks
of a 1 Gpc/h box. That was ONE chain from ONE prior draw, so its converged numbers could in
principle have been a property of that starting point. This section runs a second, independent
cold start and compares.

## 29.1 The experiment

Identical in every respect except the initial guess: same mock (`default_rng(12345)` noise on the
same truth), same Option A schedule (`tau = 0.015392`, `m = 321`/step at 5 e-folds), same
shell-Fisher-preconditioned L-BFGS with Armijo from `lr0 = 1`, same RSD (`v_par = (pi.n) f D`,
per-tracer Gaussian LOS smearing from `sigma_v`), same systematics (HEFT bias `{1.0, 0.8, 0.3,
0.2, 0.1}` on `O_1, O_delta, O_delta2, O_s2, O_lap`, absolute shot noise `1/(n_bar dx^3)`), same
160 iterations / 20 `s`-stops / 16 band stops. The ONLY difference is `CR_SEED_START`: the
archived run draws its start from `default_rng(7)`, the new one from `default_rng(21)`. Both are
COLD -- a draw from the prior, never the truth.

## 29.2 Result: agreement to 4 decimals, shell by shell

Final iterate, `cos(dphi)` per shell (h/Mpc), with `A = sqrt(P_fit/P_true)` beneath:

| shell | 0.006-0.025 | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 | 0.701-0.805 | loss |
|---|---|---|---|---|---|---|---|
| seed 7 `cos` | +0.9918 | +0.9852 | +0.9506 | +0.7043 | +0.2369 | +0.0017 | 2.948500e6 |
| seed 7 `A` | 0.9445 | 0.9436 | 0.9013 | 0.6644 | 0.1679 | 0.0034 | |
| seed 21 `cos` | +0.9915 | +0.9850 | +0.9506 | +0.7045 | +0.2368 | +0.0015 | 2.948559e6 |
| seed 21 `A` | 0.9501 | 0.9454 | 0.9019 | 0.6641 | 0.1676 | 0.0034 | |

**`max |Delta cos| = 0.0002`** across all six shells; the losses differ by `2e-5` relative.

Two things are worth separating. The endpoints agree -- but so do the TRAJECTORIES: each shell
lifts off only once `k_max` reaches it (the `0.006-0.025` shell by iteration ~5, `0.133-0.305`
over ~20-90, `0.305-0.701` only after ~100), and the two chains trace those curves on top of each
other, not merely to the same final value. **The anneal's result is a property of the posterior
and the schedule, not of the initial guess.** `A < 1` at every shell at every iteration in both
chains -- the healthy-MAP shrinkage signature, with no trace of the §24 amplitude-inflation
failure mode that a bad start produces.

This is also the strongest available regression test of §28's refactor: seed 21 was run with the
REWRITTEN runner (host-side gradient accumulators, host `P/W/S`, streaming `dispatch`,
`jax.checkpoint` on `build_operators_jax`, resolution-gated kernel cache, box-keyed truth cache)
and reproduced numbers that the PRE-refactor code produced. The RES=64 gates agree independently:
`GRAD CHECK` rel `7.16e-05` and `STATIONARITY |grad_lik(x_true)| = 3.57e-13`, against the
recorded `7e-5` and `4e-13`.

## 29.3 Cost, stated honestly

`33.2 s/iteration` against the archived run's `19.9 s/iteration`. Two contributions, NOT cleanly
separated and not claimed to be: `CR_STRIDE=1` (161 movie frames instead of §27's 41, each
needing its own forward -- 186 forwards here against ~200 total evaluations), and the host
round-trips the §28 refactor added for `P/W/S` and the gradient accumulators, which are pure
overhead at RES=256 where those arrays are small. **If a future 1 Gpc run does not need
per-iteration frames, set `CR_STRIDE=4` and consider gating the host-side moves on resolution the
way the kernel cache now is** -- they exist for RES>=512 and cost something below it.

## 29.4 Artefacts

* `results/p_suite/cold_start_convergence.png` -- objective, per-shell `cos(dphi)` vs iteration,
  and converged state vs `k`, both chains overlaid. Encoding note: the six shells are ORDERED so
  they take a sequential ramp, while the two chains take a CVD-safe blue/orange pair AND a
  solid/dashed linestyle -- the chains agree so exactly that a plain overplot hides one of them,
  so the first is drawn thick-and-pale with the second dashed over it.
* `results/p_suite/heft_smooth_ns_2x2_res256_L1000_z0_cold21.mp4` (161 frames, 13.42 s)
* `results/p_suite/heft_smooth_ns_spaces_res256_L1000_z0_cold21.mp4` (161 frames, 13.42 s)
* `results/p_suite/heft_cold21_galaxy_movie.mp4` (161 frames)
* Run directory `$PSCRATCH/hyppm_runs/rsd_smooth_cold21/`; comparison script
  `investigations/compare_cold_starts.py` (takes any two run tags).

# §30. HMC over the initial phases of the 250 Mpc/h, RES=128 box, given RSD galaxies through HEFT

Per direct instruction ("begin work using a similar pipeline for HMC inference ... get an HMC
posterior on the phases of a simulation given RSD galaxies via HEFT. Start with a simple 250 Mpc,
RES=128 box ... animations showing the explorations at full resolution ... a figure showing the
MAP fit vs the posterior mean, and their spectral ratios"). `investigations/heft_hmc_phases.py`
(runner), `heft_hmc_render.py` (exploration movie), `heft_hmc_map_vs_mean.py` (figure); run
directory `$PSCRATCH/hyppm_runs/hmc_phases_res128/`; outputs in `results/p_suite/heft_hmc_*`.

## 30.1 What was built, and what it reuses

The single-box success (LADDER_RESULTS.md secs 9-11, `heft_smooth_ns_movie.py` mode
`tslavedfull`: `L = 250 Mpc/h`, `RES = 128`, `dx = 1.953`, `N_s = 8`, HEFT bias `ARMS["full"]` +
LOS dispersion, `n_bar = 3e-4`, prior-draw truth `rng 0`, noise `rng 12345`) is turned from a
MAP into a sampler with nothing changed in the model: same forward math step for step, same prior,
same mock, same final objective (`s = N_s`, band open to the axis Nyquist, factor-6 taper).

* **Coordinates.** The chain runs on the real-space whitened field `s` (`RES^3 = 2.1e6` real
  numbers; `delta_L = irfftn(rfftn(s) sqrt(P_lin(k)/dx^3))`; `log_prior = -sum(s - mean s)^2/2`,
  the mean mode decoupled) -- the convention `whitened_fourier_coords.py` settled for the HMC
  track, rebuilt on the HEFT track's own `P_lin` (Quijote cosmology) so the prior is IDENTICAL to
  the success's complex-rfft whitening (checked at start-up: `-2 log_prior/N = 0.9998` for the
  truth under both). A real parametrization makes the momentum draw, the kinetic energy and
  detailed balance trivially correct; the MAP track's complex coordinates need the `conj(g)` rule
  and a Hermitian-symmetric momentum for nothing in return.
* **MAP.** Warm start from the success's final iterate (`smooth_ns_movie_tslavedfull_rs/
  frames.npz: x_final`), then 40 iterations of the success's own preconditioned
  L-BFGS (shell-Fisher mass, Armijo from `lr0 = 1`) at the final objective. The warm start
  lands at `U = 369048` against the success's own final `369495`: a `0.12%` offset from the
  deposit implementation (below), absorbed by the polish.
* **Mass matrix.** The shell-wise likelihood Fisher, measured AT THE MAP with the success's
  Rademacher-probe/central-difference recipe (`build_mass_for_config`) but in the `s`
  parametrization -- a probe `v` supported on one shell with `|v| = 1` gives `v.H.v = lambda`
  (Parseval), so `F` IS the per-mode likelihood curvature and `M(k) = 1 + F(k)` the posterior's
  diagonal curvature in whitened units, log-log interpolated onto the rfft grid
  (`build_mass_hat`). The ATLAS chain's lesson (ATLAS_WIENER_WARMSTART.md sec 15) is why it is
  measured at the MAP and not at the truth.
* **HMC.** Leapfrog with kinetic energy `p^T M^-1 p / 2` (diagonal in `k`, applied by FFT),
  momenta drawn from `N(0, M)` with zero mean mode, `L_leap` jittered uniformly in
  `[0.8, 1.2] x 10`, step size adapted by dual averaging (Hoffman & Gelman 2014,
  target acceptance 0.7) over 40 warm-up iterations and then FROZEN for the
  sampling phase. The gradient of the potential returns the model field as an auxiliary output,
  so every accepted state's `delta_g^s` costs nothing extra; per-iteration diagnostics (per-shell
  `cos(dphi)`, `r`, `A`, the 22-bin `P/P_true` and `r(k)` of the state and of the running
  posterior mean, initial and late) are written to `history.json`/`meta.json`, the running mean
  and the accepted states (`samples/dL3d_NNNN.npy`) to disk.

## 30.2 Two traps found by running it, both worth the record

1. **The single-box success's own BullFrog loop cannot be differentiated in 9 GB.**
   `run_no_split_jitted._build_jitted_loop` is an unrolled Python `for` over the 8 steps with NO
   `jax.checkpoint` -- the trap CLAUDE.md's "never hand-roll a BullFrog step loop" rule names
   verbatim. Measured: the RES=64 gradient peaks at `2.26 GiB`; at RES=128 XLA asks for a single
   `17-18 GiB` allocation, whichever deposit is used. The success never noticed because it ran
   alone on a 40 GB GPU; here the user's own Jupyter kernel held 31 GB on every GPU. Replacing the
   loop with `hyppm.bullfrog.run_steps(mode="loop")` (checkpoint per step, the schedule's own
   per-step substep counts, no uniform-m substitution -- the model is the success's to the last
   substep) brings the RES=128 gradient to `3.65 GiB` peak and `1.87 s`.
2. **The Fisher sign.** `build_mass_for_config` takes the LOG-LIKELIHOOD gradient and negates the
   directional difference; feeding it the negative-log-likelihood gradient flips every shell
   negative, `max(F, 0)` clips them to zero, and the chain runs with an identity mass:
   `dH = 1e9` at the first trajectory, `NaN` at the second. Caught on the RES=32 smoke test
   before any production time was spent.

Also recorded: the chunked-scan LOS deposit (`hyppm.paint_fused_scan.deposit_los_fused_scan`,
the §27 runner's) evaluates the success's objective `0.12%` lower than `deposit_los_svd_multi`
did (`369048` vs `369495` at the same point); the two are documented as numerically identical
at the field level, so this is the mock being re-generated under the scan deposit, not a
defect -- but it is why the MAP is re-polished rather than taken over.

## 30.3 The run

One process on one A100 next to the user's own Jupyter kernel (`XLA_PYTHON_CLIENT_MEM_FRACTION=
.22`, 8.7 GiB), `CUDA_VISIBLE_DEVICES=1`:

    HH_RES=128 HH_BOX=250 HH_MAP_INIT=$PSCRATCH/hyppm_runs/smooth_ns_movie_tslavedfull_rs/frames.npz \
      HH_MAP_ITERS=40 HH_ITERS=320 HH_WARM=40 HH_NLEAP=10 HH_WALL=6600 HH_TAG=res128 python3 heft_hmc_phases.py

Start-up gates: whitening round trip `4.8e-16`, `-2 log_prior(s_true)/N = 0.9998` under both
priors; truth `sigma_8 = 0.8218` vs the grid's own band-limited `0.8331` (ratio `0.986`); the
evolved real-space galaxy field has skewness `+34.6`, `max = 1066`, `1.74%` of cells above 10;
directional-derivative gradient check `1.4e-3` relative at a `1e-3`-scaled prior-draw
perturbation (probe run). Mock: `var(delta_g^s) = 12.74`, `noise_var = 447.4`, rms noise/signal
`5.9`. MAP polish: `U` `369021 -> 368412` in 40 L-BFGS iterations (final `|g| = 61`), per-shell
`cos(dphi) = +0.991 / +0.943 / +0.722 / +0.227 / +0.019` (shells `0.025-0.058 / 0.058-0.133 /
0.133-0.305 / 0.305-0.701 / 0.701-1.61 h/Mpc`) -- the success's own numbers to the third decimal,
`A = 1.03 / 0.97 / 0.78 / 0.33 / 0.02`. Mass matrix at the MAP: `F = 6426 / 469 / 26.7 / 0.42 /
8e-4` at `k = 0.038 / 0.088 / 0.20 / 0.46 / 1.06` (posterior curvature in whitened units: the
data are `6400x` the prior at the lowest shell and nothing at all above `k ~ 0.7`). HMC: 40
warm-up iterations (acceptance `0.68`, dual averaging settled between `0.009` and `0.015`, frozen
at `eps = 0.0103`), then 280 sampling iterations at `L_leap in [8, 12]`: acceptance `0.904`,
mean `dH = +0.09`, `20.1 s` per iteration (`1.87 s` per gradient), `6433 s` for the chain,
`6667 s` total. Every iteration's state and running mean written; 253 accepted states saved.

## 30.4 Results

**The sampler is healthy and the posterior mean is where it should be at the constrained
scales; the chain has NOT equilibrated the unconstrained scales in 280 iterations, and the
figure shows exactly where that boundary sits.**

`-ln P` climbs from the MAP's `3.68e5` through `5.9e5` (end of warm-up), `9.4e5` (it 100),
`1.23e6` (it 200) to `1.36e6` (it 319) and is still rising slowly. For `N = 2.1e6` degrees of
freedom the typical set sits `~N/2 = 1.05e6` above the MAP (one half-unit of prior per
unconstrained mode), i.e. near `1.42e6`: the chain is `~95%` of the way there. The mechanism is
visible in the per-shell amplitudes of the CURRENT STATE, `A = 1.03 / 0.99 / 0.87 / 0.94 / 0.98`
at the end -- a sample carries the prior's full power at the shells the data do not constrain,
as it must -- against the MAP's `1.03 / 0.97 / 0.78 / 0.33 / 0.02`. With `eps = 0.0103` and
`L ~ 10` a trajectory moves a prior-dominated mode by `~0.1` of its width, so those modes
decorrelate over `~100` iterations and 280 samples are a few autocorrelation times, not many.

Per-shell `cos(dphi)` and `A` of the initial field, end of run:

| | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 | 0.701-1.61 |
|---|---|---|---|---|---|
| MAP `cos` | +0.991 | +0.943 | +0.722 | +0.227 | +0.019 |
| posterior mean `cos` (280 states) | +0.992 | +0.942 | +0.704 | +0.098 | +0.000 |
| last state `cos` | +0.992 | +0.941 | +0.673 | +0.069 | +0.000 |
| MAP `A` | 1.03 | 0.97 | 0.78 | 0.33 | 0.02 |
| posterior mean `A` | 1.03 | 0.98 | 0.82 | 0.66 | 0.65 |
| last state `A` | 1.03 | 0.99 | 0.87 | 0.94 | 0.98 |

k-binned (22 geometric bins, shell-aggregated first) at `k = 0.028 / 0.155 / 0.295 / 0.56 /
1.06`: initial-field `P/P_true` MAP `1.37 / 0.78 / 0.39 / 0.04 / 0.00`, mean `1.39 / 0.79 /
0.53 / 0.42 / 0.42`, state `1.40 / 0.82 / 0.74 / 0.91 / 0.95`; `r` vs truth MAP `0.984 / 0.784 /
0.385 / 0.060 / 0.00`, mean `0.985 / 0.782 / 0.349 / 0.028 / 0.00`. Late-time `delta_g^s`:
`r` MAP `0.991 / 0.944 / 0.902 / 0.874 / 0.840`, mean `0.991 / 0.941 / 0.893 / 0.857 / 0.810`,
`P/P_true` MAP `1.13 / 0.96 / 0.94 / 0.91 / 0.77`, mean `1.15 / 0.92 / 0.89 / 0.89 / 0.75`.

Reading. (1) Where the data constrain the phases (`k < 0.15`) the MAP and the posterior mean
are the same field to `0.01` in `cos(dphi)` and `r`: the posterior is sharply peaked there and
its mean is its mode. (2) At `0.13-0.3 h/Mpc` the mean is LESS correlated with the truth than
the MAP (`0.704` vs `0.722`) but carries MORE power (`0.82` vs `0.78`): the MAP's shrinkage in a
partially-constrained shell is the mode's, and the mean of a broad posterior sits elsewhere --
the two disagree exactly where the posterior is neither delta-like nor prior-like, which is the
information this run adds over the MAP. (3) Above `k ~ 0.3` the MAP is essentially zero (`A =
0.02-0.33`) and the samples are prior draws (`A ~ 1`, `r ~ 0`); the posterior mean's `0.65` there
is NOT a physical amplitude, it is the 280 correlated states having explored only part of that
subspace from a common start -- a converged mean would go to zero there with `r` staying
zero. The figure's "posterior var / prior var" curve (the whitened residual spectrum of the
states about their mean) is the quantitative version of the same statement: it should reach `1`
above `k ~ 0.7` and reads below that. (4) The late-time galaxy field's posterior-predictive mean
tracks the MAP's forward to `r = 0.99-0.86` over `k = 0.03-0.56`, and the MAP-minus-mean panel is
structured at filament scale, not noise-like: the late-time field is a nonlinear function of the
phases, so the mean of the forwards is not the forward of the mean and neither is the MAP's.

What a longer run buys, and what would not help: at this step size the unconstrained modes need
`O(10^3)` iterations to decorrelate, i.e. ~6 h at this cost. Two levers are already in the
runner: a larger `L_leap` at fixed `eps` (the trajectory covers `eps x L` in preconditioned
units; the leapfrog was stable at `dH ~ 0.1` so `L = 30-50` is the cheap change), and thinning the
frames. A per-mode step size is NOT available in plain HMC; the mass matrix already carries the
diagonal curvature, so the residual limit is the nonlinear coupling between the constrained
low-k modes (large `F`) and everything else -- the same off-diagonal curvature PHASE_RESULTS'
own MAP program diagnosed. NUTS or a Riemannian step would be the next step beyond this
pipeline, not a re-tuning of it.

## 30.5 Deliverables

* `results/p_suite/heft_hmc_explore_res128_L250.mp4` (+ `_final.png`): one frame per HMC
  iteration -- truth | current state | running posterior mean for `delta_L` and for
  `delta_g^s` at native `128^2` px, with `Delta T/T`, `r(k)` (state and mean, initial and late)
  and the `-ln P` trace with accept/reject marks below.
* `results/p_suite/heft_hmc_map_vs_mean_res128_L250.png`: truth | MAP | posterior mean |
  per-cell posterior std for `delta_L`; truth | MAP | posterior-predictive mean | MAP-minus-mean
  for `delta_g^s`; `P/P_true`, `r(k)` vs truth for MAP and mean (initial and late), the
  posterior-variance fraction per `k`, and the mean-vs-MAP ratios.
* `investigations/heft_hmc_phases.py`, `heft_hmc_render.py`, `heft_hmc_map_vs_mean.py`;
  `$PSCRATCH/hyppm_runs/hmc_phases_res128/` (`history.json`, `meta.json`, `frames.npz`,
  `samples/`, `dL_{true,map,mean}.npy`, `late_{true,map,mean}.npy`, `mass_hat.npy`, `s_*.npy`).

# §31. HMC over the initial phases with a SURVEY WINDOW: half the box observed, half not

Per direct instruction ("try running a similar HMC chain around a sample with a Window function:
so one side of the volume is densely sampled and the other is not observed. update the
likelihood definition to allow this (See ATLAS/ for details) and make similar animations and
figures. I expect the observed side to be constrained like this while the unobserved side varies
wildly and the mean shows a drop in resolved structure as we move away from the boundary,
towards delta=0"). Same box, mock, forward, prior and sampler as §30 (`heft_hmc_phases.py`,
now with `HH_WIN=1`); new renderers `heft_hmc_window_render.py` and
`heft_hmc_window_map_vs_mean.py`; run directory `$PSCRATCH/hyppm_runs/hmc_phases_win128/`;
outputs `results/p_suite/heft_hmc_window_*`. The expectation in the instruction is what the run
shows, with one quantified caveat about how far the mean has decayed (§31.4) and one finding
that was not expected (§31.5).

## 31.1 The likelihood: the ATLAS convention, nothing else changed

`~/ATLAS/cg_wiener_design.md` sec 1.1 fixes the data model for a galaxy survey: `d(x) =
N_g/(alpha N_ran) - 1`, Poisson noise diagonal in real space with `N^-1(x) = alpha N_ran(x)` (the
expected count per voxel), and **the mask enters ONLY through `N^-1 -> 0` outside the
footprint** -- no separate mask logic; the solution there is pure prior. Transcribed here:

    N^-1(x) = n_bar(x) dx^3,    n_bar(x) = N_BAR W(x),    W = 1 for x < L/2, 0 beyond   (axis 0)
    nll(s)  = (1/2) sum_x N^-1(x) [ LP(M(s))(x) - d(x) ]^2

with `M` the HEFT RSD galaxy field of §30 and `LP` the success's own factor-6 smoothstep taper
at the axis Nyquist, applied as a low-pass to model AND data (it touches only `k > 0.66 h/Mpc`,
`k_Nyq/sqrt(6)`). In the all-ones window this is §30's Fourier objective by Parseval, so the
observed half's data model is IDENTICAL to §30's; the mock is §30's (truth rng 0, noise rng
12345), so the observed half's DATA are identical too. The edge is normal to `x` (axis 0), a
plane containing the LOS (axis 2): an angular survey edge, no LOS kernel crosses it. Hard edge
(`HW_EDGE=0`), `f_obs = 0.5`, `N_obs = 1048576` voxels, `N^-1 = 2.235e-3` counts per voxel in
the footprint. Absolute gate on the normalization (the standing rule): at the truth the residual
is the low-passed noise, so `E[nll(s_true)] = N_obs <taper^2>_k / 2 = 184496`; measured
`184637`, ratio `1.0008` against an expected scatter of `0.0014`.

## 31.2 The mass matrix follows the window -- and its solve must be tight

A k-diagonal `M = 1 + F(k)` is wrong for this posterior in a way that would have hidden the
result: a mode localized in the unobserved half moves no observed galaxy, so its curvature is
`~1` (prior only), but its k-diagonal mass would be `1 + F(k)/2 ~ 10-200` at `k = 0.1-0.3`, i.e.
it would mix 3-15x slower than the footprint's own unconstrained modes and the posterior mean
outside the footprint would not decay in any affordable run. `HW_MASS=sandwich` uses the
likelihood Fisher's own structure instead:

    M = Pi (I + T W T) Pi,   T = sqrt(F_obs(k)) diagonal in k,   Pi = zero-mean projector

`F_obs(k)` is the shell Fisher measured with probes LOCALIZED IN THE FOOTPRINT (`v = W v_shell /
|W v_shell|`; then `<v, M v> = 1 + <Wv, F Wv>` is what the sandwich reproduces). Measured at the
MAP: `F_obs = 3297 / 418 / 28.0 / 0.48 / ~0` at `k = 0.038 / 0.088 / 0.20 / 0.46 / 1.06` --
the full-window §30 values (`469 / 26.7 / 0.42`) at the middle shells, i.e. the curvature per
unit observed volume, as intended; the lowest shell reads `3297` against `6426` because a
`k ~ 0.04` mode cannot be localized in a 125 Mpc/h slab (the full-box probe divided by `f_obs`
gives `5514`). Sampling is exact and cheap, `p = Pi(xi_1 + T sqrt(W) xi_2)`; `M^-1 p` is a
preconditioned CG with the block preconditioner `P^-1 = Pi [W (1+F)^-1 W + (1-W)] Pi` (ATLAS's
mean-noise Fourier diagonal, split by region; symmetric PSD, so admissible), with a FIXED
iteration count so the leapfrog map stays deterministic, odd in `p` and volume-preserving --
any odd velocity function does, the accept uses `K = p.M^-1 p / 2` from a separate, longer
solve. Validated at start-up: symmetry `4.9e-16`; one draw's `2K/(N-1) = 0.9987` (expected
`1 +- 0.0010`), and an independent 12-draw check with a converged CG at RES=32 gives
`1.0015 +- 0.0028`; residuals `|Mx - p|/|p|` = `2.0e-1 / 9.5e-3 / 9.9e-5 / 6.0e-7 / 2.1e-11` at
`10 / 50 / 100 / 150 / 250` iterations.

**The first production launch used 50 velocity iterations and was NOT a valid sampler, and the
symptom was not the one expected.** `dH` swung `+-20` to `-157` nats at `eps = 0.001-0.007`,
where leapfrog error should be `~1e-3` nats; the RES=32 smoke test had run cleanly because its
residual at 25 iterations was `7e-7`. With an inexact velocity `v(p) = CG_n(p)` the leapfrog
integrates a Hamiltonian whose kinetic term differs from the exact `K` by the CG's own A-norm
error, `|e_n|^2_M <= |r_n|^2 |p|^2 / lambda_min`, which at a 1% residual and `|p|^2 ~ 2.3e6` is
up to `~200` nats and VARIES along the trajectory -- so `dH` is dominated by it at any `eps`.
Killed after 6 iterations, relaunched from the already-computed windowed MAP with `HW_CG_V=150`
(residual `6e-7`, bound `~1e-6` nats, 128 ms per solve, `+4 s` per 30-step trajectory) and
`HW_CG_K=250` (`2e-11`): `dH` in the sampling phase is `+0.017 +- 0.038`, max `0.19`.
**Rule: for an iterative mass-matrix solve inside a leapfrog, the VELOCITY residual sets the
energy error, quadratically -- verify the residual at the production resolution, not the
smoke's.** (`run_v1_aborted_cgv50.log` in the run directory is the record.)

## 31.3 The run

Start: §30's full-window MAP kept inside the footprint (edge smoothed over 3 cells), zero
outside; 45 preconditioned L-BFGS iterations (`U 1.906e5 -> 1.8406e5`, `|g| 4900 -> 211`) give
the windowed MAP, `nll = 181453` (3184 nats below the truth's, the usual MAP over-fit; §30's
MAP sat 3500 below its truth). Chain start: **the MAP in the footprint and an INDEPENDENT prior
draw (rng 11) outside it** -- so a posterior mean that decays toward zero outside is mixing, not
the starting point, and any `r > 0` that develops there is information. Launch (one A100, the
node otherwise idle):

    HH_RES=128 HH_BOX=250 HH_WIN=1 HH_MAP_INIT=$PSCRATCH/hyppm_runs/s_map_win128_v1.npy HW_INIT_MASK=0 \
      HH_MAP_ITERS=5 HH_NLEAP=30 HH_WARM=30 HH_ITERS=210 HH_WALL=13000 HW_CG_V=150 HW_CG_K=250 \
      HH_EPS0=0.01 HH_TAG=win128 python3 heft_hmc_phases.py
    python3 heft_hmc_window_render.py $PSCRATCH/hyppm_runs/hmc_phases_win128
    python3 heft_hmc_window_map_vs_mean.py $PSCRATCH/hyppm_runs/hmc_phases_win128

(the first launch, from §30's `s_map.npy` with the default masking and `HH_MAP_ITERS=40`, is
what produced `s_map_win128_v1.npy`; the relaunch only skips the polish.) `L_leap = 30`
(jittered 24-36) rather than §30's 10, because at fixed `eps` the decorrelation time of a
unit-mass mode goes as `1/(eps L)^2`. Warm-up: the first trajectory from the far-from-
equilibrium start moved `U` by `+3.9e4` at `dH = -4`; dual averaging settled and froze
`eps = 0.0077` after 30 iterations (acceptance `0.73`). Sampling: 178 iterations, acceptance
`0.972`, `62.3 s` per iteration (`1.86 s` per gradient x 30, plus `4 s` of PCG), `U` from
`1.063e6` to `1.234e6` (the `-ln P` typical set, still climbing slowly at the end, as in §30),
last state `nll = 184835` against the truth's `184637`. Stopped by the wall budget at 208
iterations (`13011 s` chain, `13221 s` total); 195 accepted states saved.

## 31.4 Results

Profiles are per-slab statistics along `x` (plane sums first, ratio after), of `delta_L`
against the truth, native and after a 2-cell (3.9 Mpc/h) Gaussian; blocks are 31.25 Mpc/h, the
first four inside the footprint, the last four outside (the unobserved slab is bounded by
observed volume on BOTH sides, `x = 125` and the periodic `x = 250 = 0`, so its deepest point
is 62.5 Mpc/h from an edge).

| smoothed `r(x)` vs truth | 0-31 | 31-62 | 62-94 | 94-125 | 125-156 | 156-187 | 187-219 | 219-250 |
|---|---|---|---|---|---|---|---|---|
| MAP | 0.67 | 0.73 | 0.73 | 0.71 | 0.40 | 0.17 | 0.27 | 0.40 |
| posterior mean (173 states) | 0.58 | 0.70 | 0.68 | 0.61 | 0.16 | 0.07 | 0.22 | 0.16 |
| last state | 0.55 | 0.66 | 0.62 | 0.56 | 0.13 | 0.10 | 0.12 | 0.09 |

| rms / rms_truth, native | | | | | | | | |
|---|---|---|---|---|---|---|---|---|
| MAP | 0.33 | 0.35 | 0.35 | 0.33 | 0.18 | 0.15 | 0.16 | 0.20 |
| posterior mean | 0.62 | 0.64 | 0.64 | 0.62 | 0.59 | 0.58 | 0.59 | 0.60 |
| last state | 0.99 | 0.99 | 1.00 | 0.99 | 1.01 | 0.99 | 1.01 | 1.00 |
| posterior std / prior std | 0.73 | 0.73 | 0.73 | 0.73 | 0.80 | 0.82 | 0.81 | 0.80 |

**The observed side is constrained as in §30.** In the footprint's interior (31-125 Mpc/h) the
posterior mean and the MAP coincide, `r_s = 0.61-0.70` against `0.71-0.73` (the states
themselves `0.56-0.66`: the posterior scatter at `k ~ 0.13-0.3`, exactly the shell where §30's
mean and MAP differed). Both degrade within ~15 Mpc/h of an edge (`0.58` vs `0.67` in the
first block, and the drop at `x -> 125` visible in the profile panel): the data on one side of
the plane no longer pin the modes that straddle it.

**The unobserved side varies wildly.** Every state has prior-level amplitude there (`rms /
rms_truth = 0.99-1.01` native, `1.0-1.13` smoothed) and correlation `0.09-0.13` with the truth
(smoothed) -- prior draws to the eye, and the movie shows them changing frame to frame while the
footprint holds still. The per-cell posterior std is `0.80-0.82` of the prior's outside against
`0.73` inside, and the whole-box posterior-variance fraction rises from `0` at `k < 0.05` to
`0.65` at high `k`.

**The mean shows the drop toward zero from the edge inward, and the record says how far it has
got.** Smoothed `r_s` of the mean falls from `0.61` in the last observed block to `0.16` in the
first unobserved one and `0.07` in the deepest (the MAP's own tail, the information the
observed side carries across the plane through the prior correlation and the long-range force,
is `0.40 -> 0.17`). The mean's amplitude outside is `0.59` of the truth's rms and was `1.0`
at the start; it decays as `~1/sqrt(n_eff)` and `n_eff` is small: the lag correlation of the
unobserved half's native field between saved states is `0.87 / 0.76 / 0.58 / 0.35` at lags of
`5 / 10 / 20 / 40` iterations, an integrated autocorrelation time of `~40-50` iterations for
the fine scales (mass `~1`, `eps L ~ 0.23` per iteration), so 178 samples are `n_eff ~ 4` there
-- consistent with the `0.6` measured, and the same limitation §30 hit (`A = 0.65` at high `k`
after 280 iterations at `L = 10`). The SMOOTHED profile is where the drop is already clean,
because the 2-cell filter removes the unmixed `k > 0.3` content; the native `rms_mean /
rms_truth = 0.59` outside will need `~10x` the iterations to reach `0.2`. Read the mean's
fine-scale content outside the footprint as unmixed, not as structure.

Whole-box shell diagnostics are the wrong tool here and are recorded only for continuity: the
mean's `cos(dphi) = +0.661 / +0.591 / +0.418 / +0.054 / +0.002` (MAP `+0.824 / +0.737 / +0.553 /
+0.160 / +0.011`) average a constrained half and a free half, and the hard edge leaks power
between shells in a whole-box FFT (the standing rule about un-apodized crops applies to the
sample's own diagnostics, not just to comparisons). The `x`-profiles are the statistic that
answers the question asked.

## 31.5 An unexpected finding: the unobserved half's largest modes are amplified, not shrunk

Low-passing the fields at `k < 0.058` (the lowest shell, wavelengths 108-250 Mpc/h) and
measuring per half:

| `k < 0.058` | rms / rms_truth, observed | unobserved | corr with truth, observed | unobserved |
|---|---|---|---|---|
| MAP | 0.96 | **1.36** | 0.84 | **0.82** |
| posterior mean | 1.04 | **1.43** | 0.60 | 0.73 |
| last state | 1.01 | 1.32 | 0.58 | 0.71 |

(the observed-half correlations at this `k` are contaminated by the 108 Mpc/h filter kernel
reaching across the edge; at `k < 0.133` they read `0.87 / 0.82 / 0.81` and the unobserved
amplitudes `0.86 / 1.04 / 1.16`, so the excess is confined to the lowest shell.) Two things at
once: the unobserved half's largest modes ARE constrained in phase by the observed galaxies
(`r = 0.7-0.8` with the truth for the MAP, the mean and single states -- the long-range force
and the streaming across the plane transmit them, which is the same physics the tiling work
measured as the tidal environment), and their amplitude runs `1.3-1.4x` the truth's, in the MAP
as much as in the chain. A Gaussian posterior cannot do this (its mean shrinks, its samples have
at most prior power); a nonlinear one can when a direction is weakly and only indirectly
constrained -- the model buys observed-half likelihood with cheap prior in the modes the data do
not see directly, the mechanism CLAUDE.md's prior-arbitrage rule describes and the one §27's
flat control showed as `A = 1.46` at the lowest shell of a full-band cold start. It is a
property of the posterior the chain is sampling (the L-BFGS MAP and 178 HMC states agree on
it), not a sampler artefact; whether it is the posterior's only basin is not tested here -- a
second chain whose unobserved half starts at zero rather than a prior draw, or at the truth,
would say. Nothing in the survey-window physics the user asked about depends on it: it is the
lowest-shell amplitude of the free half, and the profiles, the std map and the movie are what
they are with or without it.

## 31.6 Deliverables and the runner changes

* `results/p_suite/heft_hmc_window_explore_res128_L250.mp4` (+ `_final.png`): one frame per
  iteration -- truth | state | running mean | running std for `delta_L`, and truth | state |
  running mean | the data in the footprint for `delta_g^s`, native `128^2` px; below, `r(x)`
  and `rms(x)` profiles of state and mean with the survey edges marked, whole-box `r(k)`, and
  the `-ln P` trace.
* `results/p_suite/heft_hmc_window_map_vs_mean_res128_L250.png`: truth | MAP | posterior mean
  | per-cell posterior std; truth | MAP | posterior-predictive mean | the observed data;
  profiles (`r(x)`, `rms(x)`, std/prior), whole-box `r(k)` and `P/P_true`, the posterior-
  variance fraction and the mean-vs-MAP ratios.
* `investigations/heft_hmc_phases.py` (`HH_WIN`, `HW_*` -- the `HH_WIN=0` path is unchanged:
  the RES=32 smoke reproduces the pre-change record to `1e-10` on every MAP iteration),
  `heft_hmc_window_render.py`, `heft_hmc_window_map_vs_mean.py`;
  `$PSCRATCH/hyppm_runs/hmc_phases_win128/` (`history.json` with per-iteration profiles,
  `meta.json`, `frames.npz` with `window`/`data_obs`/`sd*`, `samples/`, `dL_{true,map,mean,
  std}.npy`, `late_*.npy`, `mass_hat.npy`, `s_{start,map,mean,std,final}.npy`, `run.log`,
  `run_v1_aborted_cgv50.log`).

## 31.7 Follow-up: why the unobserved half's largest modes barely move, and what moves them

The user's reading of the §31 movie -- "the very large scale modes on the unobserved side do not
move very much and stay near the initial guess", "we seem to have a periodic implementation",
"the posterior mean shows overdensities that have been smoothed by the walk but are still not
colocated with any real features" -- is right on all three counts, and the three are one thing.
The box IS periodic (the forward model, the prior and the FFT taper all are), so the
"unobserved half" is a 125 Mpc/h slab bounded by observed galaxies on BOTH faces (`x = 125` and
`x = 0 == 250`). A mode whose wavelength is comparable to the slab cannot change inside it
without changing the model's galaxies in the footprint: the lowest shell (`k < 0.058`,
`lambda = 108-250 Mpc/h`) is not unconstrained at all, and the chain's job there is to reach and
then sample a narrow, curved valley, not to wander. The diagnostics below say which modes are
pinned, which are free, and why a correctly-implemented HMC crawls in the pinned ones; three
chains then tested three levers in parallel on the node's free GPUs, and a fourth is running.

### 31.7.1 Per-region Fisher: pinned below `k ~ 0.06`, free above `k ~ 0.13`

`measure_mass` now probes three families -- footprint-localized (`W xi`), unobserved-localized
(`(1-W) xi`) and whole-box -- and reports the per-region Fisher per shell (`F_obs`, `F_un`, in
units of the prior's curvature, so `1/(1+F)` is the posterior variance fraction along that
probe). At the §31 MAP:

| shell `k` [h/Mpc] | `n_modes` | `F_obs`, half box | `F_un`, half box | `F_obs`, quarter footprint | `F_un`, quarter |
|---|---|---|---|---|---|
| 0.025-0.058 | 38 | 3296 | **960** | 2411 | **503** |
| 0.058-0.133 | 315 | 420 | **45** | 361 | 29 |
| 0.133-0.305 | 3627 | 28.2 | 1.50 | 29.6 | 2.10 |
| 0.305-0.701 | 42679 | 0.49 | 0.076 | 0.59 | 0.063 |
| 0.701-1.610 | 510263 | 0.0021 | 0.0020 | 0.0068 | 0.0021 |

An unobserved-side perturbation in the lowest shell has a posterior width `~3%` of the prior's
(`1/sqrt(961)`), the next shell `~15%`; only from `k ~ 0.13` up is the unobserved side
genuinely prior-like (`F_un ~ 1.5 -> 0.08`). Halving the footprint (quarter box observed, the
slab now 187.5 Mpc/h) halves `F_un` in the two lowest shells but does not free them. This is
the survey-window physics in Fisher terms: the largest modes of a periodic box are shared
between its halves.

### 31.7.2 The swap test: the chain sits in a valley, not on a point

If those modes were simply pinned near their posterior mean, replacing a state's
unobserved-side `k < k_swap` content by the MAP's (or the truth's) would cost little.
`heft_hmc_window_eval.py` rebuilds the windowed objective and does exactly that, leaving the
observed side and everything above `k_swap` untouched:

| state | `-ln P` | un-side `k < 0.058` <- MAP | <- truth | un-side `k < 0.133` <- MAP | <- truth |
|---|---|---|---|---|---|
| §31 chain, state 207 (sandwich mass) | 1 233 532 | **+2640** | +2263 | +2492 | +2675 |
| chain A, state 39 (regional mass) | 1 156 534 | **+7858** | +5102 | +6644 | +5616 |
| the chain start (MAP inside, prior draw outside) | 372 224 | +18 | +18 | +41 | +248 |

(`-ln P` of the truth is `1 232 983`, of the MAP `183 985`; the increments are almost entirely
likelihood, `|dprior| <= 150`.) Thousands of nats to move a 38-mode subspace to a value that is
itself in the posterior's bulk: each chain's unobserved-side large scales are locked to the
compensating fine-scale content within a few tens of Mpc/h of the edge, on both sides of it,
and the posterior in these directions is a long, curved, degenerate valley. The start has no
such coupling (`+18`) because its halves were glued, not fitted. A leapfrog at `eps = 0.006`
crawls along that valley; it does not cross it.

### 31.7.3 Three levers, run in parallel

| chain | footprint | mass matrix | extra | `L_leap` | `eps` (frozen) | its / samples | accept |
|---|---|---|---|---|---|---|---|
| §31 (reference) | half | sandwich `I + TWT` | -- | 30 | 0.0077 | 208 / 178 | 0.97 |
| A `win128r` | half | regional `I + B_o F_o B_o + B_u F_u B_u` | -- | 45 | 0.0064 | 127 / 97 | 0.96 |
| B `win128q` | **quarter** (`x < 62.5`) | regional | -- | 45 | 0.0103 | 127 / 97 | 0.99 |
| C `win128c` | half | regional | **unobserved-block HMC every 2nd it** (`L_un = 10`, own `eps_un`) | 45 | 0.0058 / `eps_un` 0.0719 | 160 / 120 | 0.92 full, 0.70 block |
| D `win128d` | half | regional | unobserved-block HMC every 2nd it, **`L_un = 40`** | 45 | 0.0060 / `eps_un` 0.0561 | 107 / 67 | 0.85 full, 0.76 block |

All start from the same state (§31 MAP in the footprint, prior draw `rng 11` outside,
`s_start.npy`) on the same mock; the regional mass converges faster in PCG than the sandwich
(`1e-9` at 60 iterations against `6e-7` at 150), so `HW_CG_V=60`, `HW_CG_K=120` there. The
block update (`HW_BLOCK=1`) is a Gibbs-style component move: momentum
`(1-W)(xi_1 + B_u sqrt(F_u) xi_2)`, mass `(1-W) M (1-W)`, force `(1-W) grad U`, its own
dual-averaged step size; exact (a symplectic, reversible move on a subspace with the usual
Metropolis test), `21 s` against `91 s` for a full trajectory. Its step size froze at
`eps_un = 0.0719`, 12x the full update's, because the block's stiffest direction is the
unobserved slab's own, not the footprint's; its `dH` in sampling is `+0.4` median, `+1.9` max.

`heft_hmc_window_mixing.py` band-passes the saved states on the whole box, restricts them to
each region, and reports the mean correlation between states `lag` iterations apart, plus the
correlation of the last state with the start and the truth. Unobserved region, sampling phase,
every 4th state:

| chain | shell | lag 4 | lag 20 | lag 80 | start-last | last-truth | mean-truth | std / prior |
|---|---|---|---|---|---|---|---|---|
| §31 | 0.025-0.058 | 0.99 | 0.98 | 0.96 | **-0.04** | **0.71** | 0.73 | 0.25 |
| A | | 1.00 | 1.00 | 0.98 | **0.95** | **-0.04** | -0.06 | 0.05 |
| B | | 1.00 | 0.99 | 0.96 | 0.92 | 0.13 | 0.14 | 0.09 |
| C | | 1.00 | 0.99 | 0.97 | **0.68** | **0.34** | 0.29 | 0.08 |
| D | | 0.99 | 0.98 | (0.96 at lag 40) | **-0.07** | **0.77** | **0.81** | 0.12 |
| §31 | 0.058-0.133 | 0.92 | 0.72 | 0.50 | 0.19 | 0.14 | 0.17 | 0.62 |
| A | | 0.99 | 0.97 | 0.88 | 0.83 | 0.13 | 0.14 | 0.22 |
| B | | 0.98 | 0.89 | 0.65 | 0.56 | 0.08 | 0.09 | 0.37 |
| C | | 0.98 | 0.91 | 0.71 | 0.55 | 0.20 | 0.17 | 0.37 |
| D | | 0.78 | 0.49 | (0.35 at lag 40) | 0.17 | 0.25 | 0.31 | 0.56 |
| §31 | 0.133-0.305 | 0.90 | 0.59 | 0.17 | 0.08 | 0.05 | 0.05 | 0.74 |
| A | | 0.92 | 0.68 | 0.27 | 0.18 | 0.03 | 0.05 | 0.59 |
| B | | 0.83 | 0.43 | 0.09 | 0.05 | 0.02 | 0.05 | 0.75 |
| C | | 0.77 | 0.39 | 0.13 | 0.08 | 0.06 | 0.08 | 0.76 |
| D | | **0.08** | 0.07 | (0.06 at lag 40) | 0.02 | 0.05 | 0.12 | 0.86 |
| §31 | 0.305-0.701 | 0.89 | 0.57 | 0.11 | 0.01 | 0.01 | 0.01 | 0.78 |
| A | | 0.85 | 0.44 | 0.05 | 0.01 | 0.01 | 0.01 | 0.74 |
| B | | 0.65 | 0.12 | 0.01 | 0.00 | 0.00 | 0.00 | 0.88 |
| C | | 0.58 | 0.12 | 0.02 | 0.00 | 0.01 | 0.02 | 0.89 |
| D | | -0.02 | 0.02 | (0.02 at lag 40) | 0.01 | 0.01 | 0.02 | 0.92 |

and the whole-box lowest-shell `cos(dphi)` through the run (all start at `+0.130`):

| chain | it 0 | it 10 | it 30 | it 60 | it 100 | last |
|---|---|---|---|---|---|---|
| §31 (sandwich) | **+0.486** (`eps = 0.17`, `dH = -4.1`, accepted) | +0.626 | +0.629 | +0.643 | +0.668 | +0.653 (207) |
| A (regional) | +0.146 (`eps = 0.085`, accepted) | +0.193 | +0.233 | +0.274 | +0.317 | +0.310 (126) |
| C (regional + block) | +0.143 | +0.404 (block its 5 and 7 at `eps_un = 0.11, 0.20`) | +0.478 | +0.536 | +0.600 | +0.629 (159) |
| D (regional + block, `L_un = 40`) | +0.141 | +0.751 (**+0.632 after the FIRST block move**, `eps_un = 1.2`, `dH = -5.6`) | +0.858 | +0.915 | +0.904 | +0.902 (106) |

Reading the two tables together:

* **The §31 chain's large-scale relaxation was ONE accepted trajectory.** Its first warm-up
  proposal, at the dual-averaging start `eps = 0.17` (22x the step it settled on), `L = 30`,
  went downhill (`dH = -4.1`) and carried the whole-box lowest-shell `cos` from 0.13 to 0.49 in
  a single move; the remaining 207 iterations took it to 0.65 and then held it (unobserved
  region: lag-160 correlation 0.94, posterior std 0.25 of the prior's -- a slow drift along
  the valley, not fluctuation). "Stays near the initial guess" was true of everything after
  that first move.
* **The regional mass alone (A) froze the large scales.** No such move (its first proposal at
  `eps = 0.085` moved `cos` by 0.016), then 126 iterations of crawl: last state
  0.95-correlated with the start, `-0.04` with the truth, posterior std `0.05x` the prior.
  The reason is not the one first guessed (that the sandwich over-masses the unobserved side):
  evaluated in the GRADIENT direction at chain A's state, the regional mass is the heavier one
  -- `<v, M v> = 640` (regional) against `190` (sandwich) for the unit vector along the
  unobserved-side `k < 0.058` gradient (`heft_hmc_window_eval.py`) -- so at the same `eps` it
  moves `3.4x` more slowly along the valley. A mass built from region-localized probes measures
  the STIFF directions (change the large-scale mode alone, `F_un = 960`); the valley direction
  (change it together with its compensating edge content) is soft and is exactly what such
  probes cannot see. The regional mass is not the fix for this; the sandwich stays the better
  full-update mass under a window.
* **The quarter footprint (B) helps modestly**: the `0.058-0.133` band decorrelates (lag-80
  0.65 vs A's 0.88), `k > 0.3` decorrelates in 20 iterations instead of 80 (`eps = 0.0103`),
  and its MAP shows no low-k inflation (`A = 0.73` at the lowest shell against §31.5's 1.36).
  The lowest shell is still locked to the start (0.92): a 187.5 Mpc/h slab is narrower than a
  250 Mpc/h wavelength.
* **The block updates (C) are the lever that moves the large scales without luck.** With no
  large-step move (its full-update warm-up proposals were rejected or moved nothing), the
  block updates carried the lowest shell from 0.13 to 0.63 steadily -- two block moves in
  warm-up (`eps_un = 0.11, 0.20`) to 0.40, then the sampling phase at the frozen
  `eps_un = 0.0719` from 0.49 to 0.63 -- and by the last state the unobserved lowest shell is
  0.68-correlated with the start and 0.34 with the truth, still relaxing (`cos` was rising by
  0.01 per 20 iterations at the end). Everything above `k = 0.13` on the unobserved side mixes
  faster than in any other chain (lag-4 correlations 0.77 / 0.58 / 0.55 against A's 0.92 /
  0.85 / 0.84, posterior std 0.76-0.92 of the prior's). The figure shows the consequence the
  user asked for: the mean's unobserved-side rms is `0.41x` the truth's (A: 0.64, §31: 0.59,
  B: 0.46 -- `n_eff ~ 6` prior draws against `~2.5-3`), its `r(x)` there `+0.07 / -0.05`, and
  the per-cell posterior std `0.90` of the prior's (A 0.76, §31 0.80-0.82). The cost: the
  observed side saw only 60 full trajectories in 9000 s, so its `k > 0.3` modes are less mixed
  than A's (std 0.57 of prior against 0.71) -- the block moves are cheap (20% of the wall
  time) but they do not move the footprint.
* **A NaN-guard was needed**: the block PCG hit an exact zero residual on its first call
  (`0/0`); `alpha`/`beta` are now `jnp.where`-guarded in all three PCG variants. A `dH = nan`
  in a warm-up block proposal (it 3, `eps_un = 0.074`) came from the forward model at an
  overlarge step, not the solve; it was rejected and dual averaging moved on.

* **Chain D -- C's setup with `L_un = 40` -- finishes the job.** With four times the block
  trajectory length (`80 s` per block move instead of `21 s`; its first attempt was killed at
  iteration 15 by the end of the node allocation, log `hmc_phases_win128d_killed_2117.log`,
  and it was relaunched unchanged), the FIRST block move -- at the dual-averaging start
  `eps_un = 1.2`, forty steps, downhill `dH = -5.6` -- carried the whole-box lowest-shell `cos`
  from 0.14 to 0.63, the same single-move jump the §31 sandwich chain got by luck, and the
  block updates then took it to 0.86 by iteration 30 and 0.90-0.92 thereafter (the MAP's is
  0.83; the posterior mean's 0.93). In the unobserved region the lowest shell ends
  UNCORRELATED with the start (`-0.07`) and `0.77`-correlated with the truth (mean `0.81`),
  i.e. the valley has been traversed to the posterior's own configuration; the
  `0.058-0.133` band decorrelates in `~40` iterations (lag-4 0.78, lag-40 0.35) and everything
  above `k = 0.13` in FOUR (lag-4 correlation `0.08 / -0.02`, posterior std `0.86-0.92` of the
  prior's). `eps_un` froze at 0.056 (10x the full step), block `dH` median `+0.2`, max `+1.1`,
  acceptance 0.76. The remaining slowness is the lowest shell itself (lag-40 correlation 0.96
  at `std/prior = 0.12`): it has reached its narrow valley and now fluctuates there, which is
  what the periodic geometry allows. The figure (`_block40`) shows the unobserved half as it
  should look under this geometry: the mean's rms there is `0.20 / 0.17` of the truth's (§31:
  0.59, C: 0.41), the per-cell posterior std `0.96-0.97` of the prior's (§31: 0.80-0.82), the
  mean's `r(x)` at the deepest slabs `-0.04`. **This is the periodic half box's definitive result**:
  in this geometry the unobserved large scales are pinned (§31.7.1-2) and the block updates
  with long trajectories are what takes a chain to the pinned configuration and mixes
  everything else; the 500-750 Mpc/h super-box runs of §32 are where they are actually free.

### 31.7.4 What "letting the large scales wander" can and cannot mean here

* Modes with `lambda >~` the unobserved slab's width are constrained by the data through the
  periodic geometry (`F_un = 500-960`) and their posterior is a narrow valley coupled to the
  edge. No correct sampler will make them wander; a sampler that did would be sampling the
  wrong distribution. What a better sampler does is traverse the valley faster -- the block
  updates -- so the mean converges to the posterior mean (which correlates with the truth at
  `r ~ 0.7` in the lowest shell, §31.5) instead of remembering the start or the first move.
* Modes below `~50 Mpc/h` (`k > 0.13`) on the unobserved side are free and DO wander in every
  chain (std/prior 0.6-0.9, lag-80 correlation `< 0.3`); the smoothed overdensities in the
  §31 mean at those scales are the residual of `n_eff ~ 3` prior draws, not structure, and
  they shrink toward `delta = 0` as the chain mixes (0.59 -> 0.41 of the truth's rms from §31
  to C).
* For a real survey the unobserved region should not sit inside a periodic box of the
  survey's own size: the geometry wants a padded box whose unobserved volume is at least a
  correlation length wider than the footprint on every side (the `hyppm.chunked` padded
  super-box of §27-28), so that the large modes have room to be free. The periodic half box
  was the right first test of the likelihood and the mass matrix; it is the wrong geometry
  for a statement about how free the unobserved region is.

### 31.7.5 Deliverables

* `results/p_suite/heft_hmc_window_{explore,map_vs_mean}_res128_L250_{regional,quarter,block,block40}.{mp4,png}`
  (captions now name the mass-matrix kind and the block setting);
  `results/p_suite/heft_hmc_window_mixing_res128_L250.png` (lag-correlation curves per band,
  unobserved region solid, observed dotted, all five chains).
* `investigations/heft_hmc_window_mixing.py` (per-band, per-region lag correlations from
  saved states), `heft_hmc_window_eval.py` (the swap test, gradient projection, mass in the
  gradient direction), `heft_hmc_phases.py` (`HW_MASS=regional|sandwich|diag`, `HW_BLOCK`,
  `HW_BLOCK_EVERY`, `HW_BLOCK_NLEAP`, `HW_BLOCK_EPS0`, `HW_FRAC`, `HW_INIT_MASK`;
  `measure_mass` returns `F_obs/F_un/F_full`; guarded PCG divisions).
* `$PSCRATCH/hyppm_runs/hmc_phases_win128{r,q,c,d}/` (each with `run.log`, `history.json`
  carrying `mass_shells` = the per-region Fisher, `s_start.npy`, `mass_hat{,_un}.npy`,
  `samples/`).

# 32. The windowed HMC on the NON-PERIODIC forward model: the unobserved region is free

The user's verdict on §31.7 -- "we still see the large scales getting fixed here. We NEED to use
the non-periodic version of our forward model. Try again and check that the unconstrained large
scales are sufficiently flexible" -- is the right one: §31's geometry, a periodic 250 Mpc/h box
with half of it observed, gives the unobserved half observed neighbours on BOTH faces, and no
sampler can free a mode that the model's periodicity ties to the footprint. This section rebuilds
the windowed HMC on the open-boundary chunk forward model of §27 (`hyppm.chunked.run_chunk`):
the prior lives on a periodic SUPER-BOX several times the footprint, the observed footprint is a
cube inside it whose galaxies are predicted by an open chunk (footprint + buffer, 2LPT ghosts
from the super-box field on a decimated ghost mesh, particle-inflow BC), and the field outside the
footprint enters the likelihood ONLY through the ghost potential and the buffer -- never through a
periodic image.

## 32.1 What was built (`investigations/heft_hmc_open.py`)

A patched copy of `heft_hmc_phases.py` (the prior, mass matrices, block updates, sampler, outputs
are the same code):

* **Forward.** `chunk_infer_rsd_smooth.make_core` on ONE chunk: the footprint cube of `HO_NC`
  cells plus `HO_BUF` cells of buffer (`NL = NC + 2 BUF`), `run_chunk` with Option A's fixed
  relaxation budget (5 e-folds at the chunk's own lowest Dirichlet mode), HEFT weights and the
  LOS-dispersion kernel from the super-box operators, redshift-space deposit; the core is
  embedded in a zero super-box array so every whole-box diagnostic of the runner still works.
  2LPT ghosts from the super-box field, ghost mesh decimated by `HO_GF`.
* **Likelihood.** Plain real-space Gaussian on the footprint voxels, `N^-1 = n_bar dx^3`
  (ATLAS), NO taper (`HO_TAPER=0`): the mock is the same forward at the truth plus shot noise, so
  the absolute gate is `E[nll(truth)] = N_obs/2` exactly.
* **Window.** A cube (`window_profile` is one axis of it, `window_3d` the outer product, so the
  smoothed-edge start and the block mask work unchanged). Profiles are per shell of SIGNED
  CHEBYSHEV DISTANCE from the footprint faces (`-1` = the face layer inside, `+1` = the first
  layer outside, periodic), replacing the slab profiles.
* **Fisher probes** banded by that distance: `obs` (footprint), `un_near` (1..BUF cells
  outside, i.e. the buffer zone), `un_mid` (BUF+1..2 BUF), `un_far` (> 2 BUF), plus `un` and
  `full` as before.
* **Start.** `HW_START=truth`: the TRUTH inside the footprint (edge smoothed over 3 cells), an
  independent prior draw outside -- the ideal "known-good point" for the footprint, and the same
  glued start §31 used for the outside.

## 32.2 Geometry and gates

Two super-boxes at the §27 resolution `dx = 3.906 Mpc/h` (the HEFT RSD model is validated there),
footprint 64 cells = 250 Mpc/h (the §30/31 box), buffer 13 cells = 50.8 Mpc/h (must exceed the
LOS kernel's 12-cell half-extent), `n_bar = 3e-4` -> 4700 galaxies in the footprint as in §30:

| run | super-box | RES | ghost mesh | unobserved depth per face | chunk `NL` |
|---|---|---|---|---|---|
| `open128` | 500 Mpc/h | 128 | 128^3 (`GF=1`) | 125 Mpc/h (32 cells) | 90 |
| `open192`, `open192s12` | 750 Mpc/h | 192 | 96^3 (`GF=2`) | 250 Mpc/h (64 cells) | 90 |

Gates: window gate `nll(truth)/E = 1.0020` (500 box) and `1.0051` (750 box, `1.8 sigma` of the `+-0.0028` expected) (750 box); gradient check
`1.1e-4` at RES=128 (a `1e-3` perturbation, finite differences); mass-op symmetry `~1e-15`, PCG
residual `1e-9` at 60 iterations, `2K/(N-1) = 1 +- 0.001`; block operator `2K/N_un = 1`.
Cost: one value-and-gradient of the open forward is `0.45 s` at RES=128 and `~0.9 s` at RES=192
(the chunk is the same `90^3`; the super-box operators, the ghost 2LPT and the prior FFTs are what
grow), against `1.9 s` for the periodic 128^3 model -- the open model is CHEAPER than the periodic
one it replaces because the dynamics run only on the footprint and its buffer.

## 32.3 The per-region Fisher: free beyond ~100 Mpc/h at every scale shorter than the footprint

Measured at the truth-inside/zero-outside start (the same probes and units as §31.7.1; `1/(1+F)`
is the posterior variance fraction along the probe):

**750 Mpc/h super-box (`open192`)**

| shell `k` [h/Mpc] (`lambda` [Mpc/h]) | `n_modes` | `F_obs` footprint | `F_un_near` 4-51 Mpc/h out | `F_un_mid` 55-102 | `F_un_far` > 102 |
|---|---|---|---|---|---|
| 0.008-0.021 (300-750) | 50 | 3312 | 500 | 62 | **33** |
| 0.021-0.052 (120-300) | 520 | 1160 | 118 | 13.8 | **0.57** |
| 0.052-0.130 (48-120) | 7561 | 97 | 5.9 | 0.72 | **~0** |
| 0.130-0.323 (19-48) | 114387 | 5.8 | 0.11 | ~0 | ~0 |
| 0.323-0.805 | 1750792 | 0.03 | 0.006 | ~0 | ~0 |

**500 Mpc/h super-box (`open128`)**

| shell `k` (`lambda`) | `n_modes` | `F_obs` | `F_un_near` | `F_un_mid` | `F_un_far` > 102 Mpc/h |
|---|---|---|---|---|---|
| 0.013-0.029 (217-500) | 38 | 924 | 103 | 39 | 14.8 |
| 0.029-0.066 (95-217) | 315 | 421 | 17.6 | 3.6 | 0.16 |
| 0.066-0.153 (41-95) | 3627 | 56 | 0.78 | ~0 | ~0 |
| 0.153-0.350 | 42679 | 2.9 | 0.05 | ~0 | ~0 |

Against the periodic half box (§31.7.1: `F_un = 960` at `k < 0.058` and `45` at
`0.058-0.133`), the unobserved region beyond ~100 Mpc/h from the footprint is FREE at every
wavelength shorter than the footprint itself (`F_un_far = 0.57` at `lambda = 120-300` Mpc/h,
`~0` above `k = 0.05`), and only the modes LONGER than the footprint (`lambda > 300` Mpc/h, 50
of them in the 750 box) keep a constraint -- `F = 33`, a posterior width `17%` of the prior's,
against `3%` in the periodic box -- which is the footprint's genuine tidal response to a
super-footprint mode, the physics an infinite universe would also have, not periodicity. The
buffer zone (`un_near`, within 51 Mpc/h) is constrained at all `k <= 0.13`, as it should be: its
particles stream into the footprint and its potential is the footprint's boundary condition.

## 32.4 Two things the first attempt taught, both start-configuration artefacts

* **Do not L-BFGS-polish a truth-inside / zero-outside start on this model.** Ten iterations of
  the runner's MAP polish, from the truth in the footprint and nothing outside, drove the
  super-box's lowest shell to `A = 4.1` (500 box) and left the likelihood Fisher NEGATIVE along
  the low-k probes (`F_obs = -5454`), and the chain then produced `dH = nan` trajectories. The
  zeroed outside is a huge model mismatch at the footprint's faces (missing ghost potential,
  missing buffer inflow), and the cheapest repair in prior units is the handful of super-box modes
  whose tidal field reaches the whole footprint -- the prior-arbitrage mechanism of §31.5 and
  §27's flat control, triggered by the start rather than by the data. The chains reported below
  use `HH_MAP_ITERS=0`: the truth inside is already the best available point.
* The dual-averaging start step must be small (`HH_EPS0 = 0.003`, `HW_BLOCK_EPS0 = 0.02`): the
  first proposals at `eps = 0.17` / block `eps = 0.28` were NaN.

## 32.5 The chains

| run | `eps` (full) | `eps_un` (un-block, `L_un = 40`) | `eps_far` (far-block, `L_far = 20`) | its / samples | accept full / un / far | s per it (full / un / far) |
|---|---|---|---|---|---|---|
| `open128` (500 box, no far block) | 0.0317 | 0.0310 | -- | 600 / 560 | 0.81 / 0.86 / -- | 17 / 21 / -- |
| `open192` (750 box, seed 11) | 0.0287 | 0.0383 | 0.0342 | 503 / 463 | 0.84 / 0.64 / 0.80 | 27 / 29 / 16 |
| `open192s12` (750 box, seed 12) | 0.0341 | 0.0314 | 0.0291 | 483 / 443 | 0.73 / 0.80 / 0.86 | 28 / 30 / 17 |

All at `L_leap ~ 30`, 40 warm-up iterations, dual averaging to 0.7; the far block takes every
second block slot (`full, un, full, far, ...`). Energy errors in sampling: full `dH` median
`0.1-0.2`, 90th percentile `0.6-1.1`; un-block median `0.1-0.5`; far-block median `0.1-0.2`,
max `1.0`; one NaN trajectory per chain (rejected). The step sizes are FIVE times the periodic
chains' (`0.006`): with the footprint at the truth and the footprint Fisher in the mass, the
stiff directions are handled, and the unobserved region's are prior-like.

**The whole-box lowest-shell `cos(dphi)` WANDERS** (the super-box's `lambda = 300-750` Mpc/h
modes; in the periodic half box this number sat at `0.62-0.67` for 200 iterations, and at
`0.90 +- 0.01` in chain D once it had reached the valley):

| chain | it 40 | 100 | 200 | 300 | 400 | 500 | last |
|---|---|---|---|---|---|---|---|
| `open192` | +0.34 | +0.45 | +0.49 | +0.20 | +0.22 | -0.03 | -0.03 (502) |
| `open192s12` | +0.52 | +0.53 | +0.49 | +0.18 | +0.14 | -- | +0.14 (482) |
| `open128` | +0.42 | +0.57 | +0.55 | +0.40 | +0.63 | +0.44 | +0.52 (599) |

and the two seeds' posterior means agree shell for shell -- `cos = +0.522 / +0.293 / +0.202 /
+0.105 / +0.004` (seed 11) against `+0.520 / +0.313 / +0.205 / +0.105 / +0.003` (seed 12),
`A = 0.63-0.67 / 0.35 / 0.23 / 0.16 / 0.10` -- from unobserved-side starts that are
independent draws: the posterior mean is a property of the posterior, not of the start.

## 32.6 Mixing and posterior width by region: the far unobserved region is free

`heft_hmc_window_mixing.py` (cube-aware: regions `obs` = footprint, `un_near` = 1..13 cells
outside, `un_far` = more than 26 cells = 102 Mpc/h outside) on the saved states, sampling phase,
every 4th state; `std/prior` is the states' band-passed std in the region over the truth's.

**750 box, seed 11 (`open192`; seed 12 agrees to `+-0.03` everywhere)**

| region | band `k` [h/Mpc] (`lambda` [Mpc/h]) | lag 4 | lag 20 | lag 80 | lag 160 | start-last | last-truth | mean-truth | std / prior |
|---|---|---|---|---|---|---|---|---|---|
| **far** (> 102 out) | 0.008-0.021 (300-750) | 0.93 | 0.77 | 0.42 | 0.25 | 0.01 | -0.13 | 0.27 | **0.80** |
| | 0.021-0.052 (120-300) | 0.52 | 0.12 | 0.02 | 0.01 | 0.00 | -0.03 | 0.02 | **0.98** |
| | 0.052-0.130 (48-120) | 0.10 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.01 | **0.99** |
| | above 0.13 | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.99 |
| near (buffer zone) | 0.008-0.021 | 0.97 | 0.90 | 0.75 | 0.69 | 0.40 | 0.49 | 0.80 | 0.50 |
| | 0.021-0.052 | 0.78 | 0.59 | 0.45 | 0.36 | 0.01 | 0.22 | 0.47 | 0.78 |
| | 0.052-0.130 | 0.32 | 0.18 | 0.14 | 0.13 | 0.06 | 0.10 | 0.34 | 0.93 |
| | 0.130-0.323 | 0.12 | 0.03 | 0.02 | 0.02 | 0.01 | 0.01 | 0.11 | 0.98 |
| footprint | 0.008-0.021 | 0.96 | 0.90 | 0.75 | 0.69 | 0.38 | 0.69 | 0.73 | 0.49 |
| | 0.021-0.052 | 0.93 | 0.87 | 0.84 | 0.81 | 0.60 | 0.75 | 0.88 | 0.39 |
| | 0.052-0.130 | 0.88 | 0.84 | 0.80 | 0.76 | 0.67 | 0.71 | 0.86 | 0.47 |
| | 0.130-0.323 | 0.75 | 0.51 | 0.34 | 0.30 | 0.28 | 0.28 | 0.51 | 0.79 |
| | 0.323-0.805 | 0.42 | 0.04 | 0.01 | 0.01 | 0.01 | 0.01 | 0.04 | 0.98 |

**500 box (`open128`, no far block)**: far region (> 102 Mpc/h out) `lambda = 217-500`:
lag-160 0.22, start-last 0.01, last-truth 0.07, mean-truth 0.31, std/prior 0.79; `95-217`:
lag-20 0.08, std/prior 1.01, mean-truth 0.14; `41-95` and above: lag-4 `<= 0.04`, std/prior
`0.97-1.00`, mean-truth `<= 0.03`. The near zone: `0.51 / 0.88 / 0.95` std/prior, mean-truth
`0.68 / 0.41 / 0.31` in the three lowest bands.

Read against §31.7's tables (periodic half box, unobserved region: `k < 0.058` lag-80 `0.96-0.98`,
start-last `0.68-0.95`, std/prior `0.05-0.25`; `0.058-0.133` lag-80 `0.5-0.9`, std/prior `0.2-0.6`):

* **Beyond ~100 Mpc/h from the footprint the unobserved region is free at every wavelength
  shorter than the footprint** -- posterior std `0.98-1.00` of the prior's, the mean
  uncorrelated with the truth (`0.00-0.03`), the states uncorrelated with the start (`0.00`),
  and the chain decorrelates them in 4 iterations above `k = 0.05` and in ~20 at `lambda =
  120-300` Mpc/h. This is the "wander" the periodic geometry could not give.
* **Wavelengths longer than the footprint (`300-750` Mpc/h) are 80% free far away** (std/prior
  0.80, decorrelating over ~150 iterations, mean-truth 0.27): the footprint's tidal response to
  a super-footprint mode is real information, but it fixes only ~20% of that mode's width, not
  the 97% the periodic half box imposed. (The Fisher probe's `F_far = 33` for this shell
  overstates the constraint: a hard-masked long-wavelength probe has edge content inside the
  footprint; the samples' own width is the honest number.)
* **The buffer zone is where the data reach**: `mean-truth 0.80 / 0.47 / 0.34` and
  `std/prior 0.50 / 0.78 / 0.93` in the three lowest bands within 51 Mpc/h of the faces --
  the tides and the inflowing particles constrain the near field at `lambda >~ 50` Mpc/h, and
  the constraint fades with distance exactly as the figure's per-band `r(mean, truth)` curves
  show (`0.8 -> 0` over 50-150 Mpc/h for the lowest band, `0.5 -> 0` over ~60 Mpc/h for the
  next). The mean's rms outside the buffer is `0.10` of the truth's -- the "drop toward
  `delta = 0`" the user described in the first request, now real.
* **The far block earns its keep**: the far region's `0.021-0.052` band decorrelates in ~20
  iterations in the 750 box with the far block against ~20 in the 500 box without it (whose
  un-block step was similar), i.e. at this geometry the shared unobserved block at `eps ~ 0.03`
  already suffices for `lambda < 300`; the far block's own step froze at the same `0.03`
  (dual averaging on 10 warm-up moves, accept 0.80-0.86, `dH` median 0.1) -- its designed
  purpose, moving the far cells at their own scale, is not yet exploited and a longer warm-up
  or a larger `eps_far0` is the obvious next knob.
* **The footprint's own modes are the slow ones now**: at `k < 0.13` the observed region's
  lag-160 correlation is `0.7-0.8` and its posterior width is not yet characterized (per-band
  std/prior `0.7-1.0` with a mean still `0.85-0.93`-correlated with the truth it started at,
  and `1.17` at `0.13-0.32`): they are the stiff directions (Fisher `100-3000`), the mass
  handles them but `eps L = 0.9` radians per trajectory is short of a half period, and the
  chain started AT the truth. Nothing about the unobserved region depends on this; the
  footprint's posterior is §30's problem and would want `L_leap = 100+` or NUTS.


## 32.7 Deliverables

* `results/p_suite/heft_hmc_open_res192_L750_open192.png`, `_open192s12.png`,
  `heft_hmc_open_res128_L500_open128.png` (`heft_hmc_open_figure.py`: truth / mean / std / MAP
  slices with the footprint outlined; the footprint galaxy field, its posterior-predictive mean
  and the data; the mean band-passed to the lowest shell; `r(d)`, `rms(d)`, per-band std/prior
  and `r(mean, truth)` vs distance from the footprint faces, and the distance-banded Fisher);
  `heft_hmc_window_mixing_res192_L750_open.png` (far-region lag correlations, all three runs).
* `investigations/heft_hmc_open.py` (env: `HH_RES/HH_BOX` = super-box, `HO_NC`, `HO_BUF`,
  `HO_GF`, `HO_ORIGIN`, `HO_TAPER`, `HO_FAR_BLOCK`, `HO_FAR_NLEAP`, `HO_FAR_EPS0`, plus the
  `HW_*`/`HH_*` of the periodic runner; `HW_START=truth`), `heft_hmc_open_figure.py`,
  `heft_hmc_window_mixing.py` (cube-aware).
* `$PSCRATCH/hyppm_runs/hmc_open_{open128,open192,open192s12}/` (`run.log`, `history.json`
  with the per-region Fisher in `mass_shells`, `mass_hat{,_un}.npy`, `samples/`, `dL_*.npy`,
  `late_*.npy`, `frames.npz`, `meta.json`); the killed first attempts' logs
  (`hmc_open_*_killed_polish.log`, `hmc_open_open192*_nofar_killed.log`) for the record.

## 32.8 What this settles, and the standing rule

The survey-window question of §31 is answered in the geometry it should have been asked in:
with the observed footprint predicted by the open chunk inside a padded super-box, the
unobserved region more than a buffer-plus-correlation-length away from the footprint is a
prior draw at every scale the footprint can see, its mean decays to zero over ~100 Mpc/h, and
a plain HMC with the footprint's Fisher in the mass and block moves on the unobserved cells
samples it at `eps ~ 0.03`, five times the periodic chain's step. **Standing rule: a
survey-window inference in this project uses `heft_hmc_open.py`'s geometry -- footprint cube,
open chunk, padded super-box -- never a half-masked periodic box, and it is gated by the
distance-banded Fisher table (`F_un_far ~ 0` above the footprint's own scale) before any chain
is run.**


