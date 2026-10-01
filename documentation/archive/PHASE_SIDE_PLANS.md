# Phase-inference side plans: joint sampling + LEFTfield

> **Consolidated 2026-10-01** from `NEXT_STEPS_JOINT_SAMPLING.md`, `LEFTFIELD_QUESTIONS.md`. Each original file follows verbatim under a `ORIGINAL FILE:` banner; section numbers inside each part are unchanged.
>
> **Status:** EXECUTED/CLOSED -- joint sampling executed in PHASE_RESULTS 'NEXT_STEPS_JOINT_SAMPLING execution'; LEFTfield dropped as a dependency.


---

<!-- ORIGINAL FILE: NEXT_STEPS_JOINT_SAMPLING.md -->
# ORIGINAL FILE: `NEXT_STEPS_JOINT_SAMPLING.md`

# Next Steps: Joint Marginalized Sampling, Solver Acceleration, and Data-Scope Matching

**Companion to `PHASE_RESULTS.md`.** Read §0 first — five results this document previously rested
on are withdrawn, and building on them would waste a session.

**The headline change:** Item 2 established that profiling the field at its MAP biases the bias
parameters by **50–113σ**, with sign flips. That is not a caveat on MAP-based parameter inference;
it disqualifies it. The deliverable must be a **marginalized** parameter posterior, and that changes
what to build, what to accelerate, and what to gate.

---

## 0. What is withdrawn, and what survives

### Withdrawn — do not build on these

| claim | why |
|---|---|
| `+666` nats basin-mass preference for the worse-phase basin | Item 4: the diagonal-in-shells Laplace estimator's own systematic scales to `~4,321` nats at RES=64, `6.5x` the claimed effect. Accurate to `0.21%` only via coincidental near-cancellation of two independent `13%` errors (Jensen `-4175`, coupling `+4243`) that has no reason to hold between two different basins. |
| "inferring above-ceiling modes actively corrupts the basin ranking" | downstream of `+666` |
| the Occam-volume reading of the `F(k)=1` ceiling | downstream of `+666` |
| "restrict the inferred PARAMETERS to below the ceiling" | its only evidence was `+666`. **Untested, not measured.** |
| "the posterior prefers a basin without the truth's phases" | downstream of `+666` |

### Survives — each measured directly, not through the Laplace estimate

- **The `1528`-nat barrier and two-basin non-mixing.** Two chains, 20–40 within-chain sd apart,
  disjoint 95% CIs in all three well-constrained shells. `exp(-1528)` is the mechanism; no chain
  length repairs it.
- **Band-limiting the LIKELIHOOD is self-defeating:** `~9x` Fisher loss even in shell 1 where the
  taper is unity to machine precision, plus `~6 sd` of sampled shell-4 phase. High-`k` data carries
  information about low-`k` parameters through mode coupling.
- **Field-MAP profiling biases parameters by `50-113 sigma`** (Item 2). At the *true* field every
  bias recovers to `<= 2 sigma` with the transfer nuisance at `(0,0)` in the grid interior.
- **The ladder is deterministic** (shells 2–5 agree to 3–4 decimals across four cold seeds, `10.4`
  nats spread) and finds the **deepest** basin known — `~56` nats below the truth basin, `~104`
  below recon, with phase strictly between them.
- **`s_true` is a properly calibrated prior draw** (`-2 log_prior/RES^3 = 1.002177`, `0.8 sigma`;
  `-lnP(s_true) - -lnP(MAP) = 1.31e5 = d/2`). The `COSMO_KWARGS`-class explanation is excluded.
- **The realistic-noise posterior is well conditioned** for a preconditioned sampler: acceptance
  `1.00` across six doublings of `eps`.
- **`F(k) = 1` ceiling:** `0.673` (BGS) / `0.467` (ELG) / `0.386` (LRG) / `0.226` (QSO) h/Mpc, from
  `P_eps` measured on this project's own mock and verified resolution-robust.

### The single most consequential number

The truth-basin MAP has **`~10,078` nats better likelihood than the truth** and `50-113 sigma`
worse parameters. So `-lnP` is not merely a poor discriminator of phase — over this range it is
**anti-correlated with parameter accuracy.** Any procedure that selects on `-lnP` selects against
the thing being inferred. That is the Neyman–Scott pathology, and at `262,144` nuisance dimensions
against 5 parameters it is as severe as it gets.

---

## 1. TRACK A — Joint marginalized sampling (the deliverable)

### A.0 The missing row in Item 2's table — do this first, it is one evaluation

Item 2 profiled at three fields: `s_true`, the truth-basin MAP, the recon-basin MAP. **It did not
profile at the ladder basin** — which is the deepest known solution *and* the one a truth-free
pipeline actually reaches. Its parameter bias is the number a real analysis would suffer.

Run `heft_p3_1_basin_params.py` at the ladder solution, same widened `(c1,c2)` grid
(`[-3,3] x [-1,1]`), same Hermitian-weighted covariance. Report the `sigma` deviations alongside the
existing three rows.

Prediction: comparable to the other MAPs, i.e. `50-100 sigma`. If it is *not* — if the deepest basin
happens to have near-unbiased parameters — that changes the estimator argument substantially and
should be chased.

### A.1 Marginalize `b_i` analytically; do not profile

The `b_i` enter **linearly**, so with a Gaussian prior and Gaussian likelihood they marginalize in
closed form. Profiling maximizes; marginalizing integrates — and the difference is exactly the
`0.5 log det` term that fixes Neyman–Scott on those five dimensions.

`heft_bias_profile` already computes the weighted normal equations and
`[Re(X^H W X)]^-1`. The marginal is the same solve plus

```
log Z_b  =  loglik_at_bhat  +  0.5 * log det( 2 pi [Re(X^H W X)]^-1 )  +  log prior terms
```

Small change to an existing, validated function. **This alone does not fix the pathology** — the
field is the dominant nuisance and must be *sampled*, not profiled. But it removes 5 dimensions and
their coupling from the chain for free, and it is strictly correct.

### A.2 Sample `(x_hat, c1, c2)` jointly

`(c1, c2)` enter nonlinearly through `T(k)`, so they must be sampled. Two dimensions against
`262,144` is negligible in cost; what they need is mass-matrix entries, obtained by the same Fisher
probe used for the field shells.

State: `(x_hat, c1, c2)`. At each field sample, `b_i` comes from A.1's analytic conditional. The
parameter posterior is then collected from the chain rather than profiled at a point.

**Watch the known degeneracy.** P2.4 flagged `b_lap`–`c1` as degenerate — both are `k^2`-shaped —
and Item 2 confirmed it operationally: a one-sided `c1 in [0, 0.4]` grid forced the `k^2` freedom
into `b_lap`. In the joint sampler this becomes a genuine correlated direction rather than an
artefact, but it needs a mass matrix that knows about it. Measure the `2x2` (or `7x7` including
`b_i` if not marginalized) parameter block of the Fisher explicitly rather than assuming diagonal.

### A.3 The decisive experiment: parameter coverage

`N` independent mock realizations, each with its own `s_true`, noise realization, and known
`(b_i, c1, c2)`. For each: ladder to initialize, then joint chain. Then ask whether the parameter
credible intervals contain the truth at the nominal rate.

**This settles three open questions at once:**

1. Is the marginalized posterior calibrated? Theory says it must be for a self-consistent mock with
   a verified prior draw (Item 1) — so a failure localizes a misspecification.
2. Does the basin matter for the science? Item 2's own prediction is that it may not, because both
   basins are atypical points that marginalization does not visit preferentially. Coverage measures
   it.
3. Which estimator to quote. Currently argued on cost accounting; coverage decides it empirically.

Start `N = 10`. Report per-parameter coverage at 68% and 95%, and the pull distribution
`(theta_hat - theta_true)/sigma_hat` — mean and width. A pull width of 1.0 with mean 0 is the pass.

### A.4 Three-chain non-mixing, including the ladder basin

The existing test used two basins. Add the third (deepest, ladder). Three chains, one per basin,
same noise realization, and report **both** the field-phase posteriors (expected to disagree, per
the barrier) **and the marginalized parameter posteriors**.

That is the direct, single-realization version of A.3's question: if the three chains' *parameter*
posteriors overlap despite their *field* posteriors being 20–40σ apart, the multimodality is
harmless for the deliverable. Cheap relative to A.3 and worth having first as a screen.

---

## 2. TRACK B — Acceleration

Joint sampling needs `~1000+` samples rather than 60, so `~8,000` gradients per chain against the
current 480. Acceleration moves from convenience to prerequisite.

### B.1 The organizing principle

**Solver accuracy in the inference chain should be set by the likelihood's own noise floor, not by
the forward model's best achievable accuracy.** Gate E4's bar (`1-r = 1.2e-8`,
`P_ratio` dev `1.4e-4`) is ~4 orders of magnitude tighter than `P_eps(k)` can see. Every item below
is an instance of this, and the ceiling measurement is what makes it quantitative.

Note this is **independent of the `+666` withdrawal** — it rests on `P_eps(k)` measured directly,
not on any Laplace estimate.

### B.2 `run_chain_full` memory (blocking)

The `lax.scan` returns `xs` of shape `(n_iters, res, res, res)` — `~50 GiB` at RES=128/3000 iters,
which is why an earlier chain was cut to 1000. Accumulate **running sum and sum-of-squares inside
the scan**, emit only thinned snapshots for trajectory plots. Memory goes
`O(n_iters * res^3) -> O(res^3)` and chain length becomes free.

Gate: reproduce `mean(xs, axis=0)` from the current implementation to `1e-14` at RES=64/3000.

**This is blocking for A.3** — a coverage study at 1000+ samples per chain cannot run otherwise.

### B.3 Substep budget, judged against the posterior rather than E4

The growth-scaled predictor reaches `0.73%` / `3.9e-5` at `budget_frac = 0.5`, judged against E4.
Sweep `budget_frac in {0.5, 0.3, 0.2, 0.1}` with a different acceptance criterion:

**Pass = the sampled per-shell phase and the marginalized parameter posterior are unchanged within
their own within-chain sd** (`0.0009-0.02` for phase, from the two-chain runs).

The accuracy-versus-truncated-pass curve between `1x` and `0.1x` has still never been measured —
only the endpoints (`3055` passes → `2.4e-7`; `~305` → `P_ratio` dev `0.39`). Expect `0.2-0.3` to be
safe, i.e. **2–2.5x on every gradient in the chain.** Largest single lever.

### B.4 `res_pm < res_part` (untested)

Every run has `res_pm >= res_part`. They are independent knobs and cost goes as `res_pm^4 / L`.
Dropping the force mesh one step while keeping the particle load is up to `~4x` if the resolved band
stays above the ceiling. One arm, same acceptance criterion as B.3.

### B.5 `N_p` reduction (untested against the ceiling)

The `N_p` sweep found amplitude plateaus at 16–32 and phase degrades beyond — but judged against
N-body truth, not against `P_eps`. If `N_p = 8` changes nothing below `0.386`, that is another `2x`.

### B.6 Cache the pilot and the mass matrix, keyed on configuration

Both chains in the two-basin test independently searched and landed at `eps = 2.56e-2`. For a
coverage study at fixed configuration that search is pure repeated cost — seed from the previous
value and validate.

Cache the Fisher mass matrix keyed on `(RES, L, n_bar, k_max, noise_realization_seed)`. One script
was previously using a hardcoded RES=16 table against live noise; the key must be explicit.

Also carry forward the pilot fix already made: it must walk **down** as well as up and **abort**
rather than substituting a constant, which previously allowed a chain to run three orders of
magnitude too small.

### B.7 Temporal blocking (last, hardest, not closed)

The substep kernel is at `89.9%` of the **4-array minimum** roofline — but `unroll=8` reads `phi`
once per eight substeps at best, so achievable traffic is below that minimum and true efficiency is
below `89.9%`. The three failed attempts (conv, pad, Pallas) were all *spatial* fusion.

Temporal blocking — tile plus `k`-cell halo into SRAM, `k` substeps there, one write-back — goes
*below* the roofline. Roughly `2.5x` net for `k=4` on a `32^3` tile with a 4-cell halo. Same
causal-locality argument as the chunked architecture, at cache scale. Sequence after B.2–B.6.

### B.8 Expected compound effect

At RES=96/L=500, `~9 s` per gradient:

| lever | factor |
|---|---|
| B.3 substep budget | 2–2.5x |
| B.4 `res_pm < res_part` | up to 4x |
| B.5 `N_p` 16 → 8 | up to 2x |
| B.7 temporal blocking | ~2.5x |

Taking only B.3 and being conservative elsewhere, an 8,000-gradient chain goes from `~20 h` to
`~8 h`; with B.4 as well, `~2-3 h`. That is the difference between `N = 10` coverage being three
days and being overnight.

---

## 3. TRACK C — Matching the forward model to the data scope

State this carefully, because the `+666` withdrawal removed the argument for one of the four
possible treatments and the measured costs of the others have not changed.

| operation | verdict | evidence |
|---|---|---|
| **FIT** (data modes in the likelihood) | **full `k`** | band-limiting costs `~9x` Fisher even in shell 1, plus `~6 sd` sampled shell-4 phase. Measured. |
| **REPORT** (phase, `P(k)`, any field-level claim) | **only where `F(k) > 1`** | conservative; the only treatment whose cost is not measured to be large |
| **INFER** (which parameter modes are free) | **untested** — do not restrict on the basis of the withdrawn `+666` | Item 4 |
| **SOLVE** (field-solver accuracy) | **set by `P_eps(k)`, not by E4** | B.1; independent of the withdrawal |

### C.1 Configuration

```
tracer        DESI LRG, n_bar = 3e-4          (F(k)=1 at 0.386 h/Mpc)
report band   k < 0.386
fit band      full k
BOXSIZE       500 Mpc/h                        (k_F = 0.0126, BAO resolved)
RES           128  (k_Nyq = 0.804 = 2.1 x ceiling)   -- the target
              96   (k_Nyq = 0.603 = 1.56 x ceiling)  -- development
              64 / L=300 (k_Nyq = 0.670, dx = 4.69, 1.25 cells displacement)  -- coverage studies
noise         real realization, measured P_eps(k)
solver        substep budget from B.3
```

RES=64/L=300 is the recommended coverage configuration: `~2.9 s` per gradient by the `res^4/L`
scaling anchored on RES=64/L=200's measured `4.34 s`, so `~6.4 h` per 8,000-gradient chain before
B.3, `~2.6 h` after.

### C.2 One timing figure to measure before committing budget

The log's estimate of `~2.5` GPU-hours for a converged RES=128/BOX=200 ladder implies `~9 s` per
iteration, which is *less* than RES=64/BOX=200's measured `11 s` at `8x` the cells. The `res^4/L`
scaling predicts `~176 s` per iteration there — a `20x` discrepancy. **Measure a single RES=128
warm gradient** before planning around either number.

---

## 4. Gate ladder

| gate | criterion |
|---|---|
| **J0** | Ladder-basin parameter profiling reported alongside Item 2's three rows (§A.0) |
| **J1** | Analytic `b` marginalization reduces to the existing profile in the delta-prior limit, to `1e-12` |
| **J2** | At the *true* field, the marginalized `b` posterior contains the truth within `~1 sigma` — reproduces Item 2's `<= 2 sigma` result in marginalized form |
| **J3** | Joint chain on a self-consistent mock: the `(c1,c2)` posterior contains `(0,0)`, and `(0,0)` is in the interior of the sampled range |
| **J4** | Three-chain parameter posteriors overlap despite disjoint field-phase posteriors (§A.4) |
| **J5** | Coverage: `N=10`, per-parameter 68%/95% containment at nominal rate; pull mean `0`, width `1.0` |
| **B2g** | Running-mean accumulator matches `mean(xs, axis=0)` to `1e-14` |
| **B3g** | At the chosen `budget_frac`, sampled phase and parameter posterior unchanged within within-chain sd |

J4 is the cheap screen for J5. If J4 fails — parameter posteriors disagree across basins — then
basin selection is a science problem and the ladder's determinism becomes load-bearing rather than
convenient.

---

## 5. Order

1. **§A.0** — ladder-basin parameter profiling. One evaluation, fills the gap in the most important
   table in the document.
2. **§B.2** — `run_chain_full` memory. Blocking for everything in Track A.
3. **§A.1** — analytic `b` marginalization, gated by J1/J2.
4. **§B.3** — substep budget against the posterior criterion. Largest acceleration lever, and it
   determines whether A.3 is affordable.
5. **§A.2 + §A.4** — joint `(x_hat, c1, c2)` chain, three-basin screen. Gates J3/J4.
6. **§B.4, §B.5, §B.6** — remaining cheap acceleration, same acceptance criterion.
7. **§A.3** — parameter coverage at `N=10`. The deliverable-defining experiment.
8. **§C.2** — RES=128 gradient timing, then scale up.
9. **§B.7** — temporal blocking, only if chain cost still binds.

---

## 6. Standing rules this session adds

- **Nats, not percentages,** for comparing solutions. `48.67` nats is an odds ratio of `10^21`.
- **`-lnP` can be anti-correlated with parameter accuracy.** `10,078` nats better likelihood,
  `50-113 sigma` worse parameters. Never select on `-lnP` alone.
- **Profiling a high-dimensional nuisance field and then estimating low-dimensional parameters at
  the profiled point is catastrophically biased.** Marginalize.
- **A stochastic estimator whose systematic exceeds the effect it measures is not a measurement.**
  Quote the estimator's own error budget before quoting a difference. And check for coincidental
  cancellation: `0.21%` accuracy built from two `13%` errors does not transfer.
- **Coverage gates for the estimator must include a `sum(ndof)` versus `RES^3` check.** `|k|` on
  the rfft grid reaches `sqrt(3) k_Nyq` at the cube corners; shells ending at `k_Nyq` silently omit
  half the modes.
- **A single Rademacher probe can put a mean-eigenvalue estimate below the exact value**, which is
  impossible by Jensen — that contradiction is the tell. Use eight or more.
- **Solver accuracy targets in an inference chain are set by the likelihood's noise floor,** not by
  the forward model's best achievable accuracy.


---

<!-- ORIGINAL FILE: LEFTFIELD_QUESTIONS.md -->
# ORIGINAL FILE: `LEFTFIELD_QUESTIONS.md`

# Two questions for the LEFTfield authors

LEFTfield is **not** being taken as a dependency -- the initializer use case it was wanted for has
been retired by our own ladder results (a cold-start band ladder closes 93.2% of the
Wiener-filter-to-truth gap on its own, beats the WF-initialized MAP by 39%, and at realistic tracer
noise an initializer moves the lowest shell the wrong way). The stochasticity model is a functional
form and two numbers, which we have now measured on our own mock rather than imported. And our
`CARRY OK` check turns out to be a per-shell, phase-resolved analogue of the standard
Lambda-independence requirement, so there is nothing to import there either.

What is left is calibration and, later, cross-validation. Hence two questions.

---

## Q1. What `P_eps` values do you use for DESI-like tracers, and in what convention?

We have measured the stochasticity ourselves from AbacusSummit halos at z=0.2, fitting
`P_eps(k) = P_eps0 + P_eps2 k^2` against `P_err = P_hh - P_hm^2/P_mm` across a range of mass cuts
(our numbers are in the write-up). Two things we would like to check against yours:

- **The sign and normalization convention for `P_eps2`** -- which `k_ref`, and which sign means
  "noise grows with k". We ask because the two conventions in the literature differ in sign and we
  would rather compare like with like than guess.
- **Your fitted `P_eps0`** for LRG-like samples, specifically whether you find
  `alpha0 = n_bar * P_eps0 < 1` (sub-Poissonian, as halo exclusion would give). Our measurement
  speaks to this directly and an independent number would be a useful check.

Worth saying what this does and does not control on our side, since it affects how much precision
we need: we measure `d lnF/d lnk = -6.31` at the point where the likelihood Fisher crosses the
prior curvature, so the reach `k` scales as (noise amplitude)^(1/6.31). A 2x error in `P_eps0`
moves our reach by 11%, and the `P_eps2` sign ambiguity by ~1%. So this is not a blocker for the
reach number -- it matters for per-shell fidelity near the limit, where a 2x amplitude error costs
the outermost usable shell ~27% of its retained amplitude.

## Q2. How much Lambda-dependence do you tolerate in a published result, and how do you test it?

Our convergence gate is per-shell and phase-resolved: as the likelihood's `k_max` is raised in
stages (re-fitting all modes jointly at every stage, never freezing any, with a smooth taper rather
than a hard cut), we require that no shell already inside the previous stage's band degrades in
median absolute phase error. Across six independent realizations the tapered version had zero such
failures and a hard cut had seven.

- What diagnostic do you use, and what residual Lambda-dependence is acceptable in practice?
- Do you taper the cutoff, and over what range in `k`? We taper over a factor of ~6, found
  empirically -- the improvement saturates around a factor of 6, and we started at 1.5.
- Is there a published Lambda at which results stop moving for DESI-like configurations?

---

## Later, and worth flagging now: cross-validation

Once we have a sampling result there would be real value in a shared-mock comparison -- your run on
our mock, or a comparison of published numbers. Not a code dependency; a comparison. We would want
it specifically because two of our load-bearing claims (that the posterior's log-density does not
determine recovered phase, and that the optimization difficulty we spent months on is an artefact
of an unrealistically tight placeholder likelihood) were reached through a long chain of
self-corrections, and an independent implementation agreeing or disagreeing on the final numbers is
the strongest check available to us. We would report per-shell amplitude-weighted phase agreement
and median absolute phase error, plus the posterior mean and spread; happy to match whatever
statistic you quote instead.
