# MULTISCALE_LIKELIHOOD.md — v1

**Program:** Give the HMC loop long-range gradient information, so the sampler can reorder
structure rather than only nudging existing halos, without giving up exactness.

**Audience:** the Claude Code agent. §§0–2 before any code. §3 is blocking. §§4–7 are four
routes; build them in the order in §10.

**Provenance.** Route A is Doeser, Jamieson, Stopyra, Lavaux, Leclercq & Jasche, MNRAS 535,
1258 (2024), §3.2 and Appendix D. Ludvig Doeser joins the group this year, so fidelity to
the published construction matters — port it as specified, then adapt, and keep the two
separable in the code.

---

## 0. The problem has a name, and a twelve-year literature

This is **cycle skipping**, from full-waveform inversion. If predicted and observed
waveforms are more than half a wavelength out of phase, the L2 gradient pushes them apart
rather than together, and no optimiser escapes. Two halos that don't overlap within a
deposit kernel are the same situation: the gradient shrinks the predicted one and grows the
data one and never learns they should be matched.

Everything in §§4–7 is a published response to that problem in some field.

---

## 1. The trap, and why Doeser's construction avoids it

**Do not write** `−ln L = Σ_l w_l ‖K_l(d − δ)‖²/σ_l²` with freely chosen `w_l`. The pooled
residuals are deterministic functions of the unpooled one, so that counts the same data `L`
times. Worse, for an *invertible* smoothing the blurred data carries identical information
and the correct likelihood is unchanged — all of the apparent benefit comes from
mis-specifying the noise covariance.

Doeser's construction escapes this by being a **geometric mixture**, not a sum:

```
pi(d|delta) = prod_{l=0}^{L-1} pi(d|delta)^{w_l} ,      sum_l w_l = 1        (D-10, D-11)
```

Each factor is the *whole* likelihood raised to a power; the powers sum to one. That is an
interpolation between `L` valid likelihoods, not an accumulation of `L` data terms. The
paper's own framing: "we only destroy and never introduce information, resulting in a
conservative inference," with `H(d) − Σ_l H(K_l d) > 0` proved in Appendix D2.

**Every route below must satisfy `Σ_l w_l = 1`. Assert it at runtime.**

---

## 2. What exists already, and what the routes are actually for

Carried forward, do not rebuild: the collapse-operator forward model (~74 s/pass, C1 arm);
`hs_band_hmc.py` with mass `M = 1 + F(k)`, gated against a prior-only target to
`E|x|² / prior = 0.965–1.002`; `hs_fisher_narrow.py`; `hs_marginal_noise.py` (the held-draw
floor, **+1,519 nats**, the correct zero point); `hs_truth_descent.py`; the sliding
resampled freeze (sec 55) as the warm-start; seeds 0 and 1.

**Scope, stated plainly so nobody chases the wrong number.** Sec 58.7 measured the posterior
mean at `r = 0.694` (0.133–0.305) and `0.088` (0.305–0.701), landing on the point estimate,
and the posterior mean provably maximises `r` over all estimators. **So if the posterior is
unimodal, these routes will not raise `r`, and that is not a failure.** What they buy is:

1. **A test of unimodality.** If a tempered chain finds a different basin and swaps it down,
   every `r` in secs 52–58 is an underestimate conditioned on one mode. That is the
   scientific question, and nothing so far can answer it.
2. **Exactness.** The sliding freeze is a heuristic schedule; Route B's cold chain is exact.
3. **Mixing.** `tau_int = 18–30`, `n_eff ~ 8` from 250 samples.

Write that scoping into the results file before running anything, so a null result reads as
an answer rather than a disappointment.

---

## 3. D0 — is the barrier in the likelihood or the prior? (BLOCKING)

Do this first. It can invalidate Routes A, C and D entirely, and it is a few hours.

Your gates are probit, so `dg_l/d delta_l = phi(z)/tau` is nonzero everywhere — **there is no
hard barrier in the likelihood.** Meanwhile sec 58.6(b) measured the prior term at
1,048,346 nats against a likelihood of ~7,000, and one Newton step collapsed the prior by
126x. The obstruction may be entirely prior-side geometry, in which case no likelihood
modification helps and the answer is a better proposal.

**Protocol.** From the sec 55 endpoint, seed 0:

1. Identify 10 locations where the data has a halo above `3e13` and the model's
   `sum_l p_l` is below 0.1 within 2 Mpc/h.
2. For each, construct the minimal IC perturbation that creates one: a localised Gaussian
   bump in `s` at the Lagrangian scale of the matching level, centred on the proto-halo
   patch, amplitude `a` scanned over `[0, 3] sigma`.
3. Walk `a` in 30 steps and record `−ln L`, `−ln prior`, `U = −ln L − ln prior`, and
   `sum_l p_l` at the target location.

**Branches, pre-registered:**

| observation | diagnosis | action |
|---|---|---|
| `−ln L` falls monotonically, `−ln prior` rises, `U` rises | prior-side geometry | **Skip A, C, D. Go to Route B and to preconditioning.** |
| `−ln L` has a local maximum along the path | genuine likelihood barrier | Routes A and D are on target |
| both flat, `U` changes `< 10` nats | the move is free and untried | mixing problem; Route B only |
| `U` falls | the chain is not converged | stop and re-examine sec 55 |

Report the median over the 10 locations and the spread. Repeat on seed 1.

---

## 4. Route A — the Doeser multiscale likelihood

### 4.1 The construction as published

```
K_l        : average pooling over sub-volumes of k_l = 2^{3l} voxels (2^l per side), l = 0..L-1
sigma_l^2  = sigma^2 / k_l                                                    (Doeser eq. D5)
−ln pi     = (1/2) sum_{i,l} w_l ( [K_l d]_i − [K_l delta]_i )^2 / sigma_l^2   (Doeser eq. 12)
             sum_l w_l = 1
```

`L = 6`. Weight schedule from Table D1, linear interpolation between rows, indexed by
accepted samples; `l = 0` is voxel level, `l = 5` coarsest:

| N_accept | w0 | w1 | w2 | w3 | w4 | w5 |
|---|---|---|---|---|---|---|
| 0 | 0.0001 | 0.0002 | 0.001 | 0.01 | 0.1 | 0.8887 |
| 300 | 0.0001 | 0.0002 | 0.001 | 0.1 | 0.8887 | 0.01 |
| 700 | 0.0001 | 0.0002 | 0.1 | 0.8797 | 0.01 | 0.01 |
| 1200 | 0.0001 | 0.1 | 0.8699 | 0.01 | 0.01 | 0.01 |
| 1800 | 0.1 | 0.86 | 0.01 | 0.01 | 0.01 | 0.01 |
| 2500 | 0.957 | 0.01 | 0.009 | 0.009 | 0.008 | 0.007 |

Weights are adjusted **only during warm-up**; the last row is held while recording. Note
the paper's own caveat: they see no major change switching to `[1,0,0,0,0,0]` after warm-up
and leave weight refinement to future work. So the final row is a mildly conservative
target, not the exact posterior — see Route B for the fix.

**Check `L = 6` against `k_l = 2^{3l}` before coding.** §3.2 says the fields are smoothed
"at most to 4³ voxels," which is `l = 2` under that definition, not `l = 5`. Resolve
against Appendix D1 and record which reading you used.

### 4.2 The adaptation that will silently break it if you skip it

`sigma_l^2 = sigma^2 / k_l` holds for **white** noise. Your noise is not white: it is a
sub-Poisson sampling term (measured `0.42x` Poisson, constant in `k`) **plus** the model
error `P_err(expected) = 483`, which has `k`-structure.

Compute `sigma_l` by the integral instead:

```
sigma_l^2 = integral d3k/(2pi)^3  P_n(k) |W_l(k)|^2
```

with `W_l(k)` the Fourier transform of the box-pooling kernel (a product of sincs of side
`2^l dx`) and `P_n(k)` the **measured** total noise from sec 40.

**Gate A1 (analytic limit, per standing rules):** substitute a white `P_n` and confirm the
integral returns `sigma^2/k_l` to `1e-10` for every `l`. This is the check that catches a
window or normalisation slip, and it is the same class of error H0.8 exists for.

### 4.3 The randomised-offset problem, which the paper does not face and you do

Doeser randomises the pooling sub-volume offset at every likelihood evaluation. **That makes
the target stochastic, which breaks HMC's detailed balance** — a mixture of kernels each
targeting a slightly different distribution targets none of them.

Three correct options; pick one, document it, do not leave it implicit:

- **A-fix** — one fixed offset for the whole run. Exact, but the pooling grid imprints a
  preferred phase. Check for it by comparing two runs at different fixed offsets.
- **A-avg** — average the pooling kernel over all `2^{3l}` offsets analytically. For a box
  filter this is a **triangle (Bartlett) filter** of twice the support, deterministic and
  differentiable. Exact, no imprint, marginally more expensive. **Recommended.**
- **A-gibbs** — treat the offset `o` as an auxiliary variable and alternate HMC on `x` at
  fixed `o` with a Metropolis update of `o` from its **conditional** `∝ L(x|o)p(o)`. Exact.
  Do not redraw `o` uniformly — that is the broken version.

Register A-avg as the baseline and A-fix as the control.

### 4.4 What to implement

`investigations/hs_multiscale_lik.py`:

- `pool_kernel(l, mode)` for `mode in {box, triangle}`, returning the real-space stencil and
  its analytic `W_l(k)`.
- `sigma_l_from_Pn(P_n, l)` by the §4.2 integral, with the white-limit gate.
- `msl_logL(delta, d, weights, level_kernels, sigmas)` returning the eq. 12 sum, asserting
  `|sum w − 1| < 1e-12`.
- A schedule object reading Table D1 with linear interpolation in `N_accept`.

Reuse the existing stencil cascade for pooling if the kernels match; otherwise write box
pooling directly, which is cheaper than a Gaussian cascade at these supports.

---

## 5. Route B — scale-space replica exchange (the exactness fix, and the unimodality test)

This is the route I would build even if A works, and **you already have most of it.**

Down-weighting mode `k` by `W_j(k)` in the residual is algebraically identical to inflating
that mode's noise by `1/W_j(k)`. Inflated noise is a valid probability model — just for a
noisier hypothetical dataset. **So every rung of the sec 55 ladder is already a normalisable
posterior.** Equally, every weight vector `w` in §4.1 defines a rung. What is missing is only
the swap.

```
propose swap of states x_i, x_j between rungs i, j
accept with  min(1, [pi_i(x_j) pi_j(x_i)] / [pi_i(x_i) pi_j(x_j)])
```

Per-rung normalisations cancel. Two new density evaluations per attempt, each one forward
pass. **The `j = 0` chain then targets the exact posterior**, and a coarse rung that finds a
different basin can pass it down.

Implementation notes:

- Rung spacing must be tuned for **swap acceptance**, not for annealing. Sec 55's 25/24 stops
  were chosen for a schedule and will almost certainly be wrong here. Target 20–40%
  acceptance; if adjacent rungs overlap too little, acceptance vanishes and the scheme
  degenerates into decoupled chains.
- Use **non-reversible** PT (deterministic even/odd swap sweeps alternating direction) — it
  is strictly better than reversible swapping at no cost.
- Adapt rung placement by the round-trip-rate feedback criterion, not by hand.
- Gate against the prior-only target exactly as `hs_band_hmc_gate.py` does, with a
  deliberately non-trivial mass, before trusting anything.

`investigations/hs_scale_pt.py`, reusing `hs_band_hmc.py`'s leapfrog and momentum convention
(`sqrt(M) x` a whitened prior draw — the Re/Im trap is documented in
`heft_prior.draw_prior_s_hat`).

---

## 6. Route C — blur in the proposal, not the target

Any proposal is legal in Metropolis–Hastings; correctness comes from the acceptance step.
Run HMC on the exact posterior; periodically propose a move generated by `n` steps of
gradient descent on the multiscale objective, and Metropolise with the Hastings correction.

Requires a tractable proposal density: make the map deterministic plus Gaussian noise
(MALA-style), so `q(x'|x)` is a Gaussian centred on the deterministic image. Cheaper than
Route B (one chain), less systematic, and it gets the long-range information with **zero
bias and no defence of the objective required**, because it is not a target.

Build only if D0 says the barrier is likelihood-side and Route B's swap acceptance proves
hard to tune.

---

## 7. Route D — unbalanced optimal transport

The fix aimed at the actual mechanism. Blurring is a crude way to make two non-overlapping
blobs overlap so L2 acquires a gradient; OT transports directly. `W2` is convex with respect
to shifts where L2 is oscillatory, and in FWI it avoids cycle skipping across the standard
benchmarks even from heavily smoothed starts (Engquist & Froese 2014; Engquist & Yang;
Métivier et al. 2016).

Two things to get right:

- **Unbalanced.** Model and data need not predict the same total count, and the
  mass-conservation requirement makes classical `W2` unsuitable. Use regularised UOT or the
  unbalanced Sinkhorn divergence (Séjourné, Feydy, Vialard, Trouvé & Peyré 2019; Chizat et
  al. 2020 for the fast estimator).
- **It is not a likelihood.** Use it as a Route C proposal generator, or as a Gibbs
  posterior with an explicit temperature. Never as the target without saying so.

The elegant connection worth stating in any write-up: **entropic OT with regularisation `eps`
is approximately a blur of scale `sqrt(eps)`**, so a Sinkhorn ladder in `eps` is the
principled version of the blur ladder — transporting rather than reweighting.

This is the most novel route (OT appears unused in field-level cosmological inference) and
the biggest build. Do not start it before D0 and Route B report.

---

## 8. Mock-data test protocol

### 8.1 Data

Quijote galaxy mock, seeds 0 and 1, the sec 45 HOD-painted target. **Inverse-crime rule:
never score against data generated by the forward model under test.** Everything is
cross-seed: calibrate on one, evaluate on the other, both directions.

### 8.2 The two synthetic tests that make this rigorous

Neither exists yet, and without them a null result is uninterpretable.

**T1 — the planted-mode test (the unimodality question, made answerable).**
Construct data from IC field `s_A`. Separately construct `s_B` that differs from `s_A` only
in a localised patch, chosen so that it produces a comparable galaxy field (verify
`|Delta(−ln L)| < 200` nats between the two). Start chains at `s_A` and at `s_B`.

- Both chains stay put, `r` differs → **the posterior is genuinely multimodal**, and every
  `r` in secs 52–58 is conditional on one mode.
- Chains converge to the same `r` → unimodal in this direction, and the sec 58.7 number
  stands.
- Route B swaps carry a chain from one to the other → **replica exchange is doing the job it
  was built for**, and that is the headline result.

**T2 — the known-answer test.** A Gaussian linear-forward-model surrogate with the same
dimensionality and the same noise spectrum, whose posterior mean and covariance are known in
closed form. Every route must reproduce the analytic posterior mean to `1e-3` and the
per-shell variance to 2%. This catches mass-matrix, momentum-convention and `Sigma w = 1`
errors that leave a chain looking healthy — the trap `hs_band_hmc_gate.py` already documents
for the prior-only target, generalised to a target with a likelihood in it.

### 8.3 Metrics — report all four, never collapse them

```
r(k)        = sum Re[s_hat conj(s)] / sqrt( sum|s_hat|^2 sum|s|^2 )
A(k)        = sqrt( sum|s_hat|^2 / sum|s|^2 )
cos_dphi(k) = sum |s_hat||s| cos(arg s_hat − arg s) / sum |s_hat||s|
−lnL        = reported against the held-draw floor (+1,519 nats), never against the truth
```

**Convergence criterion: `|r − A| <= 0.02` per shell.** For a converged posterior mean the
tower property gives `<m x> = <m^2>`, hence `r = rms(m)/rms(x) = A` exactly. Residual
posterior scatter biases `A` high and `r` low, so the gap measures non-convergence with no
`tau_int` estimate required. Use it in place of a fixed sample count.

### 8.4 Gates

| id | gate | why |
|---|---|---|
| G1 | white-limit `sigma_l` check to 1e-10 | §4.2, analytic limit |
| G2 | `\|sum_l w_l − 1\| < 1e-12` asserted at every evaluation | §1, the trap |
| G3 | prior-only target: per-shell `E\|x\|^2 / prior` in `[0.97, 1.03]` | the `hs_band_hmc_gate` check |
| G4 | T2 analytic posterior mean to 1e-3, variance to 2% | known answer |
| G5 | `\|r − A\| <= 0.02` per shell before any `r` is quoted | convergence |
| G6 | Route B swap acceptance in `[0.20, 0.40]`, round-trip rate reported | PT tuning |
| G7 | every arm's `−lnL` beats the held-draw floor | not information-starved |
| G8 | seed 0 and seed 1 agree within `Delta_seed` | two seeds is agreement, not an error bar |
| G9 | A-avg vs A-fix `r` within `Delta_seed` | no pooling-phase imprint |

### 8.5 Baselines every arm is scored against

The sec 55 sliding resampled freeze endpoint, and the sec 58.7 HMC posterior mean, both at
`n_eff` large enough to pass G5. Score on the same shells, same conventions, same seeds.
**An arm that matches the baseline is a successful unimodality test, not a failed method.**

---

## 9. Standing rules

All of `HEFT_FORWARD_MODEL.md` v2 §11 and `PHASE_INFERENCE.md` §13 carry over. Binding here:

- A metric must have an analytically known limit, checked before use (G1, G3, G4, G5).
- Before asserting a limit, verify every field entering it has support where the limit is
  taken.
- No comparison metric re-fits free parameters on the side being tested.
- Aggregate before ratioing.
- float64 asserted at import; strict dtype promotion on.
- Every result carries its config: pooling mode, offset handling, weight schedule row, rung
  spacing, seed, git hash.
- **New:** any objective that is not the exact posterior must be labelled as such in the
  results file, with the route by which exactness is recovered (swap, Hastings correction,
  or explicit approximation with a measured cost).

---

## 10. Ordering

1. **D0.** Blocking. It can eliminate three of the four routes.
2. **T2**, the known-answer Gaussian surrogate. Build before any route; it is the only test
   that catches convention errors.
3. **Route A**, A-avg baseline plus A-fix control, with G1 and G2. Port faithfully first,
   adapt `sigma_l` second, keep the two separable.
4. **Route B**, reusing the existing HMC. Tune rung spacing for acceptance.
5. **T1**, the planted-mode test, using Route B's swaps. **This is the scientific result.**
6. Route C, only if D0 says likelihood-side and B's acceptance is hard to tune.
7. Route D, only after B and T1 report.

Do not run T1 before Route B. Do not build Route D before D0.

---

## 11. Reporting

One machine-readable table per route, plus prose stating what was measured, which gate it
addresses, pass or fail, and the single number to remember. For every metric state its
analytic limit and the measured value at that limit.

Two framing points for the eventual write-up:

- Describe the sec 55 anneal as **tempering along a scale ladder** rather than a temperature
  ladder. It is accurate, and it places the work in a literature with convergence and
  ergodicity proofs (Latz et al., *Stat. Comput.* 2021) rather than reading as a heuristic
  that happened to work.
- Doeser's multiscale likelihood is the **information-theoretically bookkept** version of
  the same idea, and the `Sigma w_l = 1` constraint is precisely what distinguishes it from
  the naive sum. Say so, and cite Appendix D2's entropy inequality.

Flag any result contradicting `HALO_SURROGATE_RESULTS.md` secs 52–58. When retracting, say
what the claim was, what was wrong, and what replaces it.
