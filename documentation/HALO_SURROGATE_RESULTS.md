# Results: `LAGRANGIAN_HALO_SURROGATE.md` v3

Companion results file to the v3 design brief. Written in the order v3 sec 15 prescribes:
sec 0 verification answers first, then B0, C, S0, S1, S2, ...

Code: `investigations/halo_surrogate.py` (the model), `investigations/hs_s0_gates.py`
(C2 + S0), `investigations/hs_c1_s1.py` (C1 + S1), `investigations/hs_s2_headtohead.py` (S2),
`hs_s3_diagnostics.py`, `hs_s6_gradients.py` / `hs_s6b_cost_smoothness.py`, `hs_seed.py` /
`hs_seed_pm.py` (per-realization inputs), `hs_s2_crossfit.py`, `hs_massfunction_compare.py` /
`hs_massfunc_offset.py`, `hs_fog_dispersion.py`, `hs_rsd_fog_compare.py`. Figures:
`hs_plot_spectra.py`, `hs_plot_configs.py`, `hs_plot_massfunc_fog.py`, `hs_plot_rsd_fog.py`,
`hs_plot_rsd_slices.py`, `hs_dump_cloud.py` / `hs_plot_clouds.py`.
Machine-readable results: `results/halo_surrogate/HS_*.json`.

---

## Current status -- read this first

**The recommended configuration is `HS_CENTROID=raw`, `HS_PEAKW=hessian`, and these are now the
defaults in `hs_s2_headtohead.py`.** Two of the three pieces v3 prescribes are retired on
measurement and one piece v3 does not contain is added:

| v3 as written | measured verdict |
|---|---|
| sec 3.5 mean-shift centroid | **retired** -- removing it is MORE accurate and 3.5x cheaper (sec 12) |
| sec 3.1 per-level `Psi` cascade | **retired** -- removing it is more accurate again (sec 12) |
| (not in v3) Hessian peak weight | **added** -- turns S2b from FAIL to PASS on the two mass ranges reaching below the ladder, on all three realizations (secs 15, 16) |

What the model does and does not deliver, as measured:

* **High-k field accuracy: PASSES.** S2a/S2b/S2d on 4/4 targets on realizations 1 and 2, and
  S2b/S2d on 4/4 with a single S2a exception on realization 0, in a six-mode bin (secs 15, 16).
  Costs **+17.2%** on the real production forward model (sec 8).
* **Redshift space / Fingers of God: a real, isolated gain.** A per-mass FoG width roughly
  doubles the collapse operators' benefit versus the same operators forced to one global width --
  2.1x at `k = 0.4`, 3.0x at `k = 0.8` (sec 20). **The slice figure that accompanied this was drawn
  on the wrong plane** -- its slab was averaged ALONG the line of sight, so the smearing it claimed
  to show had been integrated out (in-plane gradient ratio `1.010` in redshift space, i.e.
  isotropic). Fixed in sec 44 by slabbing transversely; the ratio is then `2.87` for the truth and
  `3.56`/`3.53` for HEFT/H+C, **so both models over-smear along the line of sight relative to the
  truth** -- a new, unchased result the old figure could not have shown.
* **Halo mass function: FAILS by `1.8x` in abundance -- and in collapsed MASS by the same
  `1.8x`, at the correct mean object mass (S0.9, sec 30).** So it is one defect, not a tilt plus a
  normalisation: too little mass collapses, into proportionally fewer objects of the right size.
  **The survival-product bracket straddles the truth in BOTH the slope and the collapsed mass
  fraction** (`0.80x` correlated, `1.52x` A6), which is what one correct explanation looks like.
  The "factor of five" in earlier sections was the B1+B3 arm's number, not the model's -- both of
  those interventions remove weight. **Still the largest open defect, and section 32 narrows what
  could fix it: every mechanism tried -- per-level scatter, peak weight, correlated limit,
  up-crossing, ESP -- improves the slope by REMOVING weight, so all of them lower `f_coll`. The
  only arm above the truth is "no survival product at all". What is needed ADDS collapsed mass at
  fixed slope, and nothing in the B1-B4 family does.**
* **The mass-function defect is the BARRIER, and SMT is the wrong one (sec 34).** `f_coll`
  depends only on the gates `g_l = Phi((delta_l - B_l)/tau_l)` -- verified to `1.0e-8` -- so no
  survival-product work could ever move it, and B1-B4 only did so by breaking normalisation.
  SMT is calibrated on spherical-overdensity masses against an FoF target; replacing it with plain
  spherical collapse (`B = delta_c`, zero free parameters) cuts the slope error `+0.274 -> +0.038`
  -- inside the `0.076` seed-scatter floor -- and raises `f_coll` `0.560 -> 0.771` of truth.
  **Adopt SC; the SMT-based mass-function numbers in secs 18, 25, 28, 30 and 32 were computed with
  the wrong barrier.** The rerun (sec 35) confirms S2b improves on the three targets reaching
  below the ladder, D is unchanged, and -- refuting a registered prediction -- CONDITIONING gets
  20% worse. **Most of the remaining `f_coll` gap is the truth's own mass definition** (FoF `b=0.2`
  over-links relative to the virial threshold `delta_c` encodes; measured `M_FoF/M_vir = 1.187`,
  leaving SC at `0.916` of a definition-matched truth), so sec 34.4's "the model class saturates"
  is withdrawn.
* **Throughput: the operator set was `9.1x` slower than it needed to be (sec 31).** The deposit
  ran 300x off a bandwidth roofline because a Python batch loop rewrote the full mesh 256 times;
  one internally-chunked call plus hoisting an invariant position array gives `489 s -> 53.9 s`,
  verified to `1.4e-15`. Earlier cost estimates for experiment A are superseded.
* **P_err is 72% the TARGET's own sampling noise (sec 40).** Of `P_err = 1725` at `k = 0.4`,
  `1242` is the sampled target's discreteness and only `483` is model error -- and the target is
  sub-Poissonian at a constant `0.42x`, which resolves the `P_err < W^2/n_bar` oddity. The model
  costs `4.6%` of recoverable phase fidelity, not `10%`. **S7's likelihood must use
  `P_err(expected)` plus an explicit `0.42/n_bar` term; the lumped form overstates the noise by
  `2.9x` by double-counting.**
* **The HOD question is CLOSED for phases (secs 37-38).** A 6-parameter HOD constraint on the
  collapse block costs `0.25%` of the shot-noise budget on the production basis, and `b_eff` is
  right to `0.21%` -- so the tracer model injects no systematic into phase reconstruction. The HOD
  SHAPE is not identifiable from a single sample, and a mass split makes `log M_1` and `alpha`
  identifiable but biased by the model's own completeness tilt. **Usable as a marginalised
  nuisance; not yet a measurement.** `cond(C1) = 3.4e3` under SC, a `394x` advantage over `H+C`.
* **The anneal as sequential marginalisation, and what actually limits it (sec 58, prompted by a
  review of secs 52-57).** The narrow-shell likelihood Fisher at the sec-55 endpoint puts the
  diagonal ceiling `sqrt(F/(1+F))` at `0.99 / 0.94 / 0.77 / 0.48` at `k = 0.16 / 0.27 / 0.37 / 0.47`
  against `0.84 / 0.58 / 0.36 / 0.16` achieved -- **and that gap is not headroom.** An ORACLE anneal
  (start at the truth, release every mode at its TRUE value) ends where a random start ends
  (`<= 0.02` per shell), so it is not a search failure. Averaging the gradient over `M = 4`
  held-mode draws fits the data 229 nats better and recovers nothing more (`<= 0.003` per shell),
  and ITS oracle drifts identically -- so what pulls a truth start away is not the randomness of one
  draw but that the held modes are not the truth's, which averaging does not fix. Marginalising over
  the held modes is real and small (`P_stoch/P_shot = 0.06` at the endpoint; the ceiling moves
  `<= 0.013`). What fails is the diagonal-quadratic model itself: it says a posterior mode fits the
  `k < 0.6` band `10,334` nats better than the truth, while a descent FROM the truth along its own
  prescribed direction annihilates the field (prior term down `126x`) and makes the fit `7,835` nats
  WORSE. The linear-Gaussian identity behind the ceiling assumes shrinking an unconstrained mode is
  free in likelihood; for a collapse tracer it is not. Both seeds. **Read the ceiling as an
  overestimate of what a POINT estimate can reach.** Two more things worth carrying: the right zero
  point for `-lnL` is not the truth's but the HELD-DRAW FLOOR (`1,519` nats at `k > 0.6`) -- every
  converged arm fits BETTER than a field with every mode below `0.6` exactly right -- and letting
  `k_max` run past a capped `k_pin` (to `1.2`) buys `+0.01-0.02` at `k <= 0.3` and nothing above
  `0.6`, as the review predicted. **And the posterior MEAN, sampled for the first time (58.7: HMC on the released band, gated
  against the prior alone), lands ON the point estimate** (`+0.98 / +0.92 / +0.69 / +0.09` after
  an `n_eff`-deconvolution, against `+0.976 / +0.919 / +0.706 / +0.103`) **and nowhere near the
  ceiling** -- so the estimator the ceiling is a statement about does not reach it either, and the
  sec-55 anneal is already at the posterior mean's own correlation. A pilot (`n_eff ~ 8`); the fix
  is longer trajectories or NUTS, not more anneal arms.
* **Wiener-filter start + calibrated noise at the frozen scales (sec 57).** Held modes = the data's
  Wiener filter (k-diagonal, response calibrated on an independent draw) + noise with the filter's
  own posterior variance, refreshed each stop by a variance-preserving step. The WF alone already
  reaches `+0.98 / +0.86 / +0.50`; starting from it makes the sliding freeze much faster early
  (`+0.75` vs `+0.25` in the second shell at iteration 10) but lands at the SAME endpoint
  (`<= 0.003` per shell). Keeping 64% of the noise between stops (`rho = 0.8`) is slightly worse and
  overfits (fits 220-260 nats better than the truth); fresh noise each stop (`rho = 0`) equals full
  resampling. Refresh fully; start from the WF for speed.
* **Annealing the initial POWER (sec 56): damping the modes above the band does NOT work for this
  tracer.** `HS_PARAM=damp` (initial field `D(k) x`, prior on the undamped `x`, `D` the blur kernel
  at `c k_max`) kills the halos: with the small-scale variance damped away no level crosses the
  barrier, the probit gates sit in their tail, the gradient vanishes, and the fit stalls at `+0.32 /
  +0.13` (forwarded galaxy power `0.1` of the truth's for the whole run). Rescaling each level's
  barrier by `sigma_{l,D}/sigma_l` (`HS_DAMP_RENORM=1`) revives the gates but ends in the
  large-scale-inflated basin (`A^2 = 2.3` at `k = 0.05`) and at a model the true forward does not
  reproduce (matter `r = 0.61` vs `0.82` for all-free at `k = 0.05`). Fitting every mode at once
  with a blur-only anneal (`tblur`) is a fair baseline (= the slaved MAP); the sliding resampled
  freeze beats everything on both truths, on either schedule. The not-yet-fitted modes must carry
  the prior's VARIANCE: zero << MAP shrinkage < held draw < resampled draw.
* **The sliding freeze (sec 55): tie the freeze scale to the blur and resample the held modes --
  the best reconstruction so far.** `k_pin(it) = k_max(it)` with the band opened to `0.6`, modes
  above `k_pin` redrawn from the prior at every stop (`HS_PARAM=freeze HS_KPIN_RATIO=1
  HS_FREEZE_RESAMPLE=stop HS_KFINAL=0.6`, `tslavedfull`): matter-field `r = 0.98 / 0.95 / 0.91 /
  0.81` at `k = 0.05 / 0.1 / 0.2 / 0.4` against the MAP's `0.84 / 0.84 / 0.64 / 0.39` and the static
  freeze's `0.96 / 0.92 / 0.88 / 0.62`; initial-field `cos(dphi)` `+0.99 / +0.95 / +0.79 / +0.15` on
  both truths; large-scale `A = 0.95-1.05`; no overfit, no planting at `k <= 0.3`; converged at
  200 iterations; reproducible across resampling streams to `0.007`. RESAMPLED beats HELD in every
  shell and the held version overfits (fits 525 nats better than the truth). It is the SLIDING that
  matters: the MAP with the band to 0.6 gains nothing, and a static freeze at 0.6 brings back the
  large-scale inflation (`A = 1.45`) -- which pins that pathology on weakly constrained modes being
  free from the start. Freeze scale = blur scale (`c = 1`): `0.75` is worse, `1.25` trades phases
  for power with no downstream gain. Remaining limit: released weak modes end near their posterior
  mode (`A = 0.57` in `0.3-0.7`); Laplace fluctuations restore the spectrum (`A = 0.90`, galaxy
  power `~1` at all `k`) at a cost in correlation -- the mode-vs-sample trade; HMC at the frontier
  is the principled next step.
* **Holding the initial power spectrum fixed (sec 54): FREEZE the unconstrained modes; do NOT
  free their phases.** The MAP's fitted initial field has no power above `k ~ 0.2` (`A = 0.56 /
  0.11 / 0.01` in the three upper shells) -- mostly NOT Wiener shrinkage (measured Fisher `F = 5.2`
  at `k = 0.31` predicts `A = 0.92`; the MAP has `0.25`); the prior kills those modes before the
  slaved band reaches them. Fixing amplitudes and fitting phases holds the spectrum by construction
  but hands the optimiser ~`1e6` phases the Gaussian prior cannot see (its density depends on
  amplitudes only): it PLANTS proto-halo peaks (rings in the slices, excess kurtosis up to `35`),
  fits the data 2,200 nats BETTER than the truth (noise overfit), and matches the galaxy field
  with wrong initial conditions; the hybrid (free below 0.3, fixed above) additionally collapses
  its free large scales to `A ~ 0.5` (matter power 0.2-0.4 of truth). Holding modes above
  `k = 0.3` at the starting prior draw instead: `A = 0.97-1.04` where constrained, phases `+0.08-0.15`
  better than the MAP (even run to 400 iterations), the best matter field of every arm, no
  overfit, converged by 200 iterations. It conditions on one draw of the small scales, but a
  second draw moves every shell by `<= 0.015` -- a tenth of the gain (sec 54.7). Split at 0.3,
  not 0.5 (freezing only above 0.5 brings back the MAP's large-scale excess, `A = 1.36`); under
  freeze the anneal is a near-tie with no anneal (one seed). An amplitude scan REFUTES "missing small-scale variance biases the
  large scales": with zero or random small scales the optimal large-scale amplitude is the truth's.
* **The collapse-only anneal, continued (sec 53).** Halos do not form at `s = 1` (matter
  skewness 7 vs 24) but the slaved band hides it: the truth pays at most 1.9 nats of model
  mismatch at any stop, against 2,732 nats at `s = 1` if the band sat at the cap -- the
  HEFT-calibrated slaving transfers unchanged. Stopping at the cap instead of opening the band
  wins the largest scales on both truth realisations (`+0.06`, `+0.15`) and cuts their cross-seed
  spread to about a third (`0.039` vs `0.128`), but the three smaller shells go either way by
  realisation; neither arm is
  converged at 200 iterations (the fixed arm is still rising at 400). CORRECTION: the `k ~ 0.1`
  amplitude excess (`A ~ 1.3`) is NOT caused by the band opening -- the stop-at-cap arm reaches
  it too. The likelihood compares `W*model` with `W*data` (both smoothed by the anneal kernel);
  the target is expected density plus Gaussian noise, not a point catalogue.
* **First inference run on the collapse-only forward: the blur anneal (sec 52).** The
  `tslavedfull` anneal replicated verbatim with the collapse tracer; all gates pass (`sigma_8`
  ratio 0.986, grad check 3.4e-7, mock stationary to 5e-12). It beats the full-band flat control
  in every shell (`+0.93` vs `+0.51` at the largest scales, 3.6e4 nats lower on the shared
  objective) but, unlike on HEFT, does NOT cleanly beat the band-capped fixed control: at equal
  budget on the identical objective it wins the largest scales by 0.12, ties the next two, and sits
  1.3e3 nats higher; opening the band past `k_Nyq/4` then buys nothing on the target phases, as on
  HEFT. Next: the `tslaved` arm (no band opening), and the fixed arm run to convergence.
* **The collapse basis stands ALONE, and in redshift space it makes HEFT redundant (secs 45-46,
  reproduced on a SECOND realisation to the third digit).**
  On the galaxy field the ten collapse operators BEAT HEFT's five by 9-12% in `P_err` at every `k`
  in real space, and above `k ~ 0.35` in redshift space they equal all fifteen together. Their
  per-mass Fingers-of-God width is a real advantage, but only after the halo-member-calibrated
  table is scaled by `sqrt(f_sat) = 0.55` -- the parameter-free prediction for a sample that is
  70% centrals, which beats every point on a fitted scan on BOTH seeds. Un-rescaled, the
  over-smearing makes collapse-alone WORSE than HEFT at `k = 0.72`. `cond(C) = 3.4-4.6e3`.
* **Collapse-only (C0, free coefficients) is the S7 arm; collapse-only + HOD is not reachable in
  this construction (sec 49).** The trade is real (HOD penalty 1.85x on C0 vs 1.02x on H+C). The
  proposed fix -- the centroid -- cannot move the mapping width by construction (it changes deposit
  POSITIONS, not which cells carry weight). Measured instead: the production peak weight narrows
  the width only 0.430 -> 0.375 dex and saturates with sharpness; the width decomposes EXACTLY into
  `0.205` (each cell's own first-crossing spread over levels, the measured `tau`) and `0.316`
  (point-wise vs object-wise labelling), `sqrt(0.316^2+0.205^2) = 0.377` vs `0.375`. Removing the
  larger piece needs a segmentation, which the no-discrete-event rule forbids. **C0 drops the
  `b_E` sign check that caught the four-session `delta_L` bug: move it to a startup diagnostic,
  do not drop it.** Keeping `O_1` pinned (C1) instead costs 25% model error at `k = 0.8` on
  galaxies; below the ladder floor C1 is the right arm (sec 26). **Sec 50 tested the mixing ->
  penalty link directly (argmax-labelled operators): real, but partial -- 1.85x -> 1.65x -- and the
  penalty is ~2x across the `k < 0.2` science band, not the 1.85x quoted at `k = 0.4`.**
* **THE ABUNDANCE GAP IS THE TRUTH'S HALO DEFINITION (secs 47-48).** Built the spherical-overdensity
  catalogue at `Delta_vir = 326` that the barrier `B = delta_c` actually describes (121 s,
  201,168 halos, `hs_so_catalog.py`): `mean(n_model/n_truth)` over `10^13.6`-`10^15` goes
  `0.701` (FoF `b=0.2`) -> `0.875` (FoF `b_vir`) -> **`0.987` (SO)**, and `f_coll` goes from
  `0.771` of truth to `1.047` of it -- **with nothing in the model changed.** Robust to the
  seeding (`1.002` seeded from `b=0.2` instead, a 1.5% shift for a 13% change in seed count).
  **The "mass function FAILS" normalisation verdict standing since sec 18 was a statement about
  FoF, not about the surrogate.** What survives is a TILT (flat `0.91-0.98` to `10^14.8`, rising
  to `1.24` at `10^15`) -- that is the model's own, and it is what further barrier/ID work should
  target. Do NOT try to close abundance by changing the proto-halo ID: sec 32 measured that every
  such mechanism moves it the wrong way. **Reproduced on seed 1 (sec 51): `0.989` of SO, slope
  error `+0.058`.** On the halo DENSITY field the collapse operators alone are the best basis at
  every `k >= 0.18` -- amplitude within 1% to `k = 0.36` where HEFT is 10% low
  (`hs_density_collapse_prd.png`).
* **(superseded framing, kept) Most of the abundance gap is the TRUTH's halo definition (sec 47).**
  The barrier is a virialization threshold; the truth was being scored at FoF `b = 0.2`, which
  over-links relative to it. Re-linking at `b_vir = 0.164` (Bryan-Norman `Delta_vir = 326`, derived
  not fitted) moves `mean(n_model/n_FoF)` from `0.701` to `0.875` -- 58% of the gap -- with the
  model untouched, and reproduces across both seeds to `0.001`. **Do NOT close the gap by changing
  the proto-halo ID**: sec 32 measured that every such mechanism improves the slope by REMOVING
  weight, i.e. moves the abundance the wrong way. What survives `b = 0.164` is a TILT (`0.83` flat
  to `10^14.6`, rising to `1.43`), which `b` shifts rigidly and therefore cannot fix. Next
  experiment is a spherical-overdensity catalogue at `Delta_vir`, which makes the comparison
  definitional instead of a conversion.
* **The mass-function deficit is a systematic, not scatter (sec 46).** Two realisations agree to
  0.1-1.6% over the six well-populated levels. At the top two levels the MODEL is the more stable
  of the two (`0.07`/`0.12` against the truth's `0.11`/`0.90`) -- it predicts an expectation, while
  the catalogue there is a Poisson draw of 19-36 objects.
* **On the GALAXY field, the surrogate carries over essentially undiminished (sec 44).** Fitted to
  the Zheng-HOD expected field, the collapse operators remove `39%` of HEFT's residual power on
  average over `k > 0.02` (ratio `0.609`), between the two halo targets' own `0.564` and `0.643`;
  `r(0.4)` goes `0.940 -> 0.964`. Against the Poisson-SAMPLED field the same ratio reads
  `0.81-0.86`, and the whole of that difference is the target's discreteness (sec 40), not a
  modelling choice.
* **The barrier swap does not move the two-point statistics (sec 44).** SC vs SMT changes
  `P_model/P_target` by at most `0.0223` and `r(k)` by `0.0033` over the whole band, against
  seed-to-seed spreads `11.8x` and `47x` larger. It does cost `2-3` percentage points on
  `P_err(H+C)/P_err(H)` against the HALO targets -- and GAINS `1-2.5` points against the galaxy
  field, at every `k`. Both recorded; neither re-litigates the adoption.
* **The mass LABELS, though, correspond to real objects (sec 27).** Per-halo mass scatter at
  proto-halo centres is `0.12-0.17` dex -- inside PINOCCHIO's published range -- with purity
  ~0.9 and completeness rising to `0.88` above `1e14`. So the abundance is mis-normalised while
  the objects underneath it are largely right, which also makes section 20's per-mass FoG
  construction sound (a `0.168` dex mass error is 14% in `sigma_v`).
* **Differentiability: exact.** No discrete operation anywhere in the gradient path (S0.5),
  gradient agreement `5.1e-7` (sec 5).

Sections 16-22, 23-29 and 30-43 are later sessions'; sections 0-15 are the original programme, and where a later
section supersedes an earlier verdict the earlier one is marked rather than edited.

---

## Section 0 -- verification answers (v3 sec 0 item 2)

These are answered from the repository, before any model code was written.

### 0.1 Exact definitions of `T_i(k)`, `r_i(k)`, `P_n(k)`, and the HEFT fit convention

`investigations/heft_transfer.py`, implementing `HEFT_FORWARD_MODEL.md` v2 sec 5.4:

```
T_i(k) = sum_shell Re[d_i^model conj(d_i^floor)] / sum_shell |d_i^floor|^2
r_i(k) = sum_shell Re[d_i^model conj(d_i^floor)]
         / sqrt( sum_shell |d_i^model|^2 * sum_shell |d_i^floor|^2 )
P_i^n(k) = P_i^model(k) - T_i(k)^2 P_i^floor(k)
```

Every power/cross-power carries the normalisation `boxsize^3 / res^6`. Shell bins are
`nbins = res // 4`, linear from 0 to `kmag.max()`. **All shell sums are aggregated before any
ratio is formed** -- there is no per-mode ratio anywhere, which is this project's own standing
rule and also v3 sec 14's.

**The fit convention -- and there are TWO, for two different questions.**

* `heft_transfer.fit_bi_floor_only` -- constant `b_i`, `b_1 = 1` PINNED, normal equations over
  `k < k_fit`, uniform per-mode weighting, fit on the FLOOR SIDE ONLY. This is the sec 5.4.2
  frozen-coefficient convention for comparing a model displacement against the floor one.
* `heft_h3_fit.fit_bi_pinned` -- the same form, but fitting to a TARGET (the FoF halo field);
  and `heft_h3_fit.fit_beta_per_bin`, per-k-bin `beta_i(k)` with `beta_1(k)` pinned, which is
  what defines `P_err` in that file.

**Which one B0/S2 use, and why**: the CONSTANT-`b_i`, `b_1`-pinned fit to the target. v3 sec 3.6
requires "never give a collapse operator more freedom per operator than a HEFT operator gets",
and one linear coefficient per level is the whole point of the construction; a per-k-bin fit
would hand each of 10-16 collapse levels `n_bins` coefficients and make `P_err^{H+C}` vs
`P_err^{H}` a comparison of parameter counts rather than of models. The per-bin variant is
reported alongside as a secondary, never as the gate.

`b_1 = 1` is pinned for the number-conservation reason `heft_h3_fit` documents: in
`1 + delta_g = advect(1) + b_1 advect(delta_L) + ...` the "1" term is the unbiased nonlinear
matter field at unit weight. `heft_common.assert_b_delta_sane` is called on every fit --
`1 + b_delta` must land near the directly measured Eulerian bias `B_E_REFERENCE_LOW_K =
(1.73, 1.80)`. That assertion is what caught a four-session `delta_L` sign error, so it is kept
live rather than treated as decoration.

### 0.2 Does FoF *membership* exist for the Quijote seeds in use?

**Yes.** `collapse_roc.build_fof_catalog()` returns a per-particle `group_id`, flat in the same
`(i,j,k)` C-order as `disp_z0.0.npy`, so `group_id.reshape(RES,RES,RES)` is directly indexed by
the Lagrangian site `q` with no ID decoding -- HC1 verified that ordering with a
nearest-neighbour-correlation test. Cached at
`/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/fof_group_id_quijote_true_res512_blink0.2.npy`,
with a SECOND SEED available (`fof_group_id_fiducial_seed2_res512_blink0.2.npy`), which is what
v3 sec 5's cross-fitting rule needs.

Two caveats that belong in the record rather than a footnote:

* This is a **self-built** FoF (periodic `scipy.spatial.cKDTree` + connected components,
  `b = 0.2` in units of the mean interparticle spacing) run on Quijote's own real z=0 positions.
  The official Quijote FoF product is not accessible on this system (`/global/cfs/cdirs/quijote/
  data` exists but is group-restricted and this account is not in that group). `b = 0.2` is the
  convention Quijote's own catalogs use, so this is a self-consistent substitute, not the
  official catalog.
* `m_p = 6.6e11 Msun/h`, so `M_min` of `1e13 / 3e13 / 1e14` is `15 / 45 / 152` particles.

### 0.3 Was `psi_1LPT` generated with continuum `k` or FD-consistent discrete `k`?

**Continuum `k`.** `local_2lpt.fft_2lpt_psi1` builds its inverse-Laplacian and gradient kernels
with DISCO-DJ's `order=0`, i.e. the spectral `-1/k^2` and `i k`; `heft_h3_fit.build_delta_L`
likewise takes `-div(Psi)` with continuum `i k`.

**So S0.4 takes the doc's SECOND branch.** With `Psi_j(k) = +i k_j delta(k)/k^2` (the project's
own sign: `x = q + D Psi`, `Psi = -grad phi`, `lap phi = delta_L`, hence `div Psi = -delta_L`)
and a central-difference `d_j -> i sin(k_j dx)/dx`,

```
-tr F(k) / delta(k)  =  sum_j k_j sin(k_j dx) / (dx k^2)
```

which is gated to `1e-10` in place of the discrete identity. Measured: `2.6e-13` (PASS). The
continuum-consistent identity `tr F = -delta` is gated alongside it and passes at `4.1e-15`
**off the Nyquist planes** -- see sec 2 below for why those planes are excluded rather than
handled.

### 0.4 How do line-of-sight velocities enter the current RSD pipeline?

`x^s = x + (v . n_hat / aH) n_hat`, plane-parallel with `n_hat = z_hat` in a periodic box (which
has no observer). With `v_pec = a^2 H0 E(a) (dD/da) pi` and `aH = a H0 E(a)`, both `H0` and
`E(a)` cancel and the whole conversion collapses to

```
x^s = x + a (dD/da) (pi . n_hat) n_hat
```

-- implemented as `growth = cosmo.Dplusda(1.0)` then `v_par = (pi . LOS) * growth`
(`heft_hmc_phases.make_forward`, `hyppm.dispersion.rsd_shift_from_pi`). So the RSD amplitude is
set entirely by the growth rate. `hyppm.paint.deposit_los_dispersion` already accepts a
per-particle `(n,3)` `los_hat`, so wide angle costs nothing structural.

For v3 sec 3.5 this means the field to cascade per level is `pi_par * growth`, already in
comoving Mpc/h, Lagrangian-indexed -- which is how `surrogate_operators(v_par=...)` takes it.

### 0.5 The mesh and deposit kernel for the HEFT operator fields

Operators are built on the **Lagrangian grid at `RES_PARTICLE = 512`** from a sharp-k-filtered
`delta_L` at `Lambda`, then advected and deposited with **TSC (`worder = 3`)** onto a
`res_analysis^3` **Eulerian** mesh, which `heft_h3_fit` takes as `RES_PARTICLE = 512` -- the same
kernel and the same mesh for every operator AND for the target, which is H0.8's symmetry rule.
`RES_PM = 768` is the FORCE mesh only (deliberately non-commensurate at `1.5x`, because `2x` is
exactly the checkerboard ratio H0.4 forbids); it is not the analysis mesh.

`Lambda` is scanned over `{0.5, 0.75, 1.0} x k_Nyq,part`, with the `Lambda <= 0.5 k_Nyq` guard
band for the quadratic operators. `O_s2` uses the invariants form `s^2 = (2/3) I1^2 - 2 I2`,
never eigenvalues.

---

## Section 1 -- the ladder regenerates v3's own table exactly

`halo_surrogate.build_ladder` is a generator, not a transcription (v3 sec 3.1: "Regenerate by
script; do not hard-code"). Given `sigma_l = sigma_start * 1.6^((l - l_min)/3)` it solves, per
level, for the smallest pass count `m` keeping `a = (sigma_l^2 - sigma_{l-1}^2)/(2 m dx^2)` at or
below `1/4`, and decimates by 2 immediately after any level whose cumulative sigma reaches two
cells of the current grid.

At `dx = 1.953125` Mpc/h it reproduces v3 sec 3.1's table to the printed digits at every one of
the 16 levels -- `sigma`, the pass count, `a`, and the decimation point (after level 8, levels
9-13 on the halved grid). That is an independent check on both the table and the generator, and
it is why the ladder is not hard-coded anywhere in the code.

A convenience worth recording: `dx = 1.953125` Mpc/h is shared exactly by the production
Quijote configuration (512^3 in 1 Gpc/h) and by the HEFT/HMC box (128^3 in 250 Mpc/h), so one
ladder serves both with no rescaling. `sigma_l` is held fixed in Mpc/h regardless (v3 sec 14).

---

## Section 2 -- C2 and S0: all gates pass, three of them after a pre-registered amendment

`investigations/hs_s0_gates.py`, run at `RES = 128`, `BOX = 250` (`dx = 1.953125`).
`results/halo_surrogate/HS_S0_GATES_res128.json`. **9/9 S0 gates pass; C2 passes.**

| gate | measured | bound | verdict |
|---|---|---|---|
| C2a transfer function (exact) | fine `1.4e-15`, coarse `5.5e-16`, Parseval `1.3e-15` | `< 1e-12` | PASS |
| C2b level variances (statistical) | worst `1.21 sigma` of predicted scatter | `< 3 sigma` | PASS |
| S0.1 cascade second moment | non-decimated `3.6e-16`, decimated `1.2e-7` | `1e-10` / `1e-6` | PASS |
| S0.2 smooth/difference commute | `1.0e-15` | `< 1e-12` | PASS |
| S0.3 translation covariance | core `1.4e-5`, decimated `2.9e-7` | `1e-3` / `1e-2` | PASS |
| S0.4 trace identity (FD symbol) | `2.6e-13` | `< 1e-10` | PASS |
| S0.4b trace identity (spectral, off-Nyquist) | `4.1e-15` | `< 1e-10` | PASS |
| S0.5 no discrete op in the gradient | none of 42 traced primitives | none | PASS |
| S0.6 probability closure | `4.0e-15`, `p` in `[2.8e-36, 0.526]` | `< 1e-12` | PASS |
| S0.7 hard-gate limit (`tau = 0.01`) | `1.0e-3` | `< 0.01` | PASS |
| S0.8 centroid contraction | worst `3.0e-3` | `< 0.05` | PASS |
| S0.8b `(I+G)` transport under `Psi = Aq` | `8.4e-16` | `< 1e-6` | PASS |
| prolongation identity (constant / linear) | `2.2e-16` / `0.0` | `< 1e-12` | PASS |

### 2.1 Three pre-registered amendments, each with the mechanism measured

v3 sec 0 item 4 requires amending the document with a reason before re-running, and keeping the
old result. All three old results are in the JSON.

**S0.1 -- the 1e-10 gate is split by decimation.** v3 calls the second-moment identity "exact for
the kernel", and it is: `0` to `3.6e-16` at every NON-decimated level. Decimation is lossy
resampling, so it cannot hold exactly past it; measured `1.2e-7` falling monotonically to
`3.4e-8` with level. v3 App. A.6's own `exp(-pi^2/2) ~ 0.007` estimate quotes the **Gaussian**
response at the new Nyquist -- but the three-tap cascade is not a Gaussian, and its own
cumulative response there is `2.4e-8` against the equivalent Gaussian's `2.4e-10`, ~100x larger.
The measured error tracks the cascade's response, not the Gaussian's, and both are reported per
level. Gate is now `1e-10` non-decimated (the exact identity) and `1e-6` decimated, mirroring the
split v3's own S0.3 already makes.

**S0.3 -- reported by v3's own level classes, and gated on the core.** The failure is entirely
structural and entirely outside the v3 core:

| class | levels | `sigma/dx` | worst rel err |
|---|---|---|---|
| sub-grid | -2..0 | 0.44-0.60 | `6.2e-3` |
| marginal | 1..3 | 0.71-0.97 | `1.6e-3` |
| **core** | **4..8** | **1.13-2.12** | **`1.4e-5`** |
| **core, decimated** | **9..13** | **2.48-4.63** | **`2.9e-7`** |

The gate `g_l` is a nonlinear function of `delta_l`, so a sub-cell translation is invisible to
`sum_q p_l` only to the extent `delta_l` is resolved -- and at levels -2..2 the cumulative sigma
is under one cell, so the nonlinearity still sees power at Nyquist. This is the same reason v3
sec 3.1 marks -2..0 "sub-grid, inactive until S4" and 1..3 "marginal, reported separately"; the
measurement **confirms that classification independently** rather than assuming it, and it is
direct evidence that S4 will need App. A.5's marginalized gate rather than the resolved
construction used here.

**C2 -- split into an exact claim and a statistical one.** Posed as v3 writes it (one 1%-per-level
gate on measured vs analytic `S_res,l`) it fails, with the deviation growing monotonically
`2.0% -> 12.9%` from the bottom of the ladder to the top. That is the signature of
single-realization sample variance -- a 250 Mpc/h box holds only ~4 independent smoothing volumes
at `sigma_13 = 9.05` Mpc/h -- not of a transfer-function error. Split into:

* **C2a**, the transfer function itself, checked against the SAME realization (so sample variance
  cancels identically): the real-space cascade matches the analytic discrete response to
  `1.4e-15`, and `Var[delta_l]` matches its Parseval mode sum to `1.3e-15`. This is what
  validates `level_response`, and it is an identity.
* **C2b**, the ensemble value, scored against its OWN predicted scatter
  `sqrt(2 sum W^4 P^2)/(sum W^2 P)`. Worst deviation `1.21 sigma`, and the deviations grow
  smoothly with level exactly as correlated single-realization scatter must.

`M_l` is taken from the ANALYTIC (ensemble) `S_res,l`, never from one realization's own value.

### 2.2 A real finding from S0.8: the doc's own mean-shift estimator is the wrong one at production `dx`

v3 sec 3.5 prescribes `dq_l = sigma_l^2 grad(c_l)/(c_l + eps_c)` and App. A.2 anticipates "a few
percent" error for the three-tap cascade, deferring the question to S1. Measured, it is worse than
that, and **for a different reason than the doc suggests**:

| `s/sigma` | doc's `sigma^2 grad c / c` | exact-Gaussian-kernel CONTROL | exact discrete first moment |
|---|---|---|---|
| 0.25 | 0.157 | **0.110** | **0.0030** |
| 0.50 | 0.027 | 0.020 | 0.0018 |
| 1.00 | 0.0024 | 0.0020 | 0.00044 |

The control replaces the cascade with an EXACT Gaussian kernel of the same `sigma` and still
carries 0.110 of the 0.157 -- so the cascade's non-Gaussianity is the minor term and the
**central difference itself dominates**. The mechanism is analytic: for a Gaussian of variance
`S`, `D_c c / c = -e^{-dx^2/2S} sinh(x dx/S)/dx` against the exact `-x/S`, so the step is short by
`e^{-dx^2/2S}`; the residual offset is the small difference `1 - sigma^2/S`, which amplifies that
shortfall by `sigma^2/(S - sigma^2)`. Predicted 12.2% at this configuration, measured 11.0%.

This is **not** a small-`dx` technicality. The table above is measured at `sigma/dx = 8`; at
production `sigma/dx` runs `1.13` (level 4) to `4.63` (level 13), where `dx^2/2S` is far larger.

**Fix, implemented and now the default** (`halo_surrogate.mean_shift_step(moment="exact")`): the
exact discrete first moment of the actual cascade kernel,
`dq_l(q) = sum_{q'} (q'-q) K_l(q'-q) p_l(q') / sum_{q'} K_l(q'-q) p_l(q')`. Because the kernels
commute and compose, `N(K_1 K_2) = N(K_1) K_2 + K_1 N(K_2)`, and one three-tap pass along axis
`ax` has first-moment operator exactly `2 a dx^2 D_ax` -- so three extra fields carried alongside
`c` give the numerator exactly, with no Gaussian assumption and no finite difference of the
composite. It is **53x** better at the hardest point (`0.157 -> 0.0030`) and costs about 7x the
stencil traffic of forming `c` alone, against v3 sec 3.5's own "roughly doubling" budget.
`moment="grad"` is kept so the comparison stays one switch, and S1/S2 are what decide whether the
extra cost is worth paying at field level.

### 2.3 Two test-harness defects found and fixed, worth recording because the class recurs

* **A sign convention that is self-consistently invisible.** The first S0.4 built `Psi` with
  `-i k delta/k^2` instead of the project's `+i k delta/k^2`. The FD branch passed at `2.7e-13`
  ANYWAY, because both the field and the predicted symbol flipped together; only the spectral
  branch, where the prediction is an absolute `-delta`, exposed it. A self-consistent pair of
  errors is invisible to any check built from that same pair -- which is why the redundant
  branch is kept rather than dropped once the FD one passes.
* **The Nyquist plane in a spectral first derivative.** For even `N` the mode at `-pi/dx` is its
  own image, so `i k delta_hat` there has no Hermitian partner and `ifftn(...).real` silently
  drops a real contribution -- an O(1) error (`8.8e-2`), not roundoff, and zeroing the plane
  instead merely moves the same O(1) error elsewhere. The identity is a statement about the
  modes where a spectral first derivative of a real field is defined at all, so those planes are
  excluded. This project already carries the same fix in its own `CI_DIV=spectral` path.

---

## Section 3 -- C1: the barrier scatter, measured

`investigations/hs_c1_s1.py` at the production HEFT configuration (512^3 in 1 Gpc/h,
`dx = 1.953125`), on the real FoF catalog: 266,540 halos with >= 30 members, 26.6M member
particles (19.8% of the box), masses `1.98e13` to `5.50e15`.

For each halo: the Lagrangian centre of mass of its members (periodic circular mean), the level
`l*` whose `M_l` is nearest the halo mass, and `delta_l*` there.

| mass bin | n_halo | mean `delta_l*` | std | mean / `delta_c` |
|---|---|---|---|---|
| `1e13 - 3e13` | 99,391 | +2.1769 | 0.4265 | 1.291 |
| `3e13 - 1e14` | 129,050 | +2.0901 | 0.3517 | 1.240 |
| `>= 1e14` | 38,099 | +1.9757 | 0.2773 | 1.172 |

**`sigma_B = 0.3725`, i.e. `0.221` in units of `delta_c` -- PASS** (v3's sanity range is
0.15-0.6, and the diffusing-barrier literature it cites gives 0.2-0.3 `delta_c`). The measured
value lands in the middle of the literature range, which is a real consistency check rather than
a tautology: nothing in the measurement used the literature value.

Two things worth quoting beyond the gate:

* **Proto-halo overdensities sit ABOVE `delta_c`**, at `1.17-1.29 delta_c`, and the mean
  DECREASES with mass. That is the direction the SMT moving barrier predicts (`B` grows with
  `S`, i.e. towards lower mass), so the shape is right.
* **SMT under-predicts the measured mean by 11-14%.** The SMT barrier at these levels is `1.97`
  (low mass) and `1.73` (high mass) against the measured `2.18` and `1.98`. That offset is
  exactly what v3's `CAL` configuration exists to absorb, and it is a measurement, not a
  tuning: `sigma_B` and the barrier are fixed before any field-level fit.

## Section 4 -- S1: the centroid machinery does NOT earn its cost at this resolution

**Deciding gate 1 of 2, and it FAILS.** Reported with the harness bug that had to be fixed first,
because the corrected reference changes the reading completely.

### 4.1 A harness bug that made the comparison meaningless

The first version built `x_FoF` -- the halo's own centre -- by advecting the member set with the
MODEL's `Psi`. But `x_FoF` is a property of the simulation that DEFINED the halo (Quijote's real
z=0 positions); building it from the model's own advection makes the RAW comparator differ from
the reference only by the `p` weighting, so RAW scores near zero by construction and the entire
comparator ladder is uninformative. Corrected to Quijote's own `disp_z0.0`.

**The corrected reference is itself the headline number**: the model-advected halo centre differs
from the true FoF centre by **0.3295 Mpc/h** 3D rms. That is the PM displacement error every
comparator inherits, it is the floor RAW cannot beat -- and it is **already inside v3's own
0.5 Mpc/h S1.1 gate**. So at this resolution the centroid machinery is not being asked to rescue
a bad centre; it has to improve on one that already passes.

### 4.2 The result: V2 is 1.9-2.4x WORSE than RAW on centre error, in every bin

Core levels 4-13, SMT barrier, `sigma_B = 0.3725` (C1), model `Psi`, `moment="exact"`.
3D rms in Mpc/h, S1.1 centre error / S1.2 member scatter:

| mass bin | n_halo | RAW `q+Psi` | V1 `q+Psi_l` | **V2** (sec 3.5) | S1.1 gate | S1.2 gate |
|---|---|---|---|---|---|---|
| `1e13-3e13` | 99,391 | **0.620** / 1.269 | 0.677 / 1.503 | 1.507 / 1.283 | 0.5 | 0.8 |
| `3e13-1e14` | 129,050 | **0.450** / 1.210 | 0.568 / 1.676 | 0.988 / 1.240 | 0.5 | 1.0 |
| `>= 1e14` | 38,099 | **0.283** / 1.355 | 0.477 / 2.105 | 0.534 / 1.483 | 0.5 | 1.5 |

**GATE S1: FAIL**, and not marginally. v3 sec 10 states the removal condition outright --
"**Additionally V2 must beat both RAW and V1 in every bin**, or the centroid machinery is not
earning its cost and should be removed" -- and V2 loses to RAW in all three bins by factors of
2.4 / 2.2 / 1.9. It also misses the 0.5 Mpc/h bound everywhere except, marginally, the top bin.

**What is NOT failing, and it matters for the diagnosis.** V2's member SCATTER (S1.2) is the best
of the three at every mass (1.283 / 1.240 / 1.483 against V1's 1.503 / 1.676 / 2.105), and it
passes its own gate in the top bin. So the mean-shift step IS contracting the members towards a
common point, exactly as S0.8 verified in isolation -- it is just contracting them towards the
WRONG point. This is a centroid-LOCATION failure, not a broken step.

**Leading mechanism, consistent with every number here but not yet isolated by its own test**: the
mean-shift finds the local maximum of `[p_l]_l`, and the smoothing scale that DEFINES level `l`'s
mass is also the scale over which neighbouring proto-halos blend. At `sigma_l = 2.2-9.0` Mpc/h the
window spans several halos, so the "core" it walks to is a blend rather than this halo's own
centre. That predicts the observed mass dependence -- the failure is worst in the lowest mass bin,
where the levels that carry the weight are most crowded, and mildest at `>= 1e14` where the halo
dominates its own window -- and it predicts V2's good member scatter (they all agree, on the wrong
point). The discriminating test is whether V2's centre error correlates with local halo density at
fixed mass; that is cheap and is the natural next measurement.

**S1.3 labelled fraction: `sum_i w_i / N_members = 0.283`.** Only 28% of member weight is labelled
at all. That is the per-particle excursion-set failure v3 sec 2 names in advance, citing
White (1996) and Sheth, Mo & Tormen (2001): only near-centre points first-cross at the patch
scale. It is the expected behaviour, not a defect -- and it is exactly why v3 forbids treating
`m_p/M(q)` as a deduplication identity.

**One honest sub-result that cuts the other way**: RAW's centre error at `>= 1e14` (0.283) is
BELOW the all-halo PM floor (0.3295), because RAW uses the surrogate's own `p` weights while the
floor is unweighted. So the `p` weighting is mildly HELPFUL on its own -- it up-weights
proto-halo cores, whose displacements the PM predicts better than the outskirts. The `p_l` field
is doing something real; it is the mean-shift transport built on top of it that is not.

### 4.3 A structural finding that showed up first in S6 but belongs here: the ladder MUST be checkpointed per level

v3 sec 4 says "Rematerialize the per-level nonlinearities (`jax.checkpoint` per level)". That is
not an optimisation, it is a precondition for the model running under reverse mode at all.

Built without it, the whole ladder is a single unrolled graph -- ten levels, each carrying a
uniform cascade of up to ~40 three-tap passes with `c` plus one first-moment field per axis, plus
ten deposits and their VJPs -- and reverse mode keeps every intermediate live. Measured at
`RES = 128` (a 250 Mpc/h box, the smallest configuration in this programme): the gradient does not
reach execution, failing inside cuFFT's own scratch allocator on a 40 GiB A100
(`RET_CHECK failure ... Failed to create cuFFT batched plan with scratch allocator`), under BOTH
the BFC and the `platform` allocators. Wrapping the per-level body `(p_l, Psi_l) -> (pos, weight)`
in `jax.checkpoint` is what makes it run.

The reason the trade is so favourable here is worth stating: the smoothing passes are
SELF-ADJOINT, so they need no stored activations at all; only the per-level nonlinearities (the
probit gate, the `1/c` division, the deposit) have to be recomputed. This is the same structural
observation this project already made for `field_subcycle` (`hyperbolic.step` is affine in
`(phi, phi_prev)`, so its VJP needs no primal residuals) -- a different operator, the same reason.

### 4.4 Ablation: the `(I + G_l)` transport is EXONERATED; the centroid's destination is the problem

`V2_noG` repeats V2 with the same `dq_l` but deposits WITHOUT the Jacobian factor, i.e.
`x = q + Psi_l + dq_l`. If the transport were sign-flipping or over-shrinking the correction
(plausible a priori: v3 App. A.3's `~0.44 I` is a LINEAR-theory figure, and the full PM
displacement gradient at a collapsing region is not bounded by it), removing it would help.

| mass bin | RAW | V1 | V2 | **V2_noG** |
|---|---|---|---|---|
| `1e13-3e13` | 0.620 / 1.269 | 0.677 / 1.503 | 1.507 / 1.283 | 1.381 / **1.473** |
| `3e13-1e14` | 0.450 / 1.210 | 0.568 / 1.676 | 0.988 / 1.240 | 0.953 / **1.558** |
| `>= 1e14` | 0.283 / 1.355 | 0.477 / 2.105 | 0.534 / 1.483 | 0.563 / **1.855** |

**It does not.** `V2_noG`'s centre error is within 8% of V2's in every bin (slightly better at low
mass, slightly worse at high mass) -- nowhere near the factor of 2-3 that would be needed to
recover RAW. And the member SCATTER moves the other way: V2 (1.283 / 1.240 / 1.483) beats V2_noG
(1.473 / 1.558 / 1.855) at every mass, so `(I + G_l)` is doing correct, useful first-order work.

**Verdict: the transport is right and the destination is wrong.** Whatever is wrong lives in
`dq_l` itself -- i.e. in `p_l`, in `c_l = [p_l]_l`, or in the mean-shift's notion of "the core" --
not in how the correction is carried to Eulerian space. That rules out the cheapest fix and points
at the construction v3 sec 12's own labelling variants (V-norm, V-dil) exist to repair.

### 4.5 The decisive localisation: the mean-shift walks AWAY from the proto-halo's own Lagrangian centre

With `(I + G_l)` exonerated, the remaining question is whether `dq_l` finds the right destination
at all. The sharpest form of that question strips advection out entirely: compare the `p`-weighted
mean of `q_i + dq_l(q_i)` against the halo's own LAGRANGIAN centre of mass, which is a pure
property of the FoF membership and involves no `Psi`, no deposit and no Eulerian geometry.

| mass bin | `q + dq` | `q` alone (no shift) | verdict |
|---|---|---|---|
| `1e13-3e13` | 1.915 | **1.080** | mean-shift HURTS, 1.77x |
| `3e13-1e14` | 1.434 | **0.903** | mean-shift HURTS, 1.59x |
| `>= 1e14` | 0.919 | **0.715** | mean-shift HURTS, 1.29x |

**The mean-shift moves points away from the proto-halo centre, in Lagrangian space, at every
mass.** Combined with sec 4.4, the localisation is complete and there is nowhere left for the
blame to go: the step's magnitude and sign are right (S0.8 verifies the contraction against an
analytic prediction to 0.3%), the transport to Eulerian space is right (sec 4.4), and the
destination is wrong.

**What that means, stated precisely.** `dq_l` is a correct mean-shift -- with the exact discrete
first moment it is a genuine convex combination of neighbour positions, so it provably walks
towards the local maximum of `[p_l]_l`. The measurement says that **the local maximum of the
smoothed first-crossing probability at scale `sigma_l` is not the proto-halo's Lagrangian
centre**. The mass trend supports the blending reading -- the damage falls monotonically with
mass (1.77x -> 1.59x -> 1.29x) as the halo comes to dominate its own `sigma_l` window -- but a
direct correlation against local halo density at fixed mass is what would settle it, and that is
not yet run.

This is a negative result about v3 sec 3.5 as specified, not about the programme: `p_l` itself is
doing something real (sec 4.2's weighting result), and v3 sec 12's own labelling variants
(V-norm's self-normalised core counting, V-dil's soft patch dilation) are aimed at exactly this
failure -- a core whose extent and normalisation do not match the level that labelled it.

---

## Section 5 -- S6: the model is exactly differentiable, and cheap enough, but the smoothness metric needs rebuilding

### 5.1 S6.1 -- reverse mode against central differences: PASS, by three orders of magnitude

20 modes spanning `k = 0.0251` to `0.9971` at `RES = 128`:
**worst relative difference `5.1e-07`**, against a `1e-4` gate, with individual modes as good as
`4.9e-11`. The gradient is exact across the whole band, including the high-`k` modes this
programme exists to reach.

Together with S0.5 (no eigendecomposition, root-find, argmax or sort anywhere in the traced
gradient -- 42 distinct primitives, none banned), the differentiability claim in v3 sec 3.8 is
established rather than asserted.

---

## Section 6 -- B0 + S2: the collapse operators DO add real high-k information, on the mass range the ladder covers

`investigations/hs_s2_headtohead.py`, `RES = 512` / 1 Gpc/h, `Lambda = 0.5 k_Nyq`, SMT barrier at
the C1-measured `sigma_B`, core levels 4-13, constant `b_i` with `b_1 = 1` pinned and a
second-difference smoothness penalty on the collapse coefficients.
`results/halo_surrogate/HS_B0_S2_res512_lam0.5_exact.json`.

### 6.1 Two scoring defects had to be fixed before any number could be read

v3 S2 is explicit -- "First apply the closure discipline: check `T(k) -> 1` as `k -> 0` for every
configuration and target BEFORE any other number is used". It failed, for the HEFT baseline as
much as for the surrogate, and both causes were mine:

**(a) The fit was dominated by high k.** A uniform per-mode fit over `k < k_fit = 1.0` puts ~0.02%
of its weight below `k = 0.1` at RES=512, so the constant-`b` solution over-optimises near `k_fit`
and leaves a low-`k` misfit -- correction #2 in `heft_h3_fit`'s own docstring, in a new place.
Fixed with a band-balanced weight (every `k`-bin gets an equal SHARE of the total, which is also
resolution-independent as SUMMARY sec 17.8's standing rule requires).

**(b) The `T` estimator is biased by the target's shot noise.** `T = <m t*>/<|t|^2>` is
HEFT_FORWARD_MODEL sec 5.4.1's definition, written for a model-vs-FLOOR comparison where both
fields are noiseless. Against a halo target, `<|t|^2> = P_sig + P_shot`, so a PERFECT model reads
`1 - T = P_shot/P_t` rather than 0. Verified quantitatively rather than asserted -- the measured
deviation against `P_shot/P_t` is:

| target | `1/n_bar` | `\|1-T\|` | `P_shot/P_t` | ratio |
|---|---|---|---|---|
| T_all | 1951.6 | 0.0606 | 0.0616 | **0.983** |
| T13 | 2108.4 | 0.0761 | 0.0735 | **1.035** |
| T_HEFT | 6575.4 | 0.0905 | 0.1270 | 0.713 |
| T14 | 26247.4 | 0.1465 | 0.2368 | 0.619 |

The two DENSE targets land on 1.0 exactly; the two sparse ones fall below it because their shot
noise is genuinely sub-Poisson (halo exclusion), which is the right direction for the more massive
samples. Fixed by measuring the transfer through a third, essentially noiseless reference --
`T_closure = <m . O_1*>/<t . O_1*>`, with `O_1` the advected matter field (134M particles against
1.5e5 halos) -- so the halo shot noise cancels identically. Closure deviations fall from
`0.061-0.147` to `0.002-0.039`, and on T_HEFT all three surrogate arms reach `0.0019-0.0020`
against the HEFT baseline's own `0.0087`.

### 6.2 S2b, in-sample and out-of-sample

`P_err^{H+C}/P_err^{H}`. "Out-of-sample" fits the coefficients on a random half of the modes and
scores `P_err` on the other half.

| target | k=0.36 | k=0.57 | k=0.72 | required | verdict (out-of-sample) |
|---|---|---|---|---|---|
| **T_HEFT** (`M >= 3.3e13`) | 0.586 / **0.580** | 0.627 / **0.622** | 0.668 / **0.665** | 0.90/0.80/0.80 | **PASS** |
| **T14** (`M >= 1e14`) | 0.691 / **0.689** | 0.748 / **0.744** | 0.805 / **0.798** | 0.90/0.80/0.80 | **PASS** |
| T_all (`M >= 1e13`) | 0.782 / 0.784 | 0.913 / 0.908 | 0.979 / 0.969 | | FAIL at 0.57, 0.72 |
| T13 (`1e13-1e14`) | 0.793 / 0.794 | 0.930 / 0.922 | 1.001 / 0.987 | | FAIL at 0.57, 0.72 |

**The out-of-sample numbers are within 1% of the in-sample ones at every point**, so the
improvement is not a parameter-count effect. (The mode-split "overfit floor" reads `0.18-0.45` at
LOW k, which is the band-balanced weighting concentrating weight on the few lowest-`k` modes; it
does not touch the high-`k` gate.) S2a passes on all four targets.

**The pattern is physically coherent and is the result, not a caveat.** The ladder's core starts
at `M_4 = 3.73e13`. The two targets S2b passes are exactly the two whose mass range the core
levels cover; the two it fails both include `1e13-3.3e13`, i.e. 15-50 particle halos BELOW the
ladder's own core range, where the collapse operators have nothing to say. The collapse operators
help where the ladder has levels, and not below.

### 6.3 k-reach: a factor 2.5 on the primary target

v3 sec 7's fallback `k_reach` definition ("the largest `k` at which `1 - r^2(k)` stays below its
own value at `k = 0.6`") is degenerate for a monotonically increasing `1 - r^2` -- it returns the
bin below 0.6 for every arm, including the baseline. **Amended, and recorded as v3 sec 0 item 4
requires**: the largest `k` at which H+C reaches the quality H has at `k = 0.6`.

| target | H's `1-r^2(0.6)` | H+C reaches it out to | extension |
|---|---|---|---|
| **T_HEFT** | 0.5350 | **k = 1.434** | **2.52x** |
| T14 | 0.4922 | k = 1.138 | 2.00x |
| T13 | 0.6311 | k = 0.569 | 1.00x |
| T_all | 0.5109 | k = 0.569 | 1.00x |

Science translation, T_HEFT, `r_W = sqrt(P_sig/(P_sig + P_err))` with `P_sig = P_target - 1/n_bar`:
`0.604 -> 0.705` at `k = 0.284` and `0.418 -> 0.515` at `k = 0.358`. Above `k ~ 0.5` the target is
shot-noise dominated (`P_target < 1/n_bar`) and `r_W` is not defined at this tracer density, which
is the v3 sec 1 point about tracer access rather than a property of the model.

### 6.4 What this means against S1, and the v3 sec 13 branch

S1 failed and S2b passes on the covered mass range. That is v3 sec 13's own first branch, verbatim:
**"S1 fails, S2 passes. The field-level model works despite imprecise centres. Keep it, drop the
k-reach claim beyond what S2c measured, open V-x2."** The k-reach claim is now MEASURED (2.5x on
T_HEFT) rather than argued from position accuracy, and it stands on that measurement alone.

It also explains itself: a centroid error of ~1-1.5 Mpc/h smears an operator field by that scale,
which suppresses power above `k ~ 1`, well past where the gain is being collected. The centroid is
wrong at a scale that does not yet bind.

**Not done, and it bounds everything above**: cross-fitting across SEEDS. Seed B has ICs and a FoF
catalog on disk but no PM run, so `Delta_seed` -- the error bar every v3 gate is literally written
against -- does not exist yet. The mode-split stands in for coefficient overfitting only. Until
`Delta_seed` is measured, S2a's "within `2 Delta_seed`" is evaluated against a substitute, and the
S2b margins (0.58-0.80 against bounds of 0.80-0.90) are quoted without a realisation error bar.

---

## Section 7 -- S3: the mass function fails in EXACTLY the direction v3 predicted in advance

`investigations/hs_s3_diagnostics.py`, `results/halo_surrogate/HS_S3_res512_exact.json`.

### 7.1 S3.1 mass function: FAIL, and the shape is the point

| level | `M_l` | `n_model` | `n_FoF` | ratio |
|---|---|---|---|---|
| 4 | 3.73e13 | 3.61e-05 | 7.80e-05 | **0.463** |
| 5 | 6.11e13 | 2.09e-05 | 4.41e-05 | 0.475 |
| 6 | 9.80e13 | 1.24e-05 | 2.56e-05 | 0.484 |
| 7 | 1.58e14 | 7.11e-06 | 1.44e-05 | 0.494 |
| 8 | 2.52e14 | 4.01e-06 | 7.63e-06 | 0.526 |
| 9 | 4.04e14 | 2.02e-06 | 3.64e-06 | 0.555 |
| 10 | 6.43e14 | 1.01e-06 | 1.56e-06 | 0.651 |
| 11 | 1.03e15 | 4.73e-07 | 5.53e-07 | 0.856 |
| 12 | 1.65e15 | 2.09e-07 | 1.53e-07 | **1.369** |
| 13 | 2.64e15 | 8.68e-08 | 2.50e-08 | **3.473** |

Worst `|ratio - 1| = 2.47` against a 25% gate: **FAIL**. But the ratio rises MONOTONICALLY with
mass, from 0.46 to 3.47 -- too few low-mass haloes, too many high-mass ones -- and v3 sec 3.3
names that signature in advance, before any measurement:

> "Independence understates survival through coarse levels, which shifts weight toward coarse
> crossings, so the expected bias is **toward higher masses**. If S3.1 shows the untuned SMT mass
> function over-predicting the massive end, that is the signature; `CAL` absorbs it at leading
> order."

**That is precisely what is measured.** The survival product treats successive levels' stochastic
parts as independent; the measurement says that costs a factor ~2 at the bottom of the core ladder
and a factor ~3.5 at the top, in the predicted direction. C1 is consistent and independent: the
SMT barrier sits 11-14% BELOW the measured proto-halo overdensity, and a barrier that is too low
produces too many coarse-level crossings, shifting weight to high mass by the same mechanism.

So S3.1's failure is a quantified statement about a named approximation with a named fix (`CAL`,
fit on one seed and evaluated on the other) -- not an unexplained defect. Running `CAL` needs the
second seed's PM run, i.e. the same blocker as cross-fitting.

### 7.2 S3.2 per-particle labels: the expected Sheth-Mo-Tormen behaviour

| mass bin | bias [dex] | scatter [dex] | n_members |
|---|---|---|---|
| `1e13-3e13` | +0.582 | 0.413 | 3,615,276 |
| `3e13-1e14` | +0.265 | 0.379 | 10,039,534 |
| `>= 1e14` | -0.214 | 0.380 | 12,913,708 |

Large per-particle scatter (~0.4 dex) is the expected answer, not a failure -- it is the
White (1996) / Sheth, Mo & Tormen (2001) result v3 sec 2 cites when it forbids treating
`m_p/M(q)` as a deduplication identity. The mass-dependent BIAS mirrors S3.1's ratio exactly
(positive at low mass, negative at high), which is the same mechanism seen per particle.

### 7.3 S3.4: the labelling-variant TRIGGER fires

| mass bin | `<W_h>` | `CV^2` | effective shot noise |
|---|---|---|---|
| `1e13-3e13` | 82.97 | **0.545** | x1.545 |
| `3e13-1e14` | 281.38 | **0.297** | x1.297 |
| `>= 1e14` | 686.58 | 0.173 | x1.173 |

v3 sec 12's trigger is "`CV^2 > 0.2` in any core mass bin AND S2b missed or marginal". Both hold:
`CV^2` exceeds 0.2 in two of three bins, and S2b is missed on T_all and T13. The uncorrelated
per-halo weight scatter inflates the effective shot noise by up to 1.55x, which is a direct cost
in the currency field-level inference trades in.

**Three independent measurements now point at the same thing** -- S1's mis-located centroid,
S3.1's mass function, S3.4's weight scatter, plus S1.3's 28% labelled fraction -- and it is not
the dynamics or the transport: `p_l` as a PER-PARTICLE label is a poor description of "which
object does this site belong to". That is exactly what v3 sec 12's V-norm (self-normalised core
counting, `p_l -> p_l/(eps_N + N_{K,l} c_l)`, so each core sums to about one object whatever its
size) is designed to repair, and it is the indicated next step rather than a new idea.

---

## Section 8 -- S6.4: the surrogate costs +17% on the REAL forward model

The first attempt scored this against the HEFT operator deposit alone (17.7 ms) and read
**+1480%**. That is not the gate v3 sec 4 writes: "adds <= 50% to the wall-clock of the current
forward+backward MODEL", and the current model is the BullFrog dynamics plus the operators plus
the RSD deposit. Measured directly by importing `heft_hmc_phases.make_forward` -- the production
forward itself, not a re-implementation:

| configuration | value+grad | compile |
|---|---|---|
| production model (N_s=8, 8614 substeps, scan deposit) | **1904.3 ms** | 35.8 s |
| surrogate alone (10 levels, checkpointed) | 285.9 ms | 196.9 s |
| **model + surrogate** | **2228.8 ms** | 200.3 s |

**Overhead +17.0%, against the <= 50% gate: PASS.** The 1904 ms baseline independently reproduces
PHASE_RESULTS sec 30's own 1.87 s gradient at this exact configuration, so the denominator is
verified rather than quoted.

The one real cost that is NOT in that number: **compile time goes from 36 s to 200 s**, because
the ladder is ten unrolled levels each carrying a cascade of up to ~40 passes. For an HMC chain
that compiles once and runs thousands of iterations this is irrelevant; for anything that
recompiles per configuration it is not, and a `lax.scan` over levels (levels differ only in
`sigma`, `dx` and the pass count, so the scan would need a uniform pass count per level, the same
substitution `hyppm.bullfrog` already makes for the substep schedule) is the obvious remedy if it
ever binds.

### 8.1 S6.2 rebuilt: smooth where an identification-based model is not

The first S6.2 metric was `max|d2|/median|d2|` along a slice, and it read 1342 for the surrogate
against 5.40 for the v1 root-find -- i.e. it made the BANNED construction look smoother than the
smooth one, which is the tell that it was measuring the wrong thing. Two defects, both mine:
over a `+-60` span the loss changes by orders of magnitude, so large curvature VARIATION is
expected from a perfectly smooth function (the near-quadratic "random" direction duly read 1.00);
and the root-find reference was SUMMED over `128^3` cells, which averages its own discontinuities
away.

Rebuilt as the decisive test -- a kink is a JUMP IN THE DERIVATIVE, so compare the analytic
directional derivative `dL/dt = <grad L(s + t v), v>` against the numerical derivative of the
sampled curve at every point, and score it against the finite-difference truncation floor
estimated from the curve itself:

| direction | worst `\|analytic - numerical\|` (of `max\|dL/dt\|`) | FD truncation floor | ratio |
|---|---|---|---|
| random | 5.77e-08 | 3.42e-08 | 1.69 |
| barrier crossing (drives a level-6 peak across its barrier) | 2.09e-01 | 1.07e-01 | 1.94 |

**No jump above the floor in either direction: PASS.** And the same slice, scored on the v1
root-find `R_c` AT A SINGLE CELL (where its discontinuity actually lives, rather than summed away
over the box), makes **3 discontinuous level changes**, from `-1` to `4`. That is the comparison
v3 sec 6 asks for, and it is the right way round: the surrogate is smooth through a barrier
crossing, the construction it replaces is a step function.

---

## Section 9 -- Figures

`investigations/hs_plot_spectra.py`, `hs_dump_cloud.py`, `hs_plot_clouds.py`; output in
`results/p_suite/hs_*`. House style is this project's own PRD convention (serif, inward ticks on
all four sides). Series colour is assigned per CONFIGURATION in a fixed order, never cycled, from
an Okabe-Ito subset validated for colour-vision deficiency rather than eyeballed (worst adjacent
deutan `Delta E = 11.0`, normal-vision `24.2`); every series also carries a distinct dash pattern,
so identity never rests on hue alone. No panel uses two y-scales.

* **`hs_s2_spectra_T_HEFT.png`** -- the head-to-head on the primary target. (a) `P(k)` against
  the FoF halo field with the shot-noise floor marked; (b) `P_model/P_target`, where H+C holds
  `0.9` out to `k ~ 0.3` while H has already fallen to `0.75`; (c) `r(k)`, where the two separate
  from `k ~ 0.1` and H+C is `0.73` where H is `0.65`; (d) `1 - r^2` with the reach annotation --
  H+C attains at `k = 1.43` what H attains at `k = 0.57`.
* **`hs_s2_spectra_T13.png`** -- the same panels for the target the ladder does NOT cover
  (`1e13-1e14`, i.e. 15-50 particle haloes below `M_4 = 3.7e13`). The arms lie on top of each
  other and the reach extension is `1.00x`. Published alongside the passing case deliberately:
  the two figures together are the mass-range statement, and one without the other would overstate
  the result.
* **`hs_s2_perr_ratio_all_targets.png`** -- the gate quantity itself,
  `P_err^{H+C}/P_err^{H}`, for all four targets, in-sample and out-of-sample. The two panels are
  nearly identical, which is the visual form of the cross-validation check.
* **`hs_halo_clouds_slab*.png`** -- see sec 9.1.

### 9.1 `hs_halo_clouds_slab*.png` -- the halo clouds

A 20 `h^-1`Mpc slab, 250 `h^-1`Mpc across, target `M >= 3.3e13`. Top row: (a) the 373 true FoF
haloes; (b) the surrogate's own 106,466 weighted collapse sites, with the true haloes overlaid as
open circles; (c) a 45 `h^-1`Mpc zoom centred on the most massive halo in view (`4.96e14`).
Bottom row, one shared symmetric-log scale: (d) HEFT alone, (e) HEFT + collapse, (f) the true
halo field.

**The figure carries two results that the tables state separately.**

* **(c) is the S1 failure, visible.** The sites form a plume ALONG the filament through the
  cluster, while the halo centres sit off it. The mean-shift is finding the ridge of
  `[p_l]_l`, not the proto-halo -- which is what sec 4.5 measured in Lagrangian space, here in
  Eulerian space and in one picture.
* **(e) against (f) is why S2 passes anyway.** HEFT alone (d) is a diffuse web; the target (f)
  is genuinely sparse and knot-like. H+C (e) moves from the diffuse web towards concentrated
  knots, i.e. TOWARDS the target -- and including the target panel is what makes that judgeable
  rather than a matter of taste.

A third thing the figure makes obvious and the tables do not: in (b) the sites land squarely on
the structures the true haloes occupy. Right neighbourhood, wrong point -- which is exactly the
combination that produces a good field and a bad centroid.

---

## Section 10 -- V-norm: the doc's own first-choice repair, tested and NOT adopted

v3 sec 12 opens the labelling variants on a measured trigger ("`CV^2 > 0.2` in any core mass bin
AND S2b missed or marginal"), which S3.4 fired. V-norm is the first in its stated order:
`p_l -> p_l/(eps_N + N_{K,l} c_l)` with `N_{K,l} = (2 pi)^{3/2} sigma_l^3/dx^3`, so each core sums
to about one object whatever its size. It is essentially free -- `c_l` is already formed by the
mean-shift -- and it is implemented as `halo_surrogate.vnorm_weight`.

**It does what it was designed to do.** `CV^2` falls in every core bin:

| mass bin | baseline `CV^2` | V-norm `CV^2` |
|---|---|---|
| `1e13-3e13` | 0.545 | **0.280** |
| `3e13-1e14` | 0.297 | **0.201** |
| `>= 1e14` | 0.173 | 0.170 |

**And S1 improves slightly**: V2's centre error `1.507 / 0.988 / 0.534 -> 1.450 / 0.931 / 0.459`,
so the top mass bin now clears the 0.5 `h^-1`Mpc bound for the first time. It still loses to RAW,
so S1 still fails.

**But the field-level trade is bad, on every target.** S2b ratios (in-sample):

| target | baseline | V-norm |
|---|---|---|
| **T_HEFT** | **0.586 / 0.627 / 0.668** | 0.635 / 0.681 / 0.727 (still passes, weaker) |
| **T14** | **0.691 / 0.748 / 0.805** | 0.814 / 0.888 / 0.948 (**loses its pass**) |
| T_all | 0.782 / 0.913 / 0.979 | 0.826 / 0.956 / 1.019 |
| T13 | 0.793 / 0.930 / 1.001 | 0.868 / 1.005 / 1.069 |

**Mechanism, and it is the same quantity in both directions.** Dividing by the local core count
down-weights precisely the dense-core sites that carry the high-`k` information; the labelled
fraction falls `0.283 -> 0.0645`. V-norm suppresses the signal along with the scatter, and at
this configuration the signal is worth more than the scatter costs.

**Verdict: NOT adopted.** Kept behind `HS_VNORM=1` so the comparison stays one switch. This also
bears on what to try next: v3's stated order is V-norm, then V-dil, then V-x2 -- but V-dil
ENLARGES the labelled patch, and sec 4.5/9.1 say the problem is that `p_l` is already spread
along the filament rather than that cores are over-counted. On that reading V-dil should make it
worse, and the diagnostic that would settle it before spending a run is the correlation of V2's
centre error against local halo density at fixed mass (sec 4.5), which remains the cheapest
unrun measurement in the programme.

---

## Section 11 -- Can the centroid be fixed? The bandwidth scan says no, and it refutes my own mechanism

`investigations/hs_s1_bandwidth_scan.py`, `results/halo_surrogate/HS_S1_BANDWIDTH_SCAN_res512.json`.

### 11.1 No bandwidth earns its cost -- the removal condition, established for the FAMILY

v3 sec 3.5 forms `c_l = [p_l]_l` with the LEVEL's own kernel, so the bandwidth that defines the
mass also sets what "local mode" means. Nothing requires that, and sec 4.5 left open whether only
the bandwidth was wrong. S1.1 centre error, 3D rms in Mpc/h:

| mass bin | bw=0.25 | bw=0.5 | bw=0.75 | bw=1 | bw=1.5 | **RAW** | V1 |
|---|---|---|---|---|---|---|---|
| `1e13-3e13` | 0.684 | 0.806 | 1.103 | 1.507 | 2.407 | **0.620** | 0.677 |
| `3e13-1e14` | 0.562 | 0.604 | 0.756 | 0.988 | 1.550 | **0.450** | 0.568 |
| `>= 1e14` | 0.458 | **0.437** | 0.454 | 0.534 | 0.837 | **0.283** | 0.477 |

**No bandwidth beats RAW in any bin, and the error falls monotonically towards `bw -> 0`** -- and
`bw = 0` IS the no-correction limit. The scan is interpolating towards switching the correction
off. (The top bin has a shallow interior minimum at `bw = 0.5`, but at `0.437` against RAW's
`0.283` it is nowhere near a win, so it is a feature of the curve rather than a candidate.)

This turns sec 4.2's verdict from a statement about one setting into a statement about the
construction: **v3 sec 10's own removal condition -- "V2 must beat both RAW and V1 in every bin,
or the centroid machinery is not earning its cost and should be removed" -- is now established
for the whole one-parameter family, not just at `bw = 1`.**

### 11.2 The neighbour-blending mechanism is REFUTED, by its own prediction

Sec 4.5 offered blending as the leading explanation: at `sigma_l = 2.2-9.0` Mpc/h the window spans
several proto-haloes, so the local maximum of `[p_l]_l` is a blend. That makes a specific,
testable prediction -- **V2's per-halo centre error should GROW with local halo density at fixed
mass**. Measured against the number of neighbouring haloes within 5 Mpc/h:

| mass bin | `corr(n_neigh, err)` | isolated | middle | crowded |
|---|---|---|---|---|
| `1e13-3e13` | **-0.117** | 1.621 | 1.521 | **1.205** |
| `3e13-1e14` | **-0.082** | 1.014 | 0.936 | **0.850** |
| `>= 1e14` | **-0.050** | 0.541 | 0.520 | **0.503** |

**The correlation is NEGATIVE at every mass, and the binned error FALLS from isolated to crowded**
-- the opposite of the prediction. Blending is refuted, and sec 4.5's framing is withdrawn.

What the sign actually points at: the damage is worst where haloes are ISOLATED, i.e. where `c_l`
is small. `dq_l = <(q'-q) K p>/<K p>` is a ratio, and in a weak, spread `p` field the local mode it
walks to can be far away and is poorly defined; in a dense region `p` is strong and the mode is
sharp and close. That is a step-MAGNITUDE failure in low-density regions, not a
destination-blending failure in crowded ones -- and it is consistent with the bandwidth scan,
where shrinking the step (smaller `bw`) monotonically reduces the damage. Stated as the reading
the two measurements jointly support, not as a third hypothesis awaiting its own test.

### 11.3 A PEAK condition is a real improvement to the centroid -- and still not enough

`investigations/hs_s1_peak_test.py`, `results/halo_surrogate/HS_S1_PEAK_res512.json`.

With blending refuted, the remaining structural reading of sec 4.5 survives: `p_l` is a THRESHOLD
statistic, high wherever `delta_l > B_l`, which is a connected ridge region -- while a proto-halo
is a PEAK. v3 has no peak condition anywhere. `halo_surrogate.peak_weight` supplies one from the
three SYMMETRIC invariants of the Hessian of `delta_l` (Sylvester's criterion: negative-definite
is `J1 < 0`, `J2 > 0`, `J3 < 0`), gated with the same probit the rest of the model uses, applied
to the field the mean-shift WALKS ON so that `p_l`, the deposit weight and the S0.6 closure
identity are all untouched.

**Its analytic limit is checked before use**, on synthetic structures, and it is exactly what
Sylvester predicts -- at the centre of an isolated peak / an infinite ridge / a sheet it returns
`1.00 / 0.50 / 0.25`, one factor of a half per degenerate curvature direction.

| arm | `1e13-3e13` | `3e13-1e14` | `>= 1e14` |
|---|---|---|---|
| V2 (v3 sec 3.5) | 1.507 | 0.988 | 0.534 |
| **V2 + peak** | 1.350 | 0.840 | 0.440 |
| V2 + peak (sharper gate) | 1.341 | 0.830 | 0.435 |
| **V2 + peak, bw = 0.5** | **0.712** | **0.526** | **0.394** |
| V2 + `-lap` only (CONTROL) | 1.477 | 0.960 | 0.515 |
| RAW | **0.620** | **0.450** | **0.283** |
| V1 | 0.677 | 0.568 | 0.477 |

**The control is what makes this attributable.** `-lap(delta_l)` alone moves the error by 2%; the
full Hessian moves it by 10-18%. That is the same discrimination the synthetic test measured
(`lap` returns 1.00 for peak, ridge AND sheet -- no discrimination whatever), now confirmed on the
real field. The improvement is the ridge-vs-peak condition doing its job, not a density
re-weighting in disguise.

Combined with the half-bandwidth from sec 11.1 it is **2.1x / 1.9x / 1.4x better than V2**, and it
overtakes V1 at the two higher masses. **It still does not beat RAW.** So:

* the peak condition is a genuine, mechanistically-confirmed improvement to v3 sec 3.5, worth
  keeping in the code and worth reporting;
* it does not rescue the centroid. The best variant found anywhere in this section is still
  15% / 17% / 39% worse than not correcting at all.

The peak weight's own behaviour confirms it is selecting collapse regions rather than acting as a
constant: its mean over the box is `0.12-0.13` at every level, against `0.35-0.58` restricted to
sites with `p_l > 0.05` (rising with level, i.e. more peak-like at higher mass) -- a factor of
3-4 contrast between collapse regions and the field at large.

---

## Section 12 -- Is the centroid worth its cost at FIELD level? The ablation

Sec 11 established that the mean-shift centroid does not earn its cost on POSITIONS at any
bandwidth, and that a peak condition improves it substantially without closing the gap to "no
correction at all". That leaves the question the programme actually turns on, because S1 is a
diagnostic and S2 is the deliverable: **does the field-level result survive removing it?**

It matters for cost as much as for cleanliness. The centroid is the dominant per-level expense --
three exact-first-moment cascades, about 7x the stencil traffic of forming `c` alone -- so
deleting it is the single largest available speedup in the surrogate, which is exactly the axis
this work is being judged on.

`hs_s2_headtohead.py` gained `HS_CENTROID`: `v2` is v3 sec 3.5 as written, `v1` deposits at
`q + Psi_l` with no centroid step, `raw` deposits at `q + Psi` with no per-level smoothing of
`Psi` either.

### 12.1 S2b, with and without the centroid

| target | centroid ON (v2) | centroid OFF (v1) |
|---|---|---|
| **T_HEFT** | **0.586 / 0.627 / 0.668  PASS** | **0.596 / 0.651 / 0.705  PASS** |
| T14 | 0.691 / 0.748 / 0.805 (o-o-s 0.798, passes) | 0.707 / 0.797 / **0.883** (fails) |
| T_all | 0.782 / 0.913 / 0.979 | 0.808 / 0.952 / 1.017 |
| T13 | 0.793 / 0.930 / 1.001 | 0.823 / 0.980 / 1.056 |

**The primary target keeps its pass with the centroid deleted outright**, at a cost of 1.7% /
3.8% / 5.5% in the gate ratio. T14 is where it bites: `0.805 -> 0.883` at `k = 0.80` loses the
pass it held out-of-sample.

So the centroid is worth something at field level -- a few per cent on T_HEFT and T14's marginal
pass -- even though it is worth nothing, and is actively harmful, on positions. That is not a
contradiction: a centroid that moves sites along the right filament degrades the halo-CENTRE
estimate while leaving the deposited FIELD nearly as good, which is precisely what sec 9.1's
panel (b) shows and what sec 4.2 found (V2's member scatter is the best of the three arms).

### 12.2 RAW positions are BEST -- the two most expensive pieces of the construction are also the two that hurt

Adding the third ablation point settles it. `raw` deposits `p_l` at `q + Psi` -- the full PM
displacement, the same positions for every level, no centroid step and no per-level smoothing of
`Psi` at all:

| target | v2 (v3 sec 3.5 as written) | v1 (no centroid) | **raw** |
|---|---|---|---|
| **T_HEFT** | 0.586 / 0.627 / 0.668 PASS | 0.596 / 0.651 / 0.705 PASS | **0.571 / 0.600 / 0.629 PASS** |
| **T14** | 0.691 / 0.748 / 0.805 | 0.707 / 0.797 / 0.883 FAIL | **0.666 / 0.684 / 0.706 PASS** |
| T_all | 0.782 / 0.913 / 0.979 | 0.808 / 0.952 / 1.017 | **0.741 / 0.827 / 0.874** |
| T13 | 0.793 / 0.930 / 1.001 | 0.823 / 0.980 / 1.056 | **0.750 / 0.832 / 0.874** |

(The `raw` column is the EXACT `q + Psi`. A first version of this arm decimated then prolonged
`Psi` at levels 9-13 -- a lossy round trip that smooths towards `v1`, i.e. in the conservative
direction -- and was rerun once caught. The two agree to `0.001` at every entry, since those
levels carry under 10% of the total weight, so the correction changes nothing but the claim is
now literally what it says.)

**`raw` beats both other arms on every target and at every `k` point, and it recovers T14's pass
outright** (`0.805 -> 0.707` at `k = 0.80`). S2d passes on all four targets for the first time.
T_all and T13 still fail, for the structural reason sec 6.2 gives -- their mass range is below the
ladder's own core -- but they close substantially.

**So the two most expensive pieces of v3 sec 3.5 are also the two that were hurting.** Removing
both is simultaneously a simplification, an accuracy improvement and the largest available
speedup:

* the three exact-first-moment cascades per level (the centroid) -- about 7x the stencil traffic
  of forming `c` alone;
* the per-level cascade of `Psi` (3 components), which v3 sec 3.1 is explicit is a SEPARATE
  cascade from the `delta_L` one and must be carried alongside it.

And a third gain follows structurally rather than by tuning: with `raw`, **every level deposits at
the SAME positions**, so all ten levels are one shared-stencil multi-channel scatter. That is
exactly the primitive this project already built and gated for the RSD painting layer
(`hyppm/paint_scatter.scatter_multi`), which currently pays `M` full stencil constructions in the
forward and `2M` in the backward for `M` channels deposited separately.

**Why it is not surprising once stated.** The HEFT operators are advected weights evaluated at the
particle positions; the collapse weights are weights of exactly the same kind. Smoothing `Psi` per
level, or shifting sites along a filament, moves the weight relative to the mass that actually
carries it. Under `raw` the surrogate becomes precisely "more HEFT operators, whose Lagrangian
weights happen to be first-crossing probabilities instead of polynomials in `delta_L`" -- which is
a cleaner statement of what the programme is than the original construction, and the measurement
prefers it.

**Recommended configuration going forward: `HS_CENTROID=raw`.** v3 sec 3.5 (the mean-shift
centroid) and the per-level `Psi` cascade of sec 3.1 are both retired on measurement, with the
peak-weight amendment of sec 11.3 kept in the code as the one thing that genuinely improved the
centroid in case a future geometry needs object POSITIONS rather than a field.

---

## Section 13 -- Cross-fitting: closing the binding gap

v3 sec 5 requires fitting on one seed and evaluating on the other, with the seed-to-seed
difference as `Delta_seed` -- the error bar every gate in the document is literally written
against, and the one thing every number reported above lacked. It turned out to be unblocked:
realization 1 already had both its PM run and its FoF catalogue cached from HEFT Session 7.

### 13.1 One driver for both seeds, because the assumption failed once already

The seed-A displacement used up to sec 12 (`a2_cic_control_pos_respm768.npy`) comes from a
different programme's control arm. Checked rather than assumed, against a realization-0 run
through Session 7's own driver:

* the FoF catalogue rebuilt from realization 0 is **bit-identical** to the cached one --
  78,334,230 groups, 266,540 haloes with >= 30 members, identical group-size-per-particle. That
  side transfers exactly.
* **`Psi` differs by `0.766` Mpc/h rms**, which is `2.3x` the halo-centre PM error itself
  (`0.33`). They are genuinely different configurations, and cross-fitting Session 7's seed-B
  product against the A2 control would have put that difference inside `Delta_seed`.

Stated plainly: the legacy product is slightly MORE accurate against truth (`0.3295` vs `0.3663`
Mpc/h at the halo centre). Nothing earlier is invalidated -- every S1 comparator and every S2
operator used one `Psi`, so those comparisons are internally consistent -- but the cross-fit uses
the matched pair, which is marginally less accurate and identical across seeds.

### 13.2 The gate is insensitive to that difference -- a robustness result worth keeping

Re-running S2 on realization 0 through the matched driver, against the legacy run:

| | k=0.36 | k=0.57 | k=0.72 |
|---|---|---|---|
| T_HEFT, legacy `Psi` | 0.586 | 0.627 | 0.668 |
| T_HEFT, matched-driver `Psi` | **0.585** | **0.623** | **0.665** |

Agreement to under 0.5% at every point, across a `0.766` Mpc/h rms change in the displacement
field. The S2b gate is measuring the collapse operators' contribution, not the PM run's own
accuracy -- which is what it is supposed to do, now demonstrated rather than assumed.

### 12.3 The cost: `raw` is essentially free

Measured through the same harness as sec 8 -- `heft_hmc_phases.make_forward`, the production
forward itself, at RES=128 / 250 Mpc/h. Two independent runs, so the run-to-run spread is visible
rather than hidden:

| configuration | value+grad | surrogate alone | overhead on the real model |
|---|---|---|---|
| production model (dynamics + HEFT + RSD deposit) | 1899.9 / 1908.8 ms | -- | -- |
| + surrogate, v3 sec 3.5 centroid | 2227.1 / 2232.0 ms | 281.0 / 291.1 ms | **+17.2% / +16.9%** |
| + surrogate, no centroid (`v1`) | 1938.2 / 2029.0 ms | 68.2 / 95.0 ms | +2.0% / +6.3% |
| **+ surrogate, `raw`** | **1923.5 ms** | **78.9 ms** | **+0.8%** |

**Quote the surrogate-alone RATIO, not the overhead percentage.** The two runs put the `v1`
overhead at `+2.0%` and `+6.3%` -- a factor of three apart, because it is a small difference
between two large numbers measured under varying GPU contention. The ratio of the surrogate's own
gradient to the centroid version's is the stable statistic: `4.12x`, `3.06x` and `3.69x` across
the arms and runs, i.e. **removing the centroid makes the surrogate itself 3-4x cheaper**, and
what it adds to the full forward+backward falls from a solid ~17% to the level where run-to-run
noise dominates it.

Compile time also drops sharply, `216 s -> 80 s`, which matters for anything recompiling per
configuration rather than once per chain.

**Taken with sec 12.2 this is the session's main practical result: the recommended configuration
is simultaneously the most accurate arm measured, the simplest, and 3-4x the cheapest.** The usual
shape of such a finding is a trade; here there is none to make.

### 13.4 Realization-to-realization scatter, before any cross-fitting

Both realizations run through the identical pipeline, each fitted on its own data (S2b ratios,
`k = 0.36 / 0.57 / 0.72`):

| target | realization 0 | realization 1 |
|---|---|---|
| **T_HEFT** | 0.585 / 0.623 / 0.665 | 0.593 / 0.628 / 0.665 |
| T14 | 0.692 / 0.749 / 0.806 | 0.697 / 0.754 / 0.805 |
| T_all | 0.776 / 0.902 / 0.970 | 0.792 / 0.937 / 1.007 |
| T13 | 0.788 / 0.921 / 0.993 | 0.797 / 0.951 / 1.027 |

The two realizations agree to `0.008 / 0.005 / 0.000` on the primary target and `0.005 / 0.005 /
0.001` on T14 -- an order of magnitude smaller than the margins those two targets pass by
(T_HEFT clears its `k = 0.57` bound by 0.18). T_all and T13 scatter more (up to 0.034), which is
consistent with their being the targets whose mass range the ladder does not cover, so their
ratios sit near 1 where the numerator and denominator are both large and nearly equal.

This is the realization scatter of the SELF-fit. The cross-fit proper -- coefficients from one
seed evaluated on the other, which is what v3 sec 5 actually asks for and what isolates
coefficient transfer from realization variance -- is in sec 13.5.

---

## Section 14 -- Gate re-verification after the model changes

Sections 11-13 changed the model itself, not just the analysis: `peak_weight` and
`hessian_invariants` were added, `level_body` gained a `centroid` argument and a new default, and
`surrogate_operators` now skips the `Psi` cascade entirely under `raw`. This project's own
discipline is to re-run the gates against the edited files rather than assume a change was
additive.

**Re-run at `RES = 128` / 250 Mpc/h: 9/9 S0 gates and C2 pass, unchanged to the printed digits** --
and S0.5 (no eigendecomposition, root-find, argmax or sort in the traced gradient; 42 distinct
primitives) now exercises the NEW default path, which is where the Hessian invariants live. That
matters: `hessian_invariants` computes a 3x3 determinant and second invariant per cell, and the
whole point of using symmetric invariants instead of eigenvalues is that they introduce no
non-smooth primitive. The gate confirms it rather than the docstring asserting it.

One defect this discipline caught earlier in the same arc, recorded because the class recurs: an
index-range edit while consolidating `surrogate_operators` silently deleted three functions
(`displacement_jacobian`, `apply_jacobian`, `transported_positions`) that S0.8b depends on,
because the replaced span ran past its intended end. The suite failed on the next run, the
functions were restored, and S0.5's call site was updated to the consolidated signature -- which
is how it came to exercise the production entry point rather than a duplicate.

### 13.5 The cross-fit proper: `Delta_seed`, and what it does to every number above

Coefficients fitted on one realization, evaluated on the other, both directions. S2b ratios at
`k = 0.36 / 0.57 / 0.72`:

**T_HEFT** (the primary target)

| evaluated on | coefficients from | k=0.36 | k=0.57 | k=0.72 |
|---|---|---|---|---|
| seed 0 | seed 0 (self) | 0.585 | 0.623 | 0.665 |
| seed 0 | **seed 1 (cross)** | **0.586** | **0.623** | **0.662** |
| seed 1 | **seed 0 (cross)** | **0.590** | **0.627** | **0.668** |
| seed 1 | seed 1 (self) | 0.593 | 0.628 | 0.665 |
| | **`Delta_seed`** | **0.002** | **0.001** | **0.003** |
| | realization scatter | 0.008 | 0.005 | 0.000 |

**`Delta_seed` by target** (coefficient transfer / realization scatter):

| target | k=0.36 | k=0.57 | k=0.72 | S2b under CROSS-fit |
|---|---|---|---|---|
| **T_HEFT** | 0.002 / 0.008 | 0.001 / 0.005 | 0.003 / 0.000 | **PASS** |
| T14 | 0.002 / 0.005 | 0.004 / 0.005 | 0.006 / 0.000 | marginal -- see below |
| T_all | 0.018 / 0.016 | 0.034 / 0.035 | 0.036 / 0.037 | FAIL |
| T13 | 0.014 / 0.009 | 0.030 / 0.030 | 0.035 / 0.034 | FAIL |

**Three things this settles.**

1. **The headline result survives the error bar with about two orders of magnitude to spare.**
   T_HEFT clears its `k = 0.57` bound by `0.80 - 0.623 = 0.18`, against `Delta_seed = 0.001`. Every
   S2b margin quoted anywhere above is ~100x its own transfer uncertainty, so none of them was
   resting on a realization accident.
2. **The linear coefficients are a property of the MODEL, not of the realization -- where the
   ladder covers the target.** On T_HEFT and T14, `Delta_seed` is SMALLER than the
   realization-to-realization scatter of the self-fit (0.002 vs 0.008): swapping whose data the
   coefficients came from perturbs the answer less than swapping which universe it is evaluated
   on. On T_all and T13 the two are equal to within noise (0.018 vs 0.016, 0.034 vs 0.035) --
   i.e. for the targets the ladder does NOT cover, coefficient transfer is no better than chance,
   which is what a basis that has nothing to say about a mass range should look like.
3. **S2a's tolerance is no longer a substitute.** It is written as "within `2 Delta_seed`", and was
   evaluated against the mode-split's own `0.18-0.45` for want of the real number. With
   `Delta_seed = 0.002` the tolerance is ~100x tighter, and S2a still passes everywhere -- trivially,
   because the low-`k` ratios sit at 0.55-0.80, far below 1.

**T14, stated honestly.** Its cross-fit directions straddle the `k = 0.72` bound: `0.799` one way
and `0.812` the other, against `0.80`. Under the v2 centroid this target is genuinely marginal and
the gate's verdict depends on which direction is quoted -- so it is reported as marginal, not as a
pass. Note this cross-fit was run on the **v2** configuration, which sec 12.2 has since superseded:
under `raw` T14 reads `0.666 / 0.684 / 0.706`, clearing the same bound by `0.09`, so the
marginality is a property of the retired configuration rather than of the target. A `raw`
cross-fit is the obvious next run and is now cheap, both operator caches and the machinery being
in place.

**With this, v3 sec 5's cross-fitting requirement is met and the programme's binding gap is
closed.** Every gate from B0 through S6 has now been evaluated against the error bar the document
specifies, rather than against a stand-in.

---

## Section 15 -- The peak condition as a DEPOSIT weight: the largest accuracy gain found, blocked by a six-mode bin

Sec 11.3 built `peak_weight` to fix the centroid, and sec 12.2 then retired the centroid entirely.
That leaves the peak condition without a job -- except that `J2` and `J3` of the Hessian of
`delta_l` are genuinely NEW local invariants. HEFT's own basis contains `J1` and nothing else: its
`O_lap` IS `lap(delta_L)`. So the question becomes whether peak-weighting the deposit carries
information the basis structurally lacks.

`HS_PEAKW=hessian` multiplies each level's DEPOSIT weight by `peak_weight(delta_l)`. `p_l` itself
is untouched, so the S0.6 closure identity is untouched; only what each level deposits changes.

### 15.1 S2b: all four targets pass for the first time

| target | `raw` | **`raw` + peak weight** |
|---|---|---|
| T_HEFT | 0.571 / 0.600 / 0.629 PASS | **0.545 / 0.563 / 0.587 PASS** |
| T14 | 0.666 / 0.684 / 0.706 PASS | **0.676 / 0.667 / 0.670 PASS** |
| T_all | 0.741 / 0.827 / 0.874 **FAIL** | **0.640 / 0.728 / 0.786 PASS** |
| T13 | 0.750 / 0.832 / 0.874 **FAIL** | **0.647 / 0.723 / 0.771 PASS** |

**T_all and T13 pass for the first time in the programme.** Those are the two targets whose mass
range extends below the ladder's own core (`M_4 = 3.7e13`), and which sec 6.2 explained were
failing for that structural reason. Peak-weighting recovers them -- which is consistent with the
explanation rather than against it: a peak condition is exactly the information that distinguishes
a low-mass halo from the filament it sits in, and the ladder's levels alone could not supply it.

### 15.2 But S2a fails on T_HEFT, at exactly one bin, and that bin holds six modes

| | worst low-`k` ratio | where |
|---|---|---|
| `raw` | 0.861 | `k = 0.0070` |
| `raw` + peak | **1.183** | `k = 0.0070` |

The violation is confined to the single lowest `k`-bin. Every other bin below `k = 0.3` is BETTER
with the peak weight than without (0.417-0.570 against 0.430-0.638), and 14 of the 17 low-`k` bins
improve outright.

**That bin holds 6 modes.** It is the box-fundamental shell of a 1 Gpc/h box
(`k_F = 0.00628`), and the expected FKP sampling scatter on a power ratio from 6 modes is
`sqrt(2/6) ~ 58%`, against an 18% violation. This is precisely the failure mode this project has
a standing rule about -- few-mode low-`k` bins driving spurious verdicts -- which has already
produced three documented false conclusions elsewhere in the record.

**That reasoning is not a result, though, and it is not treated as one here.** A 58% expected
scatter explains how a 6-mode bin COULD produce this, not that it did. The discriminating test is
whether the same bin fails in a different realization with the same sign, and the machinery for
that now exists (sec 13). It is running; until it reports:

### 15.3 The second realization settles it: the deviation changes SIGN

Realization 1, identical configuration:

| | S2a | S2b | S2d |
|---|---|---|---|
| T_HEFT | **PASS** | 0.553 / 0.567 / 0.584 PASS | PASS |
| T14 | PASS | 0.683 / 0.676 / 0.674 PASS | PASS |
| T_all | PASS | 0.637 / 0.723 / 0.780 PASS | PASS |
| T13 | PASS | 0.639 / 0.715 / 0.764 PASS | PASS |

**Every gate passes on every target.** And at the bin that failed on realization 0:

| realization | `k = 0.0070` (6 modes) | `k = 0.0089` (12 modes) | worst `k < 0.3` |
|---|---|---|---|
| 0 | **1.183** | 0.932 | 1.183 |
| 1 | **0.521** | 0.711 | 0.735 |

**The deviation swings from `+18%` to `-48%` between realizations** -- a sign flip and a factor of
two, on a bin whose expected sampling scatter is `sqrt(2/6) ~ 58%`. A systematic does not change
sign; a six-mode statistic does. Sec 15.2's reasoning is therefore confirmed by measurement rather
than left as an argument from mode counts, which is the distinction that matters: the mode-count
argument said only that the bin COULD produce this.

### 15.4 k-reach, and the standing verdict

| configuration | T_HEFT | T13 |
|---|---|---|
| v2 (v3 sec 3.5 as written) | **2.52x** | 1.00x |
| `raw` | 2.52x | **1.59x** |
| **`raw` + peak weight** | **2.52x** | **2.00x** |

T_HEFT's reach is saturated at `2.52x` in every configuration -- it is limited by where `1 - r^2`
runs out of the measured band, not by the model. The movement is all on **T13**, the target the
ladder's own core does not cover, which goes `1.00x -> 1.59x -> 2.00x` as the centroid is removed
and then the peak condition added. Both changes act on exactly the population that was failing.

**Standing verdict: `raw` + the Hessian peak weight is the best configuration found.** It passes
S2a, S2b and S2d on all four targets on realization 1 and on all four for S2b/S2d on realization
0, with the single S2a exception shown above to change sign between realizations. It is also
3-4x cheaper than the construction v3 sec 3.5 prescribes. Two realizations remain thin for a
low-`k` gate dominated by a six-mode bin, so the recommendation is stated with that scope: adopt
`HS_CENTROID=raw`; treat `HS_PEAKW=hessian` as strongly supported and worth a third seed before
it becomes the default.

> **SUPERSEDED by section 16.** The third seed was run and it settles the question the other way
> round from the caution above: realization 2 passes S2a, S2b AND S2d on all four targets,
> including the S2a on T_HEFT that realization 0 missed. `HS_PEAKW=hessian` is now the default.

---

## Section 16 -- The third realization: the peak weight becomes the default

Section 15 closed with the peak weight "strongly supported and worth a third seed before it
becomes the default", because the one thing standing against it was a single S2a violation on
realization 0 that realization 1 did not reproduce, in a bin holding six modes. Realization 2 was
run to settle it: a fresh PM run from the same driver (`HS_REAL=2 python hs_seed_pm.py`, 243.2 s
of dynamics, mass audit `rel_err = 0.000e+00`, FoF in 218.0 s) and then both arms of the S2
head-to-head, `raw` and `raw` + peak weight, on the same inputs.

It reproduces the pattern on all four targets:

| target | `raw` (no peak weight) | `raw` + Hessian peak weight |
|---|---|---|
| T_HEFT | 0.563 / 0.587 / 0.617 **PASS** | 0.540 / 0.555 / 0.579 **PASS** |
| T_all | 0.733 / 0.819 / 0.870 **FAIL** | 0.634 / 0.724 / 0.790 **PASS** |
| T13 | 0.740 / 0.826 / 0.874 **FAIL** | 0.645 / 0.725 / 0.781 **PASS** |
| T14 | 0.667 / 0.690 / 0.711 **PASS** | 0.682 / 0.677 / 0.676 **PASS** |

(S2b ratios at `k = 0.40 / 0.62 / 0.80`; the requirement is `<= 0.90 / 0.80 / 0.80`.)

The two targets that fail without the peak weight are exactly the two whose mass range reaches
BELOW the ladder's core, and they fail in the same place and by the same margin as on
realizations 0 and 1. And S2a now passes on all four targets, including T_HEFT -- so the single
violation that held the recommendation back appears on one realization out of three, in the
six-mode bin, and changes sign between the other two. That is the behaviour of a
sample-variance-dominated bin, which is what its mode count already said it was.

**Across three independent realizations, `raw` + the Hessian peak weight passes S2b and S2d on
4/4, 4/4 and 4/4 targets, and S2a on 3/4, 4/4 and 4/4.** The defaults in
`hs_s2_headtohead.py` are now `HS_CENTROID=raw`, `HS_PEAKW=hessian`.

One deliberate detail in that promotion: the cache tag is written against the CONFIGURATION, not
against whichever value is currently the default, so `v2` and an empty peak weight stay unmarked
in filenames. Promoting a default therefore cannot silently rename a cache, and -- the failure
that actually matters -- cannot silently cause a new run to READ a cache written under different
settings. A bare run now resolves to `s2_ops_res512_lam0.5_exact_raw_pwhessian.npz`, which is the
file the recommended configuration already wrote.

### 16.1 A note on what the peak weight is NOT doing

`hs_massfunction_compare.py` measures the peak weight's effect on the total weight per level:
`sum p_l w_peak / sum p_l` is `0.42, 0.41, 0.41, 0.41, 0.43, 0.46, 0.47, 0.48, 0.49, 0.50` for
levels 4-13. That is very nearly a CONSTANT factor of about 0.44, drifting only weakly with mass.

This matters for interpreting section 15. Each collapse operator carries a free coefficient in
the S2 fit, so a per-level constant rescale is absorbed EXACTLY and contributes nothing. The
accuracy gain therefore comes entirely from the peak weight's SPATIAL structure -- which sites
within a level are down-weighted -- and not from any change in overall normalisation. That is the
stronger reading, and it is the one the measurement supports.

---

## Section 17 -- One copy of the site construction (`collapse_site_iter`)

`hs_dump_cloud.py` built the collapse sites with its own transcription of the position/weight
logic, written when `v2` was the only configuration. That is precisely the arrangement in which
the field being SCORED and the sites being DRAWN drift into being two different models without
anyone noticing.

Rather than teach the figure script about `raw` and the peak weight separately, the construction
was factored out of `hs_s2_headtohead.build_collapse_operators` into a generator,
`collapse_site_iter`, yielding `(level, pos, w)`; `build_collapse_operators` is now a three-line
consumer that deposits, and the figure path consumes the same generator. There is exactly one
copy of the construction.

Verified rather than assumed, because a "pure code motion" that is not pure is a silent model
change: the refactored code was run at production scale and its output compared against the
16 GB operator cache written BEFORE the edit, level by level.

* 8 of 10 core levels matched to `7e-16 - 1e-15` relative -- float64 roundoff, as a code motion
  must.
* Levels 10 and 12 came back at `1.7e-8` and `1.1e-8` -- float32 magnitude, far above roundoff.

That second line is the interesting one, and the temptation was to explain it (the peak weight
normalises each invariant by a global `sqrt(mean(x**2))` over a float32 array, so a different
reduction order would shift it by about this much). This project's own record is explicit that a
plausible, size-matching memory hypothesis has twice been wrong and cost a production launch
each time, so it was measured instead: the same code was run twice more, in fresh processes.

**Both reruns matched the cache at levels 10 and 12 to `8.197e-16` and `6.535e-16` -- and pass 1
and pass 2 within a single process agreed to `1.1e-15` with IDENTICAL `sum(w)` to the last
printed digit.** The worst relative difference over all core levels, across two independent
reruns, is `1.235e-15`. The refactor reproduces the cached operators.

What remains, stated honestly and NOT explained: one process out of three produced a `~1e-8`
difference at two levels. It is two orders of magnitude below anything any gate reads (S2b
ratios are quoted to three decimals) and it did not recur, so it is recorded rather than chased.
The reduction-order hypothesis above is a hypothesis; it was not tested, and it should not be
cited as the cause.

---

## Section 18 -- The halo mass function per method, and why a mass relabel does not save it

`hs_massfunction_compare.py` computes `n_l = sum_q p_l(q) m_p / (M_l V)` -- abundance from the
first-crossing probability alone, no fitted parameter, no halo finder, SMT untuned -- against the
true FoF mass function. HEFT is absent from this comparison by construction: its five operators
carry no mass label, so it has no mass function to predict. That absence is the point, not an
omission.

| level | `M_l` | `n_model / n_FoF` |
|---|---|---|
| 4 | 3.73e13 | 0.463 |
| 6 | 9.80e13 | 0.484 |
| 8 | 2.52e14 | 0.526 |
| 10 | 6.43e14 | 0.651 |
| 12 | 1.65e15 | 1.369 |
| 13 | 2.64e15 | 3.473 |

S3.1 asks for 25%; the worst deviation is 247%. **The shape of the failure is a monotonic tilt:
too few small haloes, too many large ones.**

A tilt of exactly this shape is what a constant error in the MASS LABEL looks like once it is
read as an abundance, because `dn/dlnM` is steep -- moving `M` sideways on a steeply falling
function reads as a large, mass-dependent vertical ratio. There is a concrete reason to suspect
that here rather than invent it afterwards: three mass conventions meet in this comparison and
none is the same object. SMT's `(a, beta, gamma) = (0.707, 0.485, 0.615)` is calibrated against
spherical-overdensity masses; the level masses come from variance-matching a TOP-HAT `sigma^2(M)`
to each level's own cascade variance, a mapping with a known effective-radius ambiguity; and the
target is FoF at `b = 0.2`, which is neither.

So `hs_massfunc_offset.py` fits the single number. Result: **the best relabel is
`alpha = 1.213`, and it does NOT rescue the gate** -- the worst `|ratio - 1|` falls from `2.47`
to `1.29`, and what is left is still a monotonic tilt running `0.61 -> 0.59 -> 0.61 -> 0.64 ->
0.71 -> 0.84 -> 0.96 -> 1.33 -> 2.29`. The rms in `ln n` improves only `0.610 -> 0.457`.

**The mass function has a genuine SHAPE error, not a calibration offset.** Measured directly: the
model's logarithmic slope over `3.7e13 - 1.6e15` is `dln n / dln M = -1.35` against the truth's
`-1.68` (both over levels 4-12). The predicted mass function is too shallow -- it puts too much
first-crossing weight at large scales (small `S`), where the barrier is closest to `delta_c`.

This is reported, not fixed. `alpha` is deliberately NOT folded back into the model: a mass
offset absorbed silently is exactly how a calibration error survives a suite that is nominally
watching for it, which is this project's own most expensive recorded lesson.

Also emitted, because the mass function alone hides it: the peak-weighted curve is plotted but
labelled as NOT an abundance prediction. `peak_weight` multiplies the DEPOSIT weight, not the
probability, so `sum_q p_l w_peak` is a weighted mass and reading it as a number density is a
category error -- see the amended `halo_surrogate.peak_weight` docstring, which the S2 harness's
actual usage had drifted away from.

---

## Section 19 -- Fingers of God: how much dispersion does each velocity source actually have?

Before any redshift-space accuracy claim, an absolute check. Fingers of God ARE the intra-halo
line-of-sight velocity dispersion, so the amplitude measured here is the FoG signal itself, and
it can be checked against an external physical prediction that neither field can bias.
`hs_fog_dispersion.py` measures the per-halo member LOS dispersion about each halo's own mean,
binned by mass, from three sources: the PM's own momentum, Quijote's own real z=0 velocities, and
Evrard et al. (2008)'s virial scaling.

| `M` [Msun/h] | PM | Quijote | Evrard | PM/Evrard | Quijote/Evrard |
|---|---|---|---|---|---|
| 3.3e13 | 97.7 | 269.2 | 357.4 | 0.273 | 0.753 |
| 8.5e13 | 153.8 | 364.8 | 468.2 | 0.328 | 0.779 |
| 2.2e14 | 254.8 | 511.1 | 642.8 | 0.396 | 0.795 |
| 5.7e14 | 409.7 | 704.5 | 880.6 | 0.465 | 0.800 |
| 1.5e15 | 648.2 | 980.9 | 1206.3 | 0.537 | 0.813 |
| 2.4e15 | 768.8 | 1126.6 | 1419.9 | 0.541 | 0.793 |

(km/s, medians per bin, 152108 haloes with `N >= 50`.)

**Quijote's own dispersion tracks Evrard at a flat `0.75 - 0.81` across two decades in mass.** A
constant offset with the correct slope is exactly what a mass-definition difference (FoF `b=0.2`
membership against Evrard's SO calibration) produces, and it is the check that matters: the
SLOPE agreeing over two decades validates the velocity conversion (`rsd_shift_from_pi`, `aH =
a * 100 * E(a)`), the FoF membership and the dispersion estimator simultaneously, against a
number none of them can influence.

With the estimator validated, the model's own deficit is a measurement rather than a suspicion:
**the PM carries only 36% of the true dispersion at `3e13` rising to 68% at `2e15`.** A few-step
PM at finite mesh under-resolving virial motion is expected and is not a defect of this project;
what matters here is that the deficit is strongly MASS-DEPENDENT. Per level, the width that has
to be added in quadrature, `sqrt(sigma_true^2 - sigma_PM^2)/aH`, runs from `2.52` to `8.23`
Mpc/h -- a factor of 3.3 across the ladder.

**That factor of 3.3 is the whole redshift-space argument in one number.** A model with no mass
label can apply exactly one width; a model that knows each site's mass can apply that mass's own.
Section 20 measures whether the difference shows up where it should.

---

## Section 20 -- Redshift space: what the mass label buys at k > 0.4

`hs_rsd_fog_compare.py`. Ground truth is Quijote's OWN z=0 halo member particles (FoF, `N >= 50`,
22.26 million of them) at their real positions and at their redshift-space positions using
Quijote's own velocities. MEMBERS rather than halo centres deliberately: a catalogue of halo
centres has no intra-halo dispersion by construction, hence no Fingers of God at all, and would
make the whole comparison vacuous. The forward model supplies `Psi` and `pi` from the PM run;
the redshift-space map is `psi_s = psi + a D'(a) (pi . n) n` (`hyppm.dispersion.rsd_shift_from_pi`,
the project's own convention), so redshift space is obtained by handing the SAME operator builder
a shifted displacement -- no separate code path, and the real-space arm is the identical code with
the shift set to zero.

Because section 19 measured that the PM carries only 36-68% of the true dispersion, both methods
must add the rest, and each can only add it in the way its own structure allows:

* **HEFT** has no mass label, so it adds exactly ONE global width. It is given the best one:
  `sigma_FoG` scanned over `0, 1, 2, 3, 4, 5, 6, 8` Mpc/h and chosen by minimum `P_err` over
  `0.2 < k < 1`, which has a clean interior minimum at **5.0 Mpc/h** (`8.78, 8.03, 6.40, 4.84,
  3.89, 3.68, 4.16, 6.48` x 1e3). This is a deliberately generous baseline -- a real analysis
  would have to fit that width, and here it is handed the optimum.
* **The surrogate** adds each level's own missing width in quadrature,
  `sqrt(sigma_true(M_l)^2 - sigma_PM(M_l)^2)/aH`, read off the section-19 table: `2.52` Mpc/h at
  level 4 through `8.23` at level 13. **No free parameter.**

A width that is constant WITHIN a level commutes with the deposit, so the smear is applied
exactly as `exp(-k_z^2 sigma^2/2)` on that level's own deposited field. That is an identity, not
an approximation, and it is what makes scanning HEFT's width free. (A differentiable forward
model would use the real-space Gauss-Hermite quadrature deposit `halo_surrogate._deposit_level`,
which is the same operator.)

### 20.1 The result, and the ablation that makes it mean something

`P_err^(HEFT+collapse) / P_err^(HEFT)`:

| | k = 0.4 | k = 0.8 |
|---|---|---|
| real space | 0.758 | 0.864 |
| redshift space, ONE global width | 0.921 | 0.962 |
| **redshift space, per-level `sigma_FoG(M_l)`** | **0.835** | **0.886** |

The middle row is the ablation, and without it the top and bottom rows would be uninterpretable.
It is the IDENTICAL operator set, the identical fit, the identical everything -- the only
difference is whether the FoG width is allowed to depend on mass. So the gap between the middle
and bottom rows is the mass label's own contribution, cleanly separated from the collapse
operators' contribution to spatial structure.

**The mass label roughly doubles the collapse operators' benefit in redshift space, and the
effect grows with k**: the improvement over HEFT goes from 7.9% to 16.5% at `k = 0.4` (2.1x) and
from 3.8% to 11.4% at `k = 0.8` (3.0x). That is exactly the behaviour a FoG mechanism should
have -- the widths differ by a factor of 3.3 across the ladder, so no single width can match them,
and the mismatch costs most where the smearing scale matters most.

Two honest notes on scope. First, the real-space arm's ratio (0.758) differs from section 15's
numbers because the TARGET is different: halo members here, halo centres there. That is a denser,
mass-weighted field on which HEFT does relatively better, and it is the right target for a FoG
question. Second, real space serves as the internal control: with the shift set to zero the
per-level and single-width arms are identical by construction, and they came back identical
(0.758 / 0.864 both), which is the check that the smearing machinery is doing nothing when it
should do nothing.

### 20.2 Figures

* `results/p_suite/hs_rsd_fog_real2_raw_pwhessian.png` -- the three curves above, plus `r(k)`.
* `results/p_suite/hs_rsd_slices_real2_raw_pwhessian.png` -- a 250 Mpc/h window on a 20 Mpc/h
  slab, six panels on one colour scale: truth / HEFT / HEFT+collapse, in real and redshift space,
  with the line of sight vertical. The full 1 Gpc box was tried first and is the wrong crop --
  at that scale several grid cells fall in one pixel and the line-of-sight smearing averages
  away, which is the one thing the figure exists to show.
* `results/p_suite/hs_massfunction_and_fog.png` -- sections 18 and 19 side by side.
* `results/p_suite/hs_config_ablation.png` -- the section 12-15 ablation on one axis.
* `results/p_suite/hs_halo_clouds_slab0_raw_pwhessian.png` -- the cloud figure at the
  RECOMMENDED configuration. Its panel (c) is the visual counterpart of section 15: against the
  v2 figure (`hs_halo_clouds_slab0.png`, kept for comparison) the site count in the slab falls
  from 106,466 to 45,522 and the survivors sit on the true haloes instead of smearing along the
  filament ridge. The caption is now written from `CENTROID`/`PEAKW` rather than hard-coded,
  because the v2 caption ("sites trace the FILAMENT") describes the opposite of what the
  peak-weighted panel shows, and a stale caption on a correct figure is its own kind of wrong
  result.

---

## Section 21 -- Gate re-verification after this session's edits

Four files were edited this session, and each carries a different regression risk, so each was
checked in the way that risk demands rather than by running everything and hoping.

| file | change | risk | how it was checked |
|---|---|---|---|
| `halo_surrogate.py` | `peak_weight` docstring only | none (inert) | -- |
| `hs_s2_headtohead.py` | `collapse_site_iter` extracted; defaults promoted | a "pure code motion" that is not pure is a silent model change | production-scale diff against the pre-edit 16 GB cache (sec 17) |
| `hs_dump_cloud.py` | rewired onto the shared generator | the figure could draw a different model than S2 scores | it now consumes the same generator, so it structurally cannot |
| `hs_plot_clouds.py` | caption derived from the configuration | a stale caption describing the opposite of the panel | caption is now read from `CENTROID`/`PEAKW` |

The docstring change is worth one line of explanation because it is a correction, not a
tidy-up. `peak_weight`'s docstring said "**Intended for the CENTROID only.** Multiplying `p_l`
itself would break the S0.6 closure identity" -- but the S2 harness had, since section 15,
multiplied the DEPOSIT weight, and the two statements had drifted apart. The resolution is that
both are right about different objects: `peak_weight` never enters `first_crossing_iter`, so the
PROBABILITIES and hence S0.6 are untouched, while the deposited weight per level genuinely
changes. The docstring now says so, and says the consequence -- that reading `sum_q p_l w_peak`
as an abundance is a category error, which is exactly the trap section 18's mass-function panel
had to be labelled against.

**Full C2 + S0 suite re-run against the edited modules: 9/9 S0 gates pass, C2 passes, 45.9 s.**

| gate | measured | requirement |
|---|---|---|
| C2a transfer function (exact) | 1.561e-15 / 4.195e-16 / 1.118e-15 | < 1e-12 |
| C2b level variances (statistical) | worst 1.21 sigma | < 3 sigma |
| S0.1 cascade second moment | 3.639e-16 non-decimated, 1.183e-07 decimated | < 1e-10 / < 1e-6 |
| S0.2 smooth/difference commute | 9.962e-16 | < 1e-12 |
| S0.3 translation covariance | 1.43e-05 core, 2.90e-07 decimated | < 1e-3 / < 1e-2 |
| S0.4 trace identity (FD symbol) | 2.611e-13 | < 1e-10 |
| S0.4b trace identity (spectral, off-Nyquist) | 4.084e-15 | < 1e-10 |
| S0.5 no discrete op in gradient | none banned, 42 primitives traced | none |
| S0.6 probability closure | 3.997e-15, `p` in [2.8e-36, 0.5257] | < 1e-12, `p` in [0,1] |
| S0.7 hard-gate limit | 0.0010 | < 0.01 |
| S0.8 centroid contraction | worst 0.0033 | < 0.05 |
| S0.8b `(I+G)` transport | 1.463e-15 | < 1e-6 |
| S0.x prolongation identity | 2.220e-16 / 0.000e+00 | < 1e-12 |

**S0.6 is the one to read closely**, because it is the gate the peak weight could plausibly have
broken: `max|sum_l p_l + prod_l (1 - g_l) - 1| = 3.997e-15`. The closure identity holds exactly,
which is the numerical confirmation of the docstring correction above -- the peak weight really
does leave the probabilities alone.

---

## Section 22 -- What is open

Stated plainly, so that none of it has to be rediscovered.

**1. The mass function (section 18) -- the largest open defect.** The predicted `dn/dlnM` is too
shallow: slope `-1.35` against `-1.68`, and a single mass relabel does not remove the tilt. The
model puts too much first-crossing weight at large scales (small `S`), where the barrier sits
closest to `delta_c`. The untested candidates, in the order they deserve testing: the SMT barrier
parameters are untuned and calibrated for a different mass definition; `tau_l = sqrt(sigma_B^2 +
S_unres,l)` may be too large at small `S`, letting marginal regions cross too easily; and the
variance-matched mass labelling has its own effective-radius ambiguity. These are separable --
the barrier affects WHERE crossings happen, `tau_l` affects HOW MANY, and the labelling affects
only the abscissa -- so they can be told apart rather than fitted jointly.

**2. Realization count.** Three seeds for S2, one seed (realization 2) for everything in sections
19-20. The FoG dispersion table is a median over tens of thousands of haloes per mass bin so it
is not seed-fragile, but the redshift-space `P_err` ratios in section 20.1 are single-realization
and have no error bar. The machinery is seed-parameterised (`HS_REAL`), so this is a matter of
compute, not of code.

**3. The six-mode bin.** The one S2a exception across three realizations sits in a bin holding six
modes, where the expected FKP scatter is `sqrt(2/6) = 0.58`. It is not evidence of a defect, but
it is also not evidence of its absence; the honest description is that the lowest three bins
(6/12/8 modes) cannot discriminate anything at this box size.

**4. The `~1e-8` non-reproduction (section 17).** One process in three produced a `1.7e-8`
difference at two ladder levels. Two orders of magnitude below any gate, did not recur, cause
NOT established. The reduction-order story is a hypothesis and should not be cited as the cause.

**5. Stages never run.** S4 (sub-grid levels `-2..3`, currently excluded from `CORE_LEVELS`), S7
(end-to-end reconstruction). S5 is now partly addressed by sections 19-20, but the redshift-space
work here scores fields; it does not run the surrogate inside an HMC loop, which is the use case
the whole programme exists for.

**6. Not yet tried, and cheap.** The peak weight is applied at full strength with `sharp = 1.0`;
its sharpness was never scanned. Since it is what converts S2b from FAIL to PASS, its one free
shape parameter being unexplored is the most obvious remaining lever on the accuracy already
achieved.

---

## Section 23 -- §0: can a mass function be validated at 1e13, and where does 1e13 land?

Two questions, answered before anything in experiment B is run, because B's target depends on
both.

### 23.1 Does `fiducial_HR` share phases with the realizations in use?

The seed convention of the set in use, read from the headers rather than inferred
(`Quijote/fiducial/<i>/ICs/2LPT.param`):

| realization | Seed | Nsample | Nmesh |
|---|---|---|---|
| 0 | 5 | 512 | 1024 |
| 1 | 15 | 512 | 1024 |
| 2 | 25 | 512 | 1024 |
| 3 | 35 | 512 | 1024 |

`Seed = 5 + 10 i`, with `Phase_flip = 0` and `SphereMode = 0` throughout. Independently,
`s8_m/0` and `s8_p/0` also carry `Seed = 5` -- Quijote reuses one seed across the PARAMETER
variations of a given realization index, so the convention is indexed by realization, not by
suite.

The generator itself is on this filesystem (`Quijote/latin_hypercube/2lpt/main.c`), so the
question of whether a DIFFERENT resolution reproduces the same phases was settled by reading it,
not from documentation:

* **The seed table is `Nmesh`-independent for every shared cell.** `main.c:150-174` fills
  `seedtable` in a spiral, outer loop `i = 0 .. Nmesh/2-1`, with eight inner loops of lengths
  `i, i+1, i, i+1, i, i+1, i, i+1` -- so each outer iteration consumes exactly `8i+4` draws, a
  count with no `Nmesh` in it. Simulating the exact loop for `Nmesh` pairs `(16,32)`, `(64,128)`
  and `(256,512)`: of the `64 / 1024 / 16384` low-quadrant cells present in both grids,
  **every one receives an identical position in the RNG stream; zero differ.**
* **The `Nsample` cut does not move the stream.** `main.c:216-232` re-seeds per `(i,j)` from that
  cell's table entry and then, for `k = 0 .. Nmesh/2-1`, draws `phase` and `ampl` at the TOP of
  the loop, *before* every `continue`. The `Nsample` sphere/axis cut at line 253 only decides
  whether an already-drawn value is USED. A run with `Nsample = 1024` therefore consumes the
  same draws as one with `Nsample = 512` and keeps more of them.

**Conclusion: for the same `Seed`, 2LPTic produces bit-identical phases and amplitudes for every
mode below the coarser Nyquist, at any `Nmesh` and `Nsample`.** So IF `fiducial_HR` realization
`i` uses `Seed = 5 + 10 i`, it shares phases exactly with the realizations in use.

**That last "if" is the one thing not verified, and it is not verifiable here.** There is no HR
data on this filesystem; `globus`, `globus-url-copy` and `rclone` are all absent (checked), so
the endpoint cannot be reached this session; and the Quijote LCDM documentation page lists
`fiducial_HR` without stating its seed. The mechanism is proven, the seed value is assumed. What
would close it is one `2LPT.param` from an HR realization -- about 2 KB.

### 23.2 Where 1e13 actually lands: no sub-grid levels are needed

The measured, variance-matched labels -- not v3's nominal values. `M_P = 6.56e11` at
`512^3` in 1 Gpc/h:

| level | sigma/dx | `M_l` measured | N_part | class | S0.3 rel err |
|---|---|---|---|---|---|
| 0 | 0.604 | 4.793e12 | 7.3 | subgrid | 5.53e-03 |
| 1 | 0.707 | 8.006e12 | 12.2 | marginal | 1.48e-03 |
| 2 | 0.827 | **1.348e13** | 20.5 | marginal | 1.60e-03 |
| 3 | 0.967 | 2.257e13 | 34.4 | marginal | 1.13e-04 |
| 4 | 1.131 | 3.733e13 | 56.9 | core (present floor) | 1.43e-05 |

The factor-2.49 observation in the brief is confirmed and it is decisive: **1e13 falls between
levels 1 and 2, both of which are ORDINARY, UNDECIMATED levels that already exist on the ladder
and are merely excluded from `CORE_LEVELS = 4..13`. Sub-grid levels are not needed for this at
all.** The ladder's own floor is level `-2` at `1.86e12`.

Better still, level 2's measured label `1.348e13` is `1.03x` Quijote's own 20-particle FoF
minimum `1.31e13` -- the two land on top of each other, which is a coincidence but a convenient
one.

**Decision, stated explicitly rather than quoting a number with no truth behind it: the mass
function target is `1.35e13 <= M <= 2.64e15`, reached by extending `CORE_LEVELS` to `2..13`.**
Not `1e13`: that would need level 1 at `8.0e12` = 12.2 particles, which is below Quijote's own
FoF floor and therefore has no truth on this grid whatever the model does.

**The cost of the extension, quantified rather than waved through:** levels 2 and 3 are
"marginal" (`sigma/dx = 0.83, 0.97`), where S0.3 translation covariance is `1.6e-3` and `1.1e-4`
against the core's `1.4e-5` -- 10 to 100x worse. That is a real degradation being accepted in
exchange for 0.45 dex of mass range, and any B result at levels 2-3 must be read with it.

**AbacusSummit was considered and rejected for this purpose, for a reason that is not about
access.** The base box is world-readable here and its mass resolution is far better
(`m_p = 2.1e9`, so `1e13` is ~4800 particles). But `sigma_B` -- the barrier scatter the whole
first-crossing model is calibrated on -- was measured on Quijote in C1, and the collapse ladder's
variances are Quijote's. Swapping the truth catalogue to a different cosmology and box would
invalidate that calibration, so it would not be a cleaner measurement of the same thing; it would
be a different experiment. Quijote at its own floor is the right answer here.

---

## Section 24 -- Experiment C: the peak weight's sharpness, scanned at last

`sharp` sets the scale of each Hessian invariant's probit gate in units of that invariant's own
rms on its own level. It has never been scanned, and it is the one shape parameter of the term
that turns S2b from FAIL to PASS, so an unexamined value there is the most obvious remaining
lever on the accuracy already claimed.

Scanned at the recommended configuration (`raw` + Hessian), all four targets, realizations 1 and
2, with the cross-fit. **Made affordable by an exact reduction rather than by cutting corners**:
`P_err` for any coefficient vector is a quadratic form `b^T Re[G] b - 2 Re[b.V] + S` in the
per-k-bin Gram summary, so a run keeps a 15x15 matrix per bin and discards its fifteen 1.08 GB
operator fields, after which its own coefficients AND the other seed's score exactly without the
two seeds' fields ever being co-resident. **Validated before use**: at `sharp = 1.0` the
reconstructed gate numbers reproduce the ordinary full-harness JSON to `2.6e-10` over all twelve
S2b numbers.

| sharp | mean S2b ratio | vs `sharp = 1` | mean `Delta_seed` | S2b passes |
|---|---|---|---|---|
| 0.25 | 0.6705 | +0.0038 | 0.0040 | 8/8 |
| 0.5 | 0.6674 | +0.0008 | 0.0041 | 8/8 |
| **1.0** | **0.6667** | -- | 0.0040 | **8/8** |
| 2.0 | 0.6756 | +0.0089 | 0.0033 | 7/8 |
| 4.0 | 0.6761 | +0.0094 | 0.0023 | 7/8 |

**Gate C: PASS, with an interior optimum sitting exactly on the existing default.** The trend is
shallow and flat below 1 (`0.6705, 0.6674, 0.6667`) and turns over above it, saturating by 4
(`0.6756, 0.6761`) -- a genuine interior minimum, not an edge effect, and the upper arm has
clearly stopped moving. The nearest
alternative (`sharp = 0.5`) is `+0.0008` worse, against a mean `Delta_seed` of `0.0038` -- five
times smaller than the error bar. The registered prediction was "an interior optimum near
`sharp ~ 1-2`, with the improvement over `sharp = 1` smaller than `Delta_seed`; if so, leave the
default at 1.0 and record the scan as a sensitivity result rather than a retune." That is what
happened, and that is what is done: **`sharp` stays at 1.0, and this is a sensitivity result.**

Two details worth keeping. `sharp = 2.0` is the only setting that loses a gate -- T_all on
realization 2 at `k = 0.80`, `0.8016` against the `0.80` requirement, a miss by `0.002`, which is
itself inside `Delta_seed` and should not be read as a real failure so much as the trend turning
over. And `Delta_seed` runs `0.0008-0.0111` across targets, largest on T14 (the sparsest sample,
as expected), and is everywhere far below the margins the S2b ratios carry -- the cross-fit is
healthy at every sharpness.

---

## Section 25 -- Experiments B1 and B3: a real mechanism, a real improvement, and a residual that is not a tilt

### 25.1 B1: per-level `sigma_B` -- the registered mechanism is confirmed, and my own first read of it was wrong

`tau_l^2 = sigma_B^2 + S_unres,l`, and at coarse levels `S_unres -> 0`, so the pooled `sigma_B`
acts undiluted exactly where the mass function is worst. The brief's registered mechanism is that
`sigma_B/sqrt(S_l)` is the natural (roughly constant) variable, which would make the pooled
ABSOLUTE choice the defect.

**Read off C1's own three coarse mass bins, that mechanism appears to FAIL** -- the absolute
scatter looked flatter (`1.54x` spread) than the `sqrt(S)`-scaled version (`2.21x`), and I said so.
That was wrong, and the cause is instructive: C1's top bin spans `1e14-1e17`, averaging over
levels 7-13, whose `S_l` differ by a factor of 3.5. Re-measuring the SAME quantity per level --
each FoF halo assigned to the level whose measured label is nearest its own mass, then the scatter
of `delta_l*` taken within each level -- reverses it:

| level | `M_l` | n_halo | `sigma_B(l)` | / pooled | `sigma_B(l)/sqrt(S_l)` |
|---|---|---|---|---|---|
| 3 | 2.26e13 | 90282 | 0.4268 | 1.146 | 0.3288 |
| 5 | 6.11e13 | 44286 | 0.3243 | 0.871 | 0.3040 |
| 7 | 1.57e14 | 14241 | 0.2568 | 0.690 | 0.2951 |
| 9 | 4.04e14 | 3701 | 0.2155 | 0.579 | 0.3090 |
| 11 | 1.03e15 | 560 | 0.1649 | 0.443 | 0.3008 |
| 12 | 1.65e15 | 153 | 0.1299 | 0.349 | 0.2697 |

**`sigma_B(l)` spans `3.29x` in absolute units and only `1.22x` in units of `sqrt(S_l)`. The
registered mechanism is right; a three-bin measurement was too coarse to see it.** The pooled
number over-states the scatter by `2-3x` at the massive end, which widens the gate exactly where
the model over-produces.

### 25.2 What the fix does, and what it does not

Substituting `sigma_B(l)` (interpolated in `l`, clamped at the measured ends, never
extrapolated) and recomputing the mass function. **The gate range is levels 3-13,
`2.26e13 <= M <= 2.64e15`, which is a correction to section 23**: level 2's LABEL is `1.35e13`,
but its mass BIN runs down to `1.04e13 = 15.7` particles, below the 20-particle floor where
Quijote's own FoF stops being reliable, and the 30-particle catalogue in use leaves that bin
empty outright. The honest floor is level 3.

> Note for anyone reading the raw JSON: `HS_B1_PERLEVEL_SIGMA_*.json` carries
> `slope_perlevel = -1.764`, fitted over levels 2-13. Every slope quoted in sections 25 and 28 is
> over levels **3**-13, the gate range, and the per-level arm reads `-1.863` there. The difference
> is entirely level 2, which contributes a model abundance against an empty truth bin and should
> not be in a fit judged against the truth.

| arm | worst `|ratio-1|` | `dln n/dlnM` | slope error |
|---|---|---|---|
| truth | -- | **-1.598** | -- |
| pooled `sigma_B`, peak off (the status quo) | 1.564 | -1.338 | +0.260 |
| pooled, peak in `p` (B3 alone) | 0.807 | -1.302 | +0.296 |
| per-level `sigma_B(l)`, peak off (B1 alone) | 0.785 | -1.863 | -0.265 |
| **per-level + peak in `p` (B1+B3)** | 0.839 | **-1.705** | **-0.107** |

The two interventions do different jobs, exactly as the decomposition says they should:

* **B1 moves the SLOPE and overshoots it.** `+0.260 -> -0.265`: the tilt is roughly the right
  size and the wrong sign afterwards.
* **B3 moves the AMPLITUDE and not the slope** (`-1.338 -> -1.302`), which is precisely what
  section 16.1 predicted -- the peak weight is a near-constant `~0.44` rescale, and a constant
  cannot change a logarithmic slope.
* **Together the slope is the best of any arm**, `-1.705` against the truth's `-1.598`, an error
  of `-0.107` against the status quo's `+0.260`. **On the slope -- the brief's own named
  diagnostic -- B1+B3 account for most of the tilt, as predicted.**

> **CORRECTED BY SECTION 30.** The "factor of five" below is the B1+B3 ARM's deficit, not the
> model's. S0.9 measures the as-built model at `1.8x` low in BOTH abundance and collapsed mass
> fraction, with the mean object mass right to 3%; the extra factor comes from B3 removing 56% of
> the weight and B1 narrowing the gates. Read the paragraph as a statement about the arm.

**Gate B: FAIL in every arm, and it fails for a reason the B1-B4 decomposition has no slot for.**
After B1+B3 the ratios are `0.352, 0.223, 0.209, 0.202, 0.190, 0.188, 0.195, 0.189, 0.175, 0.161,
0.171` -- nearly FLAT at about `0.19`. What is left is not a tilt at all; it is a near-uniform
normalisation deficit of about a factor of five. The slope is close to right and the amplitude is
not.

Most of that factor is traceable and was predicted in this file before it was measured: putting
the peak weight into the probability removes about 56% of the weight (section 16.1) with nothing
renormalising it, and per-level `sigma_B(l)` is below pooled at nine of ten levels so it narrows
every gate as well. **This matters for planning: B4 re-assigns masses, which moves the abscissa
and cannot remove a uniform amplitude deficit, so B4 will not close gate B either.** What would
is a normalisation, and the brief explicitly forbids fitting one to the mass function outside a
cross-fit CAL arm -- so the honest position is that gate B is not reachable by B1-B4 as specified,
and the remaining discrepancy has been converted from an unexplained tilt into a quantified,
mostly-explained normalisation.

### 25.3 The amended closure gate

With the peak weight in `p_l`, `sum_l p_l + prod_l (1-g_l) = 1` no longer holds pointwise, and
the brief's amendment is `sum_l p_l <= 1`. Measured at both precisions on the same field:
`max sum_l p_l = 1.0000277758` in float32 and `1.0000000000` (excess `2.2e-15`) in float64.
**The gate PASSES; the float32 excess is arithmetic, not the model.** Recorded because the first
run reported it as "EXCEEDS 1" -- the B3 driver builds at float32, which is a violation of this
project's own "float64 for gates" convention, and the number above is the float64 one.

### 25.4 One structural note that removes a redundant arm

The brief asks for three B3 arms: weight in the probability, in the deposit, in both. For the MASS
FUNCTION there are only two distinct answers. `n_l ~ sum_q p_l`, and putting the weight in the
deposit changes which field each level paints while changing `sum_q p_l` not at all -- so "in the
deposit" and "in neither" are the same number, and "in both" equals "in the probability". The
deposit placement is not irrelevant; it is what S2 measures. It is simply not a degree of freedom
for this gate, and running it as a separate arm would report an exact zero as though it were a
result.

---

## Section 26 -- Experiment N: is HEFT needed? The nested ladder says yes, and the prediction was wrong

v3 sec 8 lists configuration C (collapse only) as "reported, no gate" and this file never reported
it. The full nested ladder, at the production configuration, cross-fit, both realizations, all
four targets. It costs no new deposits: every arm is a subset of the same fifteen operators, and
the Gram summary from experiment C scores any subset exactly.

**The registered prediction, with its mechanism**: a probit gate is analytic in `delta_l`, so
expanding it generates all powers of the smoothed field -- `O_delta` and `O_delta2` are spanned
by the ladder -- and differences between adjacent levels give a Laplacian direction, so `O_lap`
is spanned too. But the barrier is a per-level constant with no shear term, so the ladder has no
tidal direction. Hence `C2 ~ H+C`, `C1` short of `C2` by the tidal gap, `C0 ~ C1`.

S2b ratios at `k = 0.62` (`H = 1.000` by construction), realization 2 above, realization 1 below;
the two agree everywhere:

| arm | n_op | T_HEFT | T_all | T13 | T14 | cond |
|---|---|---|---|---|---|---|
| H | 5 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 3.8e3 |
| C0 | 10 | 0.586 / 0.602 | **1.341 / 1.318** | **1.241 / 1.225** | 0.631 / 0.629 | 2.5e3 |
| C1 | 11 | 0.597 / 0.599 | 0.784 / 0.787 | 0.777 / 0.776 | 0.638 / 0.651 | 2.5e3 |
| C2 | 12 | 0.602 / 0.604 | 0.868 / 0.881 | 0.861 / 0.870 | 0.663 / 0.676 | 3.9e4 |
| **H+C** | 15 | **0.555 / 0.567** | **0.724 / 0.723** | **0.725 / 0.715** | 0.677 / 0.676 | 1.1e6 |

**Three of the four predicted relations fail, and they fail informatively.**

1. **`C0 ~ C1` is false on the dense targets, badly.** Without `O_1` the model is WORSE THAN HEFT
   ALONE on T_all and T13 (ratios `1.24-1.34`) and fails S2a outright on both, on both
   realizations. It holds only on T_HEFT and T14. `O_1` is not a bookkeeping anchor on those
   targets; it is load-bearing.
2. **`C2 ~ H+C` is false.** `C2` is worse than `H+C` on every target but T14, and fails S2b on
   T_all and T13 where `H+C` passes.
3. **Adding `O_s2` to `C1` makes things WORSE**, not better, on T_all and T13
   (`0.784 -> 0.868`, `0.777 -> 0.861`). The prediction was that this step supplies the missing
   tidal direction and closes the gap to `H+C`. It does the opposite.

**A confound on point 3 that must be stated rather than glossed.** The collapse coefficients carry
a second-difference smoothness penalty scaled as `lam * trace(A)/n_free`, and both `trace(A)` and
`n_free` change when `O_s2` joins the basis -- so `C1` and `C2` are not regularised identically,
and `cond` jumps `2.5e3 -> 3.9e4` between them. Part of the `C1 -> C2` degradation is therefore a
regularisation change, not a basis statement. The clean version of this test holds the effective
penalty fixed across arms and was not run.

**What the ladder does establish, and it is worth having:**

* **`H+C` remains the best arm on three of four targets and is the only arm that passes S2b on
  all four.** The model does not reduce to "collapse operators plus one tidal operator". HEFT's
  five are still doing real work on the targets whose mass range reaches below the ladder.
* **`C1` is a genuinely attractive minimal basis on a different axis: conditioning.** At
  `cond = 2.5e3` it is **450x better conditioned than `H+C`'s `1.1e6`**, and it has the best
  low-`k` closure of any arm -- `|1 - T_cl|` of `0.0060 / 0.0048 / 0.0024 / 0.0204` on the four
  targets against `H+C`'s `0.0150 / 0.0119 / 0.0103 / 0.0220`. It gives up real high-`k` accuracy
  (`0.78` against `0.72` at `k = 0.62` on T_all) to get that. For an inference application, where
  the fit is inside a sampler rather than a one-off least squares, a 450x conditioning advantage
  is not a small thing, and experiment A should carry `C1` as an arm for that reason rather than
  because it is more accurate -- it is not.
* **`Delta_seed` is `0.0004-0.026` across all arms and targets**, everywhere far below the
  differences being read, so none of the above is seed noise.

**On promoting `C0`: do not, and the reason is now measured rather than precautionary.** The
brief already warned that `O_1` with `b_1 = 1` pinned is the number-conservation anchor and the
source of the `1 + b_delta = b_E` assertion that caught this project's four-session `delta_L` sign
error. The measurement adds that `C0` is not merely unprotected but actively worse than the HEFT
baseline on half the targets.

---

## Section 27 -- Experiment D: the labels DO correspond to real objects

A soft-labelled field can have the right abundance and the wrong haloes, and nothing measured so
far separated those. This decides whether section 20's analytic `sigma_v(M_l)` construction rests
on anything. Everything here is float64 and the catalogue in D1 is a DIAGNOSTIC: built by a
discrete peak-find, not importable into the forward model, nothing in it near a gradient path.

### 27.1 D3 and D2 -- the Hahn & Paranjape test: PASS

The expected label `<log10 M>(q) = sum_l p_l log10 M_l / sum_l p_l`, per FoF member particle and
again at each halo's own proto-halo centre (its Lagrangian COM), both against the true host mass:

| mass bin | per-particle bias | per-particle scatter | at centre: bias | at centre: scatter |
|---|---|---|---|---|
| 1-3e13 | +0.624 | 0.421 | +0.341 | **0.169** |
| 3e13-1e14 | +0.336 | 0.386 | +0.195 | **0.165** |
| 1-3e14 | +0.028 | 0.343 | +0.077 | **0.118** |
| 3e14-1e17 | -0.252 | 0.374 | +0.000 | **0.142** |

(dex; 26.6M member particles, 265783 haloes.)

**This is exactly the expected signature and it is clean: per-particle scatter `0.34-0.42` dex,
at proto-halo centres `0.12-0.17` dex, an improvement of `2.59x`.** Large per-particle scatter
with much smaller scatter at centres is what says the labels track objects rather than smearing
a field. **Gate D2 PASSES: the worst centre scatter is `0.168` dex against the `0.30` bar.**
`0.12-0.17` dex is `27-39%` in mass, which sits inside PINOCCHIO's published `20-40%`.

The centre-arm BIAS carries the mass-function tilt in miniature -- `+0.34` dex at `1-3e13`
falling to `0.00` above `3e14` -- i.e. the labels over-state the mass of small haloes, the same
direction as section 25's residual. Consistent, not a new defect.

### 27.2 D1 -- completeness and purity, after one invalid attempt

**The first run of D1 was invalid and is recorded as such rather than reported.** It put peaks at
cell centres on a `RES_CAT=256` mesh (`dx = 3.91` Mpc/h), whose half-diagonal is `3.39` Mpc/h --
LARGER than both requested matching radii, so a match was geometrically impossible and
completeness came out at `0.004-0.063` for reasons having nothing to do with the model. It also
peak-found on `sum_l p_l M_l`, which has units of mass-squared-over-`m_p` and cannot be binned
against a halo mass at all. Both were fixed: `RES_CAT=512`, peak positions refined to the
weight-weighted centroid of the `3x3x3` neighbourhood, and the mass field changed to
`m_p sum_l p_l w_peak`, which is a mass.

| mass bin | n_true | completeness @2 Mpc/h | purity @2 Mpc/h |
|---|---|---|---|
| 1-3e13 | 98851 | 0.445 | 0.874 |
| 3e13-1e14 | 129057 | **0.638** | 0.908 |
| 1-3e14 | 31176 | 0.845 | 0.879 |
| 3e14-1e17 | 6699 | 0.883 | -- |

**Gate D1 (completeness >= 0.70 above 3e13): FAILS, but only in its lowest bin** -- `0.638` at
`3e13-1e14`, against `0.845` and `0.883` in the two bins above `1e14`. Completeness rises
monotonically with mass, as it should. **Purity is high everywhere it can be measured,
`0.87-0.91`**: the peaks the model produces are, nine times in ten, sitting on a real halo.

Two honest limits on this arm. At `1` Mpc/h completeness is still `0.008-0.020`, and that is NOT
cleanly a statement about the model: a `1.95` Mpc/h mesh with sub-cell centroiding cannot be
trusted to locate a peak to better than about a cell, so the 1 Mpc/h column is dominated by the
diagnostic's own resolution. And `n_pred` collapses at high mass (`174`, then `0`) because
predicted masses are systematically low by the factor section 25.2 quantifies -- so the purity
column is binned by a mis-normalised mass and should be read as "most peaks are near a real halo",
not as a per-mass statement.

### 27.3 What this settles

**Gate D: D2 PASSES, D1 passes above `1e14` and fails between `3e13` and `1e14`.** Read together
with section 25, the picture is the opposite of the failure mode the brief was guarding against.
The brief's worry was "a correct abundance from incorrect objects, publishable as a field-level
bias model but not as a halo surrogate". What was measured is the reverse: **the objects are
largely right -- positions good to ~2 Mpc/h, masses to `0.12-0.17` dex, purity ~0.9 -- while the
ABUNDANCE is wrong by a near-uniform factor of about five.** A normalisation error is a much
better problem to have than a structural one.

**And it answers the question section 20 actually depends on.** `sigma_v ~ M^0.336` (Evrard), so a
`0.168` dex mass error propagates to `0.336 x 0.168 = 0.056` dex, i.e. **14% in the assigned
velocity dispersion** -- against a `3.3x` spread in the per-level width across the ladder that the
mass label is there to exploit. The labels are comfortably good enough for the analytic
`sigma_v(M_l)` construction to be meaningful, which is the real question behind "can we get a good
catalogue", and it is answered without a catalogue ever entering the forward model.

### 27.4 Cross-seed

D was re-run on realization 1 and reproduces realization 2 almost digit for digit: centre scatter
`0.119-0.168` dex against `0.118-0.168`, improvement factor `2.58x` against `2.59x`, completeness
at 2 Mpc/h `0.444 / 0.636 / 0.843 / 0.886` against `0.445 / 0.638 / 0.845 / 0.883`, purity
`0.876 / 0.908 / 0.893` against `0.874 / 0.908 / 0.879`. Both gates land the same way on both
seeds. Unlike the mass function -- whose own TRUTH moves by `0.076` in slope between seeds
(section 28.2) -- these are per-object statistics over `10^5` haloes and are correspondingly
stable.

---

## Section 28 -- Experiment B2: the survival-product bracket, and B1 and B2 are not independent

v3 sec 3.3 predicted that treating the levels' crossings as INDEPENDENT biases the mass function
toward higher masses. The instruction was not to get the correlated case right but to BRACKET it.
Three arms, float64: the model as built; the fully-correlated limit, where "not crossing at any
coarser level" collapses to the single event `Phi(-max_{l'>l} z_l')`; and A6, no survival factor
at all, an upper bound on abundance.

| arm | worst `|ratio-1|` | `dln n/dlnM` | mean `sum_l p_l` |
|---|---|---|---|
| truth | -- | **-1.598** | -- |
| independent (as built) | 1.564 | -1.338 | 0.112 |
| fully-correlated | 1.564 | -1.453 | 0.158 |
| A6 (no product) | 1.906 | -1.653 | 0.300 |

**The truth's slope lies INSIDE the bracket** (`-1.453 < -1.598 < -1.653`). The survival treatment
alone spans the entire slope error: the independence approximation accounts for `0.115` of the
`0.260` gap on its own, i.e. **44% of the tilt**, and relaxing it further to A6 overshoots. It
also recovers a real part of the normalisation -- mean `sum_l p_l` goes `0.112 -> 0.158`, a 41%
increase, against the factor-of-five deficit section 25 left standing.

The worst `|ratio-1|` is identical (`1.564`) for the first two arms for a reason that is correct
rather than suspicious: it is set by level 13, the TOP level, which has no coarser level above it,
so all three arms give it the same number by construction. The bracket's real content is at low
mass, where the level-3 ratio moves `0.683 -> 1.112` and level 4 `0.463 -> 0.740`.

### 28.1 The registered prediction is refuted, and the consequence matters

The prediction was "B2's bracket is narrower than the residual after B1+B3". It is not. In slope
terms the bracket spans `0.315` (`-1.338` to `-1.653`) against a post-B1+B3 slope residual of
`0.107` -- the bracket is **three times wider** than the residual it was supposed to sit inside.

**And that exposes something the B1-B4 decomposition assumes but does not hold: B1 and B2 are not
independent interventions.** Each, on its own, accounts for most or all of the same slope error:

| intervention | slope | error vs truth |
|---|---|---|
| none (as built) | -1.338 | +0.260 |
| B1 alone (per-level `sigma_B`) | -1.863 | -0.265 |
| B2 alone (correlated limit) | -1.453 | +0.145 |
| A6 (no survival at all) | -1.653 | -0.055 |

B1 overshoots by almost exactly as much as the baseline undershoots; B2 gets about halfway; A6
nearly lands on it. **Applying B1 and B2 together would double-count a single tilt.** The brief's
decomposition -- "the barrier sets where crossings happen, `tau_l` sets how many, the labelling
sets only the abscissa" -- treats `tau_l` and the survival product as separate levers, but both
change how much weight each level takes in a mass-dependent way, and the measurement says they are
competing explanations for the same discrepancy rather than additive fixes.

**Practical consequence for what to do next, stated because it inverts the brief's ordering.** The
cheapest intervention (B1) overshoots; the mechanism v3 itself flagged in advance (B2) lands
inside the bracket containing the truth and simultaneously recovers 41% of the normalisation
deficit that B1 and B3 leave untouched. **A correlated-crossing treatment is the more promising
direction than further barrier-scatter work, and B4 -- which moves only the abscissa -- remains
unable to address the amplitude, as section 25.2 already argued.** B4 was therefore not run: the
brief's own condition was to reach it only after B1 and B3, and by then the residual had been
identified as a normalisation that B4 cannot touch.

### 28.2 Cross-seed check: what survives on realization 1

B1 and B2 were re-run on realization 1. Everything structural reproduces; one claim needs
qualifying.

| quantity | realization 2 | realization 1 |
|---|---|---|
| flatter variable for `sigma_B` | `sqrt(S)`-scaled | `sqrt(S)`-scaled |
| `sigma_B` spread, absolute vs `/sqrt(S)` | 3.29x vs 1.22x | 2.68x vs 1.12x |
| slope, as built | -1.338 | -1.354 |
| slope, B2 correlated | -1.453 | -1.469 |
| slope, A6 | -1.653 | -1.671 |
| slope, B1 | -1.764 | -1.782 |
| slope, TRUTH | **-1.598** | **-1.674** |
| `sum_l p_l`, independent -> correlated | 1.41x | 1.41x |

**The model-side numbers are strikingly reproducible** -- every arm's slope agrees between seeds
to `0.016-0.018`, and the abundance gain from the correlated limit is `1.41x` on both. B1's
mechanism (the `sqrt(S)`-scaled variable being the flat one) holds on both.

**The claim that needs qualifying is "the truth lies inside the bracket".** It does on
realization 2 and does NOT on realization 1, where the truth's slope `-1.674` sits `0.003` past
A6's `-1.671`. The reason is that **the TRUTH's own slope varies between seeds by `0.076`** --
five times the model-side seed scatter, and comparable to the `0.20` width of the
correlated-to-A6 interval itself. So the honest version is: **the truth's slope sits at or just
beyond the far edge of the survival bracket, and A6 -- no survival product at all -- reproduces it
to `0.055` on one seed and `0.003` on the other.** That is a sharper statement than the
inside-the-bracket one, and it is not what the independence approximation was expected to do.

It also puts an error bar on everything else in sections 25 and 28: `0.076` in slope, from
sample variance in the FoF mass function alone. The baseline's `+0.26` error and B2's `0.115`
shift are `3.4x` and `1.5x` that, so both are real; B1-versus-B2 distinctions finer than about
`0.08` in slope are not resolvable with two seeds.

---

## Section 29 -- Session close: what this run of experiments settled, and what it did not

### 29.1 Settled

| experiment | verdict |
|---|---|
| §0 data question | 2LPTic phases are provably `Nmesh`/`Nsample`-independent for a given `Seed`; the fiducial convention is `Seed = 5 + 10i`. HR's own seed is the one unverified link and is not checkable here. **1e13 needs no sub-grid level** -- it falls between levels 1 and 2, both ordinary undecimated levels -- but the usable floor is level 3 (`2.26e13`), because level 2's BIN reaches below Quijote's 20-particle FoF limit. |
| C (sharpness) | **PASS.** Interior optimum exactly at the existing default; nearest alternative `+0.0008` against `Delta_seed = 0.0038`. `sharp` stays 1.0; recorded as a sensitivity result. |
| N (nested basis) | **Prediction refuted.** `C0 != C1` (dropping `O_1` is worse than HEFT alone on the dense targets), `C2 != H+C`, and adding `O_s2` HURTS. `H+C` stays the recommendation. `C1` is 450x better conditioned and has the best closure -- a real alternative on that axis, not on accuracy. |
| B1 (per-level `sigma_B`) | Mechanism **confirmed** on both seeds (`sqrt(S)`-scaled is the flat variable). Halves the worst deviation (`1.564 -> 0.785`) **but does not improve the slope: it flips its sign at nearly the same magnitude**, `+0.260 -> -0.265`. |
| B3 (peak in `p`) | Moves amplitude, not slope, exactly as section 16.1 predicted. Amended closure gate `sum_l p_l <= 1` **PASSES** in float64. |
| B2 (survival bracket) | **The largest single mechanism.** The independence approximation accounts for 44% of the tilt on its own and 41% of the abundance deficit, and A6 reproduces the truth's slope to `0.003-0.055`. |
| Gate B | **FAIL, in every arm.** After B1+B3 the residual is not a tilt but a near-uniform factor of ~5. |
| D (labels vs objects) | **D2 PASS** (centre scatter `0.118-0.168` dex, inside PINOCCHIO's range), D3 shows the expected H&P signature (`2.59x` improvement from per-particle to centres), **D1 fails only in its lowest bin** (`0.638` at `3e13-1e14`, `0.845`/`0.883` above `1e14`), purity `0.87-0.91`. Reproduces across seeds. |

**The headline the B and D programmes together produce is not the one the brief anticipated.** The
brief's stated worry was a correct abundance from incorrect objects. The measurement is the
reverse: **the objects are largely right -- positions to ~2 Mpc/h, masses to `0.12-0.17` dex,
purity ~0.9 -- and the abundance is wrong by a near-uniform normalisation.** That also settles the
question section 20 depends on: a `0.168` dex mass error propagates through `sigma_v ~ M^0.336` to
**14%** in the assigned dispersion, against the `3.3x` per-level spread the label exists to
exploit. The FoG construction rests on something real.

### 29.2 Not run, and what each needs

* **B4 (collapse-time mass re-assignment).** Deliberately not run. The brief's own condition was
  to reach it only after B1 and B3, and by then the residual had been identified as a
  normalisation -- B4 moves only the abscissa and cannot address an amplitude. Running it would
  have produced a number that could not bear on the gate.
* **Section 20 re-run with corrected labels.** Conditional on B passing; B did not pass. It is
  also now partly moot: B1/B3 change `p_l`, not the level labels `M_l`, so they do not move the
  per-level `sigma_v(M_l)` at all, and D measured the label quality directly (14% in `sigma_v`),
  which is what the re-run was meant to establish indirectly.
* **A (S7, end-to-end phase reconstruction). NOT ATTEMPTED.** **The cost estimate here is
  SUPERSEDED by section 31**: the "~10 minutes of operator building per forward pass, ~30 s per
  deposit" was an unprofiled implementation defect, not a property of the model. Measured and
  fixed, the 15-operator set is `53.9 s`, a `9.1x` speedup, with more available. The
  existing sampler harness runs at RES=64-128, and moving there is not a matter of setting a
  resolution: the ladder, the C1 barrier calibration and the level labels are all measured at
  `dx = 1.953` and would all need re-measuring. **What A needs is a cached, re-usable forward
  operator set so the sampler evaluates coefficients rather than rebuilding fields** -- which is
  exactly what the Gram-summary reduction built for experiment C does for a FIXED basis, and
  extending it is the concrete next step. N has already settled the arms it should compare:
  `H`, `H+C`, and `C1` (the latter for its 450x conditioning advantage, not its accuracy).

### 29.3 The one thing that would change the B programme's direction

B2's bracket, not B1's barrier scatter, is where the tilt lives -- and unlike B1 it also recovers
part of the normalisation. The brief's ordering put B1 first as "cheapest and likely the largest";
it is the cheapest and it is not the largest, and it overshoots. **A correlated-crossing treatment
is the direction with the most left in it**, with the caveat that B1 and B2 are competing
explanations for one tilt and must not both be applied.

---

## Section 30 -- S0.9: the collapsed mass fraction, and it corrects sections 25 and 29

v3 lists S0.9 and it had never been run. It was run because sections 25 and 28 concluded "the tilt
is mostly explained, a near-uniform factor-of-five normalisation remains", and that phrasing may
have been double-counting one defect. Since `n_l = sum_q p_l m_p / (M_l V)` is collapsed mass
divided by mass per object, the discriminating number is the collapsed mass FRACTION -- and
`mean_q sum_l p_l` is exactly that, because each fine Lagrangian cell carries `m_p` and
`V rho_bar = N_part m_p` identically.

Truth: `265780` FoF haloes in the gate range `1.744e13 - 3.340e15`, total mass `1.7523e19`
against a box mass of `8.8584e19`, so `f_coll(truth) = 0.19782` and the mean object mass is
`6.593e13`.

| arm | `f_coll` | /truth | `n_tot` | /truth | mean object mass | /truth |
|---|---|---|---|---|---|---|
| **truth** | 0.19782 | 1.000 | 2.658e-4 | 1.000 | 6.593e13 | 1.000 |
| **as built** | 0.11218 | **0.567** | 1.460e-4 | **0.549** | 6.807e13 | **1.032** |
| B3 (peak in `p`) | 0.04843 | 0.245 | 6.202e-5 | 0.233 | 6.917e13 | 1.049 |
| B1 (per-level `sigma_B`) | 0.09763 | 0.494 | 1.686e-4 | 0.634 | 5.130e13 | 0.778 |
| B1+B3 | 0.04355 | 0.220 | 6.882e-5 | 0.259 | 5.605e13 | 0.850 |

### 30.1 Neither offered hypothesis is what the data says, and the third option is cleaner

The two hypotheses were "`f_coll` about right while abundance is 5x low, therefore a level-
assignment defect" and "`f_coll` also 5x low, therefore a genuine weight deficit". The measurement
is neither:

**`f_coll` and abundance are low by the SAME factor -- `0.567` and `0.549` -- and the mean object
mass is right to 3%.** The model is not packaging the right mass into too few, too massive objects;
it is packaging too little mass into proportionally fewer objects of essentially the correct mass.
So the level assignment is, in the mean, correct -- which is independently what section 27's D2
measured per object (`0.12-0.17` dex) -- and what is missing is total collapsed mass.

### 30.2 The "factor of five" was mine, and it was an artefact of the interventions

**The as-built model's abundance is `1.8x` low, not `5x` low.** The factor of five in sections
25.2, 29.1 and the section 29 header is the B1+B3 arm's number, and both of those interventions
REMOVE weight: B3's peak weight takes out 56% (`f_coll` `0.567 -> 0.245` of truth, and section
16.1 predicted exactly this), and B1's narrower per-level gates take out another chunk
(`0.567 -> 0.494`). `1.8 x 2.3 = 4.1`, which is the "five". **It was never an unexplained
normalisation; it was the two interventions, quantified.** Sections 25.2, 29.1 and 29.3 are
corrected accordingly -- the residual they describe is a property of the arm, not of the model.

Note also that B1 is the only arm that moves the mean object mass appreciably (`0.778x`), which is
the same overshoot its slope shows, seen in a different projection.

### 30.3 The survival bracket contains the truth in `f_coll` as well as in slope

| arm | `f_coll` | /truth |
|---|---|---|
| independent (as built) | 0.11218 | 0.567 |
| **correlated limit** | 0.15815 | **0.799** |
| **A6 (no survival product)** | 0.30018 | **1.517** |

`0.799 < 1.000 < 1.517`: **the survival-product bracket straddles the truth's collapsed mass
fraction, just as section 28 found it straddles the truth's slope.** One mechanism brackets the
truth in both quantities at once, which is what a single correct explanation looks like and what
two separate defects would not produce. The correlated limit alone closes `0.567 -> 0.799` of the
`1.8x` deficit.

**This supports the user's prior and section 29.3's recommendation, by a different route than the
one proposed.** The route is not that the level assignment is wrong -- it is right, to 3% in the
mean -- but that the independence approximation removes too much weight, and relaxing it recovers
most of what is missing while simultaneously fixing most of the tilt. Tilt and amplitude are one
defect, as suspected; the defect is the survival product, not the labelling.

### 30.4 Why B4 cannot close gate B -- the correct reason

The file previously said B4 "moves only the abscissa and cannot address an amplitude". That is
true but it is not the sharp argument. The sharp one: a uniform relabel `M_l -> alpha M_l` divides
`n` by `alpha` AND moves the abscissa right by `alpha`, so against a truth of slope `-1.6` the
ratio changes only as `alpha^0.6`. Closing a factor of five would need `alpha ~ 70`. Section 18's
measured best-fit `alpha = 1.213` is consistent with that being hopeless. **B4 is ruled out by
arithmetic, not by a categorical argument about abscissae** -- and with the deficit now known to be
`1.8x` rather than `5x`, it would still need `alpha ~ 2.9`, which is far outside anything the mass
calibration can absorb.

---

## Section 31 -- Throughput: the deposit was 300x off roofline, and it was one line

Section 29.2 called A a capacity problem and located the cost in the wrong place. Profiled
(`hs_profile_deposit.py`), the operator-building cost is not intrinsic:

| deposit of 1.34e8 particles onto 512^3, worder=3, float64 | time | vs roofline |
|---|---|---|
| bandwidth roofline (64 cells/particle, 132 GiB at 1.55 TB/s) | 91 ms | 1x |
| **the implementation in use: 256 Python batches** | **27.34 s** | **300x** |
| one call, chunked internally (`chunk_size=n/8`) | **0.373 s** | 4x |
| one call, float32 | 0.351 s | 4x |

**Cause, and it is arithmetic rather than a mystery.** The loop called `scatter` 256 times, and
each call RETURNS A NEW FULL MESH -- 1.07 GiB read and written per call at RES=512 in float64. So
the loop moved `256 x 2 x 1.07 = 512 GiB` of MESH traffic for a job whose PARTICLE traffic is
132 GiB: it converted an `O(N_particles)` operation into `O(N_batches x mesh)`. DISCO-DJ's own
`chunk_size` instead chunks INSIDE the call with a `lax.scan` accumulating into the SAME mesh,
which is the operation that was wanted all along. `chunk_size` itself barely matters
(`None` through `n/64` spans `0.373-0.421 s`), so it is set for bounded peak memory, not speed;
float32 buys a further 6% and is not worth the precision.

**A second, larger-than-expected cost then became visible.** With the deposit fixed, a per-level
profile put `5.64 s` on building the position array against `0.37 s` for the Hessian peak weight
-- and under `raw` that array is `q + Psi` with NO level dependence, so a 3.2 GiB float64 array
was being rebuilt on the host and shipped to the device ten times per operator set. Hoisted out of
the loop and kept on the device.

**Net, measured end to end on the full 15-operator set: `489 s -> 53.9 s`, a `9.1x` speedup**,
with per-deposit time `27.3 s -> 1.2-1.5 s` and per-level site construction `6.3 s -> 0.1-0.6 s`.

**Verified before being believed, at production scale**: the rebuilt path reproduces the
pre-change 16 GiB operator cache to `1.390e-15` relative across all ten core levels, and an
in-process A/B of the hoisted branch against a freshly-built per-level one at level 6 gives
`6.411e-16` with positions and weights bit-identical (`0.0`).

> **An honest anomaly, and it is the second time.** Two verification runs during this change
> reported `2.464e-08` instead, and a clean re-run of the same script on the same code then gave
> `1.390e-15`, with the in-process A/B agreeing. The most likely explanation is that those runs
> executed pre-edit code -- one was launched in the same command as the patch -- but that is not
> established. **This is the same intermittent `~1e-8` non-reproduction recorded in section 17**,
> which also appeared twice and then vanished on clean re-runs. Two occurrences is no longer
> comfortably dismissable as a one-off; it should be chased with a deliberately controlled
> experiment rather than explained away a third time.

### 31.1 What remains, and what it means for A

`53.9 s` splits as `25.5 s` for ten collapse operators (`~1.5 s` deposit plus `~0.3 s` site per
level, plus `4.2 s` of `survival_totals` once) and `28.4 s` for five HEFT operators, of which only
`6.3 s` is deposits -- so the HEFT side is now dominated by its own field construction and by the
position build that has NOT been hoisted there. Two clear further targets remain: that hoist, and
the deposit's residual `4x` roofline gap.

**This does not by itself unblock A, and the file should not claim it does.** The other half of
the gap the critique identifies -- the PM step at `2.9 s` against a `6.4 ms` roofline -- was not
profiled here. What section 29.2 said about A's cost being `~10 min` of operator building per
forward pass is now wrong by `9x`; the corrected figure is `~54 s`, and with the two remaining
targets a further `2-4x` looks available. That moves A from "tens of hours" toward "hours", which
is a different conversation, but the s3 fusion is the larger remaining term and is untouched.

### 31.2 The other half of the gap is not the same kind of thing

The critique pairs the deposit with the PM step -- "2.9 s/step against a measured 6.4 ms roofline,
the 450x s3 gap" -- and treats both as unfused kernels. They are not symmetric, and the
difference is checkable in one line rather than by profiling.

`driver.subcycle_counts` at this project's own production configuration
(`N_P = 16`, `cs = 1`, `BOXSIZE = 1000`):

| `res_pm` | `sum(m_n)` | full-mesh stencil passes per BullFrog step |
|---|---|---|
| 512 | 8614 | **~538** |
| 768 | 12920 | ~807 |

**A BullFrog step is not one stencil pass; it is ~538 of them**, and the count is set by the CFL
condition on the field solve, not by how the kernel is written. `538 x 6.4 ms = 3.4 s` against the
`2.9 s` measured -- so the PM step is already AT the quoted roofline once the substep count is
counted, which is independently consistent with this project's own earlier profiling of the
substep loop at `~560 GB/s`, `~36%` of A100 peak (CLAUDE.md), and with `field_subcycle` being
`99.7%` of wall time at `RES_PM = 512`.

**So the deposit half was a genuine implementation defect and is fixed; the PM half is not a
fusion problem at all.** Its cost is the substep COUNT, which is cosmological elapsed time divided
by the stable step, and CLAUDE.md's own truncation scan found only `~9%` of free margin in front
of a sharp CFL cliff. Reducing it needs a different field solver or a different `cs`, not kernel
fusion -- and this project has already recorded that `cs = c` is what removed the need for a
force split in the first place.

This does not make A unreachable; it relocates what would have to give. With operator building at
`53.9 s` and a forward PM at `~46 s`, a forward pass is `~100 s` rather than the `~600 s`
section 29.2 assumed, and the remaining lever is the substep count, which is a physics choice with
a documented accuracy cost, not an optimisation.

---

## Section 32 -- The up-crossing rate replaces the survival product, and the registered prediction fails

Section 28's bracket straddles the truth in both slope and `f_coll`, but at DIFFERENT positions
(`0.28` in `f_coll` against `0.73-1.02` in slope), so no interpolation between the limits can match
both. The next step is therefore not to tune a correlation strength but to compute the
correlated-steps first-crossing rate properly.

`hs_esp_upcrossing.py` implements the up-crossing rate. For a trajectory differentiable in `S` --
which a Gaussian-filtered cascade gives and a sharp-k one does not -- the first-crossing rate is
the rate at which trajectories cross the barrier UPWARD, with no survival product and no
independence assumption:

    p_l(q) = DeltaS_l * N(delta_l(q) - B_l ; tau_l) * max(dd_l(q) - B'_l, 0),   dd = d delta / dS

with `dd_l` a finite difference ACROSS LEVELS (which the ladder already supplies), `B'_l = dB/dS`
likewise, and the Gaussian factor being the `delta = B` condition smeared by the barrier's own
MEASURED scatter. Dimensions are `[1/delta] x [delta/S] x [S]`, dimensionless as a probability
must be.

**The analytic limit was checked before the formula touched real data**, per this project's own
rule. For a bivariate Gaussian `(delta, dd)` with `<delta^2> = S`, `<delta dd> = 1/2` and
`<dd^2> = Sigma`, the up-crossing integral has the closed form
`N(B;0,sqrt(S)) [sig phi(a) + (mu - B') Phi(a)]`, `mu = B/2S`, `sig^2 = Sigma - 1/4S`,
`a = (mu - B')/sig`. Over four `(S, Sigma, B, B')` combinations the grid formula reproduces it to
`1.9e-3 - 7.9e-3`, consistent with the effective sample size near `delta ~ B` rather than the naive
`4e6`. **PASS.**

### 32.1 The result, on the real field

| arm | `f_coll` /truth | `n_tot` /truth | slope | slope error |
|---|---|---|---|---|
| truth | 1.000 | 1.000 | **-1.598** | -- |
| survival product, as built | 0.567 | 0.549 | -1.338 | +0.260 |
| correlated limit (B2) | 0.799 | -- | -1.453 | +0.145 |
| A6 (no survival product) | **1.517** | -- | -1.653 | -0.055 |
| **up-crossing** | **0.360** | 0.417 | -1.775 | -0.177 |
| **up-crossing x peak weight ("ESP")** | **0.201** | 0.223 | **-1.669** | **-0.071** |

**The registered prediction fails.** It was that the up-crossing rate would close the slope and the
`f_coll` deficit simultaneously, because they are one defect. Instead: the ESP arm gives the BEST
slope of any arm tried (`-1.669`, error `-0.071`, beating B1+B3's `-0.107` and A6's `-0.055` on
neither but close), while giving the WORST `f_coll` of any arm (`0.201x`, against the survival
product's own `0.567x`). Up-crossing alone is worse than the survival product on `f_coll`
(`0.360x` against `0.567x`) and overshoots the slope.

### 32.2 Why, and it is structural rather than a tuning failure

Every intervention tried in sections 25, 28 and 32 improves the slope by REMOVING weight, and
preferentially at low mass. So every one of them lowers `f_coll`. Tabulating the whole family in
one column makes it unmistakable:

| arm | `f_coll` /truth | slope error |
|---|---|---|
| A6 (no survival product) | 1.517 | -0.055 |
| correlated limit | 0.799 | +0.145 |
| as built | 0.567 | +0.260 |
| B1 | 0.494 | -0.265 |
| up-crossing | 0.360 | -0.177 |
| B3 | 0.245 | +0.296 |
| B1+B3 | 0.220 | -0.107 |
| ESP (up-crossing x peak) | 0.201 | -0.071 |

**`A6` is the ONLY arm that puts more mass into haloes than the truth. Everything else sits below,
and the ones with the best slopes sit lowest.** The truth needs `f_coll = 1` with slope `-1.60`;
the accessible family trades one against the other along a single direction.

**The specific reason the peak constraint cannot help here, and it is worth stating because it
invalidates the "B3 + up-crossing = ESP" identification.** In genuine excursion-set peaks the peak
constraint is a change of MEASURE -- one counts peaks per unit volume, with the `grad delta = 0`
constraint and a `|det H|` Jacobian, which can RAISE a number density. Our `peak_weight` is a
smooth gate in `[0, 1]` multiplying `p_l`. A factor in `[0, 1]` can only reduce a count. So
"up-crossing times our peak weight" is not Hahn & Paranjape's ESP; it is the up-crossing rate with
a suppression applied, and it cannot reproduce their result that ESP gives the correct NUMBER of
haloes. Implementing the real thing means the BBKS peak number density, not a weight -- a different
object, and the honest next step if this line is continued.

### 32.3 Where this leaves the B programme

The claim that "the survival product is the whole B programme" is **not supported**. Computing the
correlated-steps rate properly, with its analytic limit verified, moves the slope to the best value
yet and moves `f_coll` the wrong way. The one-mechanism reading of section 28 -- that the bracket
straddling the truth in both quantities means one correct explanation -- survives only in the weak
sense that the bracket does contain the truth; the mechanism that reaches it is A6, which is
"no survival suppression at all", and that is not a model so much as an upper bound.

**What the model needs is something that ADDS collapsed mass while leaving the slope near
`-1.6`, and nothing in the B1-B4 family does that.** The measured facts constraining it:
`f_coll` must roughly double from `0.567x`; the mean object mass is already right to 3% (S0.9);
the per-object mass labels are right to `0.12-0.17` dex (D2); and the abundance deficit is
`1.8x` and nearly mass-independent once the weight-removing interventions are switched off.

---

## Section 33 -- The HR seed: install done, one interactive step remains

Section 23.1 proved that 2LPTic gives bit-identical phases for a given `Seed` at any
`Nmesh`/`Nsample` below the coarser Nyquist, leaving exactly one unverified link: whether
`fiducial_HR` realization `i` uses `Seed = 5 + 10 i`. Closing it needs one ~2 KB `2LPT.param`.

Three things checked, in increasing cost:

* **A NERSC-local mirror**: `/global/cfs/cdirs/quijote` exists but is a NAME COLLISION -- it is a
  2017 radio-foregrounds project, group-restricted (`drwxr-x---`), not Villaescusa-Navarro's
  suite, which postdates it. Not a route.
* **A non-Globus download route**: the suite's own data-access page offers Globus and Binder
  only. No HTTP/wget path.
* **The client**: `globus-cli 3.43.0` is now installed at
  `/pscratch/sd/c/cjacobus/tools/globus-cli`, deliberately with `pip install --target` into an
  isolated directory rather than into the working conda environment, because it would otherwise
  have pulled in new `requests`, `urllib3`, `certifi`, `cryptography` and `click` alongside the
  pinned JAX stack. Invoke as
  `PYTHONPATH=/pscratch/sd/c/cjacobus/tools/globus-cli /pscratch/sd/c/cjacobus/tools/globus-cli/bin/globus`.

**What remains is one interactive OAuth device flow that cannot be completed non-interactively**:

    globus login
    globus ls c42757fe-d570-11e9-98e2-0a63aa6b37da:/fiducial_HR/0/ICs/
    globus transfer c42757fe-d570-11e9-98e2-0a63aa6b37da:/fiducial_HR/0/ICs/2LPT.param \
                    <local-endpoint>:/path/2LPT.param

`Seed 5` in that file closes section 23.1's proof and licenses using HR as the `1e13` truth;
anything else means HR phases do not transfer and the `1.35e13` scoping of section 23.2 stands
permanently rather than provisionally. The same login also unblocks the `Om_p`/`Om_m` fetch the
parked sigma_8 programme needs.

---

## Section 34 -- H0: the barrier was the defect, SMT was the wrong one, and neither gate parameter closes f_coll

### 34.1 Section 0 of the plan, verified numerically

S0.6 gives `sum_l p_l + prod_l (1 - g_l) = 1` pointwise, hence
`f_coll = mean_q [1 - prod_l (1 - g_l(q))]`. Measured both ways on the real field:

    f_coll from sum_l p_l           = 0.11121562
    f_coll from 1 - prod_l (1-g_l)  = 0.11121561      difference 1.0e-08

**Confirmed.** `f_coll` is a property of the GATES alone -- `g_l = Phi((delta_l - B_l)/tau_l)` --
and no redistribution of weight across levels can change it. The distribution sets the slope and is
free; the total is pinned by `(B_l, tau_l)`. That is the clean explanation for the single-direction
trade in section 32.2, and it retires the survival-product line: B1-B4 and the up-crossing rate
could only ever move `f_coll` by breaking normalisation, which is exactly what each of them did.

### 34.2 SMT is the wrong barrier for an FoF target, and plain spherical collapse is better

Evaluated on realization 1, which no fit ever touched (truth: `f_coll = 0.19762`, slope `-1.674`):

| barrier | free params | `f_coll`/truth | slope error | worst `|ratio-1|` |
|---|---|---|---|---|
| SMT (untuned, in use everywhere above) | 0 | 0.560 | +0.274 | 3.023 |
| **SC (`B = delta_c`)** | **0** | **0.771** | **+0.038** | **1.057** |
| CAL (fit on realization 2) | 3 | **0.852** | +0.121 | 2.137 |

**The predicted direction is confirmed.** SMT's `(a, beta, gamma)` are calibrated against
spherical-overdensity masses; the target is FoF at `b = 0.2`, whose masses run above SO
`M_200c`, so the appropriate barrier is LOWER and an SMT barrier on an FoF target should
under-produce collapsed mass. Replacing SMT's moving barrier (`2.03` at level 3 falling to `1.57`
at level 13) with a flat `delta_c = 1.686` raises `f_coll` from `0.560` to `0.771` and cuts the
slope error from `+0.274` to `+0.038` -- **inside the `0.076` seed-scatter floor on the truth's own
slope, on both seeds (`+0.038` and `-0.017`)**. With zero fitted parameters.

**So the mass-function tilt this file has chased since section 18 was the barrier, and specifically
SMT's moving term.** Every intervention in sections 25-32 was attacking the symptom.

### 34.3 CAL: what a free monotone barrier buys, and where it stops

CAL frees SMT's three parameters, keeping the same smooth monotone form, fit to the FoF mass
function on realization 2 and evaluated on realization 1. The fit returned
`a = 0.9175, beta = 0.0010, gamma = 2.9992` -- **`beta` driven to zero, i.e. the fit spent its
freedom flattening the moving term away**, landing on a near-constant barrier of `1.615` (against
`delta_c = 1.686`). That is an independent confirmation of SC's shape rather than a separate
result.

CAL transfers cleanly (`f_coll` `0.853` fitted, `0.852` transferred) and reaches the best `f_coll`
of any configuration -- but it degrades the slope relative to SC (`+0.121` against `+0.038`),
because its objective was rms in `ln n` across levels, not the gate quantity. **SC, with no fitted
parameters at all, beats CAL's three-parameter fit on both the slope and the worst per-level
ratio.**

**Gate H0 FAILS on the unfitted seed, and the two barriers fail on OPPOSITE criteria**: SC misses
`f_coll` (`0.771`, needs `>= 0.85`) while passing the slope; CAL passes `f_coll` (`0.852`, just)
while missing the slope (`+0.121`, needs `<= 0.10`). Neither clears both.

### 34.4 tau is not the next candidate -- it is not a lever at all

H0's registered prediction said to report which parameter the deficit sits in if CAL could not
reach `f_coll ~ 1`. Scanning a global multiplier on `tau_l` at all three barriers:

| barrier | `tau x1` | `tau x1.5` | `tau x2` | `tau x4` |
|---|---|---|---|---|
| SMT `f_coll`/truth | 0.562 | 0.916 | 1.452 | 3.636 |
| SMT slope error | +0.215 | +0.521 | +0.723 | +1.065 |
| SMT worst `|r-1|` | 1.33 | 10.24 | 29.49 | 143.2 |
| SC `f_coll`/truth | 0.772 | 1.121 | 1.634 | 3.725 |
| SC slope error | **-0.017** | +0.333 | +0.568 | +0.988 |

`tau` does raise `f_coll` -- `SC x1.5` overshoots to `1.121` -- but it destroys the mass function
doing it: the slope error goes `-0.017 -> +0.333` and the worst per-level ratio `0.49 -> 6.25`.
Widening the gates stops the levels separating, so the mass function flattens. **`tau` buys
amplitude at a catastrophic price in shape and is not a usable lever.**

**Answer to H0's question: the remaining deficit is in NEITHER gate parameter.** A free monotone
barrier caps at `f_coll = 0.85`; `tau` can exceed 1 only by wrecking the slope. Since section 34.1
proves `f_coll` depends on nothing else in a normalised first-crossing model, **the last ~15-23%
cannot be reached by this model class at all** -- it needs either a different gate variable
(the peak number density of section 32.2, which changes the counting measure) or an admission that
a `delta_l`-threshold model saturates here.

### 34.5 Recommended change, and what it does to everything above

**Adopt SC (`B = delta_c`) in place of SMT as the default barrier.** It is parameter-free, it
fixes the slope to within the seed-scatter floor on both seeds, it raises `f_coll` by `38%`, and
it cuts the worst per-level ratio nearly threefold. Every mass-function number in sections 18, 25,
28, 30 and 32 was computed on SMT and should be read as "with the wrong barrier".

**What this does to the S2/field-level results is NOT known and should not be assumed.** A free
coefficient per level absorbs any per-level RESCALING of `p_l`, so the overall normalisation
change is harmless there -- but a different barrier also changes the SPATIAL pattern of `p_l`
WITHIN each level (which cells cross, and how strongly), and no free coefficient absorbs that.
Whether S2b moves is an empirical question that needs the rerun, not an inference.

**Not adopted here, deliberately**: this changes `p_l` and therefore every collapse operator, so
promoting it means rebuilding the caches and re-running S2, S0.9 and D. That is the right next
step and it is a rerun, not a redesign -- but it should be done as one block with its own
verification, not folded in at the end of a session.

---

## Section 35 -- The SC rerun, and the residual is largely a mass-definition artefact

Three things this session, in the order they change the picture: the FoF/virial definition offset
(which retires section 34.4's saturation claim), the SC rerun of S2/S0.9/D, and a real bug the
deposit fix introduced.

### 35.1 The residual is mostly the truth's mass definition, not the model saturating

Section 34.4 concluded the last 15-23% of `f_coll` is unreachable by this model class. **That was
premature.** `delta_c = 1.686` is the spherical-collapse VIRIALIZATION threshold; the target is FoF
at `b = 0.2`, which over-links through filaments and returns masses ABOVE virial. The model is
therefore predicting `f_coll` in virial terms and being compared against a truth measured in FoF
terms.

Bounded from this data rather than from an assumed ratio, by rebuilding FoF at smaller linking
lengths. Bryan-Norman for `Omega_m = 0.3175` gives `Delta_vir = 103.5 rho_crit = 326.1 rho_mean`;
with the standard `b = 0.2 <-> Delta ~ 180 rho_mean` correspondence and `b ~ Delta^(-1/3)`, the
virial-equivalent linking length is `b_vir ~ 0.164`:

| `b` | n_halo | `f_coll(truth)` | / `f(b=0.2)` | SC model / truth |
|---|---|---|---|---|
| 0.164 (virial-equivalent) | 235393 | 0.16663 | 0.842 | **0.916** |
| 0.180 | 249970 | 0.18135 | 0.916 | 0.842 |
| 0.200 (standard) | 265783 | 0.19795 | 1.000 | 0.771 |

**Measured `r = M_FoF/M_vir = 1.187`.** Against a definition-matched truth the SC model sits at
`0.916` -- inside H0's `+-15%` bar on `f_coll`. So the residual is largely a definition artefact
and **section 34.4's "the model class saturates" is withdrawn**; what is left after the definition
correction is `8.4%`, not `23%`.

Stated with its own caveat: the `f_coll(b)` curve is measured and solid, but the mapping from `b`
to "virial" carries the convention's own uncertainty. At the milder `b = 0.18` the model sits at
`0.842`, just under the bar. So "the definition accounts for most of the residual" is supported;
"it accounts for all of it" is not. A definition-matched truth catalogue (Rockstar or SO) would
settle it outright -- Quijote ships them for some sets, but none are on this filesystem and the
route is the same blocked Globus login as section 33.

### 35.2 The SC rerun: S2b better, D unchanged, conditioning WORSE

Three predictions were registered before the rerun. One holds, one holds with a caveat, one is
refuted.

**Prediction 2 (S2b neutral or better) -- holds, with a caveat.** SC improves S2b on the three
targets whose mass range reaches below the ladder and costs a little on the ladder's own range:

| seed | target | SMT (0.40/0.62/0.80) | SC (0.40/0.62/0.80) | at k=0.62 |
|---|---|---|---|---|
| 1 | T_HEFT | 0.553/0.567/0.584 | 0.565/0.575/0.589 | worse 0.009 |
| 1 | T_all | 0.637/0.723/0.780 | 0.626/0.707/0.760 | **better 0.016** |
| 1 | T13 | 0.639/0.715/0.764 | 0.623/0.695/0.740 | **better 0.020** |
| 2 | T_all | 0.634/0.724/0.790 | 0.621/0.704/0.765 | **better 0.019** |
| 2 | T13 | 0.645/0.725/0.781 | 0.626/0.701/0.753 | **better 0.024** |
| 2 | T_HEFT | 0.540/0.555/0.579 | 0.552/0.564/0.584 | worse 0.009 |

Against `Delta_seed ~ 0.004`, the improvements are `4-6x` the error bar and the T_HEFT regression
is `~2x` it -- both real, the gains larger than the loss. **All four targets pass S2a, S2b and S2d
on both seeds.**

**Prediction 3 (D roughly unchanged) -- holds.** Per-particle scatter `0.343-0.421 -> 0.307-0.363`
dex (slightly BETTER), at centres `0.118-0.168 -> 0.109-0.168`, improvement factor `2.59 -> 2.43`,
completeness at 2 Mpc/h `0.445/0.638/0.845/0.883 -> 0.463/0.644/0.845/0.879`, purity
`0.87-0.91` either way. D2 still PASSES, D1 still fails its lowest bin.

**Prediction 1 (conditioning improves) -- REFUTED, and the sign of the reasoning was backwards.**
`cond(H+C)` goes `1.01e6 -> 1.23e6` on seed 1 and `1.12e6 -> 1.35e6` on seed 2, i.e. **20% WORSE**;
`cond(H)` is unchanged to the digit, correctly, since the HEFT basis contains no barrier. The
prediction argued that a flat barrier makes the level ordering purely a function of `delta_l`'s own
scale dependence, which is the physically correct ordering. That is true and it is exactly why
conditioning degrades: a MOVING barrier gives each level a different threshold, which
DIFFERENTIATES the levels, while a flat barrier leaves them differing only by smoothing scale and
therefore MORE collinear. **This matters for C1 and the sampler** -- section 26's 450x conditioning
advantage for C1 was measured under SMT and should be re-measured under SC before it is leaned on.

### 35.3 S0.9 under SC

| arm | `f_coll` /truth | `n_tot` /truth | mean object mass /truth |
|---|---|---|---|
| SMT as built | 0.567 | 0.549 | 1.032 |
| **SC as built** | **0.773** | **0.869** | 0.890 |
| SC + B1 (per-level `sigma_B`) | 0.718 | **0.985** | 0.729 |

Abundance goes `0.549 -> 0.869` from the barrier change alone. **SC + B1 lands the total abundance
at `0.985` of truth** -- but at a mean object mass of `0.729`, i.e. the right number of objects
that are 27% too light, so it is not a better model, just a different point on the same trade.
The `1.8x` deficit headline of section 30 becomes `1.30x` under SC, and `1.09x` once the
definition correction of section 35.1 is applied.

### 35.4 A real bug the deposit fix introduced, and what the verification missed

The first SC rerun crashed: `cannot reshape array of shape (152729, 1, 3) ... into shape (9, -1,
1, 3)`. DISCO-DJ's `scatter` reshapes by `chunk_size`, so the value must EXACTLY divide the
particle count -- and section 31's fix hard-coded `n // 8`, which divides `512^3` but not a halo
COUNT of `152729`.

**The verification in section 31 did not catch it because it only exercised the operator path**
(`n = 512^3`, divisible by anything) and never the target path, which deposits halo centres at
arbitrary `n`. Fixed with `_chunk_for(n)`: `None` below 4e6 particles (where chunking buys nothing
anyway) and the largest of `n/8, n/4, n/2` that divides exactly above it. The lesson is the
ordinary one -- a regression check that covers one call site of a changed function is not a
regression check for the function.

Also measured in passing: the SC S2 runs took `297` and `299` s against the SMT runs' `898` s, so
section 31's `9.1x` operator speedup shows up as a `3.0x` end-to-end speedup on the full S2
harness.

### 35.5 The peak-weight sharpness, re-checked under SC

`sharp` was scanned in section 24 against SMT-based operators and left at 1.0. SC changes `p_l`
everywhere underneath it, so the optimum could have moved; re-run as a three-point check rather
than assumed, both seeds, cross-fit:

| sharp | mean S2b ratio | vs `sharp = 1` | mean `Delta_seed` | S2b passes |
|---|---|---|---|---|
| 0.5 | 0.6579 | +0.0007 | 0.0033 | 8/8 |
| **1.0** | **0.6572** | -- | 0.0027 | **8/8** |
| 2.0 | 0.6643 | +0.0071 | 0.0021 | 8/8 |

**The optimum stays exactly on the default**, with the nearest alternative `+0.0007` against a mean
`Delta_seed` of `0.0027` -- the same structure section 24 found under SMT, and comfortably inside
the error bar. `sharp = 1.0` stands. (The whole curve also sits lower than SMT's, `0.6572` against
`0.6667`, consistent with the S2b table in section 35.2.)

### 35.6 Where this leaves the plan

Settled this session: the barrier is the defect and SC is the better one (sec 34); the remaining
`f_coll` gap is mostly the truth's own mass definition, `M_FoF/M_vir = 1.187` measured, leaving
`8.4%` rather than `23%` (sec 35.1); S2b improves where it matters and D is unchanged (sec 35.2-3);
`sharp` is unmoved (sec 35.5); and a `chunk_size` bug from section 31 is fixed (sec 35.4).

**Refuted this session**: that a flat barrier would improve conditioning. It degrades it 20%, for a
reason that is clear in hindsight -- a moving barrier differentiates the levels, a flat one leaves
them collinear. **C1's 450x conditioning advantage (sec 26) was measured under SMT and must be
re-measured before the sampler work leans on it.**

Still open and unstarted: H2 (an HOD-painted target, which must exist before H1 means anything),
H1 (the HOD-constrained refit on cached Gram matrices), H3 (`b_eff`), H4 (ladder extension watching
`b_1`), and H6 (the Globus login, which needs a human). Real ESP is deferred, and section 35.1
reduces the case for building it.

---

## Section 36 -- H2 and H1: the HOD shape is not identifiable from a field-level P_err objective

### 36.1 H2: the galaxy target, and a limit it exposes

`hs_h2_hod_target.py` paints a Zheng-form HOD onto Quijote's own FoF catalogue -- centrals
Bernoulli at the halo's periodic Eulerian COM, satellites Poisson on an NFW profile with Duffy
et al. (2008) concentration inside the Bryan-Norman virial radius -- and deposits the galaxies with
the same TSC kernel as every other field. Input parameters are written to a SEALED file the fit
does not read.

**`n_bar` was chosen from what the catalogue can support, not from what would be nice.** A
DESI-LRG-like `5e-4` is unreachable here at ANY `M_min`: the catalogue holds `2.66e-4 (Mpc/h)^-3`
haloes above 30 particles, and even `log M_min = 12.8` -- already below the 20-particle floor where
FoF stops being trustworthy -- saturates at `3.9e-4`. A CMASS-like `3e-4` IS reachable with `M_min`
safely above the floor, so that is the target: `log M_min = 13.3347`, `n_bar = 2.998e-4`,
208528 centrals and 91294 satellites, `f_sat = 0.304`. **This quantifies why the H6 Globus login is
load-bearing rather than tidy-up: LRG densities need the deeper catalogue.**

### 36.2 H1: the constrained refit, and three implementation faults found on the way

`b_l -> A N_gal(M_l) m_p / M_l`, scored on the cached Gram summary so each arm is a quadratic form.
Three faults, each found by the result looking wrong rather than by the code looking wrong:

1. **Bounds were computed and never passed to the optimiser.** The first run returned
   `log M_min = -18171` with `A = 2478` -- the mass scale and the amplitude trading against each
   other with nothing to stop them.
2. **The amplitude bound was far too narrow.** `N_gal m_p / M_l` is `0.005-0.017` here, so an O(1)
   coefficient needs `A ~ 100`, against a cap of `exp(3) = 20`. Every arm railed. Fixed by
   normalising the weight SHAPE (leaving the HOD content untouched) so `A` is genuinely O(1).
3. **The fitted optimum is not the optimum.** After both fixes the shape parameters still sat on
   their bounds -- and the decisive check below shows why: the objective is flat, so the optimiser
   slides to the edges and its "recovered" values are artefacts, not measurements.

### 36.3 The decisive check: the objective is flat in the HOD shape

Evaluating the fit objective at the SEALED TRUTH parameters, with the amplitude optimised
analytically at each point:

    J at the sealed truth   = 9.4748e11   (A = 21.20)
    J at the fitted optimum = 9.7058e11   (A = 20.18)
    J(truth)/J(fit)         = 0.976

**The truth fits BETTER than the optimiser's answer.** So the "recovered `M_min` is 1.17 dex high"
number the gate would have reported is an optimiser artefact and must not be quoted as a
measurement. Perturbing each parameter far off the truth, others held:

| parameter | moved to | `J / J(truth)` |
|---|---|---|
| `log M_min` | 13.00 / 13.70 | 1.0071 / 1.0519 |
| `sigma_logM` | 0.15 / 0.70 | 1.0003 / **0.9916** |
| `log M_1` | 13.70 / 14.50 | **0.9755** / 1.0697 |
| `alpha` | 0.60 / 1.50 | 1.0857 / **0.8521** |
| `kappa` | 0.30 / 2.00 | 1.0073 / **0.9880** |

Large excursions in every parameter move the objective by `0.3%` to `9%`, and for four of the five
there is a direction that IMPROVES on the truth. `sigma_logM` and `kappa` are essentially
unconstrained (`<1%` over their whole plausible range).

**Verdict: the field-level `P_err` objective does not constrain the HOD shape.** This is the
brief's own "H1 passes, H2 fails" branch -- the HOD form absorbs error rather than describing
physics -- but with a sharper diagnosis than the branch anticipated: it is not that the fit
recovers WRONG parameters, it is that the objective cannot distinguish them at all.

The mechanism is collinearity. The ten collapse operators are smoothed versions of one field
(`cond = 3.4e3` for the collapse-only basis), so many different `b_l` shapes produce nearly the
same model field; the HOD shape maps into a `b_l` shape, and the data cannot separate them.

**On the arms themselves**, `HOD+A` reaches `P_err` ratios of `1.275 / 1.255 / 1.234` against free
coefficients at `k = 0.40 / 0.62 / 0.80` -- so the six-parameter constraint costs about 25% in
residual power, real but not catastrophic. The fixed-amplitude `HOD` arm is structurally
handicapped (a contrast target gives the model no way to set its own normalisation) and should not
be read as a physical result. `HOD+A+S` is reported but its white term is a SCORING parameter, not
an operator, and it trivially lowers `P_err` by construction.

### 36.4 What would make an HOD measurable here

Not more optimiser effort -- the objective is flat, so a better optimiser finds a flatter answer.
Either a basis with less collinearity, or an objective that is actually sensitive to the mass
dependence: mass-split target samples, two tracer densities fitted jointly, or a direct
halo-level constraint alongside the field-level one. **H3's `b_eff` test remains well posed and
is the right next measurement**, since it asks whether the mass-dependence matters for the phases
at all rather than trying to measure it.

---

## Section 37 -- H3 passes, C1 survives, and H1 passes once it is asked on the right basis

### 37.1 H1, corrected twice: the 25% penalty was an artefact of the basis

Section 36.2's `HOD+A` arm cost 25% in `P_err` against free coefficients. That was measured on the
COLLAPSE-ONLY basis, where the ten collapse coefficients carry all the freedom there is -- and a
second fault compounded it: `bvec_from_theta` set the HEFT coefficients to ZERO, so the `H+C` run
was silently identical to the collapse-only one. In the joint basis the HEFT operators must keep
FREE coefficients while only the collapse block is HOD-constrained; for fixed `theta` that is a
linear problem, so it is now solved exactly (profiled out) at each step rather than searched.

Scored against the shot-noise floor `1/n_bar = 3335 (Mpc/h)^3`, which is the right instrument --
`2 Delta_seed` answers "is this difference real", and the question is "does it matter":

| basis | k | `P_err` free | `P_err` HOD+A | free / (1/n) | HOD+A / (1/n) | **extra** |
|---|---|---|---|---|---|---|
| C (collapse only) | 0.40 | 1836 | 2341 | 55.1% | 70.2% | **15.1%** |
| C | 0.62 | 1528 | 1917 | 45.8% | 57.5% | 11.7% |
| **H+C (production)** | **0.40** | **1725** | **1733** | 51.7% | 52.0% | **0.25%** |
| H+C | 0.62 | 1462 | 1468 | 43.8% | 44.0% | 0.18% |
| H+C | 0.80 | 1266 | 1269 | 38.0% | 38.0% | 0.08% |

**GATE H1: PASS on the production basis.** Replacing ten free collapse coefficients with five HOD
parameters plus one amplitude costs `0.25%` of the noise budget at `k = 0.40` and less above it.
So the original question -- can the bias terms be dropped for something physically grounded --
is **yes, for phases**, and the cost is far below anything that matters for inference.

**Two honest caveats on the numbers, both of which cut against an over-clean reading.** First, the
absolute `P_err` here is `1725 (Mpc/h)^3`, i.e. **38-52% of the shot-noise floor** -- the forward
model's own residual is a substantial fraction of the noise budget, which is a statement about the
model's accuracy and is unaffected by the HOD question either way. Second, the HOD parameters
still rail against their bounds (`sigma_logM = 0.05`, `log M_1 = 15.5`, `alpha = 2.5`,
`kappa = 3.0`), exactly as section 36.3's flatness predicts. **The constraint is nearly free AND
the parameters are unmeasured; those are consistent, not contradictory.**

That combination is the useful position: the HOD shape is a properly-bounded marginalised
NUISANCE, not a measurement, and -- because `P_err` cannot distinguish shapes -- the inferred
phases do not depend on which shape is chosen. The tracer model is not a source of systematic
error in phase reconstruction.

### 37.2 H3: mass-dependent incompleteness does not bias the effective bias

`b_eff = sum_l N_gal(M_l) n_l b(M_l) / sum_l N_gal(M_l) n_l`, with `b(M)` from Tinker et al. (2010)
at `Delta = 200 rho_mean` -- an external fit neither side can bias -- and `N_gal` at the sealed H2
parameters. A UNIFORM incompleteness cancels exactly in this ratio; only a TILT survives it.

Per-level completeness under SC runs `0.750, 0.737, 0.725, 0.697, 0.671, 0.631, 0.673, 0.721,
0.960, 1.359` from level 4 to 13 -- so there IS a tilt. Weighted into the effective bias:

    b_eff(model) = 2.15065
    b_eff(truth) = 2.14618
    ratio        = 1.00209     (+0.21%)

**GATE H3: PASS** (`|ratio - 1| = 0.0021` against `Delta_seed = 0.004`). Under SC the residual
incompleteness tilt moves the effective bias by two parts in a thousand. This is the channel where
a mis-specified tracer model could have injected a real systematic into `sigma_8`, and it does not.
**Combined with 37.1, the HOD question is closed for phase inference.**

Worth noting why this passes now: SMT's mass-function slope error was `+0.274`; SC's is `+0.038`
and `-0.017` on the two seeds, both inside the `0.076` seed-scatter floor. The barrier fix is what
turned a tilted incompleteness into a uniform one.

### 37.3 C1's conditioning advantage survives, at 394x

Section 35.2 refuted the prediction that a flat barrier would improve conditioning -- `H+C` goes
`1.01e6 -> 1.23e6`. But that is `H+C`'s ABSOLUTE conditioning, not C1's relative advantage.
Measured under SC on the same Gram matrix:

| arm | n_op | cond |
|---|---|---|
| H | 5 | 3.791e3 |
| C0 | 10 | 3.427e3 |
| **C1** | **11** | **3.427e3** |
| C2 | 12 | 5.793e4 |
| H+C | 15 | 1.348e6 |

`cond(H+C)/cond(C1) = 393.5x`, against the SMT-era `450x`. **The ill-conditioning lives in MIXING
HEFT with the collapse ladder, not in the ladder itself** -- C0 and C1 sit at `3.4e3`, adding
`O_s2` costs a factor of 17, and the full basis another factor of 23. So C1 remains the attractive
sampler arm, with `394x` rather than `450x`, and section 26's figure should be quoted at the
corrected value.

### 37.4 The S2 trade, reported as a trade

Section 35.2 quoted SC's S2b gains and losses but a reader who cares about massive haloes deserves
the number that applies to them. **SC costs `0.009` at `k = 0.62` on T_HEFT -- the target whose
mass range the core levels actually cover -- while gaining `0.016-0.024` on the three targets
reaching below the ladder.** Against `Delta_seed ~ 0.004` the gains are `4-6x` the error bar and
the loss is `~2x`, so both are real and the trade is favourable on aggregate; but it IS a trade,
and a paper leading with the ladder's own mass range gets the slightly worse number.

---

## Section 38 -- H1b: a mass split makes the HOD identifiable, and what it identifies is the model's own error

The H2 catalogue split by host halo mass at `1e14` (200703 galaxies below, 99119 above), one HOD
fitted jointly to both sub-samples with shared `theta` and shared amplitude, same Gram machinery,
no new operator fields. Because a collapse level IS a mass, the split restricts the level sum:
`b_l^(s) = A N_gal(M_l) (m_p/M_l) 1[M_l in bin s]`.

### 38.1 The split works -- but only if the sub-samples are NOT given their own nuisances

Run first exactly as section 37.1 does it, with HEFT coefficients profiled out PER SUB-SAMPLE, the
split made things WORSE: `alpha` moved the objective by 15% in the single-sample case and only
2.9% here. The reason is structural and worth stating as a design rule. **Four free HEFT
coefficients per sub-sample can match each bin's amplitude independently, which absorbs exactly
the relative amplitude the mass split exists to expose.** The leverage the split creates is then
handed straight back to the nuisances.

With the per-sub-sample freedom removed (`HS_SHARE=1`, `O_1` still pinned), the registered
prediction is confirmed:

| parameter | `J/J(truth)` at the low end | at the high end | verdict |
|---|---|---|---|
| `log M_min` | 0.9875 | 1.0485 | weak |
| `sigma_logM` | 0.9961 | 1.0109 | **flat** |
| **`log M_1`** | **1.0792** | **0.9114** | **CONSTRAINED** |
| **`alpha`** | **0.8587** | **1.3836** | **CONSTRAINED** |
| `kappa` | 0.9889 | 1.0169 | **flat** |

`log M_1` and `alpha` -- the two parameters that set the satellite ratio between mass bins -- move
the objective by `8-38%`, against the `0.3-9%` of the single-sample case where nothing was
constrained. `sigma_logM` and `kappa` stay flat at the `~1%` level. **Exactly as predicted, and it
answers H1b's question: the HOD shape IS identifiable in principle here, through a mass split, and
the machinery to do it costs two targets and no new fields.**

### 38.2 But the minimum is not at the truth, and that is the more useful result

`J(truth)/J(fit) = 1.2595`: the fitted optimum is 26% BETTER than the sealed input, and it sits on
the bounds (`log M_min = 12.5`, `log M_1 = 15.5`, `alpha = 2.5`, `kappa = 3.0`). So the parameters
are now identifiable AND the identified values are wrong.

That is not a contradiction and the mechanism is already measured. Section 37.2 found the model's
per-level completeness runs `0.750, 0.737, 0.725, 0.697, 0.671, 0.631, 0.673, 0.721, 0.960, 1.359`
from level 4 to 13 -- a real tilt, harmless for `b_eff` because it nearly cancels in a ratio, but
NOT harmless here: the mass split is precisely a measurement of the relative amplitude between mass
bins, which is the one quantity that tilt corrupts. **A satellite-ratio parameter fitted this way
absorbs the surrogate's own mass-function error and reports it as galaxy occupation.**

**So the honest verdict on measuring an HOD with this construction: identifiable, not yet
accurate.** The route to accuracy is not a better optimiser or a finer split; it is the per-level
completeness, i.e. the same mass-function work sections 34-35 improved and did not finish. Until
that tilt is below the level of the occupation signal, a mass-split HOD fit measures the model.

**This does not disturb section 37's conclusion for phases.** There the HOD is a marginalised
nuisance whose shape the data cannot distinguish, the constraint costs `0.25%` of the noise budget,
and `b_eff` is right to `0.21%`. Measuring an HOD and using one as a nuisance are different asks,
and this construction currently supports the second and not the first.

---

## Section 39 -- H4: the ladder extension is inconclusive as designed, and why that is itself informative

`CORE_LEVELS` was extended downward through levels 3, 2, 1, 0, -1, -2 -- ordinary ladder levels,
merely excluded -- with `O_1` UNPINNED so its coefficient could be watched. Fitted against the H2
galaxy target under SC:

| lowest level | n_op | `b_1` | `b_1 / b_1(4)` | J | cond |
|---|---|---|---|---|---|
| 4 | 15 | 0.1934 | 1.000 | 6.6318e11 | 2.20e6 |
| 3 | 16 | 0.1761 | 0.911 | 6.7285e11 | 2.47e6 |
| 2 | 17 | 0.1982 | 1.025 | 6.8113e11 | 2.72e6 |
| 1 | 18 | 0.3329 | 1.722 | 6.7329e11 | 2.88e6 |
| 0 | 19 | 0.5812 | 3.006 | 6.6258e11 | 2.94e6 |
| -1 | 20 | 0.7582 | 3.921 | 6.5975e11 | 2.99e6 |
| -2 | 21 | 0.8061 | 4.169 | 6.6377e11 | 3.04e6 |

Neither predicted branch happened: `b_1` does not fall toward the diffuse-matter floor, and it is
not unchanged -- **it QUADRUPLES, while `J` moves by 0.2%.** A coefficient that moves fourfold
while the objective does not move is not a measurement of anything.

**The cause is collinearity with `O_1` itself**, measured directly: the weighted cross-correlation
of each collapse level with the matter field is `0.957` at level 4, `0.954` at 6, `0.929` at 8,
`0.885` at 10 and `0.665` at 13 -- and the ADDED levels have `sigma = 0.86-1.89` Mpc/h, i.e.
`0.44-0.97 dx`, essentially unsmoothed, so their collapse fields approach the matter field even
more closely. Adding them gives the fit a set of directions nearly parallel to `O_1`, and the
coefficients trade along that degenerate direction freely. `cond` rising `2.2e6 -> 3.0e6` says the
same thing.

**So H4's question is not answered by this test, and `b_1` must not be quoted as evidence either
way.** The script's verdict logic has been corrected to detect this case rather than mislabel it
(it first reported "essentially unchanged" for a 4.17x move).

**What the flat `J` does establish, and it is the useful half.** If `O_1` were standing in for mass
below the ladder's floor, adding six levels reaching down to `1.86e12` would have IMPROVED the fit.
It does not -- `J` is flat to `0.2%` across the whole extension. **So the low-mass truncation is
not what `O_1` was covering.** Combined with section 26's measurement that dropping `O_1` makes the
model worse than HEFT alone on the dense targets, the practical position is that `O_1` cannot be
dropped and a longer ladder does not replace it -- but the mechanism is something other than the
truncated low-mass end, and this test does not identify it.

A cleaner version of H4 would need to break the degeneracy first: orthogonalise each new level
against `O_1` before adding it, or watch the fitted MODEL FIELD's projection onto `O_1` rather than
a coefficient in a near-singular basis. Also worth recording: levels below 4 carry S0.3 translation
covariance of `1.1e-4` to `6.2e-3` against the core's `1.4e-5`, so extending the ladder downward
has a real accuracy cost independent of this result.

---

## Section 40 -- Push 1: 72% of P_err is the target's own sampling noise, and the sub-Poisson oddity is resolved

Section 37.1's `P_err = 1725` was measured against a target built with centrals drawn Bernoulli and
satellites drawn Poisson -- one sampled realisation, whose own discreteness is inside `P_err` by
construction. So the target was rebuilt as its EXPECTED field (`N_cen(M)` as a fractional weight at
each halo centre, satellites as a smooth NFW weight over 16 rotated directions x 4 radial
quantiles, 17.3M weighted points) and both were fitted with the same basis and conventions.

| k | `P_err` sampled | `P_err` expected | noise = difference | `W^2/n_bar` | noise / Poisson | model / (1/n) |
|---|---|---|---|---|---|---|
| 0.179 | 1875.9 | 516.1 | 1359.7 | 3231.3 | 0.421 | 15.5% |
| **0.358** | **1725.2** | **483.3** | **1241.8** | 2937.2 | **0.423** | **14.5%** |
| 0.569 | 1462.4 | 439.3 | 1023.0 | 2419.3 | 0.423 | 13.2% |
| 0.717 | 1266.2 | 421.5 | 844.7 | 2001.1 | 0.422 | 12.6% |
| 0.903 | 1008.5 | 385.4 | 623.2 | 1477.7 | 0.422 | 11.6% |

**At `k = 0.4`, of `P_err = 1725`, the target's own sampling noise is `1242` (72%) and the model's
actual error is `483` (28%).** The model contributes `14.5%` of `1/n_bar`, not `52%`.

### 40.1 The `W^2/n_bar` oddity, resolved

Section 37.1 flagged that `P_err = 1725` sits BELOW `W^2/n_bar ~ 2870`, which should be impossible
for a Poisson target against a deterministic model. The decomposition measures the target's noise
directly: it is `0.421, 0.423, 0.423, 0.422, 0.422` of Poisson across five k-bins.

**The target is sub-Poissonian at `0.42x`, and the ratio is constant in `k` to three decimals** --
which is the signature of a genuine white sub-Poisson noise rather than a window convention error.
The cause is halo exclusion: the sample is 70% centrals, one per halo, so the galaxy field inherits
the halo field's exclusion. No bug; a real property of the tracer.

### 40.2 What this does to r_W, and the double-count it exposes

With `P_sig ~ 3700` at `k = 0.4`:

| noise model | N | `r_W` |
|---|---|---|
| sampling noise only (the floor) | 1242 | **0.865** |
| **sampling + model error (correct)** | **1725** | **0.826** |
| Poisson `1/n_bar` only | 3335 | 0.725 |
| `1/n_bar` + lumped `P_err` | 5060 | 0.650 |

**The model's own cost in phase fidelity is `0.865 -> 0.826`, a `4.6%` relative loss** -- not the
`10.4%` the lumped estimate gives. That estimate is wrong twice over, and both errors are the
reason the decomposition was blocking for S7:

1. **It double-counts.** `P_err` already CONTAINS the target's sampling noise, so adding it to
   `1/n_bar` counts that noise twice.
2. **It uses Poisson where the target is `0.42x` Poisson**, overstating the floor by `2.4x`.

Together the lumped form overstates the noise by `5060/1725 = 2.9x`.

### 40.3 Consequence for S7, stated as a rule

**S7's likelihood must use `P_err(expected)` plus an explicit sampling-noise term, never the lumped
`P_err`** -- and the sampling-noise term must carry the measured `0.42x` sub-Poisson factor rather
than `1/n_bar`. Written the naive way the likelihood would down-weight the data by nearly `3x` and
the reconstruction would be needlessly poor, in a way that would look like a model failure.

Where this lands between the three outcomes Push 1 was set up to distinguish: `72%` sampling noise
against `28%` model error is closest to the first -- **the model is good and the phase premise
largely survives, with a galaxy-target footnote** -- but the model's `4.6%` is not nothing, and
"forward-model accuracy is irrelevant for phases" is too strong for galaxy targets. The honest
statement is that the forward model costs a few per cent of recoverable phase fidelity, which is
worth closing but does not reorder the programme.

---

## Section 41 -- Pushes 2 and 3: the tilt is shallow where it is measured, and `O_1` is 98.3% redundant

### 41.1 Push 2 -- the completeness tilt, with counts and Poisson errors

| level | `M_l` | `N_halo` | completeness | Poisson err |
|---|---|---|---|---|
| 4 | 3.73e13 | 77880 | 0.750 | 0.003 |
| 6 | 9.80e13 | 25437 | 0.725 | 0.005 |
| 8 | 2.52e14 | 7684 | 0.671 | 0.008 |
| 9 | 4.04e14 | 3701 | **0.631** | 0.010 |
| 10 | 6.43e14 | 1520 | 0.673 | 0.017 |
| 11 | 1.03e15 | 560 | 0.721 | 0.030 |
| 12 | 1.65e15 | **153** | 0.960 | 0.078 |
| 13 | 2.64e15 | **36** | 1.359 | 0.227 |

**Over the eight levels with `N_halo >= 300` the completeness runs `0.631 - 0.750`, a range of
`0.119`** -- a shallow U with its minimum at level 9, not the `0.728` range the full table
suggests. So section 38.2's precondition is met and **a smooth two-parameter correction in `l` is
defensible** over the well-measured range.

**But the two count-limited levels are NOT simply noise**, and that should be said rather than
assumed away: level 12 sits `3.4 sigma` and level 13 `2.9 sigma` above the well-measured mean, and
they rise monotonically. With only two points at ~3 sigma each this is suggestive rather than
established, but it is a trend, not scatter, so a correction fitted over levels 4-11 should not be
extrapolated to 12-13 -- exactly the standing rule this file carries about fitted operators being
evaluated outside their fitting domain.

### 41.2 Push 3 -- H4 answered without a fit

Regressing `O_1` on the span of the collapse levels, one linear solve on the Gram matrix, no
coefficients to be degenerate:

| span | `R^2` | `1 - R^2` |
|---|---|---|
| all 10 levels | 0.983122 | **0.016878** |
| levels 4-8 only | 0.964835 | 0.035165 |
| levels 9-13 only | 0.865931 | 0.134069 |

**The collapse ladder spans `98.31%` of the matter field's weighted power; `1.69%` is independent
of it.** This is the fit-free answer section 39 could not get: `O_1` is NEARLY REDUNDANT, and
section 26's finding that dropping it makes the model worse than HEFT alone is therefore a
statement about that `1.69%` residual -- a far sharper question than "`O_1` is load-bearing".

It also explains section 39's failure directly: with the ladder spanning 98.3% of `O_1`, adding
levels that are themselves nearly unsmoothed gives the fit directions almost parallel to `O_1`, so
`b_1` can move `4.17x` while the model field barely changes. The degeneracy was structural, and
the `1 - R^2` formulation sidesteps it because it asks about the SPAN rather than about
coefficients.

For the HOD route the practical reading is that `O_1` cannot simply be dropped, but what it
supplies is small and now quantified, so "HOD + one matter operator" carries a `1.69%` correction
rather than an open-ended one.

---

## Section 42 -- Push 6: the completeness correction does not work, and the measurement that says why

### 42.1 The correction, and its null result

`as_contrast` subtracts the mean but does NOT divide by the total, so an operator's amplitude is
proportional to that level's own `sum p_l`. A model under-producing level `l` by `c_l` therefore
yields an operator `c_l` too weak, and the HOD-constrained coefficient should carry `1/c_l`. Push 2
established the precondition (the tilt is a shallow `0.119`-wide dip over the eight well-measured
levels), so the correction was applied in two variants: `clamp` (measured `c_l` on levels 4-11,
HELD at the level-11 value for the two count-limited levels, avoiding both untrustworthy values and
extrapolation) and `raw` (measured everywhere, to show the sensitivity).

| quantity | uncorrected | clamp | raw |
|---|---|---|---|
| `log M_min` offset | +0.1794 | **+0.1319** | +0.1286 |
| `log M_1` offset | +1.4 (bound) | +1.4 (bound) | +1.4 (bound) |
| `alpha` offset | +1.5 (bound) | +1.5 (bound) | +1.5 (bound) |
| `kappa` offset | +2.0 (bound) | +2.0 (bound) | +2.0 (bound) |
| `J(truth)/J(fit)` | 1.2595 | 1.2546 | 1.2061 |

**The correction does essentially nothing.** `log M_min`'s offset improves by `0.05` dex, every
other parameter stays pinned at the same bound, and the objective gap barely moves. **Section
38.2's hypothesis -- that per-level completeness is the route to an accurate mass-split HOD -- is
NOT supported.**

The caveat attached to the proposal is exactly why: dividing an abundance rescales an operator's
AMPLITUDE and does not change WHICH SITES received weight.

### 42.2 Push 6b: the level-to-mass mapping is compressed by a factor of two

So the mapping itself was measured -- for each level, the true host halo mass of every Lagrangian
cell, histogrammed with that cell's own `p_l` as the weight:

| level | `log M_l` (label) | weight in haloes | `<log M_true>` | offset | rms width | width / spacing |
|---|---|---|---|---|---|---|
| 4 | 13.572 | 0.622 | 13.869 | **+0.297** | 0.403 | 1.88 |
| 6 | 13.991 | 0.761 | 14.059 | +0.068 | 0.400 | 1.87 |
| 8 | 14.401 | 0.815 | 14.307 | -0.095 | 0.403 | 1.88 |
| 10 | 14.808 | 0.785 | 14.535 | -0.273 | 0.436 | 2.04 |
| 13 | 15.422 | 0.750 | 14.778 | **-0.644** | 0.502 | 2.35 |

Two things, and both are larger than anything the completeness tilt could explain:

1. **Each level's weight is spread over `0.40-0.50` dex against a level spacing of `0.214` dex --
   about two levels.** Adjacent levels overlap heavily, and no per-level rescale can unmix them.
2. **The label range is twice the range it should be.** Level labels span `13.57 - 15.42` (1.85
   dex) while the weighted mean true masses they actually select span `13.87 - 14.78` (0.91 dex).
   The mapping is compressed by `2.0x`, with the labels over-stating mass at the top of the ladder
   and under-stating it at the bottom.

This is consistent with, and much larger than, section 27's D2 result. D2 measured `0.118-0.168`
dex scatter at proto-halo CENTRES -- the best-case sites -- while this measures over ALL weighted
cells, most of which are not centres. The factor `~2.7` between them is the price of the weight
being spread rather than concentrated.

### 42.3 What this changes

**The mass-split HOD fit cannot be made accurate by any per-level amplitude correction**, and that
closes Push 6 as a route. What it would take is a narrower level-to-mass mapping -- either weight
concentrated closer to proto-halo centres (which is what the peak condition of section 15 does, and
its sharpness is already at its optimum), or a ladder whose levels are spaced wider than the mixing
width, i.e. `> 0.4` dex rather than the current `0.214`. **A coarser ladder is the concrete,
untested option**, and it is cheap to test since it only changes which levels are used.

**None of this disturbs the phase result.** Sections 37 and 40 stand: the HOD constraint costs
`0.25%` of the noise budget, `b_eff` is right to `0.21%`, and the model contributes `4.6%` of
recoverable phase fidelity. A compressed mass mapping matters for MEASURING an HOD and not for
using one as a marginalised nuisance -- which is the position sections 37-38 already settled.

### 42.4 The coarser ladder, tested: it does not deliver an accurate HOD either

Section 42.3 named a coarser ladder as the concrete untested option, since mixing spans `~0.42` dex
against a spacing of `0.214`. Tested by striding the level list:

| ladder | levels | spacing | `J(truth)/J(fit)` | `log M_min` offset | constrained |
|---|---|---|---|---|---|
| stride 1 | 10 | 0.214 dex | 1.2595 | +0.179 | `log M_1`, `alpha` |
| stride 2 | 5 | 0.419 dex | **1.3344** | -0.431 | `log M_min`, `log M_1`, `alpha` |
| stride 3 | 4 | 0.625 dex | **1.0677** | +0.792 | `log M_1`, `alpha` |

**It does not work, and the reason is a structural tension rather than a tuning miss.** Widening
the spacing past the mixing width does bring the objective's minimum much closer to the truth in
VALUE (`J(truth)/J(fit)` `1.2595 -> 1.0677` at stride 3), which is the right direction -- but it
also removes levels, and the mass split needs levels to have leverage. At stride 3 the low-mass bin
contains a single level, and the recovered parameters are further from the input than ever
(`log M_min` off by `+0.79` dex) while `alpha` still moves the objective by 40%.

So: **mixing wants a coarse ladder, leverage wants a fine one, and neither end of that trade
produces an accurate HOD.** Combined with 42.1's null result for the amplitude correction, both
routes section 38.2 and 42.3 identified are now closed.

**The standing position on measuring an HOD with this construction: identifiable in principle
(section 38.1), not accurate by any of the three corrections tried (per-level completeness,
coarser spacing, or both).** What remains untried is narrowing the level-to-mass mapping itself
rather than working around it -- concentrating weight nearer proto-halo centres -- and section 15's
peak condition is already the mechanism for that, already at its optimum sharpness (section 24,
re-confirmed under SC in 35.5). That suggests the mapping width is close to what this construction
can do, and an accurate HOD needs a different site definition rather than a different ladder.

**Unchanged by all of this: the phase result.** Sections 37, 40 and 41 do not depend on the HOD
being measurable, only on it being usable as a nuisance, and that was settled.

---

## Section 43 -- S7 preflight: the metrics, the per-arm noise model, and the ceiling S7 cannot beat

S7 is a weekend run (a forward evaluation is `~100 s`; a MAP anneal is hundreds of iterations), so
the pieces that must be right before launching were built and checked rather than discovered
mid-run.

### 43.1 The metrics, against their analytic limits

`r`, `A` and `cos dphi` are reported separately and never collapsed. Checked on data where the
answer is known:

| test | `|r - expected|` | `|A - expected|` | `|cos - expected|` |
|---|---|---|---|---|
| perfect model (`s_hat = s`) | 0 | 0 | 0 |
| pure amplitude rescale x1.37 | 0 | 0 | 0 |
| pure phase rotation 0.3 rad | 0 | 0 | 0 |

All exact to machine zero. **A pure amplitude rescale moves `A` alone and leaves `cos dphi` at 1; a
pure phase rotation moves `r` and `cos dphi` to `cos(0.3)` and leaves `A` at 1.** That is the
channel separation the whole S7 design rests on -- the prediction that a coherent transfer deficit
lands in the amplitude channel and not the phase channel -- demonstrated on the estimator itself
before it is pointed at real data.

### 43.2 The per-arm noise model, and an asymmetry caught before it did damage

Section 40 established that the lumped `P_err` double-counts, so each arm needs
`N(k) = 0.42 W^2(k)/n_bar + P_err_expected(k)` with its OWN `P_err_expected`.

**The first version of this preflight got that wrong in a way worth recording.** It took H+C's
`P_err` from Push 1 (measured against the EXPECTED-field target) while computing H's and C1's
against the SAMPLED target, whose `P_err` still contains the target's own sampling noise. That is
precisely the asymmetric-arms error the S7 design forbids, and it inflated H+C's apparent advantage
fourfold -- the spread in `r_W` at `k = 0.4` read `0.0717` asymmetric against `0.0181` once all
three arms were measured against the same expected-field target. Fixed by caching the expected
field in Push 1 and pointing every arm at it; the rebuilt H+C value agrees with Push 1's to
`3.4e-8`.

| arm | k | `P_err` | `0.42 W^2/n_bar` | `N_tot` | `P_sig` | `r_W` |
|---|---|---|---|---|---|---|
| H | 0.358 | 796.0 | 1241.0 | 2036.9 | 5616.1 | 0.8566 |
| C1 | 0.358 | 624.3 | 1241.0 | 1865.2 | 5616.1 | 0.8664 |
| H+C | 0.358 | 483.3 | 1241.0 | 1724.3 | 5616.1 | 0.8747 |

### 43.3 The ceiling, and what it says about the arms

| k | H | C1 | H+C |
|---|---|---|---|
| 0.179 | 0.9151 | 0.9209 | 0.9274 |
| **0.358** | **0.8566** | **0.8664** | **0.8747** |
| 0.569 | 0.8191 | 0.8265 | 0.8399 |
| 0.717 | 0.7998 | 0.8043 | 0.8205 |

No reconstruction can beat these. Two things follow for S7:

1. **The arms differ by `0.018` in `r_W` at `k = 0.4`** -- that is the size of the effect gate S7b
   is asking about, and it is small. S7 will need two noise realisations per arm to resolve it,
   which the gate already requires.
2. **C1 sits much closer to H+C than to H** (`0.8664` against `0.8747` and `0.8566`), recovering
   `54%` of the H-to-H+C gap. Combined with its `394x` better conditioning (section 37.3) and
   roughly half the operator cost (five HEFT operators dropped, one kept), **C1 looks like the
   better production arm on the cost-accuracy trade, not merely the better-conditioned one.** That
   is a stronger case than section 26 could make, and it rests on a symmetric comparison.

### 43.4 What remains before S7 can run

The preflight settles the metrics, the noise model and the ceiling. What it does not build is the
differentiable chain `s -> delta_L -> PM -> operators -> likelihood` as a single `jax.grad`-able
function -- the operators are differentiable (S0.5 traced 42 primitives and found no discrete
operation) and the PM is, but they have never been wired end to end. At `~100 s` per forward and
`~250 s` per forward-plus-gradient, a 500-iteration MAP is `~35` hours per arm, so the Wiener warm
start and `k_max` annealing are what make it a weekend rather than a week -- and the cost per
iteration is now known rather than guessed.

## Section 44 -- The SC figures: mass function, real/redshift space, the galaxy field, and a slab bug that had hidden the Fingers of God

Three figures at the adopted configuration (`raw` centroid, Hessian peak weight, spherical-collapse
barrier, seed 2), plus the question they were asked to settle: does swapping the barrier move the
two-point statistics? It does not, and the slab convention that the redshift-space figure had been
drawn on turns out to have been wrong since it was first made.

### 44.1 The barrier fixed the mass function and left P(k) alone

`results/p_suite/hs_sc_hmf_and_pk.png`. Panel (a) is `n_model(M)/n_FoF(M)` per ladder level with
Poisson bars from the FoF counts; panels (b) and (c) are `P_model/P_target` and `r(k)` for the
production H+C basis against `T_HEFT`, SMT against SC, with the OTHER realization's curve drawn as
a band so the size of the barrier effect can be read against the size of the noise it has to beat.

| | low `M` (3.7e13) | high `M` (2.6e15) | slope error | `f_coll` |
|---|---|---|---|---|
| SMT | 0.463 | 2.564 | +0.274 | 0.560 |
| SC  | 0.750 | 1.359 | +0.038 | 0.771 |

`P_model/P_target` is not stored in the S2 JSON, but `T = X/P_t` and `r = X/sqrt(P_t P_m)` make
`(T/r)^2 = P_m/P_t` an exact identity; the plotting code cross-checks it against the independent
route `P_m = P_err + (2T-1) P_t`, which shares no algebra with it, and asserts agreement to `1e-10`.

| `k` | `P_ratio` SMT | SC | SC$-$SMT | seed 1 $-$ seed 2 | `r` SMT | SC |
|---|---|---|---|---|---|---|
| 0.045 | 0.8874 | 0.8880 | +0.0006 | +0.0423 | 0.9767 | 0.9760 |
| 0.179 | 0.8157 | 0.8211 | +0.0054 | +0.0190 | 0.9105 | 0.9081 |
| 0.358 | 0.7721 | 0.7794 | +0.0073 | $-$0.0059 | 0.8570 | 0.8537 |
| 0.717 | 0.6386 | 0.6431 | +0.0045 | $-$0.0142 | 0.8254 | 0.8235 |

Over the whole band the barrier moves the amplitude by at most `0.0223` and the phase by `0.0033`,
against seed-to-seed spreads of `0.2639` and `0.1567` -- `11.8x` and `47x` larger. **The answer to
"does the new collapse change the P(k) ratio" is no, by a margin of more than an order of
magnitude.** The absolute level (`P_ratio` from 0.89 at low `k` to 0.64 at high `k`) is the
least-squares fit declining to reproduce the halo target's own shot noise; it is the same under
both barriers and is not a barrier effect.

### 44.2 The honest cost, stated next to the win

SC is very slightly WORSE than SMT on the gate quantity, in both spaces, at every `k` checked:

| space | `k` | `P_err(H+C)/P_err(H)` SMT | SC |
|---|---|---|---|
| real | 0.358 | 0.7583 | 0.7743 |
| real | 0.717 | 0.8640 | 0.8758 |
| rsd  | 0.358 | 0.8349 | 0.8575 |
| rsd  | 0.717 | 0.8860 | 0.9132 |

Two to three percentage points, consistent in sign, and already consistent with section 35's
finding that SC is better on 3 of 4 S2b targets while costing 20% in conditioning. The trade being
made is explicit: a parameter-free barrier that gets the mass function right, against a fitted one
that buys a couple of points of residual power. Nothing here re-opens that decision; it records
what it cost.

### 44.3 A slab bug: the redshift-space figure had been averaging the Fingers of God away

`hs_rsd_fog_compare.py` built its slabs as `field[:, :, iz0:iz1].mean(axis=2)` with `LOS = 2` --
that is, it averaged ALONG the line of sight and plotted the two transverse axes. The figure then
labelled its vertical axis "z (line of sight)" and its caption said knots smear vertically. They
could not: the smearing had been integrated out before the image was made.

Caught by measuring rather than by looking. The in-plane first-difference rms along the two image
axes, on the OLD slabs:

| field | `d/d(axis0)` | `d/d(axis1)` | ratio |
|---|---|---|---|
| real, truth | 7.739 | 7.691 | 1.006 |
| rsd, truth | 6.013 | 5.955 | 1.010 |

Isotropic to 1% in redshift space, which is exactly what a LOS-averaged slab must give. The
redshift-space row differed from the real-space row by an overall amplitude (`std` 8.01 -> 6.34)
and nothing directional.

Fixed by taking the slab thin along a TRANSVERSE axis (`x`), leaving `(y, z)` in the image plane
with `z` the line of sight, and rerunning (284 s). On the new slabs:

| field | `d/dy` | `d/dz` | ratio |
|---|---|---|---|
| real, truth | 6.509 | 6.476 | 1.005 |
| rsd, truth | 3.015 | 1.049 | **2.873** |
| rsd, HEFT | 2.510 | 0.705 | **3.563** |
| rsd, H+C | 2.633 | 0.746 | **3.527** |

`results/p_suite/hs_rsd_slices_real2_raw_pwhessian_sc.png` now shows the vertical streaking it
always claimed to. The previously published `hs_rsd_slices_real2_raw_pwhessian.png` (SMT, old slab)
is superseded, not corrected -- it was drawn on the wrong plane.

A real result falls out of the fix, one the figure could not previously have shown: **both models
smear harder along the line of sight than the truth does** (3.56 and 3.53 against 2.87). Normalised
against each field's own real-space gradient, `d/dz` drops by `0.162` for the truth and `0.126`/
`0.128` for HEFT/H+C -- the per-level `sigma_FoG(M_l)` the surrogate applies is closer to the truth
than HEFT's single global `5.0` Mpc/h, but both over-suppress LOS structure. Not chased here.

### 44.4 The galaxy field, where the surrogate is worth more than it is on halos

`investigations/hs_galaxy_field_fit.py` fits the same two bases, with S2's own fit imported rather
than re-implemented (constant `b_i` over `k < K_FIT`, `O_1` pinned, band-balanced weight, `1e-3`
second-difference smoothness on the collapse coefficients), to the Zheng-HOD galaxy field painted
on the truth halos. Target is the EXPECTED field, per Push 1; the Poisson-sampled field is carried
alongside and scored too, because the gap between the two IS the sampling noise.

| `k` | `P_err(H+C)/P_err(H)` expected | sampled | `r` H | `r` H+C |
|---|---|---|---|---|
| 0.090 | 0.556 | 0.813 | 0.9832 | 0.9907 |
| 0.179 | 0.587 | 0.831 | 0.9654 | 0.9799 |
| 0.358 | 0.607 | 0.844 | 0.9402 | 0.9642 |
| 0.569 | 0.632 | 0.848 | 0.9208 | 0.9503 |
| 0.717 | 0.675 | 0.859 | 0.9079 | 0.9378 |

Mean ratio over `k > 0.02` is `0.609`, minimum `0.511` at `k = 0.045`. **The collapse operators
remove ~39% of HEFT's residual power on the galaxy field** -- and the right comparison for that
number is the SAME harness's halo targets under the same barrier, where the mean over the same `k`
range is `0.564` (`T_HEFT`) and `0.643` (`T13`). The galaxy field sits between them. So the
surrogate carries over to the observable essentially undiminished; it is not worth more there, and
the first version of this paragraph said it was, by comparing against the `0.73-0.75` ratios from
the REDSHIFT-space harness, whose halo-member target (an `N_MIN` particle cut) is a different
target from S2's `T_HEFT` and not comparable to it. The phase improvement is the cleaner statement:
`r(0.4)` goes `0.940 -> 0.964`, and `r(0.72)` goes `0.908 -> 0.938`.

Two caveats kept in front of the number, not behind it. The same ratio against the SAMPLED field is
`0.81-0.86`, and the difference between the two columns is entirely the target's own shot noise,
which no model predicts -- quoting the sampled number as the model's performance would understate
it, and quoting it as the observable gain would overstate what an actual survey gets. And
`cond(H+C) = 1.35e6` against `cond(H) = 3.79e3`, so the galaxy fit sits on the same collinear basis
section 37 measured; `b_delta` moves `0.859 -> 0.469` between the two bases for that reason, and is
not a bias measurement on the larger basis.

**And the barrier question, asked again on the observable, comes out the other way.** Refitting
the same galaxy target under the retired SMT barrier (`HS_GALFIT_real2_raw_pwhessian.json`, the
identical script with `HS_BARRIER=smt`):

| `k` | `P_err(H+C)/P_err(H)` SMT | SC | SC $-$ SMT | `r(H+C)` SMT | SC |
|---|---|---|---|---|---|
| 0.090 | 0.5691 | 0.5556 | $-$0.0135 | 0.9905 | 0.9907 |
| 0.358 | 0.6201 | 0.6069 | $-$0.0132 | 0.9634 | 0.9642 |
| 0.717 | 0.6992 | 0.6747 | $-$0.0245 | 0.9357 | 0.9378 |
| 0.903 | 0.7479 | 0.7236 | $-$0.0243 | 0.9156 | 0.9182 |

Mean over `k > 0.02`: `0.609` (SC) against `0.624` (SMT). **SC is better at every `k` on the galaxy
field, by 1-2.5 percentage points -- the OPPOSITE sign from the 2-3 points it costs on the halo
targets in sec 44.2.** Not large enough on its own to decide anything, and one seed, but it points
the same way the mass function does and it does so on the field the science case actually uses. The
two signs are not in tension: the halo targets are a mass-selected cut whose abundance SMT was
fitted to reproduce, while the HOD weights by mass across the whole ladder, which is where getting
the mass function's SLOPE right should help and does.

`results/p_suite/hs_galaxy_field_real2_raw_pwhessian_sc.png` shows the sampled field, the expected
field, and both fits on one colour scale, with the SMT curve drawn alongside SC in panel (a). The fitted maps are smooth minimum-variance predictions
of a point process and read correctly only against the expected field; that is stated on the
figure.

### 44.5 Files

New: `investigations/hs_galaxy_field_fit.py` (host-side, 41 s -- the cached operator `npz` means no
dynamics rerun), `investigations/hs_plot_sc_hmf_pk.py`, `investigations/hs_plot_galaxy_field.py`.
Modified: `investigations/hs_rsd_fog_compare.py` (transverse slab, `slab_axis`/`los` recorded in the
`npz`), `investigations/hs_plot_rsd_slices.py` (axis labels, and the anisotropy ratio computed in
the script rather than asserted in prose). Data: `HS_GALFIT_real2_raw_pwhessian_sc.json`,
`hod_fit_slabs_real2_raw_pwhessian_sc.npz`, `rsd_slabs_real2_raw_pwhessian_sc.npz` (rebuilt),
`HS_RSD_FOG_res512_real2_raw_pwhessian_sc.json`.

## Section 45 -- Galaxy slices in real and redshift space, with the collapse basis standing alone

`investigations/hs_galaxy_rsd_fit.py` + `hs_plot_galaxy_rsd_slices.py`. Section 44 fitted the
galaxy field in real space with HEFT and with HEFT+collapse. This adds the two arms it left out:
the COLLAPSE BASIS ALONE, which is the only arm that can say whether the surrogate needs HEFT at
all, and REDSHIFT space, where the surrogate's one structural advantage -- it knows each site's
mass, therefore each site's Fingers-of-God width -- is supposed to pay.

### 45.1 The target, and why it had to be rebuilt rather than reloaded

The cached HOD field has no velocities, so there is nothing to put a galaxy in redshift space
with. The target is therefore rebuilt: `M_min` re-solves deterministically for the same `n_bar` on
the same catalogue and the same `HS_SEED_HOD` reproduces the same centrals, satellite counts and
NFW offsets. **Verified, not assumed** -- the rebuilt real-space field agrees with the cached one
to `5.3e-8` relative (`corr = 1.000000000000`), which is float32 storage noise, so it is the same
realisation to the bit. The sealed-truth file was not read.

Velocities come from Quijote's own z=0 particle velocities, never from a dispersion model: a
central takes its halo's mean member LOS velocity, and a satellite takes that plus a draw from
**that halo's own measured member dispersion** (`sigma_1D` = 94-1671 km/s, median 275). So the
target's Fingers of God are the real ones, halo by halo. `f_sat = 0.304`, true galaxy LOS shift
rms `4.393` Mpc/h against the model's `3.383`.

**One consequence to keep in front of the numbers: this target is the SAMPLED catalogue, not the
expected field.** It has to be -- velocities attach to individual galaxies. So every `r` here is
depressed by the target's own shot noise and is NOT comparable to sec 44.4's expected-field
numbers (`r(0.4) = 0.964` there against `0.887` here for the same basis). Comparisons WITHIN this
section are all against the same target and are fair.

### 45.2 Real space: the collapse basis beats HEFT on its own

| `k` | `P_err` H | C | H+C | `r` H | C | H+C |
|---|---|---|---|---|---|---|
| 0.090 | 2362.8 | **2130.5** | 1932.3 | 0.9590 | **0.9631** | 0.9666 |
| 0.179 | 2248.1 | **2037.2** | 1875.8 | 0.9182 | **0.9272** | 0.9322 |
| 0.358 | 2043.5 | **1836.3** | 1725.0 | 0.8644 | **0.8825** | 0.8870 |
| 0.569 | 1724.7 | **1527.6** | 1462.1 | 0.8300 | **0.8530** | 0.8576 |
| 0.717 | 1474.9 | **1300.4** | 1266.0 | 0.8121 | **0.8358** | 0.8399 |

**Ten collapse operators alone beat five HEFT operators alone at every `k` measured, by 9-12% in
`P_err`.** Adding HEFT on top of them buys a further 3-8%, much less than the 9-12% the collapse
operators buy on top of HEFT. This is a stronger statement than any H+C-versus-H comparison can
make: the surrogate is not a correction to HEFT, it is a basis that stands on its own, and it is
the better of the two. `cond(C) = 3.43e3` -- the same value sec 37 measured, and `394x` better
conditioned than `H+C`, so the standalone basis is also the numerically well-posed one.

### 45.3 Redshift space: the halo-calibrated widths over-smear a galaxy sample, predictably

HEFT's one global width is chosen by scanning and taking the minimum `P_err`, as always. **It
comes out at `sigma_FoG = 0`,** monotonically worse at every larger value tested (`1.300e4` at 0,
`1.326e4` at 2, `2.050e4` at 8). The PM's own dispersion already suffices for this sample; HEFT
has nothing left to add.

The collapse widths came from a table measured on halo MEMBER particles, every one of which
carries the full intra-halo dispersion. A galaxy sample is 70% centrals, which carry none. So the
table should be too large here, and it is -- the `gamma` scan on the whole table:

| `gamma` | 0.00 | 0.25 | 0.50 | 0.75 | 1.00 |
|---|---|---|---|---|---|
| sum `P_err`(0.2<k<1) | 1.2290e4 | 1.1991e4 | **1.1598e4** | 1.1662e4 | 1.2254e4 |

At the table's own scaling the mass-resolved widths are worth essentially nothing (`1.2254e4`
against `1.2290e4` for no added width at all); at `gamma ~ 0.5` they are worth 5.6%. **And the
scaling is not a free parameter: if only satellites carry dispersion, adding a fraction `f_sat` of
galaxies with variance `sigma^2` and `1 - f_sat` with none gives effective variance
`f_sat sigma^2`, i.e. a width `sqrt(f_sat) sigma`. Here `sqrt(f_sat) = sqrt(0.304) = 0.552`,
against a scanned optimum of `0.50` on a grid of spacing `0.25`.** The prediction lands on the
measured optimum. (Coarse grid; consistent, not a precision test.)

`results/p_suite/hs_galaxy_rsd_slices_real2_raw_pwhessian_sc.png` shows the un-rescaled version,
and the over-smearing is visible rather than merely tabulated: the collapse-alone redshift-space
panel is a field of vertical blobs where the target has compact galaxies with modest fingers.

### 45.4 With the widths the satellite fraction predicts, HEFT stops adding anything

Rerun with `HS_GAMMA=fsat`, i.e. `gamma = sqrt(f_sat) = 0.5518` supplied by the HOD's own satellite
fraction rather than by the scan. It scores `1.1566e4`, **better than every point on the scan grid,
including the grid's own best at `gamma = 0.50` (`1.1598e4`)** -- so the parameter-free prediction
is not merely consistent with the optimum, it sits inside it.

Redshift space at that scaling:

| `k` | `P_err` H | C | H+C | `r` H | C | H+C |
|---|---|---|---|---|---|---|
| 0.090 | 2380.2 | 2125.8 | **1970.6** | 0.9630 | 0.9672 | **0.9695** |
| 0.179 | 2385.8 | 2103.0 | **1990.6** | 0.9126 | 0.9249 | **0.9278** |
| 0.358 | 2141.6 | 1879.6 | **1860.5** | 0.8178 | **0.8459** | 0.8450 |
| 0.569 | 1735.6 | **1543.9** | 1547.7 | 0.7391 | **0.7730** | 0.7715 |
| 0.717 | 1444.1 | 1311.0 | **1305.9** | 0.6975 | 0.7289 | **0.7302** |

Two things, and the second is the one worth keeping.

**The rescaling is what turns the surrogate's FoG advantage from negative to positive.** At the
table's own scaling, collapse-alone at `k = 0.717` is WORSE than HEFT (`1515.6` against `1444.1`,
`r` `0.6821` against `0.6975`) -- the over-smearing costs more than the mass resolution buys. At
`sqrt(f_sat)` it is better on both (`1311.0`, `r = 0.7289`). The per-mass width is a real
advantage, but only once it is asked about the right population.

**Above `k ~ 0.35`, the collapse basis alone equals HEFT+collapse.** `1879.6` against `1860.5`,
`1543.9` against `1547.7` (collapse-alone lower), `1311.0` against `1305.9`; `r` agrees to `0.001`
and goes the collapse basis's way at two of the three. Fifteen operators do what ten do. Combined
with 45.2's real-space result, **the surrogate is not a correction to HEFT; in redshift space
beyond `k ~ 0.35` it makes HEFT redundant.** `cond(C) = 4.08e3` in redshift space against
`3.43e3` in real space -- the standalone basis stays well conditioned in both.

The honest limits: one seed, one HOD, one `n_bar`; the target is a single Poisson realisation, so
every `r` here is depressed by its shot noise and only within-section comparisons are fair; and
`sqrt(f_sat)` is a leading-order argument that ignores the centrals' own (small, non-zero) velocity
offset from their halo's bulk motion. The scan grid has spacing `0.25`, so "the prediction beats
the grid" is a statement about a coarse grid.

### 45.5 Files

New: `investigations/hs_galaxy_rsd_fit.py` (`HS_GAMMA` in {`table`, `fsat`}; 337 s and 355 s for
the two runs), `investigations/hs_plot_galaxy_rsd_slices.py`. Data: `HS_GALRSD_real2_raw_pwhessian_
sc.json` and `..._sc_gfsat.json`, `galrsd_slabs_real2_raw_pwhessian_sc{,_gfsat}.npz`. Figures:
`results/p_suite/hs_galaxy_rsd_slices_real2_raw_pwhessian_sc_gfsat.png` (the headline) and
`..._sc.png` (the same eight panels at the un-rescaled widths, kept because the over-smearing is
visible in it).

## Section 46 -- A second realisation, and the mass function in the `Stat_Plots` house style

### 46.1 Seed 1 reproduces every conclusion in sec 45

`hs_galaxy_rsd_fit.py` rerun on realisation 1 (its FoF catalogue already existed, so no rebuild).
The HOD solves to `log10 M_min = 13.3347` on its own catalogue, `f_sat = 0.302` against seed 2's
`0.304`, so `sqrt(f_sat) = 0.5493` against `0.5518` -- the width prediction is itself stable across
realisations, which it had to be for the argument to mean anything.

Real space, `P_err` (seed 1, with seed 2 in brackets):

| `k` | H | C | H+C |
|---|---|---|---|
| 0.179 | 2232.7 (2248.1) | **2035.4** (2037.2) | 1891.3 (1875.8) |
| 0.358 | 2035.8 (2043.5) | **1861.5** (1836.3) | 1755.7 (1725.0) |
| 0.717 | 1464.1 (1474.9) | **1310.0** (1300.4) | 1278.9 (1266.0) |

Redshift space at `gamma = sqrt(f_sat)`:

| `k` | H | C | H+C | `r` H | C | H+C |
|---|---|---|---|---|---|---|
| 0.179 | 2334.4 | 2088.3 | **1968.9** | 0.9151 | 0.9260 | **0.9290** |
| 0.358 | 2117.6 | 1889.6 | **1849.9** | 0.8200 | 0.8453 | **0.8456** |
| 0.569 | 1718.0 | 1547.5 | **1540.7** | 0.7417 | **0.7722** | 0.7721 |
| 0.717 | 1435.5 | 1312.3 | **1305.6** | 0.6988 | 0.7277 | **0.7296** |

Every claim in sec 45 holds on the second seed, and mostly to the third digit:

* HEFT's scanned global FoG width is again exactly `0`, monotonically worse at every larger value.
* `sqrt(f_sat) = 0.5493` again scores better than every point on the scan grid (`1.1580e4` against
  the grid's best `1.1611e4` at `0.50`).
* Collapse-alone again beats HEFT-alone at every `k` in both spaces.
* Above `k ~ 0.35` in redshift space, collapse-alone again equals all fifteen operators
  (`1889.6` against `1849.9`, `1547.5` against `1540.7`, `1312.3` against `1305.6`; `r` agreeing to
  `0.0003` at `k = 0.358` and `0.0001` at `k = 0.569`).

`cond(C)` is `3.91e3` real / `4.64e3` redshift, against seed 2's `3.43e3` / `4.08e3` -- the same
order, the standalone basis is well conditioned on both. Figure:
`results/p_suite/hs_galaxy_rsd_slices_real1_raw_pwhessian_sc_gfsat.png`.

**Two seeds is an agreement, not an error bar.** Nothing here estimates a variance; what it rules
out is that sec 45 read a single realisation's accident.

### 46.2 The mass function, in the reference house style

`investigations/hs_massfunc_seeds.py` + `hs_plot_massfunc_prd.py` ->
`results/p_suite/hs_massfunc_prd_sc.{png,pdf}`. Same figure grammar as `~/KALEIDO/Stat_Plots.ipynb`'s
mass-function panel -- log-log `dn/dlog10 M`, the N-body target dotted underneath and the model
solid on top in the same colour, `cmocean.phase` colours, a marker legend for the series and a line
legend for which is which. The colour axis carries the REALISATION rather than the redshift,
because this model has one output epoch and two realisations rather than the reverse.

The extraction reuses `hs_h3_beff_and_cond.py`'s formulas unchanged (model
`n_l = sum(p_l) 8^n_dec m_p / (M_l V)`; truth = FoF counts in the geometric bin
`[sqrt(M_l M_{l-1}), sqrt(M_l M_{l+1}))`), and is **verified rather than believed**: seed 2
reproduces that script's own cached output to `6.3e-8` relative in the model and exactly in the
truth.

| `log10 M` | `N_FoF` s2 / s1 | model/truth s2 | s1 |
|---|---|---|---|
| 13.572 | 77880 / 77819 | 0.750 | 0.753 |
| 13.991 | 25437 / 25781 | 0.725 | 0.718 |
| 14.401 | 7684 / 7670 | 0.671 | 0.671 |
| 14.808 | 1520 / 1551 | 0.673 | 0.650 |
| 15.216 | 153 / 138 | 0.960 | 0.993 |
| 15.422 | 36 / 19 | 1.359 | 2.299 |

**The two realisations agree to 0.1-1.6% over the six well-populated levels, so the SC deficit is a
systematic and not scatter** -- which is what sec 44's single-seed mass-function figure was
implicitly assuming and had not shown.

**An inversion worth recording: at the top two levels the MODEL is the more stable of the two.**
Seed-to-seed `|ratio - 1|` is `0.072` and `0.120` for the model against `0.109` and `0.895` for the
truth. That is not a defect in the FoF catalogue; it is what the two objects are. The model
predicts a smooth expectation over a probability field, while the catalogue at those masses is a
Poisson draw of 19-36 objects. Poisson bars on the dotted curves are the one addition to the
borrowed style, and they are what makes this readable rather than looking like a model failure at
the high-mass end.

New files: `investigations/hs_massfunc_seeds.py` (52 s for both seeds),
`investigations/hs_plot_massfunc_prd.py`. Data: `HS_MASSFUNC_SEEDS_sc.json`,
`HS_GALRSD_real1_raw_pwhessian_sc_gfsat.json`,
`galrsd_slabs_real1_raw_pwhessian_sc_gfsat.npz`.

## Section 47 -- Closing the abundance gap: it is the truth's halo definition, not the model's proto-halo ID

The question put to this session was whether to close the remaining abundance gap by changing the
proto-halo identification or the late-time linking length. The answer the measurement gives is
**the linking length, and specifically not as a tuning knob** -- the value that closes most of the
gap is derived from the barrier, not fitted to the residual. `investigations/hs_abundance_gap.py`
(+ `hs_plot_abundance_gap.py`, `results/p_suite/hs_abundance_gap_real2.png`).

### 47.1 Why the model side is the wrong place to look first

Section 32 already exhausted it, and the direction is the problem, not the size: every mechanism
tried on the identification -- per-level barrier scatter, the peak weight, the correlated limit,
Musso-Sheth up-crossing, excursion-set peaks -- improves the mass-function SLOPE by REMOVING
weight, and therefore lowers `f_coll` further. The gap is a DEFICIT of abundance. Nothing in that
family moves toward it. Section 34 then showed why: `f_coll` depends only on the gates
`g_l = Phi((delta_l - B_l)/tau_l)`, verified to `1.0e-8`, so the identification machinery
downstream of the gates cannot move it at all. Modifying it until the abundance matched would also
be tuning to the outcome, which this programme's own constraints forbid.

### 47.2 What the truth's definition is worth, measured

The model's barrier is `B = delta_c = 1.686`, a VIRIALIZATION threshold. The truth it is scored
against is FoF at `b = 0.2`, which is a different object and over-links relative to it. Two changes
to the truth, neither of them fitted: re-link at `b_vir = 0.164` (the length whose enclosed
overdensity matches Bryan-Norman `Delta_vir = 326` at this cosmology, computed in H0C, catalogue
already cached), and apply the Warren et al. (2006) FoF sampling correction `N -> N(1 - N^-0.6)`,
which has no free parameter. Model held fixed throughout; `n_model` is read unchanged.

Seed 2, averaged over the eight well-populated levels (`10^13.6` to `10^15`):

| truth definition | mean `n_model/n_FoF` | slope error | gap closed |
|---|---|---|---|
| `b = 0.200` (as scored until now) | 0.701 | $-$0.030 | -- |
| `b = 0.200` + Warren | 0.758 | $-$0.065 | 19% |
| `b = 0.180` | 0.785 | +0.019 | 28% |
| `b = 0.164` ($b_{\rm vir}$) | 0.875 | +0.060 | **58%** |
| `b = 0.164` + Warren | 0.945 | +0.024 | **82%** |

("Gap closed" = `(mean - 0.701)/(1 - 0.701)`. Slope error is `d log10 n/d log10 M` of the model
minus that of the truth over the same eight levels; the model's is `-1.4851`.)

**The single largest term in the abundance gap is that the truth was linked at a length the model's
own barrier does not describe.** Re-linking at the barrier's own virial overdensity closes 58% of
it, with no change to the model and no fitted quantity -- and it does so without trading slope for
normalisation, which is what every model-side mechanism in sec 32 did.

### 47.3 The honest reading, including where this leans on an extrapolation

**`b = 0.164` alone is the defensible number: 0.701 -> 0.875.** The Warren correction is on
weaker ground here and should not be quoted as if it were on the same footing: it was calibrated
for FoF at `b = 0.2` specifically, so applying it at `b = 0.164` is an extrapolation of a published
fit outside its own calibration. At `b = 0.2`, where it IS calibrated, it is worth 19% on its own.
The `0.945` figure is the two stacked and is suggestive, not established.

What remains after `b = 0.164` is real and is NOT normalisation: the ratio runs `0.83` at
`10^13.6`, flat to `0.83` at `10^14.6`, then rises through `0.90`, `1.11`, `1.43` -- a spread of
`0.28` across the fit range, with the model over-producing the rarest objects. That is a shape,
and it is the part of the gap that genuinely belongs to the model. `b` cannot fix it: moving `b`
shifts the whole curve nearly rigidly (compare the three curves in panel b), which is exactly why
`b` is the right lever for the normalisation and the wrong one for the tilt.

**Reproduced on a second realisation.** The `b = 0.164` and `b = 0.180` catalogues were built for
seed 1 as well (208 s and 215 s) and the whole table repeats to the third decimal:

| truth definition | seed 2 | seed 1 |
|---|---|---|
| `b = 0.200` | 0.701 | 0.701 |
| `b = 0.180` | 0.785 | 0.783 |
| `b = 0.164` | 0.875 | 0.876 |
| `b = 0.164` + Warren | 0.945 | 0.947 |

with slope errors `+0.060`/`+0.063` at `b = 0.164` and `+0.024`/`+0.029` with Warren. So this is a
property of the definition, not of a realisation. Figure for seed 1:
`results/p_suite/hs_abundance_gap_real1.png`.

Remaining caveat: the top two levels are 153/138 and 36/19 halos, so their large ratios carry the
Poisson weight sec 46 measured, not evidence about the model -- and they are exactly where the two
seeds disagree (`1.43` vs `1.76` at level 12, `2.88` vs `5.46` at level 13 under `b = 0.164`).

### 47.4 The experiment this actually points at

Both levers above are conversions applied to an FoF catalogue to approximate a threshold the
barrier states directly. The clean version is to stop converting and **build a spherical-overdensity
catalogue at `Delta = Delta_vir = 326` on the same particles** -- that is the definition
`B = delta_c` encodes, it removes the `b`-conversion and the Warren extrapolation at once, and it
makes the comparison definitional rather than approximate. Not built here. Until it exists, report
the mass function against BOTH `b = 0.2` (the community default, and what secs 44-46 used) and
`b = 0.164` (the barrier-matched one), and never quote one without the other.

New file: `investigations/hs_abundance_gap.py`. Data: `HS_ABUNDANCE_GAP_sc.json`. Figure:
`results/p_suite/hs_abundance_gap_real2.{png,pdf}`.

## Section 48 -- The spherical-overdensity catalogue, and the abundance gap essentially closing

Section 47.4 named the experiment: stop converting an FoF catalogue into an approximation of the
threshold the barrier states, and build that threshold's own object. `investigations/hs_so_catalog.py`
does it; `hs_so_massfunc.py` scores the mass function against it.

### 48.1 Construction

`Delta_vir = 326.05` times the MEAN matter density, read from H0C where it came from Bryan-Norman
at this cosmology -- the same number that produced `b_vir = 0.164`, so this is that definition in
its direct form. Everything is in particle units, so no mass convention enters: with
`n_bar = N_tot/V`, `R_Delta` is the LARGEST radius satisfying
`N(<R) >= Delta_vir n_bar (4/3) pi R^3`, and `M_Delta = N(<R_Delta) m_p`.

Three choices, stated rather than buried:

* **Seeds** are FoF groups (`b = 0.164`, `N >= 30`): 235,393 of them. A genuine peak-seeded finder
  would split clumps that FoF bridges and find slightly more halos; this is the construction's main
  approximation.
* **Centring** is shrinking spheres on each group's own members (12 passes, radius shrinking by
  0.75, floored at 0.25 Mpc/h), fully vectorised -- no Python loop over 235k groups, 29 s. This is
  what keeps a bridged group's centre out of the vacuum between its two clumps.
* **Growth** queries the global periodic KD-tree to `1.6 R_Delta^est` and takes the OUTERMOST
  crossing. Only **26 halos (0.01%)** reached the edge of that search radius, so it is not binding.

De-duplication then drops any halo whose centre lies inside a more massive halo's `R_Delta` --
`235,393 -> 201,168` surviving halos. Total build: **121 s** (77 s of it the tree).

### 48.2 The result

| truth definition | mean `n_model/n_truth`, `10^13.6`-`10^15` | slope error | `f_coll` truth |
|---|---|---|---|
| FoF `b = 0.200` | 0.701 | $-$0.030 | 0.1979 |
| FoF `b = 0.164` | 0.875 | +0.060 | 0.1667 |
| **SO `Delta_vir = 326`** | **0.987** | +0.052 | **0.1459** |

Per level, against SO: `0.975, 0.953, 0.935, 0.911, 0.924, 0.937, 1.027, 1.238` over the eight
well-populated levels, then `1.73` and `3.26` at the two count-limited ones (85 and 15 halos).

**Against the object its own barrier describes, the model's abundance is 1.3% low on average and
within 9% at every level from `10^13.6` to `10^14.8`.** At the level of the collapsed fraction it
now slightly OVERSHOOTS: `f_coll(model) = 0.1527` against `f_coll(SO) = 0.1459`, a ratio of
`1.047`, where against FoF `b = 0.2` it read `0.771`. Nothing in the model changed between those
two numbers.

**So the normalisation half of the "mass function FAILS" verdict that stood from sec 18 through
sec 32 was a statement about the truth's halo definition, not about the surrogate.** What it was
really measuring is that FoF at `b = 0.2` assigns about 36% more mass to halos than a virial sphere
does at this cosmology (`0.1979` vs `0.1459`), and the model was being charged for the difference.

**What does NOT close is the tilt**, and it is now the whole of the residual: the ratio is flat at
`0.91-0.98` to `10^14.8` and then rises to `1.24` at `10^15` -- the model over-produces the rarest
objects. The slope error against SO is `+0.052`, larger than against FoF `b = 0.18` (`+0.019`),
so the definition change does not flatter the slope; it isolates it. That tilt is the part of the
mass function that genuinely belongs to the model, and it is what any further work on the barrier
or the identification should be aimed at.

### 48.3 What this construction does not do

* **Seeded from FoF, so a bridged pair gives one seed.** Re-seeding from `b = 0.2` (much more
  bridged) is the control for this.
* **No unbinding.** The spheres include unbound material, which is standard for SO and is a real
  difference from e.g. a Rockstar catalogue.
* **Exclusive.** De-duplication removes halos inside a larger `R_Delta`, so these are host halos,
  not sub-halos -- the right convention to compare against a proto-halo model, but a convention.
* Single realisation (seed 2), and the top two levels are 85 and 15 halos, so their `1.73`/`3.26`
  carry the Poisson weight sec 46 measured.

New files: `investigations/hs_so_catalog.py`, `investigations/hs_so_massfunc.py`. Data:
`so_catalog_real2_b0.164.npz`, `HS_SO_CATALOG_real2.json`, `HS_SO_MASSFUNC_real2_b0.164.json`.
Figure: `results/p_suite/hs_abundance_gap_real2.png` (the SO curve is the dash-dotted one, sitting
on unity where the FoF curves sit at 0.70-0.88).

### 48.4 The seeding control: the bridging worry is worth 1.5%

The one real approximation in 48.1 is that seeds come from a percolation catalogue, so a pair of
clumps FoF bridges enters as one seed. Re-running the identical SO construction seeded instead
from FoF `b = 0.2` -- which bridges far more aggressively, 265,783 seeds against 235,393 -- bounds
that:

| seeding | SO halos | `f_coll(SO)` | mean `n_model/n_SO` | slope error |
|---|---|---|---|---|
| FoF `b = 0.164` | 201,168 | 0.1459 | 0.987 | +0.052 |
| FoF `b = 0.200` | 197,559 | 0.1434 | 1.002 | +0.045 |

**A 13% change in the number of seeds moves the answer by 1.5%**, and moves it toward unity rather
than away. The shrinking-sphere centring plus the `R_Delta` de-duplication are evidently doing the
work they were put there to do: the two seedings converge on nearly the same set of objects
(201,168 against 197,559, a 1.8% difference) regardless of how aggressively the seed catalogue
bridged. So the SO result is not an artifact of seeding from FoF, and the headline stands at
`0.987-1.002` depending on which seeding is used.

This does not remove the caveat entirely -- both seedings are percolation catalogues, and a
genuinely peak-seeded finder could in principle behave differently from either. What it shows is
that the answer is insensitive across a large deliberate change in seed bridging.

## Section 49 -- Collapse-only: where it stands, the trade it makes, and the one condition

A consolidation of secs 37-48 into the position the programme now holds, with each number
re-checked against the section it comes from rather than carried forward.

### 49.1 The position

**On galaxies, the ten collapse operators are a replacement for HEFT, not a correction to it.**
Both seeds, galaxy target:

| | real space | redshift space (`gamma = sqrt(f_sat)`) |
|---|---|---|
| collapse-only vs HEFT alone | beats it at every `k`, 9-12% in `P_err` | beats it at every `k` |
| adding HEFT on top | buys 3-8% | nothing above `k ~ 0.35` |
| `cond(C)` | `3.4-3.9e3` | `4.1-4.6e3` |

`cond(H+C) = 1.35e6`, so collapse-only is `394x` better conditioned while being more accurate
(secs 45-46).

* **Abundance** is essentially closed against the object the barrier describes: `0.987` of an SO
  catalogue at `Delta_vir = 326`, within 9% at every level from `10^13.6` to `10^14.8`, robust to
  seeding to 1.5% (sec 48). The "fails by 1.8x" verdict of secs 18-32 was FoF `b = 0.2`'s mass
  convention.
* **The model's own error**, the target's sampling noise removed: `483 (Mpc/h)^3`, 14.5% of
  `1/n_bar`, costing 4.6% of recoverable phase fidelity (sec 40).
* **Fingers of God**: HEFT's scanned global width is exactly zero on both seeds, monotonically
  worse at every larger value; the collapse basis's per-mass widths at `sqrt(f_sat)` -- a
  parameter-free prediction -- beat every point on a fitted scan on both seeds (secs 45-46). The
  one place the mass label does something no bias field can imitate, now measured.
* **Cost**: the collapse block is `25.5 s` of the `53.9 s` operator build (sec 31), so dropping
  HEFT takes a forward pass from `~100 s` to `~71 s` with the `~46 s` PM -- about 30% cheaper per
  evaluation, compounding with the conditioning for a sampler.

### 49.2 The trade, stated as a trade

All four numbers from sec 37.1's single harness at `k = 0.40`, sec 40's sampling noise (`1242`)
removed:

| basis | model error, free coefficients | model error, HOD-constrained | penalty |
|---|---|---|---|
| C (collapse only) | 594 | 1099 | **1.85x** |
| H+C | 483 | 491 | 1.02x |

**Collapse-only is the better basis with free coefficients and much the worse one under an HOD
constraint.** HEFT's four free coefficients absorb the level-to-mass mixing (sec 42.2) that the
HOD's smooth form cannot match. So there is a choice between a minimal, well-conditioned, cheaper
basis and physically-grounded coefficients -- not both, at present.

For PHASES the choice is easy and already made by secs 37-38: the HOD is a marginalised nuisance
whose shape the data cannot distinguish. **Use collapse-only with free coefficients.** It is
recorded here as the trade it is, not left implicit.

### 49.3 The one condition, and a refinement of it

Collapse-only beats HEFT when the tracer's host masses lie inside the ladder. Sec 26 found C0
(collapse-only) losing to HEFT alone on `T_all` and `T13` (`1.341/1.318`, `1.241/1.225` at
`k = 0.62`), targets starting at `10^13`, below the usable floor of `2.26e13` (level 3, sec 25);
sec 45 finds it winning on the galaxy target, whose `M_min = 2.16e13` sits at the floor. LRGs are
marginal, and ELGs at `10^12` are out without extending the ladder, which sec 39 prices at a real
translation-covariance cost (`1.1e-4` to `6.2e-3` against the core's `1.4e-5`).

**The same table in sec 26 contains a cheaper escape than extending the ladder.** `C1` -- the ten
collapse operators plus `O_1` alone -- turns both failing targets into wins (`0.784/0.787` on
`T_all`, `0.777/0.776` on `T13`) at `cond = 2.5e3`, the same conditioning as C0. So below the floor
the fix is ONE operator, not all of HEFT and not a deeper ladder. `C1` has not been scored on the
galaxy target, and that is the check that decides whether the condition is "hosts inside the ladder"
or "hosts inside the ladder, or add `O_1`".

**Measured on the galaxy target (`HS_NESTED=1`, expected field, seed 2) -- and inside the ladder
the anchor costs accuracy:**

| arm | `cond` | `r(0.4)` | `r(0.8)` | `P_err(0.4)` | `P_err(0.8)` |
|---|---|---|---|---|---|
| H | 3.79e3 | 0.9402 | 0.9079 | 796 | 624 |
| **C0** (collapse only) | 3.43e3 | 0.9594 | **0.9333** | **585** | **452** |
| C1 (+ `O_1`, `b_1 = 1` pinned) | 3.43e3 | 0.9596 | 0.9322 | 606 | 566 |
| H+C | 1.35e6 | 0.9642 | 0.9378 | 483 | 421 |

(The expected-field `P_err` IS the model error, with no sampling noise to subtract: `585` for C0
and `483` for H+C, against `594` and `483` obtained in 49.2 by subtracting sec 40's `1242` from the
SAMPLED-target numbers. The two routes agree to 1.5%, which checks the subtraction independently.)

So the condition is two-sided. **Below the ladder floor (sec 26's `T_all`/`T13`), `O_1` is
load-bearing and C1 is the arm; at or above it (the galaxy target), pinning `b_1 = 1` COSTS 4% at
`k = 0.4` and 25% at `k = 0.8`**, because it forces a unit matter term the collapse block must then
work around, with no `O_delta` to absorb the bias. `cond` is identical -- a pinned column does not
enter the Gram.

**This bears directly on adopting C0 for S7, and it is a safety point, not an accuracy one.**
`hs_n_nested_basis.py` carries the instruction "do not promote C0 without a replacement
assertion": `O_1` with `b_1 = 1` pinned is the number-conservation anchor and the source of the
`1 + b_delta = b_E in [1.70, 1.85]` runtime check -- the check that caught this project's
four-session `delta_L` sign error. C0 has no `O_delta`, so that check has nothing to read. **The
resolution is not to keep C1 for safety's sake at a 25% accuracy cost; it is to move the assertion
out of the fitted basis** -- run HEFT's `b_E` check once at startup on the forward model as a
diagnostic, alongside the absolute dimensional checks the READ FIRST rule already mandates
(`sigma_8` of the linear field, evolved-field skewness), and fit C0. The safety net does not have
to live in the basis being fitted, and it must not silently disappear with it.

### 49.4 Step 2 as proposed cannot work, and what actually sets the mapping width

The proposal: re-run the centroid arms under the HOD constraint, scored on sec 42.2's level-to-mass
mapping width, on the argument that sec 12 retired the centroid on free-coefficient `P_err`, a test
that cannot transfer to an HOD. The argument about the instrument is right. The lever is not, for
two independent reasons found before any compute was spent:

1. **The centroid cannot move that metric, by construction.** `collapse_site_iter` builds the
   deposit POSITION from `raw`/`v1`/`v2` and leaves the weight `w = p_l x peak_weight` untouched,
   so the Lagrangian cells carrying weight -- which is what 42.2 histograms -- are identical across
   centroid conventions. Every arm would return the same width.
2. **Even in Eulerian terms it moves the wrong way.** Sec 4.5 measured that the mean-shift walks
   sites AWAY from the proto-halo's own Lagrangian centre, `1.59-1.77x` worse in the two mass bins
   that matter.

And sec 42.2 itself measured the wrong operator: `hs_p6b_level_mixing.py` weights cells by BARE
`p_l`, while production deposits `p_l x peak_weight`. So 42.4's "the peak condition is already at
its optimum" was an inference about a quantity nobody had measured.

**Measured now (`hs_p6c_mixing_peakweight.py`), production weight, sharpness scanned** -- the bare
arm reproduces 42.2 to `1.3e-5`:

| weight | mean width | width / spacing | label range -> true range | weight kept |
|---|---|---|---|---|
| bare `p_l` (sec 42.2) | 0.430 | 2.01 | 1.85 -> 0.91 dex | 1.000 |
| `x` peak, sharp 0.25 | 0.375 | 1.75 | 1.85 -> 1.11 | 0.41-0.58 |
| **`x` peak, sharp 1 (production)** | **0.375** | **1.75** | 1.85 -> 1.11 | 0.36-0.53 |
| `x` peak, sharp 2 | 0.377 | 1.76 | 1.85 -> 1.12 | 0.28-0.41 |
| `x` peak, sharp 4 | 0.388 | 1.81 | 1.85 -> 1.09 | 0.20-0.28 |

The peak weight narrows the mapping 13% and then SATURATES: an 8x change in sharpness moves the
width by `0.002` while discarding up to 60% of the weight. So concentrating weight onto peaks is not
the limiting factor, and no sharper peak selection reaches `0.214`.

**What sets it (`hs_p6d_mixing_source.py`), in one pass, with a closure check:**

* **Within each cell**, the first-crossing distribution spreads that cell's weight over adjacent
  levels: rms `0.205` dex -- one level spacing. This is the stochastic barrier's own gate width
  `tau^2 = sigma_B^2 + S_unres`, which is MEASURED (sec 34, C1), not free.
* **Across cells**, assigning each cell to its single most-probable level removes that spread
  entirely, and the mapping is STILL `0.316` dex (range `0.255-0.372`), `1.48x` the spacing: cells
  that first-cross at one level genuinely sit in halos of different mass.
* In quadrature, `sqrt(0.316^2 + 0.205^2) = 0.377` against the `0.375` measured directly. **The
  width is exactly these two pieces and nothing else.**

Neither piece alone is below `0.214`. The larger one is the gap between sec 27's D2 (`0.118-0.168`
dex, ONE centre cell per object) and this (`0.316`, EVERY cell): **it is the difference between
labelling objects and labelling points.** A point-wise first-crossing assigns each Lagrangian cell
the scale at which IT crosses, and a proto-halo's outer cells cross at other scales than its centre.
No site position or per-cell weight changes that; what would is assigning each proto-halo's cells
its centre's label -- a peak-patch-style segmentation. That is a discrete assignment, and it
conflicts directly with this programme's "no discrete event in the differentiated path" rule.

**So collapse-only + HOD is not reachable within this construction, and the reason is now a
mechanism rather than an inference.** Collapse-only with free coefficients is the end state for
phases, which is the conclusion 49.2 already reached on other grounds. **One link here is inferred,
not measured:** that the 1.85x HOD penalty is CAUSED by this mapping width is sec 42's argument,
and nothing above tests it directly. The causal test is cheap as a diagnostic (outside the
differentiated path, so the discrete assignment is allowed there): build the collapse operators
from ARGMAX-labelled weight and refit under the HOD. If the penalty falls toward what the
`0.205` within-cell spread alone predicts, the attribution holds; if not, the penalty has a second
source. **Run in sec 50: the excess falls 19.5% against a registered ~29% -- the link is real in
direction, about two-thirds the proportional size, and the penalty is still 1.65x with the spread
removed.**

### 49.5 Next steps, as they stand after this

1. **S7.** Everything upstream is settled, and the arm choice is now unambiguous: **C0 with free
   coefficients**, with the `b_E` sign check and the READ FIRST absolute calibration checks moved
   to a startup diagnostic rather than dropped. Likelihood per sec 40.3: expected-field `P_err` plus
   an explicit `0.42/n_bar` sub-Poisson sampling term, never the lumped value.
2. **Write-up.** Collapse-only beats HEFT on galaxies in both spaces; parameter-free `sqrt(f_sat)`
   FoG confirmed on two seeds while HEFT's optimum is zero; abundance closed against a
   definition-matched SO catalogue; `394x` conditioning at 30% lower cost; the mapping-width
   decomposition above. **A third realisation or a jackknife is needed for anything quoted as a
   precision result** -- two seeds is agreement, not an error bar. The mu-wedges remain undone.
3. **The residual slope** (`+0.052` against SO), now the whole of the mass-function residual and
   genuinely the model's. The top two levels hold 85 and 15 halos: error-bar before chasing.
4. **Tracer reach.** Moving the floor to `10^12` for ELGs, priced against sec 39's
   translation-covariance cost; below the floor, C1 (not all of HEFT) is the measured fix.

One number from the brief that prompted this section is NOT in this file and was not written up
from the brief: the velocity-advection result quoted as `3.13x / 2.98x` on two seeds. It could not
be located in `HALO_SURROGATE_RESULTS.md`; it should be recovered from its source and verified
before it goes into the write-up.

New files: `investigations/hs_p6c_mixing_peakweight.py`, `investigations/hs_p6d_mixing_source.py`;
`hs_galaxy_field_fit.py` gained `HS_NESTED=1` (C0/C1 arms, separate output tag). Data:
`HS_P6C_MIXING_PEAKW_real2.json`, `HS_P6D_MIXING_SOURCE_real2.json`,
`HS_GALFIT_real2_raw_pwhessian_sc_nested.json`.

## Section 50 -- The argmax diagnostic: the mixing drives part of the HOD penalty, not all of it

Section 49.4 decomposed the level-to-mass mapping width into `0.205` dex (each cell's own
first-crossing spread over levels) and `0.316` dex (cells of one level in halos of different mass),
and flagged the one inferred link: that the width CAUSES the collapse-only HOD penalty. This tests
that link directly. `investigations/hs_argmax_ops.py` + `hs_h1_hod_refit.py` (`HS_OPS_VARIANT`).

### 50.1 Construction, and the controls it passed

Each Lagrangian cell's TOTAL production weight `W(x) = sum_l p_l peak_l` is moved, whole, onto
that cell's single most-probable level. Everything else is held fixed: same cells, same `raw`
positions `q + Psi`, same TSC deposit and contrast convention as `build_collapse_operators`. So the
only thing removed is the `0.205` within-cell piece; the argmax mapping width is `0.316` dex by
construction (sec 49.4). Argmax is a discrete assignment, so this is a diagnostic and can never be
the production operator.

* **Weight per cell conserved exactly**: total `5.225722e6` before and after, relative deviation
  `0.00e+00`, asserted. The redistribution across levels is real (level 4 gains 21%, level 13 loses
  54%) because argmax pulls weight toward whichever neighbour dominates.
* **The patched H1 is a pure addition**: rerun on the production operators, it reproduces the
  original sec 37.1 output to `0.00e+00` in both the free and the HOD+A arms.

### 50.2 The result

At `k = 0.358`, with sec 40's sampling noise (`1242`) removed so these are MODEL errors:

| collapse block | free | HOD+A | penalty | `cond` |
|---|---|---|---|---|
| C0, production | 594.3 | 1099.3 | **1.850** | 3.43e3 |
| C0, argmax labels | 626.9 | 1033.6 | **1.649** | 2.84e3 |
| H+C, production | 483.0 | 491.3 | 1.017 | 1.35e6 |
| H+C, argmax labels | 483.5 | 486.2 | 1.005 | 1.22e6 |

**Registered before the fit**: removing the `0.205` piece takes 29% of the mixing variance
(`1 - 0.316^2/0.375^2`), so if the HOD excess scales with mixing variance it should fall by about
that fraction; a collapse toward 1 would mean the within-cell spread was the whole story, and no
change would mean the penalty has another source.

**Measured: the excess falls from `505.0` to `406.7`, by 19.5%.** The middle outcome. The link
sec 49.4 inferred is real in direction -- removing mixing reduces the penalty -- at about two-thirds
of the variance-proportional size. Removing the within-cell spread does not come close to removing
the penalty: it is `1.65x` with the spread gone, and what remains sits with the `0.316` across-cell
piece and whatever else the HOD's smooth form cannot absorb. Attributing the REST of the penalty to
the across-cell piece would be the same extrapolation this section was run to avoid; it is not
claimed.

Two further things the table shows:

* **Argmax costs the FREE fit 5.5%** (`594 -> 627`). The soft spread over levels carries
  information free coefficients use. So even apart from its discreteness, argmax labelling is not
  an improvement for phases, which are fitted with free coefficients.
* **`H+C` is indifferent** (`1.017 -> 1.005`), as it should be: HEFT's free coefficients were
  already absorbing the mixing that the HOD cannot.

### 50.3 The single-`k` penalty understated it in the science band

`results/p_suite/hs_hod_penalty_prd.png` plots the penalty against `k` rather than at one bin, and
it is NOT flat. For production collapse-only it is `1.9-2.2x` across `0.03 < k < 0.2` and falls to
`~1.2x` by `k ~ 1.5`; the argmax arm runs `1.6-1.9x` in the same band. **The `1.85x` quoted
throughout secs 37-49 is the `k = 0.4` value and understates the penalty where phase
reconstruction mostly lives (`k < 0.2`) by 5-20%.** It does not change any decision -- phases use
free coefficients -- but any future HOD claim for this basis should be read off the band, not one
bin. (Bins with fewer than 200 modes are masked: the noise curve being subtracted is itself
estimated per bin and is too noisy to subtract below that.)

### 50.4 Figures in the KALEIDO `Stat_Plots` house style

`investigations/hs_plot_statplots_style.py`. The figure grammar is lifted from
`~/KALEIDO/Stat_Plots.ipynb` -- serif/Computer-Modern text, inward ticks on all sides,
`cmocean.phase` colours at `linspace(0.1, 0.9, 5)`, `lw = 2`, log `k` from `10^-2` to Nyquist,
frameless legends split into a line-style legend and a colour-square legend, its combined-spectrum
layout with the right panel's axis on the right, and the baseline drawn the way that notebook draws
its Zel'dovich baseline, grey and dashed. Bins with fewer than 50 modes are dropped (the geometric
binning puts only 8 modes in the first bin above `10^-2`).

* `hs_hod_penalty_prd` -- model error free vs HOD-constrained, and the penalty against `k`, for
  production collapse-only, its argmax diagnostic, and H+C.
* `hs_galaxy_spectra_prd` -- galaxy field, real space, EXPECTED target: `Delta P/P` and `r^2` for
  H, C0, C1, H+C. **One feature a reader should know about**: C0's amplitude is not monotone -- it
  OVERSHOOTS the target by up to `+7%` at `k ~ 0.35` before falling, where H+C stays within `-3%`
  to `k ~ 0.3`. C0 wins on `P_err`, which is what it is fitted to, by trading some amplitude for
  phase; a gate on `Delta P/P` alone would flag it, and it should be stated wherever C0's accuracy
  is quoted. C0 and C1 have indistinguishable `r^2`; the difference between them is amplitude.
* `hs_galaxy_r2_rsd_prd` -- `r^2` in real and redshift space against the sampled catalogue, H / C /
  H+C, both realisations, stacked as that notebook's velocity figure is. Collapse sits above HEFT at
  every `k` in both spaces and on both seeds, and meets H+C in redshift space above `k ~ 0.35`.
* `hs_barrier_spectra_prd` -- halos, SMT vs SC barrier, `Delta P/P` and `r^2`, both realisations: the
  two barriers overlie each other, which is sec 44.1's result drawn in this style.

New files: `investigations/hs_argmax_ops.py`, `investigations/hs_plot_statplots_style.py`;
`hs_h1_hod_refit.py` gained `HS_OPS_VARIANT` (collapse block only, output tagged). Data:
`HS_ARGMAX_OPS_real2.json`, `HS_H1_HOD_REFIT_real2_{C,HC}_argmax.json`,
`s2_ops_res512_lam0.5_exact_real2_raw_pwhessian_sc_argmax.npz`. Single realisation throughout.

## Section 51 -- Raw-curve mass function against SO on both seeds; the halo density field with the collapse correction

### 51.1 The SO result reproduces on the second realisation

`hs_so_catalog.py` rerun for seed 1 (seeded from its FoF `b = 0.164` catalogue, built in sec 47):
236,494 seeds -> **202,089 SO halos** (seed 2: 201,168), 32 hit `R_max` (0.01%), 145 s,
`f_coll(SO) = 0.1456` (seed 2: 0.1459).

| seed | mean `n_model/n_SO`, `10^13.6`-`10^15` | slope error vs SO |
|---|---|---|
| 2 | 0.987 | +0.052 |
| 1 | **0.989** | +0.058 |

The abundance closure is not a single-realisation accident, and neither is the residual tilt.

`results/p_suite/hs_hmf_so_prd.{png,pdf}` draws it as raw `dn/dlog10 M` curves in the KALEIDO
`Stat_Plots` mass-function panel's own form (`figsize (5, 3)`, model solid over N-body dotted in the
same colour, colour-square and line legends), colour = realisation, Poisson bars on SO. FoF
`b = 0.2` is drawn faint grey: the visible gap between it and the SO curves is the halo-definition
mismatch the model was charged for until sec 48. The model sits on the SO curve to `10^14.8` and
runs above it at the rarest masses, which is the tilt.

### 51.2 The halo density field with the collapse correction

`investigations/hs_density_collapse_fit.py` + `hs_plot_density_collapse.py` ->
`results/p_suite/hs_density_collapse_prd.{png,pdf}`. Target: the density of FoF member particles
(`N >= 50`, 22.3M particles in 152,108 halos) -- the same field the slice figures since sec 20
show, deposited the same way, with shot noise small enough that its spectrum is about the model.
S2's own fit, from the cached SC operators. **The H and H+C spectra reproduce
`hs_rsd_fog_compare.py`'s independently-built real-space arms to `1.3e-15` and `2.4e-14`.**

| `k` | `Delta P/P` H | H+C | **C** | `r^2` H | H+C | **C** |
|---|---|---|---|---|---|---|
| 0.090 | -2.5% | -2.2% | **-1.7%** | 0.9809 | 0.9862 | 0.9853 |
| 0.179 | -4.0% | -1.9% | **+0.6%** | 0.9643 | 0.9731 | 0.9735 |
| 0.358 | -9.5% | -4.9% | **-0.2%** | 0.9468 | 0.9585 | 0.9605 |
| 0.717 | -19.2% | -13.4% | **-8.3%** | 0.9237 | 0.9310 | 0.9318 |

`P_err(k = 0.4)`: H `849`, H+C `657`, **C `630`**; `cond` `3.8e3` / `1.35e6` / `3.4e3`.

**On the halo density field, the collapse operators alone are the best of the three on every
measure at every `k >= 0.18`**: amplitude within 1% through `k = 0.36` (HEFT is 10% low there),
the highest `r^2`, the lowest `P_err`, and 394x better conditioned than H+C. H+C trails C because
its `O_1` is pinned at `b_1 = 1` -- the same anchor cost sec 49.3 measured on galaxies. Unlike on
galaxies (sec 50.4), C's amplitude here does NOT overshoot: it tracks the truth to within 1% out to
`k ~ 0.4` and then falls below.

The slices show what the table says. The truth is compact knots in empty space. HEFT spreads
diffuse filament and a faint mottled floor into regions where the truth has nothing -- a bias
expansion around the matter field cannot produce empty voids. The collapse operators place
compact, halo-like knots and leave the voids nearly empty. One seed.

New files: `investigations/hs_density_collapse_fit.py`, `hs_plot_density_collapse.py`,
`hs_plot_hmf_so_prd.py`. Data: `HS_SO_CATALOG_real1.json`, `so_catalog_real1_b0.164.npz`,
`HS_SO_MASSFUNC_real1_b0.164.json`, `HS_DENSITY_COLLAPSE_real2_raw_pwhessian_sc.json`,
`density_collapse_slabs_real2_raw_pwhessian_sc.npz`.

## Section 52 -- The blur anneal on the collapse-only galaxy field

The continuous anneal of LADDER_RESULTS secs 9-11 / PHASE_RESULTS 27.1 (`heft_smooth_ns_movie.py`
mode `tslavedfull`), replicated with ONE change: the tracer inside the forward is the collapse-only
galaxy field instead of HEFT. `investigations/hs_collapse_anneal.py`.

### 52.1 What was kept, what changed, and the gates

**Kept verbatim**: single periodic box `L = 250`, `RES = 128` (`dx = 1.95`, the production `dx`),
z = 0, Gaussian shot-noise likelihood at `n_bar = 3e-4`, the factor-6 smoothstep taper on the
likelihood -- a convolutional low-pass BLUR of both data and model, whose width is what the anneal
shrinks -- `s: 1 -> 8` over the first 60% in 25 stops with `k_max = k_cap s/N_max` slaved, then
`s = 8` held and the band opened to the axis Nyquist in 24 stops; shell-Fisher-preconditioned
L-BFGS, Armijo from `lr0 = 1`, history carried, prior-draw cold start (seed 7), the reference's
diagnostics and frame format. 200 iterations.

**Changed**: each particle carries the ten collapse-level weights `p_l peak_l` (SC barrier, peak
sharp 1, `raw` positions -- `collapse_site_iter`'s production weight) instead of HEFT's
`sum_n b_n O_n`; each level is deposited at the redshift-space particle position and smeared
along the LOS by its own `sigma_add(M_l) x sqrt(f_sat)` (`1.39-4.54` Mpc/h, sec 45's
parameter-free width); coefficients are sec 46's redshift-space collapse-only fit, held at truth
as the reference holds its bias.

**Gates, all passed before iterating**:

| gate | result |
|---|---|
| linear `sigma_8` vs this grid's band-limited prediction (READ FIRST) | `0.8218 / 0.8331 = 0.986` |
| evolved matter, z=0 | skewness `+23.7`, max `delta` 309, 0.60% of cells > 10 |
| collapse galaxy field, real space | sigma 8.28, skewness `+23.4`, max 990, 2.1% > 10 |
| directional-derivative gradient check | `3.4e-7` relative |
| mock stationarity, noiseless data | `|grad_lik(x_true)| = 5.0e-12` against `|grad_prior| = 1.4e3` |

Noise/signal rms `3.38` (the reference's was ~3). One value+gradient at `s = 8`: 38 s cold,
~20 s per iteration steady.

Three arms, same mock, noise, mass matrix and start: the anneal (`tslavedfull`); the reference's
own control `fixed` (`s = 8`, `k_max = k_Nyq/4 = 0.402` throughout); and sec 27.4's `flat`
control (`s = 8`, full band from iteration 0). 4155 / 3119 / 3116 s.

### 52.2 Result

Initial-field `cos(dphi)` per fixed physical shell at the final iterate:

| arm | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 | final `-lnP` |
|---|---|---|---|---|---|
| **anneal** | **+0.926** | +0.792 | +0.499 | +0.076 | 3.95e5 (full band) |
| fixed, `k_max = k_Nyq/4` | +0.873 | **+0.820** | **+0.550** | **+0.123** | 1.11e4 (capped band) |
| flat, full band | +0.512 | +0.287 | +0.099 | +0.012 | 4.31e5 (full band) |
| *HEFT anneal on a HEFT mock (27.1, reference only)* | *+0.988* | *+0.943* | *+0.737* | *+0.276* | |

**Against the flat control, the anneal reproduces sec 27.4 decisively**: the two share the final
objective (`s = 8`, full band) and the anneal ends `3.6e4` nats LOWER on it and ahead in every
shell -- `+0.93` against `+0.51` at the largest scales. On this tracer, as on HEFT, fitting the
full band from a cold start fails, and blurring first is what makes the full-band fit work.

**Against the fixed control it is NOT a clean win, unlike on HEFT.** The honest comparison is at
iteration 120, where the anneal's phase 1 ends ON the fixed arm's exact objective with an equal
budget spent:

| iteration 120, identical objective | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 | `-lnP` |
|---|---|---|---|---|---|
| anneal | **+0.915** | +0.778 | +0.494 | +0.069 | 1.313e4 |
| fixed | +0.799 | +0.794 | +0.491 | +0.088 | **1.186e4** |

The anneal wins the largest scales by `0.12` and ties the next two, but sits `1.27e3` nats HIGHER
on the same objective. Then the two arms spend their last 80 iterations differently: the anneal
opens the band, which moves the target phases by less than `0.015` in any shell -- exactly
LADDER_RESULTS sec 10's finding for HEFT, "a large win on the observed field, none on the target"
-- while the fixed arm keeps descending the capped objective and passes the anneal in shells 2-4.
`results/p_suite/hs_collapse_anneal_shells.png` shows it: the anneal's curves are flat after
iteration ~100, the fixed arm's are still RISING at 200. **So the fixed arm is not converged, and
the 200-iteration comparison is budget-limited on its side**; its eventual plateau is not known.

**Absolute recovery is lower than on HEFT in every shell** (`0.93 / 0.79 / 0.50 / 0.08` against
`0.99 / 0.94 / 0.74 / 0.28`), but that comparison is between two different mocks at different
noise and is not controlled. The collapse field is compact knots in empty voids (sec 51.2), and a
likelihood at `noise/signal = 3.4` sees few of the faint ones: the final frame recovers the major
structures and drops most of the small ones.

**One amplitude feature to record**: the initial field's `Delta T/T` runs `+20` to `+30%` at
`k = 0.05-0.13` at the final frame, i.e. `P_fit > P_true` there, where `r` is `0.66-0.9`. That is
the shape the prior-arbitrage rule warns about. It is recorded, not diagnosed.

### 52.3 What this says for the next attempt

1. **Keep the blur.** Flat full-band fitting is the one configuration clearly ruled out, on this
   tracer as on HEFT.
2. **Stop opening the band past the cap for initial-field phases.** On both tracers phase 2 buys
   nothing on the target. The obvious next arm is `tslaved` -- phase 1, then the remaining budget
   spent at `s = 8`, `k_max = k_Nyq/4` -- which would combine the anneal's large-scale win with
   the fixed arm's continued descent. Not run.
3. **Run the fixed arm to convergence** before calling the ordering: it was still climbing.

### 52.4 Animations and figures

Rendered with the house renderers, unchanged (the runner writes their exact input format):

* `results/p_suite/heft_smooth_ns_2x2_res128_L250_z0_collapse_anneal.mp4` -- truth | fit
  `delta_g^s` slices, `Delta T/T` and `r(k)` below with the moving `k_max`; 51 frames along the
  whole homotopy. Final frame `..._final.png`.
* `results/p_suite/heft_smooth_ns_spaces_res128_L250_z0_collapse_anneal.mp4` -- real vs redshift
  space on the LOS-containing plane, truth and fit.
* `results/p_suite/hs_collapse_anneal_shells.{png,pdf}` -- per-shell `cos(dphi)` against iteration
  for the three arms, HEFT reference dotted.

(The `heft_` prefix on the movie names is the house renderer's; the `_collapse_anneal` tag is what
identifies this run. Its caption template carries two HEFT-only fields, `R_L` and `n_q`, which
have no meaning for this tracer.)

New files: `investigations/hs_collapse_anneal.py`, `hs_collapse_anneal_compare.py`. Runs:
`hyppm_runs/hs_collapse_anneal_{tslavedfull,fixed,flat}`. One realisation, one mock.

## Section 53 -- The collapse-only anneal, continued: smoothing, halo formation in the step anneal, and the stop-at-the-cap arm

### 53.1 What the galaxy comparison smooths, stated from the code

* **The likelihood compares SMOOTHED fields.** `hs_collapse_anneal.make_f` evaluates
  `-log L = 0.5 norm sum_k W(k; k_max)^2 w_H |rfft(model) - D_data|^2` with
  `W = smoothstep_taper(kmag, k_max, 6.0)` (`band_for`). Weighting the residual's power by `W^2`
  is exactly comparing `W * model` with `W * data`: both fields are low-passed by the same kernel,
  the kernel is the anneal's blur, and it narrows as `k_max` opens.
* **The target is not a discrete galaxy sample.** It is the expected collapse galaxy density plus
  white Gaussian noise of variance `1/(n_bar dx^3)` per cell (`d_target = d_clean + N(0,
  noise_var)`) -- the Gaussian shot-noise convention of the reference (PHASE 27.1). The model
  (expected density) and the data (expected density plus noise) are the same kind of object, so
  there is no point-sample-versus-smooth-field mismatch for smoothing to reconcile; the smoothing
  is on the comparison itself. A Poisson point catalogue would be a different, harder likelihood.
* **The movie shows exactly that comparison**: its galaxy column filters the data (TARGET row)
  and the fit (FIT row) by the same `W(k; k_max)` at each frame.

### 53.2 Halo formation in the step anneal, and why it does not bias the fit

The collapse tracer's weights `p_l(q) peak_l(q)` are computed from the initial field and do not
depend on the step count `s`; only the positions `x(q; s)` they are deposited at do. A few-step PM
does not collapse halos, so at low `s` the right proto-halo sites are painted at under-collapsed
positions. Measured at the truth initial field (`hs_anneal_step_transfer.py`):

| `s` | `k_max(s)` | matter skew / max | galaxy skew / max | `T_g` at `k` = 0.05 / 0.1 / 0.2 / 0.4 |
|---|---|---|---|---|
| 1 | 0.050 | 7.1 / 60 | 10.1 / 279 | 0.985 / 0.954 / 0.870 / 0.728 |
| 1.5 | 0.075 | 13.5 / 190 | 15.6 / 516 | 0.998 / 0.993 / 0.982 / 0.941 |
| 2 | 0.101 | 16.7 / 162 | 19.9 / 607 | 0.996 / 0.989 / 0.976 / 0.966 |
| 3 | 0.151 | 23.6 / 308 | 24.2 / 1056 | 0.998 / 0.996 / 0.994 / 0.999 |
| 8 | 0.402 | 23.7 / 309 | 23.4 / 1065 | 1 / 1 / 1 / 1 |

**Halos really do not form at `s = 1`**: matter skewness 7.1 against 23.7, maximum density 60
against 309, and the galaxy field's high-`k` power 27% short at `k = 0.4`. They are essentially
formed by `s = 3`.

**It does not matter inside the band the anneal fits at those stops.** The quantity that decides
it is the chi^2 the TRUTH would pay at a stop if the data were the production field, weighted by
that stop's own taper:

| `s` | mismatch chi^2, slaved band | mismatch chi^2, band left at the cap |
|---|---|---|
| 1 | **0.13 nats** | 2,732 nats |
| 1.5 | 0.05 | 260 |
| 2 | 0.84 | 327 |
| 3 | 1.87 | 80 |
| 4 | 1.79 | 24 |
| 5-8 | < 0.8 | < 5 |

With `k_max` slaved to `s`, the missing halos cost the truth **at most 1.9 nats at any stop**:
the likelihood cannot see them. At `s = 1` the taper's full weight lies below `k = 0.021`, where
the few-step field is within 1.5% of production; between there and `0.123`, where the field is
off by up to ~10%, the weight falls smoothly to zero, and the whole mismatch comes to 0.13 nats. Left at the
cap, the same model error would be a 2,732-nat pull at `s = 1` -- exactly the prior-arbitrage force
the slaving rule exists to remove (LADDER_RESULTS sec 9). **The HEFT-calibrated slaving
`k_max = k_cap s/8` transfers to the collapse tracer unchanged**, with the within-1% boundary at
or above `k_max(s)` at every stop. And the structural point that makes the anneal well-posed for
this tracer: WHICH proto-halos exist is decided by the initial field through the ladder at every
`s`; only how compactly they are painted depends on `s`.

### 53.3 The stop-at-the-cap arm, on two truth realisations, against the fixed control

`tslaved`: phase 1 exactly as the anneal (`s: 1 -> 8`, `k_max` slaved), then `s = 8` and the band
HELD at `k_Nyq/4 = 0.402` instead of opened. It ends on the fixed control's exact objective, so at
200 iterations the two arms are compared at equal budget on an identical function. A second truth
realisation (`HS_TRUTH_SEED=1`, same noise draw, same prior-draw start) repeats the pair.

| truth | arm | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 | `-lnP` (it 199) |
|---|---|---|---|---|---|---|
| seed 0 | **anneal, stop at cap** | **+0.937** | +0.799 | +0.530 | +0.096 | 12,076 |
| seed 0 | fixed | +0.875 | **+0.821** | **+0.552** | **+0.124** | **11,115** |
| seed 1 | **anneal, stop at cap** | **+0.898** | **+0.824** | **+0.518** | **+0.086** | **11,990** |
| seed 1 | fixed | +0.747 | +0.752 | +0.410 | +0.047 | 12,092 |

**The anneal wins the largest scales on both realisations** (`+0.06` and `+0.15`). In the three
smaller shells the outcome depends on the realisation: on seed 0 the fixed arm is ahead by
`0.02-0.03` and 960 nats lower on the shared objective; on seed 1 the anneal is ahead in every
shell by `0.04-0.11` and 100 nats lower. What IS consistent is the spread: the fixed arm's
largest-scale phase varies from `0.747` to `0.875` across the two truths, the anneal's only from
`0.898` to `0.937`. That is the record's own six-realization finding for the HEFT taper ladder
(PHASE_RESULTS "Six realizations: the taper's real value is VARIANCE, not the mean") appearing
again on this tracer -- two realisations make it an agreement with that finding, not a
measurement of it.

**Neither arm is converged at 200 iterations.** Continuing the seed-0 fixed arm another 200
(`HS_RESUME`, L-BFGS history restarted empty) moves it to `+0.925 / +0.846 / +0.606 / +0.155`
at `-lnP = 10,785`, still rising in every shell. So every 200-iteration comparison in secs 52-53
is a comparison of trajectories, not of optima; the anneal's documented advantage is where it
gets to in a fixed budget, and whether the arms converge to the same basin is open.

### 53.4 CORRECTION: the band opening does not cause the `k ~ 0.1` amplitude excess

Sec 52 recorded that the initial field's power runs high at `k = 0.05-0.13`, and in this
session's discussion I attributed it to the phase-2 band opening, because the full-band anneal's
`A = sqrt(P_fit/P_true)` rose across phase 2 (`1.09 -> 1.30` at `k = 0.101`). **That attribution
is wrong.** The stop-at-cap arm never opens the band and reaches the same value:

| arm | `A` at k = 0.082 / 0.101, end of phase 1 (it ~116) | at the end |
|---|---|---|
| anneal, band opened | 1.14 / 1.09 | 1.26 / 1.30 |
| anneal, stop at cap | 1.14 / 1.09 | 1.30 / 1.31 |
| fixed (s = 8, cap) | 1.09 / 1.12 | 1.18 / 1.16 |
| fixed, +200 iterations | -- | 1.20 / 1.19 |

The excess builds up with continued iteration at `s = 8` under every schedule tested, reaching
`A ~ 1.2-1.3`; it is a property of the MAP at this configuration, not of the band schedule. Its
cause is not established. The flat full-band control's `A = 2.3-2.9` at `k = 0.1-0.15` is a
separate and much larger pathology (full band from a cold start), unaffected by this correction.

### 53.5 The 6-panel movie, and a notebook for its format

`results/p_suite/anneal_six_panel_hs_collapse_anneal_tslaved.mp4` -- 51 frames along the whole
stop-at-cap anneal: initial conditions, dark-matter density and galaxy density, TARGET row
against FIT row, in the `(x, z)` plane that contains the line of sight. The fit row is forwarded
at each frame's OWN step count, so the dark-matter column shows the halos forming as `s` grows
(sec 53.2); the galaxy column filters both rows by that frame's likelihood kernel, so it shows
exactly what the likelihood compares (sec 53.1). Colormaps from colorcet: `bkr` (overdensity),
`kr` (DM density), `CET_CBL3` (galaxies).

`investigations/anneal_six_panel_format.ipynb` is the renderer, written for editing: every
formatting choice -- panel size, gaps, margins, colorbar placement, fonts and sizes, titles and
labels, ticks, colormaps, stretches and limits, which target the galaxy panel shows -- is one named
variable in a single FORMAT cell; a PREVIEW cell redraws after an edit, and further cells save
the frame and render the full movie in that format. Verified by running every cell headlessly.
colorcet 3.2.1 was pip-installed into the `LagrangianCA` environment for it.

`hs_collapse_anneal.py` now saves the six slices per snapshot (IC slab, DM density at the
snapshot's `s`, fit and data galaxy fields filtered by that snapshot's kernel), and gained
`tslaved` mode, `HS_TRUTH_SEED` and `HS_RESUME`. New: `hs_anneal_step_transfer.py`,
`hs_collapse_anneal_eval.py`, `hs_collapse_anneal_movie6.py`, `hs_movie6_sample.py`,
`anneal_six_panel_format.ipynb`. Data: `HS_ANNEAL_STEP_TRANSFER.json`,
`HS_COLLAPSE_ANNEAL_EVAL.json`; runs `hyppm_runs/hs_collapse_anneal_{tslaved, fixed_cont,
tslaved_t1, fixed_t1}`.

## Section 54 -- Holding the initial power spectrum fixed: free phases plant peaks; freezing the unconstrained modes works

### 54.1 Why the fitted initial field has no small-scale power

The sec 53 movie's fitted initial field is visibly smooth. Measured on the final iterate of the
`tslaved` arm (`hs_fixamp_eval.py`), the amplitude `A = sqrt(P_fit/P_true)` per shell is

| shell | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 | 0.701-1.61 |
|---|---|---|---|---|---|
| seed 0 | 1.16 | 1.19 | 0.56 | 0.11 | 0.01 |
| seed 1 | 1.06 | 1.12 | 0.56 | 0.11 | 0.01 |

and in a one-cell slice the fit's rms is `0.81` against the truth's `2.60`
(`hs_fixamp_ic_slices_seed0.png`).

**This is NOT mainly Wiener shrinkage -- an explanation I first wrote down and had to retract.** A
Gaussian-prior MAP keeps an AMPLITUDE fraction `sqrt(F/(1+F))` of a mode whose likelihood Fisher
is `F` (whitened units, per real degree of freedom). Measured at the MAP on fine shells
(`hs_fixamp_cr.py`, log-likelihood only, no preconditioner offset): `F = 82 / 41 / 16 / 5.2` at
`k = 0.12 / 0.16 / 0.22 / 0.31`, so the Wiener expectation at `k = 0.31` is `A = 0.92`; the MAP
has `0.25`. (My first check compared the shell-averaged `A = 0.11` in `0.3-0.7` with
`F/(1+F) = 0.10` -- the power fraction, not the amplitude one; the agreement was a coincidence.)
The likelier cause is the anneal's own ordering: the Gaussian prior's gradient acts on every mode
from iteration 0, while the likelihood reaches `k ~ 0.3` only when the slaved band gets there
(iteration ~90); by then the prior has driven those modes toward zero, and 80 iterations at the cap
rebuild them only partly (the sec 53.3 fixed arm was still rising at 400). Where `F << 1` the
shrinkage IS the posterior mode's and no amount of iteration restores it.

### 54.2 What pinning the amplitudes costs, before running anything

`HS_PARAM=fixamp` parametrises the field by `y` and sets `x_k = sqrt(w_k) y_k/|y_k|` (after
projecting `y` onto a real field's rfft): every modulus sits at its prior expectation
`E|x_k|^2 = w_k`, so the IC power spectrum equals the prior's at every `k` by construction, and the
optimiser moves phases only. The Gaussian prior is constant on that set, so the objective is the
likelihood alone. `HS_KPIN = k_pin` is the hybrid: amplitudes free under the Gaussian prior at
`|k| <= k_pin`, pinned above.

The truth's own amplitudes are Rayleigh-scattered about `sqrt(w_k)` (~50% per mode), so pinning
them is a misspecification wherever the data measure amplitudes. Its size, as the likelihood cost
of giving the TRUTH's phases the pinned amplitudes above `k_pin` (`hs_fixamp_oracle.py`, seed 0,
final objective `s = 8`, `k_max = k_Nyq/4`; the truth itself pays `7,172` against a noise
expectation of `7,141`):

| amplitudes pinned for | `k > 0` | `> 0.10` | `> 0.15` | `> 0.20` | `> 0.30` | `> 0.45` | `> 0.70` |
|---|---|---|---|---|---|---|---|
| cost (nats) | +12,389 | +6,939 | +4,403 | +2,740 | +1,148 | +301 | +50 |

Pinning EVERY amplitude costs 1.7x the whole noise budget: at the truth's own phases the model
fits the data far worse than the truth does. The cost falls off steeply with `k_pin` and is small
once `k_pin` passes the `F_lik ~ 1` crossing near `0.3`, which is where the hybrid pins. Seed 1:
`+12,694` (all) and `+1,080` (above 0.3).

Gates for all four arms pass through the new parametrisation: directional derivative rel
`1.85e-6 / 4.1e-7 / 1.5e-4 / 1.8e-6` (the third is a small derivative, `-1.6e-3`, with the same
`~2e-7` absolute FD error as the others), mock stationarity `4.5-8.7e-12`. The runner's Fisher
probe measures some NEGATIVE shells in `y` (`-0.52`, `-1.17`): pinning makes the objective
non-convex along amplitude directions, and a random probe mixes those in. `build_mass_for_config`
clips them to zero, so the preconditioner is the identity there -- harmless, but it means the
fixed-amplitude arms are preconditioned somewhat differently from the MAP arms.

### 54.3 Result: fixed amplitudes restore the spectrum and hand the optimiser a free lunch

Four arms per truth seed, each the sec 53 `tslaved` schedule, same mock, start and budget (200
iterations): MAP (sec 53), all amplitudes fixed, the hybrid (free below `k = 0.3`, fixed above),
and a constrained realisation from the MAP (sec 54.5). Initial field, per shell, `cos(dphi) / A`:

| truth | arm | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 | 0.701-1.61 |
|---|---|---|---|---|---|---|
| 0 | MAP | +0.937 / 1.16 | +0.799 / 1.19 | +0.530 / 0.56 | +0.096 / 0.11 | -0.001 / 0.01 |
| 0 | all fixed | +0.567 / 1.02 | +0.593 / 1.04 | +0.266 / 1.01 | +0.018 / 1.00 | -0.000 / 1.00 |
| 0 | hybrid, fixed > 0.3 | +0.937 / **0.57** | +0.840 / **0.62** | +0.567 / 0.45 | +0.031 / 1.00 | -0.001 / 1.00 |
| 0 | MAP + fluctuations | +0.934 / 1.15 | +0.797 / 1.20 | +0.459 / 0.62 | +0.021 / 0.74 | +0.001 / 0.99 |
| 1 | MAP | +0.898 / 1.06 | +0.824 / 1.12 | +0.518 / 0.56 | +0.086 / 0.11 | +0.000 / 0.01 |
| 1 | all fixed | +0.625 / 0.90 | +0.676 / 1.01 | +0.300 / 1.00 | +0.019 / 1.00 | +0.001 / 1.00 |
| 1 | hybrid, fixed > 0.3 | +0.963 / **0.50** | +0.835 / **0.56** | +0.513 / 0.41 | +0.033 / 1.00 | +0.003 / 1.00 |
| 1 | MAP + fluctuations | +0.895 / 1.06 | +0.825 / 1.12 | +0.443 / 0.62 | +0.011 / 0.75 | +0.002 / 0.99 |

Forwarded at `s = 8` and scored on ONE shared objective (the tslaved arms' final one: `s = 8`,
`k_max = k_Nyq/4`, likelihood only; the truth pays `7,172`, the noise expectation is `7,141`), and
against the noiseless truth (`r` at `k = 0.1`; matter `P_fit/P_true` at `k = 0.1`):

| truth | arm | `-lnL` | galaxy `r` | matter `r` | matter `P` ratio |
|---|---|---|---|---|---|
| 0 | MAP | 10,575 | 0.926 | 0.836 | 1.54 |
| 0 | all fixed | **4,924** | 0.964 | 0.660 | 0.99 |
| 0 | hybrid | **6,180** | 0.976 | 0.888 | **0.43** |
| 0 | MAP + fluctuations | 14,284 | 0.896 | 0.832 | 1.52 |
| 1 | MAP | 10,517 | 0.951 | 0.893 | 1.01 |
| 1 | all fixed | **4,953** | 0.964 | 0.698 | 0.78 |
| 1 | hybrid | **5,561** | 0.976 | 0.885 | **0.30** |
| 1 | MAP + fluctuations | 14,106 | 0.937 | 0.890 | 1.01 |

Read together:

* **The initial spectrum is restored exactly where it is pinned, and nowhere else.** Above `k_pin`
  `A = 1.00` by construction; below it the hybrid's FREE modes end at `A = 0.41-0.62` -- the power
  spectrum is NOT held, it is pushed down by a factor of 3-6 in power over the whole constrained
  range, on both seeds.
* **Every fixed-amplitude arm fits the data BETTER THAN THE TRUTH** -- by 2,200 nats (all fixed) and
  1,000-1,600 nats (hybrid). That is overfitting the noise realisation. The MAP (10,575) is above
  the truth: prior-regularised and not converged (sec 53.3).
* **The galaxy field is matched best by the arms whose initial conditions are worst.** The
  all-fixed arm's initial phases are `cos = 0.57-0.68` at the largest scales, yet its galaxy field
  correlates `0.96` with the truth's; the hybrid's matter power is `0.30-0.43` of the truth's at
  `k = 0.1` while its galaxy power is `0.87-0.99`. Galaxy-field agreement is not evidence of a
  correct initial field under this parametrisation.

### 54.4 Mechanism: planted peaks, which a Gaussian prior cannot see

A Gaussian prior's density depends on the mode amplitudes only; the phases are uniform and
independent under it. With amplitudes fixed there is therefore NO prior cost for any phase
configuration, and the optimiser has ~`10^6` free real phases at full amplitude. It uses them the
way the collapse tracer rewards: it aligns high-`k` phases around a point to build a compact peak
that crosses the barrier where the data have a galaxy. The one-cell slices show them as compact
spots, several ring-shaped -- a peak synthesised from a flat band of fixed-amplitude modes rings
(`hs_fixamp_ic_slices_seed0.png`). Measured as one-point statistics of band-limited fields (a
Gaussian field, and every prior draw here, has skewness and excess kurtosis `~0.00`):

| seed 0 | `k <= 0.3`: skew / exkurt / rms | `0.3-0.7` | `> 0.7` |
|---|---|---|---|
| truth | -0.01 / -0.03 / 0.96 | -0.00 / +0.01 / 1.29 | -0.00 / -0.00 / 2.04 |
| MAP | +0.90 / +2.2 / 0.77 | +0.63 / +4.4 / 0.15 | -0.28 / +17 / 0.02 |
| all fixed | +2.06 / **+35** / 0.97 | +0.58 / +4.5 / 1.28 | +0.58 / +15 / 2.04 |
| hybrid | +0.43 / +0.29 / **0.46** | +0.23 / +0.48 / 1.28 | +0.11 / +1.5 / 2.04 |

(seed 1: the same pattern, all-fixed `exkurt = 8.9` at `k <= 0.3`.) **Every fit is non-Gaussian,
including the MAP** -- this is a property of optimising a peak-driven tracer, not of the
parametrisation -- but free phases at full amplitude make it extreme, and they reach modes the
likelihood's linear Fisher says are unconstrained (`k > 0.7`, `F ~ 0`): the hybrid's "unconstrained"
modes are not left alone.

Part of this is REAL information, which is why it is hard to separate. Replacing the truth's own
`k > 0.3` modes by a random prior draw costs `+6,308 / +6,229` nats (seeds 0 / 1) at the truth's
large scales, against `+1,148` for keeping their phases at fixed amplitudes: galaxy POSITIONS
constrain small-scale PHASES through the barrier, nonlinearly, far beyond what the linear Fisher
shows. The planted peaks are the optimiser extracting that information -- and, with no prior
resistance, extracting the noise along with it.

### 54.5 The amplitude scan: planted small scales, not missing ones, move the large scales

Test (`hs_fixamp_eval.py late alpha`, seed 0): the truth's `k <= 0.3` modes scaled by `alpha`, the
modes above `0.3` taken from four sources, `-lnL` on the shared objective:

| small scales from | best `alpha` | `-lnL` at `alpha = 1` | at the best |
|---|---|---|---|
| the truth | **1.0** | 7,172 | 7,172 |
| zero (the MAP's situation) | **1.0** | 14,333 | 14,333 |
| an untouched prior draw | **1.0** | 13,481 | 13,481 |
| the hybrid fit's (planted) | **0.8** | 11,363 | 10,418 |

My working hypothesis -- that the collapse tracer's large-scale response depends on how much
small-scale variance the field carries, so that a smooth MAP must inflate its large scales and a
full-variance field must deflate them -- is **refuted**: with missing OR random small scales the
optimal large-scale amplitude is exactly the truth's. Only small scales that have been fitted move
it. So the hybrid's `A ~ 0.5` is a DEGENERACY the optimiser walks along -- planted peaks supply the
galaxy clustering that large-scale amplitude would otherwise supply -- and the MAP's `A ~ 1.2` at
`k ~ 0.1` (sec 53.4) is not explained by missing small-scale variance either. Its cause stays open.

The constrained realisation (`x_MAP + xi / sqrt(1 + F)`, `F` measured at the MAP on 14 fine shells)
fills the spectrum only where `F << 1` (`A = 0.99` above `k = 0.7`) and leaves the `0.3-0.7` shell
at `A = 0.74`: it adds the POSTERIOR's missing variance, and the MAP's deficit there is mostly not
posterior variance (sec 54.1). It costs 3,700 nats over the MAP on the shared objective.

### 54.6 The method that works: freeze the unconstrained modes at a prior draw

`HS_PARAM=freeze`, `HS_KPIN=0.3`: modes at `|k| > k_pin` are HELD at the run's starting prior draw
and never optimised; modes at `|k| <= k_pin` are the MAP's (free amplitudes, Gaussian prior). This
is the literal "high-k modes present, just unconstrained": they carry the prior's power (as one
realisation of it) and random phases, and the optimiser cannot plant anything in them. Same
schedule, mock, start and budget as every other arm; gates pass (directional derivative
`6.7e-6 / 1.3e-6`, stationarity `4.3 / 7.0e-12`).

Initial field, `cos(dphi) / A`:

| truth | arm | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 | 0.701-1.61 |
|---|---|---|---|---|---|---|
| 0 | MAP, 200 its | +0.937 / 1.16 | +0.799 / 1.19 | +0.530 / 0.56 | +0.096 / 0.11 | -0.001 / 0.01 |
| 0 | MAP, 400 its | +0.953 / 1.31 | +0.812 / 1.29 | +0.549 / 0.59 | +0.111 / 0.12 | +0.005 / 0.01 |
| 0 | **frozen > 0.3** | +0.920 / **1.04** | **+0.923 / 0.97** | **+0.665 / 0.80** | -0.007 / 1.00 | +0.000 / 1.00 |
| 0 | frozen > 0.5 | +0.965 / 1.36 | +0.881 / 1.13 | +0.665 / 0.64 | +0.036 / 0.72 | +0.000 / 1.00 |
| 1 | MAP, 200 its | +0.898 / 1.06 | +0.824 / 1.12 | +0.518 / 0.56 | +0.086 / 0.11 | +0.000 / 0.01 |
| 1 | **frozen > 0.3** | **+0.975 / 1.01** | **+0.921 / 0.98** | **+0.666 / 0.78** | -0.007 / 1.00 | +0.001 / 1.00 |

Forwarded at `s = 8` (seed 0; seed 1 in the JSON, same pattern), at `k = 0.05 / 0.1 / 0.2 / 0.4`:

| arm | `-lnL` shared | galaxy `r` | matter `r` | matter `P_fit/P_true` |
|---|---|---|---|---|
| truth | 7,172 | 1 | 1 | 1 |
| MAP, 200 its | 10,575 | .954 / .926 / .862 / .796 | .841 / .836 / .635 / .389 | 0.88 / 1.54 / 0.98 / 0.73 |
| MAP, 400 its | 9,743 | .969 / .938 / .882 / .817 | .903 / .853 / .627 / .396 | 1.29 / 1.82 / 1.07 / 0.82 |
| hybrid (overfit) | 6,180 | .983 / .976 / .943 / .863 | .881 / .888 / .757 / .548 | 0.40 / 0.43 / 0.25 / 0.42 |
| **frozen > 0.3** | **8,696** | .969 / .962 / .931 / .777 | **.955 / .915 / .878 / .619** | **1.08 / 1.04 / 0.81 / 0.71** |

* **The initial power spectrum is held**: `A = 0.97-1.04` in the two shells the data constrain,
  `1.00` above `k_pin` by construction, and `0.78-0.80` only in the band just below the split,
  where the free modes are still partially prior-shrunk. The MAP's `k ~ 0.1` excess (sec 53.4)
  is gone -- and it GROWS with iteration in the MAP (`A = 1.16 -> 1.31` from 200 to 400
  iterations), so it was never a transient.
* **Phases are better than the MAP's in every constrained shell on both seeds** except seed 0's
  largest (`0.920` vs `0.937`), by `+0.08-0.15` elsewhere (`+0.10-0.15` in the two middle
  shells) -- and in the two middle shells better than the MAP run to 400 iterations too.
* **The matter field is the best of every arm at every `k`** (one tie: seed 1, `k = 0.05`,
  hybrid `0.957` vs `0.953`), with matter power within 8% of the
  truth at `k = 0.05-0.1` on seed 0 (seed 1: `1.28 / 0.94`; the `k = 0.05` bin holds few modes). The hybrid's higher galaxy `r` is the overfit of sec 54.3; freeze does not
  overfit (`-lnL` stays 1,500 nats ABOVE the truth's, because the frozen draw is not the truth's
  small scales), yet it beats the MAP by 1,900 nats (1,050 after the MAP's extra 200 iterations).
* **It converges much faster.** At iteration 40 it is already at `+0.984 / +0.936 / +0.627`
  (seed 0), which the MAP does not reach in 400. The MAP's first steps are spent collapsing ~`2e6`
  unconstrained prior-draw modes, whose prior gradient dominates both the loss and the L-BFGS
  curvature pairs; freeze never has those modes in play.
* **The frozen scales' cost shows up late.** Seed 0's largest shell falls `0.984 -> 0.920` once the
  band reaches `k ~ 0.3` (it 90 onward): the frozen draw is a model error of `+6,308` nats at the
  truth (sec 54.4), and once the likelihood can see it the free large scales bend to absorb part of
  it. Seed 1's barely moves (`0.986 -> 0.975`). That draw-dependence is what sec 54.7 measures.

What this means for the method: freeze is not a posterior sample -- it CONDITIONS on one random
realisation of the unconstrained small scales, so its answer carries that realisation's
fingerprint. The principled version of "present, just unconstrained" is sampling those modes
(HMC over the full field, as PHASE_RESULTS secs 30-32 do for HEFT), where they would be drawn from their
conditional posterior instead of held; freeze is the cheap deterministic approximation, and the
measured cost of the approximation is the draw-dependence below.

### 54.7 Robustness of freeze: the frozen draw, the anneal, convergence, the split scale

All at the same budget and objective; initial field `cos(dphi) / A` per shell, `-lnL` on the shared
objective, matter `r` at `k = 0.05 / 0.1 / 0.2 / 0.4`:

| truth | arm | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | `-lnL` | matter `r` |
|---|---|---|---|---|---|---|
| 0 | frozen > 0.3, draw 7 | +0.920 / 1.04 | +0.923 / 0.97 | +0.665 / 0.80 | 8,696 | .955 / .915 / .878 / .619 |
| 0 | frozen > 0.3, **draw 11** | +0.933 / 1.04 | +0.923 / 0.95 | +0.650 / 0.80 | 8,628 | .956 / .928 / .868 / .605 |
| 1 | frozen > 0.3, draw 7 | +0.975 / 1.01 | +0.921 / 0.98 | +0.666 / 0.78 | 8,623 | .953 / .951 / .878 / .654 |
| 1 | frozen > 0.3, **draw 11** | +0.971 / 0.94 | +0.907 / 0.97 | +0.674 / 0.78 | 8,524 | .946 / .929 / .880 / .664 |
| 0 | frozen > 0.3, **+200 its** | +0.927 / 1.05 | +0.921 / 0.97 | +0.666 / 0.80 | 8,668 | .963 / .915 / .876 / .619 |
| 0 | frozen > 0.3, **no anneal** | +0.938 / 0.91 | +0.910 / 0.97 | +0.658 / 0.82 | 8,740 | .922 / .908 / .872 / .604 |
| 0 | frozen > **0.5** | +0.965 / **1.36** | +0.881 / **1.13** | +0.665 / 0.64 | 7,933 | .958 / .890 / .854 / .710 |

* **The frozen draw barely matters.** A second draw moves every constrained shell by `<= 0.015` in
  `cos(dphi)` and `<= 0.07` in `A`, on both truths -- about a tenth of freeze's gain over the MAP
  (`+0.10-0.15`). Conditioning on one realisation of the unconstrained scales is a small effect at
  this budget; the one number it visibly moves is the matter power in the few-mode `k = 0.05` bin
  (`1.28` vs `1.13` on seed 1).
* **Converged at 200 iterations**: +200 more changes nothing beyond `0.007` (`-lnL` 8,696 -> 8,668).
* **The anneal is a near-tie under freeze** (seed 0 only): no-anneal wins the largest shell by
  `0.018` and loses the next two by `0.013` and `0.007`, `-lnL` 44 nats higher, matter `r` lower at
  the largest scales (`0.922` vs `0.955`). Freeze removes most of what the anneal was compensating
  for in secs 52-53 -- the MAP's cold start with ~`2e6` prior-draw modes in play. One seed:
  agreement, not a measurement.
* **The split scale matters, and `0.3` is the right side of it.** Freezing only above `0.5` fits
  the data better (`7,933`: the `0.3-0.5` modes carry real information, sec 54.4) but its free
  `0.3-0.5` modes are prior-shrunk (`A = 0.72` in `0.3-0.7`) and the MAP's large-scale excess
  comes straight back (`A = 1.36 / 1.13`, matter power `1.33 / 1.24` at `k = 0.05 / 0.1`). The
  excess tracks a band of free-but-shrunk modes just inside the likelihood's reach -- while the
  amplitude scan (sec 54.5) found no such preference at the truth's phases, so the mechanism is
  still open. Rule for now: put `k_pin` where the modes above it are ones the optimiser would
  shrink, i.e. at or just above where the measured Fisher at the MAP falls to a few (`F = 5.2` at
  `k = 0.31` here); re-measure it per configuration.

**Recommendation.** For a MAP-type reconstruction on this tracer, use `HS_PARAM=freeze
HS_KPIN=0.3`: it holds the initial power spectrum, gives the best initial and matter fields of
everything tried, does not overfit, converges in half the budget, and is insensitive to the frozen
draw at the `0.015` level. It is a deterministic approximation to sampling the unconstrained modes;
a sampler over the full field (PHASE_RESULTS secs 30-32) is the principled next step and the right
place to put the remaining information in the `0.3-0.5` band, which freeze gives up: `~5,000`
nats at the truth (oracle costs `6,308` frozen above 0.3 vs `1,319` above 0.5), of which the
freeze-above-0.5 fit recovers `~760` (`-lnL` 8,696 -> 7,933) at the price of the large-scale excess.

### 54.8 Code, figures, data

* `hs_collapse_anneal.py` gained three parametrisations of the initial field, selected by
  `HS_PARAM` (default `x` = the MAP, unchanged): `fixamp` (all amplitudes fixed at
  `sqrt(weight_k)`, phases free), `fixamp` + `HS_KPIN` (the hybrid), and `freeze` + `HS_KPIN`
  (modes above `k_pin` held at a prior draw, `HS_FREEZE_SEED`, default 7 = the start draw). The
  stationarity gate stays in `x`; a startup oracle prints the likelihood cost of the
  parametrisation at the truth. Output dirs `hs_collapse_anneal_{mode}_{fixamp|freeze}k{k_pin}`.
* New: `hs_fixamp_oracle.py` (pinning cost vs `k_pin`), `hs_fixamp_cr.py` (MAP + Laplace
  fluctuations, fine-shell Fisher at the MAP), `hs_fixamp_eval.py` (IC shells and fine-bin P(k)/r;
  `late`: forwarded galaxy and matter spectra and `-lnL` on the shared objective; `late alpha`: the
  amplitude scan), `hs_plot_fixamp.py`, `hs_plot_fixamp_slices.py`, `balance_cmaps.py`.
* Figures (`results/p_suite/`): `hs_fixamp_ic_and_galaxy.png` (initial / galaxy / matter spectra
  and `r(k)`, every arm, both seeds), `hs_fixamp_ic_slices_seed{0,1}.png` (one-cell and smoothed
  initial-field slices: the planted rings), `anneal_six_panel_hs_collapse_anneal_tslaved_freezek0.3.mp4`
  (+ `_fixampk0.3` and the MAP's final frames), `balance_derived_cmaps.png`.
* Data: `results/halo_surrogate/HS_FIXAMP_EVAL.json`.
* The six-panel notebook (`anneal_six_panel_format.ipynb`) now uses `cmocean:balance` for the
  initial field and two maps DERIVED from its halves for the densities (`balance_cmaps.py`): the
  blue half extended to black for galaxies, the red half extended to black and reversed for the
  dark matter (dark = underdense). Both are built in CAM02-UCS and resampled evenly in lightness
  (linear to `4e-14` / `0.8%`, gamut clipping `<= 6e-5`); the black extension keeps the half's own
  hue and matches its chroma slope at the join, so the per-step colour difference is continuous but
  ~30% larger below the join (`dE = 0.59-0.63` vs `0.45`). The headline tags the run's
  parametrisation from its `meta.json`. Needs `pip install cmap colorspacious` (installed in
  `LagrangianCA`).

## Section 55 -- The sliding freeze: freeze scale tied to the blur, band opened to k = 0.6, held vs resampled

The sec 54 movie showed structure above `k = 0.3` that the static freeze never lets the fit use
(its oracle cost, `6,308` nats at the truth, is the information it leaves on the table). This
section ties the freeze scale to the anneal's own blur scale and lets both run on to `k = 0.6`.

### 55.1 Scheme

* **Schedule** (`hs_collapse_anneal.py`, mode `tslavedfull`, `HS_KFINAL=0.6`): phase 1 is the
  established slaved ramp (`s: 1 -> 8`, `k_max = k_cap s/8`, `k_cap = k_Nyq/4 = 0.402`, 25 stops,
  60% of 200 iterations); phase 2 is the reference's own band opening at `s = 8` (24 stops), ending
  at `0.6` instead of the axis Nyquist. `k_max` is the centre of the factor-6 smoothstep blur
  (likelihood weight `W = 1/2` there, full below `k_max/sqrt(6)`).
* **Tied freeze scale** (`HS_PARAM=freeze`, `HS_KPIN_RATIO=c`): `k_pin(it) = c k_max(it)`; modes
  above it are held and never optimised, modes below are the MAP's. `c = 1` throughout unless
  stated: likelihood scale, blur scale and freeze scale are one number, `0.05 -> 0.6`.
* **Held vs resampled** (`HS_FREEZE_RESAMPLE=stop`): the modes not yet reached are either HELD at
  the starting prior draw, or REDRAWN from the prior at every schedule stop (49 redraws). Redrawing
  per stop, not per iteration, keeps the objective fixed inside each line search. A mode released at
  a stop starts from its current draw; that jump is applied outside the L-BFGS step, so no
  curvature pair contains it. The Fisher mass is measured with the FINAL free set so late releases
  are preconditioned by their own curvature.
* Gates (all four arms): `sigma_8` ratio `0.986 / 1.005`, evolved skewness `+23.7 / +27.7`,
  directional derivative `<= 7.6e-7`, mock stationarity `<= 7.5e-12`. Holding the modes above the
  FINAL `k_pin = 0.6` at a random draw costs only `+614 / +633` nats at the truth (vs `+6,308` at
  `0.3`).

### 55.2 Result: sliding beats the static freeze everywhere, and resampling beats holding

Initial field at the final iterate (200 iterations, `k_max = k_pin = 0.6`), `cos(dphi) / A`:

| truth | arm | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 |
|---|---|---|---|---|---|
| 0 | MAP (band to 0.4) | +0.937 / 1.16 | +0.799 / 1.19 | +0.530 / 0.56 | +0.096 / 0.11 |
| 0 | static freeze 0.3 (sec 54.6) | +0.920 / 1.04 | +0.923 / 0.97 | +0.665 / 0.80 | -0.007 / 0.99 |
| 0 | sliding, held | +0.973 / 0.99 | +0.944 / 1.06 | +0.760 / 0.78 | +0.124 / 0.57 |
| 0 | **sliding, resampled** | **+0.988 / 1.03** | **+0.956 / 1.03** | **+0.801 / 0.77** | **+0.159 / 0.57** |
| 0 | sliding, resampled, 2nd stream | +0.988 / 1.05 | +0.955 / 1.03 | +0.801 / 0.77 | +0.152 / 0.57 |
| 1 | MAP (band to 0.4) | +0.898 / 1.06 | +0.824 / 1.12 | +0.518 / 0.56 | +0.086 / 0.11 |
| 1 | static freeze 0.3 | +0.975 / 1.01 | +0.921 / 0.98 | +0.666 / 0.78 | -0.007 / 1.00 |
| 1 | sliding, held | +0.981 / 0.97 | +0.939 / 1.03 | +0.754 / 0.76 | +0.130 / 0.57 |
| 1 | **sliding, resampled** | **+0.989 / 0.95** | **+0.945 / 1.01** | **+0.784 / 0.76** | **+0.148 / 0.57** |

Forwarded at `s = 8`, seed 0 (seed 1 within `0.01-0.03`), at `k = 0.05 / 0.1 / 0.2 / 0.4`; `-lnL` on
the two shared objectives (band to `0.402` / to `0.6`; the truth pays `7,172 / 23,754`):

| arm | `-lnL` | galaxy `r` | matter `r` |
|---|---|---|---|
| MAP | 10,575 / 32,281 | .954 / .926 / .862 / .796 | .841 / .836 / .635 / .389 |
| static freeze 0.3 | 8,696 / 32,895 | .969 / .962 / .931 / .777 | .955 / .915 / .878 / .619 |
| sliding, held | **6,647 / 23,650** | .988 / .971 / .954 / .916 | .958 / .935 / .893 / .778 |
| **sliding, resampled** | 7,093 / 24,702 | **.992 / .978 / .958 / .920** | **.983 / .952 / .912 / .810** |

* **Sliding the freeze scale with the blur works.** Every constrained shell improves over the static
  freeze on both truths (`+0.006-0.07` at the two largest, `+0.09-0.14` at `0.13-0.3`), the
  `0.3-0.7` shell goes from `-0.007` to `+0.12-0.16`, and the matter field's correlation at
  `k = 0.4` rises from `0.62` (static) and `0.39` (MAP) to `0.78-0.81`. Large-scale amplitude stays
  `A = 0.95-1.06`: no MAP-style inflation.
* **Resampling beats holding** in every shell on both truths (`+0.006-0.041`), and is reproducible:
  a second resampling stream agrees to `<= 0.007` per shell.
* **Holding overfits; resampling does not.** The held arm fits BETTER than the truth on both
  objectives (by 525 / 104 nats): the free modes bend around one fixed draw of the modes above
  `k_pin`. Redrawing that draw at every stop removes the fixed target -- the resampled arm sits
  80 nats under the truth on the narrow band (inside the noise) and 950 above it on the wide one.
  Consistent with that, seed 0's largest shell stays flat under resampling (`0.980-0.988` from
  iteration 40 on) where the held arm dips mid-run (`0.976 -> 0.962 -> 0.973`) and the static
  freeze drifts (`0.984 -> 0.920`).
* Movies: `anneal_six_panel_hs_collapse_anneal_tslavedfull_freezeslide1{,rs}_kf0.6.mp4` -- the
  fitted dark matter now reproduces many of the target's individual filaments.

### 55.3 Controls: it is the SLIDING, not reaching `k = 0.6`

Seed 0, same schedule to `0.6`:

| arm | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 | matter `r`, `k = 0.4` |
|---|---|---|---|---|---|
| MAP, band to 0.6 | +0.934 / 1.14 | +0.801 / 1.19 | +0.521 / 0.60 | +0.094 / 0.14 | 0.416 |
| static freeze at 0.6 | +0.957 / **1.45** | +0.814 / **1.37** | +0.457 / 0.69 | +0.040 / 0.53 | 0.477 |
| sliding, held, `c = 0.75` | +0.952 / 0.97 | +0.930 / 0.98 | +0.717 / 0.76 | +0.061 / 0.84 | 0.751 |
| sliding, held, `c = 1` | +0.973 / 0.99 | +0.944 / 1.06 | +0.760 / 0.78 | +0.124 / 0.57 | 0.778 |
| sliding, resampled, `c = 1` | +0.988 / 1.03 | +0.956 / 1.03 | +0.801 / 0.77 | +0.159 / 0.57 | 0.810 |

* **Opening the band to 0.6 does nothing for the MAP** (it equals the MAP capped at 0.4).
* **Freezing at 0.6 from the start is barely better than the MAP, and brings back the large-scale
  inflation** (`A = 1.45 / 1.37`, matter power `1.95x` at `k = 0.1`) together with strong planting
  (excess kurtosis `+11` at `k <= 0.3`). This pins the sec 53.4 / 54.7 mechanism down: the excess
  appears whenever a band of weakly constrained modes is FREE FROM THE START and shrinks. Releasing
  each band only when the blur reaches it (sliding) removes it -- `A = 0.95-1.06`, and no
  planting at `k <= 0.3` on any sliding arm (skew `-0.07..+0.13`; excess kurtosis `-0.45..-0.84`,
  i.e. slightly PLATYKURTIC against the truth's `-0.03` -- a small departure of the other sign,
  not understood).
* **The freeze scale should sit AT the blur scale, not behind it**: `c = 0.75` (freeze trailing the
  blur, so the likelihood sees held random modes) is worse than `c = 1` in every shell.

### 55.4 What is left: the released band loses its power, and filling it costs correlation

Both sliding arms keep only `A = 0.57` in `0.3-0.7` (rms `0.38` against the truth's `1.12` in the
`0.3-0.6` band), with a notch in `P_IC(k)` just below `0.6`, deepest for the modes released last.
The mechanism is the MAP itself: for a weakly constrained mode the preconditioned step is a Newton
step on the prior's quadratic, so the first iteration after release lands on the posterior MODE,
which is near zero where `F << 1` (measured at the endpoint: `F = 4.0 / 0.54 / 0.03` at `k = 0.31 /
0.44 / 0.61`). The released band also carries mild planting (skew `+0.5`, excess kurtosis `+1.3`),
well below the fixed-amplitude fit's (`+4.5` in the same band, `+35` at `k <= 0.3`).

Adding Laplace posterior fluctuations to the released modes only (`x + xi/sqrt(1+F)` at
`k <= 0.6`, `F` measured at the endpoint on 14 shells; `hs_fixamp_cr.py SEED DIR 0.6 0.6`):

| seed 0 | 0.133-0.305 | 0.305-0.701 | `-lnL` (0.4 / 0.6) | galaxy `r` / `P`, `k = 0.4` | matter `r`, `k = 0.4` |
|---|---|---|---|---|---|
| resampled | +0.801 / 0.77 | +0.159 / 0.57 | 7,093 / 24,702 | 0.920 / 0.90 | 0.810 |
| + fluctuations | +0.760 / 0.81 | +0.090 / **0.90** | 9,174 / 32,436 | 0.783 / **0.94** | 0.701 |

(seed 1: `A = 0.91`, `-lnL` 9,275 / 32,604.) The notch fills (`A = 0.90`), the released band becomes
Gaussian (skew `+0.02`, excess kurtosis `+0.05`, rms `0.97`), and the forwarded GALAXY power is
`~1.0` at every `k` -- but correlation drops where the data are weak and the likelihood rises by
~7,700 nats on the wide band. That is the mode-versus-sample trade, not a defect: the field with
the highest correlation to the truth cannot also carry the truth's power where the data are silent.
Choose by use: the resampled endpoint is the best POINT estimate; the fluctuated one is a
(Laplace-approximate) posterior SAMPLE with the right spectrum.

### 55.5 The tie ratio from the other side, and convergence

| seed 0 | IC `r` / `A`, 0.305-0.701 | `-lnL` (0.4 / 0.6) | galaxy `r` | matter `r` | matter `P`, `k = 0.1` |
|---|---|---|---|---|---|
| `c = 1`, resampled, 200 its | 0.103 / 0.57 | 7,093 / 24,702 | .992 / .978 / .958 / .920 | .983 / .952 / .912 / .810 | 1.13 |
| `c = 1.25`, resampled | **0.217** / **0.24** | 7,048 / 24,466 | .991 / .979 / .957 / .917 | .981 / .956 / .905 / .798 | 1.22 |
| `c = 1`, resampled, 300 its | 0.107 / 0.57 | 6,926 / 24,265 | .992 / .979 / .958 / .922 | .981 / .953 / .909 / .809 | 1.16 |

* **`c = 1.25` (freeze scale LEADING the blur, final `k_pin = 0.75`)** doubles the initial-field `r`
  in `0.3-0.7` but halves that band's amplitude (`A = 0.24`), plants more there (skew `+0.88`,
  excess kurtosis `+2.3`), lets a hint of the large-scale inflation back in (`A = 1.08 / 1.11` in
  the two lowest shells), and buys NOTHING in the forwarded fields. With `c = 0.75` worse in every
  shell (sec 55.3), **`c = 1` -- freeze scale equal to the blur scale -- is the choice**: a mode is
  released when the likelihood gives it half weight.
* **Converged at 200 iterations.** 300 iterations (seeds 0 and 1) moves every shell by `<= 0.009`
  and the forwarded fields by `<= 0.004`, except seed 1's matter `r` at `k = 0.4` (`0.809 -> 0.790`); the only thing that moves is `-lnL` on the narrow band,
  now 170-250 nats UNDER the truth -- the extra iterations start fitting noise.

### 55.6 Recommendation, and the next step

**For a point estimate, use the sliding, resampled freeze**: `HS_PARAM=freeze HS_KPIN_RATIO=1
HS_FREEZE_RESAMPLE=stop HS_KFINAL=0.6`, mode `tslavedfull`, 200 iterations. It is the best, or within
`0.004` of the best, of every arm tried in secs 52-55 in every constrained shell of the initial
field (`k <= 0.3`; `c = 1.25` beats it in `0.3-0.7`, at the costs of sec 55.5) and -- up to the
scheme's own run-to-run spread of `<= 0.02` -- at every `k` of the forwarded matter field (`r = 0.98 / 0.95 / 0.91 / 0.81` at `k = 0.05 / 0.1 / 0.2 / 0.4`, against `0.84 / 0.84 /
0.64 / 0.39` for the MAP), holds the large-scale amplitude (`A = 0.95-1.05`), does not overfit,
does not plant at `k <= 0.3`, and is reproducible across resampling streams to `0.007`.
**Its limitation is the one every MAP has**: modes released where the data are weak end near their
posterior mode (`A = 0.57` in `0.3-0.7`, deepest just below the final `k_pin`). If a field with
the right spectrum is needed, add the Laplace fluctuations of sec 55.4 and accept the loss of
correlation there -- or, better, replace the frontier's optimisation by sampling: the resampled
scheme already samples the modes above `k_pin`, and extending that to Langevin/HMC moves on the
released-but-weak band (PHASE_RESULTS secs 30-32 have the HMC machinery for this box) is the
principled way to keep both the phases the data constrain and the power they do not.

### 55.7 Code, figures, data

* `hs_collapse_anneal.py`: `HS_KPIN_RATIO=c` (sliding freeze, `k_pin = c k_max`, exclusive with
  `HS_KPIN`), `HS_FREEZE_RESAMPLE=stop` (held modes redrawn at every stop; stream seeded by
  `1000 + HS_FREEZE_SEED`), `HS_KFINAL` (where `tslavedfull`'s band opening ends; default the axis
  Nyquist, i.e. the reference). Gates, oracle and Fisher mass use the FINAL free set. Output dirs
  `hs_collapse_anneal_tslavedfull_freezeslide{c}[rs]_kf0.6[_t1][_fz11|_i300]`.
* `hs_fixamp_cr.py SEED DIR KMAX KPIN`: Laplace fluctuations on any run, only at `|k| <= KPIN`.
* `hs_fixamp_gauss.py`: band-limited skew / excess kurtosis / rms (the planted-peak check).
* `hs_fixamp_eval.py`: all sec 55 arms; `-lnL` now on both shared objectives (`k_max = 0.402` and
  `0.6`). `hs_plot_fixamp.py slide`, `hs_plot_fixamp_slices.py SEED slide`.
* Figures (`results/p_suite/`): `hs_slide_ic_and_galaxy.png`, `hs_slide_ic_slices_seed{0,1}.png`,
  `anneal_six_panel_hs_collapse_anneal_tslavedfull_freezeslide1{,rs}_kf0.6.mp4` (+ final frames).
* The six-panel notebook tags sliding runs in its headline ("IC modes above `k_max` held at a prior
  draw" / "resampled at every stop").

## Section 56 -- Annealing the initial power itself: damped initial fields, and why the barrier must know

The question (user): instead of holding or resampling the modes above the band, anneal the initial
field's POWER -- modes above `k_max` zeroed, each mode's power growing from zero as the band passes
it -- so that the field only ever contains features the current likelihood can constrain and the
gradient never sees injected randomness. Compare with fitting every mode at once while annealing
only the smoothing scale.

### 56.1 Scheme

* `HS_PARAM=damp`: the forward model sees `D(k) x` with `D = smoothstep_taper(k, c k_max, 6)`, the
  likelihood's own blur kernel centred at `c k_max` (`HS_DAMP_RATIO=c`): `c = 1` gives `D = 1/2` at
  `k_max` and zero above `sqrt(6) k_max`; `c = 1/sqrt(6)` is the literal "zero above `k_max`". The
  Gaussian prior stays on the UNDAMPED `x`, so the effective prior on the physical field has power
  `D(k)^2 P(k)` -- an annealed prior spectrum: modes above the band have ~zero prior variance and are
  sent to zero, and each mode's prior variance grows from 0 to its full value as `k_max` passes it.
  Nothing random is ever injected.
* `tblur` (new schedule): the SAME `k_max` sequence as `tslavedfull` (`0.05 -> 0.402` over 60% of 200
  iterations, then `-> 0.6` in 24 stops), with the forward model at its full `s = 8` throughout -- the
  anneal is in the smoothing scale only. "All modes free, `tblur`" is the requested comparison.
* Gates pass on every arm (directional derivative `<= 6.6e-6`, stationarity `<= 5.5e-12`);
  damping the TRUTH by the final `D` costs `+1,000` nats (`c = 1`) and `+8,250` (`c = 1/sqrt(6)`,
  which at the end still zeroes everything above `0.6` and halves `0.245`).

### 56.2 Result: plain damping fails, and never recovers

Seed 0, final iterate (`k_max = 0.6`), `cos(dphi)`, and the objective each arm ends on:

| arm | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 | loss (band 0.6) |
|---|---|---|---|---|---|
| **all modes free, `tblur`** | **+0.942** | **+0.835** | **+0.542** | **+0.103** | 32,669 |
| damped `c = 1`, `tblur` | +0.318 | +0.134 | -0.016 | +0.002 | 54,250 |
| damped `c = 1`, slaved | +0.335 | +0.164 | +0.052 | -0.015 | 54,932 |
| damped `c = 1/sqrt(6)`, slaved | +0.473 | +0.556 | +0.338 | +0.058 | 57,027 |

The damped arms stall early (line search backtracking to `lr = 0.125-0.5` by iteration 50) and do
not move when the damping lifts. (The `c = 1/sqrt(6)` arm's apparently better phases are the
phases of a near-ZERO field -- it ends with `< 0.5%` of the truth's power at every `k`, sec 56.3 --
and should not be read as a better fit.)

### 56.3 Mechanism: no small-scale variance, no halos, no gradient

From each run's own per-snapshot record (`hs_anneal_trajectory.py`), the forwarded galaxy power and
the initial-field power relative to the truth's, at `k ~ 0.05 / 0.1 / 0.2`:

| arm | iteration | galaxy `P/P_true` | initial `P/P_true` |
|---|---|---|---|
| all free, `tblur` | 60 | 0.85 / 0.87 / 0.94 | 1.07 / 0.79 / 0.20 |
| all free, `tblur` | 196 | 1.05 / 0.96 / 0.89 | 1.41 / 1.54 / 0.46 |
| damped `c = 1`, `tblur` | 60 | **0.30 / 0.08 / 0.05** | 0.98 / 0.13 / 0.01 |
| damped `c = 1`, `tblur` | 196 | **0.30 / 0.12 / 0.10** | 1.11 / 0.13 / 0.02 |
| damped `c = 1/sqrt(6)`, slaved | 60-196 | **< 0.005 at every k** | < 0.005 at every k |

The damped model makes almost no galaxies, from the first stop to the last. The collapse tracer
forms a halo where the level-smoothed initial field crosses the barrier, `Phi((delta_l - B_l)/tau_l)`
-- calibrated for a field carrying the FULL variance at each level. With the small scales damped
away, no level crosses; the gates sit deep in the exponential tail of the probit, where their
derivative is negligible, so the likelihood supplies almost no gradient toward making halos; and
the prior holds each released mode near zero. The initial-field power at `k = 0.2` is still
`0.01-0.02` of the truth's at the END, when `D = 1` there: the modes were released into a
model with no working gradient for them. This is the sec 54.5 lesson (the tracer needs the
small-scale variance) in its strongest form -- and it orders the three treatments of the modes above
the band: **zero (damped) << one fixed draw (held) < redrawn every stop (resampled)**. The variance
being present matters far more than the gradient noise of redrawing it; the no-redraw variant
(held, sec 55) was slightly WORSE than resampled, not better.

### 56.4 Making the barrier know: renormalised gates bring the gradient back

The gate is calibrated for the full variance; a damped field carries less. Rescaling each level --
`B_l -> r_l B_l`, `tau_l -> r_l tau_l`, `r_l = sigma_{l,D}/sigma_l` -- is exactly a rescale of the
level field to unit relative variance for the gate (the Hessian peak weight normalises by its own
rms and is scale-invariant already). `r_l` is computed from `P(k)`, `D(k)` and the cascade's
analytic response only (`HS_DAMP_RENORM=1`; the mock and the gates keep the true barrier).

Static test at the truth (`hs_damp_barrier_test.py`): the truth damped by `D(k; k_max)`, forwarded
at `s = 8`, blurred galaxy field against the truth's (`k <= k_max`), and `-lnL` on that stop:

| `k_max` | plain barrier: `r` / `P` / `-lnL` | renormalised: `r` / `P` / `-lnL` | undamped truth `-lnL` | `r_l` (levels 4, 8, 13) |
|---|---|---|---|---|
| 0.1 | 0.62 / **0.02** / 3,941 | **0.91** / 2.6 / 1,493 | 105 | 0.29 / 0.42 / 0.67 |
| 0.2 | 0.78 / 0.32 / 4,924 | **0.92** / 1.5 / 2,469 | 898 | 0.52 / 0.71 / 0.93 |
| 0.4 | 0.93 / 0.75 / 10,212 | **0.96** / 1.14 / 8,878 | 7,060 | 0.78 / 0.93 / 1.00 |
| 0.6 | 0.97 / 0.87 / 25,826 | **0.98** / 1.04 / 25,109 | 23,754 | 0.90 / 0.98 / 1.00 |

The damped field makes halos again, in the right places, but too clustered early (`P = 2.6` at
`k_max = 0.1`: halos drawn from a smooth field all sit on its large-scale peaks).

In the anneal (`tblur`, seed 0) the gates stay alive -- forwarded galaxy power `0.8-1.06` of the
truth's at every stop, against `0.05-0.3` without renormalisation -- and the start is much faster
(`+0.72 / +0.36` at iteration 10, against `+0.47 / +0.03` for all modes free). But it plateaus
BELOW the all-free arm:

| seed 0, final | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 | initial `P/P_true`, `k ~ 0.05 / 0.2` |
|---|---|---|---|---|---|
| all modes free, `tblur` | **+0.942** | **+0.835** | **+0.542** | +0.103 | 1.41 / 0.46 |
| damped + renormalised, `tblur` | +0.814 | +0.700 | +0.507 | **+0.125** | **2.29** / 0.37 |
| damped + renormalised, slaved | +0.778 | +0.646 | +0.494 | +0.118 | -- |
| damped, plain, `tblur` | +0.318 | +0.134 | -0.016 | +0.002 | 1.11 / 0.02 |

The reason is the one sec 55.3 isolated: once a weakly constrained mode is FREE under the
Gaussian-prior MAP it shrinks (initial power `0.37` of the truth's at `k = 0.2` at the end), and
this tracer answers missing small-scale variance by inflating the large scales -- here to `2.3x`
the truth's power at `k = 0.05`, established by iteration 60 while the renormalised gates were
still strongly rescaled, and never undone. Damping releases every mode to the MAP as the band
reaches it, so it ends where the MAP ends, only via a different path. The sliding RESAMPLED freeze
never hands a weakly constrained mode to the MAP; it carries prior-draw variance until the band
constrains it. On the SAME blur-only schedule it reaches `+0.988 / +0.957 / +0.800 / +0.159`,
identical to its slaved-schedule result (sec 55) -- the step-count anneal does not matter for it.

### 56.5 Both truths, and the forwarded fields under the TRUE model

Initial field, `cos(dphi) / A`, final iterate (seed 0 / seed 1):

| arm | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 |
|---|---|---|---|---|
| sliding freeze, resampled, `tblur` | **+0.988 / +0.989** | **+0.957 / +0.946** | **+0.800 / +0.784** | **+0.159 / +0.148** |
| all modes free, `tblur` | +0.942 / +0.896 | +0.835 / +0.849 | +0.542 / +0.520 | +0.103 / +0.075 |
| MAP, slaved, band to 0.6 | +0.934 / +0.887 | +0.801 / +0.819 | +0.521 / +0.501 | +0.094 / +0.076 |
| damped + renormalised, `tblur` | +0.814 / +0.834 | +0.700 / +0.693 | +0.507 / +0.508 | +0.125 / +0.125 |
| damped + renormalised, slaved | +0.778 / +0.812* | +0.646 / +0.667* | +0.494 / +0.485* | +0.118 / +0.118* |
| damped, plain, `tblur` (seed 0) | +0.318 | +0.134 | -0.016 | +0.002 |

(* seed 1 stopped at iteration 131, `k_max = 0.43`, on a failed line search; seed 0 of the same arm
ended with its step at `1e-3`. Renormalisation on the SLAVED schedule is numerically fragile -- the
barrier is rebuilt at every stop on top of a changing step count; on `tblur` both seeds ran cleanly.)

Forwarded with the TRUE barrier (`hs_fixamp_eval.py late`, seed 0; seed 1 has the same ordering at
every `k`), at `k = 0.05 / 0.1 / 0.2 / 0.4`:

| arm | `-lnL` (band 0.4 / 0.6) | galaxy `P/P_true` | matter `r` | matter `P/P_true` |
|---|---|---|---|---|
| truth | 7,172 / 23,754 | 1 | 1 | 1 |
| sliding freeze, resampled, `tblur` | 7,112 / 24,749 | .72 / .85 / .83 / .90 | **.984 / .954 / .912 / .813** | .95 / 1.13 / .78 / .57 |
| all modes free, `tblur` | 10,586 / 30,866 | .76 / 1.07 / .89 / .75 | .822 / .875 / .720 / .492 | .86 / 1.46 / .92 / .62 |
| damped + renormalised, `tblur` | 12,409 / 33,992 | .36 / .44 / .44 / .43 | .612 / .611 / .486 / .289 | 2.01 / 1.60 / 1.30 / 1.00 |
| damped, plain, `tblur` | 24,247 / 54,024 | .56 / .10 / .10 / .06 | .439 / .235 / .205 / .039 | 1.47 / .74 / .49 / .22 |

**The renormalised arms fit a model they never leave.** Under the true barrier their final fields
make `0.4-0.6` of the truth's galaxy power, carry up to `2x` the matter power at `k = 0.05`
(seed 0; `1.26` on seed 1), and correlate
worse with the true matter field at every `k` than the plain all-free MAP. Two reasons, both
structural: the damping never fully lifts (at the final `k_max = 0.6`, `D = 1/2` at `0.6` and is
nonzero to `1.47`, so the last model is still a damped one, `+1,000` nats from the truth's by the
oracle), and the barrier the fit was made against was rescaled. Renormalisation fixes the
GRADIENT (the gates stay alive) but not the DESTINATION.

### 56.6 Answer, and what it says about the modes above the band

* **Annealing the initial power by damping does not work for this tracer**, with or without a
  renormalised barrier, on either schedule, on either truth. Plain damping kills the halos and the
  gradient with them (sec 56.3); renormalised damping keeps the gradient alive but lands in the
  large-scale-inflated basin (`A^2 = 2.3` at `k = 0.05`) and at a model the true forward does not
  reproduce (sec 56.5).
* **Fitting every mode at once, annealing only the smoothing scale (`tblur`), is a respectable
  baseline**: it matches the MAP with the step anneal (`tslavedfull`) shell for shell (`+0.94 /
  +0.84 / +0.54` vs `+0.93 / +0.80 / +0.52`), so for the plain MAP the step-count anneal buys
  little over the blur anneal alone.
* **The sliding resampled freeze beats both on every shell of both truths, on either schedule**
  (`tblur` and `tslavedfull` agree to `<= 0.001`), fits within `60` nats of the truth on the
  narrow band, and gives the best forwarded matter field (`r = 0.81` at `k = 0.4` against `0.49`).
* **What the three treatments of the not-yet-fitted modes say, together**: ZERO (damped) << the
  MAP's own shrinkage (all free) < one fixed draw (held, sec 55) < a fresh draw at every stop
  (resampled). For a peak-driven tracer the modes above the band must carry the prior's
  VARIANCE -- the barrier needs it to place halos, and every scheme that removes it (damping,
  the MAP's shrinkage, a static freeze at too high a scale) pays for it in the large scales. The
  gradient noise of redrawing that variance is not what limits the fit: held (no redraws) is
  worse than resampled on both truths (sec 55.2). The trajectory figure shows the resampled freeze
  reaching `+0.98` in the largest shell within 5 iterations and never leaving it
  (`hs_damp_trajectory.png`).

### 56.7 Code, figures, data

* `hs_collapse_anneal.py`: `HS_PARAM=damp` (`HS_DAMP_RATIO=c`; prior on the undamped field),
  `HS_DAMP_ZERO_START=1` (modes hidden at the start begin at zero -- implemented, its run stopped in
  favour of the renormalised arm once sec 56.3 made it moot), `HS_DAMP_RENORM=1` (per-level barrier
  and scatter rescaled by `sigma_{l,D}/sigma_l`, rebuilt every stop), and the `tblur` schedule.
* New: `hs_damp_barrier_test.py` (the static renormalisation test), `hs_anneal_trajectory.py`
  (per-snapshot galaxy / initial power and phases from `meta.json`), `hs_plot_damp_trajectory.py`,
  `anneal_six_panel_render.py` (the notebook's movie renderer, moved into the repo -- it had lived in
  node-local scratch and was lost twice). `hs_fixamp_eval.py` and `hs_plot_fixamp.py damp` extended.
* Figures (`results/p_suite/`): `hs_damp_trajectory.png` (the mechanism), `hs_damp_ic_and_galaxy.png`,
  movies `anneal_six_panel_hs_collapse_anneal_tblur_{kf0.6, damp1_kf0.6, damp1rn_kf0.6}.mp4`
  (all modes free / damped / damped + renormalised; the damped movies show the initial field being
  revealed as the band opens).
* Runs: `hyppm_runs/hs_collapse_anneal_{tblur,tslavedfull}_{damp*,freezeslide1rs}_kf0.6[_t1]`,
  `hs_collapse_anneal_tblur_kf0.6[_t1]`.

## Section 57 -- The sliding freeze from a Wiener-filter start, with calibrated noise at the frozen scales

The request (user): keep the sliding freeze of sec 55, but instead of redrawing the not-yet-fitted
modes entirely at each stop, add CALIBRATED noise at the frozen scales; and start from the Wiener
filter solution. All four GPUs, 160 iterations each (the allocation's remaining time), same
schedule as sec 55 (`tslavedfull`, band to `0.6`, freeze scale = blur scale).

### 57.1 Scheme

* **Wiener filter** (`HS_WF=1`), the k-diagonal filter already built for this box
  (`heft_p3_1_wf_warmstart.calibrate_response`): the tracer's linear response `T(k)` and its
  non-linearly-predictable power `N_eff(k)` are calibrated on an INDEPENDENT prior draw (never the
  truth), the data's shot noise `RES^3 noise_var` is added, and `s_WF(k) = T S / (T^2 S + N) d(k)`.
  Measured `T = 1.86 / 2.0 / 1.28 / 0.063 / 0.002` across the shells (galaxy bias ~2 at large
  scales, no linear response at small ones). On its own the WF already reaches `cos(dphi) =
  +0.983 / +0.862 / +0.495 / +0.057` (seed 0; `+0.978 / +0.822 / +0.416 / +0.042` seed 1) with
  `A = 1.02 / 0.87 / 0.40 / 0.04` -- better than the sec 53 MAP's final result in the two largest
  shells, with the Wiener filter's expected loss of power where the data are weak.
* **Held modes = a constrained realisation of the WF**: `x_held = x_WF + sqrt(g) xi`,
  `g = N/(T^2 S + N)` the filter's own posterior-to-prior variance ratio (`0.047` at the largest
  scales to `1.0` where the data are silent), `xi` a prior draw. `<|x_held|^2> = |x_WF|^2 + g w ~ w`
  (Wiener identity): the prior power, calibrated, but centred on what the data say instead of on
  zero. The fit's free modes also START at the WF.
* **Calibrated noise, not resampling**: at each stop the noise is refreshed by a variance-preserving
  step `xi <- rho xi + sqrt(1 - rho^2) xi'` (`HS_PCN_RHO`), the WF mean fixed. `rho = 0.8` keeps
  64% of the noise from one stop to the next; `rho = 0` draws fresh noise around the fixed WF mean.
  Compared with sec 55's full resampling, the held modes both move less between stops and are
  centred on the data.
* Arms: WF + noise `rho = 0.8` (seeds 0 and 1), WF + noise `rho = 0` (seed 0), and the sec 55
  prior-draw resampled freeze at the same 160-iteration budget (seed 0), as the control. All gates
  pass (directional derivative `<= 7.6e-7`, stationarity `<= 8.6e-12`).

### 57.2 Result: the Wiener start buys speed, not a better endpoint; partial refresh overfits

Final iterate (160 iterations), initial-field `cos(dphi) / A`:

| arm | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 |
|---|---|---|---|---|
| Wiener filter alone (seed 0) | +0.983 / 1.02 | +0.862 / 0.87 | +0.495 / 0.40 | +0.057 / 0.04 |
| WF start + fresh calibrated noise, `rho = 0` (s0) | **+0.989** / 0.96 | +0.956 / 1.01 | **+0.806** / 0.77 | +0.156 / 0.57 |
| prior-draw resampled, same budget (s0) | +0.988 / 1.01 | **+0.958** / 1.01 | +0.804 / 0.77 | **+0.159** / 0.57 |
| WF start + partial refresh, `rho = 0.8` (s0) | +0.984 / 1.00 | +0.950 / 1.02 | +0.793 / 0.77 | +0.154 / 0.58 |
| WF start + partial refresh, `rho = 0.8` (s1) | +0.986 / 0.87 | +0.947 / 0.99 | +0.766 / 0.76 | +0.135 / 0.58 |
| (sec 55: prior-draw resampled, 200 its, s1) | +0.989 / 0.95 | +0.945 / 1.01 | +0.784 / 0.76 | +0.148 / 0.57 |

Forwarded at `s = 8`, seed 0, `k = 0.05 / 0.1 / 0.2 / 0.4`:

| arm | `-lnL` (band 0.4 / 0.6; truth 7,172 / 23,754) | galaxy `r` | matter `r` |
|---|---|---|---|
| WF + fresh noise, `rho = 0` | 7,162 / 24,877 | .992 / .978 / .956 / .917 | **.986 / .956 / .912 / .813** |
| prior-draw resampled | 7,155 / 24,863 | .992 / .977 / .957 / .917 | .984 / .953 / .912 / .810 |
| WF + partial refresh, `rho = 0.8` | **6,909** / 24,269 | .990 / .975 / .957 / .920 | .980 / .951 / .909 / .787 |

* **The Wiener start does not change where the anneal ends** (`<= 0.003` per shell against the
  prior-draw control at the same budget; forwarded matter `r` within `0.003`). It changes how fast
  it gets there: at iteration 10 the WF arms stand at `+0.98 / +0.75` in the two largest shells
  against the control's `+0.98 / +0.25`, and they lead the `0.13-0.3` shell until iteration ~60.
  With a 160-iteration budget the control has caught up by iteration ~90.
* **Partial refresh (`rho = 0.8`) is slightly worse and overfits.** It trails in the `0.13-0.3` shell
  on both truths (by `0.013` against fresh noise on seed 0, `0.018` against sec 55's resampled run
  on seed 1) and is within `0.013` either way elsewhere, fits the narrow band 220-263 nats BETTER
  than the truth on both (the held variant's signature, sec 55.2), and its released band carries a
  little more planting (skew `+0.59`, excess kurtosis `+1.47` in `0.3-0.6`, against `+0.52-0.53 /
  +1.30-1.32` for fresh noise and for resampling). The more the held draw persists between stops, the
  more the fitted modes bend around it.
* **Fresh calibrated noise around the WF mean (`rho = 0`) equals full resampling**, as it should to
  the extent the WF mean is small at the frozen scales (`A_WF = 0.04` above `0.3`): at those scales a
  WF-centred constrained realisation IS almost a prior draw.
* Ordering of the treatments of the not-yet-fitted modes, now complete: zero (damped, sec 56) << the
  MAP's shrinkage < held draw (`rho = 1`) < partial refresh (`rho = 0.8`) < fresh draw each stop
  (`rho = 0`, WF-centred or not). **Refresh the held modes fully at each stop; start from the WF
  if early speed matters.**
* Movie: `anneal_six_panel_hs_collapse_anneal_tslavedfull_freezeslide1rswf0.8_kf0.6_i160.mp4`
  (41 frames) -- it opens on the Wiener filter (a smooth but already correct large-scale initial
  field) with the calibrated noise filling the small scales, and shows the fit sharpening scale by
  scale as the band opens.

### 57.3 Code

`hs_collapse_anneal.py`: `HS_WF=1` (Wiener-filter start; held modes = WF + `sqrt(g)` calibrated
noise) and `HS_PCN_RHO` (variance-preserving noise refresh at each stop). `hs_fixamp_eval.py`:
the sec 57 arms, and `EVAL_ONLY=token,...` to evaluate a subset. Runs:
`hyppm_runs/hs_collapse_anneal_tslavedfull_freezeslide1rs{wf0.8,wf0,}_kf0.6[_t1]_i160`.

## Section 58 -- The anneal as sequential marginalisation: the information ceiling, an oracle, and three tests

### 58.1 The frame (from a review of secs 52-57)

The anneal is SEQUENTIAL MARGINALISATION. At any stop the fit holds a posterior over the modes the
likelihood can currently see, marginalised over the modes it cannot; as `k_max` grows, modes migrate
from the marginalised set to the optimised set, and `k_pin = k_max` says "optimise exactly what the
likelihood sees, marginalise the rest". Each treatment of the not-yet-fitted modes is then an
approximation to that marginal:

| treatment of the modes above the band | what it does | measured (secs 54-57) |
|---|---|---|
| damped to zero | conditions on `x = 0` | fails completely (sec 56) |
| all free (MAP) | conditions on the shrunk value | poor |
| held at one draw | conditions on one sample | overfits (fits 525 nats better than the truth) |
| partial refresh (`rho = 0.8`) | conditions on a slowly moving sample | overfits less (220-260 nats) |
| redrawn each stop | Monte Carlo marginalisation (one draw per stop) | best |

Conditioning on an implausible value is worse than on a plausible one, which is worse than averaging
over plausible ones -- the ordering measured. "Holding overfits, resampling does not" is the
signature of conditioning versus marginalising, and `-lnL` against the truth's own, on a fixed
objective, is the tool that detects it; it is reported for every arm below.

**One correction to the review's list**: the anneal's likelihood is ALREADY in redshift space. The
forward model deposits galaxies at `x_real + v_par LOS` with the per-mass FoG smear
(`hs_collapse_anneal.make_collapse_forward_at_s`, the `pos_s` line), the mock is that same field,
and every movie's galaxy column is `delta_g^s`. RSD is not an untried source of information here.

### 58.2 The ceiling, measured in narrow shells

`hs_fisher_narrow.py` measures the likelihood Fisher `F` (per real degree of freedom, whitened, the
prior's curvature being 1) directly on narrow shells at the sec 55 resampled endpoint, on its final
objective (Rademacher probe, central FD of the log-likelihood gradient). The linear-Gaussian ceiling
on a posterior-mean `r` is `sqrt(F/(1+F))`:

| `k` | 0.093-0.13 | 0.13-0.18 | 0.18-0.25 | 0.25-0.30 | 0.30-0.35 | 0.35-0.40 | 0.40-0.45 | 0.45-0.50 | 0.50-0.55 | 0.55-0.60 | 0.60-0.65 | 0.65-0.70 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `F` (seed 0) | 169 | 63 | 21.6 | 8.1 | 3.56 | 1.46 | 0.64 | 0.30 | 0.13 | 0.057 | 0.026 | 0.009 |
| ceiling | 0.997 | 0.992 | 0.978 | 0.943 | 0.884 | 0.770 | 0.626 | 0.482 | 0.344 | 0.232 | 0.158 | 0.093 |
| achieved `r`, resampled (s0) | 0.90 | 0.84 | 0.72 | 0.58 | 0.45 | 0.36 | 0.26 | 0.16 | 0.09 | ~0 | ~0 | ~0 |
| achieved `r`, MAP (s0) | 0.66 | 0.54 | 0.40 | 0.26 | 0.13 | 0.12 | 0.05 | 0.01 | ~0 | ~0 | ~0 | ~0 |

(The review's estimate, `~0.33` for the top shell from three wide-shell values, sits somewhat below
the `0.41` these narrow shells give; the difference is the wide-shell interpolation.) Mode-weighted over `0.305-0.701` the ceiling on `r` is `0.41`
against `0.10` achieved; over `0.133-0.305` it is `~0.95` against `0.71`. **If the diagonal Fisher is
the right object, the headroom is not only at the top: the resampled freeze reaches `85%` of the
ceiling at `k = 0.16` falling to `33%` at `k = 0.47`, and the MAP `55%` falling to `2%`.**

The caveat carries the whole interpretation. This is the CONDITIONAL, diagonal Fisher at one point
of a strongly nonlinear model: the curvature along one mode with all others fixed. For a
peak-driven tracer, halo positions depend on combinations of modes, and the MARGINAL information on
a mode, `1/[F^-1]_kk`, can sit well below `F_kk` when modes couple. So the grey curve is an upper
estimate of what a point estimate can reach, and the gap to it is either an optimisation failure or
information the conditional Fisher overcounts. The oracle anneal separates the two.

### 58.3 The oracle: the gap is not an optimisation failure -- the objective's optimum is off the truth

`HS_ORACLE=1`: start AT THE TRUTH and release every mode at its TRUE value (not a draw); everything
else the sec 55 resampled scheme (seed 0, 200 iterations). If the schedule is merely failing to FIND
the information, the oracle stays near the truth; if the objective's own optimum is elsewhere, the
oracle drifts to it.

| `r / ceiling` at `k` = | 0.16 | 0.21 | 0.27 | 0.32 | 0.37 | 0.42 | 0.47 |
|---|---|---|---|---|---|---|---|
| Fisher ceiling | 0.99 | 0.98 | 0.94 | 0.88 | 0.77 | 0.63 | 0.48 |
| resampled freeze (random start) | 0.84 | 0.72 | 0.58 | 0.45 | 0.36 | 0.26 | 0.16 |
| **oracle (truth start, true release)** | **0.85** | **0.73** | **0.59** | **0.47** | **0.37** | **0.28** | **0.20** |

**The oracle ends where the random start ends** (`<= 0.02` below `k = 0.42`; its top-shell excess,
`+0.04` at `0.47` and wide-shell `cos = 0.255` vs `0.159`, is modes released at the truth in the last
few stops that have not finished relaxing). It fits the narrow band **168 nats better than the truth**
(`7,004` vs `7,172`). So the objective the scheme optimises does not have the truth as its optimum:
at each stop it CONDITIONS on one random draw of the held modes, and its optimum moves the fitted
modes to compensate for held modes that are not the truth's -- pulling even a truth start there.
The gap between the achieved `r` and the diagonal ceiling is therefore not a search problem, and
more iterations, better preconditioning or a better start (sec 57) cannot close it. Whether an
objective whose optimum does NOT depend on one draw closes it instead is what sec 58.5 measures --
and whether the ceiling it is being judged against is the right object is what sec 58.6 measures.

### 58.4 Letting the band run past the freeze scale (k_pin capped at 0.6, k_max to 1.2)

Registered prediction (review): improves `0.3-0.5` through mode coupling, nothing above `0.6`.

| seed 0 | `r / ceiling`, k = 0.16 / 0.21 / 0.27 / 0.32 / 0.37 / 0.42 / 0.47 | wide-shell `cos`, 0.133-0.305 / 0.305-0.701 | matter `r`, k = 0.4 | `-lnL` (0.4 / 0.6 / 1.2 band) |
|---|---|---|---|---|
| truth | -- | -- | 1 | 7,172 / 23,754 / 182,016 |
| resampled, band to 0.6 | 0.84 / 0.72 / 0.58 / 0.45 / 0.36 / 0.26 / 0.16 | 0.801 / 0.159 | 0.810 | 7,093 / 24,702 / -- |
| **k_pin cap 0.6, band to 1.2** | 0.85 / 0.74 / 0.60 / 0.46 / 0.36 / 0.27 / 0.20 | 0.814 / 0.185 | 0.822 | 7,527 / 24,906 / 189,565 |

**The prediction holds, modestly**: `+0.01-0.02` at `0.16-0.30`, `+0.04` at `0.47`, nothing above
`0.6`, and the forwarded matter field gains `0.012` at `k = 0.4`. The data above the freeze scale do
carry information on the fitted modes through the forward model's coupling, and the default
schedule was discarding it -- but it is a small lever at this density. (It fits the narrow band 354
nats WORSE than the truth: it is optimising a band carrying ~8x the weight, not overfitting.)

### 58.5 Averaging the gradient over M = 4 draws: a better-posed objective, the SAME answer

`HS_NDRAW=4`: four independent draws of the held modes at every stop, the objective their average,
per-draw gradients accumulated one at a time (memory 1x, cost 4x per iteration). The review's
prediction was that a gradient that is a Monte Carlo MARGINAL, rather than one draw's conditional,
would let the released band settle nearer its marginal mode. Run at 100 iterations, with a
single-draw control at the SAME iteration count (not the 200-iteration arms of sec 55, so the
comparison is matched):

| seed 0, 100 its | `cos(dphi)`, 0.025-0.058 / 0.058-0.133 / 0.133-0.305 / 0.305-0.701 | `r` per shell | `-lnL` 0.402 band | `-lnL` 0.6 band | vs the held-draw floor (58.6a) |
|---|---|---|---|---|---|
| single draw (`M = 1`) | +0.989 / +0.958 / +0.804 / +0.150 | .978 / .922 / .712 / .099 | 7,403 | 25,490 | +217 |
| **`M = 4`** | +0.989 / +0.961 / +0.805 / **+0.165** | .978 / .923 / .713 / .108 | **7,311** | **25,261** | **-12** |
| oracle, `M = 1` | +0.993 / +0.966 / +0.826 / +0.298 | .987 / .935 / .738 / .203 | 7,277 | 25,191 | -82 |
| **oracle, `M = 4`** | +0.994 / +0.965 / +0.822 / +0.289 | .987 / .933 / .734 / .195 | **7,186** | **24,991** | **-282** |

**The averaged objective is genuinely better posed -- it fits the data 229 nats better on the 0.6
band (92 on the 0.402 band) -- and recovers the truth no better at all**: `<= 0.003` in `cos` on the
three constrained shells, `+0.015` on the top shell, at 4x the cost per iteration. Seed 1 agrees
(`+0.989 / +0.947 / +0.795 / +0.141`, against the seed-1 200-iteration single-draw arm's
`+0.989 / +0.945 / +0.784 / +0.148`).

**The oracle pair is the decisive one, and it refines 58.3's mechanism.** A truth start under the
draw-AVERAGED objective drifts away from the truth by the same amount as under the single-draw one
(`cos` differs by `<= 0.009`, `r` by `<= 0.008`, at every shell) -- while fitting 200 nats better.
So what pulls a truth start away is NOT the randomness of one draw, which averaging removes: it is
that the held modes are not the TRUTH's, which averaging does not remove. Four wrong draws average
to the marginal mean model, which is systematically smoother than the model the truth builds, and
the fitted modes compensate for that just as they compensate for one draw. Monte Carlo noise in the
gradient is not what limits this fit.

### 58.6 Is the ceiling the right object? Two measurements say it is not

58.2 stated the caveat; these price it.

**(a) Marginalising over the held modes is a real effect and a small one.** The anneal never knows
the modes above `k_pin`; it holds a draw. A draw is not the truth, so the model it builds differs
from the model the truth builds EVEN IF every fitted mode is exact, and that difference acts as
noise on the band which the shot-noise-only Fisher does not carry.
`investigations/hs_marginal_noise.py` measures it directly as
`Delta = fwd(truth) - fwd(truth below cut + draw above cut)`, shell-averaged, against the
shot-noise power (`9.383e8` analytic, `9.381e8` in the realisation), and turns it into a marginal
Fisher `F' = F/(1+q)`, `q = P_stoch/P_shot` (4 draws):

| `q` at `k` = | 0.13-0.18 | 0.25-0.30 | 0.35-0.40 | 0.45-0.50 | ceiling there (cond. -> marg.) |
|---|---|---|---|---|---|
| cut at `k > 0.6` (the endpoint) | 0.058 | 0.058 | 0.062 | 0.070 | 0.992->0.992, 0.943->0.940, 0.770->0.761, 0.482->0.469 |
| cut at `k > 0.402` (mid-anneal) | 0.159 | 0.201 | 0.311 | 0.364 | 0.992->0.991, 0.943->0.933, 0.770->0.726, 0.482->0.426 |

**At the endpoint the correction moves the ceiling by `<= 0.013` anywhere** -- against achieved `r`
of `0.84 / 0.58 / 0.36 / 0.16` in those shells. Real, quantified, and not the gap. Seed 1 replicates
(`q = 0.058` at `0.30-0.35` for the `k > 0.6` cut, ceiling `0.875 -> 0.870`).

The same measurement fixes the zero point every arm's `-lnL` should have been compared against.
A field that is the TRUTH below the cut and a draw above it fits the band **1,519 nats WORSE than
the truth** (`k > 0.6`; `1,884` at `k > 0.402`; scatter across 4 draws `+-30`; seed 1 gives `1,491`
and `1,886`). That is the price of not knowing the small scales, and against it:

| seed 0, `k_max = 0.6` band | `-lnL` - truth's | vs the held-draw floor `+1,519` |
|---|---|---|
| resampled, 300 its | +512 | **-1,007** |
| WF start + calibrated noise | +515 | -1,004 |
| oracle (truth start), 200 its | +742 | -777 |
| resampled, 200 its | +949 | -570 |
| resampled, 100 its | +1,737 | +218 |
| MAP (sec 53) | +8,527 | +7,008 |

**Every converged arm fits BETTER than a field with every mode below `0.6` exactly right.** There is
no reading of that under which the fit is starved of information: it is spending fitted modes to
compensate for held modes that are not the truth's -- 58.3's mechanism, now with a number on it.

**(b) The identity the ceiling rests on fails outright in this model.** If the per-shell `F` were the
Fisher's spectrum, the posterior mode would fit the `k < 0.6` band `0.5 sum_dof F/(1+F)` =
**10,334 nats better than the truth** (`~20,700` constrained real dof, `~9,000` nats of it at
`0.2 < k < 0.6`). No arm beats the truth at all. `investigations/hs_truth_descent.py` settles why,
with no optimiser, anneal, freeze or draw in the way: start AT THE TRUTH (every mode true, nothing
held) and take the step that same diagonal model prescribes, `x <- x_true - t H^-1 g`,
`H = 1 + F(k)`, with a line search over `t`:

| from the truth | `0.5 g^T H^-1 g` | best `t` | objective `U` | `-log prior` | `-lnL` vs truth's |
|---|---|---|---|---|---|
| truth | 1,042,323 | -- | 1,072,100 | 1,048,346 | 0 |
| after 1 step | 51,390 | 1.00 | 39,917 | 8,328 | **+7,835 (WORSE)** |
| after 8 steps | 15,984 | 0.25 | 32,050 | 5,953 | +2,343 (still worse) |

**One prescribed step drops the objective by `1.03e6` nats and makes the data fit `7,835` nats
worse**, because it annihilates the field: the prior term falls by a factor `126`. Seed 1 replicates
exactly this (prediction `10,240` nats; first step `U 1,070,454 -> 39,718` with the fit `7,601` nats
worse; the line search finds no descent at all after 5 steps, with the fit still `3,325` nats WORSE
than the truth's). That is the MAP
shrinkage pathology secs 52-57 exist to avoid, now measured from the truth and priced -- and it is
why `0.5 sum F/(1+F)` is not realisable here. The linear-Gaussian identity behind
`sqrt(F/(1+F))` assumes shrinking an unconstrained mode is FREE in likelihood. In this model it is
not: the small-scale modes are what MAKE the halos, so shrinking them costs likelihood
(`+30,585` nats for the damped arm, which zeroes them outright). A per-mode curvature cannot see
that collective, non-quadratic response, so the diagonal `F` describes a bowl the posterior does
not have.

**Verdict.** The `r`-versus-ceiling gap of 58.2 is not an optimisation failure (58.3's oracle), not
single-draw gradient noise (58.5's `M = 4`), and not the marginalisation over held modes (58.6a,
`<= 0.013`). It is the diagonal-quadratic model failing where it is applied, and the ceiling is
therefore an estimate that overstates what a POINT estimate can reach -- exactly the caveat 58.2
stated, now measured rather than asserted. **The quantity `sqrt(F/(1+F))` claims to bound is a
posterior MEAN's `r`, and sec 58.6(b) shows this posterior's mode is nowhere near its mean. No
point estimate measures it. Sampling does (58.7).**

### 58.7 Sampling the released band: the first HMC on this posterior

58.6 leaves one thing unmeasured. `sqrt(F/(1+F))` is a statement about a posterior MEAN, every arm
in secs 52-58 is a point estimate, and 58.6(b) shows this posterior's mode is nowhere near its mean.
The estimator the ceiling is about has never been computed here. `investigations/hs_band_hmc.py`
computes it: HMC on the RELEASED band (`k <= 0.6`), the modes above frozen at the endpoint's own held
draw -- the same conditional the anneal's last stop optimises, so the comparison is like for like.
Mass `M = 1 + F(k)` (the anneal's own shell Fisher), the runner's `conj(grad)` convention, momentum
drawn as `sqrt(M) x (a whitened prior draw)` so that it is a valid rfft of a REAL field -- drawing
Re/Im independently is exactly the trap `heft_prior.draw_prior_s_hat`'s own docstring documents.

**Gated before it was trusted** (`hs_band_hmc_gate.py`): the same leapfrog against the PRIOR ALONE,
whose answer is known, with a deliberately non-trivial mass so the M-weighted momentum is exercised.
A factor of two in the momentum's or the kinetic energy's degree-of-freedom convention leaves a
chain looking healthy -- acceptance near 1, `dH` small -- while sampling variance `0.5` or `2`.
Measured, 600 kept iterations: per-shell `E|x|^2 / (prior draws' own)` = `0.965 / 0.979 / 1.002 /
0.999`. PASS. (A second thing that run settles: at `eps = 0.126`, `L = 10` the prior-only target
accepts `0.63` -- a `~5.7e4`-dimensional Gaussian needs `eps ~ D^(-1/4)`, and the real chain's own
`eps = 0.039` is conservative, not mistuned.)

The chain works on the first try: acceptance `0.85` in the pilot and `0.9-1.0` in production,
`|dH| <= 0.5`, `eps = 0.038-0.039` after adaptation, `22 s` per iteration at `L = 10`. And it
immediately does the thing a correct sampler must do and no optimiser does: it climbs OFF the
optimum into the typical set. `U` goes from `1,050,8xx` at the anneal's endpoint to `1,073,7xx` by
iteration 70, against the `~1,078,000` a `~5.7e4`-dof Gaussian posterior sits at; a SAMPLE is
correspondingly less correlated with the truth than the point estimate is
(`r` in `0.133-0.305`: `0.706` at the endpoint -> `0.59-0.62` in the typical set).

**The result, and it closes the section.** Three chains (`175/175/140` iterations, `L = 10`, burn-in
`85/85/70`), 250 kept samples, `tau_int = 18-30` per shell so **`n_eff ~ 8`** -- the pooled mean is
still carrying residual posterior scatter, which biases its `r` LOW, so both the raw and the
`n_eff`-deconvolved numbers are given (`hs_band_hmc_eval.py`; the deconvolution solves
`E|x_i|^2 = |m|^2 + s^2`, `E|xbar|^2 = |m|^2 + s^2/n_eff` for `|m|` and rescales `r` -- an estimate
from ONE sample's amplitude and a `tau`-based `n_eff`, not a measurement):

| seed 0 | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 |
|---|---|---|---|---|
| anneal endpoint (the point estimate) | `r +0.976`, `A 1.03` | `+0.919`, `1.03` | `+0.706`, `0.77` | `+0.103`, `0.57` |
| posterior MEAN, pooled, raw | `+0.976`, `1.05` | `+0.922`, `1.04` | `+0.673`, `0.80` | `+0.078`, `0.61` |
| **posterior MEAN, `n_eff`-deconvolved** | **`+0.979`** | **`+0.924`** | **`+0.694`** | **`+0.088`** |
| one posterior SAMPLE | `+0.975`, `1.06` | `+0.907`, `1.06` | `+0.560`, `0.96` | `+0.050`, `0.99` |
| the diagonal ceiling (58.2), mode-weighted | `~1.00` | `~1.00` | `~0.95` | `0.41` |

**The posterior mean lands on the point estimate** -- `+0.003 / +0.005` above it on the two
constrained shells and `-0.012 / -0.015` below on the two weak ones, all inside what `n_eff ~ 8`
can resolve -- **and nowhere near the ceiling** (`0.69` against `~0.95` at `0.133-0.305`, `0.09`
against `0.41` above it). The estimator `sqrt(F/(1+F))` is a statement ABOUT does not reach it
either. That is an independent confirmation of 58.6 from the one direction 58.6 could not close by
itself, and it also says the sliding resampled freeze of sec 55 is not leaving anything on the
table that sampling recovers: it is already at the posterior mean's own correlation.

> **CORRECTED BY 58.8 -- read that first.** The `n_eff`-deconvolution in this table is the wrong
> estimator: the unbiased one is `sqrt(r A)`, and it puts the posterior mean at `0.73 / 0.22` on the
> two weak shells, not `0.694 / 0.088`. The conclusion survives at `k < 0.3` (the point estimate
> reaches `99%` of the ceiling) and FAILS above it, where the mean is `2.1x` the `c = 1` arm. The
> `0.088` in this section must not be quoted.

The sample column is worth reading too: a single posterior draw carries the FULL prior amplitude
where the data are weak (`A = 0.96 / 0.99` in the two weak shells, against the point estimate's
shrunk `0.77 / 0.57`) at `r = 0.56 / 0.05`. That is the correct behaviour that no point estimate
has -- the sampler puts the right amount of power in the unconstrained modes without being told to,
which secs 54-57 had to engineer by hand (fixed amplitudes, held draws, resampling).

**Scope, stated plainly: this is a pilot.** `n_eff ~ 8` from 250 samples; the trajectory is short
relative to the posterior's own scale (`L eps = 0.39` against the `~1.6` a unit-scale Gaussian
wants), which is exactly why acceptance sits at `0.94-0.95` with `|dH| <= 0.5` -- the chain is
cheap per iteration and slow per independent sample. The fix is the one sec 30 reached for the
HEFT HMC: `L = 40-50` at this step, or NUTS. Nothing here needs more anneal arms.

**Files** (all new, `investigations/`): `hs_marginal_noise.py`, `hs_truth_descent.py`,
`hs_band_hmc.py`, `hs_band_hmc_gate.py`, `hs_band_hmc_eval.py`, `hs_fisher_narrow.py`,
`hs_plot_ceiling.py`. Figure: `results/p_suite/hs_fisher_ceiling.png` (the posterior-mean curve on
it is the RAW pooled mean, not the deconvolved one). JSON: `results/halo_surrogate/
HS_FISHER_CEILING.json`, and per-run `fisher_narrow.json` / `marginal_noise.json` /
`truth_descent.json` / `band_hmc_1[123].npz` under `$SCRATCH/hyppm_runs/`.

### 58.8 The ceiling that is a theorem -- and the correction it forces on 58.7

Sec 58.6 demolished `sqrt(F/(1+F))` without putting anything in its place. A reviewer supplied the
replacement, and it needs no Gaussianity, no quadratic approximation and no Fisher. For the
posterior mean `m = E[x|d]` the tower property gives `<m x> = <m^2>`, so for ANY estimator `xhat(d)`

    r(xhat, x) = <xhat x> / sqrt(<xhat^2><x^2>) = <xhat m> / sqrt(<xhat^2><x^2>)
               <= sqrt(<m^2>/<x^2>) = r(m, x)                         (Cauchy-Schwarz)

**The posterior mean maximises `r`, and `r(m,x) = rms(m)/rms(x) = A(m)`** -- `r` and `A` must
COINCIDE shell by shell for a converged mean, which is a convergence diagnostic that needs no
reference at all.

**One correction to the reviewer's own use of it, and it changes the headline.** Reading `r(m,x)`
straight off a finite chain is wrong in a way that matters: with `mhat = m + eta`, the cross term is
unbiased (`<mhat x> = <m^2>`, since `eta` is independent of `x`) but the amplitude is NOT
(`<mhat^2> = <m^2> + <eta^2>`). Writing `P_m = <mhat x> = r(mhat) A(mhat) P_x` gives

    r(m, x) = sqrt( r(mhat) * A(mhat) )        EXACTLY, at any chain noise level

-- the geometric mean of the two numbers, not either one. Sec 58.7's `n_eff`-deconvolution was
solving the right equations the wrong way (it used the biased amplitude on both sides), and reading
`r(mhat)` directly, as the review did, inherits the full bias.

**Gated on a problem with a closed-form answer** (`hs_posterior_ceiling.py`, part 1): `x ~ N(0,1)`,
`d = x + n`, exact `r(m) = 1/sqrt(1+sigma^2)`, then `m` corrupted with independent noise of size
`eta` to imitate a short chain:

| `sigma` | exact `r(m)` | `r(mhat)`, `eta=0.3` | `A(mhat)` | `sqrt(rA)` |
|---|---|---|---|---|
| 0.5 | 0.8944 | 0.8483 | 0.9418 | **0.8939** |
| 1.0 | 0.7071 | 0.6524 | 0.7663 | **0.7070** |
| 2.0 | 0.4472 | 0.3704 | 0.5377 | **0.4463** |

**And confirmed empirically on the chains themselves**, which is the stronger test because the noise
there is real and correlated: three estimates with wildly different `n_eff` agree on `sqrt(rA)`
while disagreeing on everything that goes into it.

| estimate (seed 0) | `r(mhat)` at 0.133-0.305 | `A(mhat)` | `sqrt(rA)` | `sqrt(rA)` at 0.305-0.701 |
|---|---|---|---|---|
| 2 pilot chains (45 its, no burn-in) | 0.698 | 0.781 | **0.738** | **0.239** |
| one production chain (90 samples) | 0.589 | 0.898 | **0.727** | **0.222** |
| 3 chains pooled (250 samples) | 0.669 | 0.800 | **0.731** | **0.217** |

`r` swings by `0.11` and `A` by `0.12`; the estimator moves by `0.011`.

**The measured ceiling, and the correction to 58.7:**

| seed 0 | 0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 |
|---|---|---|---|---|
| **measured ceiling `r(m,x)`** | `1.01` (*) | `0.98` | **`0.73`** | **`0.22`** |
| sec 58.7's `n_eff`-deconvolution | 0.979 | 0.924 | 0.694 | **0.088** |
| best point estimate (`k_pin` cap / sliding `c=1`) | 0.977 | 0.921 | 0.724 | 0.123 / 0.103 |
| `|r - A|` of the pooled mean (convergence) | 0.06 | 0.12 | 0.13 | 0.54 |

(*) `1.01 > 1` is impossible and sets the shell-noise scale: `~1%` in the 38-mode lowest shell.

**Sec 58.7's conclusion was half right and is corrected here.** At `k < 0.3` the posterior mean does
land on the point estimate -- `0.73` against `0.724`, i.e. the sliding resampled freeze reaches
`99%` of the ceiling, so nothing is being left there. **Above `k = 0.3` it does not: the ceiling is
`0.22` and the `c = 1` arm reaches `0.103`, 47% of it.** The claim that the anneal "is already at
the posterior mean's own correlation" holds in the science band and fails above it, and the `0.088`
both 58.7 and the review quoted for that band is a factor `2.5` too low.

**The bound holds, and one arm already saturates it.** Checked against all 20 arms on file
(wide shells, seed 0): **zero exceed `r(m)` by more than `0.02`** -- a non-trivial consistency check
of the theorem, the chains and the whole measurement chain at once. And `sliding 1.25, resampled`
(sec 55.3, tie `c = 1.25`) reaches **`0.217` at `0.305-0.701`, the ceiling itself**, at a cost of
`0.015` at `0.133-0.305`. That retroactively explains sec 55.3's own unexplained note that
`c = 1.25` "beats it in `0.3-0.7`": it was not a quirk of the tie, it was the arm reaching the
information the `c = 1` tie leaves on the table. **The `0.3-0.7` band's information is reachable by
a point estimate -- just not by the tie this project standardised on.**

> **CORRECTED BY 60.1.** The `0.305-0.701` shell straddles the `c = 1` loop's final `k_pin = 0.6`, so
> 41% of its modes were the held prior draw. With held modes replaced by their conditional mean (the
> estimate to report), `c = 1` reaches `0.196` (80%) and the cap arm `0.240` (98%); in NARROW shells
> `c = 1.25` is WORSE than `c = 1` from `0.13` to `0.50`. Its "win" here is withdrawn.

**Where the Fisher ceiling was actually wrong** (narrow shells, measured / Fisher): `0.96` at
`k = 0.093-0.13`, `0.90` at `0.13-0.18`, `0.76` at `0.18-0.25`, `0.48` at `0.30-0.35`, `0.32` at
`0.45-0.55`. It is right where `F >> 1` and the model is locally linear, and wrong by up to `3x`
from `k ~ 0.18` up -- exactly the regime 58.6(b) identified, now with the departure quantified
rather than argued.

**An honest anomaly, and it is informative.** In the NARROW shells at `0.3-0.5`, several arms exceed
this chain's measured ceiling by `~15%`, beyond the chain-to-chain spread (`0.216-0.249` at
`k = 0.40-0.45`). A theorem cannot be violated, so the measured number must be an UNDERESTIMATE --
and the reason is structural: sec 58.7's chain samples a CONDITIONAL posterior, with every mode
above `k = 0.6` frozen at one draw, so its mean is `E[x | d, x_{>0.6} = draw]`, not `E[x | d]`.
Conditioning on small scales that are not the truth's costs information in exactly the band that
couples to them. **That is a measurement of what the freeze costs, not a failure of the theorem**,
and it is why the unconditional chains (below) matter. Figure:
`results/p_suite/hs_fisher_ceiling.png` now carries the measured ceiling (black, with the
chain-to-chain spread shaded) alongside the superseded Fisher curve (grey).

**Standing rules this adds.** (1) The ceiling for any reconstruction in this project is
`r(m,x) = sqrt(r A)` measured from a chain, never a Fisher expression. (2) Report `|r - A|` per
shell as the convergence proof; a mean whose `r` and `A` differ has not converged and its `r` is
biased LOW. (3) Never read a posterior mean's `r` off a short chain directly.

### 58.9 The four follow-ups, measured: longer trajectories, no freeze, the mass, and density

Sec 58.8 left the ceiling measured on a chain that was short (`L = 10`) and CONDITIONAL (every mode
above `k = 0.6` frozen at one draw). Four runs fix those and answer the open questions, all
warm-started from the anneal's own endpoint -- which is the anneal's remaining job.

**(1) Longer trajectories turn the pilot into a measurement.** `L = 40` at the same step
(`L eps = 1.34`, the quarter-period a unit-scale Gaussian wants, against `0.39` before):
`tau_int` per shell falls from `18-30` to **`25 / 10 / 5`**, and the convergence diagnostic
`|r - A|` reaches **`0.019`** at `0.305-0.701` -- converged, by the identity's own test, exactly
where the question is. Two chains, 280 samples, acceptance `0.84 / 0.93`.

**(2) Freeing the modes above the band RAISES the ceiling, confirming 58.8's anomaly was real.**
58.8 flagged that arms exceeded the conditional chain's narrow-shell ceiling by `~15%`, and
predicted the freeze was costing information. Sampling every mode instead:

| seed 0, `r(m,x) = sqrt(rA)` | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 | `|r-A|` at 0.305-0.701 |
|---|---|---|---|---|
| conditional (`k > 0.6` frozen, `L = 10`) | 0.979 | 0.731 | 0.217 | 0.54 |
| **unconditional (all modes, `L = 40`)** | **0.969** | **0.760** | **0.244** | **0.019** |

`+0.029` and `+0.027` on the two weak shells. **The bound now holds against every one of the 20
arms with zero violations** (it did not, in narrow shells, against the conditional chain), and
`sliding 1.25, resampled` sits at `0.217`, `89%` of the ceiling rather than exactly on it -- so
58.8's reading that the `0.3-0.7` information is essentially reachable by a point estimate stands,
with a little headroom left rather than none.

**(3) The Fisher mass is helping, not hurting -- the hypothesis is refuted.** The review reasoned
that `M = 1 + F` makes the `F = 169` modes 170x heavy and could be what makes them crawl. Running
the identical chain at `M = 1`: the adapted step collapses from `eps = 0.040` to **`0.0097`**
(`4.1x` smaller), because with unit mass the STIFF low-k directions (curvature up to `1 + F ~ 9000`)
set the stability limit at `eps < 2/sqrt(F)`. At the same iteration count the unit-mass chain is far
less converged (`|r - A| = 0.375` vs `0.019` at `0.305-0.701`; `tau_int` `13` vs `5`). **It agrees
on the answer** -- `sqrt(rA) = 0.756 / 0.240` against `0.760 / 0.244`, as two correct samplers of the
same posterior must -- which is itself a good check that the ceiling does not depend on the
preconditioner. The short trajectory, not the mass, was the binding constraint.

**(4) Tenfold tracer density, measured rather than assumed -- and `PHASE_INFERENCE.md` sec 1.2's
motivating number is overstated.** A fresh anneal and chain at `n_bar = 3e-3` (same mock, schedule,
seed; `SMOOTH_SUFFIX=nbar3e3` so it cannot overwrite the `3e-4` run; mass scaled by 10 since
`F ~ n_bar`):

| | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 |
|---|---|---|---|
| ceiling at `n_bar = 3e-4` | 0.969 | 0.760 | 0.244 |
| **ceiling at `n_bar = 3e-3`** | **1.001** (*) | **0.870** | **0.393** |
| measured gain | 1.03x | 1.14x | **1.61x** |
| what `r^2 = F/(1+F)`, `F ~ n_bar` predicts | 0.998 | 0.966 | **0.628** |
| point estimates only (both anneals, 100 its) | 0.962/0.925 | 0.763/0.709 | 0.144/0.096 = 1.50x |

(*) `> 1` again marks the shell-noise scale, `~2-3%` here.

**The linear-Gaussian scaling is accurate where the mode is already well constrained (`0.998`
predicted, `1.001` measured) and overstates the gain by `59%` exactly where the density argument is
made: it promises `0.63` at `0.3-0.7` and the posterior delivers `0.39`.** That is the same
identity sec 58.6(b) demolished, used a second way, failing in the same regime and direction. The
two independent routes to the true number agree: `1.61x` from the ceilings, `1.50x` from the point
estimates. **Tenfold density is worth roughly `1.5-1.6x` in phase correlation at `0.3-0.7`, not the
`2-3x` the formula implies** -- which is the number the ladder-floor/ELG decision should use.

Caveats kept attached: the `n_bar = 3e-3` chain is ONE chain with `|r - A| = 0.17` (not converged
to the standard the `3e-4` pair reached), so its ceiling is the least settled number here; and the
`0.3-0.7` comparison rests on a single truth seed.

**Files** (all `investigations/`): `hs_posterior_ceiling.py` (the theorem, its toy gate, the
per-chain spread and the bound check), `hs_band_hmc.py` (now with `HB_KSAMPLE`, `HB_MASS`,
`HB_MASS_SCALE`, `HB_NBAR`, `HB_START`, `HB_TAG`, `HB_MOVIE`), `hs_band_hmc_eval.py`,
`hs_band_hmc_gate.py`. Figure: `results/p_suite/hs_fisher_ceiling.png`, now plotted against the
measured ceiling with its chain-to-chain spread. JSON:
`results/halo_surrogate/HS_POSTERIOR_CEILING.json`.

### 58.10 Error bars on the ceiling, a BGS-like density, and the scaling law

Sec 58.9 quoted `1.61x` for tenfold density from one chain per density with no uncertainty. Nine
chains across three densities and two truth seeds now put errors on it (`hs_ceiling_errors.py`),
and add the density a bright low-z sample would have. `n_bar = 3e-4` is LRG-like, `1e-2` is DESI
BGS Bright near its low-z peak -- the right comparison for a `z = 0` box. **Only the shot-noise
level changes; the tracer's bias, barrier and FoG are identical**, so this isolates density from
sample definition. In rms noise/signal the three points are `3.38 / 1.07 / 0.59`.

**Three error terms, and they do not enter the ceiling and its RATIO the same way.** Chain
(Monte Carlo) error from the spread across independent chains and from the running-mean trace;
mode/realisation error inside a shell from a delete-one-block JACKKNIFE; and realisation error
across truth fields from a second seed. The jackknife is PAIRED -- the same blocks are dropped at
both densities -- so the shared realisation cancels in the ratio, which is why the ratio is far
better determined than either ceiling in it.

| seed 0 | `n_bar=3e-4` | `3e-3` | `1e-2` (BGS) |
|---|---|---|---|
| `0.058-0.133` | `0.969 +- 0.001` | `0.998 +- 0.004` | `1.039 +- 0.001` (*) |
| `0.133-0.305` | `0.760 +- 0.004` | `0.873 +- 0.006` | `0.922 +- 0.000` |
| `0.305-0.701` | `0.244 +- 0.004` | `0.393 +- 0.002` | `0.433 +- 0.003` |

(*) `> 1` marks the shell-noise floor, `~3-5%` here; drift is `<= 0.005` everywhere and
chain-to-chain agreement `<= 0.008`, so the estimates are stationary.

**The realisation term dominates the absolute numbers.** Truth seed 1 gives `0.739 / 0.236` where
seed 0 gives `0.760 / 0.244` -- scatter `0.020 / 0.008`, three to five times the chain and jackknife
terms. **A single-seed absolute ceiling is good to `~2-3%`, not `~0.5%`.** It cancels in the ratio.

**The ratios, with the linear-Gaussian prediction that `PHASE_INFERENCE.md` sec 1.2 rests on:**

| ratio vs `3e-4` | `0.133-0.305` | `0.305-0.701` |
|---|---|---|
| `3e-3` (10x) measured | `1.15 +- 0.01` | **`1.61 +- 0.03`** |
| `3e-3` predicted by `r^2 = F/(1+F)`, `F ~ n_bar` | `1.27` | `2.55` |
| `1e-2` (BGS, 33x) measured | `1.21 +- 0.01` | **`1.78 +- 0.03`** |
| `1e-2` predicted | `1.30` | `3.38` |

**And the law behind it.** Turning each ceiling into an effective Fisher `F_eff = r^2/(1-r^2)` and
fitting `F_eff ~ n_bar^beta` across the three densities:

| shell | `F(3e-4)` | `F(3e-3)` | `F(1e-2)` | `beta` |
|---|---|---|---|---|
| `0.133-0.305` | 1.37 | 3.19 | 5.65 | **`0.40 +- 0.03`** |
| `0.305-0.701` | 0.063 | 0.183 | 0.231 | **`0.38 +- 0.01`** |

**Information grows as `n_bar^0.4`, not `n_bar^1`.** The linear-Gaussian argument assumes `beta = 1`
because it treats the galaxies as independent samples of a fixed field; this forward model's
information saturates far faster, because past a point the limit is the TRACER's own relation to
the field, not how finely it is sampled. The measured 33x step is the clearest statement: going
from LRG to BGS density buys `+10%` at `0.3-0.7` over the 10x point (`0.393 -> 0.433`) for `3.3x`
more galaxies.

**Consequence for the ladder-floor / ELG question this was run to answer**: extending to a denser
sample is worth `~1.6-1.8x` in phase correlation at `0.3-0.7`, not the `2-3x` the formula implies,
and the returns are already flattening by BGS density. Judge that against the translation-covariance
cost with `beta = 0.4`, not `beta = 1`.

Caveats kept: one truth seed for the ratios (the realisation term cancels in the ratio by
construction but its residual is not measured); BGS chains have the largest `|r - A|` (`0.27` at
`0.133-0.305`) though with `drift <= 0.004`, so the ceiling estimate is sound while the BGS mean
FIELD is the least converged of the three.

## Section 59 -- A non-periodic, lightcone-geometry HMC with the collapse tracer and RSD

> **TRACER CAVEAT (60.3): every run in this section used the SMT barrier with SC-fitted biases**, not
> the SC barrier of secs 52-58 -- the launches never exported `HS_BARRIER=sc` and the loader then
> defaulted to SMT (now fixed in code). Mock and fit shared it, so the sampler findings stand; the
> absolute numbers (`sigma(d_gal)`, `sqrt(rA)`, `U`) belong to a different tracer. Sec 59.1's
> misspecification runs DID use SC and are unaffected.

Per explicit user request: wire an EXPERIMENTAL lightcone-style HMC onto the aperiodic forward
model, collapse tracer and RSD, on a 1 Gpc/h box with the observer in a corner.
`investigations/lightcone_hmc_collapse.py`.

**What is genuinely new.** Sec 58's chains sample a PERIODIC 250 Mpc/h box at ONE output epoch. The
lightcone work (CLAUDE.md's own lightcone sections) evolves open chunks but only ever forward, never
under a gradient. This is the first time the three are composed: `hyppm.chunked.run_chunk` (open
boundary, buffer, 2LPT ghosts from the super-box, particle-inflow BC) supplies the dynamics, every
particle is observed at the epoch its own comoving distance from a CORNER observer crosses the
shrinking shell, the collapse ladder paints galaxies with a RADIAL redshift-space displacement (a
corner observer has no single line-of-sight axis, so the plane-parallel `LOS` every previous script
used is wrong here), and `jax.grad` of that likelihood drives HMC.

Geometry, following sec 32's survey-window pattern with a lightcone in place of a static footprint:
prior on a periodic 1 Gpc/h super-box at `RES = 512` (`dx = 1.953125`); the observed cube at the
corner; the observer at `(0,0,0)`; ONE open chunk = that cube plus a `50.8` Mpc/h buffer.

**`dx` is not a free parameter, and that decides the geometry.** The ladder's levels are PHYSICAL
smoothing scales, `sigma_l = 0.863 x 1.1696^(l+2)` Mpc/h, i.e. `2.2-9.1` Mpc/h for the active levels
4-13, calibrated at `dx = 1.953`. A first attempt at `dx = 3.906` (1 Gpc at `RES = 256`, chosen to
make the chain affordable) produced `sigma(d_gal) = 0.0003` -- the tracer VANISHES, because no level
is resolved. **Box size, not resolution, is what can be traded for speed here.**

**The amplitude trap caught again, by its own signature.** The next run gave
`sigma(d_gal) = 0.0000`. Cause: `forward()` applied the whitening map `s2x` to a field that was
ALREADY whitened (`x_true = s2x(draw(...))`), double-whitening it. No ratio-based statistic could
see this. The standing rule's own remedy is now in the script -- an ABSOLUTE, dimensional check
printed and asserted before the mock is built -- and it reads `std(delta_L) = 2.5991`,
`skew = +0.000`, against the anneal's own independently-computed `2.5944`. With that fixed the
galaxy field carries real signal: `sigma(d_gal) = 7.06` at `n_bar = 3e-3` against a noise rms of
`6.69`.

**Honest limitation of the lightcone itself.** A 1 Gpc/h box with a corner observer spans only
`z ~ 0-0.25`, and BullFrog steps uniformly in `D`, so only the last few step boundaries fall inside
the horizon: the shell enters the box at boundary 13 of 16 (`N_P = 16`, 4 epochs retained) or 7 of
8 (`N_P = 8`, 2 epochs). The geometry and the per-particle selection are real and active, but the
lightcone is COARSELY SAMPLED IN TIME at this box size. Resolving it properly wants a schedule with
steps concentrated near `a = 1` -- a schedule change, not a new mechanism.

**Two `hyppm.chunked` additions, both default-off and gate-verified**: `collect_history` returns
every step boundary's `(x, pi)` (a lightcone needs the history -- the final state is not the
observable), and `collect_from` keeps only the LATE boundaries, since for a box far inside the
horizon the early snapshots can never be selected and retaining them is pure memory cost.

**Gradient memory was the binding constraint, and the fix is the project's own store-vs-recompute
trade.** Differentiating through the 512^3 super-box 2LPT asked for `64.7 GiB`. Wrapping just that
sub-computation in `jax.checkpoint` -- recompute the global FFTs in the backward pass rather than
storing their intermediates -- is what makes the chain fit beside the chunk's own backward pass.

**Two chains, and the comparison between them is the result.** `n_bar = 3e-3`, `L = 6`, 45
iterations each, step adapted from `eps = 1.5e-3`, movie frames every iteration. Both ran in a
500 Mpc/h parent super-box (see the memory note below), observed cube 250 Mpc/h at its corner.

| | start | mean acc | `U` first -> last | `cos(dphi)` last, 4 shells |
|---|---|---|---|---|
| cold | prior draw | 0.90 | `1.137e7 -> 1.065e7` | `+0.073 / +0.027 / -0.001 / +0.001` |
| local | the truth | 0.90 | `9.432e6` (flat) | `+1.000 / +1.000 / +1.000 / +1.000` |

**The truth sits `~1.2e6` nats below where the cold chain reaches in 45 iterations, and the
truth-started chain holds it.** That is the useful pair: it says the likelihood is consistent and
strongly prefers the true field (so the forward model, the lightcone selection and the RSD are
wired up coherently), while the cold chain's `cos = 0.07` after 45 iterations says recovery from a
prior draw is an EXPLORATION problem at this cost, not a broken model -- the same conclusion sec 58
reached for the periodic box, now confirmed in the lightcone geometry. The established remedy is
the same: warm-start from an anneal rather than cold-start.

**Memory, stated plainly: the 1 Gpc/h gradient does not fit on a 40 GB A100.** The FORWARD model
runs there (68 s per evaluation, `sigma(d_gal) = 7.06`), and `jax.checkpoint` on the super-box 2LPT
cut the backward from `64.7 GiB` to `52.0 GiB`, but that is still over. The chains above therefore
use a 500 Mpc/h parent box at the SAME calibrated `dx = 1.953`; nothing else differs. Closing that
gap needs either a >40 GB device, a chunked/streamed super-box 2LPT (the FFTs are global, so this
is real work, not a flag), or sampling a coarser IC grid than the dynamics -- none attempted here.

**Animations** (`results/p_suite/`): `anneal_six_panel_lc_movie_cold.mp4` and
`..._lc_movie_truth.mp4`, 45 frames each, the same six-panel layout and balance-derived colormaps
as every other movie in this project, with the run labelled as the lightcone HMC rather than an
anneal.

### 59.1 Model misspecification: what a WRONG tracer costs (the real-data blocker, first measurement)

Everything in secs 52-58 built the mock with the SAME collapse ladder that fits it -- the
self-consistent-mock trap this project's READ FIRST section is about, and the single biggest
obstacle to pointing this forward model at real galaxies. `hs_collapse_anneal.py` and
`hs_band_hmc.py` now take `HS_MIS_*`/`HB_MIS_*`: the MOCK is generated from a tracer whose
parameters differ from the ones the model fits (barrier height, gate width, FoG width, or a bias
vector tilted across mass levels), while the FIT keeps the nominal tracer.

First arm, barrier `B x 1.10` (a 10% error in the collapse threshold), anneal + 130-iteration
unconditional chain, same truth seed and noise as the matched control:

| `r(m,x) = sqrt(rA)` | 0.058-0.133 | 0.133-0.305 | 0.305-0.701 |
|---|---|---|---|
| matched tracer (sec 58.10) | 0.969 | 0.760 | 0.244 |
| **mock built with `B x 1.10`** | **0.938** | **0.730** | **0.232** |
| cost of the misspecification | `-3.2%` | `-3.9%` | `-4.9%` |

**A 10% barrier error costs `3-5%` of the recoverable phase correlation -- it degrades the
inference, it does not break it.** The anneal's own point estimate behaves the same way
(`0.913 / 0.692 / 0.089` against the matched `0.919 / 0.706 / 0.103`). For the question this was
run to answer -- can this forward model touch real data, where the ladder is at best an
approximation -- that is the encouraging answer, and it is the first time the question has been
asked at all.

**Scope, stated honestly.** One misspecification direction, one amplitude, one truth seed. The
shift (`-0.030`) is several times the chain and jackknife errors (`0.004-0.007`) and the same truth
seed is used on both sides, so the realisation term (`0.020`) largely cancels -- but three further
arms were launched and killed when the session's priority moved to cost work (`B x 1.05`, a bias
vector tilted `+-20%` across levels, FoG `x 1.30`), and they are the natural completion. Note also
that under misspecification `sqrt(rA)` is an ESTIMATE of the achieved correlation, not the bound
sec 58.8 proved: the tower-property argument assumes the posterior mean is taken under the model
that generated the data, which is exactly what is violated here.

### 59.2 The Wiener start -- the only start that measures convergence, and what it says

Per explicit user instruction ("truth and cold-start are both not useful, use Wiener-start from now
on as it will actually reflect the production pipeline"). Correct, and the two earlier chains show
why: a TRUTH start is self-fulfilling (`cos = 1.000`, held, informative only about consistency),
and a COLD prior draw measures exploration cost, not convergence. `LH_START=wf` is now the DEFAULT
in `lightcone_hmc_collapse.py`, with `truth`/`prior` kept only as diagnostics.

The filter is sec 57's construction reused unmodified (`heft_p3_1_wf_warmstart.calibrate_response`:
`T(k)`, `N_eff(k)` on INDEPENDENT prior draws, never the truth). One thing is specific to this
geometry and had to be solved: the data live on the observed cube while the IC lives on the
super-box, so the cube is EMBEDDED in the super-box grid and the response is calibrated THROUGH
that embedding, which absorbs the window into `T(k)` self-consistently; the padded noise power is
`NC^3 noise_var` (the data are noisy only inside the cube), not `RES^3 noise_var`.

**Trajectory** (60 iterations, `L = 6`, acceptance 0.99, `eps` adapted to `3e-4`):

| | `U` | `cos(dphi)`, 4 shells | `A`, 4 shells |
|---|---|---|---|
| Wiener start | `2.249e6` | `+0.370 / +0.314 / +0.141 / +0.008` | `0.19 / 0.24 / 0.10 / 0.01` |
| iteration 59 | `2.082e6` | `+0.242 / +0.312 / +0.136 / +0.003` | (amplitude not restored) |

**Three things this measures that neither earlier start could.**

1. **The two middle shells are already AT their equilibrium at the Wiener start** (`0.314 -> 0.312`,
   `0.141 -> 0.136` over 60 iterations, with `U` flattening from iteration ~25). Bare HMC adds
   nothing there: the Wiener filter has already extracted what those modes carry.
2. **The largest shell DEGRADES, `0.370 -> 0.242`, while `U` falls.** The chain lowers the
   objective by giving up large-scale correlation -- the shrinkage direction, in the shell the
   250 Mpc/h observed cube barely constrains. This is the same mechanism sec 58.6(b) measured
   (the posterior mode in these coordinates is a shrunken field) now visible as a TRAJECTORY.
3. **The Wiener start's `U` is FAR BELOW the truth's** (`2.25e6` vs `9.43e6`). Not a bug: the WF
   field is amplitude-suppressed (`A ~ 0.2`), so its prior cost `0.5 sum |s|^2` is ~25x smaller than
   the truth's, which more than offsets its worse likelihood. Any `U`-based convergence claim in
   this geometry must account for that -- `U` alone ranks a shrunken field above the truth.

**And the amplitude is never restored.** The whole-volume figure
(`results/p_suite/lightcone_fullbox_wf.mp4`, last frame `..._wf_last.png`) shows it directly: the
chain state carries structure ONLY inside the observed cube (`r = 0.182` in the slice) and is
essentially EMPTY outside it (`r = 0.004`, near-zero amplitude). A converged posterior would have
the unobserved region fluctuating at PRIOR variance (`A -> 1`), not sitting at zero. So the
unconstrained directions have not mixed at all in 60 iterations -- the same unmixed-mode limit
secs 30-31 hit, here made visual.

**Verdict for the production pipeline: bare HMC from a Wiener start converges in the shells the
data constrain and does not fix, or even holds, the rest.** What the geometry needs is the
treatment this project already built for exactly this -- the annealed/frozen-mode schedule
(secs 55-57), or a mass matrix that lets weakly-constrained and unobserved modes move (sec 31.7's
block updates) -- not more iterations of the bare sampler.

**Animations** (`results/p_suite/`): `anneal_six_panel_lc_movie_wf.mp4` (60 frames, six-panel) and
`lightcone_fullbox_wf.mp4` (60 frames, the WHOLE 500 Mpc/h parent volume with the observed cube
outlined and `r(observed)`/`r(outside)` per frame). The cold- and truth-start pairs are kept
alongside for contrast (`..._lc_movie_cold.mp4`, `..._lc_movie_truth.mp4`,
`lightcone_fullbox_fb.mp4`).

### 59.3 CORRECTION to 59.2: the Wiener chain was STEP-STARVED, not shrinking

Sec 59.2 read the bare-Wiener chain's falling shell `cos` (`+0.370 -> +0.242`) as the shrinkage
direction, and its empty exterior as unmixed modes. Both readings are wrong, and the check that
overturns them is the one this project's own rules already demand -- look at the POSTERIOR MEAN and
`sqrt(rA)`, not at single states. Measured on the observed cube (the 2D slice the frames carry):

| | `r` | `A` | `sqrt(rA)` |
|---|---|---|---|
| start (the WF mean) | 0.188 | 0.158 | 0.172 |
| last SAMPLE, iteration 59 | 0.182 | 0.158 | 0.170 |
| running mean, burn-in 10 / 20 / 30 | 0.182 | 0.158 | 0.169 |

**The running mean, the last sample and the start are the same field to three decimals: the chain
did not move.** `L eps = 6 x 3e-4 = 0.0018` in whitened units against the `~1.6` a unit-scale mode
wants -- about `900x` too small. The `cos` drift of sec 59.2 is a `0.006` wobble in a frozen chain,
not a trajectory, and reading a mechanism into it was over-interpretation of noise.

**Why the step collapsed, and the remedy this project already owns.** The mass is the IDENTITY,
while the posterior's curvature in the modes the cube constrains is far larger (the shell Fisher
reaches `~10^3` in this regime). Stability is then set by the STIFFEST direction, `eps < 2/sqrt(F)`,
which drives the global step to `3e-4` -- and at that step the weakly-constrained and unobserved
modes, whose curvature is `~1` and which need `O(1)` moves, cannot move at all. That is exactly
sec 31's window finding in a new costume ("a k-diagonal mass matrix is WRONG under a window: an
unobserved-region mode has curvature `~1` but mass `1 + F/2`, so it mixes 3-15x too slowly"), and
sec 31.7's `HW_MASS=sandwich` (`M = I + T W T`, footprint-localised probes, PCG inverse) is the
built, validated answer.

**A second thing sec 59.2 got backwards.** It treated the fall from the WF mean's `cos` as a defect.
It is not: sec 58.8's theorem says the posterior MEAN maximises `r`, so any genuine posterior SAMPLE
must have LOWER `r` than the mean, and a chain started at the mean is EXPECTED to lose `r` as it
reaches the typical set. The constrained-realisation start makes this concrete -- a posterior-typical
point with `g = 0.854..1.000` (the data constrain only `~15%` of the prior variance even in the best
modes) starts at `cos = +0.132 / +0.088`, far below the mean's `+0.370 / +0.314`, exactly as the
theorem requires. **Judge these chains by the running mean and `sqrt(rA)`, never by a state's own
`cos`** -- the rule sec 58.8 established, which sec 59.2 failed to apply.

**Standing conclusion for this geometry**: the lightcone HMC is correct and its forward model is
sound, but a unit mass cannot sample it -- the next run needs the window-aware mass, and the
convergence question is not answerable until it has one.

**The decisive check, needing no interpretation: two chains, same posterior, different starts.**

| chain (observed cube, 2D slice) | start `sqrt(rA)` | final | running mean | final `A` | rms move |
|---|---|---|---|---|---|
| Wiener MEAN start (60 its) | 0.172 | 0.170 | 0.169 | **0.158** | 37% of own amplitude |
| constrained realisation (50 its) | 0.214 | 0.200 | 0.204 | **1.005** | 11% of own amplitude |

**They end with amplitudes differing by a factor 6.** A converged chain's `A` cannot depend on
where it started, so the two have not mixed -- chain-to-chain disagreement, the standard
diagnostic, and it rests on none of sec 59.2's reasoning. Both wander without changing `sqrt(rA)`
much (`0.17-0.20`), i.e. each is moving within its own neighbourhood and neither is reaching the
other's. That is the step-starvation of sec 59.3 seen from outside: with the identity mass, the
step the stiff constrained modes permit is far too small for the weakly-constrained ones to
traverse the distance between these two states.

**So the convergence question posed for this geometry is answered as: not with this mass.** The
number `sqrt(rA) ~ 0.17-0.21` in the observed cube is what BOTH chains sit near and is the best
current estimate of the recoverable correlation there, but it is a starting-point-contaminated
estimate, not a converged one, and should not be quoted as the lightcone posterior's own answer
until a window-aware mass (sec 31.7) has been run.

### 59.4 The runner now reports the statistic that would have caught this, by default

Sec 59.3 was a reading error, and a reading error is a property of what the tool prints. The chain
printed each state's own `cos` per shell; `cos` falling from `+0.370` to `+0.242` is exactly what a
healthy chain leaving a Wiener MEAN looks like (sec 58.8's theorem makes the mean the maximiser of
`r`, so every genuine sample must score below it) AND exactly what a chain wandering nowhere looks
like. The printed number could not separate the two, so I picked the wrong one.

`lightcone_hmc_collapse.py` now computes and prints, every iteration:

* **the RUNNING MEAN's `sqrt(rA)`** -- the unbiased estimator of `r(posterior mean, truth)` from
  sec 58.8, not a single state's `r`. A state's `r` is *supposed* to be lower; the mean's is the
  quantity the ceiling theorem bounds;
* **`max |r - A|` of the running mean** -- the convergence test. The tower property forces `r = A`
  for the true posterior mean, so a running mean still showing `r != A` has not converged;
* **`move`** -- `||s - s_start|| / ||s_start||`. Sec 59.3 had to be established after the fact by
  comparing start/last/mean by hand (`0.172/0.170/0.169`); this makes "did it move" the first
  number on the line.

`meta.json` gains `sqrtrA_mean`, `sqrtrA_state`, `absrmA_mean`, `move` alongside the existing `cos`
(kept -- it is a real diagnostic, just not a convergence one). The mass-matrix comment in the
runner now carries sec 59.3's measured numbers (`L*eps = 1.8e-3` against the `~1.6` wanted) and
names sec 31.7's sandwich mass as the unwired remedy, so the limitation is visible at the point
where someone would otherwise assume the identity was a considered choice rather than a placeholder.

This is the second time in this project a real result has been misread because the reported
statistic and the question being asked were different objects -- the first being the k-resolved
vs real-space-scalar rule now in CLAUDE.md's non-negotiables. **Same lesson, stated for samplers:
report the running mean's `sqrt(rA)` and `|r-A|`, never a single state's `r` or `cos`, whenever the
question is convergence.**

## Section 60 -- The optimization loop, re-measured: a shell artifact, a redundant homotopy, and the port to the lightcone

### 60.1 The 0.3-0.7 "information left on the table" was mostly the held draw

Sec 58.8 compared the anneal's endpoint against the posterior-mean ceiling in the wide
`0.305-0.701` shell and concluded that the standardised tie `c = 1` reaches `0.103` of a `0.244`
ceiling, i.e. leaves half the band's information unused, while `c = 1.25` reaches `0.217`. That
shell STRADDLES the `c = 1` loop's final freeze scale `k_pin = 0.6`: every mode in `0.6-0.701` --
`(0.701^3 - 0.6^3)/(0.701^3 - 0.305^3) = 41%` of the shell's modes -- is still the HELD PRIOR DRAW
in the `c = 1` endpoint, at full prior amplitude and zero correlation, and `r` is penalised by
uncorrelated power in its denominator. The `c = 1.25` endpoint (final `k_pin = 0.75`) has no held
modes in the shell. The comparison was between two different shell compositions, not two fits.

The fix is the estimator, not the loop. The posterior mean of a mode the data barely touch is its
conditional (Wiener) mean, `A_WF = 0.04` above `k = 0.3` (sec 57.1), so the point estimate to report
is **Rao-Blackwellised**: fitted modes as fitted, held modes replaced by their conditional mean. It
uses no truth, so sec 58.8's theorem still bounds it. `hs_heldmode_rb.py`, every arm on file:

| `0.305-0.701`, `r` | reported (held draw in) | **RB (held -> mean)** | ceiling | RB / ceiling |
|---|---|---|---|---|
| seed 0, `c = 1`, 200 its | 0.101 | **0.196** | 0.244 | 80% |
| seed 0, `c = 1`, 300 its | 0.104 | 0.208 | | 85% |
| seed 0, `c = 1.25` | 0.214 | 0.214 | | 88% |
| seed 0, `k_pin` cap 0.6, band to 1.2 | 0.121 | **0.240** | | **98%** |
| seed 1, `c = 1`, 200 its | 0.093 | 0.185 | 0.236 | 78% |
| seed 1, `k_pin` cap 0.6, band to 1.2 | 0.111 | **0.226** | | **96%** |

**In NARROW shells, which never straddle `k_pin`, the `c = 1` loop reaches 92-98% of the ceiling
from `k = 0.13` to `0.50` on seed 0 (89-95% on seed 1)**; only the last two shells (`0.50-0.60`),
released in the final few stops, fall off (`0.69`, `0.11`). **And `c = 1.25` is WORSE than `c = 1`
in every narrow shell from `0.13` to `0.50`** (`0.87-0.91` of the ceiling against `0.92-0.98`); it
wins only at `0.55-0.65`, by releasing those modes earlier. Sec 58.8's reading that `c = 1.25`
"reaches the information the `c = 1` tie leaves on the table" is withdrawn: its apparent win was the
shell composition plus its top two narrow shells, and it costs the bulk of the band.

Where the loop really does fall short is the modes released in the last stops. The cap arm (sec
58.4: freeze stops at `0.6`, band keeps opening to `1.2`) gives exactly those modes the second half
of phase 2 to converge, at near-full likelihood weight, and that is why it reaches 96-98%.

A reading worth keeping. By the tower property `<xhat x> = <xhat m>` for any `xhat(d)`, so
`r(xhat, x) / r(m, x) = r(xhat, m)`: **the ratio "narrow `r` / ceiling" is the point estimate's
correlation with the posterior mean itself.** The anneal's endpoint is `0.92-0.98` correlated with
the posterior mean everywhere the data carry information.

### 60.2 With the sliding freeze, the step-count homotopy is redundant

`tslavedfull` grows the BullFrog step count `s: 1 -> 8` with `k_max` slaved to it; `tblur` holds
`s = 8` and anneals the smoothing scale alone. The two sliding-freeze runs on file are genuinely
different (`s` sequences `1.0, 1.29, 1.58, ...` vs `8, 8, 8, ...`; final fields differ by `0.8%`
rms) and agree **to `<= 0.002` in every wide shell and `<= 0.02` in every narrow one, on both
truths** -- i.e. within the resampling streams' own run-to-run spread (sec 55.6):

| `c = 1`, 200 its | RB `r`, 0.305-0.701 | narrow `r`/ceiling, 0.13 / 0.25 / 0.35 / 0.45 |
|---|---|---|
| `tslavedfull`, seed 0 | 0.196 | 0.92 / 0.94 / 0.98 / 0.93 |
| `tblur`, seed 0 | 0.196 | 0.92 / 0.93 / 0.98 / 0.94 |
| `tslavedfull`, seed 1 | 0.185 | 0.92 / 0.89 / 0.95 / 0.89 |
| `tblur`, seed 1 | 0.185 | 0.92 / 0.89 / 0.94 / 0.87 |

The homotopy existed (PHASE_RESULTS sec 27) to stop a cold, full-band start from inflating the
low-k power; the sliding freeze already prevents that, because only in-band modes are ever free.
`tblur` is also `8%` cheaper (`3,881` vs `4,220` s). **Consequence: the loop needs no change of
forward model, only a moving band and a moving freeze mask** -- which is what a fixed-schedule
chunked forward (the lightcone's) can afford. From a Wiener start the homotopy is actively harmful:
the first `s = 1` step of `tslavedfull` takes the WF's `cos = 0.834 / 0.460` in the second and third
shells down to `0.707 / 0.135`, because the `s = 1` forward is a different model.

### 60.3 A silent tracer change: the collapse barrier was chosen by the shell

The first round of Wiener-start runs this section launched came back 10-20% BELOW sec 57's
otherwise-identical Wiener-start run in every narrow shell (`r/ceiling` `0.85 / 0.82 / 0.78 / 0.71`
at `0.13-0.35` against `0.93 / 0.94 / 0.93 / 0.93`). The statistic was not the cause (the online
and offline measurements agree to three decimals). Comparing the MOCKS saved by every seed-0 run
since sec 52 was: the matter field and the initial field are bit-identical across all of them, but
the galaxy field differs by `17-19%` rms in every run launched this session and in no earlier one.

Cause: `halo_surrogate.barrier_config` falls back to the environment variable `HS_BARRIER`, default
`"smt"`. The sec 46 bias coefficients were fitted with the spherical-collapse barrier (their file
records `"barrier": "sc"`), and every launch in secs 52-58 exported `HS_BARRIER=sc`; this session's
did not. The runs therefore painted with the Sheth-Mo-Tormen moving barrier (`B = 1.97` at level 4
falling to `1.57` at level 13, against SC's flat `1.686`) under SC-fitted biases -- a different
tracer -- while the runner's header printed "SC barrier" from a hardcoded string. Every number from
that round was a fit to a different mock than the one sec 58's ceiling was measured on, and is
discarded.

**Fixed where it lives, not by remembering a flag.** `hs_collapse_anneal.load_collapse_config` -- the
single loader for the anneal, the band HMC, the marginal-noise and the lightcone scripts -- now takes
the barrier from the coefficient file it loads and RAISES on a conflicting `HS_BARRIER` unless
`HS_BARRIER_OVERRIDE=1` is set deliberately; the header prints the barrier actually in use. Gate: the
seed-0 mock rebuilt through the fixed loader reproduces sec 55's saved mock slice to `2.5e-8` (its
float32 storage).

**Audit of what else it touched** (launch lines recovered from the session transcripts): sec 58's
ceiling chains (`export ... HS_BARRIER=sc`), sec 58.10's density chains, and sec 59.1's
misspecification runs (`mis.sh` exports it) are CLEAN. **Sec 59's lightcone runs (59, 59.2, 59.3) were
NOT**: their launches never set it, so the whole lightcone thread ran on SMT. Mock and fit shared the
barrier, so those runs are self-consistent and their sampler findings stand (a unit mass starves the
step; two Wiener-family starts do not mix); their absolute numbers (`sigma(d_gal)`, `sqrt(rA)`, `U`)
belong to a different tracer from the rest of the programme and should not be compared with it.

It matters for the lightcone optimisation too, not only for bookkeeping: under SMT the likelihood's
measured curvature at the Wiener start was NEGATIVE in 7 of 11 shells (the higher barrier leaves the
amplitude-suppressed Wiener field with almost no halos -- sec 56's regime); under SC it is positive
and large (`4,304` at the box fundamental falling to `27.5` at `0.18-0.26`).

The lesson is the READ FIRST one in a new place: **a configuration carried by the shell is invisible
in the code and in the log, so "the same run" can be a different model.** When a result disagrees
with the record, compare the MOCK across runs first; never trust a header that is not computed from
the value it names.

### 60.4 The loop from the Wiener start, on the right tracer: 90-97% of the posterior mean, truth-free

Rerun on the SC barrier (gate: seed-0 mock reproduces sec 55's to `2.5e-8`), all from the Wiener
start (the production start, per the user's standing instruction), cap `0.6` with the band opened
to `1.2`, 200 iterations, seed 0. Every snapshot now records NARROW-shell `r` (`hs_collapse_anneal`'s
`narrow_stats`) and the Rao-Blackwellised wide-shell `r`, so `hs_loop_convergence.py` turns each run
into a convergence curve against the posterior-mean ceiling:

| arm (seed 0, WF start) | RB `r`, 0.305-0.701 (ceiling 0.244) | narrow `r`/ceiling at 0.13 / 0.18 / 0.25 / 0.30 / 0.35 / 0.40 | wall |
|---|---|---|---|
| `tslavedfull`, preconditioner measured AT THE TRUTH | 0.236 (97%) | 0.94 / 0.95 / 0.96 / 0.97 / 0.99 / 0.99 | 4,287 s |
| `tblur`, preconditioner at the truth | 0.236 (97%) | 0.94 / 0.95 / 0.96 / 0.96 / 0.99 / 0.99 | 3,910 s |
| **`tblur`, preconditioner measured at the WIENER START** | **0.232 (95%)** | 0.93 / 0.94 / 0.94 / 0.96 / 0.96 / 0.99 | 3,918 s |

Three things this settles.

1. **The homotopy is redundant from the Wiener start as well** (sec 60.2 measured it from a prior
   start): `tblur` matches `tslavedfull` to `<= 0.01` in every shell, `9%` cheaper.
2. **The truth leak in the preconditioner does not matter.** The runner has always measured its
   shell Fisher AT THE TRUTH. `HS_MASS=atwf` measures the same quantity at the Wiener start instead
   -- a preconditioner `3-5x` smaller at low `k` (`1+F` = `426 -> 79`, `62 -> 16`, `7.4 -> 3.3`) --
   and the endpoint moves by `<= 0.03` of the ceiling; only the two LAST-released shells converge
   visibly slower (`0.87` vs `0.94` at `0.50-0.55` at iteration 200). The fully truth-free loop --
   Wiener start, `tblur`, cap, start-measured preconditioner -- reaches **95% of the posterior
   mean's correlation in the 0.3-0.7 band and 93-99% in every narrow shell to `k = 0.45`**.
3. **Convergence tracks the taper, not the optimiser.** Each narrow shell sits at its held draw
   (`r ~ 0`) until the freeze scale reaches it and then climbs to 90% of the ceiling in `30-70`
   iterations (first iteration above 0.9: `96 / 132 / 140 / 152` for `0.13 / 0.25 / 0.35 / 0.45`),
   roughly when the smoothstep gives it substantial weight.

**Seed 1** (the truth-free loop, `HS_MASS=atwf`): RB `r = 0.212` of a `0.236` ceiling (**90%**),
narrow `0.96 / 0.93 / 0.91 / 0.90 / 0.90 / 0.98 / 0.91` at `0.09 / 0.13 / 0.18 / 0.25 / 0.30 / 0.35 /
0.40`, `0.81` at `0.45` -- a few per cent under seed 0, the same ordering the prior-start cap arms
showed (96% against 98%). **Across two truths the truth-free loop reaches 90-95% of the
posterior mean's correlation in the 0.3-0.7 band.**

**The budget, measured cleanly** (the first attempt at this was on the wrong tracer, 60.3, and its
reading is withdrawn). Same truth-free loop, same 49 stops, 100 iterations instead of 200:

| seed 0 | narrow `r`/ceiling, `k < 0.3` | `0.30-0.50` | `0.50-0.60` | RB `r`, 0.3-0.7 | wall |
|---|---|---|---|---|---|
| 200 iterations | 0.93-0.96 | 0.96-1.05 | 0.87-0.99 | 0.232 (95%) | 3,918 s |
| 100 iterations | 0.93-0.96 | 0.89-0.90 | 0.77-0.79 | 0.211 (86%) | 2,271 s |

**Halving the budget costs nothing where the data constrain the field, and ~10% above `k = 0.3`**
-- the late-released modes are the ones that need iterations. Half the iterations cost 58% of the
wall time, because this runner recompiles at every one of its 48 stops; the lightcone port below
passes the band, mask and held field as data (one compile) and would remove that fixed cost here.

`results/p_suite/hs_loop_convergence_seed{0,1}.png`, `results/halo_surrogate/HS_LOOP_CONVERGENCE.json`.

### 60.5 The optimization loop in the lightcone geometry: where the preconditioner is measured decides it

Sec 59's lightcone pipeline went Wiener start -> bare HMC and could not move (sec 59.3). The
periodic pipeline never did that; it anneals first. `investigations/lightcone_anneal_collapse.py`
ports the loop onto `lightcone_hmc_collapse.build_problem` -- the SAME forward, mock and Wiener
start the sec 59 chains used (500 Mpc/h parent super-box, 250 Mpc/h observed cube at the corner
observer, open chunk + buffer + 2LPT ghosts, radial RSD, collapse ladder), refactored into one
shared builder so the anneal and the HMC cannot drift apart. SC barrier throughout (60.3).

* **`tblur` schedule** (60.2): the forward runs at its fixed `N_P = 8`; only the smoothing and
  freeze scales move. The band filter, the freeze mask and the held field are ARGUMENTS of one
  jitted value-and-gradient, so 49 stops cost ONE compile (134 s) -- **6 s per iteration, a
  100-iteration loop in ~20 minutes.**
* **Band filter on a non-periodic cube**: the residual is zero-padded to `2 NC` before the taper (a
  linear blur, never a circular one); `W = 1` reproduces the real-space chi^2 to `2.2e-16`.
* **Preconditioner never from the truth**: the Hutchinson shell Fisher of the final objective,
  measured at the Wiener start and optionally RE-measured at the current iterate
  (`LA_MASS_REFRESH=0.3,0.6`), with `LA_MASS_ROBUST=1` described below.
* Reported on the OBSERVED cube's own initial field (Tukey-apodised; the same window on every field
  compared, so leakage is common-mode), Rao-Blackwellised (60.1).
* Gates: Parseval `2.2e-16`; directional derivative `1.8e-4` (looser than the periodic `~1e-5`: the
  lightcone adds non-smooth pieces -- the shell-bracket selection and its clipped interpolation
  weights -- but nowhere near the O(1) of a wrong gradient).

**Why the Wiener start is a bad place to measure curvature.** The lightcone Wiener filter is very
conservative in this geometry (`T^2 S/N = 0.05` at the box fundamental, `1e-6` at `0.5-0.7`: a
k-diagonal filter calibrated through the cube's embedding sees a response averaged over a super-box
that is 7/8 unobserved), so its mean is amplitude-suppressed (`A ~ 0.2` over the super-box), a
suppressed field makes few halos, and the collapse likelihood is barely convex there. At
`n_bar = 3e-4` the measured shell curvature at the start is NEGATIVE in 7 of 11 shells
(`202, 52, 35, -5.8, -10, 0.8, -7.8, -2.7, -1.1, ...` from `k_F`); clipped to zero, that gives a
mass of ~1 exactly where the curvature later is 10-100 (the 60% re-measurement: `3663, 2362, 568,
458, 43, 60, 69, 21, 2.5, ...`). Seed 1 shows the same structure.

**n_bar = 3e-4** (cube `r` at the end of 100 iterations; `A` in brackets for the middle shells):

| | 0.03-0.06 | 0.06-0.09 | 0.09-0.13 | 0.13-0.18 | 0.18-0.25 | 0.25-0.30 | 0.30-0.40 |
|---|---|---|---|---|---|---|---|
| Wiener start | 0.83 | 0.85 | 0.64 | 0.42 | 0.24 | 0.12 | 0.04 |
| start mass, band to 0.6 (best point, it 44) | 0.95 | 0.92 | 0.80 | 0.63 | 0.45 | 0.16 | 0.05 |
| start mass, band to 0.6, END | 0.92 | 0.82 | 0.65 | 0.41 (1.40) | 0.38 (1.31) | 0.22 | 0.09 |
| start mass, band to 1.2: RUNS AWAY past the cap | 0.54 | 0.41 | 0.31 | 0.19 (2.79) | 0.15 (2.30) | 0.07 | 0.04 |
| refreshed at 30%/60%, band to 0.6 | 0.94 | 0.88 | 0.78 | 0.64 | 0.47 | 0.27 | 0.11 |
| **refreshed at 30%/60%, band to 1.2** | **0.95** | **0.90** | **0.78** | **0.65 (0.90)** | **0.52 (0.81)** | **0.30** | **0.17** |
| ... same, truth seed 1 (its WF start: 0.87 / 0.87 / 0.68 / 0.52 / 0.33 / 0.14 / 0.04) | 0.96 | 0.94 | 0.81 | 0.70 (1.09) | 0.54 (0.99) | 0.33 | 0.21 |
| robust refresh (below), seed 0 | 0.93 | 0.85 | 0.69 | 0.55 (1.21) | 0.39 (1.08) | 0.25 | 0.13 |
| robust refresh, seed 1 | 0.96 | 0.93 | 0.82 | 0.72 (1.11) | 0.53 (1.02) | 0.35 | 0.21 |

**Run-to-run spread, measured** (it matters for everything below): the SAME refreshed configuration
re-run on seed 0 -- once identically, once with a different Hutchinson probe draw
(`LA_PROBE_SEED=7`) -- lands within `0.94-0.95 / 0.90-0.92 / 0.78-0.82 / 0.62-0.65 / 0.45-0.52 /
0.28-0.30 / 0.14-0.17`; on seed 1, two runs agree to `<= 0.06`. GPU-order nondeterminism and the
single-probe curvature estimate make individual lightcone runs vary by up to `~0.07` in the middle
shells, so single-run differences smaller than that are not results.

With the start-measured mass the loop starts well and then degrades as the band opens, inflating the
middle shells' amplitude (`A` to 1.4, or to 2.8 in the runaway -- uncorrelated power bought with
likelihood). Re-measured, both band endpoints keep `A <= 1.1` falling with `k`, the posterior-mean
shrinkage the periodic box shows at this density, and the band-to-1.2 endpoint fits the full-band
data far better than the runaway (`-lnL` over the truth's `+47k` against `+125k`) -- the runaway
was an optimiser-path failure, not something the objective prefers. **This reverses a reading made
mid-investigation**: with the start-measured mass, opening the band past the freeze cap looked
HARMFUL in the lightcone (the runaway), the opposite of the periodic box. With a re-measured
preconditioner it no longer hurts; whether it HELPS here, as it does in the periodic box, is not
established -- the band-to-1.2 refreshed runs (`0.45-0.52 / 0.28-0.30 / 0.14-0.17` at
`0.18-0.40`, three runs) against the single band-to-0.6 one (`0.47 / 0.27 / 0.11`) differ by less
than the run-to-run spread measured above except at `0.30-0.40`. The harm was a symptom of the mis-placed
preconditioner, not a property of the geometry.

**n_bar = 3e-3 -- and why "refresh" is not the rule.** Here the Wiener start is already convex
(`4304 -> 27.5`), and a plain refresh HURTS, because the 30% iterate is locally non-convex in four
shells (`-181, -42, -12, -6.6`) and clipping those to zero recreates the bad mass mid-run:

| n_bar = 3e-3, band to 1.2 | 0.03-0.06 | 0.06-0.09 | 0.09-0.13 | 0.13-0.18 | 0.18-0.25 | 0.25-0.30 | 0.30-0.40 | `A` at 0.25-0.40 | full-band `-lnL` over truth |
|---|---|---|---|---|---|---|---|---|---|
| Wiener start | 0.84 | 0.87 | 0.69 | 0.47 | 0.27 | 0.13 | 0.05 | | |
| start mass | 0.96 | 0.95 | 0.89 | 0.76 | 0.53 | 0.34 | 0.21 | 1.87 / 1.79 | +418k |
| plain refresh | 0.89 | 0.85 | 0.78 | 0.64 | 0.36 | 0.20 | 0.09 | 1.10 / 0.96 | +969k |
| **robust refresh** | **0.95** | **0.94** | **0.86** | **0.74** | **0.56** | **0.36** | **0.21** | **1.19 / 1.28** | **+374k** |

**So "refresh" alone is not the rule; neither refresh variant is uniformly best.** The robust
variant (`LA_MASS_ROBUST=1`: a shell whose Hutchinson estimate is `<= 0` keeps its previous positive
value, or, with none yet, is dropped so the mass is interpolated from its positive neighbours)
rescues the `3e-3` failure -- it recovers the start-measured `r` (within `0.01-0.03` at low `k`,
ahead by `0.02-0.04` at `0.18-0.30`), cuts the inflation (`A 1.19 / 1.28` against `1.87 / 1.79`) and
gives the best full-band fit of the three. At `3e-4` it matches the plain refresh on seed 1 (within
the spread), but on seed 0 it lands `~0.1` BELOW the three plain-refresh runs at `0.09-0.25`,
outside their spread. Its 30% and 60% tables there were all positive, so the guard never fired; the
two trajectories diverge after the 60% re-measurement, whose mid-`k` values came out `3-4x` smaller
on the robust run's trajectory (`16.9 / 6.1 / 1.05` against `69 / 20.8 / 2.5` at `0.18-0.50`) --
after which it degraded the way the start-mass runs did. **What is established: the outcome
tracks the preconditioner's mid-`k` values, a start-only mass is wrong at low density, a
non-positive estimate must never set the mass (the `3e-3` failure), and a single-probe Hutchinson
estimate at one iterate is noisy enough to swing a run by `~0.1`.** The robust guard is the safer
default -- it removes the one failure that is mechanistic -- but the next step is a better
curvature estimate, not another rule: several probes per shell, or an average over the last few
iterates, so a refresh cannot land on an unrepresentative value.

**What remains, stated plainly.** (1) Amplitude inflation at the higher density is reduced, not
removed (`A 1.1-1.3` where a posterior mean would have `A = r < 1`); the periodic box shows the same
density trend (`A` up to `1.26` at `n_bar = 1e-2`), so part of it is the point estimate itself, not
the geometry. (2) There is no posterior-mean ceiling in this geometry yet -- sec 59's chains never
mixed -- so these are absolute correlations, not fractions of what is recoverable. The anneal's
endpoint is now the right warm start for the window-aware HMC that would measure it (sec 31.7's
sandwich mass). (3) One observed cube, 100 iterations, two truth seeds at `3e-4`, one at `3e-3`.

**Standing rule for the loop in any new geometry: do not measure the preconditioner only at an
amplitude-suppressed start (a Wiener mean always is); re-measure at the current iterate, never let a
non-positive estimate set it, and judge a variant against the measured run-to-run spread, not a
single run.** In the periodic box the preconditioner barely matters (60.4: `<= 3%`); in the lightcone it
is the difference between recovering the band and destroying it.

**Animations** (`LA_MOVIE=1`, one frame per two iterations, the house six-panel format and the
whole-parent-volume view): `results/p_suite/anneal_six_panel_lc_anneal_movie_s{0,1}_s60sc_n3e4_
kf12_refresh_movie.mp4` and `lightcone_fullbox_s60sc_n3e4_kf12_refresh_movie{,_seed1}.mp4` (52
frames each, re-runs of the refreshed `n_bar = 3e-4` loop; their endpoints are two of the replicates
above). They show the Wiener start's smooth large scales sharpening shell by shell as the band opens,
and -- in the whole-volume view -- structure appearing only inside the observed cube and its buffer
while the rest of the parent box stays at the Wiener mean, as it should for a point estimate.

`results/p_suite/lightcone_anneal_loop.png` (`lightcone_anneal_plot.py`); per-run JSON/NPZ in
`$SCRATCH/hyppm_runs/lightcone_hmc/anneal_{seed}{tag}.*`.

### 60.6 Code, data, figures

* `hs_collapse_anneal.py`: per-snapshot `narrow_r` / `narrow_A` / `wide_r_rb` (RB) in `meta.json`;
  `HS_MASS=atwf` (Fisher measured at the Wiener start) and `HS_MASS=wf` (the filter's `1/g`);
  **`load_collapse_config` now takes the barrier from the coefficient file and raises on a
  conflicting `HS_BARRIER`** (60.3), and the header prints the barrier actually used.
* `hs_heldmode_rb.py` (the RB re-analysis of every arm on file, and the `tblur` comparison),
  `hs_plot_heldmode_rb.py`, `hs_loop_convergence.py` (convergence against the ceiling per narrow
  shell).
* `lightcone_hmc_collapse.py`: setup refactored into `build_problem()`, shared with
  `lightcone_anneal_collapse.py` (the loop: `LA_KFINAL`, `LA_KPIN_CAP`, `LA_MASS`,
  `LA_MASS_REFRESH`, `LA_MASS_ROBUST`, `LA_PROBE_SEED`, `LA_STRIDE`, `LA_MOVIE`),
  `lightcone_anneal_plot.py`; `lightcone_fullbox_movie.py` takes a seed and an anneal/HMC label.
* Figures (`results/p_suite/`): `hs_heldmode_rb_narrow.png`, `hs_loop_convergence_seed{0,1}.png`,
  `lightcone_anneal_loop.png`, and the four movies of 60.5. JSON (`results/halo_surrogate/`):
  `HS_HELDMODE_RB_seed{0,1}.json`, `HS_LOOP_CONVERGENCE.json`.
* Runs: `$SCRATCH/hyppm_runs/hs_collapse_anneal_*_s60sc*` (the valid periodic runs; `*_s60` without
  `sc` are the invalid SMT round, kept and labelled by that suffix), `lightcone_hmc/anneal_*_s60sc*`.

## Section 61 -- The late-time "texture" of the lightcone loop: planted proto-halo peaks, isolated

Reported by the user from the sec 60.5 movies: the fit's late-time density field takes on an
unphysical small-scale texture toward the end of the run. Hypothesis offered: the smallest free
scales fitting the noise.

### 61.1 What the texture is, measured

From the saved movie frames (late-time matter slice, fit vs truth), seed 0 (seed 1 is worse):

| | it 62 (`k_max` 0.47) | it 78 (`k_max` 0.78) | it 99 (end) | truth |
|---|---|---|---|---|
| cells with `rho/rhobar < 0.05` (empty voids) | 0.7% | 0.2% | **0.0%** | 0.8% |
| `P_fit/P_truth`, matter, `k = 0.4-1.2` | 0.49-0.53 | 1.48-1.66 | 1.09-1.18 | 1 |

**The voids fill with small-scale structure and the small-scale matter power rises.** It switches on
between iterations 62 and 78, when the band opens past the freeze cap.

### 61.2 Isolating it (`investigations/lightcone_texture_diag.py`, `lightcone_hmc/texture_diag_{0,1}.json`)

Forward-model ablations of the endpoint's initial field (3D, Tukey-windowed observed cube), each with
its limit checked on the truth first (voids 1.03% / 0.98%, residual/noise 0.94-1.10, IC kurtosis 0.00):

| seed 0, band to 1.2 endpoint | voids | excess kurtosis of IC in 0.3-0.6 | `P_dm/P_true` at 0.3-1.2 |
|---|---|---|---|
| as fitted | 0.02% | **+46** | 1.15-1.31 |
| k > 0.6 (the held draw) <- truth / 0 / fresh draw | 0.01-0.02% | +45 / +49 / +45 | unchanged |
| 0.4 < k <= 0.6 <- truth | 0.12% | **+0.3** | 1.19-1.36 |
| 0.4 < k <= 0.6 <- 0 | 0.02% | +7.6 | 1.05-1.24 |
| band to 0.6 endpoint, as fitted | 0.01% | +29 | 1.44-1.71 |
| seed 1, band to 1.2, as fitted | 0.03% | +16 | 1.47-1.62 |

* **The held draw is innocent**: replacing the modes above the freeze cap by the truth's, by zero or by
  a fresh draw changes nothing.
* **It is PLANTED PEAKS in the last-fitted band.** The fit's initial field band-limited to 0.3-0.6 has
  excess kurtosis +16 to +46 against 0.0 for the Gaussian truth; replacing just its 0.4-0.6 modes by
  the truth's removes it (+0.3) and partly restores the voids. The optimiser builds sharp isolated
  proto-halo spikes; each makes a small halo; voids fill and small-scale power rises -- sec 54's
  planting pathology (there: free phases at fixed amplitude), returning through the lightcone loop.
* **It is not "fitting the noise" in the chi^2 sense**: the fit's residual power sits ABOVE the noise
  at every k (1.05-3.3), never below. What planting does is fit noise LOCALLY: a spike placed on a
  noise peak of a sparse tracer lowers the chi^2 there -- measured directly in 61.3.
* The band stopping at the freeze cap (0.6) does not prevent it (+29): it is the release of the
  0.3-0.6 modes, not the band beyond, that carries it.

### 61.3 Fixing the planting, and the noise it absorbs

The planted modes are the last-released, weakest ones, so the natural fix is to stop freeing modes
the data cannot constrain at this density: lower the freeze cap (`LA_KPIN_CAP`), everything else as
the sec 60.5 refreshed-preconditioner loop (seed 0, `n_bar = 3e-4`, band to 1.2, 100 iterations):

| freeze cap | IC kurtosis (0.3-0.6) | empty voids | `P_dm/P_true`, 0.3-1.2 | cube `r`, 0.03 -> 0.30 |
|---|---|---|---|---|
| truth | 0.00 | 1.03% | 1.00 | 1 |
| 0.6 (sec 60.5, the movie run) | **+46** | 0.02% | 1.15-1.31 | 0.94 / 0.92 / 0.82 / 0.64 / 0.46 / 0.29 |
| 0.5 | +1.97 | 0.64% | 1.46-1.80 | 0.79 / 0.76 / 0.54 / 0.41 / 0.32 / 0.20 |
| **0.4** | **+0.04** | 0.24% | 1.12-1.30 | 0.93 / 0.87 / 0.77 / 0.60 / 0.44 / 0.29 |

**A freeze cap at or below 0.5 removes the planting** (kurtosis `+46 -> +2 -> +0.04`) and brings
back part of the empty voids. The cap-0.4 loop costs little correlation below `k = 0.3` against the
cap-0.6 one (`<= 0.05`; the cap-0.5 run is an outlier in several metrics, and with the `~0.07`
run-to-run spread sec 60.5 measured a single run per cap cannot resolve a trend).

**Noise absorbed** (`lightcone_texture_noisecorr.py`: the fraction of the mock's known noise
realisation the fit's galaxy field has moved toward, `<(g_fit - g_true) n> / <n^2>` per shell; limit
0, a prior-draw control reads +-0.03):

| | 0.1-0.2 | 0.2-0.3 | 0.3-0.4 | **0.4-0.6** | **0.6-0.8** |
|---|---|---|---|---|---|
| cap 0.6, band to 1.2 (planted) | 0.17 | 0.09 | 0.05 | **0.04** | **0.03** |
| cap 0.6, band to 0.6 (planted) | 0.19 | 0.15 | 0.09 | **0.05** | **0.02** |
| cap 0.5 | 0.15 | 0.07 | 0.04 | 0.02 | 0.015 |
| cap 0.4 | 0.13 | 0.10 | 0.05 | **0.015** | **0.016** |

Reading it with care: any data-driven estimate absorbs noise where the data carry weight (a Wiener
filter absorbs a fraction `S/(S+N)` of it per mode), so the 10-20% at `k < 0.3` is expected, not a
pathology. The discriminating part is the small scales: **the planted fits absorb 2-4x more noise at
`k = 0.4-0.8` than the unplanted ones.** That is the user's hypothesis in its precise form -- the
smallest FREE scales fit the noise -- through local spikes rather than through a residual below the
noise floor.

**A second, separate effect the cap does not remove**: the ~15-30% excess of small-scale matter
power survives unchanged at cap 0.4 (1.12-1.30), so it is not the planting; the 61.2 ablation shows
it survives replacing the held modes and the 0.4-0.6 band, so it lives in the fitted modes below
0.4.

### 61.4 The second effect is the band past the freeze scale -- and stopping both at 0.4 fixes both

Hypothesis for the residual small-scale power: once the freeze stops, opening the band further makes
the likelihood weight scales that only the HELD draw populates, and the fitted modes bend to
compensate for the held draw's mismatch there (sec 58.3's mechanism). Test: the cap-0.4 loop with the
band ALSO stopped at 0.4 (`LA_KPIN_CAP=0.4 LA_KFINAL=0.4`; seed 0, `n_bar = 3e-4`, refreshed
preconditioner, 100 iterations):

| | IC kurtosis (0.3-0.6) | `P_dm/P_true`, 0.03 -> 1.6 (8 shells) | amplitude A, 6 shells to 0.30 | cube `r`, 6 shells to 0.30 |
|---|---|---|---|---|
| truth | 0.00 | 1.00 | 1 | 1 |
| cap 0.6, band 1.2 (the sec 60.5 movie run) | +46 | 0.92 1.00 1.04 1.15 1.30 1.31 1.26 1.21 | 0.86-1.00 | 0.95 0.90 0.78 0.65 0.52 0.30 |
| cap 0.4, band 1.2 | +0.04 | 0.82 0.79 0.95 1.12 1.28 1.30 1.23 1.12 | 0.67-0.94 | 0.93 0.87 0.77 0.60 0.44 0.29 |
| **cap 0.4, band 0.4** | **+0.02** | **1.04 0.98 0.93 0.92 0.96 0.92 0.85 0.82** | **0.51-0.82** | **0.95 0.93 0.84 0.71 0.53 0.34** |

**Both effects are gone**: no planting, and the small-scale matter power is back at or slightly
below the truth's (the excess was the band past the freeze scale, as hypothesised). The amplitudes
now shrink with `k` like a posterior mean (`A < r`-consistent, no inflation anywhere), and **the
correlation is the best of any lightcone run at every shell to `k = 0.3`** (`+0.00 / +0.03 / +0.06 /
+0.06 / +0.01 / +0.04` over the sec 60.5 refreshed band-to-1.2 loop). The voids stay shallower than
the truth's (0.07% of cells below `rho/rhobar = 0.05`): a large-scale field shrunk toward its
posterior mean evolves to shallower voids -- expected of a point estimate, not an artefact.

**Recommendation for the lightcone loop at `n_bar = 3e-4`: freeze cap and band both at ~0.4**, i.e.
stop freeing and stop weighting at the scale the data still constrain. This SUPERSEDES sec 60.5's
band-to-1.2 recommendation in this geometry. In the periodic box (sec 60.4) opening past the cap
helped and planting was mild (kurtosis ~1.3); the lightcone differs, and the cap should be set from
the density. Caveats: one run per configuration against the `~0.07` run-to-run spread sec 60.5
measured; `n_bar = 3e-4` only.

**Second seed (the seed-1 movie run, same configuration, `LA_TAG=_s60sc_n3e4_kf04_cap04_movie`):
the fix holds and the gain is LARGER.** Endpoint cube `r` in the first seven shells, fix vs the
sec 60.5 seed-1 movie run (cap 0.6, band 1.2): `0.956 / 0.941 / 0.879 / 0.790 / 0.627 / 0.425 /
0.254` vs `0.952 / 0.927 / 0.804 / 0.664 / 0.480 / 0.343 / 0.201` (`+0.00 ... +0.15`); the
amplitude inflation is gone (`A = 1.22 -> 0.79` in the fourth shell); the galaxy-field
correlation improves too (`0.964 / 0.926` vs `0.943 / 0.915`) although the fit no longer weights
`k > 0.4`. `-lnL` against the truth rises (`dnll +155k` vs `+57k`), as it must when the modes above
0.4 are no longer fitted to the noise. The late-time dark matter now shows sharp filaments and
EMPTY voids of the truth's character, where the old endpoint was a diffuse grain with no voids;
the fit's voids are somewhat smaller than the truth's.

The seed-0 movie run repeats the table's configuration (plus `LA_MOVIE=1 LA_STRIDE=2`; why the
endpoint differs at all is not isolated): cube `r = 0.957 / 0.926 / 0.797 / 0.673 /
0.497 / 0.328 / 0.169`, against `0.949 / 0.926 / 0.837 / 0.706 / 0.527 / 0.335 / 0.171` for the
run in the table -- a `0.04` spread at mid-k, inside the `~0.07` run-to-run spread. So on seed 0
the correlation gain over the band-to-1.2 loop is within noise, and what the fix buys there is the
removal of the texture (planting and excess small-scale power); on seed 1 the gain is also in `r`.

Movies (six-panel and whole-volume), both seeds:
`results/p_suite/anneal_six_panel_lc_anneal_movie_s{0,1}_s60sc_n3e4_kf04_cap04_movie.mp4`,
`results/p_suite/lightcone_fullbox_s60sc_n3e4_kf04_cap04_movie{,_seed1}.mp4`; the pre-fix versions
are the same names with `kf12_refresh` in place of `kf04_cap04`.

### 61.5 The giant initial-field peak at a cluster (user report on the fixed movies) -- open; six single causes ruled out

User report: in both texture-fixed lightcone movies the loop builds "a massive unphysical
overdensity in the ICs around a galaxy cluster ... not penalised for overcommitting". Measured
(`investigations/lightcone_ic_peaks.py`, `lightcone_peak_hybrid.py`; every reference from
INDEPENDENT prior draws, never the fit):

| peak height `nu = delta_8 / sigma_8`, Gaussian R = 8 Mpc/h | seed 0 | seed 1 |
|---|---|---|
| Gaussian field of the observed cube, max over 6 prior draws | 3.67 +- 0.19 | (same) |
| truth, max in the cube | 3.68 | 3.94 |
| **loop endpoint (cap 0.4, band 0.4)** | **9.62** | **8.80** |
| truth at the fit's peak | 2.60 | 2.14 |
| loop endpoint before the texture fix (cap 0.6, band 1.2) | 10.49 | 12.59 |
| Wiener start at the fit's peak / its max anywhere | 2.85 / 4.98 | 2.53 / 3.95 |

A 9.6-sigma peak has a probability ~1e-18 in this volume. The excess sits in `k = 0.1-0.3`
(`+4.6 sigma_8` of it in 0.1-0.2), INSIDE the fitted band -- the 0.3-0.6 kurtosis check of sec
61.2 could not see it (it was built for the planting mechanism there). The loop grows it; the
Wiener start does not have it.

**It is lightcone-specific.** In the periodic 250 Mpc/h box (same physics, same seed, same
`n_bar`) HMC states peak at `3.75 / 3.87 / 4.19` (Gaussian max `3.97 +- 0.39`), the HMC running
mean at `3.76` at the truth's own peak, and the periodic loop endpoints at `3.46 / 3.08`.

> **QUALIFIED by `MULTISCALE_RESULTS.md` sec 7.4-7.5 (2026-09-22).** "Lightcone-specific" holds for
> the OPTIMISATION loop and for the HMC chains above (started at the truth or at a loop endpoint).
> An exact-likelihood HMC in this same periodic box, seed 0, started from the Wiener CONSTRAINED
> REALISATION, grows the start's `6.2 sigma` linear overshoot at a `3.2 sigma` cluster into a
> `~10 sigma` initial-field peak within 5-25 iterations and holds it for 100+ -- on three independent
> random streams -- while the stationary truth-start chain never exceeds `3.9`. The Doeser multiscale
> warm-up (A-avg, Table D1) prevents it on both streams. The phenomenon is a start-seeded metastable
> state of the full-resolution likelihood, not a property of the lightcone geometry; what is
> lightcone-specific is that the lightcone LOOP does not remove it where the periodic loop does.

**The likelihood does not ask for it.** Within 10 Mpc/h of the peak the fit's untapered chi^2 is
`2164` against the truth's `572` (587 cells: the truth's is pure noise), so the fit is not chasing
noise at the cluster. But the loop's OWN objective, given its held modes, does prefer it: replacing
the fitted band's content by the truth's only within 20-30 Mpc/h of the peak lowers the prior by
`55-77` nats and RAISES the tapered chi^2 by `356-417` (net `+300 / +340` nats, seeds 1 / 0). The
Gaussian prior charges the correct price for the peak -- it is small next to the likelihood
terms -- so a hand-made peak penalty would have to be much stronger than the true prior and would
bias every real massive cluster low. Not done.

**Ruled out as the lightcone-specific cause:** the Option-A truncated field solve (the same local
swap at the full CFL budget: `+340.4` vs `+339.9`) and the coarse ghost mesh (`RES_GH=128`: `+333.9`).
Two readings of the lightcone Wiener calibration and mass were also checked and withdrawn before
being acted on: the Fourier-diagonal WF's 1/8 window dilution largely cancels between `T` and `N`
(the "`A = 0.21`" is a whole-super-box statistic, 7/8 unobserved), and like for like (both at the WF
start, window factor applied) the lightcone mass is as heavy as the periodic loop's.

**When it grows -- and a withdrawn first reading.** Seed 0's final peak lies 2 cells from the movie
slice, and there it follows the truth until iteration 58 and jumps to `11.5` by 64 -- the stop where
the second mass refresh, its L-BFGS history reset and the last band stop coincide. That tracked ONE
location. The loop now logs the cube's maximum `nu_8` at every snapshot, and that shows the peaks
start EARLY: the same seed-0 configuration (the `LA_REFRESH_KEEP_HIST=1` rerun, identical to it
until the first refresh at iteration 30) has `nu_8 = 5.0` at the Wiener start (at a cluster where
the truth has 2.3), `6.3` by iteration 10, `4.8` at 20, `5.1` at 30. The refresh is not the origin.

**The Wiener start is not the lightcone-specific cause either** (`investigations/periodic_wf_peaks.py`,
the periodic WF start rebuilt exactly as `hs_collapse_anneal.py` builds it). Both Wiener starts
overshoot at clusters -- a LINEAR inversion (`filt -> 1/T` for signal-dominated modes) of a tracer
that makes galaxies non-linearly credits a cluster's whole excess to a tall linear peak -- and the
PERIODIC one overshoots MORE:

| | WF start max `nu_8` (truth there) | frac `nu_8 > 3`, WF / truth | loop endpoint max `nu_8` |
|---|---|---|---|
| periodic, seed 0 | 5.94 (3.40) | 7.1e-3 / 1.5e-3 | **3.46 / 3.08** (two sec 60 arms) |
| periodic, seed 1 | 6.47 (3.17) | 1.0e-2 / 2.6e-3 | (not measured) |
| lightcone, seed 0 | 4.98 (2.25) | 1.1e-3 / 0.9e-3 | **9.62** |
| lightcone, seed 1 | 3.95 (2.14) | 0.8e-3 / 1.7e-3 | **8.80** |

The periodic loop REMOVES a larger seeded overshoot; the lightcone loop keeps and GROWS a smaller
one. The difference is in the loop's dynamics.

**A candidate cause, later WITHDRAWN (see the correction after the table): the preconditioner under the survey window** (`LA_MASS_WINDOW`, new in
`lightcone_anneal_collapse.py`). The shell Fisher that sets the diagonal mass is an average over the
500 Mpc/h super-box, of which only the observed cube (`f_obs = 1/8`) carries data; a perturbation
localised inside the cube sees `~1/f_obs` times that average curvature, while its step is sized by
the average -- steps inside the cube up to ~8x too long, most in the `k = 0.1-0.3` band where the
excess sits (sec 31 found a k-diagonal mass wrong under a window for the same reason). The periodic
loops observe their whole volume, where the average IS the local curvature. Scaling `F` by 8:

| texture-fixed config, Gaussian mock | endpoint max `nu_8` (truth there) | cube `r`, shells 1-7 |
|---|---|---|
| seed 0, as before | 9.62 (2.60) | 0.957 0.926 0.797 0.673 0.497 0.328 0.169 (movie run) |
| **seed 0, `LA_MASS_WINDOW=8`** | **5.58 (3.35)** | **0.955 0.934 0.863 0.716 0.540 0.362 0.174** |
| seed 1, as before | 8.80 (2.14) | 0.956 0.941 0.879 0.790 0.627 0.425 0.254 |
| **seed 1, `LA_MASS_WINDOW=8`** | **4.64 (2.52)**, same cluster | **0.962 0.942 0.881 0.789 0.624 0.420 0.247** |

Peaks roughly halved on both seeds at equal or better correlation (seed 0 gains `+0.02-0.07` in
shells 2-6). Still above the Gaussian maximum (`3.67 +- 0.19`) and the periodic loop's `3.1-3.5`, so
this is part of the lightcone-specific mechanism, not all of it -- a diagonal mass cannot be right
both inside the cube (8x) and outside it (prior only); the window-aware "sandwich" mass of sec 31
is the structural version.

> **WITHDRAWN by replicates.** The table above is one run per arm, and the unchanged seed-0
> configuration's own replicates end at `7.61` and `9.62` (the sec 61.4 table run and the movie run).
> Window mass + kept L-BFGS history ended at `7.6` (`0.956 0.930 0.842 0.704 0.528 0.347 0.172`),
> inside that spread; window mass on the Poisson mock ended at **`15.8`** with `r` `0.03-0.12` lower
> in every shell (`0.920 0.806 0.690 0.583 0.420 0.252 0.129`). The `5.58 / 4.64` above were
> favourable draws, not an effect. `LA_MASS_WINDOW` is retired; keep it at 1.

**A real window defect in the HELD-MODE noise -- fixed, and not the cause of the peaks either**
(`LA_HELD_WINDOW=1`). Modes above the current freeze scale are held at the Wiener mean plus calibrated
noise `sqrt(g) xi`, `g = N/(T^2 S + N)`. In the lightcone `g` is Fourier-diagonal over the 500 Mpc/h
super-box, 7/8 of it unobserved, so even data-constrained modes get `g ~ 1`: inside the observed
cube the held modes were nearly fresh prior draws. `LA_HELD_WINDOW=1` undoes the window factor inside
the cube. Measured per shell (`lightcone_wf_g.py`, `periodic_wf_peaks.py`, truth-free, seed-independent):

| held-noise `g`, shell `k` | 0.025-0.058 | 0.058-0.10 | 0.10-0.133 | 0.133-0.20 | 0.20-0.305 | 0.305-0.40 |
|---|---|---|---|---|---|---|
| periodic box | 0.07 | 0.23 | 0.43 | 0.72 | 0.94 | 1.00 |
| lightcone, as it was | 0.96 | 0.93 | 0.95 | 0.98 | 1.00 | 1.00 |
| lightcone, `LA_HELD_WINDOW=1`, inside the cube | 0.68 | 0.44 | 0.62 | 0.83 | 0.97 | 1.00 |

The held noise of the constrained shells was `4-13x` too large and the correction removes most of
that. It does not stop the peaks. Both seeds were killed at iteration 78 of 100 when the node's
allocation ended, so these are not endpoints: max `nu_8` `8.76` on seed 0 (truth `2.52` there;
unchanged config `7.6 / 9.6`) and `13.0` on seed 1 (truth `2.05`; unchanged `8.80`), with cube `r`
`0.937 0.889 0.781 0.629 0.448 0.292 0.156` (seed 0) and `0.930 0.910 0.783 0.684 0.558 0.352 0.196`
(seed 1). The same correction on the Poisson mock was at `9.9` by iteration 60. Keep the corrected
held noise because it is the right calibration, but it is not the lightcone-specific mechanism. Still
open: the preconditioner, the held noise, the refresh reset, the Wiener start, the field solve and
the ghost mesh are each ruled out as the SOLE cause.

**Likelihood side (user-requested): a Poisson mock and a Poisson-variance likelihood.** `LH_NOISE=
poisson`: real counts, `N ~ Poisson(n_bar dx^3 d)` (the tracer's field is a density in units of the
mean -- min 0, mean 0.98 -- not a contrast; a first version used `1 + d` and doubled the counts, caught
by the smoke test), `D = N/(n_bar dx^3)`: 4,604 galaxies in the cube, noise at mean density `20.8`
vs the homoscedastic `21.2`. `LA_LIK=het`: residual whitened by the model's local density (4 Mpc/h,
floor 0.1), then tapered; weights frozen within a stop, refreshed every stop (IRLS). Seed 0,
texture-fixed config, 100 iterations:

| Poisson mock | endpoint max `nu_8` | cube `r`, shells 1-7 | amplitude `A`, shells 1-4 |
|---|---|---|---|
| homoscedastic likelihood | 5.49 (grew to 9.8 at it 36, relaxed) | 0.957 0.907 0.820 0.704 0.509 0.300 0.152 | 0.86 0.86 0.89 0.80 |
| Poisson-variance likelihood | 3.60 | **0.876 0.860 0.706 0.572 0.336 0.174 0.052** | 0.70 0.69 0.67 0.58 |

**The Poisson-variance likelihood is not the fix, as built.** It removes the peak at the end only by
shrinking the whole field, costs `0.05-0.15` in `r` in every shell, builds SPURIOUS peaks on the way
where the truth has nothing (`8.8` at 16 Mpc/h inside the x = 0 face, truth 0.6; `13.7` ON the z = 0
face, truth 0.84 -- an edge defect of the smoothed weights where the survey boundary cuts halos),
and on seed 1 it stopped at iteration 20 with a failed line search right after a weight refresh
(carried L-BFGS pairs + new weights -> no descent direction). The model-based weights are the weak
point: from the Wiener start the model's smoothed density is low almost everywhere (median `v ~
0.5`, 22-28% of cells on the 0.1 floor, i.e. up to 10x weight). A Poisson likelihood for this sparse
a tracer needs a different construction (an exact Poisson term, or data-set weights), not these
IRLS weights. The Poisson MOCK with the usual likelihood is fine and gives the same picture as the
Gaussian mock (`r` within `0.035` in every shell, a peak that forms by iteration ~36).
