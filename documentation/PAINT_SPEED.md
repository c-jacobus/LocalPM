> **Status note (2026-10-01 docs consolidation):** CLOSED as a speed project; output promoted into `hyppm/paint*.py`. Secs 22-23 (chunked eta gate, r_W = 1.0000) were measured on the 37.8x-weakened mock -- accuracy claims there are invalid; cost numbers stand.

# Speeding up the RSD inference loop: the deposit was 81.5% of a gradient

Goal: attack the deposit cost that §11 of `LADDER_RESULTS.md` left as the blocker. Correcting the
Fingers-of-God kernel (Gauss-Hermite -> exact cell-integrated Gaussian stencil) fixed a real
triple-imaging artifact but took an L-BFGS iteration from 15 s to 46 s, because the exact stencil
pays `2 n_cells + 1` scatters and every one of them costs a scatter-VJP inside the gradient.

**Result up front.** A rank-3 SVD factorization of the deposit kernel gives a **2.98x faster
gradient than the exact stencil at matched accuracy**, is **faster than Gauss-Hermite while being
9x closer to the exact gradient**, conserves mass exactly, and has no imaging artifact. Phase-sheet
tessellation is the wrong tool for this blocker and is priced below. `worder=2` (CIC) is rejected
on measurement.

---

## 1. Where the time actually goes (ablation, not guesswork)

`investigations/paint_profile_forward.py`, RES=128, 2.1M particles, N_s=8, TSC. Each stage's cost
is the DIFFERENCE when it is replaced by something trivial of the same shape -- the technique that
found `field_subcycle` was 99.7% of `run_no_split` at RES_PM=512.

| configuration | forward [s] | gradient [s] | grad/fwd |
|---|---|---|---|
| full (exact stencil, n_cells=10) | 3.03 | 16.16 | 5.3x |
| full (exact stencil, n_cells=16) | 4.38 | 24.25 | 5.5x |
| full (Gauss-Hermite n_q=7) | 1.61 | 6.99 | 4.3x |
| deposit -> one plain scatter | 0.95 | 2.98 | 3.2x |
| HEFT operator construction off | 3.15 | 16.36 | 5.2x |
| 2LPT + BullFrog dynamics off | 2.52 | 14.62 | 5.8x |

**The deposit is 81.5% of a gradient** (16.16 -> 2.98 s when removed). The entire 2LPT + BullFrog
field solve is **9.5%**, and HEFT operator construction is **zero to within noise**. That last
number is worth stating plainly because it inverts this project's own standing intuition: at
RES_PM=512 `field_subcycle` was 99.7% of `run_no_split`, but in the RSD *inference* loop at
RES=128 the field solve is nearly free and the painting layer is everything.

---

## 2. The structure that makes a big speedup possible

Because the exact stencil's offsets are exact integer multiples of `dx`, every one of a particle's
`2 n_cells + 1` deposits carries the SAME transverse TSC weights and the SAME z sub-cell phase --
only the integer z index differs. So the whole operation is

    field(x) = sum_j  roll_j[ scatter( w_i * K_j(sigma_i) ) ]

and it is determined entirely by the matrix `K[j, sigma]` (taps x particle-sigma). **Any rank-M
factorization of that matrix converts `2 n_cells + 1` particle scatters into `M` scatters plus `M`
cheap mesh convolutions** -- and a 1-D convolution along one mesh axis is a local `jnp.roll`
stencil (the same form `hyppm.operators` uses for the Laplacian), carrying no FFT and no global
coupling, whose VJP is another convolution rather than a scatter-VJP.

Two factorizations were built and measured.

**(a) sigma-binning** (`deposit_los_binned`) -- the design's own sec 6.2 option (b), B bins, one
scatter each. Interpolation is in `sigma^2`, not `sigma`, because a particle split between two
bins receives a MIXTURE of two Gaussians whose variance is the weighted mean of the two variances;
interpolating in `sigma^2` therefore reproduces the requested variance exactly. Even so it
converges slowly -- the mixture has the right variance but excess kurtosis:

| bins | 3 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|
| err vs exact, `k < k_Nyq/4` | 7.0e-2 | 2.9e-2 | 1.2e-2 | 5.7e-3 | 2.5e-3 |

Bin PLACEMENT was tested too: geometric beats percentile-of-the-population (`1.24e-2` vs
`1.61e-2` at B=6), which was the opposite of my expectation -- uniform bin RATIO is what controls
the interpolation error, and percentile placement leaves a large ratio in the sparse large-sigma
tail where a few badly-kernelled particles still contribute high-k power.

**(b) the SVD** (`build_los_svd_basis` / `deposit_los_svd`) -- the OPTIMAL rank-M factorization.
The expansion is taken about the population-mean kernel `K0` and the SVD is of the residual
`K - K0`, whose columns sum to zero because `sum_j K_j(sigma) = 1` for every sigma; hence so do the
left singular vectors, and **mass is conserved exactly for any rank**, by construction rather than
by a correction. Coefficients are tabulated against sigma and interpolated per particle with
`jnp.interp`, so the deposit stays differentiable in the `sigma_v` nuisance parameters.

Singular values of the residual matrix, normalized: `1.00, 0.41, 0.15, 5.3e-2, 1.9e-2, 6.9e-3,
2.4e-3, 7.8e-4` -- fast decay, which is why few modes suffice.

At equal scatter count the SVD beats binning by an order of magnitude: **6 scatters gives
`1.1e-3` (SVD rank 5) against `1.2e-2` (binned B=6)**.

---

## 3. The table that decides the inference loop

`investigations/paint_speed_compare.py`, RES=128, 2.1M particles, `sigma_x/dx` median 1.33 / p99
3.30 / max 5.98. Accuracy is `max |sqrt(P/P_ref) - 1|` over (k-shell x mu-wedge) bins against the
exact per-particle stencil at `n_cells=24`, on identical particles and weights.

| deposit | scatters | fwd [s] | grad [s] | grad speedup | err `k<0.40` | err `k<0.30` |
|---|---|---|---|---|---|---|
| exact `n_cells=16` (reference-grade) | 33 | 4.28 | 24.03 | 1.00x | 1.5e-05 | 1.9e-05 |
| exact `n_cells=10` (what the pipeline used) | 21 | 3.15 | 16.61 | 1.45x | 2.4e-03 | 2.2e-03 |
| Gauss-Hermite `n_q=7` (the retired kernel) | 7 | 1.61 | 7.05 | 3.41x | 1.3e-03 | 6.2e-05 |
| binned B=6 | 6 | 1.55 | 6.70 | 3.59x | 3.7e-02 | 1.7e-02 |
| **SVD rank 3** | **4** | 1.36 | **5.54** | **4.34x** | **1.0e-03** | **8.8e-04** |
| **SVD rank 5** | **6** | 1.63 | **7.07** | **3.40x** | **2.0e-04** | **1.9e-04** |
| **SVD rank 7** | **8** | 1.86 | **8.64** | **2.78x** | **1.7e-05** | **1.9e-05** |
| SVD rank 9 | 10 | 2.15 | 10.15 | 2.37x | 1.9e-05 | 5.4e-06 |
| SVD rank 5, `worder=2` (CIC) | 6 | 1.39 | 5.92 | 4.06x | 4.7e-02 | 3.8e-02 |
| plain deposit (no dispersion) | 1 | 0.96 | 3.05 | 7.87x | 1.6e+00 | 8.4e-01 |

Readings:

* **SVD rank 7 reproduces the reference-grade exact stencil's own accuracy** (`1.7e-5` against
  `1.5e-5`) at **2.78x less gradient cost**. That is the headline: same answer, 2.8x cheaper.
* **SVD rank 5 strictly dominates the setting the pipeline was actually using.** It is 11x more
  accurate than `exact n_cells=10` (`2.0e-4` vs `2.4e-3`) AND 2.35x cheaper.
* **SVD rank 3** is the cheap exploration setting: still 2.3x more accurate than `exact
  n_cells=10`, at 3.0x less cost.
* **binning is strictly dominated** and retired -- SVD rank 5 uses the same 6 scatters for 185x
  better accuracy.
* **`worder=2` (CIC) is rejected on measurement.** It buys 1.2x over rank 5 and costs 235x in
  accuracy. TSC stays.
* **the floor is 3.05 s** (one plain scatter), so after the fix the deposit is 36-45% of a
  gradient rather than 81.5%, and at most a further ~1.8x is available from this stage at all.

### Two bugs found in my own construction, both caught by a result being the wrong way round

**(1) coefficients recovered by dividing the population weighting out.** The first version set
`c_m = S_m V_m^T / pw`. The weighting belongs in the choice of BASIS -- it makes the SVD minimize
the error actually incurred -- but dividing it back out amplifies every mode by `1/pw`, worst in
sparsely populated sigma bins and worse at higher rank because the singular values are smaller.
**Symptom: rank 5 converged WORSE than rank 3 end to end** (`r[unw]` 0.043 vs 0.187 after 20
L-BFGS iterations, plus a line-search failure). A rank-5 approximation being worse than rank-3 is
not a tuning matter, it is a bug. Fixed by recovering coefficients as an orthogonal projection
onto the (orthonormal) left singular vectors, `c_m = u_m . (K - K0)`, which has no such factor;
`max|c|` is then 0.64 at every rank.

**(2) the basis sigma-grid was percentile-clipped** (0.05-99.95). `jnp.interp` clamps outside its
table, so a few thousand extreme-sigma particles were being given the end kernel. That alone
floored rank 7 and rank 9 at `1.3e-3` while the same construction reached `1.5e-4` on a synthetic
population that happened to fall inside the range -- rank 7 and 9 giving *identical* errors was
the tell. Using the full population range takes rank 7 from `1.3e-3` to `1.7e-5`, a factor 76.

### Three checks before trusting it

**Positivity and real-space smoothness.** A low-rank fit of a positive kernel need not stay
positive, which would be a new artifact in place of the old one. On the deposited single-particle
LOS profile:

| sigma [cells] | exact peak | GH peak | SVD-3 peak | exact ragged | GH ragged | SVD-3 ragged | SVD-3 min/peak |
|---|---|---|---|---|---|---|---|
| 1.33 | 0.2814 | 0.3429 | 0.2823 | 0.442 | 1.015 | 0.440 | -0.0056 |
| 3.30 | 0.1195 | 0.3429 | 0.1180 | 0.088 | 1.667 | 0.090 | +0.0000 |
| 5.98 | 0.0665 | 0.3429 | 0.0788 | 0.028 | 1.667 | 0.318 | +0.0000 |

The SVD kernel's peak falls as `1/sigma` the way a Gaussian must, where **GH's peak is 0.3429 at
every sigma** -- the imaging pathology is absent. Negativity is `-0.6%` of peak at the
1st-percentile sigma for rank 3 and `-0.08%` for rank 5. Mass is `1.000000` throughout, by
construction.

**Gradient direction**, which is what an optimizer actually consumes. Gradient of a realistic
squared-residual objective at an OFF-TRUTH point, against the exact-deposit gradient:

| deposit | cos angle | \|g\|/\|g_ref\| | rel L2 error |
|---|---|---|---|
| Gauss-Hermite `n_q=7` | 0.989809 | 1.0189 | **1.45e-01** |
| exact `n_cells=10` | 0.999991 | 1.0043 | 5.97e-03 |
| SVD rank 3 | 0.999963 | 1.0035 | 9.32e-03 |
| **SVD rank 5** | **1.000000** | **1.0001** | **9.08e-04** |
| **SVD rank 7** | **1.000000** | **1.0000** | **8.98e-05** |

GH's 14.5% gradient error is the delta-function pathology of §11 showing up in the derivative.
SVD rank 5 is 6.6x closer to the exact gradient than the `n_cells=10` stencil the pipeline was
using, at 2.35x less cost.

**End to end.** 24 L-BFGS iterations at fixed `s=8`, identical mock, noise, taper, preconditioner
and cold start -- only the deposit differs:

| deposit | wall [s] | s/iteration | speedup | `r[unw]` at iter 23 |
|---|---|---|---|---|
| exact `n_cells=10` | 511 | 21.3 | 1.00x | 0.2071 |
| SVD rank 3 | 173 | 7.2 | **2.95x** | 0.1943 |
| SVD rank 5 | 219 | 9.1 | **2.33x** | **0.2281** |
| SVD rank 7 | 264 | 11.0 | **1.94x** | **0.2502** |

The wall-clock speedups match the predicted gradient ratios almost exactly (2.95 vs 3.00, 2.33 vs
2.35, 1.94 vs 1.92), and **recovery quality rises monotonically with rank while still beating
`exact n_cells=10` at 1.9-2.3x less cost** -- the more accurate gradient is worth something, not
just cheaper. **Recommended default: rank 5** (`HEFT_DEPOSIT=svd5`, now the runner's default),
with rank 7 for reference-grade work and rank 3 for cheap exploration.

## 4. Phase-sheet tessellation: addressed, and it is the wrong tool here

Two separate points, and the second is the one that settles it.

**It collides with a project non-negotiable in its usual form.** DISCO-DJ's phase-sheet estimator
(`n_resample>1`) Fourier-interpolates the displacement field, which is a global spectral
operation -- exactly the class `CLAUDE.md`'s "CIC deposition only, never NUFFT" rule exists to
exclude, and it was already removed once from the lightcone renderer for precisely this reason. A
genuinely local variant does exist in principle (trilinear interpolation of the displacement
field; DISCO-DJ's own `linear=True`, which that same investigation found to be dead/untested
code), so this is not an absolute bar -- but it is not free either.

**More decisively, it multiplies the cost that is already the bottleneck.** Tessellation
sub-samples the Lagrangian sheet, so deposit elements scale as `n_resample^3`. Measured, deposit
only, SVD rank 3, TSC:

| elements | deposit fwd [s] | deposit grad [s] |
|---|---|---|
| 2.1M (1x) | 0.44 | 2.90 |
| 4.2M (2x) | 0.50 | 2.99 |
| 8.4M (4x) | 0.47 | 3.73 |
| 16.8M (**`n_resample=2`**) | 0.47 | **OOM, needs 46.41 GiB** |

The forward barely scales (the scatter is mesh-bound at these counts) but **the gradient does not
fit on a 40 GB A100 at `n_resample=2` at all**. So tessellation is a cost, not a speedup.

**And it does not address the physics this kernel exists for.** Tessellation is an estimator
improvement aimed at particle discreteness/shot noise. The LOS kernel exists to model velocity
dispersion that is *absent from the simulated velocity field* at this force resolution -- the
design's own sec 5.1 argues the point quantitatively (`eps_soft = 0.78` Mpc/h exceeds an LRG
host's `R_200m = 0.66` Mpc/h; resolving internal structure would need `N_g ~ 6000^3`).
Interpolating an under-resolved velocity field more finely does not add the missing small-scale
velocity power, so a tessellated sheet would still need the same `sigma_v` kernel on top.

**Verdict: not adopted.** It is a legitimate accuracy lever for the density estimator, priced here
at "gradient does not fit", and orthogonal to the blocker.

---

## 5. Files

New: `investigations/paint_profile_forward.py`, `investigations/paint_speed_compare.py`; new
functions in `investigations/paint_deposit.py` (`_los_gauss_kernel`, `_conv_axis`,
`deposit_los_binned`, `build_los_svd_basis`, `deposit_los_svd`). `heft_smooth_ns_movie.py` gained
a `HEFT_DEPOSIT` env knob (`svd3` default, `svd5`, `gh7`, `exactN`). No `hyppm/` files touched.

---

## 6. The remaining scatter and its VJP: a shared-stencil multi-channel deposit

After the SVD factorization the deposit was down to `M+1 = 6` scatters and 36-45% of a gradient.
Targeting those directly needed one measurement first.

### The measurement that says what to build

A single TSC scatter of 2.1M particles onto 128^3:

| | forward | grad wrt positions | grad wrt weight | grad wrt both |
|---|---|---|---|---|
| float64 | 0.101 s | 0.631 s | 0.642 s | **0.658 s** |
| float32 | 0.101 s | 0.594 s | 0.592 s | 0.594 s |

Two readings, and together they identify the bottleneck exactly:

* **the backward is 6.5x the forward**, and asking for BOTH gradients costs essentially the same
  as asking for either one alone (0.658 vs 0.631). Two gathers for the price of one means the
  backward is dominated by **rebuilding the stencil indices and TSC weights**, not by the
  gathers' memory traffic.
* **float32 buys 1.11x**, confirming it from the other side: this is not bandwidth-bound.
  (Consistent with CLAUDE.md's own 1.03x float32 result for the whole pipeline. Rejected.)

DISCO-DJ cannot exploit shared stencils: its `scatter` is single-channel (multi-column weight
AND multi-channel gather both fail outright -- tested), and `scatter_bwd` issues two independent
`scatter_or_gather_core` calls that each rebuild the stencil. So `M` channels pay `M` stencil
constructions forward and `2M` backward.

### The fix, and why it needed no Pallas kernel

`investigations/paint_scatter_multi.py` writes the TSC scatter as ordinary JAX index arithmetic
plus `.at[].add()`, with the channel axis inside. There is then **no `custom_vjp` boundary**, so
autodiff differentiates one graph and the shared index/weight computation is available for CSE
across every channel and across both VJPs. The position derivative comes out right for free: with
`ic = round(g)` and `d = g - ic`, `d(round)/dg = 0`, so `dd/dg = 1`.

This is worth contrasting with the project's Pallas precedent. CLAUDE.md records that a
hand-written Pallas-Triton *scatter* gave no win (best case 0.993x, attributed to atomic
contention) while the fused *gather* gave 5.2x. That is consistent with what is measured here:
the scatter FORWARD is atomics-bound and hard to improve, but the scatter BACKWARD is a gather
and is stencil-bound, which is exactly the part a shared-stencil formulation fixes -- and it can
be had in plain JAX, with no Triton dependency and no hand-derived VJP.

Verified against DISCO-DJ at RES=128 / 2.1M particles before being trusted: forward `1.4e-14`,
position gradient `9.8e-11`, weight gradient `1.4e-14`.

| channels | DJ fwd | DJ grad | shared fwd | shared grad | fwd speedup | **grad speedup** |
|---|---|---|---|---|---|---|
| 1 | 0.099 | 0.632 | 0.064 | 0.286 | 1.54x | 2.21x |
| 3 | 0.307 | 1.922 | 0.093 | 0.404 | 3.29x | 4.75x |
| 6 | 0.620 | 3.872 | 0.134 | **0.570** | 4.63x | **6.80x** |

The speedup GROWS with channel count, as a shared-stencil argument predicts: going from 1 to 6
channels costs DISCO-DJ 6.1x but costs the shared version only 2.0x.

### Full forward model, and the floor is reached

| deposit path | fwd [s] | grad [s] | speedup | field vs separate-SVD |
|---|---|---|---|---|
| exact `n_cells=16` (reference) | 4.29 | 24.02 | 1.00x | 2.4e-03 |
| SVD rank 5, separate scatters | 1.57 | 6.92 | 3.47x | — |
| SVD rank 5, multi-channel | **0.95** | **3.04** | **7.90x** | **1.1e-14** |

**3.04 s is the single-plain-scatter floor measured in §1 (3.05 s).** The six-channel
dispersion deposit now costs no more than ONE DISCO-DJ scatter did, so this stage is done -- what
remains in a gradient is the 2LPT + BullFrog dynamics (1.54 s) plus operator construction and
FFTs. The multi-channel result is numerically the same deposit (`1.1e-14`), not an approximation.

### End to end

24 L-BFGS iterations at fixed `s=8`, identical mock, noise, taper, preconditioner and cold start:

| deposit | wall [s] | s/iteration | vs pipeline setting | `r[unw]` at iter 23 |
|---|---|---|---|---|
| exact `n_cells=10` (what the pipeline used) | 511 | 21.3 | 1.00x | 0.2071 |
| SVD rank 5, separate scatters | 219 | 9.1 | 2.33x | 0.2281 |
| **SVD rank 5 + multi-channel** | **105** | **4.4** | **4.87x** | **0.2281** |
| SVD rank 7 + multi-channel | 112 | 4.7 | 4.56x | 0.2501 |

The multi-channel and separate-scatter runs agree to 7 significant figures on both the loss
(`9.751299e3` vs `9.751296e3`) and `r[unw]` (`0.228147` both), so this is purely a cost change.

**Cumulative result for the inference loop: 4.87x faster per L-BFGS iteration than the setting
the pipeline was using, at 11x better field accuracy and 6.6x better gradient accuracy.** Against
the reference-grade `n_cells=16` stencil it is 7.90x cheaper per gradient. `HEFT_DEPOSIT=svd5m`
is now the runner's default; `svd7m` costs 7% more for a further 12x in field accuracy.

## 7. Deposit-method comparison figure

`results/p_suite/paint_deposit_compare_res128_z0.png`
(`investigations/paint_deposit_compare_fig.py`). Rows: real-space `delta_g`, redshift-space
`delta_g^s`, and the redshift-space residual against the exact stencil. Columns: exact stencil,
Gauss-Hermite `n_q=7`, sigma-binned `B=6`, SVD rank 5. Dynamics run ONCE; only the deposit
differs. Slice plane contains the line of sight.

Real space is identical in every column by construction -- the dispersion kernel enters only in
redshift space -- so it doubles as the un-smeared reference, which is what makes the FoG
rendering directly comparable. 3D rms residual against the exact stencil:

| method | rms | max \|dev\| |
|---|---|---|
| Gauss-Hermite `n_q=7` | **33.29%** | 31.13% |
| sigma-binned `B=6` | 1.81% | 1.36% |
| **SVD rank 5** | **0.066%** | 0.248% |

The residual panel shows GH's error is not diffuse but **localized dipole pairs at the dense
knots** -- the discrete-image signature of §11, now visible as a map rather than inferred from a
kernel profile. At the same 6-scatter cost the SVD is 500x more accurate.

---

## 8. The excess in the L-BFGS cycle

Three items, measured. Two are fixed, one is identified and left.

### (a) A discarded second-order 2LPT term -- 15% of every gradient. FIXED.

Every caller in the HEFT/RSD forward model writes `psi_1, _ = fft_2lpt(delta_L, boxsize)` and
throws the second return away. But `fft_2lpt` computes `psi_2_ex` unconditionally, and by default
on the DEALIASED path at `ext_res = 3 res/2` -- six padded convolutions at `192^3` for a RES=128
field. **Outside an enclosing `jax.jit` there is no dead-code elimination to remove it, and this
forward is not jitted**, so it was executed on every evaluation and differentiated through on
every gradient. At RES=128:

| | forward | gradient |
|---|---|---|
| `fft_2lpt` (full) | 0.136 s | 0.501 s |
| `fft_2lpt(aliased=True)` | 0.017 s | — |
| `psi_1` only (what is used) | 0.010 s | 0.031 s |

**93% of the forward and 94% of the gradient was a term nothing consumed** -- 0.47 s of a 2.99 s
gradient, 15%. `local_2lpt.fft_2lpt_psi1` computes only what is used and reproduces
`fft_2lpt(...)[0]` **exactly (0.0)**, gated as P7.

### (b) Eager dispatch and absent DCE -- 1.46x on a gradient. FIXED (opt-in `HEFT_JIT=1`).

With the whole forward under `jax.jit`: gradient 2.99 s -> 2.04 s, agreeing to `1.9e-14`. One-off
compile ~60 s, amortized over a few hundred iterations. This is safe here specifically because
`run_no_split_smooth.frozen_schedule_at_s` resolves the BullFrog schedule to Python floats
outside the trace -- this program's "Obstacle 1" (`onp.asarray` on a traced value under an
enclosing trace) is what would otherwise bite.

### (c) A redundant forward per line-search step. IDENTIFIED, NOT FIXED.

`heft_p3_1_map.run_map_lbfgs` does, each iteration:

```
x_new, f_new, lr_used = backtracking_step(f, x, f_cur, z, slope, lr0)   # evaluates f(x_try)
_, g_new             = val_and_grad(x_new)                              # recomputes it
```

so the forward is computed **twice at the accepted point**. Since `lr=1.0` is accepted on the
first trial in the large majority of logged iterations, evaluating `value_and_grad` at the trial
point instead would save ~1 forward per iteration (~0.7 s of a ~3.1 s iteration, ~20%). Not
applied: `run_map_lbfgs` is shared by the whole P3/ladder script family, so changing its
evaluation contract at the end of a session is the wrong trade -- flagged for a session that can
re-run those consumers.

### Cumulative

24 L-BFGS iterations at fixed `s=8`, identical mock and start throughout:

| configuration | wall [s] | s/iter | cumulative speedup |
|---|---|---|---|
| exact `n_cells=10`, separate scatters (the pipeline's setting) | 511 | 21.3 | 1.00x |
| + SVD rank 5 | 219 | 9.1 | 2.33x |
| + shared-stencil multi-channel scatter | 105 | 4.4 | 4.87x |
| + `psi_1`-only 2LPT | 90 | 3.75 | 5.68x |
| + `jax.jit` | **75** | **3.1** | **6.81x** |

Every step is numerically identical: loss `9.751299e3` and `r[unw] 0.228147` at iteration 23 in
all of the last three rows, to 7 significant figures. **This is 6.8x purely from removing waste
and one algorithmic change, at 11x better field accuracy and 6.6x better gradient accuracy than
the setting it replaces.**

---

## 9. Why there are FFTs in the loop at all

Inventory per forward, after the `psi_2` fix (before it, ~36):

| where | count | what it is |
|---|---|---|
| `irfftn(s_hat)` | 1 | the state variable IS the whitened Fourier field; structural |
| `fft_2lpt_psi1` | 4 | the 2LPT Poisson solve for the Zel'dovich displacement |
| `build_operators_jax` | 9 | HEFT bias operators: 6 for the tidal tensor `k_i k_j/k^2 delta`, 1 sharp-k filter, 1 `nabla^2 delta`, 1 forward |
| likelihood | 1 | `rfftn(residual)` for the band-limited taper |

**None of them is in the force solve.** `run_no_split` is FFT-free by construction apart from its
one-off warm start -- that is the architecture's whole claim, and it is intact. The FFTs live in
the IC generation, the bias-operator construction, and the likelihood taper.

**They are not a cost problem**: the ablation in §1 found removing HEFT operator construction
entirely changes the gradient by `-1.2%`, i.e. nothing measurable. The remaining FFT cost after
the `psi_2` fix is a few percent.

**They are a locality problem, and a real one for where this is going.** A periodic FFT cannot be
used in the aperiodic/lightcone geometry this project's tiling architecture exists to serve. The
pattern for fixing it is already established here -- SUMMARY.md sec 16's no-FFT `T(k)` (a
polynomial in `lambda_disc`, i.e. a bounded local real-space stencil). Of the 14:

* `nabla^2 delta_L` is trivially local (`hyppm.operators.apply_laplacian`);
* the sharp-k filter at `R_L` is a smoothing that a local kernel can approximate to the accuracy
  the operator basis needs;
* the 2LPT Poisson solve and the tidal tensor `k_i k_j / k^2` are genuine INVERSE-Laplacian
  operators and are the hard cases -- the same band-split construction the local-prior work uses
  (low-pass exact on a small replicated coarse mesh, high-pass by local relaxation) is the
  established route, and `CLAUDE.md` already warns that "just relax locally" is not a substitute.

So: keep the FFTs for periodic-box inference where they cost nothing, and treat the tidal-tensor
and 2LPT solves as the two items a lightcone-geometry port has to replace. Nothing here needs to
change for speed.

---

## 10. Gate suite for elevation to the main build

`tests/test_p_paint_layer.py` -- a standalone pytest writing one JSON to `$HYPPM_OUT` (falling
back to `results/gates/`), matching the convention of `test_e4_no_split.py` /
`test_e5_buffer_width.py`. **10/10 PASS**; `results/gates/gate_P_paint_layer.json`.

| gate | defends | measured |
|---|---|---|
| P1 | `scatter_multi_flat` vs DISCO-DJ `scatter`: forward and BOTH VJPs | fwd `1.0e-14`, `d/dpos` `3.7e-11`, `d/dweight` `7.9e-15` |
| P2 | mass conservation, all five deposit variants | `<= 2.2e-16` (exact path `0.0`) |
| P3 | `sigma -> 0` limit; binning deconvolution vs analytic Fourier damping | `3.3e-4`, `6.4e-6` |
| P4 | **no discrete imaging**: deposited peak must fall as `1/sigma` | expected 0.325; exact 0.349, SVD 0.347, **Gauss-Hermite 0.983** |
| P5 | SVD error falls monotonically with rank; multi-channel == separate | `3.9e-2 -> 5.0e-3 -> 6.0e-4`; equality `5.2e-15` |
| P6 | gradient fidelity of the SVD deposit against the exact stencil | rel diff `7.0e-6` |
| P7 | `fft_2lpt_psi1` bit-identical to `fft_2lpt(...)[0]` | `0.0` |
| P8 | ladder prolongation: round trip, Nyquist dropped, `\|x\|^2` | `0.0`, `0.0`, `2.2e-16` |
| P9 | smooth `N_s` schedule: integer `s` exact; CFL budget invariant | `9.0e-16`; spread `2.3e-4` |
| P10 | stochastic log-det: unbiased with it, unbounded without | `A_1h` `+3.1 sigma`; no-log-det monotone |

**P4 is the gate that would have caught the triple-imaging bug**, and it is written to assert
that Gauss-Hermite FAILS it: a Gaussian's deposited peak must fall as `1/sigma`, and GH's ratio is
`0.983` where `0.325` is required. A `P(k,mu)` criterion cannot see this -- GH scored `3e-5` there
while depositing seven delta functions -- so the suite now tests the real-space property directly.

### Two gate criteria I had to correct, both because the code was right and the bar was not

* **P3** first asserted `sigma -> 0` reproduces the plain deposit to `1e-10`. It does not, by
  design: the binning deconvolution floors at `sigma_eff = dx/sqrt(48)`, because below
  `sigma ~ dx/sqrt(12)` the kernel is narrower than a cell and the binning cannot be undone. The
  limit is an almost-delta carrying that residual width, measured `3.3e-4`. Gated at `1e-3`
  against the documented behaviour rather than an idealisation the construction never claimed.
* **P10** first ran at `res=32` and failed at `85 sigma`. Not a defect: at `dx = 7.8` Mpc/h the
  three stochastic parameters are mutually degenerate, which is the identifiability limit §8 of
  `LADDER_RESULTS.md` already records. Re-run at `res=64`, where the parameter is measurable, it
  passes at `+3.1 sigma`.

### What is NOT yet gated, and should be before promotion

* the shared-stencil scatter implements **TSC (worder=3) only** -- CIC/PCS raise, deliberately,
  but a promoted primitive should either support them or the restriction should be enforced at
  the `hyppm/` API boundary;
* **no chunked-vs-unchunked equivalence gate** (the `chunk` argument is exercised but its
  invariance is not asserted);
* **no memory ceiling gate** -- the `(n, 27)` intermediates are what OOM'd at `n_resample=2`
  (46.4 GiB), so a promoted version needs a documented particle-count limit per resolution;
* the Gate-style E4/E5/momentum suite has not been re-run against these files, since none of them
  touch the force solve -- but that should be confirmed, not assumed, at promotion time.

---

## 11. Chunked gates, and the promotion

`tests/test_q_paint_chunked.py` -- the four items sec 10 named as blockers, plus two more the
RES=512 profiling below turned up. **6/6 PASS**, `results/gates/gate_Q_paint_chunked.json`.

| gate | measured |
|---|---|
| Q1 chunk invariance, forward (n = 65537, PRIME, so no chunk size divides it) | worst `3.0e-16` over chunk in {1024, 4096, 20000, n, n+1} |
| Q2 chunk invariance, BOTH VJPs | `d/dpos` **0.0**, `d/dweight` `4.3e-16` |
| Q3 chunk invariance, whole `deposit_los_svd_multi` + mass | `4.7e-16`, mass drift **0.0** |
| Q4 TSC-only restriction refused at the boundary | 4/4 refused (`worder` 1, 2, 4, 5), `worder=3` accepted |
| Q5 memory ceiling | `396 B/particle`, peak scales `1.00 / 0.62 / 0.34` with chunk `n / n/2 / n/4`; **n_max ~ 81.3M at 30 GiB** |
| Q6 force solve untouched by the import | `step` **0.0**, `apply_laplacian` **0.0**, CFL bound **0.0** |

Q5 is the gate that matters for the next section: **396 bytes per particle unchunked puts RES=512
(134.2M particles) at 49.5 GiB before anything else is resident** -- chunking is not an
optimisation there, it is the only way the deposit runs at all.

### Promoted

* `hyppm/paint.py` -- the deposit layer (plain, exact erf stencil, binned, SVD, SVD-multi, the
  LOS kernel and its cell-binning deconvolution)
* `hyppm/paint_scatter.py` -- the shared-stencil multi-channel TSC scatter
* `hyppm/dispersion.py` -- the sigma_v expansion and the RSD shift

`investigations/paint_deposit.py`, `paint_scatter_multi.py` and `paint_dispersion.py` are now
re-export shims (the pattern `investigations/chunked_core.py` already set for
`hyppm.chunked`), so every existing script keeps working -- verified by importing
`heft_rsd_forward` and `heft_smooth_ns_movie` through them.

They are deliberately **NOT** imported by `hyppm/__init__.py`. The force solve must not acquire
a dependency on the painting layer, and Gate Q6 is only meaningful if `import hyppm` has not
already pulled it in.

Both suites were re-run against the promoted files, not the `investigations/` originals:
**P 10/10, Q 6/6.** The force-solve gates (E4, E5, D, all momentum sub-tests) were re-run after
the promotion and still pass.

### Two real defects the gates found, both fixed before promotion

**(a) `chunk` bounded the forward but not the backward.** The chunk loop unrolls into one graph,
so reverse mode kept every chunk's `(m, 27)` weights and indices live simultaneously and the
gradient peak scaled with `n` again -- at RES=512 it asked for `46.8 GiB` at `chunk=2M`, barely
below unchunked. Fixed with `jax.checkpoint` **on the stencil only**. The obvious version
(checkpoint the whole chunk body) is measurably WORSE: it forces each chunk to return a fresh
`(C, res^3)` contribution to be summed, destroying the in-place `.at[].add()` accumulation, and
cost `40.6 GiB` at RES=512 with C=6 -- worse than not chunking. Checkpointing only the stencil
keeps the single accumulator AND drops the `(m, 27)` residuals.

**(b) six full-length channel vectors that `chunk` could not touch.** `deposit_los_svd_multi`
built all `M+1` channel weights up front and stacked them: `12.8 GiB` at 134.2M particles, and
`chunk` structurally cannot bound an argument that is already materialised. This -- not the
stencil -- is what made the RES=512 deposit forward OOM at `22.08 GiB`. `scatter_multi_flat` now
accepts a callable `(lo, hi) -> (m, C)` so each chunk's channel weights are built on demand.
Forward at RES=512 went from OOM to **2.28 s**.

Both changes are behaviour-preserving: P and Q both stayed at 10/10 and 6/6, to the same digits.

---

## 12. The full 1 Gpc/h, RES=512 box, stage by stage

`investigations/profile_gpc_res512.py`. BOXSIZE=1000 Mpc/h, `N_s = 8`, float64, one A100-40GB.
**Every stage is jitted** -- an eager measurement is worthless here: at RES=64 eager dispatch
made one 310-substep `field_subcycle` look 25x more expensive than the entire 8-step jitted
dynamics loop. Where a stage does not fit on one 40 GiB device, that is recorded as the result.
Raw JSON: `results/profile_gpc_res{256,512}_f64.json`.

| stage | 128 fwd | 128 grad | 256 fwd | 256 grad | **512 fwd** | **512 grad** |
|---|---|---|---|---|---|---|
| S1 `irfftn(s_hat)` (state variable) | 0.001 | 0.001 | 0.002 | 0.022 | 0.010 | 0.020 |
| S2 `fft_2lpt_psi1` (4 FFT) | 0.002 | 0.002 | 0.007 | 0.030 | 0.049 | 0.084 |
| S2' `fft_2lpt` full (+`psi_2_ex`) | 0.002 | 0.002 | 0.018 | 0.011 | 0.050 | 0.082 |
| S3 `build_operators_jax` (9 FFT) | 0.004 | 0.014 | 0.018 | 0.038 | 0.487 | 0.874 |
| S4a `scatter`, DISCO-DJ (1x) | 0.002 | 0.101 | 0.017 | **1.898** | 0.057 | **OOM** |
| S4b `field_subcycle`, ONE step | 0.041 | 0.061 | 0.506 | 0.899 | **7.952** | **14.099** |
| S4c `short_range_acceleration` (3 gathers) | 0.020 | 0.028 | 0.186 | 0.250 | **OOM** | OOM |
| S4d `fft_poisson_solve` (warm start) | 0.001 | 0.009 | 0.019 | 0.007 | 0.018 | 0.043 |
| S4 dynamics, all 8 BullFrog steps | 0.321 | 0.978 | 4.101 | **OOM** | OOM | OOM |
| S5 sigma_v + RSD shift | 0.006 | 0.001 | 0.014 | 0.002 | 0.030 | 0.013 |
| S6a `deposit_plain` (1 DISCO-DJ scatter) | 0.014 | 0.109 | 0.008 | **OOM** | 0.057 | **OOM** |
| S6 deposit `svd5m`, chunked | 0.029 | 0.071 | 0.241 | 0.544 | **2.279** | OOM |
| S7 likelihood `rfftn` + taper | 0.001 | 0.011 | 0.006 | 0.005 | 0.025 | 0.025 |
| CFL substeps in the run | 2154 | | 4307 | | 8614 | |

### The rate-limiting stage is `field_subcycle`, by a factor of eight

One step at RES=512 costs `7.952 s` for its `m = 2479` substeps, so the run's whole `8614`-substep
budget is **27.6 s forward and 49.0 s gradient**. Everything else in the forward -- both FFT
stacks, eight scatters, the RSD shift, the chunked RSD deposit and the likelihood -- adds up to
**~3.4 s**. `field_subcycle` is **89% of a RES=512 forward evaluation**.

That number reconciles with, and does not contradict, this project's own established "99.7% of
`run_no_split` at RES_PM=512" -- that measurement was dynamics-only; this one carries the whole
HEFT + RSD inference layer on top, which is what the remaining 11% is.

The scaling is the already-derived `~res^4` (substep count `~res`, mesh volume `~res^3`), and it
is measured, not assumed: whole-run `field_subcycle` goes `0.14 -> 1.76 -> 27.6 s` across
`128 -> 256 -> 512`, i.e. `12.6x` then `15.7x` per doubling against the `16x` the law predicts.
**Every other stage grows like `res^3` or slower, so this share only increases with resolution.**

### The memory wall is DISCO-DJ's own scatter/gather VJP, and it is absolute

Three separate stages fail at RES=512, all for one reason: DISCO-DJ's `scatter`/`gather`
materialise an `f64[n, 27, 3]` intermediate, which at 134.2M particles is **87 GiB**.

* S4a: `scatter`'s gradient -- `f64[134217728, 27, 3]`, does not run.
* S4c: `short_range_acceleration`'s FORWARD -- 51.25 GiB, does not run, so **the dynamics cannot
  execute at RES=512 float64 through this code path at all**, gradient or not.
* S6a: `deposit_plain`'s gradient -- same array.

`chunk_size` cannot help: that array is built in the unchunked position-conversion preprocessing
that runs BEFORE any chunked loop -- the identical mechanism this project already documented for
`gather` in the lightcone RES_SUB_CORE=512 work. At RES=256 the same VJP is the single largest
item in the whole profile (`1.898 s`, `36.84 GiB` transient) and is what makes the full dynamics
gradient ask for `136.69 GiB`.

### What the promoted primitive buys, measured at RES=512

`investigations/deposit_gpc_res512.py`, 134.2M particles, float64, `chunk = 2M`:

| | forward | gradient |
|---|---|---|
| DISCO-DJ `scatter`, 1 channel | 0.280 s | **does not run** (87 GiB) |
| `deposit_plain` (DISCO-DJ) | 0.273 s | **does not run** |
| `scatter_multi_flat`, 1 channel | 0.314 s | **2.370 s** |
| `scatter_multi_flat`, 6 channels | 1.719 s | OOM, 31.96 GiB |
| `deposit_los_svd_multi` (full RSD) | **2.279 s** | OOM, 35.96 GiB |

So the promoted scatter turns a gradient that **cannot be computed at any setting** into one that
runs in 2.37 s, and the full RSD deposit's forward from OOM into 2.28 s.

**A chunk sweep, and a retraction.** An earlier version of this section reported that the
six-channel gradient starts fitting at `chunk = 0.5M` (5.52 s) and concluded the scatter's
gradient was chunk-bounded after all, leaving the `_conv_axis` LOS chain as the sole remaining
blocker. **Both claims are withdrawn: the benchmark that produced them fed the six channels as
`jnp.repeat(w, 6, axis=1)` -- six copies of ONE column.** XLA sees the channels are identical
and collapses the work, so that row measured a degenerate case, not a six-channel deposit.

Re-measured with six genuinely distinct channels, alone on an idle device:

| chunk | 6-channel scatter grad, `jax.checkpoint` | 6-channel scatter grad, `custom_vjp` |
|---|---|---|
| 2M | OOM, 31.96 GiB | OOM, 39.2 GiB |
| **0.5M** | **OOM, 30.01 GiB** | **OOM, 37.37 GiB** |

Neither path fits, the `jax.checkpoint` path is consistently ~7 GiB ahead of the hand-derived
rule, and halving the chunk buys under 2 GiB for either. **So the six-channel deposit gradient at
RES=512 float64 does not run on a 40 GiB A100, the scatter is a genuine part of why, and the
`_conv_axis` chain cannot be singled out as the blocker** -- the conv chain in isolation costs
`1.24 s` and its own gradient runs fine, so it contributes, but the scatter does not become free
below it.

What survives, measured cleanly: the **1-channel** gradient does fit (`2.37 s` at chunk=2M,
`2.47` at 1M, `3.88` at 0.5M -- slower with smaller chunks, the expected cost of more checkpoint
recomputes), and every forward fits and is insensitive to `chunk` (`1.72-1.78 s` for the
6-channel scatter, `2.28-2.30 s` for the full RSD deposit). `chunk` is a real accuracy-free
memory/time dial for the forward and for a single channel; it does not rescue the six-channel
backward.

Stated plainly: RES=512 float64 end-to-end RSD inference does not run on a 40 GiB A100 today, and
the gap is larger than the ~5 GiB the retracted paragraph claimed.

### What would close it, in the order the measurements rank it

0. **Convolve-and-accumulate the LOS stencil** -- still worth doing (it removes the `(C, res^3)`
   stack held live across all `M+1` convolutions) but, after the retraction above, no longer
   identifiable as *the* blocker: the scatter's own six-channel backward is over budget without
   it.
1. **A hand-written `custom_vjp` for the chunked multi-channel scatter.** Not needed to make
   RES=512 run (chunk `0.5M` already does), but it is what removes the recompute tax the small
   chunk costs: the deposit is LINEAR in the weights, so its weight-VJP needs no primal residual
   at all, and the position-VJP needs only the stencil, which the backward can rebuild per chunk.
   Autodiff cannot know that; a `custom_vjp` can. Gates P1 (both VJPs against DISCO-DJ) and Q1/Q2
   already exist to catch a hand-derivation error, which is exactly the situation a `custom_vjp`
   should be attempted in.
2. **`pallas_fused_gather_vjp` for S4c.** Already built and validated in this project
   (`0.75 GiB` flat vs DISCO-DJ's mesh-scaling `3.91-6.61 GiB`, one resolution notch higher
   before OOM). It targets precisely the stage that fails at RES=512.
3. **float32 for the deposit channels.** Halves every one of these numbers; the deposit is a
   linear accumulation, so it is the safest place in the model to spend precision.

---

## 13. Can the FFTs go, for aperiodic inference and lightcone geometry?

`investigations/fft_locality_heft.py`, `fft_locality_solve_cost.py`.

**First, the "is it needed" half, answered from sec 12's own table.** At RES=512 the entire FFT
content of a forward -- `irfftn(s_hat)` + `fft_2lpt_psi1` + `build_operators_jax` +
`fft_poisson_solve` + the likelihood taper -- is `0.589 s` of a `~31 s` evaluation, **1.9%**. For
periodic-box inference there is no speed case for removing them, and there never was. The case is
entirely geometric: a periodic FFT is unusable on the aperiodic, buffered, lightcone domains
`hyppm.chunked` exists to serve.

### A. Thirteen of the fourteen collapse into one Poisson solve

They are not independent transforms. `psi_1 = grad phi`, the tidal tensor `D_ij = d_i d_j phi`,
and `O_lap = laplacian(delta)` all descend from ONE potential `phi = inverse-laplacian(delta)`.
Take the derivatives as LOCAL finite differences of that single potential and the count drops
from 14 to three: one Poisson solve, one operator filter, one likelihood taper.

Measured k-resolved (shell-aggregate first, then ratio), at the project's own production
`dx = 1.9531` Mpc/h (RES=512, BOX=1000), band `k <= 0.3` = `0.19 k_Nyq`:

| quantity | `max(1-r)` | `max|P_ratio-1|` |
|---|---|---|
| `D_xx` (tidal, diagonal) | `1.45e-05` | 3.1% |
| `D_xy` (tidal, off-diagonal) | `4.55e-05` | 7.3% |
| `O_s2` (the actual bias operator) | `4.86e-04` | 6.7% |
| `psi_1` (x component) | `7.44e-05` | 5.0% |
| `O_lap` (already exactly local) | `1.05e-05` | 2.7% |

**Phase is essentially exact and the whole error is a smooth amplitude gain** -- which is the
`u*cot(u)`-family FD-vs-spectral composite ratio this project has characterised repeatedly and
already has a validated, promoted correction for
(`hyppm.kernelsplit.refit_composite_ratio`). It is one systematic shared by all five operators,
not five new error sources.

It is also strongly `dx`-dependent, as that diagnosis predicts: at `dx = 7.8125` (RES=128), where
the same `k` band reaches `0.48 k_Nyq`, the same quantities give `1-r` of `6.4e-4` to `3.7e-3`
and amplitude deviations of **17-40%**. The production resolution standard is what makes this
route viable; it would not have been at the older coarse defaults.

### B. The price of the one that is left

The remaining inverse Laplacian is genuinely nonlocal -- and this project already owns a local,
FFT-free, validated solver for it: `hyperbolic.step` relaxation, i.e. exactly what
`run_no_split` does every BullFrog step. So the question is not "can it" but "what does it cost".
At RES=512, source `delta_L`, cold start, against `fft_poisson_solve`:

| | `max(1-r)` k<=0.3 | `max|P_ratio-1|` | wall | vs the jitted FFT solve (18 ms) |
|---|---|---|---|---|
| relax `m=500` (0.51 box crossings) | `1.8e-03` | 29.2% | 1.62 s | 90x |
| relax `m=1000` (1.01 box crossings) | `5.96e-05` | 4.6% | 3.21 s | **178x** |
| relax `m=2000` (2.03 box crossings) | `9.61e-06` | 2.5% | 6.41 s | 356x |

**One box crossing is the whole convergence requirement** -- at `cs = c` the information reaches
everywhere in one crossing and the damping then kills the transient. Past that the answer stops
moving toward the FFT result and converges instead to the DISCRETE operator's own solution: at
RES=128 the relaxation is already at its fixed point by `m=250` and is bit-for-bit unchanged at
`m=4000`, sitting at the same amplitude offset (18.8%) that the local derivatives show at that
`dx` (16.7-19.0%). **The residual is the discretisation, not the iteration** -- the same single
systematic as section A, not an additional one.

### The bottom line

Replacing the whole FFT stack costs one local Poisson solve (`3.21 s`) plus ~13 local stencil
passes (`~0.1 s`) against the `0.589 s` the FFTs cost -- **about +9% on a RES=512 forward**, for a
model that then has no periodic operator anywhere outside the likelihood. That is a very
different number from the "~50x per solve" this project's `Consequence` paragraph quotes, and
both are right: 178x on the ONE solve, +9% on the forward, because the solve was never where the
time was. `field_subcycle` already dominates by 8x (sec 12), and adding one more relaxation of
the same kind changes that picture very little.

### C. The one thing that genuinely does not go local

The HEFT operators are defined on a SHARP-k-filtered field, and a sharp-k mask is a sinc kernel.
Above the cut the spectral operators are IDENTICALLY zero while any local stencil is not -- worth
stating precisely because a first version of this script reported `max|P_ratio-1| = 3.4e5` for the
tidal tensor purely from ratioing against that structural zero, and that is not a defect in the
local derivatives.

But `lam` is a DEFINITION of the operator basis, not an approximation to something true, so the
question is only whether a local kernel at the same scale still spans a usable basis. Measured at
RES=128, against the sharp-k field:

| local filter | `max(1-r)` | `max|P_ratio-1|` |
|---|---|---|
| Gaussian, `R = pi/lam` | `9.2e-02` | 99.9% |
| Gaussian, `R = pi/lam/sqrt(5)` | `4.7e-03` | 75.1% |
| degree-3 polynomial in `lambda_disc` (radius-3 stencil) | `9.1e-03` | 126% |

`1-r ~ 5e-3` means the locally filtered field is the same field with a different radial weighting,
which is what a change of operator definition should look like. **The right move is to define the
HEFT basis on a local kernel from the start and refit the bias coefficients against it**, not to
approximate a sharp-k mask locally. That is a definitional change with a known validation path
(the bias refit already exists), not an open problem.

### Ordering, if the port is taken

1. **The likelihood taper is already done** -- `SUMMARY.md` sec 16's `T(k)` as a degree-3
   polynomial in `lambda_disc`, a radius-3 real-space stencil, and structurally SAFER than the
   FFT form because a polynomial in `lambda_disc` is intrinsically bounded (`|lam| <= 12/dx^2`)
   while one in `k^2` is not.
2. **`O_lap` is already local** (`operators.apply_laplacian`), and section A confirms it to
   `1-r = 1.05e-05`.
3. **The operator filter** is a definition change (C), cheapest of the remaining items.
4. **`psi_1` and the tidal tensor** come free once the one potential exists (A) -- with the
   composite-ratio correction applied to absorb the 3-7% gain.
5. **The one Poisson solve** is the only real work, and it has two independent existing routes:
   `hyperbolic.step` relaxation, priced above at +9% of a forward; or the band split
   (`investigations/local_2lpt_split.py`), whose completeness already gates at `2.6e-15`.
6. **The prior's `irfftn(s_hat)`** is the item NOT on this list -- an aperiodic prior is not a
   local rewrite of this transform, it is the `local-prior-gaussian` branch's own separate
   programme, which is where it should stay.

---

## 14. A hand-derived `custom_vjp` for the chunked scatter -- correct, not yet a win

`hyppm/paint_scatter_vjp.py`. The derivation exploits two things generic autodiff cannot know:
the deposit is LINEAR in the weights, so its weight-VJP needs no primal residual; and
`d(round(g))/dg = 0`, so `dd/dg = 1` exactly and the position-VJP is the same 27-tap stencil with
one axis's B-spline replaced by its derivative, reusing the SAME mesh reads.

**Correctness, gated** (`Q7`, `Q8`, both new, both PASS):

| | forward | `d/dpos` | `d/dweight` |
|---|---|---|---|
| vs the autodiff+remat path, 3 chunk sizes | `4.9e-16` | `3.4e-16` | `4.8e-16` |
| vs DISCO-DJ's own `scatter` | `1.2e-14` | `8.1e-10` | `5.8e-15` |

A hand-derived gradient is exactly what those gates exist for, so it is checked against DISCO-DJ
directly and not only against another of our own implementations.

### Three placements, measured, and the one that reads as a diagnosis

| placement | RES=512, 6 channels, chunk=2M |
|---|---|
| per chunk, RETURNING a contribution to be summed | 40.6 GiB -- destroys the in-place `.at[].add()` |
| per chunk, accumulator as an ARGUMENT (`d out_new / d out = I`) | 39.2 GiB (38.4 with an `optimization_barrier`) |
| **the whole chunked loop, one `out` and one `ct`** | **37.4 GiB** |
| `jax.checkpoint` on the stencil (what it was meant to beat) | **31.96 GiB** |

**Neither path is strongly chunk-bounded, and the hand-derived rule is consistently behind.**
Measured with six genuinely distinct channels on an idle device, `chunk = 2M -> 0.5M` moves the
custom VJP `39.2 -> 37.4 GiB` and `jax.checkpoint` `31.96 -> 30.0 GiB`; neither fits in 40 GiB.
(An earlier reading of this sweep had `jax.checkpoint` dropping to `26.3` and fitting -- that
came from a benchmark feeding `jnp.repeat(w, 6, axis=1)`, six copies of one column, which XLA
collapses. See sec 12's retraction.) Insensitivity to `chunk` is the tell that the custom-VJP
peak was never the per-chunk work. The natural reading was that
threading one 6.4 GiB cotangent through 268 separate custom-VJP nodes as an identity was the
cost, and that moving the rule to the whole loop -- one `out`, one `ct`, residual `(positions,
weights)` -- would be the fix. **That reading was wrong**: it bought about 2 GiB, not 6, and the
requirement is still above the `jax.checkpoint` path it was written to beat. Recorded as a live
unknown, not a solved problem; whatever XLA is holding is none of the three things tried.

Two smaller findings from the same sweep:

* gathering the cotangent one channel at a time instead of as a `(C, m, 27)` array (2.6 GiB at
  C=6, chunk=2M, and both VJPs contract the channel axis immediately anyway): `46.1 -> 39.2 GiB`,
  a real improvement;
* `jax.lax.optimization_barrier` between chunks -- the position slices are static, so nothing in
  the graph forces the per-chunk backwards to stay separate and XLA may CSE them back into one
  whole-array op, which `jax.checkpoint` happens to prevent as a side effect of how it lowers.
  **Not a consistent win and therefore not adopted as evidence of anything**: `39.2 -> 38.4 GiB`
  at chunk=2M but `32.7 -> 37.3 GiB` at chunk=0.5M, i.e. it helps at one chunk size and hurts at
  another.

### Measurement hygiene, because it bit this section

Two separate problems, both self-inflicted, both worth writing down.

**A degenerate benchmark input.** The multi-channel rows were driven with
`jnp.repeat(w, 6, axis=1)` -- six copies of one column. XLA collapses identical channels, so
those rows measured roughly a one-channel deposit wearing a six-channel shape, and they made the
`jax.checkpoint` path look like it started fitting at `chunk=0.5M`. It does not. **A
multi-channel benchmark has to be driven with genuinely independent channels**, or the very
sharing the primitive exists to exploit is handed to it for free by the input.

**Contended devices.** Two sweeps were launched on the SAME GPU while an earlier one was still
running. The requested allocation size is deterministic and comparable across runs; whether it
FITS is not. Every OOM quoted in sec 12 was taken on a device running nothing else (one job per
GPU via `CUDA_VISIBLE_DEVICES`), and the decisive `0.5M` comparison above was re-run alone on an
idle device for exactly this reason.

### Status, plainly

`deposit_los_svd_multi` keeps `use_custom_vjp=False`. The rule is available, verified, gated and
cheaper in residuals, but making it the default would be promoting a regression on the metric it
was written for -- and its deposit path has a second, separate cost: a callable cannot be a
`custom_vjp` argument, so that path must materialise all `M+1` full-length channel vectors
(12.8 GiB at RES=512), precisely the residency the callable form was added to remove, which makes
the RES=512 deposit FORWARD fail at 13.03 GiB where the autodiff path runs in 2.5 s.

What the exercise delivered: a residual-free gradient whose cost structure is understood, correct
to `3e-16`, plus the elimination of three plausible explanations for the RES=512 memory wall.
What it did not deliver is the win. The next step is not a fourth placement -- it is reading the
HLO memory schedule to find what is actually resident, the technique this project already used to
find `unroll=8` was the res_pm=768 blocker.

**SUPERSEDED -- read sec 16.** That HLO probe was run, and it found the answer immediately: the
peak was never the placement of the rule. It was the primitive's own INTERFACE (`f64[n, 6]`,
`f64[6, n]`, `f64[6, res^3]` -- ~30 GiB before any temporary) and, once that was fused away, the
41-tap LOS stencil's `jnp.roll` temporaries. The Python chunk loop's UNROLLING is what made
`chunk` fail to bound the peak here, which is the observation this section could not explain.
`paint_gather.scatter_multi_scan` is the scan-chunked successor to `paint_scatter_vjp`, and it
runs the RES=512 gradient in 2.27 s. The derivation in this section is unchanged and correct --
it is reused verbatim there; only the loop construct and the boundary changed.

---

## 15. The whole thing, aperiodic and FFT-free, with RSD and HEFT

`investigations/aperiodic_heft_rsd_nofft.py` -- sec 13 turned into an actual MAP chain rather
than a set of measurements. **There is no `jnp.fft` anywhere in the objective or its gradient.**

| layer | how it is done without an FFT |
|---|---|
| prior | degree-3 polynomial in `lambda_disc` fitted to `1/sqrt(P(k))` over the FULL zone, in-band weighted -- a radius-3 real-space stencil |
| `phi_1` | `hyperbolic.step` relaxation with OPEN boundaries (`apply_laplacian_open_xyz`), one box crossing |
| `psi_1` | local central differences of that one potential |
| HEFT ops | `O_lap` = `apply_laplacian`; the filter a local `lambda_disc` polynomial; the tidal tensor local second differences of the SAME potential |
| dynamics | the open-BC BullFrog substep recursion copied verbatim from `hyppm.chunked.run_chunk`, with the warm start relaxed from zero and ZERO-DIRICHLET ghosts |
| RSD | `sigma_v` from the local operators, LOS shift from the local momentum |
| deposit | `hyppm.paint.deposit_los_svd_multi` -- TSC scatter + a 41-tap roll-and-add LOS stencil |
| likelihood | plain real-space Gaussian on the CORE only, T(k) as a local `lambda_disc` stencil |

One structural saving worth naming: a polynomial in `lambda_disc` and the discrete inverse
Laplacian commute EXACTLY (both are polynomials in the same shift operators), so
`filter(phi_1)` IS the filtered potential -- **one relaxation supplies `psi_1`, all six tidal
components and `O_lap`**, not two.

Zero-Dirichlet ghosts make the chunk genuinely self-contained -- it needs nothing from outside
its own window, not even a super-box 2LPT solve. `CLAUDE.md` already records that at b=50 that
choice (0.248) beats a periodic wrap (0.351) and is close to dynamic 2LPT ghosts (0.208),
because "the buffer's own decay does most of the protective work at this width".

### It runs, and it recovers

Core `48^3` + 12-cell buffer -> local `72^3`, `dx = 5.2083` Mpc/h, `N_P = 4`, 15% noise, started
from a fresh prior draw (not near the truth):

```
forward (aperiodic, FFT-free)   9.16 s        value_and_grad (warm)   0.23 s
loss   5.01e6  ->  1.59e5   over 60 iterations   (gradient finite throughout)
```

`r(k)` on the core, start -> final:

| k | start | final | | k | start | final |
|---|---|---|---|---|---|---|
| 0.0297 | -0.510 | -0.312 | | 0.1029 | +0.086 | +0.149 |
| 0.0405 | +0.417 | +0.655 | | 0.1404 | -0.010 | +0.099 |
| 0.0553 | -0.184 | -0.001 | | 0.1916 | +0.006 | **+0.446** |
| 0.0754 | -0.005 | +0.205 | | 0.2613 | +0.012 | **+0.817** |

The chain moves from an uncorrelated draw to genuine phase recovery, strongest at high k
(`+0.82` at `k = 0.26`) and weakest at the core's own fundamental. Both ends are what the
construction predicts: high k is where the likelihood has the most modes and where the local
stencils are most faithful, and low k is where the two deliberate approximations bite -- the
zero-Dirichlet boundary, and a degree-3 prior stencil whose in-band misfit is **0.54**, by far
the worst-fitted of the three (the filter is 0.076 and T(k) is `1.2e-15`).

### The prior is the one that does not fit, and that is the expected answer

`1/sqrt(P(k))` rises steeply toward low k and a degree-3 polynomial in `lambda_disc` simply
cannot follow it. This is not a surprise to be fixed here: it is precisely the subject of the
`local-prior-gaussian` branch, whose own Phase 0 closure needed **degree 8 per level and three
tiers** to get into the percent range. Sec 13 listed the prior as the item NOT on the local-
rewrite list for exactly this reason, and this run is the quantitative confirmation -- everything
else in an aperiodic HEFT+RSD forward goes local cheaply; the prior does not, and it already has
its own programme.

### Scope, stated

The truth field, the starting draw and every `r(k)`/`P(k)` diagnostic use FFTs -- they are data
generation and measurement, not the model. Zero-Dirichlet ghosts are the weakest physical link
and a deliberate choice to keep the chunk self-contained; production would use 2LPT ghosts, which
cost one Poisson solve on the ghost mesh that this project would then also want local. Single
realisation, one resolution, 60 gradient steps: a demonstration that the chain closes and
descends, not a convergence study.


---

## 16. Fitting a full 1 Gpc/h RES=512 box on one GPU, with gradients and systematics

Target: BOXSIZE=1000 Mpc/h, RES=512 (134.2M particles), forward AND gradient, with HEFT bias
operators, redshift-space distortions, per-particle Fingers-of-God dispersion and a T(k)
nuisance, on a single 40 GiB A100. Sec 12 established the starting point: **nothing ran** --
DISCO-DJ's `scatter` VJP wants `f64[n, 27, 3]` (87 GiB) and `short_range_acceleration` fails in
its FORWARD at 51.25 GiB, both in unchunked preprocessing `chunk_size` cannot reach.

### Where it landed

| | forward | gradient |
|---|---|---|
| RES=512, float64, N_P=8 | OOM, 49.4 GiB | OOM, 174.9 GiB |
| RES=512, float32, N_P=8 | **17.5 s, 29.2 GiB** | OOM, 89.9 GiB |
| RES=512, float32, N_P=4 | **16.1 s, 18.9 GiB** | OOM, 53.2 GiB |
| **RES=512, float32, N_P=2** | **15.0 s, 13.0 GiB** | **46.6 s, 36.2 GiB** |

**A full 1 Gpc/h RES=512 box with gradients and production systematics now fits on one 40 GiB
A100 at `N_P = 2`, and the forward fits at the full `N_P = 8`.** Neither ran at all before.

The memory law is clean and linear, fitted over `N_P = 2, 4, 8`:

    gradient GiB  ~=  18.2 + 8.6 N_P        (float32, RES=512)

so `N_P = 8` needs ~87 GiB and the step-count ceiling on a 40 GiB device is `N_P = 2`. That is
BELOW this project's own `N_P = 8` production default, and it is the honest remaining gap.

### The five changes that got there, each measured

1. **The deposit as one fused primitive.** `hyppm/paint_fused.py`:
   `(pos, weight, sigma) -> one mesh`, so the `M+1` channel weight vectors and channel meshes
   never cross a function boundary. An HLO probe is what identified this -- the unfused
   backward's largest buffers were `f64[134217728, 6]` (6 GiB), `f64[6, 134217728]` (6 GiB) and
   `f64[6, 512, 512, 512]` (6 GiB): ~30 GiB of interface before any temporary.
2. **The LOS stencil as a circulant GEMM, not 41 `jnp.roll`s.** This was the single largest
   consumer in the whole gradient and it was invisible until the probe: XLA lowers each roll to
   a slice pair plus concatenate, so the buffer list carried `f64[512,512,511]`,
   `f64[512,512,510]`, `f64[512,512,509]`, ... and rematerialization reported "can't reduce
   memory use below 25.51GiB". A periodic 1-D convolution IS a circulant product, so the whole
   41-tap stencil is one `(res^2, res) @ (res, res)` GEMM -- a 2 MiB matrix, one mesh-sized
   output, no intermediates.
3. **`lax.scan` chunking instead of Python loops**, in the deposit, the gather and the scatter.
   A Python chunk loop UNROLLS, which explains two things at once that had looked unrelated:
   RES=512 compiles running past ten minutes (now ~3 s), and `chunk` never bounding the peak,
   which is what made three successive `custom_vjp` placements in sec 14 inexplicable.
4. **Shared-stencil, hand-differentiated gather and scatter** (`hyppm/paint_gather.py`) for the
   force loop, replacing the DISCO-DJ calls that fail outright at this size.
5. **Two allocation mistakes of my own**, both found by reading the compiler's own output rather
   than by reasoning: the Lagrangian grid `q` was a CAPTURED CONSTANT (XLA: "4.30GB of constants
   captured during lowering") and is now built inside the trace from three `arange`s; and the
   six HEFT operator meshes were computed before the dynamics but consumed after it, pinning
   6 GiB live across every BullFrog step and every step of the backward. Reducing them to the
   two per-particle arrays the deposit actually consumes, before the loop, frees 4 GiB.

### The primitives, at RES=512, float64, individually

| | forward | gradient |
|---|---|---|
| DISCO-DJ `scatter` | 0.280 s | **does not run** (87 GiB) |
| `scatter_multi_scan` (scan, hand-VJP) | 0.314 s | **2.27 s** |
| DISCO-DJ `short_range_acceleration` | **does not run** (51.25 GiB) | -- |
| `short_range_acceleration_lowmem` | **0.98 s** | **3.32 s** (15.2 GiB) |
| unfused RSD deposit | 2.24 s | **does not run** (62.2 GiB) |
| `deposit_los_fused_scan` | **1.93 s** | **6.21 s** (15.6 GiB) |
| `deposit_los_fused_scan`, float32 | 1.67 s | **5.05 s** (7.8 GiB) |

float32 halves the deposit and agrees with float64 to `2e-4` relative on all three gradient
norms (`|d/dpos|` 2066.97 vs 2066.57, `|d/dw|` 3062.17 vs 3061.56, `|d/dsigma|` 735.98 vs
735.81) -- the deposit is a linear accumulation, which is the safest place in this model to
spend precision, and it is the same choice this project's own `run_no_split_lowmem_fp32safe`
already made at this resolution.

### What is left, and what it is NOT

**SUPERSEDED by sec 17 -- the conclusion below is wrong and the target was reached.** The claim
that "the forward's own working set genuinely grows ~2.9 GiB per step" is false: it grows only
because the BullFrog loop was an unrolled Python `for`. A `lax.scan` with a checkpointed body
makes the forward `N_P`-INDEPENDENT (12.04 GiB at both `N_P = 4` and `8`) and the gradient runs
at `N_P = 8` in 34.4 GiB. The two ablations below are still correct as far as they go -- neither
residuals nor an `optimization_barrier` was the answer -- but the third possibility, that the
loop construct itself was the problem, was the one that mattered. Kept as written because the
ablations are the evidence that led there.

The binding constraint is now the **BullFrog trajectory**, not any primitive. Two candidate
explanations were tested and both are ruled out:

* **Not checkpoint residuals.** Grouped checkpointing (one `jax.checkpoint` per `G` steps
  instead of per step) moves the `N_P=8` gradient only `89.4 -> 81.5 -> 77.6 GiB` for
  `G = 1, 2, 4`. If residuals dominated, halving their count would have halved them.
* **Not unrolled-liveness overlap between steps.** An explicit `jax.lax.optimization_barrier`
  on `(x, pi, phi, phi_prev)` between BullFrog steps -- the fix that would force one step's
  temporaries to die before the next allocates -- buys 1.0 GiB (29.18 -> 28.18 forward).

What remains is that the forward's own working set genuinely grows ~2.9 GiB per step, and a
gradient must hold that plus the residuals. The clean fix is to make the outer BullFrog loop a
`jax.lax.scan` rather than an unrolled Python `for`, and that is blocked by something specific
and worth recording: **each step has its OWN substep count** (`m_n = 2479, 1322, 1030, 879, 788,
731, 698, 687`), which is `field_subcycle`'s scan length and therefore static. Scanning the
outer loop needs either a uniform `m_n` with a masked no-op tail -- physically exact but
`8 x 2479 = 19832` substeps against 8614, i.e. 2.3x more field-solve work, and the field solve
is 89% of the forward (sec 12) -- or a restructuring of `subcycle_counts`. That is the next
piece of work, and it is a schedule question, not a memory-engineering one.

### Gates

`tests/test_r_paint_fused.py`, **11/11**, `results/gates/gate_R_paint_fused.json`: the fused
deposit's forward and all three VJPs against the unfused path; sigma off both ends of the
interpolation grid (where the slope is exactly zero) and weights that are exactly zero; the
gather and `short_range_acceleration` against DISCO-DJ; chunk invariance on a prime particle
count; the scan variants against the Python-loop ones; and the circulant convolution against the
roll form including its adjoint identity. Suites P (10/10) and Q (8/8) and the force-solve gates
(E4, E5, D, momentum) all still pass.

**R7 is worth reading before trusting a gate you wrote yourself.** Its first version compared
argument+output size and passed VACUOUSLY -- both primitives take `(pos, weight, sigma)` and
return one mesh, so both reported exactly 1.00x and the gate could not fail. Its second version
asserted the fused backward grows more slowly in channel count, and that is simply FALSE
(measured 1.45x vs unfused 1.35x from rank 3 to rank 7): the fused backward holds one
adjoint-convolved cotangent mesh per channel, so it grows linearly in C too. The property that
is actually true is the absolute size once chunking is a scan -- at res=96, backward temp
`0.428 GiB` unfused, `0.554` fused-with-Python-loop, `0.151` fused-with-scan. Note the middle
number: **fusing alone is a REGRESSION**; it is fusion plus scan that wins.


---

## 17. BPTT: the full RES=512 box at the production step count, N_P = 8

Sec 16 ended with the gradient fitting only at `N_P = 2`, a memory law of
`grad ~ 18.2 + 8.6 N_P` GiB, and two ruled-out explanations. The remaining diagnosis was wrong in
a way worth stating: I had concluded the forward's own working set "genuinely grows ~2.9 GiB per
step". It does not. **It grows because the BullFrog loop was an unrolled Python `for`, and
rewriting it as a `jax.lax.scan` with a checkpointed body -- proper backpropagation through time,
one body replayed rather than eight stored -- removes the growth entirely.**

### Result

**A full 1 Gpc/h, RES=512 (134.2M particle) box now runs forward AND gradient at `N_P = 8` with
production systematics on one 40 GiB A100**: forward `33.8 s` at `13.04 GiB`, gradient `111.9 s`
at `35.38 GiB`. `results/gpc512_full_gradient_f32_np8.json`.

| stage | before (sec 16) | after |
|---|---|---|
| forward, `N_P=8` | 29.18 GiB | **12.04 GiB, and independent of `N_P`** |
| gradient slope | 8.6 GiB/step | **4.0 GiB/step** = exactly the carry `(x, pi, phi, phi_prev)` |
| gradient, `N_P=8` | OOM, 89.9 GiB | **34.38 GiB, runs** |
| max `N_P` that fits | 2 | **8** |

### The three pieces

**1. `lax.scan` over BullFrog steps.** A scan emits ONE body and executes it sequentially, so the
forward stops accumulating per-step working sets (29.18 -> 12.04 GiB at `N_P = 8`, and 12.04 at
`N_P = 4` too -- flat) and the backward replays one body at a time instead of letting eight
unrolled bodies' live ranges overlap. The gradient's slope drops to 4.0 GiB/step, which is
exactly `(x, pi, phi, phi_prev)` in float32 at this resolution: the residual is now what theory
says it should be and nothing more.

**2. Segmented (square-root) BPTT.** With `SEG = K` the backward stores `N_P/K` carries and
replays `K` steps to rebuild each, so the residual term goes as `~(N_P/K + K) x 4 GiB`. Measured
at `N_P = 8`: `SEG = 1` 47.4 GiB, `SEG = 2` 36.6, **`SEG = 4` 34.4 (fits)**, `SEG = 8` 38.1. The
`k/d + d` optimum predicts `K = 2` and `K = 4` tie; measurement prefers 4, so fewer stored
carries is worth slightly more than the formula allows for. `SEG = 4` is the production setting.

**3. Checkpointing the IC and bias stages.** They run once, in float64, and between them hold
about ten mesh-sized intermediates (`build_operators_jax` returns seven; `psi_1` is an `(n, 3)`
float64 = 3 GiB). Unwrapped, autodiff stores all of that for the ENTIRE backward, including
across every BullFrog step. Checkpointed, the backward replays two FFT passes instead:
`55.4 -> 47.4 GiB` at `SEG = 1`.

### Making the scan possible at all: uniform substep counts

`lax.scan` needs one static `field_subcycle` length, and the CFL schedule gives each step its own
(`m_n = 2479, 1322, 1030, 879, 788, 731, 698, 687`). The substitution is to run `m_max` substeps
at every step with `deta'_n = (m_n deta_n) / m_max`: the SAME conformal interval covered in more,
smaller substeps. That is a finer discretisation of the same integral, not a different one, and
it is unconditionally stable because `deta' <= deta <= max_stable_deta`.

It costs arithmetic: `8 x 2479 = 19832` substeps against the native `8614`, a **2.30x** overhead
on the stage that is ~89% of the forward (sec 12). Because `m_n` is monotonically decreasing,
bucketing consecutive steps recovers most of it -- `best_partition` brute-forces the optimal
split:

| buckets | partition | substeps | overhead | forward | gradient |
|---|---|---|---|---|---|
| 1 | (0,8) | 19832 | 2.30x | 33.8 s | **34.4 GiB, runs** |
| 2 | (0,2)(2,8) | 11138 | 1.29x | 20.0 s | 36.9-37.3 GiB, OOM |
| 3 | (0,1)(1,3)(3,8) | 9518 | 1.10x | 17.7 s | 41.4-51.2 GiB, OOM |
| 4 | (0,1)(1,2)(2,4)(4,8) | 9013 | 1.05x | -- | -- |

**Bucketing is a real time/memory trade and the cheap end does not fit.** More buckets means more
distinct compiled scan bodies and more live working sets; `B = 1` is what fits in 40 GiB today,
at the cost of the 2.30x substep overhead. `B = 2` misses by under 2 GiB and is the obvious thing
to revisit on a 48 or 80 GiB device, where it would cut the forward from 33.8 s to 20.0 s.

### Verification

Every variant was checked against the ORIGINAL unrolled, native-`m` implementation at a matched
configuration (RES=256, BOX=500, the same `dx = 1.9531`, `N_P = 8`, float64):

| | `mesh std` | `\|grad\|` | memory | time |
|---|---|---|---|---|
| unrolled, native `m` | 0.0100004 | 6557.07 | 21.25 GiB | 13.1 s |
| scan, `SEG=4` | 0.0100004 | 6557.07 | 13.40 | 26.8 s |
| scan, `SEG=max`, 2 buckets | 0.0100004 | 6557.07 | 9.94-ish | 16.0 s |
| scan, `SEG=max`, 3 buckets | 0.0100004 | 6557.07 | -- | 13.9 s |

**Identical to six significant figures in every case, gradient included.** At RES=256 the
unrolled version is the fastest -- the BPTT machinery costs time there and buys nothing, because
nothing is short of memory. It is what makes RES=512 possible at all.

`tests/test_s_bptt.py`, **4/4**, `results/gates/gate_S_bptt.json`:

| gate | measured |
|---|---|
| S1 uniform-`m` is a refinement (the ONE non-identity, gated as a convergence claim) | `2.1e-4` on the isolated field solve |
| S2 `best_partition` optimal vs brute force, and structurally valid | overheads 2.302 / 1.293 / 1.105 / 1.046 |
| S3 segmented scan-with-checkpoint == plain scan, every divisor | forward **0.0**, gradient **0.0** |
| S4 CFL margin preserved at every bucket count | `deta'/deta_max = 0.95` |

S1 is deliberately NOT asserted as an identity, because it is not one; S4 exists because this
project has already been burned by exactly that boundary (sixteenth session, unconditional
leapfrog divergence past the CFL bound).

### Negative results worth keeping

* **`field_subcycle`'s `unroll` does nothing here.** `unroll in {1, 2, 4}` all give `37.31 GiB`.
  This project's own res_pm=768 work found `unroll` was THE blocker there (temp 10.1 / 10.1 /
  16.9 / 30.4 GiB), so it was the obvious lever -- but that finding does not transfer, and the
  reason is already in this project's notes: `hyperbolic.step` is exactly linear in
  `(phi, phi_prev)`, so `field_subcycle`'s VJP keeps no primal residuals and its reverse-mode
  memory is already flat. Only the FORWARD's unrolled bodies cost anything, and at `unroll=1`
  the forward instead gets slower (38.0 s vs 20.0 s at `B = 2`) with no memory returned.
* **Chunk size is exhausted as a lever**: `2M -> 1M` moves the working configuration
  `34.64 -> 34.38 GiB`.
* **float64 at `N_P = 8` remains out of reach**: RES=256 float64 needs 9.94 GiB at the best
  setting, which scales to roughly 70 GiB at RES=512. float32 is not a convenience here, it is
  load-bearing -- and it is the same choice this project's own `run_no_split_lowmem_fp32safe`
  already made at this resolution.

### Production configuration

    G_RES=512 G_BOX=1000 G_NP=8 G_DTYPE=32 G_SCANSTEPS=1 G_SEG=4 G_BUCKETS=1 G_CHUNK=1000000

forward `33.8 s` / `13.04 GiB`, gradient `111.9 s` / `35.38 GiB`, on one 40 GiB A100.


---

## 18. Cutting the gradient time: why it is 3.3x the forward, and what moves it

Target: the `N_P = 8` gradient under 60 s (from 111.9 s). **Not reached on a 40 GiB A100 --
111.7 s is where it stands** -- but the cost structure is now fully accounted for, the path to
~54-59 s is identified and quantified, and the thing blocking it is a specific 6 GiB of headroom
rather than anything unknown.

### The one measurement that reframes the problem

**Segmentation (`SEG`) is a pure MEMORY knob. It does not change the gradient's time at all.**

| SEG at `B=1` | 1 | 2 | 4 | 8 (max) |
|---|---|---|---|---|
| gradient memory | 47.4 GiB | 36.6 | **34.4** | 38.1 |
| gradient time | -- | -- | 111.9 s | -- |

and every configuration that runs, at any `SEG` or chunk size or SVD rank, lands at
`111.7-112.0 s`. The reason is structural and I should have seen it before sweeping: segments
PARTITION the steps, so **every step is replayed exactly once no matter how the partition is
drawn**. Total replay work is one full forward of the dynamics, independent of `SEG`. Sweeping
`SEG` for speed was never going to do anything.

### Where the 111.9 s goes

A gradient runs the dynamics THREE times: the forward, the BPTT replay, and the backward's own
VJP sweep. At `B = 1` the forward is 33.8 s, of which ~89% is the field solve (sec 12), so:

    forward   33.8 s  +  replay  ~33.8 s  +  backward VJP  ~44 s   ~=  112 s

That is the whole budget, and it is dominated by `field_subcycle` appearing three times over
**19832** substeps -- the 2.30x uniform-`m` overhead sec 17 introduced to make `lax.scan`
possible.

### The lever that would work, and exactly how much it is worth

Bucketing recovers the substep overhead, and time tracks it almost exactly:

| buckets | substeps | overhead | forward | gradient (projected) | gradient memory |
|---|---|---|---|---|---|
| 1 | 19832 | 2.30x | 33.8 s | **111.7 s (measured)** | **34.2 GiB, runs** |
| 2 | 11138 | 1.29x | 20.2 s | ~63 s | 36.7 GiB, OOM |
| 3 | 9518 | 1.10x | 18.0 s | ~54 s | 40.7 GiB, OOM |
| 4 | 9013 | 1.05x | 17.5 s | ~51 s | 46.0 GiB, OOM |

The forward times are measured and scale with the substep count as predicted (33.8 / 20.2 / 18.0
/ 17.5 against 2.30 / 1.29 / 1.10 / 1.05). **`B >= 2` puts the gradient at or under the 60 s
target; `B >= 3` clears it comfortably.** The obstruction is memory: `B = 2` needs 36.7 GiB
against a measured usable ceiling of ~35 GiB on this 40 GiB device (34.2 runs, 36.6 does not).

**So <60 s is about 2 GiB away, and ~54 s is about 6 GiB away.** On a 48 or 80 GiB device both
are immediate, with no code change beyond `G_BUCKETS`.

### Everything tried to find those 2-6 GiB, and what each was worth

| lever | result |
|---|---|
| `SEG` 1 / 2 / 4 / 8 at `B=2` | 46.9 / 37.4 / 46.9 / 36.7 GiB -- best is 36.7, still 1.7 over |
| chunk 2M -> 1M -> 500k -> 250k | 36.91 -> 36.91 -> 36.69 -> 37.03 GiB. **Exhausted.** |
| SVD rank 5 -> 3 | **exactly 0 GiB** (36.69 both). The deposit's channel meshes are not the binding term -- so the accuracy trade this would have cost is not even on the table. |
| `field_subcycle` `unroll` 8 -> 4 -> 2 -> 1 | **0 GiB** (37.31 at every value), and `unroll=1` makes the forward 1.9x SLOWER (38.0 s vs 20.0 s). |
| `optimization_barrier` between buckets | **0 GiB** (`B=3` 40.93 -> 40.93) |

`unroll` deserves a note because it is the lever this project's own res_pm=768 work found
decisive (temp 10.1 / 10.1 / 16.9 / 30.4 GiB for unroll 1 / 2 / 4 / 8). It does nothing here, and
the reason is already in this project's notes: `hyperbolic.step` is exactly linear in
`(phi, phi_prev)`, so `field_subcycle`'s VJP retains no primal residuals and its reverse-mode
memory is already flat. Only the forward's unrolled bodies cost anything, and giving those up
costs time without returning memory.

### Suggestions, in the order I would try them

1. **Run `B = 3` on a >= 48 GiB device.** ~54 s, one environment variable, no new code, and the
   accuracy is already gated (suite S: every bucket count reproduces the unrolled native-`m`
   gradient to six significant figures).
2. **Skip the field solve in the REPLAY -- BUILT AND MEASURED (`G_SAVEPHI=1`).**
   `jax.checkpoint(policy=save_only_these_names("phi", "phi_prev"))` lets the backward reuse the
   field solution instead of recomputing it. It works and it is exact; see the measurements
   below. It needs ~3 GiB more than a 40 GiB device has.
3. **Attack the field solve itself.** It is ~89% of the forward and appears three times in a
   gradient, so it is >80% of the whole budget; nothing else is worth optimising until it moves.
   This project has already explored and rejected the obvious routes (multigrid V-cycle, Jacobi,
   FAS gave only a modest win; a Pallas fused stencil never beat `jnp.roll`; `budget_frac`
   truncation was 1.08x for a 63x accuracy loss). The FAS result is the only positive one and was
   left as "qualitatively resolved, magnitude not production-justified" -- worth revisiting now
   that the field solve is provably the whole budget.
4. **bfloat16 for the particle state only.** Halves the 1.5 GiB position/momentum arrays, which
   would free the 2-6 GiB directly. Needs its own accuracy gate; the deposit is a linear
   accumulation and tolerated float32 at `2e-4`, but positions feed a nonlinear stencil and
   nothing here has tested them below float32.

### The two levers, measured head to head

Both were then measured at RES=256 (`N_P=8`, float32, where everything fits), and both are
EXACT -- every cell below reproduces `|grad| = 6554.83`:

| config | gradient time | speedup | gradient memory |
|---|---|---|---|
| `B=1`, replay the field solve | 14.12 s | 1.00x | 4.68 GiB |
| `B=1`, `G_SAVEPHI=1` | 10.08 s | **1.40x** | 5.00 GiB |
| `B=3`, replay | 7.35 s | **1.92x** | 6.73 GiB |
| **`B=3` + `G_SAVEPHI=1`** | **5.29 s** | **2.67x** | 6.17 GiB |

The two are independent and compose: bucketing removes the substep overhead, `SAVEPHI` removes
one of the three passes over whatever substeps remain. Together they are a **2.67x** cut, which
scaled to RES=512 puts the gradient at roughly **42 s -- comfortably inside the 60 s target.**

Note the last row's memory: at RES=256, `SAVEPHI` actually REDUCES it (6.73 -> 6.17 GiB),
because not replaying the field solve also removes the replay's working set. That does not
survive to RES=512, where the saved meshes are 0.5 GiB each and dominate:

| RES=512, `G_SAVEPHI=1` | gradient memory |
|---|---|
| `B=1`, `SEG=4` | 37.12 GiB (vs 34.23 without) -- OOM by ~2 GiB |
| `B=2`, `SEG=max` | 39.12 GiB -- OOM |
| `B=3`, `SEG=max` | 41.52 GiB -- OOM |

### Bottom line on the 60 s target

**Not reached on a 40 GiB A100; 111.7 s stands.** But it is no longer an open question what it
would take, and the answer is small and specific:

| device | best configuration | projected gradient |
|---|---|---|
| 40 GiB | `B=1`, `SEG=4` | **111.7 s (measured)** |
| ~42 GiB | `B=1` + `SAVEPHI` | ~80 s |
| ~48 GiB | `B=3` + `SAVEPHI` | **~42 s** |

Every step of that is measured rather than extrapolated from theory -- the bucketing speedup and
the `SAVEPHI` speedup are both real, both exact, and both already implemented behind environment
variables. What is missing is 2-8 GiB of device memory, and the levers that might have freed it
on this device (chunk size, SVD rank, `unroll`, barriers) are all exhausted at 0-0.2 GiB each.

### Current production configuration, unchanged

    G_RES=512 G_BOX=1000 G_NP=8 G_DTYPE=32 G_SCANSTEPS=1 G_SEG=4 G_BUCKETS=1 G_CHUNK=500000

forward `33.7 s` / `13.04 GiB`, gradient `111.7 s` / `35.23 GiB`, on one 40 GiB A100.


---

## 19. Two more levers tried, and the resolution ceiling on a 40 GiB A100

### Channel-outer deposit forward -- a clean NEGATIVE

The deposit's forward holds `(C, res^3)` = 3 GiB in float32 at RES=512: one mesh per SVD
channel, all filled by a single chunk scan (so the 27-tap stencil is built once and shared)
before the LOS convolution reduces them to one. Reordering to CHANNEL-OUTER -- `M+1` scans, each
filling ONE mesh which is convolved and accumulated immediately -- should hold two meshes instead
of six. Implemented as `chan_outer=True` in `paint_fused_scan.deposit_los_fused_scan`; exact
(forward `2.9e-16`, all three gradients bit-identical at `0.0`, since the backward is untouched).

**It does not help, and it makes the forward worse:**

| RES=512, `B=1`, `SEG=4` | forward temp | forward | gradient temp | gradient |
|---|---|---|---|---|
| channel-inner (default) | **12.04 GiB** | 33.8 s | 34.23 GiB | 111.7 s |
| channel-outer | 14.54 GiB | 34.7 s | 34.23 GiB | 111.9 s |

Two reasons, both visible in the numbers. The gradient is unchanged because the BACKWARD already
ran channel-outer and was never the thing holding `C` meshes -- the forward was, and under a
`custom_vjp` the forward's peak is not what sets the gradient's. And the forward got BIGGER
because six sequential scans each allocate their own mesh plus a convolution output, and XLA
does not free them as tightly as one `(C, res^3)` buffer it can write in place. Left in as an
option, default off.

### float32 HEFT operators (`G_OPDTYPE=32`) -- a forward win, a gradient loss

`build_operators_jax` returned seven mesh-sized fields in float64 regardless of the model's
dtype, and `f64[512,512,512]` was among the most numerous buffers the HLO probe found. A purely
additive `dtype=` argument (default `float64`, so every existing caller is unaffected) plus
threading it through `_fourier_grid_jax` -- without which `O_s2` and `O_lap`, the ones built from
`k2`, come back float64 while the directly-filtered operators come back float32, an easy thing to
miss.

**A REAL DEFECT this turned up, found by the gate rather than by the first measurement.** My
first check (res=64) gave `3.9e-07` to `1.1e-06` and I wrote it up as "float32 precision, as
expected". Gate R12, at res=48, reported `4.8e-02` -- and `O_delta`, which is nothing but a
sharp-k filtered field, was `4.5e-02` RMS. That is not roundoff.

The cause is `mask = (kmag <= lam)`. It is a knife-edge comparison, and this project's
configurations routinely put whole SHELLS of modes exactly on `lam` -- at res=48 / box=200,
`lam` is exactly `12 k_F`. Deciding that comparison in float32 flips entire modes in or out of
the operator basis, an O(1) error on those modes, and whether it happens depends on whether the
config's mode magnitudes happen to land on the boundary. res=64 missed it; res=48 hit it.

Fixed by always deciding the mask on a float64 grid whatever dtype the arithmetic uses -- one
boolean grid, and the failure mode is gone:

| | res=32 | res=48 | res=64 | res=96 |
|---|---|---|---|---|
| before | -- | `4.8e-02` | `1.1e-06` | `1.1e-06` |
| after | `1.2e-06` | **`8.7e-07`** | `1.1e-06` | `1.1e-06` |

The default (float64) path is untouched: it still reproduces the original numpy
`heft_operators.build_operators` to `4.2e-17`. `|grad|` end-to-end is identical in float32.

**The general lesson, which is not specific to this function:** a dtype knob is safe for smooth
arithmetic and dangerous for any DISCRETE decision made from floating-point quantities. Sharp-k
masks, `argsort`, `searchsorted` bin edges and `round`-to-cell all belong in the highest
precision available regardless of what the surrounding arithmetic runs in.

| RES=512, `B=1`, `SEG=4` | forward temp | gradient temp | gradient |
|---|---|---|---|
| float64 operators (default) | 12.04 GiB | **34.23 GiB** | **111.7 s** |
| float32 operators | **9.12 GiB** | 35.62 GiB | 131.0 s |

**A 24% cut to the forward's memory, and a 1.17x slowdown plus a slight memory INCREASE for the
gradient.** Worth having for forward-only work (it is what raises the forward-only resolution
ceiling below); not adopted for the gradient, where it loses on both axes.

### The resolution ceiling on one 40 GiB A100

At the production gradient configuration (`B=1`, `SEG=4`, float32, `N_P=8`, `BOX=1000` Mpc/h),
sweeping `RES` until it stops fitting. Usable device memory measures at ~35 GiB.

| RES | dx [Mpc/h] | **k_Nyq [h/Mpc]** | particles | forward | gradient |
|---|---|---|---|---|---|
| **512** | **1.9531** | **1.6085** | **134.2M** | **33.8 s, 12.04 GiB** | **111.7 s, 34.23 GiB** |
| 528 | 1.8939 | 1.6588 | 147.2M | 38.9 s, 13.21 GiB | OOM, 37.46 GiB |
| 544 | 1.8382 | 1.7090 | 161.0M | 44.3 s, 17.44 GiB | OOM, 40.94 GiB |
| 576 | 1.7361 | 1.8096 | 191.1M | 55.1 s, 20.70 GiB | OOM, 48.58 GiB |

**RES=512 is the ceiling for forward+gradient, and it is a hard edge: RES=528 -- 3% more linear
resolution -- already misses.** The gradient's memory grows as `res^3` (34.2 / 37.5 / 40.9 / 48.6
against the `res^3` prediction 34.2 / 37.5 / 41.0 / 48.7 -- it tracks almost exactly), so there is
no partial credit between 512 and 528.

Forward-only reaches considerably further, because the forward is 12.04 GiB where the gradient
is 34.23:

| RES | k_Nyq | particles | forward (`B=1`) | forward (`B=3`) |
|---|---|---|---|---|
| 640 | 2.0106 | 262.1M | 82.8 s, 23.50 GiB | -- |
| **704** | **2.2117** | **348.9M** | **120.4 s, 27.36 GiB** | **63.1 s, 29.96 GiB** |
| 736 | 2.3122 | 398.7M | killed, 31.26 GiB | OOM, 34.23 GiB |
| 752 | 2.3625 | 425.3M | OOM, 33.34 GiB | -- |
| 768 | 2.4127 | 453.0M | OOM, 35.51 GiB | OOM, 37.20 GiB |

**RES=704 is the forward-only ceiling** (63.1 s at `B=3`). RES=736 is worth a note for anyone
repeating this: it COMPILES at 34.23 GiB total -- inside the ~35 GiB that runs elsewhere -- and
then the process is KILLED after the compile line with no Python-level exception, no traceback
and no `RESOURCE_EXHAUSTED`. That is the silent host-side kill this project has hit before (the
lightcone RES_SUB_CORE=512 work, where the post-hoc selection step materialised ~125 GB of host
temporaries and died the same way). A compiled memory figure inside budget is NOT on its own
evidence that a configuration runs.

### What the spectral resolution actually buys

`k_Nyq = pi/dx = 1.6085 h/Mpc` at RES=512. Two of this project's own numbers put that in context:

* the science band for this line of work is `k <= 0.3 h/Mpc` -- RES=512 resolves **5.4x** past it;
* the `F(k) = 1` information ceiling for a DESI-LRG-like density field sits at `k ~ 0.456 h/Mpc`
  -- RES=512 resolves **3.5x** past that.

So the gradient ceiling is not where the science binds. Going from RES=512 to RES=704 buys
`k_Nyq` `1.61 -> 2.21`, which is entirely inside a regime the likelihood has already been
measured to carry no information about, and costs a forward that no longer has a gradient. **The
useful statement is the reverse one: RES=512 is comfortably past the resolution the inference
can use, so the ceiling found here is not a limitation on the science -- it is a limitation on
how much headroom is left for making the gradient FASTER, which is where sec 18 left the open
problem.**

A corollary worth stating for anyone sizing hardware: if the science band really is `k <= 0.3`,
`RES=320` (`k_Nyq = 1.005`, still 3.3x past it) would fit the gradient in roughly
`34.2 x (320/512)^3 = 8.4 GiB` and run several times faster -- the CLAUDE.md convention already
warns that `res_pm=320` does not reach `k = 0.3` accurately, so that is a trade to measure rather
than assume, but it is the cheaper direction and nothing here has tested it.


---

## 20. RES = 256 / 320 / 384 / 512 against real Quijote N-body, with T(k)

`investigations/res_sweep_quijote_tk.py`. MATCHED resolution (particles AND force mesh at `RES`)
in a 1000 Mpc/h box, real Quijote `disp_IC` phases, evolved to z=0, compared against Quijote's
own `disp_z0.0` -- real Gadget N-body, not a 2LPT proxy -- so `r(k)` is a genuine phase
comparison and not sample variance. Each level is deposited on ITS OWN native mesh and Quijote's
512 field is brought DOWN to it by exact Fourier truncation, per this project's standing rule
about never oversampling a coarser field onto a finer mesh.

### Cost, at the production BPTT configuration

Full HEFT + RSD forward and gradient, `B=1`, `SEG=4`, float32, `N_P=8`, one 40 GiB A100:

| RES | dx | **k_Nyq** | particles | forward | **gradient** | grad memory |
|---|---|---|---|---|---|---|
| 256 | 3.906 | 0.804 | 16.8M | 2.37 s | **7.81 s** | 4.68 GiB |
| 320 | 3.125 | 1.005 | 32.8M | 5.49 s | **17.75 s** | 8.98 GiB |
| **384** | **2.604** | **1.206** | **56.6M** | **11.17 s** | **35.85 s** | **15.39 GiB** |
| 512 | 1.953 | 1.609 | 134.2M | 33.8 s | 111.7 s | 34.23 GiB |

Memory tracks `res^3` almost exactly (ratios 1.92 / 1.71 / 2.22 against 1.95 / 1.73 / 2.37).
Time sits between `res^3` and `res^4`, as it should -- the field solve is `~res^4` (substep count
`~res` times mesh volume) and the particle work is `~res^3`.

**This settles sec 18's open question from the other end.** The 60 s gradient target is not
reachable at RES=512 on 40 GiB, but **RES=384 delivers a 35.9 s gradient in 15.4 GiB** -- well
inside the target, with 2.2x memory headroom left over. Whether that is the right trade is the
accuracy question below, and the answer is largely yes.

### Accuracy against real N-body, before and after T(k)

`k` values are the largest wavenumber below which the deviation stays inside the stated
tolerance. `T(k)` is a degree-3 polynomial in `lambda_disc` (a radius-3 real-space stencil, no
FFT), `c0` pinned at 1, fitted over `k <= 0.3` with normalised in-band weighting and tapered to
exactly 1 above the band.

| RES | P, no T: 1% / 5% | **P with T(k): 1% / 5%** | **r: 1% / 5%** | T max |
|---|---|---|---|---|
| 256 | 0.016 / 0.056 | 0.056 / 0.256 | 0.216 / 0.335 | 2.13 |
| 320 | 0.019 / 0.069 | 0.119 / 0.244 | 0.244 / 0.443 | 1.82 |
| 384 | 0.021 / 0.081 | 0.081 / 0.231 | 0.291 / 0.531 | 1.61 |
| 512 | 0.066 / 0.146 | 0.066 / 0.227 | **0.427 / 0.787** | 1.34 |

Three things to read off, in order of how much they matter.

**1. `r(k)` is the honest discriminator, and it scales cleanly.** T cannot change `r` -- a real
per-mode gain cannot move a correlation coefficient, which is a standing result here -- so `r` is
the only column that reports information the inference can actually recover. It is monotone in
resolution, and expressed as a fraction of each level's own Nyquist it is nearly CONSTANT:

| RES | `k(1-r < 1%) / k_Nyq` | `k(1-r < 5%) / k_Nyq` |
|---|---|---|
| 256 | 0.27 | 0.42 |
| 320 | 0.24 | 0.44 |
| 384 | 0.24 | 0.44 |
| 512 | 0.27 | 0.49 |

**Phase accuracy holds to about a quarter of Nyquist at 1%, and about 0.45 of Nyquist at 5%, at
every resolution tested.** That is a usable predictive rule: to get 1% phase agreement out to
some `k`, you need roughly `k_Nyq >= 4k`, i.e. `RES >= 4 k BOX / pi`.

**2. T(k) buys a lot in P and nothing in r.** At RES=256 it moves the 5% reach from `k = 0.056`
to `0.256`, a factor of 4.6. Notice also that the post-T 5% column is nearly FLAT across
resolution (0.23-0.26): once a smooth transfer nuisance is free to absorb the amplitude
systematic, amplitude stops being what distinguishes the resolutions, and the whole distinction
moves into `r`. That is the strongest argument in this table for judging configurations on `r`.

**3. The recommendation.** For a `k <= 0.3` science band, **RES=384 is the value-for-money
point**: `r` within 1% to `k = 0.291` -- essentially the whole band -- for a 35.9 s gradient in
15.4 GiB. RES=512 extends 1% phase accuracy to `k = 0.427` (46% further in k) for **3.1x the
gradient time and 2.2x the memory**. RES=256 does not reach the band (`r` 1% only to 0.216) and
should not be used for `k <= 0.3` work.

### Two T(k) fitting traps hit on the way, both this project's own documented rules

Both produced plausible-looking but wrong tables before being caught, so they are worth recording
rather than just fixed.

**`c0` must be pinned at 1.** Left free, the fit trades the `lambda = 0` limit away for a
marginally better aggregate residual, and the post-T P ratio was outside 5% in the FIRST bin at
every level -- while the raw, uncorrected ratio was fine there. CLAUDE.md already records exactly
this ("an unpinned first attempt regressed `k<0.1`"); I reproduced it before remembering it.

**The in-band weight must be NORMALISED, not a fixed per-mode factor -- and the reason is
resolution-dependent.** `lambda ~ k^2` compresses the science band into a sliver of the fit
variable, and the sliver SHRINKS with resolution: `k <= 0.3` is ~1% of the Brillouin zone volume
at RES=256 but ~0.1% at RES=512. A fixed weight of 100 per in-band mode therefore balances at 256
and loses 10:1 to the out-of-band `target = 1` modes at 512. Measured: T collapsed to `|max| =
1.024` at RES=512 -- doing essentially nothing -- while the deficit it was meant to absorb ran to
15%, and the resulting table was non-monotonic in resolution in a way that looked like physics.
Weighting by `w * n_out / n_in` removes the resolution dependence; T max then runs 2.13 / 1.82 /
1.61 / 1.34, decreasing with resolution exactly as the shrinking deficit implies.

The general form of the second one is worth keeping: **a fit weight expressed per-mode is not
resolution-independent, and any "weight the band" rule has to be stated as a share of total
weight or it silently changes meaning when the mesh changes.**


---

## 21. The resolution ladder, retried with T(k) -- and retracted again

`investigations/ladder_map_500.py`. A MAP chain on a 500 Mpc/h sub-box of the 1 Gpc/h Quijote
super-box, climbing a resolution ladder with BOTH the band edge and the step count slaved to the
rung, against a direct solve at matched cost.

**Bottom line first, because I got this wrong once in the course of writing it: with a correctly
BOUNDED T(k), the direct solve wins outright -- `r = 0.999` in every shell in 171 s, against the
ladder's 285 s and two shells below 0.99. `LADDER_RESULTS.md`'s verdict stands.** An earlier
version of this section reported the opposite, and the difference was entirely a bug in my own
nuisance profiling. The route there is worth recording, because the bug is instructive and the
motivation for the retry was sound.

### Why it was worth retrying

The ladder was retired for costing 0.235x a direct solve while losing in every shell, with Gate
L3-physical failing on a 16-27% AMPLITUDE deficit inside `k_Nyq/4`. Sec 20 changed two inputs:

1. **The band slaving is right, now measured rather than argued.** Against real Quijote N-body,
   1% phase agreement holds to `0.24-0.27 k_Nyq` at every resolution 256-512 -- which IS
   `R_nyq = 4`, exactly what `ladder_schedule.kmax_for_ngrid` assumes.
2. **The failure mode was amplitude, and amplitude is what T(k) absorbs** -- sec 20 measured a
   degree-3 `T(k)` moving the 5% P-ratio reach from `k = 0.056` to `0.256` at RES=256.

So the retry keeps `R_nyq = 4` and gives each rung its own `T(k)`, profiled at rung entry.

### A hard constraint on the requested configuration

The request was `256 -> 320 -> 384 -> 512` on a 500 Mpc/h sub-box of the Gpc super-box. **That is
not realisable from Quijote ICs, for an information reason:** the super-box IC is 512^3 over
1000 Mpc/h, so `dx = 1.9531` Mpc/h, and a 500 Mpc/h sub-box inherits exactly **256** cells.
Modes above `k_Nyq(256, 500 Mpc) = 1.608 h/Mpc` are simply not in the data; a finer final rung
would be fitting its own noise there.

The headline experiment is therefore run at `128 -> 160 -> 192 -> 256`, which spans the SAME `dx`
range (3.906 -> 1.953 Mpc/h) that the requested ladder spans on the Gpc box, with entirely real
Quijote phases and a final rung exactly at the sub-box's information limit.

Two further obstacles met on the literal configuration, both worth recording:

* **Memory.** The 384 rung OOM'd at 36.79 GiB with the unrolled-plus-`jax.checkpoint` step loop.
  Sec 17's law (`~ base + 8.6 N_P`, scaled by `(384/512)^3`) predicts 36.5 GiB -- so this is the
  known behaviour, and the fix is the scan-BPTT path of sec 17, not wired into this script. At
  `N_P = 2/3/4` it fits (30.9 GiB peak).
* **Substep count.** A 500 Mpc/h box at RES=384 needs 12921 CFL substeps against 6460 for the
  same RES in a 1 Gpc/h box -- substeps scale as `1/dx`, so halving the box at fixed `RES`
  doubles them. The sub-box is not cheaper per mesh cell than the super-box; it is more expensive.

### The result, with T(k) bounded

`128 -> 160 -> 192 -> 256`, `N_P = 4/5/6/8`, `k_max = k_Nyq/4` per rung, budget 20 final-rung
gradient equivalents, identical mock and start.

| | rung iterations | modelled cost | wall | `r(k)`, 12 shells to `k_max = 0.402` |
|---|---|---|---|---|
| ladder | 88 @128, 24 @160, 8 @192, 2 @256 | 20.92 | 285 s | .975 .999 .999 .998 .999 .999 .999 .999 .999 **.946** .986 .989 |
| **direct** | 9 @256 | 20.00 | **171 s** | **.999 in all twelve** |

**The direct solve is better AND 1.67x faster.** It converges to `r = 0.999` across the whole
band in 9 iterations; the ladder spends most of its budget on coarse rungs, arrives at the final
rung with only 2 iterations left, and never fully converges there -- shells 1 and 10 land at
0.975 and 0.946.

### The bug, and why it produced a convincing wrong answer

Before the fix, `fit_T` profiled the per-shell target as `sqrt(P_data / P_model)` with no bound.
That quantity DIVERGES when the model has little power -- which is exactly the state at rung
entry, and for the direct arm that state is `s = 0` on the very first call. The direct arm was
therefore handed a wildly over-amplified nuisance at iteration zero and spent its whole budget
climbing out; the ladder was handed one too, but its coarse rungs had developed some power before
each prolongation, so it suffered less. The measured numbers were:

| | shell 2 | shell 4 | shell 6 | shell 11 | shell 12 | wall |
|---|---|---|---|---|---|---|
| ladder, unclamped T | .970 | .992 | .964 | .753 | .682 | 281 s |
| direct, unclamped T | .946 | .959 | .922 | .645 | .584 | 171 s |
| direct, unclamped T, wall-matched | .953 | .975 | .935 | .603 | .529 | 257 s |

which reads as a clean 7-of-12-shell ladder win that survives a wall-matched control -- and is
entirely an artifact. **Both arms were crippled; the ladder was crippled less.** Clamping the
profiling target to `[0.2, 5]` takes the direct arm from `.946/.959/.922` to `.999` everywhere.

Two lessons, the second more general than the first:

* **A profiled nuisance needs bounds for the same reason a fitted operator does.** This project's
  standing rule -- "a fitted operator must be constrained over the ENTIRE domain it will be
  evaluated on, accurately where required and merely BOUNDED everywhere else" -- was written
  about polynomial symbol fits. It applies verbatim to a ratio-estimated transfer function, and
  the unbounded direction here is not large-`k` extrapolation but small model power.
* **A control arm can be sabotaged by a shared component and still look like a fair control.**
  Both arms used the same `fit_T`, so the comparison felt controlled; but the bug's severity
  depended on the state each arm was in when it called it, which differed by construction. When
  an A/B shares a component, ask whether it is equally valid for both, not just identical.

### Scope

One seed, one sub-box, periodic (no open-boundary buffer, so the super-box tidal field is absent
-- identically in both arms), HEFT bias-weighted matter without the RSD/FoG layer, backtracking
steepest descent rather than L-BFGS, and a mock generated by the same forward model (so there is
no model error for the ladder's coarse rungs to be robust to -- a real-data test could plausibly
treat them differently). The negative result here is about this configuration; what it firmly
establishes is that the earlier POSITIVE result was not real.


---

## 22. The fundamental mode in chunked inference: structural, not under-converged

Sec 17.6's chunked MAP converges to `r = 0.9999` through the band but leaves the box fundamental
swinging between iterations (`r(k_F)` = 0.26 to 0.99). Two explanations with opposite
implications: the optimiser has not got there yet (a budget problem), or the chunked GRADIENT
carries no usable information about that mode (structural, and no amount of iterating fixes it).

`investigations/chunk_grad_lowk.py` separates them without any optimisation: compute the gradient
of the SAME loss at the SAME point two ways -- monolithically on the whole box, and assembled
from chunks -- and compare k-resolved.

### The measurement

Global `256^3` over 1 Gpc/h, eight 500 Mpc/h cores, gradient evaluated away from the truth.
`k_F(box) = 0.00628`, `k_F(core) = 0.01257`.

| k | buf=8 (562 Mpc patch) | buf=32 (750 Mpc) | buf=64 (1000 Mpc = whole box) |
|---|---|---|---|
| 0.00785 | `r=+0.314`, amp **3.41** | `r=+0.704`, amp **3.95** | `r=+0.9988`, amp 1.004 |
| 0.01181 | `r=+0.733`, amp **2.00** | `r=+0.579`, amp **2.46** | `r=+0.9986`, amp 1.009 |
| 0.01593 | `r=+0.849`, amp 1.18 | `r=+0.872`, amp 1.15 | `r=+1.0000`, amp 1.000 |
| 0.02901 | `r=+0.939` | `r=+0.945` | `r=+0.9999` |
| 0.03914 | `r=+0.971` | `r=+0.992` | `r=+0.9999` |
| >= 0.053 | `r>0.987` | `r>0.997` | `r=1.0000` |

(`amp` is `|g_chunk| / |g_mono|` per shell.) Three things follow.

**1. The assembly machinery is correct.** At `buf=64` the patch is `256^3` over 1000 Mpc -- the
whole box -- and the chunked gradient reproduces the monolithic one to `r = 0.9986-1.0000` with
unit amplitude. That is the control this experiment needed: whatever goes wrong at smaller
buffers is physics, not a bug in the extraction, the VJP, or the scatter-back.

**2. It is structural, not a budget problem.** At the production buffer the gradient's
correlation with the truth collapses to `0.31-0.70` for modes longer than a core. An optimiser
fed a direction that is only 30-70% correlated with the true gradient does not converge that
mode no matter how long it runs -- which is exactly the swinging behaviour sec 17.6 observed.

**3. The threshold is about 3x the CORE fundamental, not the box fundamental.** Everything above
`k ~ 0.04` (`~3 k_F(core)`) is reproduced to `r > 0.97`, and above `k ~ 0.05` to better than
`0.99`. So the chunked gradient is quantitatively trustworthy over the large majority of the band
and untrustworthy only on the handful of shells below a few times `2 pi / L_core`.

### Two mechanisms, and one prediction of mine that was wrong

I expected the low-k gradient to be SUPPRESSED: a periodic patch cannot represent a mode longer
than itself (such a mode is a near-linear ramp inside the patch, and a periodic box has no ramp),
so the patch should be blind to it. The blindness is real -- that is the lost correlation -- but
the amplitude goes the OTHER way: the chunked gradient is **2 to 4 times too LARGE** at those
shells, not too small.

The second mechanism explains it. Buffer regions OVERLAP between neighbouring cores, and the
assembly adds every chunk's full patch gradient (core and buffer alike) into the global array.
That is the correct decomposition -- each chunk's core model genuinely depends on its buffer's
`delta_L` -- but at wavelengths longer than a core, several chunks respond coherently to the same
mode and their contributions add rather than cancel. The result is a direction that is both
mis-aimed and over-amplified, which is the worst combination for a line search: it takes large
steps in a partly-wrong direction. That is the mechanism behind the oscillation.

**More buffer does not fix it, and not even monotonically.** From `buf=8` to `buf=32` the first
shell improves (`0.314 -> 0.704`) while the second gets WORSE (`0.733 -> 0.579`), and the
amplitude error grows in both (3.41 -> 3.95, 2.00 -> 2.46) -- consistent with a bigger buffer
enlarging the overlap region and so the over-counting, while only slowly extending the longest
wavelength a patch can represent. Only `buf=64`, where the patch stops being a sub-box at all,
is clean. **Buffer width is the wrong knob for this problem.**

### Cold start

The chunked run in sec 17.6 already IS a cold start -- it begins at `s = 0`, with `r = 0` at
every scale -- and it recovers `r = 0.9999` through the band in 16 iterations. So cold-starting is
not a problem for the modes whose gradient is accurate, which is the answer to "what happens when
we cold-start in this chunked config": it works, everywhere the gradient works, and fails exactly
and only where the gradient is structurally wrong. The two findings are the same finding.

### Can we recover large-scale modes between chunks?

**Not with periodic patches -- no.** The information is not in the chunked gradient, widening
the buffer does not put it there, and the failure is at the handful of shells below
`~3 k_F(core)`. Three routes exist, in the order this project's own evidence ranks them:

1. **Open boundaries with 2LPT ghosts** (`hyppm.chunked.run_chunk`), which is what this whole
   architecture built for exactly this reason. A patch with open BCs is not blind to a ramp, so
   the primary mechanism goes away. This is the one to do, and it is the top open item in
   `SUMMARY.md` 17.9.
2. **A separate-universe / coarse global channel**: solve the super-chunk modes once on a cheap
   coarse mesh covering the whole box and hold them fixed while the chunks fit the rest. The band
   split is already the project's standard construction for "exact on a small replicated coarse
   mesh, local for the rest".
3. **Deduplicate the buffer contribution** -- weight overlapping buffer cells by their multiplicity
   when scattering back. That directly targets the over-amplification, which is the half of the
   problem making the line search unstable, but it does NOT restore the missing correlation. It
   would make the failure quiet rather than oscillatory, which is arguably worse.

Note that (1) and (2) address different halves: (1) restores the patch's sensitivity, (2) sidesteps
it by solving those modes elsewhere. On its own, (3) is cosmetic.

### The animation, and the house style

`chunk_infer_render.py` is now written in this project's settled figure style and that is the
default: 2x2 with density slices on top and statistics below, panel edges made co-linear by
inch-based `add_axes` placement (`tight_layout` will not do this once the top panels are square
images), `Delta T / T` on a symmetric +-50% scale rather than a raw power ratio, log-k, a dotted
marker at the band edge, no colorbar, PhysRevD serif with inward ticks, and faded history traces
so convergence is legible within a single frame. The chunk cores are drawn on the slices, which
is what makes the seam behaviour visible by eye.

`results/chunk_infer_convergence.{gif,mp4}`, 16 frames.


---

## 23. The eta(k) gate, run for the first time

`PHASE_INFERENCE.md` sec 1.3 makes `eta(k) = r(k)/r_W(k)` the headline gate and sec 8 states the
rule outright: **"Never report a reconstruction without `eta(k)`. Absolute `r` is
uninterpretable."** Secs 15 and 17.6 of this document reported `r = 0.82` and `r = 0.9999`
without it. That was a rule violation, and this section fixes it.

The point of the gate is that absolute `r` cannot separate two completely different situations:
a pipeline with a defect, and a pipeline doing everything possible with data that does not
contain the mode. `r_W` is what the best possible estimator could achieve on this data, so
`eta` attributes the shortfall.

### Construction

    r_W(k) = sqrt( P_sig / (P_sig + P_n) ),    P_sig = |<m, delta_L>|^2 / P_L

with `m` the NOISELESS model at the truth and `P_n` the noise realisation's power, both known
exactly in a mock. One choice worth flagging: `P_sig` uses the part of the model's power that is
LINEARLY recoverable from `delta_L`, not the model's total power. Total power would credit the
bound with nonlinear mode-coupling no estimator can invert back to `delta_L`, inflating `r_W`
and so understating `eta`. The conservative direction for a gate is the honest one.

### Result: the gate FAILS, and says exactly where and why

Chunked MAP, global `256^3` over 1 Gpc/h, eight 500 Mpc/h cores, 16 iterations.

| k | `r_W` | `r` (final) | **`eta`** |
|---|---|---|---|
| 0.0144 | 1.0000 | 0.736 | **0.7361** |
| 0.0306 | 1.0000 | 1.000 | 1.0000 |
| 0.0469 -- 0.1280 | 1.0000 | 0.9999-1.0000 | **1.0000** |
| 0.1443 -- 0.1929 | 0.9999-0.9998 | 0.9994-0.9998 | 0.9996-0.9999 |

    GATE eta(k) >= 0.90 for k < 0.3 :  min = 0.7361   FAIL

**Two readings, and the gate is what separates them.**

1. **Everywhere above the lowest shell, `eta = 1.0000`. The pipeline is AT the Wiener bound.**
   This is the interpretation absolute `r` could not supply: `r = 0.9999` is not merely "good",
   it is optimal -- there is nothing left on the table at those scales, and no amount of further
   iteration or a better optimiser can improve it. Sec 17.6's headline number is now interpreted
   rather than just reported.
2. **The lowest shell fails, and the failure is unambiguously the PIPELINE.** `r_W = 1.0000`
   there: the data contains that mode essentially perfectly. A shortfall to `eta = 0.74` is
   therefore a defect, not an information limit. That is the discrimination this gate exists for,
   and it reaches sec 22's conclusion by a completely independent route -- sec 22 got there by
   comparing chunked and monolithic GRADIENTS, this gets there from the reconstruction alone.

The final value also understates the problem, because that shell oscillates rather than
converging. Across iterations `eta(k=0.0144)` runs `+1.00, +0.97, +0.89, +0.45, +0.83, +0.74`,
dipping to `-0.92` and `-0.53` at intermediate iterations -- the signature of the mis-aimed,
over-amplified gradient sec 22 measured, seen now in the reconstruction itself.

### The important caveat: this is an easy noise regime

`r_W = 1.0000` across the whole band because the mock carries only 10% Gaussian noise and **no
shot noise**. `PHASE_INFERENCE.md` sec 1.3's own table for a realistic sample gives
`r_W ~ 0.78` at `k = 0.14` and `~0.58` at `k = 0.27`. So:

* as a test of the PIPELINE this regime is strong -- with the bound at 1, any shortfall is
  attributable and nothing hides behind a low ceiling;
* as a statement about performance on real data it says nothing, because the hard part of a
  realistic reconstruction is exactly the part where `r_W` is far below 1.

**The next measurement is `PHASE_INFERENCE.md`'s P3.2: add Poisson noise at `n_bar = 1.5e-4`,
re-infer, and score `eta` against the resulting `r_W`.** That is the same machinery with a
different mock and it is now wired in, so it is cheap. Until it runs, "the pipeline is at the
Wiener bound" is established only where the bound is nearly unity.

### Standing rule, now enforced in code

`chunk_infer_parallel.py` computes `r_W` once from the mock and records `eta(k)` at every
iteration, prints the gate verdict at the end, and saves the final 3-D `delta_L` so `eta` can be
recomputed post hoc. No reconstruction from this script can now be reported without it.
