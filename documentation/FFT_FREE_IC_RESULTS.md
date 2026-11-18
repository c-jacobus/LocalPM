# FFT_FREE_IC_RESULTS.md

Results for `FFT_FREE_IC_LPT.md` (the plan). That file holds the pre-registered predictions and
is not edited; this one records what was built, what each gate measured, and every deviation from
the plan, with the reason. Machine-readable ledger: `results/ic_gates.json` (one entry per gate,
written by `hyppm/ic/ledger.py`). The plan's `src/ic/` lives at `hyppm/ic/` (this repo has no
`src/`; `hyppm` is the installed package), and its `tests/gates/g*.py` are at that path. The plan's
"append to NOTES.md" is this file, following the repo's `*_RESULTS.md` convention.

Conventions for every number: fine cell `h = 1000/512 = 1.953 Mpc/h` (the project default,
not the plan's `dx_hi = 2`), `k_Nyq = 1.608 h/Mpc`, Quijote cosmology, Eisenstein-Hu linear
`P(k)` at `a = 1` tabulated from DISCO-DJ (`hyppm/ic/pk_quijote_eh_a1.npy`). White noise `eps` is
unit variance per cell, so the operator symbols target `T_delta = sqrt(P/h^3)`,
`T_phi = T_delta/k^2` (`E|delta_hat|^2 = P N^2/V`, the project's verified rfft convention).
Sign convention `grad^2 phi = delta`, `Psi = -grad phi`, so `Psi_i = +sum_m c^p_m (DoG_i * eps)`.

---

## Status at a glance (read this first)

**2026-11-16: new runs use the CAMB spectrum with a THREE-level IC** (`HYPPM_PHYSICS=diffpm`, `HYPPM_IC_LEVELS=auto`): the fine and coarse
levels described in this file are now fitted to the broadband spectrum by `hyppm/ic/fits_build.py` (any grid spacing), and the BAO
oscillation is carried by a third level (`hyppm/ic/baolevel.py`). Everything below about the two-level operator's structure still
holds for those two levels. Design, formats and gates: `DIFFPM_DESIGN.md` sec 6.

**2026-11-15: the fine synthesis runs in its CASCADE form by default** (`IC_CASCADE=1`, `hyppm/ic/sepconv_cascade.py`; the same fitted operator,
~half the passes, every pass valid inside the halo). G6 / G7 / G8 / G10 / G11 arm d were re-run on it and pass (ledger entries `*_cascade`);
`IC_CASCADE=0` is the original pass list this file describes. Numbers and the pinning rule: CODE_AUDIT_2026-11-02.md, addendum 2026-11-15 (b).

**The FFT-free IC path works end to end, but not as the plan specified it.** The linear synthesis
(fine separable Gaussians per chunk + a global coarse level) reproduces the exact target to
`|dP| <= 4.7e-4` and `1-r <= 3.6e-5` over `k_F .. 0.65 k_Nyq` (G6), in float32 and float64. It is
exactly translation-invariant under re-chunking (G7), has an exact adjoint (G8), and evolves to
the same z = 0.5 density as spectral ICs to `1.5e-4` in P and `8e-6` in `1-r` (G11 arm d). The
FFT-free 2LPT branch, required because G0 failed, captures 99.9% of the 2LPT correction after
evolution (G10 dynamics, arm e).

Registered predictions:

| | prediction | outcome |
|---|---|---|
| P1 | 1LPT + BullFrog suffices | **refuted** (G0): persistent 1-3% small-scale power deficit; 2LPT built (G10) |
| P2 | separable-Gaussian isotropy `< 3e-4` at half Nyquist | **refuted as written** (1.2e-2, the kill line); **holds with band-optimised stencils** (9.9e-5) |
| P3 | `M <= 12` for 1e-3 at k_s = 0.15 | confirmed (M = 9), but only up to 0.65 k_Nyq, not k_Nyq |
| P4 | `sigma_max ~ 1/k_s`; 4 sigma buffer `< 1e-3` | confirmed (1.18/k_s; 2.6e-5 / 2.7e-4) |
| P5 | short buffer gives a low-k EXCESS | **refuted in sign**: a low-k deficit. Translation invariance breaks only for zero-fill |
| P6 | Haar fails, Daub4/coiflet pass | confirmed |
| P7 | all coefficients positive | holds for the fits used; the unconstrained optimum is signed and cancelling |
| P8 | BAO needs `<= 2` complex pole pairs | **refuted**: 4 pairs, all indefinite; multigrid diverges on them |
| P9 | 50-100 ms per chunk | **missed**: 383 ms per 1 Gpc/h chunk (A100, f32), coarse level 1.08 s / Gpc^3 |

Design changes forced by measurement, each documented in its gate section below:
1. **Band-optimised 1D stencils.** Minimax-fitted to the exact Gaussian and DoG on the band.
   Without them the separable construction is not isotropic (G2).
2. **The fine fit ends at 0.65 k_Nyq.** A positive Gaussian sum cannot follow `sqrt(P)` to
   Nyquist (G1).
3. **A tolerance-profile fine fit.** It keeps `|T - R|/T` small below the coarse Nyquist, because
   the coarse path is not exact up to its own Nyquist (the handoff band).
4. **The coarse operator is not the plan's rational + complex-pole multigrid.** It is 20 definite
   real-pole multigrid solves on an isotropic wide Laplacian, plus a compact 51^3 tabulated radial
   kernel carrying BAO. Both are fitted jointly on the exact discrete symbols over the whole coarse
   Brillouin zone, with a ridge to keep float32 safe (G5).
5. **The 2LPT tidal tensor comes from a band-optimised derivative** of the synthesised Psi, not
   from second-derivative-of-Gaussian kernels (G10).
6. **Pre-warping to the PM stencils is rejected** (G11). It deletes real linear power; it does
   not remove a transient.

Open:
* cost (P9, and the coarse level's cost share);
* the 2LPT call at 512^3 float64 needs one 26.6 GiB allocation and must be chunked for
  production;
* multi-GPU scaling of the coarse level;
* a non-periodic (survey) coarse level with boundary conditions;
* Jenkins' analytic 2LPT test (H9);
* G0/G11 with the hyperbolic `run_no_split` rather than its elliptic limit;
* one realisation throughout.

---

## G1 -- fit and transition sweep (`tests/gates/g1.py`, `hyppm/ic/gauss_fit.py`)

**Method.** Each basis function is the exact discrete symbol of the separable truncated stencil
that is applied, as the plan says, evaluated in 3D on a Fibonacci sphere of directions and
averaged; a minimax LP (HiGHS) fits `R` to the target on a geometric `sigma` grid (ratio
`2^(1/4)`), then greedy backward elimination finds the smallest `M` that still meets `1e-3`. This
is a discrete stand-in for Beylkin-Monzon (optimal exponents on a dense grid rather than
continuously optimised), which is enough to answer P3/P4/P7.

**Two things the plan's band cannot do, measured before the sweep:**

1. **No positive Gaussian sum reaches the fine Nyquist.** The log-slope of a positive sum is a
   weighted mean of its members' slopes `-k^2 sigma_m^2`, so it cannot be shallower than
   `-pi^2 (sigma_min/h)^2` at `k_Nyq` (`-3.55` at `0.6h`), while `sqrt(P)` has slope `~ -1.3`
   there. Measured: the as-written fit (sampled stencils, `sigma_min = 0.6h`, band to `k_Nyq`) has
   `11%` error for `T_delta` and `8.8%` for `T_phi`, at every `k_s`. Signed coefficients can
   flatten the slope, but only by cancellation (`sum|c|/max|R|` up to `2.6e4`) and with 3D errors of
   order unity. **The fit band's upper edge is set at `k_hi = 0.65 k_Nyq = 1.045 h/Mpc`.** Above it
   the fine field has a deficit, not an error in the band. For a forward model at `dx = 1.953`,
   which is validated to `k <= 0.3-0.6`, that is a harmless high-k deficit. But it is a real change
   from the plan's "`[k_Nyq,c, k_Nyq,f]`".
2. **BAO makes the band below `~0.4 h/Mpc` unfittable to `1e-3`.** At `k_s = 0.10`
   (`k_lo = 0.30`) the best positive fit is `2.3e-3` (`M = 32` and still failing). This is the
   plan's own reason for putting BAO on the coarse level, now measured.

**The sweep** (band `[3 k_s, 0.65 k_Nyq]`, positive coefficients, band-optimised stencils below
`1.2h` (see G2), truncation `5 sigma`; buffer `= 5 sigma_max + 25`; cost `= passes x 2 x 4 B x
cells / 2.5 TB/s`):

| `k_s` | `M_delta` | `M_phi` | err | `sigma_max` | `sigma_max k_s` | total buffer | vol factor | cells | passes | est. ms/chunk |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.10 | 17 | 15 | **2.3e-3 (fails)** | 13.3 | 1.33 | 91 | 1.65 | 606^3 | 171 | 122 |
| **0.15** | **4** | **5** | 7.3e-4 | 7.9 | 1.18 | 64 | 1.44 | 578^3 | 52 | 32 |
| 0.20 | 3 | 4 | 4.5e-4 | 5.5 | 1.10 | 53 | 1.35 | 566^3 | 41 | 24 |
| 0.30 | 2 | 3 | 2.7e-4 | 3.9 | 1.18 | 45 | 1.29 | 558^3 | 30 | 17 |

`dx_lo` and the coarse pole count are not filled here. `dx_lo` is set by G4's measured filter
accuracy, not by `pi/(3 k_s)` (see "Open design issue" below), and the pole count comes from G5.

* **P3 (`M <= 12` at `k_s = 0.15`): confirmed on the reduced band.** `M = 4 + 5 = 9` distinct
  Gaussians at `7.3e-4`. On the plan's band to `k_Nyq` it is not achievable at any `M` (item 1).
* **P4 (`sigma_max` within 30% of `1/k_s`): confirmed.** `1.10-1.33 / k_s` (`1.18` at 0.15).
* **P7 (all coefficients positive): confirmed in the sense that matters.** Positive-coefficient
  fits meet `1e-3` at every `k_s >= 0.15`, so conditioning is a non-issue (cancellation measure
  `= 1`). The *unconstrained* minimax optimum is signed at every `k_s` (cancel `5-7000`), buying
  errors of `7e-5-2e-4` instead of `3-7e-4`. **Use the positive fits.** The extra digit is not
  worth the cancellation, and a signed fit has order-unity angular error (item 1).
* `delta` and `phi` currently pick different `sigma_min` (`0.4h` / `0.6h`), so the grids do not
  overlap and `M_union = 9` with 52 passes rather than a shared-grid ~40. A joint prune on one
  shared grid is an easy cost optimisation, not yet done.

## G2 -- isotropy (`tests/gates/g2.py`)

**Control first.** The 7-point Laplacian on `T_phi` gives an angular spread of `0.273` at half
Nyquist (`0.316` for a pure `k^-3.5`). That reproduces the plan's 27% (sec 0.2), so the harness
measures what it claims.

**The plan's aliasing threshold is wrong by a square.** Section 1 states the sampled-Gaussian
aliasing correction as `exp(-2 pi^2 (sigma/h)^2)`, `1e-3` at `sigma/h = 0.6`. That is the first
alias image relative to the symbol's **DC** value. Isotropy needs it relative to the symbol **at
`k`**. At half Nyquist the ratio is `exp(-pi^2 (sigma/h)^2)`, i.e. `2.9e-2` at `0.6h`.
Measured 1D symbol errors up to `k_Nyq/2`: `2.7e-2 / 7.8e-3 / 1.8e-3 / 5.5e-5` at
`sigma = 0.6 / 0.7 / 0.8 / 1.0 h`. `1e-4` needs `sigma >= 1.0h`, and no positive sum with
`sigma_min >= 1.0h` fits `T_delta` past `~0.3 k_Nyq` (G1 item 1). **So the doc's construction as
written cannot be both accurate and isotropic.**

**Fix: band-optimised 1D stencils** (`gauss_fit.gauss_stencil/dog_stencil(kband=...)`). For
`sigma < 1.2h`, the `2J+1` taps (`J = max(ceil(trunc sigma/h), 6)`) are minimax-fitted so that the
discrete 1D symbol equals `exp(-k^2 sigma^2/2)` (DoG: `k exp(...)`) for `|k| <= k_band`, with unit
DC gain. The 3D product is then isotropic to the 1D error for `|k_i| <= k_band`. It is still
separable, still exactly local, still linear with a flip-transpose adjoint, and it has no lattice
Laplacian anywhere. This is within the plan's rules: its kill-branch fallback is "explicit
isotropy-optimised stencils", and this is the separable form of that. Measured 1D error (relative,
where the reference exceeds 1% of peak) is `<= 1.1e-5` for G and `<= 8.5e-5` for DoG over
`k <= k_band`. The plan's G2 per-basis target (`< 1e-4`) passes for every basis function the
production fit uses.

Angular spread of `R/T` over 2000 directions (fits at `k_s = 0.15`):

| arm | `k = 0.25 k_Nyq` | `0.5` | `0.75` | `1.0` |
|---|---|---|---|---|
| 7-point Laplacian control, `T_phi` | 0.056 | **0.273** | 0.869 | 2.61 |
| sampled (as written), `delta` | 3.2e-4 | **1.2e-2** | 0.10 | 0.47 |
| sampled (as written), `phi` | 6.0e-4 | 9.1e-3 | 0.12 | 0.79 |
| **band-optimised, `delta`** | 6.4e-6 | **1.4e-5** | 1.6e-3 | 0.16 |
| **band-optimised, `phi`** | 9.6e-6 | **9.9e-5** | 1.4e-2 | 0.77 |

(`0.75` and `1.0 k_Nyq` lie beyond `k_band = 0.65 k_Nyq`, outside every fit band, and are
reported only for completeness.) Transverse (curl) part of the DoG displacement, `|Psi_perp| /
|Psi_par|`: `3.1e-6 / 3.6e-5` at `0.25 / 0.5 k_Nyq` (band-optimised), against `1.1e-4 / 3.6e-3`
(sampled).

* **P2 (spread `< 3e-4` at half Nyquist; kill if `> 1e-2`):** as written, **killed** (`1.2e-2`,
  `delta`). With band-optimised stencils, **passes** (`9.9e-5`), a factor `2760` below the
  Laplacian control. The separable-Gaussian isotropy claim survives, but only with the stencil
  refinement. The truncation matters too: at `4 sigma`, `phi` read `1.5e-4` at `k_Nyq/4`, against
  `1.7e-5` at `5 sigma`. That is why production uses `5 sigma`.

## G0 — Is 2LPT needed at all? FAILS. P1 is not confirmed.

Script: `tests/gates/g0.py` (subcommands `prep`, `run`, `analyze`, `analyze_vs`, `report`).
Gate JSON: `results/ic_gates/g0.json`. Bulk outputs (displacements, per-bin spectra):
`$SCRATCH/hyppm_runs/ic_gates/g0/`.

**Setup.** Periodic box, `L = 1000 Mpc/h`, `512^3` particles, force mesh `res_pm = 512`,
float64. The phases are the **real Quijote fiducial realisation 0** (`gp_grid_512.npy`, with
`delta_L = -div Psi` at its true amplitude). Calibration printed before any run: linear
`sigma_8 = 0.8336` against `0.834` (ratio 0.9995). `psi_1` and `psi_2_ex` come from
`local_2lpt.fft_2lpt(delta_L)`, the dealiased path that matches `dj.with_lpt(exact_growth=True)`.
All arms share `psi_1`. The ZA arm sets `grad_inv_mu2 = 0` in `driver.initial_state`, so
`x0 = q + D psi_1` and `pi0 = psi_1`, which is the consistent ZA state.

The force is the **elliptic limit of the production force**: an FFT solve with `lambda_disc`
and `D1_symbol`, CIC deposit and gather. This is Gate E4's matched-operator reference. A 100-step
REF cannot use the hyperbolic solver, because that solver degrades at `N_P ~ 100`. Steps go
through `bullfrog.resolve` + `run_steps`. The output is at `z = 0.5`. Absolute check on REF:
`sigma(delta) = 2.06`, skewness `+23.3`, `max delta = 440`.

The collapse basis is built from the ten HS operators `O_4..O_13`:
- barrier `sc`
- centroid `raw`
- peak weight `hessian`
- TSC deposit on the 512 mesh

The weights depend only on `delta_L`, so they are the same for every arm. Arms differ only
through the positions `q + Psi_arm`. The bins are shell-aggregated before ratioing,
`dk = 2 k_F`. Momentum at step 0 is `|<A>|/rms(A) ~ 1e-18` in every run.

**REF convergence.** Against REF100:
- REF50: `max|dP| = 1.1e-3`, `1-r = 2.8e-6` (k<0.7); median `|dPsi| = 0.004` Mpc/h.
- REF200: `max|dP| = 3.0e-4`, `1-r = 2.1e-7`.

REF is converged well below every effect below.

**Registered criterion.** Per `(a_init, N_step)` cell, every field of all three families must
satisfy `|P_A/P_REF-1| < 5e-3`, `1-r_A < 1e-4`, and each A error `< 1.2x` the same B error.
**Result: FAIL in all 9 cells, in both the registered k<0.7 band and k<=0.3.**

| a_init | N | density `max|P-1|` A / B (k<0.7) | density `max(1-r)` A / B (k<0.7) | median `|dPsi|` A / B [Mpc/h] | rel-criterion fails (k<0.7 / k<=0.3) |
|---|---|---|---|---|---|
| 0.02 | 4 | 0.008 / 0.028 | 9.5e-3 / 8.3e-3 | 0.199 / 0.197 | 0 / 0 |
| 0.02 | 6 | 0.011 / 0.022 | 3.7e-3 / 3.0e-3 | 0.124 / 0.122 | 2 / 3 |
| 0.02 | 10 | 0.017 / 0.014 | 1.3e-3 / 8.3e-4 | 0.070 / 0.065 | 4 / 4 |
| 0.05 | 4 | 0.012 / 0.088 | 2.0e-2 / 1.6e-2 | 0.348 / 0.343 | 1 / 2 |
| 0.05 | 6 | 0.009 / 0.082 | 1.6e-2 / 1.3e-2 | 0.317 / 0.312 | 1 / 3 |
| 0.05 | 10 | 0.006 / 0.076 | 1.3e-2 / 1.1e-2 | 0.298 / 0.293 | 2 / 3 |
| 0.10 | 4 | 0.013 / 0.146 | 3.2e-2 / 2.3e-2 | 0.512 / 0.498 | 2 / 4 |
| 0.10 | 6 | 0.011 / 0.141 | 3.1e-2 / 2.2e-2 | 0.505 / 0.491 | 2 / 4 |
| 0.10 | 10 | 0.011 / 0.138 | 3.0e-2 / 2.1e-2 | 0.500 / 0.486 | 2 / 4 |

**The registered gate cannot separate the two arms, and should be read with that in mind.** The
absolute thresholds are failed by the **2LPT arm B too, in every cell**. At `N <= 10` the gap to
REF is dominated by two things that have nothing to do with IC order:
1. **BullFrog step error.** At `a_init = 0.02`, B at N=10 reads `1-r = 8.3e-4`.
2. **The start epoch itself under discrete-operator PM growth.** 2LPT at `a_init = 0.05` run
   for 100 steps is still `0.28 Mpc/h` (median) from REF. Its density is `+7%` in power at
   k = 0.69, and `div Psi` is `+32%`. A later start skips the early PM evolution, whose finite
   difference operators under-grow near Nyquist.

The relative clause does fail in most cells, and always on `1-r`. There A is worse than B by
1.2-2.4x, and worst on the collapse operators. On `P`, A is often *closer* to REF than B, because
the ZA deficit partly cancels the late-start excess. That agreement is accidental, not evidence
of accuracy.

**Diagnostic that answers the question: A against B on the SAME schedule.** Step error cancels
in this comparison, leaving only the IC-order effect.
- **It does not heal with more steps.** At `a_init = 0.02`, median `|dPsi|` reads
  0.030 / 0.029 / 0.027 / 0.0245 Mpc/h at N = 4 / 6 / 10 / 100. A 100-step ZA run started at
  0.02, compared with REF, gives the same 0.0245. BullFrog propagates the missing `D_2 Psi^(2)`
  as a persistent error, as P1's own caveat anticipated.
- **In the converged (N=100, a=0.02) ZA run, A is short of power, and the deficit grows with k.**

  | field | `P_A/P_REF - 1` at k = 0.1 / 0.3 / 0.69 | `1-r` at k = 0.3 / 0.69 |
  |---|---|---|
  | density | -0.22% / -1.2% / -2.7% | 4e-5 / 1.6e-4 |
  | div Psi | -0.24% / -0.7% / -1.1% | 5e-5 / 1.8e-4 |
  | collapse operators | down to -1.9% (`O_13`) | up to 3.7e-4 (`O_13`, k = 0.69) |

- **It scales with `a_init`.** Median `|dPsi|` for A against B at N = 10 is
  0.014 / 0.027 / 0.067 / 0.137 Mpc/h at `a_init` = 0.01 / 0.02 / 0.05 / 0.10. The density
  deficit at k = 0.3 is -0.73% / -1.3% / -2.8% / -4.9% for the first three and the k<=0.3 maximum
  at 0.10. Even at `a_init = 0.01` (z = 99), it is `-0.73%` at k = 0.3 and `-1.65%` at k = 0.68.
  That is above the 0.5% bar. The `1-r` bar is met at k<=0.3 (1.5e-5) and at k<0.7 (6e-5 for
  density; 1.4e-4 for `O_13`).

**Verdict.** P1 is **not confirmed**. At the registered tolerances, ZA plus BullFrog is not
sufficient for `a_init <= 0.05`:
- The ZA-only error is persistent and step-independent.
- At `a_init = 0.02` it is 1-3% in small-scale power, and 2e-4 to 4e-4 in `1-r` on the collapse
  basis near k = 0.7.

It is below 0.5% only for k <~ 0.15 at `a_init = 0.02`. The 2LPT branch (G10 / sec 5) is
therefore needed. The alternative is to accept a percent-level high-k deficit, or to start at
`a_init << 0.01`, which is untested here.

Separately, the registered criterion needs a redesign before it can be meaningful. Its absolute
part is unreachable for 2LPT itself at `N <= 10`. It also conflates IC order with start-epoch and
step-count effects. The A-vs-B-same-schedule diagnostic is the clean measurement.

**Caveats.**
- One realisation, one box, `z = 0.5`.
- The force is the matched elliptic limit, not the hyperbolic `run_no_split`. This should not
  matter for an IC-order question, but it was not checked.
- The collapse basis uses the HS production weights, which are built from Quijote z=0 conventions
  (`S_l` from the res-128 S0 table, `sigma_B` from the res-512 C1 fit). They are evaluated here on
  z = 0.5 positions. The weights are identical across arms, so the basis tests displacement
  differences weighted toward proto-halo regions.
- No CIC or TSC deconvolution. The window cancels in the ratios.
- "k<=0.3" means bins whose upper edge is <= 0.3.

## The handoff band -- found in G1, resolved by a tolerance-profile fit (`tests/gates/g1_profile.py`)

The plan (sec 2.1) says the fine fit need only be accurate above `k_Nyq,coarse = 3 k_s`, because
"below the coarse Nyquist `T - R` corrects `R` exactly". That holds only where the coarse path's
transfer `H(k)` (restriction, coarse operator, prolongation) is itself exact. A real filter bank is
flat only up to a fraction of the coarse Nyquist, and it attenuates and aliases above that. The
correct requirement is pointwise: `|1 - H(k)| |T - R|/T <= tol` for every k, plus the coarse
images weighted by `|T - R|`.

Measured with the plan's fit (k_s = 0.15, tight only above 0.45): `(T - R)/T` is still
`0.31 / 0.11 / 0.07` for `phi` at `k = 0.15 / 0.25 / 0.35`. So at F = 4 the coarse path must be
exact nearly to its own Nyquist (0.40), and it is not. G4 below measures the resulting failure
(`|dP|` up to `8e-3` at F = 4, even with coif3).

**Fix: a tolerance profile in the fine fit.** Hold R to `tol` above `k_tight = 0.45`, and to
`tol / w_low` down to `k_a = 0.25`, with positive coefficients and a weighted minimax LP. A smooth
Gaussian sum cannot follow BAO below ~0.4 (G1 item 2), so the loose band stops at the BAO floor,
a few `1e-3`. The coarse level then carries O(1) only below `k_a`, where its transfer is accurate.
Production fit, ledger key `G1_profile` (`k_a = 0.25`, `w_low = 0.1`, prune tolerance `5e-4`):

| | M | err, `k >= 0.45` | err, `[0.25, 0.45]` | `sigma_max` |
|---|---|---|---|---|
| `delta` | 6 | 4.1e-4 | 4.1e-3 | 8.8 |
| `phi` | 8 | 3.6e-4 | 3.6e-3 | 11.1 |

Union 14 Gaussians, 82 passes, kernel reach 29 fine cells (57 Mpc/h at `trunc = 5`). The plan's
fit (`G1`, k_s = 0.15, 9 Gaussians, 52 passes, 21 cells) is kept in the ledger for comparison. It
works at F = 2 but not at F = 4.

## G3 -- buffer (`tests/gates/g3.py`), 256^3 box tiled by 2^3 chunks

The fine operator is fixed (the G1 k_s = 0.15 fit, trunc 5, `sigma_max = 7.9`, reach 21 cells).
Each chunk sees noise on its core plus b cells, with b = f sigma_max. Two ways to treat the missing
exterior:
* **"zero-fill"**: full stencils, with zeros beyond the buffer. This is position-dependent.
* **"cut"**: every 1D stencil cut to `|j| <= b`. This is exactly a global operator, so it is
  translation-invariant by construction.

Core error is relative rms vs the untruncated periodic synthesis:

| f | b (Mpc/h) | `Psi` err, zero-fill | `Psi` err, cut | lowest-k `Psi` P ratio, zero / cut | half-chunk-shift difference (zero-fill) |
|---|---|---|---|---|---|
| 2 | 15.6 | 1.1e-2 | 1.0e-1 | 0.991 / **0.593** | 1.6e-2 (power/P 2e-2 at lowest k) |
| 3 | 23.4 | 8.6e-4 | 8.8e-3 | 0.998 / 0.957 | 1.2e-3 |
| **4** | 31.2 | **2.6e-5** | **2.7e-4** | 1.0000 / 0.9986 | 3.6e-5 |
| 5 | 39.1 | 2.6e-7 | 2.9e-6 | 1.0000 / 1.0000 | 3.6e-7 |
| 6 | 46.9 | 0 | 0 | exact | 0 |

(`delta` uses only `sigma <= 4.4`, so it is exact from f = 3.)

* **P4 (4 sigma_max buffer gives `< 1e-3` core error): confirmed**, for both treatments.
* **P5 (a buffer below `3 sigma_max` gives a spurious low-k EXCESS and broken translation
  invariance): half right.** The failure is a low-k **deficit**, not an excess: `-0.9%` with
  zero-fill and `-41%` with cut stencils. Both treatments remove positive kernel tail, so less DC
  gain survives. Translation invariance breaks with zero-fill, where the shift difference
  concentrates at the lowest k, as the plan expected. With cut stencils it stays exact.
* Production uses the operator's full reach as the halo (5 sigma), so chunked = global to
  roundoff (G7).

## G4 -- restriction (`tests/gates/g4.py`), 256^3

The passband `|S_hat|^2` of the L-level cascade, over `k < k_Nyq,c/4` and `/2`:

| filter | `1 - S^2` max, `< kNc/4` | `< kNc/2` | angular spread at `kNc/2` |
|---|---|---|---|
| haar | 4.7e-2 | 1.8e-1 | 2.4e-3 |
| db2 | 4.5e-3 | 6.2e-2 | 3.9e-2 |
| db4 | 6.7e-5 | 1.1e-2 | 1.1e-2 |
| coif3 | 8.9e-7 | 1.9e-3 | 1.9e-3 |

The real test is the two-level field against the global target on the same noise, with the coarse
operator applied exactly (a test-only FFT stand-in, so only restriction and prolongation are under
test). Worst `|dP|` / worst `1-r` over all shells, for delta and Psi:

| fit | F | haar | db2 | db4 | coif3 |
|---|---|---|---|---|---|
| G1 (plan) | 2 | 5.7e-3 / 1.9e-3 | 4.8e-4 / 6.8e-5 | 2.5e-4 / 2.4e-6 | **2.3e-4 / 1.6e-7** |
| G1 (plan) | 4 | 3.3e-1 / 1.3e-1 | 2.5e-2 / 8.3e-3 | 1.4e-2 / 9.8e-4 | 7.9e-3 / 4.6e-4 |
| G1_profile | 2 | 5.6e-3 / 1.4e-3 | 4.6e-4 / 2.1e-5 | 4.2e-4 / 3.5e-7 | 3.8e-4 / 3.0e-7 |
| G1_profile | 4 | 2.4e-1 / 1.0e-1 | 7.1e-3 / 3.7e-3 | **8.9e-4 / 5.5e-5** | **8.5e-4 / 2.1e-6** |

(All entries divide the coarse symbol by the filter passband ("deconv"). Without it the numbers are
within 2x for db4/coif3. G4 ran with the first profile fit (`w_low = 0.3`, tight-band error
1.1e-3). The production profile fit (`w_low = 0.1`, 4e-4) is what G6 used.)

* **P6 (Haar fails at `> 1e-2`; db4 or coif3 passes at `< 1e-3`): confirmed.** Haar fails
  everywhere, at `5.6e-3` (F = 2) to `0.33` (F = 4).
* **Production choice: coif3, F = 4, with the profile fit.** Coarse cells are 1.6% of fine,
  within the plan's 1-3%.

## G5 -- coarse operator (`tests/gates/g5.py`, `hyppm/ic/coarse_op.py`) -- the plan's route fails

**Rational fit** of `C = T - R` over `k in [k_F(1 Gpc), 0.75]`, relative error vs T. Real poles
are 4 per decade; complex pairs are optimised by variable projection.

| pairs | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| `phi`, max err/T | 1.7e-2 | 9.7e-3 | 6.2e-3 | 2.7e-3 | **9.8e-4** |
| `delta` | 1.9e-2 | 6.9e-3 | 4.6e-3 | 3.0e-3 | 1.2e-3 |
| every pair `Re(beta) > 0`? | -- | no | no | no | no |

Real poles alone plateau at the BAO wiggle amplitude (1-2%).

* **P8 (`<= 2` pairs for `1e-3`): fails.** It takes 4 pairs.
* **More important: every fitted pair has `Re(beta) < 0`.** This is structural, not a fitting
  accident. A wiggle in k at frequency q needs a pole near `k = q` in the complex k-plane, i.e.
  `beta ~ -q^2`, so the solves are INDEFINITE Helmholtz problems. The plan's statement that BAO
  lands in the well-conditioned `Re(kappa^2) > 0` case is wrong.

**Multigrid** (`hyppm/ic/coarse_op.mg_contraction`: 7-point, V(2,2), weighted Jacobi, full
weighting / trilinear, 64^3 at `h_lo = 7.8`), residual reduction per V-cycle:

| shift | rate |
|---|---|
| real, `b h^2 = 6e-5` (screening 1000 Mpc/h) | 0.27 |
| real, `b h^2 = 6e-3` (screening 100 Mpc/h) | 0.27 |
| real, `b h^2 = 0.6` (screening 10 Mpc/h) | 0.19 |
| fitted BAO pair, `beta h^2 = -0.79` | **1.75 (diverges)** |
| fitted BAO pair, `-1.40` | 0.61 |
| fitted BAO pair, `-6.48` | **742 (diverges)** |
| fitted BAO pair, `-3.45` | **4.3 (diverges)** |

**Decision (the plan's own fallback, "tabulated radial kernel", recorded here): the coarse operator
is `hyppm/ic/multilevel.py`.** Things that did not work on the way:
* A de-wiggled split, with the smooth part on poles and only the wiggles in a kernel: the wiggle
  kernel of `sqrt(P)` is not compact. A shell window captures only 30-60% of it, and for `phi` the
  leak is a `1/r` tail.
* The G1 lesson, fit what is applied: stopping the coarse fit at `k = 0.36` left the
  Brillouin-zone corners free, and G6 then failed at `k = 0.35-0.6` (`+0.8-2%`).

What works:

    C(k) = sum_j a_j / (b_j + lambda(k))  +  K_B(k)

* **Poles.** 20 real poles, `b_j > 0`, 3 per decade, from `k_F(6 Gpc)^2/100` to screening 5 Mpc/h.
  Each is a fixed-count (16) multigrid solve, definite, contraction ~0.45 with the wide stencil.
* **Laplacian.** `lambda(k)` is an isotropic wide Laplacian: a sum over axes of a 13-tap
  band-optimised 1D second difference. The 7-point stencil would put up to 5% anisotropy into C
  at `k h_lo ~ 0.8`, where C/T ~ 1.
* **Kernel.** `K_B` is a compact tabulated radial kernel (51^3, `r <= 200` Mpc/h, cubic B-splines
  in r at 6 Mpc/h knots, zero with its derivative at `r_max`), applied as a real-space 3D
  convolution. It carries BAO and every short-range feature.
* **Fit.** All of it is fitted jointly by one weighted linear least squares against the EXACT
  DISCRETE symbols on the coarse lattice. Samples are spherical shells up to the coarse Nyquist
  `pi/h_lo`, plus 4000 points filling the zone corners beyond it (weight 0.3).
* **Accuracy.** Fit, direction-averaged / worst direction: `delta` 1.1e-4 / 1.1e-3, `phi`
  1.4e-4 / 7.8e-3. The worst points are zone corners where T is tiny.
* **Self-consistency.** The applied operator reproduces its own exact symbol to `4.5e-5`
  (delta) / `1.3e-4` (phi) after 12 cycles, and ~1e-5 at the 16 used.

## G6 / G7 -- the whole chunked two-level synthesis vs the global FFT reference (`tests/gates/g6.py`)

This is the complete FFT-free path (`hyppm/ic/synthesis.py`):
* fine: `G1_profile` Gaussians, per chunk, 2^3 chunks;
* coarse: coif3 restriction, F = 4, the `multilevel` operator for delta and phi, dual
  prolongation;
* Psi's coarse part: a 13-tap band-optimised derivative of the prolonged potential on the fine
  grid, so no low-order stencil is ever differentiated (plan sec 2.7).

It is compared to the exact continuum target applied by FFT to the same white noise. 1 Gpc/h,
512^3, 15 log shells from `k_F` to `k_band`:

| | worst `|P/P_global - 1|` | worst `1 - r` |
|---|---|---|
| `delta` | **3.4e-4** | **1.4e-7** |
| `Psi` | **4.7e-4** | **3.6e-5** |

* **G6: PASS** (`|dP| < 1e-3`, `r > 0.9999`). The same numbers held at 256^3 / 500 Mpc/h. Below
  `k = 0.1` the errors are `<= 4e-4` in power and `<= 1e-8` in `1-r`.
* **G7: PASS, exactly.** The decomposition shifted by half a chunk on every axis reproduces the
  field bit for bit, with difference 0.0. This follows by construction: halo = the operator's reach,
  and the coarse level is global.

Getting here took three fixes, each forced by a measurement:
1. the tolerance-profile fine fit (handoff band);
2. the fit over the full coarse Brillouin zone;
3. a tighter fine fit (`w_low = 0.1`). The G1_profile first version, at `1.1e-3` tight-band error,
   left Psi at `|dP| = 1.008e-3`.

## G8 -- adjoint (`tests/gates/g8.py`)

The fine synthesis on a 96^3 core with its halo:

| | float32 | float64 |
|---|---|---|
| FD directional derivative vs `jax.linear_transpose` | **6.2e-8** | 2.0e-16 |
| dot-product identity | 3.0e-7 | 2.6e-15 |
| `jax.grad` vs `linear_transpose` | 4.7e-7 | 9.1e-16 |

**PASS** (`< 1e-5`, float32). The coarse level is linear too (fixed cycle counts, cold start), so
the same transpose applies.

## G9 -- cost (`tests/gates/g9.py`), float32, warm, A100-40GB (this node has no H100)

| item | time |
|---|---|
| fine chunk, 570^3 in -> 512^3 core (1 Gpc/h), delta + Psi, 14 Gaussians / 82 passes | **383 ms**, 16.3 GiB temp (555 ms before the layout fix below) |
| same, cuDNN convolution path (`impl="xla_conv"`) | 760 ms, 14.4 GiB (OOM'd before the fix) |
| coarse level per (1 Gpc/h)^3: restriction | 22 ms |
| coarse delta operator (20 poles x 16 V-cycles, batched, + 51^3 kernel) | 475 ms (524 ms sequential) |
| coarse phi operator | 475 ms |
| of which the 51^3 kernel convolution, one field | 242 ms |
| prolongation (one field) | 52 ms |
| fine-grid derivative, 3 components | 8 ms |
| **coarse total per (1 Gpc/h)^3** | **1.08 s** |

**P9 (50-100 ms per chunk at 554^3 on H100): not met.** The fine chunk is 4-7x over, even allowing
~2x for A100 vs H100 bandwidth. Two causes:
1. The operator is bigger than the plan's model: 82 passes, not 45, because the profile fit that
   makes F = 4 work needs 14 Gaussians.
2. The 1D pass is far off its bandwidth roofline (82 passes x 2 x 4 B x 1.85e8 cells = 121 GB, i.e.
   78 ms at 1.55 TB/s).

The profile of cause 2 is specific. A 59-tap pass along the minor axis takes 2.4 ms, but along
axis 0 or 1 it takes 28 ms: XLA's fused slice-sum re-reads memory per tap. Routing a non-minor
pass through a row-major transposed 2D copy fixes axis 1 (27.6 -> 4.6 ms), which gives the
555 -> 383 ms above. Axis 0 is unchanged, because XLA's layout assignment folds the output transpose
back into the fusion. A full rotated-layout rewrite of the synthesis made things worse (509 ms)
and was reverted. The x-passes (4 per Gaussian) are now the bulk of the chunk time; a hand-written
kernel with a fixed layout is the remaining lever.

The coarse level is **~3x the fine level per volume**, not the "minority" the plan expected. The
51^3 BAO kernel convolution is half of it and runs at ~2 TFLOP/s effective (dense 51^3 on 128^3 is
5.5e11 flop), so it is badly under-used. The multigrid (640 V-cycles, batched over poles) is
~230 ms per field. None of this is load-bearing for correctness.

The obvious levers, not yet tried:
* a shared sigma grid with a joint prune (delta and phi currently share no sigma);
* a fused/Pallas 1D-pass kernel;
* batching the 20 pole solves into one multigrid over a stacked array;
* fewer cycles (12 gives 1e-4);
* a lower-rank or coarser-level evaluation of the kernel.

Multi-GPU strong/weak scaling of the coarse level: not measured (no sharded coarse level exists).

### Float32 and the coarse operator's conditioning (found while timing G9)

The first coarse fit was accurate in float64 but its pole residues ALTERNATED in sign and reached
`|a_j| ~ 1.4e3`. That is the classic least-squares pattern on dense geometric poles, and the
pole terms cancel by a factor `1.4e3`. In float32, with the pole solves batched, the operator was
wrong by **25% (phi) and 3.9% (delta)** against its own exact symbol. Two independent causes:
1. **The cancellation.** Fix: a tiny ridge on the pole residues (`fit_coarse(ridge=1e-10)`, in
   units of each column's norm). The `phi` fit is unchanged (`1.4e-4`), `max|a_j|` drops to 13,
   and the cancellation factor drops from 1.4e3 to 2.1. Non-negative residues were tried and are
   wrong: the delta target vanishes as `k^0.48` at `k -> 0`, which a positive pole sum cannot
   produce (fit error 0.36).
2. **TF32.** `jnp.tensordot` in float32 on an A100 defaults to TF32 (~1e-3). Fix:
   `precision=HIGHEST`. The multigrid stencil constants were numpy float64 scalars, which promoted
   float32 fields to float64 (the project's known dtype trap); they are now Python floats.

After both fixes, the float32 coarse operator matches its exact symbol to `6.4e-5` (phi) /
`1.6e-5` (delta), batched or sequential. **G6 passes in float32** at 1 Gpc/h, 512^3 (ledger
`G6_f32`), with the same margins as float64: delta `|dP|` 3.4e-4, `1-r` 1.4e-7; Psi 4.6e-4, 3.6e-5.
G7 is exact in float32 too.

## G10 -- the 2LPT branch (`tests/gates/g10.py`, `hyppm/ic/lpt2.py`), required by G0

FFT-free chain:
1. **Tidal tensor**: `phi1_ij = -sym(D_j Psi_i)` from the two-level Psi. D is a band-optimised
   derivative (radius 10, exact to 4.8e-6 on `|k| <= 0.65 k_Nyq`). This replaces the plan's
   second-derivative-of-Gaussian kernels, which would be 13 passes per Gaussian. The derivative
   acts on the complete (fine + coarse) Psi, so the tidal field inherits G6's accuracy.
2. **S2** by pointwise product.
3. **`phi2 = -S2/k^2`** by the same two-level split as the linear field (the plan's Route A):
   * fine: 6 Gaussians (DoG) fitted to `1/k^2`, 4.2e-4 above 0.45;
   * coarse: `F^{-3/2}(1/k^2 - R2)` on the coif3-restricted S2 by the `multilevel` operator, fit
     7e-5.
4. **`psi_2_ex = +grad phi2`**.

This is compared with `local_2lpt.fft_2lpt` applied to the EXACT spectral delta of the same noise
(256^3); `psi_1` conventions check to 9e-16.

| reference | worst `|dP|`, k <= 0.3 | worst `1-r`, k <= 0.3 | `1-r` at k = 0.39 / 0.52 / 0.69 / 0.91 |
|---|---|---|---|
| **dealiased** (DISCO-DJ exact-growth 2LPT) | **5.1e-4** (3.1e-4 before the coarse ridge default) | **4.6e-5** | 1.7e-4 / 6.5e-4 / 2.3e-3 / 8.1e-3 |
| aliased (same-resolution S2 product) | 1.6e-2 | 1.2e-3 | 1.8e-3 / 2.8e-3 / 4.7e-3 / 8.7e-3 |

**The gate as first written compared against the aliased reference, and that was mis-specified.**
The synthesised `Psi^(1)` is band-limited (the fine fit ends at `0.65 k_Nyq`), so its pointwise
product has almost no near-Nyquist power to alias into low k. The aliased FFT reference, with full
power to Nyquist, does. The FFT-free chain is therefore close to the true (dealiased) 2LPT, which is
the physically relevant target. It is kept as the operative comparison: **PASS for `k <= 0.3`**.

Above `k ~ 0.4` the second-order field degrades to percent level, because S2 there is missing the
pair contributions from `Psi^(1)` modes above the band edge. `psi_2` is ~1e-2 of `psi_1` at
`a_init = 0.02`, and the project's earlier measurement found IC-level 2LPT errors suppressed
~10^4-fold by BullFrog. Whether this matters must still be settled by a dynamics run with this
`psi_2` (below).

Not done: Jenkins' analytic spherical test (hazard H9). The reference here is DISCO-DJ's
exact-growth 2LPT, not MUSIC.

## G11 — Start-up transient: spectral vs stencil-matched ICs. No transient; pre-warping is rejected; the FFT-free synthesis is dynamically indistinguishable from spectral

Script: `tests/gates/g11.py` (subcommands `prep`, `run`, `analyze`, `report`). Gate JSON:
`results/ic_gates/g11.json`. Bulk outputs (displacements, per-bin spectra):
`$SCRATCH/hyppm_runs/ic_gates/g11/`. The script reuses G0's dynamics harness by import
(`g0.accel`, `g0._step`, `g0.shell`, the same bins).

**Setup.**
- Periodic box, `L = 1000 Mpc/h`, `512^3` particles, `res_pm = 512`, float64.
- `a_init = 0.02`, output at `z = 0.5`.
- Every arm uses the same white noise, `eps = jax.random.normal(PRNGKey(7), 512^3)`. This is
  the same field G6 and G7 used.
- The linear field is `delta_hat = sqrt(P/h^3) eps_hat`, with `P` from `gauss_fit.load_pk()`,
  built by `twolevel.global_reference`.
- All arms are 2LPT and share one `psi_2_ex = fft_2lpt(delta)[1]`. Only `Psi_1` differs.
- The force is the elliptic limit of the production force: `lambda_disc` + `D1_symbol`, CIC.
- Stepping uses `bullfrog.resolve` + `run_steps`.
- Bins are `dk = 2 k_F`, shell-aggregated before ratioing. A bin is in a band if its upper edge
  is inside the band.

**Calibration, printed before anything ran.**
- Linear field: `sigma_8 = 0.8343`. Against Quijote's `0.834` (the tabulated `P(k)` integrates
  to exactly that), and against this grid's band-limited expectation, `0.8340`, the ratio is
  `1.0004`. `std(delta) = 2.60` at `D = 1`.
- REF at `z = 0.5`: `sigma(delta) = 2.05`, skewness `+23.3`, `max delta = 420`, `0.48%` of cells
  above 10. These match G0's Quijote-phase REF, as they should for the same cosmology and epoch.
- Momentum at step 0: `|<A>|/rms(A) <= 3e-18` in every run.

**Arms.**
- **(a) Spectral / DoG-exact.** `fft_2lpt`'s `psi_1`. Sign checked: `-div Psi_1 = delta` to
  `1.6e-15`. It equals `i k T_phi eps` to `6e-16` off the Nyquist planes. On those planes
  DISCO-DJ's gradient kernel is zero, which gives a `3.6e-3` total rms difference that sits
  entirely at `|k| >= k_Nyq`.
- **(b) Radial pre-warp.** Arm (a) times `W(|k|)`, where `W` is the shell mean of the PM
  operator's `-D1/lambda_disc` projected on the exact `i k/k^2`, i.e. `<(s.k)/|lambda_disc|>`
  with `s_i = sin(k_i h)/h`. Values: `W = 0.998 / 0.983 / 0.905 / 0.804 / 0.481` at
  `k = 0.1 / 0.3 / 0.7 / 1.0 / 1.6`.
- **(c) Stencil-matched.** `-D1 delta_hat / lambda_disc`, mode by mode. Its in-shell rms spread
  around `W` is `0.005 / 0.028 / 0.060` at `k = 0.3 / 0.7 / 1.0`.
- **(d) FFT-free two-level synthesis.** Built exactly as `g6.py` does. At the IC, its `Psi`
  agrees with (a) to `max|P-1| = 4.7e-4` and `max(1-r) = 3.6e-5` over `[k_F, 1.045]`, which
  reproduces the G6 ledger numbers bin for bin. Above the fit band it has the known G1 deficit:
  `P_d/P_a - 1 = -0.13 / -0.43 / -0.75` at `k = 1.45 / 1.79 / 2.37` (corners).

**REF convergence.** REF is arm (a) with 100 steps. Against it, 50 steps reads:
- density: `max|P-1| = 1.1e-3`, `1-r = 2.8e-6` (k<0.7)
- div Psi: `3.3e-3` / `1.7e-6`
- median `|dPsi| = 0.004 Mpc/h`

That is 40x below every same-schedule difference reported below, except (d)'s.

**The measurement: arms (b), (c), (d) against (a) on the SAME schedule.** Step error cancels
here.

| arm vs (a) | N | density `max|P-1|` k<0.7 / k<=0.3 | density `max(1-r)` k<0.7 / k<=0.3 | div Psi `max|P-1|` k<0.7 / k<=0.3 | div Psi `max(1-r)` k<0.7 / k<=0.3 | `|dPsi|` median / p95 [Mpc/h] |
|---|---|---|---|---|---|---|
| (b) radial pre-warp | 6 | 4.8e-2 / 1.6e-2 | 4.4e-4 / 2.4e-5 | 0.151 / 0.027 | 5.3e-4 / 1.5e-5 | 0.094 / 0.188 |
| (b) | 10 | 4.7e-2 / 1.6e-2 | 4.3e-4 / 2.4e-5 | 0.151 / 0.027 | 5.3e-4 / 1.6e-5 | 0.094 / 0.187 |
| (c) stencil-matched | 6 | 4.7e-2 / 1.6e-2 | 5.0e-4 / 3.1e-5 | 0.147 / 0.027 | 9.2e-4 / 2.5e-5 | 0.096 / 0.193 |
| (c) | 10 | 4.6e-2 / 1.6e-2 | 4.9e-4 / 3.1e-5 | 0.146 / 0.027 | 9.0e-4 / 2.5e-5 | 0.095 / 0.190 |
| **(d) FFT-free** | 6 | **2.4e-4 / 5e-5** | **8.6e-6 / 2.8e-7** | 1.6e-3 / 1.8e-4 | 8.4e-5 / 3.0e-7 | 0.016 / 0.042 |
| **(d)** | 10 | **1.5e-4 / 5e-5** | **7.7e-6 / 2.7e-7** | 1.5e-3 / 1.7e-4 | 7.8e-5 / 3.0e-7 | 0.017 / 0.043 |

Per shell, (b) against (a) at N=10:
- density `P-1` is `-0.24% / -0.9% / -1.8% / -3.5% / -4.7%` at `k = 0.09 / 0.2 / 0.3 / 0.5 / 0.69`.
- div Psi `P-1` is `-0.3% / -1.3% / -2.9% / -8.2% / -15%`, against an input
  `W^2 - 1 = -0.3% / -1.4% / -3.3% / -9.2% / -17%`.

For reference, against REF100 at k<=0.3 (step error plus IC):

| arm | density `max|P-1|` N=6 / N=10 | density `max(1-r)` N=6 / N=10 |
|---|---|---|
| (a) | 0.94% / 0.59% | 5.7e-4 / 1.7e-4 |
| (b) | 0.80% / 1.09% | 4.9e-4 / 1.3e-4 |
| (c) | 0.79% / 1.09% | 4.9e-4 / 1.3e-4 |
| (d) | 0.94% / 0.59% | 5.7e-4 / 1.6e-4 |

(b) and (c) look slightly better than (a) at N=6. That is an accidental cancellation: their
input deficit offsets the few-step power excess, as in G0. At N=10 they are worse.

**What this shows.**

1. **There is no start-up transient attributable to spectral `Psi_1`.** The difference between
   (b)/(c) and (a) is the same at N=6 and N=10 to two digits (`4.77e-2` vs `4.71e-2`). If one IC
   were exciting a transient that the stepper damps or resolves differently, the difference
   would depend on N; it does not. The difference also tracks the INPUT amplitude change:
   div Psi at z=0.5 keeps `~90%` of the IC's `W^2 - 1` at every k. So pre-warping is not
   "removing a mismatch transient". It deletes linear power (`-3.3%` at k=0.3, `-17%` at
   k=0.7) that the growing mode then carries to z=0.5 unchanged. Any displacement amplitude
   along the longitudinal direction is a valid growing-mode state for the PM dynamics. The one
   genuine operator-mismatch transient is that the discrete force grows high-k modes more
   slowly than `pi0 = Psi_1` assumes. That transient is shared by every arm, because
   `initial_state` scales `Psi` and `Pi` together. Pre-warping the displacement cannot touch
   it. See caveat 1.
2. **The anisotropic part of (c) is small next to its radial part.** (b) and (c) have the same
   `P` deficit to 3 digits. (c)'s `1-r` against (a) at k<0.7 is only 1.1-1.7x (b)'s (`4.9e-4`
   vs `4.3e-4` in density), and at the IC it is `4.4e-4` vs `5e-7`.
3. **Doc rule: (a) and (b) are NOT indistinguishable. They differ by 1.6% (k<=0.3) and 4.7%
   (k<0.7) in density power. The difference is a loss of real linear power in (b), not a
   repaired transient, so pre-warping does not earn its place. Use (a), the DoG-exact
   displacement, as H8's default already says.** The reason is the opposite of the doc's
   hypothesis: pre-warping does not create a problem by adding anisotropy. It creates one by
   rescaling the physical input amplitude.
4. **(d) is dynamically indistinguishable from (a).** Density agrees to
   `max|P-1| = 1.5e-4` and `1-r = 7.7e-6` at k<0.7, and to `5e-5` and `2.7e-7` at k<=0.3.
   Relative to the N=10 step error, that is:
   - `90x` smaller in `P` (`1.4e-2`)
   - `100x` smaller in `1-r` (`8.3e-4`)

   The div-Psi residual (`1.5e-3` / `7.8e-5`, both in the top k<0.7 bin) is the IC-level G6
   residual carried forward unamplified (`1.6e-3` / `1.1e-4` at the IC). The median `|dPsi|` of
   `0.017 Mpc/h` comes from (d)'s `k > 1.3` fit-band deficit, which sits outside every analysis
   band. (d) against REF matches (a) against REF within 2% of the step error itself (k<=0.3 density at N=10: `0.591%` vs `0.593%`). **This is the
   end-to-end integration test of the FFT-free synthesis, and it passes.**

**Caveats.**
1. The design as specified warps `Psi_1`, and `driver.initial_state` then sets `pi0 = Psi_1`,
   so position and momentum are warped together. The discrete-operator growth-rate mismatch
   (PM's high-k growing mode is slower than the continuum rate) enters through the
   momentum-to-displacement ratio. It is identical in every arm and is not measured here. A
   momentum-only warp would test it; it was not run. REF shares it too, being arm (a) on the
   same PM force.
2. REF is arm (a) at 100 steps, so "vs REF" comparisons are not neutral between arms. The
   same-schedule table is the unbiased measurement. The question "which IC is physically
   right" is answered by the target, not by REF: (a) carries the specified linear `P(k)`;
   (b) and (c) do not.
3. This is one realisation at one epoch (z=0.5) and one start (a_init=0.02), with the matched
   elliptic force, not the hyperbolic `run_no_split`.
4. Arm (d) ran against the `hyppm/ic` code as of about 20:00 on 2026-09-22.
   `hyppm/ic/sepconv.py` was modified at 20:10, after the synthesis. (d)'s IC reproduces the
   G6 ledger entry exactly, so it is the G6-validated synthesis.
5. No CIC deconvolution. The window cancels in every ratio.

## G10 dynamics — the fully FFT-free 2LPT IC, evolved (G11 harness, arm e). psi_2's high-k error does not matter

**Setup.** This run uses the same harness, noise field, force, schedule and bins as G11 above:
`tests/gates/g11.py`, subcommands `prep_e`, `run e|z`, `analyze_e`, `report_e`. Results are in
`results/ic_gates/g11.json` under `followup_arm_e`.

Two new arms:
- **Arm (e)** is the fully FFT-free IC. Its `psi_1` is arm (d)'s two-level synthesis,
  unchanged. Its `psi_2` is `hyppm.ic.lpt2.lpt2_periodic(psi1_d)`, built with `fit_poisson`,
  `poisson_spec`, `fit_poisson_coarse`, `tidal_taps` and `deriv_taps(h, 0.5 pi/h)`.
  - The one jitted `lpt2_periodic` call at `512^3` float64 needs a 26.6 GiB allocation and runs
    out of memory on a 40 GB A100. It was therefore run on the CPU backend
    (`JAX_PLATFORMS=cpu`, 237 s).
- **Arm (z)** is a ZA yardstick on this same noise field. It uses arm (a)'s `psi_1` with
  `psi_2 = 0`, which gives the G0-style size of the whole 2LPT correction.

**IC check: psi_2 against the dealiased `fft_2lpt` psi_2_ex, at 512^3.** The result reproduces
G10's 256^3 numbers:

| `k` range | `|dP|` | `1-r` |
|---|---|---|
| `k <= 0.3` | `<= 3.0e-4` | `<= 4.5e-5` |
| `k = 0.39` | | `1.8e-4` |
| `k = 0.52` | | `6.5e-4` |
| `k = 0.69` | | `2.3e-3` |
| `k = 0.91` | | `8.1e-3` |

The total rms `psi_2` is 2.72% low (2.272 against 2.335 Mpc/h). The relative rms difference is
0.20, and it is dominated by modes above the fit band.

**Dynamics at z=0.5, all comparisons on the same schedule.**

| comparison | N | density `max|P-1|` k<0.7 / k≤0.3 | density `max(1-r)` k<0.7 / k≤0.3 | div Psi `max|P-1|` k<0.7 / k≤0.3 | div Psi `max(1-r)` k<0.7 / k≤0.3 | `|dPsi|` med / p95 [Mpc/h] |
|---|---|---|---|---|---|---|
| (e) vs (d): psi_2 effect only | 6 | 3.4e-5 / 7.1e-6 | 1.7e-7 / 4.6e-9 | 1.2e-4 / 1.3e-5 | 8.2e-7 / 5.5e-9 | 0.0015 / 0.0035 |
| (e) vs (d) | 10 | 2.9e-5 / 6.2e-6 | 1.5e-7 / 4.0e-9 | 9.7e-5 / 1.1e-5 | 7.3e-7 / 4.9e-9 | 0.0015 / 0.0034 |
| (e) vs (a): whole FFT-free IC | 6 | 2.7e-4 / 6.2e-5 | 8.7e-6 / 2.8e-7 | 1.7e-3 / 1.9e-4 | 8.4e-5 / 3.0e-7 | 0.016 / 0.042 |
| (e) vs (a) | 10 | 1.8e-4 / 4.8e-5 | 7.8e-6 / 2.8e-7 | 1.6e-3 / 1.6e-4 | 7.9e-5 / 3.0e-7 | 0.017 / 0.043 |
| (z) ZA vs (a): whole 2LPT correction | 6 | 3.3e-2 / 1.3e-2 | 2.2e-4 / 5.4e-5 | 1.4e-2 / 8.3e-3 | 2.2e-4 / 6.2e-5 | 0.029 / 0.093 |
| (z) vs (a) | 10 | 3.0e-2 / 1.3e-2 | 2.0e-4 / 4.9e-5 | 1.3e-2 / 7.8e-3 | 2.1e-4 / 5.7e-5 | 0.027 / 0.088 |

**Against REF100, at N=10.**

| arm | density `max|P-1|` k<0.7 | `1-r` k<0.7 | `max|P-1|` k≤0.3 | `1-r` k≤0.3 |
|---|---|---|---|---|
| (e) | 1.38e-2 | 8.29e-4 | 0.591% | 1.63e-4 |
| (a) | 1.36e-2 | 8.32e-4 | 0.593% | 1.65e-4 |
| (d) | 1.38e-2 | 8.29e-4 | 0.591% | 1.63e-4 |

At N=6 the three arms are also identical to three digits. The ZA arm (z) at N=10 reads 1.72e-2
and 1.26e-3 at k<0.7.

**Per shell at N=10, density `P-1` and `1-r`, at k = 0.09 / 0.19 / 0.30 / 0.50 / 0.68:**

| comparison | `P-1` | `1-r` |
|---|---|---|
| (e) vs (d) | +6.6e-7 / +1.8e-6 / +6.9e-6 / +1.6e-5 / +2.9e-5 | 1.3e-11 / 6.1e-10 / 5.0e-9 / 4.9e-8 / 1.4e-7 |
| (z) vs (a) | -0.25% / -0.77% / -1.3% / -2.3% / -3.0% | up to 2.0e-4 |

(z) vs (a) reproduces G0's ZA deficit at a=0.02.

**The G0 yardstick.** The FFT-free `psi_2` error is (e) against (d). The whole 2LPT correction is
(z) against (a). In the density at k<0.7 the error is about 1000x smaller in P (2.9e-5 against
3.0e-2) and about 1300x smaller in `1-r` (1.5e-7 against 2.0e-4). At k≤0.3 it is about 2000x
smaller in P (6e-6 against 1.3e-2) and about 1e4x smaller in `1-r`. By these k≤0.7 density
measures, the FFT-free `psi_2` captures 99.9% of the 2LPT correction.

Median `|dPsi|` for (e) against (d) is 5% of the ZA shift (0.0015 against 0.027 Mpc/h). That
reflects `psi_2`'s modes above k ≈ 0.7 and does not show up in any band analysed.

**Verdict.** The high-k `psi_2` error does not matter after evolution. Arm (e), the fully
FFT-free 2LPT IC, is dynamically indistinguishable from the spectral 2LPT IC (a). Its differences
are about 1e-4 in P and 1e-5 in `1-r` at k<0.7, nearly all inherited from `psi_1`, as arm (d)
shows. Those differences are about 100x below the N=10 step error and about 100x below the ZA
deficit.

**Caveats.**
- One realisation, `a_init = 0.02`, `z = 0.5`, and the matched elliptic force.
- `psi_2` was computed on the CPU backend because the single jit does not fit a 40 GB A100 at
  512^3 in float64. Production will need that call chunked or split.

## N1 — collapse operators for the FFT-free arms

Script: `tests/gates/g11.py`, new subcommands `prep_n1`, `analyze_n1`, `report_n1`. Results are in
`results/ic_gates/g11.json` under `N1_collapse_operators`, with full per-bin spectra. Bulk
outputs are in `$SCRATCH/hyppm_runs/ic_gates/g11/`: `collapse_w_*.npy`, `prep_n1.json`,
`n1_*.json` and the logs.

**Question.** G11 compared the arms on density and div Psi only. Do the ten HS collapse operators
`O_4..O_13` agree just as well?

**Setup.** The evolved displacements are the G11 ones already on disk, with no reruns:
`psi_{a,d,e,z}_n{6,10}`. There is one set of weights, built exactly as `g0.py prep` builds it:
- barrier `sc`, centroid `raw`, peak weight `hessian`, float32 cascade;
- `S_l` from `HS_S0_GATES_res128`, `sigma_B` from `HS_C1_S1_res512`;
- TSC (`worder=3`) deposit on the 512 mesh.

The weights are built from G11's own `delta` (exact spectral, eps `PRNGKey(7)`) and are identical
for every arm, so arms differ only through the positions `q + Psi_arm` at z = 0.5. The
configuration is pinned in code (`HS_BARRIER/CENTROID/PEAKW/VNORM/DTYPE/REAL`), not inherited from
the shell. Bins are `dk = 2 k_F`, shell-aggregated before ratioing, and each band is set by the
bin's upper edge, as in G0/G11.

**Absolute checks, printed before the comparison.**
- `sigma_8(delta) = 0.8343` and `std = 2.599`, the same as G11's prep.
- The total collapse weight per level, `sum w`, matches G0's weights built from the Quijote real0
  phases to `0.990-1.024` at every level. `O_4` reads `1.189e6` against `1.201e6`, and `O_12`
  reads `2.32e4` against `2.27e4`. The barrier crossing is steeply amplitude-dependent, so this is
  a dimensional check that the field feeding the weights has the right amplitude. The residual
  1-2% is realisation-to-realisation scatter.
- The density re-measured through this path reproduces the stored G11 `cmp_*.json` numbers to
  about `1e-15` relative, for all six pairs.

**Result.** Comparisons are on the same schedule, against arm (a).
- (d) is the FFT-free `psi_1` with the spectral `psi_2`.
- (e) is the fully FFT-free 2LPT IC.
- (z) is the ZA yardstick, i.e. the whole 2LPT correction.

**k ≤ 0.3** (each cell: N = 6 / N = 10)

| field | (d) `max|P-1|` | (d) `max(1-r)` | (e) `max|P-1|` | (e) `max(1-r)` | (z) `max|P-1|` | (z) `max(1-r)` |
|---|---|---|---|---|---|---|
| density (check) | 5.5e-5 / 4.8e-5 | 2.8e-7 / 2.7e-7 | 6.2e-5 / 4.8e-5 | 2.8e-7 / 2.8e-7 | 1.3e-2 / 1.3e-2 | 5.4e-5 / 4.9e-5 |
| `O_4` | 6.4e-5 / 5.2e-5 | 4.0e-7 / 3.3e-7 | 6.7e-5 / 5.1e-5 | 4.2e-7 / 3.4e-7 | 6.6e-3 / 6.2e-3 | 2.7e-5 / 2.5e-5 |
| `O_5` | 6.7e-5 / 5.8e-5 | 3.2e-7 / 2.7e-7 | 6.9e-5 / 5.9e-5 | 3.3e-7 / 2.8e-7 | 6.8e-3 / 6.5e-3 | 2.6e-5 / 2.4e-5 |
| `O_6` | 6.5e-5 / 5.6e-5 | 2.5e-7 / 2.2e-7 | 6.8e-5 / 5.8e-5 | 2.6e-7 / 2.3e-7 | 6.9e-3 / 6.6e-3 | 2.6e-5 / 2.4e-5 |
| `O_7` | 5.6e-5 / 4.8e-5 | 2.0e-7 / 1.8e-7 | 5.9e-5 / 5.0e-5 | 2.1e-7 / 1.9e-7 | 6.7e-3 / 6.4e-3 | 2.5e-5 / 2.3e-5 |
| `O_8` | 4.0e-5 / 3.4e-5 | 1.6e-7 / 1.5e-7 | 4.1e-5 / 3.5e-5 | 1.7e-7 / 1.6e-7 | 6.4e-3 / 6.1e-3 | 2.4e-5 / 2.2e-5 |
| `O_9` | 2.8e-5 / 2.5e-5 | 1.1e-7 / 1.1e-7 | 2.9e-5 / 2.6e-5 | 1.2e-7 / 1.1e-7 | 8.0e-3 / 7.6e-3 | 2.4e-5 / 2.2e-5 |
| `O_10` | 2.4e-5 / 2.2e-5 | 1.1e-7 / 1.1e-7 | 2.5e-5 / 2.2e-5 | 1.1e-7 / 1.1e-7 | 7.9e-3 / 7.4e-3 | 2.3e-5 / 2.1e-5 |
| `O_11` | 1.9e-5 / 1.7e-5 | 1.1e-7 / 1.1e-7 | 1.9e-5 / 1.7e-5 | 1.1e-7 / 1.1e-7 | 7.9e-3 / 7.4e-3 | 2.2e-5 / 2.1e-5 |
| `O_12` | 2.1e-5 / 1.7e-5 | 1.0e-7 / 1.1e-7 | 2.0e-5 / 1.7e-5 | 1.1e-7 / 1.1e-7 | 8.0e-3 / 7.6e-3 | 2.3e-5 / 2.1e-5 |
| `O_13` | 3.4e-5 / 2.6e-5 | 1.0e-7 / 1.0e-7 | 3.4e-5 / 2.5e-5 | 1.1e-7 / 1.1e-7 | 8.1e-3 / 7.8e-3 | 2.5e-5 / 2.3e-5 |

**k < 0.7** (each cell: N = 6 / N = 10)

| field | (d) `max|P-1|` | (d) `max(1-r)` | (e) `max|P-1|` | (e) `max(1-r)` | (z) `max|P-1|` | (z) `max(1-r)` |
|---|---|---|---|---|---|---|
| density (check) | 2.4e-4 / 1.5e-4 | 8.6e-6 / 7.7e-6 | 2.7e-4 / 1.8e-4 | 8.7e-6 / 7.8e-6 | 3.2e-2 / 3.0e-2 | 2.2e-4 / 2.0e-4 |
| `O_4` | 1.4e-4 / 8.6e-5 | 4.4e-6 / 3.5e-6 | 1.6e-4 / 9.0e-5 | 4.6e-6 / 3.7e-6 | 1.1e-2 / 1.1e-2 | 1.3e-4 / 1.2e-4 |
| `O_5` | 1.3e-4 / 7.9e-5 | 3.2e-6 / 2.6e-6 | 1.4e-4 / 8.8e-5 | 3.4e-6 / 2.8e-6 | 1.2e-2 / 1.2e-2 | 1.4e-4 / 1.3e-4 |
| `O_6` | 1.2e-4 / 8.4e-5 | 2.4e-6 / 2.0e-6 | 1.4e-4 / 9.5e-5 | 2.5e-6 / 2.1e-6 | 1.3e-2 / 1.2e-2 | 1.5e-4 / 1.4e-4 |
| `O_7` | 9.7e-5 / 7.1e-5 | 1.8e-6 / 1.6e-6 | 1.0e-4 / 7.7e-5 | 1.9e-6 / 1.7e-6 | 1.3e-2 / 1.2e-2 | 1.6e-4 / 1.5e-4 |
| `O_8` | 6.2e-5 / 4.6e-5 | 1.4e-6 / 1.3e-6 | 6.6e-5 / 5.0e-5 | 1.5e-6 / 1.4e-6 | 1.3e-2 / 1.2e-2 | 1.7e-4 / 1.5e-4 |
| `O_9` | 5.5e-5 / 3.9e-5 | 1.1e-6 / 1.1e-6 | 5.9e-5 / 4.2e-5 | 1.2e-6 / 1.1e-6 | 2.0e-2 / 1.8e-2 | 1.8e-4 / 1.7e-4 |
| `O_10` | 4.9e-5 / 3.6e-5 | 1.1e-6 / 9.9e-7 | 5.1e-5 / 3.9e-5 | 1.1e-6 / 1.1e-6 | 2.0e-2 / 1.8e-2 | 1.9e-4 / 1.8e-4 |
| `O_11` | 5.3e-5 / 4.3e-5 | 1.0e-6 / 9.8e-7 | 5.4e-5 / 4.5e-5 | 1.1e-6 / 1.0e-6 | 2.0e-2 / 1.8e-2 | 2.1e-4 / 2.0e-4 |
| `O_12` | 8.9e-5 / 6.9e-5 | 1.0e-6 / 9.8e-7 | 9.1e-5 / 7.0e-5 | 1.1e-6 / 1.0e-6 | 2.0e-2 / 1.9e-2 | 2.5e-4 / 2.3e-4 |
| `O_13` | 1.5e-4 / 9.8e-5 | 9.8e-7 / 9.4e-7 | 1.6e-4 / 1.0e-4 | 1.0e-6 / 1.0e-6 | 2.0e-2 / 2.0e-2 | 3.0e-4 / 2.7e-4 |

**Reading.**
1. **Every collapse operator matches (a) about as closely as density does.** At k ≤ 0.3 the
   finest levels `O_4..O_6` are up to 1.4x worse than density, and `O_8..O_13` are better.
   - For (d) at k ≤ 0.3, the largest values are `max|P-1| = 6.7e-5` (`O_5`, N = 6) and
     `max(1-r) = 4.0e-7` (`O_4`, N = 6).
   - `1-r` falls monotonically with level, from `4e-7` at `O_4` to `1.0e-7` at `O_13`.
   - Coarse levels are no worse than fine ones. The operators do not amplify the synthesis
     residual beyond about 1.4x.
2. **Where the numbers come from.**
   - At k ≤ 0.3 the `P` extremum of `O_4..O_8` sits in the lowest bin (`k = 0.006`, 26 modes),
     where the per-bin `P-1` is `+5e-5`. This is the same size as the IC-level synthesis residual
     at `k_F` (G11 prep: `P_d/P_a - 1 = -3e-5 .. -1e-4` in the first two IC shells). The sign
     differs, and density's lowest bins read `-7e-6 .. -2e-5`, so inheritance from the IC is
     plausible but not demonstrated here.
   - Every `1-r` maximum sits in the top bin (`k = 0.283`).
   - At k < 0.7 the `1-r` maxima sit at `k = 0.685`, the top bin, where G6's `psi_1` residual is
     largest.
3. **(e) is (d) plus a nearly invisible `psi_2` term.** (e)'s error exceeds (d)'s by at most 13% on
   the operators, and by 17% on density (k < 0.7, N = 10). Example: `O_4` `1-r` at k ≤ 0.3 is
   `4.2e-7` against `4.0e-7`. This
   confirms, on the collapse basis, G10-dynamics' conclusion that the FFT-free `psi_2` error
   does not matter after evolution.
4. **Against the yardstick.** (z) reads `6-8e-3` in P and `2-3e-5` in `1-r` on the operators at
   k ≤ 0.3, and `1-2e-2` / `1-3e-4` at k < 0.7. (d) is `100-440x` smaller in P and `60-240x`
   smaller in `1-r` at k ≤ 0.3. At k < 0.7 it is `80-490x` smaller in P and `30-290x` smaller in
   `1-r`. The ZA deficit on the operators is about half the density deficit in P at k ≤ 0.3
   (`6-8e-3` against `1.3e-2`).
5. **N = 6 against N = 10.** The (d)/(e) errors shrink by 0-37% from N = 6 to N = 10. That is
   the same weak N-dependence as in G11's density, and it is consistent with an inherited IC
   residual, not a transient.

**Pre-registered prediction P10** (written by the user before the run, unedited): "Every operator
satisfies |dP| <= 5e-4 and 1-r <= 1e-6 at k <= 0.3 for (d) vs (a). Confidence 0.8. Falsified if
any operator exceeds 5e-3."

**Outcome: PASS, on both bounds, at both N.**
- The worst operator relative to the bounds is `O_4` at N = 6: `1-r = 4.0e-7`, which is 0.40x the
  `1e-6` bound.
- The worst `|dP|` is `O_5` at N = 6: `6.7e-5`, which is 0.13x the `5e-4` bound.
- The binding bound was `1-r`. It passed with a 2.5x margin.

Outside the registered band, at k < 0.7, the `1e-6` `1-r` bound would not hold. `O_4..O_9`
read `1.1-4.4e-6` there. P10 did not claim that band.

**Caveats.**
- One realisation, `a_init = 0.02`, `z = 0.5`, and the matched elliptic force, not the hyperbolic
  `run_no_split`. Same scope as G11.
- The weights come from HS conventions built at z = 0 (`S_l`, `sigma_B`) and are evaluated on
  z = 0.5 positions, as in G0. They are identical across arms, so this measures position
  differences weighted toward proto-halo regions. It is not a halo-model accuracy test.
- The falsification clause "exceeds 5e-3" was read as applying to either metric. Under any
  reading the result is far from it: the largest (d) number at k ≤ 0.3 is `6.7e-5`.
- There is no TSC deconvolution. The window cancels in the ratios.

---

# Second round: the programme review's N-items

## N3 -- the production forward pass on one 1 Gpc/h chunk, FFT vs FFT-free ICs (`investigations/fftfree_ic_production_bench.py`)

**Setup.**
* **Chunk.** One 1 Gpc/h core at 512^3 (`dx = 1.953`, the tracer-locked resolution) inside a
  periodic 1 Gpc/h super-box. The buffer is 26 cells (50.8 Mpc/h), which wraps onto periodic
  images.
* **Dynamics.** `hyppm.chunked.run_chunk` as `lightcone_hmc_collapse.py` calls it: open boundary,
  2LPT ghosts on a 128^3 decoupled mesh, inflow BC, Option-A 3.5-e-fold budget (5581 substeps),
  `N_P = 8`, float32, checkpointed steps.
* **Painting.** The collapse tracer at z = 0 (SC barrier, sec-46 coefficients, levels 4-13), with
  plane-parallel RSD along z, a TSC deposit per level, and a per-level FoG smear as a real-space
  1D Gaussian along z.
* **Inputs and timing.** Both arms use the same white noise (PRNGKey 0), each in its own process,
  timed warm, on an A100-40GB.

| stage, s (warm) | FFT ICs | FFT-free ICs |
|---|---|---|
| IC synthesis + 2LPT (whole 1 Gpc/h, 512^3) | **0.55** | **2.56** (fine 0.44, coarse 0.38, prolong 0.06, S2 0.22, psi_2 1.47) |
| gather to the chunk | (fused) | 0.08 |
| dynamics (`run_chunk`) | 58.6 | 59.7 |
| galaxy painting | 46.6 | 45.4 |
| **forward pass** | **105.8** | **107.8** |
| **IC share of the forward pass** | **0.5%** | **2.4%** |

**The answer to "how does the time per chunk compare": the FFT-free IC stage is ~4.6x the FFT
one (2.6 s vs 0.55 s per Gpc^3), and both are negligible against the 104 s the chunk spends in
dynamics and painting.** P9's miss is irrelevant at this scale: a 2 s IC difference is 2% of the
forward pass.

**Accuracy of the evolved outputs (FFT-free against FFT, shell-aggregated, core only):**

| field | `|P-1|` at k <= 0.3 | `1-r` at k <= 0.3 | `1-r` at k = 0.82 |
|---|---|---|---|
| linear `delta_L` | <= 6e-5 (4.6e-4 at the lowest bin) | <= 9e-8 | 1e-8 |
| matter, z = 0 | <= 3.3e-4 | <= 4e-7 | 8e-6 |
| **galaxies (RSD, collapse tracer)** | **-1.1e-3 to -1.6e-3, coherent** | <= 9e-7 | 9e-6 |

Absolute checks passed in both arms before anything was evolved: linear `sigma_8 = 0.8350` / `0.8349`
against Quijote's 0.834. The evolved matter is correctly nonlinear in both, and identical to four
digits: sigma 2.789, skewness +24.9, max delta 631, 0.74% of cells above delta = 10.

**A new systematic, which N1 could not see -- CORRECTED (see "Figures and the DC mode" below).**
The first reading was "galaxy power low by a coherent 0.11-0.16%, from the band-edge `delta_L`
deficit". Both halves were wrong. That comparison used the RAW galaxy deposits, whose means differ,
so a mean-density difference was folded into the power ratio. As contrasts (each arm divided by its
own mean), the FFT-free galaxy power is HIGH by 0.10-0.18% at `k <= 0.3`, and 0.3% by Nyquist. The
FFT-free arm also paints 0.13% fewer galaxies (mean 1.06554 against 1.06694). The cause is the
k = 0 mode, not the band edge. The FFT path zeroes the mean of `delta_L` by construction. The local
synthesis does not: its `delta_L` has mean `-1.53e-3` at seed 0. The collapse tracer thresholds
`delta_L` directly, so a uniform shift of `-1.5e-3` lowers every crossing probability, which means
fewer, more strongly biased galaxies. A control arm with only the DC removed (`fftfree0`: the
means of `delta_L`, `Psi_1` and `Psi_2` subtracted after synthesis) restores the count to
2e-4 (1.06674). The galaxy offset drops to at most 0.038% at `k <= 0.3`, scattered about zero
below `k ~ 0.2`, and galaxy `1-r` falls 3-5x at low k. Matter and `delta_L` are unchanged, since the
dynamics project out the zero mode. What remains in galaxies is +0.01-0.06%, rising with k above
`k ~ 0.2`: that is the band-edge deficit (cell std 2.505 against 2.599), about 5x smaller than
first stated. **For a periodic box, remove the DC.** For an aperiodic chunk the local mean of
`delta_L` is physical: a chunk's own large-scale overdensity. It must then come from the coarse or
IR level, with the correct variance for the chunk volume, not from the fine operator's DC gain on
the noise mean. That belongs to the IR-level item N4a opened.

**Things this benchmark forced, each measured:**
1. **Production's `local_2lpt.fft_2lpt` cannot run at 1 Gpc/h, 512^3 on a 40 GB A100.** It builds
   float64 kernels, so a float32 call silently runs in complex128. Dealiased, it needs 34 GiB of
   temporaries plus 6 GiB of outputs. The baseline above is `hyppm/ic/fft_reference.fft_ic`, a
   lean float32 FFT 2LPT with term-by-term 3/2-rule dealiasing (11.8 GiB). It matches `fft_2lpt`
   exactly for the aliased product, and to 1e-5 to 1e-4 per shell for the dealiased one; the
   residual is a Nyquist-plane convention.
2. **A 1 Gpc/h core fits only with a 26-cell buffer.** The validated 101.6 Mpc/h buffer OOMs in the
   non-checkpointed `run_chunk`, as the tiling-cost study already found for a 512 core.
3. **The dual prolongation must be written out.** `jax.linear_transpose` of the roll/stride
   restriction needed 8.75 GiB of temporaries per 512^3 field. The explicit zero-stuff-and-filter
   form (`restriction.prolong_dual`) is identical to 1e-15 and needs 1.07 GiB.
4. **The painting must not be one jit.** A fused ten-level ladder with eleven 1.8e8-particle
   deposits asked XLA for 115 GiB (and compiled for >25 min). A weights-only jit asked for
   28.5 GiB. Level-by-level eager painting with chunked deposits works.
5. **A 1.8e8-particle deposit needs `chunk_size`.** Unchunked, XLA's autotuner finds no config for
   the [1.8e8, 27] reduction (the known n_part ~ 2e8 wall).

**Fine level, the true per-chunk form:** synthesising on the chunk's core + buffer + halo
(622^3 in, 564^3 out) takes 0.98 s, against 0.44 s for the same volume without the buffer
overhead.

**At survey scale (6 Gpc/h, 216 such chunks)**, the FFT-free IC is:
* per chunk: ~1 s fine + 2LPT local, in parallel across chunks;
* plus one global coarse level on 768^3.

The coarse level's multigrid extrapolates to ~38 s per field on one GPU. It is now the only IC
cost that could bind (see N2), and it runs once per forward pass, not once per chunk. The FFT
baseline at that scale is a 3072^3 distributed FFT, which does not exist in this project.

Remaining IC fat: `psi_2`'s coarse Poisson still uses the dense 51^3 kernel and 16 cycles (1.47 s
in total). Moving it to rank 12 and 12 cycles, as the linear coarse level now uses, is a one-line
change worth ~0.4 s.

## N2 -- low-rank K_B (`tests/gates/n2_kernel_rank.py`, `multilevel.tucker_factors`)

**P11 (Tucker rank <= 24 for 1e-3 on the coarse symbol; confidence 0.5): confirmed, with margin.**
Error is on the coarse symbol relative to `F^{-3/2} T`, within the fitted shells (`|k| <= k_Nyq,c`),
and over the whole Brillouin zone:

| rank | Tucker delta | Tucker phi | CP delta | CP phi |
|---|---|---|---|---|
| 4 | 3.7e-2 | 1.5e-2 | 3.4e-2 | 4.4e-2 |
| 8 | 5.1e-3 | 4.3e-3 | 1.6e-2 | 1.5e-2 |
| **12** | **5.3e-4** | **7.6e-4** | -- | -- |
| 16 | 6.6e-5 | 1.1e-4 | 5.4e-3 | 1.2e-2 |
| 24 | 6.4e-7 | 1.1e-7 | 2.7e-3 | 5.8e-3 |
| 48 / 64 | | | 6.0e-4 / 5.3e-4 | 2.8e-3 / 9.2e-4 |

* Full Brillouin-zone errors at Tucker rank 12 are 1.2e-3 (delta) and 9.5e-3 (phi). They sit in
  the corners, where T is tiny and the coarse path is filtered anyway.
* The HOSVD spectrum decays fast: mode-0 singular values fall to 1e-5 (delta) and 1e-6 (phi) by
  index ~20. The kernel is a radial shell that is smooth across the coarse cells, so it is
  low-rank in the Tucker sense.
* It is NOT low-rank in the CP sense (rank 48-64 for 1e-3). The plan's "3R x 51 taps" is a CP
  cost, and CP is the wrong form here.

**Applying it.** R passes along z; for each, R passes along y contracted with the core slice into R
accumulators; then R passes along x. Live memory is about 2R fields. A Python-unrolled R^3 version
asked XLA for 17.5 GiB at 128^3; the loop version needs 0.22 GiB. Timings at rank 12 against the
dense 51^3 convolution, relative difference from the dense result 5e-5:

| grid | dense | Tucker, loop | Tucker, unrolled |
|---|---|---|---|
| 128^3 | 242 ms | 26 ms | 8 ms |
| 256^3 | 1913 ms | 301 ms | 64 ms |

* Extrapolated to 768^3 (6 Gpc/h), the loop form is ~8 s per field against ~52 s dense; its
  memory at 768^3 needs x-slabs with a 25-cell halo.
* The loop version's y- and x-passes do not get the transposed/banded fast paths of the fine
  level, so it is 3-5x off the unrolled number. That is recoverable.
* `apply_coarse(kernel_rank=12)` is available. The gates stay on the dense default until G6 is
  re-run with it.

**With the kernel cheap, the coarse operator's cost is the multigrid.** At 256^3: 1.70 s per field
with rank 12, of which the kernel is 0.30 s and 20 poles x 12 V-cycles are 1.4 s (~5.8 ms per
V-cycle). Extrapolated to 768^3, that is ~38 s per field.

The structural fix, not yet built: a pole with screening length l only needs a grid spacing ~l/4,
and most of the 20 poles are long-range (5 Mpc/h to ~10 Gpc/h). They can be solved on 2-8x
coarser restrictions of the coarse grid at 1/8-1/512 of the cost. This is the same multilevel
logic the whole design uses, applied to the pole set.

## N12 -- the replacement G0 criterion (registered before any re-run)

The original G0 criterion is withdrawn. Its absolute clause (`|P_A/P_REF - 1| < 0.5%`,
`1-r < 1e-4` against a 100-step reference) is unreachable by the 2LPT arm itself at `N <= 10`,
and it mixes three effects: IC order, start epoch, and step count.

**G0' (the IC-order question only).** For each `a_init in {0.01, 0.02, 0.05}` and
`N in {6, 10}`, compare arm A (ZA) with arm B (exact 2LPT) **on the same schedule**, so step error
and start-epoch error cancel. The fields are the Eulerian density, `div Psi`, and the ten
collapse operators, shell-aggregated with G0's binning. 1LPT suffices at `(a_init, N)` iff, on
every field:

* `k <= 0.3`: `max|P_A/P_B - 1| < 5e-4` and `max(1 - r_AB) < 1e-6`;
* `k < 0.7`: `max|P_A/P_B - 1| < 2e-3` and `max(1 - r_AB) < 1e-5`.

The thresholds are those the FFT-free synthesis itself meets against spectral ICs (N1: 6.7e-5 /
4.0e-7 at `k <= 0.3`; 2.7e-4 / 8.7e-6 at `k < 0.7`), with head-room. The standard is: an IC
approximation is acceptable if it costs no more than the synthesis error already accepted.

The FFT-free 2LPT (arm e) is held to the same thresholds against arm B. Step error (`B_N` vs
`B_100`) and start-epoch error (B at `a_init` vs REF at 0.01) are reported but not gated.

Expected outcome, stated now: **ZA fails at every a_init tested.** The G0 same-schedule numbers
already give -0.73% at `k = 0.3` at `a_init = 0.01`. Linear scaling in `a_init` would put the
`5e-4` threshold at `a_init ~ 7e-4` (z ~ 1400), which no PM start uses.

## N4a -- margin sizing for the coarse level (`tests/gates/n4a_margin.py`)

**Method.** The coarse fields are computed on a 3 Gpc/h periodic reference box (384^3 at
`h_lo = 7.8`). They are then recomputed on smaller periodic boxes that enclose the same 500 Mpc/h
interior and carry the same coarse white noise there. The interior is compared. No boundary
treatment is involved: this measures only the operator's range, and the modes a smaller domain
cannot hold. Errors are rms over the interior, relative to the TOTAL (fine + coarse) field's rms
from P(k): 1.97 for delta, 10.2 Mpc/h for |Psi|.

| margin (Mpc/h) | delta | Psi | Psi, bulk removed | Psi, affine removed |
|---|---|---|---|---|
| 125 | 1.4e-3 | 1.3e-1 | 1.1e-1 | 7.0e-2 |
| 250 | **3.0e-4** | 7.3e-2 | 6.5e-2 | 3.0e-2 |
| 500 | 5.2e-5 | 3.4e-2 | 2.2e-2 | 5.4e-3 |
| 750 | 2.7e-5 | 2.1e-2 | 1.0e-2 | 3.6e-3 |

("Affine removed" subtracts the least-squares uniform bulk shift plus uniform tidal displacement
over the interior. That is what modes much longer than the interior do, and it is nearly
irrelevant to a survey's internal structure.)

**P12 (interior error < 1e-3 at a margin <= 400 Mpc/h; confidence 0.5): passes for the density,
fails for the displacement.**
* The density needs only 250 Mpc/h (3e-4) and is at 5e-5 by 500.
* The displacement is not below 1e-3 at 750 Mpc/h under any of the three measures. Even with
  the affine part removed it is 3.6e-3, and its decay is slow (0.54% -> 0.36% from 500 -> 750).

This is physical, not numerical. The displacement's variance lives at `k ~ 0.01-0.05`
(`int P dk`, not `int k^2 P dk`), so any domain smaller than a few Gpc/h is missing displacement
structure the interior genuinely feels.

The consequence, per the plan's own rule ("if > 1 Gpc/h, the pole set needs an IR cutoff tied to
the survey size"): **the aperiodic coarse level cannot get Psi's lowest-k content from a margin
alone.** The natural route is the plan's own escape hatch in N4c. Those very-long modes are
exactly the band the Wiener solve constrains, on the survey-scale grid, with the window
infrastructure that already exists. Hand them to a third, coarsest level covering the survey plus
a Gpc-scale margin at a far coarser spacing (a mode at `k < 0.02` needs only `h ~ 40` Mpc/h). Do
not attempt to buy them with fine-coarse-grid margin.

**Caveats.** One noise realisation. The reference is itself a finite (3 Gpc/h) periodic box, so the
750 Mpc/h row is a lower bound on the true error against an infinite universe. Only the linear
coarse level was tested; the 2LPT Poisson coarse level has the same `1/k^2` range and will behave
like Psi.

## G6 at the production coarse settings

G6 was re-run in float32 at 1 Gpc/h, 512^3, with the Tucker rank-12 kernel and 12 V-cycles, the
settings the N3 benchmark used (ledger `G6_f32_tucker12_ncyc12`). It passes: delta `|dP|` 4.5e-4,
`1-r` 1.3e-7; Psi 4.6e-4, 3.6e-5. G7 is exact.

## Figures and the DC mode

`investigations/plot_fftfree_vs_fft_ic_z0.py` uses the production-benchmark fields, with the same
white noise, the same `run_chunk` dynamics and the same collapse+RSD painting in both arms:
* `results/p_suite/fftfree_vs_fft_ic_z0_slices.png` shows 8 Mpc/h slabs perpendicular to the LOS
  for `delta_L`, z=0 matter and z=0 galaxies. Columns: FFT | FFT-free | full difference |
  difference at `0 < k <= 0.3`.
* `results/p_suite/fftfree_vs_fft_ic_z0_fourier.png` shows the per-shell `P(k)`, `P_free/P_FFT - 1`
  and `1-r`, aggregated before the ratio. The DC-removed arm is overlaid.
* `results/fftfree_vs_fft_ic_z0_summary.json` holds the numbers.

Read the full-difference column as the band edge. The `delta_L` difference has 4.3% of the field
rms, entirely from modes above `0.65 k_Nyq` (-2.6% and -11% power in the last two shells). The
`k <= 0.3` difference is 2.8e-4 of the band-limited rms. Matter and galaxy differences concentrate
on filaments and knots: 3.4e-3 and 4.0e-3 of the rms over all k, and 7.4e-4 and 1.3e-3 at
`k <= 0.3`.

Shell numbers (30 log shells), FFT-free against FFT:

| field | `max|P-1|`, `k<=0.3` | `max(1-r)`, `k<=0.3` | `max(1-r)`, `k<=0.65 k_Nyq` |
|---|---|---|---|
| `delta_L` | 5.9e-4 (lowest 3 shells, 6-12 modes; 1e-4 above k = 0.02) | 1.2e-7 | 3.5e-7 |
| matter, z=0 | 5.8e-4 (shell of 6 modes; smooth -1e-4 trend) | 4.7e-7 | 1.2e-5 |
| galaxies, z=0 | 1.8e-3 (0.38e-3 with DC removed) | 1.0e-6 | 1.3e-5 |

`fftfree0` timing is identical to `fftfree` (forward pass 105.4 s). Note for relaunching the bench:
the psi2 stage needs a 16.6 GiB temporary, and on this node it OOMed with the default BFC allocator
(with and without preallocation) until `XLA_PYTHON_CLIENT_ALLOCATOR=platform` was set.

# Third round: the IR level (user plan, step A)

The user's framing was that N4a's displacement failure and the chunk-mean offset are one problem:
the IR sector below k ~ 0.02 cannot be made locally. **That turned out half right.** The Psi margin
failure is IR. The chunk-mean offset was not: it was a k = 0 bug.

## IR0 -- the chunk mean of delta_L (`tests/gates/ir0_chunkmean.py`, ledger `IR0`, `IR0_fix`)

**The offset was a bug at exactly k = 0.**
* `multilevel.apply_coarse` projected the mean out of every solve, so C(0) = 0.
* The fine operator's own response to a constant is R(0) = +30.526, where the target is T(0) = 0.
* The synthesis therefore put 30.526 x mean(eps) into the box mean. The ratio is 30.53 on all four
  seeds; std 30.5/sqrt(N) = 2.6e-3 at 512^3.
* The fitted symbols do go smoothly to zero as k -> 0; only the single k = 0 mode was wrong.

**Fix.** `CoarseSpec.dc = -R(0) F^{-3/2}` is applied to mean(eps_lo). The total response at k = 0 is
now -3.6e-15.

**Chunk means match the exact target.** With the DC removed, the chunk means of the synthesised
delta_L match the exact FFT target on the same noise to 1.1e-4 / 6.7e-5 / 6.3e-5 of their own std,
for chunks of 125 / 250 / 500 Mpc/h (4 seeds, 2048 / 256 / 32 chunks). Their variance agrees with
the closed-form box sum (1/N) sum_k T^2 |W_c|^2.

**The infinite universe.** Compared with the continuum integral of P W^2, a periodic 1 Gpc/h box
holds all of a 125 or 250 Mpc/h chunk's mean variance, but misses 5% of a 500 Mpc/h chunk's. That
5% is the part an IR level must supply.

**Production check (the user's third gate).**
* The N3 arm rerun with the fixed multilevel (`fftfree1`) paints a galaxy mean of 1.06673615, equal
  to the manually demeaned arm to 6e-12.
* The FFT arm is 1.06694; the arm before the fix was 1.06554.
* So the count offset drops from 1.3e-3 to 1.9e-4. The remaining +0.01-0.06% in delta_g power,
  rising with k, is the band-edge deficit.

**Why it looks like physics.** Galaxy counts respond to a uniform delta_L shift with
d ln N / d delta_bar = 0.86 (-0.131% for -1.53e-3), a Lagrangian bias. A PHYSICAL chunk mean would
act the same way. The tracer is therefore right to respond; the spurious part was only the k = 0
value of a periodic box.

## IR1 -- is one zero-padded FFT the right IR level? (`tests/gates/ir1_padded_fft.py`, ledger `IR1`)

**Setup.** The coarse band is split smoothly:

    T - R = (T - R) S + (T - R)(1 - S),    S = exp(-(k/k_s)^2)

The IR part is one FFT at h_ir = 31.25 over a domain with its own margin, zero-padded x2 (open).
The remainder uses a small periodic box, as N4a did. Both use exact spectral operators, against a
3 Gpc/h truth.

**A first version was wrong.** It applied the full T up to the coarse Nyquist. The sharp cube-edge
cutoff rings, and gave a k_s-independent 1-2% "remainder" error that production never has, because
the fine operator R carries the high k. Corrected to the coarse band (T - R).

**Remainder (Psi, units of the total rms).** Registered target: < 1e-3 at m <= 250 Mpc/h.

| k_s | m = 125 | 250 | 500 |
|---|---|---|---|
| 0.02 | 8.0e-3 | 1.8e-3 | 3.5e-4 |
| 0.03 | 2.3e-3 | 7.7e-4 | 1.6e-4 |
| 0.05 | 8.4e-4 | 2.7e-4 | 6.4e-5 |

**IR part.**
* Its error is set by the IR domain's OWN margin: 4.6e-2 at 500 Mpc/h and 1.0e-2 at 1000,
  independent of k_s.
* Open boundaries beat periodic only by ~20%.
* The restriction/prolongation floor grows with k_s: 7e-5 (0.02), 7e-4 (0.03), 7.5e-3 (0.05).

## IR2 -- the IR domain's own margin (`tests/gates/ir2_ir_domain.py`; killed at M = 4 Gpc/h, k_s = 0.02 rows complete)

On the IR grid alone, against a 16 Gpc/h truth, interior 500 Mpc/h (k_s = 0.02, open):

| IR margin (Gpc/h) | Psi | bulk removed | affine removed | bulk error (Mpc/h) |
|---|---|---|---|---|
| 0.5 | 3.8e-2 | 1.9e-2 | 3.9e-3 | 0.34 |
| 1 | 2.0e-2 | 5.2e-3 | 1.5e-3 | 0.19 |
| 2 | 2.3e-2 | 1.4e-3 | 1.5e-4 | 0.24 |
| 3 | 1.5e-2 | 7.5e-4 | 4.8e-5 | 0.15 |

* Tides (affine removed) converge fast.
* The displacement with the bulk removed passes 1e-3 by a 3 Gpc/h margin, which is cheap at h_ir.
* **The bulk flow does not converge at any margin.** It comes from the largest modes. In inference
  it is a free prior draw (a uniform shift); treat it as a separate item, not as margin.

## irlevel.py -- the production form (`hyppm/ic/irlevel.py`)

    T = R  (fine)  +  [T (1 - S) - R]  (coarse multigrid, band refit)  +  T S  (IR, one FFT at h_ir)

* **k = 0.** IR(0) = 0, and the coarse level carries -R(0).
* **One noise field.** The IR noise is the fine noise restricted two further coif3 levels, so all
  three levels see one white-noise field.
* **Passband.** The cascaded passband of the whole restriction/prolongation chain is divided out
  of the IR symbol.
* **Band refit.** `irlevel.fit_coarse_band` fits T(1 - S) - R with poles screened only out to 3/k_s.
  It must measure its error (and weight its least squares) against the FULL target
  (`fit_coarse(norm_fn=)`). Otherwise the weight 1/T(1 - S) diverges as k -> 0: the first IR3 run
  gave fit errors of 3.4e-2 instead of ~1e-4.
* **The one FFT.** It is a deliberate, scoped exception, applied once per pass at survey scale.

## IR3 -- G6 with three levels (`tests/gates/ir3_three_level.py`, ledger `IR3_ks*`)

| k_s | poles/decade | poles | delta \|dP\| | Psi \|dP\| | Psi 1-r | result |
|---|---|---|---|---|---|---|
| 0.02 | 3 | 9 | 4.4e-4 | 5.6e-4 | 3.6e-5 | PASS |
| 0.03 | 3 | 8 | 5.1e-4 | 1.16e-3 | 3.7e-5 | FAIL (lowest shell) |
| 0.03 | 5 | **13** | **3.4e-4** | **4.6e-4** | 3.7e-5 | **PASS** |
| 0.04 | 5 | 12 | 6.7e-4 | 1.9e-3 | 2.5e-4 | FAIL (IR grid floor) |

* **Why 5 per decade.** At 3 per decade the worst-direction symbol error at k < 0.1 is 9e-4, and
  power doubles it. At 5 per decade it is 4.4e-4. Extending the screening range to 8/k_s gives a
  similar symbol error but a longer operator range.
* **Not the IR grid.** h_ir = 15.6 gave an identical number at k_s = 0.03 and 3 per decade.
* **Box mean** is 0 in every run.

## IR4 -- N4a re-run with the IR level (`tests/gates/ir4_margin.py`, ledger `IR4_ks*_ppd5`)

This measures the band operator's own margin error. The IR field is identical in reference and test.

| k_s | m = 125 | 250 | 500 | 750 Mpc/h |
|---|---|---|---|---|
| (N4a, no IR) | 1.3e-1 | 7.3e-2 | 3.4e-2 | 2.1e-2 |
| 0.03 | 2.1e-3 | **6.3e-4** | 1.1e-4 | 2.2e-5 |
| 0.04 | 1.1e-3 | 3.5e-4 | 3.4e-5 | 1.5e-5 |

**The registered target passes:** Psi < 1e-3 at 250 Mpc/h (k_s = 0.03), a 100x improvement over N4a.

**Chosen configuration:** k_s = 0.03, band refit at 5 poles/decade (13 poles), IR grid h_ir = 31.25,
IR domain margin >= 3 Gpc/h, bulk flow left free.

## psi_2 coarse Poisson at Tucker rank 12 (`investigations/fftfree_psi2_speed.py`, `results/ic_gates/psi2_speed.json`)

**Accuracy.** Against the exact FFT psi_2 on the same S2:

| variant | \|dP\| | 1-r |
|---|---|---|
| dense, 16 cycles | 1.1e-4 | 3.4e-6 |
| Tucker-12, 16 cycles (now the bench default, FB_NCYC2) | 1.1e-4 | 3.4e-6 |
| Tucker-12, 12 cycles | 2.5e-4 | 3.4e-6 |

**Cost.**
* The coarse solve drops from 0.60 s to 0.27 s. The stage is dominated by neither part.
* The fine Poisson operator alone takes 0.15 s when measured in isolation. Inside the stage it
  measured 0.3-0.9 s, depending on how many arrays were alive.
* **Stage timings under `XLA_PYTHON_CLIENT_ALLOCATOR=platform` are not reliable.** That allocator
  does a cudaMalloc/cudaFree of an 8 GiB temporary on every call. The fix is to shrink the stage's
  16.6 GiB temporary so the caching allocator fits; that is open.

## Open from this round

* The 6 Gpc/h coarse-cost measurement failed: the Tucker kernel's loop form holds ~2R full fields,
  44.6 GiB at 768^3. It needs x-slabs.
* The IR1/IR3 coarse-timing ratios (1.3-3x) were measured under the platform allocator and are not
  quotable.


---

## Matched comparison in the production forward, and the FFT-free default (2026-10-19)

`investigations/compare_ic_fft_vs_fftfree.py` (record `results/compare_ic_fft_vs_fftfree.json`; fields on
`/pscratch/sd/c/cjacobus/hyppm_runs/ic_compare/`): ONE C = 512 (+32) chunk over the periodic 1 Gpc/h box, the SAME white
noise, the same production forward (CIC N-body from 2LPT at a = 0.1, 12 steps; HEFT at its reference coefficients; BFC
allocator); only `LH_IC` differs. Reference = `LH_IC=fft` (exact by construction). k-resolved over the whole box, power
aggregated per shell first; bins k = 0.006-0.02-0.05-0.1-0.2-0.3-0.45-0.6-0.8-1.05-1.3-1.61 h/Mpc.

| field | abs(P_ff/P_fft - 1), k <= 0.8 | 1 - r, k <= 0.3 | 1 - r, 0.6-0.8 | above 0.65 k_Nyq (1.05-1.61) |
|---|---|---|---|---|
| delta_L | <= 3.3e-4 | <= 1.2e-7 | 2.4e-8 | P -1.6% / -10%; 1 - r 2e-5 / 4.5e-4 |
| psi_1 | <= 3.1e-4 | <= 2.4e-7 | 3.6e-5 | P -0.2% / -13% |
| psi_2 (the FFT-free 2LPT branch) | 0.1-0.5% low k, -1.9% at 0.6-0.8 | 4e-4 - 1.8e-3 | 5.1e-3 | P -12% / -46% |
| evolved lightcone matter | <= 2.7e-4 (to k_Nyq: 9e-4) | <= 6e-6 | 5.4e-5 | 1 - r 3e-4 / 5e-4 |
| HEFT galaxy field | <= 2.5e-4 | <= 1.0e-5 | 1.2e-4 | P -0.2%; 1 - r 7e-4 / 1.3e-3 |
| gradient of a fixed cotangent | <= 0.24% (lowest bin -1.2%) | 1.2-2.2e-3 | 3.3e-3 | P -0.5% / -15% |

**Absolute check (both):** sigma_8 0.8333 against the band-limited 0.8340 (0.9992); band power 0.991 / 0.999 / 1.001 / 1.000 at
k = 0-0.1 / 0.1-0.3 / 0.3-0.6 / 0.6-1.05, and 1.000 (FFT) vs **0.937** (FFT-free) at 1.05-1.61 -- the fine fit ends at 0.65 k_Nyq
by design (G1). The evolved fields inherit that cut only weakly (matter 1 - r <= 5e-4 even at 1.3-1.6). psi_2's 1e-3-level
decorrelation is the FFT-free 2LPT's band-optimised tidal derivative (G10, which captures 99.9% of the 2LPT correction after
evolution); it is down by ~(psi_2/psi_1)^2 in the evolved field.

**Cost (warm, one A100):** FFT-free, production full device mode: 12.1 s forward + 14.6 s gradient. FFT: 25.6 + 35.7 s (BFC),
27.4 + 38.6 s (platform) -- the FFT path has no device-resident mode, so it also pays host round trips throughout (N-body + paint
9.5 vs 5.9 s forward, 15.6 vs 8.1 s backward). The IC itself, forward: FFT global synthesis 2.75 s + window cuts from the host
1.5 s, against ~1.6 s for the whole FFT-free IC. A same-mode cost pair could not be run: the FFT-free path in HOST mode
(`LH_DEVCACHE=off`) OOMs at C = 512 under both allocators (34 GiB request; device modes are its production path).

**Bug found and fixed: the `LH_IC=fft` gradient was wrong.** FD check (`lightcone_hmc_mosaic check 128 32`, one chunk):
adjoint -4.28e3 against a converged FD +1.34e4. `grad_through` collects the window psi cotangents already in field layout
(unparts) and the FFT branch applied `unparts` a SECOND time before the overlap-add, scrambling the components. Fixed: FD
1.34e4 vs adjoint 1.34e4, rel 1.9e-3 at h = 0.003 (FFT-free: 3e-5). Production was never affected (the driver forces
`LH_IC=fftfree`); every gradient taken with the old code default (`fft`) -- benches and diagnostics that did not set `LH_IC` --
was wrong.

**Default (user decision, 2026-10-19): `LH_IC=fftfree`** in `lightcone_hmc_mosaic` (was `fft`; the production driver already
forced it). Everything sharded, device-resident or `LH_LR=lptbc` requires it.

### IC cost against volume, IC stage alone (2026-10-19)

`investigations/bench_ic_volume.py` (record `results/bench_ic_volume.json`): only the IC stage is timed (no N-body), same box
shapes, dx = 1.953 Mpc/h, one A100-80GB, BFC allocator, warm. FFT = the global synthesis of (delta_L, psi_1, psi_2) on GPU 0 and
its `jax.vjp`; FFT-free = the chunked forward + hand-written adjoint in its production device mode.

| volume (Gpc/h)^3 | box | FFT fwd / adj (s) | FFT peak GPU | FFT-free C = 256: chunks, fwd / adj (s) | FFT-free peak GPU |
|---|---|---|---|---|---|
| 0.125 | 256^3 | 0.01 / 0.01 | 1.9 GiB | 1: 0.26 / 1.59 | 13.3 GiB |
| 0.5 | 512^2 x 256 | 0.04 / 0.05 | 6.3 | 4: 1.00 / 6.34 | 19.0 |
| 1 | 512^3 | 0.07 / 0.09 | 12.0 | 8: 2.03 / 12.70 (**C = 512, 1 chunk: 1.44 / 3.71**) | 26.3 |
| 2.25 | 768^2 x 512 | 0.18 / 0.25 | 26.5 | 18: 3.93 / 28.73 | 44.6 |
| 4 | 1024^2 x 512 | 0.28 / 0.38 | 46.6 | 32: 7.04 / 51.53 (C = 512: OOM under BFC, full mode) | 70.4 |
| 8 | 1024^3 | OOM (one GPU) | -- | host OOM at the 57 GB allocation cap | -- |

* **On one GPU the FFT IC is ~20-30x faster forward and ~40-140x faster in the adjoint** (C = 512 / C = 256 chunks). Both scale
  ~linearly with volume (FFT ~0.07 + 0.09 s per (Gpc/h)^3; FFT-free ~1.4 + 3.7 s per (Gpc/h)^3 at C = 512, ~1.8 + 12.8 at C = 256,
  whose 392^3 windows carry 3.6x halo volume against 2.0x at C = 512).
* **The FFT path's limit is memory, not time:** ~12 GiB of GPU per (Gpc/h)^3, the whole box on one device -- ~5-6 (Gpc/h)^3 per
  80 GB GPU at this dx (8 failed), no sharding across GPUs or nodes. The FFT-free path's memory is set by the chunk, not the volume.
* **What made the full model faster with FFT-free ICs (12.1 + 14.6 vs 25.6 + 35.7 s at 1 (Gpc/h)^3) is the device-resident
  mode it enables, not the IC kernel.** An FFT IC wired into device mode would be the fastest single-node option up to ~5 (Gpc/h)^3,
  but it is a global FFT outside the sanctioned list (CLAUDE.md) and does not shard: a user decision, not done.


## 2026-10-24: hand-written Pallas passes for the fine synthesis (opt-in `SEPCONV_PALLAS=1`)

The two major-axis passes of `synthesize_fine` and of `fine_linear`'s explicit transpose through `hyppm/gravity/split/pallas_conv.py`
(Triton backend): C = 512 pass-2 window fine synthesis 529 -> 388 ms, transpose 979 -> 680 ms; values at float32 roundoff; end to end
-6% gradient at C = 512 (and -9% with the short-range kernels too); the C = 512 chunk peak +0.7 GiB. Details and gates:
PM_CONVOLUTION_DESIGN.md "The same kernel in the FFT-free IC's fine synthesis". Not default.
