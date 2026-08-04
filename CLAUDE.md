# HYP-PM

Hyperbolic residual gravity solver built on DISCO-DJ. See DESIGN.md for the original (Trial 1)
spec and RESULTS.md for how the design evolved since.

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
`operators.gradient` remains production. The correct response to `u*cot(u)` is a finer mesh or
restricting the quoted k-range, not a stencil swap -- quote P(k)/r(k) results to
`k<=k_Nyquist/2` going forward** (the previous `k<0.75` convention extends PAST
`k_Nyquist=0.603` for this config, into a range where the force is identically zero and any
quoted deviation there is inflated by unrepresentable modes, not a real discrepancy).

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
  bins, not a resolution-dependent breakdown of the tiling mechanism itself. **Leading candidate
  (unconfirmed): sample variance, not a real effect.** The lowest k-shell has very few independent
  modes (noisiest point in any P(k) by construction), AND "same SEED=0" across different
  `RES_SUPER` does NOT guarantee the same large-scale Fourier phases (`with_ics(white_noise_space=
  "real", seed=0)` draws a resolution-sized real-space array; changing RES_SUPER reshuffles the
  specific low-k phases even at fixed seed) -- 128/256/512 are effectively three independent draws
  of the largest-scale modes, not the same structure at finer sampling. Would need a second seed
  at 512 to confirm. **The 128->256 "chunking is stable/improves with resolution" finding stands**;
  do not treat 512's k<0.1-BINNED headline number as evidence against it without accounting for
  this single-mode concentration -- see RESULTS.md "twenty-second session" for the full numbers,
  images, and the (nontrivial, three-distinct-memory-walls-plus-one-code-bug) engineering path to
  getting 512 to run at all on available hardware.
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

## Non-negotiables
- Static regular mesh only. Never add mesh deformation, metrics, or limiters.
- Force is always split -- never feed BullFrog an unsplit retarded force (breaks ZA consistency).
  Either split above satisfies this; do not remove the split itself.
- CIC deposition only. Never use NUFFT -- it is a global spectral op.
- No dark energy, no second field, no lightcone, no multi-GPU in Trial 1.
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

## Conventions
- Comoving units, conformal time eta in h^-1 Mpc, c = 1, DISCO-DJ normalisation grad^2 phi = delta.
- float64 for gates (JAX_ENABLE_X64=1), float32 only for timing benchmarks.
- Field solver functions are pure and jit/scan-able. No global state.
- Outputs go to $HYPPM_OUT. Gate results are committed as JSON, not left on $SCRATCH.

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
