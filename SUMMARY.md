# HYP-PM: Scientific Summary

A condensed narrative of the project's motivations, constraints, roadblocks, and discoveries.
For full detail see `DESIGN.md` (the founding spec) and `RESULTS.md` (the complete,
chronological session-by-session log this document summarizes).

## 1. Principal motivation

The founding question (`DESIGN.md`, "Trial 1"): **can a strictly local, explicitly
time-stepped hyperbolic (damped-wave / telegraph-equation) field solver reproduce the
accuracy of the standard elliptic (FFT Poisson) gravity solve used in N-body cosmology,
at competitive cost, when built on top of DISCO-DJ's existing BullFrog integrator, CIC
deposition, and LPT machinery?**

This is not pursued for its own sake. An FFT Poisson solve is a *global* operation — every
mode couples to every other mode instantaneously — which is exactly what makes it accurate
but also what makes it resistant to two things a purely local, finite-domain-of-dependence
field solver could offer for free:

1. **Causal/temporal-blocked chunking.** A hyperbolic equation has a genuine finite domain
   of dependence (bounded by the field's own propagation speed `cs`). If gravity itself is
   computed this way, spatial chunks of a simulation could in principle be evolved
   independently, exchanging only local ghost information — the kind of nearest-neighbor
   communication pattern that scales to distributed/multi-GPU hardware far better than a
   global FFT's all-to-all transpose.
2. **Non-periodic, open domains.** A local solver does not require a periodic box the way
   an FFT does — it can be run on an open sub-region of a much larger volume, communicating
   with its surroundings only through a boundary layer, which is exactly the tiling
   primitive a large lightcone simulation needs.

Trial 1's scope was deliberately narrow: validate the local solver's *accuracy* against the
elliptic reference, on a single GPU, periodic box, no dark energy/lightcone/multi-GPU yet.
Those capability claims (chunking, open domains) were explicitly deferred to "Trial 2" —
but, as described below, ended up being tested far earlier than planned, because they turned
out to be the actual point.

## 2. Architecture constraints

Set down in `DESIGN.md` and never relaxed (see `CLAUDE.md`'s "Non-negotiables"):

- **Static regular mesh only.** No moving/deformed mesh or metrics, ever.
- **The force must always be split** between an analytic/elliptic-consistent channel and a
  local hyperbolic residual — never feed BullFrog an unsplit retarded force directly.
  BullFrog's own `(alpha, beta)` integrator weights are derived assuming an *exact*,
  instantaneous elliptic relation `nabla . A = -delta`; a retarded solver instead produces a
  k-dependent correction that cannot be absorbed into those scalar weights. (This
  requirement was later satisfied in three structurally different ways — see below — but
  never dropped.)
- **CIC deposition only.** No NUFFT or other global spectral deposition scheme.
- **No dark energy, second field, lightcone, or multi-GPU** in Trial 1.
- **The field solver must be bit-reversible**: every `step` needs an exact algebraic
  `step_inverse`.
- **The local/residual force channel must use a local (central-difference) gradient**,
  never an FFT/spectral derivative — that would reintroduce the global operation the
  channel exists to avoid.
- Reuse DISCO-DJ's existing, validated machinery (BullFrog integrator, CIC deposit/gather,
  nLPT recursion relations, FFT Poisson solve for ICs, DISCO-EB) unmodified wherever
  possible, rather than re-deriving it.

A standing methodological rule was added midway through the project after three independent
false conclusions were traced to the same mistake: **every accuracy claim must be reported
k-resolved in the science band**, never as a single integrated real-space scalar (rel_rms,
raw RMS residuals, etc.). Real-space scalars are dominated by small-scale phase chaos that a
lightcone's actual science use case does not depend on, and are diagnostics only.

## 3. The scientific journey

### 3.1 Founding implementation and first gates

A 5-gate test ladder was designed to validate the architecture incrementally: **A**
(operator spectrum sanity), **B** (retardation error vs `k_split`), **C** (split-force
BullFrog consistency vs 3LPT/4LPT), **D** (bit-reversibility), **E** (field-level accuracy
vs a monolithic FFT reference). The first implementation used an **order-based split**:
an analytic 2LPT force supplied the long-range/base channel, and the hyperbolic solver
carried only the residual beyond 2nd order.

Gate C caught a real sign-convention bug immediately: DISCO-DJ's internal kernel convention
carries a sign opposite to the source paper's literal notation, which had propagated a
spurious minus sign through the 2LPT force-split and initial-momentum code. Gates A and D
passed cleanly once fixed; B and E did not, and became the subject of several sessions of
diagnostic work.

### 3.2 The order-based split's long, ultimately fatal, diagnostic arc

Gate B's comparison formula in `DESIGN.md` turned out to be incomplete — it omitted the
damping term's own contribution to the retardation error, which in practice *dominates* the
error budget by 1-2 orders of magnitude. Gate E's discrepancy was root-caused to ordinary
CIC aliasing from a particle-grid/field-mesh resolution mismatch at low k, not a genuine
force-accuracy defect there.

But a more fundamental, higher-k, late-time problem persisted no matter what was tuned:
an O(1) phase mismatch (`1-r(k)` up to 0.71 at `k=0.75`, `z=0`) against an independent FFT
reference. An exhaustive sequence of negative-hypothesis tests — sound-speed, damping,
gradient order, mesh resolution, time resolution, the analytic force's own coefficients, a
`cs -> infinity` elliptic limit, a fully spectral residual channel, an N_p scan — ruled out
every tunable parameter as the cause, and briefly suggested the discrepancy was simply
"textbook COLA-ceiling" chaos, an unavoidable feature of comparing two structurally
different nonlinear gravity solvers.

The real cause, found in the sixth session, was architectural, not numerical: **the split
does not telescope.** Poisson's equation is linear in the density, so the only *exact*
decomposition of the force is `G[delta_actual] = G[delta_2lpt] + G[delta_actual -
delta_2lpt]`. But the production analytic channel supplies only `A_2LPT`, the 2LPT
expansion's own *truncation* of `G[delta_2lpt]` — not the full elliptic solve of the 2LPT
density itself. The residual channel is therefore missing every higher-order LPT term,
which is O(1) at late times, not a small correction. This reframed the earlier ablations as
*confirming* evidence, not dead ends, and closed the order-based split's story: it is a
sound diagnostic tool but not a viable production architecture.

### 3.3 Pivot 1 — the range-based split, and its resolution

The fix was to split the *Green's function* by spatial range instead of the density by
perturbative order: `G_long(k) = G(k) exp(-k^2 r_s^2)`, `G_short(k) = G(k)[1 -
exp(-k^2 r_s^2)]`, which sum to `G` **identically** for any density — no truncation, no
telescoping problem, and BullFrog's exact elliptic relation holds by construction.

This architecture then had its own multi-session refinement arc: choice of long-range
filter shape (screened `k^-2` vs squared-screened `k^-4` kernels), a DISCO-DJ
axis-reversal bug found and confirmed harmless, and — most consequentially — an
**anisotropic-error investigation that initially misattributed the dominant residual to the
Laplacian symbol**, when it was actually a mismatch between the long channel's spectral
gradient and the short channel's local finite-difference gradient. The resolving discipline
(later applied everywhere): **configure any comparison reference to the exact same discrete
operators — both Laplacian and gradient symbols — as the thing being tested**, so measured
differences reflect real solver behavior, not incidental discretization mismatch.

This produced the project's first genuinely decisive result: a **three-way decomposition**
— DISCO-DJ's true spectral reference, a *monolithic* force built from the split's own
matched operators, and the split itself. Split error alone (split vs matched-monolithic)
was machine precision (`1-r ~ 1e-8` to `1e-10`); the entire remaining gap against the true
spectral reference was the ordinary, bounded finite-difference-vs-spectral-gradient
systematic every FD-gradient PM code carries. **This decisively answered Trial 1's founding
question**: yes, a strictly local force solver reproduces the elliptic solve, to a
machine-precision completeness floor.

A separate but important defect surfaced along the way and was deliberately *not* shipped:
a staggered/face-centered gradient variant, tried to get an even more accurate shared
operator, broke exact momentum conservation (a nonzero mean force at step 0). Following the
project's own rule — no new force computation is trusted dynamically until
`assert_momentum_conserved` passes — it was parked rather than debugged further, given the
complexity/benefit tradeoff.

### 3.4 The cost problem — correctness without the payoff

The range-based split's long channel still used a full fine-mesh FFT every step — exactly
the global operation the whole architecture was meant to avoid. Three further sessions
built out the machinery to make it cheap: a static aliasing budget showing a single coarse
mesh's Green's-function tail is *not* adequately suppressed alone; a telescoping-bands
scheme that recombines exactly but introduces fresh, uncorrelated CIC-aliasing noise per
band unless density is passed between bands via a proper restriction operator; a
Hann-windowed-sinc local FIR restriction operator that matches an exact FFT-restriction's
field-level accuracy at every k tested; and a genuine, independent momentum-conservation
defect in the restricted/telescoped force (`|mean(A)|/RMS(A) = 1.2e-4`, distinct from the
staggered-gradient defect above), fixed by recognizing that **momentum conservation requires
prolongation to be the exact linear-algebra adjoint of restriction**, not merely a
field-accurate substitute.

All three correctness axes — statics, momentum, full 6-step dynamics — came back solid.
**The cost measurement did not.** The telescoped path was 3-4x *slower* than the plain
fine-mesh-FFT split at every resolution tested, and the gap widened with scale, because the
restriction/prolongation implementation was a dense O(n^2) circulant matmul that did not
exploit the kernel's own compact support (the correct O(n * kernel_width) implementation was
blocked by an unrelated cuDNN environment failure on the available node). The architecture's
entire reason for existing — making the long channel cheap — was, at that point, squarely
unproven and, as measured, false.

### 3.5 Pivot 2 — the strategic reset: cs = c, delete the split

A user critique reframed the whole program at this point: the split existed *only* because
`cs << c` had been chosen (to reduce field-substep count), which made retardation error
large at low k, which forced the long/short split in the first place — and every open
problem chased over the preceding several sessions (aliasing, restriction, prolongation,
telescoping cost) descended from that one original choice. Separately, flops were never the
argument for this architecture to begin with (a point made explicitly much earlier in the
project) — the unique claims a local hyperbolic solver can make that no elliptic solver can
match at *any* cost are non-periodic domains and a genuine finite domain of dependence,
neither of which had actually been tested yet.

At `cs = c`, the retardation error the whole split existed to control is negligible
everywhere above the box fundamental — verified empirically, not just from the formula.
`driver.run_no_split` sources the hyperbolic solver directly from the real CIC-deposited
density, no analytic force, no split, no coarse meshes, and reproduces the monolithic
elliptic solve to `max(1-r(k)) = 2.4e-7` — dramatically better than either split
architecture ever achieved, with none of their machinery. This became, and remains, the
project's leading architecture.

### 3.6 Sharpening the actual capability claims

With the "why does this even work" question closed, the two capability claims motivating
the whole project (Section 1) were tested directly and split apart — one survived, one
didn't, and a third, more important one emerged in its place:

- **Nearest-neighbor temporal-blocking parallelism — validated.** A two-chunk causality
  test demonstrated a genuine finite domain of dependence: splitting a periodic box into two
  independently-evolved chunks with a deliberately wrong boundary condition still reproduces
  the correctly-connected reference to floating-point roundoff in each chunk's deep interior,
  even under asynchronous time-stepping schedules. No elliptic/FFT solver can do this at any
  cost.
- **Full-run causal isolation at cs=c — dead.** `cs * eta_total` is fixed regardless of how
  it is sliced into substeps; a naive N_sub scan that appeared to show this failing had
  actually pushed the timestep past the CFL stability bound, which diverges unconditionally
  for reasons unrelated to causality.
- **The real mechanism — buffer decay, not causal isolation.** At production settings the
  field is *relaxing to the elliptic solution every step*, which is not a weaker result — it
  is exactly the property that licenses ordinary elliptic-style buffered domain
  decomposition (the same trick zoom simulations already use): boundary errors of
  wavelength `lambda` decay into the interior as `e^{-2*pi*d/lambda}`, a far cheaper regime
  to buffer against than genuine wave propagation's `1/r` falloff.
- **Non-periodic domains — demonstrated, positive.** A real 2LPT-ghost-fed open boundary,
  evolved with full production dynamics, shows a genuine monotonic convergence to the true
  (much larger) reference as buffer width grows, crossing below a periodic sub-box's own
  baseline error at modest buffer widths.
- **A tiling-economics scare, and its correction.** An initial rel_rms-based buffer scan
  suggested prohibitive overhead (~37x for 1% accuracy) — but rel_rms was later shown to be
  exactly the kind of real-space scalar the project's own standing rule warns against.
  Re-measured k-resolved in the actual lightcone science band (`k<0.1`), the same data shows
  a **sharp transition, not a gentle power law**: ~1.7-2.7x volume overhead reaches
  sub-0.1% k-space accuracy, not the ~10% rel_rms number alone suggested. This reversal —
  caught by applying the project's own k-resolved diagnostic rule to a result that had
  briefly been treated as settled — is one of the most consequential single findings in the
  project.
- **Extending the demonstration: multi-chunk tiling.** The single-chunk-vs-monolithic test
  was generalized to a full 2x2x2, 8-chunk tiling of a periodic super-box, verified two
  independent ways, and shown to match a single chunk's own accuracy (not degrade with more
  seams) — with a genuine but modest seam signature (elevated RMS near chunk boundaries)
  shown, via its own power spectrum, not to be a coherent periodic artifact. This result was
  confirmed robust across 5 independent IC realizations (error bars on every headline
  number), not a single-seed artifact.
- **Gradient/field-level-inference safety.** Whether the tiled architecture's *gradient*
  (not just its forward output) is trustworthy for HMC/NUTS-style field-level inference was
  initially measured with the same forbidden real-space-scalar metric and appeared to fail;
  re-measured k-resolved and power-weighted (the way a real sampler's gradient actually
  weights information), the tiled model's gradient agrees with the monolithic model's to
  `r(k) > 0.99` throughout the science band — the original "not safe" verdict was retracted.

### 3.7 Refining the leading architecture: a real accuracy fix, a real efficiency fix, and one
decisive negative result

With `run_no_split` established as the leading architecture, a wide-ranging critique proposed
nine further ideas to test, in a specific priority order. Working through them produced one of
the project's more productive single stretches: a real, nearly-free accuracy correction; a major,
previously-invisible efficiency bug; a clean reframing of what "reversibility" actually means for
this solver; and a decisive, well-quantified negative result that closed off a plausible-looking
speed idea.

**The accuracy gap has a nearly-free fix.** The FD-vs-spectral-gradient systematic (`u*cot(u)`,
already understood analytically) turns out to admit a cheap local polynomial correction in the
Laplacian symbol, reusing quantities the solver already computes each step. The first version
regressed slightly in the presence of genuine nonlinear structure; the fix, once properly
diagnosed, was to refit the correction's target against the actually-measured dynamical ratio
(which departs from the pure linear-theory prediction above `k~0.18`) rather than extrapolating
the linear formula past where it holds. The refit correction is a clean win in the k<0.1 science
band and a substantial (though not complete) improvement out to `k_Nyquist/2`, with the mechanism
of both the original regression and the fix independently confirmed, not just observed.

**The efficiency story reversed a standing assumption.** The substep loop — long treated as the
likely cost bottleneck — turned out to already run near memory-bandwidth saturation; the actual
dominant cost (roughly two-thirds of wall time) is CIC scatter/gather. Investigating that surfaced
a much bigger, previously unnoticed issue: `run_no_split`'s outer BullFrog loop had never been
wrapped in `jax.jit` at all — it was a plain eager Python loop dispatching individually-compiled
operations. Wrapping it gives a real speedup, but a use-case-conditional one: several-fold faster
for repeated evaluation at a fixed configuration (multi-seed runs, or a future inference sampler
re-evaluating the same forward model), but *slower* for a single one-off run at small scale, where
the upfront compile cost isn't amortized. At real production scale, this caveat evaporates: the
compile cost becomes a small fraction of total wall time (see below).

**Reversibility was reframed, not just re-measured.** A request to convert the float32-vs-float64
reversibility question from a judgment call into a direct measurement uncovered something
larger than expected: chaining the field solver's own step-inverse across many steps is
*exponentially* unstable — in both precisions equally, worse even than the float32 case's own
outright numerical failure. This is not a precision artifact; it is the necessary corollary of a
fact the project had already established for an unrelated reason (the forward recursion is
provably contractive, hence its exact inverse is provably expansive). Single-step reversibility —
the actual non-negotiable this project has always tested — is completely unaffected; what this
rules out is ever treating multi-step chain-inversion as a memory-saving alternative to
checkpointing for gradients, confirming a practice this project had already adopted for other
reasons was the only viable one all along.

**The tiling buffer's missing-particle problem has a better fix than more buffer.** Rather than
diluting the effect of particles streaming out of a chunk's edge with a wider (more expensive)
buffer, resetting the outermost shell's particles to their 2LPT prediction every step — directly
resupplying what's missing, instead of paying more mesh volume to tolerate its absence — beats
the previous buffer-widening fix on both accuracy metrics at *lower* cost. A separate check of the
tiling config's own substep budget found a sharp, one-percentage-point CFL cliff with almost no
graceful-degradation margin (about 9% of substeps can be shaved for free; one point further, the
result silently collapses to something finite-looking but badly wrong, not a clean NaN) — a real,
if modest, exploitable margin, and a cautionary finding about relying on NaN checks alone to catch
this class of failure.

**One promising-looking speed idea failed decisively, for a clean, well-understood reason.** The
superseded coarse-mesh long-range channel's own restriction/prolongation filter is a wide,
compute-heavy kernel; swapping it for a narrow, cheap kernel from the same family used for
particle mass assignment (TSC/PCS) does deliver the hoped-for speedup — even beating the FFT
alternative outright at one resolution — but degrades accuracy by two to three orders of magnitude
in the science band. The mechanism is clean: those kernels are built for sub-cell interpolation,
not for suppressing aliasing before resampling to a coarser mesh, and have essentially no
stopband. The wide kernel's cost was buying something real, not just wasting cycles.

**All of this was combined into a single production-quality driver and demonstrated at scale.**
`jax.jit`-wrapping, the refit composite-ratio correction, and the existing CFL substep schedule
(left untouched — the margin found above wasn't worth trading away) were combined into one driver
and run against DISCO-DJ head-to-head at a 512-cell force mesh (1 Gpc/h box, 6 BullFrog steps) —
the first time this project's demonstration script has used that big a force mesh. Getting the run
to fit on a single 40GB GPU took three distinct memory fixes (avoiding a redundant device copy of
the IC data, DISCO-DJ's own chunking/no-gradient flags, and reverting the particle count to this
project's own established fixed value while keeping the force mesh at the new, larger scale — a
correction to an unstated assumption made earlier in the session, not a workaround). The result:
the corrected driver at this larger mesh is *more* accurate than the uncorrected driver was at the
project's smaller fiducial resolution, exactly as the underlying `u*cot(u)` theory predicts (the
discretization gap shrinks with cell size even before any correction is applied) — comfortably
within 0.3% of DISCO-DJ's own reference throughout the science band, with the cosmic web visually
indistinguishable between the two methods. Separating one-time JIT compile cost from pure
execution time (a direct request, not an assumption) found the full run takes about 69 seconds of
actual computation, with only about 6 seconds of one-time compile on top — comfortably faster
than the previous, uncorrected, eager version of the same computation at the same resolution.

## 4. Major roadblocks

1. **A sign-convention bug that only Gate C could catch.** DISCO-DJ's internal kernel sign
   convention silently disagreed with the source paper's literal notation, and only a direct
   comparison against a real reference (not a unit test of the formula in isolation)
   surfaced it.
2. **An incomplete published error formula.** Gate B's own design-doc formula omitted the
   damping term's contribution to retardation error, which in practice dominated the error
   budget by an order of magnitude — caught only by measuring directly rather than trusting
   the closed-form expression.
3. **The order-based split's fundamental non-telescoping flaw.** Five-plus sessions of
   exhaustive parameter ablation were needed before recognizing that the residual channel's
   O(1) discrepancy was structural (a missing higher-order term), not a tuning problem —
   the single largest architectural dead end in the project, and the reason the entire
   force-splitting strategy was eventually abandoned in favor of `cs=c`.
4. **Discretization mismatch masquerading as a split defect.** The range-based split's
   amplitude error was initially misattributed to the Laplacian operator; it was actually a
   gradient-symbol mismatch between the long and short channels, resolved only by
   deliberately matching every operator in the comparison reference to the operator under
   test.
5. **Momentum conservation as a silent, structural failure mode — twice.** Both a
   staggered-gradient variant and a restriction/prolongation-based telescoped long channel
   independently broke exact momentum conservation in ways that were correctness-invisible
   at the field level but caught by a dedicated standing test; the second was root-caused and
   fixed (prolongation must be restriction's exact adjoint), the first was parked.
6. **A cost architecture that never delivered its cost win.** Three sessions of correctness
   engineering (aliasing budget, telescoping, local restriction, momentum fix) produced a
   fully correctness-validated coarse-mesh long channel that was 3-4x *slower*, not faster,
   than the naive fine-mesh-FFT version — an implementation-complexity problem
   (non-compact-support dense matmul, blocked cuDNN path) that was never resolved and directly
   motivated abandoning the whole force-split strategy.
7. **Real-space scalar diagnostics repeatedly produced false architectural verdicts.** Three
   separate times (an integrated-vs-differential P(k) comparison, a cumulative-vs-per-bin
   r(k) comparison, and a rel_rms-based tiling-economics scan), a single real-space or
   integrated-statistic summary reversed sign once re-examined k-resolved in the actual
   science band — the most expensive of these briefly declared the entire tiling strategy
   uneconomical before being corrected. This is now a permanent, enforced methodological rule.
8. **Chaos/phase decorrelation as a recurring confound.** Comparing two structurally
   different nonlinear gravity solvers (or the same solver via different code paths) produces
   genuine, physical phase divergence that grows with structure formation — a real property
   of gravitational chaos, but one that repeatedly needed to be distinguished from actual
   implementation bugs, most recently in finite-difference JVP tests where it made a
   naive numerical-derivative estimate simply not well-defined.
9. **Hardware ceilings on a single GPU.** Multi-chunk gradient-assembly (full backward-mode
   VJP through the tiled pipeline) repeatedly hit memory limits (16GB and 11GB nodes both
   OOM before completing a single BullFrog step's backward pass) even after a `jax.checkpoint`
   refactor: this remains open, blocked on a >=32GB node, not a code defect.

## 5. Major discoveries

1. **A strictly local hyperbolic field solver reproduces the elliptic (FFT Poisson) solve
   to machine precision**, once operator-symbol matching is done correctly — the project's
   founding hypothesis, decisively confirmed (via the split/discretization decomposition,
   and later dramatically exceeded by `run_no_split`'s `1-r ~ 2.4e-7`).
2. **The FD-vs-spectral-gradient gap every finite-difference PM code carries has a closed
   analytic form** (`u*cot(u)`, `u=kh/2`, shell-averaged in 3D) that matches measurement
   almost exactly up to the point nonlinear mode coupling takes over — and a "more accurate"
   gradient (DRP) makes things *worse* in practice, because the standard gradient's high-k
   rolloff incidentally suppresses CIC aliasing that a near-ideal gradient does not.
3. **The Green's-function range split telescopes exactly; the perturbative-order split does
   not** — a clean, general lesson about which decompositions of a linear operator are safe
   to truncate and which are not.
4. **Operator-symbol matching is the single most load-bearing methodological discipline in
   the project**: composing two "equivalent" discretizations (e.g. a central-difference
   gradient applied twice vs a compact Laplacian stencil) does not reproduce the same
   operator, and mismatches here were repeatedly, initially misdiagnosed as physics or
   architecture problems.
5. **Full causal isolation and chunkability are not the same claim, and the weaker one is
   the one that matters.** A field solver that *relaxes to the elliptic solution every step*
   is not "less causal" in a way that hurts it — it licenses ordinary buffer-decay domain
   decomposition, which is cheaper and more broadly applicable than genuine wave-propagation
   causality would have been anyway.
6. **Tiling a lightcone for large-scale-structure science is economical** (~1.7-2.7x volume
   overhead for sub-0.1% k-space accuracy in the science band) — a result that looked dead
   (~37x overhead) under the wrong metric and alive under the right one, now confirmed on a
   full multi-chunk (not just single-chunk) tiling and robust across multiple IC realizations.
7. **A tiled model's gradient is as trustworthy as its forward output for field-level
   inference**, once measured in the power-weighted, k-resolved way a real sampler actually
   uses it — an initially alarming real-space correlation result was a metric artifact, not
   a genuine model-mismatch problem.
8. **The simplest architecture won.** After multiple sessions building increasingly
   sophisticated machinery (order-based split -> range-based split -> telescoped coarse-mesh
   restriction) to solve problems that all traced back to one original parameter choice
   (`cs << c`), removing that choice and deleting the split entirely outperformed every prior
   architecture on every accuracy axis, with none of the accumulated machinery.

## 6. Current status

The leading, validated architecture is `driver.run_no_split` (`cs=c`, no analytic force, no
kernel split, no coarse meshes), correctness-validated on multiple seeds, configurations, and
resolutions, with two committed pytest gates (`tests/test_e4_no_split.py`,
`tests/test_e5_buffer_width.py`). Both split architectures (`forcesplit.py`,
`kernelsplit.py`) are superseded for the elliptic-matching purpose that motivated them but
are retained (moved to `hyppm/attic/`, not deleted) as the right tool if the `cs << c` /
causal-isolation claim is ever revisited.

A combined production-quality driver (`investigations/run_no_split_production.py` — `jax.jit`
wrapping + the refit composite-ratio correction, CFL substep schedule unchanged) is verified and
demonstrated at a 512-cell force mesh (`run_gpc_volume_v4.py`/`plot_gpc_slice_v4.py`), more
accurate there than the uncorrected driver was at the smaller fiducial resolution, and faster in
absolute wall time than the previous eager/uncorrected version at the same resolution (~69s of
execution, ~6s one-time compile, vs the earlier ~86s).

The composite-ratio correction itself is now promoted directly into `hyppm/driver.py`
(`run_no_split`'s new `apply_correction` parameter, default `False` for backward compatibility
with the many existing investigations that treat the uncorrected output as their own baseline) —
the first change this project has made to validated `hyppm/` core code without first duplicating
into `investigations/`, done here because it was an explicit, deliberate promotion decision, not
exploratory work. Verified via a captured pre-edit golden reference (exact match with the
correction off) and against the already-established accuracy numbers (with it on). The `jax.jit`
half of the combined driver remains in `investigations/` only — it is a separate,
use-case-conditional efficiency change (a real win for repeated calls, a loss for a single
small-scale one-off), not something to fold into the default production entrypoint.

Open threads: the literal `L_core in {2000, 3000}` buffer scan (blocked on GPU memory, needs
either a larger node or a `jax.lax.scan` rewrite); multi-chunk gradient-assembly error bars
(blocked on a >=32GB GPU); the two-level nested-ghost construction (untested, no longer
motivated by a decisive Jacobian argument but still a reasonable candidate); a `jax.lax.scan`
rewrite of the outer BullFrog loop for the tiling/gradient pipelines generally; and the
co-designed gradient+Laplacian pair (Nyquist-rolloff-constrained), proposed but not yet built.

## 7. Cost vs. systematic error, every architecture tested, at 1 Gpc/h scale

The table below (full derivation and per-row footnotes in `RESULTS.md`) is the single-page
answer to "which of these is actually worth using": measured or clearly-flagged-as-estimated
wall time for a 1 Gpc/h box, and worst-mode systematic error against the true reference
(DISCO-DJ's own spectral-gradient FFT N-body) wherever that comparison was actually made.
Not every architecture was measured directly against DISCO-DJ — several were only measured
against an internal reference (a matched-operator monolithic solve, or another hyppm
architecture's own output); those rows are marked, and their true DISCO-DJ gap is a *lower
bound*, since hyppm's own FD-vs-spectral-gradient systematic (~0.14-0.24 in P_ratio, present
in every row using a local gradient) generally still needs adding on top. All figures at
`k <= k_Nyquist/2` unless the row's own investigation used a different band.

| Architecture | Status | Time / 1 Gpc/h box | Worst 1-r(k) | Worst \|P_ratio-1\| | vs. |
|---|---|---|---|---|---|
| `run_no_split` (current default) | leading | **67.5s** (1 GPU) | 4.1e-4 | 0.144 | true DISCO-DJ |
| `run_no_split` (res_pm=512, eager, uncorrected) | leading | **85.7s** (1 GPU) | not re-measured | not re-measured | -- |
| `run_no_split_production` (res_pm=512, jit + refit correction) [12] | leading, refined | **69.2s** (1 GPU, excl. ~5.8s one-time compile) | 0.0021 | 0.0409 | true DISCO-DJ |
| `run_kernelsplit_matched` (range split, FFT long channel) | validated, faster | **48.5s** (1 GPU, 1.77x faster) | ~0.003-0.02 | ~0.14-0.24 | true DISCO-DJ |
| `run_kernelsplit_telescoped` (coarse-mesh long channel) | correct, slower | est. >= matched | 0.031 | 0.274 | vs matched, not DISCO-DJ |
| Order-based split (2LPT + residual) | superseded | not benchmarked | 0.715 | 0.48 | true DISCO-DJ |
| Multi-chunk tiling (8-chunk buffered, buf=100) | validated, k<0.1 only | **~121s** (4 GPU) / ~281s (1 GPU) | 9.1e-4 | 8e-4 to 5.5e-3 | vs run_no_split, k<0.1 band |
| Mixed-resolution mesh (coarse buffer + fine core) | not evaluated at scale | no responsible estimate | 0.14 | not reported | toy-scale, not DISCO-DJ |
| Multigrid V-cycle (hyperbolic smoother, best tau) | retired | no viable config | 0.046-0.057 | 0.39-0.44 | matched monolithic |
| Multigrid V-cycle (Jacobi smoother, exact fixed pt.) | retired | no viable config | 0.057 | 0.427 | matched monolithic |
| Multigrid, Full Approximation Scheme (persistent coarse state) | real but modest win | not yet cost-justified [11] | 0.037-0.045 | 0.354-0.370 | matched monolithic |
| *pmwd* (external code, context only) | context only | **24.0s** (1 GPU, full pipeline) | not comparable | ~0.10-0.15 | different code/ICs |

11. Beats plain no-correction relaxation on both metrics, consistently across 16 tested configs
    (not a fragile point) -- the first genuine multigrid win in this project. But the improvement
    shrinks, not grows, as the fine-pass budget shrinks (+9.5% at 50 passes -> +2.7% at 10) --
    the opposite of the signature that would justify a large budget (hence cost) reduction, so no
    1 Gpc/h timing is reported: matching `run_no_split`'s own near-machine-precision accuracy
    would still need a budget near its own CFL-required total, at which point FAS's extra
    coarse-level cost is overhead, not savings.
12. `RES=256` particles (this project's own established fixed value, not `res_pm=512`'s own
    matched particle count -- see `RESULTS.md` for why the larger particle count alone genuinely
    would not fit in 40GB of GPU memory for this comparison). Time is pure execution, isolated
    from the one-time `jax.jit` compile cost via a warm second call at the identical static
    config; the ~5.8s compile overhead is already small relative to the ~69s of real compute at
    this scale, unlike the toy-scale finding earlier in this project where compile dominated a
    single one-off call. Accuracy figures are MORE accurate than the fiducial `run_no_split`
    row above despite the larger, harder-to-resolve mesh -- expected, since the underlying
    FD-vs-spectral discretization gap shrinks with cell size even before the correction is
    applied.

**Reading it in one line**: `run_kernelsplit_matched` is the only tested alternative that is
both *faster* (1.77x) than the current default and *no less accurate* (same underlying
FD-vs-spectral gap, since it shares the discretization); `run_no_split_production` is the
current default's own refined replacement, faster AND more accurate than the eager/uncorrected
driver at the same resolution, not yet promoted to `hyppm/driver.py`. Multi-chunk tiling is the
only path to non-periodic/lightcone volumes at all, at a real but modest (~1.7-2.7x) mesh-volume
overhead. Every other idea explored (the order-based split, the telescoped long channel, the
mixed-resolution mesh, and both multigrid smoothers) is superseded, unfinished, or actively
retired -- none delivered a genuine accuracy-for-cost win over `run_no_split` itself.

## 8. Lightcones: section 1's "non-periodic domains" capability, first demonstrated

Section 1 named two capability claims a local field solver could offer that an FFT solver
structurally cannot: causal/temporal-blocked chunking, and **non-periodic, open domains --
"exactly the tiling primitive a large lightcone simulation needs."** That second claim went
untested for most of this project's history beyond the accuracy-focused buffer/chunking work in
section 7's table. It was finally exercised end to end this session, per an explicit user request
to build an actual lightcone volume: a 5x5x1 Gpc/h box (25 tiled 1 Gpc/h^3 chunks), where each
particle's own recorded final state depends on its comoving distance from an observer at the
volume's own corner, recreating a large radial-lightcone figure from a related ML-surrogate
project using HYP-PM's own dynamics instead of a learned network.

The mechanism that made this tractable was NOT a new dynamics feature: `driver.run_no_split`
already supports `collect_all=True` (a full per-BullFrog-step history), so the whole lightcone
construction is a POST-HOC "onion-shell" selection over that unmodified history -- for each
particle, find the epoch its own comoving distance from the observer crosses the shrinking
lightcone-shell radius, and record its interpolated state there. No `hyppm/` files were touched.
The first pass shared one coherent large-scale initial-conditions field across all 25 chunks (via
the same super-box/extraction technique this project's own multi-chunk validation work
established) but evolved each chunk as an independent periodic box, not via the more accurate
open-buffer/ghost machinery -- a stated simplification. **That simplification had a real, visible
cost, caught by direct user inspection of the figure: clear seams (density gaps) at chunk
boundaries, and structure that looked under-developed near the observer's own corner.** Both
traced to the SAME root cause -- independent periodic chunks have no coupling to their true
neighbors, missing both the correct boundary mass (seams) and the large-scale tidal field
(structure) that this project's own EARLIER, non-lightcone multi-chunk investigation (section 6's
own predecessor material) had already identified and fixed once before. The fix here was simply to
reuse that already-validated open-buffer/2LPT-ghost machinery per lightcone chunk instead of
independent periodic evolution -- no new mechanism needed, just applying a lesson this project had
already learned in a different context. Verified directly: a corner-block comparison shows the
seam shrinking from a wide, clearly visible void to a faint, barely-perceptible line; an isolated
single-chunk check confirmed the "smooth near the origin" impression was mostly the seam sitting
next to the observer, not a separate horizon-geometry bug (independently re-checked: growth was
already tracking the horizon geometry correctly). Getting the larger (640^3) shared super-box to
fit in GPU memory needed three fixes at once (jit-fusing one elementwise chain, chunked scatter,
and the allocator-fragmentation fix this project had already established) -- consistent with this
project's own repeated experience that a new, larger memory scale rarely has just one cause.
Result: 52.46M assembled lightcone particles across all 25 chunks (~1.8x the per-chunk cost of the
first pass, since ghosts can no longer be shared across chunks with differing truncated
schedules), and a figure now visibly free of the seam artifact. See RESULTS.md's two newest
sections for the full derivation and every number.

A third pass switched the figure from raw particle scatter to a smoothed density field, per
direct user request -- and surfaced a genuine self-correction worth recording plainly. The first
attempt reused a third-party FFT-based density estimator for the rendering step; the user
correctly objected that this reintroduces, inside a picture-drawing function, exactly the
global/periodic-operation problem this entire project exists to keep out of the actual solver.
Removed and replaced with a strictly local pipeline (plain CIC/PCS deposit plus a small real-space
smoothing kernel) -- no FFT anywhere. Two more real, independent defects turned up while chasing
what the smoother rendering exposed: a genuine (non-FFT) density feature at each chunk's own true
outer edge, matching this project's own already-known missing-particle mechanism, fixed with a
rendering-only guard trim; and a separate density dip specifically at each chunk's own core/buffer
transition, which the already-applied particle-inflow fix does NOT address (it operates at a
different location) -- resolved instead by widening the buffer, the SAME lever this project's own
earlier work had already validated for exactly this class of edge effect. The lesson repeats
itself in miniature: a smoother, more sensitive rendering choice makes small, already-real effects
more visible, not larger -- worth distinguishing carefully before assuming a new bug.

## 9. Consolidating into one production entry point, and the first validation against real
external data

Sections 6-8 each accumulated their own separate implementation of "run one chunk of a larger
volume with an open boundary and a buffer" -- one with real `jax.checkpoint` memory handling, one
with the particle-inflow boundary condition and general per-axis bounds, one with the ghost-mesh
decoupling trick that lets a chunk's boundary condition come from a coarser, cheaper mesh than its
own interior. None was a strict superset of the others. Per the explicit framing that motivates
this whole section -- **"HMC inference is the entire purpose of this project, everything else is
validation"** -- these were consolidated into one function, `hyppm.chunked.run_chunk`, used
identically for a forward run and for a gradient: `jax.grad(run_chunk)` differentiates the exact
same code a forward call executes, not a separate hand-derived gradient path. The open, non-
periodic Laplacian this needs was promoted from `investigations/` into `hyppm/operators.py`
alongside it, on the same "a production module should not depend on the lab notebook" principle.

**This is also the point where the project's claims first got checked against real external
data, not just internal cross-validation.** A 2 Gpc/h volume assembled from 64 tiled chunks, each
built from a real AbacusSummit initial condition (not a synthetic Gaussian random field), matches
Abacus's own ground truth to `r(k)=1.0018` in the science band (`k<0.1`) -- an actual external
correctness check, not a comparison between two outputs of this project's own code. A later
resolution sweep (128 -> 256 -> 512 cells, same open-boundary/buffer machinery throughout, real
Abacus field and halo catalogs as ground truth) showed the expected, clean improvement with
resolution: `r(k)>0.9` out to `k~0.7`, and the `k<0.1` amplitude ratio improving from 0.898 at the
coarsest resolution to 0.966 at the finest. A direct forward-model comparison against real
full-N-body Abacus output (not just Abacus's own initial conditions) found and quantified this
project's own quasi-N-body power deficit at high k -- a well-known, expected effect of using a
few large time steps in place of full N-body time resolution, now measured directly rather than
assumed, and distinguished cleanly from a separate, genuine force-discretization systematic (a
non-monotonic ~15-16% dip at a fixed fraction of the Nyquist frequency, reproduced at two different
resolutions, present even when comparing two PM methods with the recovered initial condition held
fixed).

A memory-scaling sweep across chunk resolution, buffer width, and the ghost-mesh's own resolution
found a genuine, non-obvious recommendation: prefer fewer, *bigger* chunks. Ghost-mesh memory cost
depends only on the ghost mesh's own resolution, not on the physical volume it represents, so
arbitrarily large target volumes are affordable by scaling the ghost decoupling factor rather than
the ghost mesh's own size; buffer width is a comparatively small memory cost and should be chosen
on accuracy grounds, not memory grounds; and because buffer overhead scales as
`((core+2*buffer)/core)^3`, a bigger core-per-chunk shrinks that overhead for a fixed physical
buffer width. None of this needed new machinery -- just measuring where the actual memory pressure
was, rather than assuming.

## 10. Field-level inference: a working local-mode chain, and a decisive cold-start negative

With `run_chunk` established as the shared forward-and-gradient entry point, the project's stated
end goal -- gradient-based (HMC) inference of the initial density field from data -- was attempted
directly, first without a bias/tracer model (recovering the raw density field itself).

**A real bug, found and retracted in public.** The first attempt at a chain reparametrized the
sampling variable into a "whitened" Fourier-space coordinate meant to give the prior unit variance
in every real-space cell -- and a normalization error in that whitening (conflating the variance
of the *stored* half-spectrum FFT coefficients with the variance of the real-space field itself,
off by a factor of `~2000x` at this problem's scale) produced an apparent finding that cold-start
gradient-based HMC was "chaotically intractable," with gradient magnitudes ranging over five
orders of magnitude with no discernible trend. Once traced to the actual bug and fixed, the same
experiment produced a **smooth, monotonically well-behaved gradient landscape** near the true
field -- the original chaos claim was **explicitly withdrawn**, not quietly revised. This is the
retraction the README points to as an example of the process working, not a project embarrassment.

**A working chain, initialized near the truth.** With the bug fixed, a 30-iteration HMC chain
initialized at the true field itself ran cleanly (96.7%/100% acceptance across two seeds) and
stayed there, in real-space correlation -- but the full k-resolved diagnostic told a more precise
story: low-k modes stayed essentially frozen relative to the true field while high-k modes moved
freely, a genuine anisotropy the real-space number alone would have missed entirely.

**The fix: a Fisher-diagonal mass matrix, and a real measurement bug caught along the way.** The
freeze was traced to the likelihood's own curvature spanning roughly eight orders of magnitude
across the k-range -- a single isotropic HMC step size cannot serve the stiffest and softest
directions of that at once. A preconditioner built from the *directly measured* curvature (not an
assumed template) fixed it: starting a chain at the true field, the workable step size grew 270x,
and a verification run held `r(k)=1.0000` at every scale through the exact iteration where the old,
unpreconditioned chain had already collapsed to `0.02`. The first attempt at measuring that
curvature, however, used an axis-aligned probe direction -- and at exactly the grid's Nyquist
frequency, an axis-aligned probe is the one direction a standard finite-difference gradient is
*exactly* blind to by construction, corrupting the high-k end of the calibration by twenty orders
of magnitude. Caught by comparing against a diagonal probe direction before trusting the number,
and fixed by using that non-degenerate direction throughout -- a second methodological lesson in
this same investigation, on top of the whitening bug.

**A decisive, well-understood negative result: this does not work from a cold start.** Restarting
the same, now-validated preconditioner from a genuinely random initial guess, the chain's own
per-iteration displacement in every k-band -- measured directly, not inferred -- was unchanged to
measurement precision across roughly 100 real iterations, at healthy 75-90% acceptance rates. The
mechanism is a direct, quantitative consequence of the same preconditioner that fixed the
near-truth problem: a mass matrix built to make stiff (low-k) directions move *less* per step,
which is exactly what stability near the true field requires, structurally caps how *far* those
same directions can travel from a cold start -- stability near the target and travel speed from
far away are different requirements a single, fixed, destination-calibrated preconditioner cannot
serve at once. This was recognized, written up, and the chains halted deliberately, rather than
left running or quietly abandoned; candidate next mechanisms (data-informed initialization such as
a Wiener filter, coarse-to-fine annealing, or a preconditioner that itself anneals rather than
starting fully tightened) are recorded but not yet attempted.

## 11. A previously-reported accuracy deficit turns out to be mostly a measurement artifact

A separate investigation, prompted by wanting to close a previously-reported few-percent low-k
accuracy deficit in the tiled architecture, produced a genuinely different kind of result: not a
new fix, but a correction to how the deficit itself had been measured.

Rebuilding the comparison using `hyppm.chunked.run_chunk` directly (rather than a since-superseded
duplicate) surfaced a real bug on the first attempt -- comparing a reference core selected by final
particle position against `run_chunk`'s own initial-index-based core selection, which by itself
manufactured an apparent multi-percent deficit out of nothing. Once fixed to compare consistently,
**three independent configurations -- spanning a real range of resolution, buffer width, and step
count, including one deliberately reproducing the exact resolution and buffer width the original
deficit was reported at -- showed no measurable deficit at all**, and, more tellingly, **no
sensitivity whatsoever** to the specific parameter (a particle-resupply shell width) the original
fix had tuned.

Reading the actual reference-construction code the original measurement used explained the gap:
both of its comparison baselines were built by cropping the assembled core out of the shared
initial conditions and evolving it as its own small, independent periodic box -- structurally
missing the true surrounding large-scale tidal environment, which is exactly the well-established
"an isolated periodic sub-box is missing real information no buffer-tuning can restore" effect
this project had already established elsewhere (section 3.6). The original fix's own underlying
mechanism (particles genuinely streaming out of a chunk's edge) is still real; what this narrows is
the *interpretation* of the specific percentage improvement reported for it. The actionable
conclusion is methodological, and now stated as a standing rule: any future low-k accuracy claim
about this architecture must be measured against a reference that itself has access to the true
super-box-scale environment, never an isolated sub-box cropped from the same initial conditions.

## 12. Where things stand now

The validated core on `main` is `driver.run_no_split` for a single periodic volume and
`hyppm.chunked.run_chunk` for open, tiled, or gradient-bearing use -- both correctness-checked
against internal references *and*, more recently, against real external AbacusSummit data. The
gradient path through `run_chunk` is the same code the forward path uses, which is the whole point:
this project's stated purpose is field-level inference, and that machinery now exists and has run
a real (if not yet fully working) chain.

Two threads are open and explicitly unresolved, honestly: field-level HMC works near the truth but
not from a cold start (section 10), and the multigrid acceleration idea (section 7's table) never
found a smoother that beat plain local relaxation at matched cost, despite two independently-
verified attempts. Two further lines of work are live on separate branches, each mid-investigation
and not yet at a go/no-go decision: `lpt-smoothed-mesh` (a scoped, explicitly-flagged exception to
the "static regular mesh" rule) and `local-prior-gaussian` (a local-plus-coarse-block IC prior for
chunk-decomposed inference). See `README.md` for the branch map and how to run any of this
yourself.
