> **Status note (2026-10-01 docs consolidation):** Secs 12-13 ('where things stand') predate secs 14-21; for the current state read CLAUDE.md and documentation/INDEX.md.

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

## 13. Status review against the two central objectives

A consolidated read across every `*_RESULTS.md` in the repo (`RESULTS.md`, `HEFT_RESULTS.md`,
`PHASE_RESULTS.md`, `HALO_RESULTS.md`, `TESSELATION_RESULTS.md`, `STENCIL_RESULTS.md`,
`MOVING_MESH_RESULTS.md`, `LPT_MESH_RESULTS.md`, `ATLAS_WIENER_WARMSTART.md`), stated against the
two things the project is actually for.

### 13.1 Forward-model fidelity: phase is essentially solved, amplitude is the constraint

The founding physics question was answered long ago and is not the live issue: `run_no_split`
reproduces the elliptic solve to `1-r = 2.4e-7` against its own matched-operator reference. What
matters now is agreement with *real* N-body. Against Quijote's own Gadget run at z=0, with
Quijote's own exact IC displacement field (so the phases are matched exactly, not approximately),
whole periodic box, `res_pm=1024`/`res_part=512`/`N_P=16`:

| k [h/Mpc] | `r(k)` | `P_ratio` |
|---|---|---|
| 0.1 | 0.9999 | 1.001 |
| 0.3 | 0.998 | 0.984 |
| 0.5 | 0.995 | 0.959 |
| 1.0 | 0.976 | 0.868 |

These are two different stories and should never be quoted as one number. **Phase agreement with a
real simulation is excellent to `k ~ 1`.** **Amplitude is the weak channel** -- 1.6% low at
`k = 0.3`, 13% low at `k = 1.0` -- and that deficit is the already-characterized quasi-N-body
few-step power deficit, not a solver defect.

Both resolution levers are now measured and essentially exhausted. Force-mesh resolution is
monotonic and dominant (it was the entire "low-k deficit" arc, which resolved as a
measurement/resolution problem rather than an architecture defect) but plateaus: `res_pm=1024`
buys nothing over `768` at `k <= 0.1`. Time resolution is *non-monotonic*: amplitude saturates by
`N_P=16` and phase gets measurably **worse** from 32 to 64 (`r(k=1)`: 0.976 -> 0.969 -> 0.959),
the same relaxed-vs-propagating regime boundary section 3 established by a different route.

At the tracer level -- the number a cosmology analysis would actually suffer -- `HEFT_RESULTS.md`
Sessions 8-12 establish `Delta ln sigma_8 = 1.3% +/- 0.2%` at z=0, and characterize it thoroughly:
scale-independent (1.55% at `k<0.25` vs 1.19% at `0.25<k<0.6`, a 1.4 sigma difference, so no k-cut
removes it); mechanistically an *effective growth deficit*, i.e. multiplicative, which is why it
lands in the amplitude channel and leaves phase alone; not absorbable by any nuisance-basis
enrichment (an error aligned with the parameter of interest is structurally unabsorbable -- the
sixth operator is retired on principle, not for lack of trying); split 71%/29% between
halo-member COM residual and field particles; and requiring roughly a **4x** improvement in
halo-centre displacement accuracy (`0.164 -> ~0.04` Mpc/h rms) to reach 0.3%, with that exponent
measured at two seeds rather than assumed. It does **not** transfer in redshift -- 1.20% / 1.71% /
2.33% at z = 0 / 0.5 / 1.0, confirmed at fixed abundance, with the mechanism identified (absolute
error flat, the sigma_8 signal shrinking with the growth factor), so any survey-redshift analysis
needs its own calibration.

**One tension in the record worth resolving.** The Abacus tiled track concluded that `r(k)`
falling below 0.8 by `k ~ 0.32` is a *nonlinear-chaos floor* -- that `r ~ 0.99` may not be
well-posed for any approximate method against an independently-run simulation. The Quijote result
above gives `r = 0.976` at `k = 1.0` with exactly matched ICs. Both cannot be describing a chaos
floor at those scales. The configurations differ (z=0.2 vs z=0; tiled open-boundary vs whole
periodic box; Zel'dovich-only ICs reconstructed from `ic_dens` vs Quijote's exact displacement
field), so this is not a proven contradiction -- but chaos cannot be the floor at `k <= 0.5`, so
the Abacus decorrelation is most likely IC-construction and/or open-boundary architecture. Worth
one direct test, because the chaos framing currently licenses abandoning a target Quijote says is
reachable.

### 13.2 Speed: the locality bet, priced

**592 s per 1 Gpc/h box at the production config, against pmwd's 24-34 s for the same box with 4x
more time steps.** That is ~20x, and it is the deliberate bet described in section 1, not a
defect: hundreds-to-thousands of cheap local substeps to reach the same elliptic solution a global
FFT gets in one pass. The capability it buys (independent chunks, open non-periodic domains,
lightcones) is real and demonstrated. The cost is also real, and it is now what blocks HMC.

Won and kept: `lax.scan` + `unroll` fusion of the substep loop (~8.85x per substep, 1.83x
end-to-end), hoisting the zero-mode projection out of the scan, ghost-history deduplication
(20%/chunk), the `.npz`->`.npy` mmap fix (3x on IC load), and the `subcycle_unroll` memory fix
that unblocked `res_pm=768`. Tried and definitively closed: Pallas/Triton fused stencil and fused
scatter/gather (correct, never beats `jnp.roll`), conv and pad rewrites, multigrid in three
independent forms (native-smoother V-cycle, Jacobi, FAS -- only FAS beat baseline, and modestly),
tessellation deposit (worse *and* ~10x slower), interlacing (real `r(k)` gain, breaks at
commensurate `res_pm`), the telescoped coarse-mesh long channel, and the degree-4 `T(k)`
polynomial (9-20% gain, written off against its complexity cost). Stencil-PM is the one genuine
accuracy-for-cost win available (12-32% better at `k<=1.0` for +31-72% wall time) and explicitly
*not* a lever for trading mesh resolution against particle cost.

The structural fact behind all of it: `field_subcycle` scales as `~res_pm^4` and is **99.7%** of
wall time at `res_pm >= 512`, so scatter/gather -- the target of several optimization rounds --
provably cannot move the total by Amdahl at production resolution. Single-GPU whole-box capacity
is ~1031 Mpc/h at the current default, only 3% past 1 Gpc/h; anything larger needs
`hyppm.chunked.run_chunk`.

### 13.3 MAP vs HMC on DESI-like data

**Settled.** MAP on the field is disqualified for parameter inference: profiling a
262,144-dimensional nuisance field at its MAP and then reading off five bias coefficients biases
them by **50-113 sigma**, with sign flips (`b_lap` -> -20 against a true 0.1). That is
Neyman-Scott, and at this nuisance-to-parameter ratio it is as severe as it gets; at the *true*
field every parameter recovers within 2 sigma, so it is the profiling and not the model.
Marginalizing fixes it, and the `b_i` enter linearly so it is closed-form: four of five parameters
land inside 1 sigma, `b_lap` improves 429x in sigma. No MCMC dimensions for bias is a real
structural advantage over HOD-based pipelines.

**Also settled, and less comfortable: sampling alone does not rescue it.** Two MAP basins at
realistic noise are separated by a **1528-nat barrier**, so vanilla HMC cannot leave whichever
basin it started in; two chains from the two basins give disjoint 95% CIs ~30 within-chain sd
apart. A single chain reports a tight credible interval around a wrong answer. And "use the
posterior mean instead of the mode" is not free either -- the truth-basin chain's shell-1 phase
*drops* from 0.998 at the mode to 0.802 at the posterior mean. Relatedly, `-lnP` is
*anti-correlated* with parameter accuracy over the relevant range (30-realization paired
measurement, Spearman -0.446, p=0.014; the better-fitting arm has worse parameters in 25/30), so
any procedure that selects on log-posterior selects against what is being inferred.

**Open.** J5 (truth-field start, N=30) is unbiased -- every pull mean within 2 se, noise-calibrated
to 0.5% over 500 fixed-truth realizations -- but three field-dominated parameters under-cover by
1.3-2.0x. J4 shows basin identity is a demonstrated mechanism of exactly that shape (three chains,
identical data, all equilibrated, disagreeing by up to 4.14 sigma on precisely those parameters).
J6 shows the cheap fix fails: starting from the reconstruction alone recovers all five parameters
within 2 sigma in 1 realization out of 30, against 13/30 from the truth field. Pooling covers
27/30 but with a centre biased 2.8-2.9 se -- it trades precision for coverage. J7
(`recon -> MAP -> displace`, J4's one good arm at N=30) is in flight.

**Two things bound this independently of the sampler.** First, the information ceiling: `F(k)=1`
falls at **k ~ 0.456 h/Mpc** at LRG density, using stochasticity measured on our own Abacus mock
(and that sample is genuinely sub-Poissonian, `alpha_0 ~ 0.6`, which pushes the ceiling *up* 18%).
It is robust -- `d lnF/d lnk = -6.31`, so a 2x noise-amplitude error moves `k_max` by 11%. This,
not the optimizer, sets the science reach. The measured corollary is that band-limiting the
*likelihood* is self-defeating (~9x Fisher loss even deep inside the band, because high-k data
carries information about low-k parameters through mode coupling): fit at full k, report only
where `F > 1`. Second, the compute wall (section 14).

The one real-scale chain -- a 1 Gpc/h open-boundary chunk warm-started from the ATLAS Wiener
filter -- achieved genuine *sampler health* (83 iterations, recovery from the reject streak that
froze cold-start chains, 70-85% acceptance after recalibrating the mass matrix at the stalled
state, `logp` moving continuously) but its physical diagnostics printed identical to four decimals
for all 48 post-recalibration iterations, unexplained. That is confirmed sampler health, not
confirmed IC recovery. Everything in the J-series is at RES=64/BOX=200, a toy box: nothing
statistical has yet been demonstrated at DESI scale.

**The gate nobody has run.** `PHASE_INFERENCE.md` sec 3.2 defines the program's own headline gate,
`eta(k) = r(k)/r_W(k) >= 0.90` for `k < 0.3` -- does the reconstruction reach the Wiener bound the
data allows? It has never been measured. Everything is reported as absolute per-shell `cos(dphi)`,
which cannot distinguish "the pipeline has a defect" from "the data does not contain that mode."
Given that the forward model contributes only 0.65% of the noise budget, this is the cheapest
high-value measurement available.

## 14. Reevaluating the substep budget: the field does not need to reach the border

Section 13.2's ~20x cost gap is dominated by one quantity, and the question of whether that
quantity is *required* had never been asked directly. It is not.

### 14.1 What actually sets the budget

`driver.subcycle_counts` is explicit: `m_n = round(Delta_eta_n / max_stable_deta(dx, cs))`. Summed
over the run,

```
sum(m_n) ~ sqrt(3) * eta_total / (safety * dx)
```

so the budget is set by the **cosmological elapsed conformal time**, `eta_total`. Three measured
consequences follow, and all three are already in the record: the budget is independent of `N_P`
(3055-3059 substeps across `N_p` in {6,24,96}); it is linear in `res_pm` (3055 at 192, 8148 at
512, ratio 2.667 = 512/192); and total field-solve cost therefore scales as `res_pm^4`.

Put in physical units, this is the striking part. `eta_total = 8270 h^-1 Mpc` and `L = 1000`
Mpc/h, so at `cs = c` the field crosses the box **~8.3 times** over a run. The budget is not "one
crossing, so information reaches the border" -- it is 8.3 crossings, because `eta_total` is a
cosmological quantity with no relationship to any convergence requirement.

### 14.2 Why the crossings are not needed

Three independent arguments, each resting on something this project already measured.

**BullFrog wants the instantaneous elliptic solution, not the retarded one.** That is already a
non-negotiable ("never feed BullFrog an unsplit retarded force"), and section 3 measured what
happens when you move toward genuine propagation: at `N_p=96`, where `cs*eta_step << L_box`,
accuracy degrades by four orders of magnitude (`1-r`: `2.4e-7 -> 9.6e-3`), and a tau scan in both
directions does not rescue it. So `run_no_split` is a **relaxation solver wearing a time
integrator's clothes**. The elapsed time is a means; only convergence of `lap(phi) = delta`
matters.

**The slow modes are the ones the solver is least needed for.** From the damped-oscillator
dispersion relation derived during the multigrid work: at fixed `tau`, modes with
`k > tau/(2 cs)` decay at the k-independent rate `tau/2`, while modes below decay at
`~(cs k)^2/tau` -- slower, and slower still as `tau` grows. Today `tau = 2 cs k_F`, so the box
fundamental sits exactly at the crossover and is the slowest thing in the system; it is what
forces the box-crossing budget. But at low k the potential is *linear*, `phi(k,a) = D(a)
phi_ini(k)`, known analytically from the same 2LPT initial conditions already in hand. The solver
spends essentially its whole budget converging the band it needs help with least.

**The accuracy bar for inference is four orders of magnitude looser than E4's.** Measured:
`P_n ~ 43 (Mpc/h)^3` against `1/n_bar = 6575`, i.e. the forward model is 0.65% of the noise
budget. Gate E4's bound (`1-r = 1.2e-8`) exists to answer the founding physics question, and it
should keep doing that -- but it is the wrong bar for a sampler, and `PHASE_RESULTS.md` B.3 has
already replaced it with the right one, stated in nats: `budget_frac = 0.2` costs **0.017 nats**.

### 14.3 What is already banked, and what it is worth at production resolution

- **`budget_frac`** (truncate `m_n`, hold `deta` at its CFL-safe value) is built and measured.
  `bf = 0.2` is SAFE at 0.017 nats; `bf = 0.1` is marginal (7.1 nats); `bf = 0.05` is not
  (344 nats). Note the distinction from the earlier `m_substep_multiplier` scan, which inflated
  `deta` to cover the same elapsed time in fewer passes and therefore crossed
  `hyperbolic.max_stable_deta` -- that has a hard cliff at ~0.89 and NaN below 0.88. Truncating
  passes trades accuracy; inflating `deta` trades stability. Only the first is usable.
  **`bf = 0.2` returned only 2.25x at RES=64 because the field solve is not dominant there. At
  `res_pm >= 512` it is 99.7% of cost, so the same setting should return ~4.5-5x -- and it has
  never been measured at production resolution.** The safe floor should also *loosen* in a larger
  box, since `eta_total/L` grows: a testable prediction, not an assumption.
- **The growth-scaled warm start** (`warm_start_predictor="growth_scaled"`, promoted into
  `driver.py`) buys a clean 2x in budget at E4-level accuracy (`bf=0.5` with the predictor matches
  `bf=1.0` without) and composes with the above. Its supporting ablation is honest about one
  thing: at 10x truncation the injected per-step residual stays flat (0.077-0.11, no growth) and
  stays 30-100x larger than the accumulated trajectory error, so the truncated solve never runs
  out of room -- but the accumulated trajectory error did *not* saturate over 20 steps (increments
  settling toward a small nonzero constant, i.e. asymptotically linear growth). At `N_P=16` it is
  below 0.2%; at much larger `N_P` this needs rechecking.
- **`jax.jit` on the chain gradient**: 33x, free, already applied unconditionally.

### 14.4 The lever that is not yet built, and why the failures point straight at it

`kernelsplit.default_n_sub`'s own docstring already states the mechanism, and it is the answer to
the question in this section's title:

> `N_sub ~ sqrt(3) * r_cut / dx` (the CFL-stable substep's own propagation speed is
> `dx/deta = sqrt(3) cs`, independent of `cs`, so this count is `cs`-independent)

A *screened* channel's substep count is the number of cells the wave must cross to cover the
**kernel's support radius** -- not the box, and not `eta_total`. This is measured, not projected:
the revived range split runs at `n_sub ~ 31-125` per step against `run_no_split`'s own ~900-2600,
an 11-44x reduction in field-solve passes, and its end-to-end win is only 1.77x **because its long
channel does a fine-mesh FFT every step**, which then dominates (~85-95% of the split's remaining
per-step cost). The bottleneck is the long channel, not the split.

Two corollaries, one of them a trap worth recording:

- **`cs` is not a cost knob in this regime.** Passes needed for a factor `e^-N` of decay in the
  underdamped band are `m = N/(cs k_c) / (0.52 dx/cs) = 1.92 N/(k_c dx)` -- `cs` cancels exactly,
  which is the same cancellation `default_n_sub` documents. So the original `cs << c` idea and
  this one are *alternatives, not complements*: once you stop requiring the wave to cross the box,
  lowering `cs` buys nothing.
- **`N_P` becomes a cost lever only after the switch.** In `run_no_split` the total budget is
  `N_P`-invariant (measured). In a screened channel the per-step count is fixed, so the total is
  `N_P * n_sub` and halving `N_P` halves the field solve. `N_P = 8` is already free in phase
  against Quijote (`r = 0.9985/0.9955/0.9752` at `k = 0.3/0.5/1.0` vs `N_P=16`'s
  `0.9982/0.9953/0.9763`).

**The architecture this suggests is a band split with a high-frequency-selective fine channel** --
low band (`k < k_c ~ 0.1-0.2`) relaxed to full convergence on a small coarse mesh, where a
box-crossing budget is essentially free (at `res=64` the same convergence costs ~65,000x fewer
cell-updates than on a 1024 mesh); high band relaxed on the fine mesh with `tau = 2 cs k_c`
instead of `2 cs k_F`, so its budget is set by the crossover wavelength and **stops scaling with
box size**; prolongate and add, storing the correction as an extra scan carry to preserve
bit-reversibility.

What makes this worth building rather than a fourth attempt at a closed door is that the previous
failures diagnosed it. The V-cycle failed and the diagnosis was explicit -- the fine smoother's
`tau` was tuned to the box's longest mode, "the opposite of the high-frequency-selective smoothing
classical multigrid needs." Changing `tau` is precisely what is proposed. FAS -- the one variant
that gave the coarse level genuine persistent state -- beat baseline on all 16 configurations
tested. And the telescoped long channel failed on cost for a specific, addressable reason: *two*
coarse-mesh FFT solves and two gathers, a structural cost that survived the 18-40x restriction
kernel fix. One coarse channel, relaxed rather than FFT-solved, does not carry that cost.

Indicative arithmetic, and it is arithmetic from the dispersion relation rather than a
measurement: at `res_pm=1024`, `k_c = 0.1`, `N = 10` gives `m ~ 200` passes against today's
~16,300. Even at `N = 15` and a conservative `k_c`, this is a 50-80x reduction in the term that is
99.7% of wall time. **That would put a 1 Gpc/h box in the 10-15 s range -- faster than pmwd, with
locality intact** (indeed *better* for chunking, since a screened channel's domain of dependence
is bounded by `r_cut` rather than the box, and the coarse mesh is small enough to replicate on
every chunk -- exactly the construction the local-prior work's own "Poisson is not hyperbolic"
standing rule prescribes). The known risks are specific: the restriction/prolongation stopband
requirement is demanding (the local-prior work measured that a `1e-3` operator needs >=60 dB and
`half_width=56`, not the force channel's 20-24), and the handoff must be momentum-exact via the
adjoint-consistent prolongation already validated to ~1e-17.

### 14.5 Reevaluating the resolution and step-count standards for the sampler

The current standards -- `RES_PM=1024`, `RES_PARTICLE=512`, `N_P=16` -- were set by matching real
N-body ground truth out to `k ~ 1`, which is a **forward-model-validation** goal. The sampler's
requirements are different, and looser in the expensive direction:

- **`res_pm=1024` gives `k_Nyq = 3.2 h/Mpc`, about 7x past the `F(k)=1` information ceiling of
  0.456.** Applying the project's own "trust to `k_Nyq/2`" convention, the ceiling needs
  `k_Nyq ~ 0.9`, i.e. `res_pm ~ 320-384` for a 1 Gpc/h box -- and cost scales as `res_pm^4`, so
  that is a factor of 30-50. The accuracy that is given up lands almost entirely in the
  **amplitude** channel (`P_ratio` at `k=0.3`: 0.905 at `res_pm=512` vs 0.984 at 1024) while phase
  barely moves (`r`: 0.996 vs 0.998) -- and at fixed cosmology a smooth multiplicative error is
  exactly what the free `T(k)` nuisance absorbs by construction. This is `NEXT_STEPS_JOINT_
  SAMPLING.md` B.4, still untested, and much better motivated now than when it was written.
- **`N_P` reduction is *not* a field-solve lever today** -- the budget is `N_P`-invariant, measured
  directly. B.5's "up to 2x" expectation is wrong for `run_no_split` as it stands, and correct only
  for a screened/split channel. Worth correcting in that plan.
- **E4 should be retired as the operative bar for the inference path** (and kept as the founding-
  question gate on `run_no_split`). The inference bar is a nats-based comparison against the
  measured `P_eps(k) + 1/n_bar`, which B.3 has already demonstrated is the criterion that gives
  sharp answers where a percentage criterion misleads in both directions.
- **If the field solve does fall 50-250x, scatter/gather becomes the floor again**, and the Pallas
  fused gather -- shelved because Amdahl said it could not matter at `res_pm=512` -- comes back
  into scope, along with its measured 2.6-3.0x faster hand-derived VJP, which is the direction
  that matters for a gradient-bearing chain.

**In one line: the field solve is currently sized by cosmological elapsed time and validated
against N-body truth, when for inference it should be sized by a screening radius and validated
against the tracer noise floor. Both changes point the same way, and the second one is already
built and measured -- just never at production resolution.**

### 14.6 Measured, same day: the win is real and large, but it comes from the resolution lever, and §14.3's own expectations were wrong in three places

Run on one A100-40GB of a Perlmutter node, 1 Gpc/h whole periodic box, `res_particle=512` fixed
(Quijote's own native grid, real matched IC phases), `z_ic=127 -> z=0`, no crop, analyzed at
RES=512 against the same real Gadget ground truth every other Quijote number in this document uses
(`investigations/meshres_budget_speed_test.py`, `pmwd_timing_compare.py`,
`budget_speed_accuracy_compare.py`; `results/budget_speed_accuracy_compare.json`).

**Contention caveat, stated first because every raw number carries it.** Four `heft_p3_1_joint_
sampler.py` chains (the J7 arm) were running on the same node throughout, so all timings below are
contended. The factor is *measured*, not assumed: `res_pm=512` took `89.4 s` here against the
`60.5 s` on record for the identical run, giving `1.48x` — and dividing every number by that
reproduces the recorded `60.5 s` exactly, so the corrected column is trustworthy to about a
percent.

| config | mesh | steps | contended | corrected (`/1.48`) |
|---|---|---|---|---|
| ours, `res_pm=1024` (on record) | 1024 | 16 | -- | `592 s` |
| ours, `res_pm=512` (calibration) | 512 | 16 | `89.4 s` | `60.5 s` (matches record) |
| **ours, `res_pm=320`** | 320 | 16 | `53.7 s` | **`36.3 s`** |
| ours, `res_pm=320`, `budget_frac=0.2` | 320 | 16 | `49.9 s` | `33.8 s` |
| **ours, `res_pm=320`, `N_P=8`** | 320 | 8 | `31.4 s` | **`21.2 s`** |
| pmwd, `mesh_ratio=1`, nbody only | 512 | 63 | `22.0 s` | `14.9 s` |
| pmwd, `mesh_ratio=1`, full pipeline | 512 | 63 | `28.5 s` | `19.3 s` |
| pmwd, `mesh_ratio=2` (its default), nbody | 1024 | 63 | `82.5 s` | `55.8 s` |

**Headline: `592 s -> 36.3 s` is a real `16.3x`, and `N_P=8` takes it to `21.2 s`, a `28x`
reduction.** Against pmwd the gap closes from `10.6x` (matched 1024 mesh: `592 s` vs `55.8 s`) to
`2.4x` at `res_pm=320` and `1.4x` at `res_pm=320`/`N_P=8`, both measured against pmwd's *cheapest
legal* configuration. That last comparison is not like-for-like on mesh and should not be quoted as
if it were — and the reason is itself worth recording: **pmwd structurally cannot run this
comparison.** `Configuration.__post_init__` (configuration.py:157) refuses any mesh coarser than
the particle grid, so `res_pm=320` at `512^3` particles has no pmwd equivalent. pmwd assumes an
oversampled force mesh; this architecture treats the two as independent knobs, and that
independence is where the entire win above comes from.

**Accuracy cost, k-resolved, against real Quijote N-body:**

| arm | `r(0.1)` | `r(0.3)` | `r(0.456)` | `r(1.0)` | `P(0.1)` | `P(0.456)` |
|---|---|---|---|---|---|---|
| `res_pm=1024`, `N_P=16` | 0.9999 | 0.9982 | 0.9960 | 0.9763 | 1.0014 | 0.9642 |
| `res_pm=512`, `N_P=16` | 0.9998 | 0.9962 | 0.9888 | 0.9319 | 0.9838 | 0.8330 |
| `res_pm=320`, `N_P=16` | 0.9998 | 0.9900 | 0.9632 | 0.8117 | 0.9532 | 0.5413 |
| `res_pm=320`, `N_P=8` | 0.9999 | 0.9918 | 0.9686 | 0.8236 | 0.9578 | 0.5729 |
| `res_pm=320`, `bf=0.2` | 0.9961 | 0.9734 | 0.9304 | 0.6993 | 0.8129 | 0.5437 |

#### Three corrections to §14.3, all of them things the measurement caught

**(1) `budget_frac` is worth almost nothing here — `1.08x`, not the predicted `4.5-5x` — because
the field solve is not the dominant cost at this configuration.** Two independent decompositions
agree. From the `budget_frac` ablation (`53.7 -> 49.9 s` for a `5x` substep cut, `5386 -> 1075`),
the substep-proportional work is `4.75 s` of `53.7 s`. From the `N_P` ablation (`53.7 s` at 16
steps, `31.4 s` at 8 — with `sum(m_n)` measured at `5385` vs `5386`, confirming the field budget
really is `N_P`-invariant), the per-step cost is `2.79 s` and the `N_P`-independent part `9.1 s`.
Together: **of `2.79 s` per BullFrog step, `0.30 s` (`11%`) is field substeps and `2.49 s` (`89%`)
is particle work — scatter, three gathers, and kick-drift over `134 M` particles.** The
"`field_subcycle` is `99.7%` of wall time" datum this expectation rested on was measured at `256^3`
particles with a `512^3` mesh: `8x` fewer particles and `4x` more cells than here. The crossover is
a property of the particle-to-cell ratio, not of `res_pm` alone, and it had moved. `subcycle_unroll`
tells the same story from the other side — `8` vs `1` is `53.7` vs `54.2 s` (`0.9%`, noise) with
output identical to four decimals, because it is a bandwidth optimization on the `11%`.

**(2) "The safe `budget_frac` floor should loosen in a larger box" was exactly backwards, and
`bf=0.2` is a bad trade here, not a marginal one.** It degrades science-band phase by `63x`
(`max(1-r)` at `k<=0.1`: `1.61e-4 -> 1.01e-2`) and amplitude from `4.7%` to `19%` low, to buy `7%`
of wall time. The invariant is not `budget_frac` but `tau * eta_total = 4 pi x (box crossings)`,
and `eta_total` is fixed by cosmology, so a **bigger** box has **fewer** crossings and **less**
slack: `8.74` crossings at `L=1000` against `43.7` at the HEFT track's `L=200`. The HEFT track's
"safe" `bf=0.2` sits at `tau*eta = 110`, which in this box is `bf=1.0` — the full budget. This
box's own `bf=0.2` sits at `tau*eta = 22`, equivalent to `bf=0.04` there, *below* its measured
"NOT SAFE" threshold. **`budget_frac` is not a transferable number; quote `tau*eta` or box
crossings instead.**

**(3) `N_P` reduction is the strongest remaining lever, not a non-lever.** §14.3 correctly noted
the field budget is `N_P`-invariant (now confirmed to one substep) but wrongly concluded `N_P` is
therefore not a cost lever. Because the cost at `res_pm=320` is `89%` per-step particle work,
halving `N_P` nearly halves the run: `1.71x`, and **accuracy slightly IMPROVES on every metric
measured** (`max(1-r)` at `k<=0.1`: `1.61e-4 -> 1.48e-4`; at `k<=0.456`: `4.22e-2 -> 3.14e-2`;
`max|dP|` improves in both bands). `NEXT_STEPS_JOINT_SAMPLING.md` B.5's "up to `2x`" estimate is
right; its stated reason was not.

**(4) A partial correction to the channel argument.** §14.5's claim that the accuracy given up by
coarsening lands "almost entirely in the amplitude channel while phase barely moves" holds at
`k<=0.1` (`max(1-r)` `1.40e-4 -> 1.61e-4`, essentially unchanged) but **not across the `F(k)=1`
ceiling band**: at `k=0.456`, `r` falls `0.9960 -> 0.9632`, a `10.6x` degradation in `1-r`. In
noise-budget terms that is still small — decorrelated power `~2(1-r)P = 7.4%` of signal against a
shot-noise level `~550%` of signal there, so roughly `1.3%` of the noise budget rather than the
`0.65%` at `res_pm=1024` — but it is a real loss in the deliverable channel and must be quoted, not
waved through. The amplitude loss is large (`P_ratio` `0.964 -> 0.541` at the ceiling) and is the
part a free smooth `T(k)` nuisance is expected to absorb; that expectation is untested at this
magnitude and should be checked directly rather than assumed, since the deficit is much deeper than
the `res_pm=384`/z=0.1 case a 2-parameter `T(k)` was previously fitted to.

#### What this changes about the plan

**The bottleneck has moved to scatter/gather, and that is the condition the shelved Pallas work was
waiting on.** The fused gather was set aside because Amdahl said a `5.2x` isolated win could not
move a total in which the field solve was `99.7%`. At `res_pm=320` with `512^3` particles it sits on
`89%` of the cost instead, and its hand-derived `custom_vjp` (measured `2.6-3.0x` faster than
DISCO-DJ's, with `5.2x` smaller backward-pass temp memory) is the direction that matters for a
gradient-bearing chain. Not started here, per instruction — but the precondition is now met and
measured, not projected.

**The band-split architecture of §14.4 is unaffected as an idea but is no longer the first thing to
build.** Its target — the `~res_pm^4` field-solve term — is already reduced to `~11%` of cost by the
resolution drop alone, so even eliminating it entirely would now buy about `1.12x` at this
configuration. It becomes the right lever again only at a finer force mesh (where the field solve
reclaims dominance, e.g. `47%` at `res_pm=512` and `~77%` at `1024` by the same decomposition) —
i.e. it is the lever for *raising* resolution affordably, not for making the current configuration
cheaper.

**Recommended configuration for inference work, pending the `T(k)` check:** `res_pm=320`,
`N_P=8`, `budget_frac=1.0`, `subcycle_unroll` irrelevant — `21.2 s` per 1 Gpc/h forward evaluation,
`28x` below the `592 s` standard, with science-band phase unchanged (`max(1-r) = 1.5e-4` at
`k<=0.1`) and the amplitude deficit deferred to the transfer nuisance.

## 15. T(k) absorption and the Pallas fused gather, both measured

Two things sec 14.6 left open, tested the same day. Timings again carry the *measured* `1.48x`
contention factor from four concurrent J7 chains (`res_pm=512` reproduces its recorded `60.5 s`
exactly after correction), so raw and corrected are reported side by side.

### 15.1 Does a smooth T(k) nuisance absorb the coarse-mesh amplitude deficit? YES -- and the
### answer relocates the problem rather than closing it

`investigations/tk_absorption_test.py`, against real Quijote N-body at z=0, whole box, no crop.
The acceptance bar is in **nats**, per this project's own standing rule, and rests on an exact
decomposition of the model-error power:

```
P_err = P_a + P_b - 2 r sqrt(P_a P_b) = P_b (1 + T^2 - 2 r T),      T = sqrt(P_a/P_b)
      -> at T = 1 (perfect amplitude absorption):  P_err = 2 (1 - r) P_b
```

so a perfect T(k) leaves *exactly* `2(1-r) P_b`, set entirely by the PHASE channel, and a
parametric T(k) leaves that plus its own misfit. Since a real mode-diagonal T(k) provably cannot
change `r(k)`, separating those two terms **is** the test. `Delta(-lnL) = 0.5 sum_modes
P_err/P_noise` with `P_noise` the stochasticity measured on this project's own Abacus halos
(LRG-like row, `n_bar=3.90e-4`, `alpha0=0.663`, `p_eps2=-2.10`) and `P_sig = b_E^2 P_matter` at
the measured `b_E=1.75`.

| `res_pm` | `1/T` max at ceiling | `k<=0.1` phase nats | `k<=0.1` T-misfit nats | `k<=0.456` phase nats | `k<=0.456` T-misfit nats | max misfit |
|---|---|---|---|---|---|---|
| 320 | 1.359 | 10.18 | **0.014** | 6.15e4 | 29-76 | 1.7-2.2% |
| 320, `N_P=8` | 1.321 | 9.51 | **0.005** | 5.03e4 | 11-33 | 0.6-0.8% |
| 512 | 1.096 | 11.27 | **0.042** | 1.96e4 | 0.7-7.0 | 0.3-0.5% |
| 768 | 1.046 | 3.62 | **0.025** | 3972 | 0.6-0.8 | 0.48% |
| 1024 | 1.019 | 9.75 | **0.026** | 7796 | 0.8-0.9 | 0.54% |

**(1) Absorption works at every depth tested, including `res_pm=320`.** A two-parameter T(k)
reduces the residual amplitude misfit to `0.05-2.2%`, costing `0.005-76` nats -- always well under
`0.2%` of the irreducible phase term. **Absorbability is not the binding constraint at any
resolution.** Of the two families, `T^2 = 1/(1+(k/k0)^n)` beats the polynomial
`1 - c1 k^2 - c2 k^4` consistently (e.g. at `res_pm=320`, `k<=0.456`: `29` vs `76` nats of
misfit) -- worth noting because the polynomial is what the PHASE_INFERENCE/HEFT sampler actually
uses, and it is the weaker form exactly where the deficit is deepest.

**(2) In the science band the phase term is essentially RESOLUTION-INDEPENDENT.** `k<=0.1` phase
nats run `10.2 / 11.3 / 3.6 / 9.7` at `res_pm = 320 / 512 / 768 / 1024` -- scatter with no
monotonic trend (`1024` is *worse* than `768`). **So at `k<=0.1`, coarsening from 1024 to 320
costs essentially nothing in the one channel a T(k) cannot fix.** That is the strongest available
confirmation of sec 14.5's resolution argument, and it is now measured rather than inferred.

**(3) At the `F(k)=1` ceiling it is strongly resolution-dependent** -- `3972 -> 1.96e4 -> 6.15e4`
nats going `768 -> 512 -> 320`, a factor `15`. **If the science case reaches `k~0.456`,
`res_pm=320` is not free; if it stops near `k~0.1`, it is.** That is the whole trade, stated
sharply.

**(4) A caveat that must travel with these numbers.** Even `res_pm=1024` costs `9.7` nats at
`k<=0.1` and `7796` at `k<=0.456`. These are raw matter-field mismatches against Gadget, i.e. an
UPPER bound on model error -- a real analysis fits bias, stochasticity and transfer nuisances that
absorb more than T(k) alone. But the phase part is not absorbable by any mode-diagonal nuisance,
so the honest reading is that field-level inference against real N-body data *out to the LRG
information ceiling* is model-error-dominated at every resolution this project can run, not
noise-dominated. This does not contradict the "forward model is 0.65% of the noise budget"
figure: that was `P_n` from a fitted HEFT operator residual on halos, a different (and legitimately
smaller) quantity than the raw matter-field cross-mismatch priced here.

**(5) Prior arbitrage is the practical requirement this creates.** By this project's own standing
rule, a forward model with `T(k) != 1` opens an arbitrage that scales with `T(k)`. `1/T` at the
ceiling is `1.019` at `res_pm=1024` but `1.359` at `320` -- a `36%`-scale opportunity. A *free
T(k) nuisance in the forward model* does remove the mechanism (the chain no longer needs to inflate
`s` to match amplitude, because the model has another route), unlike whitening, which the rule
correctly notes cannot. **So `res_pm=320` is usable for inference only with the T(k) nuisance
free and fitted; run it with T fixed at 1 and the arbitrage is real and large.** The ceiling
overlay remains the standing diagnostic.

### 15.2 The Pallas fused gather, end-to-end at the configuration where it can matter

`investigations/run_no_split_lowmem_pallas.py` + `bench_pallas_lowmem_gpc.py`. The already-verified
fused CIC gather is wired into the LOW-MEMORY batched driver (not `run_no_split_pallas_fused.py`,
whose monolithic jit does not fit `512^3` particles), replacing `kick_drift_batched`'s three
separate per-axis `gather()` calls with one `fused_gather_multi` on a stacked
`(res,res,res,3)` mesh. `scatter` deliberately left as DISCO-DJ's own (the companion Pallas
atomic-add scatter measured `~0.99x`, a wash).

**Gate first**: fused vs base kick/drift on identical inputs agree to `5-8e-8` relative (float32
roundoff) with an identical momentum ratio, at every `block_n` in `{32,64,128,256}`. A real gotcha
caught by running it rather than reading it: both functions DONATE their `x_mid`/`pi` buffers, so
the gate must hand each call its own fresh copy or the second raises "Array has been deleted".

| config | contended | corrected | vs baseline |
|---|---|---|---|
| `res_pm=320`, `N_P=16`, `block_n=64` | `46.8 s` | `31.7 s` | **`1.15x`** |
| `res_pm=320`, `N_P=16`, `block_n=32` | `47.2 s` | `31.9 s` | `1.14x` |
| `res_pm=320`, `N_P=16`, `block_n=128` | `48.7 s` | `33.0 s` | `1.10x` |
| `res_pm=320`, `N_P=8`, `block_n=64` | `29.5 s` | `20.0 s` | `1.06x` |
| `res_pm=512`, `N_P=16`, `block_n=64` | `59.3 s` | `40.1 s` | **`1.51x`** |

**A real win, and larger at the finer mesh -- the opposite of the naive expectation.** `1.51x` at
`res_pm=512` against `1.15x` at `320`, i.e. the absolute saving grows (`30.1 s` vs `6.9 s`)
even though the gather's *share* of cost is smaller at 512. Consistent with the gather being
mesh-traffic/cache-locality bound rather than weight-arithmetic bound: a larger mesh makes each of
DISCO-DJ's three separate passes more expensive, so collapsing them to one saves more. `block_n`
is mildly optimal at 32-64, as the isolated benchmark found, but the spread here is only `4%` --
much flatter than the isolated `5.2x`-vs-`0.52x` swing, because the gather is no longer the whole
cost.

**The `5.2x` isolated win does not translate to `5.2x` end-to-end, and the reason is Amdahl again,
one level in.** Sec 14.6 measured particle work at `~89%` of per-step cost at `res_pm=320`, but
that `89%` is scatter + three gathers + kick-drift arithmetic; fusing only the gathers addresses a
fraction of it. The honest accounting: gather fusion is worth `1.15x` at `res_pm=320` and `1.51x`
at `512`, not more.

### 15.3 Both levers together

| step | corrected time | cumulative |
|---|---|---|
| `res_pm=1024`, `N_P=16` (the standing default) | `592 s` | `1x` |
| `-> res_pm=320` | `36.3 s` | `16.3x` |
| `-> N_P=8` | `21.2 s` | `27.9x` |
| `-> + Pallas fused gather` | **`20.0 s`** | **`29.7x`** |
| pmwd, mesh 512, 63 steps, nbody only | `14.9 s` | -- |

**`592 s -> 20.0 s`, a `29.7x` reduction, leaving us `1.34x` slower than pmwd's cheapest legal
configuration** (which pmwd cannot make cheaper: `configuration.py:157` refuses a mesh coarser
than the particle grid). Science-band phase accuracy is unchanged throughout
(`max(1-r) = 1.5e-4` at `k<=0.1`), the amplitude deficit is absorbable by a free T(k) to
`0.005` nats of residual, and the cost is a factor `15` in `k<=0.456` phase likelihood if the
science case reaches the information ceiling.

### 15.4 The same question in the geometry production inference actually uses -- and the periodic
### result transfers

`investigations/tk_absorption_aperiodic.py`, on the genuine aperiodic 1 Gpc/h production-inference
chunk (`abacus_1gpc_config`: real Abacus `ic_dens_N576` phases, `hyppm.chunked.run_chunk` with its
own production defaults -- open BC + buffer + 2LPT ghosts + particle-inflow BC, factor-2
ghost-mesh decoupling, `apply_correction=True`, `warm_start_predictor="growth_scaled"`),
`RES_LOCAL=348`, `dx_local=3.4722` Mpc/h -- which sits between the periodic `res_pm=320`
(`dx=3.125`) and `res_pm=288` (`dx=3.472`) points, i.e. it IS "at this depth". `N_P=8`, `z=0.2`.

**A structural limit worth recording rather than working around: `res_local` is LOCKED to the
window's own cell count in `run_chunk`.** The ghost faces are built as
`phi_for_ghosts[idx_x_lo][idx_y][:, idx_z]` with `idx_x = fine_range_to_coarse_idx(lo_x, hi_x, ...)`
-- shape `(hi_x-lo_x)^2`, which must match `phi_c`'s own face shape. So the force mesh cannot be
decoupled from the physical window without reworking the ghost indexing, and a finer aperiodic arm
(`dx=1.953`, the `res_pm=512` analogue) would need a rebuilt window. Not attempted; the periodic
`res_pm=512` absorption numbers in sec 15.1 stand for that point, and sec 15.4's transfer-neutrality
result below is what licenses carrying them over.

Since absorbability depends on the SHAPE of a transfer function, and a shape is a ratio, both added
channels can be characterised without external ground truth:

| ratio | band | max\|T-1\| | poly `1-c1k^2-c2k^4` misfit | `T^2=1/(1+(k/k0)^n)` misfit |
|---|---|---|---|---|
| `T_bound` = aperiodic / periodic, same box/particles/dx | `k<=0.456` | **0.40%** | 0.40% max, 0.12% rms | 0.40% max, 0.12% rms |
| `T_bound` | `k<=0.1` | **0.40%** | 0.40% max, 0.14% rms | 0.39% max, 0.14% rms |
| `T_corr` = `apply_correction` True / False | `k<=0.456` | 9.74% | **0.80% max, 0.46% rms** | 9.74% max, 6.34% rms |
| `T_corr` | `k<=0.1` | 1.48% | **0.028% max, 0.012% rms** | 1.48% max, 0.75% rms |

**(1) The whole open-boundary channel is transfer-NEUTRAL: `T_bound` departs from unity by only
`0.40%` across the entire range.** Same particles, same IC, same `dx`, same warm-start and
correction settings -- the only difference is the boundary treatment -- and it moves the amplitude
transfer by well under half a percent. **This is the result that licenses sec 15.1: the periodic
absorption measurements transfer to the aperiodic production geometry.** Scope, stated plainly: a
shell-averaged amplitude ratio is not a claim that the two arms are physically equivalent (the
periodic same-box arm is the WORSE model -- it lacks the super-box tidal field the aperiodic chunk
imports, which shows up in phase at low `k`, not in this ratio). It is exactly and only the claim
absorbability needs. The `0.40%` is also NOT reduced by either fit, so it is genuine irreducible
scatter rather than smooth structure -- small enough not to matter against a `36%` mesh deficit.

**(2) `apply_correction=True` -- the flagged risk -- is a smooth `~10%` amplitude ENHANCEMENT and
is well absorbed.** `MOVING_MESH_RESULTS.md` recorded that these periodically-fitted coefficients
made `P(k)` measurably worse in an open-boundary context, "an untested extrapolation". That stands
as a statement about distance-to-truth, but it is a different question from absorbability, and the
answer here is reassuring: the polynomial family fits `T_corr` to `0.80%` at the ceiling and
`0.028%` at `k<=0.1`, so at fixed cosmology with a free T(k) the correction injects no
non-absorbable structure.

**(3) A concrete, actionable finding about the nuisance's functional form: neither family covers
both signs, and the one this project's sampler already uses is the right one.** `T_corr > 1`
everywhere (`1.0003`-`1.0974`), and `T^2 = 1/(1+(k/k0)^n)` is structurally incapable of
representing `T > 1` -- it fails outright (`9.74%` misfit, i.e. no better than no fit at all),
while the polynomial handles it easily. The mesh deficit of sec 15.1 has the opposite sign, where
the power-law was the better fit. **So the nuisance must be able to represent `T > 1` and `T < 1`;
`1 - c1 k^2 - c2 k^4` (the PHASE_INFERENCE/HEFT sampler's own choice) can, and should be kept for
that reason, accepting that it is the weaker fit where the deficit is deepest.** If a sharper form
is ever wanted, it needs to be two-sided by construction -- e.g. a ratio of polynomials -- not the
one-sided power law.

Wall time, same contended node: aperiodic `53.4 s` (`corr=True`) and `53.2 s` (`corr=False`) per
1 Gpc/h chunk at `N_P=8`, against `25.2 s` for the periodic solve on the same local box -- so the
open-boundary machinery (ghost solve on the decoupled mesh every step, plus the inflow BC) costs
about `2.1x`, which is the price of the capability, unchanged in character from what sec 8 already
reported for the lightcone pipeline.

## 16. Pushing the science band to k=0.3, and how to apply T(k) with no FFT

The requirement that sets everything here: **the science must reach `k~0.3`, or this offers nothing
over EFT/LEFTfield.** Sec 15.1 had already flagged that `res_pm=320` is free at `k<=0.1` and not
free at the ceiling; this section measures the `k<=0.3` frontier directly and settles the
configuration. Timings again carry the measured `1.48x` contention factor.

### 16.1 `res_pm=512`, `N_P=8`, fused: the configuration that reaches k=0.3

Accuracy against real Quijote N-body at z=0, whole box, no crop
(`investigations/tk_k03_accuracy.py`):

| arm | `t_dyn` corrected | `r(0.3)` | `P(0.3)` | max\|dP\| raw, `k<=0.3` | **post-T** | max(1-r), `k<=0.3` | nats post-T |
|---|---|---|---|---|---|---|---|
| `res_pm=320`, `N_P=8`, fused | **20.0 s** | 0.9918 | 0.7292 | 27.08% | 0.38% | 8.19e-3 | 3590 |
| `res_pm=512`, `N_P=16` | 60.5 s | 0.9962 | 0.9053 | 9.55% | 0.59% | 3.80e-3 | 1965 |
| `res_pm=512`, `N_P=16`, fused | 40.1 s | 0.9962 | 0.9053 | 9.55% | 0.59% | 3.80e-3 | 1965 |
| **`res_pm=512`, `N_P=8`, fused** | **30.4 s** | **0.9981** | 0.9098 | 9.02% | **0.25%** | **1.85e-3** | **861** |
| `res_pm=768`, `N_P=8`, fused | 88.8 s | 0.9987 | 0.9582 | 4.18% | 0.39% | 1.30e-3 | 730 |
| `res_pm=768`, `N_P=16` | 254 s | 0.9993 | 0.9578 | 4.33% | 0.95% | 7.25e-4 | **388** |
| `res_pm=1024`, `N_P=16` (standing default) | 592 s | 0.9982 | 0.9844 | 1.73% | 1.08% | 1.78e-3 | 1049 |

**`res_pm=512`, `N_P=8`, fused BEATS the `res_pm=1024`/`N_P=16` standing default at `k<=0.3` --
`861` vs `1049` nats post-T -- at `19.5x` less wall time.** Its `max(1-r)` over `k<=0.3` is
`1.85e-3` against the reference's `1.78e-3`, i.e. matched, and after a fitted T(k) its amplitude
residual is `0.25%` against the reference's `1.08%`. **`res_pm=320` does NOT reach `k=0.3`**
(`8.19e-3`, `4.2x` worse in nats) -- sec 15.1's caveat, now confirmed at the band that matters. So
the recommendation from sec 14.6 changes: **`res_pm=512`, not `320`, once `k=0.3` is the
requirement.**

**In every arm the T-misfit term is `0.2-0.8` nats against a phase term of `388-3590`.** Absorption
is not the constraint anywhere on this frontier -- the decomposition is now printed explicitly, and
it is phase, uniformly, by three to four orders of magnitude.

**A reproducible surprise worth acting on: `res_pm=768` beats `res_pm=1024` at `k<=0.3`** (`388` vs
`1049` nats at `N_P=16`; `max(1-r)` `7.25e-4` vs `1.78e-3`). Confirmed independently by sec 15.1's
own table at two other bands, so this is not bin noise. **The likely mechanism is already
documented in this project**: `res_pm=1024` is exactly `2x RES_PARTICLE`, the commensurate ratio at
which the interlacing investigation measured a degenerate CIC deposit (`56.5%` of mesh cells
near-empty at `z_ini`, because `dx_particle = 2 dx_mesh` puts every barely-displaced particle in
one cell), while `res_pm=768` is the deliberately non-commensurate `3/2` the HEFT program already
adopted for that reason. **This makes the standing `RES_PM=1024` convention questionable at
`k<=0.3`, and `res_pm=768` the better fine-mesh choice** -- `res_pm=768`/`N_P=16` is the most
accurate configuration measured here, and `res_pm=768`/`N_P=8`/fused (`88.8 s`) is the natural
middle rung.

`N_P=8` beats `N_P=16` at `res_pm=512` on every metric (`r(0.3)` `0.9981` vs `0.9962`), reproducing
the direction the Quijote `N_P` sweep already found at `res_pm=1024` -- a second, independent
confirmation that `N_P=16` is past the sweet spot, not at it.

**Pallas regression at `res_pm=512`/`N_P=16`**: every k-resolved statistic is identical to four
decimals (`r(0.3)` `0.9962` both; nats `1965` both; `max(1-r)` `3.803e-3` vs `3.804e-3`), while the
pointwise field difference is `2.9%` of the field's own std. That is this project's own documented
gravitational-chaos amplification of the gate-level `5-8e-8` float32 difference over 16 nonlinear
steps, not a code discrepancy -- and the k-resolved agreement is the meaningful check.

### 16.2 T(k) with no FFT, in the aperiodic/lightcone geometry: as a short real-space stencil

**Mechanism.** `operators.apply_laplacian`'s 7-point stencil has symbol
`lam(k) = -(4/dx^2) sum_i sin^2(k_i dx/2)` (`kernelsplit.lambda_disc`), and `lam -> -k^2` at small
`k dx`. So a transfer function polynomial in `k^2` is a polynomial in `lam`, and a polynomial in
`lam` is applied by repeated `apply_laplacian`:

```
T * f  =  a0 f + a1 L f + a2 L^2 f + ... ,      L = apply_laplacian(., dx)
```

with **stencil radius = polynomial degree**, in cells. No FFT, no periodicity assumption, no window
leakage. This is not a new construction -- it is exactly what `kernelsplit.refit_composite_ratio`
already does for the composite force ratio (`c0 phi + c1 delta + c2 apply_laplacian(delta)`), and
the general case is the local prior's own `(e1,e2,e3)` invariant basis.

**Three rules, each of which this project already learned and each of which cost a measurable
amount when checked here** (`investigations/tk_local_stencil.py`, at `res_pm=512`'s fitted T):

1. **Fit against the EXACT 3D discrete symbol on the real mesh grid, never the continuum Taylor
   series.** At `k=0.3`, `dx=1.953`: `sin^2(k dx/2) = 0.0834` against `(k dx/2)^2 = 0.0858`, a
   `2.83%` error in the leading coefficient alone.
2. **Taper the target to exactly 1 above the band, and fit over the FULL Brillouin zone.** The
   fitted `T = 1 - 0.657 k^2 + 1.196 k^4` reaches **`T = 67.9` at the box corner**
   (`|k| = sqrt(3) k_Nyq = 2.786`): applied spectrally over the whole mesh it amplifies corner
   modes ~68x and destroys the field. This is this project's own standing rule ("a fitted operator
   must be constrained over the ENTIRE domain it will be evaluated on") and **it applies to the FFT
   form exactly as much as to the stencil form -- it is a property of the nuisance, not of how it
   is applied.**
3. **Weight the in-band modes.** Equal per-mode weighting over the full zone starves the in-band
   structure, because mode count grows as `k^2` and the tapered target is flat at 1 over most of
   the zone -- measured `2.98%` in-band residual unweighted against `0.38%` weighted. Same "sliver
   geometry" problem, same fix, as the composite-ratio refit's own `science_weight`.

**Result, with all three applied** (target tapered over `k in [0.456, 0.9]`, fitted over the full
zone with in-band modes weighted `100x`):

| form | stencil radius | max resid, `k<=0.3` | rms | max\|T\| over full zone |
|---|---|---|---|---|
| naive continuum `k^2 -> -lam`, untapered | 2 | 0.113% | 0.042% | 10.8 |
| weighted poly in `lam`, degree 2 | 2 | 2.98% | 1.41% | 1.39 |
| **weighted poly in `lam`, degree 3** | **3** | **1.11%** | 0.43% | **1.06** |
| weighted poly in `lam`, degree 4 | 4 | 0.377% | 0.145% | 1.18 |

**A structural bonus worth stating explicitly: a polynomial in `lam` is INTRINSICALLY BOUNDED,
because `lam` itself is (`|lam| <= 12/dx^2`), whereas a polynomial in `k^2` is not.** The same
coefficients that give `67.9` at the corner in the spectral form give `10.8` in the stencil form.
**The no-FFT form is structurally safer than the FFT form, not merely cheaper.**

**Cost in nats, which is what decides it.** At `res_pm=512`/`N_P=8` the ideal spectral T leaves
`0.224` nats of misfit against `861` nats of phase. A degree-4 stencil raises the amplitude
residual from `0.125%` to `~0.40%`, and misfit scales as residual^2, so `~2.3` nats -- `0.3%` of
the phase term. Degree 3 gives `~18` nats, `2%`. **Both are negligible; degree 3 (radius 3 cells)
is the recommended default, degree 4 if margin is wanted.**

**Where to apply it, and why real space is the right choice rather than a concession.** The
nuisance belongs on the model's output density (`d = T * M(s) + noise`), applied in real space. A
radius-3 stencil needs 3 cells of margin, against the `30`-cell buffer `run_chunk` already carries
-- three orders of magnitude of headroom, and no new machinery. **More importantly: a real-space
stencil is the only form that composes with a REAL-SPACE likelihood, and a real-space likelihood
is what an aperiodic/lightcone geometry wants** -- a per-chunk periodic FFT for the likelihood
would itself hit the tophat window-leakage problem this project already has a standing rule about.
So the local-stencil form is not an optimization to be traded against accuracy; it is the
structurally correct representation for this architecture, and it happens to cost `~2` nats.

### 16.3 Recommended production configuration for k=0.3 inference

```
BOXSIZE        1000 Mpc/h        RES_PARTICLE   512
RES_PM         512               N_P            8
gather         Pallas fused (block_n=64)        T(k)  free, degree-3 poly in lambda_disc (radius 3)
```

`30.4 s` per 1 Gpc/h forward evaluation (`19.5x` below the `592 s` standing default), `max(1-r) =
1.85e-3` and post-T amplitude residual `0.25%` over `k<=0.3`, with T(k) applied as a radius-3
real-space stencil -- zero FFTs in the correction, fully compatible with the aperiodic/lightcone
geometry, and (sec 15.4) with the open-boundary channel measured transfer-neutral to `0.40%` so the
periodic calibration carries over. If more accuracy is wanted at `k<=0.3`, the next rung is
`res_pm=768` (`N_P=8` fused, `88.8 s`, `1.30e-3`; or `N_P=16`, `388` nats, the best measured) --
**not** `res_pm=1024`, which is measurably worse at this band for a documented reason.


## 17. The RSD painting layer, the RES=512 gradient, and where inference stands

This section covers a long arc whose full working is in `PAINT_SPEED.md` sections 8-21. It starts
from "the deposit is 81.5% of a gradient" and ends with a full 1 Gpc/h, RES=512 box running
forward AND gradient with production systematics on one 40 GiB A100, plus a domain-decomposed
inference loop across the node's GPUs. Several conclusions here REPLACE earlier ones; those are
flagged.

### 17.1 What was promoted into `hyppm/`

Five new production modules, all gated before promotion (suites P, Q, R, S -- 46 tests, all
passing alongside the pre-existing E4/E5/D/momentum gates):

* `hyppm/paint.py` -- the LOS-dispersion deposit (exact cell-integrated Gaussian stencil, the
  SVD low-rank factorisation, the cell-binning deconvolution).
* `hyppm/paint_scatter.py` -- shared-stencil multi-channel TSC scatter.
* `hyppm/paint_gather.py` -- the adjoint partner: `gather_multi`, `scatter_multi_scan`, and
  `short_range_acceleration_lowmem`, all `lax.scan`-chunked with hand-derived VJPs.
* `hyppm/paint_fused.py` / `paint_fused_scan.py` -- the RSD deposit as ONE primitive
  `(pos, weight, sigma) -> one mesh`.
* `hyppm/dispersion.py` -- the `sigma_v` expansion and the RSD shift.

They are deliberately NOT imported by `hyppm/__init__.py`: the force solve must not acquire a
dependency on the painting layer, and Gate Q6 checks that importing them leaves
`hyperbolic.step` and `operators.apply_laplacian` bit-identical.

### 17.2 The RES=512 gradient: from "does not run" to 111.7 s

`profile_gpc_res512.py` established the starting point: at BOXSIZE=1000 / RES=512 (134.2M
particles) **nothing ran**. DISCO-DJ's `scatter` VJP wants an `f64[n, 27, 3]` -- 87 GiB -- and
`kernelsplit.short_range_acceleration` fails in its FORWARD at 51.25 GiB, both inside unchunked
preprocessing that `chunk_size` structurally cannot reach.

Five changes closed it, and the two that mattered most were found by reading the compiler rather
than by reasoning:

1. **The 41-tap LOS stencil, not the scatter, was the largest consumer.** An HLO buffer probe
   showed `f64[512,512,511]`, `[...,510]`, `[...,509]`, ... -- XLA lowers each `jnp.roll` to a
   slice pair plus a concatenate -- with rematerialization reporting "can't reduce memory use
   below 25.51GiB". A periodic 1-D convolution IS a circulant product, so the whole stencil
   became one `(res^2, res) @ (res, res)` GEMM: a 2 MiB matrix, no intermediates.
2. **Python chunk loops UNROLL.** One cause behind two symptoms that had looked unrelated:
   RES=512 compiles running past ten minutes (now ~3 s), and `chunk` never bounding the peak --
   which is what made three successive `custom_vjp` placements inexplicable. `lax.scan` fixed
   both.
3. The fused deposit boundary, so the `M+1` channel weight vectors and channel meshes never
   cross a function boundary (~30 GiB of interface at RES=512).
4. Shared-stencil, hand-differentiated gather/scatter for the force loop.
5. Two allocation mistakes of my own: the Lagrangian grid `q` was a CAPTURED CONSTANT (XLA
   warned "4.30GB of constants captured during lowering"), and the six HEFT operator meshes were
   computed before the dynamics but consumed after it, pinning 6 GiB across every BullFrog step.

**Result: RES=512 forward 33.8 s / 12.04 GiB; gradient 111.7 s / 34.23 GiB, float32, N_P=8.**

### 17.3 BPTT: N_P=8 at RES=512, and a wrong diagnosis corrected

An intermediate version of this work concluded that "the forward's own working set genuinely
grows ~2.9 GiB per step" and that `N_P = 2` was the ceiling. **That was wrong.** It grows only
because the BullFrog loop was an unrolled Python `for`. Rewriting it as a `jax.lax.scan` with a
checkpointed body -- genuine backpropagation through time -- makes the forward `N_P`-INDEPENDENT
(29.18 -> 12.04 GiB at `N_P=8`, and 12.04 at `N_P=4` too) and drops the gradient's slope to
exactly 4.0 GiB/step, which is precisely the carry `(x, pi, phi, phi_prev)` in float32.

Segmented (square-root) BPTT then closed the rest: store `N_P/K` carries and replay `K` steps.
`SEG=4` is the production setting (47.4 / 36.6 / **34.4** / 38.1 GiB for `SEG` 1/2/4/8).

`lax.scan` needs one static `field_subcycle` length while the CFL schedule gives each step its
own (`m_n = 2479, 1322, ..., 687`). The substitution is to run `m_max` substeps everywhere at
`deta' = (m_n deta_n)/m_max` -- the same conformal interval in more, smaller substeps, a finer
discretisation and unconditionally stable. It costs 2.30x the arithmetic; bucketing consecutive
steps recovers most of it (1.29x at 2 buckets, 1.10x at 3) but costs memory and does not fit.

Verified against the ORIGINAL unrolled native-`m` implementation at matched configuration
(RES=256, same `dx`, N_P=8, float64): **identical `mesh std` and `|grad| = 6557.07` for every
variant.** Gated as suite S (4/4), with the uniform-`m` step gated honestly as a CONVERGENCE
claim (2.1e-4), not an identity.

### 17.4 Resolution vs accuracy vs cost, against real Quijote N-body

Matched resolution (particles and mesh at `RES`) in a 1 Gpc/h box, real Quijote phases, compared
to Quijote's own `disp_z0.0` real Gadget output. T(k) is a degree-3 polynomial in `lambda_disc`
(radius-3 real-space stencil, no FFT), `c0` pinned, in-band weight normalised, tapered above the
band.

| RES | k_Nyq | forward | **gradient** | grad mem | **r: 1% / 5%** | P+T: 1% / 5% |
|---|---|---|---|---|---|---|
| 256 | 0.804 | 2.37 s | 7.81 s | 4.68 GiB | 0.216 / 0.335 | 0.056 / 0.256 |
| 320 | 1.005 | 5.49 s | 17.75 s | 8.98 GiB | 0.244 / 0.443 | 0.119 / 0.244 |
| **384** | **1.206** | **11.17 s** | **35.85 s** | **15.39 GiB** | **0.291 / 0.531** | 0.081 / 0.231 |
| 512 | 1.609 | 33.8 s | 111.7 s | 34.23 GiB | 0.427 / 0.787 | 0.066 / 0.227 |

**A predictive rule fell out of this**: expressed as a fraction of each level's own Nyquist,
1% phase agreement holds to `0.24-0.27 k_Nyq` and 5% to `0.42-0.49 k_Nyq`, at EVERY resolution
tested. So to get 1% phase out to some `k`, you need roughly `RES >= 4 k BOX / pi`. Two
consequences:

* **`R_nyq = 4` -- the band-slaving convention `ladder_schedule.kmax_for_ngrid` has assumed all
  along -- is now measured, not argued.**
* **For a `k <= 0.3` science band, RES=384 is the value-for-money point**: `r` within 1% to
  `k = 0.291`, essentially the whole band, for a 35.9 s gradient in 15.4 GiB. RES=512 extends 1%
  phase to `k = 0.427` for 3.1x the time and 2.2x the memory.

`r(k)` is the honest discriminator throughout, because T cannot change a correlation coefficient.
Note that after T the 5% P-ratio reach is nearly FLAT across resolution (0.23-0.26): once a
smooth nuisance absorbs the amplitude systematic, amplitude stops distinguishing configurations
and the whole distinction moves into `r`.

**Resolution ceiling on a 40 GiB A100**: forward+gradient tops out at **RES=512** and it is a
hard edge -- RES=528, 3% more linear resolution, already misses (37.46 GiB against ~35 usable),
and the requirement tracks `res^3` almost exactly. Forward-only reaches RES=704 (63.1 s).

### 17.5 Aperiodic and FFT-free: measured, and mostly cheap

Per forward the model carries 14 FFTs, and they cost **1.9%** of a RES=512 evaluation -- so
removing them is a GEOMETRY question (a periodic FFT is unusable on the lightcone/buffered
domains `hyppm.chunked` serves), not a speed one. Thirteen of the fourteen collapse into ONE
inverse-Laplacian solve: `psi_1 = grad phi`, the tidal tensor `D_ij = d_i d_j phi` and
`O_lap` all descend from one potential. Taking those derivatives as local finite differences at
production `dx`, k<=0.3: `1-r` of `1.1e-05` to `4.9e-04` with a 2.7-7.3% amplitude gain -- the
familiar composite-ratio systematic, one shared error, already correctable.

The remaining solve, done by this project's own `hyperbolic.step` relaxation, converges in
exactly one box crossing and costs 178x one FFT solve -- but only **+9%** of a forward, because
the solve was never where the time was. A full FFT-free aperiodic HEFT+RSD MAP chain was built
and runs (`aperiodic_heft_rsd_nofft.py`): loss 5.01e6 -> 1.59e5 over 60 iterations from a cold
prior draw, `r(k)` reaching **+0.82 at k=0.26**. The one component that does NOT go local cheaply
is the PRIOR -- its degree-3 stencil misfits by 0.54 in-band against 0.076 for the filter -- which
is exactly what the `local-prior-gaussian` branch exists for and needed degree 8 across three
tiers to solve.

### 17.6 Domain-decomposed inference across GPUs

`chunk_infer_parallel.py`. The parameter is the whole box's `delta_L`; the real-space chi^2
decomposes exactly over disjoint cores, so the gradient is computed on 500 Mpc/h chunks
(core + buffer patches) dispatched `n_device` at a time with `jax.pmap` and summed back onto one
global field. This is the gradient-assembly experiment recorded elsewhere in this project as
BLOCKED on GPU memory; the fused/scanned primitives of 17.2 make the per-chunk footprint small
enough to run four at once.

Demonstrated at global RES=256 (eight 500 Mpc/h cores of 128^3 + 32-cell buffer -> 192^3
patches, 4 GPUs): **16 MAP iterations in 178 s**, converging to `r = 0.9999` through the middle
of the band and `0.9994` at the band edge. The convergence animation (density slices with the
chunk boundaries drawn, plus `P(k)` ratio and `r(k)` with the band edge marked) is at
`results/chunk_infer_convergence.{gif,mp4}`. The RES=512 version is submitted as
`slurm/chunk_infer_512.sbatch` (job 58247220).

The one consistently poor mode is the box fundamental (`r(k_F)` swinging 0.26-0.99 between
iterations). That is the already-documented limitation of a buffered periodic sub-box -- the
patch cannot see the super-box tidal field at its own longest mode -- and it is the thing
`hyppm.chunked.run_chunk`'s open boundaries and 2LPT ghosts exist to fix; this demonstration uses
periodic patches, which is the stated approximation.

### 17.7 The resolution ladder: retried, and retracted again

`LADDER_RESULTS.md` retired the resolution ladder. 17.4 gave two reasons to retry -- the band
slaving is right (`R_nyq = 4`, now measured) and the failure mode was AMPLITUDE, which T(k)
absorbs. Retried with per-rung T(k) on a 500 Mpc/h sub-box, `128 -> 160 -> 192 -> 256`:

**The direct solve wins: `r = 0.999` in every shell in 171 s, against the ladder's 285 s with two
shells below 0.99.** An intermediate version of this experiment reported the opposite, and the
difference was a bug in my own nuisance profiling -- `sqrt(P_data/P_model)` diverges when the
model has little power, which is exactly the state at rung entry, and for the DIRECT arm that
state is `s = 0` on the very first call. Both arms were crippled; the ladder was crippled less.
Clamping the profiling target to `[0.2, 5]` takes the direct arm from `.946/.959/.922` to `.999`
everywhere.

Two lessons worth carrying:

* **A profiled nuisance needs bounds for the same reason a fitted operator does.** This project's
  standing "constrain it over the entire domain it will be evaluated on" rule was written about
  polynomial symbol fits; it applies verbatim to a ratio-estimated transfer function, where the
  unbounded direction is small model power rather than large `k`.
* **A control arm can be sabotaged by a shared component and still look controlled.** Both arms
  called the same `fit_T`, so the A/B felt fair -- but the bug's severity depended on the state
  each arm was in when it called it, which differed by construction.

A hard constraint also surfaced: **a 500 Mpc/h sub-box of the 512^3 Quijote super-box has exactly
256 cells** (`dx = 1.9531`), so a ladder finer than RES=256 on that sub-box is asking for
information the super-box never had. And halving the box DOUBLES the CFL substeps at fixed `RES`
(12921 vs 6460 at RES=384) -- a sub-box is more expensive per mesh cell than the super-box, not
less.

### 17.8 Standing rules this arc added

* **`R_nyq = 4`** is the measured band-slaving constant: 1% phase to `0.25 k_Nyq`, 5% to
  `0.45 k_Nyq`, at every resolution.
* **A dtype knob is safe for smooth arithmetic and dangerous for any DISCRETE decision made from
  floating-point quantities.** `build_operators_jax(dtype=float32)` silently broke because
  `mask = (kmag <= lam)` is knife-edge and this project's configs routinely put whole shells of
  modes exactly on `lam` -- 4.8e-2 error on a plain sharp-k filter. Sharp-k masks, `searchsorted`
  edges and `round`-to-cell belong in the highest precision available regardless of the
  surrounding arithmetic.
* **A fit weight expressed per-mode is not resolution-independent.** "Weight the band 100x"
  balances at RES=256 (where `k<=0.3` is ~1% of the Brillouin zone) and loses 10:1 at RES=512
  (~0.1%), silently collapsing T(k) to 1. State such weights as a share of total weight.
* **A compiled memory figure inside budget is not evidence a configuration runs.** RES=736
  compiles at 34.23 GiB -- inside the ~35 GiB that runs elsewhere -- then the process is killed
  with no traceback and no `RESOURCE_EXHAUSTED`.
* **Multi-channel benchmarks must use genuinely independent channels.** Driving them with
  `jnp.repeat(w, C, axis=1)` lets XLA collapse the work and hands the primitive the very sharing
  it exists to exploit.

### 17.9a The eta(k) gate, now run

`PHASE_INFERENCE.md` sec 8 says "never report a reconstruction without `eta(k)`"; 17.5 and 17.6
above did exactly that, and `PAINT_SPEED.md` sec 23 corrects it. First measurement:
**`eta = 1.0000` at every shell above the lowest -- the chunked pipeline is AT the Wiener bound,
so 17.6's `r = 0.9999` is optimal rather than merely good -- and the gate FAILS at
`min eta(k<0.3) = 0.736`, entirely from the box fundamental.** Because `r_W = 1.0000` there, that
failure is attributable to the PIPELINE rather than to missing information, which is precisely
the discrimination absolute `r` cannot make. It reaches sec 22's structural conclusion from the
reconstruction alone, independently of the gradient comparison.

Caveat that bounds the claim: `r_W ~ 1` across the band because the mock has 10% Gaussian noise
and NO shot noise. A realistic sample has `r_W ~ 0.78` at `k = 0.14` (sec 1.3's own table), and
the hard part of reconstruction is where the bound is far below unity. The next measurement is
`PHASE_INFERENCE.md`'s P3.2 -- Poisson noise at `n_bar = 1.5e-4`, re-infer, re-score -- and the
machinery for it is now wired in.

### 17.9 Open items

* **The RES=512 gradient is 111.7 s and the 60 s target was not reached on 40 GiB.** Both levers
  that would reach it are built and measured -- bucketing (B=3: 1.93x faster) and `G_SAVEPHI`
  (1.40x), composing to 2.67x, i.e. ~42 s -- and both need 2-8 GiB more than the device has.
  On a 48 GiB card it is immediate, with no code change beyond two environment variables.
* **The `custom_vjp` for the chunked scatter** (`hyppm/paint_scatter_vjp.py`) is correct to
  3e-16 and gated, but does not beat `jax.checkpoint` on memory; `use_custom_vjp` defaults False.
* **`hyppm.chunked.run_chunk` is not wired into the parallel inference loop** -- 17.6 uses
  periodic patches, so the box fundamental is unconstrained. Wiring the open boundaries in is the
  natural next step and is the difference between a demonstration and a production chain.
  **Now diagnosed rather than suspected** (`PAINT_SPEED.md` sec 22): the chunked gradient's
  correlation with a monolithic whole-box gradient collapses to `r = 0.31-0.70` for modes longer
  than a core, while modes above `~3 k_F(core)` are reproduced to `r > 0.97`. It is structural,
  not an optimiser budget problem. Two mechanisms, not one: a periodic patch is blind to a
  super-patch ramp (lost correlation) AND overlapping buffers let several chunks respond
  coherently to the same long mode (amplitude 2-4x TOO LARGE, not suppressed -- the opposite of
  what I predicted). Widening the buffer does not help and is not even monotonic. The control
  that validates the assembly machinery: at a buffer wide enough that the patch IS the whole box,
  the chunked gradient reproduces the monolithic one to `r = 0.9986-1.0000`, so the error is
  physics rather than a bug in the extraction or scatter-back.
* The Gate-style E4/E5/momentum suite has still not been run against `hyppm/chunked.py` itself.

## 18. The estimator, the barrier, and why the chunked MAP's low-`k` shell was unstable

Full account in `PHASE_RESULTS.md` (six sections, from "The estimator, written down explicitly").
Four results, in the order they matter.

### 18.1 The 1528-nat two-basin barrier does NOT survive at production scale

`investigations/barrier_two_basins.py`. Two nonlinear-CG-converged MAP arms on the SAME data at
`256^3` / 1 Gpc/h (`8.74` box crossings against the original measurement's `43.7`, `~64x` more
modes), one from `s = 0` and one from the truth, then a line scan between the converged points
extended past both ends:

    -lnP(truth arm) = 7.527976e6     -lnP(cold arm) = 8.678627e6
    peak between    = 8.545936e6 at t = 0.938   -- BELOW the shallower endpoint
    BARRIER = -1.33e5 nats           monotonic between the endpoints: ONE basin

The truth arm IS a minimum along the direction (turning point at `t ~ -0.07`); the cold arm is
not -- past `t = 1` the energy only rises, so the only downhill direction points at the truth
basin. **The cold arm STALLED; it is not in a second basin.** `sec 13.3`'s "two chains give
disjoint 95% CIs and `exp(-1528)` means neither can escape" is a `RES=64 / BOX=200` property and
does not transfer. One realization, one seed, straight-line scan -- the same criterion the
original used.

A first attempt scanned from the SAVED 16-iteration reconstruction and found the same
monotonicity, but that endpoint is not a minimum at all (`-lnP` is `14-27x` the truth's), so it
measured a slope. Kept in the record because the harness validation is useful: at `t = 1` the
RES=512 scan returns `1.821126e+09` against the inference run's own recorded final loss of
`1.821126e+09`, every digit.

### 18.2 Two estimators for two deliverables, and Neyman-Scott is far worse at scale

Marginalized posteriors (`b` integrated in closed form, the field sampled) for cosmology; the
field MODE scored with `eta(k)` for reconstruction. The record forces the split: the posterior
mean is worse than the mode in phase (`0.998 -> 0.802`), and `-lnP` is anti-correlated with
parameter accuracy (Spearman `-0.446`).

`investigations/estimator_two_deliverables.py` measures it at `512^3` / 1 Gpc/h for the first
time. At the TRUE field all five bias coefficients recover within `2.35 sigma`. At the chunked-MAP
field, profiling is off by up to **`49,509 sigma`**, with `b_lap = -21.26` against a true `0.1` --
essentially the same biased VALUE as the `-20` recorded at `RES=64`, where the pull was
`50-113 sigma`. The bias is a property of profiling and does not average down; the error bar
shrinks as `1/sqrt(V)`. **Neyman-Scott gets catastrophically worse with more data.**

Honest qualification: marginalizing `b` at a FIXED field moves it by `4e-4` (volume term
`-45` nats against a `10^8`-nat likelihood). The closed form removes five dimensions for free and
is exactly correct, but the FIELD is the dominant nuisance and must still be integrated -- which
is what `heft_p3_1_marginalize_b.py`'s own docstring always said, now quantified.

Consequence: cold-start field HMC comes off the critical path (deliverable B's mode supplies the
warm start deliverable A needs), and 18.1 is what licenses trusting that warm start.

### 18.3 The low-`k` instability is CONDITIONING, and three measured fixes

The `r((2,0,0)) = -0.2946`, `T = 2.33` in the saved 16-iteration RES=512 reconstruction read like
structural blindness of a periodic patch to core-commensurate axis modes. **That reading is
retracted**: run to 30 iterations even the unmodified pipeline recovers it (`r = 0.9947`). What is
real is that the shell oscillates for tens of iterations and never settles, so a single-iterate
`eta` is a stopping-point lottery -- the RES=512 run's recorded `0.9607 PASS` sat five iterations
after a `+0.408`.

Measured at `RES=256`, same mock/seed/buffer, 30 iterations (`eta` min over the last ten):

| change | final `-lnP` | `eta` min last10 |
|---|---|---|
| status quo (patch-local elliptic, steepest descent) | `7.121e7` | 0.5427 |
| + whole-box elliptic solves (cost-neutral: `734 s` vs `745 s` / 30 iters) | `6.775e7` | 0.7792 |
| + nonlinear CG instead | `1.358e7` | 0.9474 |
| + **L-BFGS** instead | **`1.057e7`** | 0.9749 |
| + **band-limited likelihood, `k <= k_Nyq/4`** | -- | **0.9998** |

Adam is a cautionary result: divergent at `lr = 0.02` (`eta = -0.10`), fine at `0.002` (`0.9834`).
A method with no line search has no protection against exactly the over-amplified low-`k`
direction that is the problem.

**The band restriction is the largest single effect**, and it is this project's own standing
`T(k)` prior-arbitrage rule applied to the likelihood's SUPPORT rather than to a nuisance: an
unbanded chi^2 asks the MAP to fit residual where the forward model's transfer is not 1, the chain
buys likelihood there by inflating `delta_L`, and the nonlinear model couples that back down into
the long-wavelength directions. Every chunked-MAP result before this session used an unbanded
real-space chi^2 and a line-searched steepest descent.

The established step-count anneal (`LADDER_RESULTS.md` sec 9) was tried and **does not pay here**,
for a measured reason: `T(k; s) = 1.002-1.007` inside the band at every rung, so the coarse rungs
are not a cheaper approximation to an easier problem. An equal-budget fixed-`s=8` control beats
the `s = 1,2,4,8` anneal `4.4x` in the objective. That is sec 9's rule ("measure `T(k)` rather
than assume a sufficiency factor") correctly returning "do not anneal".

### 18.4 Production-scale result, `RES=384` / 1 Gpc/h

`chunk_infer_anneal.py` with the recommended configuration (band-limited, whole-box elliptic,
L-BFGS), four GPUs, `N_P=8`, 30 iterations in `811 s`:

    GATE eta(k) >= 0.90 for k < 0.3 :  min = 0.9997   PASS
    min eta over the last ten iterations = 0.9976;  3 of 30 iterations below 0.9, all in the first 11

Every low-`|n|` mode between `r = 0.9987` and `1.0000`, amplitudes within `3.5%`. `(2,0,0)` --
the mode this session started by calling structurally blind -- is at `r = 0.9999`, `T = 0.9874`.

### 18.5 Recommended configuration, and what is open

1. Band-limit the chunked likelihood to `k <= k_Nyq/4`, applied to the ASSEMBLED global residual
   with a smoothstep taper; the cores stay independent and couple only through one filter.
2. L-BFGS (`m = 10`); CG close behind.
3. Whole-box elliptic solves (2LPT `psi1` and the HEFT operators), sliced per chunk.
4. Do not anneal the step count without measuring `T(k; s)` first.
5. Report `eta` as a minimum over a late window, never a single final iterate.

Open: `RES=512` in this configuration OOMs (a memory problem with two named routes, not a physics
one); P3.2's Poisson noise, since `r_W = 1.0000` here makes the gate a strong pipeline test and
silent about the regime real data lives in; a second seed for 18.1; and whether the open boundary
(`chunk_infer_openbc.py`, built and validated) buys anything now that the band and the optimizer
are fixed.

Also found while wiring: **`hyppm.chunked.run_chunk` is not `jax.jit`-traceable** -- only
`jax.grad`-traceable, because it calls `kernelsplit.refit_composite_ratio` and
`driver.bullfrog_schedule` internally and both convert `jnp` results to numpy. A purely additive
`correction_coeffs` parameter fixes half of it; making the schedule injectable the same way is the
remaining piece.

### 18.6 CG + the `k_max` anneal at RES=384, and the open-BC forward tested

Repeated at production resolution with CG (the user's preference; CG and L-BFGS were a tie at
equal wall time). **The anneal loses again**: `-lnP` `7.508e6` against the fixed-`s=8` control's
`1.746e6` (`4.3x`, against `4.4x` at `RES=256` with L-BFGS), `eta` min over the last ten `0.9727`
against `0.9981`. The `T(k;s)` check reproduces `RES=256` -- `1.001-1.007` in band at every rung,
so there is no step-axis deficit to exploit; note the SIGN is opposite to `LADDER_RESULTS.md`
sec 9's case (slight OVER-transfer at the band edge, `1.105`, rather than `0.51` under), same rule,
same verdict. The rung transitions are actively destructive here: in-band `eta` drops to `0.72`
and `0.66` on entering rungs 2 and 3 and takes several iterations to recover.

**The control is the best chunked-MAP reconstruction in this project: every low-`|n|` mode at
`r = 1.0000`, amplitudes inside `0.4%`, `eta(k<0.3) = 1.0000`.**

Animations in the house style, with the fitted band shaded and the `k_max` marker sliding right as
the rungs advance: `results/p_suite/chunk_infer_cg384{anneal,control}.webm` (VP9 -- `libx264` is
not built into this node's `ffmpeg`).

**The open-BC forward (`hyppm.chunked.run_chunk`) in the inference loop works and is `13.6x` too
slow.** At `RES=128` it reaches `eta ~ 0.98` on the first iteration and converges, but costs
`400-700 s` per iteration against `~4 s` for the buffered-periodic patch. Attributed on an idle
GPU: the `1000` warm-start substeps are `0.2%` of it and the particle-inflow BC is nil; the entire
gap is structural -- float64, DISCO-DJ `scatter`/`gather`, a whole-box ghost Poisson solve per
step, and above all that **`run_chunk` cannot be `jax.jit`-wrapped**, so nothing fuses and `pmap`
is unavailable. Making `driver.bullfrog_schedule`/`conformal_time_increments` injectable the way
`correction_coeffs` now is would unlock the rest.

## 19. `k = 0.6`, and promoting the BullFrog step loop

Full account in `PHASE_RESULTS.md`, "Pushing the band to `k = 0.6`".

### 19.1 The anneal loses a third time, and the earlier explanation was wrong

Every band-limited result before this sat at `k_max = k_Nyq/4`, which is the validated 1%-phase
band and also deep enough in the quasi-linear regime that reconstructions look Gaussian because at
those scales they ARE. `CA_KMAX` overrides it. At `k = 0.6` there IS a step-axis surrogate bias
(`T(s=1) = 1.2773` at the band edge, against `1.105` at `k=0.3`) -- so sec 18.3's attribution
("nothing to anneal") does not apply -- and the fixed-`s=8` control still wins `3.9x`
(`1.140e7` vs `4.468e7`, `RES=384`, CG, 60 iterations each). **The anneal fails because the rung
transitions cost more than the deficit is worth**, not for want of a deficit. Three
configurations, two resolutions, two optimizers, two bands.

The control at `k=0.6` reaches `r(k) = 1.0000 / 0.9999 / 0.9996 / 0.9990 / 0.9966` at
`k = 0.03 / 0.23 / 0.33 / 0.43 / 0.53` -- phase better than `0.997` out to `10-12 Mpc/h`
wavelengths, on a band `2x` past `R_nyq = 4`.

### 19.2 `hyppm/bullfrog.py` -- three recurring traps, fixed once and gated

Every script hand-rolled its own BullFrog loop and re-inherited the same three defects.

* **The unrolled loop leaks memory through `jax.checkpoint`**: per-chunk gradient temp at
  `RES=512`/`304^3` is `11.62 / 13.61 / 18.84 / 26.90 GiB` for `N_P = 1/2/4/8`, ~2 GiB per step.
  `lax.scan` gives `9.94 GiB` at `N_P=8`, slope `0.84`. An `optimization_barrier` is a clean null
  (identical to the byte), so the growth is genuine liveness, not scheduling. This is the same
  mechanism sec 16 diagnosed and sec 17 fixed in one harness without promoting the fix -- which is
  exactly why it came back, and why it is now a module plus a gate.
* **A schedule resolved inside a traced function makes it un-`jit`-able** (`onp.asarray` on a
  `jnp` result; `int()` on a traced value). `BullFrogSchedule` is frozen Python scalars, and
  `run_chunk` now takes `schedule=` and **is `jax.jit`-traceable for the first time** -- the
  blocker that forced `chunk_infer_openbc.py` to run eagerly instead of under `pmap`.
* **A Python float and a float64 array are not interchangeable**: the former is weakly typed and
  does not promote a float32 carry, the latter does, and `lax.scan` then fails with a message
  pointing nowhere near the cause. `run_steps` matches the carry's own dtype.

Uniform-`m` substitution verified rather than inherited: forward `1.6e-5`, gradient `9.5e-6`,
`|grad|` ratio `0.999999`. Cost: forward `1.96x`, **gradient `0.85x`** -- the scan backward beats
eight unrolled checkpointed ones, so for a gradient-dominated inference loop it is cheaper AND
`2.7x` smaller. Gates: `tests/test_u_bullfrog_loop.py` (5) and `tests/test_v_run_chunk_jit.py` (3),
all passing, each test pinned to a failure this project actually hit.

### 19.3 Chunk size at `k = 0.6`, and for multi-Gpc boxes

Substeps per chunk are set by `dx` and elapsed time, NOT by chunk size, so the only chunk-size cost
is buffer overhead `(1 + 2b/L_core)^3`. Against that, per-chunk gradient memory `~ NL^3` sets the
largest core that fits. At `RES=512`, buffer `46.9 Mpc/h`, `32 GiB` per-chunk budget:

| `N_chunk` | `L_core` | overhead | loop | scan | fits? |
|---|---|---|---|---|---|
| 1 | 1000 Mpc/h | 1.308x | 173.40 GiB | 67.39 GiB | no |
| **2** | **500 Mpc/h** | **1.675x** | 27.74 GiB | **10.78 GiB** | **yes** |
| 4 | 250 Mpc/h | 2.600x | 5.40 GiB | 2.11 GiB | yes |

Accuracy measured too (`RES=384`, `k=0.6`, matched iteration): **chunk size is irrelevant above
`k ~ 0.18` and decisive below it** -- all decompositions agree to `0.9985-0.9999` at `k=0.18`, and
64 cores of 250 Mpc/h fail the gate at the lowest shell (`eta = 0.8257` vs `0.9803`). So there is
**no cost/accuracy trade-off: bigger cores win on both axes**. The cost model is confirmed
directly on the two like-for-like arms (`3.08x` measured against `2.92x` predicted).

The buffer is the cheaper knob: halving it (`83 -> 42 Mpc/h`) costs nothing measurable at this band
and saves `1.49x` in cells.

**Recommendation for a multi-Gpc box at `k=0.6`: the largest core that fits -- 500 Mpc/h at
`dx=1.953` with the scan step loop -- and a thin buffer (`~40-50 Mpc/h`). Overhead `1.59x`,
INDEPENDENT of box size**: a bigger box gets more cores, not bigger ones, so cost scales exactly
with volume (`8x` per doubling of box side). Do not shrink cores to save memory -- it costs `2.9x`
in wall time and breaks the lowest shell.

### 19.4 RES=512 at `k = 0.6`: the best reconstruction in the project

The run that OOM'd twice with the unrolled loop, rerun with the `lax.scan` step loop:
`min eta(k<0.3) = 0.9987 PASS`, and **`r(k) >= 0.9988` across the entire band out to `k = 0.575`**
(`0.9987 / 1.0000 / 0.9999 / 0.9999 / 0.9997 / 0.9994 / 0.9988` at
`k = 0.031 / 0.130 / 0.229 / 0.328 / 0.427 / 0.526 / 0.575`), amplitudes inside `3%`, 60
iterations in `10859 s` on 2 GPUs. Better than the same band at `RES=384` (`r(0.53)` `0.9994` vs
`0.9966`), as expected since `k=0.6` is `0.373 k_Nyq` at 512 against `0.497` at 384.

The scan loop did not make this more accurate -- it made it exist. And the result shows
`R_nyq = 4` is conservative for RECONSTRUCTION specifically: the forward model's transfer does
degrade past it (which is why the convention exists for accuracy claims against N-body), but a
band-limited MAP out to `0.373 k_Nyq` still recovers phase to better than `0.999`.

## 20. The mock was a LINEAR universe -- every chunked-MAP accuracy number above is on a 37.8x-weakened IC

Found after a direct user challenge about the animations showing no nonlinear structure. It was
not a rendering problem.

`chunk_infer_parallel.py` normalises its truth with `dL_true * (0.05 / std(dL_true))`, and every
chunked-MAP script in the track inherited it. The cached Quijote unit-growth `delta_L` has
`std = 1.8879` at RES=512, so this **divides the real universe by 37.8x**:

| | `sigma(delta)` at z=0 | skewness | `max delta` | cells `delta > 10` |
|---|---|---|---|---|
| `sigma_IC = 0.05` (all runs in secs 18-19) | 0.058 | +0.21 | +0.30 | 0.000% |
| **true amplitude** | **7.30** | **+69.3** | **+1594** | **1.635%** |

**Consequence, stated plainly: sec 19.4's `r(k) >= 0.9988 across the entire band to k = 0.575`,
and every `eta` gate pass in secs 18-19, are statements about a near-linear forward model, not a
realistic one.** The identical configuration at true amplitude gives
`min eta(k<0.3) = 0.2514 FAIL` and `r(k) = 0.906 / 0.157 / 0.008` at `k = 0.031 / 0.328 / 0.575`.
The COST results (the `lax.scan` step-loop memory fix, the jit speedup, the chunk-size/buffer
overhead model, the memory sweeps) are unaffected -- none depends on the field's amplitude.

Ruled out rather than assumed: the Gaussian likelihood is not obviously mis-specified by the heavy
tail -- the chi-squared share of the worst cells is identical in both mocks (`1.3%` in the top
`0.1%`), since the residual at the truth is Gaussian by construction either way. The difficulty is
the forward model's own nonlinearity.

**Fixed**: all three inference scripts take the IC amplitude from an env var defaulting to the
field's own true amplitude (`CA_SIGMA_IC`/`CI_SIGMA_IC`/`CG_SIGMA_IC`, `0` = true), and each prints
it at startup so a run cannot be silently linear again.

**New renderer that would have caught it**: `chunk_infer_ic_z0_render.py` shows initial conditions
(truth | reconstruction) on the top row and the z=0 density (data | forward model) on the bottom
row of ONE frame, each with its own stretch, nothing interpolated or resampled, with an optional
native-resolution zoom. The previous renderers put these in separate files, which is how an
animation of a Gaussian-by-construction initial field could be mistaken for evidence about the
forward model's structure.

**Open**: accuracy on a realistic field. One data point so far -- 30 cold-start CG iterations at
true amplitude reach `eta = 0.25` with the objective still falling steadily at the budget's end
(`1.700e9 -> 1.562e9` over the last ten), which does not yet separate "not converged" from "cannot
converge". A longer run inside the validated band (`k_max = 0.3`) is the next measurement.

---

## 21. Sampling the initial phases, a survey window, and why the geometry must be non-periodic

Full account in `PHASE_RESULTS.md` §30-§32; code in `investigations/heft_hmc_phases.py`
(periodic box, `HH_WIN=1` for the window), `heft_hmc_open.py` (non-periodic), with
`heft_hmc_window_mixing.py`, `heft_hmc_window_eval.py`, `heft_hmc_open_figure.py`.

### 21.1 HMC over the phases of the 250 Mpc/h HEFT-RSD box (§30)

The single-box MAP success turned into a sampler with nothing changed in the model: real-space
whitened coordinates, the shell-Fisher mass `M = 1 + F(k)` measured at the MAP, leapfrog HMC with
a dual-averaged step (`eps = 0.010`, acceptance 0.90, 20 s per iteration). The posterior mean
equals the MAP where the data constrain the phases (`k < 0.15`), departs from it in the partly
constrained `0.13-0.3` shell, and above `k ~ 0.3` the samples are prior draws whose mean had not
yet converged in 280 iterations.

### 21.2 A survey window in the periodic box (§31)

Likelihood: ATLAS's convention, a real-space diagonal Gaussian with `N^-1(x) = n_bar(x) dx^3`,
the mask entering ONLY as `N^-1 -> 0`. Observed side: mean = MAP. Unobserved side: prior-like on
small scales. Two sampler lessons: a k-diagonal mass is wrong under a window (use the sandwich
`M = I + T W T` with a PCG inverse), and that iterative solve must be converged at production
resolution -- the velocity residual sets the energy error quadratically (50 PCG iterations gave
`dH` of tens to hundreds of nats at RES=128; 150 gives `0.02`).

The follow-up (§31.7) is the important part: **the periodic half box pins the unobserved side's
largest modes.** The "unobserved half" is a slab with observed galaxies on both faces, so the
per-region likelihood Fisher is `960` at `k < 0.058` and `45` at `0.058-0.133` (posterior width
3% / 15% of the prior's), and the posterior there is a curved valley locked to edge content
(`2600-7900` nats to swap those modes for the MAP's). A per-region mass froze them (it is `3.4x`
heavier along the gradient than the sandwich); HMC moves restricted to the unobserved cells, with
their own step (`~10x` the full one) and 40-step trajectories, take a chain to the pinned
configuration and decorrelate everything above `k = 0.13` in four iterations. The sampler is not
the limit in that geometry; the periodicity is.

### 21.3 The non-periodic geometry: the unobserved region is free (§32)

Prior on a periodic super-box (500 Mpc/h at RES=128, 750 at RES=192, `dx = 3.9`); footprint = a
250 Mpc/h cube inside it whose galaxies come from ONE open chunk (`hyppm.chunked.run_chunk`:
51 Mpc/h buffer, 2LPT ghosts from the super-box field, inflow BC); plain real-space Gaussian on
the footprint voxels. The outside enters only through the ghost potential and the buffer.

| wavelength [Mpc/h] | Fisher, footprint | 4-51 out | 55-102 out | beyond 102 | periodic half box |
|---|---|---|---|---|---|
| 300-750 | 3312 | 500 | 62 | 33 | -- |
| 120-300 | 1160 | 118 | 14 | **0.57** | 960 |
| 48-120 | 97 | 5.9 | 0.7 | **~0** | 45 |

Chains (`eps ~ 0.03`, five times the periodic step; 17-30 s per iteration; the open model's
gradient is CHEAPER than the periodic box's, `0.45-0.9 s` against `1.9 s`): beyond ~100 Mpc/h the
posterior std is `0.98-1.00` of the prior's at every wavelength shorter than the footprint, the
mean is uncorrelated with the truth, the chain decorrelates in 4-20 iterations; wavelengths longer
than the footprint are 80% free (a real tidal constraint, not periodicity); the data reach only
the buffer zone (`r(mean, truth) = 0.80 / 0.47 / 0.34` in the three lowest bands, gone by
50-150 Mpc/h); the mean's rms outside the buffer is 0.10 of the truth's; two unobserved-side
start seeds agree shell for shell. Two start traps: do not L-BFGS-polish a truth-inside /
zero-outside start (it inflates the super-box's longest modes four-fold -- prior arbitrage
triggered by the start), and keep the first dual-averaging steps small.

**Standing rule.** A survey-window inference uses this geometry -- footprint cube, open chunk,
padded super-box -- gated by the distance-banded Fisher table before any chain, never a
half-masked periodic box. **Open**: the footprint's OWN posterior width (its modes are now the
slow ones; wants `L_leap = 100+` or NUTS), and a longer warm-up for the far-region block so it
moves the far cells at the prior's own scale.
