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

Open threads: the literal `L_core in {2000, 3000}` buffer scan (blocked on GPU memory, needs
either a larger node or a `jax.lax.scan` rewrite); multi-chunk gradient-assembly error bars
(blocked on a >=32GB GPU); the two-level nested-ghost construction (untested, no longer
motivated by a decisive Jacobian argument but still a reasonable candidate); and a
`jax.lax.scan` rewrite of the outer BullFrog loop for the tiling/gradient pipelines generally.
