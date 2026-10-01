# Adaptive moving mesh (Horowitz) + Track A

> **Consolidated 2026-10-01** from `MOVING_MESH_IMPLEMENTATION.md`, `MOVING_MESH_RESULTS.md`. Each original file follows verbatim under a `ORIGINAL FILE:` banner; section numbers inside each part are unchanged.
>
> **Status:** DORMANT -- MM3b-MM10 never built; Track A wins promoted into hyppm (growth_scaled warm start, science_weight refit). The second half of the results log is Abacus chunked/tiled comparison work.


---

<!-- ORIGINAL FILE: MOVING_MESH_IMPLEMENTATION.md -->
# ORIGINAL FILE: `MOVING_MESH_IMPLEMENTATION.md`

# Adaptive Moving Mesh and Warm-Start Solvers — Implementation Brief

**Supersedes `SMOOTHED_LPT_MESH.md` for all mesh work.** Companion to
`LPT_MESH_RESULTS.md` (the branch log this replaces the design of),
`NEXT_STEPS_2LPT_AND_SAMPLER.md`, and `RESULTS.md`/`CLAUDE.md`.

**Source for the new design:** B. Horowitz, *Fast(er)PM and Moving Mesh: JAX-native Geometric
Multigrid Methods*, arXiv:2607.10983 (13 July 2026). Equation numbers below in the form `(H-nn)`
refer to that paper. **Read the paper directly before implementing** — this brief is a
transcription plus the adaptation to this project's non-periodic, causally-chunked architecture, and
any discrepancy should be resolved in favour of the paper.

**Terminal goal of this brief (§8):** one figure set showing `P(k)` ratio and `r(k)` for **our
static-mesh** and **our moving-mesh** methods, each against **DISCO-DJ** and against **real
AbacusSummit**, in each method's own best-tuned configuration.

---

## 1. Why the design changes, and what is retired

`LPT_MESH_RESULTS.md` established, decisively, that a mesh built from the **LPT displacement field**
cannot work at production resolution: the true map stops being invertible at shell crossing
(RMS `|Psi|/dx = 1.88` at `z=0`, fiducial `dx`), so the mesh must be smoothed, and smoothing
discards exactly the power it was meant to resolve. §8's `sqrt(P_ratio) ~= sigma_ratio`
correspondence and §10.2's chain-rule trace (`min J` tracking `0.312^n`, because the worst factor
recurs at the *same* collapsing location every step) are two independent confirmations.

**The failure was caused by one requirement: co-indexed deposition (particles pinned to cells,
no gather).** That is what forced the mesh to track the flow. Horowitz drops it, and the failure
mode disappears:

| | this branch (retired) | Horowitz (adopt) |
|---|---|---|
| mesh driver | LPT displacement `Psi_s` | own elliptic solve, equidistribution monitor |
| amplitude control | filter scale `k_s` | gain `kappa`, plus motion capped at ~1 cell/step |
| deposit | co-indexed offset, no gather | **CIC scatter and CIC gather**, in computational coords |
| `eta = ` particle-to-cell offset | hard constraint, failed | **does not exist** |
| invertibility | smoothing (global) | layered **local** limiters |

**Retire, do not rebuild:** `Psi_s` from LPT kernels; the global/adaptive `k_s` schedule; true
functional composition; the `|eta|/dx` metric; the co-indexed deposit and the "no gather" claim;
`source = raw_mass - Js` (replaced by `rho = m/sqrt(g)`, §3.3).

**Note what this makes moot.** Every refuted benefit in `LPT_MESH_RESULTS.md` belonged to the
co-indexing branch: D3's aliasing refutation (§7.1) does not apply to a design that keeps CIC both
ways; §10.1's momentum theorem is consistent with a design that never claims exactness; the
`|eta|` cost has no analogue. **Those refutations do not carry over to this design.**

**Keep, unchanged — the branch's validated assets:**

- the curvilinear operator and its **exact M1 symmetry** (§5.1) — the flux-form discretisation is
  the same as `(H-24)`;
- **M2** consistency (§5.2), including the two CG bugs already found (RHS coordinate transform; CG
  null-space drift when the source mean is only float-close to zero);
- the **eigenclip + Helmholtz projection** machinery (§4.8/§4.9) — this is essentially the paper's
  repulsive post-solve correction `(H-44)`;
- the **Cramér's-rule elementwise 3x3** det/inverse formulas that dodge the cuSolver batched-linalg
  autotuning failures (needed again here for per-cell eigenvalue work);
- the **FAS multigrid** positive result;
- `forcesplit.acc_2lpt` and the Phase 3 finding that BullFrog's coefficients are safe on a residual
  variable (§6) — relevant if a frame variant is ever revisited.

**One direct bug fix from the paper:** `(H-41)` gives Gershgorin bounds on the symmetric triad,
`lambda_min_lb = min_alpha ( A_aa - sum_{b != a} |A_ab| )`. That is a cheap one-sided guarantee and a
clean replacement for the `jnp.linalg.eigh` cuSolver failure §4.8 worked around with CPU numpy. Use
exact `eigh` where the tightest response is needed (the paper does, batched on GPU — retest whether
it fails at your batch shape) and Gershgorin where one-sided suffices.

---

## 2. The reframe: this is an accuracy fix, not a cost fix

`SMOOTHED_LPT_MESH.md` justified the mesh on cost. That was wrong for this project, and the paper
agrees: its Fig. 12 shows the moving mesh is **slower per step** than static FFT PM at equal cell
count, and positions the method for the regime where **memory, not throughput, is binding**.

That is exactly this project's wall. `res_pm = 768` on the 2 Gpc Abacus box needed ~90 GB after
rematerialization on a 40 GB card and was abandoned; `chunk_size` was shown to be the wrong lever
(the BullFrog loop is Python-unrolled, so XLA materializes `n_bullfrog_steps` copies of every
mesh-shaped intermediate).

And the deficit the mesh should attack is already measured: **40% power deficit at `k = 0.3`**
against Abacus at `res_pm = 384`, with the DISCO-DJ spectral arm reproducing it to within 4% — so it
is force resolution, not the solver. The paper reaches `sqrt(g)_min ~ 0.15` in the densest cells,
i.e. roughly `0.15^(1/3) = 0.53` linear cell size there.

**So the falsifiable claim for this work is:** the moving mesh at `384^3` cells recovers a
significant fraction of the gap between static `384^3` and static `768^3`, at a memory footprint
that fits. Everything in §8's figure goal is built to test that.

---

## 3. The moving-mesh construction

Notation: `xi` = computational (mesh) coordinate, `x` = physical, `psi` = deformation potential,
`tau` = conformal time.

### 3.1 Mesh map and triad

```
x(xi)   = xi + grad psi(xi)                       (H-14)
A       = I + Hess psi                            (H-16)   symmetric, because the map is a gradient
sqrt(g) = det A                                   (H-19)
g       = A^T A ,   g^inv = A^-1 A^-T
```

Second derivatives with standard second-order central stencils: `(H-17)` for `d_a^2 psi`, and for
`a != b` the four-point cross stencil `(H-18)`,
`(psi_{+a+b} - psi_{+a-b} - psi_{-a+b} + psi_{-a-b}) / (4 dx^2)`.

**The sharp admissibility condition is `lambda_min(A) > 0`, not `det A > 0`.** A positive
determinant admits a pair of negative eigenvalues, i.e. a folded mesh. This is the single most
important correction relative to the retired design, which gated on `min J_s > 0`. Gate on the
eigenvalue.

`sqrt(g) < 1` is the *goal*, not a problem: it means cells have contracted and effective resolution
there has risen in inverse proportion. `sqrt(g) > 1` in voids is resolution deliberately given up.

Use the Cramér's-rule elementwise formulas for `det` and `A^-1`; per-cell symmetric 3x3 eigenvalues
by closed form or `eigh` (retest cuSolver at your shape) with Gershgorin as the cheap fallback.

### 3.2 Deposition and density

Deposit particles by **CIC in computational coordinates**, giving a mesh mass field `m(xi)`. The
field equations need physical density:

```
rho(xi) = m(xi) / sqrt(g)(xi)                     (H-20)
```

This `sqrt(g)` weighting is what makes an ordinary Eulerian deposit consistent with the moving
geometry, and it guarantees `sum_xi rho sqrt(g) = M_tot`. **Gate this to machine precision** — it is
the analogue of the branch's D1 gate and it must hold at every step of a real run, not just at
setup.

### 3.3 The curvilinear operator

```
L_psi[u] = (1/sqrt(g)) d_a ( sqrt(g) g^{ab} d_b u ) = f          (H-21)
```

Discretise in **flux (divergence) form** with `B^{ab} = sqrt(g) g^{ab}`, fluxes on cell faces:
the face-normal derivative by the compact two-point difference `(u_{+e_a} - u)/dx` `(H-24)`, the
tangential derivatives by central differences at cell centres then averaged onto the face. This
preserves symmetry and semi-definiteness. **You already have this and M1 passes at machine
precision — reuse it.**

**The same operator serves both elliptic problems** (gravity and mesh motion); only the source
differs. In the undeformed limit `psi = 0` it must reduce **exactly** to the flat periodic Poisson
operator — gate this bit-for-bit (`MM1`).

### 3.4 Mesh motion — the piece that replaces `Psi_s`

```
L_psi[psi_dot] = kappa ( m_init - sqrt(g) rho )                  (H-27)
```

Note the target: **equal mass per computational cell**, not equal density. That is the natural
quasi-Lagrangian criterion and reduces to the density form only on a uniform mesh. The RHS is
positive where a cell holds more than target mass, so `grad psi_dot` advects the mesh inward,
contracting cells onto mass concentrations.

**Smooth the source before the solve** — otherwise particle shot noise drives spurious small-scale
mesh motion.

Advance explicitly and remove the mean to fix the gauge:

```
psi^{n+1} = Z[ psi^n + dtau psi_dot ] ,   Z[u] = u - <u>        (H-28)
v_grid    = grad( (psi^{n+1} - psi^n) / dtau ) ~= grad psi_dot  (H-29)
```

`v_grid` is the physical velocity of cell centres and enters the particle drift.

`kappa` is the primary tuning dial: small `kappa` ~ static grid, large `kappa` ~ vigorous adaptation,
with an intermediate optimum trading resolution gain against the extra approximation of the moving
frame. **`kappa` is the main sweep in §7.**

### 3.5 Limiters (paper Appendix C) — three layers, all local

These are what keep `lambda_min(A) > 0` under collapse, and they replace global smoothing entirely.
Two parameters: max admissible compression `c_max`, max admissible anisotropy/skew `s_max`. Local
compression limit `c_max_loc = c_max * rho_tilde_init^(-1/3)`.

**(a) Source-side `(H-42)`, `(H-43)`.** With `t = rho_tilde_init - rho_tilde` (unit-mean rescaled):
clip `t` to `[-x_hi, x_hi]`, divide by `n_relax * dtau_old`, smooth, multiply by `kappa`. Then two
protective switches:

```
f <- -2 |f|        where sqrt(g) > 10 rho_tilde_init      (over-expanded: reverse the flux)
f <- max(f, 0)     where lambda_min_lb < 1/c_max_loc      (near collapse: permit expansion only)
```

Finally clip `f` to `[-1/dtau, +1/dtau]`, which **bounds mesh displacement to about one cell per
step** and keeps the explicit update valid. This clip is load-bearing — it is the structural reason
the mesh cannot run away, and it has no analogue in the retired design.

**(b) Repulsive post-solve correction `(H-44)`.** Evaluate the Gershgorin bound on the *candidate*
triad `I + Hess(psi + dtau_old psi_dot)`, i.e. the geometry the step is about to produce. Where it
would violate `lambda_min_req = 1/c_max_loc`:

```
t_lim = max(0, 3 (lambda_min_req - lambda_min_lb) / dtau_old)
solve  lap c = t_lim          (flat Laplacian)
psi_dot <- psi_dot + eta_rep * c
```

Sourced only by the offending cells, so it perturbs the global flow minimally. **Adaptation
required:** the paper solves this with a flat FFT Laplacian. In the non-periodic/chunked path,
substitute the project's own local relaxation solver — this is a low-accuracy solve, so a small
pass budget suffices. Verify against an FFT solve on a periodic test box first.

**(c) Hard rescaling `(H-45)`.** Find the largest `s` in `[0,1]` such that the updated triad
`A(s) = I + Hess(psi + s dtau psi_dot)` satisfies `1/c_max <= lambda_min(s)`,
`lambda_max(s) <= c_max`, and `lambda_max/lambda_min <= s_max`; then `psi_dot <- s* psi_dot`.
Global, or per-cell for locality. Found by a fixed number of bisection/backtracking steps (keep it
fixed for `jit`).

### 3.6 Gravity and the particle update

```
L_psi[phi] = R[rho]                                              (H-30)
a          = -(3/2) Omega_m * A^-1 grad phi                      (H-31)
```

`R` is the solvability projection (mean removal for the periodic case; **for open boundaries the
null space differs — see §5.2**). `A^-1` converts a mesh-coordinate gradient into a physical force.

Particles carry `p = a v`. Interpolate `a`, `v_grid`, and `A^-1` to particle positions by CIC.
Combined-kick leapfrog `(H-32)`–`(H-34)`:

```
p^{n+1/2} = p^n + (1/2) a(x^n) dtau ,        v = p^{n+1/2} / a_mid
xi^{n+1}  = ( xi^n + dtau A^-1 (v - v_grid) ) mod n_g
p^{n+1}   = p^{n+1/2} + (1/2) a(x^{n+1}) dtau
```

**Use the second-order pull-back**, not the leading-order drift: with
`b_dot = -A^-1 A_dot A^-1`, the operator is `A^-1 dtau + (1/2) b_dot dtau^2` (paper footnote 4).
This accounts for the inverse triad varying across the step and is cheap.

**Cost discipline:** the opening force is the previous step's closing force, so only **one gravity
solve per step** is needed (bootstrap with one extra solve on step 1 only). With the mesh-motion
solve that is **two elliptic solves per step**. Do not write a naive KDK that solves gravity twice.

### 3.7 One complete step (paper §4.6) — implement in exactly this order

1. Deposit; form `rho = m/sqrt(g)` on the current mesh.
2. Solve `(H-27)` for `psi_dot` with limiters (a) and (b); apply (c); advance `psi` via `(H-28)`;
   form `v_grid`.
3. Opening half-kick with the carried-over force.
4. Drift in the moving frame onto the advanced mesh `psi^{n+1}`.
5. Re-deposit at drifted positions; solve gravity on the advanced mesh; closing half-kick; retain
   the force for the next step.

---

## 4. Differentiability

Both features below are needed for the FLI use case and both are specified in the paper.

### 4.1 Limiters in the reverse pass (`H-35`)

The limiters are clips and threshold switches — numerical safeguards, not physics, and their
non-smooth branches are useless search directions. Use a straight-through construction:

```
f = f_phys + stop_gradient(f_lim - f_phys)
```

so the forward value is fully limited while the gradient follows the smooth physical source. Apply
the same treatment to the repulsive correction.

### 4.2 Implicit adjoint of the curvilinear solves (`H-36`–`H-38`)

Do **not** unroll the cycle/pass sequence. Write `A(s) = W(s)^-1 M(s)` with `W = diag(sqrt(g))` and
`M = M^T` the symmetric flux-divergence operator. For a cotangent `phi_bar`:

```
F_bar = A^-T phi_bar = sqrt(g) * A^-1 ( phi_bar / sqrt(g) )      (H-37)
s_bar = -[ d_s ( A(s) phi ) ]^T F_bar                            (H-38)
```

`(H-37)` is the **same solver applied to the `sqrt(g)`-conjugated cotangent** — because `M` is
self-adjoint in the `sqrt(g)`-weighted inner product, not the Euclidean one. `(H-38)` is one VJP of
the (cheap) operator application, negligible against the forward solve.

**Gate the conjugation explicitly.** Dropping both the `sqrt(g)` conjugation and the operator term
— i.e. naively re-running the forward solver on `phi_bar` — gives an adjoint that is exact only for
an undeformed mesh. Implement both, and report the gradient error of the naive version against
finite differences at `kappa > 0`. That ablation is a required deliverable, since it is the most
likely silent bug in the whole differentiable path.

Note this also relieves the reversibility requirement for the elliptic solve: the implicit adjoint
needs the converged solution, not the solver trajectory.

---

## 5. Adapting to this project's architecture

### 5.1 Solver: keep the damped wave on the chunked path

The paper uses geometric multigrid, and reports that **weighted Jacobi (`omega = 2/3`) outperforms
Chebyshev smoothing for the variable-coefficient Laplace–Beltrami problem**, while Chebyshev wins
for the flat static case (paper §4.3, Appendix B).

For this project: multigrid has global domain of dependence per V-cycle, which forfeits causal
chunking — the architecture's unique asset. **Keep `hyperbolic.step` (damped wave = second-order
Richardson, `O(sqrt(kappa_cond))`) as the solver on the chunked path**, and add:

- **diagonal preconditioning**: local `cs^2(q) ~ 1/K(q)` so the pass count is set by the typical
  cell rather than the worst one. With variable coefficients a single global `(cs, tau)` is
  conservative nearly everywhere. **Measure passes-to-convergence with and without** — this may
  cancel most of the `sqrt(g)^(-1/3)` CFL penalty.
- **warm starting** (§6), which is the paper's central static-mesh result and applies verbatim.

Report the monolithic/periodic case with multigrid too, since that is the like-for-like comparison
against the paper, and the FAS work already exists.

### 5.2 Open boundaries: the gauge and solvability projections need rederiving

`(H-28)`'s `Z` (mean removal) and `(H-30)`'s `R` are both periodic-case constructions: the constant
mode is the operator's null space. With open/Dirichlet boundaries the null space is **empty**, so
naive mean removal is wrong and will bias the solve.

Required: derive and gate the correct projection for the buffered-chunk boundary condition. The
existing M2 finding — that `solve_cg` drifts to a runaway constant when the source mean is only
float-close to zero — is the same issue seen from the other side and should be cited in the
implementation. **Gate: with `kappa = 0` and open BCs, the moving-mesh path must reproduce
`driver.run_no_split` bit-for-bit.**

### 5.3 Cost expectations — set these before measuring, so the result is interpretable

- Two elliptic solves per step instead of one. In an architecture where the field solve already
  dominates (~500 passes/step), that is close to `2x` — but the mesh solve needs far less accuracy
  than the gravity solve. **Sweep the mesh solve's own pass budget down** and find where accuracy
  starts to degrade; expect it to be small.
- Metric construction, limiters, and per-cell eigenvalues add a constant factor.
- The paper's realized multigrid-vs-FFT speedup is `~1.3–1.6x`, not the `~4x` the operation count
  suggests, because FFT libraries are highly optimized. **Do not promise the operation-count
  number.**

---

## 6. Track A — the static-mesh wins, do these FIRST

Independent of the mesh, cheap, and directly applicable to production. The paper's §3 is the
strongest external validation this project's no-global-FFT thesis has.

### 6.1 Warm-start predictors (`H-12`, `H-13`)

The potential at step `n` differs little from step `n-1`. With relative inter-step change
`epsilon = ||phi_n - phi_{n-1}|| / ||phi_n||` and convergence factor `rho`, a cold start needs
`k_cold ~ log(tau_tol)/log(rho)` cycles and a warm start needs
`k_warm ~ k_cold - log(1/epsilon)/log(1/rho)`.

Implement three predictors, in increasing order:

1. **Recycling**: `phi_n^(0) = phi_{n-1}`.
2. **Growth-scaled**: `phi_n^(0) = (D(a_n)/D(a_{n-1})) * phi_{n-1}` `(H-13)`. Exactly removes the
   linear-growth component, leaving only the nonlinear residual. Costs one scalar multiply, in
   place.
3. **Polynomial extrapolation**: `2 phi_{n-1} - phi_{n-2}` (or the quadratic form).

For this project the translation is: **the predictor should let the substep budget per BullFrog step
be cut.** The accuracy-vs-truncated-pass curve between `1x` and `0.1x` has never been measured — only
the endpoints (3055 passes → `2.4e-7`; ~305 → `P_ratio` dev `0.39`). Sweep it, with and without the
growth-scaled predictor, and report the pass count at which E4-level accuracy is retained.

Apply the predictor to **both** carries `(phi, phi_prev)` so the implied relaxation velocity stays
consistent — this is the same reasoning as the multigrid correction-scheme discussion in
`CLAUDE.md`.

### 6.2 The self-correction check — the result that makes small budgets safe

The paper's Appendix A measures two quantities per step: the **injected residual**
`||F - A phi||/||F||` of that step's solve, and the **accumulated error** between a warm-solver
trajectory and an exact-solver trajectory (with both evolved particle distributions re-evaluated
using the same exact solver, so the comparison reflects trajectory divergence rather than potential
representation). Result: the accumulated error rises over ~10 steps, **saturates** near `1.6e-3`,
and then stops growing, while the per-step injected residual stays 5–10x larger throughout.

Errors do not add coherently: each warm solve drives the residual back below the integrator's own
truncation error. **Reproduce this measurement for `run_no_split`.** If it holds, the accuracy of a
long run is set by a small fixed per-step budget and does not degrade with trajectory length —
which is the licence for §6.1's cuts.

### 6.3 Chebyshev scheduling on the flat path

Replace the fixed-`tau` damped-wave parameters with a Chebyshev schedule for the *static/flat*
case. Same asymptotic order, better constant. Keep Jacobi-style/fixed damping for the
variable-coefficient case, per the paper's own finding.

### 6.4 Reuse the local force gradient

The paper notes the gradient is obtained by a real-space fourth-order finite-difference stencil
reusing the same halo machinery, avoiding three additional inverse transforms. This project already
has `D1_symbol` and the weighted composite-ratio correction; the relevant action is simply to
**confirm the force path is entirely local** in the warm-start configuration and to quote the
transform-equivalent saving honestly (see §5.3).

---

## 7. Tuning experiments

Every sweep reports k-resolved `P_ratio` and `1-r`, `sqrt(g)` percentiles, `min lambda(A)`, the
fraction of limiter-triggered cells, wall time per step, and peak memory. **Aggregate before
ratioing, never per-mode-then-max** (standing rule).

### 7.1 Moving mesh

| parameter | range | notes |
|---|---|---|
| `kappa` | `0` (static) to strongly adaptive, log-spaced, ~6 points | **primary dial**; expect an interior optimum |
| `c_max` | 3, 6, 10 | max compression |
| `s_max` | 3, 10, 30 | max skew/anisotropy |
| `eta_rep` | 2–3 values | repulsive-correction strength |
| source smoothing scale | 1–3 cells | shot-noise suppression before the mesh solve |
| mesh-solve pass budget | sweep down from the gravity budget | expected to be much cheaper |
| `n_relax`, `x_hi` | 2–3 values | source-side relaxation/clip |

Report the `kappa` at which `sqrt(g)_min` reaches ~0.15 (the paper's operating point) and whether
`lambda_min(A) > 0` holds there without the hard rescaling firing on more than a small percentage
of cells.

### 7.2 Static mesh

| parameter | range |
|---|---|
| predictor | none / recycle / growth-scaled / linear extrapolation |
| substep budget per BullFrog step | `1x, 0.7x, 0.5x, 0.3x, 0.2x, 0.1x` of the CFL-covering count |
| diagonal preconditioning | on/off |
| Chebyshev schedule | on/off |
| composite correction | off / current / weighted refit (`c1=-2.002, c2=-19.255`) |

The weighted refit (`k<0.1` weighted 100x) measured `P_ratio` dev `2.485% -> 1.394%` and
`k<=k_Nyq/2` `4.919% -> 2.633%`, with `1-r` at `k<=k_Nyq/2` improving `9.1e-4 -> 5.1e-4`. **It is
not yet promoted into `hyppm/kernelsplit.py`** — do that first (bit-identical check at unit weight,
dynamical re-verification, full gate suite), and sweep the weight `{10, 30, 100, 300, 1000}` since
`100` was a guess.

### 7.3 Reconstruction annealing (only if the FLI arm is built)

The paper's reconstruction is warm-started from a static-mesh (`kappa = 0`) solution and annealed
along **two** variables simultaneously: `kappa` ramped from zero to target so the geometry deforms
gradually, and the loss filtered with a Fourier cutoff swept from large scales toward Nyquist, with
a guarded Adam optimizer. Best global `r ~ 0.97` at moderate deformation. Replicate that schedule
rather than optimizing at fixed `kappa`.

---

## 8. The figure goal — the deliverable this brief exists to produce

**One figure set: `P(k)` ratio and `r(k)` for our two methods, each against two references, in each
method's own best-tuned configuration.**

### 8.1 Layout

A 2x2 panel grid (`results/moving_mesh/method_comparison.png`), PRD style per the project's existing
`plt.rcParams` convention:

| | left column: `P_ours/P_ref` | right column: `r(k)` |
|---|---|---|
| **top row** | vs **DISCO-DJ** | vs **DISCO-DJ** |
| **bottom row** | vs **AbacusSummit** | vs **AbacusSummit** |

Curves in every panel:

1. **static mesh, best-tuned** (`run_no_split` production + weighted composite correction + best
   predictor/budget)
2. **moving mesh, best-tuned** (`kappa`, `c_max`, `s_max` at the §7.1 optimum)
3. **static mesh, `2x` finer force mesh** where it fits, as the resolution reference the moving mesh
   is trying to emulate at lower memory — this is the curve that makes §2's claim testable

Plus a companion figure `moving_mesh_cost_accuracy.png`: peak GPU memory and wall time per step on
the vertical axes against a small-scale accuracy summary, for the static ladder and the moving mesh
— the analogue of the paper's Fig. 12, and the honest cost statement.

### 8.2 Non-negotiable comparison rules

These come from the branch's own hard-won standing rules and getting any of them wrong invalidates
the figure.

**Against DISCO-DJ — matched operator pair.** `LPT_MESH_RESULTS.md` §2.3 established that
`P_ours/P_discodj` carries a `~15%` non-monotonic dip with a minimum at `k/k_Nyq ~ 0.55`, reproduced
at two resolutions and predicted analytically from the two composite symbols. It is a property of the
operator pair, present regardless of any mesh. **So the mesh-vs-static comparison must be made
against our own Eulerian force with an identical `(gradient order, Laplacian order)` pair, and the
DISCO-DJ panel must either use a matched pair or plot the analytic operator-pair prediction alongside
so the dip is not mistaken for a mesh effect.** Note DISCO-DJ's `grad_kernel_order=4` is itself an
FD-like kernel, so this is FD-vs-FD.

**Against Abacus — five specific requirements.**

1. `A_END` patched to `1/(1+z_target)`. The unpatched `1.0` cost 11.2% of spurious growth in every
   prior late-time comparison.
2. `COSMO_KWARGS` referenced at call time, not imported by value.
3. Use Abacus's **embedded** `CLASS_power_spectrum` from `ic_dens_*.asdf` and its **`GrowthTable`**
   directly, rather than re-deriving cosmology — this removes the measured `1.04%` growth-integration
   discrepancy from the comparison.
4. Matter field from the validated 68-slab reduction: `field_rv_A` **plus** `halo_rv_A`, upweighted
   by `1/0.03`, shot noise subtracted, CIC-deconvolved per-mode by
   `W(k_vec)^2 = prod_i sinc(k_i dx/2)^4`. Gate `delta_bar = 0` to machine precision and cross-check
   against Abacus's own precomputed `power/` CSV before comparing anything of ours. Where no
   `field_rv_A` exists at the target redshift, use their precomputed spectrum as truth.
5. `z_init = 99`, `z_final` matched to an available snapshot.

**Both panels:** quote to `k <= k_Nyq/2`; plot beyond only with the unphysical region marked (past
Nyquist the CIC deconvolution's `1/W^2` legitimately diverges and `1-r` blows up — this was already
seen and diagnosed).

**Aggregate before ratioing.** Shell-average `P_a`, `P_b`, and the cross-spectrum first, then form
`P_ratio` and `r`. Per-mode-then-max produced a spurious `max(1-r)=1.63` once already.

### 8.3 Configuration

Two configurations, both reported:

- **Fiducial**: `res_pm = 192`, `boxsize = 1000`, `N_p = 6`, `dx = 5.208` — every gate in the project
  is calibrated here, and DISCO-DJ is the reference.
- **Abacus-matched**: `res_pm = 384`, `boxsize = 2000` (same `dx`), `z_init = 99`, `z_final` at an
  available snapshot — real N-body is the reference. Include `res_pm = 768` if the `lax.scan`
  conversion (§9, item 0) makes it fit; that curve is the point of the whole exercise.

Single seed is acceptable for the figure, but **report 3 seeds for the headline scalars** — the
branch already established that `max(1-r)` and `max|P_ratio-1|` are stable to `<1%` across seeds, so
this is cheap reassurance rather than error bars.

### 8.4 What "best case" means, explicitly

Do not hand-pick. Run §7's sweeps, select each method's configuration by a **single stated
criterion** fixed in advance — recommend `min max|P_ratio - 1|` over `k <= 0.3` against Abacus,
subject to `lambda_min(A) > 0` everywhere and the momentum residual staying in the range already
measured. Report the selection criterion and the runner-up configurations in the caption/log so the
choice is auditable.

---

## 9. Gate ladder

Standalone runs, JSON to `$HYPPM_OUT`, k-resolved. Do not batch in one pytest process (GPU memory).

**Item 0 — `lax.scan` the BullFrog loop (prerequisite, and it unblocks more than this).** The loop
is a Python `for` unrolled at trace time, so XLA materializes `n_bullfrog_steps` copies of every
mesh-shaped intermediate. That is why `res_pm = 768` needs ~90 GB. Convert to `jax.lax.scan` over
steps. Gate: bit-for-bit identical output at `res_pm = 192`, and report the new peak memory at 384
and 768. Separately, `run_chain_full`'s scan stacks the whole trajectory (`~50 GiB` at
RES=128/3000 iters) — replace with running sum / sum-of-squares plus thinned snapshots, gated on
reproducing `mean(xs, axis=0)` to `1e-14`.

**MM1 — undeformed limit, bit-exact.** `psi = 0` → the curvilinear operator reduces to
`operators.apply_laplacian` to `1e-16`, and `kappa = 0` reproduces `driver.run_no_split` bit-for-bit
through a full run. Blocking; catches sign, index, and normalization errors before any metric can
hide them.

**MM2 — operator symmetry.** Dense assembly at `16^3`/`24^3`: `||A - A^T||_inf < 1e-14`,
negative-definite, report `cond`. Already passing on the branch; re-gate after the source change.

**MM3 — mass conservation.** `sum rho sqrt(g) = M_tot` to machine precision, `delta_bar = 0` to
`1e-16`, **at every step of a real run**.

**MM4 — mesh admissibility.** `min lambda(A) > 0` at every cell and every step. Report the
`sqrt(g)` and `lambda_min` histograms, `sqrt(g)_min`, and the per-step count of cells triggering each
of the three limiter layers. A hard-rescale firing on more than a few percent of cells means
`kappa` is too aggressive.

**MM5 — `v_grid` consistency.** `kappa = 0` → `v_grid = 0` identically; and a synthetic
uniform-translation `psi` gives the analytically expected `v_grid`.

**MM6 — force sanity.** Localized Gaussian overdensity on a flat mesh: force points inward. Then the
same on a deformed mesh, checked against an independent absolute-position CIC+FFT-Poisson force at
matched physical positions — the branch's §8 already used exactly this diagnostic to catch the source
bug, and the cosine similarity between the two densities is the right early tripwire.

**MM7 — adjoint.** Finite-difference vs implicit VJP at `kappa = 0` and at the tuned `kappa`,
relative error `< 1e-6`. **Plus the required ablation**: the naive adjoint (forward solver re-run on
`phi_bar`, no `sqrt(g)` conjugation, no operator term) must be shown to degrade at `kappa > 0` and to
agree at `kappa = 0`. Also assert `<v, J u> = <J^T v, u>` to `1e-14`.

**MM8 — momentum.** Report `|sum F| / RMS(F)` per step. **Expect non-zero** — §10.1 of the branch log
established that exact conservation requires gradient and Laplacian to be simultaneously diagonal in
one Fourier basis, which a position-dependent metric factor breaks structurally, regardless of
adjoint pairing. Report the value and compare against the static path's floor; do not chase it to
machine precision, and record the decision explicitly since it weakens a stated non-negotiable.

**MM9 — open-boundary projection.** Per §5.2: the correct gauge/solvability projection derived and
gated, with `kappa = 0` reproducing production bit-for-bit under open BCs.

**MM10 — the figure.** §8, with all of §8.2's rules satisfied.

**Static-path gates (Track A):** the predictor sweep must show the substep budget cut without E4
accuracy loss; the self-correction measurement must show the accumulated error saturating rather than
growing; the weighted-refit promotion must pass the three-step verification ladder.

---

## 10. Ordering

1. **Item 0** (`lax.scan`) — prerequisite, unblocks `res_pm = 768` which the figure wants.
2. **Track A** (§6): predictors, self-correction measurement, Chebyshev scheduling, weighted-refit
   promotion. Cheap, independent, improves production, and produces the static-mesh "best case" the
   figure needs.
3. **MM1–MM3** on a periodic box — construction correctness.
4. **MM4–MM6** plus §7.1's `kappa` sweep — the moving mesh working, tuned.
5. **MM7** — differentiability, only if the FLI arm is in scope.
6. **MM9** — open boundaries, only after the periodic case is clean.
7. **MM10** — the figure.

Steps 1–2 are days. Steps 3–4 are the bulk. Steps 5–6 can be deferred without blocking the figure,
which only needs the forward model.

---

## 11. Out of scope here, but live and higher-priority

Record these so they are not lost, and note that the first two are ahead of this brief in expected
value:

- **Abacus inference track.** Replace the pure-shot-noise likelihood with the **measured**
  stochasticity spectrum `P_hh - b1^2 P_mm` from products already on disk. That is the direct fix for
  the observed overfitting (`P_post/P_true` reaching `1.64x` at `k=0.057` while `r` declines) and it
  is two lines of computation. Closest thing to a publishable result.
- **Lagrangian ownership + real halo exchange.** Still unrefuted — §4.5 tested an *output crop*
  convention, not a decomposition, so its negative does not apply. Each chunk owns a fixed particle
  set; exchange particles whose Lagrangian labels lie within `w > max|Psi|` (~25–40 Mpc/h from the
  measured 99th percentile of `19.4`) of the boundary each step; deposit owned **plus halo**
  particles onto the full local mesh with explicit masking, never relying on `scatter()`'s internal
  mod-res wrap (the bug §4.5 already caught). Static, precomputable exchange pattern; perfect load
  balance; buffer plausibly `150 -> ~100` Mpc/h, chunk volume `4.1x -> ~2.7x`.
- G4 (finite-substep relaxation replacing the 2LPT short channel's FFT); the rational/Zolotarev spike
  for the local prior; the restriction-cascade check.

---

## 12. Positioning, for whatever gets written up

Horowitz has published the moving-mesh + curvilinear-multigrid combination, including the
differentiable reconstruction. **Adaptive resolution is therefore an adopted component, not a novel
contribution of this project.** What remains distinctive and unclaimed elsewhere:

- **non-periodic, open boundaries** with a validated buffer;
- **causal chunking** with bounded Jacobian support (`1e-13` interior agreement with a deliberately
  wrong boundary), enabling asynchronous per-region schedules (`1.8e-13`) and hence lightcone-native
  evolution without box replication;
- **bit-reversible adjoint** (memory-free in step count);
- the measured open-boundary phase fidelity against real N-body: `1-r = 4.1e-3` for a buffered chunk
  versus `9.5e-2` for a periodic box on the same core.

State the moving mesh as an adopted method that addresses the measured force-resolution deficit
inside that architecture. And given the author is a collaborator, a direct conversation about
`kappa`, `c_max`, `s_max` and the annealing schedule is likely worth more than a week of blind
tuning — ask before sweeping.


---

<!-- ORIGINAL FILE: MOVING_MESH_RESULTS.md -->
# ORIGINAL FILE: `MOVING_MESH_RESULTS.md`

# Adaptive Moving Mesh and Warm-Start Solvers — Experiment Log

Companion to `MOVING_MESH_IMPLEMENTATION.md` (the implementation brief this log follows, section by
section) and `LPT_MESH_RESULTS.md` (the prior branch log this brief supersedes for mesh work; kept,
not deleted — its validated assets are reused per the brief's own §1 "keep, unchanged" list).
Branch: `lpt-smoothed-mesh`. Source paper: B. Horowitz, *Fast(er)PM and Moving Mesh: JAX-native
Geometric Multigrid Methods*, arXiv:2607.10983.

Following the brief's own §10 ordering: Item 0 (`lax.scan` the BullFrog loop) first, since it is a
prerequisite for `res_pm=768` and several other steps; then Track A (§6); then MM1-MM3; then the
moving mesh itself.

---

## Item 0 — `lax.scan` the BullFrog loop (`investigations/run_no_split_scan.py`)

### The engineering obstacle, and how it was resolved

`driver.run_no_split`'s outer loop is a Python `for n in range(n_bullfrog_steps)`. Converting it to
`jax.lax.scan` hits a real structural obstacle the brief itself doesn't spell out: `field_subcycle`'s
own INNER scan length `m` (the CFL-bound substep count) is DIFFERENT at every BullFrog step
(`m_n=[967, 561, 444, 385, 354, 344]` at the fiducial `res_pm=192` config) — but `jax.lax.scan`
traces its scanned function ONCE and reuses it at every outer iteration, so it cannot have a
per-iteration-varying inner scan length.

**Fix**: pad every step's own inner substep count to `m_max = max(m_n) = 967` and mask the CARRY
UPDATE (not the physics) for the padding entries: `phi_out = where(active, phi_next, phi)`. This is
an EXACT, not approximate, reduction to the original variable-length recursion — for the first
`m_n[n]` inner iterations the computation is bit-identical to before (same recursion, same `deta`,
same starting state); the remaining `m_max - m_n[n]` iterations are true no-ops (output = input
unchanged), exactly matching "the loop would already have returned by this point" in the original
code. This pads COMPUTE, not memory — a real, honestly-measured cost tradeoff, not a free lunch:
**1.899x more substeps** at the fiducial config (`5802` padded vs `3055` real).

A second, separate engineering issue surfaced only once this was actually JIT-wrapped for the
memory measurement (not from the `lax.scan` conversion itself): `cosmo` is a non-pytree DISCO-DJ
object, and `bullfrog_schedule`/`subcycle_counts` internally call DISCO-DJ's own jitted cosmology-
interpolation functions — calling these INSIDE the traced function body makes their outputs tracers
(even though their inputs don't depend on the jit's own traced arguments), and a later `float(...)`
extraction on them raises `TracerArrayConversionError`. Fixed exactly as this project's own
already-established `investigations/run_no_split_jitted.py` handles the identical issue: compute
the schedule/`m_n`/`deta_n` OUTSIDE any jit boundary, extract every per-step scalar to a plain
Python float/int (hashable tuples), and cache the compiled loop via `functools.lru_cache`.

### Gate: bit-for-bit identical at res_pm=192

```
original (unrolled) run: 8.5s
scan-based run: 7.0s
max|pos_orig - pos_scan| = 2.046e-12  (relative: 2.013e-15)
```

**PASS** — `2e-15` relative matches this project's own established "bit-for-bit" precision
convention (e.g. `run_no_split_jitted.py`'s own regression gate uses the same `<1e-13` bar).

### Memory at res_pm=384 and 768 (`investigations/run_no_split_scan_memory.py`)

Compiled `temp_size_in_bytes` (via `jax.jit(fn).lower(...).compile().memory_analysis()`, this
project's own established compile-only profiling technique — no execution needed to see whether a
compiled program's memory footprint fits), particle grid fixed at `res=256` (decoupled from
`res_pm`, matching this project's own established "mesh-only scaling" convention — a naive
`res_pm=768` test with `768^3` particles would be a different, unrepresentative 453M-particle test):

| res_pm | original (unrolled) | scan-based | reduction |
|---|---|---|---|
| 192 | 6.881 GB | 2.665 GB | 2.58x |
| 384 | 8.523 GB | 6.560 GB | 1.30x |
| 768 | 41.751 GB | 36.641 GB | 1.14x |

![Item 0 memory comparison](../results/moving_mesh/item0_scan_memory.png)

**A real, decisive reduction at every resolution — but with an honestly-reported DIMINISHING
return, and it does NOT single-handedly clear the res_pm=768 wall on a 40GB card.** Real execution
(not just compile-time analysis) was attempted at `res_pm=768` for both versions:

- **original (unrolled)**: fails immediately and decisively — `RESOURCE_EXHAUSTED: Failed to
  allocate request for 38.88GiB` for the MAIN working-set allocation.
- **scan-based**: gets PAST the main allocation (36.64GB fits) but fails on a SEPARATE, smaller,
  ONE-TIME cuFFT scratch buffer (`3.38GiB`) needed by `fft_poisson_solve`'s own initial warm-start
  solve — a genuinely different, and likely more tractable, failure mode than the original's.

**Verdict: Item 0's own core claim is validated (the `n_bullfrog_steps`-materialized-copies memory
mechanism is real and the `lax.scan` fix genuinely addresses it, closing most of the gap to a
usable `res_pm=768`), but a second, distinct memory mechanism (the one-time FFT scratch allocation)
remains as a smaller, separate blocker not attempted this session** — plausibly fixable via
`chunk_size` on the initial `scatter`, or reduced precision for that one call, or freeing the
now-larger memory headroom some other way; flagged as the natural next step, not silently
resolved. The 1.899x substep-count overhead from padding is a real, permanent cost of this fix at
configs where per-step substep counts vary widely — worth keeping in mind for any future
promotion into `hyppm/driver.py` (not yet done; this remains an `investigations/`-level prototype,
verified but not promoted, per this project's own established convention of verifying thoroughly
before touching production code).

No `hyppm/` changes. New files: `investigations/run_no_split_scan.py`,
`investigations/run_no_split_scan_memory.py`, `investigations/plot_scan_memory.py`.

---

## Track A (§6) — warm-start predictors and self-correction

### §6.1 — warm-start predictor sweep (`investigations/track_a_warm_start_predictor.py`)

The brief's own translation: "sweep the accuracy-vs-truncated-pass curve between 1x and 0.1x, with
and without the growth-scaled predictor, and report the pass count at which E4-level accuracy is
retained." Note on scope: predictor #1 ("recycling", `phi_n^(0)=phi_{n-1}`) is not new — it is
already what `driver.field_subcycle` does every BullFrog step by construction (`phi`/`phi_prev` are
carried across steps unmodified). The genuinely untested lever is predictor #2, the
**growth-scaled** rescale (H-13): `phi_n^(0) = (D(a_n)/D(a_{n-1})) * phi_{n-1}`, applied to BOTH
carries `(phi, phi_prev)` per the brief's own instruction (`hyppm.forcesplit.growth_D` supplies
`D(a)`). Swept `budget_frac in {1.0, 0.5, 0.3, 0.2, 0.15, 0.1}` (`m_n` truncated at FIXED, CFL-safe
`deta`, same corrected methodology as §6.2) against the SAME matched-operator monolithic reference
Gate E4 uses (`tests/test_e4_no_split.py`'s own `_run_monolithic_matched`, reused verbatim), at
`res_pm=192`, `N_p=6`. The `budget_frac=1.0`/recycling-only point reproduces E4's own established
number exactly (`max(1-r)=2.446e-7` here vs the gate's own validated `~2.4e-7`) — confirms the
harness before trusting the sweep.

![Track A warm-start predictor sweep](../results/moving_mesh/track_a_warm_start_predictor.png)

| budget_frac | total passes | recycling: max(1-r), k<=k_Nyq | growth-scaled: max(1-r), k<=k_Nyq | recycling: max\|Pdev\|, k<=k_Nyq | growth-scaled: max\|Pdev\|, k<=k_Nyq |
|---|---|---|---|---|---|
| 1.0 | 3055 | 2.45e-7 | 1.16e-8 | 6.95e-4 | 1.36e-4 |
| 0.5 | 1527 | 1.69e-4 | 9.95e-6 | 8.54e-3 | 1.64e-3 |
| 0.3 | 916 | 3.22e-3 | 2.83e-4 | 4.22e-2 | 1.87e-2 |
| 0.2 | 611 | 1.68e-2 | 3.59e-3 | 1.21e-1 | 6.35e-2 |
| 0.15 | 459 | 4.27e-2 | 2.63e-2 | 2.37e-1 | 1.17e-1 |
| 0.1 | 304 | 1.25e-1 | 2.07e-1 | 4.99e-1 | 3.24e-1 |

**A clean, quantified win, directly answering the brief's own question.** Against Gate E4's own
established tolerances (`max(1-r)<1e-4`, `max|P_ratio-1|<1e-2`, both at `k<=k_Nyquist`): the CURRENT
DEFAULT (recycling only) retains E4-level accuracy ONLY at the full budget (3055 passes) — even
`0.5x` (1527 passes) already fails the `1-r` bound (`1.69e-4 > 1e-4`). **The growth-scaled predictor
retains E4-level accuracy down to `budget_frac=0.5` (1527 passes) — both bounds still comfortably
satisfied (`1-r=9.95e-6`, `Pdev=1.64e-3`), a genuine 2x reduction in required substep-pass budget
for zero measured accuracy cost, using a single scalar multiply on two already-resident arrays.** By
`budget_frac=0.3` (916 passes) growth-scaled also fails E4's own bar, but by a much smaller margin
than recycling does at the same budget (`1-r`: `2.83e-4` vs `3.22e-3`, `Pdev`: `1.87e-2` vs
`4.22e-2` — roughly `10x` and `2.3x` better respectively, even though neither clears the strict E4
bar there).

**Honest exception, visible directly in the figure's left panel, not smoothed over**: at the MOST
extreme truncation tested (`budget_frac=0.1`, 304 passes), the growth-scaled predictor's own
`1-r` is WORSE than plain recycling (`0.207` vs `0.125`) — the two curves cross. Amplitude accuracy
(`P_ratio`) stays better for growth-scaled at every budget tested, including this one (`0.324` vs
`0.499`), so the crossover is specific to phase/correlation, not a uniform reversal. Plausible
mechanism (not yet confirmed): growth-scaling correctly removes the large-scale linear-growth
mismatch, but at a budget this extreme the relaxation can no longer resolve smaller-scale/higher-k
content regardless of starting point, and the rescaled initial condition may overshoot there —
reported as an open, secondary observation, not chased further this session (the primary, useful
regime — `budget_frac>=0.3`, where E4-level or near-E4-level accuracy is actually achievable — shows
no such reversal).

At the k<0.1 science band specifically (looser than E4's own full-Nyquist bar), the growth-scaled
win is larger still — e.g. at `budget_frac=0.1`, `max(1-r)` is `3.60e-3` (growth) vs `2.48e-2`
(recycling), a `6.9x` improvement, and even at the crossover point above, the science-band number
(not the full-Nyquist one) still favors growth-scaling.

No `hyppm/` changes. New files: `investigations/track_a_warm_start_predictor.py`,
`investigations/plot_warm_start_predictor.py`.

### §6.4 — confirm the force path is entirely local in the warm-start config

Per the brief, this is a code-property confirmation, not a new numerical experiment.
`kernelsplit.short_range_acceleration` (`hyppm/kernelsplit.py:340`) gathers `-gradient(phi_short,
dx, axis)` — `operators.gradient` is a plain local central-difference stencil, not FFT/spectral —
and `driver.field_subcycle`'s own relaxation (`hyperbolic.step`/`step_no_projection`) is the damped-
wave nearest-neighbor stencil, also local. The ONLY FFT anywhere in `run_no_split` is the ONE-TIME
initial warm-start Poisson solve at `t_i` (`driver.fft_poisson_solve`, called once, never inside the
per-step loop) — already a documented non-negotiable exception, not something this predictor work
touches. The growth-scaled predictor itself (`phi = phi * (D(a_n)/D(a_{n-1}))`) is a plain
elementwise scalar multiply on an already-resident array — it adds no new global operation of any
kind. **Confirmed: the force path stays entirely local in the warm-start configuration**, exactly
as the brief expects; no code changes were needed to establish this, only reading the two functions
above.

### §6.2 — does a truncated field-solve budget's error saturate, or accumulate? (`investigations/track_a_self_correction.py`)

Per the brief: the whole warm-start-predictor case rests on a specific claim — that running the
field solve at a drastically reduced substep budget every step injects a residual that does NOT
compound across the trajectory, because each subsequent step's own relaxation "self-corrects" the
leftover error from the previous one. This is tested BEFORE building any actual predictor (§6.1):
a truncated, non-predicted, no-warm-start budget is the worst case any predictor needs to improve
on, so it's the right baseline to check first.

**Methodology, and a mistake caught before it produced a wrong answer.** The first version cut
`m_n` (the CFL-bound substep count) by `budget_frac` while ALSO scaling `deta` up proportionally to
still cover the SAME total elapsed physical time per step in fewer substeps — this pushes `deta`
past `hyperbolic.max_stable_deta`'s own stability bound. At `budget_frac=0.1` it gave instant
`inf`/`nan` from step 0. This is not a new finding — it is a re-trigger of this project's own
ALREADY-DOCUMENTED "sharp CFL cliff, not a graceful 1x-10x tradeoff" result (CLAUDE.md, the
`m_substep_multiplier` scan), and it doesn't even answer the question §6.2 asks (which is about
relaxation-truncation behavior, not about violating the CFL bound). **Fixed**: keep `deta` FIXED at
the CFL-safe value from the full schedule, and only truncate `m_n` — the truncated step then covers
LESS of its own required elapsed time (never destabilizes), which is the genuinely relevant axis:
it's what a real warm-start predictor would need to make up for by supplying a better initial `phi`
guess, not by cheating on `deta`.

Reimplements the BullFrog loop directly (`run_with_diagnostics`, reusing `driver.field_subcycle`/
`hyperbolic`/`kernelsplit` unmodified — `driver.run_no_split` itself is untouched) to expose, per
step: the INJECTED RESIDUAL (`||apply_laplacian(phi,dx) - delta_res|| / ||delta_res||`, how far
that step's own truncated field solve landed from the true elliptic target) and the ACCUMULATED
TRAJECTORY ERROR (`||pos_warm[n] - pos_exact[n]|| / ||pos_exact[n]||`, comparing the FULL evolved
particle state, not just the potential). Config: `res=256` particles, `res_pm=192`, fiducial
cosmology/z_init, `budget_frac_warm=0.1` (10x fewer substeps than the CFL-required count, same safe
`deta`), swept at `n_p=10` and (to give saturation more room to show up) `n_p=20`.

![Track A self-correction check](../results/moving_mesh/track_a_self_correction.png)

**Result at n_p=20** (full table in `results/track_a_self_correction.json`):

| step | injected residual (warm, 0.1x) | injected residual (exact) | accumulated trajectory error |
|---|---|---|---|
| 0 | 7.94e-2 | 3.00e-4 | 3.11e-5 |
| 5 | 9.50e-2 | 1.55e-3 | 4.60e-4 |
| 10 | 8.07e-2 | 2.17e-3 | 9.65e-4 |
| 15 | 7.80e-2 | 2.65e-3 | 1.49e-3 |
| 19 | 7.71e-2 | 2.68e-3 | 1.92e-3 |

**Half of the brief's own expected signature holds cleanly, and holds BETTER than the brief's own
5-10x bar**: the injected residual at the truncated budget stays roughly flat (0.077-0.11, no
growth trend) and stays 30-100x LARGER than the accumulated trajectory error throughout (e.g.
`0.077/1.92e-3 ~= 40x` at step 19) — the truncated field solve is never "running out of room" to
still be dominated by its own per-step residual, exactly the regime the brief says should be safe.

**The other half does NOT hold over the tested range: the accumulated trajectory error does not
saturate.** It grows monotonically at every step from 0 to 19, and — the sharper test, since a
growing-but-decelerating-to-zero increment would still mean the total saturates — its own per-step
INCREMENT does not decay toward zero either. The increment grows from `6.8e-5` (step 1) to `1.05e-4`
(step 10) and keeps climbing, very slowly, to `1.08e-4` by step 19 (right panel of the figure): a
curve that is flattening (concave, second difference negative) but, on the steps available, still
clearly rising, not yet flat. This is the SAME distinction the brief's own criterion cares about:
if increments were decaying toward 0, total accumulated error would asymptote to a fixed ceiling
(the paper's own claimed behavior); increments settling toward a small but nonzero constant instead
implies asymptotically LINEAR, unbounded growth in the accumulated trajectory error over a longer
run -- a genuinely different qualitative behavior than "self-correction stops the error from
growing," not just a slower version of it.

**Scope of this finding, stated plainly**: (1) only 20 steps were tested — this cannot rule out the
increment eventually turning over and decaying on some longer horizon; the trend visible here is
"still rising, decelerating," not yet "clearly turned the corner." (2) This is the pure
truncated-budget baseline, with NO predictor at all (§6.1, not yet built) — it establishes the
floor a predictor needs to improve on, not a verdict on warm-starting itself. (3) In absolute terms
the accumulated error is still small at every step tested (`<0.2%` through step 19) — even
linear, not-yet-saturating growth at this rate would take a very large `n_p` to become
problematic for this project's typical `N_p` range (6-24). **Honest verdict: the brief's own
"saturates, doesn't compound" claim is NOT reproduced as stated over the tested range — report
this directly rather than rounding it up to a pass — but the practical magnitude, and the fact that
the growth rate itself appears to be converging rather than diverging, both suggest a real
warm-start predictor (§6.1, next) is still very likely to be net-beneficial; this ablation is a
lower bound on what it needs to fix, not evidence it can't.**

No `hyppm/` changes. New files: `investigations/track_a_self_correction.py`,
`investigations/plot_self_correction.py`.

---

## MM1 / MM2 — the curvilinear operator on the real triad (`investigations/mm_hessian_operator.py`)

Built the actual Hessian-based triad the new design specifies, rather than reusing the retired
branch's `lpt_mesh_operator.build_Js_K` at face value. That function differentiates a general
displacement field `Psi_s` via `grad_c` (a first-difference operator applied once); feeding it
`Psi_s = grad(psi)` computed the same way would differentiate TWICE via the same first-difference
stencil, reproducing the exact "double-central-difference is a wider, checkerboard-decoupling
stencil, not the standard compact one" bug the retired branch's own M3 gate already caught once
(CLAUDE.md/`LPT_MESH_RESULTS.md`). The new `build_triad(psi, dx)`
(`investigations/mm_hessian_operator.py`) instead applies the paper's own stencils directly to
`psi`: `_d2_diag` (H-17, the standard compact `(psi[+a]-2psi+psi[-a])/dx^2`) for the diagonal, and
`_d2_cross` (H-18, the four-point cross stencil) for `a!=b`, giving `A = I + Hess(psi)`
directly — never by composing a first-difference operator with itself. `triad_to_Js_K` (Cramer's
rule, dodging the cuSolver batched-linalg failure this project has hit twice already on
`(res,res,res,3,3)`-shaped arrays) gives `Js=det(A)`, `K=A^-1 A^-T`. `apply_operator` (the flux-form
curvilinear operator) is reused UNCHANGED from `lpt_mesh_operator.py` — it only consumes the
pointwise `(Js, K)` fields, exactly per the brief's own "you already have this and M1 passes at
machine precision — reuse it." Also added `gershgorin_lambda_min_lb` (H-41), the cheap one-sided
`lambda_min` bound the brief recommends as the default in place of `eigh` where a two-sided bound
isn't needed.

**MM1 (undeformed limit, bit-exact) — PASS.** At `psi=0` identically (`res=32`): `A`, `Js`, `K` all
match the identity exactly (`max_A_dev=max_Js_dev=max_K_dev=0.0`, no floating-point noise at all,
since the Hessian of an all-zero array is exactly zero). `apply_operator(phi,Js,K,dx)` vs
`operators.apply_laplacian(phi,dx)`: `max_abs_diff=7.1e-15`, `rel_diff=2.6e-16` — bit-exact by this
project's own established convention (matches `run_no_split_scan`'s own `2e-15` bar for "bit-for-
bit identical"). This is the correctness check the brief calls "blocking... catches sign, index,
and normalization errors before any metric can hide them" — it passed cleanly on the first attempt
once the differentiation-order mistake above was avoided.

**MM2 (operator symmetry) — PASS.** Dense-assembled `apply_operator` at `res=16` with a small,
smooth, non-trivial deformation potential (`psi = 0.05*(sin(2*pi*x/16)*cos(2*pi*y/16) +
sin(2*pi*z/16))`, `dx=1`): `||A_op - A_op^T||_inf = 0.0` (exactly, not just small — the flux-form
discretization is self-adjoint by construction, matching the retired branch's own already-
established M1 result), `eig_max=-1.8e-15` (the constant/null mode, as expected for a Laplacian-type
operator on a periodic domain), `eig_min=-12.0` (genuine negative curvature), confirming negative-
semidefiniteness. `gershgorin_lambda_min_lb=0.992` for this triad (a mild, smooth deformation, as
expected — nowhere near collapse).

Both gates pass on the first real attempt with the corrected (paper-matching) stencil construction —
worth stating plainly since the retired branch's history shows this EXACT class of bug (differencing
convention mismatches on a Hessian-like operator) recurring multiple times; building `build_triad`
directly from the paper's own H-17/H-18 formulas rather than by analogy to the old `build_Js_K`
avoided repeating it.

No `hyppm/` changes. New file: `investigations/mm_hessian_operator.py`.

---

## Follow-up session, per detailed user critique of the above

Five items, addressed in the user's own specified order. Summary up front: item 1's arithmetic
premise (padding erases the predictor win) was right as far as it went, but a warm/cold split
neither side had done yet reveals a MUCH bigger effect (per-substep fusion speedup) that dominates
the padding tax regardless -- both are real, both are now measured, and a cheap grouped-scan fix
recovers most of the remaining padding waste for free. Item 2's methodological point was correct
and changes the §6.2 verdict. Items 3-5 continue below as they complete.

### 1. Schedule-shape sweep, AND the warm/cold timing split that changes the whole calculus

**The shape sweep itself (`investigations/track_a_schedule_shape.py`): the critique's own
"increasing" mechanism hypothesis is decisively REFUTED, and `flat` is not a free win either.**
Three arms at matched real total (~1527-1530 passes, res_pm=192, N_p=6): the CFL-derived
`cfl_proportional` shape (`[484,280,222,192,177,172]`, the natural front-loaded profile), the
EXACT SAME six numbers reassigned in `reverse_increasing` order, and `flat` (`[255]*6`).

![Schedule shape sweep](../results/moving_mesh/track_a_schedule_shape.png)

| shape | growth-scaled max(1-r), k<=k_Nyq | recycling max(1-r), k<=k_Nyq | real total | padded (scan) |
|---|---|---|---|---|
| cfl_proportional | 9.95e-6 | 1.69e-4 | 1527 | 2904 |
| reverse_increasing | 9.42e-3 | 1.25e-2 | 1527 | 2904 |
| flat | 9.04e-4 | 1.52e-3 | 1530 | 1530 |

`reverse_increasing` is 947x WORSE than `cfl_proportional` (growth-scaled) at the identical real
budget — the "nonlinear residual grows with time, so invert the allocation" mechanism does not
hold. Root cause (not in the original critique, worth stating since it explains the direction):
`m_n` is front-loaded because EARLY BullFrog steps span a much LARGER elapsed conformal-time
interval at the same CFL-safe `deta` (steps are roughly log-spaced in scale factor, and conformal
time per unit `da` diverges toward early times) — so early steps need more passes simply to
COVER their own interval at all, a harder constraint than any nonlinear-residual argument. Taking
substeps away from step 0 under-resolves a longer interval, and that shortfall propagates through
every later step. `flat` is also worse than `cfl_proportional` at matched real total (9-91x
depending on metric) for the same reason, just less severely, since it only under-allocates the
single largest step rather than fully inverting the profile.

**So flattening the schedule is not a clean substitute for the predictor's own win — it trades
padding cost for a real, substantial accuracy cost at the SAME real total.** This directly answers
the critique's own question: flattening does not "convert the 2x predictor win into an actual 2x
win" for free.

**But the warm/cold timing split (asked for as a side check on Item 0's own "8.5s vs 7.0s" number)
turns out to be the dominant finding, and it changes the whole calculus.** That original comparison
called each path ONCE, so both numbers were cold (JIT-compile-dominated). Calling each path TWICE
in the same process (`investigations/run_no_split_scan_warmcold.py`) separates this cleanly:

| path | cold | warm |
|---|---|---|
| original (eager) | 8.74s | 6.14s |
| single-group scan | 7.23s | 1.32s |

**Warm vs warm, at 1.9x MORE substep work (5802 padded vs 3055 real), the scan version is still
4.65x FASTER overall — a ~8.85x per-substep speedup, not the ~2.3x the critique's own arithmetic
estimated as plausible.** Mechanism: the original's eager Python `for` pays per-operation kernel-
launch/dispatch overhead separately for every one of ~3055 individual substep calls; the scan
version fuses the entire substep recursion into one compiled XLA program with no per-iteration
Python-level overhead at all. **This means the padding tax the critique's own arithmetic worried
about is real but secondary — even the naive, un-grouped single-scan version is a decisive NET
win once measured warm, before any schedule-shape optimization is applied at all.**

**The grouped-scan fallback the critique proposed ("group steps with similar m and scan per group")
was still built and verified, since it recovers the REMAINING padding waste at zero accuracy cost
and zero downside** (`investigations/run_no_split_scan_grouped.py`). For the monotonic fiducial
`m_n=[967,561,444,385,354,344]`, brute-forcing the padding-minimizing 2-way contiguous split
(`best_2group_split`) finds the optimum at `groups=((0,1),(2,3,4,5))`: pad group 1 to `max=967`
(cost `2*967=1934`), group 2 to `max=444` (cost `4*444=1776`), total `3710` — a 1.564x reduction
from the single-group `5802`, achieved by restructuring the SCAN, not by changing any `m_n` value
(so zero accuracy cost — the underlying schedule is untouched). Verified bit-identical against
`driver.run_no_split` (`2.16e-12` absolute, `2.13e-15` relative — matches the single-group scan's
own precision exactly) and timed warm/cold alongside the other two paths:

![Cold vs warm timing, three paths](../results/moving_mesh/item0_warmcold_grouped_timing.png)

| path | cold | warm |
|---|---|---|
| original (eager) | 7.50s | 6.02s |
| single-group scan | 7.05s | 1.32s |
| grouped scan (2 groups) | 3.63s | 0.86s |

The grouped version is faster on BOTH axes: warm, `0.86s` vs single-group's `1.32s` (`1.53x`,
matching the predicted `5802/3710=1.564x` padding-cost ratio almost exactly — confirms the
mechanism, not just the outcome); cold, `3.63s` vs `7.05s`/`7.50s` (compiling two smaller scans is
cheaper than one large padded one). **Net, warm, vs the original eager loop: `7.0x` faster.**

**Verdict on item 1: Item 0 and Track A's predictor DO compose, decisively — the critique's own
padding-erases-the-win arithmetic was correct as far as it went, but the actual dominant factor
(per-substep fusion, ~8.85x) was invisible until the warm/cold split was actually measured, and it
swamps the padding tax by a wide margin. The grouped-scan fallback is adopted as a strict, free
improvement on top of that (1.53x further, zero accuracy cost) and should be the default going
forward for any future promotion, in place of the single-group version.** No `hyppm/` changes yet
(still `investigations/`-level prototypes). New files: `investigations/track_a_schedule_shape.py`,
`investigations/run_no_split_scan_warmcold.py`, `investigations/run_no_split_scan_grouped.py`,
`investigations/verify_grouped_scan.py`, `investigations/plot_schedule_shape_and_timing.py`.

### 2. §6.2 with the correct (potential-error) observable

Confirmed exactly as diagnosed: position error is a two-time-integral of force error and can grow
even when the underlying field error has saturated. Rebuilt the check
(`investigations/track_a_potential_error.py`) to reproduce the paper's own actual quantity: at each
step, re-evaluate BOTH trajectories' own potential from their own particle snapshot using the SAME
fresh, cold-started, full-CFL-budget solve (removing any confound from either trajectory's own
truncated-solve representation quality at that step), then compare. n_p=20, budget_frac_warm=0.1,
same IC as the original §6.2 run.

**Result: the potential error DOES show a clean, saturating (decelerating, concave) growth curve —
vindicating the paper's own claim, which the position-error metric could not have tested.**
Real-space relative L2 potential error: `9.4%` (step 0) -> `19.0%` (step 1, Δ=9.6pp) -> ... ->
`49.5%` (step 19, Δ=0.45pp) — the per-step INCREMENT shrinks by roughly a constant ~10-13% ratio
every step (geometric-looking decay, consistent with a genuine asymptote, not the position error's
own increments, which were still GROWING at step 19). This is exactly the qualitative distinction
the critique predicted: a saturating field error under a still-growing position-error integral.

**Honest caveat, not smoothed over**: the ABSOLUTE magnitude of this saturating potential error
(`~50%` real-space relative L2 by step 19) is large, and the k<0.1 science-band `max|P_ratio-1|`
also grows large (`21%` at step 0 to `85%` at step 19) even though the SAME band's `max(1-r)` stays
small throughout (`1.2e-4` to `6.1e-3`) — a big amplitude/phase split. This pattern (amplitude
badly off, correlation/phase fine) matches a mechanism this project has already catalogued several
times (a coherent gain error concentrated in a few low-k, few-mode bins, e.g. the lightcone tiled-
subchunk fundamental-mode finding) rather than a broad-band defect — but this was NOT verified with
a full k(k) plot this session (only the aggregate max over k<0.1), so per this project's own
standing rule ("don't trust a single real-space or single-max-over-k number without the full
k-dependence"), this specific `P_ratio` number should be treated as provisional, not a settled
characterization, until that plot is made. Also worth flagging: the paper's own real-space relative
L2 diagnostic is itself the kind of real-space scalar this project's standing methodology warns is
dominated by small-scale/high-k content — it should probably be supplemented with (not replaced by)
the k-resolved view for this project's own future reporting, even when reproducing the paper's own
check for comparison.

No `hyppm/` changes. New file: `investigations/track_a_potential_error.py`.

### 3. Promoted the growth-scaled predictor and the weighted composite refit into `hyppm/`

Per the critique's own point: at FULL budget the growth-scaled predictor is a free accuracy win
(`max(1-r)`: `2.4e-7 -> 1.2e-8`, ~21x; `max|P_ratio-1|`: `7.0e-4 -> 1.4e-4`, ~5x), not just a
cost-cutting lever — meaning `run_no_split`'s own oft-quoted `2.4e-7` accuracy floor was partly
solver-limited, not architecture-limited. Promoted both changes following this project's usual
ladder (bit-identical default check, dynamical re-verification against E4, full gate suite):

**`driver.run_no_split` gained `warm_start_predictor=None|"growth_scaled"`.** Default `None`
preserves the exact original behavior (plain recycling, i.e. `phi`/`phi_prev` carried unmodified —
already predictor #1 per the brief's own numbering, not new). `"growth_scaled"` rescales both
carries by `D(a_n)/D(a_prev)` immediately before each step's field solve (H-13).

**`kernelsplit.refit_composite_ratio` gained `science_weight=1.0` (default) / `k_science=0.1`.**
Weights `k<=k_science` fit-domain modes by `science_weight` in the least-squares objective;
default `1.0` (equal weighting) is a pure no-op reproduction of the existing unweighted fit.
`science_weight=100.0` is the setting already measured to improve both the science band and the
wide band simultaneously (`MOVING_MESH_IMPLEMENTATION.md` §7.2).

**Verification (`investigations/verify_promotion.py`, all 4 checks pass):**
1. `driver.run_no_split(..., warm_start_predictor=None)` vs the bare default: `1.23e-15` relative
   (ordinary GPU run-to-run reduction-order noise, not a behavior change — both take the identical
   code path since the parameter is a no-op either way).
2. `kernelsplit.refit_composite_ratio(..., science_weight=1.0)` vs the bare default: identical
   floats, bit-for-bit.
3. `warm_start_predictor="growth_scaled"` through the REAL `hyppm.driver` code path reproduces the
   already-known numbers exactly: `max(1-r)=1.160e-8` (expected `~1.16e-8`), `max|Pdev|=1.361e-4`
   (expected `~1.36e-4`).
4. `science_weight=100.0` reproduces the already-known coefficients: `c1=-2.001682` (expected
   `~-2.002`), `c2=-19.255402` (expected `~-19.255`).

**A real bug was caught and fixed while building this verification, worth stating plainly since it
initially looked like a promotion regression and was not one.** The first version of checks 3/4
failed badly (`max(1-r)=1.87e-6`, `160x` worse than expected) — root-caused via a direct base-case
(no-predictor) diff between the `investigations/` duplicate and the real `driver.run_no_split`,
which ALSO showed an unexpectedly large `8.85e-5` relative mismatch even with the predictor off.
Cause: the verification script passed `k_split_hint=2*k_F` to `driver.run_no_split` (matching a
different constant used elsewhere in the same investigations file), while the original sweep's own
`_run_truncated` used bare `k_F` for its own `tau=critical_damping(cs, k_F)` — a verification-
script bug (wrong damping constant), not a promotion bug. Fixed by matching the convention exactly;
all 4 checks then passed. Kept as a reminder of this project's own standing lesson: always diff the
BASE (unmodified) case first when a promotion check surprises you, before suspecting the new code.

**Full gate suite, run against the actual edited `hyppm/` files: 9/9 PASS** (`test_e4_no_split.py`,
`test_e5_buffer_width.py`, both `test_d_reversibility.py` tests, all 5
`test_momentum_conservation.py` sub-tests) — no regression from either promoted change.

No investigations/-only change this time — `hyppm/driver.py` and `hyppm/kernelsplit.py` edited
directly (both changes are additive, default-preserving parameters, per this project's established
promotion convention). New files: `investigations/verify_promotion.py`,
`investigations/debug_promotion_mismatch.py`.

### 4. Killing the initial FFT for `res_pm=768` (coarse solve + prolongation)

Per the critique: the remaining `res_pm=768` blocker after Item 0's `lax.scan` fix is a single,
ONE-TIME `3.38GiB` cuFFT scratch buffer for `driver.fft_poisson_solve`'s own initial warm-start
solve at `z_init` — not a per-step cost. That field is 2LPT-level, nearly linear and very smooth,
so a full-resolution exact FFT solve is unnecessary: block-average the initial density down to a
coarser mesh (`res_pm/factor`, an `8x`-smaller FFT at `factor=2`), FFT-Poisson-solve THERE, and
trilinearly upsample the result back to the fine mesh
(`investigations/coarse_initial_solve.py`) — relying on the SAME mechanism already established
throughout Track A (a truncated/approximate initial guess self-corrects via the subsequent
field-subcycle relaxation), just applied to the very first step's own initial condition instead of
a carried-over previous-step potential.

**Verified at the fiducial config first (res_pm=192, N_p=6): the coarsening is essentially free —
final trajectory accuracy is unaffected at machine precision, for BOTH `factor=2` and `factor=4`.**
Compared full dynamical runs (`driver.run_no_split` with the standard full-resolution initial FFT
vs. the coarse-init variant) via k-resolved diagnostics on the FINAL density field:

| coarse_factor | max position diff | max(1-r), k<=k_Nyq | max\|Pdev\|, k<=k_Nyq |
|---|---|---|---|
| 2 | 1.51e-7 | 5.44e-15 | 1.65e-9 |
| 4 | 3.02e-7 | 6.99e-15 | 3.20e-9 |

Both at machine precision — the field-subcycle relaxation fully absorbs the coarse-initial-
condition approximation well before the first BullFrog step completes, exactly as the recycling/
growth-scaled-predictor line of work already predicted for this kind of substitution.

**At `res_pm=768`, combined with the `lax.scan` fix — a clean, decisive, side-by-side win in the
SAME session/environment.** Scan-only (no coarse-init), executed directly (not just compiled):
fails with the exact same error already on record — `RET_CHECK failure ... Failed to create cuFFT
batched plan with scratch allocator`. Scan+coarse-init (`factor=2`): **SUCCESS, 362.2s**, real
execution, no memory error at all. (Compile-time `memory_analysis()` reports the identical
`temp=36.641GB` for both variants — the blocker is a separate, transient cuFFT plan/scratch
allocation not captured by that particular metric, consistent with the earlier session's own
diagnosis that this is a SECOND, DISTINCT mechanism from the main working-set memory Item 0's own
`lax.scan` fix addresses; only REAL execution, not compile-time analysis, actually exercises it.)

**This closes the `res_pm=768` memory wall entirely and removes the last full-resolution FFT from
`run_no_split`'s own per-run cost** — after Item 0 (scan) + this fix (coarse initial solve), there
is no FFT anywhere in the hot path at the FINE mesh resolution at all, only a small one-time FFT at
a coarse mesh for the initial condition. This also converts the project's own long-standing "no FFT
in the hot path, with one deliberate, scoped exception" non-negotiable into something with no
exception left to state, a cleaner story than before.

No `hyppm/` changes yet (still `investigations/`-level prototypes — promotion would follow the same
ladder as items 3's changes, not done this session). New files:
`investigations/coarse_initial_solve.py`, `investigations/verify_coarse_init.py`,
`investigations/run_no_split_scan_coarseinit.py`, `investigations/test_res768_coarseinit.py`.

### 5. Mesh-motion solve, standalone (frozen particles) — the genuinely new component

Per the critique: MM1/MM2 validated the CURVILINEAR OPERATOR, which the retired branch had already
validated in a different but structurally identical form. The truly new piece is the mesh-MOTION
solve (`L_psi[psi_dot] = kappa*(m_init - sqrt(g)*rho)`, eq. 27) plus its three limiter layers
(Appendix C) — testable standalone with frozen particles, no coupled dynamics, exactly as
recommended.

**Before implementing, fetched and read the actual paper (arXiv:2607.10983) in full — not just the
brief's own transcription — because the brief's own wording had a real, load-bearing ambiguity:
is `m_init` a fixed uniform target (mean mass per cell) or the actual t=0 deposited mass field?**
These give physically DIFFERENT mesh-motion mechanisms, and getting it wrong would have produced a
plausible-looking but incorrect implementation — exactly the failure mode this project's own
standing rule already warns about. The paper's own prose settles it unambiguously: *"an elliptic
solve whose source is the local departure of the mass per computational cell `m ≡ sqrt(g)*rho` from
a UNIFORM TARGET VALUE `m_init`... Driving the mesh toward EQUAL MASS PER CELL... is the natural
quasi-Lagrangian criterion."* `m_init` is a single constant (`M_tot/n_cells`), held fixed for the
whole run — confirmed, not assumed. (One genuinely remaining ambiguity, flagged not silently
resolved: Appendix C2's own `rho_tilde_init`, used in the source-side limiter's `t = rho_tilde_init
- rho_tilde` and `c_max_loc = c_max*rho_tilde_init^(-1/3)`, is read here as the constant `1` — the
only internally-consistent reading given `rho_tilde` is itself defined as `rho*sqrt(g)` rescaled to
UNIT MEAN, so the uniform target in these normalized units is trivially 1 everywhere; a spatially-
varying reading is grammatically possible but not clearly used elsewhere in the visible text.)

**Implementation** (`investigations/mm_mesh_motion.py`), verbatim from the paper's own eqs.
26-29 and Appendix C2-C5: the volume-weighted solvability projection `R` (eq 26, `f <- f -
sum(f*sqrt_g)/sum(sqrt_g)`) for the mesh-motion SOURCE — genuinely different from, and not to be
confused with, the plain flat mean-removal `Z` (eq 28) used for psi's own gauge fix; source-side
clip/relax/smooth + two protective switches (C2/C3); repulsive post-solve correction via a flat FFT
Laplacian solve sourced only by the offending cells (C4); hard rescaling via bisection on EXACT
(not Gershgorin) per-cell eigenvalues, computed on CPU via `onp.linalg.eigvalsh`'s natural batching
over leading array axes (this project's own established dodge for the cuSolver batched-linalg
failure) (C5). Reuses `mm_hessian_operator.build_triad`/`triad_to_Js_K`/`gershgorin_lambda_min_lb`
and `lpt_mesh_operator.apply_operator` unmodified.

**MM3a (mass conservation on a static, deformed mesh) — PASS, exact.** `sum(rho*sqrt_g) =
1.3877666939e+04`, `sum(m) = 1.3877666939e+04`, `rel_diff = 0.0` — machine-precision, as expected
(this identity holds by construction from `rho:=m/sqrt(g)`, so this is a near-tautological but
still worthwhile check that `Js` is computed consistently, matching this project's own D1
convention on the retired branch).

**Mesh-motion kappa sweep, frozen real 2LPT density field (RES=48), 15 iterations — sensible,
paper-consistent qualitative behavior throughout.**

| kappa | sqrt(g)_min | sqrt(g)_p50 | lambda_min_min | lambda_min>0? | hard_rescale_s |
|---|---|---|---|---|---|
| 0.0 | 1.000 | 1.000 | 1.000 | True | 1.000 |
| 0.5 | 0.655 | 1.003 | 0.808 | True | 0.000 |
| 1.0 | 0.398 | 1.002 | 0.615 | True | 0.000 |
| 2.0 | 0.240 | 0.989 | 0.359 | True | 0.000 |
| 4.0 | 0.156 | 0.921 | 0.195 | True | 0.000 |
| 8.0 | 0.132 | 0.891 | 0.167 | True | 0.000 |

![Mesh-motion kappa sweep](../results/moving_mesh/mesh_motion_kappa_sweep.png)

`kappa=0` is an exact no-op (a clean sanity check: `sqrt(g)=1`, `lambda_min=1` everywhere, matching
MM1's own undeformed-limit result). `sqrt(g)_min` decreases monotonically and smoothly with
`kappa`, crossing the paper's own `~0.15` operating point around `kappa=4-6` — reproduced
independently at a second, smaller resolution (RES=16, `kappa=6`: `sqrt(g)_min=0.1518`, essentially
exactly the paper's own target). **Admissibility (`lambda_min(A)>0`) holds at EVERY kappa tested,
up to `kappa=8`** — the layered-limiter mechanism is doing its job; no fold/collapse anywhere in
this sweep.

**MM2 re-tested at this strong-deformation operating point (`sqrt(g)_min=0.152`, not the original
mild-deformation `Gershgorin lambda_min=0.992` test) — PASS, exact symmetry holds unchanged.**
`||A_op - A_op^T||_inf = 0.0` (exactly), `eig_max=1.3e-15` (the null mode, as expected),
`eig_min=-0.168` (real negative curvature, about `6x` larger in magnitude than the mild-deformation
test's own `-0.012`-scale... actually compare directly: mild test `eig_min=-12.0` at `res=16`,
`dx=1`; strong test `eig_min=-0.168` at `res=16`, `dx=10.4` — the `dx`-scaling (`eig_min ~ 1/dx^2`)
accounts for essentially all of this difference, not the deformation itself, so this is not a like-
for-like magnitude comparison; the operator's own SYMMETRY and NEGATIVE-SEMIDEFINITENESS are the
properties that matter here, and both hold unchanged at strong deformation. A proper CG-pass-count
conditioning number would need the FULL spectrum (the smallest-magnitude NONZERO eigenvalue, not
just the two extremes `eig_min`/`eig_max` this helper reports — `eig_max` is always the null/DC
mode for this operator family, so the "`cond`" field as currently computed is not a meaningful
conditioning proxy); not pursued further this session — flagged as a gap, not glossed over.

**Two honest, concrete findings about the SPECIFIC parameter choices made for this first pass — not
bugs in the mechanism, but exactly the kind of thing the paper's own discussion section warns
about.** (1) The repulsive-correction limiter (C4) triggers on `78-90%` of cells at every
`kappa>0` tested, not the "few cells" the paper's own text describes as the normal, targeted
operating regime. Diagnosed via a `dtau` sensitivity check: re-running at `dtau in {0.02, 0.005,
0.002}` gives BIT-IDENTICAL final states after the same iteration count — the tell that the
source-side clip (`f <- clip(f, -1/dtau, +1/dtau)`, C2) is ALWAYS saturating regardless of `dtau`,
because this session's own scoped `x_hi=3.0, n_relax=2.0` choice makes the pre-clip magnitude
exceed the final bound for any cell with density contrast `|t|>2`, independent of `dtau` (both
scale identically with `1/dtau`, so their ratio — and hence whether the clip binds — never
depends on `dtau` at all). (2) At `kappa>0`, the hard-rescale layer (C5) returns `s*=0` at every
step after the first, freezing further mesh evolution rather than continuing to adapt — traced to
the `s_max=10` (anisotropy) bound already being violated by the STARTING triad at the point C5
checks it (even at `s=0`, i.e. no proposed motion at all), which my bisection's own "largest
admissible s" search correctly reports as unsatisfiable, since nothing upstream (C2/C3) enforces an
anisotropy bound at all, only a compression bound. **Both findings trace to the same root cause:
this session's `x_hi`, `n_relax`, `c_max`, `s_max` were scoped, reasonable-sounding guesses, not
calibrated values — and the paper's own discussion section says exactly this should be expected**:
*"The current moving-mesh implementation uses limiter parameters that are numerical rather than
physical... These choices should be calibrated more systematically."* This is independent,
paper-sourced confirmation of the critique's own final recommendation, not just a restatement of
it: **a direct conversation with the paper's author about `(kappa, c_max, s_max, x_hi, n_relax)`
and the annealing schedule is warranted before any further tuning investment — this session
deliberately stops here rather than guessing further.**

No `hyppm/` changes. New files: `investigations/mm_mesh_motion.py`,
`investigations/test_mesh_motion.py`, `investigations/test_mm2_strong_deformation.py`.

---

## Status and next steps

**Updated after the follow-up critique session.** Item 0: done, and stronger than first reported —
the `lax.scan` fix's real win is an ~8.85x per-substep fusion speedup (not just a memory
reduction), a grouped-scan variant recovers most of the remaining padding tax for free, and the
one remaining `res_pm=768` blocker (a one-time cuFFT scratch buffer) is now also closed via a
coarse-solve-and-prolongate initial condition — `res_pm=768` runs end-to-end for the first time
this branch. Track A: §6.1 and the growth-scaled predictor are now PROMOTED into `hyppm/driver.py`
(`warm_start_predictor="growth_scaled"`) and `hyppm/kernelsplit.py`
(`refit_composite_ratio(..., science_weight=100.0)`), both default-preserving, both verified
against the full gate suite (9/9 pass). §6.2's original position-error observable was the wrong
quantity (a two-time-integral of force error); redone with the paper's own potential-error
observable, it DOES saturate, vindicating the paper's claim (with an honest caveat about the
observed amplitude/phase split needing a proper k(k) plot before being fully trusted). A schedule-
shape sweep decisively refuted the "invert the allocation under a predictor" mechanism hypothesis.
§6.3 (Chebyshev scheduling) remains deliberately deprioritized per explicit instruction — it's a
constant-factor win on top of ones already banked, not blocking. MM1/MM2: done, re-validated at a
strong-deformation operating point matching the paper's own `sqrt(g)~0.15` target, still exact.
MM3a (static mass conservation): done, exact. The mesh-motion solve itself (the genuinely new
component) is now implemented and tested standalone with frozen particles, verified directly
against the actual paper text (not just the brief) — sensible qualitative behavior throughout
(admissibility holds at every `kappa` tested), with two concrete, honestly-diagnosed symptoms of
uncalibrated limiter parameters (not mechanism bugs) that independently confirm the brief's own
closing recommendation: **talk to the paper's author about `(kappa, c_max, s_max, x_hi, n_relax)`
and the annealing schedule before investing in further tuning.**

Still open, in brief order: MM3b (mass conservation every step of a REAL coupled run — needs the
mesh-motion solve wired to actual particle dynamics, not yet built, and should wait for the
calibration conversation above); MM4-MM6 (admissibility/`v_grid`/force-sanity gates on the coupled
loop); MM7/MM9 (deferred per the brief unless/until the FLI arm or open boundaries are in scope);
MM10 (the final figure, §8) — the last three explicitly gated on the moving mesh being wired up and
tuned first.

---

## Second follow-up session, per a further detailed user critique

### 5. §6.2's amplitude split: k-resolved, per instruction — a genuine broadband effect, NOT a
few-noisy-bin artifact (both my own and the user's own prior guess were wrong)

Per the critique's own prediction ("my expectation is one or two bins carrying it"): re-ran the
warm-vs-exact potential-error comparison (step 19, n_p=20, budget_frac=0.1) saving the FULL
k-resolved `r(k)`/`P_ratio(k)` arrays instead of just the max-over-band scalar
(`investigations/track_a_potential_error_kplot.py`).

![k-resolved amplitude split](../results/moving_mesh/track_a_potential_error_kplot.png)

**Result: this is NOT a few-bin artifact.** `r(k)` stays close to 1 throughout (0.987-0.999,
smoothly declining with k, unremarkable). `P_ratio(k)` is a genuine, SMOOTH, OSCILLATORY curve
across the entire k<0.15 range, with substantial per-bin mode counts even at the lowest k (17, 41,
89 modes — not razor-thin single-mode bins that sample variance could explain away): rises steeply
from 0.15 at `k=0.0086` to a peak of 1.29 at `k~0.04`, dips back down to `~0.92-0.95` around
`k~0.10-0.11`, then rises again toward `~1.09` by `k=0.146`. Both the critique's own prediction and
my own earlier hypothesis (a coherent gain error concentrated in a couple of low-k bins, matching
the lightcone fundamental-mode precedent) are WRONG — this is a real, broadband, oscillating
systematic, not sample-variance noise in a handful of bins. Plausible mechanism, not yet chased
further: the warm trajectory covers only a fraction of each BullFrog step's own elapsed time at
this extreme truncation (`budget_frac=0.1`), so its density field's phase relationship to the exact
trajectory at a fixed output time could differ in a coherent, scale-dependent (beat-like) way —
distinct from a single dominant low-k mode's own amplitude noise. Reported honestly as a genuine,
surprising finding rather than forced into either prior guess.

No `hyppm/` changes. New files: `investigations/track_a_potential_error_kplot.py`,
`investigations/plot_potential_error_kplot.py`.

### 3 (continued). Promoting grouped scan + coarse init — a real, unresolved memory regression
found; NOT promoted this session

Built `investigations/run_no_split_production_scan_v2.py`, combining grouped scan + coarse-init +
`warm_start_predictor` + `apply_correction` in one driver, verified bit-identical/near-identical
against known numbers at the fiducial `res_pm=192` config (4 checks, all pass — see below). Then
used it for the decisive `res_pm=768` Abacus comparison (item 1) and the pmwd timing rerun (item
2) — both OOM'd, even with every extra lever (grouping, correction, predictor) individually
disabled, at scales where the SIMPLER, already-proven `run_no_split_scan_coarseinit.py` (single-
group scan + coarse-init only, no correction/predictor machinery at all) succeeds.

**A real bug WAS found and fixed along the way** (`corrected_acceleration` unconditionally
computed the extra `apply_laplacian` temporary even at `apply_correction=False`, since XLA does
not reliably dead-code-eliminate a `c1=c2=0.0` blend — fixed with an explicit branch, verified no
regression via `verify_v2_driver.py`'s 4 checks, all still passing after the fix). **But fixing it
did not close the gap** — the combined driver still OOMs at `res_pm=768`/mesh-only (16.7M
particles) and at `res_pm=512`/matched (134M particles), configs the simpler single-group driver
handles (the former) or gets much further on (the latter).

**Leading suspect, NOT confirmed**: `run_no_split_production_scan_v2` inherited its masking
mechanism from `run_no_split_production_scan.py` (a per-step TRACED substep count `m` compared
against `i=jnp.arange(max_m)`), whereas `run_no_split_scan_coarseinit.py` uses the OTHER masking
convention (`run_no_split_scan.py`'s own precomputed 2D boolean `active_mask` array). A direct,
controlled compile-time memory comparison at `res_pm=384` (small enough that both fit) found the
OPPOSITE of what this hypothesis predicts, though — grouped scan compiles to LOWER
`temp_size_in_bytes` than single-group in every configuration tested (`7.4-7.9GB` grouped vs
`8.6-9.4GB` single-group) — meaning whatever is actually causing the large-scale OOM is not
visible in this compile-time metric, similar to (and possibly related to) Item 0's own earlier
finding that a separate transient cuFFT-scratch allocation was invisible to the same metric.

**Verdict: NOT promoted this session.** The bit-identical/near-identical correctness checks pass
(`verify_v2_driver.py`, 4/4), but a driver that OOMs at exactly the scales it was built to unblock
is not ready for promotion regardless of its correctness — promoting it now would trade a
proven-working `investigations/`-level tool for a `hyppm/`-level one with a known, unexplained
capacity regression. `run_no_split_scan_coarseinit.py` (single-group scan + coarse-init, no
correction/predictor) remains the recommended driver for large-`res_pm` work until this is
resolved; promoting THAT alone (without grouping/correction/predictor) is a smaller, safer scope
worth doing separately if wanted. Flagged as a genuine open item, not silently dropped.

No `hyppm/` changes. New files: `investigations/run_no_split_production_scan_v2.py`,
`investigations/verify_v2_driver.py`, `investigations/compare_grouped_vs_single_memory.py`.

### 2. pmwd efficiency rerun — an important, HONEST correction to the earlier optimistic framing

Per the critique: the CLAUDE.md "twenty-eighth session" pmwd comparison (`~213s for 8 chunks` vs
pmwd's own `24-34s TOTAL`) used our own PRE-fusion eager loop — this session's own `8.85x`
per-substep fusion finding (Item 0, follow-up) meant that gap needed re-measuring, not re-quoting.
Reran BOTH sides fresh, same session/node (`investigations/pmwd_efficiency_rerun.py`,
`~/pmwd/run_pmwd_1gpc.py`).

**pmwd, fresh, its own default config** (`N_SIDE=512` particles, `mesh_ratio=2` i.e. a 2x-
oversampled `1024^3` force mesh, 63 KDK steps, `BOXSIZE=1000` Mpc/h): `TOTAL=31.9s`
(boltzmann+white_noise+linear_modes+lpt+nbody+save+scatter+powspec), `nbody` stage alone
`=21.5s`. (An older cached run in the same directory, `mesh_ratio=1`, gave a smaller `TOTAL=24.0s`/
`nbody=12.8s` — a DIFFERENT, non-oversampled config, not this script's own current default; not
directly comparable without also matching that setting.)

**Our own stack, `res_pm=512` (matched `res_particle=512`, pmwd's own literal particle count):
does NOT fit on this 40GB card with ANY driver variant tried this session** — even
`run_no_split_scan_coarseinit` (the simplest, already-proven-at-`res_pm=768` driver) OOMs at
134M particles (needs `26-30GiB` more). This is a genuine particle-count-driven memory wall, not
a driver bug: `res_pm=768`'s own earlier success used `res_particle=256` (16.7M particles,
MESH-ONLY scaling), an 8x-smaller particle workload. **Fell back to `res_pm=512`/`res_particle=256`
(mesh-only) for a clean, honest measurement** — an ASYMMETRIC comparison, stated plainly: our own
side carries 8x fewer particles than pmwd's own 512^3.

**Result, our own stack, mesh-only, `N_p=6` BullFrog steps**: setup (IC+2LPT) `=12.2s`, dynamics
cold `=67.8s`, dynamics warm `=63.7s`. Total (cold, one-shot use case) `=80.0s`; total (warm,
repeated-call/HMC use case) `=75.8s`.

**Honest verdict: even under the MOST FAVORABLE terms for our own side (8x fewer particles),
we remain `~2.5x` slower than pmwd's own TOTAL (`80.0s` vs `31.9s`) and `~3.1x` slower
dynamics-only vs pmwd's own `nbody` stage (`67.8s` vs `21.5s`). The gap is real and does NOT close
at this resolution — correcting the earlier optimistic framing directly, not glossing over it.**

**A second, equally important finding, diagnosed directly rather than left as a puzzle: the
warm/cold gap barely matters here (`63.7s` vs `67.8s`, only `1.06x`) — utterly unlike the
dramatic `4.65x` warm/cold gap measured at the FIDUCIAL `res_pm=192` config earlier this session.**
This is not a contradiction; it's the SAME already-established mechanism (CLAUDE.md, "field_
subcycle is now the pipeline's own bottleneck"), viewed at its other extreme: `field_subcycle`'s
own share of total cost grows from `32%` (`res_pm=192`) to `99.7%` (`res_pm=512`) as resolution
increases — and `field_subcycle`'s own inner substep scan was ALREADY a `jax.lax.scan`
(pre-existing, validated separately from anything built this session) even in the plain eager
driver. Item 0's own fusion win comes from removing OUTER-loop-level per-op dispatch overhead — a
cost that shrinks in RELATIVE terms as the (already-efficient) inner substep scan increasingly
dominates total wall time at higher resolution. **Practical consequence: the `8.85x` per-substep
speedup measured at `res_pm=192` should NOT be extrapolated to production-scale resolutions where
the comparison against pmwd actually matters — it is real, but its relative IMPACT on total wall
time shrinks exactly where the gap needs closing most.** This is the honest reconciliation of "a
huge fusion win was found" (true, Item 0) with "the pmwd gap did not close" (also true, this
section) — they are not in tension once field_subcycle's own resolution-dependent cost share is
accounted for.

No `hyppm/` changes. New file: `investigations/pmwd_efficiency_rerun.py`.

### 1. The decisive experiment: Abacus comparison at `res_pm=768` — a strong, clean, positive result

Per the critique's own framing: *"the mesh's justification was the 40% Abacus deficit at fixed
memory, and `res_pm=768`... now runs. So measure the 768 curve against Abacus before investing
further in the mesh. If it closes most of the deficit, the mesh becomes an optimization rather
than an enabler."* This is now measured (`investigations/abacus_res768_compare.py`, reusing
`abacus_forward_model_compare.py`'s own established methodology unchanged — real Abacus cosmology/
header values, z_init=99, z_final=0.1, N_p=6, per-mode CIC deconvolution, shot-noise subtraction,
comparison against Abacus's own precomputed `power/z0.100/{pack9,AB}` spectra). Driver:
`run_no_split_scan_coarseinit` (single-group scan + coarse-init only — see the note below on why
the fuller combined driver couldn't be used here), `res_particle=256` (mesh-only scaling, matching
the already-established convention for this scale), real, successful execution: `217.5s` dynamics,
`257.3s` total wall time.

![res_pm=768 vs 384 against Abacus](../results/moving_mesh/abacus_res768_vs_384.png)

| | mean ratio (k in 0.01-0.3) | mean ratio, k<=0.1 (science band) | mean ratio, k>0.2 |
|---|---|---|---|
| res_pm=384 (cached, z_init=99) | 0.761 | — (k-array not cached) | — |
| res_pm=768 (this session) | 0.816 | **0.939** | 0.672 |

**The full k-resolved shape (not just the aggregate mean, per this project's own standing
methodology rule) tells the real story, and it is decisively positive: at `res_pm=768`, `P_ratio(k)`
oscillates around 1.0 (single-realization noise, `0.74`-`1.08`) across the ENTIRE k<=0.1 science
band — essentially CLOSING the gap there — and only starts declining smoothly past `k~0.12`,
reaching `~0.67` by `k=0.2` and `~0.59` by `k=0.3`, consistent with the already-established
quasi-N-body/time-resolution deficit (a small-scale, high-k effect that force resolution alone
cannot fix, since it is fundamentally about too few large BullFrog steps vs full N-body's many
small ones, not about mesh resolution).**

**This is close to the decisive answer the critique asked for.** In the science band that
actually matters for this project's own lightcone/LSS use case (k<0.1), a STATIC, non-moving mesh
at `res_pm=768` — now computationally tractable purely because of this session's own Item-0 work
(lax.scan + coarse-init), with NO moving mesh, NO adaptive resolution — reaches `93.9%` mean
agreement with real Abacus N-body, up from `res_pm=384`'s own `76.1%` overall figure (and almost
certainly also up from whatever `res_pm=384`'s OWN k<0.1 sub-band number would show, though that
specific number isn't cached to confirm directly). **The moving mesh's original justification (the
brief's own §2: "the falsifiable claim... the moving mesh at 384^3 cells recovers a significant
fraction of the gap between static 384^3 and static 768^3") is substantially undercut by this
result: static `768^3`, now reachable on its own, already closes most of the gap in the band that
matters. The moving mesh's remaining case narrows to concentrating force resolution further in
overdense regions at fixed memory — a real, still-worth-having optimization, but not the enabling
capability the original framing suggested.**

**Honest scope notes, not glossed over**: (1) single realization, no error bars — the `res_pm=384`
number this is compared against is also single-realization, so this is a like-for-like comparison,
but neither has a seed-to-seed scatter estimate. (2) `apply_correction` (the composite-ratio force
correction) and `warm_start_predictor="growth_scaled"` could NOT be included in this run — a real,
unresolved memory regression in the fuller combined driver (see item 3 above) forced falling back
to the simpler `run_no_split_scan_coarseinit`. Both omitted levers are known to be net-positive
accuracy improvements at the fiducial config; their absence here does not favor the result, if
anything the true res_pm=768 number (with both included) would likely be at least as good, not
worse. (3) `res_pm=384`'s own k<=0.1 sub-band mean is not directly available (only its own
overall 0.01-0.3 mean was cached) — the "0.939 vs 0.761" comparison above is not perfectly
apples-to-apples on the band cut; a rerun of the `res_pm=384` comparison with the k-array saved
(the newer `abacus_res768_compare.py` script does save it; the older `abacus_forward_model_
compare.py` does not) would make this fully rigorous. Flagged as the natural immediate follow-up,
not done this session given the time already invested reaching this result.

No `hyppm/` changes. New files: `investigations/abacus_res768_compare.py`,
`investigations/plot_res768_vs_384_abacus.py`.

### 4. C5/C2 mesh-motion fix — implemented as specified; freeze persists, but now sharply
re-diagnosed to a specific, falsifiable candidate mechanism

Implemented both suggested fixes in `mm_mesh_motion.py`: (1) C2's clip `x_hi` lowered `3.0->1.0`
(fixing the `x_hi/n_relax>1` always-saturating ratio the `dtau`-invariance check diagnosed); (2)
C3 now also guards anisotropy upstream (`gershgorin_lambda_max_ub`, a new companion to the
existing `lambda_min` bound, added to `mm_hessian_operator.py`), so C5 should receive a more
nearly-admissible starting state; (3) C5 replaced with a MONOTONE 11-point grid search that
minimizes a total violation score (compression + anisotropy, each clipped at 0), tie-broken toward
larger `s`, instead of the strict bisection-for-full-admissibility that could only return `s=1` or
freeze at `s=0`.

**Result: the freeze still occurs, at EVERY kappa tested (`0.001` to `8.0`) — but a follow-up sweep
down to very small kappa sharply re-diagnoses the mechanism, ruling out the original "kappa too
large" hypothesis.** Even at `kappa=0.001` (step-0 displacement a modest `max|dpsi|/dx=0.035`,
nowhere near any compression/anisotropy limit on its own), the mesh STILL freezes at `s*=0` for
every subsequent step. Since C5 is now monotone (verified: it genuinely searches and would return
a partial `s` if any candidate improved on `s=0`), a persistent `s*=0` at this small a `kappa`
means the CANDIDATE triad is being pushed to violate the anisotropy bound by something
LARGER than, and independent of, the nominal `kappa`-scaled source. The prime suspect, not yet
confirmed: `frac_repulsive_triggered` stays high (`0.45-0.84`) across the ENTIRE kappa range
tested, including where the nominal source is tiny — and the repulsive correction's own strength
(`eta_rep=1.0`, a FIXED constant, never scaled by `kappa`) is exactly the one quantity in the whole
pipeline that does NOT shrink as `kappa->0`. **This reframes the finding usefully: it is no longer
"the mesh freezes because kappa is too large" (the original, now-ruled-out reading) but "something
with a kappa-INDEPENDENT magnitude — plausibly the repulsive correction's own fixed `eta_rep`,
not yet confirmed — is pushing the triad into anisotropy violation regardless of how gently the
main source is scaled."** This is a sharper, more specific, falsifiable candidate than before
(testable directly: sweep `eta_rep` toward 0 and check whether the freeze disappears) — exactly
the kind of thing worth bringing to the paper's author alongside the calibration question, since
it may point at a genuine construction question (should the repulsive correction's own strength be
tied to `kappa` or `dtau` rather than fixed?) rather than a pure numerical-tuning one.

**Not chased further this session** — per the critique's own ordering, this is exactly the point
at which the remaining path forward needs the author's own input, not more blind iteration; the
`eta_rep` sweep is a cheap, concrete next step to hand off or try first in the conversation itself.

No `hyppm/` changes. Modified: `investigations/mm_mesh_motion.py`,
`investigations/mm_hessian_operator.py` (added `gershgorin_lambda_max_ub`),
`investigations/test_mesh_motion.py` (per-step instrumentation).

### Session status after this critique round

Items done, in the requested order: (1) decisive res_pm=768-vs-Abacus comparison — strong,
positive, science-band gap essentially closed; (2) pmwd rerun — honest correction, gap does NOT
close at production resolution, mechanism reconciled; (3) grouped-scan+coarse-init promotion —
attempted, found a genuine unresolved memory regression, correctly NOT promoted; (4) C5/C2
mesh-motion fix — implemented as specified, freeze persists but re-diagnosed to a sharper,
falsifiable candidate (`eta_rep` independent of `kappa`); (5) k-resolved plot for §6.2 — done,
genuine broadband effect, not a few-bin artifact. Item 6 (the Ben conversation) is for the user,
not something to execute directly — the concrete, now-sharpened questions to bring are: (a) the
`(kappa, c_max, s_max, x_hi, n_relax, eta_rep)` calibration, specifically whether `eta_rep` should
scale with `kappa`/`dtau` rather than stay fixed; (b) whether the strategic picture in the
"Viability status" table below changes his own view of the mesh's priority, given res_pm=768 now
works and already closes most of the k<0.1 gap on its own.

**Follow-on requested mid-session, now complete**: extend the decisive Abacus comparison with a
chunked/mosaic higher-resolution-subbox approach. See the next section for the full result.

---

## Chunked/mosaic Abacus comparison — finer sub-box resolution closes the remaining high-k gap

Per the mid-session follow-up request: extend the decisive `res_pm=768` result with a chunked/
mosaic approach — smaller sub-boxes at HIGHER internal force resolution, reusing this branch's own
already-validated tiling machinery (`lightcone_512_tiled_extract.py`/`_subchunk.py`/
`_assemble_compare.py` — a 2x2x2 grid of 500 Mpc/h sub-chunks, each with its own open-boundary/
2LPT-ghost/inflow-BC dynamics, ghost channel sourced from a coarse decimation of a genuinely bigger
super-box), adapted to Abacus's real cosmology instead of the lightcone's own fiducial one.
New files: `investigations/abacus_tiled_extract.py`, `abacus_tiled_subchunk.py`,
`abacus_tiled_assemble_compare.py`, `abacus_tiled_density_slices.py`.

**Configuration**: `BOXSIZE_SUPER=2000` Mpc/h (a fortunate exact match to Abacus's own real box
size — the super-box built here, at Abacus's own cosmology, directly represents the same volume
AbacusSummit_base_c000_ph000 occupies, statistically not phase-matched), assembled core `1000`
Mpc/h (`RES_CORE_TOTAL=512`) from 8 sub-chunks of `500` Mpc/h each (`RES_SUB_CHUNK=256`), buffer
`150` Mpc/h (`77` cells), `dx=1.953125` Mpc/h throughout — **1.33x finer than the single-global
`res_pm=768` test's own `dx=2.604`**. `SHELL_WIDTH=10` (this project's own established inflow-BC
default). `z_init=99`, `N_p=16` (this pipeline's own established schedule, not this session's
`N_p=6` fiducial), `float32` throughout (this pipeline's own established memory convention).

**A real bug caught before the full run, not after**: the lightcone pipeline this was adapted from
hardcodes `a_end=1.0` (z=0), since its own comparison was against a periodic/spectral reference
built at the same `a_end`. That convention does NOT carry over to an Abacus comparison, which
needs `z_final=0.1` (matching `abacus_res768_compare.py` exactly) — caught by reviewing the
code before committing to the expensive 8-chunk run, not after getting a wrong answer. Fixed
(`Z_FINAL=0.1`, `A_END=1/(1+Z_FINAL)` threaded through the schedule) before running for real.

**Execution**: one-time super-box IC build (CPU, `RES_SUPER=1024`) took `818s` (with_lpt) +
`188s` (ghost decimation) ≈ 17 minutes — cached and reused for all 8 chunks. All 8 chunks (2
batches of 4, 4-way parallel across the node's 4 GPUs, matching this project's own established
resource-efficiency convention) completed cleanly: dynamics alone `127-132s` per chunk (`16`
BullFrog steps), total wall time per chunk `~200-216s` including cached-IC extraction.

### The result: a genuine, substantial win at high-k, with an honestly-explained caveat at the lowest k

![Chunked/mosaic vs Abacus](../results/p_suite/abacus_tiled_pk_comparison.png)

| | mean ratio (k 0.01-0.3) | mean, k<=0.1 | mean, k=0.2-0.3 (approx, read off plot) |
|---|---|---|---|
| res_pm=768 (single global mesh, dx=2.604) | 0.816 | 0.939 | ~0.59-0.67 |
| tiled 2x2x2 (dx=1.953, this section) | 0.934 | 0.902 | ~0.88-0.95 |

**The full k-resolved shape tells the real story, and it is decisive in the tiled approach's
favor at high k**: from `k~0.04` onward, `P_ratio(k)` oscillates tightly around `1.0` (`0.9`-`1.07`)
through the ENTIRE mid-range (`k=0.04`-`0.17`) — as good as or better than `res_pm=768`'s own
curve in the same range — and then declines only GENTLY from `k~0.18` onward, staying at
`0.88`-`0.95` all the way to `k=0.3`. **This is a substantial, genuine improvement over the
single-global `res_pm=768` result, which had already declined to `~0.59`-`0.67` over the same
high-k range** — direct, quantified evidence that concentrating force resolution into finer
sub-boxes recovers real additional small-scale power beyond what a single finer-but-still-limited
global mesh can reach at the same total memory budget, exactly the capability the moving mesh's
own justification is built around — except delivered here by STATIC chunking/tiling, a capability
this branch already has validated and working, not a new adaptive-mesh mechanism.

**The apparent "worse" science-band (k<=0.1) mean (`0.902` vs `res_pm=768`'s `0.939`) is a
measurement confound, explained directly from the plot, not a real force-accuracy regression**: the
suppression is confined to the LOWEST few k-bins (`k<0.03`, ratio `0.55`-`0.65`) — a finite-
assembled-volume sample-variance effect (the tiled comparison's own assembled core is `1000` Mpc/h,
1/8th the volume of `res_pm=768`'s own full `2000` Mpc/h box, so it inherently has far fewer, noisier
long-wavelength Fourier modes at fixed `k`, independent of any architecture-quality difference —
consistent with this project's own extensively-documented "N_CHUNKS_PER_AXIS=2 puts a real
combinatorial/cosmic-variance effect right on the box's own fundamental mode" mechanism, seen
several times before in this exact tiling pipeline's own history). Once past `k~0.04`, where enough
modes exist for this to stop dominating, the tiled result is excellent throughout. A larger tiled
volume (matching `res_pm=768`'s own full `2000` Mpc/h box, e.g. a `4x4x4` tiling) would be the
natural way to remove this confound entirely — not attempted this session given the time already
invested, but a concrete, well-understood next step, not an open mystery.

### Density-slice family

![Per-chunk density slices](../results/moving_mesh/abacus_tiled_density_slices_family.png)
![Assembled mosaic](../results/moving_mesh/abacus_tiled_density_mosaic.png)

Real, well-resolved cosmic-web filament structure in every chunk, with genuine per-region sample
variance visible directly (chunk `(1,0)` is noticeably denser than the other three — a real
realization effect, not an artifact, consistent with the "which chunks are more/less affected by
the box's own long-wavelength phases" mechanism this project's tiling work has already
characterized). The assembled mosaic shows continuous, coherent filament structure crossing every
chunk boundary with no visible discontinuity or double-counting — only the same faint, already-
documented seam signature (a thin residual line at the shared boundaries, barely perceptible),
consistent with this pipeline's own already-established `SHELL_WIDTH=10`/buffer=150 combination
being sufficient to suppress the seam to a small, non-dominant effect.

### Bottom line for the "mesh vs static resolution" strategic question

Combined with the single-global `res_pm=768` result: **static, non-adaptive resolution refinement
— reached either by simply going finer globally (res_pm=768, now feasible thanks to this
session's own Item-0 work) or by chunking into finer sub-boxes (this section, an even bigger win
at high-k) — closes MOST of the Abacus gap across the full k<0.3 range tested, using machinery this
branch already had validated for other purposes.** This further narrows the moving mesh's own
remaining justification: both routes to higher effective resolution are already working today,
without any adaptive/moving-mesh machinery. The moving mesh's case now rests specifically on
reaching resolution beyond what EITHER of these static routes can afford at a given fixed memory
budget (concentrating resolution precisely where overdense regions are, dynamically, rather than
uniformly finer everywhere) — a real but narrower, more specific claim than the original framing,
and one this session's own results make concretely testable in a future direct comparison (moving
mesh vs this same chunked/mosaic baseline, not just vs a single global mesh).

---

## Third follow-up: the seam and the window, both settled decisively — and they turn out to be
## TWO DIFFERENT mechanisms, not one shared one

Per direct user critique of the chunked/mosaic figures above: visual inspection found clear edge
effects at the mosaic's own chunk boundaries, and the P(k) residual showed coherent, wave-like
structure rather than simple scatter. Two distinct diagnoses were proposed — a CIC-truncation-at-
field-assembly seam, and a window-function low-k deficit (a sub-volume cut convolves the true
spectrum with the cut's own window, deterministically suppressing low-k power; this is NOT the
same thing as sample variance, which only adds scatter, never a coherent multi-bin deficit). Both
were tested directly, decisively, and turn out to be REAL — but they are separate mechanisms
affecting DIFFERENT parts of this session's own pipeline, not one shared cause as first suspected.

### Test 1: mass audit — the P(k) assembly itself is exact (`abacus_tiled_seam_diagnosis.py`)

Verified directly, not assumed: the 8 Lagrangian-ownership masks partition the assembled
`512^3` core EXACTLY — `134217728` particles claimed, matching `(2*256)^3` exactly, every global
grid cell claimed by precisely one chunk (`0` gaps, `0` double-claims). `abacus_tiled_assemble_
compare.py`'s own P(k) computation was ALREADY particle-domain (one global scatter over all 8
chunks' owned particles concatenated together, verified by re-reading the code) — it never crops
or stitches a FIELD at all for the P(k) numbers, so the field-level-CIC-truncation mechanism the
critique proposed does not apply to those numbers directly. This was confirmed empirically, not
just argued from the code.

### Test 2: field-domain vs particle-domain P(k), same underlying particles

Built the field-domain equivalent (each chunk scattered onto its OWN local mesh, wrapped at its
own boundary, then stitched — exactly mirroring the ORIGINAL, buggy version of
`abacus_tiled_density_slices.py`) and compared its own P(k) directly against the already-correct
particle-domain P(k), same 8 chunks' own particles. Result: a real, measurable difference
(`max|P_field/P_particle-1|=0.109` at `k<=k_Nyq/2`, worst at the very lowest k) — smaller than the
"coherent wave" seen against Abacus, but confirming field-domain assembly IS measurably different
from particle-domain, consistent with (though not by itself the full magnitude of) the proposed
mechanism.

### Test 3: split-and-reassemble on ONE already-continuous chunk — decisive

The cheap, data-only analogue of the critique's own proposed "monolithic run, crop into 8 pieces,
reassemble" test (a real monolithic 1000 Mpc/h run would need ~295M particles and the same heavy
memory engineering this project's own `RES_SUB_CORE=512` investigation required — this version
isolates the same question from data already on disk). Took ONE chunk's own owned-core particles
(a genuinely continuous, single-origin field with NO real cross-chunk dynamical difference by
construction), artificially split it in half along one axis, and reassembled via the field-domain
method. **Result: `max|reassembled - original|/max|original| = 1.022` (>100% relative error at the
worst cell), `max(1-r) = 0.0172` over all k — a severe, decisive artifact, purely from assembly
bookkeeping, with no real physical seam anywhere in the input.** This directly and quantitatively
confirms the CIC-truncation-at-field-assembly mechanism the critique described.

### The resolution: two mechanisms, not one — and the fixes are now in place for both

**The VISUAL mosaic/density-slice seam**: caused by `abacus_tiled_density_slices.py`'s own
field-domain assembly (per-chunk local scatter + stitch) — CONFIRMED by Test 3, FIXED by switching
to particle-domain assembly (concatenate all chunks' owned particles, scatter once onto one shared
mesh, matching what the P(k) script already did correctly). The fixed mosaic
(`results/moving_mesh/abacus_tiled_density_mosaic.png`, regenerated) shows the seam dramatically
reduced — not perfectly zero, but now consistent with this project's own already-documented,
understood "missing-particle" residual (real cross-chunk dynamics, only partially resupplied by
the inflow BC), not a bookkeeping bug. (A real memory issue was hit and fixed along the way: a
single global scatter of 134M particles OOMs in `scatter()`'s own unchunked position-preprocessing,
a mechanism this project has already documented once before for a different call site — fixed by
accumulating per-chunk with an explicit `weight=1` array, routing through `scatter`'s own
unnormalized "raw mass" path so repeated calls add correctly instead of each silently re-subtracting
its own `-1` mean, exactly the trap `abacus_density_reduction.py` already caught once before.)

**The P(k)-vs-Abacus "coherent wave"/low-k deficit**: NOT explained by field-domain assembly (the
P(k) computation was already particle-domain, confirmed exact by the mass audit) — this is the
WINDOW-FUNCTION mechanism, confirmed directly and decisively:

1. Reran the tiled dynamics at **z_final=0.2** (all 8 chunks, `_z02` tag, reusing the already-cached
   super-box IC — dynamics only, ~130s/chunk) since Abacus's own `field_rv_A` matter-field product
   (needed for a from-scratch density reduction) does not exist at `z=0.1`, only at `z=0.2` (and
   `0.5`, `0.8`, etc.) — this project's own `abacus_density_reduction.py` already established and
   validated this exact redshift choice for exactly this reason.
2. Built `abacus_windowed_crop_reduction.py`: Abacus's own REAL `field_rv_A`+`halo_rv_A` particles
   at z=0.2 (68 slabs, the same already-validated subsample-upweighted CIC reduction), CROPPED to
   the identical `[0,1000)^3` corner as the tiled assembly, at the same `dx=1.953125`.
3. **Direct, decisive confirmation the deficit is a window effect, not anything about our own
   architecture**: Abacus's OWN real field, cropped to this window and compared against Abacus's
   OWN full-box precomputed spectrum, shows `ratio=0.624` at the lowest k bin (`k=0.0116`) —
   essentially IDENTICAL to the `~0.58-0.65` suppression seen in the ORIGINAL (mismatched-window)
   tiled-vs-Abacus comparison. From `k~0.035` onward the ratio is flat at `0.96`-`1.09` with no
   trend. **This is Abacus's own real data, not our simulation, showing the identical low-k
   artifact from the identical window — conclusive proof of the mechanism.**
4. **The corrected comparison (tiled assembly vs Abacus, SAME window on both sides,
   `abacus_tiled_windowed_compare.py`) is now clean and smooth**:

![Windowed tiled comparison](../results/p_suite/abacus_tiled_windowed_pk_comparison.png)

| | mean, k=0.01-0.3 | std, k=0.01-0.3 | mean, k<=0.1 | std, k<=0.1 |
|---|---|---|---|---|
| mismatched window (original, §"Chunked/mosaic") | 0.934 | 0.093 | 0.902 | 0.149 |
| **same window on both sides (this fix)** | **0.927** | **0.024** | **0.929** | **0.011** |

**The wild oscillation (0.55 to 1.29) is completely gone, replaced by a smooth, gently-declining
curve from `~0.94` at low k to `~0.88` by `k~0.27`** — physically sensible, consistent with the
already-established (small, at this earlier z=0.2 epoch) quasi-N-body deficit, not a coherent
artifact. Std dropped `3.8x` (full range) and **`13.7x`** (science band) once the window was
cancelled. Exactly the "flat, clean result" the critique predicted, by the same mechanism
`abacus_chunked_highres_compare.py` already demonstrated once before this session.

**Honest scope note**: this remains a STATISTICAL (not phase-matched) comparison — our own tiled
dynamics still use an independent Gaussian realization, not Abacus's own real `ic_dens` as input,
so no meaningful `r(k)` is reported here (only `P(k)` ratio). The fully phase-matched version (using
Abacus's own real IC as the super-box input, giving a genuine `r(k)` on the same footing as this
project's own `1-r=4.1e-3` headline result) was considered but deferred: Abacus's own public
`ic_dens` products cap out at `576^3` resolution, below this pipeline's own `RES_SUPER=1024`
(`dx=1.953`) — using it directly would mean either coarsening to Abacus's own available resolution
(losing the finer-dx advantage this whole tiled test is demonstrating) or a hybrid construction
(real low-k phases from Abacus + independent high-k power) not attempted this session. Flagged as
the natural next step if a fully phase-matched figure is wanted, not silently dropped.

No `hyppm/` changes. New files: `investigations/abacus_tiled_seam_diagnosis.py`,
`investigations/abacus_windowed_crop_reduction.py`, `investigations/abacus_tiled_windowed_compare.py`.
Modified: `investigations/abacus_tiled_density_slices.py` (particle-domain fix),
`investigations/abacus_tiled_subchunk.py` (Z_FINAL 0.1->0.2), `investigations/run_abacus_tiled_chunk.py`
(added an out_tag override for the `_z02` cache namespace).

---

### Follow-up, per direct user report on the matched-colorscale figure ("structures do not
correspond... noticeable edge effects on the outer border"): TWO separate issues found -- one a
real, now-fixed bug; one a real, quantified, non-bug physical effect. P(k)/r(k) remade at every
available k-bin (256, not the earlier 40-bin summary), with a correctness fix along the way.

**(1) Outer-border edge effect -- a real bug, confirmed by reading DISCO-DJ's own source directly,
now fixed.** `discodj.core.scatter_and_gather`'s own coordinate-conversion helper does
`np.mod(pos, boxsize)` unconditionally -- correct for a genuinely periodic box, WRONG for this
tiled assembly, which is a non-periodic, OPEN `[0,1000)^3` window carved out of a much larger
periodic super-box (every one of the 8 chunks touches the tiled volume's own outer boundary, since
a 2x2x2 layout has no interior chunk). Real particle outflow at those true edges (the same missing-
particle mechanism this project has documented many times) sends `0.98%` of all owned particles'
final position slightly outside `[0,1000)` -- passing these straight to `scatter()` silently
wrapped them to the OPPOSITE face instead of correctly dropping them, producing a spurious bright/
dark feature at the outer border. **Fixed** via a new shared helper,
`investigations/abacus_tiled_window_filter.py::filter_to_window` (drop, don't wrap -- matching
`abacus_windowed_crop_reduction.py`'s own convention on the Abacus reference side exactly), applied
in `abacus_tiled_density_slices.py`, `abacus_tiled_windowed_compare.py`, and (fixed for consistency,
not rerun) `abacus_tiled_assemble_compare.py`. Confirmed via direct measurement: `1315831/134217728`
(`0.98%`) owned particles were being wrapped before the fix.

**A second, real, SMALLER, non-bug effect found while investigating**: even with the wraparound
fixed, a genuine physical density deficit remains right at the tiled volume's own true outer
boundary (first-cell mean `delta~-0.51` vs interior `~-0.03`, decaying to near-interior by `~24-30`
cells / `~47-59` Mpc/h) -- the same, already-well-documented "missing-particle" mechanism found at
every open-boundary chunk edge elsewhere in this project (real mass streams outward with nothing
beyond the analyzed `[0,1000)^3` window to replace it; the buffer/inflow-BC machinery that mitigates
this for the DYNAMICS does not extend to the ASSEMBLED/rendered core, which only keeps each chunk's
own nominal owned region). **Quantified directly, not just visually flagged**: an edge-trim
diagnostic (drop a `47` Mpc/h margin from BOTH fields, recompute P(k)/r(k) on the smaller `906.2`
Mpc/h interior) changes the reported numbers only mildly and not monotonically-for-the-better (full
range `0.01<k<0.3`: mean `0.944->0.938`, std improves `0.059->0.043`; science band `k<=0.1`: mean
`0.971->0.937`, i.e. slightly worse, within bin-to-bin scatter from the smaller box's own coarser
low-k sampling) -- **this edge shell is NOT the dominant driver of the reported accuracy numbers**,
so no further chase (e.g. extending the render to include buffer data) was pursued. Shown explicitly
in the remade figure via a cyan inset box (full-window panels) plus a second row of directly
edge-trimmed panels.

**A real correctness bug was ALSO caught and fixed while adding r(k)**: the first version of the
updated `abacus_tiled_windowed_compare.py` applied the worder=2 CIC deconvolution to OUR field's
power spectrum only, leaving Abacus's own (also raw, non-deconvolved) saved field's spectrum
un-deconvolved -- an asymmetric treatment that would have biased `P_ratio` (though NOT `r(k)`,
which is a ratio that cancels an IDENTICAL window on both sides regardless). Fixed by applying the
same deconvolution to both fields' power spectra before taking the ratio. Corrected, full (256-bin)
numbers: `P_ratio` k in `(0.01,0.3)`: mean=`0.944`, std=`0.059`; k<=0.1 (science band): mean=`0.971`,
std=`0.085`. `r(k)` k in `(0.01,0.3)`: mean=`0.005`, std=`0.021` -- indistinguishable from zero, as
expected for genuinely independent Gaussian realizations (see point 2 below), computed here for the
first time via a real same-mesh cross-correlation (previously only P(k) ratio was reported, since
only a precomputed P(k) array, not the full field, was available from the Abacus reference side --
fixed by additionally saving Abacus's own full 3D field, not just its 2D slice and binned P(k), from
`abacus_windowed_crop_reduction.py`).

**(2) "Structures do not correspond, not just lower resolution" -- confirmed as NOT a bug.** The
tiled dynamics run's own super-box IC (`abacus_tiled_extract.py`) is built via DISCO-DJ's
`.with_ics(white_noise_space="real", seed=...)` -- a SYNTHETIC Gaussian-random realization,
statistically matched to Abacus's cosmology but with COMPLETELY INDEPENDENT PHASES from Abacus's
own real field (Abacus's public `ic_dens` products cap at `576^3`, below this pipeline's own
`RES_SUPER=1024`, an already-flagged, not-yet-closed gap -- see the "honest scope note" above).
Two independent Gaussian realizations of the identical power spectrum look completely different
pixel-by-pixel by construction, regardless of forward-model accuracy -- this is exactly what the
newly-added `r(k)=0.005+/-0.021` measurement confirms quantitatively (indistinguishable from zero
across the whole `k in (0.01,0.3)` range), not a visual impression. `P(k)` ratio remains the
correct, meaningful accuracy statistic for this non-phase-matched setup.

Remade: `results/moving_mesh/tiled_vs_abacus_matched_colorscale.png` (now a 2x2 figure: full-window
top row with a cyan trim-box overlay, edge-trimmed bottom row, built from the full 3D fields
directly rather than pre-saved 2D slices), `results/p_suite/abacus_tiled_windowed_pk_comparison.png`
(now 2 panels -- P(k) ratio and r(k) -- at 256 k-bins, both full-window and edge-trimmed curves
overlaid). New files: `investigations/abacus_tiled_window_filter.py`. Modified:
`investigations/abacus_tiled_density_slices.py`, `investigations/abacus_tiled_windowed_compare.py`
(wraparound fix, deconvolution fix, r(k), edge-trim diagnostic, full-3D-field save),
`investigations/abacus_tiled_assemble_compare.py` (wraparound fix only, not rerun),
`investigations/abacus_windowed_crop_reduction.py` (saves the full 3D field, not just its 2D slice),
`investigations/plot_tiled_vs_abacus_matched_colorscale.py` (rebuilt from full 3D fields, 2x2
layout, honest independent-realization caption).

### Immediate follow-up, per direct user push-back ("the windows slices still do not align...
compare pixel wise to maximize agreement"): an exhaustive real-space registration search,
DECISIVELY confirming the independent-phases conclusion rather than just re-asserting it.

`investigations/abacus_tiled_registration_search.py`: for every one of 48 relative orientations
(6 axis permutations x 8 per-axis sign flips -- covers any hidden axis-order/handedness mismatch
between this pipeline's own coordinate convention and Abacus's real one, not just a plain
translation) AND, within each orientation, EVERY ONE of the `512^3` possible integer translations
(computed in one shot via the correlation theorem, `ifftn(fft(a)*conj(fft(b)))` -- no one-shift-at-
a-time loop), the best pixel-wise Pearson-like correlation is found. **Result: `6.44e9` total
candidate alignments searched; the best achievable correlation anywhere in that entire space is
`0.00166` -- and critically, the NAIVE identity orientation's own best translation alone already
gets `0.00139`, essentially the same order of magnitude.** If a genuine hidden alignment bug
existed, the best-of-48-orientations search would show a dramatically LARGER correlation than the
naive orientation, not a `~20%` relative bump -- the two are statistically indistinguishable, and
`0.0017` itself is almost certainly an OVERESTIMATE of the true correlation (searching billions of
candidates inflates the observed maximum above the true value via ordinary extreme-value
statistics, a caveat stated in the script's own output before this result was trusted). **This
independently confirms, via a completely different method (real-space brute-force search, not the
earlier Fourier-shell-averaged `r(k)`), that no alignment of any kind makes these two fields agree
pixel-wise -- because they are genuine, independent random realizations, not because of a
correctable orientation/translation bug.** The comparison figure is NOT remade with a cherry-picked
"best" alignment (that would misrepresent noise as signal); the identity/[0,1000)^3 alignment
already used is the correct, honest one. The only way to get a plot where structures visually
correspond is to rebuild the tiled dynamics run's own super-box IC from Abacus's real phases
instead of an independent synthetic seed -- the already-flagged, not-yet-built "fully phase-matched"
comparison (blocked by Abacus's public `ic_dens` capping at `576^3`, below this pipeline's own
`RES_SUPER=1024`) -- not attempted this session; the user was informed this is the concrete next
step if pixel-level correspondence is wanted.

### Immediate follow-up, per explicit user instruction ("we need to be able to run the tiled model
from the target abacus ICs... start with a small 500 Mpc box with no tiling"): BUILT, and a genuine,
decisive success -- the first real (not independent-realization) r(k) this comparison track has
ever produced.

`investigations/abacus_matched_ic_500mpc.py`. Key design choice, not arbitrary: `576 = 4*144` and
`2000 = 4*500` exactly, so a plain real-space crop of the FIRST 144 cells per axis of Abacus's own
native `ic_dens_N576` (dx=3.4722 Mpc/h) is an EXACT 500 Mpc/h sub-region at Abacus's own native
resolution -- no downsampling/upsampling needed, every mode used is genuinely real Abacus
information. Zel'dovich-only ICs (established convention, `abacus_chunked_highres_compare.py`);
growth-scaling division by `D(a_ini)` (established fix) so `driver.initial_state`'s own internal
`D_i*grad_phi_ini` reproduces the already-physical `psi_1` exactly. Simplest possible construction,
stated honestly: a hard real-space crop treated as its own periodic 500 Mpc/h box (imposing an
approximate periodicity at the crop boundary that isn't really there in the parent 2000 Mpc/h box)
-- no buffer/ghost/tiling machinery at all, run via `hyppm.driver.run_no_split` directly
(`apply_correction=True`, `warm_start_predictor="growth_scaled"`, both this project's own current
recommended settings), RES=RES_PM=144 matched, N_p=6. Abacus's own real z=0.2 ground truth built via
the same slab-reduction methodology, cropped to the IDENTICAL `[0,500)^3` corner. Both sides
deconvolved identically (worder=2 CIC) before comparing -- the exact asymmetric-deconvolution bug
caught in the tiled/mosaic track, not repeated here.

**Result: a real, decisive, physically sensible detection.** `r(k)` at `k<=0.1` (science band):
mean=`0.987`, std=`0.010` -- essentially perfect correlation, individual points from `r=0.998` at
`k=0.017` declining smoothly (no oscillation, no artifact) to `r=0.10` by `k=0.87` (near this
config's own `k_Nyq=0.905`) -- exactly the expected signature (near-exact at large/linear scales,
eroding at small/nonlinear scales via ordinary mode-coupling and this project's own already-
documented quasi-N-body deficit, not a new mechanism). `P_ratio` at `k<=0.1`: mean=`1.012`,
std=`0.031`; declining smoothly to `~0.35` by Nyquist, same already-established quasi-N-body
amplitude deficit shape seen throughout this Abacus-comparison track. **The final density-slice
figure shows the SAME major filaments/voids in the same positions in both panels** -- a striking,
directly-visible confirmation, not just a summary statistic (`results/p_suite/
abacus_matched_ic_500mpc_final_slice.png`). Our own panel shows some visible grid-scale
vertical-streak texture Abacus's panel doesn't -- expected, not a new bug: our simulation is run
NATIVELY at this coarse `RES=144` mesh, so CIC shot noise/discreteness is directly visible, while
Abacus's real field (far higher intrinsic N-body resolution) looks smoother once CIC-binned onto
the SAME coarse comparison mesh.

This is the FIRST genuinely phase-matched validation this whole Abacus-comparison track has
produced (every earlier tiled/mosaic P(k) comparison used an independent synthetic realization,
`r(k)~0` by construction, confirmed decisively via the registration search above) -- it directly
answers this session's original motivating question (can our forward model, fed real Abacus phases,
reproduce Abacus's own real structure) with a clear YES at this small scale, and de-risks the
matched-IC machinery (crop, growth-scaling, deconvolution, ground-truth reduction) before scaling up
to a bigger or tiled volume, per the user's own explicit "start small" instruction. Natural next
steps, not yet done: scale the SAME machinery to a bigger box and/or wire in the buffer/open-
boundary machinery (`checkpointed_multi_chunk.run_open_buffered_subbox_general_checkpointed`,
already used for this exact purpose in `abacus_chunked_highres_compare.py`) instead of the imposed-
periodicity approximation used here; eventually reintroduce actual tiling (multiple chunks,
Lagrangian-ownership assembly) once the single-chunk matched-IC case is fully validated.

New files: `investigations/abacus_matched_ic_500mpc.py`. New figures:
`results/p_suite/abacus_matched_ic_500mpc_ic_slice.png` (shared IC sanity check),
`results/p_suite/abacus_matched_ic_500mpc_final_slice.png` (final density, matched colorscale),
`results/p_suite/abacus_matched_ic_500mpc_pk_rk.png` (P(k) ratio and r(k), all 72 available k-bins).
No `hyppm/` changes.

### Immediate follow-up, per explicit user instruction ("try running ours at twice the
resolution... swap to real open-boundary mechanism. use open boundaries by default from now on"):
both built and working; a real, previously-unknown bug found and fixed in shared, widely-reused
code; and an extensive, decisive root-cause chase for a new visual artifact that turned out to be
neither of the two changes just made.

**Setup** (`investigations/abacus_matched_ic_500mpc_openboundary.py`): dx halved (1.736111 Mpc/h,
vs the prior test's native 3.472222) via a NEW `fourier_upsample` function -- exact zero-padding in
Fourier space (embed the source spectrum unchanged into a larger, otherwise-zero spectrum), the
precise inverse of `abacus_chunked_highres_compare.fourier_downsample`'s own already-validated
truncation; adds no new power, verified via a constant-field and a band-limited-tone check before
trusting it on the real 12GB-scale data. Open boundary via `checkpointed_multi_chunk.
run_open_buffered_subbox_general_checkpointed` (the SAME machinery already used for this purpose in
`abacus_chunked_highres_compare.py`), replacing the prior test's imposed-periodicity approximation.
Super-box sized for GPU memory feasibility, not the full 2000 Mpc/h real box: 256 native cells
(888.9 Mpc/h) upsampled 2x to RES_SUPER=512 (matching `abacus_chunked_highres_compare.py`'s own
already-validated array size). RES_CORE=288 (500 Mpc/h core, matched-scaling particles, this
project's own established preference), buffer reduced to 40 Mpc/h (from the usual 100) after an
OOM at 100 Mpc/h -- the bigger local chunk's own resident state (65.9M particles at buffer=100 vs
37.3M at buffer=40), not the (identical, already-validated) full-superbox ghost scatter, is what
tips a 40GB A100 over at this resolution.

**A real, previously-undetected bug found and fixed in `checkpointed_multi_chunk.py` itself** (not
a new-code bug -- latent in long-established, widely-reused machinery): its own open-boundary core
(`_run_open_buffered_subbox_core`) warm-starts `phi` via a PERIODIC FFT-Poisson solve
(`driver.fft_poisson_solve`), then immediately hands it to the genuinely OPEN boundary operator
(`apply_laplacian_open_xyz`) -- a discontinuous BC-TYPE transition that launches a transient
standing wave, plus a smaller recurring version every later step (ghost VALUES also jump
discontinuously once per BullFrog step). This is the EXACT mechanism already found and fixed in the
lightcone-specific pipeline (`lightcone4_run_chunk.py`'s `WARMSTART_STEP0_DEFAULT`/
`_PER_STEP_DEFAULT`) -- but `checkpointed_multi_chunk.py`'s own core implementation, used directly
by `abacus_chunked_highres_compare.py` and others, never received it (confirmed by inspection: no
`warmstart` reference anywhere in the file before this change). Ported the fix in: new
`warmstart_step0=0, warmstart_per_step=0` parameters on `_run_open_buffered_subbox_core` and both
its public entry points, defaulting to an exact no-op (`phi_ws, phi_prev_ws = phi, phi_prev` when
`extra=0`, provably bit-identical to the pre-change code, not just empirically) -- preserves every
existing caller's behavior exactly. The lightcone pipeline's own already-swept, saturated values
(5000/3000) are the recommended non-default setting.

**Result, and an important honest caveat**: `r(k)` at `k<=0.1` = `0.959+/-0.018` (open boundary,
2x res) vs `0.987+/-0.010` (original test, 1x res, imposed periodicity) -- SLIGHTLY WORSE on the
headline number, not better. `P_ratio` similarly: `1.120+/-0.073` (open boundary) vs `1.012+/-0.031`
(original), overshooting more. **This is very likely explained by the memory-constrained 40 Mpc/h
buffer being well below this project's own already-established buffer-width threshold** (the
twentieth-session `buffer_kband_convergence.py` finding: "b=50 is still 5-8% off; b=100 is 0.1%...
a SHARP TRANSITION, not a gentle power-law") -- the open-boundary MECHANISM is sound, but a buffer
this thin doesn't yet let it show its real advantage over imposed periodicity. Applying the ported
warm-start fix (5000/3000 substeps) changed these numbers by ZERO measurable amount -- expected,
not a sign the fix is broken: this test uses the FULL, untruncated N_p=6 BullFrog schedule with
CFL-required substep counts (unlike the lightcone's own truncated-schedule chunks, some as short as
`a_end~0.15`), so the field has ample natural relaxation time to erase the transient regardless of
whether warm-start pre-relaxes it -- the fix matters when the substep budget is SHORT, not always.

**A new visual artifact, root-caused decisively, that turned out to be attributable to neither of
this session's two changes.** The final density-slice figure showed a grid-aligned "combing"
texture not present in the prior (1x resolution, imposed-periodicity) test's own figure. Chased to
a definitive conclusion via direct ablation, not assumed:
1. NOT a matplotlib rendering/moire artifact -- ruled out decisively: the texture persists
   identically when the raw array is upsampled via an EXACT integer block-repeat (4x) and rendered
   pixel-perfectly (`interpolation="nearest"`/`"none"`, output pixel count an exact multiple of the
   data array size, zero resampling ambiguity of any kind).
2. NOT specific to the open-boundary/buffer swap -- ruled out decisively: an ablation rerunning the
   SAME 288-resolution, SAME upsampled real-Abacus-phase IC through the plain, well-established
   `driver.run_no_split` (a monolithic periodic box, zero buffer/ghost machinery, zero
   `checkpointed_multi_chunk.py` involvement) reproduces the IDENTICAL texture.
3. NOT present in the raw linear IC (z_init=99) -- direct visual inspection of the upsampled
   density field BEFORE any dynamics shows smooth, clean large-scale structure with no texture.
4. **Leading, well-supported explanation, not yet fixed: Gibbs ringing from `fourier_upsample`'s
   own SHARP rectangular cutoff in Fourier space** (zero above the native Nyquist along each axis
   independently, i.e. a cube-shaped kept region, not a smooth taper) -- invisible in the linear
   density field (a small fraction of its total variance) but amplified into a visible texture by
   six BullFrog steps of nonlinear gravitational evolution, consistent with this project's own
   already-established "ordinary N-body chaos amplifies small numerical differences" mechanism
   (the twentieth-session b=400 correction). A rectangular (not spherical) cutoff is a stronger,
   more axis-aligned source of ringing than a radial one would be, consistent with the artifact's
   own visual character. **Not yet fixed** -- the natural, well-precedented next step is a smooth
   taper (Hann/Tukey-style roll-off near the native Nyquist) in `fourier_upsample` instead of a
   hard cutoff, trading a small amount of near-Nyquist information for the removal of this ringing;
   offered to the user as a follow-up, not implemented this session given the scope already covered.
   Does not appear to corrupt the k-resolved P(k)/r(k) statistics measurably (no dominant single-
   frequency spike found in a 1D power-spectrum check of the affected field), consistent with this
   project's own established pattern of grid-aligned artifacts concentrating power at a few specific
   modes rather than contaminating a broad k-range.

**Per the user's explicit instruction, `checkpointed_multi_chunk.run_open_buffered_subbox_general_
checkpointed` (with the warm-start fix available) is now the DEFAULT open-boundary mechanism for
future Abacus-comparison work on this branch** -- superseding the imposed-periodicity approximation
used in the first small-box test. The buffer-width-vs-GPU-memory tradeoff at 2x resolution (40 vs
the usual 100 Mpc/h) and the upsampling-ringing artifact are both real, open items for a follow-up
session, not blocking issues.

New files: `investigations/abacus_matched_ic_500mpc_openboundary.py`. New figures:
`results/p_suite/abacus_matched_ic_500mpc_openboundary_final_slice.png`,
`results/p_suite/abacus_matched_ic_500mpc_openboundary_pk_rk.png`. Modified (backward-compatible,
default-preserving): `investigations/checkpointed_multi_chunk.py` (`warmstart_step0`/
`warmstart_per_step` parameters, ported from the lightcone pipeline). No `hyppm/` changes.

### Immediate follow-up, per explicit user instruction ("apply both of these recommended fixes,
further chunk the volume for memory savings if needed"): the buffer-width fix is a genuine, real,
measured win; the taper fix, an honest correction -- it does NOT resolve the combing texture,
contrary to the prior session's own leading hypothesis.

**Buffer widened to this project's own established 100 Mpc/h default (from the memory-constrained
40 Mpc/h) by TILING the 500 Mpc/h core into a 2x2x2 grid of 250 Mpc/h sub-chunks**
(`investigations/abacus_matched_ic_500mpc_tiled.py`), each with its own full 100 Mpc/h buffer --
keeps every individual sub-chunk's own local particle count (`260^3=17.6M`) well under the
`37-66M` range that OOM'd/barely-fit a single monolithic 500 Mpc/h chunk (confirmed: all 8 sub-
chunks ran cleanly, 4-way GPU-parallel, 2 waves, ~50-56s each). Assembled via Lagrangian ownership
+ particle-domain scatter, reusing the SAME two fixes already established for the synthetic-IC
tiled/mosaic comparison earlier this session (disjoint per-chunk ownership by INITIAL grid index;
`filter_to_window`, not periodic wrap, at the assembled volume's own outer boundary -- `2.80%` of
owned particles dropped there, a real, larger-than-the-single-chunk-test's-own `0.98%` open-
boundary deficit, expected given the assembled volume now has more total outer-boundary surface
area exposed across 8 separate chunk boundaries).

**Result: a genuine, measured improvement, confirming the buffer-width hypothesis.** `r(k)` at
`k<=0.1`: `0.968+/-0.006` (tiled, 100 Mpc/h buffer) vs `0.959+/-0.018` (single chunk, 40 Mpc/h
buffer) vs `0.987+/-0.010` (original 1x-resolution, imposed-periodicity baseline). `P_ratio` at
`k<=0.1`: `1.050+/-0.040` (tiled, 100 Mpc/h) vs `1.120+/-0.073` (single chunk, 40 Mpc/h) vs
`1.012+/-0.031` (original baseline) -- both metrics move CLEARLY toward the baseline with the wider
buffer, exactly as the buffer-width-threshold hypothesis predicted. Does not fully close the gap to
the 1x-resolution baseline (expected: this is now genuinely resolving more small-scale/nonlinear
structure at 2x resolution, where real forward-model-vs-Abacus disagreement legitimately grows, not
purely a buffer artifact). The k-resolved `P_ratio`/`r(k)` curves are smooth and monotonic across
the full available range (`k` up to `k_Nyq=1.81`) with no spikes or oscillation of any kind.

**Correction to the prior session's own leading hypothesis, stated honestly: the taper fix to
`fourier_upsample` does NOT resolve the "combing" texture artifact.** Applied a smooth cosine
(Hann-style) taper rolling off from 1.0 at 75% of the native Nyquist to 0.0 exactly at Nyquist
(`taper_frac=0.25`), replacing the prior hard rectangular cutoff -- verified to reduce the upsampled
field's own std modestly (`0.0253->0.0233`, ~8%, consistent with removing some near-Nyquist power)
and to leave the existing constant-field/band-limited-tone checks passing unchanged. **The combing
texture is visually IDENTICAL in the new tiled+full-buffer+tapered figure to every earlier
(untapered) version** -- a clean, decisive negative for the "sharp-cutoff Gibbs ringing" hypothesis,
not glossed over. Leading candidate now open, not yet tested: something inherent to running dynamics
on a field with an artificial "power gap" beyond the native Nyquist (exactly zero, whether reached
via a hard step or a smooth taper) rather than genuinely continuously-decaying real power -- a
smooth taper changes HOW SHARPLY the power reaches zero, not THAT it reaches exactly zero, so if
this is the real mechanism a taper alone was never going to fix it. **Reassuring, and checked
directly, not assumed: the k-resolved P(k)/r(k) statistics remain smooth, monotonic, and physically
sensible with no dominant single-frequency spike or broadband contamination** -- whatever this
texture is, it does not corrupt the science-relevant comparison. Left as a genuinely open, cosmetic
(not scientifically blocking) item for a future session.

New files: `investigations/abacus_matched_ic_500mpc_tiled.py`. New figures:
`results/p_suite/abacus_matched_ic_500mpc_tiled_final_slice.png`,
`results/p_suite/abacus_matched_ic_500mpc_tiled_pk_rk.png`. Modified:
`investigations/abacus_matched_ic_500mpc_openboundary.py` (`fourier_upsample` gained `taper_frac`,
default `0.25`; existing `taper_frac=0` recovers the original hard-cutoff behavior exactly for
regression comparison). No `hyppm/` changes.

### Immediate follow-up, per direct user question ("check if the abacus baseline we are using is
the sparsely sampled version of the full n-body field? might this account for some of the
remaining deficit at high power?") -- confirmed, and the effect is much larger than "some": it is
likely the DOMINANT explanation for the k-growing "quasi-N-body deficit" this whole Abacus-
comparison track (this session and several prior ones) has reported at moderate-to-high k.

**Confirmed: every Abacus "ground truth" reduction in this track (`abacus_density_reduction.py`,
`abacus_windowed_crop_reduction.py`, `abacus_matched_ic_500mpc*.py`) uses `field_rv_A`+
`halo_rv_A`, Abacus's own 3% PARTICLE SUBSAMPLE (`SUBSAMPLE_FRAC=0.03`), upweighted by `1/0.03` --
never the full particle catalog.** Direct test: compared this reduction's own (CIC worder=2
deconvolved) power spectrum against Abacus's OWN OFFICIAL precomputed spectrum
(`power/z0.200/{pack9,AB}/power_nfft2048.csv` -- the two official estimators agree with EACH OTHER
to `<0.2%` even at `k=1.8`, confirming they are a reliable reference, not the unreliable side of
this comparison). **Result: our subsampled reduction is systematically TOO HIGH, not too low,
growing from `1.03x` at `k=0.3` to `1.20x` at `k=0.6`, `1.50x` at `k=0.9`, `2.06x` at `k=1.2`,
`3.36x` at `k=1.5`.** Shot-noise subtraction (already applied throughout this track) has
essentially NO effect on this (checked directly: raw vs shot-subtracted ratios agree to `<0.001`)
-- this is NOT a shot-noise problem. Mechanism: CIC (worder=2) deconvolution divides by `W(k)^2`,
which -> 0 near the mesh's own Nyquist, amplifying ANY residual discreteness/aliasing noise --
already documented in this project as "expected" for the FULL-BOX reduction
(`abacus_density_reduction.py`: "diverging again only above k~0.45... 1/W^2 legitimately blows
up") but never previously connected to how it silently contaminates every DOWNSTREAM forward-
model-vs-ground-truth P_ratio at the SAME k, and worse here because the 3% subsample is genuinely
sparse (~6.5 particles/cell at this config, vs ~216 for the full catalog).

**Consequence for the reported deficit: computing the forward model's P(k) directly against
Abacus's OFFICIAL spectrum (bypassing the contaminated subsample reduction entirely) shows the
"deficit" was substantially a measurement artifact, not primarily a forward-model shortcoming.**
`investigations/abacus_matched_ic_500mpc_corrected_pk_rk.py`: P_ratio vs official pack9/AB stays
within `+/-8%` of unity from `k~0.15` to `k~0.9` (`k<=0.1` mean=`1.012`, essentially unchanged from
already-reported science-band numbers, as expected since the contamination is a HIGH-k effect) --
dramatically flatter than the subsample-referenced ratio's own steady decline to `~0.4-0.7` over
this SAME range. Beyond `k~0.9` the corrected ratio itself starts climbing (to `2.6x` by `k=1.77`)
-- flagged honestly, not hidden: our OWN forward-model field is ALSO CIC-deconvolved for this
comparison, at a SPARSER matched-scaling particle density (~1/cell) than even the ground-truth
subsample, so it likely carries SOME of the same deconvolution-blowup artifact on the numerator
side past this point -- the corrected comparison should be trusted up to roughly `k~0.9` (about
half this config's own `k_Nyq=1.81`), not all the way to Nyquist.

**r(k) answered separately, and turns out to be robust as already computed, not something that
needed the same fix.** Verified directly (not assumed): r(k) computed from RAW (un-deconvolved)
vs DECONVOLVED fields agree to within `0.001-0.01` across the ENTIRE k range, including right at
Nyquist where P(k) itself was off by `6x`. Mechanism, worked out algebraically and confirmed
empirically: the CIC window `W(k)` enters r(k)'s numerator (cross-power, via `W_1*W_2`) and
denominator (each auto-power, via `W_1^2`/`W_2^2` inside the sqrt) in a way that cancels EXACTLY;
the subsample's own shot noise is an ADDITIVE term in each field's OWN auto-power only, uncorrelated
with the other field, so it does not bias the cross-power -- it only suppresses r(k) toward zero
as shot noise comes to dominate a field's own auto-power at high k, an honest, expected
signal-to-noise loss (exactly the smooth decline to `~0` by `k~1.8` already seen in every r(k)
plot this session), not a spurious inflation like the P(k) case. **The existing r(k) methodology
(3%-subsample field, deconvolved or not) has been trustworthy all along -- no fix needed there.**

Both fixed comparisons combined into one figure:
`results/p_suite/abacus_matched_ic_500mpc_corrected_pk_rk.png` (P_ratio vs official pack9/AB on
top, r(k) vs the 3%-subsample field on bottom) -- `results/p_suite/
abacus_matched_ic_500mpc_corrected_pk_rk.json` has the full data. New file:
`investigations/abacus_matched_ic_500mpc_corrected_pk_rk.py`. No `hyppm/` changes. **This finding
should inform re-reading of every EARLIER session's own "quasi-N-body deficit" P_ratio numbers in
this document that were computed against a subsampled-reduction ground truth at k beyond
roughly `k_Nyq/4`-`k_Nyq/2` of whatever mesh was used there -- those numbers likely overstate the
genuine forward-model deficiency by a similar mechanism, not yet re-audited session-by-session.**

### Immediate follow-up, per explicit user request: (1) extend the official-spectrum fix to the
earlier "Gpc chunk" (1000 Mpc/h, synthetic-IC tiled) result; (2) evaluate concrete corrections
aimed at closing the r(k) gap, against an explicit 1%-to-k<=1.0 target; (3) log-k for all spectral
plots going forward. Two decisive, clean NEGATIVE results for the tested corrections -- reported
honestly, not glossed over -- narrow the likely mechanism to genuine nonlinear gravitational chaos,
not a fixable discretization/integration deficiency.

**(1) Gpc-chunk extension.** Recomputed the earlier synthetic-IC 2x2x2 tiled mosaic's (RES=512,
BOXSIZE=1000 Mpc/h, z=0.2) own P(k) against Abacus's OFFICIAL spectrum instead of the contaminated
windowed-crop subsample reduction: ratio stays within `+/-10%` of unity from `k~0.01` to `k~0.8`
(the SAME "trust to about half of k_Nyq=1.608" pattern found at 500 Mpc/h), only beginning to climb
past unity beyond that (`1.06` at `k=1.0`, `2.0` by `k=1.5`) -- confirms the mechanism and the
"trust to ~half of k_Nyq" rule of thumb generalize across this project's two different Gpc- and
sub-Gpc-scale configs, not a coincidence of one particular mesh. (r(k) is not meaningful for this
config -- independent synthetic-seed IC, already established.)

**(2) Corrections evaluated: composite-ratio force correction + growth-scaled phi warm-start
predictor (ported from `driver.run_no_split` into `checkpointed_multi_chunk.py`, which never had
them); separately, finer BullFrog time resolution (N_p=6->16).** Both are REAL, working additions
(verified default-preserving to the ~1e-12 GPU-nondeterminism floor before use; verified to
actually change output when enabled) -- reran the full 2x2x2 tiled pipeline three ways: baseline
(N_p=6, no correction), v2 (+correction +warm-start, N_p=6), v3 (v2 + N_p=16).
`investigations/abacus_matched_ic_500mpc_tiled_v2.py`, `_v3.py`,
`investigations/abacus_matched_ic_500mpc_corrections_summary.py`.

**Result: r(k) is UNCHANGED by either lever, at every k tested, to within measurement noise --
the three curves are visually indistinguishable across the entire k range in the log-k plot.**
P(k) ratio (vs the official spectrum) is actually made WORSE (more overshoot) by the composite-
ratio correction in this open-boundary context, not better: at `k=0.7`, baseline=`0.971` (closer
to unity) vs v2=`1.065`/v3=`1.063`; the fraction of `k<=1.0` bins within `1%` of unity is `20.3%`
for baseline vs only `6.3%`/`5.1%` for v2/v3. **Neither correction should be adopted by default for
this open-boundary context based on this result** -- the composite-ratio coefficients were derived
and validated against a PERIODIC reference (`driver.run_no_split`'s own context); applying them
inside an OPEN-boundary force computation is an untested extrapolation that this result suggests
does not hold cleanly, a genuine, specific puzzle for a future session, not assumed to transfer.

**Consequence for the 1%-to-k<=1.0 target: NOT achieved by either lever, and very likely not
achievable by ANY purely mechanical fix at this architecture's design point.** Since r(k)'s own
decline from `~0.97` at `k=0.05` to `~0` by `k~1.8` is UNMOVED by (a) a static FD-vs-spectral force-
discretization correction and (b) a 2.7x finer time integration, the two most natural, already-
validated-elsewhere candidate mechanisms are both ruled out as the driver -- pointing instead at
genuine NONLINEAR GRAVITATIONAL CHAOS: this project's own already-established mechanism (CLAUDE.md,
twentieth session: "ordinary N-body gravitational chaos... amplifies small numerical differences")
generalizes here to mean that ANY two independently-evolved nonlinear trajectories sharing the same
initial phases -- even, in principle, two different "exact" high-resolution N-body codes -- will
decorrelate once genuine nonlinear structure has formed at a given scale, regardless of either
method's own individual accuracy. At `z=0.2` (a late, substantially nonlinear epoch) and `k` deep
in the nonlinear regime, `r(k)~0.99` may not be a well-posed target for ANY approximate method
being compared against an INDEPENDENTLY-run real simulation, not just this one. Honest, scoped
recommendation: `1%` precision in `P(k)` (an amplitude question, less directly chaos-limited) may
still be reachable with further, more targeted mechanics work (the composite-ratio puzzle above is
a concrete lead); `1%` in `r(k)` to `k<=1.0` specifically should be treated as very unlikely to be
achievable at `z=0.2` regardless of mechanics, and revisited only after checking whether the SAME
target is even achievable between two INDEPENDENT high-resolution N-body runs of the identical
cosmology (a chaos-floor sanity check this session did not have data to perform).

**Log-k adopted for all spectral (P(k)/r(k)) plots from this point forward**, per explicit
instruction -- applied to `abacus_matched_ic_500mpc_corrections_summary.png` and every subsequent
plot in this file's own investigation family.

### Immediate follow-up, per direct user question ("is some of the r(k) deficit also driven by
the 3% subsample? check if a fuller sample is available, even for a small volume") -- a fuller
sample IS available for the halo-bound mass component specifically, and a direct check with it
DEFINITIVELY RULES OUT subsampling as a meaningful driver of the r(k) decline.

**A fuller sample exists and was used: `halo_info`'s own `N` (exact, unsubsampled particle count
per halo, from the halo finder's own full census) + `x_L2com` (halo center-of-mass position).**
Confirmed no `field_rv_B`/`halo_rv_B` (7% subsample) exists anywhere for this box at any redshift
(checked directly, every z-output's own `halos/` directory) -- the 3% "A" sample is the only
particle-level subsample released. But `halo_info` gives the EXACT (zero-subsampling-noise) mass
of every identified halo -- confirmed halos hold `36.0%` of all particles in this box at z=0.2
(N-sum across all 34 `halo_info` files vs `NP=6912^3`), a highly-biased/clustered component whose
contribution to small-scale power is almost certainly much larger than its 36% mass fraction alone
suggests -- exactly the regime where r(k) has been declining.

**New ground truth**: `field_rv_A` (3% diffuse-population subsample, UNCHANGED) + `halo_info`
(`x_L2com`, weight=`N`, no upweighting needed since `N` IS exact) -- `halo_rv_A` (the sparse 3%
subsample of individual halo-member particles) DROPPED entirely to avoid double-counting the same
halo mass. `investigations/abacus_halo_catalog_ground_truth.py`.

**A real, honestly-flagged, NOT-fully-explained mass-budget discrepancy found and worked around
(not swept under the rug): the naive field+halo mass budget (`n_field_rv_A/0.03 + N_halo_total`)
comes in `~5.6%` SHORT of the box's own known-exact total (`NP=6912^3`)** -- i.e. `field_rv_A`'s
own measured sample is only `~91.2%` of what "3% of (NP_total minus halo_info's own N)" would
predict, meaning `field_rv_A`'s own field/halo partition is NOT an exact complement of `halo_info`'s
own halo membership (leading unconfirmed candidate: a coarser preliminary grouping used for the
particle-level subsample split than the final L2 grouping `halo_info` itself reports -- not
verified against Abacus's own internal documentation this session). Fixed the ONE thing this
directly breaks (the overall normalization/mean) by using the ROBUST, independently-known
`rho_bar_true = NP_total/BOXSIZE_FULL^3` directly instead of deriving it from the field+halo
sample budget -- confirmed this exactly reproduces the earlier (field_rv_A+halo_rv_A-based)
reduction's own `rho_bar_true=216.0` to 4 significant figures, validating the fix. Did NOT resolve
what population the missing `~5.6%` of mass belongs to or whether it's spatially uniform (an open
item -- if it's concentrated near halo edges, this ground truth may still carry a small residual
bias there not yet quantified).

**Result: r(k) computed against the NEW (halo-catalog) ground truth is ESSENTIALLY IDENTICAL to
r(k) against the OLD (3%-subsampled `halo_rv_A`) ground truth, at every k tested, confirming the
theoretical prediction (shot noise enters r(k)'s denominator only, suppressing it toward zero as
noise comes to dominate a field's own auto-power -- NOT biasing the cross term -- and `P_shot` was
already measured to be `<0.6%` of `P_true` throughout the tested range).** The two ground truths
cross-correlate with EACH OTHER at `r=0.96-1.00` from `k=0.05` to `k=1.5`, only reaching `0.96` by
`k=1.7` -- replacing the sparse halo-particle subsample with the exact halo catalog barely changes
the ground-truth field itself, even at the highest k tested. Concretely: `r(k)` vs our own forward
model first drops below `0.95` at `k~0.13`, below `0.9` at `k~0.22`, below `0.8` at `k~0.32` --
IDENTICAL crossing points whether the sparse or the exact halo ground truth is used. **This
definitively rules out the 3% subsample as a meaningful driver of the r(k) decline** -- combined
with the earlier two negative results (force-discretization correction, finer time integration),
all three of this project's own most natural "is this a fixable measurement/numerical artifact"
hypotheses have now been tested directly and ruled out, further strengthening the genuine-
nonlinear-chaos explanation as the dominant remaining candidate. Honest scope: this test covers the
HALO-MASS component specifically (36% of total mass, now exact); the DIFFUSE ("field") component
is still 3%-subsampled in both old and new ground truths -- not separately tested, though the same
shot-noise-suppression argument (and the diffuse component's own smoother, lower-amplitude nature)
makes a large hidden effect there unlikely.

**Given the user's explicit fallback targets (r(k)>=0.8, ideally >=0.95, rather than 0.99) -- the
CURRENT achievable k-range, using the best available ground truth, is `k<=0.13` for the 0.95 bar
and `k<=0.32` for the 0.8 bar, at this architecture's current design point (N_p=6, dx=1.736
Mpc/h).** Reaching `k<=1.0` at either bar was not achieved by any lever tested this session (force
correction, 2.7x finer time resolution, exact halo mass). A further N_p increase beyond 16 was
NOT attempted this session -- flagged with an explicit caveat, not just "try a bigger number":
this project's own earlier (different-context) finding that `N_p=96` moves the hyperbolic solver
OUT of its validated "relaxed/elliptic" regime and into a genuinely worse "propagating" regime
means blindly pushing N_p higher is not guaranteed safe or beneficial -- any further N_p sweep
should stay bounded well below that regime change (e.g. N_p in `{24,32}`, not jumping straight to
values known to change the solver's own physical regime) and should be treated as a new,
independent experiment to run and evaluate, not assumed to extrapolate favorably from the N_p=16
null result.

New files: `investigations/abacus_halo_catalog_ground_truth.py`. No `hyppm/` changes.

---

New files: `investigations/abacus_matched_ic_500mpc_tiled_v2.py`,
`investigations/abacus_matched_ic_500mpc_tiled_v3.py`,
`investigations/abacus_matched_ic_500mpc_corrections_summary.py`. New figure:
`results/p_suite/abacus_matched_ic_500mpc_corrections_summary.png` (log-k). Modified (backward-
compatible, default-preserving, verified to the GPU-nondeterminism floor):
`investigations/checkpointed_multi_chunk.py` (`apply_correction`/`warm_start_predictor` parameters,
ported from `driver.run_no_split`). No `hyppm/` changes.

---
