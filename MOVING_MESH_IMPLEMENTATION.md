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
