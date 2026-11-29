# The sub-mesh pair force in collapsed regions only ("P3M-in-halos"): design (2026-10-30, not built)

User: "investigate using a kind of TreePM modification to our efficient GPU code to boost the accuracy of the halo collapse in dense
regions ... proper N-body gravity on very small scales only in necessary halos, still using our LPT and PM codes on intermediate and
large scales ... while still keeping our code exceptionally fast and differentiable."

**One-paragraph answer.** Keep the mesh exactly as it is (2LPT start, 12 BullFrog steps, CIC, the convf one-deposit / one-gather step)
and ADD, in the late steps only and for pairs that both sit in collapsing regions, the force the mesh cannot represent: the direct
pair force below ~1.5 cells minus the pair force the mesh already supplies, with a softening of ~0.3 Mpc/h, kicked several times per
BullFrog step. Every piece of this exists in the record, validated on the OLD solver: the measured pair correction `Delta_F(r)` and its
Lagrangian-stencil evaluation (STENCIL_PM: a genuine win at every k band and mesh resolution once `eps_soft = 0.3 dx_mesh`), the collapse
gate (HALO_COLLAPSE arm A3: the top 25% of lattice sites by `s3(q)` recover the whole stencil's gain), and the proof that this
channel supplies information no mesh can (A3 closes 48% of the gap that an exact force converged in time still leaves). What was
never built is the one thing that limited both: a sub-step for the pair force. This document specifies that, the symmetric gate that
keeps momentum exact without pair bookkeeping, the adjoint, and a Phase 0 that measures the three numbers the cost rests on before any
solver code. A tree is not needed and should not be built: the convf mesh is an exact free-space force above ~1.5 cells, so the only
missing physics is a compact (`r <~ 2 dx`) pair correction, i.e. P3M, not TreePM.

---

## 1. What the record already establishes (read these before changing anything)

| fact | where | number |
|---|---|---|
| At the production spacing (dx = 1.95) the 0.2-0.5 deficit is the force mesh, not the long range, not the steps | GRAVITY_SPLIT_RESULTS "The production spacing" (2026-10-23) | 1x / 12: -1.30 / -2.97 / -6.9% at 0.1-0.2 / 0.2-0.3 / 0.3-0.5; 1x / 24 the same; 2x / 24: -0.24 / -0.76 / -2.03% at 17x the dynamics cost; a = 0.05 start on the 2x mesh -0.05 / -0.33 / -1.27% |
| The forward decorrelates from Abacus above k ~ 0.2; HEFT's constant-bias regime ends there; 2x resolution moves it out ~1.2x in k | REALISTIC_HALO_MODEL 7.45 / 7.46 | r = 0.974 at k = 0.28, 0.918 at 0.45, 0.872 at 0.55; 1 - r^2 cut 30-35% by the 2x mesh |
| Softening the MESH kernel only removes power; eps = 0 stays | GRAVITY_SPLIT_RESULTS "Softening scan" | eps = 0.25 dx: -4.9 -> -13.5% at 0.1-0.3 / 0.3-0.5 |
| A Lagrangian-stencil pair correction `Delta_F = F_exact,eps - F_PM_pair` helps at every band and resolution once softened | archive/STENCIL_PM.md "Revised final verdict" | w = 3: k <= 1 max\|P/P_Q - 1\| 0.1324 -> 0.1177 at res_pm = 1024; 0.4095 -> 0.2775 at 512 (32%); eps_soft optimum 0.25-0.3 dx_mesh (0.29 Mpc/h at dx_mesh = 0.98) |
| Too little softening at one kick per step ejects halo particles (the impulse mechanism); the kick is `beta_n Delta_F`, and `beta_n` is the BullFrog weight, never a conformal-time span | STENCIL_PM "A real design error ..." and "Quantitative confirmation of the impulse mechanism" | `beta_0 Delta_F_max ~ 3000` vs `\|pi\| ~ 9` at eps = 0.05; 4 of a halo's particles ejected to > 20 Mpc/h, 0 at eps = 0.3 dx |
| Sub-cycling the pair force was designed (sec 2 of the brief) and DROPPED, not refuted | STENCIL_PM "M-subcycling has no clean analogue ... DROPPED" | the obstacle was bookkeeping of `beta_n`, sec 3 below |
| Lagrangian locality holds at z = 0 at this spacing | STENCIL_PM Phase 0 | force-weighted `f_captured` 0.675 at w = 3, 0.806 at w = 4 (512^3 particles, dx = 1.95) |
| Gating the stencil by the collapse indicator `s3(q)` loses nothing: the gain saturates at a quarter of the sites | archive/HALO_COLLAPSE.md "The f-scaling curve" | f = 0.1: 0.1230, f = 0.25: 0.1185, dense: ~0.1177 (k <= 1 max\|P_ratio - 1\|) |
| The pair channel is information the mesh cannot represent: an exact spectral force at N_P = 1024 still sits below A3 | HALO_COLLAPSE "the N_P ladder is a normalizer" | mu-calibration slope: converged mesh 0.674, baseline 0.685, A3 0.7305, measured ceiling 0.7905 (res_pm = 1024) |
| That mesh limit falls with mesh resolution: the 1x mesh is far from it | HALO_COLLAPSE "resolution scan" | converged slope / ceiling: 0.717 (512), 0.746 (768), 0.856 (1024) |
| The gate's selection and compaction, the momentum-exact partial-pair bookkeeping, `s3` from the deformation invariants | `archive/investigations/{gated_stencil,deformation}.py`; `investigations/short_range_lagrangian.py` (still live: the validated `Delta_F` stencil force) | histogram-quantile threshold + prefix-sum compaction, static capacity, overflow reported |
| Where the chunk's time and memory are now | PM_CONVOLUTION_DESIGN "Accelerating the convf default" | one C = 512 + 24 chunk: 7.4 / 12.3 s forward / gradient, 68.7 GiB of 80; ~34 ms per step of acceleration at C = 256 |
| Quijote's own softening | STENCIL_PM "Softening length -- read, not guessed" | 0.05 Mpc/h (`SofteningHalo = 50`) |

Mass scale at the production spacing (m_p = 6.6e11 Msun/h, STENCIL_PM sec 1.1): 1e13 = 15 particles, R_vir 0.5 Mpc/h; 1e14 = 152,
1.1 Mpc/h; 1e15 = 1520, 2.4 Mpc/h. The mesh's effective pair force saturates below ~1-1.5 dx = 2-3 Mpc/h (the fitted kernel's floor is
0.6 cells on a CIC deposit), so every halo below ~1e15 is internally unresolved today. The target is force resolution ~0.3 Mpc/h in
those halos: 1e13-1e14 objects become 2-4 force lengths across, which is what the k <= 1 one-halo term needs; it is NOT Quijote's
0.05 Mpc/h, which 15-150 particles cannot use anyway.

## 2. Formulation

### 2.1 The force

    A(x)  =  A_mesh(x)  +  dA(x)                                     dA evaluated only in the late steps (sec 3)
    dA_i  =  w_i sum_{j in S(i)} w_j  Delta_F(x_i - x_j)             Delta_F(r) = F_exact,eps(r) - F_PM_pair(r), tapered to 0 at r_cut

* **`A_mesh` is the production convf acceleration, untouched.** `dA` is an additive correction (STENCIL_PM sec 3, form (b)): pairs
  outside the stencil, or with `w = 0`, get exactly today's force. The scheme can fail to help; it cannot regress. Do NOT screen the
  mesh kernel (form (a)): missing pairs would then see a weaker force than today.
* **`F_PM_pair(r)` is MEASURED on the current force**, not derived and not copied: two unit masses on the production path (CIC deposit
  on the open NF mesh, the multilevel short range + far field, the 4th-order derivative, CIC gather), averaged over sub-cell offsets and
  orientations, tabulated on a log grid 0.1-4 dx. `pm_pair_force_calibration.py` (archive) does this for the old solver; the table is a
  property of the operator and the mesh spacing (STENCIL_PM "a THIRD bug": the res_pm = 1024 table applied at 256 made things worse),
  so it is regenerated for convf / CIC / 1x and stored under its own key, and its far limit must read `-G m / r^2` to a few per cent
  (gate SR0-SR2 of the old brief). `r_cut` is where the measured `Delta_F` is below 1% of `F_exact`; expect ~1.5-2 dx.
* **`F_exact,eps`: Plummer, `r^2 = |dx|^2 + eps^2`, never `sqrt` of a quantity that can vanish** (the NaN-gradient trap the brief
  names). `eps` is a parameter tied to the sub-step count (sec 3.3); start at the record's optimum scaled to this mesh,
  `eps = 0.3 dx_mesh = 0.59 Mpc/h` at M = 1, and lower it as M rises.
* **The symmetric window `w_i w_j` is what makes "only in necessary halos" momentum-exact without pair bookkeeping.** Any pair
  contributes `w_i w_j Delta_F(x_i - x_j)` to i and `w_j w_i Delta_F(x_j - x_i)` to j: antisymmetric for every pair, for any weight
  field, so `sum_i dA_i = 0` to roundoff. A3's "apply the reaction to the unselected partner by scatter-add" is the hard-window
  special case of this and is no longer needed. The CLAUDE.md non-negotiable on position-dependent force constructions is about
  variable coefficients INSIDE the operator (where deposit / gather pairing cannot save antisymmetry); a symmetric weighting of an
  antisymmetric pair kernel is outside it, and it is gated the same way: `kernelsplit.assert_momentum_conserved` on a clustered
  z = 0 configuration, periodic limit, tolerance at the float32 reduction floor (STENCIL_PM measured 1e-18 in isolation, ~1e-9
  combined with the mesh force).
* **The window.** Two candidates, both smooth in the state and both already in the code base:
  (a) `w = smoothstep(s3(q))`, the collapse indicator from the invariants of the realised deformation tensor `d psi_i / d q_j`
  (`deformation.py`; 6 shifted reads of the lattice-ordered `x`, no deposit, scale-free, ~10 ms at 512^3) -- what A3 validated;
  (b) `w = smoothstep(delta_coarse(x))`, the CIC density the step already deposits, gathered at the particle. Hold `w` fixed within a
  step (computed from the step's starting state), so that inside the sub-cycle `dA` is the gradient of `(1/2) sum w_i w_j phi_eps`
  and the sub-cycle is Hamiltonian. The window is not a cost device only: it is what keeps the early, near-lattice steps free of the
  discrete lattice force (a perturbed lattice's pair sum is not the continuum force; BullFrog's 2LPT consistency must not see it).
* **Neighbour set `S(i)`: the Lagrangian stencil first, an Eulerian cell list second.** The chunk's evolved particles are in lattice
  order (`q` is the (L, L, L) lattice; `profile_convf_c512` notes random order makes scatter / gather 3-4x slower), so the stencil is
  `x.reshape(L, L, L, 3)` read at 342 offsets (w = 3): no index storage, static shapes, exact momentum by the symmetric offset loop, and
  the open tile's B = 24 buffer exceeds w so every core particle has its full stencil. It captures 67-80% of the force-weighted pairs
  (to be re-measured on the current fields, Phase 0). The pairs it misses -- two distinct haloes now adjacent, major mergers -- are the
  Eulerian cell list's job (counting sort by cell of the `w > 0` particles, `r_cut`-tapered force, so the discrete change of a
  neighbour set is invisible to the force), built once per step and reused through the sub-cycle. Build it only if Phase 0 says the
  stencil's missing fraction matters at the bands of interest.

### 2.2 Where it enters the code

`lightcone_hmc_mosaic.make_lc_chunk.step_cf` (and `chunk_hmc_mosaic.make_chunk.step` for the periodic box) is

    x_mid = x + c0 pi ;  pi1 = c2 pi + c3 accel(x_mid) ;  x1 = x_mid + c1 pi1

`accel` becomes `accel_mesh + dA` inside the sub-cycle of sec 3; `back_lc` / `back` mirror it (sec 4). A new module
`hyppm/gravity/pp.py`: the `Delta_F` table + taper + Plummer kernel (from `short_range_lagrangian.py`), the window, the stencil sum
with the symmetric weights, its explicit VJP; `pm_order.json` pins `pp` (table key, eps, w, M, K) next to `force` / `lr` / `ghost`.

## 3. Time integration: a D-time RESPA sub-cycle, the BullFrog kick untouched

**The obstacle the record hit.** The stencil brief's sub-cycle (`kick_short(dtau/2M) drift(dtau/M) kick_short(dtau/2M)`) assumed a
plain leapfrog in conformal time; the production step is BullFrog's `pi1 = alpha pi + beta A(x_mid)` with `alpha, beta` DISCO-DJ's
closed-form D-time weights, and folding `Delta_F` into `A` was the fix. That fix is exact at M = 1 and seemed to forbid M > 1.
It does not: the mesh kick stays ONE BullFrog kick, and only the DRIFT is split.

    w = gate(x, q)                                               held for the step
    h = M / 2
    repeat h times:    x += (c0 / h) pi ;   pi += b_m dA(x; w)    first half: drift, correction kick
    pi = c2 pi + c3 accel_mesh(x)                                 BullFrog's own kick at x = x_mid, unchanged
    repeat h times:    pi += b_m dA(x; w) ;  x += (c1 / h) pi     second half: correction kick, drift

* **Palindromic** (reads the same reversed), so time-symmetric and exactly invertible step by step (sec 4).
* **`dA = 0` reproduces the production step to roundoff for ANY M**: the sub-drifts sum to `c0 pi` and `c1 pi1`. That is gate 1.
* **The sub-kick weights `b_m` sum to `c3 = beta_n`**, distributed over the sub-intervals in proportion to the plain D-time force
  coefficient's integral over each (the quantity `beta_n` reduces to without BullFrog's LPT matching; from the schedule's `all_D`
  and the cosmology, resolved outside the trace like every other step constant). At M = 1 this is exactly the validated stencil
  wiring (one `beta_n` kick at `x_mid`). Whether first-half sub-kicks also pass through `alpha` (they do in the form above) is a
  second-order choice, `O((1 - alpha) b_m dA)`; it is settled by the convergence-in-M gate, not by argument.
* **The mesh channel's time resolution is NOT changed.** The record is explicit that more BullFrog steps do not help the mesh force
  (1x / 24 = 1x / 12 at this spacing; the mu-slope ladder saturates; a late-dense schedule is worse) and that a finer mesh WITHOUT
  more steps loses phases. The sub-cycle gives the short-range channel its own clock, which is the one thing the record said was
  missing, at the cost of M evaluations of a force that is cheap compared with the mesh step.

### 3.1 Late steps only

Haloes above 1e13 form at z <~ 2; with 12 steps uniform in D from a = 0.1 that is the last ~6-8 steps. Steps 1..K run the production
body, K+1..12 the sub-cycled body: two `lax.scan`s with the same carry, the pattern `QH_MFSW=K` already uses in the harness for the
late fine mesh (and the reverse scans in `back`). The window makes the early steps' correction tiny anyway; the switch is a cost
device, and Phase 0 item 4 says where to put K.

### 3.2 How many sub-steps

M is a measured quantity, not a guess. Two measurements fix it (Phase 0 items 3 and 5): the impulse criterion -- the largest
`b_m |dA|` over the selected set must stay well below the selected particles' own `|pi|` (the record's diagnostic, which found
`beta_0 Delta_F_max ~ 300x |pi|` at the eps that ejected halo particles) -- and the orbital one: the sub-step must be a fraction of the
dynamical time at the correction's resolution scale (~1 Gyr inside a virialised halo at ~0.3 R_vir, against the last step's ~1 Gyr).
Both say M = 4-8 at the last steps and 1-2 before z ~ 1; a per-step `M_n` is static (resolved outside the trace, as `m_n` is for the
field solve), and `bullfrog.BullFrogSchedule.uniform_m` already prices padding it to a scan-able constant.

### 3.3 eps and M are one dial, not two

The impulse scaling is `kick ~ b_m / eps^2`: with the kick split M ways the same safe peak impulse allows `eps` smaller by
`sqrt(M)`. From the record's safe point (eps = 0.3 dx_mesh at one kick per step), the ladder at dx = 1.95 is eps ~ 0.59 Mpc/h at
M = 1, ~0.3 at M = 4, ~0.2 at M = 8. Sweep (eps, M) jointly on the harness; report `S_sigma8` next to P (the record found the P-optimal
eps worse for cosmology robustness, "eps_soft = 0.4 vs 0.3 measured on S_sigma8 directly").

## 4. Differentiability, the adjoint, memory

* **Reversible adjoint, unchanged in structure.** Every sub-operation is a kick (depends on x only) or a drift (on pi only), so
  `back` reconstructs the sub-states exactly in reverse order: undo the second half's drifts and kicks, undo the mesh kick
  (`pi = (pi1 - c3 accel_mesh(x_mid)) / c2`), undo the first half. No history, one sub-step's force VJP live at a time, as now
  (`gravity/split/adjoint.py`, `make_lc_chunk.back_lc`). The window `w` is recomputed from the reconstructed start state.
* **The pair VJP is a pair sum of the same shape.** For `dA_i = w_i sum_j w_j f(x_i - x_j)`, the cotangent on positions is
  `g_i = w_i sum_j w_j J_f(x_i - x_j) (gbar_i - gbar_j)` with `J_f` the 3 x 3 pair Jacobian (the Plummer and taper derivatives,
  analytic) -- the same stencil loop reading two lattice-ordered arrays instead of one, plus the window's own gradient
  (`dw/dx` through `s3`'s shifted differences or through the deposit / gather VJPs the step already has). Write it explicitly, as
  `field_lin_T` and `_pot_adjoint` are: the record measured autodiff through a shifted-slice sum at 16.8 GiB per step (PM_CONVOLUTION_DESIGN
  "Gradient"), and the explicit form costs about the forward.
* **Smooth in the ICs, for HMC.** The stencil has fixed neighbours, the taper makes `Delta_F` and its derivative vanish at `r_cut`, the
  window is a smoothstep, and `eps > 0`: the forward is C^1 in the initial field everywhere, no selection boundary (A3's "measure-zero"
  argument is not needed). An Eulerian list, if built later, keeps this because `Delta_F(r_cut) = 0`.
* **Gates, all existing harnesses:** transpose dot-product test of the pair VJP (random cotangents, float64); reversibility rms of the
  sub-cycled step (the record's 3.8e-5 Mpc/h at C = 256); FD gradient along smooth directions (`gate_lc_grad_fd_smooth_*`, best rel
  ~1e-4); run-to-run floor (GPU atomics, rms 1.6e-4); HMC smoke `dH` at eps 0.01 / 0.05 (the convf port's table); tiling independence
  4 x 4 x 2 vs 2 x 2 x 1.
* **Memory at C = 512.** Transients: one (L^3, 3) accumulator (2.1 GB) and, in the backward, a second for the cotangent; the stencil reads
  the position array in place. Against 68.7 GiB of the 76 GiB pool this fits, but the Pallas kernel's own scratch is the version to
  measure (the fused short-range kernel halved its scratch and the chunk's peak did not move). Check liveness with `jax.live_arrays()`,
  never by guessing (CLAUDE.md rule 2 of the memory rules).

## 5. Cost model (assumptions stated; Phase 0 replaces them)

Per evaluation of `dA` on one 1 Gpc/h chunk (176M evolved particles):

| implementation | work | estimate |
|---|---|---|
| dense Lagrangian stencil, w = 3, pure JAX (342 shifted reads of 2.1 GB) | 720 GB of traffic | 0.5 s at bandwidth; the OLD code did 10 s (STENCIL_PM SR7) |
| the same as a Pallas / Triton stencil kernel (tile + halo in shared memory, 342 offsets from registers) | ~1.5e12 flop | ~0.1-0.15 s; the project's `pallas_conv.py` / `pallas_fused_stencil.py` are the templates |
| gated gather version (f = 0.1 of the sites x 342 gathers) | 6e9 random 12-byte gathers | 0.3-0.5 s; no better than dense, more code |
| Eulerian cell list over the `w > 0` particles | ~1e10 real pairs (ESTIMATE: ~100 neighbours within 1.5 dx per particle at z = 0, from the xi integral; measure it) | ~0.1 s fused, ~1 s padded pure JAX |

Evaluations per forward: K = 6 late steps x M = 4-6 = 24-36. With a fused kernel that is +2.5-5 s on the 7.4 s chunk forward and, with the
VJP at ~2x, +5-10 s on the 12.3 s gradient: **+30-70%**, not a few per cent. A pure-JAX prototype is 5-10x that and is for the accuracy
answer only. For scale: the record's alternative for the same bands, the 2x mesh with 24 steps, is 17x on the dynamics; and the HALO_COLLAPSE
result says the pair channel reaches what that mesh cannot, so the two are complementary, not substitutes. The cost is in the pair force
itself (`sum rho^2` in cluster cores; the richest haloes hold most of the pairs), which is why gating by site count buys less than f
suggests and why the fused kernel, not the gate, is the speed lever. If Phase 0 item 4 shows cluster cores (> 1e15) dominate the pair
count, the hierarchical level is a refined local mesh for those few objects, not a tree (sec 8).

## 6. Phase 0: five measurements before any solver code (cached fields, no dynamics; CPU or one GPU, never a login node)

1. **`F_PM_pair(r)` of the current force** (convf / CIC / 1x, open tile), with the orientation scatter at each r; `Delta_F` table and
   `r_cut`. GO: far limit within 3% of `-Gm / r^2` beyond 3 dx; `Gm_effective` resolution-independent as before (0.5995).
2. **Lagrangian capture fraction on the current z = 0 fields** (`lagrangian_locality_force_weighted.py`, `Delta_F`-weighted, by w and by
   local density). GO as the old brief: >= 0.7 at w = 3-4. Also the fraction carried by pairs with both `w > 0` (the window's reach).
3. **The impulse table from the production schedule**: `b_m |Delta_F|_max / |pi|` over the selected set for (eps, M) in
   {0.15, 0.2, 0.3, 0.45, 0.6} Mpc/h x {1, 2, 4, 8}; the safe region sets the sweep of sec 3.3.
4. **Pair-count census** on the z = 0 model field: pairs within `r_cut` per particle, split by host coarse density / `s3`, and the share in
   the richest objects (the `sum N_h^2` question): fixes the cost model and whether a cluster tier is needed. Plus the selected mass
   fraction per step for window thresholds, which sets K.
5. **The halo-level score, not P(k) alone**: the HMF and the mu-calibration slope against the ceiling (HALO_COLLAPSE's machinery,
   `deformation.py`), evaluated on the production forward vs Quijote fid512 today, so the gain is scored on collapse itself. A finer force
   that adds power but misplaces it shows in r and in this slope, not in P (the 2x / 12 lesson).

## 7. Build order and gates

1. **Harness first** (`investigations/quijote_hr_matched_forward.py`, fid512, the standard compare): `QH_PP=stencil`, M = 1, K late steps,
   the window on; score P - 1 / 1 - r per band + the absolute checks + item 5. This is the one-day experiment and the "cleanest result"
   the old brief asked for; if it helps at M = 1 on this architecture the sub-cycle is pure gain on top.
2. `QH_PP_M=M`: the sub-cycle; the (eps, M) grid; convergence in M; `S_sigma8` on two LH cosmologies (the record's robustness check).
3. **Port** into `make_lc_chunk` (`step_cf` + `back_lc`) and `make_chunk`; gates of sec 4; pin in `pm_order.json`; the HMC smoke.
4. The Pallas kernel for the stencil and its VJP; then, only if item 2 says so, the Eulerian list.
5. **Recalibrate every tracer that is fitted on the forward**: HEFT + FoG by the 7.40 procedure (biasscan on the PRODUCTION forward, k_max
   0.2, c_1 held), the S3 tracer's `sigma_add` / barrier scatter, and re-run the Abacus r(k) of 7.45 to see where the constant-bias regime
   now ends. A forward with better haloes is a different forward; nothing calibrated on the old one carries over above k ~ 0.2.

What it does NOT do: it does not change the mesh, the long range, the ICs, the step count or the schedule; it is off for a run whose
`pm_order.json` has no `pp` field; and it must be judged on P AND r AND the halo score, with the prior-arbitrage overlay once it is in an
inference run.

## 8. Alternatives considered, and why they are not first

* **A tree.** The purpose of a tree is the long range, which the convf mesh already supplies exactly (free-space Gaussian sum, no image
  charges) down to ~1.5 cells. What is missing is compact; a tree's dynamic structure, irregular access and per-step index storage are
  hostile to XLA and buy nothing here (STENCIL_PM sec 1 says the same). "TreePM-like" in this code means P3M.
* **Local refined meshes (AP3M).** Tempting because it is the convf operator's own next octaves on a finer local grid, cost ~ volume not
  pairs^2, and the transposes come for free. It fails on the buffer: the correction kernel reaches ~2.5 dx, so a block of 4^3 coarse cells
  refined 8x is 72^3 fine cells for 32^3 of core (11x overhead), and the dense cells (1.5% of cells above delta = 10 at z = 0) are spread
  through a large fraction of 8 Mpc/h blocks. At the refinement needed to beat the pair force's 0.3 Mpc/h it costs more than the global 2x
  mesh for most of the volume. It is the right tool only for the few richest clusters if Phase 0 item 4 shows them dominating the pair
  count, where 1500 particles in a few cells make pairs quadratic.
* **The global 2x mesh with 24 steps.** Works (-2.0% at 0.3-0.5) at 17x the dynamics; the record's measured benchmark for this proposal.
* **More BullFrog steps, or softening the mesh.** Both ruled out by measurement (sec 1).

## 9. Non-negotiables check

Static regular mesh, CIC deposit and gather, no FFT: unchanged. Momentum: pairwise antisymmetric kernel with a symmetric window, gated by
`assert_momentum_conserved` on a clustered configuration. Divergence checks on raw positions / momenta. BullFrog loop: the mosaic's own
scan, the body extended, never a hand-rolled loop. Reversible adjoint kept; gradient gated by dot-product, FD and `dH`. Accuracy claims
k-resolved per band, whole volume, native mesh, external truth with its own phases, absolute checks at startup. The sub-step counts and
sub-kick weights are Python scalars resolved outside the trace. No GPU work beside a production arm. Figures to `figures/`, data to
`results/`.

---

## 10. Phase 0 results (2026-10-30, one A100-80GB jupyter node; code: `hyppm/gravity/pp.py`, `investigations/pp_phase0_{pairforce,census,impulse}.py`, harness `QH_PP=1`)

### 10.1 `F_PM_pair(r)` of the convf operator (`results/pp_pairforce_dx{1.9531,0.9766}.json`)

Two unit masses on an open 96^3 test mesh, the production path (CIC on the padded mesh, multilevel short range, open far field at
split 1.8 x 4 dx, 4th-order derivative, CIC gather), B's self-deposit removed, 96 placements per r (6 sub-cell offsets x 16 orientations).

| r / dx | 0.1 | 0.25 | 0.5 | 0.75 | 1.0 | 1.13 | 1.3 | 1.5 | 1.7 | 1.9 | 2.2 | 2.5 | 2.9 | 3.3 | 3.8 | 4.4 | 5.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F_PM / F_Newton | 0.004 | 0.03 | 0.10 | 0.28 | 0.55 | 0.74 | 0.91 | 0.96 | 1.04 | 1.03 | 0.98 | 0.95 | 0.98 | 1.04 | 1.02 | 0.98 | 1.00 |

* The normalisation is exact: `Gm_effective` from the 3-5 dx tail is 1.010 x dx^3 / 4 pi at BOTH spacings (the table in cell units is
  the same at dx = 0.977 and 1.953: the kernel is defined in cells; only eps / dx changes).
* **The sub-mesh deficit is monotone to 1.5 dx** (10% of Newton at half a cell, 55% at one cell), which is the correction's job;
  **beyond 1.7 dx the mesh force law rings by +-4% out to ~4 dx** (1.04 / 0.95 / 1.04 at 1.7 / 2.5 / 3.3 dx, 96 samples per point,
  per-point standard error ~1.3%). That ringing is a property of the band-limited derivative taps and the Gaussian-sum fit, acts on
  every pair in the box, and is NOT this correction's target: `r_cut = 2 dx` (taper 1.2-2 dx) is the default. Worth its own item
  (kernel fit / derivative band) -- a 4% force-law wobble at 4-8 Mpc/h is a k ~ 0.5-1 effect.
* The orientation / sub-cell scatter of the pair force is 10-15% of its mean at 0.5-1.3 dx (the CIC anisotropy the old brief predicted).

### 10.2 Census on the Quijote fiducial 512^3 truth at z = 0, r_cut = 2 dx = 3.9 Mpc/h (`results/pp_census_quijote_truth_eps0.3.json`)

400k random centres, cKDTree on all 134M particles (22 s), pairs weighted by |Delta_F(r)| at eps = 0.3 Mpc/h:

| | value |
|---|---|
| neighbours within r_cut per particle: mean / median / p90 / p99 / p99.9 | 174 / 69 / 429 / 1557 / 3112 |
| pairs per Gpc^3 per evaluation | 1.17e10 |
| share of pairs held by the densest 1 / 5 / 10 / 25% of particles | 0.13 / 0.36 / 0.51 / 0.75 |
| f_captured(w), \|Delta_F\|-weighted, w = 1..6 | 0.14 / 0.34 / **0.54** / **0.69** / 0.80 / 0.88 |
| f_captured(w) by count | 0.09 / 0.24 / 0.40 / 0.56 / 0.68 / 0.78 |

* **Lagrangian locality is weaker than the 2026-08 record said** (0.675 / 0.806 at w = 3 / 4 there): weighted by the current
  `Delta_F` at eps = 0.3 (which weights the closest pairs, the most mixed ones, more) a w = 3 stencil carries 54% of the correction,
  w = 4 69%. So a Lagrangian-stencil prototype UNDERSTATES the full correction by roughly that factor, and the Eulerian list is not
  optional for the production version.
* **The window.** Mass and weighted-pair shares with BOTH partners above the cut:

| cut | fraction of mass (sites) | weighted pairs, both partners | pairs, both |
|---|---|---|---|
| delta > 3 | 0.465 | 0.968 | 0.83 |
| **delta > 10** | **0.278** | **0.892** | 0.66 |
| delta > 30 | 0.135 | 0.702 | 0.45 |
| delta > 100 | 0.033 | 0.317 | 0.17 |
| s3 > 0.01 / 0.1 (e = 0.3) | 0.136 / 0.057 | 0.415 / 0.144 | 0.21 / 0.06 |

  The raw `s3` of the realised deformation tensor at this spacing is tiny almost everywhere (mean 0.0125; 0.01% of sites above 0.5):
  the 2-cell central differences of a multi-stream displacement do not resolve the three-fold inversion. **As a weight it would switch
  the correction off; as A3's QUANTILE selector it worked only because the top 25% by a tiny number is still the densest 25%.** The
  production window is `smoothstep(log(1 + delta); 3 -> 10)` on the chunk's own CIC density (`pp.density_window`, `QH_PP_GATE=dens`):
  89% of the weighted pairs on 28% of the mass, zero in the field.

### 10.3 The impulse table on the model's own z = 0 state (`results/pp_impulse_state_fid512_base.json`)

fid512 convf baseline, final (x, pi) lattice-indexed; windowed set = delta > 10 at the particle (24% of sites; their median |pi| 11.0 in
D-time units, box median 9.0); |dA| from the w = 3 stencil with the density window; kick = b_m |dA| with b_m = beta_n / M:

| eps (Mpc/h) | \|dA\| median / p99.9 / max on the set | kick p99.9 / median \|pi\|, LAST step (beta 0.123), M = 1 / 2 / 4 / 8 | same at step 7 (beta 0.285) |
|---|---|---|---|
| 0.15 | 22.7 / 202 / 500 | 2.27 / 1.13 / 0.57 / 0.28 | 5.2 / 2.6 / 1.3 / 0.65 |
| 0.30 | 17.1 / 121 / 270 | 1.36 / 0.68 / 0.34 / 0.17 | 3.1 / 1.6 / 0.79 / 0.39 |
| 0.60 | 9.7 / 54 / 105 | 0.61 / 0.31 / 0.15 / 0.08 | 1.4 / 0.71 / 0.35 / 0.18 |

* Momentum of the windowed stencil: |sum dA| / sum |dA| = 2-9e-8 (float32 reduction floor): the symmetric window is exact.
* **One kick per step is in the ejection regime at eps = 0.3** (the 99.9th-percentile kick is 1.4-3x the typical momentum, the maxima
  3-7x; the record's ejections happened at 6.6x and above), **and M = 4 is the first safe row at eps = 0.3; eps = 0.6 is safe from
  M = 2; eps = 0.15 needs M = 8.** The eps-M dial of sec 3.3 is measured.

### 10.4 Per-evaluation cost, pure JAX (`lax.scan` over 342 offsets, `jnp.roll`, float32, VJP by autodiff with a checkpointed body)

| lattice | particles | dA forward | dA VJP | VJP / fwd |
|---|---|---|---|---|
| L = 304 (C = 256 + 24 chunk) | 28M | 1.97 s | 5.04 s | 2.6 |
| L = 512 (one 1 Gpc/h box) | 134M | 8.84 s | 23.8 s | 2.7 |
| L = 560 (C = 512 + 24 chunk) | 176M | 12.3 s | 31.8 s | 2.6 |

**12 s per evaluation is 4x the whole convf forward of the same chunk (3.1 s).** In this form the correction costs, per C = 512 chunk,
K = 6 late steps x M evaluations: at M = 1 +74 s on a 7.4 s forward and +190 s on a 12.3 s gradient; at M = 4 four times that. That is
the 2026-08 record's 10 s per call again (STENCIL_PM SR7): each offset materialises a rolled copy of the 2.1 GB position array, 342
times, at ~190 GB/s effective. The fused-kernel version of sec 5 (tile + halo in shared memory, all offsets from registers,
~1.5e12 flop) is the only form in which this is a production option: PROJECTED 0.1-0.15 s per evaluation, i.e. +0.6-0.9 s forward /
+1.5-2.5 s gradient at K = 6, M = 1, and 4x that at M = 4 (+35-50% / +50-80%). Measured here is the pure-JAX cost; the projection is
not measured.

### 10.5 The prototype on the harness: Quijote fiducial 512^3 (dx = 1.95), one C = 512 + 24 chunk, convf, CIC source, 12 steps

`QH_PP=1`, w = 3 Lagrangian stencil, r_cut = 2 dx, the correction in steps 7-12 (a > 0.46), window = density smoothstep 3 -> 10 unless
noted. Baseline = `quijote_hr_matched_fid512_b24_g8_convf_c512_lp2` (reproduced in-session to the digit). P / P_Quijote - 1 per band and
the gain in points of P; 1 - r as its ratio to the baseline's:

| run | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | 1 - r ratio at 0.3-0.5 / 0.5-0.75 / 0.75-1 | compiled forward per chunk |
|---|---|---|---|---|---|---|---|---|
| baseline (convf) | -0.91% | -2.74% | -6.68% | -13.85% | -22.98% | -38.87% | 2.33e-3 / 7.09e-3 / 1.73e-2 | 3.1 s |
| eps 0.3, M = 1 | +0.12 | +0.29 | +0.59 | +1.15 | +2.09 | +4.92 | 0.961 / 0.943 / 0.935 | 78 s |
| eps 0.6, M = 1 | +0.14 | +0.38 | +0.95 | +2.18 | +4.02 | +7.90 | 0.951 / 0.919 / 0.898 | 77 s |
| eps 0.3, M = 4 | +0.18 | +0.45 | +1.08 | +2.34 | +4.22 | +8.36 | 0.944 / 0.911 / 0.890 | 227 s |
| eps 0.6, M = 1, NO window (all pairs) | +0.22 | +0.53 | +1.21 | +2.56 | +4.51 | +8.60 | 0.937 / 0.896 / 0.869 | 77 s |
| for scale, the record's 2x mesh + 24 steps (GRAVITY_SPLIT_RESULTS, "The production spacing") | +0.67 | +1.98 | +4.65 | +9.2 | +14.4 | -- | 1 - r worse at 0.1-0.5, better above | 17x the dynamics |

Evolved-field absolute checks (sigma / skew / max / f(delta > 10)): baseline 5.19 / +33.4 / 1476 / 0.0128; eps 0.6 M = 1 5.61 / +34.5 /
1509 / 0.0126; M = 4 5.65 / +34.0 / 1499 / 0.0125; no window 5.65 / +33.7 / 1512 / 0.0133 (truth: 6.90 / +43 / 2130 / 0.0149).

**Reading.**
1. **The correction helps at every band and never regresses**, in P and in r alike, from the first run: the sign, units (the kick folded
   into `beta_n`), window and taper are right, and the sub-mesh force is real information the mesh lacks (as HALO_COLLAPSE found).
2. **The impulse table predicted the ordering.** At one kick per step the softer eps = 0.6 beats eps = 0.3 (0.95 vs 0.59 points at
   0.3-0.5): eps = 0.3 at M = 1 sits in the too-large-kick row of sec 10.3. Sub-cycling eps = 0.3 four times recovers that and a little
   more (1.08 points; 1 - r 0.944) -- the time-resolution gain is real but small at this stencil, because
3. **the Lagrangian stencil's 54% pair capture (sec 10.2) is the binding limit**: removing the window adds the FIELD pairs and gains
   +0.26 points more, while the missing Eulerian partners of the halo pairs (46% of the weight) are not in any run. The Eulerian cell
   list is the next lever, not M.
4. **Against the 2x mesh + 24 steps the stencil correction closes 1/4 of the 0.3-0.5 gain and 1/3 at 0.75-1.** At this spacing most of
   the 0.3-0.5 deficit is the mesh force's fidelity at 1-4 dx (sec 10.1's 55% at one cell and the +-4% ringing to 4 dx), which the
   finer mesh fixes everywhere and the w = 3 stencil only below 2 dx and only for Lagrangian neighbours.
5. **Cost in this form is prohibitive**: 75 s per chunk forward at M = 1 (12.5 s per evaluation x 6) on a 3.1 s dynamics; the gradient
   would be ~2.6x that (sec 10.4). It is the 2026-08 implementation's speed, as the record said; the fused kernel is the only route.

**Inference-time impact (one C = 512 + 24 lightcone chunk, 80 GB A100, forward 7.4 s / gradient 12.3 s today):**

| configuration | evaluations | added forward | added gradient (VJP 2.6x) | forward / gradient vs today |
|---|---|---|---|---|
| MEASURED pure JAX, M = 1, 6 steps | 6 | +75 s | +190 s | 11x / 16x |
| MEASURED pure JAX, M = 4 | 24 | +300 s | +760 s | 42x / 63x |
| PROJECTED fused kernel at 0.1-0.15 s per evaluation (NOT measured), M = 1 | 6 | +0.6-0.9 s | +1.6-2.3 s | +8-12% / +13-19% |
| PROJECTED fused kernel, M = 4 | 24 | +2.4-3.6 s | +6-9 s | +32-49% / +50-75% |

### 10.6 The same prototype on Quijote latin_hypercube_HR sim 0 (1024^3, dx = 0.98), 8 chunks of C = 512 + 24 on one GPU

Same settings scaled to the mesh (eps = 0.3 Mpc/h = 0.31 cells, r_cut = 2 cells = 1.95 Mpc/h, window delta 3 -> 10 on the 0.98 Mpc/h
cells, w = 3, M = 1, steps 7-12), the dx = 0.977 pair-force table. Baseline rerun in-session with the CIC source
(`quijote_hr_matched_0_b24_g8_convf_c512_lp2`: -0.42 / -1.12 / -2.73 / -5.99 / -10.37% at 0.1-0.2 ... 0.75-1, a little better than the
record's TSC-source row, as PM_CONVOLUTION_DESIGN "Accelerating the convf default" found at fid512).

| band | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | 1.5-2 | 2-3.2 |
|---|---|---|---|---|---|---|---|---|
| baseline P - 1 | -0.42% | -1.12% | -2.73% | -5.99% | -10.37% | -18.01% | -28.73% | -48.10% |
| + pair correction, gain (points) | +0.03 | +0.07 | +0.17 | +0.36 | +0.62 | +1.24 | +2.48 | +5.98 |
| 1 - r ratio to baseline | 0.999 | 0.999 | 0.999 | 0.997 | 0.992 | 0.973 | 0.950 | 0.895 |

Field: sigma 6.00 -> 6.34, skew +76.7 -> +75.7, max 5350 -> 5220, f(> 10) 0.0107 -> 0.0104 (truth 7.3 / +69 / -- / 0.016 at this
spacing, GRAVITY_SPLIT_RESULTS). Compiled dynamics 78 s per chunk with the correction vs 3.1 s without (681 s vs 36 s for the eight).

**The gain moves with the mesh, as it should**: the +1-point mark sits at k ~ 0.4 on the 1.95 Mpc/h mesh and at k ~ 1.0 on the 0.98 Mpc/h
one, i.e. the correction acts below ~2 cells at either spacing; in the 0.1-0.5 band the finer mesh already has the force and the
correction adds 0.03-0.17 points there. On the HR field the phases improve only above k ~ 1 (1 - r x0.95-0.90), and nothing regresses.

### 10.7 Bottom line of Phase 0, and what is next

* **Physics: confirmed on both spacings.** The windowed sub-mesh pair correction with the folded BullFrog kick gains power and phases at
  every band and regresses nowhere; the impulse table predicts the eps-M ordering; the symmetric window conserves momentum to 1e-8 and
  keeps 80% of the full-pair gain on 28% of the mass.
* **Size at the production spacing: 1/4 of the 2x-mesh + 24-step gain at k = 0.3-0.5 (+1.0-1.2 of +4.7 points), 1/3 at 0.75-1**,
  limited first by the Lagrangian stencil's 54% pair capture (the halo pairs' missing Eulerian partners are not in any run) and then by
  the mesh force's own fidelity at 1-4 cells, which only a finer mesh fixes.
* **Cost: the pure-JAX stencil is unusable (12 s per evaluation per 1 Gpc/h chunk, 4x the whole forward)**; the design's fused kernel
  is a precondition, not an optimisation, and the Eulerian cell list is where the other half of the physics is. Both are the next build
  (sec 7 items 3-4), in that order; the production port is not worth doing before them.
* **Not done:** the halo-level score (HMF / mu-calibration slope, sec 6 item 5) and the cosmology-robustness check (`S_sigma8`); the
  explicit pair VJP (the measured VJP is autodiff through a checkpointed scan, 2.6x the forward); any lightcone / inference run.
* Two harness changes made for this (both general): `QH_SAVE_STATE` (lattice-indexed final x, pi) and the 1024^3 analysis /
  compare stages made memory-lean (deconvolution on the GPU in float32, memmaps released first: the float64 host version needs > 57 GB
  and was OOM-killed twice under the jupyter job's limit -- a jupyter allocation is `mem=57472M`, not the node's 503 GB).

Records: `results/quijote_hr_matched_{fid512,0}_b24_g8_convf_c512_lp2*pp*.json`, `results/pp_{pairforce,census,impulse}_*.json`;
figures `figures/pp_phase0_pk_r.png`, `figures/pp_vs_mf2_pk_r.png`, `figures/pp_hmf.png`, `figures/pp_res_compare.png`; logs `/pscratch/sd/c/cjacobus/hyppm_runs/pp_phase0/`.

### 10.8 Against the 2x force mesh, on the same axes (`figures/pp_vs_mf2_pk_r.png`, `investigations/pp_vs_mf2_plot.py`)

The record's 2x-mesh runs exist only under the `local` long-range source (convf is 1x only: the harness asserts `MF == 1`), so the
`local` 1x twin is in the table: it agrees with the convf baseline to < 0.1 point in P and 1-3% in 1 - r at every band, which is what
makes the two families comparable. Everything is 12 BullFrog steps from a = 0.1 unless noted; P / P_Quijote - 1 in %, then 1 - r as
the ratio to the convf baseline's (< 1 = better phases). Records `results/quijote_hr_matched_{fid512,0}_b24_g8_mf2*_local.json`.

**Quijote fiducial 512^3, dx = 1.95 (one C = 512 chunk for the convf rows, 8 x C = 256 for the local rows):**

| run | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | 1.5-1.61 | dynamics cost |
|---|---|---|---|---|---|---|---|---|---|
| 1x convf baseline, P - 1 | +0.03 | -0.91 | -2.74 | -6.68 | -13.85 | -22.98 | -38.87 | -50.33 | 1 (3.1 s per C = 512 chunk) |
| 1x local twin, P - 1 | -0.07 | -0.99 | -2.78 | -6.72 | -13.89 | -23.01 | -38.89 | -50.33 | 3.1x per Gpc^3 (record, C = 256, 4 GPUs) |
| 1x local twin, 1 - r ratio | 1.035 | 1.024 | 1.019 | 1.015 | 1.011 | 1.009 | 1.006 | 1.005 | |
| pair corr. eps 0.6, M = 1, window, P - 1 | +0.06 | -0.76 | -2.36 | -5.72 | -11.67 | -18.96 | -30.97 | -39.34 | 25x pure JAX; projected +8-12% fused |
| pair corr. eps 0.6, M = 1, window, 1 - r ratio | 0.999 | 0.992 | 0.981 | 0.951 | 0.919 | 0.898 | 0.869 | 0.860 | |
| pair corr. eps 0.3, M = 4, window, P - 1 | +0.07 | -0.73 | -2.29 | -5.60 | -11.51 | -18.76 | -30.51 | -38.50 | 73x pure JAX; projected +32-49% fused |
| pair corr. eps 0.3, M = 4, window, 1 - r ratio | 0.999 | 0.991 | 0.978 | 0.944 | 0.911 | 0.890 | 0.863 | 0.855 | |
| 2x mesh, 12 steps, P - 1 | -0.10 | -0.31 | -0.97 | -2.57 | -5.72 | -9.91 | -18.38 | -25.43 | 7x per Gpc^3 (record) |
| 2x mesh, 12 steps, 1 - r ratio | 1.096 | 1.192 | 1.196 | 1.086 | 0.937 | 0.846 | 0.756 | 0.729 | |
| 2x mesh, 24 steps, P - 1 | -0.08 | -0.24 | -0.76 | -2.03 | -4.66 | -8.59 | -17.64 | -25.44 | 17x per Gpc^3 (record) |
| 2x mesh, 24 steps, 1 - r ratio | 1.095 | 1.183 | 1.176 | 1.039 | 0.871 | 0.780 | 0.710 | 0.694 | |
| 2x mesh, 24 steps, a_ini = 0.05, P - 1 | -0.07 | -0.05 | -0.33 | -1.27 | -3.55 | -7.23 | -16.11 | -23.85 | ~17x |
| 2x mesh, 24 steps, a_ini = 0.05, 1 - r ratio | 1.226 | 1.437 | 1.503 | 1.295 | 1.027 | 0.901 | 0.809 | 0.788 | |

**Quijote HR sim 0, 1024^3, dx = 0.98 (8 x C = 512 for the convf rows, 64 x C = 256 for the local rows):**

| run | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | 1.5-2 | 2-3.2 |
|---|---|---|---|---|---|---|---|---|---|
| 1x convf baseline, P - 1 | -0.12 | -0.42 | -1.12 | -2.73 | -5.99 | -10.37 | -18.01 | -28.73 | -48.10 |
| 1x local twin, P - 1 | -0.15 | -0.50 | -1.23 | -2.82 | -6.07 | -10.44 | -18.06 | -28.77 | -48.12 |
| 1x local twin, 1 - r ratio | 0.969 | 0.992 | 1.009 | 1.018 | 1.017 | 1.017 | 1.014 | 1.008 | 1.002 |
| pair corr. eps 0.3 Mpc/h, M = 1, window, P - 1 | -0.11 | -0.39 | -1.05 | -2.56 | -5.63 | -9.75 | -16.77 | -26.25 | -42.12 |
| pair corr. eps 0.3 Mpc/h, M = 1, window, 1 - r ratio | 1.001 | 0.999 | 0.999 | 0.999 | 0.997 | 0.992 | 0.973 | 0.950 | 0.895 |
| 2x mesh, 12 steps, P - 1 | -0.20 | -0.56 | -1.09 | -2.41 | -5.30 | -9.04 | -14.54 | -20.81 | -31.10 |
| 2x mesh, 12 steps, 1 - r ratio | 0.979 | 1.059 | 1.197 | 1.419 | 1.548 | 1.522 | 1.313 | 1.088 | 0.789 |
| 2x mesh, 24 steps, P - 1 | -0.18 | -0.45 | -0.74 | -1.34 | -2.66 | -4.57 | -8.08 | -13.44 | -25.38 |
| 2x mesh, 24 steps, 1 - r ratio | 0.960 | 0.965 | 0.968 | 0.882 | 0.758 | 0.676 | 0.596 | 0.558 | 0.518 |
| 2x mesh, 24 steps, a_ini = 0.05, P - 1 | -0.06 | -0.23 | -0.34 | -0.71 | -1.84 | -3.67 | -7.13 | -12.41 | -24.11 |
| 2x mesh, 24 steps, a_ini = 0.05, 1 - r ratio | 0.925 | 0.896 | 0.924 | 0.920 | 0.836 | 0.744 | 0.642 | 0.589 | 0.536 |

Cost column: the record's per-Gpc^3 dynamics factors (GRAVITY_SPLIT_RESULTS "The production spacing": production 1x / 12 / 2LPT long
range 1.8 s per Gpc^3 on 4 GPUs at C = 256 = 1; local 5.6 s = 3.1x; 2x / 12 / local 12.6 s = 7x; 2x / 24 / local 30 s = 17x). The
pair-correction factors are this session's compiled C = 512 forward (78 / 227 s against 3.1 s) and sec 10.5's fused-kernel projection,
which is NOT measured. The two cost footings are different (C, GPUs, long-range source); neither is within 2x of the other's error.

**Reading.**
1. **In P the 2x mesh wins at every band on both fields, by 2-4x the correction's gain at the production spacing.** At fid512 0.3-0.5 the
   finer mesh alone, same 12 steps, is +4.1 points over the baseline; 24 steps +4.7; the a = 0.05 start +5.4; the correction +1.0-1.1.
   At 0.75-1 it is +13-16 against +4.0-4.2. On the HR field the correction is worth 0.03-0.4 points below k = 0.75 against 0.3-2.3 for
   the 2x / 24-step rows (the 2x / 12-step row is itself worth only 0.0-0.7 there).
2. **In r the two are opposite below k ~ 0.6.** The finer mesh at a fixed step count WORSENS the phases: 1 - r x1.09-1.20 at 0.05-0.5
   for 12 steps, x1.18 at 24 steps, x1.44-1.50 with the a = 0.05 start at fid512; on the HR field the 12-step 2x mesh is x1.2-1.55 at
   0.2-1. The pair correction improves them at every band on both fields (x0.99-0.95 at fid512 0.1-0.5, never above 1.00) because it
   acts only on the windowed pairs below 2 cells and leaves the integrator's step error where it was. Above the crossing (k ~ 0.6-0.7 at
   fid512; k ~ 1.2 for the 12-step 2x mesh at HR) the mesh family wins r as well, by a wider margin (x0.69-0.79 at 1-1.5 against
   x0.86). On the HR field with 24 steps the 2x mesh dominates the correction in P AND r at every band (x0.52-0.97).
3. **What the correction is for, then:** it is the one option in this set that improves P and r together at the production spacing
   below k ~ 0.6 with no trade, and whose projected cost (fused kernel, +8-12% of the forward at M = 1) is an order of magnitude below
   the 2x mesh's 7-17x per Gpc^3. In its pure-JAX form it is 25x on the C = 512 forward, i.e. costlier than the 2x mesh for less P, which
   is why the fused kernel is a precondition (sec 10.7). For P alone at any cost, the 2x mesh with 24 steps and the a = 0.05 start is the
   record's answer and remains it.
4. **They are not alternatives for the same physics.** The finer mesh fixes the force law at 1-4 cells everywhere, including sec 10.1's
   +-4% ringing; the correction fixes it only below 2 cells and only for stencil neighbours inside the window. The combination (2x mesh +
   correction, the sCOLA-like configuration of GRAVITY_SPLIT_RESULTS plus sub-mesh pairs) cannot be run in this harness because convf
   is 1x only, and was not run.

### 10.9 Halo mass function and matched haloes (2026-10-30; `investigations/pp_hmf.py`, `pp_hmf_plot.py`, `pp_cluster_profile.py`, `pp_so_mass.py`; `figures/pp_hmf.png`)

**Method.** The SAME finder on truth and model: periodic FoF, b = 0.2 of the mean spacing, cKDTree + connected components
(`collapse_roc.build_fof_catalog_from_positions`, the HC2 machinery); floor 15 particles; m_p = Omega_m rho_crit dx^3 = 6.566e11 Msun/h
at 512^3 (so 1e13 = 15 particles, 1e14 = 152) and, for HR sim 0, 4.536e10 at 1024^3 (1e13 = 220): **HR sim 0 is a latin-hypercube
cosmology, Omega_m = 0.1755, sigma_8 = 0.664 (`Cosmo_params.dat`), not the fiducial -- a first version of this section used the fiducial
Omega_m for it and labelled the HR masses 1.8x too high; corrected 18:30.** Because R_200m depends only on M / rho_m = N dx^3, the
completeness rule below in units of R_200m / dx_force is unaffected by the cosmology; the mass labels are. Model positions come from the harness's new
`QH_SAVE_POS=path` (lattice-indexed final positions for ANY force path; the 2x-mesh `local` runs were rerun with it, bit-identical
spectra). fid512: whole box, truth = the HC2 cache. HR sim 0: FoF on the [100, 400]^3 Mpc/h sub-volume with a 4 Mpc/h pad, non-periodic,
counting haloes whose centre lies inside (the 400 Mpc/h version needs > 45 GB at the pair query; this jupyter job's limit is 56 GiB, and
the HR `local` harness run alone holds 46 GB, so nothing may run beside it). Matched haloes at fid512 use the same Lagrangian particles:
for every truth halo of >= 15 particles, the model group holding the plurality of its members; "recovered" = that group has >= 15
particles and >= 50% of the members, "dissolved" = it has < 15. **Caveat on the record:** HALO_COLLAPSE's "baseline finds 80.2% of the
haloes" was the OLD solver at RES_PM = 1024, a 2x force mesh (`model_pos_respm1024.npy`), not the production 1x mesh.
Records `results/pp_hmf_fid512.json`, `results/pp_hmf_hr0.json`, `results/pp_cluster_profile_fid512.json`, `results/pp_so_mass_fid512.json`;
catalogues `/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/fof_group_id_pp_*`; positions `/pscratch/sd/c/cjacobus/hyppm_runs/pp_phase0/pos_*.npy`.

**A. fid512 (dx = 1.95), cumulative FoF counts as a fraction of Quijote's** (truth: 547,962 / 167,149 / 37,738 / 6,640 / 405 haloes
above 1e13 / 3e13 / 1e14 / 3e14 / 1e15; 24.05% of the mass in haloes >= 1e13):

| run | >= 1e13 | >= 3e13 | >= 1e14 | >= 3e14 | >= 1e15 | mass fraction in haloes |
|---|---|---|---|---|---|---|
| 1x convf baseline (production) | 0.462 | 0.621 | 0.800 | 0.872 | 0.973 | 0.153 |
| pair corr. eps 0.6, M = 1, window | 0.554 | 0.772 | 0.823 | 0.835 | 0.926 | 0.172 |
| pair corr. eps 0.3, M = 4, window | 0.581 | 0.808 | 0.838 | 0.839 | 0.891 | 0.177 |
| pair corr. eps 0.6, M = 1, ALL pairs | 0.668 | 0.785 | 0.804 | 0.816 | 0.914 | 0.181 |
| pair corr. eps 0.6, M = 1, window, w = 4 (69% pair capture) | 0.550 | 0.783 | 0.869 | 0.863 | 0.928 | 0.175 |
| pair corr. eps 1.0, M = 1, window | 0.511 | 0.709 | 0.806 | 0.844 | 0.923 | 0.163 |
| 2x mesh, 12 steps | 0.824 | 0.907 | 0.988 | 1.025 | 1.002 | 0.219 |
| 2x mesh, 24 steps | 0.821 | 0.902 | 0.984 | 1.031 | 1.047 | 0.218 |

**B. fid512 matched haloes: median M_model / M_truth of the group holding each truth halo (fraction recovered)**, per truth mass bin:

| run | 1e13-3e13 (376,632) | 3e13-1e14 (133,231) | 1e14-3e14 (31,427) | 3e14-1e15 (6,263) | > 1e15 (409) | dissolved at 1e13-3e13 |
|---|---|---|---|---|---|---|
| 1x baseline | 0.32 (0.14) | 0.66 (0.61) | 0.88 (0.93) | 0.94 (0.98) | 0.98 (0.99) | 0.77 |
| pp eps 0.6, M = 1 | 0.40 (0.23) | 0.80 (0.84) | 0.88 (0.95) | 0.93 (0.97) | 0.97 (0.99) | 0.67 |
| pp eps 0.3, M = 4 | 0.44 (0.26) | 0.84 (0.88) | 0.89 (0.96) | 0.92 (0.97) | 0.96 (0.98) | 0.65 |
| pp eps 0.6, all pairs | 0.59 (0.37) | 0.81 (0.86) | 0.87 (0.95) | 0.92 (0.97) | 0.96 (0.99) | 0.55 |
| pp eps 0.6, w = 4 | 0.40 (0.23) | 0.83 (0.86) | 0.91 (0.97) | 0.94 (0.98) | 0.97 (0.99) | 0.67 |
| pp eps 1.0 | 0.35 (0.18) | 0.74 (0.76) | 0.87 (0.94) | 0.93 (0.97) | 0.97 (0.99) | 0.72 |
| 2x mesh, 12 steps | 0.82 (0.60) | 0.94 (0.94) | 1.00 (0.99) | 1.01 (0.99) | 0.99 (0.99) | 0.34 |
| 2x mesh, 24 steps | 0.81 (0.60) | 0.94 (0.94) | 1.00 (0.98) | 1.01 (0.99) | 1.01 (0.99) | 0.34 |

**C. HR sim 0 (dx = 0.98, m_p = 4.54e10), (300 Mpc/h)^3, cumulative counts as a fraction of the truth's** (truth: 30,059 / 14,414 /
3,668 / 915 / 134 / 21 haloes above 1.5e12 / 3e12 / 1e13 / 3e13 / 1e14 / 3e14 = 33 / 66 / 220 / 661 / 2204 / 6612 particles;
counting noise 0.6% at 1e13, 3% at 3e13, 9% at 1e14, 22% at 3e14):

| run | >= 1.5e12 | >= 3e12 | >= 1e13 | >= 3e13 | >= 1e14 | mass fraction (truth 0.185) |
|---|---|---|---|---|---|---|
| 1x convf baseline | 0.548 | 0.665 | 0.845 | 0.928 | 1.02 | 0.129 |
| pair corr. eps 0.3 Mpc/h, M = 1, window | 0.694 | 0.781 | 0.852 | 0.914 | 0.99 | 0.141 |
| 2x mesh, 24 steps (force mesh 0.49 Mpc/h) | 0.914 | 0.953 | 1.016 | 1.044 | 1.04 | 0.175 |

**D. Stacked CIC density around the truth's clusters (fid512 grids; ratio to the truth's shell mean, shells of one cell):**
above 1e15 (409 haloes) centre / 1-2 / 2-3 cells: baseline 0.770 / 0.925 / 1.388; pp eps 0.6 0.784 / 0.926 / 1.379; M = 4 0.785;
all pairs 0.784; w = 4 0.787; eps 1.0 0.779; 2x / 12 0.815 / 0.932 / 1.321; 2x / 24 0.853 / 0.955 / 1.242. 3e14-1e15 (6,263):
baseline 0.838 / 0.935 / 1.305; pp 0.857-0.866 / 0.94 / 1.25-1.28; 2x 0.90-0.91 / 0.97 / 1.16-1.18. Beyond 3 cells every run is
within 1-4% of the truth.

**Reading.**
1. **The force mesh sets the halo completeness, through R_200m / dx_force = (3 N / 800 pi)^(1/3) x dx / dx_force, on both sims and
   both cosmologies.** The fifteen (force mesh, mass) points of A and C lie on one curve: completeness 0.46 / 0.55 / 0.62 / 0.67 /
   0.80 / 0.85 / 0.87 / 0.93 / 0.97 / 1.02 at R_200m / dx_force = 0.26 / 0.34 / 0.38 / 0.43 / 0.57 / 0.64 / 0.82 / 0.92 / 1.22 /
   1.38 (fid512 1x: 1e13-1e15; HR 1x: 1.5e12-1e14), and the 2x-mesh runs fall on it too (fid512 2x: 0.82 / 0.91 / 0.99 at 0.52 / 0.76
   / 1.13; HR 2x: 0.91 / 0.95 / 1.02 at 0.68 / 0.86 / 1.28). **Rule: >= 95% complete from R_200m ~ 1.1 dx_force, 80-85% at
   0.55-0.65, ~65% at 0.4, ~50% at 0.3.** The matched masses follow the same variable: >= 0.9 of the truth from R_200m ~ 0.6-0.8
   dx_force (1e14 at 1.95: 0.88; 3e13-1e14 on the 2x mesh: 0.94). The record's mu-slope "ceiling rises with mass" (HALO_COLLAPSE) is
   this effect seen through a noisier statistic. Sec 10.11 isolates the lattice from the cosmology.
2. **The pair correction on the 1x mesh buys a third to a half of the gap to the 2x mesh below 1e14 and all of it at 3e13-1e14 in
   the matched mass.** At dx = 1.95 the 1e13 count goes 0.46 -> 0.55-0.58 (windowed) or 0.67 (all pairs) against 0.82 for the 2x
   mesh; at 3e13 0.62 -> 0.77-0.81 against 0.91; the matched 3e13-1e14 mass 0.66 -> 0.80-0.84 against 0.94, recovered 0.61 -> 0.84-0.88
   against 0.94. At dx = 0.98 (HR cosmology): 1.5e12 0.55 -> 0.69 (2x: 0.91), 3e12 0.67 -> 0.78 (0.95), 1e13 0.85 -> 0.85 (1.02). The all-pairs
   run's extra 0.11 at 1e13-3e13 says the delta 3 -> 10 window cuts the outskirts of the smallest forming haloes: the window should open
   lower (delta ~ 1-3) for the halo score, at the cost of more pairs. Sub-cycling (M = 4) and the wider stencil (w = 4) each add
   0.02-0.05 at 1e14 and below; the gentler eps = 1.0 loses 0.04-0.07.
3. **The cluster end loses 3-5% of the FoF counts above 3e14 and 1-2% of the matched FoF mass above 1e15 in EVERY pair-correction
   variant** (eps 0.3-1.0, M 1-4, w 3-4, windowed or not; w = 4 halves the loss at 1e14-3e14 and nothing changes it above 1e15),
   while the stacked profiles show the opposite of puffing: the central cell gains 2% (toward the 2x mesh's +6-11%) and the 2-3 cell
   shell, where the baseline is 30-40% too dense, moves toward the truth. The FoF loss is therefore in the sub-cell structure b = 0.2
   links through, not in the halo's mass. **The spherical-overdensity check settles it (E):** the mass inside the truth R_200m around
   the truth centres RISES with every pair-correction variant at 1e14-1e15 (0.74 -> 0.79-0.84 at 1e14-3e14, 0.84 -> 0.85-0.86 at
   3e14-1e15) and is unchanged above 1e15 (0.91 vs 0.91); the 2x mesh reaches 0.87 / 0.92 / 0.92-0.95. The 1x clusters are puffed
   (their FoF masses at 0.88-0.98 of the truth are b = 0.2 linking through the puffed outskirts), and the correction concentrates
   them. Judge the cluster end on SO masses, not FoF counts, from here on.

**E. Spherical-overdensity mass inside the truth's R_200m around the truth centres, median M_model / M_truth** (`pp_so_mass.py`; the
truth's own M(< R_200m) is 0.98-0.99 of its FoF mass):

| run | 1e14-3e14 (31,427) | 3e14-1e15 (6,263) | > 1e15 (409) |
|---|---|---|---|
| 1x baseline | 0.744 | 0.839 | 0.911 |
| pp eps 0.6, M = 1, window | 0.815 | 0.854 | 0.906 |
| pp eps 0.3, M = 4 | 0.813 | 0.850 | 0.904 |
| pp eps 0.6, all pairs | 0.809 | 0.853 | 0.906 |
| pp eps 0.6, w = 4 | 0.836 | 0.862 | 0.906 |
| pp eps 1.0 | 0.791 | 0.847 | 0.907 |
| 2x mesh, 12 steps | 0.869 | 0.918 | 0.916 |
| 2x mesh, 24 steps | 0.864 | 0.924 | 0.953 |
4. **The 2x mesh is complete above 1e14 at dx = 1.95 and above 1e13 at dx = 0.98**, 24 vs 12 steps makes no difference to counts or
   matched masses, and its remaining deficit at 1e13 on the 1.95 lattice (0.82) is the force mesh again (R_200m = 0.52 dx_force).

### 10.10 What it takes to resolve DESI-like host haloes

Host masses from this project's own calibrations (REALISTIC_HALO_MODEL): LRG log M_min = 13.33 at n = 3e-4 (hosts 2e13-1e14); BGS
M_r < -21.5 log M_min ~ 13.3-13.4 (similar); BGS_ANY at n = 4e-3 log M_min = 12.13 (hosts 1.3e12-1e13); ELG / QSO hosts ~ 1e12-3e12
(literature values, not calibrated here). Two requirements, both measured above: **mass**, >= 15-30 particles to be found at all
(REALISTIC_HALO_MODEL's HOD calibration sat on a 30-particle floor) and ~100 for a 10% mass; **force**, R_200m >= 1.1 dx_force for
>= 95% completeness, >= 0.55 dx_force for 80% (sec 10.9 reading 1). R_200m = 0.24 / 0.34 / 0.51 / 0.74 / 1.1 Mpc/h at 1e12 / 3e12 /
1e13 / 3e13 / 1e14.

| host mass | R_200m | dx_force for 95% / 80% | lattice for 30 particles per Gpc/h | cheapest configuration in our ladder, measured |
|---|---|---|---|---|
| LRG / BGS-bright, 3e13 | 0.74 | 0.67 / 1.35 | 512^3 (46 p) | 512^3 + 2x mesh: 0.91 at 3e13 (1x: 0.62; 1x + pair corr.: 0.77-0.81) |
| LRG floor, 1e13 | 0.51 | 0.47 / 0.93 | 768^3 (51 p) | 1024^3 + 2x mesh (0.49, R/dx 1.05): ~1.0 (HR 2x reads 1.02 at R/dx 1.28, 0.95 at 0.86); a 0.98 force mesh (R/dx 0.52): 0.82 (fid 2x measured); 1x at 1.95: 0.46 (+ pair corr. 0.55-0.67) |
| BGS_ANY, 1.3e12-3e12 | 0.26-0.34 | 0.24-0.31 / 0.47-0.62 | 1024^3 marginal (16-37 p), 1536^3 (41-123 p) | 1024^3 + 2x mesh (R/dx 0.53-0.70): 0.80-0.91 by the rule (HR 2x: 0.91 at 0.68); 95% needs a 0.25 force mesh = 4x on 1024^3 or 2x on 2048^3 |
| ELG / QSO, 1e12 | 0.24 | 0.22 / 0.44 | 1536^3 (41 p) | 1536^3-2048^3 particles with a 2x mesh: not in the ladder; the field-level tracer is the model |

Cost on the same footing (dynamics per Gpc^3 of lightcone, one A100): production 512^3 / 1x / 12 steps convf 3.1 s; 1024^3 / 1x / 12
(the HR baseline, 8 chunks of C = 512) 36 s; 1024^3 / 2x / 24 (`local`, 64 chunks of C = 256) 783 s. So **resolving the LRG host mass
scale (>= 3e13 at 90%, >= 1e13 at 80%) costs the 2x force mesh on the production lattice, 7x the dynamics (GRAVITY_SPLIT_RESULTS'
12-step figure), and the pair correction in its present form gets to 3e13 but not to 1e13; resolving 1e13 at 95% or BGS_ANY hosts at
80-90% needs the 1024^3 lattice with a 0.49 Mpc/h force mesh, 8x the particles and ~250x the dynamics of production, and ELG / QSO hosts
need 1536^3-2048^3 particles per Gpc/h.** Below ~1e13 the hosts stay field-level (HEFT / S3) tracers, as REALISTIC_HALO_MODEL already
concluded for levels 0-3; the pair correction's job, if it is built, is the 1e13-1e14 decade on the production lattice, where it must
first close the all-pairs (Eulerian) gap and the window's lower edge.

### 10.11 The 1024^3 lattice against the production 512^3 lattice, like for like (2026-10-30; `investigations/pp_hr0_make_res512.py`, `pp_res_compare_plot.py`; `figures/pp_res_compare.png`, `results/pp_res_compare_cost.json`)

**Why a new run.** The record's dx = 0.98 tier is Quijote latin_hypercube_HR sim 0, a cosmology with Omega_m = 0.1755 and sigma_8 =
0.664, against the fiducial's 0.3175 / 0.834, so every "dx = 0.98 vs dx = 1.95" statement in the record (CLAUDE.md, GRAVITY_SPLIT_RESULTS)
compares resolution AND nonlinearity at once. The clean test: the SAME HR sim 0 phases on a 512^3 lattice. The harness's 1024-lattice
inputs were Fourier-truncated to the 512 band and sampled on the 512 lattice (exact band-limited restriction, the sanctioned way), 2LPT
recomputed from the truncated psi_1 as the harness's prep does, the truth density truncated the same way (`delta_true_512`); tag suffix
`_r512`. The truth therefore keeps the sub-lattice sampling a 512^3 run cannot have, which is the point: this is accuracy against a
converged universe, not against a same-sampled Gadget run as the fiducial comparisons are. Absolute checks: std(delta_L) 1.58 on the
512 lattice vs 1.93 on the 1024 (band limit); truncated truth sigma 4.29, skew +43, max 3055. Four forwards, all 12 steps from a = 0.1,
one A100: 512 / 1x (convf, 1 chunk of C = 512), 512 / 2x (local, 8 x C = 256), 1024 / 1x (convf, 8 x C = 512), 1024 / 2x (local,
64 x C = 256); FoF on the same (300 Mpc/h)^3 sub-volume for all (1e13 = 28 particles on the 512 lattice, 220 on the 1024).

**Spectra against the truncated 1024^3 truth (P / P - 1 in %, then 1 - r), bands 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75 / 0.75-1:**

| run | P - 1 | 1 - r | haloes found at 1e13 / 3e13 / 1e14 | dynamics per Gpc^3 | GPU peak per chunk |
|---|---|---|---|---|---|
| 512^3, 1x (production geometry) | -1.58 / -3.68 / -8.02 / -15.7 / -24.7 | 3.0e-5 / 1.3e-4 / 7.1e-4 / 3.2e-3 / 1.0e-2 | 0.50 / 0.72 / 0.97 | 3.1 s (1 x C = 512) | 20.8 GiB |
| 512^3, 2x mesh | -0.57 / -0.99 / -2.08 / -4.64 / -8.11 | 2.9e-5 / 1.1e-4 / 4.5e-4 / 1.6e-3 / 5.3e-3 | 0.94 / 0.99 / 1.07 | 57.6 s (8 x C = 256) | 20.6 GiB |
| 1024^3, 1x | -0.42 / -1.12 / -2.73 / -5.99 / -10.4 | 2.6e-5 / 8.9e-5 / 3.1e-4 / 1.0e-3 / 2.6e-3 | 0.85 / 0.93 / 1.02 | 24.7 s (8 x C = 512) | 20.8 GiB |
| 1024^3, 2x mesh | -0.56 / -1.09 / -2.41 / -5.30 / -9.04 | 2.7e-5 / 1.1e-4 / 4.4e-4 / 1.6e-3 / 3.9e-3 | 1.02 / 1.04 / 1.04 (24 steps) | 461 s (64 x C = 256) | 20.6 GiB |

Cost footing: compiled per-chunk dynamics (TIMEREP for convf; the group-5 line, output assembly included, for local) times chunks per
Gpc^3, one A100-80GB; the 1024 rows reuse the per-chunk numbers of the same chunk geometry measured on the 512-lattice runs (a chunk's
cost and GPU peak depend on C, not on the lattice). GPU peaks are nvidia-smi samples of the harness under the platform allocator;
the production mosaic's C = 512 chunk is 68.7 GiB because it also carries the IC synthesis, the tracer and the adjoint. Host RSS:
25 GB (512 / 1x), 11 GB (C = 256 runs), 53 GB (1024 / 2x: the harness stages every chunk's 2LPT windows at once; a harness property).
Fiducial 512^3 references (grey in the figure): 1x -0.91 / -2.74 / -6.68, 1 - r 2.7e-4 / 7.9e-4 / 2.3e-3.

**Reading.**
1. **Against a converged truth the production geometry is worse than the fiducial comparisons say** (-1.6 / -3.7 / -8.0% at 0.1-0.5
   instead of -0.9 / -2.7 / -6.7%): the same-sampled Gadget truth hides the sub-lattice sampling a 512^3 run lacks, and this is in the
   milder cosmology.
2. **The record's phase floor is the cosmology, not the lattice.** Every fiducial 512^3 variant sits at 1 - r = 2.7e-4 at k = 0.1-0.2,
   which CLAUDE.md and GRAVITY_SPLIT_RESULTS attribute to particle sampling because the HR runs gave 2.6e-5. The 512 lattice on the HR
   phases gives 3.0e-5: the 1024 lattice buys 15% in phases at 0.1-0.2, 1.5x at 0.2-0.3, 2.3x at 0.3-0.5 and 3-4x above. The 10x gap
   between the fiducial 512^3 and the HR 1024^3 numbers is the nonlinearity of the fiducial cosmology (sigma_8 0.834 vs 0.664). **Correct
   the record where it is cited.**
3. **For power and the halo count the 2x mesh on the production lattice beats the 1024^3 lattice at 1x**: -0.57 / -0.99 / -2.08% vs
   -0.42 / -1.12 / -2.73% at 0.1-0.5, 94% vs 85% of the 1e13 haloes, 99% vs 93% at 3e13, at 2.3x its cost (58 vs 25 s per Gpc^3) and
   the same GPU footprint per chunk. The 1024 lattice wins the phases above k ~ 0.3 (1.4-2x), the particles per halo (220 vs 28 here;
   122 vs 15 in the fiducial cosmology: what an HOD or painted tracer needs), and the mass function below 5e12 (55% at 1.5e12, where
   the 512 lattice has nothing). The 2x mesh on the 1024 lattice at 12 steps buys nothing more in P below k = 0.5 and costs phases
   (the early-fine-mesh discreteness of PM_CONVOLUTION_DESIGN); with 24 steps it completes the mass function to 1e13 at 461+ s per Gpc^3.
4. So the ladder, per Gpc^3 and one GPU: production 3 s; 2x mesh 58 s (power and halo counts at the LRG scale, no new particles); 1024^3
   25 s (phases, host sampling, the 1e12-1e13 decade at 55-85%); both together ~460 s. Which one the galaxy cross-correlation wants
   depends on the tracer: a field-level tracer (HEFT, S3) wants the phases, i.e. 1024^3 at 1x; a painted / HOD tracer wants the hosts
   resolved AND sampled, i.e. 1024^3 with the late 2x mesh. Not measured here: the mosaic's gradient at 1024^3 (the forward / gradient
   ratio is 1.66 at C = 512 in the mosaic) and any inference run.

### 10.12 Can the 1024^3 / 1x forward be made cheaper? Levers measured and sized (2026-10-30 evening, HR sim 0, one A100-80GB)

**Where a C = 512 chunk spends its time today** (HEFT lite, current defaults; PM_CONVOLUTION_DESIGN "Accelerating the convf default",
GRAVITY_SPLIT_RESULTS "IC generation and its adjoint" / "HEFT chunk, IC stage"): forward 7.4 s, gradient 12.3 s (7.14 / 11.28 with both
opt-in Pallas kernels). The 12-step scan is 3.1 s of the forward (compiled, 0.26 s per step) and ~7.5 s of the gradient (the C = 256
profile's 34 ms acceleration and 78 ms acceleration + VJP per step, x8); the IC stage ~2.5-3 s forward and ~3.5 s gradient (pass 2
0.9 s, coarse levels 1.6 s, pass-2 adjoint 2.1-2.9 s, coarse adjoints ~0.45 s); the per-epoch B_k precompute ~1.2 s forward plus its
adjoint; painting and the output fold ~0.5 s. At 1024^3 per Gpc^3 all of it is x8 (8 chunks): ~59 s forward, ~98 s gradient per Gpc^3
per GPU; the harness's compiled dynamics alone is 25 s.

**Measured (1024^3, 1x, HR phases; `results/quijote_hr_matched_0_b24_g8_{np8_,}convf_c512{_rlo2.0,}_lp2.json`):**

| lever | compiled scan per chunk | P - 1 at 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75 | 1 - r vs 12 steps |
|---|---|---|---|
| 12 steps (default) | 3.09 s | -0.42 / -1.12 / -2.73 / -5.99% | 1 |
| 8 steps (`QH_NP=8`) | 2.08 s (-33%) | -0.52 / -1.41 / -3.53 / -7.68% | x1.15 / 1.3 / 1.7 / 2.0 |
| 2.9h-4.0h Gaussian off the fine mesh (`QH_SR_RLO=2.0`) | 2.84 s (-8%) | -0.42 / -1.12 / -2.73 / -6.01% | 1.00 |

Unlike the production lattice, where 24 steps changed nothing (GRAVITY_SPLIT_RESULTS "The production spacing"), the finer force at
dx = 0.98 uses its time resolution: 8 steps is a trade (0.1-1.7 points of P and 1.2-2x in 1 - r for -13% of a chunk forward and
~-20% of its gradient), not a free third. The coarser short-range kernel is free here (<= 0.04 points, above k = 0.5 only; the
record's fid512 figure was -0.04 to -0.07 points at 0.2-0.5).

**Sized from the record, not measured today** (per C = 512 chunk, so per Gpc^3 at 1024^3 the same fractions):
* Free now: both Pallas kernels (-4% / -9%), `QH_SR_RLO=2.0` (-3% / -5%), the BFC allocator where the configuration fits (the
  record's HEFT chunk: gradient -10%). Together ~-10% forward / ~-20% gradient.
* The LPT baseline carrying more: B_k from COARSE Lagrangian blocks (PM_CONVOLUTION_DESIGN "Where B_k comes from", Phase 2: 4^3
  lattice points displaced by their block-mean 2LPT displacement, 64x fewer deposits), designed, not built: ~-1 s of the forward and
  the matching adjoint, ~-14% / ~-8%. The analytic smoothed-LPT potential is ruled out (1e-2 at z = 0, same section). A later 2LPT
  start is the wrong direction at this spacing (the a = 0.05 amendment of hyppm-late-2lpt-start); schedule shapes other than uniform
  in D were measured worse. COLA-style residual integration is what BullFrog already is.
* A coarser force in the early steps (the 2.9h-4.0h Gaussians, or the whole fine level, dropped for steps 1..K; the inverse of
  `QH_MFSW`): not implemented; by the mesh-switch mechanism expect phases to improve and power to drop a few tenths of a point;
  saves up to K/12 x 60% of the scan's convolution share (~-15% of the scan at K = 6).
* The gradient's atomic 3-channel scatter in the gather VJP (17.7 of 78 ms per reverse step at C = 256, 23%): a segmented
  reduction could halve it, ~-1.5 s of 12.3. A per-step force cache for the backward (-34 of 78 ms per step, ~-3 s of 12.3) needs
  2.1 GB per step at C = 512: fits for ~5 steps beside the 69 GiB peak, or all 12 in bf16 (untested).
* IC stage: hand-transposed coarse adjoints (-0.45 s), pass-2 VJP without the forward recompute (-1.5-2 s, net-neutral when tried
  under the platform allocator; retest under BFC with the Pallas synthesis).
* Structural: the buffer fraction (576 / 512)^3 = 1.42 cannot shrink (a bigger C does not fit 80 GB); more GPUs are throughput,
  not latency.

**Sum, if all of the above land:** forward 7.4 -> ~5.5 s, gradient 12.3 -> ~8 s per chunk, i.e. ~45 s / ~65 s per Gpc^3 per GPU at
1024^3 (-25% / -35%). The 8x in particles is the floor: nothing in the graph brings the 1024^3 lattice below ~5x the production
forward without giving up either particles or steps, and the step count is now measured to matter at this spacing.

### 10.13 Step spacing, and how a lightcone should use it (2026-10-30 evening; harness `QH_ZEND`, `CH_SCHED`; `investigations/pp_sched_plot.py`, `pp_fid512_truth_z.py`, `pp_hr0_truth_z1.py`; `figures/pp_sched.png`)

**New in the harness:** `QH_ZEND=z` ends the dynamics at a = 1 / (1 + z) (set in `chunk_hmc_mosaic` so the schedule follows), tags
the record `_z{z}` and compares against `delta_true_{RES}_z{z}.npy`; `CH_SCHED=lc:k1:k2:a_c` passes through (two uniform-in-D segments,
tag `_schedlc-k1-k2-a_c`). Truths: fid512 z = 0.5 / 1 from the Quijote `disp_z{0.5,1.0}.npy` through the harness's own deposit
(sigma 4.56 / 3.12, skew +31.5 / +23.8); HR sim 0 z = 1 from `snapdir_002`. All runs 2LPT from a = 0.1, convf, one C = 512 chunk.

**A. fid512 (dx 1.95): the state at z = 0.5 and z = 1 is converged at 4 steps** (P - 1 / 1 - r at 0.1-0.2 / 0.3-0.5 / 0.75-1):

| end | steps | 0.1-0.2 | 0.3-0.5 | 0.75-1 |
|---|---|---|---|---|
| z = 0 (production) | 12 | -0.91% / 2.7e-4 | -6.68% / 2.3e-3 | -22.98% / 1.7e-2 |
| z = 0.5 | 12 / 8 / 6 / 4 | -0.93 / -0.94 / -0.95 / -1.00% ; 2.7 / 2.8 / 2.9 / 3.1e-4 | -6.34 / -6.32 / -6.33 / -6.39% ; 2.3 / 2.3 / 2.4 / 2.6e-3 | -19.98 / -19.74 / -19.48 / -18.96% |
| z = 1 | 8 / 6 / 4 | -1.00 / -1.00 / -1.01% ; 2.8 / 2.9 / 3.0e-4 | -6.54 / -6.52 / -6.50% ; 2.3 / 2.4 / 2.5e-3 | -20.15 / -20.05 / -19.75% |

Four steps to z = 1 (dD = 0.12 per step) read within 0.01 points and 10% in 1 - r of eight; four steps to z = 0.5 within 0.07 points of
twelve. The deficit is the mesh at every end epoch. **On the production lattice the 12 steps exist for the lightcone crossing
interpolation, not for the state** (GRAVITY_SPLIT_RESULTS "Late 2LPT start and step schedules": the snapshot converged at 4-6, the
lightcone +0.4 / +1.9 / +5% at 8 steps and +1.1 / +4.6 / +12% at 6, excess high-k power from crossings interpolated within big steps).

**B. Shape at a fixed count** (`lc:k1:k2:a_c`): z = 0, 12 steps, early-dense lc:8:4:0.5: -0.89 / -2.70 / -6.59 / -13.63 / -22.52% vs
uniform -0.91 / -2.74 / -6.68 / -13.85 / -22.98 (0.02-0.46 points BETTER at every band, phases identical); z = 0.5, 10 steps: uniform
-0.94 / -6.33 / -19.90, coarse-then-fine lc:6:4:0.5 -0.95 / -6.42 / -20.21, lc:4:6:0.5 -1.00 / -6.60 / -20.62 at 0.1-0.2 / 0.3-0.5 /
0.75-1. The state is insensitive to the shape within 0.3 points at this spacing; what the record found WORSE (lc:2:4, lc:1:5) was
starving the early segment below ~4 steps, which A reproduces as the 4-step floor.

**C. The lightcone arithmetic** (fiducial growth table, 12 uniform-in-D production steps of dD = 0.0728 D(1)): a 1 Gpc/h chunk's
crossing range spans only ~2 of them wherever it sits (far z = 0.3 -> near 0: 2.0 steps; 0.55 -> 0.2: 2.1; 0.8 -> 0.4: 2.0; 1.0 ->
0.5: 2.2; 1.6 -> 1.0: 1.8), and every step after the chunk's nearest crossing is spent on nothing: 12% of the dynamics for a chunk
whose near edge is at z = 0.2, 17% at 0.3, 27% at 0.5, 45% at 1.0 (the mosaic runs every chunk to a = 1 today).

**D. What "optimal" looks like for a lightcone chunk, from A-C:** a per-chunk schedule of 4-6 uniform-in-D steps from a = 0.1 to
the chunk's FAR crossing epoch (the state is converged there, A), then 4-6 steps across its crossing range (2-3x finer than production
where the interpolation error lives: the record's 12 -> 8 -> 6 lightcone excess is that error's step dependence), stopping at the NEAR
crossing. For a chunk at z = 0.5-1.0 that is ~8-10 steps instead of 12 with 2-3x finer crossing resolution; the nearest chunk gets its
10 steps with the fine ones in the last 0.15 of D. Expected: the 8-step lightcone's cost with better than the 12-step lightcone's
crossing excess, and the far chunks cheaper still. Implementation: the step weights are per-step scalars already resolved outside
the trace (`bullfrog.resolve` / `run_steps`), so a per-chunk schedule is per-chunk data of a common length (chunks that end early pad
with no-op steps, alpha = 1, beta = 0, zero drifts; the crossing root finder must skip zero-length brackets); `bullfrog_schedule_segments`
builds the two segments. NOT measured here: the lightcone itself (no lightcone truth on this node; the record's 24-step mosaic reference
is the gate, `gate_lc_speed_equivalence.py compare lc24vs*`), and the HR sim 0 z = 1 pair on the 1024 lattice is in the next paragraph.

**E. The 1024 lattice keeps the production spacing in D, no finer.** HR sim 0 to z = 1 (truth from `snapdir_002`, sigma 3.49, skew +57):
12 steps (dD = 0.040 per step) -0.36 / -0.84 / -1.75 / -3.52% at 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75, 1 - r 2.8e-5 / 1.0e-4 /
3.0e-4 / 7.9e-4; 6 steps (dD = 0.081, the production spacing) -0.39 / -0.89 / -1.83 / -3.66%, 1 - r within 7%: 0.03-0.15 points.
Against sec 10.12's z = 0 pair (12 steps dD 0.073: reference; 8 steps dD 0.109: 0.1-1.7 points and 1.2-2x in 1 - r), the rule is
**dD <= ~0.08 per step at dx = 0.98 and dD <= ~0.12-0.16 at dx = 1.95** (4 steps to z = 0.5 or z = 1 in A), independent of the end
epoch. So for a lightcone on the 1024 lattice the coarse segment keeps today's spacing (the saving there is only the early stop,
12-45% per chunk by C) and the fine segment adds 2-4 steps across the crossing; on the production lattice the coarse segment can be
4-6 steps to the far crossing as in D.

## 11. Phase 1 (2026-11-02): the fused kernels, and what the correction can and cannot do at the 1x mesh

User: "continue investigating the P3M in halos, fuse the kernel and experiment with if it is possible to improve this at 1x mesh".
Code: `hyppm/gravity/pp_pallas.py` (the Lagrangian stencil as a Pallas / Triton kernel, forward + explicit VJP), `hyppm/gravity/pp_list.py`
(the Eulerian cell list, all pairs within r_cut, forward + explicit VJP), harness switches `QH_PP_KERNEL=pallas` / `QH_PP_LIST=1`
(`QH_PP_CELL` = list cell in dx), gates `investigations/gate_pp_pallas.py` / `gate_pp_list.py` (`results/gate_pp_{pallas_w3,list}.json`),
chains and logs `/pscratch/sd/c/cjacobus/hyppm_runs/pp_phase1/`.

### 11.1 The fused stencil kernel (`pp_pallas.py`)

One program per (4, 8, 32) tile of the lattice; every offset is one masked tile load of x (3 channels) and w at that offset (the
(2w + tile) halo stays in L1 / L2), the pair arithmetic in registers, `Delta_F` as a UNIFORM table on [0, r_cut] (512 points, resampled
from `pp.load_table`'s output) read as a gather, zero beyond r_cut. The VJP is the design's explicit pair sum (sec 4) with the table's
segment slope as f', so it is the exact derivative of the forward's interpolant; it also returns the window cotangent `g_w`. Pallas on
the Triton backend supports the gather and dynamic `fori_loop`s (checked first; `Mosaic GPU` does not compile on sm_80).

| gate (L = 64 clustered lattice, w = 3) | value |
|---|---|
| forward vs pure JAX, same uniform table (float64 reference) | rms rel 2.2e-7, max rel 4.4e-7 |
| forward vs pure JAX with the ORIGINAL coarse table | rms rel 1.5e-4 (the resampling, not the kernel) |
| momentum, sum dA / sum abs dA | 1e-9 per axis |
| VJP wrt x vs autodiff of the pure-JAX stencil, same table | rms rel 1.7e-4, max rel 4.4e-3 (node-straddling pairs) |
| VJP wrt x vs autodiff with the coarse table | rms rel 1.8e-2: the coarse table's SLOPES differ (30 log-spaced nodes); the fine uniform table is the better Delta_F |
| VJP wrt w | rms rel 2.2e-7 |

| cost, one A100-80GB, float32 (first tile (4, 8, 32) / 4 warps -> default (2, 8, 64) / 8 warps after the sweep below) | kernel forward | kernel VJP | pure JAX forward |
|---|---|---|---|
| L = 304 (C = 256 + 24, 28M) | 0.063 -> 0.051 s | 0.158 -> 0.097 s | 1.97 s (38x) |
| L = 560 (C = 512 + 24, 176M) | 0.393 -> 0.304 s | 0.986 -> 0.577 s | 12.3 s (record, 40x) |

1.5e11 pair evaluations per second at w = 3 (342 offsets); w = 4 (728) and w = 5 (1330) scale linearly. In the harness the Phase 0
run (w = 3, eps 0.6, M = 1, steps 7-12) goes from 78 s to **5.9 s compiled forward per chunk against 3.1 s without the correction**
(6 evaluations x 0.39 s + the density window); the record's "+8-12% at M = 1" projection was optimistic by ~3x (the tile sweep below).

### 11.2 The Eulerian cell list (`pp_list.py`)

Per BullFrog step: cell id on a cubic grid of spacing `cell` (= r_cut by default; `QH_PP_CELL` adds a skin), inactive particles
(w = 0) keyed last, one `argsort`, cell starts by `searchsorted`. Kernel: one program per cell, its particles in tiles of 32, each of
the 27 neighbour cells' particles in tiles of 32 (dynamic trip counts), the (32, 32) pair tile in registers; the self pair has d = 0
and contributes exactly 0; every pair is visited from both sides, so momentum is exact. Explicit VJP of the same structure.
**Trap found by the gate: a `pallas_call` output is uninitialised memory where no program writes** -- the inactive tail passed the
forward gate by luck and failed the VJP gate (15% rms); the wrapper now zeroes it (`g_w` on inactive particles is returned as 0,
exact for any clipped-smoothstep window since dw/d(state) = 0 there).

| gate (N = 6000 in a 40 Mpc/h box, half in 6 tight clumps, 5.5e5 pairs within r_cut) | value |
|---|---|
| forward vs brute-force O(N^2) pair sum (float64) | rms rel 1.3e-6, max rel 4.0e-6 |
| momentum | 4e-9 |
| VJP wrt x vs brute-force autodiff | rms rel 1.3e-5, max rel 1.1e-4 (all-active tight clumps: 5e-4 / 3e-3, float32 cancellation in the near-pair Jacobian) |
| VJP wrt w (active particles) | rms rel 1.5e-6 |

### 11.3 The stencil experiments the pure-JAX cost forbade (fid512 harness, one C = 512 + 24 chunk, convf, CIC source, 12 steps)

Gain in points of P over the production baseline (-0.91 / -2.74 / -6.68 / -13.85 / -22.98 / -38.87% at 0.1-0.2 / 0.2-0.3 / 0.3-0.5 /
0.5-0.75 / 0.75-1 / 1-1.5) and 1 - r as its ratio to the baseline's; window = density smoothstep 3 -> 10 unless noted; `t_dyn` = the
harness dynamics time (first call, includes compile; the compiled forward per chunk is in the logs):

| run | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | compiled fwd |
|---|---|---|---|---|---|---|---|
| R0 w3 eps 0.6 M1 steps 7-12 (= the Phase 0 record, to the digit) | +0.14 0.992 | +0.38 0.981 | +0.95 0.951 | +2.18 0.919 | +4.02 0.898 | +7.90 0.869 | 5.9 s |
| R1 w4 eps 0.6 M1 | +0.17 0.991 | +0.46 0.979 | +1.14 0.947 | +2.61 0.915 | +4.82 0.893 | +9.54 0.857 | 8.5 s |
| R2 w5 eps 0.6 M1 | +0.19 0.992 | +0.49 0.980 | +1.20 0.951 | +2.75 0.922 | +5.19 0.899 | +10.55 0.854 | 12.4 s |
| R3 w4 eps 0.3 M4 | +0.19 0.991 | +0.47 0.980 | +1.07 0.953 | +2.29 0.930 | +4.22 0.913 | +8.93 0.879 | 23 s |
| R4 w4 eps 0.2 M8 | +0.23 0.989 | +0.59 0.975 | +1.42 0.939 | +3.10 0.906 | +5.62 0.881 | +11.10 0.839 | 43 s |
| **R5 w4 eps 0.3 M4 steps 5-12** | +0.23 0.988 | +0.59 0.972 | **+1.48 0.930** | +3.34 0.886 | +6.07 0.857 | +11.51 0.821 | 30 s |
| R6 w4 eps 0.3 M4, window 2 -> 6 | +0.21 0.990 | +0.52 0.976 | +1.15 0.943 | +2.38 0.914 | +4.29 0.896 | +8.94 0.863 | 23 s |
| R7 w4 eps 0.3 M4, no window (all pairs) | +0.29 0.990 | +0.67 0.975 | +1.40 0.938 | +2.72 0.904 | +4.73 0.881 | +9.61 0.845 | 23 s |
| R8 w5 eps 0.3 M4, r_cut 3 dx | +0.18 0.995 | +0.41 0.992 | +0.89 **0.985** | +1.97 0.978 | +3.96 0.959 | +9.27 0.903 | 39 s |
| for scale: 2x mesh + 24 steps (record) | +0.67 | +1.98 | +4.65 | +9.2 | +14.4 | -- | 17x dynamics |

**Reading.**
1. **Widening the Lagrangian stencil saturates**: w = 3 -> 4 -> 5 gives +0.95 -> +1.14 -> +1.20 at 0.3-0.5 for 1x -> 2.1x -> 3.9x the
   cost. The 46% of |Delta_F|-weighted pairs the w = 3 stencil misses (sec 10.2) are not recovered by reaching 5 cells in Lagrangian
   space: they are Eulerian neighbours from distinct Lagrangian regions (infall, mergers). That is the list's job (11.4).
2. **The sub-cycle buys phases, not power, at fixed eps-M impulse**: R3 (eps 0.3, M = 4) equals R1 (eps 0.6, M = 1) in P and is
   better in r at every band (0.930 vs 0.915 at 0.5-0.75). Pushing to eps 0.2 / M = 8 gains +0.3 points more at twice the cost.
3. **Starting two steps earlier (steps 5-12, a > 0.38) is the cheapest gain: +0.4 points at 0.3-0.5 and better r at every band** (R5 vs
   R3): the haloes that matter form before step 7. The window keeps the early-step lattice force off, so an even earlier start costs
   only evaluations (11.5).
4. **The window loses little**: the all-pairs run (R7) is +0.33 over the windowed R3 at 0.3-0.5 for the same cost here (the stencil
   evaluates every offset regardless); a wider window (2 -> 6) recovers a quarter of that.
5. **r_cut = 3 dx is a different trade**: the power gain drops (+0.89) but 1 - r improves 3x more (0.985 vs 0.953 at 0.3-0.5, 0.978 vs
   0.930 at 0.5-0.75). Delta_F between 2 and 4 cells is the mesh force's +-4% ringing (sec 10.1): correcting it de-rings the mesh
   force, which is what the phases see, while part of the r_cut = 2 "power gain" was the ringing left in. For inference, r is the
   quantity that matters (CLAUDE.md: never judge on P alone); the ringing range belongs in the correction.
6. **Ceiling of the stencil at this mesh: ~+1.5 points of +4.65 at 0.3-0.5** (a third of the 2x-mesh gain), +3.3 of +9.2 at 0.5-0.75.

### 11.4 The Eulerian list: all pairs, and the start step (same harness; list cell = r_cut, rebuilt at every evaluation)

| run | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | sigma(delta) | compiled fwd |
|---|---|---|---|---|---|---|---|---|
| L1 list eps 0.3 M4 steps 7-12 | +0.13 1.018 | +0.27 1.052 | +0.56 **1.096** | +1.70 1.083 | +4.37 1.020 | +11.21 0.896 | 5.80 | 48 s |
| L2 list eps 0.3 M4 steps 5-12 | +0.27 0.991 | +0.69 0.979 | +1.74 0.942 | +4.21 0.887 | +8.11 0.835 | +15.89 0.761 | 5.97 | 54 s |
| L3 = L2 with r_cut 3 dx | +0.26 0.991 | +0.68 0.979 | +1.73 0.943 | +4.17 0.888 | +8.05 0.836 | +15.83 0.762 | 5.97 | 56 s |
| L9 = L2 with r_cut 4 dx | +0.27 0.991 | +0.69 0.978 | +1.76 0.941 | +4.23 0.886 | +8.12 0.833 | +15.87 0.759 | 5.97 | 73 s |
| L7 = L3 from step 3 | +0.27 0.989 | +0.71 0.975 | +1.77 0.940 | +4.19 0.889 | +8.07 0.837 | +15.96 0.759 | 5.97 | 62 s |
| L8 = L3 from step 1 | +0.27 0.989 | +0.71 0.975 | +1.77 0.940 | +4.19 0.890 | +8.07 0.837 | +15.96 0.759 | 5.97 | 64 s |
| L6 = L3 with window 2 -> 6 | +0.29 0.990 | +0.74 0.973 | +1.81 0.927 | +4.26 0.862 | +8.08 0.806 | +15.66 0.735 | 5.95 | 78 s |
| L5 = L2 with no window (all pairs) | +0.42 0.987 | +0.99 0.965 | +2.24 0.904 | +4.83 0.827 | +8.76 0.764 | +16.49 0.691 | 5.99 | 349 s |
| **L4 list eps 0.2 M8 steps 5-12** | +0.35 0.984 | +0.93 0.962 | **+2.42 0.910** | **+5.68 0.845** | **+10.45 0.790** | +19.23 0.718 | **6.10** | 108 s |
| L10 list eps 0.6 M1 steps 5-12 (8 evaluations) | +0.23 0.990 | +0.59 0.977 | +1.52 0.942 | +3.63 0.900 | +6.95 0.860 | +13.50 0.795 | 5.85 | 17 s |
| R10 stencil w4 eps 0.6 M1 steps 5-12 (8 evaluations) | +0.18 0.990 | +0.49 0.976 | +1.25 0.938 | +2.87 0.900 | +5.24 0.874 | +9.91 0.841 | 5.69 | 10.3 s |
| R9 stencil w4 eps 0.3 M4 from step 3 | +0.23 0.988 | +0.62 0.970 | +1.55 0.926 | +3.49 0.880 | +6.31 0.850 | +11.89 0.813 | 5.80 | 37 s |
| truth (Quijote) | | | | | | | 6.90 | |

Figure: `figures/pp_phase1_pk_r.png` (`investigations/pp_phase1_plot.py`).

**Reading.**
1. **The full pair set is worth +0.3 to +0.9 points over the best stencil at the same settings** (L2 vs R5: +1.74 vs +1.48 at 0.3-0.5,
   +4.2 vs +3.3 at 0.5-0.75, +8.1 vs +6.1 at 0.75-1) with equal or better phases -- the 46% of pairs the stencil misses are real force.
2. **The correction must be on before the haloes relax under the mesh force.** With the full list switched on at step 7 (a > 0.46; L1)
   the phases get WORSE than the baseline (1 - r x1.05-1.10 at 0.2-0.75) for a quarter of the power gain: haloes that formed under the
   softer mesh force are re-kicked by the Newtonian pair force. From step 5 (a > 0.38) the transient is gone, and steps 3 or 1 change
   nothing (L7, L8 = L3 to 0.04 points): the window keeps the lattice force off until collapse, as designed. The Phase 0 stencil at
   step 7 did not show the transient because it carried half the pairs.
3. **r_cut beyond 2 dx is immaterial with the full list** (L3, L9 = L2), unlike the stencil's r_cut = 3 (sec 11.3 item 5): the
   stencil's partial de-ringing was an artefact of partial pair capture.
4. **The best accuracy at the 1x mesh: eps 0.2, M = 8, steps 5-12 (L4): -6.68 -> -4.26% at 0.3-0.5, -13.85 -> -8.17% at 0.5-0.75,
   -22.98 -> -12.53% at 0.75-1, 1 - r x0.91 / 0.85 / 0.79, the one-point sigma 5.19 -> 6.10 (truth 6.90).** That is 52% of the
   2x-mesh + 24-step power gain at 0.3-0.5 and 62-73% above, with phases improving where the finer mesh degrades them. The window costs
   +0.7 points against all pairs (L5) at 3x the time; a wider window (2 -> 6) takes +0.1 of that back.
5. **The cheap end of the frontier**: eps 0.6, M = 1, 8 evaluations: list +1.52 (17 s), stencil w4 +1.25 (10.3 s), against +0.95 at
   5.9 s for the Phase 0 setting -- the start step (5 instead of 7) is the better use of the first evaluations.

### 11.5 Cost, honestly, and where it goes

Per evaluation on the real z = 0 state of this run (L = 512, 134M particles, halo window 3 -> 10 active on 43% of particles): stencil
w = 3 0.29 s, w = 4 ~0.6 s; Eulerian list 2.2 s (build 0.26 s, kernel ~2.0 s; VJP 4.0 s). The list kernel visits a 27-cell
neighbourhood of 6.4x the r_cut sphere's volume in 32 x 32 tiles that are mostly masked in half-empty cells; it is ~5x below the
stencil's 1.5e11 pair evaluations per second. Compiled forward per C = 512 chunk against 3.1 s without the correction:

| setting | evaluations | compiled fwd | gain at 0.3-0.5 / 0.5-0.75 | 1 - r at 0.3-0.5 |
|---|---|---|---|---|
| Phase 0 record: stencil w3, eps 0.6, M1, steps 7-12 | 6 | 5.9 s | +0.95 / +2.2 | 0.951 |
| stencil w4, eps 0.6, M1, steps 5-12 | 8 | 10.3 s | +1.25 / +2.9 | 0.938 |
| list, eps 0.6, M1, steps 5-12 | 8 | 17 s | +1.52 / +3.6 | 0.942 |
| stencil w4, eps 0.3, M4, steps 5-12 | 32 | 30 s | +1.48 / +3.3 | 0.930 |
| list, eps 0.3, M4, steps 5-12 | 32 | 54 s | +1.74 / +4.2 | 0.942 |
| list, eps 0.2, M8, steps 5-12 | 64 | 108 s | +2.42 / +5.7 | 0.910 |
| 2x mesh, 12 steps (record) | -- | 7x | +4.1 / +8.1 | worse (x1.1) |
| 2x mesh, 24 steps, a = 0.05 (record) | -- | 17x (~53 s) | +5.4 / +9.2 | worse (x1.4-1.5) |

**Tile / warp sweep of the stencil kernel** (`investigations/pp_pallas_block_sweep.py` -> `results/pp_pallas_block_sweep.json`, L = 560):
(2, 8, 64) tiles with 8 warps are the best of 14 settings, 0.304 s at w = 3 and 0.631 s at w = 4 (the first version's (4, 8, 32) / 4
warps: 0.393 / 0.801); 8 warps beat 4 for every tile. Now the module default. On the real z = 0 state (L = 512, window on 43% of the
particles): w = 3 forward 0.235 s, VJP 0.45 s; w = 4 0.48 / 0.90 s. The per-tile activity skip (`sparse=True`, exact) gains nothing on
the real window (every tile holds an active particle) and 17% on a 20%-active synthetic one: left opt-in, not a lever.

**The record's "+8-12% forward at M = 1" projection does not survive**: the kernel is 3x slower than projected (0.39 vs 0.1-0.15 s per
evaluation at L = 560) and the accuracy-optimal settings need 4-8x the evaluations. At the 1x mesh the correction's frontier is
+1.5 points at 0.3-0.5 for 3-5x the bare dynamics (+10-17 s on a 7.4 s full chunk forward) and +2.4 points at ~35x; the 2x mesh gives
+4-5 points at 7-17x with worse phases. **The lever is the list kernel's efficiency (5x), not more physics**: at the stencil's rate the
64-evaluation setting would cost ~25 s (+2.4 points, 8x the dynamics) and the 8-evaluation one ~3 s (+1.5, 2x).

### 11.6 Verdict and next

* **Can the 1x mesh be improved? Yes, by about half the 2x mesh's power gain at k = 0.3-0.5 and two thirds above, with phases
  improved rather than degraded, and no regression anywhere** -- the pair correction with the full Eulerian pair set, sub-cycled
  (eps 0.2, M = 8), switched on from step 5 inside the halo window. The transient of a late switch-on (phases worse than baseline) is
  the one way to get it wrong.
* **Not free.** Today the accuracy-optimal setting costs ~35x the bare dynamics; the cheap setting (+1.5 points, phases x0.94) 5x.
  Against the user's "without impacting speed and memory" bar (the COLA question), neither qualifies yet; memory is fine (the list's
  transients are ~5 GB at C = 512, the stencil's one accumulator).
* **Next, in order:** (1) the list kernel at the stencil's efficiency (cells of r_cut / 2 with a 125-cell neighbourhood, Morton-ordered
  particles within cells, TJ = 64, skipping empty neighbour tiles) -- the whole frontier moves 5x left; (2) the per-step list reuse
  through the sub-cycle (skin = 1 dx; build is 0.26 s, so this is minor); (3) the production port (`make_lc_chunk.step_cf` + `back_lc`,
  sec 7 item 3) with the explicit VJPs built here, then the sec 4 gates and the HMC smoke; (4) the halo-level score (sec 10.9's SO
  masses) on L4 and the HR spacing; (5) refit every tracer (sec 7 item 5).
* Records: `results/quijote_hr_matched_fid512_b24_g8_convf_c512_lp2_{ppk,pplist}*.json`, `results/gate_pp_{pallas_w3,list}.json`,
  `results/pp_pallas_block_sweep.json`; logs `/pscratch/sd/c/cjacobus/hyppm_runs/pp_phase1/`.


### 11.7 Against PGD, on the same axes (2026-11-02; `investigations/pp_pgd_fid512.py` -> `results/pp_pgd_fid512_{base,base_small,L4}.json`; figure `figures/pp_vs_pgd_pk_r.png`, `investigations/pp_vs_pgd_plot.py`)

PGD (Dai, Feng & Seljak 2018) is being calibrated in parallel on Abacus (REALISTIC_HALO_MODEL 7.57, `abacus_pgd_test.py`: real-space
power restored at zero cost, phases never improved; + a virialised dispersion from the same potential for RSD). That record is at
z = 0.2 against a 3% subsample; here the same displacement `S = -alpha grad[O_l O_s phi]` (k_l 0.35, k_s 1.6; our own CIC potential,
one periodic solve) is applied to the fid512 z = 0 states of THIS section against the Quijote truth, so P3M and PGD are read off one
table. P / P_Q - 1 and 1 - r per band (baseline 1 - r: 2.71e-4 / 7.85e-4 / 2.33e-3 / 7.09e-3 / 1.73e-2 / 5.16e-2):

| state | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | cost |
|---|---|---|---|---|---|---|---|
| production baseline | -0.91% 1.00 | -2.74% 1.00 | -6.68% 1.00 | -13.85% 1.00 | -22.98% 1.00 | -38.87% 1.00 | -- |
| P3M L4 (list, eps 0.2, M8, steps 5-12) | -0.56% 0.98 | -1.81% 0.96 | -4.26% 0.91 | -8.17% 0.85 | -12.52% 0.79 | -19.64% 0.72 | 35x dynamics |
| PGD alpha 0.01 (power-matched to L4 at 0.3-0.5; S 0.09 Mpc/h rms) | -0.48% 0.98 | -1.15% 0.97 | -1.89% 0.98 | -3.56% 1.01 | -6.94% 1.03 | -16.60% 0.97 | ~1 force eval |
| PGD alpha 0.015 (flattens P to k = 1; S 0.13 rms) | -0.29% 0.98 | -0.46% 0.99 | +0.24% 1.03 | +1.13% 1.10 | +0.83% 1.14 | -3.73% 1.09 | ~1 force eval |
| PGD alpha 0.05 (the Abacus record's scale; S 0.45) | +0.37% 1.09 | +2.32% 1.34 | +8.46% 1.78 | +17.2% 1.88 | +25.2% 1.71 | +37.0% 1.42 | -- |
| **P3M L4 + PGD alpha 0.005** | -0.35% 0.97 | -1.03% 0.94 | -1.91% **0.86** | -3.18% **0.79** | -4.87% **0.75** | -9.05% 0.68 | 35x + 1 |
| P3M L4 + PGD alpha 0.01 | -0.17% 0.97 | -0.33% 0.94 | +0.27% 0.88 | +1.58% 0.84 | +2.81% 0.81 | +2.99% 0.75 | 35x + 1 |
| 2x mesh + 24 steps, a = 0.05 (record) | -0.05% 1.4 | -0.33% 1.5 | -1.27% 1.3 | -3.55% 1.0 | -- | -- | 17x |

**Reading.**
1. **At matched power (+2.4 points at 0.3-0.5) PGD costs nothing and leaves the phases where they were (1 - r within +-3%); P3M
   costs 35x the dynamics and improves them by 9-21%.** The two are different objects: PGD is a nonlinear transfer function (the
   record's verdict, reproduced on these axes), P3M adds sub-mesh dynamics. PGD alone can flatten the power to k = 1 within 1% for a
   3-14% phase loss at this epoch; on the Abacus z = 0.2 record the loss was 20-40% because the amplitude it needs there is 7x larger
   (alpha 0.1 vs 0.015: the parameters are state-dependent, as the paper says).
2. **They combine, and the combination is the best field at the 1x mesh so far**: P3M L4 + PGD alpha 0.005 is within 2 / 3 / 5% of
   the truth's power at 0.3-0.5 / 0.5-0.75 / 0.75-1 with 1 - r at 0.86 / 0.79 / 0.75 of the baseline -- PGD's displacement on the
   P3M state even improves the phases slightly (2.12 -> 2.01e-3 at 0.3-0.5), because the halos it sharpens are now in the right places.
   alpha 0.01 on top of L4 matches the power to k = 1.5 within 3% at 0.88 / 0.84 / 0.81.
3. **For the inference forward the choice is the record's**: PGD's amplitude is what the linear T(k) nuisance already absorbs and would
   open the alpha-sigma_8 direction if sampled (hold it); P3M is the one that moves r, and r is what an inference run is judged on. So:
   P3M (when its cost is brought down, 11.6) for the dynamics, a held PGD on top for products scored on amplitude, and the virialised
   dispersion of 7.57 b for redshift space -- not PGD in place of P3M, and not P3M in place of the T(k) nuisance.

**Gradient cost, PGD vs P3M (2026-11-02, user question).** PGD's displacement at 512^3 in the harness's periodic-FFT form (production
deposit + FFT potential + 3 gradients + CIC gather), `jax.vjp` through it: **forward 0.073 s, VJP 0.162 s** (scratchpad timing on the fid512
state, finite). The production form (a reweighted convf short-range pass instead of the FFT) is about one acceleration, ~0.3 s forward /
~0.5 s VJP at C = 512 -- a few per cent of the 12.3 s chunk gradient either way, once per output epoch. P3M's gradient cost is per
evaluation and is forward + VJP (the reversible adjoint recomputes the pair force to undo each sub-kick, then applies its VJP), from the
measured kernels on the real state: stencil w3 0.24 + 0.45 = 0.69 s, w4 0.48 + 0.90 = 1.4 s, list 2.2 + 4.0 = 6.2 s per evaluation
(projection: the production port with the reversible adjoint is not built):

| setting | evaluations | forward added | gradient added (on 12.3 s) |
|---|---|---|---|
| PGD once at the output epoch | 1 | +0.07 s (FFT) / ~0.3 s (convf form) | +0.16 s / ~0.5 s (< 1-4%) |
| stencil w3, eps 0.6, M1, steps 7-12 (Phase 0) | 6 | +1.4 s | +4 s (+35%) |
| stencil w4, eps 0.6, M1, steps 5-12 | 8 | +4 s | +11 s (~2x) |
| stencil w4, eps 0.3, M4, steps 5-12 | 32 | +15 s | +44 s (~4.5x) |
| list, eps 0.6, M1, steps 5-12 | 8 | +18 s | +50 s (~5x) |
| list, eps 0.2, M8, steps 5-12 (best accuracy) | 64 | +140 s | +400 s (~33x) |

Memory: P3M's backward holds one cotangent accumulator beside the forward's (2 x 2.1 GB at C = 512; the list adds ~5 GB of sorted
copies); PGD one mesh and one displacement field (~2.5 GB). So in gradient time PGD is free and P3M is the whole bill; the list kernel's
efficiency (11.6) is what sets how much of that bill an inference run can afford.

## 12. The faster all-pairs kernel, and the correction against production at the 1x and 2x mesh (2026-11-19)

User: "build the faster pair-list kernel, try and gate this on all metrics, relative to prod at 1x and 2x force mesh".

### 12.1 The kernel (`hyppm/gravity/pp_list.py`, same pairs / arithmetic / VJP)
* What did NOT help: the sec 11.6 plan (cells of r_cut / 2, 125 neighbours) -- slower at every tile shape (1.41 / 1.31 s vs 0.66); a
  cluster layout (`hyppm/gravity/pp_cluster.py`: Morton i-tiles, z-sorted columns, binary search or cell starts) -- correct to 1.7e-7 but
  2.7-5.7 s: on the real state it examines 8.0x the useful pairs against the cell list's 4.9x (sparse halo edges give column runs of
  median 1 particle); an arithmetic f(r) in place of the table gather -- 20% SLOWER (the gather is not the bottleneck).
* What did: the tile shape and warp count. (32, 32) / 4 warps (the original) 2.22 s; (32, 32) / 8 warps 1.01 s; (16, 16) / 4 warps
  0.76 s; and the 27-neighbour loop as a dynamic fori_loop over an offset table instead of unrolled code (compile time, and 0.76 ->
  0.66 s). Now the default: TI = TJ = 16, 4 warps, cell = r_cut, dynamic neighbour loop (`neighbours(cell, r_cut)` also supports
  smaller cells; measured slower).
* Gate (`investigations/gate_pp_list.py` -> `results/gate_pp_list.json`): forward vs brute force (float64) rms 1.29e-6, max 4.1e-6;
  VJP x 1.33e-5 rms, w 1.5e-6; momentum ~1e-8; inactive outputs exactly 0. On the fid512 z = 0 state (134M particles, window on 43%):
  forward 2.22 -> **0.66 s** (3.3x), VJP 4.01 -> **0.90 s** (4.5x), list build 0.26 s.
* The 2x mesh's pair force measured for the first time (`pp_phase0_pairforce.py PP_DX=0.9766 PP_ALPHA=3.6` ->
  `results/pp_pairforce_dx0.9766_a3.6.json`; approximation: its long range is built from the fine deposit, the harness's from the
  lattice deposit -- immaterial below 2 fine cells). The harness picks the table by QH_MF.

### 12.2 Against production (Quijote fid512, matched phases, harness at the production settings: C 256 / B 16 / G 16, a = 0.1, diffpm,
window = density smoothstep 3 -> 10, list kernel; warm forward per C = 256 chunk; P / P_Q - 1 and 1 - r)

| run | s / chunk | P at k 0.2-0.3 / 0.3-0.5 / 0.5-0.75 / 0.75-1 | 1 - r at 0.3-0.5 / 0.5-0.75 / 0.75-1 |
|---|---|---|---|
| 1x / 8, production | 1.7 | -2.77 / -6.69 / -13.7 / -22.4% | 2.44e-3 / 7.40e-3 / 1.79e-2 |
| 1x / 8 + pairs eps 0.6, M 1, from step 4 | 2.1 | -2.63 / -6.45 / -12.9 / -19.9% | 2.55e-3 / 7.65e-3 / 1.79e-2 |
| 1x / 8 + pairs eps 0.2, M 8, from step 4 | 4.6 | -2.37 / -5.73 / -11.2 / -16.9% | 2.53e-3 / 7.41e-3 / 1.69e-2 |
| 1x / 8 + pairs eps 0.2, M 8, from step 1 | 5.4 | -2.16 / -5.22 / -10.3 / -15.8% | 2.37e-3 / 6.87e-3 / 1.58e-2 |
| (same, r_cut 3 dx) | 5.8 | identical to 1e-4 | identical |
| 1x / 12, production | 1.9 | -2.74 / -6.68 / -13.9 / -23.0% | 2.33e-3 / 7.10e-3 / 1.74e-2 |
| **1x / 12 + pairs eps 0.2, M 8, from step 5** | **6.5** | **-1.81 / -4.26 / -8.2 / -12.5%** | **2.12e-3 / 6.00e-3 / 1.37e-2** |
| 2x / 16, production | 4.0 | -0.78 / -2.14 / -4.9 / -8.9% | 2.41e-3 / 6.21e-3 / 1.37e-2 |
| 2x / 16 + pairs eps 0.2, M 4, from step 7, r_cut 1.5 dx | 7.0 | -0.72 / -2.00 / -4.6 / -8.1% | 2.41e-3 / 6.21e-3 / 1.36e-2 |

Large scales unchanged in every run (k < 0.1: within 5e-4 in P, 1 - r identical). Switch-on at step 1 and step 2 give identical
fields (the window is empty that early). Halo mass function (FoF b = 0.2, >= 15 particles; `pp_hmf.py` -> `results/pp_hmf_fid512.json`):
haloes found / truth and matched median mass at truth N 45-152 / 152-456: 1x prod 0.47, 0.67 / 0.88; 1x + pairs (eps 0.6) 0.54,
0.84 / 0.94; 1x + pairs (eps 0.2, from step 4) 0.57, 0.88 / 0.96; 2x prod 0.82, 0.94 / 1.00; 2x + pairs 0.86, 0.96 / 1.00.
Force law: `code-comp/force_accuracy_p3m.{pdf,png}` (`investigations/force_accuracy_p3m.py`): with eps 0.2 the 1x force reaches ~0.9 of
Newton at 0.3 cells; at 1-3 cells the correction (direction-averaged, tapered from 1.2 to 2 cells) leaves the anisotropic scatter and the
+-4% ringing.

### 12.3 Reading
* The faster kernel makes the accurate setting affordable: 2.7-3.8x the bare 1x dynamics instead of the record's ~35x.
* At 8 steps the correction must be on from the start for phases (from step 4 it costs phases at 0.3-0.75; from step 1, 1 - r
  x0.97 / 0.93 / 0.88). With 12 steps it is the best PHASES of every run here, 2x mesh included, at k <= 0.75 (1 - r x0.87 / 0.81 / 0.77
  vs 1x / 8), with power between the 1x and the 2x mesh; cost 6.5 s vs 1.7 (1x / 8) and 4.0 (2x / 16).
* The 2x mesh remains the cheaper way to POWER and to haloes (82% vs 57% found; masses right above 150 particles); on top of it the
  correction adds little (+0.1-0.8 points, haloes 0.82 -> 0.86, phases unchanged) for +75% time.
* Not yet measured: the correction's gradient through the full model (kernel VJP 0.90 s per evaluation; the harness is forward
  only), the lightcone tile port, and tracer refits. No default changed.

### 12.4 Step count (2026-11-19, user: "try 32 and 64 at 1x and 2x"; 1x on the jupyter node, 2x as one-arm debug jobs 61630035-38,
`slurm/qh_arm_debug.sbatch`, logs results/qh-arm-2x_np*.out). Pairs: eps 0.2, on from step 1, sub-steps M x NP = 64 at 1x (M 2 / 1),
r_cut 1.5 dx at 2x (M 2 / 1). Same harness and settings as 12.2; warm s per C = 256 chunk.

| run | s / chunk | P at k 0.2-0.3 / 0.3-0.5 / 0.5-0.75 / 0.75-1 | 1 - r at 0.3-0.5 / 0.5-0.75 / 0.75-1 |
|---|---|---|---|
| 1x / 8 production (12.2) | 1.7 | -2.77 / -6.69 / -13.7 / -22.4% | 2.44e-3 / 7.40e-3 / 1.79e-2 |
| 1x / 32 production | 2.6 | -2.74 / -6.75 / -14.1 / -23.6% | 2.26e-3 / 6.94e-3 / 1.71e-2 |
| 1x / 64 production | 3.9 | -2.75 / -6.76 / -14.2 / -23.6% | 2.25e-3 / 6.92e-3 / 1.71e-2 |
| 1x / 32 + pairs | 5.8 | -1.64 / -3.79 / -7.1 / -10.7% | 2.00e-3 / 5.59e-3 / 1.27e-2 |
| **1x / 64 + pairs** | **8.3** | **-1.48 / -3.29 / -5.9 / -8.5%** | **1.97e-3 / 5.47e-3 / 1.24e-2** |
| 2x / 16 production (12.2) | 4.0 | -0.78 / -2.14 / -4.9 / -8.9% | 2.41e-3 / 6.21e-3 / 1.37e-2 |
| 2x / 32 production | 6.6 | -0.71 / -1.97 / -4.6 / -8.6% | 2.38e-3 / 6.07e-3 / 1.33e-2 |
| 2x / 64 production | 11.9 | -0.71 / -1.97 / -4.6 / -8.6% | 2.38e-3 / 6.07e-3 / 1.33e-2 |
| 2x / 32 + pairs | 10.1 | -0.63 / -1.76 / -4.1 / -7.6% | 2.37e-3 / 6.03e-3 / 1.32e-2 |
| 2x / 64 + pairs | 16.8 | -0.63 / -1.75 / -4.1 / -7.6% | 2.37e-3 / 6.02e-3 / 1.31e-2 |

k < 0.1 unchanged in every run (within 1.4e-3 in P). Reading: without pairs, steps buy nothing in power at either mesh (the mesh sets it)
and little in phases (1x: 1 - r -7% from 8 to 32 steps, flat beyond; 2x: flat beyond 32). With pairs at 1x, steps keep paying: 64 steps
give the best phases of every run in this study at k >= 0.3 (1 - r x0.81 / 0.74 / 0.69 of 1x / 8; x0.82 / 0.88 / 0.91 of 2x / 16) and
power within 1.2-1.3 points of the 2x mesh at 0.3-0.75, better above 0.75 (-8.5 vs -8.9%), at 2.1x the 2x / 16 time. The 2x mesh saturates
at 32 steps with or without pairs (1 - r ~2.4e-3 at 0.3-0.5: its floor here is not the force -- possibly the a = 0.1 start, which this file
and CLAUDE.md say a 2x mesh should not use; not tested). No default changed.

### 12.5 Early starts on the 2x mesh, the haloes, and how to arrange the steps (2026-11-19/20)

**2x / 32 from earlier starts** (debug jobs 61632891-96 + one local arm; positions in `hyppm_runs/pp_fast/`): P at k 0.1-0.2 / 0.3-0.5 /
0.75-1 and 1 - r at the same bands: a = 0.1 -0.15 / -2.0 / -8.6%, 3.1e-4 / 2.38e-3 / 1.33e-2; a = 0.05 +0.12 / -1.2 / -7.2%, 3.5e-4 /
2.89e-3 / 1.50e-2; a = 0.02 +0.54 / -0.7 / -6.3%, 1.0e-3 / 7.95e-3 / 3.83e-2; a = 0.01 +1.07 / -0.2 / -5.6%, 2.2e-3 / 1.71e-2 / 7.98e-2
(pairs: +0.1-0.9 points, 1 - r unchanged). Earlier starts buy power and wreck phases (7x at a = 0.01, large scales included, with +1%
power at k 0.05-0.2): the 2x plateau of 12.4 is not the start epoch. **Haloes go the other way** (FoF b = 0.2, >= 15 particles,
`pp_hmf.py`, `results/pp_hmf_fid512.json`, figure `code-comp/pp_halo_slice_steps.{pdf,png}`; found / truth, matched median mass at truth
N 45-152): 2x / 16 a 0.1 0.82, 0.94; 2x / 32 a 0.05 0.84 / +pairs 0.88; a 0.02 0.89 / 0.92; a 0.01 0.94, 0.99 / **+pairs 0.98, 1.01**, with
n(> 1e14-1e15) +4-6% high at a <= 0.02; 1x / 64 0.46, 0.65; 1x / 64 + pairs 0.57, 0.91 (abundance above 1e14 right, below 5e13 still
< 60%). Halo abundance and field-level phases pull the start epoch in opposite directions.

**Mesh steps vs pair sub-steps at the 1x mesh** (pairs eps 0.2 on from step 1; warm s per C = 256 chunk; P / 1 - r at k 0.3-0.5, then P
at 0.5-0.75 / 0.75-1). NB the harness's M = 2 reproduces M = 1 exactly by construction (sec 12.2 note), so NP x 2 = NP x 1:

| mesh steps x pair sub-steps | s | P 0.3-0.5 | 1 - r 0.3-0.5 | P 0.5-0.75 / 0.75-1 |
|---|---|---|---|---|
| 8 x 8 | 5.4 | -5.22% | 2.37e-3 | -10.3 / -15.8% |
| 12 x 6 | 6.1 | -4.57% | 2.15e-3 | -8.9 / -13.7% |
| 16 x 4 | 5.8 | -4.41% | 2.09e-3 | -8.6 / -13.2% |
| 16 x 1 | 3.2 | -5.19% | 2.15e-3 | -10.4 / -16.4% |
| 24 x 1 | 4.6 | -4.25% | 2.04e-3 | -8.2 / -12.6% |
| **32 x 1** | **4.8** | **-3.79%** | **2.00e-3** | **-7.1 / -10.7%** |
| 48 x 1 | 6.5 | -3.41% | 1.97e-3 | -6.2 / -9.1% |
| 64 x 1 | 8.3 | -3.29% | 1.97e-3 | -5.9 / -8.5% |

Sub-cycling the pairs is the WORSE use of the same evaluations: at equal cost mesh steps win every time (16 x 4 at 5.8 s loses to 32 x 1
at 4.8 s); the pair force and the mesh force need the same time resolution. Knee at 32-48 uniform-in-D steps with one pair
evaluation per step; 32 x 1 is 2.8x the 1x / 8 production and 1.2x the 2x / 16, with better phases than either.

**The 1-3 cell residual is sub-cell, not angular**: in the point-mass test (production 1x tile) the radial force scatters by 12-16%
(std) at 1-3 cells; cubic harmonics in the direction (K4, K6) explain 0-13% of that variance. The rest depends on where the two
particles sit in their cells -- which a direction- and position-averaged pair table cannot remove, and a wider r_cut cannot reach
(3 dx changed nothing, 12.2). The two cures: subtract the EXACT mesh pair force (8 x 8 CIC nodes x a mesh-kernel table; est. 10-20x the
pair cost) or a SOFT split (Gaussian-smoothed short-range mesh force so its pair force is smooth below ~3 cells, pairs to ~3 cells
with a tapered exact kernel; est. 3.4x the pairs). Neither built.

## 13. The soft split (2026-11-20, user: "build and test soft split")

`SR_SOFT=r_s` (cells of the force mesh; opt-in): every short-range Gaussian sigma_j -> sqrt(sigma_j^2 + r_s^2)
(`short_range_gsum.fit_kernel_potential`) AND every far-field Gaussian likewise (`short_range_gsum.soft_widths`, used by the harness,
`pp_phase0_pairforce.py` and `lc_convf`): the total mesh force = Newton convolved with one Gaussian of r_s. The pair table is re-measured
for the softened operator (`results/pp_pairforce_dx1.9531_soft{0.5,1.0}.json`; harness picks it by SR_SOFT). First attempt smoothed the
short range only: a 6e-3 force error at 10-25 cells (the split scale) -- fixed by smoothing both.
* Mesh pair-force scatter (radial std / F_Newton) at 1.5-2.5 cells: 10-12% unsoftened, 5-6% at r_s 0.5, 1.6-2.5% at r_s 1.0; the
  softened mesh reaches Newton by ~3 / ~4 cells, so r_cut 3 / 4.
* Force law, point mass + pairs (eps 0.2), mean |dF| / F at 0.3-1 / 1-2 / 2-3 / 3-10 / 10-30 cells: unsoftened + pairs (r_cut 2)
  0.072 / 0.151 / 0.104 / 0.017 / 1.6e-3; r_s 0.5 (r_cut 3) 0.062 / 0.075 / 0.056 / 0.012 / 1.6e-3; **r_s 1.0 (r_cut 4) 0.054 / 0.021 /
  0.029 / 0.012 / 1.6e-3**; DISCO-DJ 0.84 / 0.25 / 0.083 / 0.015 / 1.2e-3; Gadget-4 4.5e-4 / 4.0e-3 / 9.3e-3 / 7.7e-3 / 1.1e-3.
  `code-comp/force_accuracy_p3m.{pdf,png}`.
* **The window must be off.** With the halo window (density 3 -> 10) the softened mesh force goes uncorrected outside haloes: 1x / 32
  P at 0.3-0.5 -7.4% (r_s 0.5) / -20.7% (r_s 1.0). With pairs everywhere (QH_PP_GATE=none), 1x / 32 x 1, eps 0.2, warm s per C = 256
  chunk, P / P_Q - 1 at k 0.05-0.1 / 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75 / 0.75-1 and 1 - r at 0.1-0.2 / 0.3-0.5 / 0.5-0.75 / 0.75-1:

| run | s | P | 1 - r |
|---|---|---|---|
| windowed pairs, r_cut 2 (12.5) | 4.8 | +0.03 / -0.50 / -1.64 / -3.79 / -7.1 / -10.7% | 2.57e-4 / 2.00e-3 / 5.59e-3 / 1.27e-2 |
| **all pairs, r_cut 2, no softening** | **9.6** | **+0.29 / +0.08 / -0.37 / -1.37 / -3.1 / -5.1%** | **2.55e-4 / 1.86e-3 / 5.00e-3 / 1.11e-2** |
| all pairs, r_s 0.5, r_cut 3 | 10.0 | +0.59 / +0.36 / -0.17 / -1.16 / -2.8 / -4.8% | 2.42e-4 / 1.77e-3 / 4.73e-3 / 1.05e-2 |
| all pairs, r_s 1.0, r_cut 4 | 14.2 | +1.40 / +0.90 / -0.21 / -1.55 / -3.3 / -5.0% | 2.13e-4 / 1.60e-3 / 4.37e-3 / 9.85e-3 |
| 2x / 16 production (12.2) | 4.0 | +0.00 / -0.18 / -0.78 / -2.14 / -4.9 / -8.9% | 3.13e-4 / 2.41e-3 / 6.21e-3 / 1.37e-2 |

Reading. (1) The largest single gain is switching the window OFF: all pairs at r_cut 2 with no softening beat the 2x / 16 mesh in power
at every band above 0.1 and in phases everywhere, at 2.4x its time. (2) Softening improves phases further (1 - r -14% at 0.3-0.5 at r_s
1.0) and the force law 5-7x at 1-3 cells, but adds LARGE-SCALE power that the truth does not have: +0.6 / +1.4% at k 0.05-0.1 for r_s 0.5
/ 1.0 (all pairs unsoftened: +0.3%). Not diagnosed. Candidates: the taper (Delta_F tapered from 0.6 r_cut, where the softened mesh is still
~9% below Newton at r_s 1.0), the pair table's normalisation (Gm analytic vs the mesh's effective tail Gm, 1% apart on the 2x table),
or the extra small-scale collapse feeding large scales. (3) Cost of all pairs: the kernel sees ~2.3x the particles of the window and
r_cut^3 more pairs (r_cut 4: 8x); r_s 1.0 at 14.2 s is 3.5x the 2x / 16. No default changed.

### 13.1 The fastest configuration that restores the halo mass function (2026-11-20, user: "find the fastest config that restores the HMF")

FoF b = 0.2, >= 15 particles on the Quijote fid512 z = 0 matched-phase box (`pp_hmf.py` -> `results/pp_hmf_fid512.json`); warm forward per
C = 256 chunk; pairs eps 0.2 Mpc/h, on from step 1, one evaluation per step, list kernel (cell = r_cut).

| config | s / chunk | haloes / truth | n(>M) / truth at 1e13 / 3e13 / 1e14 / 3e14 / 1e15 | matched M, truth N 45-152 / 456-1520 | P / 1 - r at k 0.3-0.5 |
|---|---|---|---|---|---|
| 1x / 8 production | 1.7 | 0.47 | 0.47 / 0.63 / 0.81 / 0.88 / 0.98 | 0.67 / 0.95 | -6.7% / 2.44e-3 |
| 1x / 8, pairs everywhere | 3.5 | 0.76 | 0.76 / 0.82 / 0.86 / 0.83 / 0.77 | 0.86 / 0.90 | -6.1% / 2.64e-3 |
| 1x / 12, pairs everywhere | 4.5 | 0.93 | 0.93 / 0.96 / 0.96 / 0.94 / 0.91 | 0.96 / 0.96 | -3.9% / 2.23e-3 |
| **1x / 16, pairs everywhere (r_cut 2)** | **5.5** | **1.02** | **1.02 / 1.02 / 1.00 / 0.98 / 0.97** | **1.00 / 0.98** | **-2.9% / 2.05e-3** |
| 1x / 16, pairs everywhere, r_cut 1.5 | 7.6 | 1.01 | 1.01 / 1.00 / 0.99 / 0.97 / 0.96 | 0.98 / 0.98 | -3.2% / 2.04e-3 |
| 1x / 24, pairs everywhere | 7.5 | 1.07 | 1.07 / 1.05 / 1.03 / 1.01 / 0.97 | 1.02 / 1.00 | -2.0% / 1.95e-3 |
| 1x / 32, pairs everywhere | 9.6 | 1.08 | 1.08 / 1.06 / 1.04 / 1.02 / 1.00 | 1.02 / 1.00 | -1.4% / 1.86e-3 |
| 2x / 16, a = 0.1 production | 4.0 | 0.82 | 0.83 / 0.90 / 0.99 / 1.03 / 1.03 | 0.94 / 1.01 | -2.1% / 2.41e-3 |
| 2x / 16, a = 0.01 | 4.0 | 0.91 | 0.92 / 0.99 / 1.04 / 1.05 / 1.08 | 0.99 / 1.02 | -- / 4.7e-3 (0.2-0.3) |
| 2x / 16, a = 0.01 + windowed pairs | 5.1 | 0.95 | 0.96 / 1.03 / 1.05 / 1.04 / 1.04 | 1.00 / 1.02 | -- / 4.7e-3 (0.2-0.3) |
| 2x / 16, a = 0.02 + windowed pairs | 5.1 | 0.91 | 0.92 / 1.00 / 1.03 / 1.05 / 1.05 | 1.00 / 1.02 | -- / 2.6e-3 (0.2-0.3) |

**Answer: the 1x mesh, 16 BullFrog steps uniform in D from a = 0.1, the all-pairs correction on every particle (no window), eps 0.2,
r_cut 2 dx, one evaluation per step: 5.5 s per C = 256 chunk (3.2x the 1x / 8 production, 1.4x the 2x / 16).** Abundance within 3% of
Quijote from 1e13 to 1e15, matched masses 0.98-1.00, 97% of truth haloes at N 45-152 recovered as the same object, and better phases than
the 2x mesh. Fewer steps under-collapse (8: 76%, 12: 93%); more steps overshoot the low-mass end (+5-8% at 24-32 steps) -- the 16-step
match is partly a balance of time-step under-resolution against the pairs' extra small-scale collapse, so it is calibrated on this one
box at z = 0 and must be re-checked at other redshifts / on a lightcone. The 1.5-cell cutoff is SLOWER (smaller cells, as in 12.1) and
no better. Not yet: the gradient through the pairs in the full model, the lightcone tile port, tracer refits. No default changed.

### 13.2 The option, and per-particle / per-halo differences at the field level (2026-11-20, user: "save as option and chase down
per-particle and per halo differences at field level")

**Option:** `QH_PRESET=pp16` in `investigations/quijote_hr_matched_forward.py` sets the 13.1 configuration (defaults only; explicit
variables win). Not yet in the lightcone tile (`lightcone_hmc_mosaic` has no pair force): the port is the open step.

**Field-level comparison** (`investigations/pp_field_diffs.py` -> `results/pp_field_diffs_main.json`, `code-comp/pp_field_diffs_main.{pdf,png}`):
the same particles (lattice order) and the same FoF in Quijote and the model. Per particle |x_model - x_Quijote| (median, Mpc/h) by the
particle's TRUTH environment -- field / truth haloes of N 15-45 / 45-152 / 152-456 / 456-1520 / > 1520:
1x / 8 prod 0.52 / 0.96 / 1.00 / 1.16 / 1.40 / 1.71; 2x / 16 prod 0.48 / 0.68 / 0.79 / 0.93 / 1.12 / 1.38; **pp16 0.42 / 0.59 / 0.68 / 0.84 /
1.06 / 1.38**; 1x / 32 + pairs 0.42 / 0.56 / 0.63 / 0.75 / 0.92 / 1.14. Per truth halo (N bins as above): found as a >= 15-particle group
1x prod 0.24 / 0.91 / 1.00 ...; 2x 0.66 / 1.00 ...; pp16 0.83 / 1.00 ...; matched mass ratio median [16-84%] pp16 1.00 [0.71, 1.35] /
1.00 [0.83, 1.17] / 0.99 [0.88, 1.09] / 0.98 [0.90, 1.05] / 0.97 [0.91, 1.02] (2x: 0.82 [0.48, 1.19] / 0.94 / 1.00 / 1.01 / 1.00); centre
offset / R_200m median pp16 0.54 / 0.33 / 0.21 / 0.14 / 0.09 (2x 0.59 / 0.38 / 0.23 / 0.14 / 0.08); completeness ~0.79-0.87, purity
~0.78-0.89 for every run above N 45.
**The remaining per-halo difference is internal structure**: the truth members' rms radius about their own centre in the model / in
Quijote ("collapse depth") is 1.70 / 1.59 / 1.47 / 1.38 / 1.32 for pp16 (2x 1.88 / 1.69 / 1.48 / 1.32 / 1.23; 1x prod 2.8 / 2.2 / 1.76 /
1.51 / 1.33; 1x / 32 + pairs 1.57 / 1.47 / 1.35 / 1.26 / 1.21): every run's haloes have the right mass and place but are 20-70% puffier
than Quijote's, worst at low mass. Quijote resolves the inner profile (softening 50 kpc/h); ours is set by eps 0.2 Mpc/h, the 2 dx pair
reach and the time steps. More steps tighten it (32 > 16), the 2x mesh is tighter only in the most massive haloes. Levers to test: smaller
eps with matching time resolution; the soft split (13) for the 1-3 cell force.

### 13.3 Low-mass haloes: particle resolution (2026-11-20, user: "what can be done about the lower-mass halos? can we try a 1024
particle resolution with 1x and 2x mesh?")

Quijote latin_hypercube_HR sim 0 (Omega_m 0.1755, sigma_8 0.664; 1024^3 Gadget truth), the model at 512^3 (the same phases, truncated:
`pp_hr0_make_res512.py`) and 1024^3 particles, C = 256 tiles, 2LPT at a = 0.1; pairs everywhere, eps = 0.1 dx_p (0.2 / 0.1 Mpc/h), r_cut
2 dx_p (the 1x table at each spacing). FoF b = 0.2 of each run's spacing, >= 15 particles, haloes centred in the [100, 400]^3 cube
(`pp_hmf.py hr`, `results/pp_hmf_hr0.json`); figure `code-comp/pp_hr0_res_hmf.{pdf,png}` (`pp_hr0_res_hmf_plot.py`). Differential
n_model / n_truth from each run's 15-particle floor (5.4e12 at 512^3, 6.8e11 at 1024^3):

| run | 1.3e12 | 4.2e12 | 1.3e13 | 4.2e13 | 1.3e14 | dynamics per Gpc^3 (64 / 8 C = 256 tiles, incl. compile) |
|---|---|---|---|---|---|---|
| 512^3, 1x / 8 | -- | -- | 0.41 | 0.59 | 0.97 | 42 s |
| 512^3, 2x / 16 | -- | -- | 0.93 | 0.94 | 0.96 | 64 s |
| 512^3, 1x / 16 + pairs | -- | -- | 1.09 | 1.00 | 1.04 | 72 s |
| 1024^3, 1x / 8 | 0.40 | 0.59 | 0.79 | 0.91 | 0.99 | 64 s (+ 1024^3 IC) |
| 1024^3, 2x / 16 | 0.84 | 0.93 | 1.00 | 1.04 | 1.07 | 222 s |
| **1024^3, 1x / 16 + pairs** | **1.06** | **1.05** | **1.05** | **0.97** | 0.88 | **332 s** |

Matter vs the 1024^3 truth, P / P_Q - 1 and 1 - r at k 0.3-0.5 / 0.75-1: 512^3 1x / 8 -8.1% / -24.5%, 7.8e-4 / 1.0e-2; 512^3 pairs -2.6 /
-9.4%, 3.0e-4 / 5.0e-3; 1024^3 1x / 8 -3.6 / -12.9%, 5.8e-4 / 5.1e-3; 1024^3 2x -1.9 / -6.8%, 3.9e-4 / 3.0e-3; 1024^3 pairs -2.0 / -8.7%, 4.0e-4 /
3.4e-3. Reading: the low-mass limit is the PARTICLE count -- at either resolution the all-pairs 1x / 16 recovers the mass function from its
own ~15-30 particle floor (1024^3: within 6% from 1.3e12 to 4e13 h^-1 Msun, 8x lower mass than at 512^3), while the 2x mesh alone stays
7-16% short below ~5x its floor. Cost per Gpc^3 at 1024^3: pairs 332 s vs 2x 222 s vs 1x / 8 64 s (8x the particles of 512^3; pairs 4.6x
the 512^3 pairs). The (300 Mpc/h)^3 cube holds 1-20 haloes above 1e14 (n ratio noisy there). This is one low-sigma_8 sim; not repeated
on the fiducial cosmology at 1024^3 (no 1024^3 fiducial truth on disk).

### 13.4 Pairs only where needed? (2026-11-20, user: "Can we accelerate this by running pairwise only where P3M is needed? Like for only the
smaller halos?")

Where the pair evaluations go (pp16 z = 0 state, 300k sampled particles, neighbours within r_cut = 2 dx; cell delta = NGP count - 1):
delta < 3: 44% of particles / 12% of evaluations; 3-10: 22 / 15%; 10-30: 16 / 19%; 30-100: 12 / 26%; 100-300: 5 / 21%; 300-1000: 0.8 / 8%;
by Quijote host: no halo 76 / 41%; N 15-152 15 / 16%; N > 152 10 / 42%. Excluding the field is known to lose the gain (the windowed runs
of 12.4-12.5: haloes form out of low-density regions in the early steps, before they look like haloes), so the only candidate saving is
the cores. Tested (`QH_PP_GATE=cap`: w = 1 - smoothstep(delta: CLO -> CHI), pp16 otherwise):

| window | s / chunk | haloes / truth, n(>M) at 1e14 / 3e14 / 1e15 | P / 1 - r at k 0.3-0.5 / 0.75-1 |
|---|---|---|---|
| none (pp16) | 5.5 | 1.018, 1.003 / 0.979 / 0.973 | -2.86% / -10.9%, 2.05e-3 / 1.33e-2 |
| cap 300 -> 1000 | 5.5 | 1.018, 1.003 / 0.979 / 0.978 | -2.88% / -11.0%, 2.06e-3 / 1.34e-2 |
| cap 100 -> 300 | 5.5 | 1.019, 1.003 / 0.975 / 0.963 | -3.59% / -14.2%, 2.24e-3 / 1.68e-2 |

No speed-up at all (the window's extra deposit + gather per step costs about what the skipped pairs save, and the cell-list kernel's
cost is not proportional to the pair count at C = 256); capping at delta 100 costs power and phases at k >= 0.3 and the most massive
haloes. Density-windowing the pairs is not an acceleration route. The high-mass "shortfall" of 13.3 (0.88 at 1.3e14 at 1024^3) is a
~60-halo bin (Poisson 13%); on the full fid512 box pp16 reads 0.98 / 0.97 at 3e14 / 1e15.

### 13.5 Kernel speed: half pairs, culling, list reuse, tiles (2026-11-20, user: "try the half-pair kernel, 3rd law, neighbor list reuse,
overhead, etc")

Measured on the pp16 fid512 z = 0 positions (134M particles, all pairs, r_cut 2 dx, eps 0.2 dx; `investigations/bench_pp_half.py`,
results/bench_pp_{half,cull}.json). Where the time goes: the list build (cell key, argsort, searchsorted) is 0.024 s of a 1.23 s forward
(2%) -- **neighbour-list reuse can save at most 2%** and was not built. The kernel with every pair's arithmetic SKIPPED still takes 0.92 s:
the cost is the tile loops and neighbour-tile loads, not the pair arithmetic (~0.3 s). Cells hold 8.4 particles (non-empty mean; 64
particle-weighted); a 16 x 16 pair tile holds 41% real pairs within r_cut.

* **Half shell (Newton's third law; `PP_HALF=1`, `pp_list._fwd_call_half` / `_vjp_call_half`)**: self cell j > i + the 13 positive offsets,
  reaction added to j by atomics. Exact (2e-7 vs the full kernel, momentum 1e-9) but SLOWER at every tile shape: forward 1.79 vs 1.23 s,
  VJP 2.65 vs 1.91 s (16 x 16); 1.44 s at 8 x 8 / 1 warp. The atomics cost more than the halved arithmetic. Kept opt-in, not used.
* **Tile-pair culling (`PP_CULL=1`, `build_sub` + `_fwd_call_cull` / `_vjp_call_cull`)**: Morton sub-cell order inside cells, skip a pair
  tile whose bounding boxes are > r_cut apart. Exact; keeps 80% of the tiles, and the bounding-box reductions cost more than it saves
  (forward 1.43-1.52 s). Kept opt-in, not used.
* **Tile shape -- the win, now the kernel default**: with all pairs most programs are sparse field cells, so small tiles waste less.
  Forward: 16x16/4 warps 1.205 s, 16x8/2 0.93, 8x8/1 0.82, **8x4/1 0.795**, 16x4/1 0.81, 4x8/1 0.91, 4x4/1 1.48, 32x16/4 1.72, 64x16/4 3.14;
  VJP: 16x16/4 1.857, 8x8/1 1.38, **8x4/1 1.295**, 4x4/1 2.41. `pp_list.TI, TJ, _NUM_WARPS = 8, 4, 1`. Gate re-run (results/gate_pp_list.json):
  forward vs brute force 1.3e-6, VJP 1.3e-5, momentum 1e-8. **pp16 end to end: 5.5 -> 4.3 s per C = 256 chunk (-22%), P and r identical to
  every printed digit.** Caveat: on the gate's density-WINDOWED state (43% active) the small tiles are slower (forward 0.66 -> 0.79 s, VJP
  0.90 -> 1.09 s); the windowed configuration is not the recommended one.

### 13.6 What it takes to find 100% of LRG and BGS hosts, on Quijote HR and Abacus (2026-11-20, user: "figure out what it will take to get
the halo population up to 100% for BGS and LRG hosts on Quijote HR and on abacus")

Tool `investigations/pp_host_completeness.py` (catalogues in hyppm_runs/host_completeness; results/pp_host_completeness_{hr0,abacus,
abacus_ms1.36}.json; code-comp/pp_host_completeness_*.{pdf,png}). Haloes matched by POSITION (any lattice, any finder): a truth halo is
found when a model halo (>= 15 particles; or >= 50, the production-code standard of 13.7) has its centre within 2 R_200m, and found WITH
MASS when the closest-in-mass candidate is within 1.5x. Host floors: LRG / BGS-bright hosts >= 1e13 (>= 2e13 core), BGS_ANY >= 1.3e12.
* Quijote HR sim 0 (z = 0; Omega_m 0.1755, sigma_8 0.664; 1024^3 Gadget, own FoF b = 0.2; (300 Mpc/h)^3 cube; 3668 haloes >= 1e13, 72k
  >= 15 p). CEILINGS = the truth randomly subsampled to a lattice's particle mass (what perfect dynamics would give at that mass).
* Abacus c000 ph000 (z = 0.2, CompaSO halo_info, (600 Mpc/h)^3 cube, 84k haloes >= 1e13); only the production spacing (1024^3 in 2 Gpc/h,
  dx 1.95, m_p 6.5e11: 1e13 = 15 particles) was run -- 2048^3 ICs exist (ic_dens_N2048) but the whole box is 8.6e9 particles. FoF(b = 0.2)
  masses are a constant 1.33-1.37x CompaSO's for every converged run over 1e13-5e14: a finder definition, removed with ONE factor 1.36
  (HC_MSCALE). Finder ceiling: at >= 1e14 every run finds 99-100%, 90% with mass -- the FoF-vs-CompaSO agreement limit.

Found with mass within 1.5x (>= 15-particle counterpart), and n(>M_floor) / truth:

| run (dynamics s per Gpc^3, one A100, incl. compile) | BGS_ANY >= 1.3e12 | LRG >= 1e13 | >= 2e13 | >= 1e14 |
|---|---|---|---|---|
| HR ceiling 512^3 mass (1/8 of truth) | 0.21 (n 0.26) | 0.93 (1.12) | 0.95 | 0.99 |
| HR ceiling 768^3 mass (0.42 of truth) | 0.76 (0.89) | 0.965 (1.02) | 0.97 | 0.98 |
| HR 512^3 1x / 8 (42) | 0.04 | 0.37 (0.51) | 0.61 | 0.92 |
| HR 512^3 2x / 16 (65) | 0.16 | 0.86 (0.94) | 0.92 | 0.93 |
| HR 512^3 1x / 16 + pairs (63) | 0.19 | 0.91 (1.05) | 0.93 | 0.96 |
| HR 512^3 1x / 32 + pairs (85) | 0.19 | 0.92 (1.08) | 0.95 | 0.95 |
| HR 1024^3 1x / 8 (65) | 0.37 (0.53) | 0.86 (0.84) | 0.92 | 0.97 |
| HR 1024^3 2x / 16 (221) | 0.81 (0.90) | 0.946 (1.01) | 0.96 | 0.97 |
| **HR 1024^3 1x / 16 + pairs (370)** | **0.87 (1.05)** | **0.945 (1.01)** | 0.95 | 0.96 |
| HR 1024^3 1x / 32 + pairs (832) | 0.88 (1.08) | 0.955 (1.05) | 0.96 | 0.98 |
| Abacus dx 1.95 1x / 8 (8) | 0.04 | 0.30 (0.45) | 0.50 | 0.88 |
| Abacus dx 1.95 2x / 16 (27) | 0.10 | 0.66 (0.76) | 0.78 | 0.90 |
| Abacus dx 1.95 1x / 16 + pairs (27) | 0.13 | 0.75 (0.91) | 0.82 | 0.90 |
| Abacus dx 1.95 1x / 32 + pairs (47) | 0.13 | 0.78 (0.96) | 0.83 | 0.90 |

With the >= 50-particle requirement: at 512^3 (HR) 50 particles = 1.8e13, so LRG completeness caps at 0.47-0.50 for every run (half the
hosts are lighter); at 1024^3 (HR, 2.3e12) LRG hosts are 0.95-0.96 for 2x / 16 and pairs, BGS_ANY 0.48-0.54; Abacus at dx 1.95 (3.3e13)
LRG 0.17-0.30.

Reading -- what "100%" takes:
1. **At the LRG scale the dynamics is no longer the limit; the particle mass is.** The best runs sit at the subsampled-truth ceiling of
   their particle mass (HR 512^3: pairs 0.91-0.92 vs ceiling 0.93; 1024^3: 0.945-0.955 vs the 768^3 ceiling 0.965 -- the metric's own
   floor is ~0.96-0.97, a 1.5x mass window at FoF's scatter). 1x / 8 production is far from it (0.37 at 512^3, 0.86 at 1024^3).
2. **LRG hosts at the ceiling with >= 50 particles each need m_p <= 2e11: a 768^3 per Gpc/h lattice at Omega_m 0.31 (1024^3 measured)**,
   with 1x / 16 + pairs or 2x / 16 (equal there; 2x / 16 is 0.6x the time at 1024^3). On the production 512^3 lattice hosts are 15-28
   particles: pairs reach 91% (HR) / 75% (Abacus) with mass, against a 93% ceiling (HR).
3. **BGS_ANY hosts need ~1536^3 per Gpc/h** (50 particles at 1.3e12 -> m_p 2.6e10). At 1024^3 pairs give 0.87 with mass (counts 1.05) vs
   2x / 16 0.81 (0.90): pairs are the better dynamics where hosts are 30-60 particles. Estimated cost at 1536^3: ~3.4x the particles,
   ~1300 s per Gpc^3 for 1x / 16 + pairs on one A100.
4. **Abacus at the production spacing agrees with HR**: pairs > 2x mesh > 1x / 8 for LRG hosts (0.75-0.78 / 0.66 / 0.30 with mass; counts
   0.91-0.96 / 0.76 / 0.45), pairs at the same time as the 2x mesh (27 s per Gpc^3); >= 1e14 is at the finder ceiling for all. Not run:
   Abacus at dx 0.98 (2048^3 in 2 Gpc/h) -- needs a sub-volume harness; HR says it would reach ~0.95.

**13.6 addendum -- low-N FoF converges from above (2026-11-20, user: "consider if the targets from FoF may be to extreme here, for small
< 64 particle count halos they tend to converge from above to the HMF").** Confirmed in the record: the truth subsampled to 512^3 mass (28
particles at 1e13 here) gives n(>1e13) = 1.12x the 1024^3 truth. Two re-scorings (`HC_WARREN=1`: the Warren et al. 2006 FoF correction
N -> N (1 - N^-0.6), 20% at 15 particles, 8% at 64, on every FoF catalogue; results/pp_host_completeness_{hr0_warren,hr0_vs_ceil512}.json):
* **Warren-corrected vs the 1024^3 truth** -- the 512^3 ceiling's counts become 0.99 at >= 1e13 (was 1.12): the correction removes the
  "from above" bias, so the uncorrected 1.05-1.08 of the 512^3 pairs runs was NOT an excess. Found with mass / n(>M), LRG >= 1e13: ceiling
  512^3 0.92 / 0.99; 512^3 1x / 8 0.33 / 0.48; 2x / 16 0.82 / 0.85; **pairs 1x / 16 0.88 / 0.92, 1x / 32 0.90 / 0.95**; 1024^3 2x / 16 0.94 /
  1.01, pairs 0.94-0.95 / 1.01-1.04. BGS_ANY >= 1.3e12: 768^3 ceiling 0.82 / 0.95; 1024^3 2x / 16 0.82 / 0.91, **pairs 0.875-0.89 / 1.04-1.08**.
* **Like-for-like vs the subsampled truth at 512^3 mass** (dynamics only, no Warren): pairs 1x / 16 LRG 0.81 / 0.94, 2x / 16 0.75 / 0.84,
  1x / 8 0.31 / 0.46. A RANDOM subsample carries Poisson noise a lattice run does not, so it over-links (more spurious low-N groups) and is
  a too-high target; the real like-for-like reference is a same-resolution Gadget run -- Quijote fid512 (12.x / 13.1): pp16 n(>M) 1.018 of
  Gadget's, matched masses 1.00 at 45-152 particles.
Revised requirement. The 50-particle rule of the first reading is conservative: with the Warren correction, hosts of ~25-30 particles are
counted correctly (ceiling counts 0.99), and the pairs runs reach 92-95% of the counts and 88-90% with mass at 28 particles (512^3 here).
Converting by particle number at Omega_m ~0.31 (1e13 = 15 particles on 512^3 per Gpc/h): LRG hosts at ~25-30 particles need ~640^3 per
Gpc/h (50 particles: 768^3); BGS_ANY hosts at ~30 particles (the 1024^3 HR point: pairs 0.88 with mass, counts 1.04) need ~1250^3 per Gpc/h
(50 particles: 1536^3). Production 512^3 + pairs reaches 0.75-0.78 of Abacus LRG hosts with mass at 15 particles, where Warren's correction
is 20% and the matched-mass scatter is intrinsically wide.

### 13.7 Literature check: HACC, Abacus, CUBEP3M, PKDGRAV3, Gadget-4 vs our pair correction (2026-11-20, user: "read up on P3M and TreePM
like implementations in the literature to see if we are missing something. specifically HACC")

Sources: Habib et al. 2016 (HACC, arXiv:1410.2805, read in full); Garrison et al. 2021 (Abacus, arXiv:2110.11392); Harnois-Deraps et al.
2013 (CUBEP3M, arXiv:1208.5098); Potter, Stadel & Teyssier 2016 (PKDGRAV3, arXiv:1609.08621); Springel et al. 2021 (Gadget-4,
arXiv:2010.03567).

**What HACC does (P3M on GPUs, TreePM on CPUs, same force law).**
* Long range: CIC deposit, a Gauss-sinc filter on the density S(k) = exp(-k^2 sigma^2 / 4) [sinc(k Delta / 2)]^n_s with sigma = 0.8,
  n_s = 3 ("mimic TSC-like behaviour"), a 6th-order influence function and a 4th-order Super-Lanczos spectral derivative. The filter
  "reduces the anisotropy noise of the basic CIC scheme by better than an order of magnitude" and sets the matching scale at THREE grid
  cells (their Fig. 3: orientation-averaged pair force with 1-sigma anisotropy bands).
* Short range: f_SR(s) = (s + eps)^(-3/2) - f_grid(s), s = r^2, Plummer eps, f_grid = the MEASURED orientation-averaged filtered PM pair
  force (random-orientation test pairs, fitted to < 0.1%), evaluated as a 5th-order polynomial in s inside ~3 cells.
* Time stepping: KSK with the short-range map sub-cycled, M_full = M_lr(t/2) [M_sr(t/n_c)]^n_c M_lr(t/2), "n_c between 3 and 10", plus
  multi-level stepping by the RCB leaf density (level = floor(rho / rho_0) / d + 1, d = 20), ~2x faster with < 0.2% change in P to k_Nyq.
  Test runs: 500 PM steps. Force resolution ~6-7 kpc/h at 0.4 Mpc/h spacing (eps ~ 1/60 of the mean spacing).
* Kernel: chaining mesh + direct N^2 in patches; no third-law use mentioned; TreePM and GPU P3M agree to 0.1% in P to k_Nyq.
* Halo comparisons are done on haloes of >= 100 particles.

**Others.** Abacus: exact near/far split by CELL (near field 5^3 cells, all pairs direct, 30-100 particles per cell, GPU "pencil-on-pencil"
kernel, sources staged in blocks of 64, no third law on the GPU), median force error 1e-5, ~1100 steps for AbacusSummit, softening ~1/40
of the spacing, DESI target 50 particles per halo. CUBEP3M: PP within a fine cell (+ optional 1-2 cell layers, 2.8x / 6.5x cost),
softening 0.1 fine cell; PM-only finds up to 10% fewer haloes; the time step includes the PP acceleration. PKDGRAV3: 100 base steps,
per-particle rungs dt = 0.2 sqrt(eps / |a|), effectively ~5000 steps. Gadget-4: erfc split at r_s slightly above a cell, cutoff 4.5-7 r_s;
anisotropy suppressed "to arbitrarily small levels" by a larger r_s.

**Where we differ, and what it predicts (ranked).**
1. **We never sub-cycle the pair force.** Every production-style run (pp16 etc.) kicks the pair force once per BullFrog step (QH_PP_M = 1;
   the harness's M = 2 collapses to M = 1 exactly: both half-kicks are evaluated at the same x_mid). HACC uses 3-10 short-range sub-cycles
   per PM step on top of hundreds of PM steps; PKDGRAV3 / Gadget use dt ~ 0.2 sqrt(eps / a) per particle. With 16 global steps and one
   pair kick each, halo cores cannot be integrated at any softening -- this, not the force law, is the likely cause of the 20-70% puffy
   haloes (13.2) and of the low-mass shortfall below ~30 particles. Test: M = 4 / 8 (the harness supports even M >= 4), and a
   density-levelled M (HACC's leaf-density rule) so only dense cells pay.
2. **Our softening is 5-10x larger than everyone's** (eps = 0.2 dx_p vs ~1/40-1/60 of the spacing in Quijote / Abacus / HACC; CUBEP3M 0.1
   fine cell). It was chosen to be stable with ONE kick per step (sec 3.3: eps 0.15 needed M = 8). Smaller eps only pays together with 1.
3. **Our PM is not "quiet" before the handover.** HACC filters the PM (Gauss-sinc) so the orientation-averaged correction is exact AND the
   anisotropy it cannot correct is > 10x smaller, then matches at 3 cells. Ours subtracts the orientation-averaged pair force of an
   UNFILTERED PM (sharp band-optimised derivative, Gibbs ring at ~2.5 cells: PM_CONVOLUTION_DESIGN "force law") and cuts the pairs at 2
   cells, so the ring and the CIC anisotropy at 1-3 cells stay. Our soft split (13) is the HACC construction (5-7x better force law at
   1-3 cells) but added +0.6 / +1.4% large-scale power -- an UNDIAGNOSED defect, not a property of the method (HACC's filtered PM matches
   Gadget-2 to 0.5%). Diagnose it, then run soft split + r_cut 3 cells.
4. **Kernel layout.** Abacus / HACC-GPU feed 30-100-particle cells or pencils; our cells hold ~8 (non-empty mean), which is why small tiles
   won (13.5). Our cell order is lexicographic, so a row of cells along z is contiguous: a "pencil" program (P own cells in z against the 9
   source pencils of P + 2 cells) reads 9 (P + 2) / P cells per own cell instead of 27 with full tiles -- the next kernel to try.
5. **Halo-count targets.** Production codes judge haloes at >= 50-100 particles; 15-30-particle FoF groups are below what any of them call
   converged, so "100% of hosts" should be set at >= 50 particles per host: LRG hosts (1e13) -> m_p <= 2e11 (a 768^3-1024^3 per Gpc/h
   lattice), BGS_ANY hosts (1.3e12) -> m_p <= 2.6e10 (~1536^3 per Gpc/h), as 10.10 estimated.

### 13.8 Addressing 13.7's five points (2026-11-20, user: "try addressing each of those 5 points, record impacts")

**Points 1-2: sub-cycled pair force, smaller softening** (fid512 vs Quijote; pp16 = 1x / 16 steps, all pairs, r_cut 2, eps 0.2; QH_PP_M
even >= 4 = real pair sub-cycling inside each BullFrog step; warm s per C = 256 chunk; collapse depth = the truth members' rms radius in the
model / in Quijote per truth-N bin 15-45 / 45-152 / 152-456 / 456-1520 / > 1520; `pp_field_diffs.py subcycle`, `pp_hmf.py hmf512`):

| run | s | P at k 0.3-0.5 / 0.5-0.75 / 0.75-1 | 1 - r 0.3-0.5 / 0.75-1 | n(>M) all / 1e14 / 1e15 | collapse depth | matched M (> 1520 p) |
|---|---|---|---|---|---|---|
| pp16 (M 1) | 5.5 | -2.86 / -6.6 / -10.9% | 2.05e-3 / 1.33e-2 | 1.018 / 1.003 / 0.973 | 1.70 / 1.59 / 1.47 / 1.38 / 1.32 | 0.967 |
| M 4 | 11.2 | -2.07 / -4.7 / -7.8% | 1.97e-3 / 1.22e-2 | 1.060 / 1.026 / 0.968 | 1.62 / 1.52 / 1.41 / 1.32 / 1.26 | 0.978 |
| M 8 | 21.0 | -1.52 / -3.4 / -5.7% | 1.91e-3 / 1.14e-2 | 1.068 / 1.035 / 0.988 | 1.60 / 1.50 / 1.38 / 1.28 / 1.21 | 0.997 |
| M 8, eps 0.1 | 20.9 | -1.54 / -3.6 / -5.9% | 1.92e-3 / 1.15e-2 | 1.030 / 1.024 / 0.953 | 1.73 / 1.56 / 1.42 / 1.30 / 1.23 | 0.987 |
| (13.2) 1x / 32 steps, M 1 | 9.6 | -2.08 / ... | ... | ... | 1.57 / 1.47 / 1.35 / 1.26 / 1.21 | ... |

Reading. (1) Real sub-cycling works in the expected direction -- power at 0.75-1 -10.9 -> -5.7%, high-mass matched masses 0.967 -> 0.997,
haloes 5-8% tighter -- but it is the EXPENSIVE way: 1x / 32 global steps at M 1 (9.6 s) tightens haloes as much as M 8 at 16 steps (21 s);
the pair kick alone is not where the orbit error lives (the mesh force, the drift and the 2LPT-epoch long range are stepped 16 times
either way). Low-N counts rise with M (n(>15 p) 1.018 -> 1.068: more, denser small groups -- the "converge from above" side of FoF at 15
particles, 13.6 addendum). (2) **Halving the softening buys nothing** at M 8 (collapse depth slightly WORSE at low N, counts lower): the
puffiness floor of 1.2-1.6 is not the softening. Remaining candidates: the 2-cell pair reach / mesh force at 1-3 cells (point 3), and the
global step count. Recommendation unchanged: pp16 (M 1) for cost; 1x / 32 for concentration; sub-cycling is not worth its cost.

**Point 3: the soft-split low-k excess -- FOUND and FIXED.** The signed point-mass force of the softened operator + pairs is unbiased beyond
the pair reach (F_rad / F_Newton - 1 within +-0.1% from 5 to 50 cells; r_s 1.0: -2% at 2.5-4 cells, the taper), so the force law could not
make large-scale power. The cause was the harness's global 2LPT long-range reference PW_k: built with the UNSOFTENED split (alpha 1.8)
while the short range, the far-field Gaussians and the pair table were softened -- the 2LPT part of the mass (most of the large-scale
density) saw an inconsistent split whose error grows as r_s^2 (+0.3 -> +1.4% for r_s 0 -> 1). Fix: PW_k smoothed at sqrt(sigma^2 +
(r_s DX / MF)^2) (`quijote_hr_matched_forward.py`, runs tagged `_soft{r}pw`). P / P_Q - 1 at k 0.05-0.1 / 0.1-0.2 / 0.2-0.3 / 0.3-0.5 /
0.5-0.75 / 0.75-1, 1 - r at 0.3-0.5 / 0.75-1, collapse depth (15-45 .. > 1520 p), warm s per C = 256 chunk:

| run | s | P | 1 - r | collapse depth |
|---|---|---|---|---|
| 1x / 32, all pairs, no soft (sec 13) | 9.6 | +0.29 / +0.08 / -0.37 / -1.37 / -3.1 / -5.1% | 1.86e-3 / 1.11e-2 | 1.57 .. 1.21 |
| 1x / 32, r_s 0.5 r_cut 3, BEFORE fix | 10.0 | +0.59 / +0.36 / -0.17 / -1.16 / -2.8 / -4.8% | 1.77e-3 / 1.05e-2 | -- |
| **1x / 32, r_s 0.5 r_cut 3, fixed** | 11.1 | **+0.30 / +0.09** / -0.35 / -1.32 / -3.0 / -4.9% | 1.86e-3 / 1.09e-2 | -- |
| 1x / 32, r_s 1.0 r_cut 4, BEFORE fix | 14.2 | +1.40 / +0.90 / -0.21 / -1.55 / -3.3 / -5.0% | 1.60e-3 / 9.85e-3 | -- |
| **1x / 32, r_s 1.0 r_cut 4, fixed** | 17.0 | **+0.22 / -0.17** / -0.90 / -2.20 / -3.9 / -5.5% | 1.94e-3 / 1.14e-2 | -- |
| pp16 (no soft) | 5.5 | +0.25 / -0.10 / -0.88 / -2.86 / -6.6 / -10.9% | 2.05e-3 / 1.33e-2 | 1.70 / 1.59 / 1.47 / 1.38 / 1.32 |
| pp16 + r_s 0.5 r_cut 3, fixed | 6.3 | +0.26 / -0.09 / -0.86 / -2.80 / -6.4 / -10.7% | 2.05e-3 / 1.31e-2 | 1.68 / 1.58 / 1.46 / 1.37 / 1.32 |
| pp16 + r_s 1.0 r_cut 4, fixed | 9.5 | +0.18 / -0.35 / -1.40 / -3.65 / -7.3 / -11.3% | 2.13e-3 / 1.36e-2 | 1.67 / 1.57 / 1.47 / 1.38 / 1.32 |

Reading: with the inconsistency removed the soft split's apparent gains go away too -- the earlier "1 - r -14%" at r_s 1.0 was the same
defect (extra large-scale growth). Correctly built, r_s 0.5 equals the unsoftened all-pairs run within 1-2% everywhere (haloes 1% tighter,
+15% time), and r_s 1.0 LOSES power at 0.2-0.75 (the taper zone at 2.5-4 cells is 2% weak). The 5-7x better force law at 1-3 cells does
not move P, r or halo structure: the 1x mesh force at 1-3 cells was not the limiting error once the pairs correct it on average. Soft split
stays opt-in, not recommended. NB the lightcone tile's convf path (`lc_convf`) applies soft_widths too; its long-range reference must be
softened the same way before SR_SOFT is used there.

**Point 4: kernel layout -- row runs, small gain, now the kernel default.** `PP_ROWS` (pp_list.make_list_force(rows=)): each (a, b) neighbour
row read as ONE contiguous run of z-cells ck-1..ck+1 (lexicographic cell order) -- 9 loop trips instead of 27, the same pairs.
results/bench_pp_rows.json: vs the full kernel 3e-7 (forward), 3e-7 (VJP), momentum 1e-9; all pairs on the pp16 z = 0 state forward 0.834 ->
0.768 s (-8%), VJP 1.339 -> 1.243 s (-7%); the gate (PP_ROWS=1 gate_pp_list.py) passes unchanged (forward vs brute force 1.3e-6, VJP 1.3e-5),
windowed state 0.79 s (no change). Default PP_ROWS=1 since 2026-11-20 (exact). The bigger lever the literature points to (Abacus: 30-100
particles per cell, pencil-on-pencil with each sink cell against its whole source pencil) did not transfer: our cells hold ~8 particles at
r_cut = 2 dx, and the measured overhead is the per-tile loop / load cost, not the pair arithmetic (13.5).

**Point 5: halo-count targets.** Done in 13.6 and its addendum: the >= 50-particle rule tabulated, and the Warren-corrected / resolution-
matched scoring that the user's "converge from above" point called for (the 50-particle rule is conservative; ~25-30 particles with the
Warren correction count correctly).

### 13.10 A TreePM-like alternative: the tile tree (2026-11-21, user: "Consider and experiment with a TreePM-like alternative to P3M, can
this be faster and still return the halos? Use this full node to decide") -- NO: accurate, returns the haloes, never faster at our r_cut

Built (`pp_list.make_tree_force`, `_fwd_call_tree`, `_fwd_call_tree_s`, `tile_summaries`; forward only; harness `QH_PP_TREE=theta[:TJ]`;
bench `investigations/bench_pp_tree.py` -> results/bench_pp_tree{,_summ}.json): the GPU form of a tree on our cell list -- particles
Morton-ordered inside each r_cut cell, tiles of TJ consecutive particles are the tree nodes; for each (own tile, j tile) pair: skip if the
bounding boxes are >= r_cut apart, MONOPOLE (the j tile's mass at its centre of mass; TI evaluations) if max(diag_I, diag_J) < theta x gap
(symmetric opening criterion), else direct (TI x TJ). Two versions: node data computed in-kernel from the loaded tile, and PRECOMPUTED node
summaries (bbox, centre of mass, mass per tile: a skipped / monopole tile then costs 10 scalar reads and no particle loads).

Measured on the pp16 fid512 z = 0 state (134M particles, all pairs, r_cut 2 dx, one A100; exact = the cell-list kernel, rows, 0.767 s):

| kernel | theta 0 | 0.5 | 0.7 | 1.0 | rms force error at 0.5 / 0.7 / 1.0 (all; cells >= 300 particles) |
|---|---|---|---|---|---|
| tree, in-kernel nodes, (8, 16) | 0.927 s | 0.924 | 0.920 | -- | 1.3e-4 / 4.5e-4 / --; 1.7e-4 / 5.2e-4 |
| tree, precomputed nodes, (8, 16) | 1.218 s | 1.217 | 1.219 | 1.211 | 1.3e-4 / 4.6e-4 / 1.3e-3; 1.7e-4 / 5.3e-4 / 1.4e-3 |
| other tiles (8, 32) / (8, 8) / (8, 4) / (16, 16), in-kernel, theta 0.5 | | 1.07 / 0.90 / 1.16 / 1.02 s | | | 4e-5 .. 5e-4 |

Momentum: 1e-7 .. 2e-6 (the monopole is not pairwise symmetric). Time is flat in theta -- the opening criterion removes almost nothing:
on sampled tiles (Morton order, (8, 16)) the well-separated fraction of tile pairs is 2.4 / 5.7 / 12.7% at theta 0.5 / 0.7 / 1.0
(particle-weighted; 3.8 / 10 / 19% weighted to dense cells), saving 3-23% of the pair slots; and the node summaries cost 0.45 s to build
(segment reductions over 134M particles), half the exact kernel. The dense particles are not cheap (cells >= 30 particles: 19% of
particles, 0.33 of the 0.77 s run alone; >= 100: 6%, 0.23 s), but at r_cut = 2 cells = 3.9 Mpc/h the short-range sphere is only a few tile
sizes across: a tree opens nodes when the interaction range is many node sizes (TreePM codes: r_cut = 4.5-7 r_s with ~10^3 neighbours),
and our sphere holds ~170 (particle-weighted mean). Haloes, end to end (pp16 with QH_PP_TREE=0.7:16): 558,089 FoF haloes vs 558,082 exact,
n(>M) and matched masses identical to 0.002, P / r identical to every printed digit; 5.3 s per C = 256 chunk vs 4.3 s exact.

Decision: keep the exact cell-list P3M (8 x 4 tiles, rows). A tree only pays with a much longer short range (e.g. dropping the fine-mesh
short range for a tree out to ~4.5 x the 7 Mpc/h split: ~10^3 interactions per particle, a full GPU tree code) -- and 13 / 13.8 showed a
longer pair reach buys no accuracy here, so that path is not worth building.

### 13.11 Minimal halo-forming configuration, memory, and the remaining power gap (2026-11-21, user: "what will it take minimally to form
halos? what is the fastest and most memory efficient way to get the complete catalog? what impact does this have on T/r(k)?"; "Can we use
P3M to fill the remaining power gap?"; "try starting at a=0.01 as well")

Quijote fid512 (z = 0, Gadget 512^3, matched phases), harness convf, C = 256 + B 16 + G 16, all-pairs list kernel (8 x 4 tiles, rows), eps 0.2,
r_cut 2 dx unless stated; warm s per C = 256 chunk; peak GPU memory per chunk from the BFC allocator (XLA_PYTHON_CLIENT_ALLOCATOR=default);
FoF b = 0.2 >= 15 p vs Quijote's (`pp_hmf.py hmf512`). P / P_Q - 1 (%) / 1 - r at k 0.1-0.2 | 0.3-0.5 | 0.75-1:

| config | s | peak GiB | haloes / truth; n(>M) 1e13 / 1e14 / 1e15 | matched M (N 45-152 / > 1520) | P (%) | 1 - r |
|---|---|---|---|---|---|---|
| 1x / 8 production | 1.7 | 5.40 | 0.47; 0.47 / 0.81 / 0.98 | 0.67 / 0.95 | -0.93 / -6.69 / -22.4 | 2.8e-4 / 2.4e-3 / 1.8e-2 |
| 2x / 16 production | 4.0 | **9.49** | 0.82; 0.83 / 0.99 / 1.03 | 0.94 / 1.01 | -0.18 / -2.14 / -8.9 | 3.1e-4 / 2.4e-3 / 1.4e-2 |
| pp12 (a 0.1) | 3.4 | 5.26 | 0.93; 0.93 / 0.96 / 0.91 | 0.96 / 0.95 | -0.24 / -3.94 / -14.7 | 2.7e-4 / 2.2e-3 / 1.5e-2 |
| pp16 (a 0.1) | 4.1-4.3 | 5.34 | 1.02; 1.02 / 1.00 / 0.97 | 1.00 / 0.97 | -0.10 / -2.86 / -10.9 | 2.6e-4 / 2.1e-3 / 1.3e-2 |
| pp16, pairs from step 5 only | 3.7 | -- | 0.84; 0.85 / 0.95 / 0.93 | 0.93 / 0.96 | -0.42 / -4.25 / -14.2 | 2.6e-4 / 2.0e-3 / 1.3e-2 |
| pp16, pairs from step 9 only | 3.4 | -- | 0.77; 0.77 / 0.85 / 0.81 | 0.88 / 0.92 | -0.94 / -7.72 / -23.1 | 2.8e-4 / 3.1e-3 / 2.2e-2 |
| pp12, pairs from step 5 only | 3.1 | -- | 0.78; 0.78 / 0.88 / 0.85 | 0.88 / 0.93 | -0.71 / -6.00 / -19.3 | 2.8e-4 / 2.4e-3 / 1.5e-2 |
| pp16, r_cut 3 | 5.7 | -- | 1.02; 1.02 / 1.00 / 0.94 | 1.00 / 0.97 | -0.08 / -2.83 / -11.1 | 2.6e-4 / 2.1e-3 / 1.3e-2 |
| pp16, r_cut 4 | 8.9 | -- | 1.01; 1.01 / 1.01 / 0.95 | 1.00 / 0.97 | -0.02 / -2.53 / -10.5 | 2.6e-4 / 2.1e-3 / 1.3e-2 |
| pp16, a = 0.01 | 4.1 | -- | 0.93; 0.94 / 0.98 / 1.00 | 0.98 / 0.96 | -0.66 / -2.65 / -11.6 | 3.8e-4 / 3.8e-3 / 2.2e-2 |
| **pp16, a = 0.05** | **4.0** | -- | 0.97; 0.97 / 0.99 / 0.95 | 0.99 / 0.97 | -0.07 / -2.76 / -11.5 | **8.6e-5 / 9.5e-4 / 8.0e-3** |
| **pp24, a = 0.05** | **5.4** | -- | 1.04; 1.04 / 1.02 / 1.03 | 1.015 / 0.99 | +0.06 / -1.61 / -7.2 | **7.5e-5 / 7.7e-4 / 6.2e-3** |
| **pp32, a = 0.05** | **6.8** | -- | 1.05; 1.05 / 1.03 / 1.04 | 1.02 / 0.995 | +0.11 / -1.08 / -5.0 | **7.1e-5 / 7.1e-4 / 5.5e-3** |
| pp32, a = 0.1 (13.1, old 16x16 tiles) | 9.6 | -- | 1.08; 1.08 / 1.04 / 1.00 | 1.02 / 1.00 | +0.08 / -1.37 / -5.1 | 2.6e-4 / 1.9e-3 / 1.1e-2 |

Readings.
1. **Haloes need the pairs from the first step.** Switching them on at step 5 / 9 of 16 loses 16% / 23% of the haloes and 1.4 / 4.9 points of
   power at k 0.3-0.5 for a 14-21% saving: small haloes are seeded early. Minimum to form the catalogue: 1x mesh + pairs on every particle
   from step 1 + >= 16 steps (12 steps: 93%).
2. **Memory: the pairs are free; the 2x mesh is not.** Peak per C = 256 chunk 5.3-5.4 GiB for 1x / 8, pp12 and pp16 (the mesh operator sets
   the peak; the cell list is O(N) small arrays), 9.5 GiB for 2x / 16 (1.8x). The all-pairs 1x configuration is the memory-cheapest route to
   the catalogue as well as the fastest.
3. **The pair force does not close the power gap; time steps and the start epoch do.** Longer pair reach (r_cut 3 / 4) buys <= 0.3 points at
   2x the cost. **Starting the 2LPT at a = 0.05 instead of 0.1 cuts 1 - r by 2.5-3x at EVERY band at no cost** (with pairs on; on the 1x mesh
   without pairs the same start was a power-for-phase trade, GRAVITY_SPLIT_RESULTS) -- the "particle-sampling floor" of 3e-4 at k 0.1-0.2 in
   CLAUDE.md is not a floor: it was 2LPT truncation at a = 0.1. a = 0.01 is worse than both (1 - r 1.5x pp16's, 7% fewer haloes): too many
   steps spent while nothing collapses. Power then converges with steps: pp24 / pp32 from a = 0.05 reach -1.6 / -1.1% at k 0.3-0.5 and
   -7.2 / -5.0% at 0.75-1, with 1 - r 2.7-3.4x below the 2x / 16 mesh at every band.
4. **Recommended configurations (no default changed):** pp16 a = 0.05 (4.0 s, 5.3 GiB: the 2x / 16 cost at 56% of its memory, every halo
   from 1e13, phases 2.5x better than 2x / 16); pp24 a = 0.05 (5.4 s) when power at k 0.3-0.5 must be within 2%. Counts above 1.0 at 24-32
   steps are the low-N FoF "converge from above" (13.6 addendum), not over-collapse: matched masses are 0.99-1.02.

## 14. The P3M option in the production code (2026-11-21, user: "Build out a full P3M addition for the code, as an option, and hyperoptimize
the gradient flow and matrix algebra such that it is as efficient and fast as possible and such that gradients flow smoothly without mixing
scales. Show me impact of the best version vs comparable 2x mesh on HMF T(k) and r(k)")

### 14.1 What was built
* `hyppm/gravity/p3m.py` -- `make_p3m(r_ext, dF_ext, r_cut, box, grad_table=None)`: all pairs within r_cut on the cell list (pp_list.build),
  rows layout (9 contiguous z-runs), (8, 4) tiles / 1 warp. Delta_F / r = G(r) tabulated as per-interval CUBIC-HERMITE coefficients from one
  cubic spline of the measured table (C^1 in r, G = G' = 0 at r_cut): forward = one Horner + one rsqrt per pair, no division; VJP radial term
  G' / r from the same coefficients; the VJP returns d/dx only (the weights are the tile's fixed frame mask). Momentum exact to float32.
* Tile: `LH_PP` (opt-in; "1" = eps 0.1 dx, r_cut 2 dx; "eps:rcut" in dx) in `lc_convf.build`: the pair term is added inside `accel` /
  `accel_g`, i.e. at the step's midpoint, so the reversible reverse scan reconstructs the trajectory exactly and gets the pair adjoint through
  the custom_vjp. Refused unless the chunk runs the 1x convf force (open tile); refused with LH_BWD_FCACHE. Pinned per run (pm_order.json
  "pp"; earlier runs "0"). `LH_PP_GRAD=eps` (opt-in, recorded not pinned): the smoothed adjoint, 14.3. Harness: `QH_PP_P3M=1`.
* NB presets `QH_PRESET=pp16a05 / pp24a05` set QH_AINI by setdefault, and slurm/qh_arm_debug.sbatch exports QH_AINI=0.1 first: pass
  `QH_AINI=0.05` explicitly with the launcher (the first P3M runs ran at a = 0.1 for this reason); pp_hmf.py fof512 CACHES by tag -- delete
  `fof_group_id_pp_<tag>_*` before re-running a tag (a stale a = 0.1 catalogue was scored once).

### 14.2 Gates (investigations/gate_p3m.py -> results/gate_p3m.json; gate_lc_p3m_grad.py -> results/gate_lc_p3m_grad.json; gate_lc_grad_fd_smooth.py)
* Kernel vs a float64 brute-force sum through the same table: forward 1.7e-6, VJP 7.0e-6, momentum 4e-9.
* Gradient consistency (central FD of g . f(x + h v) vs the VJP): Hermite 7.6e-3 / 8.3e-4 / 1.8e-4 at h = 1e-2 / 3e-3 / 1e-3 (second order);
  the old linear table 6.7e-2 / 3.2e-2 / 1.1e-2 (first order: its adjoint was not the derivative of its forward). Path smoothness of the
  gradient (max |2nd difference|) 732 -> 60.
* Speed on the 134M-particle z = 0 state: forward 0.757 s (pp_list 0.766), forward + VJP 1.155 s (1.225).
* Tile, smooth FD (C = 128 + 24, 2x2x1, 16 steps from a = 0.05; best rel per direction): no pairs 1.8e-3 / 1.8e-3; LH_PP eps 0.5 dx 6.3e-4 /
  1.3e-3; eps 0.25 dx 2.9e-4 / 3.0e-3; **eps 0.1 dx 8.8e-2 / 1.5e-2** -- the implementation is exact (soft pairs match the FD as well as no
  pairs); at eps 0.1 dx the forward is CHAOTIC (tightly bound halo cores on 16 steps), so its exact adjoint disagrees with any finite h.

### 14.3 Scale mixing in the gradient, and the smoothed adjoint
L = <ct, delta> with ct smoothed at 30 Mpc/h (a large-scale observable), C = 256 + 16 tile, 16 steps from a = 0.05; dL/deps with pairs vs
without, per IC k band (r, amplitude ratio):

| k | eps 0.1 exact | eps 0.25 exact | eps 0.1 forward, adjoint softened to 0.25 | to 0.5 |
|---|---|---|---|---|
| 0-0.05 | 1.000000, 1.000 | 1.000000, 1.000 | 1.000000, 1.000 | 1.000000, 1.000 |
| 0.1-0.2 | 0.996, 1.01 | 0.99997, 1.005 | 0.99994, 1.005 | 0.99992, 1.000 |
| 0.3-0.5 | 0.43, 2.5 | 0.995, 1.08 | 0.992, 1.10 | 0.994, 1.06 |
| 0.5-0.75 | 0.11, 11 | 0.967, 1.26 | 0.959, 1.31 | 0.975, 1.18 |
| 0.75-1 | 0.04, 40 | 0.90, 1.6 | 0.89, 1.7 | 0.94, 1.4 |
| 1.25-1.6 | 0.01, 205 | 0.71, 2.3 | 0.70, 2.5 | 0.86, 1.6 |

The large-scale gradient is untouched by the pairs in every variant (r = 1 to 1e-6 below k = 0.1). The EXACT adjoint of the stiff forward
(eps 0.1 dx) explodes at small scales (11-200x): that is the forward's chaos, not a defect, but it is exactly the scale mixing an inference
gradient must not have. Two cures: (a) a softer forward (eps 0.25 dx: exact AND smooth, but fewer small haloes, below); (b) the stiff forward
with the SMOOTHED ADJOINT (`LH_PP_GRAD=0.25` or `0.5`): same haloes as eps 0.1, gradient as smooth as the soft model's; it is a surrogate
gradient (vs the exact adjoint: r = 1.000000 below 0.05, 0.996 at 0.1-0.2, decorrelated above 0.3 where the exact one is chaotic). For HMC
the leapfrog with any position-dependent force is reversible and volume-preserving, so the Metropolis step on the exact H keeps the chain
exact (acceptance is the price); for MAP the optimum shifts at the small scales the exact gradient cannot resolve anyway.

### 14.4 The best version vs the comparable 2x mesh (Quijote fid512, z = 0; figures/p3m_vs_2x_mesh.{pdf,png}; results/p3m_vs_2x_mesh.json)
Harness (C = 256 + 16, warm s per chunk); production tile C = 512 + 16, no IC stage (bench_lc_chunk512_full.py, BENCH_NOIC, B 16).
P / P_Q - 1 and 1 - r at k 0.1-0.2 | 0.3-0.5 | 0.75-1; FoF haloes / truth and n(>M) at 1e13 / 1e14 / 1e15.

| run | s (C 256) | C = 512 fwd / grad, peak | P (%) | 1 - r | haloes; n(>M) |
|---|---|---|---|---|---|
| 1x / 8 production | 1.7 | 3.6 / 5.9 s | -0.93 / -6.7 / -22.4 | 2.8e-4 / 2.4e-3 / 1.8e-2 | 0.47; 0.47 / 0.81 / 0.98 |
| 2x / 16, a = 0.1 | 4.0 | 16.7 / 39.8 s (platform) | -0.18 / -2.1 / -8.9 | 3.1e-4 / 2.4e-3 / 1.4e-2 | 0.82; 0.83 / 0.99 / 1.03 |
| 2x / 16, a = 0.05 | 4.0 | -- | | | 0.84; 0.85 / 1.00 / 1.08 |
| 2x / 24, a = 0.05 | ~6 | -- | | | 0.84; 0.85 / 1.00 / 1.08 |
| **1x / 16 + P3M, a = 0.05** | **4.2** | **18.7 / 34.9 s, 54.4 GiB** | -0.12 / -2.95 / -11.9 | **8.5e-5 / 9.3e-4 / 7.9e-3** | **0.96; 0.97 / 0.98 / 0.97** |
| 1x / 16 + P3M eps 0.25 dx, a = 0.05 | 4.2 | -- | -0.25 / -3.12 / -11.4 | 8.4e-5 / 8.3e-4 / 6.6e-3 | 0.85; 0.86 / 0.97 / 1.02 |
| **1x / 24 + P3M, a = 0.05** | **5.5** | -- | +0.01 / -1.82 / -7.7 | **7.5e-5 / 7.6e-4 / 6.1e-3** | **1.03; 1.03 / 1.02 / 0.99** |

(1x / 16 without pairs at C = 512: 5.8 / 10.1 s, 49.4 GiB.) Reading: at the 2x mesh's cost the P3M option forms the low-mass haloes the
2x mesh cannot (differential n at 1e13: 0.93-1.03 vs 0.74-0.76) and has 2-3.7x better phases at every k; the 2x mesh keeps a ~1-point power
edge at k 0.3-1 at 16 steps, which P3M overtakes at 24 steps (+30% time). eps 0.25 dx gives P3M's phases and power but the 2x mesh's halo
counts. Recommended: `LH_PP=1` with `LH_NP=16`-`24`, `CH_A_INI=0.05`, and `LH_PP_GRAD=0.25` for any gradient-based use. No default changed.

### 14.5 OPEN -- the P3M gradient question (to return to; user, 2026-11-21: "document the gradient question to return to later")
State: the stiff forward (eps 0.1 dx, the one that forms the full halo population) has a CHAOTIC exact adjoint -- for a large-scale
observable the IC gradient is unchanged below k = 0.1 but grows 11 / 40 / 200x at k 0.5-0.75 / 0.75-1 / 1.25-1.6 (14.3), and tile FD checks
disagree by 1.5-11% (the implementation is exact: soft pairs pass at the mesh-only level). Options on the table, none chosen:
1. `LH_PP_GRAD=0.25|0.5` (built): softened adjoint = surrogate gradient. Untested in an actual sampler: measure HMC acceptance / ESS and MAP
   convergence vs the exact-adjoint and mesh-only models at k_max 0.3-0.5; check the MAP's small-scale bias (prior-arbitrage overlay).
2. Softer forward (eps 0.25 dx): exact and smooth, but the 2x mesh's halo counts (0.85) -- only the phases / power gain survives.
3. Scale-dependent treatment: exact adjoint above a halo-scale cut, softened below; or the adjoint of the pair term multiplied by a smooth
   function of the local density (stiffness lives in cores) -- not built.
4. Accept the exact adjoint and regularise in the likelihood (k_max <= 0.3 where the exact gradient is still correlated 0.88-0.996 with the
   smooth one) -- needs the sampler test of item 1 as its control.
5. Time resolution: the chaos is partly the 16-32 step integration of bound cores; a per-particle step (HACC multi-level / PKDGRAV rungs,
   13.7) would make the forward map smoother and the exact adjoint tamer -- the long-term fix, large build.
Decide with item 1's sampler test before using LH_PP in any production MAP / HMC.

### 14.6 1024^3 mosaic at 32 steps vs Quijote HR (2026-11-21, user: "Try a 1024 box mosaic at 32 steps and check vs quijoteHR, show HMF T/r(k) plots")
Quijote HR sim 0 (Omega_m 0.1755, sigma_8 0.664; 1024^3 in 1 Gpc/h, Gadget-III, z = 0), the harness mosaic of 64 open C = 256 tiles (B 16,
G 16 cells) at dx 0.98, 2LPT at a = 0.05, convf, diffpm physics; P3M = the production kernel (QH_PP_P3M=1), eps 0.1 dx, r_cut 2 dx, the 1x
table at dx 0.9766. One A100 per run; dynamics per Gpc^3 incl. compile. FoF / matched haloes in the [100, 400]^3 cube vs the truth's own FoF
(pp_host_completeness.py); spectra of the 1024^3 densities vs delta_true_1024. figures/hr_p3m_1024.{pdf,png}, results/hr_p3m_1024.json.

| run | dynamics | P / P_Q - 1 at k 0.3-0.5 / 0.75-1 / 1-1.5 | 1 - r at 0.1-0.2 / 0.3-0.5 / 0.75-1 | found with mass >= 1.3e12 / 1e13 / 1e14 |
|---|---|---|---|---|
| 1x / 32 | 161 s | -2.16 / -9.5 / -17.9% | 2.1e-5 / 2.0e-4 / 1.8e-3 | 0.29 / 0.84 / 0.96 |
| 2x / 32 | 426 s | -0.44 / -2.8 / -6.0% | 2.4e-5 / 3.0e-4 / 1.8e-3 | 0.81 / 0.95 / 0.98 |
| 1x / 16 + P3M | 414 s | -1.59 / -8.6 / -15.0% | 2.4e-5 / 3.3e-4 / 3.3e-3 | 0.88 / 0.95 / 0.96 |
| **1x / 32 + P3M** | **857 s** | **-0.45 / -3.8 / -7.2%** | **2.1e-5 / 2.0e-4 / 1.5e-3** | **0.90 / 0.96 / 0.98** |

Reading. (1) Haloes: at 1024^3 the P3M runs hold the differential mass function within ~5% from 1e12 to 1e14 (1x / 16 + P3M within 2%;
1x / 32 + P3M ~5% HIGH at the low end -- the converge-from-above / over-collapse side, 13.6 addendum), the 2x mesh is 9-14% LOW below 3e12
and finds 81% of >= 1.3e12 hosts with the right mass vs P3M's 88-90%; 1x / 32 alone finds 29%. (2) Power: 1x / 32 + P3M matches the 2x mesh
at k 0.3-0.5 (-0.45 vs -0.44%), trails it by ~1 point at 0.75-1.5, and is closer to Quijote beyond k ~ 1.5 (figure). At 16 steps P3M lags
badly in power at this spacing (-8.6% at 0.75-1): the 1024^3 dynamics needs the 32 steps. (3) Phases: at this spacing the phase advantage
of 14.4 (512^3) largely disappears -- at k 0.3-0.5 P3M 32 = 1x 32 (2.0e-4) < 2x 32 (3.0e-4), at 0.75-1 1.5e-3 vs 1.8e-3. (4) Cost: 1x / 32 + P3M
is 2.0x the 2x / 32 dynamics here (the pair kernel scales with particles; the 2x mesh's cost per particle is unchanged), 1x / 16 + P3M
equals it. At dx 0.98 the choice is: 2x / 32 for power at k > 0.75 at half the cost, P3M / 32 for the low-mass haloes (1e12-3e12) and
phases.

### 14.7 Step spacing for the P3M option -- NEGATIVE: keep uniform in D (2026-11-21, user: "experiment also with how best to space the
timesteps at 16 and 32"; then: "not enough of an improvement to motivate this odd choice")
`CH_SCHED=pow:p` (chunk_hmc_mosaic.schedule, opt-in): step boundaries uniform in D^p, each step its own exact BullFrog segment (pow:1 =
the default to 4e-8). Scanned on fid512 with 1x + P3M from a = 0.05 (P at k 0.3-0.5 / 0.75-1; 1 - r at 0.1-0.2 / 0.3-0.5; haloes / truth):
16 steps -- p 0 (uniform in log D): -7.6 / -27.0%, 8.3e-5 / 1.7e-3, 0.74; p 0.5: -4.6 / -17.8%, 7.6e-5 / 1.1e-3, 0.89; **p 1: -2.95 / -11.9%,
8.5e-5 / 9.3e-4, 0.96**; p 1.25: -2.50 / -10.0%, 1.0e-4 / 9.9e-4, 0.98; p 1.5: -2.2 / -8.8%, 1.4e-4 / 1.2e-3, 0.98; p 2: -2.2 / -7.6%,
2.2e-4 / 1.8e-3, 0.98; two-segment (k steps to a = 0.3, the rest uniform in D) 6 / 4 / 3 steps: -3.1 / -2.7 / -2.6% at 0.3-0.5.
32 steps -- p 0: -4.0 / -15.9%; p 0.5: -2.1 / -9.0%; **p 1: -1.30 / -5.5%, 7.1e-5 / 7.0e-4, 1.04**; p 1.25: -1.11 / -4.7%, 7.6e-5 / 7.2e-4;
p 1.5: -1.0 / -4.1%, 8.7e-5 / 7.8e-4; p 2: -1.0 / -3.8%, 1.4e-4 / 1.1e-3; 10 / 6 steps to a = 0.3: -1.26 / -1.10%.
Early-dense is worse everywhere; late-dense buys power at k > 0.5 at the price of the low-k phases (long first steps after the 2LPT
start). The best compromise (D^1.25) gains 0.2-0.5 points at k 0.3-0.5 for 6-15% worse low-k phases: not enough to adopt a non-standard
schedule (user). The 1024^3 confirmation runs were stopped. Uniform in D stays; the switch stays in the code, opt-in.

### 14.8 Production readiness of the P3M option (2026-11-21, user: "Continue with getting the ConvPM and P3M production ready and return to
optimizing the P3M matrix algebra and gradient flow")
* **Pair tables for every v1 tier:** `results/pp_pairforce_dx3.9062.json` (256 per Gpc/h) and `pp_pairforce_dx7.8125.json` (128) measured with
  `pp_phase0_pairforce.py PP_DX=...` (the 1x convf operator, alpha 1.8); with dx1.9531 / dx0.9766 the tile finds its table by DX.
* **Seam gate, forward** (`gate_lc_speed_equivalence.py`, SNAPSHOT=1, DM, 16 steps from a = 0.05, G 16, B 16: 2 x 2 x 2 mosaic of C = 128 vs one
  C = 256 tile, same noise; results/gate_lc_speed_equivalence_p3m_seam_*.json): matter power max 2.5e-5 with pairs (2.1e-5 without), 1 - r 4.3e-6
  (4.3e-6). Pairs add no seam error.
* **Seam gate, gradient** (white cotangent): 1 - r per shell k < 0.025 .. 1.2-1.6 -- no pairs 4.7e-6 .. 6.9e-6; **pairs, exact adjoint 4.1e-4 ..
  1.1e-1** (the roundoff-level difference of the two tilings, 3.7e-3 max rel in the forward, amplified by the chaotic adjoint); adjoint softened
  to 0.25 / 0.5 dx: 6.1e-6 .. 2.0e-5 / 4.7e-6 .. 1.8e-5 (tiling-independent).
* **Full production tile:** C = 512 + 16, HEFT, IC stage, 16 steps from a = 0.05, LH_PP=1: 21.9 / 37.8 s fwd / grad (bench_lc_chunk512_full.py,
  results/bench_lc_chunk512_full_p3m_heft_full.json).
* **HMC energy test** (`gate_lc_p3m_hmc.py`, results/gate_lc_p3m_hmc.json): C = 128 + 16 tile, DM, 16 steps from a = 0.05; U = |eps|^2 / 2 +
  |F delta - d|^2 / 2 sigma^2, F Gaussian R = 2 Mpc/h, sigma 1, d from the model's own forward at eps_true + noise; leapfrog, identity mass, L = 10,
  H evaluated exactly; dH for 2 momentum draws at e = 1e-4 / 2e-4 / 5e-4 / 1e-3 / 2e-3:
  no pairs +0.01 +0.01 / +0.03 +0.01 / -0.13 -0.08 / -0.35 +0.55 / -0.66 +4.2; pairs exact +0.05 +0.20 / -2.6 +1.1 / -0.31 +0.82 / +42 +25 / +177 +143;
  softened 0.25 dx +1.6 +3.6 / +4.3 +6.6 / +11 +17 / +34 +30 / +60 +53; softened 0.5 dx +2.2 +4.0 / ... / +88 +83.
  **The softened adjoint is a BIASED surrogate**: dH grows linearly with e (acceptance 2-20% at any step) -- its small-scale part is wrong, so the
  work along a trajectory does not match the true energy change. **The exact adjoint drives HMC** at ~half the no-pair step size (fine to
  e ~ 5e-4 where no pairs is fine to ~1e-3): the chaos costs a factor ~2 in step size. Its tiling dependence does not break HMC (one run = one
  tiling; the gradient is exact for that model). Revised recommendation: the EXACT adjoint for HMC; LH_PP_GRAD only where tiling-independence of
  the gradient matters more than its exactness. (14.3's "use LH_PP_GRAD=0.25 for any gradient-based use" is withdrawn.)
* **Tile bug found (not P3M):** with the default LH_DEVCACHE a second `forward(keep=True)` after a `grad_through` in the same process dies with
  CUDA_ERROR_ILLEGAL_ADDRESS (with or without LH_PP); LH_DEVCACHE=lite (the benches' setting) works. Not chased yet.

### 14.9 RESOLVED -- gradient flow: soften the FORWARD to eps 0.15 dx (2026-11-21; closes 14.5)
HMC energy test, round 2 (same setup as 14.8; dH for 2 momenta at e = 5e-4 / 1e-3 / 2e-3, EXACT adjoints): no pairs -0.13 -0.09 / -0.35 +0.55 /
-0.66 +4.2; pairs eps 0.1 dx 16 steps -0.31 +0.82 / +42 +25 / +180 +140; eps 0.1 dx 32 steps -0.21 -2.8 / +11 +16 / +38 +48; **eps 0.15 dx -0.17
-0.05 / -0.26 +0.62 / +0.85 +2.9**; eps 0.25 dx -0.14 -0.05 / -0.35 +0.63 / -0.55 +2.2. From eps 0.15 dx up the exact adjoint drives HMC exactly
like the mesh-only model (same step size); at 0.1 dx it is chaotic, and more steps only partly help.
Forward cost of the softening (fid512, 16 steps from a = 0.05, P3M kernel; haloes / truth; n(>M) at 1e13 / 1e14 / 1e15; P at k 0.3-0.5 / 0.75-1;
1 - r at 0.3-0.5 / 0.75-1): 0.1 dx 0.963; 0.966 / 0.984 / 0.968; -2.95 / -11.9%; 9.3e-4 / 7.9e-3 -- 0.125 dx 0.996; 0.997 / 0.996 / 0.973; -2.82 /
-11.3%; 9.1e-4 / 7.6e-3 -- **0.15 dx 0.984; 0.986 / 0.996 / 0.973; -2.77 / -10.9%; 8.9e-4 / 7.4e-3** -- 0.2 dx 0.922; 0.925 / 0.990 / 1.000; -2.84 /
-10.8%; 8.5e-4 / 6.9e-3 -- 0.25 dx 0.852. 32 steps at 0.15 dx: 0.985; -1.49 / -6.0%; 6.8e-4 / 5.2e-3 (0.1 dx: 1.043; -1.30 / -5.5%; 7.0e-4 / 5.4e-3).
**eps 0.15 dx is better than 0.1 dx on haloes, power and phases at the same cost, AND its exact adjoint is tame.**
Gates at eps 0.15 dx, exact adjoint: seam gate gradient 1 - r 5.0e-6 .. 2.2e-5 at every k (tiling-independent; forward 2.5e-5); smooth FD best
rel 0.46% / 0.99% (no pairs 0.18%, 0.25 dx 0.03-0.3%, 0.1 dx 1.5-8.8%).
**Decision (code, opt-in unchanged):** `LH_PP=1` = eps 0.15 dx, r_cut 2 dx; new runs stamp the explicit "0.15:2"; harness presets pp16a05 / pp24a05
use 0.15 dx. Use the EXACT adjoint (no LH_PP_GRAD). LH_PP_GRAD stays opt-in for tiling-invariant surrogate gradients only.

### 14.10 The reverse scan's pair recompute removed: `LH_PP_CACHE=1` (2026-11-21, OPT-IN)

Every reverse step rebuilt the previous state from the forward's acceleration, so it ran the pair FORWARD kernel again before the pair VJP
kernel (the "can't fuse" of 14.8). `LH_PP_CACHE=1` streams each step's pair acceleration from the forward scan into pinned host memory (a
scan output in `jax.memory.Space.Host`; 2.3 GB per step at C = 512, ~24 GB/s) and the reverse step adds it to the mesh acceleration and runs
the VJP kernel alone (`p3m.make_p3m(...).vjp_only`). C = 512, 16 steps: 19.9 / 37.1 -> 21.0 / 30.4 s fwd / grad (21.2 / 29.0 with
`SEPCONV_PALLAS=1 HYPPM_MG_SYMT=1`), device peak unchanged, +37 GB pinned host. The gradient is inside the default's own rerun spread and
5x more reproducible; the HMC energy gate is unchanged. DIFFPM_DESIGN.md section 16.2.

### 14.11 The P3M option on the 2x (pyramid) mesh (2026-11-22): `LH_MF=2 LH_PP=1` (eps 0.15 dx, r_cut 1.5 dx, a table measured through the
tile itself). Force law closer to Newton than the 1x option beyond 1 dx, HMC gate as tame; slower at the production spacing (C = 256:
83 vs 57 s per Gpc^3), 14% faster at dx = 0.195, C = 512 gradient out of memory. DIFFPM_DESIGN.md section 16.8.

## 15. Per-halo density profiles and velocity distributions vs Quijote HR (2026-11-22, user: "Test the per-halo velocity distributions and
particle density profiles, for massive halos and on average")

Setup. HR sim 0 (z = 0, Gadget-III 1024^3 in 1 Gpc/h, Omega_m 0.1755, sigma_8 0.664). Our matched-IC forward on the ORIGIN CROP only (user,
same day: "P3M optional and only for small crops near the origin"): `quijote_hr_matched_forward.py QH_SUB=0:2 QH_SUB_SRC=full` (new: the 8
tiles of the [0, 500)^3 Mpc/h corner evolved, the 2LPT long-range source deposited from all 64 tiles of the box), C = 256, B / G 16 / 16, dx
0.977, 2LPT from a = 0.05, diffpm physics, `QH_SAVE_STATE` (x, pi). Truth = the same Lagrangian particles (lattice crop [0, 512)^3 by the
glass-tile IDs, `halo_truth_extract.py`). `halo_profiles_hr.py`: FoF b = 0.2 (>= 15 particles) on 8 sub-cubes covering [50, 450)^3 (50 Mpc/h
inside the crop faces), truth haloes >= 1e13 matched by position (within R_200m, closest in log mass); per pair, around each run's own
shrinking-sphere centre, all particles: rho(r) in shells of r / R_t (R_t = R_200m of the truth FoF mass), sigma_3D and bulk velocity inside
R_t, the (v - v_bulk) component distribution. Stacks aggregate first (sum of rho, then the ratio). Self-test truth vs truth: 1.000 everywhere.
results/halo_profiles_hr.json, ..._steps_eps.json; figures/halo_profiles_hr.{pdf,png}. Dynamics of the crop: 90 / 128 / 124 / 157 / 126 s
(1x / 2x / P3M / P3M 64 steps / P3M eps 0.1 dx) on one A100-40GB.

**Absolute velocity check first** (v = 100 E(1) D'(1) pi = 37.80 km/s per unit pi, the RSD shift's factor): bulk flows of 7.8 Mpc/h
Lagrangian blocks vs Gadget's, every arm: slope 0.992-0.994, correlation 0.997-0.999 (rms 435-437 vs 438 km/s). Per-particle rms
461 / 470 / 475 vs 488 km/s (1x / 2x / P3M).

| truth mass (h^-1 M_sun), haloes | arm | matched | FoF mass ratio | sigma_v ratio (16-84%) | rho / rho_t at 0.06 / 0.13 / 0.29 / 0.67 / 1.5 R_t |
|---|---|---|---|---|---|
| 1e13-3e13 (6499; sigma_t 329 km/s) | 1x / 32 | 95% | 0.87 | 0.47 (0.41-0.54) | 0.09 / 0.22 / 0.50 / 1.14 / 1.33 |
| | 2x / 32 | 97% | 1.02 | 0.69 (0.63-0.75) | 0.15 / 0.38 / 0.73 / 1.29 / 1.08 |
| | P3M / 32 | 98% | 1.01 | 0.81 (0.76-0.85) | 0.35 / 0.64 / 0.92 / 1.17 / 1.03 |
| | P3M / 64 | 98% | 1.01 | 0.81 | 0.35 / 0.64 / 0.93 / 1.17 / 1.02 |
| | P3M / 32, eps 0.1 dx | 98% | 1.01 | **0.86** | **0.41 / 0.69** / 0.95 / 1.15 / 1.04 |
| >= 3e14 (38; sigma_t 1060 km/s) | 1x / 32 | 37 / 38 | 1.01 | 0.76 | 0.23 / 0.48 / 0.91 / 1.32 / 0.97 |
| | 2x / 32 | 38 / 38 | 1.01 | 0.86 | 0.41 / 0.74 / 0.99 / 1.18 / 0.94 |
| | P3M / 32 | 38 / 38 | 1.00 | 0.89 | 0.46 / 0.73 / 0.95 / 1.20 / 0.96 |
| | P3M / 64 | 38 / 38 | 1.01 | **0.91** | **0.64 / 0.86 / 1.00** / 1.15 / 0.93 |
| | P3M / 32, eps 0.1 dx | 38 / 38 | 0.99 | 0.90 | 0.42 / 0.72 / 0.95 / 1.20 / 0.97 |

(3e13-1e14 and 1e14-3e14 lie between, monotonically; all in the JSON.) Bulk velocities agree to 1-3% of sigma in every P3M arm; the
velocity-component distribution of P3M has the truth's shape (kurtosis -0.11 .. -0.16 vs -0.12 .. -0.15; the 1x mesh's is +0.5 at low mass:
a cold core plus infall). The 10 most massive haloes one by one: masses within 1-3% (P3M), sigma 8-13% low, centres within 0.04-0.11 R_t;
the 3e15 halo's 0.34 R_t centre offset and 150 km/s bulk offset are the same in every arm (a merging system: the shrinking sphere picks
another sub-clump), not a model error.

Reading. (1) Masses, matching and bulk motions are right; INTERNAL structure is not: cores too shallow, the mass pushed from < 0.3 R_t to
~0.7 R_t, dispersions 9-19% low with P3M (2x mesh 14-31%, 1x 24-53%). (2) Two different limits: the massive-halo cores are TIME-step
limited (64 steps: 0.06 R_t 0.46 -> 0.64, sigma 0.89 -> 0.91; softening no help there), the low-mass haloes FORCE-resolution limited (eps
0.1 dx: sigma 0.81 -> 0.86; 64 steps no help there). Neither closes the gap: the truth's softening is ~0.025 Mpc/h (1/40 of the spacing) and
Gadget's steps are adaptive; ours are 0.146 Mpc/h and 32-64 global steps. The 1x mesh beyond r_cut (ringing at 2-4 dx) is the third
candidate, not separated here. (3) Inner shells below ~eps are not a claim (0.06 R_t of a 1e13 halo is 0.04 Mpc/h). Next levers, untested:
eps 0.1 dx + 64 steps together; multiple pair kicks per step in dense cells (the kernel's dense class is now cheap); the gradient
irreproducibility at eps 0.1 dx (sec 14) limits the smaller softening to forward use until checked.
