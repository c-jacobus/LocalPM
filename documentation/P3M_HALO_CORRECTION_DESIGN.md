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
