# The chunk force as convolutions only: design (2026-10-23, not built)

User: "completely reevaluate the computational shape of these operations in light of these results ... structure things entirely
like convolutions in PM space with LPT BCs and long-range force entering that way."

## What the 2026-10-22/23 results say about the current shape

(GRAVITY_SPLIT_RESULTS, sections from "Matched-IC forward vs Gadget-III".)

1. The force's accuracy problem was the long range's SOURCE (2LPT instead of evolved), not its operator. The chunk-local evolved
   source (`QH_LRSRC=local`) equals a global per-step solve to every printed digit, so nothing beyond the chunk window needs to be
   evolved: the far field of the outside may stay 2LPT.
2. Imposing the 2LPT field as a Dirichlet BOUNDARY is what hurts when the boundary is close (no-split run: boundary 31 Mpc/h from
   the core, -0.4% in P below k = 0.1, 2-7x in 1 - r; 8 + 8 cycles = 4 + 4, so it is the boundary, not the solver). A Dirichlet
   boundary forces the window's OWN residual mass to the wrong field at the edge (image charges); only distance hides it.
3. The 2x mesh is expensive because the split's widest Gaussians are evaluated on the finest grid. Measured kernel
   (`fit_kernel_potential`): 1x mesh 7 Gaussians, sigma/h 0.6-6.8, 211 taps per axis in total; 2x mesh 10 Gaussians, sigma/h
   0.6-13.6, **494 taps** -- 2.3x the work per cell on 8x the cells (about 19x the 1x short-range convolution). Nothing in that
   kernel needs the fine grid above sigma/h ~ 3.
4. The local scheme pays for its long range with a second and third deposit (evolved and 2LPT, on a separate 48-padded mesh), a
   57-tap Gaussian on that fine padded mesh, a restriction, and a 111^3 Dirichlet multigrid per chunk-step: about 22 s per Gpc^3
   at dx = 0.98, 12 steps.

## The proposed shape

One kernel, one deposit, one gather per chunk-step. With W the chunk's open window (core + buffer + ghost layer), G a Gaussian-sum
approximation of the Poisson Green's function over ALL scales (sigma from 0.6 h_fine up to the window size), and G_far its part with
sigma >= sigma* (the present split scale):

    phi(x)  =  G (*) rho_ev|W   +   B_k(x)                      evolved particles + ghost shell, open (zero-padded) convolution
    B_k     =  Phi_LPT,k  -  G_far (*) rho_LPT,k|W              per epoch k, independent of the dynamics: precomputed

* **The first term** is the whole self-gravity of the window's own mass, short and long range together, as an open convolution.
  It is exact free-space gravity for what the chunk evolves: no boundary condition, so no image charges. Translation-invariant kernel,
  odd gradient, matched CIC deposit and gather: pairwise momentum conservation is exact (the CLAUDE.md non-negotiable), which the
  Dirichlet window does not have.
* **B_k is the LPT boundary condition entering as a field instead of a boundary.** It is the far field of all the 2LPT mass, minus
  the far field of this window's own 2LPT mass (which the first term replaces with the evolved version). Inside the core it is the
  field of the mass OUTSIDE the window at scales >= sigma*, where 2LPT is right to ~1e-4 (the lptbc gates). If the window is all
  2LPT (rho_ev = rho_LPT) the sum reduces exactly to G_near (*) rho_LPT + Phi_LPT: the production force. That is the first gate.
* The truncation of G at the window acts on rho_ev - rho_LPT, which is close to mass-neutral (the same particles, displaced), so the
  error is a dipole tail, not a monopole.
* **Multilevel evaluation (the cost win).** Each Gaussian is evaluated on the coarsest grid where it is still resolved (sigma/h in
  0.6-3, at most ~25 taps per axis): the fine (2x) level keeps 4 Gaussians (72 taps), the lattice level takes sigma/h 4-6 after one
  restriction, coarser levels take the rest; quintic Lagrange restriction / prolongation between levels (already in
  `long_range.py`), potentials summed on the fine level, one gradient, one gather. Fine-level work: ~72 taps + transfers instead of
  494, about 5x less on the dominant term; each coarser level is 1/8 of the one above. This is exactly the FFT-free IC's own
  structure (fine separable Gaussian sum + coarse-level poles, `hyppm/ic`; matched against FFT to 3e-4 in evolved fields), applied
  to the N-body force. The level-by-level discrete-symbol fit with the transfer operators included is the GRAVITY_SPLIT_SOLVER
  sec 2.3 "S-G compensation" fit; it also removes the un-deconvolved long-range deposit window the no-split run priced at ~0.2 points
  of P at k = 0.1-0.5.
* **Adjoint.** Every piece is a fixed linear map with a symmetric kernel: the VJP is the same convolution (sepconv's custom VJP),
  no multigrid custom_vjp, no iteration counts. B_k is linear in the IC fields, so the gradient reaches them.

## What it removes, per chunk-step

| current (local scheme, 2x mesh) | proposed |
|---|---|
| fine deposit + 494-tap short-range kernel + 21-tap derivative | fine deposit + ~72-tap fine level + small coarse levels + one derivative |
| two more deposits on a 48-padded mesh (evolved and 2LPT) | none (the fine deposit is reused; the 2LPT part is in B_k) |
| 57-tap Gaussian on the padded fine mesh + restriction | restriction of the fine deposit (part of the multilevel pass) |
| 111^3 Dirichlet multigrid (2 V + 2 DC) with the LPT shell | none |
| two gathers (short range on the 2x mesh, long range on the 1x mesh) | one gather |

Estimate, to be measured, not quoted: 2x mesh / 24 steps from 228 s to ~60-110 s per Gpc^3 of dynamics at the same accuracy;
the evolved long range at dx = 1.95 / 1x mesh at roughly the production cost (5.6 s -> ~2-3 s per Gpc^3, production 1.8 s).

## Where B_k comes from

* **Phase 1 (no new physics):** Phi_LPT,k = the per-epoch global coarse 2LPT potential the harness and the lptbc allreduce already
  compute; G_far (*) rho_LPT,k|W from the chunk's own 2LPT deposit, once per epoch. This is the gated local scheme's algebra with the
  Dirichlet solve replaced by a convolution, so it must reproduce `QH_LRSRC=local` to ~1e-4.
* **Phase 2 (no communication after the ICs):** the far field of the outside 2LPT mass from an extended Lagrangian window of COARSE
  blocks (4^3 lattice points displaced by their block-mean 2LPT displacement: 64x fewer deposits) taken from the IC halo, instead of
  the global per-epoch potential. Not the analytic Eulerian potential with a first-order shift (`lpt_bc.bc_potential`) over the
  whole window: that was gated only on a boundary 82 Mpc/h out, and inside the window its mismatch with the deposited 2LPT density is
  not small at sigma* = 7-14 Mpc/h.

## Gates and order of work (harness first, `quijote_hr_matched_forward.py`, both spacings)

1. `QH_LRSRC=conv` with rho_ev -> rho_LPT: equals the production run (P, 1 - r per band to 1e-4).
2. Force at step 0 vs the local scheme (rms, core particles) and momentum conservation in the periodic limit
   (`kernelsplit.assert_momentum_conserved`).
3. z = 0 bands vs `QH_LRSRC=local` at 1x / 12 and 2x / 24 from a = 0.05: equal to ~1e-4.
4. Timings, compile-warm, against the table above. Only then: the multilevel refit (step 3 of the design), Phase 2, and the port into
   `chunk_hmc_mosaic.make_chunk` / `lightcone_hmc_mosaic` with its adjoint, plus the per-step mesh activation (fine level only late)
   and the per-tile lightcone stop, both of which become trivial in this form.

Non-negotiables check: static regular mesh; CIC deposit and gather; real-space separable convolutions and local finite-difference
gradients, no FFT in the force; translation-invariant kernels, so exact momentum conservation; the split survives only as the
level assignment of Gaussians, never as two force paths with different meshes.

## Results, 2026-10-23 (jupyter node nid002104, 4 x A100-40GB): Phases 1 and 2 BUILT and gated in the harness

Code: `hyppm/gravity/split/multilevel_conv.py` (the operator), `short_range_gsum.make_open_multilevel` (the short range on it),
harness modes `QH_LRSRC=conv` (long range) and `QH_NEAR=ml` (short range) in `investigations/quijote_hr_matched_forward.py`.

**Operator gate** (`investigations/gate_multilevel_conv.py`, `results/gate_multilevel_conv.json`): the Poisson tail
exp(-k^2 s0^2/2)/k^2 as Gauss-Legendre in ln s (2 panels x 2 nodes per octave: 6.7e-5 of the full 1/k^2 kernel at any k), one
octave per level, open zero-padded levels, quintic transfers. Against an exact no-wrap FFT of the same Gaussian sum (n = 88,
s_max = n h0): force rms error 3.4e-3 when Gaussians sit at 1.5 cells of their level, 5.1e-4 at 2.0, **1.7e-4 at 2.5 (the default;
level 0, which has no transfer, keeps anything >= 1.5 cells)**. 24 Gaussians on 6 levels for the 88^3 coarse window.

**Phase 1, the long range as a convolution with the LPT field** (`QH_LRSRC=conv`): w_k = PW_k + far(evolved - 2LPT deposit of the
chunk's L^3 lattice, on a 352^3 padded fine mesh, 2-cell anti-alias Gaussian, F = 4 restriction), no Dirichlet solve. Equal to the
Dirichlet chunk-local scheme in P to every printed digit at both spacings; 1 - r within 2-5% (1024^3, 1x / 12: 2.63e-5 vs 2.55e-5 at
0.1-0.2, 3.19e-4 vs 3.13e-4 at 0.3-0.5; 2x / 24 / a = 0.05: -0.23 / -0.34 / -0.71 / -1.84% at 0.1-0.2 ... 0.5-0.75 in both, 1 - r
2.40e-5 / 8.48e-5 / 2.90e-4 vs 2.31e-5 / 8.24e-5 / 2.83e-4).

**Phase 2, the short range's wide Gaussians on coarser levels** (`QH_NEAR=ml`; `gate_short_range_multilevel.py`): force 1.0-1.3e-4
rms vs the all-fine kernel; the convolution itself 29 -> 20 ms on the 320^3 mesh (1x), **425 -> 161 ms on the 640^3 mesh (2x)**.
On the forward: fid512 1x / 12 and 2x / 24 / a = 0.05 equal to conv-only within 2e-4 in P at every band.

**Dynamics cost, compile-warm (forward-call increment of a later group of 4 chunks; per Gpc^3 = x 2 at 512^3, x 16 at 1024^3):**

| configuration | production (2LPT long range) | Dirichlet local | conv | conv + multilevel short range |
|---|---|---|---|---|
| fid512, 1x / 12 | 1.8 s | 5.6 s | 2.2 s | 2.2 s |
| fid512, 2x / 24 / a = 0.05 | -- | 35 s (2x / 24, a = 0.1) | 23 s | **10.6 s** |
| 1024^3, 1x / 12 | 30 s (cold, whole run) | 52 s / 7.4 s per group of the 24-step run | 4.6 s per group (~74 s) | (pending) |
| 1024^3, 2x / 24 / a = 0.05 | -- | 12.8 s per group (205 s) | 11.4 s per group (183 s) | **5.45 s per group (87 s)** |

* **The recommended spec (1024^3, 2x mesh, 24 steps from a = 0.05, evolved long range) at 87 s per Gpc^3 of dynamics, 2.4x
  faster than the Dirichlet local scheme, accuracy unchanged** (`results/quijote_hr_matched_0_b24_g8_mf2_np24_a0.05_conv_ml.json`:
  -0.23 / -0.34 / -0.72 / -1.86% at 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75, 1 - r 2.40e-5 / 8.48e-5 / 2.89e-4 / 8.68e-4).
* The evolved long range now costs ~20% over production at 1x (2.2 vs 1.8 s per Gpc^3 at 512^3), not 3x.
* On the 2x mesh the short range was the cost; with its wide Gaussians moved off the fine mesh the 512^3 2x / 24 forward dynamics
  drop 3.3x against the Dirichlet local scheme.
* **The analytic LPT far field is RULED OUT as a replacement for the per-epoch potential** (`lpt_far_field_analytic_check.py`,
  fid512, CPU). The production L0 potential agrees with the spectral potential of the same 2LPT deposit to 1.9e-5 / 9.9e-5 / 6.6e-4
  in force at k = 0.006-0.02 / 0.02-0.05 / 0.05-0.1 (the operator is fine), but the analytic potential (D phi_1 + (E - D^2) phi_2
  from the IC displacements, G_sigma*-smoothed, first-order Eulerian shift) misses it by 4.3e-3 / 1.5e-2 / 4.9e-2 already at
  z = 9 (D = 0.16) and by 2.6e-2 / 9.4e-2 / 0.34 at z = 0; no second-order coefficient variant (E - D^2, E, -E, E + D^2/2) and no
  half-cell offset fixes it. It is physics, not bookkeeping: the deposit maps the UNSMOOTHED displacements to Eulerian space
  (the (1/2) d_i d_j (Psi_i Psi_j) mode coupling feeds the large-scale potential), which a smoothed first-order shift cannot
  carry. So B_k must come from deposited 2LPT particles: the per-epoch global coarse potential (the production allreduce, cheap,
  kept for now) or a per-epoch nearest-neighbour exchange of coarse 2LPT deposits. (`lpt_bc.bc_potential` uses this analytic
  form for lptbc's boundary values, where the boundary is 82 Mpc/h from the core and the gate held at 1e-4; it must not be used
  inside a window.)

**Per-component profile of one chunk-step** (`profile_conv_step.py`, C = 256 + 24, one A100-40GB; `results/profile_conv_step_*.json`):

| ms per chunk-step | deposit | short range (multilevel; all-fine) | SR gather | conv LR correction | LR window | LR gather | total |
|---|---|---|---|---|---|---|---|
| 1x mesh, dx 0.98 | 16 | 20 (29) | 12 | 22 | 2 | 14 | 87 |
| 2x mesh, dx 0.98 | 20 | **161** (422) | 46 | 27 | 2 | 12 | 269 |

On the 2x mesh the fine-level short range is still 60% of the step: next lever, the fine mesh only in late steps (`QH_MFSW=K`:
steps 1..K on the 1x mesh). At 1x the step is spread evenly; the conv correction (two deposits on the padded mesh) is the largest
piece and halves if the 2LPT deposit is moved to the per-epoch stage.

**The fine mesh only late (`QH_MFSW=K`: steps 1..K on the 1x mesh, the rest on the 2x mesh; conv + multilevel, 24 steps, a = 0.05).**
Compile-warm dynamics per Gpc^3 and accuracy:

| | dynamics | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 1 - r at 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75 |
|---|---|---|---|---|---|---|
| 1024^3, 2x throughout | 87 s | -0.23% | -0.34% | -0.72% | -1.86% | 2.40e-5 / 8.48e-5 / 2.89e-4 / 8.68e-4 |
| 1024^3, K = 8 | 67 s | -0.23% | -0.62% | -1.50% | -3.38% | 2.01e-5 / 5.86e-5 / 1.80e-4 / 5.73e-4 |
| 1024^3, K = 12 | 58 s | -0.22% | -0.64% | -1.62% | -3.66% | 2.02e-5 / 5.94e-5 / 1.89e-4 / 6.21e-4 |
| fid512, 2x throughout | 10.6 s | -0.05% | -0.34% | -1.29% | -3.56% | 3.88e-4 / 1.18e-3 / 3.01e-3 / 7.27e-3 |
| fid512, K = 8 / 12 / 16 | 8.4 / 7.2 / 6.0 s | -0.91 / -0.98 / -0.99% | -2.2 / -2.4 / -2.4% | -4.8 / -5.2 / -5.1% | -9.3 / -10.0 / -9.2% | 1.1e-4 / 3.2-3.5e-4 / 1.1-1.4e-3 / 3.6-4.7e-3 |

* **The switch is a TRADE, not a free saving: the early fine-mesh steps buy power and cost phases.** At 1024^3 the early fine mesh
  is worth ~0.3 / 0.8 / 1.5 points of P at 0.2-0.3 / 0.3-0.5 / 0.5-0.75 and costs 1.4-1.5x in 1 - r; whether it runs for steps 9-12
  or not hardly matters (K = 8 vs 12). At 512^3 the same mechanism is stronger: a force mesh at half the particle spacing in the
  early steps, while the particles still sit near their lattice, drives discreteness that decorrelates (all-2x 1 - r is 3x the
  1x value there).
* With the switch the 1024^3 forward has the BEST phases of any configuration (r > 0.999 through k ~ 0.75) at 58 s per Gpc^3,
  and P within 1% to k ~ 0.3. Whether an earlier 2LPT start (a = 0.025, which bought power and cost phases on the 2x mesh) recovers
  the power with the switch keeping the phases: next run.

## A 1 Gpc/h chunk on one A100-40GB, open BCs, 1x mesh (2026-10-23, `QH_LRSRC=convf`, `QH_C=512`)

User: "shoot for fitting a 1 Gpc chunk with buffer on GPU with aperiodic BCs and 1x mesh." One C = 512 + 24 chunk with the 8-cell 2LPT
ghost layer (L = 560, 176M evolved particles; Lp = 576; padded NF = 608), Quijote fiducial 512^3 (dx = 1.95), 12 steps from a = 0.1,
one A100-40GB (`QH_NDEV=1`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`). The `convf` step (restructured conv + multilevel):
* ONE deposit per step on the padded NF mesh: its Lp crop is the short-range source, all of it (escapers included) the long-range
  source; the 2LPT reference per epoch, B_k = PW_k - far(RS(2LPT lattice + ghosts)), precomputed once per forward (NP x 152^3).
* Short and long range summed on the Lp mesh, ONE 3-channel gather (six 1-channel gathers were 44% of the step).

| C = 512, compiled dynamics per chunk (in-process repeat, `QH_TIMEREP=1`) | time | peak | P-1 at 0.1-0.2 / 0.2-0.3 / 0.3-0.5 |
|---|---|---|---|
| production (2LPT long range, all-fine short range, `QH_LRSRC=lpt`) | 2.90 s | -- | -1.30 / -2.97 / -6.9% (C = 256 record) |
| convf, six 1-channel gathers | 4.79 s | 23.8 GiB | -1.00 / -2.79 / -6.73% |
| convf, one 3-channel gather | 3.50 s | 20.4 GiB | -1.00 / -2.79 / -6.73% |
| + anti-alias on the 2 dx grid (`QH_RS=2step`) | 3.45 s | 20.5 GiB | identical |
| + 4-cell Gaussian off the fine level (`QH_SR_RLO=2.0`) | 3.23 s | 20.4 GiB | -1.00 / -2.83 / -6.80% |
| both | **3.19 s** | 20.5 GiB | -1.00 / -2.83 / -6.80% |

* The single C = 512 chunk reproduces the C = 256 tiling (same evolved long range) to 1e-4 in every band, and is 1.8x cheaper in
  GPU-seconds per Gpc^3 (4.8 vs 8.8 at the time of measurement) for the smaller buffer fraction.
* T(k) = sqrt(P / P_Quijote) and r(k), production vs convf, same chunk: `figures/quijote_fid512_T_r_c512.png`
  (`quijote_fid512_T_r_plot.py`): T 0.9967 -> 0.9989 at k = 0.094, 0.9913 -> 0.9924 at 0.19, equal within 0.001 above; r slightly
  higher everywhere (0.99889 -> 0.99898 at 0.28); r > 0.999 to k ~ 0.28 in both (the 512^3 particle sampling).
* Per-component at C = 512, lattice-ordered particles (`profile_convf_c512.py`; random order made scatter/gather 3-4x slower):
  deposit 39 ms, anti-alias + restriction 27, far 8, short-range potential 78, derivative 5 / component, 1-channel gather 24,
  long-range window 5 / component. The B_k precompute is ~0.9 s of the 3.2-3.5 s; production pays a per-epoch 2LPT deposit too, in
  its source stage (not in its 2.90 s) -- sharing that deposit (own + non-own parts of one epoch's lattice) removes most of it.
* Memory: 20.5 GiB of the 40 GB card at C = 512 1x; the 2x mesh at C = 512 (1152^3 short-range mesh) was not attempted.

## Gradient of the convolution-shaped step (2026-10-23, `investigations/convf_grad_c512.py`, one A100-40GB)

The mosaic's gradient structure on one chunk: the reversible adjoint scanned backwards (`chunk_hmc_mosaic.back`'s scheme), per-step
VJP of the acceleration w.r.t. the midpoint positions, the ghost shell and the long-range input, cotangents carried to the psi_1 /
psi_2 windows through `initial_state`, `ghost_pos` and (convf) the per-epoch 2LPT reference B_k. Quijote fiducial 512^3, 12 steps
from a = 0.1, 1x mesh, open BCs, 8-cell ghosts. Scalar J = <g_x, x_final> + <g_pi, pi_final>; FD = central differences of J along a
random psi_1 direction.

Three things had to be fixed before the convf gradient was right and small, each found by a measurement:
1. **Baked constants.** The lattice and seeds captured as closure constants made XLA allocate 8.7-8.9 GiB extra at the first forward;
   pass them as arguments (CLAUDE.md's known trap).
2. **Float32 cancellation.** convf convolved the raw deposit m (~1 per cell) and subtracted the 2LPT reference afterwards: the far
   field of the uniform mass over a 600 Mpc/h window dwarfs the difference, and the scatter's nondeterministic summation order became
   force noise -- J differed by 7.6 between two identical forwards (production 0.05), reversibility residual 1.1e-3 Mpc/h, FD 16% /
   1% / 60%. Subtracting the fixed uniform background (1 on the lattice + ghost cells) from the deposit BEFORE the pipeline (exact in
   exact arithmetic): J repeat 0.03-0.08, reversibility 3.8e-5, FD below.  **The harness's `convf` forward has the same flaw and needs
   the same change before further accuracy work** (its band results matched conv to 1e-4, so the noise was below the P / r bands).
3. **Autodiff through the convolutions.** One step's acceleration VJP took 16.8 GiB at C = 256 (production 2.05): JAX transposes each
   shifted-slice sum into chains of padded full-size copies. The mesh pipeline (deposit -> 3-component force) is linear, so it now has an
   explicit transpose built from the forward pieces -- short-range potential symmetric, derivative antisymmetric, multilevel far field
   self-adjoint, restriction^T = prolongation / F^3, the force window by the same rules -- as a custom VJP with no residuals (production's
   `force_open_potential` does the same). Dot-product test 2.8e-6 (C = 256) / 1.3e-5 (C = 512), float32 roundoff. The per-epoch B_k
   precompute is rematerialised per epoch (`jax.checkpoint` inside the `lax.map`: storing all 12 epochs asked for 146 GiB at C = 512).

| C = 256 + 24 (28M particles), compiled | forward | gradient | grad / fwd | GPU peak | reversibility rms | FD rel. err. at eps 0.02 / 0.01 / 0.005 |
|---|---|---|---|---|---|---|
| production (2LPT long range, all-fine short range) | 0.49 s | 1.64 s | 3.3 | 8.7 GiB | 2.6e-5 Mpc/h | 3.5% / 1.4% / 3.6% |
| convf (evolved long range, multilevel, custom adjoint) | 0.61 s | 2.08 s | 3.4 | 9.6 GiB | 3.8e-5 Mpc/h | 0.5% / 0.7% / 3.9% |

| C = 512 + 24 (176M particles, one 1 Gpc/h chunk) | forward | gradient: XLA compile-time requirement |
|---|---|---|
| production | 2.86 s | 42.4 GiB (temp 27.6 + args 10.3 + outputs 4.4); 38.3 GiB with the float32 initial state + in-graph lattice |
| convf | 3.45 s | 45.1 GiB (temp 30.4 + args 10.3 + outputs 4.4); 45.1 GiB with the same changes (the lattice moved to temp) |

Executed on the A100-40GB: production's 38.3 GiB fails at `XLA_PYTHON_CLIENT_MEM_FRACTION` 0.95 AND 0.99 (the 25.5 GiB temp pool
is one contiguous block on top of the resident arrays); buffer donation of the seeds and psi windows aliased 4.3 GiB of outputs but
the temp pool grew by the same amount (no net gain). The float32 initial state (`driver.initial_state` multiplies by float64 JAX
scalars from the cosmology tables) and in-graph lattice / background mask are kept in `convf_grad_c512.py` (`CG_QGRAPH=1`).

* C = 256 rerun with the float32 initial state and in-graph lattice: convf gradient 2.08 s, peak 9.5 GiB, requirement 7.97 GiB,
  reversibility 3.8e-5, repeat-forward J difference 0.02, FD 0.6% / 1.1% / 2.8% -- unchanged.
* **The 512^3 / Gpc gradient as ONE chunk does not fit a 40 GB A100 for either step; both fit an 80 GB A100** (consistent with the
  production record: the C = 512 lightcone chunk gradient with painting peaks at 68.8 GiB on 80 GB). As eight C = 256 chunks it fits
  easily (8.7 / 9.6 GiB per chunk). The new step costs +7% memory and +27% gradient time over production at C = 256, for the evolved
  long range.
* What is in the 45 GiB that a production mosaic would not carry: the harness's own seeds g_x, g_pi (2 x 2.1 GiB, in the mosaic the
  painting VJP's cotangents occupy the same place) and the lattice Q passed as an argument (2.1 GiB; in-graph in the mosaic). Levers to
  get C = 512 under 40 GB, not yet tried: the lattice in-graph, the float64 initial state (f64[n, 3] buffers appear in the graph),
  the 3-component mesh force gathered per component in the backward too.
* NOT done: the port into `lightcone_hmc_mosaic` itself (painting, lightcone crossings, the tracer and the sharded inference layer);
  this is the force and its adjoint in the mosaic's gradient structure on one chunk.

## The default on the HR Quijote field: a 2 x 2 x 2 mosaic of C = 512 open chunks (2026-10-23, user: "set these as defaults and try a mosaic")

`QH_LRSRC=convf` is now the harness default (`quijote_hr_matched_forward.py`; CLAUDE.md conventions). Quijote HR sim 0 (1024^3, dx =
0.98), 8 chunks of C = 512 + 24 with 8-cell 2LPT ghosts (500 Mpc/h each), open BCs, 1x mesh, 12 steps from a = 0.1, four
A100-40GB (one chunk per GPU per group, two groups). Harness fixes needed at this chunk size: each chunk's psi windows and coarse
potential windows go straight onto their own GPU (`jax.device_put_sharded`) -- a stacked group array landed whole on GPU 0 first
(2 x 9.2 GB), which ran it out of memory in the forward and DEADLOCKED the source stage's pmap (the other replicas waited at the
collective rendezvous for 10 min).

| HR sim 0, 2 x 2 x 2 of C = 512 | compiled dynamics | GPU peak | P-1 at 0.05-0.1 / 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75 | 1-r at 0.1-0.2 / 0.3-0.5 / 0.5-0.75 |
|---|---|---|---|---|---|
| production (lpt) | 3.06 s per 4 chunks (6.1 s per Gpc^3) | -- | -0.81 / -1.78 / -2.88 / -4.50 / -7.7% | 8.7e-5 / 8.2e-4 / 2.3e-3 |
| **new default (convf)** | **3.49 s per 4 chunks (7.0 s per Gpc^3)** | 23.8 GiB | **-0.15 / -0.50 / -1.23 / -2.83 / -6.1%** | **2.6e-5 / 3.1e-4 / 1.0e-3** |
| new default, 4 x 4 x 4 of C = 256 (same field) | 0.61 s per 4 chunks (9.8 s per Gpc^3) | 21.0 GiB | -0.15 / -0.50 / -1.24 / -2.83 / -6.1% | 2.6e-5 / 3.2e-4 / 1.05e-3 |

* Both reproduce their C = 256 tilings to the printed digit (production's C = 256 record -0.81 / -1.78 / -2.88 / -4.50; the
  evolved-source C = 256 runs -0.15 / -0.50 / -1.23 / -2.82): the chunk size changes nothing in accuracy, only in cost.
* Cost: the whole 1024^3 box's dynamics in 7.0 s of compiled time on one 4-GPU node (14% over production); the same default step
  at C = 256 takes 9.8 s (bigger chunks: 1.4x), and the pre-restructuring conv step at C = 256 took ~74 s.
* T(k) and r(k): `figures/quijote_hr_T_r_c512.png` (T 0.9941 -> 0.9987 at k = 0.10, 0.9874 -> 0.9955 at 0.21, 0.9837 -> 0.9922 at
  0.29; r 0.99963 -> 0.99988 at 0.29, 0.99849 -> 0.99937 at 0.54; r > 0.999 extends from k ~ 0.45 to ~0.7).

## Ported into the lightcone mosaic: `LH_FORCE=convf` (2026-10-23, user: "get this mode wired up for lightcone inference on aperiodic mosaics")

`hyppm/lightcone/lightcone_hmc_mosaic.py`, `make_lc_chunk`: opt-in `LH_FORCE=convf` (default `split` = unchanged), open tile (`CH_GHOST > 0`)
and 1x mesh only, pinned per run in `pm_order.json` (`force`, next to `lr` / `ghost`; a run without the field stays `split`). The
mosaic already produces, per chunk and epoch, the coarse potential window the harness calls PW_k (global solve or the lptbc local
solve), so the port is confined to the chunk:
* forward (`dynamics_lc`): B_k = PW_k - far(RS(2LPT lattice + ghosts at epoch k)) for every epoch, then the scan steps with
  `accel` = one deposit on the padded NF^3 mesh, `field` (multilevel short range + B_k + far(RS(m - background)), custom VJP with the
  explicit transpose), one 3-channel gather -- the code of `investigations/convf_grad_c512.py`;
* backward (`back_lc` / `chunk_bwd`): the reverse scan's per-step VJP is taken wrt (x_mid, B_k, ghost psi); the B_k cotangents go
  through the VJP of the precompute to the interior psi (2LPT lattice positions), the ghost psi and the potential windows (identity).
  The forward's B_k is CACHED (NP x nwin^3: 33 MB at C = 256) and passed to the backward in the potential-window slot, so the
  precompute's primal is dead code there; its linear part far o RS has an explicit transpose (`LH_CONVF_PREP_T=1`, no residuals).
* exact speed-ups that also serve the split force: smoothing + restriction interleaved per axis (`long_range.gaussian_restrict` /
  `prolong_gaussian`, `LH_GR_INTERLEAVE=1`): the long-range source's 400^3 window 13.0 -> 7.3 ms per epoch at C = 256, convf's
  anti-alias 4.7 -> 2.2 ms, the transposes 8.2 -> 3.5 / 2.7 -> 1.6 ms; max rel 3e-7, dot-product tests 2e-7 - 5e-7.

**Gates** (HEFT combined, lptbc, G = 8, B = 24, CIC, one A100-80GB; `results/gate_lc_*`):

| gate | split | convf |
|---|---|---|
| transpose dot-product tests (field / B_k), printed at build | -- | 1.3e-6 / 4.1e-7 (C = 256) |
| FD gradient along smooth directions (2 x 2 x 1 of C = 128, R_S 30), best rel per direction | 3.7e-5 / 1.5e-4 | 1.0e-4 / 1.7e-4 (h^2 convergence) |
| tiling independence: 4 x 4 x 2 of C = 64 vs 2 x 2 x 1 of C = 128, same noise and volume -- galaxy P-1 / 1-r, k >= 0.025 | <= 4e-5 / 1.4e-5 | <= 7e-5 / 2.0e-5 |
| ... lowest shell (k < 0.025, few modes) | 2.3e-4 | 6.6e-4 |
| run-to-run floor of the gradient (identical runs; GPU atomics) | max rel 2.6e-3, rms 1.7e-4 | max rel 1.1e-3, rms 1.6e-4 |
| the exact speed-ups vs the first port (forward / gradient) | -- | 5.7e-6 (floor) / within the gradient floor |

`gate_lc_grad_fd_smooth_lptbc_C128B24_2x2x1_G8_convf.json`, `gate_lc_speed_equivalence_tile64_vs_128_{convf,split}.json`,
`..._convf_floor.json`, `..._split_floor.json`, `..._convf_opt1_vs_port.json`.

**Physics on the mosaic, convf vs split, same noise** (2 x 2 x 1 of C = 128, lightcone matter): P_convf / P_split - 1 = +0.37 / +0.29 /
+0.17 / +0.16 / +0.16% at k = 0.05-0.1 / 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75, 1 - r <= 1e-5 to k = 0.5 -- the harness's gain against
Quijote at this spacing (+0.30 / +0.18 / +0.17% at 0.1-0.2 / 0.2-0.3 / 0.3-0.5, the fid512 rows above) reproduced. Evolved field
sigma 2.82, skewness 27, max 659 (the absolute check).

**Cost** (2 x 2 x 1 of C = 256 + 24, 4 chunks in sequence on one GPU, lite, `bench_lc_chunk512_full.py`, compiled):

| | forward | gradient |
|---|---|---|
| split | 5.5 s | 12.8 s |
| convf, first port | 6.3 s | 14.1 s |
| convf, B_k cache + transpose + interleave | 5.8 s | 13.1 s |
| convf + `LH_IC_VJP_SLABS=1` (IC pass-2 VJP 1330 -> 440 ms per 450^3 window; opt-in) | 5.8 s | **9.7 s** |

Per step (`profile_lc_convf_step.py`, C = 256): convf accel 33.9 ms vs split 37.6, accel + VJP 78.3 vs 81.2 -- the step itself is not
dearer; what remained was the per-forward B_k precompute (149 ms per chunk), now paid once.

**HMC smoke in the inference driver** (`lightcone_map_sharded.py` LA_MODE=hmc, LA_SMOKE=1, 3 trajectories of L = 8 at eps 0.01 then
0.05, 2 x 2 x 1 of C = 256 + 24, open tile, lptbc, HEFT, mock; `/pscratch/sd/c/cjacobus/hyppm_runs/convf_smoke/run_hmc.{sh,out}`):

| force | traj 0 (eps 0.01) dH | traj 1 (0.05) | traj 2 (0.05) | s per trajectory | host RSS |
|---|---|---|---|---|---|
| split | +0.0046, accepted | +1.5, rejected | -1.16, accepted | 243-274 | 24.8 GB |
| convf | -0.0013, accepted | +1.5, rejected | -1.12, accepted | 246-277 | 26.0 GB |

Health checks identical (realisation kurtosis 0.00, A outside the footprint 1.00-1.06 in the lowest shell); sigma_8 0.8334 vs 0.8340.
The energy error is set by the step size, as for the long-range modes on 2026-10-22: the convf gradient is as consistent with its
forward in the Hamiltonian flow as the split one.

**DEFAULT since 2026-10-23** (user: "make convf the default and turn on the slab rule, check first that this is comparable in speed
and accuracy"): `LH_FORCE=auto` -> convf on the open tile at the 1x mesh (the inference driver's default tile), split elsewhere;
`LH_IC_VJP_SLABS=1`. The check, both with the slab rule (`bench_lc_chunk512_full_here_c512_{split,convf}.json`, one 1 Gpc/h chunk of
C = 512 + 24, G = 8, lptbc, HEFT, one A100-80GB, BFC): split 7.8 / 12.7 s forward / gradient, peak 68.5 GiB; convf 8.2 / 12.8 s, 68.7 GiB
(+5% / +1%). At C = 256 (2 x 2 x 1): split 5.5 / 12.8 s without the slab rule, convf 5.8 / 9.7 s with it. Accuracy: the mosaic reproduces
the harness's gain against Quijote (above); seams, FD and HMC gates at the split force's level.

### Accelerating the convf default (2026-10-23, continued)

| change (all defaults now) | what | gate |
|---|---|---|
| CIC long-range SOURCE under convf (`LH_LP_ORDER` -> 2 when the chunk force is convf; an export wins) | B_k subtracts the window's 2LPT mass deposited with CIC, so the TSC source left a TSC - CIC residual inside the window; CIC is consistent and the scatter 17.7 -> 7.5 ms per epoch at C = 256 | harness vs Quijote fid512 (one C = 512 chunk): P - 1 at 0.05-0.1 / 0.1-0.2 / 0.2-0.3 / 0.3-0.5 = -0.07 / -1.00 / -2.79 / -6.73% (TSC) -> +0.03 / -0.91 / -2.74 / -6.68% (CIC), 1 - r better in every band (`QH_LPORD`, `quijote_hr_matched_fid512_b24_g8_convf_c512[_lp2].json`) |
| CIC block gathers (`PG_CIC_BLOCK=1`, `paint_gather._block8`) | the 8 CIC taps as ONE (2, 2, 2, C) slice gather (the TSC block path's idea): force gather 9.6 -> 8.6 ms, deposit VJP 7.6 -> 5.0 ms at 320^3 | values identical (0.0 difference, float32 and float64); mosaic gate at the run-to-run floor (`gate_lc_speed_equivalence_convf_cicblock_vs_now.json`) |
| (tried) block reads in the gather VJP's position term (`PG_GBWD_BLOCK`, opt-in) | no gain (17.7 vs 17.9 ms: the VJP is its atomic 3-channel scatter) and one more padded mesh copy | off |

**One C = 512 + 24 chunk (1 Gpc/h, open tile, lptbc, HEFT, one A100-80GB), compiled forward / gradient:**

| | forward | gradient | GPU peak |
|---|---|---|---|
| split (slab rule on) | 7.8 s | 12.7 s | 68.5 GiB |
| convf, first default | 8.2 s | 12.8 s | 68.7 GiB |
| **convf + CIC source + CIC block gathers (current defaults)** | **7.4 s** | **12.3 s** | 68.7 GiB |

Where one chunk spends it (`profile_lc_chunk_parts.py`, C = 256): forward 0.78 s = dynamics 0.70 (12 steps x ~34 ms acceleration + B_k
0.15 + crossings) + HEFT painting 0.06; backward 1.36 s = the reverse N-body scan 1.08 (12 x ~78 ms acceleration + VJP) + the painting
and B_k adjoints. Per step at C = 256 (`profile_lc_convf_step.py` and the piece timings): multilevel short-range potential 13.3 ms
(transpose 15.0), anti-alias + restriction 2.8, far 3.0, prolongation + derivatives 2.3; deposit 6.5, its VJP 5.0; force gather 8.6,
its VJP 17.7 (atomic). Remaining levers, not taken: the short range's 2.9h / 4.0h Gaussians off the fine mesh (QH_SR_RLO=2.0: -7% at
C = 512 in the harness for -0.04 to -0.07 points of P at k = 0.2-0.5 -- an accuracy trade, the user's call); a hand-written
fixed-layout convolution kernel (sepconv's own note); the atomic scatter in the gather VJP.

### Hand-written short-range kernels (2026-10-24, user: "try the hand-written kernel, report on impacts to speed, memory, and accuracy")

`hyppm/gravity/split/pallas_conv.py`, opt-in `HYPPM_SR_PALLAS=1` (read in `short_range_gsum.make_open_multilevel`'s potential: the
convf force's short range and its transpose). Pallas on the TRITON backend (`backend="triton"`): the default Mosaic GPU backend does
not compile on the A100 (`nvvm.cp.async.bulk.wait_group ... not supported on sm_80`). Design: a tiled 1-D pass kernel whose every tap is
ONE coalesced masked tile load at an offset along the convolution axis (L1 / L2 cached), accumulated in registers; it reads at an
OFFSET (the separable chain's crops are free) and the last pass of each Gaussian adds its weighted result into the running potential
(no per-Gaussian output). Per Gaussian: the minor-axis (z) pass stays XLA's (at the bandwidth floor already: 0.27-0.41 ms on 352^3, the
kernel 0.48-0.86), the y and x passes are the kernel (axis 1: 0.72-0.79 -> 0.35-0.52 ms, axis 0: 0.50-1.02 -> 0.34-0.47 ms; the XLA path
goes through transposed copies on these axes). A per-output-tile 3-D fusion is not possible here: Triton cannot slice register
tensors and a halo tile does not fit shared memory.

| | XLA (sepconv) | Pallas | |
|---|---|---|---|
| fine-level Gaussian sum, 320^3 (C = 256 open mesh) | 9.24 ms | **5.50 ms** | 1.7x |
| whole short-range potential (+ the coarse levels, 2.1 ms), 320^3 | 12.09 ms, temp 1.03 GiB | **9.16 ms, temp 0.45 GiB** | |
| whole short-range potential, 576^3 (C = 512) | 74.5 ms, temp 5.53 GiB | **58.4 ms, temp 2.38 GiB** | |
| values (float32) | -- | max rel 2.2e-7, rms 9.6e-8 | `results/gate_pallas_sr.json` |
| 2 x 2 x 1 of C = 256 (4 chunks, one GPU), fwd / grad | 5.32 / 9.27 s, peak 19.9 GiB | **5.19 / 8.79 s**, peak 19.9 GiB | -2.4% / -5.2% |
| one C = 512 chunk, fwd / grad | 7.44 / 12.37 s, peak 68.7 GiB | **7.26 / 11.64 s**, peak 68.7 GiB | -2.4% / -5.9% |

Accuracy: the mosaic forward is unchanged at the run-to-run floor (galaxy / matter fields max rel 6e-6 / 2e-6, `gate_lc_speed_equivalence_
convf_srpallas_vs_now.json`), so P(k) and r(k) against Quijote are unchanged by construction; the gradient differs from the XLA path by
rms 2.1e-4 (identical XLA reruns: 1.4-1.6e-4) and its FD gate passes at the XLA path's level (best rel 7.8e-5 / 1.6e-4 vs 1.0e-4 / 1.7e-4,
`gate_lc_grad_fd_smooth_lptbc_C128B24_2x2x1_G8_convf_srpallas.json`). Memory: the potential's own scratch halves, the chunk's peak does
not move (set elsewhere). The kernel is a 1.7x win on its target but the target is ~10% of a step; the end-to-end gain is 2-6%.
Bigger targets for the same kernel: the FFT-free IC's fine synthesis (pass-2 forward + VJP 0.9 + 2.1 s per C = 512 chunk), which
would need a custom VJP (the transpose of a valid pass = a padded pass with flipped taps); the anti-alias / restriction passes.

### The same kernel in the FFT-free IC's fine synthesis (2026-10-24, user: "use time remaining to test the custom IC kernel")

Opt-in `SEPCONV_PALLAS=1`: `sepconv.conv1d_fast` runs the two MAJOR-axis passes through `pallas_conv.conv_pass` (taps reversed:
conv1d_valid's out[i] = sum_j w[j + J] x[i + J - j]), the minor axis stays XLA's; used by `synthesize_fine` and by
`fftfree_ic_chunked.fine_linear`'s explicit transpose (no autodiff through the kernel is needed -- the IC's fine synthesis already
has its own transpose). Of a Gaussian's 9 delta + psi passes, 7 are on the major axes. Gate `investigations/gate_pallas_ic.py`
(`results/gate_pallas_ic.json`), the production pass-2 windows and slab counts:

| | XLA | Pallas | |
|---|---|---|---|
| C = 256 (450^3, 1 slab): fine synthesis / its transpose (2 slabs) | 114 / 208 ms, temp 7.80 / 5.29 GiB | **94 / 177 ms**, temp 7.23 / 5.11 GiB | -18% / -15% |
| C = 512 (706^3, 2 slabs): fine synthesis / transpose | 529 / 979 ms, temp 31.8 / 22.4 GiB | **388 / 680 ms**, temp 30.1 / 21.7 GiB | -27% / -31% |
| values | -- | max rel 3.3e-7 (delta, psi, transpose); the Pallas pair's dot-product test 1.2e-7 | |

In the model (one A100-80GB, HEFT combined, current defaults; both kernels are independent switches):

| | forward | gradient | GPU peak |
|---|---|---|---|
| 2 x 2 x 1 of C = 256, both off | 5.32 s | 9.27 s | 19.9 GiB |
| + IC kernel (`SEPCONV_PALLAS=1`) | 5.20 s | 8.75 s | 19.8 GiB |
| + IC and short-range kernels | **5.08 s (-4.5%)** | **8.55 s (-7.8%)** | 19.9 GiB |
| one C = 512 chunk, both off | 7.44 s | 12.37 s | 68.7 GiB |
| + IC kernel | 7.34 s | 11.62 s | 69.4 GiB |
| + IC and short-range kernels | **7.14 s (-4.0%)** | **11.28 s (-8.8%)** | 69.4 GiB |

Accuracy: the mosaic forward at the run-to-run floor (fields max rel 5.4e-6 / 1.9e-6), the gradient's difference rms 1.5e-4 = the floor
(`gate_lc_speed_equivalence_convf_icpallas_vs_now.json`), FD gate 8.7e-5 / 1.6e-4 (`..._convf_icpallas.json`). Memory: the synthesis'
own temporaries drop (0.2-1.7 GiB) but the C = 512 chunk's PEAK rises 0.7 GiB (68.7 -> 69.4 of the 76 GiB BFC pool) -- the custom calls'
outputs are not reused like XLA's fused buffers; at C = 512 that is a margin worth watching. Both remain OPT-IN (user, 2026-10-24).

### Pyramid short range on the 2x mesh (2026-11-04, user: "restructure the algorithm more like a CNN ... try this on the 2x force mesh")

`hyppm/gravity/split/pyramid_sr.py`; harness `QH_LRSRC=convf QH_MF=2 QH_PYR=1.2` (`quijote_hr_matched_forward.py`); gate
`investigations/gate_pyramid_sr.py`; step profile `investigations/profile_pyr_step.py`; all numbers `results/pyramid_2x_forward.json`.

**What changed.** The short-range kernel is the same fitted positive Gaussian mixture. `make_open_multilevel` evaluated each term
independently from the raw density: 5 terms (107 taps per axis) on the fine 640^3 mesh, the rest as P G R rho on coarser levels.
The pyramid evaluates them as a CASCADE, the way a CNN stacks small convolutions: v_1 = G_{0.6} rho, then v_k = G_{Delta_k} v_{k-1}
with Delta_k = sqrt(sigma_k^2 - sigma_{k-1}^2). The state is restricted to the lattice mesh once it is 1.2 lattice cells wide
(s_r). The fine level keeps 3 terms with 43 taps per axis; the lattice level takes the other 7. Two more pieces:
* **Transfer compensation:** a 9-tap stencil applied right after the restriction, least-squares 1 / tau(k). tau is the
  shift-averaged gain of the quintic P R pair: 0.996 at k h = 1, 0.961 at 1.5. A 1-D test showed the error is this coherent gain,
  not aliasing, and the compensation brings it from 3e-3 to 1e-4 in band.
* **Merged long range:** the long-range potential is added at level 1, before the last prolongation. The step then has one fine
  potential, one fine band-optimised derivative and ONE 3-channel fine gather. The lattice-mesh grad4 window and the second
  gather are gone.
* **Pallas:** the fine passes and the derivative use the Pallas/Triton pass for the major axes. This is forward only: there is no
  autodiff rule through `pallas_conv.conv_pass` yet (the transpose is the same pipeline reversed with flipped taps).

**Gate** (force vs the all-fine kernel on the 640^3 fine mesh, interior):

| | ms (force) | rel rms, clustered source | rel rms, white source | worst band |
|---|---|---|---|---|
| current multilevel (XLA / Pallas) | 145 / 118 | 2.3e-4 | 9.7e-5 | 1.4e-3 (k 2-3) |
| pyramid, 2 levels, s_r 1.2, compensated (XLA / Pallas) | 110 / **81** | 2.7e-4 | 1.3e-3 | 2.2e-3 (k > 3, white source only) |

Its remaining error is prolongation imaging above the lattice Nyquist (k > 3.2 Mpc/h^-1). **Three or four levels are WORSE:** the
k = 1-3 error is 1-2% (lattice -> 2 dx transition), measured, not understood. The default is 2 levels (`n_levels_max=2`).

**One C = 256 + 24 chunk-step, 2x mesh, dx 0.98** (same A100-80GB): old 231 ms (deposit 21, multilevel short range 145, fine
gather 34, conv long-range correction 18, window 2, lattice gather 10). New **137 ms** fused (deposit 18, long range 15, pyramid
potential with the long range 69, derivative 15, one gather 33). **1.68x.**

**Matched-IC forward vs Quijote HR sim 0** (1024^3, dx 0.98, 2x mesh / 24 steps / a = 0.05, 4 A100-80GB, debug jobs
60807191 / 193 / 194 / 744; compiled seconds per group of 4 chunks, P / P_Q - 1 and 1 - r):

| arm | s / 4 chunks | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 1 - r 0.1-0.2 / 0.3-0.5 / 0.5-0.75 |
|---|---|---|---|---|---|---|---|
| conv + ml (recorded spec) | 4.92 | -0.06% | -0.23% | -0.35% | -0.72% | -1.86% | 2.40e-5 / 2.89e-4 / 8.68e-4 |
| + `HYPPM_SR_PALLAS=1` | 4.09 | same | same | same | same | same | same |
| pyramid, long range unmerged | 3.19 | -0.05% | -0.22% | -0.32% | -0.69% | -1.83% | 2.40e-5 / 2.89e-4 / 8.66e-4 |
| **pyramid + merged long range** | **3.04** | **+0.01%** | **-0.04%** | **-0.08%** | **-0.46%** | **-1.60%** | 2.40e-5 / **2.82e-4 / 8.49e-4** |

The merged pyramid is 1.62x faster than the recorded spec (1.35x faster than it with its own Pallas kernel). Dynamics per Gpc^3 is
48.6 s against 78.7 s. It is better in P at every band and equal or better in r. The P gain is from gathering the long range
through the fine CIC window instead of the lattice-mesh one, and the grad4 window. Without the merge, the pyramid reproduces the
recorded spec to 0.03% at every band.

**At the production spacing (fid512, dx 1.95, fine 0.98; one A100, s per chunk)** the same arms read:
* conv + ml: 4.80 s; with Pallas 3.97 s.
* pyramid unmerged: 3.09 s, the record to <= 0.03%.
* pyramid merged: 2.96 s, with P +0.16 / +0.18 / -0.18 / -1.13 / -3.40% at 0.05-0.1 ... 0.5-0.75 (record -0.06 / -0.05 / -0.34 /
  -1.29 / -3.56%) and 1 - r 1-3% lower.
* **The apparent dx 1.95 overshoot is the fid512 REFERENCE, not the merge (resolved 2026-11-04, below).** Sourcing the long range
  from the fine deposit (`QH_PYR_FINESRC=1`) was tried first: it changed nothing in P and cost 4.61 s, so it is opt-in only.
* convf at 2x without the pyramid (per-epoch B_k, two gathers) equals conv + ml to 1.8e-5 rms in the evolved field (the same
  mathematics) and is not faster (4.91 s): the per-step 2LPT deposit it removes is not what costs at 2x.

**Not done:** the port into `lightcone_hmc_mosaic` (the 2x mesh there runs the `split` force). The gradient and the dx 1.95
question are answered in the next section.

### The pyramid's Pallas adjoint, the dx 1.95 diagnosis, and Abacus (2026-11-04, user: "write the Pallas VJP, using hand-coded adjoints and speed boosts wherever possible, benchmark vs existing. Diagnose and fix error in dx=1.95. generate figure")

**Fast path + hand-coded adjoint** (`pyramid_sr.make_fast`, `pallas_conv.conv_same`; harness default `QH_PYR_FAST=1`):
* `conv_same` is a same-size zero-padded Pallas pass with MASKED loads at the array edges, so no padded copy is made per pass.
  `dual=True` writes the cascade state v_k and accumulates c_k v_k into the level potential in the same pass. `y=, beta=` fuses an
  addend into the pass.
* The derivative reads the potential at an offset (`conv_pass`), with no crop copy.
* The adjoint is written out, not taped. Each level's cascade is transposed in Horner form,
  v0_bar = G_1 (c_1 u_bar + G_2 (c_2 u_bar + ... + G_K (c_K u_bar + vK_bar))), with the addend fused into each term's last pass, so
  the backward pass costs the forward's passes. The transfers transpose exactly (restrict_lagrange = prolong_lagrange^T / 8), the
  Gaussians and the compensation stencil are symmetric, and pads and crops swap. The derivative's transpose is the correlation of
  the zero-padded cotangent with the taps themselves. `custom_vjp` returns both cotangents (density and the merged long-range
  potential).
* **Gate** (`gate_pyramid_vjp.py`, n0 = 160, float32): forward vs the XLA pyramid 2.9e-7; dot-product test 4.0e-7; VJP vs
  `jax.vjp` of the XLA pyramid 7.3e-7 (density) and 2.9e-7 (long range).

**Benchmark, A100-80GB, float32, 640^3 fine mesh (C = 256 at 2x):**

| short-range operator | forward | backward | forward + backward | peak scratch |
|---|---|---|---|---|
| multilevel, autodiff (XLA) | 146 ms | -- | **OOM: asks 111.5 GiB** | -- |
| multilevel, explicit transpose -S sum D g (XLA) | 147 | 147 | 294 | 7.2 GiB |
| multilevel, explicit transpose, `HYPPM_SR_PALLAS=1` (the best existing) | 118 | 117 | 235 | 5.0 GiB |
| pyramid, XLA, autodiff | 113 | 126 | 239 | 5.5 GiB |
| **pyramid fast path, hand adjoint** | **73** | **77** | **150** | **3.6 GiB** |

(For the two linear pyramid rows the "forward + VJP" call only times the VJP: its backward pass needs no forward value and XLA
drops the forward. The table adds the two.)

**The whole chunk-step**, x_mid -> acceleration and its VJP (`profile_step_vjp.py`; deposits, gathers, long range included): old
(Pallas multilevel + explicit transpose, conv long range, two gathers) 197 / 393 ms forward / forward + VJP, 9.65 GiB. New
**128 / 245 ms, 7.6 GiB: 1.60x on the gradient's per-step cost.** At the 1024^3 HR forward the fast path reads **2.84 s per group
of 4 chunks** (XLA-pad pyramid 3.04; recorded spec 4.92: **1.73x**), with P and r identical to the XLA pyramid at every band.

**dx 1.95: not a forward error.** The merged pyramid looked +0.12 to +0.18% high at k < 0.2 against the Quijote fiducial 512^3
truth. Against Quijote HR sim 0 at the SAME spacing (its 1024^3-particle Gadget truth and its inputs Fourier-truncated to 512,
`pp_hr0_make_res512.py`; one A100, s per chunk):

| dx 1.95 vs Quijote HR | s / chunk | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 1 - r 0.1-0.2 / 0.3-0.5 / 0.5-0.75 |
|---|---|---|---|---|---|---|---|
| conv + ml (recorded spec) | 4.80 | -0.29% | -0.22% | -0.22% | -0.52% | -2.02% | 6.42e-5 / 8.43e-4 / 2.39e-3 |
| pyramid, unmerged | 3.16 | -0.28% | -0.20% | -0.19% | -0.48% | -1.98% | 6.42e-5 / 8.41e-4 / 2.38e-3 |
| **pyramid + merged long range** | **3.03** | **-0.09%** | **+0.01%** | **-0.04%** | **-0.33%** | **-1.82%** | **6.25e-5 / 8.27e-4 / 2.35e-3** |

At dx 1.95 the merged pyramid is the best arm against the higher-resolution reference, as it is at dx 0.98. The recorded spec reads
about 0 against fid512 but -0.2 to -0.3% against HR. The fid512 Gadget run (512^3 particles) therefore carries a ~0.2% deficit at
k < 0.3 relative to a 1024^3-particle run, and the merge only looked high against it. What it removes is real: the long range
read through the lattice-mesh CIC window and the grad4 window, uncompensated. Caveat: the two sims differ in realisation and
cosmology, so the 0.2% is a reading of the measurements, not a convergence test of fid512 itself. **The merged pyramid is the
recommended 2x configuration at both spacings; nothing in it needed fixing.**

**AbacusSummit c000_ph000 at dx 1.95** (`abacus_hr_prep.py`: 1024^3 over the periodic 2 Gpc/h box, z = 0.2, the public 3% A
subsample deposited at 1024^3, N implied = 6912^3 x 1.000007, sigma 5.76, skewness +35, 1.5% of cells above delta = 10, P_shot = 0.81;
harness `QH_RES=1024 QH_BOX=2000 QH_ZEND=0.2 QH_DIR=/pscratch/sd/c/cjacobus/Abacus_harness`, sim dir `abacus2gcb`).
* **IC normalisation (SAMPLING_RESULTS 9.74 applied):** the cached real-phase field is Abacus's CB field normalised with our growth
  and no divisor: sigma_8 0.8216, which is 1.0113 x Abacus's own CB sigma_8 0.8124. The first runs (dir `abacus2g`) therefore read a
  flat +2.3% in P at k -> 0, = 1.011618^2. The corrected ICs are psi1 / 1.011618 and psi2 / 1.011618^2 (sigma_8 0.81219, ratio
  0.9997), and k -> 0 reads -0.04% / -0.01%.
* Results (harness compare, shot noise NOT subtracted; `figures/pyramid_2x_spectra.png` subtracts it):

| dx 1.95 vs Abacus, CB-normalised | s / 4 chunks | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 1 - r 0.1-0.2 / 0.3-0.5 |
|---|---|---|---|---|---|---|---|
| conv + ml (recorded spec) | 4.88 | -0.51% | -0.72% | -1.17% | -2.30% | -4.83% | 1.75e-4 / 9.91e-4 |
| **pyramid + merged long range (fast path)** | **2.76** | **-0.30%** | **-0.51%** | **-1.03%** | **-2.17%** | **-4.69%** | **1.74e-4 / 9.85e-4** |

  Same ordering as Quijote: the merged pyramid is closer at every band and equal or better in r. The deficit growing with k is
  the 2x / 24 / a = 0.05 dynamics against Abacus, consistent with the 9.74 table (0.990 at k 0.25, 0.977 at 0.4). The dx 3.9
  Abacus set (512^3 over 2 Gpc/h) is particle-resolution limited for every code (bench_codes_matched_ic_abacus.json) and cannot
  rank the force variants: they agree there to 0.1%.

**Figure:** `figures/pyramid_2x_spectra.{png,pdf}` (`plot_pyramid_2x_spectra.py`, data `results/pyramid_2x_spectra.json`). It shows
P / P_ref - 1, 1 - r and 1 - r relative to the recorded spec for the three arms against Quijote HR (dx 0.98 and 1.95), Abacus
(dx 1.95) and Quijote fid512 (dx 1.95, the low reference). For Abacus, P is against the shot-noise-subtracted reference and r against
the raw one, with the subsample's floor 1 - sqrt(P_c / P) dashed: Abacus r sits ON that floor to k ~ 0.3, so only k >~ 0.4 ranks the
arms there (merged ~1% lower 1 - r). All three Abacus arms are drawn; the unmerged pyramid equals the recorded spec there too
(-0.54 / -1.31 / -3.02% vs -0.57 / -1.34 / -3.05% at k 0.1 / 0.3 / 0.5, shot noise subtracted; merged -0.32 / -1.21 / -2.91%).

### Ported into the lightcone mosaic; the default where it fits (2026-11-04, user: "port the pyramid into lightcone_hmc_mosaic and make it the default, test forward and backward")

**Wiring** (`hyppm/lightcone/lightcone_hmc_mosaic.py`):
* `LH_MF` sets the short-range force mesh (`make_chunk(MF=)`), pinned per run as `mf` (a run without the field stays 1).
  **Default `auto`: MF = 2 for chunk cores C <= 256 (`LH_MF_AUTO_CMAX`), MF = 1 above.** A C = 512 chunk at MF = 2 does not fit one
  A100-80GB for the gradient (see "Memory of the 2x mesh" below: the first OOM reported here was the build-time dot-product test, since fixed).
* The convf family on a 2x mesh is the pyramid (`LH_FORCE=pyr`, which is also what `auto` resolves to on the open tile at MF = 2).
  Per step: w = B_k + farRS(lattice-mesh deposit - background) (B_k and farRS with its explicit transpose as for convf), the fine
  deposit on Lm = 2 Lp, `pyramid_sr.make_fast(force)(fine deposit, -prolong(w))` with the hand-coded adjoint, ONE fine gather. The
  build prints the pyramid's dot-product test (1.7e-6).
* `pallas_conv` above 2^29 elements runs on slabs along axis 0 (with halo), because the Triton kernels fault past 2^30 float32
  elements (1024^3 runs, 1100^3 faults with CUDA_ERROR_ILLEGAL_ADDRESS). The slabbed path is bit-identical to the direct one.

**Gradient gate** (`gate_lc_grad_fd_smooth.py`, C = 128 + 24, 2x2x1, lptbc, G = 8, MF = 2,
`results/gate_lc_grad_fd_smooth_lptbc_C128B24_2x2x1_G8_mf2_pyr.json`):
* Pyramid: best FD rel 1.9e-3 / 5.7e-3.
* The existing split force at MF = 2, same gate: 2.3e-3 / 5.4e-3, the same non-convergent pattern in h, so this is the 2x mesh's
  float32 FD floor (twice the density of CIC cell crossings).
* The two analytic gradients agree to 2.5e-4 / 5e-4, as close as the small force difference allows.
* The default build at C = 128 (no LH_MF / LH_FORCE) resolves to `pyr (2x mesh)` and its forward is finite.

**Cost, full lightcone model** (`bench_lc_chunk512_full.py`: FFT-free ICs + 2LPT + N-body + lightcone crossing + HEFT painting,
one A100-80GB, warm, C = 256 + 32, HEFT, lite device cache):

| chunk force | forward | gradient | peak |
|---|---|---|---|
| convf, 1x, 12 steps from a = 0.1 | 2.08 s | 2.81 s | 17.5 GiB |
| split, 2x, 12 steps | 7.57 s | 13.56 s | 32.2 GiB |
| **pyr, 2x, 12 steps** | **3.02 s** | **4.68 s** | **23.0 GiB** |
| **pyr, 2x, 24 steps from a = 0.05** (the 2x spec of the record) | **4.89 s** | **8.19 s** | **23.0 GiB** |

On the 2x mesh the pyramid is 2.5x / 2.9x faster than the split force at 30% less memory. It costs 1.4x / 1.7x the 1x convf
chunk at 12 steps.

**Dynamics on the 2x mesh are NOT changed by the default:** the pinned dynamics stay 12 steps from a = 0.1. At 2x that loses most
of the mesh's gain. fid512, one C = 512 chunk: 12 steps / a = 0.1 reads -0.07 / -0.82 / -2.44 / -5.59% at k 0.1-0.2 / 0.2-0.3 /
0.3-0.5 / 0.5-0.75, against +0.18 / -0.18 / -1.13 / -3.40% for 24 steps from a = 0.05. CLAUDE.md's rule ("any 2x-mesh configuration
should start at a = 0.05") applies. **Set `LH_NP=24 CH_A_INI=0.05` with the 2x mesh**; making that automatic is a dynamics-default
change left for the user.


### Memory of the 2x mesh (2026-11-04, user: "look at the memory cost of the 2x mesh ... run this on a single GPU rather than chunks")

`investigations/mem_audit_2x.py` captures a chunk's real inputs and prints XLA's compiled memory plan (args / outputs / temporaries, no
execution) of every stage; `results/mem_audit_2x_c{256,512}_mf2.json`. **Correction first:** the "C = 512 at MF = 2 OOMs" of the port
section was the BUILD-TIME dot-product test of the pyramid, run eagerly on random 1184^3 arrays (every intermediate alive). It now runs
on 96^3. With it fixed, the C = 512 2x FORWARD runs once (124 s incl. compile; a second call OOMs on its 40.5 GiB temp while the first
call's outputs are resident), and the gradient does not fit.

C = 512 + 32, G = 8: 576^3 particles (2.14 GiB per vec3), lattice mesh 592^3, force mesh 1184^3 (6.18 GiB per field, 6.97 padded).

| stage | args | out | temp | plan total |
|---|---|---|---|---|
| resident when the chunk call starts | | | | 25.1 GiB |
| one force evaluation (accel) | 2.33 | 2.14 | 35.83 | 40.3 GiB |
| its VJP | 4.47 | 2.33 | 53.29 | 60.1 GiB |
| dynamics_lc | 6.94 | 11.03 | 40.46 | 58.4 GiB |
| chunk_fwd (+ PGD + HEFT painting) | 8.37 | 15.12 | 40.52 | 64.0 GiB |
| chunk_bwd | 19.76 | 5.52 | 74.55 | 99.8 GiB |

(C = 256 for reference: accel 7.6, VJP 10.4, chunk_fwd 12.1, chunk_bwd 18.1 GiB; resident 4.8 GiB.)

Pieces at 1184^3 (temp, GiB): pyramid potential 31.6; the 3-component derivative 18.55 (+ 18.55 output); pyramid force VJP 31.6; the
3-channel fine gather 18.7 vs 7.7 for three 1-channel gathers in sequence; fine deposit 0.1; **one slabbed Pallas pass 7.0 = a full
extra field** (the > 2^30-element slabs are concatenated, not written in place).

**Savings, ranked by measured size (each an estimate of the peak reduction; none built yet):**
1. **Force one component at a time** (derivative of U along a -> one-channel gather -> accumulate; the VJP the same in reverse): the
   3-component force (18.5) and the 3-channel gather's 18.7 temp become ~6.2 + 7.7. About -23 GiB in the forward step and a similar amount
   in the VJP. Fully fused (a Pallas "derivative-gather" reading U with the 21-tap derivative x CIC weights per particle, adjoint = the
   matching scatter) removes the fine force field entirely: about -30 to -37 GiB.
2. **Write slabs in place:** no concatenate copy (a preallocated output with input_output_aliases, or int64 addressing in the kernel so it
   never slabs). About -7 GiB on every pass at > 2^30 elements; applies to the potential, the derivative and their adjoints.
3. **Inputs resident twice:** P1 / P2 are on the device in two layouts ((1, 207M, 3) AND (1, 3, 592^3)), 9.3 GiB, where one would do
   (-4.6 GiB). The lattice q (2.14 GiB) can be generated in-graph (iota, as the ghost lattice already is): -2.1 GiB. The five 512^3 output
   accumulators (2.5 GiB) can go to the host (LH_DEVCACHE / PLC_DEV): -2.5 GiB.
4. **The forward-to-backward cache** (x, pi, crossing state, B_k: ~15 GiB of chunk_fwd's output) can be parked on the host between the
   two calls, or the crossing state recomputed: -8 to -10 GiB at the backward.
5. **A periodic single box instead of an open chunk** (no 32-cell buffer, no 8-cell ghosts): particles 576^3 -> 512^3 (0.70x) and
   meshes 1184^3 -> 1024^3 (0.65x) scale every row above. This is the pmwd-style 1 Gpc box; the lightcone mosaic needs the open tile for
   aperiodic volumes, so it is a separate mode (the pyramid would take periodic padding and the long range a periodic solve).
6. Lower-precision storage of fine-mesh fields (bf16 / fp16): NOT recommended; the gradient's float32 FD floor on the 2x mesh is already
   2e-3 (gate above).

Estimated effect on the C = 512 gradient's ~100 GiB plan: items 1 + 2 about -30 to -45, items 3 + 4 about -15 to -19. That puts it at
~40-55 GiB, inside one A100-80GB with margin. The periodic box (item 5) on top reaches ~30-35 GiB.

**Items 1-4 built and measured (2026-11-04, user: "try 1-4 and report results").** All four are on by default; each has an off switch.
1. `LH_PYR_PERCOMP=1`: `pyramid_sr.make_fast` exposes `potential_cv` (hand adjoint) and per-axis `deriv_cv[a]`. `accel_pyr` builds the
   potential once, then per axis a derivative and a one-channel gather, sequenced by optimization barriers. Exact: the forward is
   identical to the 3-component path; the VJP agrees to 3.3e-7.
2. `pallas_conv._conv_same1` without negative load starts. **Root cause of the > 2^30-element fault: a masked Triton load whose block
   starts BEFORE the array (offset -1 at 1232^3 faults; +1 does not; 1024^3 is fine either way).** The kernel now computes rows R..n of
   the convolved axis, and the first R rows come from XLA, written in place (dynamic_update_slice). No slabs (`PALLAS_SLAB=1` restores
   them). Exact to <= 3.5e-7 against XLA for every tap length, axis and mode. One pass at 1232^3: temp 7.00 -> 0.00 GiB.
3. `LH_QGRAPH=1`: the lattice q and ownership mask own are rebuilt in-graph (iota, anchored on a traced input) in chunk_fwd /
   chunk_bwd and the long-range source deposit; placeholders are passed instead. The long-range-source loop's window references are
   dropped before the chunk loop re-uploads them.
4. `LH_LCCACHE_PARK=auto` (on at MF = 2): the forward-to-backward lightcone cache is parked in pinned host memory (`fftfree_ic_chunked._pin`
   / `_unpin`).
* **Equivalence** (full model, one C = 128 chunk at MF = 2, all four on vs all off): galaxy field 8.5e-6 and matter field 5.4e-6 rel
  rms, gradient 3.6e-3 rel rms (cosine 0.999993). A same-code rerun of the OLD path differs from itself by 8.0e-6 / 4.8e-6 / 5.7e-3
  (cosine 0.999984), so all of it is the float32 atomic-scatter floor.
* **Resident accounting corrected:** `jax.live_arrays()` also lists arrays parked in PINNED HOST memory. At the C = 512 chunk call the
  GPU held 16.8 GiB (not 25.1); 8.35 GiB of the earlier figure was the IC park and the output accumulators, already on the host.

| C = 512, MF = 2, compiled plans (GiB) | before | items 1-4 |
|---|---|---|
| resident on the GPU at the chunk call | 16.8 | **13.2** |
| accel (one force eval), temp | 35.8 | 35.2 |
| accel VJP, temp | 53.3 | 53.3 |
| chunk_fwd, plan total | 64.0 | **57.1** |
| chunk_bwd, plan total | 99.8 | 102.9 (temp 74.6 -> 80.5: in-graph q / own become temporaries of the call) |

* **Measured runs:** the C = 512 2x FORWARD now runs repeatedly: 18.0 s warm (12 steps), GPU peak 70.3 GiB (before: once, then OOM).
  The GRADIENT still does not fit (OOM on its 80.46 GiB temp block). C = 256 at 2x (12 steps): 3.16 / 5.05 s fwd / grad at 21.4 GiB,
  against 3.02 / 4.68 s at 23.0 GiB (+5% / +8%: the cache transfers and the three one-channel gathers).
* **Why item 1 did not deliver its estimate (-23 GiB):** the estimate added piece-wise temporaries, but XLA never holds the
  3-component force, the 3-channel gather temp and the potential at once. The real peak of a force evaluation is the pyramid
  POTENTIAL; the backward's is the per-component derivative + gather VJP and the potential transpose. Measured alone at 1184^3:
  potential fwd temp 21.1 (31.6 before item 2), potential transpose 20.9, derivative + gather x3 fwd 14.5, its VJP **27.1** (autodiff
  materialises a separate full-size U-cotangent per axis, 3 x 7.0 GiB, and then sums them), fine deposit VJP 6.3.

**What the C = 512 gradient still needs (~25 GiB), ranked:**
* (a) One custom VJP for derivative + gather that accumulates the U-cotangent IN PLACE across the three axes (scatter axis a, transposed
  derivative added into one buffer). Estimated 27 -> ~14 GiB.
* (b) back_lc's per-step carries and crossing arrays (x, pi, their cotangents, xl, pl, Dl, tt, bb, rh, rp: ~10 x 2.14 GiB): recompute
  rh / rp per step, and keep only the crossing quantities the injections need.
* (c) A slab-streamed cascade for the potential and its transpose (z / y passes slab by slab along x): the ping-pong pair 14 -> ~7 GiB.

**(a), (b), (c) built and measured (2026-11-04, user: "try (a), (b), and (c) and report results").** All are on by default and all are
exact. Full model, one C = 128 chunk at 2x, everything on with streaming forced (`PYR_STREAM=32`), vs the original: fields 8.0e-6 /
4.8e-6, gradient 3.5e-3 rel rms (cosine 0.999994); the original against its own rerun gives 8.0e-6 / 4.8e-6 / 5.7e-3.
* **(a) `pyramid_sr.make_deriv_gather` (`LH_PYR_DG=1`):** derivative + gather under one custom VJP. The backward, per axis: recompute
  F_a; take the position cotangent with `paint_gather.gather_pos_vjp` (the gather's position term alone); drop F_a; build the field
  cotangent as a plain deposit of the cotangent; ADD its transposed derivative into one U-cotangent buffer in place
  (`pallas_conv.conv_acc_into`, no negative load starts; head rows by a second in-place call on a thin front-padded copy). Gates:
  forward bit-identical; VJP vs autodiff 8.9e-8 (U) / 4.3e-8 (pos); split cotangents vs the gather's own VJP 4.2e-9 / 0.
  **Two traps measured:** an optimization barrier carrying the accumulator makes XLA copy it (+4.9 GiB: the barrier now carries
  (pb, U) only, `PYR_DG_BARRIER`), and routing the cotangent through the barrier to force ordering made it WORSE (14.6 -> 25.2 GiB).
* **(b) `LH_BLC_RECOMP=1`:** back_lc no longer holds rh / rp / rv through the reverse loop. Per step it rebuilds the crossing position
  and epoch from the bracket ends and the crossing fraction (xl = x0 + (x1 - x0) t, Dl = D_k + dD t, select()'s definitions). Plus
  `LH_BWD_LATE_SPLIT=1`: the window VJPs are built after back_lc. Together about -1 GiB in the plans: XLA was already freeing most of it.
* **(c) streamed level-0 cascade (`PYR_STREAM`, auto on for fine meshes >= 768^3):** each x-slab (56 rows at 1232^3 + a 26-row halo)
  runs the whole level-0 cascade, writes its potential rows in place and restricts its state rows; the prolong-add is a second slab
  pass; the transpose is streamed in Horner form. Rows outside the level-0 array are zeroed after each x-pass, and the transfers' wrap
  uses modular rows. **Bit-identical** to the unstreamed operator at n0 = 320 (the 24-cell halo exceeds the 20-cell spill, so the
  wrap only meets zeros); dot-product test 6.8e-8. At 1184^3: potential temp 21.1 -> 4.5 GiB, its transpose 20.9 -> 2.7 GiB.

| C = 512, MF = 2, plans (GiB) | before items 1-4 | after 1-4 | after (a)(b)(c) |
|---|---|---|---|
| accel temp | 35.8 | 35.2 | **21.0** |
| accel VJP temp | 53.3 | 53.3 | **31.8** |
| chunk_fwd total | 64.0 | 57.1 | **46.4** |
| chunk_bwd total | 99.8 | 102.9 | **75.3** (temp 52.8) |
| GPU resident at the chunk call | 16.8 | 13.2 | 13.2 |

**Measured runs.**
* C = 512 2x FORWARD: 21.1 s warm, GPU peak 59.7 GiB (after 1-4: 18.0 s / 70.3 GiB; before: once, then OOM). The streaming costs
  ~17% forward time here.
* C = 512 2x GRADIENT: **still OOM by ~1.4 GiB.** The backward asks for one 54.9 GiB block (platform allocator; the BFC pool fails
  on its 53.2 GiB temp), and 25.1 GiB is resident at the call: 16.9 of it the call's own arguments (windows, cache, cotangent) and
  ~4 GiB of BUILD-TIME constants. Those are two IC slab-frame fields (404, 1, 808, 808), a 592^3 and a 576^3 field, and an L^3 mask,
  held in compiled functions' closures / constant tuples (found with gc.get_referrers), not caches. Parking the IC adjoint's glo / g2
  is implemented (`LCPARK`) but they were not those arrays. Donating the backward's per-chunk inputs (`LH_BWD_DONATE=1`) aliases only
  0.9 GiB: XLA does not reuse donated parameters as temporaries.
* C = 256 2x (12 steps, streaming off at 640^3): 3.18 / 5.31 s fwd / grad at 18.4 GiB, against 3.02 / 4.68 s at 23.0 GiB
  originally (-4.6 GiB; +5% / +13% time, from the cache transfers, (a)'s per-axis recomputation and (b)'s per-step rebuild).

**To close the last ~1.5-2 GiB:** pass the ~4 GiB of build-time device constants as call arguments uploaded per use (or rebuild them
in-graph like q / own), or move the windows P1 / P2 (4.6 GiB of the backward's arguments) into the call as pinned-host arguments.

### The C = 512 2x gradient fits one A100-80GB; LH_MF=auto adapts to the device (2026-11-04, user: "try moving the build-time constants to call arguments, build such that the compiled shape can adapt to the hardware specs")

**What was resident, traced to its owner** (gc referrers from jax.live_arrays at the backward call, device memory only):
* the FFT-free IC's core masks `coreD` / `coreDp` (0.71 + 0.77 GiB), closed over by its adjoint;
* PGD's unit weights `_ones_n` (0.71 GiB), closed over by `pgd_shift`;
* the noise.
All are now built in-graph (iota / ones inside the traced function), except the noise: the forward's cache holds it in a mutable box,
and `grad_through` parks it in pinned host memory while the chunk backwards run (with parked IC windows it is not read there) and
restores it for the IC adjoint. Two (404, 1, 808, 808) slab-frame arrays (1.96 GiB) remain, held as traced constants inside the IC
module; they are left as they are.

**The backward in three calls** (`LH_BWD_SPLIT=auto`, on with the parked cache; `bwd_paint` / `bwd_nbody` / `bwd_end`):
* the painting VJP gets the crossing state (xl, pl, Dl, unparked for that call only);
* the reverse N-body loop gets x, pi, tt, bb, B_k and the painting cotangents (all donated), without the IC windows and without the
  crossing state (`LH_BLC_RECOMP` rebuilds what it needs from x0, x1, tt);
* the window VJPs (2LPT start + the B_k precompute) get the windows re-uploaded from the IC park.

Tried and rejected: donating the fused backward's inputs (XLA aliases only outputs into donated parameters, 0.9 GiB); donating the
windows too (the outputs alias, +5.5 GiB, but temp grows by 4.6 GiB: net nothing).

**Equivalence.** Same inputs, split vs fused (`gate_bwd_split_vs_fused.py`, C = 128, MF 2):

| cotangent | split vs fused | fused vs itself |
|---|---|---|
| psi_1 window | 1.43e-3 | 1.63e-3 |
| psi_2 window | 1.33e-3 | 1.53e-3 |
| delta_L | 0 | 0 |
| long-range windows | 3.5e-4 | 7.6e-4 |
| PGD alpha | 1.5e-6 | 3.3e-6 |

One forward cache, gradients alternating split / fused (`gate_bwd_split_inprocess.py`): split vs fused 4.6-5.8e-4, fused vs fused
4.8e-4, split vs split 5.2e-4. **Trap:** across separate processes the all-on configuration sat 4.6e-3 from the all-off reference
mean, while the reference's own spread was 1.7e-3 and the forward fields agreed to 7e-6. It is not the split's arithmetic (the two
in-process tests). Separately compiled programs have different float32 summation orders, which appear as a fixed per-configuration
offset of the gradient's float32 floor. A cross-process gate needs that allowance; the in-process test is the decisive one
(`gate_lc_memaudit_equiv.py` records both).

**Measured (one A100-80GB, full model, warm, 12 steps):**

| configuration | forward | gradient | GPU peak |
|---|---|---|---|
| C = 512, MF 2, platform allocator | **24.2 s** | **44.1 s** | **72.3 GB (70.6 GiB, nvidia-smi)** |
| C = 512, MF 2, BFC pool (95%) | -- | OOM placing a 49.8 GiB block (fragmentation: the true peak is below the pool) | -- |
| C = 256, MF 2 | 3.16 s | 5.32 s | 16.9 GiB (originally 23.0) |

**LH_MF=auto is HARDWARE-ADAPTIVE** (`build` -> `make_lc_chunk(mf=2)` -> `LC["plan_gib"]()`):
* `plan_gib` compiles (no execution) the memory plan of every call the model makes, from abstract shapes of the chunk geometry.
* MF = 2 is kept if the largest plan + the resident estimate (`LH_MF_AUTO_RESID_B` = 30 B per lattice particle) + 2 GiB (+ 8 GiB
  BFC fragmentation allowance on the BFC pool, `LH_MF_AUTO_BFC_FRAG_GB`) fits `device_usable_gib()` (the BFC pool's limit, else
  0.98 x the card). Otherwise MF = 1 is built.
* On >= 70 GiB devices C <= 256 skips the planning compile (measured to fit with a wide margin).
* Measured decisions at C = 512 (`check_mf_auto.py`):
  * platform: plans fwd 46.4, bwd_paint 55.0, bwd_nbody 66.3, bwd_end 27.7; 73.7 vs 78.4 GiB -> MF = 2 (the estimate is ~3 GiB
    conservative against the measured 70.6);
  * BFC: 81.7 vs 75.3 -> MF = 1, printing "it WOULD fit on the platform allocator: LH_ALLOC=platform".
* A 40 GB device takes the planning path at every C.
* **Caveat:** the resolved MF depends on the device and allocator, so a run directory resumed on other hardware could resolve
  differently. Pin `LH_MF=1|2` explicitly for production runs.

### LH_MF is explicit (default 1); the MEMORY LAYOUT adapts to the device (2026-11-05, user: "The resolution should always be specified when these are called, or default 1x, let the memory and other flexible aspects then fit to the hardware")

**Supersedes the hardware-adaptive LH_MF=auto above.**
* The force mesh is set by `LH_MF=1|2` (default 1) or `make_lc_chunk(mf=)`. `LH_MF=auto` now exits with a message.
* What adapts is the memory layout at that mesh (`build` -> `plan_mem`). `LH_LCCACHE_PARK` and `LH_BWD_SPLIT` default to `auto`;
  0 | 1 force a layout. Both layouts are exact (`gate_bwd_split_inprocess.py`). They are:
  * **resident**: the forward caches stay on the GPU and the backward is one fused call (faster: C = 256 at 2x 3.0 / 4.7 s);
  * **lean**: the caches and the noise are parked in pinned host memory and the backward runs in three calls (C = 256 at 2x
    3.16 / 5.32 s; it is what lets C = 512 at 2x fit).
* **The rule.** Resident if `max(plan fwd, plan bwd) + inputs (30 B / lattice particle) + the other chunks' caches on this GPU + 2 GiB`
  fits `device_usable_gib()`; otherwise lean. The lean layout's budget adds 8 GiB on the BFC pool. That allowance applies only where
  fragmentation was measured: the lean C = 512 2x run on BFC fails, while the resident C = 512 1x run on BFC matches its plan (67.4
  planned, 68.7 measured). On >= 70 GiB devices C <= 256 skips the planning compile and runs resident.
* **Measured decisions** (`check_mem_layout.py`, one A100-80GB; plans fwd / fused bwd | split paint / nbody / end, GiB):

| MF, C, allocator | plans | resident needs | lean needs | device | layout |
|---|---|---|---|---|---|
| 2, 128, platform | (skipped) | -- | -- | 78.4 | resident |
| 1, 128, platform | (skipped) | -- | -- | 78.4 | resident |
| 1, 512, BFC | 40.3 / 62.1 \| 55.0 / 41.6 / 27.7 | 69.5 | 70.4 | 75.3 | resident (= the production layout, unchanged) |
| 2, 512, platform | 46.4 / 77.2 \| 55.0 / 66.3 / 27.7 | 84.5 | 73.7 | 78.4 | lean (runs: 24.2 / 44.1 s, 70.6 GiB) |
| 2, 512, BFC | 46.4 / 75.2 \| same | 82.6 | 81.6 | 75.3 | lean + WARNING (it OOMs: use LH_ALLOC=platform, a smaller C, or MF 1) |

## Where does the 2x mesh matter? Block-sparse refinement estimate (2026-11-09)

User: "2x mesh with 12 steps still wins. Can we try speeding that config up? Do we need to run the 2x everywhere? Can we do some GPU-friendly AMR
with Lagrangian-defined mesh resolution? How much can we accelerate?" Prior record read first: the fine mesh only on late steps (`QH_MFSW`, above)
is a trade, not a saving (at fid512 it loses most of the 2x power gain); local refined meshes for 8x refinement were rejected
(P3M_HALO_CORRECTION_DESIGN sec 8: 11x halo overhead). This measures the 2x case directly.

**Diagnostic** (`investigations/amr_need_map.py`, `results/amr_need_map.json`): one production chunk (C = 256 + 32, open tile, convf, 12 steps
from a = 0.1, PGD off), the 1x dynamics to the last step, then at those positions the 1x convf force and the 2x pyramid force with the same
lattice, ghosts and long-range input (B_k is identical: the long range lives on the lattice mesh in both). dF = F_2x - F_1x per core particle:
rms |dF| / |F_1x| = 0.81. Where its power |dF|^2 sits:

| selection | fraction of particles / blocks | fraction of |dF|^2 |
|---|---|---|
| particles with delta > 10 / 30 / 100 (NGP at the particle) | 27% / 13.5% / 4.2% | 96% / 85% / 54% |
| EULERIAN 8^3-cell blocks (15.6 Mpc/h), best-ranked | 2.5% / 4.9% / 7.8% / 16.2% of blocks | 80 / 90 / 95 / 99% |
| Eulerian 16^3 / 32^3-cell blocks, for 90% | 16.9% / 34.8% | 90% |
| LAGRANGIAN 8^3-particle blocks, best-ranked | 9.4% / 15.6% / 21.8% / 34.1% | 80 / 90 / 95 / 99% |
| Lagrangian 16^3 / 32^3, for 90% | 26.6% / 37.1% | 90% |

**Reading.** The 2x correction lives in collapsed regions: 90% of it in 5% of 15.6 Mpc/h Eulerian blocks. A mask fixed in Lagrangian space needs
~3x more blocks (each halo is assembled from an extended Lagrangian patch), but it is static (one mask per run: no recompiles, no mask flips under
HMC); an Eulerian mask must follow the particles (top-K blocks per step, fixed K per step for static shapes).

**What it can buy (estimate, not built).** Refining blocks with the FULL fine-level pyramid does not pay: its narrow terms reach ~21 fine cells,
so an 8^3-coarse block (16^3 fine) needs 58^3 fine cells (47x halo overhead). What pays is a COMPACT correction operator, dF = D_f(K_f * rho_f) -
interp(D_c(K_c * rho_c)) restricted to k above the lattice Nyquist, whose reach is ~2.5 coarse cells (the P3M record's measure): an 8^3 block then
needs 26^3 fine cells (4.3x), i.e. 0.21 of the global fine-level work at 4.9% of blocks for 90%. One C = 256 2x chunk-step is 137 ms, of which the
fine level (deposit, pyramid fine terms, fine gather) is ~100 ms; the 1x convf step ~65 ms. AMR step ~ 65 + 0.21 x 100 + ~10 (block selection,
gather / scatter) ~ 96 ms: **~1.4x faster than the 2x mesh everywhere** (2x / 12: 14.8 / 45.5 -> ~10.5 / ~32 s per Gpc^3), ~1.5x with the
late-time-only refinement of K growing with time (fewer active blocks early), at most ~2x even with a free selection step. Against the 1x / 8 +
in-loop PGD default (4.7 / 14.8 s, the same power as 2x / 12 to k = 1) it remains ~2x dearer; its gain is the high-k phases (1 - r 1.1e-2 vs
1.3e-2 at k 0.5-1). Open before building: the end-to-end test (F_1x + mask (F_2x - F_1x) for thresholds 10 / 30 / top-K blocks, P and r vs Quijote
-- the force-power proxy is not the accuracy).

### Can the refinement set be predefined from the 2LPT ICs? (2026-11-10)

User: "lets try the Eulerian AMR then, can this graph be predefined based on the 2LPT ICs for better compilation and smoother performance?"
`investigations/amr_lpt_mask.py` (`results/amr_lpt_mask.json`), same chunk and the same last-step dF = F_2x - F_1x as above. Eulerian 8^3-cell
(15.6 Mpc/h) blocks ranked by a score; the fraction of |dF|^2 inside the chosen blocks at the TRUE final positions:

| block budget | 2.5% | 5% | 7.5% | 10% | 15% | 20% | 30% |
|---|---|---|---|---|---|---|---|
| oracle (ranked by dF^2 itself) | 0.797 | 0.903 | 0.947 | 0.968 | 0.988 | 0.995 | 0.999 |
| live mask (sum n_cell^2 at the true positions; per step, during the run) | 0.671 | 0.799 | 0.864 | 0.902 | 0.945 | 0.966 | 0.986 |
| **predefined: the same score at 2LPT positions extrapolated to a = 1** | 0.604 | 0.750 | 0.818 | **0.869** | **0.921** | 0.950 | 0.979 |
| predefined, 2LPT count per block | 0.580 | 0.720 | 0.793 | 0.846 | 0.906 | 0.938 | 0.973 |
| 26-neighbour dilation by 1 block (budget after dilation) | 0.197 | 0.320 | 0.387 | 0.449 | 0.561 | 0.643 | 0.760 |

2LPT vs N-body final positions: median / p90 / p99 offset 1.04 / 3.15 / 7.06 Mpc/h (well inside a 15.6 Mpc/h block); the 2LPT and live masks
share 74-87% of their blocks. **Yes: a 2LPT-predefined mask works at ~1.5x the block budget of a live one** (2LPT 15% ~ live 10% ~ 92% captured);
this is the LAST step, the hardest case -- earlier steps' 2LPT positions are closer to the N-body. Isotropic dilation is useless at this block size
(each seed costs 27 blocks). The capture fraction is a force-power PROXY: the end-to-end P / r test is still owed before building the operator.
Design consequences: block indices are DATA (gather indices, like `build_ghost_idx`), so either mask compiles once at a fixed capacity; what the
predefined mask buys is no per-step selection, and per-step capacities known before the run (fewer blocks early). Under HMC the mask must be
FROZEN for the sampling phase (recomputing it from each proposal's ICs makes the forward discontinuous), and the correction needs a smooth taper
across block faces so a particle crossing a face sees no force jump.

**Fine-level work of each mask (same script, rerun 2026-11-10):** the union of the refined blocks' halo regions (reach 3 coarse cells of the
compact correction operator) as a fraction of the full fine mesh -- neighbouring blocks share halos, so it is far below 4.3 x budget:

| block budget | 2.5% | 5% | 7.5% | 10% | 15% | 20% | 30% |
|---|---|---|---|---|---|---|---|
| oracle | 0.105 | 0.183 | 0.248 | 0.302 | 0.386 | 0.447 | 0.531 |
| live | 0.111 | 0.204 | 0.281 | 0.349 | 0.467 | 0.562 | 0.702 |
| predefined (2LPT) | 0.102 | 0.187 | 0.258 | 0.323 | 0.435 | 0.529 | 0.675 |

At EQUAL captured correction the masks cost almost the same fine work (90%: live 0.35, 2LPT ~0.39; 95%: live 0.47, 2LPT ~0.53) -- the 2LPT
blocks are more clustered and share more halo. Step model (C = 256: 1x convf 65 ms, 2x 137 ms, fine level ~100 ms): AMR at 90% captured ~110 ms
(live, incl. ~5 ms selection) / ~109 ms (2LPT); at 95% ~122 / ~123 ms. **The realistic gain over the 2x mesh everywhere is 1.25x at 90% and 1.1x
at 95%, with either mask -- not the ~1.4x of the estimate above, which assumed the oracle selection at its 4.9% budget (fine work 0.18 at 90%).**

### End-to-end AMR emulation vs Quijote (2026-11-10)

User: "Try running end to end for real, using predefined mask, test P(k) r(k) vs 1x and 2x, also try the AMR mask allowing up to 4x res".
`quijote_hr_matched_forward.py` `QH_AMR` (+ `QH_AMR_LIVE`, `QH_AMR_DIRECT`, `QH_AMR_SYM`, `QH_MF=4` reference); runners in the session scratchpad, the
same arms in `slurm/amr_emulation.sbatch`; table + figure `plot_amr_emulation.py` -> `figures/amr_emulation_pk_rk.png`, `results/amr_emulation_summary.json`.
Quijote fid512 matched ICs, 8 open C = 256 + 24 tiles (G 8), convf, 2LPT at a = 0.1, no PGD, whole-box P / P_Q - 1 and 1 - r. EMULATION: the full fine
short-range forces are computed everywhere and masked (accuracy only, no cost). F = F_1x + W (SR_2x - SR_1x) [+ W_4 (SR_4x - SR_2x)], W = the tapered
block mask CIC-gathered at the particle (gather-only form); mask per step = top fraction of 8^3-cell blocks by sum n_cell^2 at the 2LPT positions of
the step's source epoch. Absolute check on every arm: evolved sigma 5.2-6.5, skew 31-39, max 1350-1730, 1.3-1.6% of cells above delta = 10.

| arm (12 steps unless noted) | P-1 k 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | 1-r 0.1-0.2 | 0.3-0.5 | 0.5-0.75 | 1-1.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1x | -0.9% | -2.7% | -6.7% | -13.8% | -23.0% | -38.9% | 2.7e-4 | 2.3e-3 | 7.1e-3 | 5.2e-2 |
| 2x full | -0.2% | -0.9% | -2.5% | -5.7% | -9.9% | -18.4% | 3.1e-4 | 2.5e-3 | 6.6e-3 | 3.9e-2 |
| 4x full | -0.4% | -1.2% | -3.3% | -7.4% | -12.1% | -19.1% | 3.2e-4 | 2.7e-3 | 7.4e-3 | 4.3e-2 |
| AMR 2x 5% / 10% / 15% / 20% of blocks | -1.1..-1.2% | -2.9..-2.4% | -6.0..-4.7% | -11.5..-9.0% | -18.3..-14.3% | -30.2..-24.3% | 3.1-3.2e-4 | 3.0-2.7e-3 | 8.7-7.5e-3 | 5.4-4.5e-2 |
| AMR 2x 10%, LIVE mask | -1.2% | -2.7% | -5.5% | -10.5% | -16.5% | -27.5% | 3.2e-4 | 3.0e-3 | 8.4e-3 | 5.0e-2 |
| AMR nested 2x 10% + 4x 5% / 4x direct 10% | -1.4..-1.5% | -3.3% | -6.5% | -12.3% | -19% | -29.2% | 3.5e-4 | 3.6-3.7e-3 | 1.0-1.1e-2 | 6.1e-2 |
| AMR 2x 10 / 15 / 20%, momentum-conserving (SYM) | 0.0 / +0.1 / +0.3% | -0.9..-0.5% | -3.8..-3.1% | -9.0..-7.6% | -15.4..-13.3% | -27.2..-24.0% | 1.0 / 1.4 / 1.7e-3 | 7.8-9.8e-3 | 1.9-2.2e-2 | 8.7-9.6e-2 |
| 1x, 24 steps | -0.9% | -2.7% | -6.7% | -14.1% | -23.5% | -39.7% | 2.6e-4 | 2.3e-3 | 6.9e-3 | 5.2e-2 |
| 2x full, 24 steps | -0.2% | -0.7% | -2.0% | -4.6% | -8.6% | -17.6% | 3.1e-4 | 2.4e-3 | 6.1e-3 | 3.6e-2 |
| **4x full, 24 steps** | -0.2% | -0.5% | **-1.4%** | **-3.1%** | **-5.2%** | **-9.4%** | 3.1e-4 | 2.4e-3 | 6.0e-3 | 3.4e-2 |

Readings. (1) The 2LPT-PREDEFINED mask equals the live mask to three digits: predefinition costs nothing. (2) The gather-only 2x AMR recovers only
25-55% of the 2x power gain (rising with budget) -- not the ~90% the force-power capture suggested -- and its 1 - r is WORSE than both 1x and 2x at k
0.3-1: the gather-only correction is not action = reaction across block faces. (3) 4x is step-limited: at 12 steps the full 4x mesh is worse than 2x;
at 24 steps it halves the 2x deficit above k = 0.5 (24 steps buy 1x nothing). So every 4x AMR arm at 12 steps was a test of the wrong configuration;
reruns at 24 steps below. (4) The momentum-conserving form (source weighted by the same mask, dF_i = W_i [SR_2(W rho - W) - SR_1(W rho - W)]) fixes the
low-k power but makes 1 - r 2-4x worse at EVERY k, more with budget. **CORRECTION (same day):** a first check (`amr_sym_background_check.py`) read
the 1x / 2x operators' plane-wave transfer as 0.9992 / 0.9947 / 0.980 at k 0.05 / 0.2 / 0.4 -- an ARTIFACT: it sampled fine cell 2i, a quarter coarse
cell off coarse cell i (ratio = cos(k h / 4)). Projected at each mesh's own cell centres (`amr_transfer_check.py`, `results/amr_transfer_check.json`)
SR_2 / SR_1 and SR_4 / SR_1 agree to +-5e-4 at every k <= 0.8 (fit ripple) and differ only near the coarse Nyquist (1.025 at k 1.2). The low-k kernels
are NOT mismatched; the 2.2% of that check is the 2-cell taper's high-k content, where the meshes legitimately differ: the symmetric form's weighted
mean mass W has sharp faces, and D(W) puts a coherent force on every particle near a face.

**Where the r loss comes from (same day; user: "Use time remaining to investigate loss in r from AMR").**
* Consistency: `QH_AMR=1.0` (every block refined) reproduces the full 2x run to every printed digit -- the correction is exact; the loss is from
  PARTIAL refinement.
* Model-vs-model (`amr_residual_analysis.py`, `results/amr_residual_analysis.json`; 1 - r against the full 2x field, no truth): AMR moves toward 2x
  at k > 0.5 but is 2-8x FARTHER from it than plain 1x at k < 0.2 (1 - r vs 2x at k < 0.05 / 0.05-0.1 / 0.1-0.2: 1x 2.6e-8 / 5.4e-7 / 1.8e-5,
  AMR 10% 2.0e-7 / 2.3e-6 / 3.4e-5), the excess low-k residual in and around the dense (refined) regions: a coherent error neither mesh has.
* Not a kernel mismatch (corrected transfer check above: +-5e-4 to k 0.8), not net momentum injection (`QH_AMR_DIAG=1`: |sum dF_masked| / (rms
  sqrt N) 1e-3 -> 1e-4 over the run, BELOW the unmasked correction's 4e-3 -> 1e-4 and the open tile's real tidal net force 4e-2). The correction is
  large where it acts: rms dF / rms F grows 0.06 -> 0.71 over the 12 steps (mean W 0.14 -> 0.27 of particles).
* IT IS THE FACE SHARPNESS. `QH_AMR_TAPER=9` (two width-9 box passes: an 8-cell = one-block ramp each side of a face, default 3 = 2 cells):

| arm (12 steps) | P-1 k 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 1-1.5 | 1-r 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1x | -0.9% | -2.7% | -6.7% | -13.8% | -38.9% | 2.7e-4 | 7.8e-4 | 2.3e-3 | 7.1e-3 | 1.7e-2 | 5.2e-2 |
| 2x full | -0.2% | -0.9% | -2.5% | -5.7% | -18.4% | 3.1e-4 | 9.2e-4 | 2.5e-3 | 6.6e-3 | 1.4e-2 | 3.9e-2 |
| AMR 10%, 2-cell taper | -1.2% | -2.7% | -5.5% | -10.4% | -27.5% | 3.2e-4 | 9.8e-4 | 2.9e-3 | 8.2e-3 | 1.9e-2 | 5.0e-2 |
| **AMR 10%, 8-cell taper** | -1.0% | -2.4% | -5.4% | -10.6% | -29.5% | 3.0e-4 | 8.8e-4 | 2.5e-3 | 7.0e-3 | 1.6e-2 | 4.5e-2 |
| AMR 20%, 2-cell taper | -1.1% | -2.4% | -4.7% | -9.0% | -24.3% | 3.1e-4 | 9.6e-4 | 2.7e-3 | 7.5e-3 | 1.7e-2 | 4.5e-2 |
| **AMR 20%, 8-cell taper** | -1.0% | -2.2% | -4.7% | -9.4% | -26.3% | 3.1e-4 | 9.1e-4 | 2.5e-3 | 6.9e-3 | 1.6e-2 | 4.2e-2 |
| AMR 10%, momentum-conserving, 2-cell | -0.0% | -0.9% | -3.8% | -9.0% | -27.2% | 1.0e-3 | 3.0e-3 | 7.8e-3 | 1.9e-2 | 3.7e-2 | 8.7e-2 |
| AMR 10%, momentum-conserving, 8-cell | -0.5% | -2.0% | -5.4% | -11.3% | -32.7% | 3.8e-4 | 1.0e-3 | 2.7e-3 | 7.5e-3 | 1.7e-2 | 4.8e-2 |

  With the one-block ramp the AMR field's 1 - r is no worse than 1x at any k and equals 2x at 0.3-0.5; between 1x and 2x above. The 2-cell ramp
  switched on a correction worth up to 70% of the force over 4 Mpc/h, kicking particles that cross a face. The momentum-conserving form improves 3x
  with the wide ramp too (its edge term D(W) is the ramp's high-k content) but stays behind the gather-only form. The wide ramp spreads the
  correction over more volume (cost not measured: emulation), and power is still only 25-45% of the 2x gain: the mid-k power gain of the 2x mesh comes
  from many moderately dense regions that a 10-20% cnt^2-ranked mask does not include (the |dF|^2 force-power proxy is dominated by massive haloes).
* At 24 steps (where 4x pays: full 4x halves the 2x deficit above k 0.5), 2x 20% + 4x 10% reaches the full-2x power at k 1-1.5 (-18.0% vs -17.6%)
  but -4.1% at 0.3-0.5 (2x -2.0%) and 1 - r 8.9e-3 at 0.5-0.75 (1x 6.9e-3) -- run with the 2-cell ramp; the wide ramp is the next thing to apply there.

**Runtime of the working (wide-ramp) AMR over 1x -- estimate (same day; user: "How do these impact runtime over 1x?").** The fine level must be
evaluated wherever W > 0 plus the correction operator's reach (3 coarse cells): `amr_lpt_mask.py` with AMR_REACH = 3 + ramp (5 for the 2-cell ramp,
11 for the 8-cell one; `results/amr_lpt_mask_reach{5,11}.json`), the 2LPT cnt^2 mask at the last step of the C = 256 production chunk. Fine-level work
as a fraction of the full 2x fine mesh, at 5 / 10 / 20% of blocks: 2-cell ramp 0.32 / 0.51 / 0.74; **8-cell ramp 0.76 / 0.92 / 0.99** -- the
refined blocks' ramps and halos cover nearly the whole chunk. Step model (C = 256, measured above: 1x convf 65 ms, full 2x pyramid 137 ms of which
the fine level ~100 ms) with the coarse correction term on the patches (~0.2 of the fine level) and mask bookkeeping (~5 ms, predefined):

| AMR configuration | fine work | step (est.) | vs 1x | vs full 2x |
|---|---|---|---|---|
| 10% of blocks, 2-cell ramp (r WORSE than 1x) | 0.51 | ~131 ms | 2.0x | 0.96x |
| 10%, 8-cell ramp (r fixed) | 0.92 | ~180 ms | 2.8x | 1.3x |
| 20%, 8-cell ramp | 0.99 | ~190 ms | 2.9x | 1.4x |

An upper-bound-friendly estimate (contiguous patches, no extra halo exchange; the last step, the most clustered -- earlier steps' masks spread more).
**Verdict: at this resolution (8^3-cell = 15.6 Mpc/h blocks, dx 1.95) Eulerian AMR does not beat the full 2x mesh** -- the version with acceptable
r costs MORE than 2x everywhere and recovers only 25-45% of its power gain. Smaller blocks raise the halo overhead; a narrower ramp brings the r
loss back. The fixes found here (2LPT-predefined mask, 8-cell ramp) are recorded for a finer-particle regime where refined regions are a small
volume fraction; for the production resolution the choices remain 1x / 8 + in-loop PGD (cost) or the full 2x / 16 (accuracy); full 4x needs >= 24 steps.

**DECISION (user, 2026-11-10): "forgo the AMR, write up result and warn against this".** Closed; the warning is a CLAUDE.md non-negotiable bullet.
Harness options kept for reference (`QH_AMR`, `QH_AMR_LIVE`, `QH_AMR_DIRECT`, `QH_AMR_SYM`, `QH_AMR_TAPER`, `QH_AMR_DIAG`, `QH_MF=4`), all default off.


## Kernel count: how many Gaussians does the force need? (2026-11-18)

Question (user): can a similarly well-resolved Green's function be reached with many fewer Gaussians, and does it change the timing?
Offline fits `investigations/convf_kernel_count.py` (`results/convf_kernel_count.json`): N Gaussians with FREE widths and weights
(nonlinear least squares) against the production sets; error = (fit - target) k^2, i.e. relative to the full Newtonian 1/k^2. Fields:
2 x 2 x 1 of C = 128 (+16, ghost 16), 512 per Gpc/h, HEFT, against the default sets (`gate_lc_speed_equivalence_kern_*.json`), matter
P ratio - 1 / 1 - r, worst shell; warm forward / gradient of that mosaic (default 0.76 / 1.29 s). Experiment switches (defaults
unchanged): `LH_FAR_QUAD=panels:nodes`, `LH_FAR_FREE=N`, `LH_SR_TOL`, `LH_SR_FREE=N`.

**Far field** (tail beyond the split, on the coarse window; production: Gauss-Legendre 4 per octave = 22 Gaussians on the 56^3 window,
26 on the C = 512 tile's 152^3):

| set | N (56^3) | kernel max err | field P / 1 - r | fwd / grad |
|---|---|---|---|---|
| GL 4 per octave (default) | 22 | 6.7e-5 | -- | 0.76 / 1.29 |
| GL 3 per octave | 18 | 2.1e-4 | 9e-7 / 3e-11 | 0.75 / 1.23 |
| GL 2 per octave | 12 | 2.8e-3 | 1.2e-5 / 1.5e-9 | 0.73 / 1.18 |
| GL 1 per octave | 6 | 3.6e-2 | 3.3e-4 / 5e-7 | 0.70 / 1.15 |
| free fit | 10 | 9.3e-5 | 7e-7 / 3e-11 (float32 floor) | 0.72 / 1.16 |
| free fit | 8 | 7.8e-4 | 3.8e-6 / 6e-11 | 0.72 / 1.16 |

**Short range** (1x mesh, K_S to 0.65 of the Nyquist; production: dictionary fit at tol 1e-3 = 7 terms; 10 at the 2x mesh):

| set | N | kernel max / rms err | field P / 1 - r | fwd / grad |
|---|---|---|---|---|
| dictionary tol 1e-3 (default) | 7 | 5.7e-4 / 2.6e-4 | -- | 0.76 / 1.29 |
| dictionary | 6 | 3.0e-3 / 1.3e-3 | 1.8e-3 / 2e-5 | 0.74 / 1.26 |
| dictionary | 5 | 1.2e-2 / 5.5e-3 | 1.1e-2 / 5e-4 | 0.74 / 1.25 |
| dictionary | 4 | 1.1e-1 / 4e-2 | 1.0e-1 / 3e-2 | 0.73 / 1.22 |
| free fit | 6 | 4.6e-4 / 3.7e-5 | 6.3e-4 / 1e-6 | 0.74 / 1.26 |
| free fit | 5 | 1.0e-3 / 1.7e-4 | 1.2e-3 / 6e-6 | 0.74 / 1.25 |
| free fit (offline only) | 4 / 3 | 8.4e-3 / 5.5e-2 | -- | -- |

At the 2x mesh a free fit reaches the 10-term dictionary's accuracy (4e-4) with 7 terms; 6 terms give 2e-3 (not run in the model).

**Production tile** (C = 512 + 16, ghost 16, HEFT, one A100; warm forward / gradient, first-call compile forward / gradient):

| set | fwd / grad (s) | compile (s) |
|---|---|---|
| default (far 26, short 7) | 4.87 / 8.09 | 76 / 138 |
| far GL 2 per octave (14) | 4.86 / 7.84 | 65 / 101 |
| far GL 1 per octave (7) | 4.85 / 7.82 | 63 / 94 |
| far free 10 | 4.83 / 7.83 | 63 / 92 |
| far 14 + short 5 (dictionary) | 4.73 / 7.64 | 68 / 92 |

Reading. (1) The FAR field is over-resolved: it acts only on (evolved - 2LPT) density, so a 3e-3 kernel error moves the fields by
1e-5; 10 free Gaussians reproduce the default to the float32 floor and 8 to 4e-6. (2) The SHORT range is not: the field error tracks
the kernel error one to one (it IS the force at the scales that matter), a free-width fit saves one or two terms at equal accuracy and
nothing below 5 terms is usable. (3) **Neither changes the run time much**: at the production size -1% forward / -3% gradient for the
far field, a further -2% for two fewer short-range terms. The Gaussians are already cheap by construction -- the far field lives on
the coarse window (152^3 against 576^3), and only the narrowest 3-5 short-range Gaussians run on the fine mesh. What the smaller far
set does buy is COMPILE time: the gradient's first call 138 -> 92 s (-33%), the forward's 76 -> 63 s. (4) Candidate, not adopted: the
free 10-Gaussian far set (fields unchanged at the float32 floor; an operator change, so it would be pinned per run). The short-range
set stays.

## Force law against Newton and Gadget-4 (2026-11-19)

User: "The standard plot is the error relative to brute force N body force as function of radius ... compare vs actual Gadget N-body
forces". `investigations/force_accuracy_codes.py` -> `code-comp/force_accuracy_codes.{pdf,png}`, `results/force_accuracy_*.npz`,
`results/force_accuracy_codes.json`. One unit point mass, 24 x 3000 test points at log-uniform r and random directions; each code's own
deposit -> force -> gather (DISCO-DJ / JaxPM: CIC, -1/k^2, 4th-order FD gradient; pmwd: CIC, -1/k^2, spectral gradient; ours: the
production convf operator of the open tile, `lc_convf.field_lin` with B_k = 0); exact = Newton (ours, open) or Ewald (periodic codes).
Gadget-4 (public source, built in /pscratch/sd/c/cjacobus/bench_codes/gadget4_forcelaw: TreePM, PMGRID 512 on 1 Gpc/h, ASMTH 1.25,
RCUT 4.5, ErrTolForceAcc 0.005, softening 50 kpc/h) through its own FORCETEST_TESTFORCELAW against its own direct summation + Ewald.
Median |dF| / F (r in units of dx = 1.953 Mpc/h):

| r / dx | ours (C = 512 tile) | DISCO-DJ = JaxPM | pmwd | Gadget-4 TreePM |
|---|---|---|---|---|
| 0.3-1 | 0.88 | 0.90 | 0.87 | 1.8e-4 |
| 1-3 | 0.16 | 0.15 | 0.16 | 4.6e-3 |
| 3-10 | 9.7e-3 | 9.7e-3 | 1.1e-2 | 6.6e-3 |
| 10-30 | 1.4e-3 | 8.5e-4 | 8.9e-4 | 7.4e-4 |
| 30-80 | 3.8e-4 | 1.1e-4 | 1.2e-4 | 9.3e-5 |

Reading. Every PM code at the 1x mesh has the same force resolution (radial force half of Newton at ~1 cell, 1% error at ~5 cells); ours
is a PM force like theirs, not a better one. Ours overshoots by up to 5% at 1.5-3 cells (the band-limited Gaussian-sum short range: fitted
to 0.65 Nyquist) where the FFT codes undershoot by 2-4%. Beyond 10 cells ours is 1.5-3x the FFT codes' error: the short-range fit
tolerance (1e-3) at 10-30 cells and the far-field window at 30-80 (1.1e-3 / 5.5e-4 / 3.8e-4 for C = 128 / 256 / 512 tiles; the
tile is open, so a residual mass's force is truncated at the window -- the 2LPT part comes from the lptbc long range, not tested here).
All are at or below 1.4e-3 from 10 cells out. Gadget's TreePM follows Newton to its softening; its worst error is 0.5-1% at the
tree/PM split (2-6 cells).

Addendum (same day): the figure now shows, for every code, the median (line), mean (dots) and 16-84% band, out to 100 cells, ours from
512 point-mass placements (the band's raggedness at 1-3 cells did not shrink from 24 to 512 placements: it is the sub-cell dependence of
the band-limited short range, not sampling noise). The means separate one code: pmwd's mean error is 3-10x its median at 5-100 cells
(3.8e-2 vs 1.1e-2 at 5 cells, 1.5e-2 vs 2.1e-3 at 11), from ~5% of test points with errors of 0.1-2.5; those outliers lie along the
grid axes (median |cos| to the nearest axis 0.98, against 0.82 for the rest) -- the ringing of its spectral -ik gradient with the
Nyquist plane zeroed. The finite-difference-gradient codes (DISCO-DJ, JaxPM) and ours have mean ~ 1.1-1.3x median; Gadget-4 likewise.

Addendum 2 (same day, user: "plot curves as the mean, sample more densely and with particles placed at random points in cells"): the
curves are now bin MEANS with the 16-84% band; 80 log bins; 256 source placements x 6000 test points for the FFT codes, 1024 x 6000 for
ours, Gadget-4 rerun with 12288 tracers x 40 placements (`gadget4_forcelaw/run8k`). Every source sits at a uniformly random point in its
cell and every test point at a random point in its own. Per-sample arrays moved to /pscratch/sd/c/cjacobus/hyppm_runs/force_accuracy/
(hundreds of MB; not in the repo); the binned curves are results/force_accuracy_codes.json.

### Removing the short-range ringing: tapered derivative (2026-11-19, user: "run this to confirm no impact on runtime or T/r(k)")

Cause of the 1.5-3 cell wiggle in our radial force: the short-range derivative stencil (21 taps, band-optimised to 0.65 k_Nyq) is exact
to ~0.75 k_Nyq and falls to 0 over the last quarter -- a sharp edge, Gibbs ringing at ~2.5 cells. DISCO-DJ / JaxPM's 4th-order difference
rolls off from low k (0.85 at k_Nyq / 2): no ringing; pmwd's spectral gradient (flat to k_Nyq, then zero) rings most. Opt-in switch
`SR_DTAPER` (`short_range_gsum.tapered_deriv_taps`, read in fit_kernel_potential, so the lightcone tile and the Quijote harness both see
it; harness records tagged `_dt<spec>`): `fd4` = the 4th-order central difference (5 taps); `cos:F` = the same 21 taps least-squares fitted
(relative error, exact low-k slope) to i k with a cos^2 ramp from F k_Nyq to 0. First cos fit was an absolute-error fit: 0.8% too strong
at k -> 0, +0.5% large-scale power -- refitted; the record below is the refit.

Mean F_radial / F_Newton (C = 512 tile, 256 x 6000 samples; prod 1024 x 6000):

| r / dx | 1.35 | 1.65 | 2.0 | 2.4 | 2.8 | 3.25 | 3.85 | 4.6 | peak-to-trough (1.5-6) |
|---|---|---|---|---|---|---|---|---|---|
| production | 0.880 | 1.036 | 1.034 | 0.959 | 0.956 | 1.011 | 1.017 | 0.992 | 0.080 |
| cos:0.5 | 0.830 | 1.028 | 1.093 | 1.040 | 0.967 | 0.945 | 0.992 | 1.022 | 0.148 (worse) |
| fd4 | 0.772 | 0.969 | 1.055 | 1.044 | 1.007 | 0.994 | 1.002 | 1.003 | 0.061 |
| DISCO-DJ | 0.775 | 0.960 | 1.041 | 1.040 | 1.017 | 1.003 | 0.999 | 1.001 | 0.042 |

Quijote fid512, matched phases, 1x / 8 steps, C 256 / B 16 / G 16, a = 0.1, diffpm physics (P / P_Q - 1, 1 - r):

| k | production | fd4 | cos:0.5 (refit) |
|---|---|---|---|
| 0.05-0.1 | +0.01%, 4.8e-5 | +0.04%, 4.8e-5 | +0.02%, 4.8e-5 |
| 0.1-0.2 | -0.93%, 2.84e-4 | -0.86%, 2.84e-4 | -0.91%, 2.84e-4 |
| 0.2-0.3 | -2.77%, 8.26e-4 | -2.63%, 8.36e-4 | -2.77%, 8.27e-4 |
| 0.3-0.5 | -6.69%, 2.44e-3 | -6.52%, 2.57e-3 | -6.74%, 2.45e-3 |
| 0.5-0.75 | -13.68%, 7.40e-3 | -13.82%, 8.17e-3 | -13.78%, 7.52e-3 |
| 0.75-1.0 | -22.40%, 1.79e-2 | -23.25%, 2.03e-2 | -22.46%, 1.86e-2 |

C = 512 tile, DM, BFC, no IC stage, fwd / bwd: production 2.41 / 4.89 s, fd4 2.38 / 4.81 s, cos:0.5 2.41 / 4.90 s; peak memory equal.

Reading. A taper of the 21-tap stencil does not remove the ringing (it moves it and makes it larger: the edge is still within the band
the Gaussian-sum potential carries). The 4th-order difference does (shape = DISCO-DJ's), at no cost in time (-1% / -2%) and with
power in the science band unchanged to slightly closer to Quijote (+0.07 to +0.17 points at k 0.1-0.5), but phases at k >= 0.3 are
worse: 1 - r +5% at 0.3-0.5, +10% at 0.5-0.75, +13% at 0.75-1 (unchanged below 0.3). Not adopted (no default changed): the ringing is a
point-mass artefact at 1.5-3 cells where every PM force is 15-20% off; the band-optimised stencil buys the better phases.

### CIC-window compensation and a wider fit band for the short range (2026-11-19, user: "build and test 1+2, individually and together")

Switches (opt-in, read in `short_range_gsum.fit_kernel_potential`): `SR_CICC=p[:cap]` -- fit the short-range Gaussian sum to
K_S(k) x < W(k n)^-p >_directions (W = prod_i sinc^2(k n_i h / 2), the CIC window; p = 1 one window, p = 2 deposit + gather; factor
capped at 3); `SR_BAND=F` -- fit to F k_Nyq instead of 0.65; `SR_DBAND=F` -- the derivative's band (0.85 leaves it 0.4% wrong at low k;
use <= 0.75); `SR_NONNEG=0` -- signed coefficients (needed: a positive Gaussian sum cannot follow a compensated or wider-band target --
19 terms and 0.4-4% error; signed: 8-10 terms, 3e-4..9e-4, cancellation 1.3-4.4). Quijote fid512, matched phases, production harness
settings (1x / 8 steps, C 256 / B 16 / G 16, a = 0.1, diffpm); C = 512 tile DM / BFC / no IC stage:

| variant | terms | P/P_Q - 1 at k 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75 / 0.75-1 | 1 - r at 0.3-0.5 / 0.5-0.75 / 0.75-1 | fwd / bwd (s) |
|---|---|---|---|---|
| production (band 0.65, positive) | 7 | -0.93 / -2.77 / -6.69 / -13.7 / -22.4% | 2.44e-3 / 7.40e-3 / 1.79e-2 | 2.41 / 4.89 |
| band 0.85 (deriv 0.75) | 10 | -0.86 / -2.76 / -6.64 / -13.6 / -22.3% | 2.44e-3 / 7.38e-3 / 1.78e-2 | 2.88 / 5.41 |
| CIC p = 2 | 9 | -0.69 / -1.90 / -4.95 / -10.4 / -16.3% | 2.94e-3 / 9.37e-3 / 2.29e-2 | 2.84 / 5.27 |
| CIC p = 2 + band 0.75 | 9 | -0.65 / -1.83 / -4.80 / -10.1 / -15.8% | 2.92e-3 / 9.27e-3 / 2.25e-2 | 2.84 / 5.33 |
| **CIC p = 1** | 8 | **-0.64 / -1.85 / -4.74 / -10.2 / -17.2%** | **2.38e-3 / 6.92e-3 / 1.63e-2** | **2.45 / 4.95** |
| CIC p = 1 + band 0.75 | 8 | -0.55 / -1.87 / -4.68 / -10.1 / -17.1% | 2.37e-3 / 6.88e-3 / 1.62e-2 | 2.44 / 4.93 |
| CIC p = 1 + band 0.85 | 10 | -0.59 / -1.86 / -4.77 / -10.2 / -17.2% | 2.38e-3 / 6.93e-3 / 1.63e-2 | 2.90 / 5.44 |

Large scales unchanged (k 0.05-0.1: -0.04% vs +0.01%; 1 - r 4.85e-5 vs 4.80e-5). Mean radial force (point mass) at r = 0.65 / 1.0 / 1.35 /
1.65 / 2.4 / 3.25 cells: production 0.19 / 0.53 / 0.88 / 1.04 / 0.96 / 1.01; CIC p = 1 0.31 / 0.79 / 1.17 / 1.19 / 0.84 / 1.10; CIC p = 2
0.53 / 1.24 / 1.60 / 1.32 / 0.58 / 1.30. Reading: compensating ONE CIC window is the gain -- power +0.3 / +0.9 / +2.0 / +3.5 / +5.2
points at k 0.1-1 (the 1x mesh deficit cut by ~30%) AND phases better (1 - r -2.5% / -6.5% / -9%) for +1.7% / +1.2% run time; compensating
both windows over-boosts the high-k force (point-mass force 1.6x Newton at 1.35 cells) and costs phases (1 - r +20-28%); the wider fit
band alone does nothing (the derivative and the CIC window, not the fit band, cut the force) and costs +20% (narrow Gaussians on the fine
level). The price of p = 1 in the force test: a stronger force inside 1.5 cells (closer to Newton) and larger ringing (+19% / -16% at
1.65 / 2.4 cells). NOT adopted (needs the user's decision, a gradient gate -- signed coefficients, cancellation 1.65 -- and a check at the
256 tier and the 2x mesh): `SR_CICC=1 SR_NONNEG=0`.

**Decision (user, 2026-11-19): CIC compensation REJECTED -- "makes this far far worse. gibbs ring is huge, force error significantly
larger".** In the point-mass force law the p = 1 kernel overshoots to 1.22 x Newton at 1.5 cells and dips to 0.83 at 2.4; mean |dF| / F
0.25 vs 0.17 (1-3 cells) and 4.1e-2 vs 1.7e-2 (3-10 cells) against the production kernel, despite the better T / r(k) above. The default
stays the uncompensated positive fit (`SR_CICC` default "0"); the switch and its per-run pin (`pm_order.json` `sr_cicc`) remain, opt-in
only. The default-switch gates (gradient, 256 / 128 tiers, 2x mesh) were stopped unfinished. Do not re-propose window compensation of the
short range as a T / r improvement without showing the force law with it.
