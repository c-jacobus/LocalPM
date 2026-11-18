# DiffPM: what has to change to publish the lightcone forward / gradient model as a standalone code

Written 2026-11-16 at the user's request ("write up what methods and modules need their own implementation here to remove
reliance on DISCO-DJ, write up all other suggested changes and shortfalls of current status including distributed mode and FFTs
and suggested prune. Once ready we will begin condensing and rebuilding as DiffPM"). This is the starting document for that
rebuild. Everything stated as measured has its record in `CODE_AUDIT_2026-11-02.md` (addenda 2026-11-14 / 15 / 16) unless a
file is named; everything else is labelled as an estimate or an open question.

**Update 2026-11-16 (later the same day): the build has started.** `diffpm/` exists with the cosmology, BullFrog-coefficient,
power-spectrum and configuration modules; choices and formats are in `DIFFPM_DESIGN.md`. v1 scope as set by the user: spacings
of 128 / 256 / 512 per Gpc/h, the 1x and 2x meshes, a dark-matter-only basic model, HEFT (potential FoG) and S3 kept as tracer
layers, runnable with / without galaxies and with / without the IC stage; CAMB spectrum tables; a DISCO-DJ-shaped cosmology
object with extension registries. This supersedes two statements below: section 5 listed S3 and the 2x pyramid as
research-only (both are now IN v1), and section 3.4 proposed HEFT only.

**Status 2026-11-17 against section 6's order of work** (details and gates: `DIFFPM_DESIGN.md` sections 6-9):

| step | state |
|---|---|
| 1. cosmology + BullFrog coefficients + input spectrum | DONE (2026-11-16). The production path USES no DISCO-DJ, and since 2026-11-17 does not need it importable (`hyppm/_optional.py`; gate `smoke_no_discodj.py`, `NODJ_BLOCK=1`). |
| 2. `Config` + `Model` threaded through the engine | DONE in function: the Config reaches the engine through `hyppm.settings` (no environment mutation, a complete record of every setting read), other cosmologies run end to end, several Configs per process by scoped imports. Bit-for-bit against the previous code. |
| 3. split `make_lc_chunk` | STARTED: a mechanical, AST-checked block extraction (`investigations/refactor_split_chunk.py`) moves the convf force (289 lines), the lookup tables and the HEFT potential FoG into `hyppm/lightcone/lc_{convf,lut,heft_fog}.py`, LIVE since 2026-11-17 afternoon: exactly equal on the CPU (DM / HEFT / S3 / in-loop PGD / snapshot mode) and at the floor on the GPU including the 2x mesh (DIFFPM_DESIGN 9.2). The painting, the reversible adjoint and the planner are still in the closure. |
| 4. kernel fits per (dx, spectrum); a second spacing end to end | DONE: 512, 256 and 128 per Gpc/h, each with its BAO level and gates; a second COSMOLOGY (w0-wa) too. |
| 5. small CPU test suite; delete the pruned paths | suite DONE (`tests/diffpm/test_cpu_suite.py`, 15 tests); the prune is NOT done. |
| 6. tile-task runtime with halo exchange; scaling | not started. |
| 7. FFT-free inference layer | not started. |

## 0. What DiffPM is, in one paragraph

A spatially local, differentiable particle-mesh forward model for field-level inference on lightcones: white noise ->
FFT-free initial conditions (2LPT) per tile -> BullFrog steps with an FFT-free multilevel real-space force on OPEN tiles
whose boundary and long range come from LPT -> lightcone crossing -> a biased tracer field in redshift space, with a
hand-written adjoint of every stage. Tiles need no global solve after the ICs, so the forward and the gradient distribute
over GPUs by tile. The model that exists today is `hyppm.lightcone.lightcone_hmc_mosaic` (1x convf force, HEFT + potential
FoG, B = 16, G = 8, 8 steps from 2LPT at a = 0.1, cascade ICs).

Measured state at the defaults of 2026-11-16 (one A100-80GB, full model with IC gradient, HEFT channels): C = 512 tile
4.67 / 7.75 s forward / gradient at 52.8 GiB peak (6.2 / 10.3 s, 64.8 GiB at the start of 2026-11-15), C = 256 tile
0.70 / 1.23 s at 11.2 GiB; 12.4 s forward + gradient per Gpc^3 at dx = 1.95 (11.7 with the opt-in field cache).
Accuracy vs Quijote (matched phases, z = 0, whole 1 Gpc/h box): P -0.9 / -2.8 / -6.7 / -13.7% and 1 - r 2.8e-4 / 8.2e-4 /
2.4e-3 / 7.4e-3 at k 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75, equal to an FFT PM (DISCO-DJ) at the same mesh and steps.

## 1. Reliance on DISCO-DJ: what must be implemented here

DISCO-DJ is GPLv3. While any distributed module imports it, the distribution must be GPL-compatible; the replacements below
are what a permissively licensed DiffPM needs. The chunk model itself (force, ICs, crossing, painting, particle kernels) has
NO direct DISCO-DJ import; it reaches DISCO-DJ only through `hyppm/driver.py` and the cosmology object.

| # | what we take | where it enters | what to write here | gate for the replacement | size |
|---|---|---|---|---|---|
| 1 | the cosmology object: `E(a)`, `Dplus(a)`, `Dplusda(a)`, `get_interpolated_property(a, "a", "D2plusda")`, `compute_timetables` | `heft_common.build_cosmo` (a `DiscoDJ(...).with_timetables()`), `driver.initial_state`, `driver.conformal_time_increments`, the lightcone tables (`T["D"], T["r"], T["a"], T["aDp"]`), `heft_common.pi_to_velocity` | a `diffpm.cosmology` module: flat LCDM (+ w0, wa if wanted) background, the linear growth ODE for D1 and the 2LPT growth D2 (exact, not the -3/7 D1^2 approximation: G0 / G10 used `exact_growth=True`), comoving distance r(a); tabulated once per cosmology, differentiable in the parameters | every table value against the current object to 1e-8; `initial_state` positions / momenta to float64 roundoff | small (~200 lines) |
| 2 | BullFrog step coefficients (`DKDPiIntegrator(..., "bullfrog")`) | `driver.bullfrog_schedule` -> `bullfrog.resolve` -> `CH["raw"]["consts"]` (the four numbers per step the scan uses) | the published BullFrog coefficient formulas (Rampf, List, Hahn) as a function of the growth tables; uniform-in-D schedule and the two-segment schedule (`bullfrog_schedule_segments`) | the per-step (drift1, drift2, alpha, beta) against the current schedule to 1e-12 for 6 / 8 / 12 / 16 / 24 steps and both start epochs | small (~80 lines) |
| 3 | the linear power spectrum (Eisenstein-Hu, tabulated from `dj.evaluate_linear_ps(1.0, k)` into `hyppm/ic/pk_quijote_eh_a1.npy`) | `gauss_fit.load_pk` -> every IC kernel fit, the calibration checks, the HEFT orthogonalisation constants | an input-spectrum interface: a table (k, P) supplied by the user (CAMB / CLASS) or a built-in Eisenstein-Hu; EH is a published fitting formula, write it from the paper. Known issue to fix at the same time: EH misses Abacus's true P(k) by -3.6% at k 0.096 (memory `hyppm-eh-vs-camb`); the field-level chains still use EH | table reproduced to 1e-6; sigma_8 of the synthesised field against the band-limited expectation | small |
| 4 | `get_fourier_grid`, `inv_laplace_kernel`, `gradient_kernel`, `pad`, `conv` | `hyppm/ic/local_2lpt.py` (FFT 2LPT: the reference in gates G10 / G11 and the non-default `LH_IC=fft` mode), `driver.fft_poisson_solve`, the inference layer (19 uses of `get_fourier_grid`), `kernelsplit.py` | a ~40-line `kgrid` helper (wavevectors, -1/k^2, i k); for the dealiased 2LPT keep one FFT reference implementation in the TEST suite, written from the 3/2-rule definition | G10's reference reproduced to float64 roundoff | small |
| 5 | `scatter` / `gather` (DISCO-DJ's mass assignment) | LEGACY only: `chunked.py`, `paint.py`, `driver.run*`, `kernelsplit.py`, `run_no_split_jitted.py` | nothing: `hyppm/paint_gather.py` and `hyppm/pm_pallas.py` are ours and are what production uses; the legacy callers are on the prune list | -- | none |
| 6 | the `DiscoDJ` object as a 2LPT / N-body reference (`dj.with_lpt`, `run_nbody`) | benchmark and gate scripts only (`bench_discodj_matched.py`, G0, G2-adjacent tests) | keep as an OPTIONAL external comparison in the benchmark scripts, never imported by the package | -- | none |

**Provenance check a human must do before release.** Three pieces were written to MATCH DISCO-DJ conventions and I cannot
tell from the code whether any line was adapted from their source rather than written against their output:
`hyppm/ic/local_2lpt.fft_2lpt` (its docstring says it "matches `dj._lpt.psi`"), the TSC stencil convention in
`hyppm/paint_fused.py` (gated against DISCO-DJ's gather), and `driver.initial_state` (the BullFrog initial momentum
convention). If any was adapted, rewrite it from the papers.

**Scientific dependencies that stay, as citations:** BullFrog (the integrator: the one core dependency on the DISCO-DJ
group); the reverse-time adjoint through reversible steps (pmwd, Li et al.); LPT at tile boundaries (sCOLA: Tassev et al.;
tiled sCOLA: Leclercq et al.; the lightcone sCOLA of Aubin et al. is the comparison a referee will ask for); the long / short
force split and Gaussian-sum kernels (TreePM / P3M; multilevel summation); real-space multi-scale ICs (MUSIC); HEFT (Modi,
Chen, White; Kokron et al.); PGD (Dai, Feng, Seljak); the field-level inference machinery (BORG lineage; MUSE).

**What is ours:** the convf force (one deposit, multilevel Gaussian-sum short range, far field of the tile's own evolved
deposit + the per-epoch 2LPT reference B_k, explicit transpose); the open tile with LPT Dirichlet boundaries and a 2LPT ghost
shell; the FFT-free chunked ICs with explicit adjoints and the cascade synthesis; the Hermite lightcone crossing with the
chunk-wise stop; the potential-width FoG; the per-step force-potential cache; the hand-written particle kernels; the
hardware-adaptive memory planner.

## 2. Framing

Its own method. Not an extension of DISCO-DJ (a periodic, single-device FFT code; none of its code is in our path after
section 1; on a periodic 512^3 box its forward is as fast or faster, 1.15 s vs our 1.23 s wrap-exact / 2.66 s tile, so the
claim is not "a faster DISCO-DJ"). Not COLA (we do not integrate residuals in the LPT frame: LPT is the boundary condition
and the long-range reference, and the evolved source was measured to matter). Suggested positioning: "a local, differentiable
particle-mesh forward model for field-level inference on lightcones, with BullFrog time stepping". Headline results to carry:
accuracy equal to FFT PM at matched mesh and steps; gradient cost per Gpc^3 (ours 2.1x cheaper than DISCO-DJ's adjoint on the
periodic box, 4.18 vs 8.74 s forward + backward); memory per tile; scaling over GPUs (NOT yet a result: section 4.1).

## 3. Structural changes

1. **An explicit configuration object instead of environment variables.** Today the model is configured by `os.environ` reads
   at import and at build: 148 in `lightcone_hmc_mosaic.py`, 166 in `lightcone_map_sharded.py`, 18 in `fftfree_ic_chunked.py`,
   12 in `chunk_hmc_mosaic.py`, 8 in `paint_gather.py`; modules also mutate each other's globals (`M.N_P`, `LH.NP`, `M.GHOST`,
   `sepconv.CASCADE`, `hc.QUIJOTE_COSMO_KWARGS.update(...)`). This already caused a silent wrong-model bug (memory
   `hyppm-env-config-trap`). DiffPM: one frozen `Config` (geometry, dynamics, force, IC, tracer, memory) passed to
   `Model(config)`; `forward(eps, params)`, `vjp(...)`; no environment reads below the command-line entry point. The per-run
   pin (`pm_order.json`) becomes "the run directory stores its Config and refuses a different one".
2. **Break up `make_lc_chunk`.** One closure of ~1200 lines builds the force, the dynamics, the crossing, three tracers, the
   paint VJPs, the split backward and the memory plans. Target modules: `ic/` (synthesis, 2LPT, coarse level), `force/`
   (short range, far field, B_k), `integrate/` (BullFrog step, reversible adjoint, field cache), `lightcone/` (crossing,
   stop), `tracer/` (HEFT operators, FoG, RSD, painting), `particles/` (deposit / gather, XLA + Pallas), `runtime/` (tiling,
   frames, memory planner, device dispatch).
3. **Remove what is baked in.**
   * Grid spacing: `DX = 1000 / 512` in `chunk_hmc_mosaic.py` (env override `CH_DX`), and the IC kernel fits are a pickle on
     scratch (`/pscratch/.../lightcone_plane10/ic_fits.pkl`) fitted at dx = 1.953. The fitting code exists (`gauss_fit`,
     `multilevel.fit_coarse`, `lpt2`); DiffPM must fit and cache per (dx, spectrum) at build, and the fit gates (G1, G5) must
     run for the new spacing. NOT yet demonstrated at another dx: the 256^3-in-1-Gpc/h runs of 2026-11-15 used truncated
     512^3 inputs, not IC fits at dx = 3.9.
   * Cosmology: Quijote's parameters are module constants (`heft_common.QUIJOTE_COSMO_KWARGS`, `OM` in the painting, the
     P(k) table); the Abacus snapshot path patches the dict in place. DiffPM: cosmology is part of `Config` / `params`.
   * The force kernel fits (`sg.fit_kernel_potential(1.8, DX)`, far-field Gaussians) are computed at build: fine, keep.
4. **One tracer interface.** Three tracers live in the chunk closure (ladder / S3 collapse, HEFT mixture, HEFT potential
   FoG) with different cache layouts. DiffPM v1: HEFT + potential FoG only, behind an interface a second tracer can implement.
5. **Make the hand-written kernels optional.** `pm_pallas.py`, `pallas_conv.py`, `pp_pallas.py` use the experimental Pallas /
   Triton API (JAX 0.9) and were tuned on sm_80; Mosaic GPU does not compile there. Every one has an XLA path with the same
   values; the package must run without them (CPU tests do). Their compile time is real: build 94 -> 343 s at C = 512 with
   the two convolution kernels.
6. **A portable test suite.** The gates need 80 GB GPUs and scratch data (Quijote phases, G11's 3 GB fields). DiffPM needs
   small tests that run on a CPU in minutes: transposes (dot tests), the reversible adjoint against finite differences, the
   IC operator against an FFT reference at 64^3, tile-vs-periodic equivalence at C = 64, absolute calibration (sigma_8,
   skewness floor from `hyppm/calibration.py`), plus the big gates as documented GPU jobs.
7. **Licence, citation file, a paper-grade validation set**: Quijote matched-phase accuracy (have), Abacus (have, z = 0.2),
   sCOLA matched comparison (designed, memory `hyppm-scola-comparison-plan`; not run), gradient validation (have), scaling
   (missing).

## 4. Shortfalls of the current status

### 4.1 Distributed mode

* **What exists.** `hyppm/lightcone/dist.py`: one process per node, replicated host state, chunk groups split round-robin
  over ranks, sums completed by `allreduce` (a psum over all GPUs through a global pmap, NCCL, 256 MB pieces; no MPI).
  `hyppm/lightcone/shard.py`: slab-sharded fine-grid state (each rank owns an x-slab of whole chunk columns; `pre` / `post`
  halo exchanges with the two x-neighbours), block frames, and `DistFFT` (slab -> pencil distributed FFT for the inference
  layer). DESI slab MAP / HMC ran on 1-2 nodes; a 5-node, 5 Gpc/h forward ran.
* **Measured cost.** The real 5-node forward was 2.6x the sum of its tiles (1995 vs 776 GPU-s): the host-side slab pipeline
  (halo exchange, slab assembly, global coarse sums, one GPU per rank). The 5-node GRADIENT was not runnable in that
  configuration. So the per-tile numbers of this document are not yet the multi-node numbers.
* **What is still global after the ICs** (CLAUDE.md, "chunk-parallel after the ICs"): (a) the IC coarse level (F = 4): the
  coarse noise restriction is summed across ranks and the coarse operators run on ONE GPU, forward and adjoint (1.3 s of a
  C = 512 tile's 11.7 s; grows with the global coarse grid, not the tile); (b) the coarse-source allreduce of the lptbc
  long range (a halo exchange is the designed replacement, NOT built); (c) the assembly of the painted fields and of the
  noise gradient onto the global / slab frame (host loop; `f.fold` 0.7 s per tile).
* **Decomposition is 1-D** (x-slabs) in the sharded mode; the block frame exists but the production launchers use slabs.
  A 3-D tile-task runtime with neighbour halo exchange only (idea 1 of the 2026-11-15 list) is the missing piece: every
  tile's inputs are a noise window and its outputs a field window and a gradient window, so the natural design is tile
  tasks + halo exchange, no replicated global arrays.
* **Memory per GPU.** C = 512 needs an 80 GB card (52.8 GiB peak at the defaults; 48.2 with the hand-written kernels
  off; ~63 GiB with `PG_PALLAS_GBWD=1` or the field cache); a 40 GB card runs C = 256 (11 GiB) with room for 2-3 tiles
  per GPU, untested as a batch. The kernels' planar / interleaved copies cost 4.6 GiB at C = 512: a DiffPM particle
  layout that is planar end to end would remove them.
* **Domain-decomposed sampling** (per-tile HMC updates with frozen neighbours, idea 3) is unexplored.

### 4.2 FFTs that remain

The chunk model's force, ICs and painting contain no FFT. FFTs remain in:
* **The inference layer** (`investigations/lightcone_map_sharded.py` through `shard.DistFFT`, or `LH_FFT_GPU` on one node):
  the whitened prior / draw-centred prior, the k-space preconditioner and measured shell Fisher, pCN kicks, the blur
  schedule, the Wiener constrained-realisation start, and every k-resolved diagnostic. At 2048^2 x 512 a CPU FFT costs about
  a minute and an iteration needs ~8. This is the "FFT-free inference layer" item (idea 2): a real-space (multilevel /
  wavelet) preconditioner and prior would make the whole iteration local. Not designed in detail.
* **Build-time and test-only uses**: `heft_local.ortho_constants` (one 256^3 Gaussian draw on the host), the IC fit symbols
  (`multilevel.coarse_symbol_grid`), `sepconv.fft_reference_fine`, `local_2lpt.fft_2lpt` (reference and the `LH_IC=fft`
  mode), `probe_fisher`, the validators. These are fine in a test suite; none is in the per-iteration path.
* **Legacy forces** (`driver.fft_poisson_solve`, `kernelsplit`, the split force's periodic long channel): prune list.

### 4.3 Physics and validation limits (so the paper does not over-claim)

* Accuracy is that of a 1x PM at 8 steps: -2.8% in P at k 0.2-0.3, -6.7% at 0.3-0.5. The 2x mesh (pyramid force, 16 steps)
  exists and fits a C = 512 tile only with the platform allocator (24 / 44 s). PGD and the P3M pair correction exist as
  options; PGD is off by default, P3M is 35x the dynamics.
* The step count and start epoch were chosen on z = 0 boxes; the lightcone's high-z crossings were not re-validated
  (CLAUDE.md caveat). Six steps cost 0.05-0.2 points of power at z = 0 (2026-11-15).
* The galaxy seam error at B = 8 is unexplained (not the HEFT operator halo: its reach is 2 cells); B = 16 is the
  validated minimum.
* The cascade IC is a 5e-5 change of psi with respect to the fitted operator and doubles G11 arm d's k <= 0.3 power
  difference (4.8e-5 -> 1.08e-4, bound 5e-4).
* HEFT calibration is tied to this forward at k_max ~ 0.2-0.3; bias coefficients, FoG alpha and any PGD gain must be fitted
  or marginalised per sample.
* Periodic boxes: a testing-only prototype (`bench_codes_matched_ic.py oursp`), not a supported mode.

### 4.4 Engineering debts found during the 2026-11-15 work

* `LH_BWD_FCACHE` (per-step force-potential cache) is opt-in, 1x convf without in-loop PGD only, and two benchmark scripts
  (`bench_lc_nbody_only.py`, `prof_lc_backward.py`) do not understand its cache slot.
* The existing Pallas convolution kernels made the C = 512 FORWARD slower in the last measurement (4.68 -> 5.06 s) while
  speeding the gradient; not investigated.
* The memory planner chooses the lean (3-call) backward at C = 512 on the BFC pool; the fused backward only fits under the
  platform allocator, where it is slower. Allocator choice is part of the model's performance and must be part of `Config`.
* The remaining particle-mesh cost is atomic scatters (59 ms of a C = 512 reverse step, and the TSC painting deposits);
  hand-written atomics were not faster than XLA's.
* Profiling marks are blocking; the lean layout's asynchronous calls were misattributed until `b.split_pn` was added. Any
  DiffPM profiler must synchronise explicitly.

## 5. Suggested prune

Keep in DiffPM (the production path):
`lightcone/lightcone_hmc_mosaic.py` (split up), `lightcone/chunk_hmc_mosaic.py` (the parts the lightcone model uses: tile
geometry, 2LPT start, ghost shell, schedules), `ic/{fftfree_ic_chunked, sepconv, sepconv_cascade, restriction, multilevel,
lpt2, synthesis, gauss_fit, metrics, ledger}`, `gravity/split/{multilevel_conv, short_range_gsum, long_range, lpt_bc,
pallas_conv}`, `gravity/pgd.py` (the FoG band potential uses it), `paint_gather.py`, `pm_pallas.py`, `tracer/heft_local.py`,
`calibration.py`, `bullfrog.py` (rewritten on our coefficients), `lightcone/{dist, shard, prof}` (as the starting point of
the runtime), the inference driver's method (runbook section 1) as a separate package on top.

Leave in the research repository (not in the DiffPM package):
* the hyperbolic relaxation solver and everything built on it (`hyperbolic.py`, `driver.run*`, `run_no_split*`, `mg.py`,
  `operators.py` beyond what the kept modules import, `forcesplit.py`, `kernelsplit.py`, `attic/`);
* `chunked.py` (`run_chunk`: the pre-mosaic open-boundary chunk), `paint.py`, `paint_fused.py` beyond the TSC stencil
  helpers `paint_gather` imports, `paint_scatter.py`;
* the split force path and the 2x pyramid (`gravity/split/pyramid_sr.py`) until the 2x mesh is a supported mode; the P3M
  pair kernels (`gravity/pp*.py`);
* the collapse tracer / halo surrogate (`tracer/halo_surrogate.py`, `hs_*`), the ladder and S3 painting branches, the HEFT
  Gaussian-mixture FoG;
* `ic/local_2lpt.py` except as a test reference; `LH_IC=fft`; TSC for the N-body; the `linear` crossing; `LH_ROOT=newton`;
  `IC_CASCADE=zf` and `IC_CASCADE=0` (keep 0 only as a test reference for the cascade gate);
* `hyppm/inference/` (HEFT P3.1 MAP studies, multiscale HMC, sampler premises) and all of `investigations/` (684 scripts);
  the cosmology-parameter samplers (`cosmo3*`, `omega_hmc_open`) are a separate project on top of the forward.

Switch defaults to settle before condensing (each currently an environment variable): `LH_BWD_FCACHE` (memory vs gradient
time; recommend a `Config` field chosen by the planner), `HYPPM_SR_PALLAS` / `SEPCONV_PALLAS` (optional accelerators),
`LH_DEVCACHE` (resident wherever it fits), `LH_ALLOC`.

## 6. Suggested order of work

1. `diffpm.cosmology` + BullFrog coefficients + input spectrum (section 1, rows 1-3), gated against today's values. After
   this the production path imports no DISCO-DJ.
2. `Config` + `Model`: thread a config object through the existing closures WITHOUT changing arithmetic; gate with
   `gate_lc_speed_equivalence.py` at the run-to-run floor after each step.
3. Split `make_lc_chunk` into the modules of section 3.2, same gate.
4. Kernel fits per (dx, spectrum) at build; demonstrate a second spacing end to end (the fit gates G1 / G5 / G6 at that dx).
5. The small CPU test suite; then delete the pruned paths from the package.
6. The tile-task runtime with halo exchange (section 4.1), then the scaling measurement the paper needs.
7. The FFT-free inference layer (section 4.2), as its own package.
