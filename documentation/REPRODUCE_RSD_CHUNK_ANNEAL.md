# How to reproduce the multi-chunk RSD + galaxy-bias continuous anneal (PHASE_RESULTS.md §27)

This is the operational companion to `PHASE_RESULTS.md` §27 (results, failure modes) and
`CLAUDE.md`'s §27 paragraph (standing rules). It records, in one place and in enough detail to
rerun without rediscovery, exactly what was executed on 2026-09-13/14 to recover the single-box
"nonlinear phases" success on eight open chunks of a 1 Gpc/h box, what every number in the
configuration is and where it comes from, what the run prints when it is healthy, and the
commands that produced every artefact. Read §27 first for *why*; this file is *how*.

The whole pipeline is four scripts, all in `investigations/`, no `hyppm/` change beyond §26's
additive `tau=` keyword on `hyppm.chunked.run_chunk`:

| step | script | produces |
|---|---|---|
| inference (anneal or flat control) | `chunk_infer_rsd_smooth.py` | `$PSCRATCH/hyppm_runs/rsd_smooth_<TAG>/{history.json, meta.json, frames.npz, dL3d_*.npy, dL_true.npy, dL_final.npy}` |
| 2x2 movie (fields + `Delta T/T`, `r(k)`) | `heft_smooth_ns_render2.py` | `results/p_suite/heft_smooth_ns_2x2_res256_L1000_z0<TAG>.mp4` + `_final.png` |
| real vs redshift space movie | `heft_smooth_ns_render_spaces.py` | `results/p_suite/heft_smooth_ns_spaces_res256_L1000_z0<TAG>.mp4` + `_final.png` |
| IC / matter / galaxy-catalogue movie | `chunk_infer_galaxy_movie_rsd.py` | `results/p_suite/heft_rsdchunk_anneal_galaxy_movie.mp4` + `_final.png` |

The two house renderers are unchanged from the single-box program: the runner writes their exact
input format (`frames.npz` + `meta.json`), which is deliberate -- a new renderer would have been
a second place for the comparison to drift.

---

## 1. The result being reproduced

Final iterate (160 iterations) of the anneal, initial-field `cos(dphi)` per shell, shells in
h/Mpc: `k_F-0.025 / 0.025-0.058 / 0.058-0.133 / 0.133-0.305 / 0.305-0.701 / 0.701-0.804`:

```
anneal   +0.992  +0.985  +0.951  +0.704  +0.237  +0.002     loss 2.94850e6
control  +0.195  +0.700  +0.815  +0.447  +0.069  -0.000     loss 2.99883e6
```

with amplitude ratios `A = sqrt(P_fit/P_true)` of `0.94, 0.94, 0.90, 0.66, 0.17, 0.00` (anneal;
every shell `< 1`, a healthy MAP) against `1.46, 1.11, 0.95, 0.69, 0.17, 0.01` (control; the two
lowest shells inflated). A reproduction at the same seeds should land on these to the third
decimal (the run is deterministic given the cached field, the RNG seeds below, and the same
GPU count -- pmap groups change the floating-point summation order only across a different
`ndev`, which moves nothing at the level quoted).

---

## 2. Environment actually used

* NERSC Perlmutter, one GPU node (`4 x A100 40 GB`), interactive allocation; hostnames
  `nid001164` (inference) and `nid001109` (galaxy movie rebuild). One inference process per node
  at a time: a chunk gradient at this geometry needs more than 18 GB, and two arms at 45% each
  OOM inside the gradient (§27.2 item 9).
* Interpreter: `/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python` (JAX 0.9.0, CUDA;
  this is the NERSC environment, not the Sherlock venv described in `CLAUDE.md`'s Environment
  section). Its `ffmpeg` (8.0.1, with `libx264`) is what the mp4s are encoded with; the system
  `/usr/bin/ffmpeg` (3.4) has only `libvpx`.
* Environment variables that every launch sets: `HYPPM_OUT=/global/u1/c/cjacobus/LocalPM/results`
  (the open-BC harness derives its frame directory from it), `XLA_PYTHON_CLIENT_MEM_FRACTION=.92`
  for the production inference. The runner itself sets `jax_enable_x64=True` and the persistent
  compile cache `jax_compilation_cache_dir=/pscratch/sd/c/cjacobus/jax_cache` (min compile time
  3 s), which is why a rerun's stops compile in seconds rather than ~50 s.
* Inputs that must exist before the first launch (all under
  `/pscratch/sd/c/cjacobus/hyppm_runs/heft/chunk_infer/`, i.e. `chunk_infer_openbc.CACHE`):
  * `dL_true_256.npy` -- the Quijote fiducial unit-growth linear field at RES=256, mean zero,
    at its TRUE amplitude (`std = 1.714`; never rescale it -- see `CLAUDE.md` READ FIRST). It is the
    2-point central-difference divergence of Quijote's `disp_IC` at 512^3, Fourier-truncated to
    256^3, as built by `chunk_infer_parallel.py`'s cache path (`CI_DIV=fd`). It carries the known
    `sinc(k dx)` deficit near its Nyquist (the whitened prior reads `0.67` per dof at RES=256
    instead of `1.0`); that only weakens the prior above `k ~ 0.3` and is documented, not fixed.
  * `p_target_256_1000.npy` -- the band-limited linear target spectrum on this grid, generated
    once on CPU (`JAX_PLATFORMS=cpu`) by `hyppm.calibration.build_p_target_grid(256, 1000.)`;
    used only by the absolute-calibration gates (rule: a startup diagnostic must not allocate on
    the accelerator).
  * `RES=64` versions of both for the smoke test (`dL_true_64.npy`, `p_target_64_1000.npy`).

---

## 3. The forward model, every number and where it comes from

Geometry (`chunk_infer_openbc.py`, read at import from `CO_RES`, `CO_BUF`, `CO_GHOST_FACTOR`,
`CO_SHELL`, `CO_WARMSTART0`; the runner re-exports them):

| symbol | value | origin |
|---|---|---|
| `BOX` | 1000 Mpc/h | project standard box |
| `RES` | 256 | `CO_RES`; `DX = 3.90625` Mpc/h |
| `N_CHUNK` | 2 per axis -> 8 chunks | fixed in the harness |
| `NC` | 128 cells = 500 Mpc/h | core per chunk |
| `BUF` | 26 cells = 101.6 Mpc/h | `CO_BUF`; must exceed the LOS kernel half-extent (see below) |
| `NL` | 180 | `NC + 2 BUF`; `BOX_L = 703.1` Mpc/h |
| `GF` | 2 -> `RES_GH = 128`, `DX_GH = 7.8125` | ghost-mesh decimation (`CO_GHOST_FACTOR`) |
| `SHELL` | 10 cells | particle-inflow BC shell (`CO_SHELL`) |
| `WS0` | 1000 substeps | step-0 open-BC relaxation (`CO_WARMSTART0`); `warmstart_per_step = 0` |
| `CS` | 1 | field-solver signal speed = c |
| `A_INI`, `A_END` | 1/128, 1 | `heft_common.Z_INIT = 127` (Quijote's own `z_ic`), z = 0 |
| `N_MAX` | 8 | BullFrog steps at the end of the anneal (`CR_NMAX`) |
| `CHUNK_LOCAL` | `NL^3 // 16` | scatter/gather particle batch |
| `APPLY_CORR` | off | composite-ratio correction not applied (`CO_CORRECTION=0`) |

Chunk `o` (origin in cells, `o_i in {0, 128}`) owns the core `[o_i, o_i + NC)`; its local mesh is
`[o_i - BUF, o_i - BUF + NL)` with periodic wraparound in the global index
(`chunk_infer_openbc.patch_index` / `extract`). Its ghost gather indices come from
`hyppm.chunked.build_ghost_idx(lo, hi, ..., GF, RES_GH)`, resolved once per chunk OUTSIDE any
trace and passed as `run_chunk(ghost_idx=)`, so ONE compiled `run_chunk` serves all eight chunks.

Option A (`chunk_infer_rsd_smooth.option_a`, PHASE_RESULTS §26):

```
k_min = sqrt(3) pi / ((NL + 1) DX)          = 0.007696 h/Mpc     (lowest Dirichlet mode of the chunk)
tau   = hyperbolic.critical_damping(CS, k_min) = 2 k_min = 0.015392   (ghost-box value: 0.012566)
deta  = hyperbolic.max_stable_deta(DX, CS, safety=0.9) = 0.9 DX / sqrt(3) = 2.0298
m     = ceil(2 EFOLDS / (tau deta)) = ceil(320.1) = 321 substeps per BullFrog step  (EFOLDS = 5)
```

The schedule at continuous `s` is `smooth_step_schedule.bullfrog_schedule_smooth(cosmo, A_INI,
A_END, s, n_max=8)` -- `floor(s)` full steps plus one fractional step of length fraction
`t/(n+1)` (`interval_fractions`) -- frozen into a `hyppm.bullfrog.BullFrogSchedule` with
`m_n = (321,) * n_steps`, `deta_n = (2.0298,) * n_steps` (`resolve_fixed`). So a rung at `s`
costs `ceil(s) x 321` field substeps (321 at `s=1`, 2568 at `s=8`) instead of the elapsed-time
budget's invariant 4307.

Per chunk, `run_chunk` is called exactly as in `chunk_infer_rsd_smooth.make_core`:

```python
chunked.run_chunk(cosmo, q_loc, psi1_patch.reshape(-1, 3), zeros((NL**3, 3)),
                  q_gh, gp_ghost.reshape(-1, 3), zeros((RES_GH**3, 3)),
                  NL, BOX_L, DX, RES_GH, BOX, DX_GH,  0, NL, 0, NL, 0, NL,   # bounds ignored: ghost_idx
                  A_INI, A_END, sched.n_steps, cs=1.0, shell_width=10,
                  chunk_size_local=NL**3 // 16, chunk_size_ghost=None, n_chunks_ghost=1,
                  apply_correction=False, correction_coeffs=None,
                  warmstart_step0=1000, warmstart_per_step=0, use_checkpoint=True,
                  schedule=sched, tau=0.015392, return_momentum=True, ghost_idx=gidx)
```

with Zel'dovich-only local displacement (`psi1 = local_2lpt.fft_2lpt_psi1(dL, BOX)`, second-order
term zero) and the ghost channel's displacement from the Fourier-truncated global field
(`fft_2lpt_psi1(CO.fourier_truncate(dL, 128), BOX)`).

Galaxy bias and dispersion (fixed at the truth; the inference target is the initial field):

* HEFT weights `W = sum_i b_i O_i(q)` from `heft_operators_jax.build_operators_jax(dL, BOX, LAM)`
  with `LAM = pi / R_L`, `R_L = 2 DX = 7.8125` Mpc/h (fixed in h/Mpc, never re-slaved), operators
  `O_1, O_delta, O_delta2, O_s2, O_lap`; `TRUE_BIAS = ARMS["full"] = {1.0, 0.8, 0.3, 0.2, 0.1}`
  (`heft_p3_1_bias_vs_phase.ARMS`; identical to `chunk_infer_openbc.BIAS`).
* LOS dispersion `sigma_v(q) = 300 km/s * sqrt(softplus(u)/softplus(1))`,
  `u = 1 + 0.6 O_delta + 0.2 O_delta2 + 0.15 O_s2` (`hyppm.dispersion.sigma_v_lagrangian`,
  `TRUE_DISP = dict(sigma0_kms=300, c1=0.6, c2=0.2, cs=0.15)`), converted to a comoving LOS length
  `sigma_x = sigma_v / (a H)` with `aH = a * 100 E(a) = 100` km/s per Mpc/h at z=0. Truth
  population: median `2.79` Mpc/h (`0.71` cells), p99 `5.1`, max `8.9`.
* RSD shift per particle `v_par = (pi . n) * a D'(a)` with `growth = A_END * cosmo.Dplusda(A_END)
  = 0.5295` (`= f D` at z=0; BullFrog's momentum is `dx/dD`), LOS `n = z`.
* Redshift-space galaxy field: `hyppm.paint_fused_scan.deposit_los_fused_scan(pos_s, W, sigma_x,
  NL, BOX_L, basis, axis=2, chunk=CHUNK_LOCAL)` -- TSC deposit with a per-particle Gaussian LOS
  kernel expanded in an SVD basis `basis = hyppm.paint.build_los_svd_basis(sigma_x_truth, DX,
  n_cells=12, n_modes=5)` built ONCE from the truth's own `sigma_x` population. The kernel
  half-extent is `N_CELLS = round(24 * 1.953125 / DX) = 12` cells (`47` Mpc/h -- the success's
  physical extent), and the runner asserts `BUF > N_CELLS` because the core crop is applied AFTER
  the LOS convolution (§27.2 item 6). The real-space field (`frames.npz` `g*`/`j*`, diagnostics
  only) is `hyppm.paint.deposit_plain(x, W, NL, BOX_L, worder=3)`.
* Each chunk returns its core `[BUF:BUF+NC]^3`; the eight cores are placed into a `256^3` global
  mesh by `dynamic_update_slice` at their origins (`assemble`).

Mock (`d_target`): the SAME forward at `s = 8`, plus Gaussian noise with variance
`noise_var = 1/(n_bar DX^3) = 55.924` (`n_bar = 3e-4 (Mpc/h)^-3`), drawn with
`numpy.random.default_rng(12345)`. Recorded: `var(delta_g^s) = 6.297`, rms noise/signal `2.98`;
real-space galaxy field skewness `+20.3`, max `544`, 1.15% of cells above 10 (the absolute
"this is a z=0 field" gate).

---

## 4. Likelihood, prior, coordinates, schedule

* Whitened coordinates (`heft_prior.build_whitening_heft(RES, BOX, QUIJOTE_COSMO_KWARGS)`): the
  optimisation variable `x_hat` is the rfft of `delta_L` scaled by `sqrt(weight / (P_lin(k)
  RES^6 / BOX^3))`, `k = 0` passed through as identity and excluded from the prior;
  `log_prior(x) = -0.5 sum |x_hat|^2`. `x_to_dL(x) = irfftn(x2s(x))`. The truth in these
  coordinates is `x_true = s2x(rfftn(dL_true))` with `x_true[0,0,0] = 0`.
* Likelihood on the ASSEMBLED whole-box field, band-limited in Fourier space:
  `-log L = 0.5 * norm_ll * sum_k W_l(k) |rfftn(M) - rfftn(d_target)|^2`,
  `norm_ll = 1/(RES^3 noise_var)`, `W_l = smoothstep_taper(kmag, k_max, 6.0)^2 * w_H`, where the
  taper is 1 below `k_max/sqrt(6)`, a smoothstep in `log k` to 0 at `k_max sqrt(6)`
  (`heft_p3_1_map_improve.smoothstep_taper`, width 6 = "the amendment that fixed the ringing"),
  and `w_H` is the Hermitian weight (2 for interior rfft planes, 1 for the `k_z = 0` and Nyquist
  planes). `W_l` is a jit ARGUMENT, not a closure constant (rule 3 below).
* Schedule `sched_of_iter(it)` (mode `smooth`, `N_ITERS = 160`, `RAMP_FRAC = 0.6`,
  `N_STOPS = 20`, `N_BAND_STOPS = 16`): for `it/(N_ITERS-1) <= 0.6`, `s` rises linearly from 1 to
  8 over the first `0.6 N_ITERS = 96` iterations, quantised to 20 equally spaced values, with
  `k_max = K_CAP * s / 8`, `K_CAP = k_Nyq/4 = pi RES/BOX/4 = 0.2011`; afterwards `s = 8` and
  `k_max` moves linearly from `0.2011` to `K_CORNER = k_Nyq = 0.8042` in 16 quantised stops.
  Mode `flat` returns `(8, 0.8042)` at every iteration. Snapshots every `STRIDE = 4`
  iterations (`dL3d_<it>.npy`, float32) plus the final iterate: 41 frames.

---

## 5. The optimiser (the success's loop, verbatim in structure)

Preconditioned L-BFGS (`M_HIST = 10`) on `x_hat`, real inner product
`_ip(u, v) = Re sum conj(u) v`, JAX gradient conjugated (`G = conj(grad)`) because the objective
is real on complex coordinates.

1. Mass matrix, built ONCE at `x_true` for the FINAL model and CAPPED band `(s = 8, k_max =
   K_CAP)`: for each of the six shells `k_edges = [k_F, 0.025, 0.058, 0.133, 0.305, 0.701,
   0.804]`, a Rademacher probe `v` (`default_rng(42)`, `+-1/sqrt(n_shell)` on the shell) and the
   central difference of the LIKELIHOOD gradient at `x_true +- 1e-2 v` give the shell Fisher
   `F = -v . (g+ - g-)/(2 eps)`; `fisher_mass_matrix_lib.build_mass_hat` interpolates log-log
   onto the rfft grid, flat beyond the probed range, and the preconditioner is `mass = 1 + F(k)`
   (prior curvature + likelihood curvature). Cost: 12 gradients.
2. Two-loop recursion with `z = q / mass`, the usual `gamma = s.y / y.(y/mass)` scaling when
   positive; if the resulting direction is not a descent direction, drop the history and take
   `G / mass`.
3. Armijo backtracking (`heft_p3_1_map.backtracking_step`, `c = 1e-4`, up to 12 halvings) from
   `lr0 = 1` in preconditioned units, re-set to 1 after every accepted step.
4. Curvature pair `(s, y)` accepted when `s.y > 1e-12 sqrt(|s|^2 |y|^2)`; oldest dropped past 10.
5. At a stop (`s` or `k_max` changes) the objective is re-anchored -- one fresh value+gradient at
   the current `x` -- and the L-BFGS history is CARRIED (not reset; the success measured a reset
   to be irrelevant, §24 measured CG restarts to be the dominant cost).
6. Start: a prior draw, `x = s2x(draw(default_rng(7)))`, `x[0,0,0] = 0`.
7. Cost per iteration: one value+gradient at `x_new` plus the line search's forwards (usually 1).
   `history.json` records per iteration `it, s, k_max, loss, lr, r_mean, r_min, cos[6], A[6],
   wall`.

---

## 6. Dispatch and memory rules the run depends on (each one cost a crashed launch)

1. `jax.pmap` over groups of `ndev` chunks: per-chunk inputs stacked with
   `jax.device_put_sharded([...], devs)` (chunk `j` on device `j`), the shared ghost displacement
   `jax.device_put_replicated`, ghost indices as a 9-tuple of sharded arrays; three executables
   per stop (`forward`, `grad` of `sum(core * cotangent)` w.r.t. `(psi1, W, sigma_x, gp_ghost)`,
   and `forward + real-space pair` for snapshots). Round-robin `device_put` + `jit` across GPUs
   does NOT overlap (measured: one GPU busy at a time); pmap does, and compiles once per stop
   for all devices. `len(origins) % ndev == 0` is asserted.
2. Evict the previous stop's three executables when `s` advances (`fwd_s.clear()` etc.,
   `jax.clear_caches()`, `gc.collect()`): each stop's executables embed the chunk's Lagrangian
   grid, ghost grid and Poisson kernels as ~1 GB of device constants, and keeping them all OOMed
   the first launch at the 13th stop (`Failed to allocate 67633152 bytes for new constant` at
   iteration 59).
3. The band filter `W_l` and the data `D_data` are jit ARGUMENTS of `_negll`; the negative-log-
   likelihood, its gradient, and the prior gradient are each jitted once. A per-band jit embeds a
   67 MB constant per `k_max` and never releases it.
4. The gradient of the assembled objective is scattered back per chunk: each chunk's cotangent
   is `dynamic_slice(dnegll(M), origin, (NC,)*3)`; the pmap'd gradient returns per-chunk
   `(dP, dW, dS, dG)`, which are `at[I,J,K].add`-accumulated into global arrays through
   `patch_index` (the buffer overlaps are summed, as they must be), then pulled back through
   `global_pieces` and `x_to_dL` with `jax.vjp`.
5. One process per node. `XLA_PYTHON_CLIENT_MEM_FRACTION=.92`.
6. Resume (`CR_RESUME_IT=<it>`): earlier history taken from the run's own `history.json`, the
   movie frames rebuilt from `dL3d_*.npy` (one forward each), optimiser restarted with a fresh
   L-BFGS history from `dL3d_<it>.npy` (float32 storage costs `~1e-7` relative in `x`; the
   resumed loss at iteration 56 matched the original to all printed digits).

---

## 7. Gates that must pass before the iterations are trusted

Printed at start-up, in this order, with the values the production run gave:

```
truth delta_L:  sigma_8 ratio vs the grid's band-limited prediction = 1.011   (assert_linear_amplitude)
prior check:    -2 log_prior(x_true)/N_dof = 0.67                            (0.97 at RES=64; the FD sinc deficit)
Option A:       tau=0.015392 (x1.225 ghost-box), m=321/step (5 e-folds), deta=2.0298
schedule:       s 1->8 over 60% of 160 iters in 20 stops with k_max = 0.2011 s/8; then band 0.2011 -> 0.8042 in 16 stops; 21 distinct s
sigma_x:        median 2.79 Mpc/h (0.71 cells), p99 5.1, max 8.9
mock:           var(delta_g^s)=6.297e0  noise_var=5.592e1  rms noise/signal = 2.98
real-space galaxy field: skew=20.3 max=544  -> assert_evolved_is_nonlinear PASS
[CR_CHECK=1 only]
GRAD CHECK:     analytic vs finite-difference directional derivative, rel 7e-5
STATIONARITY:   |grad_lik(x_true)| = 4e-13 on the NOISELESS data (the mock is a stationary point)
[mass] shell k=[...)  F=...   x6, then "mass matrix built"
first value+grad: ~60 s (includes compile)
```

`CR_CHECK=1` was run on the RES=64 smoke configuration (and is what the gates were calibrated
on); the production launch ran without it, relying on the smoke test. A future production launch
can afford it (two extra forwards and two gradients at `s = 8`).

Healthy-run signature during the iterations: `loss` falls monotonically within each stop and
jumps UP at each stop (the objective admits more modes); `A[shells]` stays `< 1` everywhere; the
`0.305-0.701` shell's `cos(dphi)` rises from `~0` only after `k_max` passes `~0.3` (iteration
`~100`). An `A > 1` at the lowest shells in the first ten iterations is the §24 failure mode.

---

## 8. Commands, in the order they were run

All from `investigations/`, `P=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python`,
`HYPPM_OUT=/global/u1/c/cjacobus/LocalPM/results` exported.

Smoke test (RES=64, 8 cells buffer, 6 iterations, gates on; ~3 min, all four GPUs):
```
CO_RES=64 CO_BUF=8 CR_ITERS=6 CR_STOPS=3 CR_BANDSTOPS=2 CR_STRIDE=2 CR_CHECK=1 CR_TAG=smoke64 \
    $P chunk_infer_rsd_smooth.py > rsd_smoke64.log 2>&1
```

Production anneal (160 iterations; 53 min of iterations on 4 x A100 with pmap; 20 quantised `s`
values, each a ~50 s compile of the three executables without a warm cache -- the `s = 8` set is
compiled twice, once for the mock and mass matrix and again at the end of the ramp, because the
ramp's stops evict it):
```
XLA_PYTHON_CLIENT_MEM_FRACTION=.92 CO_RES=256 CO_BUF=26 CR_ITERS=160 CR_STOPS=20 CR_BANDSTOPS=16 \
    CR_STRIDE=4 CR_TAG=prod256 $P chunk_infer_rsd_smooth.py > rsd_prod256.log 2>&1
```
(The first launch of this command crashed at iteration 59 on the executable-constant leak; after
adding the eviction it was resumed with the same command plus `CR_RESUME_IT=56`. The eviction is
now in the script, so a fresh launch runs straight through. The archived `rsd_smooth_prod256/`
is therefore iterations 0-55 from the first process and 56-159 from the resumed one, which is
why its `meta.json` reports `n_compiles = 9` and `wall_s = 2433`: those count the resumed
process only. `sum(history[*].wall) = 3185 s` is the full iteration time.)

Flat control (same everything, full band from iteration 0; 36 min):
```
XLA_PYTHON_CLIENT_MEM_FRACTION=.92 CO_RES=256 CO_BUF=26 CR_MODE=flat CR_ITERS=160 CR_STOPS=20 \
    CR_BANDSTOPS=16 CR_STRIDE=4 CR_TAG=flat256 $P chunk_infer_rsd_smooth.py > rsd_flat256.log 2>&1
```
Run AFTER the anneal, not concurrently (rule 6.5).

House-style movies (CPU is enough; `frames.npz` and `meta.json` are the only inputs):
```
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
S=/pscratch/sd/c/cjacobus/hyppm_runs/rsd_smooth_prod256
$P heft_smooth_ns_render2.py        $S _rsdchunk_anneal
$P heft_smooth_ns_render_spaces.py  $S _rsdchunk_anneal
S=/pscratch/sd/c/cjacobus/hyppm_runs/rsd_smooth_flat256
$P heft_smooth_ns_render2.py        $S _rsdchunk_flat
$P heft_smooth_ns_render_spaces.py  $S _rsdchunk_flat
```

Galaxy-catalogue movie (GPU; forwards the target once and each of the 41 snapshots with the
run's own Option A forward under pmap; ~30 s for the target row including the compile, then
~6 s per frame, ~5 min in all):
```
CO_RES=256 CO_BUF=26 $P chunk_infer_galaxy_movie_rsd.py \
    /pscratch/sd/c/cjacobus/hyppm_runs/rsd_smooth_prod256 \
    /global/u1/c/cjacobus/LocalPM/results/p_suite/heft_rsdchunk_anneal_galaxy_movie.mp4
```
Its density column is the house deposit (`deposit_plain`, TSC, whole periodic box, slab mean
over 40 Mpc/h) shown as `asinh(rho/rho_bar)` on the house `SEQ` colormap with the TARGET's
scale shared by both rows; its galaxies are drawn from the core-owned particles with probability
`max(W, 0)`, shifted by `v_par` and scattered along the LOS by `N(0, sigma_x)` per tracer, then
cut to the redshift-space slab. `GM_DSTYLE=grey` reproduces the first version's CIC/log
greyscale panel (the one with the void moiré) for comparison. The earlier
`chunk_infer_galaxy_movie.py` (`GR_OPENBC=1`, webm) is superseded for these runs: it re-ran the
forward at the full CFL budget with the ghost-box `tau` and tapered the fit in real space.

Option A calibration (§26; not needed to reproduce the inference, needed to re-derive `EFOLDS`):
```
CUDA_VISIBLE_DEVICES=3 OA_RES=256 $P option_a_tau_truncation.py      # results/option_a_tau_truncation_256.json
```

---

## 9. Reading the outputs

`history.json` (top level: `tag, res, buf, n_max, n_iters, n_stops, ramp, k_cap, k_target,
efolds, tau, m, n_bar, noise_var, k_edges, s_path, history[]`) is the per-iteration record and
the source of every number in §27.4's first two tables (`cos`, `A` are the six shells in order).
`meta.json` + `frames.npz` are the renderers' input: `frames.npz` holds `truth`, `data`,
`truth_real`, `truth_los`, `truth_real_los`, and per frame `f<i>` (fit `delta_g^s`, x-y plane at
`z = RES/2`), `g<i>` (fit real-space `delta_g`, same plane), `h<i>`/`j<i>` (the x-z plane at
`y = RES/2`, LOS vertical -- what the "spaces" movie needs); `meta.json["meta"][i]` carries
`it, s, k_max, nlp, cos, r_shell, A_shell, med, pk_late, r_late, pk_ini, r_ini` on the 22
geometric k-bins `kb_cen` (§27.4's third table). `dL3d_<it>.npy` are the float32 initial-field
snapshots (`000` is the iterate AFTER iteration 0; the pre-iteration draw is not saved
separately), `dL_true.npy` the truth, `dL_final.npy` the final iterate.

---

## 10. What NOT to change without re-validating (the §27.2 list, as a checklist)

* Optimiser: preconditioned L-BFGS with the shell-Fisher mass, Armijo from `lr0 = 1`. Not CG,
  not a norm-fixed first step.
* Likelihood: the RSD galaxy field with absolute shot noise `1/(n_bar dx^3)`. Not a matter chi^2
  with noise defined relative to the data.
* Start: a prior draw. Not zero.
* Stops: carry the L-BFGS history; re-anchor only.
* Cost lever: Option A's fixed `m` per step at `cs = 1`. Not `cs(s)`.
* Geometry: open chunks via `run_chunk`, `BUF > N_CELLS`. Not buffered-periodic patches.
* Diagnostics: fixed physical shells, shell-aggregate first; the `A < 1 where r is poor` health
  check. Not a widening-band `min r(k)`.
* Dispatch: pmap, evict per stop, band as argument, one process per node.
* Calibration: the field at its true amplitude; the two absolute checks at start-up.
