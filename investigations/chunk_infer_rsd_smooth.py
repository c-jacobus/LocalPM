"""Multi-chunk, OPEN-BOUNDARY, continuous-`N_s` + band anneal MAP with the FULL HEFT RSD +
galaxy-bias likelihood -- the single-chunk success (`heft_smooth_ns_movie.py`, mode
`tslavedfull`, LADDER_RESULTS.md secs 9-11) rebuilt on `hyppm.chunked.run_chunk` (aperiodic
buffers, 2LPT ghosts on a decimated mesh, particle-inflow BC) with Option A (PHASE_RESULTS.md
§26, CLAUDE.md): `tau` at the chunk's OWN lowest Dirichlet mode and a FIXED e-fold budget per
BullFrog step, so the field cost is proportional to `ceil(s)` at `cs = 1` with no model change.

FAILURE MODES OF THE PREVIOUS MULTI-CHUNK ATTEMPT (PHASE_RESULTS.md §24-25), each avoided here
BY CONSTRUCTION -- every item below is a departure that attempt made from the run that worked:

  1. OPTIMIZER. Unpreconditioned nonlinear CG with `lr = 0.1 sqrt(N) / |g|` for the first step:
     that heuristic fixes the first step's TOTAL whitened norm regardless of how many modes the
     band admits, so a narrow band concentrates it into the few in-band modes -- low-k power
     inflated 4.2x at ITERATION 0 (before any schedule change), never walked back (§24.0, §25.3).
     HERE: the success's preconditioned L-BFGS -- a shell-wise likelihood-Fisher mass matrix
     measured at the FINAL model and band (`build_mass_for_config`), two-loop recursion, Armijo
     backtracking from `lr0 = 1` in PRECONDITIONED units. The step is scaled per shell by the
     curvature the likelihood actually has there.
  2. LIKELIHOOD. A real-space chi^2 on the matter density with `sigma = 10% std(model)`.
     HERE: the RSD galaxy-bias field `delta_g^s` (HEFT weights advected by the open-boundary
     BullFrog dynamics, shifted by `v_par/(aH)` along the LOS, deposited with the per-particle
     LOS-dispersion kernel), Gaussian shot-noise variance `1/(n_bar dx^3)`, band-limited in
     Fourier space with the reference taper (smoothstep over a factor 6 in k, log-centred).
  3. START. A zero cold start. HERE: a prior draw (rng 7), as the success.
  4. STOPS. CG state RESTARTED at every `(s, k_max)` change (one extra gradient per stop, ~49 of
     60 iterations). HERE: the L-BFGS curvature history is CARRIED across stops (the success
     tested a reset and found it irrelevant); the objective is re-anchored, nothing else.
  5. COST LEVER. `cs(s) = s/N_max` slaving -- a real model change at low `s` (retardation error
     grows as `1/cs^2`). HERE: Option A's fixed per-step budget makes the low-`s` rungs cheap at
     `cs = 1`, so the anneal path never leaves the validated relaxed regime.
  6. GEOMETRY. Buffered-PERIODIC patches (§22.4) in the first anneal harness. HERE: genuinely
     open chunks via `run_chunk`, with the buffer wide enough to contain BOTH the field-solve
     boundary decay AND the LOS kernel's own extent (the core crop is applied AFTER the LOS
     convolution, so the kernel must never reach the core from outside the local mesh).
  7. DIAGNOSTICS. A widening-band `min_k r(k)` cannot tell a degrading fit from newly admitted
     unfitted modes. HERE: FIXED physical k-shells (the success's own), `cos(dphi)`, `r`, and
     `P_fit/P_true` reported per shell, plus the standing check `P_fit/P_true < 1` where `r` is
     poor (a MAP shrinks; an inflating MAP is buying likelihood with prior-penalised amplitude).

Geometry: `CO_RES`^3 / 1 Gpc/h, 2x2x2 cores of 500 Mpc/h with `CO_BUF` cells of buffer, ghost
mesh decimated by `CO_GHOST_FACTOR`. Bias and dispersion parameters are FIXED at the truth
(`ARMS["full"]`, `TRUE_DISP`), as in the success: the inference target is the initial field.

Usage (all four GPUs; chunks are dispatched round-robin):
    CO_RES=256 CO_BUF=26 CR_ITERS=120 python3 chunk_infer_rsd_smooth.py
    CO_RES=64  CO_BUF=6  CR_ITERS=6 CR_STOPS=3 CR_BANDSTOPS=2 CR_CHECK=1 python3 ...   (smoke)
Outputs: `/pscratch/.../hyppm_runs/rsd_smooth_<tag>/{frames.npz,meta.json,history.json,dL3d_*.npy}`
-- `frames.npz`/`meta.json` in EXACTLY the format `heft_smooth_ns_render2.py` and
`heft_smooth_ns_render_spaces.py` consume, so the house-style animations render unchanged.
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

RES_ENV = os.environ.get("CO_RES", "256")
os.environ.setdefault("CO_RES", RES_ENV)
os.environ.setdefault("CO_BUF", "26")

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_compilation_cache_dir", "/pscratch/sd/c/cjacobus/jax_cache")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 3)
import jax.numpy as jnp

import chunk_infer_openbc as CO
from hyppm.inference import heft_common as hc
from hyppm.inference import smooth_step_schedule as SS
from hyppm import bullfrog, chunked, hyperbolic, calibration as cal
from hyppm.paint import build_los_svd_basis, deposit_plain, deposit_los_svd_multi
from hyppm.paint_fused_scan import deposit_los_fused_scan
from hyppm.dispersion import sigma_v_lagrangian
from hyppm.paint_gather import scatter_multi_scan
from hyppm.inference.heft_rsd_forward import LOS
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import rAcosdphi_by_kshell, summarize_r, _ip, backtracking_step
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.inference.heft_p3_1_bias_vs_phase import ARMS, med_abs_dphi
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.ic.local_2lpt import fft_2lpt_psi1
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat

# ---- geometry, from the open-BC harness (reads CO_RES / CO_BUF / CO_GHOST_FACTOR at import)
BOX, RES, NC, NL, BUF, DX = CO.BOX, CO.RES_G, CO.NC, CO.NL, CO.BUF, CO.DX
BOX_L, RES_GH, DX_GH = CO.BOX_L, CO.RES_GH, CO.DX_GH
A_INI, CS, SHELL, WS0 = CO.A_INI, CO.CS, CO.SHELL, CO.WS0
CHUNK_LOCAL = CO.CHUNK_LOCAL
A_END = 1.0

# ---- the anneal (reference defaults from `heft_smooth_ns_movie.py`, mode `tslavedfull`)
N_MAX = int(os.environ.get("CR_NMAX", 8))
N_ITERS = int(os.environ.get("CR_ITERS", 120))
N_STOPS = int(os.environ.get("CR_STOPS", 20))          # quantized `s` levels on the ramp
RAMP_FRAC = float(os.environ.get("CR_RAMP", 0.60))
N_BAND_STOPS = int(os.environ.get("CR_BANDSTOPS", 16))
S_START = 1.0
K_CAP = onp.pi * RES / BOX / 4.0                        # `kmax_for_ngrid`: the T~0.99 band cap
K_CORNER = onp.pi * RES / BOX                           # axis Nyquist: where phase 2 ends
K_TARGET = float(os.environ.get("CR_KTARGET", K_CORNER))
TAPER_W = 6.0                                           # the amendment that fixed the ringing
N_BAR = float(os.environ.get("CR_NBAR", 3.0e-4))
STRIDE = int(os.environ.get("CR_STRIDE", 4))
# L-BFGS history depth. Each pair is TWO rfft-shaped complex arrays: 0.25 GiB at the 1 Gpc
# reference RES=256, but 2.0 GiB at RES=512 -- so the default 10 pairs is 20 GiB of device
# memory that accumulates over the first ten iterations and OOMs a 40 GB card on its own.
M_HIST = int(os.environ.get("CR_MHIST", 10))
EFOLDS = float(os.environ.get("CR_EFOLDS", 5.0))        # Option A: fixed relaxation depth/step
CHECK_GRAD = bool(int(os.environ.get("CR_CHECK", "0")))
RESUME_IT = int(os.environ.get("CR_RESUME_IT", -1))      # >=0: continue from dL3d_{it}.npy
SEED_START = int(os.environ.get("CR_SEED_START", 7))   # which prior draw the chain starts from
MODE = os.environ.get("CR_MODE", "smooth")             # "smooth" | "flat" (control, s=N_MAX)
TAG = os.environ.get("CR_TAG", f"{MODE}_res{RES}")
OUT = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/rsd_smooth_{TAG}")
OUT.mkdir(parents=True, exist_ok=True)

TRUE_BIAS = ARMS["full"]
TRUE_DISP = dict(sigma0_kms=300.0, c1=0.6, c2=0.2, cs=0.15)
R_L = 2.0 * DX
LAM = onp.pi / R_L                                      # fixed in h/Mpc, never re-slaved
# LOS kernel half-extent in cells: the success used 24 cells at dx=1.953 (+-47 Mpc/h); keep the
# same PHYSICAL extent, and require the buffer to contain it (failure mode 6).
N_CELLS = max(6, int(round(24 * 1.953125 / DX)))
assert BUF > N_CELLS, f"buffer {BUF} cells must exceed the LOS kernel half-extent {N_CELLS}"


def sched_of_iter(it):
    """`(s, k_max)` -- the reference's `tslavedfull` schedule, transcribed."""
    if MODE == "flat":
        return float(N_MAX), K_TARGET
    u = it / max(N_ITERS - 1.0, 1.0)
    if u <= RAMP_FRAC:
        v = min(it / max(RAMP_FRAC * N_ITERS, 1.0), 1.0)
        raw = S_START + (N_MAX - S_START) * v
        q = round((raw - S_START) / (N_MAX - S_START) * (N_STOPS - 1)) / (N_STOPS - 1)
        s_ = S_START + (N_MAX - S_START) * float(q)
        return s_, K_CAP * (s_ / N_MAX)
    v = (u - RAMP_FRAC) / (1.0 - RAMP_FRAC)
    j = int(round(v * (N_BAND_STOPS - 1)))
    # guard N_BAND_STOPS == 1 (a legal smoke setting): one stop means 'hold the cap', not a
    # division by zero.
    den = max(N_BAND_STOPS - 1.0, 1.0)
    return float(N_MAX), K_CAP + (K_TARGET - K_CAP) * (j / den)


def option_a(cosmo):
    """Option A: `tau` critical at the LOCAL mesh's lowest Dirichlet mode; `m` from `EFOLDS`."""
    k_min = onp.sqrt(3.0) * onp.pi / ((NL + 1) * DX)
    tau = float(hyperbolic.critical_damping(CS, k_min))
    deta = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))
    m = int(onp.ceil(2.0 * EFOLDS / (tau * deta)))
    return tau, deta, m


def resolve_fixed(cosmo, s_val, deta, m):
    """`BullFrogSchedule` at continuous `s` with a FIXED substep count per step (Option A)."""
    sd = SS.bullfrog_schedule_smooth(cosmo, A_INI, A_END, s_val, dtype_num=64, n_max=N_MAX)
    n = sd["n_steps"]
    return bullfrog.BullFrogSchedule(
        alpha=tuple(float(v) for v in sd["alpha"]), beta=tuple(float(v) for v in sd["beta"]),
        ddrift1=tuple(float(v) for v in sd["ddrift1"]),
        ddrift2=tuple(float(v) for v in sd["ddrift2"]),
        m_n=tuple(int(m) for _ in range(n)), deta_n=tuple(float(deta) for _ in range(n)),
        all_a=tuple(float(v) for v in sd["all_a"]), all_D=tuple(float(v) for v in sd["all_D"]))


def ghost_idx_of(origin):
    lo_x, lo_y, lo_z = (o - BUF for o in origin)
    return chunked.build_ghost_idx(lo_x, lo_x + NL, lo_y, lo_y + NL, lo_z, lo_z + NL, CO.GF,
                                   RES_GH)


def global_pieces(dL, aH):
    """Everything a chunk reads, as differentiable functions of the GLOBAL linear field:
    Zel'dovich `psi_1`, the HEFT bias weight `W`, the LOS kernel width `sigma_x` (Mpc/h), and
    the decimated ghost-channel displacement."""
    psi1 = fft_2lpt_psi1(dL, BOX)
    # `jax.checkpoint`: `s2` is QUADRATIC in the six 512^3 tidal operators, so a plain `vjp`
    # keeps all six live as residuals -- 6 GiB at RES=512 on top of their complex inputs,
    # measured as the allocation that fails. Recomputing them in the backward pass is the
    # same trade this project already makes for every BullFrog step. Invisible at the 1 Gpc
    # reference (RES=256: 0.75 GiB).
    ops = jax.checkpoint(lambda d: build_operators_jax(d, BOX, LAM))(dL)
    W = sum(TRUE_BIAS[nm] * ops[nm] for nm in OPERATOR_NAMES)
    sig = sigma_v_lagrangian(ops, **TRUE_DISP) / aH
    gp_gh = fft_2lpt_psi1(CO.fourier_truncate(dL, RES_GH), BOX)
    return psi1, W, sig, gp_gh


def _dump_live(label, top=12):
    """Per-device live-array bytes, largest first. CLAUDE.md: when a memory diagnosis is a guess,
    measure liveness directly before spending another launch on it."""
    import collections
    per_dev = collections.defaultdict(float)
    rows = []
    for a in jax.live_arrays():
        try:
            nb = a.nbytes
            d = str(list(a.devices())[0]) if hasattr(a, "devices") else "?"
        except Exception:
            continue
        per_dev[d] += nb
        rows.append((nb, tuple(a.shape), str(a.dtype), d))
    rows.sort(reverse=True)
    print(f"    [live @ {label}]", flush=True)
    for d in sorted(per_dev):
        print(f"      {d}: {per_dev[d]/1024**3:7.2f} GiB total", flush=True)
    for nb, sh, dt, d in rows[:top]:
        print(f"      {nb/1024**3:7.3f} GiB  {dt:10s} {str(sh):28s} {d}", flush=True)


def make_core(cosmo, q_loc, q_gh, sched, tau, basis, growth, with_real):
    """One chunk's core of the RSD galaxy field (and, optionally, the real-space one)."""
    n = NL ** 3
    sl = (slice(BUF, BUF + NC),) * 3

    def core(psi1_patch, W_patch, sig_patch, gp_ghost, gidx):
        x, _n, _b, _r, pi = chunked.run_chunk(
            cosmo, q_loc, psi1_patch.reshape(-1, 3), jnp.zeros((n, 3)),
            q_gh, gp_ghost.reshape(-1, 3), jnp.zeros((RES_GH ** 3, 3)),
            NL, BOX_L, DX, RES_GH, BOX, DX_GH,
            0, NL, 0, NL, 0, NL,                # ignored: `ghost_idx` carries the real bounds
            A_INI, A_END, sched.n_steps, cs=CS, shell_width=SHELL,
            chunk_size_local=CHUNK_LOCAL, chunk_size_ghost=None, n_chunks_ghost=1,
            apply_correction=CO.APPLY_CORR, correction_coeffs=CO.CORR,
            warmstart_step0=WS0, warmstart_per_step=0, use_checkpoint=True,
            schedule=sched, tau=tau, return_momentum=True, ghost_idx=gidx)
        w = W_patch.reshape(-1, 1)
        v_par = jnp.sum(pi * LOS, axis=-1, keepdims=True) * growth
        pos_s = x + v_par * LOS                 # redshift-space position, local frame
        d_s = deposit_los_fused_scan(pos_s, w, sig_patch.reshape(-1), NL, BOX_L, basis,
                                     axis=2, chunk=CHUNK_LOCAL)
        if not with_real:
            return d_s[sl]
        d_r = deposit_plain(x, w, NL, BOX_L, worder=3)
        return d_s[sl], d_r[sl]
    return core


def main():
    t_all = time.time()
    devs = jax.local_devices()
    ndev = len(devs)
    cosmo = hc.build_cosmo()
    growth = float(A_END * cosmo.Dplusda(A_END))        # RSD shift = a D'(a) (pi . n) n
    aH = A_END * 100.0 * float(cosmo.E(A_END))
    tau_A, deta, m_fix = option_a(cosmo)
    tau_0 = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOX))
    sched_path = [sched_of_iter(i) for i in range(N_ITERS)]
    uniq_s = sorted(set(s for s, _ in sched_path) | {float(N_MAX)})
    origins = CO.chunk_origins()
    print(f"=== RSD+bias chunked MAP, continuous anneal [{TAG}]: {RES}^3 / {BOX:.0f} Mpc/h, "
          f"{len(origins)} cores of {NC*DX:.0f} Mpc/h (+{BUF} buf = {BUF*DX:.1f} Mpc/h -> "
          f"NL={NL}), ghost {RES_GH}^3, {ndev} GPUs ===", flush=True)
    print(f"    Option A: tau={tau_A:.6f} (vs ghost-box {tau_0:.6f}, x{tau_A/tau_0:.3f}), "
          f"m={m_fix}/step ({EFOLDS:g} e-folds), deta={deta:.4f}; warmstart0={WS0}", flush=True)
    print(f"    schedule: s {S_START:g}->{N_MAX} over {RAMP_FRAC:.0%} of {N_ITERS} iters in "
          f"{N_STOPS} stops with k_max = {K_CAP:.4f} s/{N_MAX}; then band {K_CAP:.4f} -> "
          f"{K_TARGET:.4f} in {N_BAND_STOPS} stops.  {len(uniq_s)} distinct s.", flush=True)
    print(f"    R_L={R_L:.3f} Mpc/h, lam={LAM:.4f}, LOS kernel +-{N_CELLS} cells "
          f"({N_CELLS*DX:.1f} Mpc/h), n_bar={N_BAR:g}", flush=True)

    # ---- truth: the cached Quijote linear field at its TRUE amplitude, absolute check first
    # the truth cache key MUST carry the box: `dL_true_512.npy` already exists as the QUIJOTE
    # 1 Gpc field, and a 2 Gpc run at the same RES would silently load it. `p_target` already
    # keys on both; this makes the truth field match.
    _d = onp.load(CO.truth_path())
    _d = _d - _d.mean()
    _ptp = CO.CACHE / f"p_target_{RES}_{int(BOX)}.npy"
    _p_tgt = onp.load(_ptp) if _ptp.exists() else None
    cal.assert_linear_amplitude(_d, BOX, hc.QUIJOTE_COSMO_KWARGS["sigma8"], label="truth delta_L",
                                raise_on_fail=False, p_target_grid=_p_tgt)
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    s_true = jnp.fft.rfftn(jnp.asarray(_d))
    x_true = s2x(s_true).at[0, 0, 0].set(0.0)
    s_true = x2s(x_true)
    dof = RES ** 3
    print(f"    prior check: -2 log_prior(x_true)/N_dof = {-2*float(log_prior(x_true))/dof:.4f} "
          f"(1.00 for a draw from this prior; ~0.67 for Quijote's FD-divergence field, whose sinc deficit this draw does not have)", flush=True)
    del _d

    def x_to_dL(xx):
        return jnp.fft.irfftn(x2s(xx), s=(RES,) * 3)

    q_loc, q_gh = CO.q_local_flat(), CO.q_ghost_flat()
    gidx_of = {o: ghost_idx_of(o) for o in origins}
    scheds = {v: resolve_fixed(cosmo, v, deta, m_fix) for v in uniq_s}
    for v in uniq_s:
        sc = scheds[v]
        fr = onp.diff(onp.asarray(sc.all_D)) / (sc.all_D[-1] - sc.all_D[0])
        print(f"      s={v:5.2f}: n_steps={sc.n_steps} substeps={sc.total_substeps} "
              f"fractions={['%.3f' % f for f in fr]}", flush=True)

    # ---- the LOS kernel basis, from the TRUTH's own sigma_x population (as the success)
    dL_true = x_to_dL(x_true)
    P_t, W_t, S_t, G_t = global_pieces(dL_true, aH)
    sig_np = onp.asarray(jax.lax.stop_gradient(S_t)).ravel()
    basis = build_los_svd_basis(sig_np, DX, n_cells=N_CELLS, n_modes=5)
    print(f"    sigma_x [Mpc/h]: median {onp.median(sig_np):.3f} (= {onp.median(sig_np)/DX:.2f} "
          f"cells), p99 {onp.percentile(sig_np, 99):.3f}, max {sig_np.max():.3f}", flush=True)

    # ---- per-s compiled chunk functions: `jax.pmap` over groups of `ndev` chunks.
    # MEASURED (scratch `dispatch_overlap_test.py`, this session): round-robin `device_put` +
    # `jit` calls do NOT overlap across devices -- the interleaved transfers serialize the
    # dispatch, so 8 chunks on 4 GPUs ran one at a time (nvidia-smi: exactly one GPU busy at any
    # instant). Pure jitted calls DO overlap, and so does "stage every transfer first, then
    # dispatch". `pmap` gives that overlap by construction AND compiles ONCE per stop for all
    # devices instead of once per device.
    assert len(origins) % ndev == 0, f"{len(origins)} chunks must tile {ndev} devices"
    groups = [origins[i:i + ndev] for i in range(0, len(origins), ndev)]
    fwd_s, grad_s, pair_s = {}, {}, {}

    def compiled(s_val):
        if s_val not in fwd_s:
            # MEASURED (this run's first attempt): each stop's three pmap executables embed the
            # chunk's Lagrangian grid, ghost grid and Poisson kernels as DEVICE CONSTANTS
            # (~1 GB per stop); caching every stop's executables leaked until device 0 refused
            # a 67 MB constant at the 13th stop. The schedule is monotonic in `s`, so nothing
            # older than the current stop is ever needed again: evict it.
            fwd_s.clear(); grad_s.clear(); pair_s.clear()
            jax.clear_caches()
            gc.collect()
            sc = scheds[s_val]
            c1 = make_core(cosmo, q_loc, q_gh, sc, tau_A, basis, growth, with_real=False)
            c2 = make_core(cosmo, q_loc, q_gh, sc, tau_A, basis, growth, with_real=True)
            fwd_s[s_val] = jax.pmap(c1)
            grad_s[s_val] = jax.pmap(jax.grad(
                lambda p, w, sg, g, gi, ct: jnp.sum(c1(p, w, sg, g, gi) * ct),
                argnums=(0, 1, 2, 3)))
            pair_s[s_val] = jax.pmap(c2)
        return fwd_s[s_val], grad_s[s_val], pair_s[s_val]

    def stacked(P, W, S, group, extra=None):
        # pmap needs PmapSharding-ed inputs (a committed device-0 array is rejected), so shard
        # each per-chunk stack explicitly, chunk j -> device j, and replicate the shared ghost
        # displacement. Its gradient then comes back with a leading device axis to sum over.
        put = lambda xs: jax.device_put_sharded([jnp.asarray(v) for v in xs], devs)
        Ps = put([CO.extract(P, o) for o in group])
        Ws = put([CO.extract(W, o) for o in group])
        Ss = put([CO.extract(S, o) for o in group])
        gi = tuple(put([gidx_of[o][j] for o in group]) for j in range(9))
        if extra is None:
            return Ps, Ws, Ss, gi
        cts = put([jax.lax.dynamic_slice(extra, (o[0], o[1], o[2]), (NC, NC, NC))
                   for o in group])
        return Ps, Ws, Ss, gi, cts

    def dispatch(fn, P, W, S, G, extra=None):
        """All chunks through `fn`, `ndev` at a time under pmap; returns [(origin, result)]."""
        # A GENERATOR, not a list. Building the full list kept EVERY chunk's outputs alive at
        # once, and each chunk's ghost-gradient `dG` is full ghost-mesh sized (RES_GH^3 x 3 x f64
        # = 50 MB) no matter how small its core is. Measured: 64 chunks x ~284 MB = 18.8 GiB --
        # which is exactly the device-0 memory that `jax.live_arrays()` could not account for, and
        # it got WORSE with more chunks (512 x ~111 MB = 57 GB), which is why shrinking the cores
        # did not help. Yielding per chunk lets each group's outputs be consumed and freed before
        # the next group is dispatched. At the 1 Gpc reference this was 8 x 284 MB = 2.3 GiB and
        # never mattered.
        Gr = jax.device_put_replicated(G, devs)
        for group in groups:
            if extra is None:
                Ps, Ws, Ss, gi = stacked(P, W, S, group)
                out = fn(Ps, Ws, Ss, Gr, gi)
            else:
                Ps, Ws, Ss, gi, cts = stacked(P, W, S, group, extra)
                out = fn(Ps, Ws, Ss, Gr, gi, cts)
            for j, o in enumerate(group):
                yield o, jax.tree_util.tree_map(lambda a: a[j], out)
            del out, Ps, Ws, Ss, gi

    def assemble(fn, P, W, S, G):
        # streams `dispatch` (now a generator) so no chunk's output outlives its own group
        Ms = None
        for o, r in dispatch(fn, P, W, S, G):
            rs = r if isinstance(r, tuple) else (r,)
            if Ms is None:
                Ms = [jnp.zeros((RES,) * 3) for _ in rs]
                was_tuple = isinstance(r, tuple)
            for j, rj in enumerate(rs):
                Ms[j] = jax.lax.dynamic_update_slice(Ms[j], jax.device_put(rj, devs[0]),
                                                     (o[0], o[1], o[2]))
        return tuple(Ms) if was_tuple else Ms[0]

    # ---- mock: the SAME forward at s = N_MAX (data is a stationary point of the noiseless loss)
    t0 = time.time()
    _, _, pair_max = compiled(float(N_MAX))
    d_clean, d_clean_real = assemble(pair_max, P_t, W_t, S_t, G_t)
    d_clean.block_until_ready()
    var_d = float(jnp.var(d_clean))
    noise_var = 1.0 / (N_BAR * DX ** 3)
    d_target = d_clean + jnp.asarray(onp.random.default_rng(12345).normal(
        scale=onp.sqrt(noise_var), size=d_clean.shape))
    print(f"    mock: {time.time()-t0:.1f}s | var(delta_g^s)={var_d:.4e} | noise_var={noise_var:.4e}"
          f" (rms noise/signal = {onp.sqrt(noise_var/var_d):.2f}) | mean={float(d_clean.mean()):.4f}",
          flush=True)
    m_real = onp.asarray(d_clean_real)
    print(f"    real-space galaxy field: std={m_real.std():.4f} skew="
          f"{float(((m_real-m_real.mean())**3).mean()/m_real.std()**3):.2f} max={m_real.max():.2f}",
          flush=True)
    cal.assert_evolved_is_nonlinear(m_real / max(m_real.mean(), 1e-30) - 1.0,
                                    label="real-space galaxy field (bias-weighted)",
                                    raise_on_fail=False, p_target_grid=_p_tgt, boxsize=BOX)

    # The TRUTH's global pieces exist only to build `d_target`; holding them for the whole run
    # costs `psi1` (RES^3 x 3 x f64) plus two RES^3 fields -- 5.0 GiB at RES=512, invisible at the
    # 1 Gpc reference's RES=256 (0.6 GiB). Measured with a `jax.live_arrays()` dump: device 0 was
    # carrying 19.0 GiB before the first gradient, and `build_operators_jax`'s own VJP residuals
    # then could not get 1 GiB. Free them explicitly -- Python's refcount will not, because they
    # stay bound in this frame for the whole of `main`.
    # Free ONLY the truth's global pieces: they are used once, at the `assemble` above, to
    # build the mock. `d_clean` is kept for the stationarity gate (noiseless data) and
    # `d_clean_real` for the renderers' `truth_real` frame -- both are single RES^3 fields,
    # while these four are `psi1` (RES^3 x 3) plus two more, i.e. the 9 GiB that mattered.
    del P_t, W_t, S_t, G_t
    gc.collect()

    # ---- likelihood on the assembled field, band-limited in Fourier space (the success's form)
    kmag = CO.kmag_of(RES, BOX)
    w_H = hermitian_weight((RES, RES, RES // 2 + 1))
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    D_data = jnp.fft.rfftn(d_target)

    def band_for(km):
        return jnp.asarray((smoothstep_taper(kmag, km, TAPER_W) ** 2) * w_H)

    # the band enters as an ARGUMENT, not a closure constant: one executable for every k_max
    # (a per-band jit embeds a 67 MB device constant each time and never releases it).
    def _negll(M, Wl, Dd):
        rk = jnp.fft.rfftn(M) - Dd
        return 0.5 * norm_ll * jnp.sum(Wl * jnp.abs(rk) ** 2)
    negll_j = jax.jit(_negll)
    dnegll_j = jax.jit(jax.grad(_negll, argnums=0))
    dprior_j = jax.jit(jax.grad(lambda z: -log_prior(z)))
    negll_cache = {}

    def objective(s_val, km):
        """`(f, vg)`: value and (value, JAX-convention gradient wrt x_hat) for one `(s, k_max)`."""
        if km not in negll_cache:
            negll_cache.clear()
            negll_cache[km] = band_for(km)
        Wl_km = negll_cache[km]
        negll = lambda M: negll_j(M, Wl_km, D_data)
        dnegll = lambda M: dnegll_j(M, Wl_km, D_data)
        fwd1, grad1, _ = compiled(s_val)

        def f(xx):
            M = assemble(fwd1, *global_pieces(x_to_dL(xx), aH))
            return -float(log_prior(xx)) + float(negll(M))

        def vg(xx):
            if int(os.environ.get("CR_MEMDUMP", "0")):
                _dump_live("entering vg")
            dL, vjp_x = jax.vjp(x_to_dL, xx)
            (P, W, S, G), vjp_pieces = jax.vjp(lambda d: global_pieces(d, aH), dL)
            # Move the three big global fields to the HOST. They exist only to be CUT into
            # per-chunk patches (`stacked` -> `CO.extract` -> `device_put_sharded`), so nothing
            # needs them resident on the device that also runs a chunk replica. Measured at
            # RES=512: `P` is 3.0 GiB and `W`/`S` 1.0 GiB each, against a chunk gradient of
            # 9.83 GiB that has to fit beside them. `G` (ghost, 50 MB) stays on device.
            P = onp.asarray(P); W = onp.asarray(W); S = onp.asarray(S)
            M = assemble(fwd1, P, W, S, G)
            val = -float(log_prior(xx)) + float(negll(M))
            cot = dnegll(M)
            # Accumulate the per-chunk cotangents on the HOST, not on device 0.
            #
            # Measured (`jax.live_arrays()` at this exact point, RES=512): device 0 already holds
            # 29.19 GiB here, of which these four accumulators are 5.0 GiB (`Pb` alone is
            # RES^3 x 3 x f64 = 3.0 GiB), and the chunk gradient then needs a further 9.83 GiB --
            # 39 GiB against a 37.7 GiB pool. At the 1 Gpc reference's RES=256 the same four are
            # 0.63 GiB and nothing about this mattered.
            #
            # Numerically identical: this is a sum of disjoint-per-chunk contributions plus
            # overlapping buffer regions, and float64 addition is order-independent enough that
            # the buffer overlaps sum the same way they did on device (they are summed, as they
            # must be, in exactly the same order -- chunk order is unchanged).
            Pb = onp.zeros(P.shape); Wb = onp.zeros(W.shape)
            Sb = onp.zeros(S.shape); Gb = onp.zeros(G.shape)
            if int(os.environ.get("CR_MEMDUMP", "0")):
                _dump_live("before grad dispatch")
            for o, (gp, gw, gs, gg) in dispatch(grad1, P, W, S, G, extra=cot):
                ii, jj, kk = CO.patch_index(o)
                I, J, K = onp.meshgrid(ii, jj, kk, indexing="ij")
                onp.add.at(Pb, (I, J, K), onp.asarray(gp))
                onp.add.at(Wb, (I, J, K), onp.asarray(gw))
                onp.add.at(Sb, (I, J, K), onp.asarray(gs))
                Gb += onp.asarray(gg)
            del cot
            g_dL = vjp_pieces((jnp.asarray(Pb), jnp.asarray(Wb),
                               jnp.asarray(Sb), jnp.asarray(Gb)))[0]
            del Pb, Wb, Sb, Gb
            g_lik = vjp_x(g_dL)[0]
            g_pri = dprior_j(xx)
            return val, g_lik + g_pri
        return f, vg

    def grad_loglik_only(s_val, km):
        """The likelihood's own JAX-convention gradient (for the Fisher probe)."""
        _, vg = objective(s_val, km)

        def gl(xx):
            val, g = vg(xx)
            return -(g - dprior_j(xx))
        return gl

    # ---- gradient check (smoke): directional derivative vs finite difference
    # COLD START: a draw from the prior, never the truth. `CR_SEED_START` selects WHICH draw,
    # so an independent chain can be run from a different initial guess and the two compared
    # -- same mock, same schedule, same optimiser, different starting point. Default 7 keeps
    # the archived prod256 run reproducible bit-for-bit.
    x = s2x(draw(onp.random.default_rng(SEED_START))).at[0, 0, 0].set(0.0)
    if CHECK_GRAD:
        f_c, vg_c = objective(float(N_MAX), K_CAP)
        v = s2x(draw(onp.random.default_rng(99))).at[0, 0, 0].set(0.0) * 1e-3
        f0, g0 = vg_c(x)
        G0 = jnp.conj(g0)
        an = _ip(G0, v)
        fp, fm = f_c(x + v), f_c(x - v)
        fd = (fp - fm) / 2.0
        print(f"    GRAD CHECK: analytic {an:.6e}  finite-diff {fd:.6e}  rel {abs(an-fd)/max(abs(fd),1e-30):.2e}",
              flush=True)
        # the mock must be a stationary point of the NOISELESS loss: gradient at the truth with
        # the clean data substituted
        Dsave = D_data
        D_data = jnp.fft.rfftn(d_clean)
        negll_cache.clear()
        f_t, vg_t = objective(float(N_MAX), K_CAP)
        ft, gt = vg_t(x_true)
        gl = gt - dprior_j(x_true)
        print(f"    STATIONARITY: |grad_lik(x_true)| = {float(jnp.linalg.norm(gl)):.3e} vs "
              f"|grad_prior(x_true)| = {float(jnp.linalg.norm(x_true)):.3e}", flush=True)
        D_data = Dsave
        negll_cache.clear()

    # ---- the preconditioner: shell-wise likelihood Fisher at the FINAL model and CAPPED band
    k_edges = onp.array([2 * onp.pi / BOX * 0.999, 0.025, 0.058, 0.133, 0.305, 0.701,
                         K_CORNER * 1.001])
    k_edges = k_edges[k_edges <= K_CORNER * 1.001]
    if k_edges[-1] < K_CORNER:
        k_edges = onp.append(k_edges, K_CORNER * 1.001)
    t0 = time.time()
    gl_fin = grad_loglik_only(float(N_MAX), K_CAP)
    prng = onp.random.default_rng(42)
    centers, vals = [], []
    eps_fd = 1e-2
    for i in range(len(k_edges) - 1):
        lo, hi = k_edges[i], k_edges[i + 1]
        mask = (kmag >= lo) & (kmag < hi)
        nn = int(mask.sum())
        if nn == 0:
            continue
        v_np = onp.zeros(kmag.shape)
        v_np[mask] = prng.choice([-1.0, 1.0], size=nn) / onp.sqrt(nn)
        v = jnp.asarray(v_np, dtype=jnp.float64)
        gp = gl_fin(x_true + eps_fd * v)
        gm = gl_fin(x_true - eps_fd * v)
        F = -float(jnp.sum(v * jnp.real(gp - gm))) / (2 * eps_fd)
        centers.append(float(onp.sqrt(lo * hi)))
        vals.append(max(F, 0.0))
        print(f"    [mass] shell k=[{lo:.4f},{hi:.4f}) n={nn:7d}  F={F:12.4e}", flush=True)
    mass = build_mass_hat(onp.asarray(centers), onp.asarray(vals), RES, BOX)
    print(f"    mass matrix built in {time.time()-t0:.0f}s", flush=True)

    # ---- k-binned diagnostics (shell-aggregate FIRST, then ratio)
    k_corner_max = onp.sqrt(3.0) * K_CORNER
    kb_edges = onp.geomspace(2 * onp.pi / BOX * 0.999, k_corner_max * 1.001, 23)
    kb_idx = onp.digitize(kmag.ravel(), kb_edges) - 1
    kb_ok = (kb_idx >= 0) & (kb_idx < len(kb_edges) - 1)
    kb_w = (w_H.ravel())[kb_ok]
    kb_i = kb_idx[kb_ok]
    kb_n = onp.bincount(kb_i, weights=kb_w, minlength=len(kb_edges) - 1)
    kb_cen = onp.sqrt(kb_edges[:-1] * kb_edges[1:])
    D_truth = onp.fft.rfftn(onp.asarray(d_clean)).ravel()[kb_ok]
    S_truth = onp.asarray(s_true).ravel()[kb_ok]

    def _ratios(a_hat, b_hat):
        pa = onp.bincount(kb_i, weights=kb_w * onp.abs(a_hat) ** 2, minlength=len(kb_edges) - 1)
        pb = onp.bincount(kb_i, weights=kb_w * onp.abs(b_hat) ** 2, minlength=len(kb_edges) - 1)
        xr = onp.bincount(kb_i, weights=kb_w * onp.real(a_hat * onp.conj(b_hat)),
                          minlength=len(kb_edges) - 1)
        good = (kb_n > 0) & (pa > 0) & (pb > 0)
        pr = onp.where(good, pa / onp.where(pb > 0, pb, 1.0), onp.nan)
        rr = onp.where(good, xr / onp.sqrt(onp.where(good, pa * pb, 1.0)), onp.nan)
        return pr, rr

    zc, yc = RES // 2, RES // 2
    frames, frames_real, frames_los, frames_real_los, meta, hist = [], [], [], [], [], []

    def snap(it, xx, s_val, km, nlp):
        _, _, pair = compiled(s_val)
        f3s, f3r = assemble(pair, *global_pieces(x_to_dL(xx), aH))
        fit3, f3r_np = onp.asarray(f3s), onp.asarray(f3r)
        s_hat = x2s(xx)
        tbl = rAcosdphi_by_kshell(s_hat, s_true, kmag, k_edges)
        pr_l, r_l = _ratios(onp.fft.rfftn(fit3).ravel()[kb_ok], D_truth)
        pr_i, r_i = _ratios(onp.asarray(s_hat).ravel()[kb_ok], S_truth)
        frames.append(fit3[:, :, zc].astype(onp.float32))
        frames_real.append(f3r_np[:, :, zc].astype(onp.float32))
        frames_los.append(fit3[:, yc, :].astype(onp.float32))
        frames_real_los.append(f3r_np[:, yc, :].astype(onp.float32))
        meta.append({"it": int(it), "s": float(s_val), "n_g": RES, "k_max": float(km),
                     "n_s": float(s_val), "nlp": float(nlp),
                     "cos": [(0.0 if not onp.isfinite(t[5]) else float(t[5])) for t in tbl],
                     "r_shell": [(0.0 if not onp.isfinite(t[3]) else float(t[3])) for t in tbl],
                     "A_shell": [(0.0 if not onp.isfinite(t[4]) else float(t[4])) for t in tbl],
                     "med": med_abs_dphi(s_hat, s_true, kmag, k_edges),
                     "pk_late": [None if not onp.isfinite(v) else float(v) for v in pr_l],
                     "r_late": [None if not onp.isfinite(v) else float(v) for v in r_l],
                     "pk_ini": [None if not onp.isfinite(v) else float(v) for v in pr_i],
                     "r_ini": [None if not onp.isfinite(v) else float(v) for v in r_i]})
        onp.save(OUT / f"dL3d_{max(it, 0):03d}.npy", onp.asarray(x_to_dL(xx)).astype(onp.float32))
        rows = " ".join(f"{t[5]:+.3f}" for t in tbl)
        print(f"      snap it={it:4d} s={s_val:.3f} k_max={km:.4f} cos(dphi) by shell: {rows}",
              flush=True)

    # ---- continuation L-BFGS (the success's loop, verbatim in structure)
    it_start = 0
    if RESUME_IT >= 0:
        # Continue a crashed run: earlier per-iteration history from its own `history.json`,
        # earlier movie frames REBUILT from the saved 3D snapshots (one forward each), and the
        # optimizer restarted (fresh L-BFGS history, objective re-anchored) from the whitened
        # transform of `dL3d_{RESUME_IT}.npy`. float32 storage costs ~1e-7 relative in `x`.
        prev = json.loads((OUT / "history.json").read_text())["history"]
        hist.extend(h for h in prev if h["it"] < RESUME_IT)
        for pth in sorted(OUT.glob("dL3d_*.npy")):
            it_p = int(pth.stem.split("_")[1])
            if it_p >= RESUME_IT or it_p % STRIDE != 0:
                continue
            s_p, km_p = sched_of_iter(it_p)
            x_p = s2x(jnp.fft.rfftn(jnp.asarray(onp.load(pth).astype(onp.float64)))).at[
                0, 0, 0].set(0.0)
            nlp_p = next((h["loss"] for h in prev if h["it"] == it_p), float("nan"))
            snap(it_p, x_p, s_p, km_p, nlp_p)
        x = s2x(jnp.fft.rfftn(jnp.asarray(onp.load(
            OUT / f"dL3d_{RESUME_IT:03d}.npy").astype(onp.float64)))).at[0, 0, 0].set(0.0)
        it_start = RESUME_IT
        print(f"    RESUMED at it={RESUME_IT} from dL3d_{RESUME_IT:03d}.npy "
              f"({len(hist)} history entries, {len(frames)} frames rebuilt)", flush=True)
    s_cur, km_cur = sched_of_iter(it_start)
    f_i, vg_i = objective(s_cur, km_cur)
    t0 = time.time()
    f_cur, g_raw = vg_i(x)
    G = jnp.conj(g_raw)
    print(f"    first value+grad: {time.time()-t0:.0f}s (includes compile)", flush=True)
    s_hist, y_hist, rho_hist = [], [], []
    lr0, t_run, n_compiles, n_feval, n_geval = 1.0, time.time(), 1, 1, 1
    if it_start == 0:
        snap(-1, x, s_cur, km_cur, f_cur)
    onp.save(OUT / "dL_true.npy", onp.asarray(dL_true).astype(onp.float32))
    print(f"  start: s={s_cur:.4f} k_max={km_cur:.4f} loss={f_cur:.6e}", flush=True)
    for it in range(it_start, N_ITERS):
        t_it = time.time()
        s_new, km_new = sched_of_iter(it)
        if (s_new != s_cur) or (km_new != km_cur):
            s_cur, km_cur = s_new, km_new
            n_compiles += int(s_new not in fwd_s)
            f_i, vg_i = objective(s_cur, km_cur)
            f_cur, g_raw = vg_i(x)              # re-anchor: a different objective now
            G = jnp.conj(g_raw)
            n_geval += 1
        q = G
        alphas = []
        for s_v, y_v, r_v in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_i = r_v * _ip(s_v, q); q = q - a_i * y_v; alphas.append(a_i)
        z = q / mass
        if y_hist:
            den = _ip(y_hist[-1], y_hist[-1] / mass)
            gam = _ip(s_hist[-1], y_hist[-1]) / den if den > 0 else 1.0
            if gam > 0:
                z = z * gam
        for (s_v, y_v, r_v), a_i in zip(zip(s_hist, y_hist, rho_hist), reversed(alphas)):
            b_i = r_v * _ip(y_v, z); z = z + s_v * (a_i - b_i)
        slope = -_ip(G, z)
        if slope >= 0:
            s_hist, y_hist, rho_hist = [], [], []
            z = G / mass; slope = -_ip(G, z)
        n_before = n_feval
        x_new, f_new, lr_used = backtracking_step(f_i, x, f_cur, z, slope, lr0)
        n_feval += 1 + int(onp.round(-onp.log2(max(lr_used, 2 ** -12)))) if lr_used > 0 else 12
        if lr_used == 0.0:
            print(f"  it={it:4d}  line search failed at s={s_cur:.4f}; resetting history",
                  flush=True)
            s_hist, y_hist, rho_hist = [], [], []
            hist.append(dict(it=it, s=float(s_cur), k_max=float(km_cur), loss=float(f_cur),
                             lr=0.0, wall=time.time() - t_it))
            continue
        f_new2, g_new_raw = vg_i(x_new)
        n_geval += 1
        G_new = jnp.conj(g_new_raw)
        sv, yv = x_new - x, G_new - G
        sy = _ip(sv, yv)
        if sy > 1e-12 * onp.sqrt(max(_ip(sv, sv) * _ip(yv, yv), 1e-300)):
            s_hist.append(sv); y_hist.append(yv); rho_hist.append(1.0 / sy)
            if len(s_hist) > M_HIST:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
        x, f_cur, G, lr0 = x_new, f_new, G_new, 1.0
        tbl = rAcosdphi_by_kshell(x2s(x), s_true, kmag, k_edges)
        rm, rw, rmin = summarize_r(tbl)
        hist.append(dict(it=it, s=float(s_cur), k_max=float(km_cur), loss=float(f_cur),
                         lr=float(lr_used), r_mean=rm, r_min=rmin,
                         cos=[float(t[5]) if onp.isfinite(t[5]) else 0.0 for t in tbl],
                         A=[float(t[4]) if onp.isfinite(t[4]) else 0.0 for t in tbl],
                         wall=time.time() - t_it))
        if it % STRIDE == 0:
            snap(it, x, s_cur, km_cur, f_cur)
        print(f"  it={it:4d}  s={s_cur:6.4f} k_max={km_cur:.4f} loss={f_cur:12.6e} "
              f"r[unw]={rm:.4f} r[worst]={rmin:.4f} lr={lr_used:.2e} |hist|={len(s_hist)} "
              f"A[shells]={' '.join('%.2f' % t[4] for t in tbl)} ({time.time()-t_it:.0f}s, "
              f"total {time.time()-t_run:.0f}s)", flush=True)
        with open(OUT / "history.json", "w") as fh:
            json.dump(dict(tag=TAG, res=RES, buf=BUF, n_max=N_MAX, n_iters=N_ITERS,
                           n_stops=N_STOPS, ramp=RAMP_FRAC, k_cap=K_CAP, k_target=K_TARGET,
                           efolds=EFOLDS, tau=tau_A, m=m_fix, n_bar=N_BAR, noise_var=noise_var,
                           k_edges=[float(v) for v in k_edges],
                           s_path=sched_path, history=hist), fh, indent=1)
    snap(N_ITERS - 1, x, s_cur, km_cur, f_cur) if (N_ITERS - 1) % STRIDE != 0 else None

    wall = time.time() - t_run
    print(f"\n... {len(frames)} frames, {n_compiles} distinct s, {n_feval} forwards, "
          f"{n_geval} gradients, {wall:.0f}s", flush=True)
    onp.savez_compressed(
        OUT / "frames.npz",
        truth=onp.asarray(d_clean)[:, :, zc].astype(onp.float32),
        data=onp.asarray(d_target)[:, :, zc].astype(onp.float32),
        x_final=onp.asarray(x),
        truth_real=onp.asarray(d_clean_real)[:, :, zc].astype(onp.float32),
        truth_los=onp.asarray(d_clean)[:, yc, :].astype(onp.float32),
        truth_real_los=onp.asarray(d_clean_real)[:, yc, :].astype(onp.float32),
        **{f"f{i}": a for i, a in enumerate(frames)},
        **{f"g{i}": a for i, a in enumerate(frames_real)},
        **{f"h{i}": a for i, a in enumerate(frames_los)},
        **{f"j{i}": a for i, a in enumerate(frames_real_los)})
    (OUT / "meta.json").write_text(json.dumps(
        {"res": RES, "boxsize": BOX, "dx": DX, "z": 0.0, "n_bar": N_BAR, "noise_var": noise_var,
         "var_d": var_d, "noise_frac": noise_var / var_d, "R_L": R_L, "lam": LAM,
         "n_q": f"svd5/{N_CELLS}", "n_s_final": N_MAX, "n_stops": N_STOPS,
         "ramp_frac": RAMP_FRAC, "taper_width": TAPER_W, "k_max": K_CAP, "k_target": K_TARGET,
         "n_compiles": n_compiles, "mode": MODE, "reset_hist": False, "n_stops_req": N_STOPS,
         "sigma_v_kms": TRUE_DISP["sigma0_kms"], "sigma_x_med_cells": float(onp.median(sig_np) / DX),
         "wall_s": wall, "k_edges": [float(v) for v in k_edges],
         "kb_cen": [float(v) for v in kb_cen], "k_corner": float(K_CORNER),
         "chunks": len(origins), "core_mpc": NC * DX, "buffer_mpc": BUF * DX,
         "option_a": {"tau": tau_A, "tau_ghost_box": tau_0, "m_per_step": m_fix,
                      "efolds": EFOLDS},
         "rungs": [{"n_s": N_MAX, "n_g": RES, "k_max": K_CAP, "iters": N_ITERS,
                    "taper_width": TAPER_W}], "meta": meta}, indent=1))
    onp.save(OUT / "dL_final.npy", onp.asarray(x_to_dL(x)).astype(onp.float32))
    print(f"saved {OUT}  total {time.time()-t_all:.0f}s\nDONE", flush=True)


if __name__ == "__main__":
    main()
