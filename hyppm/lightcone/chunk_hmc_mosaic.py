"""HMC with the multiscale likelihood through the CHUNKED split-gravity forward model: a 2 x 2 x 1
mosaic of cubic chunks, one per GPU (jax.pmap), at dx = 1.953 Mpc/h (the collapse tracer's
calibration). The code path is the 1 Gpc/h one; the chunk size C is a parameter.

Model (global = the mosaic, NX x NY x NZ = 2C x 2C x C cells, periodic):
  eps (real white noise, unit variance per cell)
    -> global FFT 2LPT ICs (delta_L, psi_1, psi_2_ex; non-cubic, aliased S2 as fft_ic(dealias=False))
    -> long range from the analytic 2LPT field (GRAVITY_SPLIT_RESULTS: -0.15% P at k <= 0.1, and no
       per-step global coupling): per step n, deposit q + D_n psi_1 + E_n psi_2 globally, G_sigma,
       restrict, L0 multigrid (4th order), prolong, 4th-order gradient -> F_L,n on the global grid
    -> per chunk (pmap over the 4 GPUs), on a CUBIC local grid of (C + 2B)^3 cells (x, y buffers
       from the neighbours, z buffer from the chunk's own periodic images -- exact, the mosaic's z
       period IS C): every local cell is a particle; BullFrog N_P steps with A = gather(F_L,n window +
       short-range Gaussian-sum force of the LOCAL density); reversible adjoint.
    -> collapse-tracer galaxies (10 levels, plane-parallel RSD along z, per-level FoG) deposited
       from the chunk's CORE-OWNED particles only (Lagrangian ownership), overlap-added into the
       global grid with periodic wrap (the lightcone margin-assembly rule).
  U(eps) = |eps|^2 / 2 + (1/2 N sigma^2) sum_k W(k) |g_hat - d_hat|^2, W = the multiscale taper
  sum_l w_l |W_l(k)|^2 (Doeser+24, A-avg, Table D1 rows by ACCEPTED samples, N-scaled).
  Mass M(k) = 1 + W(k) F(k) on the unitary rfft of eps (F: the collapse runs' shell Fisher).

    python chunk_hmc_mosaic.py check C B          (gradient vs finite difference, all 4 GPUs)
    python chunk_hmc_mosaic.py run C B N_ITER L EPS N_SCALE TAG
"""
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
# persistent compilation cache: every relaunch after the first (resumes, the overnight job) skips XLA
from hyppm import _data  # noqa: E402
jax.config.update("jax_compilation_cache_dir", str(_data.scratch() / "jax_compile_cache"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 2.0)
pass  # (sys.path self-insert removed on promotion into hyppm, 2026-10-01)
pass  # (sys.path self-insert removed on promotion into hyppm, 2026-10-01)
from hyppm import driver, forcesplit  # noqa: E402
from hyppm.ic import gauss_fit as gf, sepconv as sc  # noqa: E402
from hyppm.paint_gather import scatter_multi_scan, gather_multi  # noqa: E402
from hyppm.gravity.split import long_range as lr, short_range_gsum as sg  # noqa: E402
from hyppm.inference import heft_common as hc  # noqa: E402
from hyppm.tracer import halo_surrogate as hs  # noqa: E402
from hyppm.tracer import hs_collapse_anneal as A  # noqa: E402
from hyppm.tracer import hs_multiscale_lik as MSL  # noqa: E402
from jax.scipy.special import log_ndtr  # noqa: E402

DX = 1000.0 / 512
# CH_DX (2026-10-22, REALISTIC_HALO_MODEL 7.46): the grid spacing in Mpc/h, for resolution tests only (default unchanged; the
# FFT-free IC fits are cached for 1000/512 and assert it, so a different DX needs LH_IC=fft)
DX = float(ENV.get("CH_DX", DX))
# CH_GHOST (2026-10-22): the OPEN tile's ghost layer in cells (0 = the periodic local box, bit-identical to before). G > 0: the
# evolved C + 2B window sits inside an open (L + 2G)^3 mesh whose outer G cells hold lattice points on their 2LPT trajectories
# (sCOLA's "LPT buffer"); a multiple of 4 (the coarse offsets). Pinned per run by lightcone_hmc_mosaic.pin_run.
GHOST = int(ENV.get("CH_GHOST", 0))
N_P, A_INI, A_END = 8, 0.1, 1.0
# CH_A_INI: the N-body start (2LPT initial state). DEFAULT a = 0.1 (z = 9) since 2026-10-15 (was 0.01): the late start beat
# the z = 99-127 / 16-step production in every band vs Quijote and Abacus at 3-6x less dynamics (GRAVITY_SPLIT_RESULTS
# "Late 2LPT start and step schedules"). Runs started before are pinned to their own dynamics (pin_dynamics).
A_INI = float(ENV.get("CH_A_INI", A_INI))
LEGACY_DYN = dict(pm_order=3, a_ini=0.01, n_p=16)       # what an unstamped run with saved state was made with
# CH_SCHED (2026-10-15): the BullFrog step boundaries. "" (default): uniform in D from A_INI to A_END (unchanged).
# "lc:k1:k2:a_c": k1 steps uniform in D from A_INI to a_c (plain evolution, no lightcone crossings), then k2 uniform in D
# from a_c to A_END (where the lightcone crossings happen); k1 + k2 must equal the step count.
SCHED = ENV.get("CH_SCHED", "")


def schedule(cosmo, n_steps):
    """the BullFrog schedule every chunk model uses: uniform in D, or CH_SCHED's two uniform-in-D segments."""
    if not SCHED:
        return driver.bullfrog_schedule(cosmo, A_INI, A_END, n_steps)
    if SCHED.startswith("pow:"):
        # CH_SCHED=pow:p (2026-11-21, P3M sec 14.7): step boundaries uniform in D^p (p = 1: uniform in D, the default; p < 1 denser early;
        # p = 0: uniform in log D; p > 1 denser late), every step its own exact BullFrog segment (bullfrog_schedule_segments)
        pw = float(SCHED.split(":")[1])
        a_tab = onp.geomspace(A_INI, A_END, 4000)
        D_tab = onp.asarray([float(cosmo.Dplus(a_)) for a_ in a_tab])
        u0, u1 = (onp.log(D_tab[0]), onp.log(D_tab[-1])) if pw == 0 else (D_tab[0] ** pw, D_tab[-1] ** pw)
        u = onp.linspace(u0, u1, n_steps + 1)
        Dk = onp.exp(u) if pw == 0 else u ** (1.0 / pw)
        ak = onp.interp(Dk, D_tab, a_tab)
        ak[0], ak[-1] = A_INI, A_END
        return driver.bullfrog_schedule_segments(cosmo, [(float(ak[i]), float(ak[i + 1]), 1) for i in range(n_steps)])
    kind, k1, k2, a_c = SCHED.split(":")
    assert kind == "lc" and int(k1) + int(k2) == n_steps, (SCHED, n_steps)
    return driver.bullfrog_schedule_segments(cosmo, [(A_INI, float(a_c), int(k1)), (float(a_c), A_END, int(k2))])
# Line-of-sight axis for RSD and FoG. 1 = y (default since 2026-09-24): an in-plane, two-chunk axis, so
# the movie's x-y slab has the LOS vertical at the mosaic's full width. 2 = z, the single-chunk
# periodic-image axis (the original choice; its slab is only C deep).
LOS_AX = int(ENV.get("CH_LOS", 1))
assert LOS_AX in (1, 2), LOS_AX
LEVELS = list(A.resolved_levels(DX))       # the collapse levels this spacing resolves (4 .. 13 at 1000 / 512; hs_collapse_anneal.collapse_config)
DT = jnp.float32
N_BAR = 3.0e-4
PM_ORDER = int(ENV.get("CH_PM_ORDER", 2))     # N-body deposit/gather: 2 = CIC (production since 2026-10-08), 3 = TSC
RUNS = _data.scratch() / "hyppm_runs"


def pin_dynamics(stamp, legacy, n_p_new, write=True):
    """Pin a run to ONE set of N-body dynamics for its whole life: mass assignment (CIC since 2026-10-08), start a_ini and
    BullFrog step count (a = 0.1 / 12 steps since 2026-10-15). `stamp`: the run's pm_order.json; `legacy`: the run already
    has saved state (chain, setup cache, Fishers). A stamped run keeps its stamp (fields missing from an older stamp take the
    LEGACY values); an unstamped legacy run keeps LEGACY_DYN; a new run takes the current settings (CH_PM_ORDER, CH_A_INI,
    n_p_new). A CH_PM_ORDER explicitly contradicting a stamped / legacy run is refused (use a new tag); the start and the
    step count follow the stamp silently (launchers export a step count; the stamp wins). Sets PM_ORDER, A_INI and N_P --
    read at trace / build time, so call it BEFORE building; the lightcone modules' own step counts are synced by
    lightcone_hmc_mosaic.pin_run. Returns the pinned dict."""
    global PM_ORDER, A_INI, N_P
    stamp, env = Path(stamp), ENV.get("CH_PM_ORDER")
    if stamp.exists():
        d = dict(LEGACY_DYN, **json.load(open(stamp)))
        why = "stamped in this run"
    elif legacy:
        d, why = dict(LEGACY_DYN), "existing run started before the 2026-10-08/15 switches (no stamp) -> legacy dynamics"
    else:
        d, why = dict(pm_order=PM_ORDER, a_ini=A_INI, n_p=int(n_p_new)), "new run"
    if env is not None and int(env) != int(d["pm_order"]) and why != "new run":
        raise SystemExit(f"CH_PM_ORDER={env} but {stamp.parent} was made with order {d['pm_order']} ({why}); use a new tag")
    PM_ORDER, A_INI, N_P = int(d["pm_order"]), float(d["a_ini"]), int(d["n_p"])
    cur = json.load(open(stamp)) if stamp.exists() else {}
    if write and not {"pm_order", "a_ini", "n_p", "why"} <= set(cur):       # keeps other pinned fields (lr: lightcone_hmc_mosaic.pin_run)
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(json.dumps(dict(cur, pm_order=PM_ORDER, a_ini=A_INI, n_p=N_P, why=why)))
    print(f"[pm] dynamics: {'CIC' if PM_ORDER == 2 else 'TSC'} (order {PM_ORDER}), 2LPT start a = {A_INI:g}, {N_P} BullFrog "
          f"steps -- {why}", flush=True)
    return d


def pin_pm_order(stamp, legacy, write=True):
    """(kept for old callers) pin_dynamics with the current step count; returns the mass-assignment order."""
    return int(pin_dynamics(stamp, legacy, N_P, write)["pm_order"])


def kgrid(shape, d):
    ks = [2 * onp.pi * onp.fft.fftfreq(n, d=d) for n in shape[:-1]] + [2 * onp.pi * onp.fft.rfftfreq(shape[-1], d=d)]
    return onp.meshgrid(*ks, indexing="ij", sparse=True)


# ============================================================================= global pieces
def make_global(C, pk, cosmo, nz_chunks=1, nxy_chunks=2):
    NX, NY, NZ = nxy_chunks * C, nxy_chunks * C, nz_chunks * C
    shape = (NX, NY, NZ)
    KX, KY, KZ = kgrid(shape, DX)
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    K = onp.sqrt(K2)
    T = jnp.asarray(onp.where(K > 0, onp.sqrt(pk(onp.where(K > 0, K, 1.0)) / DX ** 3), 0.0), DT)
    inv = jnp.asarray(onp.where(K2 > 0, 1.0 / onp.where(K2 > 0, K2, 1.0), 0.0), DT)
    Kc = [jnp.asarray(k, DT) for k in (KX, KY, KZ)]
    irf = lambda F: jnp.fft.irfftn(F, s=shape).astype(DT)

    def ics(eps):
        """(delta_L, psi_1 (3, ...), psi_2_ex (3, ...)) at unit growth, DISCO-DJ conventions."""
        dh = T * jnp.fft.rfftn(eps)
        dL = irf(dh)
        p1 = jnp.stack([irf(1j * k * dh * inv) for k in Kc])                      # psi_1 = i k d / k^2
        ph = [[irf(Kc[i] * Kc[j] * dh * inv) for j in range(3)] for i in range(3)]  # phi_1,ij
        S2 = (ph[0][0] * ph[1][1] + ph[0][0] * ph[2][2] + ph[1][1] * ph[2][2]
              - ph[0][1] ** 2 - ph[0][2] ** 2 - ph[1][2] ** 2)
        s2h = jnp.fft.rfftn(S2)
        p2 = jnp.stack([irf(1j * k * (-s2h * inv)) for k in Kc])                  # psi_2 = grad(-S2/k^2)
        return dL, p1, p2

    # source epochs of each step (x_mid = x + d1 pi: D_src = D_n + ddrift1_n)
    sched = schedule(cosmo, N_P)
    a_tab = onp.geomspace(A_INI, A_END, 4000)
    D_tab = onp.asarray([float(cosmo.Dplus(a)) for a in a_tab])
    src = []
    for n in range(N_P):
        Ds = float(sched["all_D"][n] + sched["ddrift1"][n])
        src.append((Ds, float(forcesplit.growth_E(cosmo, float(onp.interp(Ds, D_tab, a_tab))))))
    # the global Lagrangian lattice: built lazily (only long_fields needs it; 6.4 GB at 1024x1024x512)
    qg_lazy = lambda: jnp.asarray(onp.stack(onp.meshgrid(*[onp.arange(n) * DX for n in shape], indexing="ij"), -1), DT)
    L_box = onp.asarray(shape) * DX

    def deposit_nc(pos):
        """TSC count on the global (non-cubic, periodic) grid, plain autodiff (small grids only)."""
        g = pos / DX
        ic = jnp.round(g)
        d = g - ic
        w = jnp.stack([0.5 * (0.5 - d) ** 2, 0.75 - d ** 2, 0.5 * (0.5 + d) ** 2], -1)   # (..., 3, 3)
        base = ic.astype(jnp.int32)
        out = jnp.zeros(shape, DT)
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    idx = [jnp.mod(base[..., 0] + a - 1, NX), jnp.mod(base[..., 1] + b - 1, NY),
                           jnp.mod(base[..., 2] + c - 1, NZ)]
                    out = out.at[idx[0], idx[1], idx[2]].add(w[..., 0, a] * w[..., 1, b] * w[..., 2, c])
        return out

    def long_fields(p1, p2):
        """F_L,n (N_P, 3, NX, NY, NZ) from the analytic 2LPT field at each step's source epoch."""
        out = []
        qg = qg_lazy()
        for Ds, Es in src:
            x = qg + Ds * jnp.moveaxis(p1, 0, -1) + Es * jnp.moveaxis(p2, 0, -1)
            d = deposit_nc(jnp.mod(x, jnp.asarray(L_box, DT))) - 1.0
            out.append(lr.long_range_force_periodic(d, DX, F=4, alpha=1.8, order=5, n_v=2, n_dc=2))
        return jnp.stack(out)

    def long_from_density(dens):
        """F_L,n from the per-step 2LPT density contrasts (N_P, NX, NY, NZ): linear, global, small.
        lax.map over the steps: one trace, not N_P (compile), and one step's intermediates live at a
        time (vmap OOMed on the 1000x1000x500 Mpc/h mosaic)."""
        return jax.lax.map(lambda d: lr.long_range_force_periodic(d, DX, F=4, alpha=1.8, order=5, n_v=2, n_dc=2), dens)

    return dict(shape=shape, ics=ics, long_fields=long_fields, long_from_density=long_from_density,
                sched=sched, src=src, K=K, kvb=(KX, KY, KZ))


# ============================================================================= per-chunk pieces
def make_chunk(C, B, cosmo, sched, src, G=None, MF=1):
    G = GHOST if G is None else int(G)
    assert G >= 0 and G % 4 == 0, ("the ghost layer must be a multiple of 4 cells (coarse offsets)", G)
    # MF (2026-10-22, "try a 2x mesh like they use"): the SHORT-RANGE force mesh at DX / MF (sCOLA's N_pm = 2 N_p is MF = 2); the
    # long range and its force window (FLn) stay on the particle-lattice mesh, with the split scale unchanged (see `spec` below).
    # Open tile only (G > 0); MF = 1 is bit-identical to before.
    MF = int(MF)
    assert MF >= 1 and (MF == 1 or G > 0), ("a finer force mesh is wired for the open tile only", MF, G)
    L = C + 2 * B
    Lp = L + 2 * G                                          # the open mesh = the psi window the chunk receives
    Lm, DXM = Lp * MF, DX / MF                               # the short-range mesh
    n = L ** 3
    lad = hs.build_ladder(DX, L)
    Bb, tau_l, masses, bvec, sig_los, gamma = A.collapse_config(DX, lad)   # = load_collapse_config() at the reference spacing
    fog = {l: tuple(gf.gauss_stencil(sig_los[l], DX, 4.0)[1].tolist()) for l in LEVELS}
    # the short-range kernel at the force-mesh spacing with the SPLIT SCALE FIXED in Mpc/h (sigma = 1.8 * 4 * DX whatever MF): a finer
    # mesh refines the short-range force only, and the long range (its 2LPT source deposited on the lattice mesh, CIC window and all)
    # stays the validated one. (Halving sigma with the mesh instead, F = 2 for the long range, put 58% of the force at k = 0.3 into the
    # long range, where the un-deconvolved lattice-mesh CIC window of its source costs a few per cent: -8% in P at k = 0.3-0.5 on the
    # Quijote HR matched test, worse than 1x. Recorded in GRAVITY_SPLIT_RESULTS 2026-10-22.)
    spec, _info = sg.fit_kernel_potential(1.8 * MF, DXM)
    growth = float(A_END * cosmo.Dplusda(A_END))
    BOXL = L * DX
    ax = onp.arange(L) * DX
    # q (the local Lagrangian lattice) and own (core ownership) are ARGUMENTS of every traced chunk
    # function, never closure constants: as constants XLA baked them into the executable (2.5 GB at
    # 320^3, over the 2 GB protobuf limit) and constant-folded them for seconds per compile
    q_host = onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3).astype(onp.float32)
    own_host = onp.zeros((L,) * 3, bool)
    own_host[B:B + C, B:B + C, B:B + C] = True
    own_host = own_host.reshape(-1).astype(onp.float32)
    consts = [(float(sched["ddrift1"][k]), float(sched["ddrift2"][k]), float(sched["alpha"][k]),
               float(sched["beta"][k])) for k in range(N_P)]
    ch = min(n, 2 ** 21)
    SRC = jnp.asarray(src, DT)                              # (N_P, 2): (D, E) per step's source epoch

    # ---- the OPEN tile (G > 0): the evolved L^3 window inside an open Lp^3 = (L + 2G)^3 mesh whose outer G cells hold GHOST
    # lattice points on their 2LPT trajectories at the step's source epoch (deposited, never kicked); the short range is the
    # zero-padded convolution (mean density, no fluctuation, beyond the mesh) and a particle that leaves the mesh gets no
    # force. Measured on this kernel: investigations/lptbc_open_tile_test.py (GRAVITY_SPLIT_RESULTS 2026-10-22). G = 0: the
    # periodic local box, bit-identical to before.
    GD, BOXM = G * DX, Lp * DX
    n_g = Lp ** 3 - L ** 3 if G else 0

    def shell_slabs(v):
        """the 6 disjoint face slabs (x-lo, x-hi, y-lo, y-hi, z-lo, z-hi) of the ghost shell of a (Lp, Lp, Lp, ...) array."""
        return [v[:G], v[Lp - G:], v[G:Lp - G, :G], v[G:Lp - G, Lp - G:], v[G:Lp - G, G:Lp - G, :G], v[G:Lp - G, G:Lp - G, Lp - G:]]

    def psi_split(p):
        """(Lp^3, 3) psi window -> (interior (L^3, 3), ghost shell (n_g, 3)); static slices, no index arrays."""
        if not G:
            return p, jnp.zeros((0, 3), p.dtype)
        v = p.reshape(Lp, Lp, Lp, 3)
        return v[G:G + L, G:G + L, G:G + L].reshape(-1, 3), jnp.concatenate([s_.reshape(-1, 3) for s_ in shell_slabs(v)])

    _SL = [(slice(0, G),), (slice(Lp - G, Lp),), (slice(G, Lp - G), slice(0, G)), (slice(G, Lp - G), slice(Lp - G, Lp)),
           (slice(G, Lp - G), slice(G, Lp - G), slice(0, G)), (slice(G, Lp - G), slice(G, Lp - G), slice(Lp - G, Lp))]
    _NS = onp.cumsum([G * Lp * Lp, G * Lp * Lp, (Lp - 2 * G) * G * Lp, (Lp - 2 * G) * G * Lp,
                      (Lp - 2 * G) ** 2 * G, (Lp - 2 * G) ** 2 * G])[:-1]

    def psi_merge(gi, gg):
        """the transpose of psi_split: interior (L^3, 3) and shell (n_g, 3) cotangents -> (Lp^3, 3)."""
        if not G:
            return gi
        out = jnp.zeros((Lp, Lp, Lp, 3), gi.dtype).at[G:G + L, G:G + L, G:G + L].set(gi.reshape(L, L, L, 3))
        for sl_, pc in zip(_SL, jnp.split(gg, _NS)):
            out = out.at[sl_].set(pc.reshape(out[sl_].shape))
        return out.reshape(-1, 3)

    def ghost_pos(p1g, p2g, k):
        """the ghost shell at step k's source epoch, in the MESH frame (mesh cell 0 = lattice cell -G): q_g + D psi_1 + E psi_2.
        The lattice is generated in-graph, anchored to the traced psi so XLA cannot bake it as a constant."""
        if not G:
            return None
        i = jnp.arange(Lp, dtype=DT) * DX + 0.0 * p1g[0, 0]
        qg = jnp.concatenate([s_.reshape(-1, 3) for s_ in shell_slabs(jnp.stack(jnp.meshgrid(i, i, i, indexing="ij"), -1))])
        return qg + SRC[k, 0] * p1g + SRC[k, 1] * p2g

    def acc(x, FLn, gpos=None):
        # CH_PM_ORDER: the N-body force's mass assignment, 2 = CIC (default; matches the exact-force reference vs
        # Quijote, GRAVITY_SPLIT_RESULTS "CIC vs TSC"), 3 = TSC (before 2026-10-08). Read at trace time, so a driver may
        # override M.PM_ORDER before building (lightcone_map_sharded pins a run directory to its own order).
        if not G:
            m = scatter_multi_scan(x, jnp.ones((n, 1), DT), L, BOXL, ch, PM_ORDER)[0].reshape((L,) * 3)
            F = FLn + sg.force_periodic_potential(m - 1.0, spec)
            return gather_multi(F.astype(DT), x, L, BOXL, ch, PM_ORDER)
        xm = x + GD                                                 # the evolved particles in the mesh frame
        inside = jnp.all((xm >= 0.0) & (xm < BOXM), axis=-1)
        gin = jnp.all((gpos >= 0.0) & (gpos < BOXM), axis=-1)
        pos = jnp.concatenate([jnp.where(inside[:, None], xm, 0.5 * BOXM), jnp.where(gin[:, None], gpos, 0.5 * BOXM)])
        w = jnp.concatenate([inside, gin]).astype(DT)[:, None]
        if MF == 1:
            m = scatter_multi_scan(pos, w, Lp, BOXM, ch, PM_ORDER)[0].reshape((Lp,) * 3)     # one lattice point per cell on average
            F = FLn + sg.force_open_potential(m - 1.0, spec)
            return gather_multi(F.astype(DT), pos[:n], Lp, BOXM, ch, PM_ORDER) * inside[:, None].astype(DT)
        # finer short-range mesh: MF^3 cells per lattice point; the long-range window FLn lives on the lattice mesh (Lp)
        m = scatter_multi_scan(pos, w, Lm, BOXM, ch, PM_ORDER)[0].reshape((Lm,) * 3) * float(MF ** 3)
        FS = sg.force_open_potential(m - 1.0, spec)
        a = gather_multi(FS.astype(DT), pos[:n], Lm, BOXM, ch, PM_ORDER) + gather_multi(FLn.astype(DT), pos[:n], Lp, BOXM, ch, PM_ORDER)
        return a * inside[:, None].astype(DT)

    def step(x, pi, FLn, c, gpos=None):
        d1, d2, al, be = c
        x_mid = x + d1 * pi
        pi1 = al * pi + be * acc(x_mid, FLn, gpos)
        return x_mid + d2 * pi1, pi1

    CONSTS = jnp.asarray(consts, DT)                       # (N_P, 4): scanned, not unrolled

    def dynamics(p1, p2, FL, q):
        """lax.scan over the steps: one traced step instead of N_P (compile time)."""
        assert not G, "the open tile (CH_GHOST > 0) is wired for the lightcone chunk (lightcone_hmc_mosaic.make_lc_chunk) only"
        x0, pi0 = driver.initial_state(cosmo, q, p1, p2, A_INI)

        def body(carry, xs):
            c, FLn = xs
            return step(*carry, FLn, (c[0], c[1], c[2], c[3])), None
        (x, pi), _ = jax.lax.scan(body, (x0.astype(DT), pi0.astype(DT)), (CONSTS[:len(consts)], FL))
        return x, pi

    def back(x, pi, xb, pib, FLb, FL):
        """Reversible adjoint through all steps (lax.scan in reverse); returns cotangents at the ICs'
        (x0, pi0) and FL."""
        def body(carry, xs):
            x, pi, xb, pib = carry
            c, FLn = xs
            d1, d2, al, be = c[0], c[1], c[2], c[3]
            x_mid = x - d2 * pi
            A_, vjp = jax.vjp(acc, x_mid, FLn)
            pi0 = (pi - be * A_) / al
            x0 = x_mid - d1 * pi0
            pib1 = pib + d2 * xb
            gx, gF = vjp(pib1)
            xb_mid = xb + be * gx
            return (x0, pi0, xb_mid, al * pib1 + d1 * xb_mid), be * gF
        (x, pi, xb, pib), gF = jax.lax.scan(body, (x, pi, xb, pib), (CONSTS[:len(consts)], FL), reverse=True)
        return xb, pib, FLb + gF

    def smear_z(f, taps):
        # FoG smear along the LOS. Along z (the periodic-image axis) the local grid is periodic: wrap.
        # Along y (buffered) zero-pad: core-owned galaxies plus their RSD shift and the stencil stay
        # far inside the B-cell buffer, so nothing real reaches the local edge.
        J = (len(taps) - 1) // 2
        pad = [(0, 0)] * 3
        pad[LOS_AX] = (J, J)
        return sc.conv1d_valid(jnp.pad(f, pad, mode="wrap" if LOS_AX == 2 else "constant"), taps, LOS_AX)

    def level_out(dL, pos_s, want, own):
        outs, out = [], dL
        for lv in lad.levels:
            out = hs.smooth_passes(out, lv.a, lv.n_pass)
            outs.append(out)
            if lv.decimate_after:
                out = hs.decimate(out)
        ls = lambda o, lv: jax.checkpoint(lambda o: log_ndtr(-(o - float(Bb[lv.index])) / float(tau_l[lv.index])))(o)
        T_ = {}
        for lv, o in zip(lad.levels, outs):
            T_[lv.n_dec] = T_.get(lv.n_dec, 0.0) + ls(o, lv)
        for nd in (sorted(T_, reverse=True)[:-1] if len(T_) > 1 else []):
            T_[nd - 1] = T_.get(nd - 1, 0.0) + hs.prolong(T_[nd])
        running = {}
        for lv, o in zip(lad.levels, outs):
            running[lv.n_dec] = running.get(lv.n_dec, 0.0) + ls(o, lv)
            if lv.index != want:
                continue
            z = (o - Bb[lv.index]) / tau_l[lv.index]
            w = jnp.exp(log_ndtr(z) + T_[lv.n_dec] - running[lv.n_dec]) * \
                hs.peak_weight(o, lad.dx_at(lv.n_dec), mode="hessian", sharp=1.0)
            if lv.n_dec:
                w = hs.prolong(w, lv.n_dec) / (8.0 ** lv.n_dec)
            w = w.reshape(-1) * own                                   # core-owned particles only
            dep = scatter_multi_scan(pos_s, (bvec[f"C{lv.index}"] * w).reshape(-1, 1).astype(DT), L, BOXL, ch)
            return smear_z(dep[0].reshape((L,) * 3), fog[lv.index])
        raise KeyError(want)

    # ---- painting as ONE shared ladder prefix (smoothing chain, survival totals, running sums) plus a
    # checkpointed per-level part (weight, deposit, FoG smear). The level_out form re-traced the whole
    # prefix inside each level's VJP: 10 prefixes per backward, 167 s of the chunk backward's compile.
    lv_of = {lv.index: lv for lv in lad.levels}

    def prefix(dL):
        outs, out = [], dL
        for lv in lad.levels:
            out = hs.smooth_passes(out, lv.a, lv.n_pass)
            outs.append(out)
            if lv.decimate_after:
                out = hs.decimate(out)
        ls = lambda o, lv: jax.checkpoint(lambda o: log_ndtr(-(o - float(Bb[lv.index])) / float(tau_l[lv.index])))(o)
        T_ = {}
        for lv, o in zip(lad.levels, outs):
            T_[lv.n_dec] = T_.get(lv.n_dec, 0.0) + ls(o, lv)
        for nd in (sorted(T_, reverse=True)[:-1] if len(T_) > 1 else []):
            T_[nd - 1] = T_.get(nd - 1, 0.0) + hs.prolong(T_[nd])
        running, O, SA = {}, {}, {}
        for lv, o in zip(lad.levels, outs):
            running[lv.n_dec] = running.get(lv.n_dec, 0.0) + ls(o, lv)
            if lv.index in LEVELS:
                O[lv.index], SA[lv.index] = o, T_[lv.n_dec] - running[lv.n_dec]
        return O, SA

    def level_part(o, sa, pos_s, own, l):
        lv = lv_of[l]
        z = (o - Bb[l]) / tau_l[l]
        w = jnp.exp(log_ndtr(z) + sa) * hs.peak_weight(o, lad.dx_at(lv.n_dec), mode="hessian", sharp=1.0)
        if lv.n_dec:
            w = hs.prolong(w, lv.n_dec) / (8.0 ** lv.n_dec)
        w = w.reshape(-1) * own
        dep = scatter_multi_scan(pos_s, (bvec[f"C{l}"] * w).reshape(-1, 1).astype(DT), L, BOXL, ch)
        return smear_z(dep[0].reshape((L,) * 3), fog[l])

    level_ck = {l: jax.checkpoint(lambda o, sa, p, own, _l=l: level_part(o, sa, p, own, _l)) for l in LEVELS}

    def level_weight(o, sa, own, l):
        """C_l x the level-l per-particle weight x ownership from the prefix outputs (one level)."""
        lv = lv_of[l]
        z = (o - Bb[l]) / tau_l[l]
        w = jnp.exp(log_ndtr(z) + sa) * hs.peak_weight(o, lad.dx_at(lv.n_dec), mode="hessian", sharp=1.0)
        if lv.n_dec:
            w = hs.prolong(w, lv.n_dec) / (8.0 ** lv.n_dec)
        return (bvec[f"C{l}"] * w.reshape(-1) * own).astype(DT)

    def level_weights(dL, own):
        """{level: C_l x per-particle collapse weight x ownership}, before any deposit: for callers
        that deposit themselves (the lightcone: radial RSD and FoG, per-particle epochs)."""
        O, SA = prefix(dL)
        out = {}
        for l in LEVELS:
            lv = lv_of[l]
            z = (O[l] - Bb[l]) / tau_l[l]
            w = jnp.exp(log_ndtr(z) + SA[l]) * hs.peak_weight(O[l], lad.dx_at(lv.n_dec), mode="hessian", sharp=1.0)
            if lv.n_dec:
                w = hs.prolong(w, lv.n_dec) / (8.0 ** lv.n_dec)
            out[l] = (bvec[f"C{l}"] * w.reshape(-1) * own).astype(DT)
        return out

    def paint(x, pi, dL, own):
        pos_s = x + (pi[:, LOS_AX:LOS_AX + 1] * growth) * jnp.asarray(onp.eye(3)[LOS_AX], DT)
        O, SA = prefix(dL)
        return sum(level_ck[l](O[l], SA[l], pos_s, own) for l in LEVELS), pos_s

    def matter(x, own):
        m = scatter_multi_scan(x, own.reshape(-1, 1), L, BOXL, ch)[0].reshape((L,) * 3)
        return m

    def chunk_fwd(p1, p2, dL, FL, q, own):
        x, pi = dynamics(p1, p2, FL, q)
        g, _ = paint(x, pi, dL, own)
        return g, x, pi, matter(x, own)

    def chunk_bwd(p1, p2, dL, FL, x, pi, gct, q, own):
        pos_s = x + (pi[:, LOS_AX:LOS_AX + 1] * growth) * jnp.asarray(onp.eye(3)[LOS_AX], DT)
        (O, SA), vjp_prefix = jax.vjp(prefix, dL)
        gO, gSA = {}, {}
        gpos = jnp.zeros_like(pos_s)
        for l in LEVELS:
            _, vjp = jax.vjp(lambda o, sa, p, _l=l: level_ck[_l](o, sa, p, own), O[l], SA[l], pos_s)
            a, b, c = vjp(gct)
            gO[l], gSA[l], gpos = a, b, gpos + c
        (gdL,) = vjp_prefix((gO, gSA))
        gx = gpos
        gpi = jnp.zeros_like(pi).at[:, LOS_AX].set(growth * gpos[:, LOS_AX])     # d pos_s / d pi: LOS only
        xb0, pib0, FLb = back(x, pi, gx, gpi, jnp.zeros_like(FL), FL)
        # (x0, pi0) = initial_state(q, p1, p2): linear in (p1, p2)
        _, vjp_is = jax.vjp(lambda a, b: tuple(v.astype(DT) for v in driver.initial_state(cosmo, q, a, b, A_INI)), p1, p2)
        gp1, gp2 = vjp_is((xb0, pib0))
        return gp1, gp2, gdL, FLb

    def lpt_dep(p1, p2, q, own):
        """Core-owned deposits of the analytic 2LPT particles at every step's source epoch: the chunk's
        share of the global long-range density (overlap-added by the caller; custom-VJP scatter, so
        this scales where plain-autodiff deposits on the global grid do not). lax.map over the steps:
        unrolled, XLA held all N_P displaced-position arrays live (30.6 GiB at 512^3)."""
        return jax.lax.map(lambda de: scatter_multi_scan(q + de[0] * p1 + de[1] * p2, own.reshape(-1, 1), L, BOXL, ch)[0]
                           .reshape((L,) * 3), SRC)

    def lpt_dep_bwd(p1, p2, gd, q, own):
        return jax.vjp(lambda a, b: lpt_dep(a, b, q, own), p1, p2)[1](gd)

    N4 = (0, 0, 0, 0)
    return dict(L=L, Lp=Lp, G=G, n_g=n_g, MF=MF, Lm=Lm, DXM=DXM, fwd=jax.pmap(chunk_fwd, in_axes=N4 + (None, None), axis_name="gpu"),
                bwd=jax.pmap(chunk_bwd, in_axes=N4 + (0, 0, 0, None, None), axis_name="gpu"),
                lpt=jax.pmap(lpt_dep, in_axes=(0, 0, None, None), axis_name="gpu"),
                lpt_bwd=jax.pmap(lpt_dep_bwd, in_axes=(0, 0, 0, None, None), axis_name="gpu"),
                q_host=q_host, own_host=own_host,
                raw=dict(level_weights=level_weights, prefix=prefix, level_weight=level_weight, sig_los={l: float(sig_los[l]) for l in LEVELS},
                         acc=acc, step=step, dynamics=dynamics, back=back, level_out=level_out, paint=paint,
                         ghost_pos=ghost_pos, psi_split=psi_split, psi_merge=psi_merge,
                         chunk_fwd=chunk_fwd, chunk_bwd=chunk_bwd, lpt_dep=lpt_dep, n=n, consts=consts))


# ============================================================================= mosaic wiring
def chunk_index(C, B, cx, cy, shape):
    NX, NY, NZ = shape
    L = C + 2 * B
    ix = (cx * C - B + onp.arange(L)) % NX
    iy = (cy * C - B + onp.arange(L)) % NY
    iz = (-B + onp.arange(L)) % NZ
    return ix, iy, iz


def build(C, B, seed=0):
    pk = gf.load_pk()
    cosmo = hc.build_cosmo()
    G = make_global(C, pk, cosmo)
    CH = make_chunk(C, B, cosmo, G["sched"], G["src"])
    shape = G["shape"]
    L = CH["L"]
    idx = [chunk_index(C, B, cx, cy, shape) for cx in (0, 1) for cy in (0, 1)]
    flat = jnp.asarray(onp.stack([onp.ravel_multi_index(onp.meshgrid(*t, indexing="ij"), shape).reshape(-1) for t in idx]))
    ndev = jax.local_device_count()
    assert ndev >= 4, ndev

    def extract(f):                     # global (..., NX, NY, NZ) -> (4, ..., L, L, L)
        lead = f.shape[:-3]
        ff = f.reshape(lead + (-1,))
        return jnp.stack([ff[..., fl].reshape(lead + (L, L, L)) for fl in flat])

    def place(loc):                     # (4, L, L, L) -> global, overlap-ADD with wrap (adjoint of extract)
        out = jnp.zeros(onp.prod(shape), loc.dtype)
        for c in range(4):
            out = out.at[flat[c]].add(loc[c].reshape(-1))
        return out.reshape(shape)

    def to_parts(p):                    # (3, NX, NY, NZ) -> (4, L^3, 3) particle order
        e = extract(p)
        return jnp.moveaxis(e, 1, -1).reshape(4, L ** 3, 3)

    ics_j = jax.jit(G["ics"])
    lfd_j = jax.jit(G["long_from_density"])
    lfd_vjp = jax.jit(lambda d, g: jax.vjp(G["long_from_density"], d)[1](g)[0])
    ics_vjp = jax.jit(lambda e, gdL, gp1, gp2: jax.vjp(G["ics"], e)[1]((gdL, gp1, gp2))[0])

    devs = jax.local_devices()[:4]

    to_host = lambda a: jnp.asarray(onp.asarray(a))
    QO = (jnp.asarray(CH["q_host"]), jnp.asarray(CH["own_host"]))

    def forward(eps, keep=False):
        dL, p1, p2 = ics_j(eps)
        P1 = jax.device_put_sharded(list(to_parts(p1)), devs)
        P2 = jax.device_put_sharded(list(to_parts(p2)), devs)
        del p1, p2
        # large per-chunk arrays go through HOST memory, one step at a time: assembled whole on device 0
        # next to chunk 0's own work they OOMed the 1000x1000x500 Mpc/h mosaic (4 x 3.1 GB of windows)
        dens_loc = onp.asarray(CH["lpt"](P1, P2, QO[0], QO[1]))                         # host (4, N_P, L, L, L)
        dens = jnp.stack([place(jnp.asarray(dens_loc[:, k])) for k in range(N_P)]) - 1.0   # one particle per cell
        del dens_loc
        FL = lfd_j(dens)
        del dens
        FLw = onp.stack([onp.asarray(extract(FL[k])) for k in range(N_P)], axis=1)       # host (4, N_P, 3, L, L, L)
        del FL
        args = [P1, P2, jax.device_put_sharded(list(extract(dL)), devs),
                jax.device_put_sharded(list(FLw), devs)]
        del FLw
        g_loc, x, pi, m_loc = CH["fwd"](*args, *QO)
        g = place(jnp.asarray(onp.asarray(g_loc)))
        rho = place(jnp.asarray(onp.asarray(m_loc)))
        del g_loc, m_loc
        return (g, rho, (args, x, pi)) if keep else (g, rho)

    def grad_through(eps, gct_global, cache):
        args, x, pi = cache
        gct = jax.device_put_sharded(list(extract(gct_global)), devs)
        gp1, gp2, gdL, gFL = CH["bwd"](*args, x, pi, gct, *QO)
        # long range: F_L windows -> global F_L -> global densities -> per-chunk 2LPT deposits
        gFLh = onp.asarray(gFL)                              # host (4, N_P, 3, L, L, L)
        del gFL
        gFLg = jnp.stack([jnp.stack([place(jnp.asarray(gFLh[:, k, a])) for a in range(3)]) for k in range(N_P)])
        del gFLh
        gdens = lfd_vjp(jnp.zeros((N_P,) + shape, DT), gFLg)                   # linear: any primal
        del gFLg
        gd_loc = onp.stack([onp.asarray(extract(gdens[k])) for k in range(N_P)], axis=1)   # host (4, N_P, L, L, L)
        del gdens
        gd_loc = jax.device_put_sharded(list(gd_loc), devs)
        a1, a2 = CH["lpt_bwd"](args[0], args[1], gd_loc, *QO)
        gp1, gp2 = onp.asarray(gp1) + onp.asarray(a1), onp.asarray(gp2) + onp.asarray(a2)   # host
        # adjoints of the extractions: scatter-add back to the global grids
        gp1g = jnp.stack([place(jnp.asarray(gp1[:, :, a].reshape(4, L, L, L))) for a in range(3)])
        gp2g = jnp.stack([place(jnp.asarray(gp2[:, :, a].reshape(4, L, L, L))) for a in range(3)])
        gdLg = place(to_host(gdL))
        return ics_vjp(eps, gdLg, gp1g, gp2g)

    return dict(G=G, CH=CH, forward=forward, grad_through=grad_through, shape=shape)


def check(C, B):
    M = build(C, B)
    shape = M["shape"]
    eps = jax.random.normal(jax.random.PRNGKey(0), shape, DT)
    tgt = jax.random.normal(jax.random.PRNGKey(1), shape, DT)
    loss = lambda e: float(jnp.sum(M["forward"](e)[0] * tgt))
    g, rho, cache = M["forward"](eps, keep=True)
    ge = M["grad_through"](eps, tgt, cache)
    v = jax.random.normal(jax.random.PRNGKey(2), shape, DT)
    for h in tuple(float(v) for v in ENV.get("CH_CHECK_H", "3e-2,1e-2").split(",")):
        fd = (loss(eps + h * v) - loss(eps - h * v)) / (2 * h)
        an = float(jnp.vdot(ge, v))
        print(f"C {C} B {B}: directional FD (h={h}) {fd:.6e}  adjoint {an:.6e}  rel {abs(fd - an) / abs(fd):.2e}", flush=True)
    print("galaxy field: mean", float(g.mean()), "std", float(g.std()), "matter mass", float(rho.sum()), "expected", onp.prod(shape), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        check(int(sys.argv[2]), int(sys.argv[3]))


# ============================================================================= HMC
W_ADAPT = int(ENV.get("CH_WADAPT", 60))


class DualAveraging:
    """Hoffman & Gelman (2014) sec 3.2, target acceptance delta; restartable."""

    def __init__(self, eps0, delta=0.65, gamma=0.05, t0=10.0, kappa=0.75):
        self.delta, self.gamma, self.t0, self.kappa = delta, gamma, t0, kappa
        self.restart(eps0)

    def restart(self, eps0, explore=10.0):
        # mu = log(explore * eps0): H&G use 10 for a cold start; a RE-start near a good step uses 2 (a
        # restart at 10x on every small target change threw steps of 3.4 and NaN trajectories)
        self.mu = onp.log(explore * eps0)
        self.t, self.Hbar, self.log_eps, self.log_eps_bar = 0, 0.0, onp.log(eps0), onp.log(eps0)

    def update(self, alpha):
        self.t += 1
        f = 1.0 / (self.t + self.t0)
        self.Hbar = (1 - f) * self.Hbar + f * (self.delta - alpha)
        self.log_eps = self.mu - onp.sqrt(self.t) / self.gamma * self.Hbar
        eta = self.t ** -self.kappa
        self.log_eps_bar = eta * self.log_eps + (1 - eta) * self.log_eps_bar

    @property
    def eps(self):
        return float(onp.exp(self.log_eps))

    @property
    def eps_bar(self):
        return float(onp.exp(self.log_eps_bar))


def wiener_cr_start(M_, Dh, sigma2, K, wH, shape, n_cal=3, n_bins=30, seed=4242):
    """The Wiener CONSTRAINED REALISATION of the data in eps-space, x_WF + sqrt(g) xi -- never the WF
    mean (a fixed-step HMC started at the mean stalls: MULTISCALE_RESULTS sec 7). The chunked model's
    response is calibrated per |k| shell from n_cal forward draws: g_hat = R eps_hat + r_hat,
    R = <Re g eps*>/<|eps|^2>, N_res = <|g - R eps|^2>; with prior E|eps_hat|^2 = N_tot and noise
    N_tot sigma^2 per mode, mean = N R D / (N |R|^2 + N_res + N sigma^2), g = (N_res + N sigma^2) /
    (N |R|^2 + N_res + N sigma^2)."""
    Ntot = int(onp.prod(shape))
    edges = onp.geomspace(K[K > 0].min() * 0.999, K.max() * 1.001, n_bins + 1)
    idx = onp.clip(onp.digitize(K, edges) - 1, 0, n_bins - 1)
    num = onp.zeros(n_bins); den = onp.zeros(n_bins); cnt = onp.zeros(n_bins)
    cal = []
    for i in range(n_cal):
        e = jax.random.normal(jax.random.PRNGKey(seed + i), shape, DT)
        gh = onp.asarray(jnp.fft.rfftn(M_["forward"](e)[0]))
        eh = onp.asarray(jnp.fft.rfftn(e))
        cal.append((gh, eh))
        num += onp.bincount(idx.ravel(), (gh * eh.conj()).real.ravel(), n_bins)
        den += onp.bincount(idx.ravel(), (abs(eh) ** 2).ravel(), n_bins)
    R = num / onp.maximum(den, 1e-30)
    res = onp.zeros(n_bins)
    for gh, eh in cal:
        res += onp.bincount(idx.ravel(), (abs(gh - R[idx] * eh) ** 2).ravel(), n_bins)
        cnt += onp.bincount(idx.ravel(), None, n_bins)
    Nres = res / onp.maximum(cnt, 1)
    Rg, Ng = R[idx], Nres[idx] + Ntot * sigma2
    den_g = Ntot * Rg ** 2 + Ng
    mean = onp.where(K > 0, Ntot * Rg * onp.asarray(Dh) / den_g, 0.0)
    gvar = onp.where(K > 0, Ng / den_g, 1.0)
    xi = onp.asarray(jnp.fft.rfftn(jax.random.normal(jax.random.PRNGKey(seed + 99), shape, DT)))
    e0 = jnp.fft.irfftn(jnp.asarray(mean + onp.sqrt(gvar) * xi), s=shape).astype(DT)
    snr = Ntot * R ** 2 / (Nres + Ntot * sigma2)
    print("  Wiener CR start: response R(k) " + " ".join(f"{v:.2e}" for v in R[::5]) +
          " | per-mode S/N " + " ".join(f"{v:.2f}" for v in snr[::5]), flush=True)
    return e0


K_EDGES = onp.array([0.0251, 0.0578, 0.1327, 0.3049, 0.7014, 1.6085])


def run(C, B, n_iter, n_leap, eps_step, n_scale, tag, seed=0, n_adapt=15):
    from hyppm.tracer.hs_marginal_noise import FISHER
    from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper
    M_ = build(C, B, seed)
    shape, K = M_["shape"], M_["G"]["K"]
    N = int(onp.prod(shape))
    sigma2 = 1.0 / (N_BAR * DX ** 3)
    KX, KY, KZ = M_["G"]["kvb"]
    wH = onp.full(K.shape, 2.0)
    wH[..., 0] = 1.0
    if shape[2] % 2 == 0:
        wH[..., -1] = 1.0
    wH = jnp.asarray(wH, DT)
    # CH_KERNEL=gauss (default): each level's taper is exp(-k^2 R_l^2), R_l = 2^l dx/sqrt(12), isotropic,
    # no zeros (MULTISCALE_RESULTS sec 8); CH_KERNEL=box restores Doeser's A-avg box windows
    from hyppm.inference import ms_blur as MB
    kernel = ENV.get("CH_KERNEL", "gauss")
    W2 = [jnp.asarray(a, DT) for a in MB.level_tapers(kernel, (KX, KY, KZ), DX)]
    print(f"kernel: {kernel}", flush=True)
    sched = MSL.WeightSchedule(n_scale=n_scale)
    n_final = float(sched.n[-1])
    weights = lambda na: (onp.eye(MSL.L_LEVELS)[0] if na >= n_final else MSL.check_weights(sched(na)))
    taper = lambda w: sum(float(w[l]) * W2[l] for l in range(MSL.L_LEVELS))
    sh = json.load(open(RUNS / FISHER[0] / "fisher_narrow.json"))["shells"]
    F = onp.zeros(K.shape)
    for r in sh:
        F[(K >= r["k_lo"]) & (K < r["k_hi"])] = max(r["F"], 0.0)
    F = jnp.asarray(F, DT)
    # CH_MASS=taper (default): the mass matches the CURRENT taper's likelihood curvature,
    # M = 1 + F * (F_T / F_exact), with F_T = sum_l w_l F_l the level Fishers measured at the truth of the
    # RES=128 single-box collapse mock (same tracer, noise and dx; `ms_blur.py fisher`,
    # MULTISCALE_RESULTS sec 8). Identical to 1 + F once the target is exact. CH_MASS=fixed restores the
    # old 1 + W F, which under a coarse taper over-masses the large scales by ~10^3 (their information
    # comes from the small scales the taper removes) and pins them for the whole warm-up.
    # CH_MASS=probe (default since 2026-09-26): the level Fishers of THIS model, measured by Gauss-Newton
    # shell probes at the Wiener start (probe_fisher.py), M = 1 + sum_l w_l F_l(k) -- taper-matched with the
    # model's own numbers. The RES=128 box's fisher_taper.json ratio ("taper") does not transfer to larger
    # geometries (GRAVITY_SPLIT_RESULTS, "Scaling the lightcone inference").
    mass_kind = ENV.get("CH_MASS", "probe")
    if mass_kind == "probe":
        mass = None                                     # measured after the start is built
    elif mass_kind == "taper":
        FT = MB.load_fisher_taper(onp.asarray(K))
        mass = lambda w, W: 1.0 + F * jnp.asarray(onp.clip(MB.fisher_of(FT, kernel, w) /
                                                           onp.maximum(FT["exact"], 1e-12), 0.0, 1.0), DT)
    else:
        mass = lambda w, W: 1.0 + W * F
    print(f"mass: {mass_kind}", flush=True)
    irf = lambda X: jnp.fft.irfftn(X, s=shape).astype(DT)

    # truth and data (self-consistent mock through the same chunked model)
    eps_true = jax.random.normal(jax.random.PRNGKey(seed), shape, DT)
    g_true, rho_true = M_["forward"](eps_true)
    noise = jnp.asarray(onp.random.default_rng(12345).normal(scale=onp.sqrt(sigma2), size=shape), DT)
    Dh = jnp.fft.rfftn(g_true + noise)
    dL_true = jax.jit(M_["G"]["ics"])(eps_true)[0]

    def lik_and_ct(g, W):
        def lik(gg):
            r = jnp.fft.rfftn(gg) - Dh
            return 0.5 / (N * sigma2) * jnp.sum(wH * W * jnp.abs(r) ** 2, dtype=jnp.float64)
        return jax.value_and_grad(lik)(g)

    def U_and_grad(e, W):
        g, rho, cache = M_["forward"](e, keep=True)
        lk, gct = lik_and_ct(g, W)
        ge = M_["grad_through"](e, gct.astype(DT), cache)
        # float64 accumulation: at U ~ 3e7 a float32 sum resolves ~4 nats and dH comes out quantised
        return float(0.5 * jnp.sum(e * e, dtype=jnp.float64) + lk), e + ge, g, rho

    def shells(e):
        dL = jax.jit(M_["G"]["ics"])(e)[0]
        a, b = jnp.fft.rfftn(dL), jnp.fft.rfftn(dL_true)
        out = []
        for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:]):
            m = jnp.asarray((K >= lo) & (K < hi), DT) * wH
            Pa, Pb, X = jnp.sum(m * jnp.abs(a) ** 2), jnp.sum(m * jnp.abs(b) ** 2), jnp.sum(m * (a * jnp.conj(b)).real)
            out.append((float(X / jnp.sqrt(Pa * Pb)), float(jnp.sqrt(Pa / Pb))))
        return out, dL

    # movie (six-panel format of anneal_six_panel_render.py): slabs containing x and the line of sight
    # (LOS vertical in the panels), 5 cells thick across the third axis at the mosaic's middle.
    # LOS = y (default): x-y slabs, square at the mosaic's full width. LOS = z: x-z, C deep.
    mdir = RUNS / f"ms_msl_movie_{tag}"
    mdir.mkdir(parents=True, exist_ok=True)
    AX_T = 2 if LOS_AX == 1 else 1                     # the averaged (transverse) axis
    T0, T1 = shape[AX_T] // 2 - 2, shape[AX_T] // 2 + 3
    slab = lambda a: onp.take(onp.asarray(a), onp.arange(T0, T1), axis=AX_T).mean(axis=AX_T).astype(onp.float32)
    disp = jnp.asarray(smoothstep_taper(K, 0.6, 6.0), DT)
    dcl = jnp.fft.rfftn(g_true)
    six = dict(ic=[], dm=[], gsm=[], dsm=[], tsm=[])
    six_meta = []

    def snap(it, e, g, rho, w, n_acc, sh_):
        filt = disp * jnp.sqrt(taper(w))
        six["ic"].append(slab(sh_[1]))
        six["dm"].append(slab(rho))
        six["gsm"].append(slab(irf(jnp.fft.rfftn(g) * filt)))
        six["dsm"].append(slab(irf(Dh * filt)))
        six["tsm"].append(slab(irf(dcl * filt)))
        ktxt = ("likelihood: exact, every mode to Nyquist" if w[0] == 1.0 else
                r"multiscale likelihood;  weights $w_0\ldots w_5$ = " + " ".join(f"{v:.3f}" for v in w))
        six_meta.append({"it": int(it), "s": 8.0, "k_max": 0.6, "cos": [t[0] for t in sh_[0]],
                         "headline": f"chunked HMC, Wiener start, 2x2x1 x {C * DX:.0f} Mpc/h (4 GPUs)   "
                                     f"iteration {it}   ({n_acc} acc.)",
                         "kernel_text": ktxt})
        onp.savez_compressed(mdir / "frames.npz", six_truth_ic=slab(dL_true), six_truth_dm=slab(rho_true),
                             **{f"six_{k}{i}": a for k in six for i, a in enumerate(six[k])})
        (mdir / "meta.json").write_text(json.dumps(
            {"boxsize": shape[0] * DX, "extent": [shape[0] * DX, shape[LOS_AX] * DX],
             "slab": f"x-{'yz'[LOS_AX - 1]}, LOS = {'yz'[LOS_AX - 1]} (vertical)",
             "ylabel": rf"${'yz'[LOS_AX - 1]}_{{\rm LOS}} \quad [h^{{-1}}\,\mathrm{{Mpc}}]$", "dx": DX, "k_edges": K_EDGES.tolist(), "param": "eps",
             "run_label": "chunked HMC, split gravity, multiscale likelihood", "meta": six_meta}))

    rng = onp.random.default_rng(1000 + seed)
    e = wiener_cr_start(M_, Dh, sigma2, K, wH, shape, n_cal=int(ENV.get("CH_NCAL", 3)))
    if mass is None:
        from hyppm.lightcone import probe_fisher as PF
        Kh = onp.asarray(K)
        edges = [float(Kh[Kh > 0].min()) * 0.999, 0.025, 0.058, 0.133, 0.305, 0.701, float(Kh.max()) * 1.001]
        cen, FLv = PF.level_fisher(lambda x: M_["forward"](x)[0], e, 1.0 / onp.sqrt(sigma2), [onp.asarray(t) for t in W2],
                                   onp.asarray(wH), Kh, edges, shape, log=lambda m: print(m, flush=True))
        json.dump(dict(centers=cen.tolist(), F=FLv.tolist()), open(RUNS / f"chunk_hmc_mosaic_{tag}_fisher.json", "w"))
        mass = lambda w, W: 1.0 + jnp.asarray(PF.fisher_grid(cen, FLv, Kh, w), DT)
    n_acc = 0
    w = weights(0)
    W = taper(w)
    Mk = mass(w, W)
    u, gU, g, rho = U_and_grad(e, W)
    hist = []
    t0 = time.time()
    snap(0, e, g, rho, w, 0, shells(e))
    da = DualAveraging(eps_step)
    eps_acc_max = eps_step
    w_restart = w
    last_change = 0
    exact_from = None
    frozen = False
    recent = []
    for it in range(1, n_iter + 1):
        step = da.eps_bar if frozen else da.eps
        # exploration cap: never more than 2x the largest accepted step (2x eps0 before any accept) --
        # dual averaging's early proposals of 10-20x wasted two 24-minute L = 40 trajectories at C = 256
        step = min(step, 2.0 * eps_acc_max)
        xi = jnp.asarray(rng.normal(size=shape), DT)
        p = irf(jnp.sqrt(Mk) * jnp.fft.rfftn(xi))
        vel = lambda p: irf(jnp.fft.rfftn(p) / Mk)
        kin = lambda p: 0.5 * float(jnp.sum(p * vel(p), dtype=jnp.float64))
        H0 = u + kin(p)
        e1, p1, g1U = e, p - 0.5 * step * gU, None
        for j in range(n_leap):
            e1 = e1 + step * vel(p1)
            u1, g1U, g1, rho1 = U_and_grad(e1, W)
            if j < n_leap - 1:
                p1 = p1 - step * g1U
        p1 = p1 - 0.5 * step * g1U
        dH = u1 + kin(p1) - H0
        acc = bool(onp.isfinite(dH) and onp.log(rng.uniform()) < -dH)
        if acc:
            e, u, gU, g, rho = e1, u1, g1U, g1, rho1
            n_acc += 1
            eps_acc_max = max(eps_acc_max, step)
        # STEP ADAPTATION (dual averaging on alpha = min(1, e^-dH)), restarted at every change of target;
        # it keeps adapting until the chain has held the EXACT target for W_ADAPT iterations, then freezes
        # at the averaged step. A frozen step is re-opened if acceptance over the last 25 iterations falls
        # below 0.25 (the exact target keeps stiffening as the chain approaches the data: run 2 thinned to
        # 2/20 at a step frozen 20 iterations after the switch). Run 1 froze at iteration 15 and stalled.
        alpha = float(min(1.0, onp.exp(-dH))) if onp.isfinite(dH) else 0.0
        recent = (recent + [acc])[-25:]
        if not frozen:
            da.update(alpha)
            if exact_from is not None and it - exact_from >= W_ADAPT:
                frozen = True
                print(f"  step frozen at {da.eps_bar:.4f} (dual-averaged) after {W_ADAPT} exact-target iterations", flush=True)
        elif len(recent) == 25 and sum(recent) < 0.25 * 25:
            frozen = False
            da.restart(da.eps_bar, explore=2.0)
            exact_from = it
            print(f"  acceptance {sum(recent)}/25: step adaptation re-opened", flush=True)
        w_new = weights(n_acc)
        if not onp.allclose(w_new, w):
            # the schedule interpolates in accepted samples, so w moves a little on almost every accept:
            # restart the adaptation only on a substantial change (or the switch to the exact target)
            switch = (w_new[0] == 1.0 and w[0] != 1.0)
            if switch or float(onp.abs(w_new - w_restart).max()) > 0.2:
                da.restart(da.eps_bar if da.t > 0 else da.eps, explore=2.0)
                w_restart = w_new
                frozen = False
                last_change = it
            if switch:
                exact_from = it
            w = w_new
            W = taper(w)
            Mk = mass(w, W)
            u, gU, g, rho = U_and_grad(e, W)
        sh_ = shells(e)
        hist.append(dict(it=it, acc=acc, dH=float(dH), U=u, eps=step, n_acc=n_acc, w=[float(v) for v in w],
                         r=[t[0] for t in sh_[0]], A=[t[1] for t in sh_[0]], t=time.time() - t0))
        print(f"it {it} acc {int(acc)} dH {float(dH):+.2f} U {u:.1f} eps {step:.4f}{'*' if frozen else ''} n_acc {n_acc} "
              f"r {' '.join(f'{t[0]:+.2f}' for t in sh_[0])} A {' '.join(f'{t[1]:.2f}' for t in sh_[0])} "
              f"({time.time() - t0:.0f}s)", flush=True)
        snap(it, e, g, rho, w, n_acc, sh_)
        json.dump(hist, open(RUNS / f"chunk_hmc_mosaic_{tag}.json", "w"))
        onp.save(RUNS / f"chunk_hmc_mosaic_{tag}_state.npy", onp.asarray(e))       # resumable


if __name__ == "__main__" and sys.argv[1] == "run":
    pin_pm_order(RUNS / f"chunk_hmc_mosaic_{sys.argv[8]}_pm_order.json",
                 (RUNS / f"chunk_hmc_mosaic_{sys.argv[8]}_state.npy").exists())
    run(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]),
        float(sys.argv[7]), sys.argv[8])


def smoke(C, B):
    """One forward + gradient at (C, B), twice (compile, then warm): time and per-GPU peak memory."""
    t0 = time.time()
    M_ = build(C, B)
    shape = M_["shape"]
    e = jax.random.normal(jax.random.PRNGKey(0), shape, DT)
    for rep in range(2):
        t1 = time.time()
        g, rho, cache = M_["forward"](e, keep=True)
        t2 = time.time()
        ge = M_["grad_through"](e, jnp.ones_like(g) / g.size, cache)
        jax.block_until_ready(ge)
        t3 = time.time()
        print(f"rep {rep}: forward {t2 - t1:.1f}s  gradient {t3 - t2:.1f}s  finite {bool(jnp.all(jnp.isfinite(ge)))}", flush=True)
        del cache
    peaks = [(d.memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30 for d in jax.local_devices()[:4]]
    print(f"peak GiB per GPU {['%.1f' % p for p in peaks]}; total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__" and sys.argv[1] == "smoke":
    smoke(int(sys.argv[2]), int(sys.argv[3]))
