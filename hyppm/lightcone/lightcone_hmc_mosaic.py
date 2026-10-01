"""Lightcone-native field-level HMC on the chunked split-gravity mosaic: an NCH x NCH x 1 plane of
cubic chunks (dx = 1.953 Mpc/h, the collapse tracer's calibration), observer at the centre, the data
the REDSHIFT-SPACE LIGHTCONE galaxy field of `lightcone_mosaic.py` -- each particle seen at the epoch
its distance from the observer equals the light-shell radius, radial RSD, radial FoG, the collapse
tracer evaluated on delta_L D(a_obs)/D(1).

Model: eps -> global FFT 2LPT ICs -> per-step long range from the analytic 2LPT density (as
`chunk_hmc_mosaic`) -> per chunk (pmap over 4 GPUs; NCH^2 chunks in STAGGERED groups of 4): BullFrog
N_P steps with the lightcone crossing selected per step bracket -> lightcone painting -> overlap-add.

Gradient: the reversible adjoint of `chunk_hmc_mosaic.back`, with cotangents INJECTED at every step
boundary. A particle crossing in bracket b at fraction t has
    xl = x_b + (x_b+1 - x_b) t,  pl = pi_b + (pi_b+1 - pi_b) t,  Dl = D_b + (D_b+1 - D_b) t,
t implicit in f(t) = |xl - obs| - r(Dl) = 0. With the painting's cotangents (gxl, gpl, gDl),
    gt = gxl.(dx) + gpl.(dpi) + gDl dD,   f_t = rhat.(dx) - r'(Dl) dD,   lam = -gt / f_t
    -> x_b+1 += t (gxl + lam rhat),  x_b += (1 - t)(gxl + lam rhat),  pi_b+1 += t gpl,  pi_b += (1 - t) gpl.
The reverse scan reconstructs (x_b, pi_b) exactly as the mosaic's adjoint does, so no history is stored.

Likelihood (ATLAS form, the window only through N^-1): the residual is whitened in REAL space,
h = (g - d) W(x) / sigma(x), sigma^2(x) = gbar(r) / (n_bar dx^3) (Poisson on the lightcone's own
expected abundance at that radius), W = 1 inside the observed sphere r <= R_obs, 0 outside; then the
multiscale taper acts on h: U_lik = (1/2N) sum_k wH T(k) |h_k|^2 (exact target: 1/2 sum_x h^2).
Start: the Wiener constrained realisation (user default), response calibrated through the lightcone
model and the window. Mass: 1 + F_lc(k) x (taper-matched ratio), F_lc = |R_h(k)|^2 / f_obs from the
same calibration (the lightcone's own Fisher, not the z = 0 box's).

    python lightcone_hmc_mosaic.py check C B        gradient vs central finite differences
    python lightcone_hmc_mosaic.py smoke C B        forward + gradient timing, peak memory
    python lightcone_hmc_mosaic.py run C B N_ITER L EPS N_SCALE TAG
Env: LH_NCH (4), LH_NP (16), LH_ROBS (0 = the in-plane half width), LH_OBSZ (0.5).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

os.environ.setdefault("LC_NP", os.environ.get("LH_NP", "16"))
pass  # (sys.path self-insert removed on promotion into hyppm, 2026-10-01)
from hyppm.lightcone import dist as DI  # noqa: E402
DI.init()
from hyppm.lightcone import prof as PF  # noqa: E402
from hyppm.lightcone import shard as SH  # noqa: E402                                           # LH_DIST=1: jax.distributed, before any device is touched
from hyppm.lightcone import chunk_hmc_mosaic as M  # noqa: E402
from hyppm.lightcone import lightcone_mosaic as LM  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

NCH = int(os.environ.get("LH_NCH", 4))
NP = int(os.environ.get("LH_NP", 16))
OBSZ = float(os.environ.get("LH_OBSZ", 0.5))
M.N_P = NP
DT, DX = M.DT, M.DX
NDEV = int(os.environ.get("LH_NDEV", 4))          # GPUs per chunk group (= per rank); 4 on Perlmutter
MAIN = DI.RANK == 0                                 # False on non-zero ranks of a multi-node run (no file writes)
NZA = int(os.environ.get("LH_NZ", 1))                # active chunks along z (the plane: 1)
# LH_RECOMPUTE=1: keep neither the per-group lightcone caches nor the IC windows between the forward and the
# gradient -- regenerate them group by group inside the gradient (+1 chunk forward per gradient). The caches
# are ~8 GB of host memory per group at C = 256; a 4 x 4 x 1 Gpc/h run holds 8 groups per node.
RECOMP = os.environ.get("LH_RECOMPUTE", "0") == "1"
def _gpu_mem():
    """the smallest local GPU's memory in bytes (0 if unknown)."""
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.split()
        return min(int(v) for v in out) * 2 ** 20
    except Exception:
        return 0


# DEVICE-RESIDENT mode (LH_DEVCACHE): full = IC windows, lightcone caches and window cotangents stay on the
# GPUs (>= 70 GiB GPUs); lite = the same but the IC windows are regenerated on the GPUs at each use instead of
# stored (40 GB GPUs); off = host mode. auto picks by GPU memory (the FFT-free plane only; checked in build).
_DC = os.environ.get("LH_DEVCACHE", "auto")         # auto: full on >= 70 GiB GPUs, lite on 40 GB; off = host mode
DEVMODE = ({"1": "full", "full": "full", "lite": "lite", "0": "off", "off": "off"}[_DC] if _DC != "auto" else
           ("full" if _gpu_mem() > 70 * 2 ** 30 else "lite" if _gpu_mem() > 38 * 2 ** 30 else "off"))
_MEMLEAN = "1" if DEVMODE != "off" else "0"
SERIAL = os.environ.get("LH_SERIAL_LEVELS", _MEMLEAN) == "1"   # one painting level at a time (GPU memory)
PV_CKPRE = os.environ.get("LH_PV_CKPRE", _MEMLEAN) == "1"      # paint adjoint: recompute the ladder prefix
PV_NZ = os.environ.get("LH_PV_NZ", "0") == "1"                 # paint adjoint: draw each level's FoG noise in turn
ROOT = os.environ.get("LH_ROOT", "illinois")        # lightcone crossing root finder: illinois | bisect
ABL = os.environ.get("LH_ABL", "")                   # gradient-check ablations only


def rprime(D, Dt, rt):
    """dr/dD of the piecewise-linear r(D) the selection bisects on: its SEGMENT slope (a smoothed
    table gradient differs at the per-cent level near knots and breaks the implicit derivative)."""
    return jax.vmap(jax.grad(lambda d: jnp.interp(d, Dt, rt)))(D)


def crossing_vjp(gxl, gpl, gDl, x0, p0, x1, p1, rh, rp, t, dD):
    """VJP of the lightcone crossing xl = x0 + (x1 - x0) t, pl = p0 + (p1 - p0) t, Dl = D0 + dD t with t
    implicit in |xl - obs| - r(Dl) = 0 (rh: the unit vector obs -> xl, rp = dr/dD at Dl). Returns the
    cotangents at (x0, p0, x1, p1)."""
    dx, dp = x1 - x0, p1 - p0
    gt = jnp.sum(gxl * dx, -1) + jnp.sum(gpl * dp, -1) + gDl * dD
    ft = jnp.sum(rh * dx, -1) - rp * dD
    lam = -gt / jnp.where(jnp.abs(ft) > 1e-12, ft, 1e-12)
    if ABL == "nolam":                                  # ablation: drop the implicit crossing-time term
        lam = 0.0 * lam
    jx = gxl + lam[:, None] * rh
    t3 = t[:, None]
    return (1 - t3) * jx, (1 - t3) * gpl, t3 * jx, t3 * gpl


def make_lc_chunk(C, B, cosmo, sched, src, T):
    """Per-chunk lightcone forward and its adjoint (built on make_chunk's step and painting pieces)."""
    CH = M.make_chunk(C, B, cosmo, sched, src)
    R = CH["raw"]
    L = CH["L"]
    n = L ** 3
    BOXL = L * DX
    ch = min(n, 2 ** 21)
    CONSTS = jnp.asarray(R["consts"], DT)
    allD = jnp.asarray(onp.asarray(sched["all_D"], dtype=onp.float64)[:NP + 1], DT)
    Dt, rt, aDpt = (jnp.asarray(T[k], DT) for k in ("D", "r", "aDp"))
    D1 = float(T["D1"])
    growth_is = lambda q, a, b: tuple(v.astype(DT) for v in M.driver.initial_state(cosmo, q, a, b, M.A_INI))
    sig = {l: float(R["sig_los"][l]) for l in M.LEVELS}

    def select(x0, p0, x1, p1, D0, D1_, st, obs, k):
        """bisection for the crossing in bracket [D0, D1_] (lightcone_mosaic.chunk's rule)."""
        xl, pl, Dl, tt, bb, found = st
        f = lambda t: jnp.linalg.norm(x0 + (x1 - x0) * t[:, None] - obs, axis=-1) - jnp.interp(D0 + (D1_ - D0) * t, Dt, rt)
        f1 = jnp.linalg.norm(x1 - obs, axis=-1) - jnp.interp(D1_ + 0.0 * x1[:, 0], Dt, rt)
        cross = (~found) & (f1 >= 0)

        if ROOT == "illinois":
            # regula falsi with the Illinois modification on the SAME f: 6 evaluations reach the float32
            # residual floor of 24 bisections, 2.9x cheaper (bench_lc_select.py)
            z = jnp.zeros(x0.shape[0], DT)
            sec = lambda lo, hi, flo, fhi: jnp.clip(jnp.where(fhi != flo, lo - flo * (hi - lo) / jnp.where(fhi != flo, fhi - flo, 1),
                                                              0.5 * (lo + hi)), lo, hi)

            def ill(_, c):
                lo, hi, flo, fhi, side = c
                t = sec(lo, hi, flo, fhi)
                ft = f(t)
                neg = ft < 0
                return (jnp.where(neg, t, lo), jnp.where(neg, hi, t),
                        jnp.where(neg, ft, jnp.where(side == 1, 0.5 * flo, flo)),
                        jnp.where(neg, jnp.where(side == -1, 0.5 * fhi, fhi), ft), jnp.where(neg, -1, 1).astype(jnp.int32))
            lo, hi, flo, fhi, _ = jax.lax.fori_loop(0, 6, ill, (z, z + 1, f(z), f1, jnp.zeros(x0.shape[0], jnp.int32)))
            t = sec(lo, hi, flo, fhi)
        else:
            def bis(_, lh):
                lo, hi = lh
                mid = 0.5 * (lo + hi)
                neg = f(mid) < 0
                return jnp.where(neg, mid, lo), jnp.where(neg, hi, mid)
            lo, hi = jax.lax.fori_loop(0, 24, bis, (jnp.zeros(x0.shape[0], DT), jnp.ones(x0.shape[0], DT)))
            t = 0.5 * (lo + hi)
        c3 = cross[:, None]
        return (jnp.where(c3, x0 + (x1 - x0) * t[:, None], xl), jnp.where(c3, p0 + (p1 - p0) * t[:, None], pl),
                jnp.where(cross, D0 + (D1_ - D0) * t, Dl), jnp.where(cross, t, tt), jnp.where(cross, k, bb),
                found | cross)

    nwin = L // FC + 2 * HCW
    s0 = FC * HCW - HF4

    def fwin(win):
        """the long-range force on the local grid from the step's coarse L0 potential window."""
        fine = M.lr.prolong_lagrange(win, FC, 5)[s0:s0 + L + 2 * HF4, s0:s0 + L + 2 * HF4, s0:s0 + L + 2 * HF4]
        return (-M.lr.grad4_fine(fine, DX)[:, HF4:-HF4, HF4:-HF4, HF4:-HF4]).astype(DT)

    def dynamics_lc(p1, p2, FL, q, obs):
        x0, pi0 = growth_is(q, p1, p2)
        st0 = (jnp.zeros_like(x0), jnp.zeros_like(pi0), jnp.zeros(n, DT), jnp.zeros(n, DT),
               jnp.full(n, -1, jnp.int32), jnp.zeros(n, bool))

        def body(carry, xs):
            x, pi, st = carry
            c, FLn, k = xs
            x1, pi1 = R["step"](x, pi, fwin(FLn), (c[0], c[1], c[2], c[3]))
            st = select(x, pi, x1, pi1, allD[k], allD[k + 1], st, obs, k)
            return (x1, pi1, st), None
        (x, pi, st), _ = jax.lax.scan(body, (x0, pi0, st0), (CONSTS, FL, jnp.arange(NP, dtype=jnp.int32)))
        return x, pi, st

    # ---- painting on the lightcone: radial RSD, radial FoG (fixed per-level Gaussian draws: the model
    # is deterministic), collapse tracer on delta_L D(a_obs)/D(1). Prefix once, one checkpointed part per level.
    def pos_rsd(xl, pl, Dl, obs):
        rv = xl - obs
        rh = rv / jnp.clip(jnp.linalg.norm(rv, axis=-1, keepdims=True), 1e-6)
        s = xl + jnp.sum(pl * rh, -1, keepdims=True) * jnp.interp(Dl, Dt, aDpt)[:, None] * rh
        return s, rh

    def level_part(o, sa, s, rh, own, nz, l):
        w = R["level_weight"](o, sa, own, l)
        return M.scatter_multi_scan(s + nz[:, None] * sig[l] * rh, w.reshape(-1, 1), L, BOXL, ch)[0].reshape((L,) * 3)
    lvl = {l: jax.checkpoint(lambda o, sa, s, rh, own, nz, _l=l: level_part(o, sa, s, rh, own, nz, _l)) for l in M.LEVELS}

    def fog_noise(key):
        return {l: jax.random.normal(jax.random.fold_in(key, l), (n,), DT) for l in M.LEVELS}

    def paint(xl, pl, Dl, dL, own, obs, key):
        s, rh = pos_rsd(xl, pl, Dl, obs)
        O, SA = R["prefix"](dL * (Dl / D1).reshape((L,) * 3))
        nzs = fog_noise(key)
        if not SERIAL:
            return sum(lvl[l](O[l], SA[l], s, rh, own, nzs[l]) for l in M.LEVELS)
        g = jnp.zeros((L,) * 3, DT)
        for l in M.LEVELS:
            o_l, sa_l, g = jax.lax.optimization_barrier((O[l], SA[l], g))
            g = g + lvl[l](o_l, sa_l, s, rh, own, nzs[l])
        return g

    def chunk_fwd(p1, p2, dL, FL, q, own, obs, key):
        x, pi, st = dynamics_lc(p1, p2, FL, q, obs)
        xl, pl, Dl, tt, bb, found = st
        g = paint(xl, pl, Dl, dL, own, obs, key)
        m = M.scatter_multi_scan(xl, own.reshape(-1, 1), L, BOXL, ch)[0].reshape((L,) * 3)
        return g, m, x, pi, xl, pl, Dl, tt, bb, jnp.sum(~found)

    def paint_vjp(xl, pl, Dl, dL, own, obs, key, gct):
        """cotangents of the painted field wrt (xl, pl, Dl, dL), level by level (memory as chunk_bwd)."""
        nzs = fog_noise(key) if not PV_NZ else None
        (s, rh), vjp_pos = jax.vjp(lambda a, b, c: pos_rsd(a, b, c, obs), xl, pl, Dl)
        pre = lambda d, D: R["prefix"](d * (D / D1).reshape((L,) * 3))
        (O, SA), vjp_pre = jax.vjp(jax.checkpoint(pre) if PV_CKPRE else pre, dL, Dl)
        gO, gSA = {}, {}
        gs, grh = jnp.zeros_like(s), jnp.zeros_like(rh)
        for l in M.LEVELS:
            o_l, sa_l = O[l], SA[l]
            if SERIAL:
                # the level adjoints are independent, so XLA overlaps them: ~5 x 3.3 GiB live at once (the chunk
                # backward's 19.9 GiB temporary). The barrier makes level l start after level l-1 has finished.
                o_l, sa_l, gs, grh = jax.lax.optimization_barrier((o_l, sa_l, gs, grh))
            nz_l = nzs[l] if not PV_NZ else jax.random.normal(jax.random.fold_in(key, l), (n,), DT) + 0.0 * gs[:, 0]
            _, vjp = jax.vjp(lambda o, sa, a, b, _l=l, _nz=nz_l: lvl[_l](o, sa, a, b, own, _nz), o_l, sa_l, s, rh)
            a, b, c, d = vjp(gct)
            gO[l], gSA[l], gs, grh = a, b, gs + c, grh + d
        gdL, gDl_pre = vjp_pre((gO, gSA))
        gxl, gpl, gDl = vjp_pos((gs, grh))
        return gxl, gpl, gDl + gDl_pre, gdL

    def back_lc(x, pi, FL, inj, obs):
        """reverse scan with per-boundary injections; returns cotangents at (x0, pi0) and FL."""
        gxl, gpl, gDl, xl, Dl, tt, bb = inj
        rv = xl - obs
        rh = rv / jnp.clip(jnp.linalg.norm(rv, axis=-1, keepdims=True), 1e-6)
        rp = rprime(Dl, Dt, rt)

        def body(carry, xs):
            x, pi, xb, pib = carry
            c, FLn, k = xs
            d1, d2, al, be = c[0], c[1], c[2], c[3]
            x_mid = x - d2 * pi
            A_, vjp = jax.vjp(lambda xm, w: R["acc"](xm, fwin(w)), x_mid, FLn)
            pi0 = (pi - be * A_) / al
            x0 = x_mid - d1 * pi0
            # the crossing injections of bracket k: its END (boundary k + 1) and START (boundary k)
            m = (bb == k).astype(DT)
            jx0, jp0, jx1, jp1 = crossing_vjp(gxl, gpl, gDl, x0, pi0, x, pi, rh, rp, tt, allD[k + 1] - allD[k])
            m3 = m[:, None]
            xb, pib = xb + m3 * jx1, pib + m3 * jp1
            pib1 = pib + d2 * xb
            gx, gF = vjp(pib1)
            xb_mid = xb + be * gx
            xb0, pib0 = xb_mid + m3 * jx0, al * pib1 + d1 * xb_mid + m3 * jp0
            return (x0, pi0, xb0, pib0), be * gF
        z = jnp.zeros_like(x)
        (_, _, xb, pib), gF = jax.lax.scan(body, (x, pi, z, z), (CONSTS, FL, jnp.arange(NP, dtype=jnp.int32)), reverse=True)
        return xb, pib, gF

    def chunk_bwd(p1, p2, dL, FL, x, pi, xl, pl, Dl, tt, bb, gct, q, own, obs, key):
        gxl, gpl, gDl, gdL = paint_vjp(xl, pl, Dl, dL, own, obs, key, gct)
        xb0, pib0, gFL = back_lc(x, pi, FL, (gxl, gpl, gDl, xl, Dl, tt, bb), obs)
        _, vjp_is = jax.vjp(lambda a, b: growth_is(q, a, b), p1, p2)
        gp1, gp2 = vjp_is((xb0, pib0))
        return gp1, gp2, gdL, gFL

    ax8 = (0, 0, 0, 0, None, None, 0, None)
    return dict(L=L, CH=CH, nwin=nwin,
                fwd=jax.pmap(chunk_fwd, in_axes=ax8, devices=DI.local_devices(NDEV), axis_name="gpu"),
                bwd=jax.pmap(chunk_bwd, in_axes=(0,) * 12 + (None, None, 0, None), devices=DI.local_devices(NDEV), axis_name="gpu"),
                raw=dict(chunk_fwd=chunk_fwd, chunk_bwd=chunk_bwd, paint=paint, dynamics_lc=dynamics_lc,
                         paint_vjp=paint_vjp, back_lc=back_lc, lvl=lvl, prefix=R["prefix"], pos_rsd=pos_rsd))


# long range = the split gravity's L0 potential (lightcone_big.py's production path): per window, the
# core-owned 2LPT deposit, Gaussian-smoothed (sigma = 1.8 F dx) and Lagrange-restricted LOCALLY on a
# zero-padded grid (exact: PADLR covers the smoothing + restriction reach), overlap-added into the global
# coarse grid; one periodic L0 solve per step; each chunk prolongs a coarse window (halo HCW) and takes
# the 4th-order gradient inside its step. Nothing fine and global is ever held.
FC, HCW, HF4, PADLR = 4, 4, 2, 48
SIG_LR = 1.8 * FC * DX
PAD = int(os.environ.get("LH_PAD", 0))              # super-box padding, chunks per side in x, y (0: periodic plane)
PADZ = int(os.environ.get("LH_PADZ", PAD))           # ... and in z


def make_lpt_coarse(T, BT, src):
    """Core-owned 2LPT deposits at every step's source epoch on cubic windows of T core cells (+ BT
    buffer), smoothed and restricted to the L0 grid locally: (N_P, (T + 2 BT + 2 PADLR) / FC)^3 each."""
    LT = T + 2 * BT
    assert (LT + 2 * PADLR) % FC == 0 and BT % FC == 0 and T % FC == 0
    ax = onp.arange(LT) * DX
    q = onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3).astype(onp.float32)
    own = onp.zeros((LT,) * 3, onp.float32)
    own[BT:BT + T, BT:BT + T, BT:BT + T] = 1.0
    SRC = jnp.asarray(src, DT)
    ch = min(LT ** 3, 2 ** 21)

    def dep(p1, p2, q, own):
        def one(de):
            d = M.scatter_multi_scan(q + de[0] * p1 + de[1] * p2, own.reshape(-1, 1), LT, LT * DX, ch)[0].reshape((LT,) * 3)
            return M.lr.restrict_lagrange(M.lr.gaussian_fine(jnp.pad(d, PADLR), SIG_LR, DX), FC, 5)
        return jax.lax.map(one, SRC)

    def dep_bwd(p1, p2, gd, q, own):
        return jax.vjp(lambda a, b: dep(a, b, q, own), p1, p2)[1](gd)
    return dict(L=LT, Lc=(LT + 2 * PADLR) // FC, q=jnp.asarray(q), own=jnp.asarray(own.reshape(-1)),
                fwd=jax.pmap(dep, in_axes=(0, 0, None, None), devices=DI.local_devices(NDEV), axis_name="gpu"),
                bwd=jax.pmap(dep_bwd, in_axes=(0, 0, 0, None, None), devices=DI.local_devices(NDEV), axis_name="gpu"))


def light_global(C, cosmo, nxy, nz):
    """make_global's schedule, source epochs and k-grid only: its FFT-IC arrays (T, 1/k^2 on GPU 0, ~9 GB at
    2048^2 x 512) are not needed by the FFT-free ICs. K on the host, float32."""
    shape = (nxy * C, nxy * C, nz * C)
    KX, KY, KZ = M.kgrid(shape, DX)
    K = onp.sqrt(onp.asarray(KX, onp.float32) ** 2 + onp.asarray(KY, onp.float32) ** 2 + onp.asarray(KZ, onp.float32) ** 2)
    sched = M.driver.bullfrog_schedule(cosmo, M.A_INI, M.A_END, NP)
    a_tab = onp.geomspace(M.A_INI, M.A_END, 4000)
    D_tab = onp.asarray([float(cosmo.Dplus(a)) for a in a_tab])
    src = []
    for n in range(NP):
        Ds = float(sched["all_D"][n] + sched["ddrift1"][n])
        src.append((Ds, float(M.forcesplit.growth_E(cosmo, float(onp.interp(Ds, D_tab, a_tab))))))
    return dict(shape=shape, sched=sched, src=src, K=K, kvb=(KX, KY, KZ), ics=None)


def window_idx(lo, n, shape):
    return [(lo[a] + onp.arange(n)) % shape[a] for a in range(3)]


def build(C, B, seed=0, frame=None):
    """NCH x NCH x 1 ACTIVE chunks (dynamics, lightcone, galaxies). PAD = 0: the periodic plane (the
    prior domain is the active region itself). PAD > 0: a periodic SUPER-BOX of (NCH + 2 PAD) C x
    (NCH + 2 PAD) C x (1 + 2 PADZ) C cells around them (PHASE_RESULTS sec 32's geometry): the prior
    and the long-range 2LPT source cover the whole super-box, the dynamics only the active chunks,
    whose buffers take real (non-periodic) neighbours -- periodic images sit >= PAD chunks away."""
    pk = M.gf.load_pk()
    cosmo = M.hc.build_cosmo()
    NXC, NZC = NCH + 2 * PAD, NZA + 2 * PADZ
    if os.environ.get("LH_IC", "fft") == "fftfree":
        G = light_global(C, cosmo, NXC, NZC)
    else:
        G = M.make_global(C, pk, cosmo, nz_chunks=NZC, nxy_chunks=NXC)
    T = LM.tables(cosmo, M)
    LC = make_lc_chunk(C, B, cosmo, G["sched"], G["src"], T)
    CH = LC["CH"]
    shape = G["shape"]
    L = LC["L"]
    chunks = [(PAD + i, PAD + j, PADZ + kz) for i in range(NCH) for j in range(NCH) for kz in range(NZA)]
    # the fine-grid frame: the whole box (single process; LH_DIST round-robin), or this rank's x-slab of whole
    # chunk columns plus a halo (LH_SHARD): then only the chunks whose cores lie in the slab are evolved here
    SHARD = frame is not None and frame.sharded
    if frame is None:
        frame = SH.GlobalFrame(shape)
    if SHARD:
        assert PAD == 0 and PADZ == 0 and os.environ.get("LH_IC", "fft") == "fftfree", "sharded: FFT-free plane only"
        chunks = [c for c in chunks if frame.x0 <= c[0] * C < frame.x0 + frame.nx]
    mine = (lambda v: list(v)) if SHARD else DI.mine
    assert len(chunks) % NDEV == 0 and jax.local_device_count() >= NDEV
    groups = mine([chunks[i:i + NDEV] for i in range(0, len(chunks), NDEV)])     # THIS rank's groups
    chunks = [c for g in groups for c in g]
    lshape = frame.lshape                                  # the fine arrays this rank holds
    cshape = tuple(n_ // FC for n_ in shape)
    ravel = lambda idx, shp=shape: jnp.asarray(onp.ravel_multi_index(onp.meshgrid(*idx, indexing="ij"), shp).reshape(-1))
    fidx = onp.int32 if onp.prod(lshape) < 2 ** 31 else onp.int64
    flat = {c: frame.ravel((c[0] * C - B, c[1] * C - B, c[2] * C - B), L).astype(fidx) for c in chunks}
    obs_g = onp.array([0.5 * shape[0] * DX, 0.5 * shape[1] * DX, (PADZ + OBSZ * NZA) * C * DX])
    obs_loc = {c: jnp.asarray(obs_g - onp.array([(c[0] * C - B) * DX, (c[1] * C - B) * DX, (c[2] * C - B) * DX]), DT)
               for c in chunks}
    QO = (jnp.asarray(CH["q_host"]), jnp.asarray(CH["own_host"]))
    key = jax.random.PRNGKey(777)                      # the FoG draws: fixed, part of the model
    N = int(onp.prod(shape))
    fl_grp = [onp.stack([flat[c] for c in grp]) for grp in groups]                 # (4, L^3) each, host

    # the long-range source windows: the active chunks themselves on the periodic plane, 4 cubic tiles of
    # NZ cells on a super-box (one pmap group). Each gives its smoothed, restricted coarse deposit on a
    # coarse window starting at (fine origin - PADLR) / FC.
    if PAD == 0 and PADZ == 0:
        LP = make_lpt_coarse(C, B, G["src"])
        lp_orig = [[(c[0] * C - B, c[1] * C - B, c[2] * C - B) for c in grp] for grp in groups]
    else:
        Tt = shape[2]
        assert shape[0] % Tt == 0 and shape[1] % Tt == 0, (shape, Tt)
        tiles = [(tx, ty) for tx in range(shape[0] // Tt) for ty in range(shape[1] // Tt)]
        assert len(tiles) % NDEV == 0, (shape, Tt, len(tiles))
        LP = make_lpt_coarse(Tt, B, G["src"])
        lp_orig = [[(t[0] * Tt - B, t[1] * Tt - B, -B) for t in tiles[i:i + NDEV]] for i in range(0, len(tiles), NDEV)]
    lp_grp = fl_grp if (PAD == 0 and PADZ == 0) else [onp.stack([frame.ravel(o, LP["L"]).astype(fidx) for o in grp]) for grp in lp_orig]
    for grp in lp_orig:
        for o in grp:
            assert all((v - PADLR) % FC == 0 for v in o), o
    lpc_grp = [jnp.stack([ravel(window_idx(tuple((v - PADLR) // FC for v in o), LP["Lc"], cshape), cshape)
                          for o in grp]).astype(jnp.int32) for grp in lp_orig]
    # each active chunk's coarse potential window (halo HCW coarse cells)
    for c in chunks:
        assert all((v * C - B) % FC == 0 for v in c)
    pw_grp = [jnp.stack([ravel(window_idx(tuple((v * C - B) // FC - HCW for v in c), LC["nwin"], cshape), cshape)
                         for c in grp]).astype(jnp.int32) for grp in groups]
    print(f"[build] prior domain {shape} cells = {onp.asarray(shape) * DX} Mpc/h; active {NCH}x{NCH}x1 chunks of "
          f"{C} (+{B}) at chunk offset ({PAD},{PAD},{PADZ}); long-range source on {len(lp_grp) * NDEV} "
          f"windows of {LP['L']}^3", flush=True)

    def make_io(Lw, gshape=lshape):
        N = int(onp.prod(gshape))
        @jax.jit
        def ext(f, fl):
            """global (..., NX, NY, NZ) -> (4, ..., Lw, Lw, Lw) windows of one group (one gather)."""
            lead = f.shape[:-3]
            out = jnp.moveaxis(f.reshape(lead + (N,))[..., fl], -2, 0)
            return out.reshape((NDEV,) + lead + (Lw, Lw, Lw))

        @jax.jit
        def plc(out, loc, fl):
            """overlap-ADD one group's windows into the global (..., NX, NY, NZ) (ext's adjoint)."""
            lead = loc.shape[1:-3]
            locf = jnp.moveaxis(jnp.asarray(loc, out.dtype).reshape((NDEV,) + lead + (Lw ** 3,)), 0, -2)
            return out.reshape(lead + (N,)).at[..., fl].add(locf).reshape(out.shape)
        parts = lambda p, fl: jnp.moveaxis(ext(p, fl), 1, -1).reshape(NDEV, Lw ** 3, 3)
        unparts = lambda gp: jnp.moveaxis(jnp.asarray(gp).reshape(NDEV, Lw, Lw, Lw, 3), -1, 1)
        return ext, plc, parts, unparts
    ext, plc, parts, unparts = make_io(L)
    ext_t, plc_t, parts_t, unparts_t = make_io(LP["L"])
    ext_lc, plc_lc, _, _ = make_io(LP["Lc"], cshape)            # coarse source windows
    ext_pw, plc_pw, _, _ = make_io(LC["nwin"], cshape)          # coarse potential windows
    OBS = [jnp.stack([obs_loc[c] for c in grp]) for grp in groups]
    ics_j = jax.jit(G["ics"]) if G["ics"] is not None else None
    # one periodic L0 solve per step; the fixed-count map is symmetric, so its VJP is the same solve
    solve_all = jax.jit(lambda acc: jax.lax.map(lambda r: M.lr.solve_periodic(r, FC * DX, 2, 2), acc))
    ics_vjp = jax.jit(lambda e, a, b, c: jax.vjp(G["ics"], e)[1]((a, b, c))[0]) if G["ics"] is not None else None
    dev0 = jax.local_devices()[0]
    devs = jax.local_devices()[:NDEV]
    if DI.NPROC > 1:
        # multi-process: a device_put into a PmapSharding is treated as a possible cross-host transfer and
        # rejected ("pmap doesn't use OpSharding"); per-shard placement onto the LOCAL GPUs is purely local
        sh = lambda a: jax.device_put_sharded([a[i] for i in range(NDEV)], devs)
    else:
        sh = lambda a: jax.device_put(a, jax.sharding.PmapSharding.default(a.shape, 0, devs))   # (4, ...) -> one per GPU
    to0 = lambda a: jax.device_put(a, dev0)

    # observed-region geometry on the global grid: distance from the observer (true offsets inside the
    # active slab), and the active z slab itself (the whole z range on the periodic plane)
    r_glob = slab = active = None
    if not SHARD:                                          # the sharded driver builds its own (owned slab) geometry
        X = [(onp.arange(n_) + 0.5) * DX - o for n_, o in zip(shape, obs_g)]
        X = [x_.astype(onp.float32) for x_ in X]
        r_glob = onp.sqrt(X[0][:, None, None] ** 2 + X[1][None, :, None] ** 2 + X[2][None, None, :] ** 2)   # float32
        zc = onp.arange(shape[2])
        slab = onp.broadcast_to(((zc >= PADZ * C) & (zc < (PADZ + NZA) * C))[None, None, :], shape)
        active = onp.zeros(shape, bool)
        active[PAD * C:(PAD + NCH) * C, PAD * C:(PAD + NCH) * C, PADZ * C:(PADZ + NZA) * C] = True

    # GPU memory: a chunk's backward wants one ~20 GiB temporary (L = 320), so the global fine fields
    # (ICs, galaxy/matter fields, IC cotangents) and the per-group lightcone caches live in HOST memory; the
    # fine-window gathers and overlap-adds run on the CPU backend (the same jitted ext/plc, placed by
    # their inputs). Only the coarse L0 grids stay on GPU 0. LH_HOST=0 keeps everything on GPU 0 (small C).
    host_mode = os.environ.get("LH_HOST", "1") == "1"
    cpu = jax.local_devices(backend="cpu")[0]
    toH = (lambda a: jax.device_put(a, cpu)) if host_mode else to0
    fl_H = [toH(f) for f in fl_grp]
    lp_H = [toH(f) for f in lp_grp]
    park = (lambda t: tuple(onp.asarray(v) for v in t)) if host_mode else (lambda t: t)

    # ---- the initial conditions, as per-group windows. LH_IC=fft: one global FFT synthesis (GPU 0), windows
    # cut from it. LH_IC=fftfree: the chunked FFT-free two-level synthesis (fftfree_ic_chunked.py) -- no
    # global fine field, no FFT; its adjoint takes the per-window cotangents directly.
    IC_MODE = os.environ.get("LH_IC", "fft")
    plane = PAD == 0 and PADZ == 0
    icf = {}
    tp = lambda p: jnp.moveaxis(jnp.asarray(p), 1, -1).reshape(NDEV, L ** 3, 3)

    # DEVICE-RESIDENT mode (LH_DEVCACHE, auto on >= 70 GiB GPUs, FFT-free plane): the IC windows, the
    # lightcone caches and the window cotangents stay on the group's GPUs between the forward and the
    # adjoint (no host round trips, no regeneration, no lightcone re-run); host mode is the 40 GB fallback
    def _dev_mem():
        try:
            v = min(int((d.memory_stats() or {}).get("bytes_limit", 0)) for d in devs)
            if v > 0:
                return v
            import subprocess
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.split()
            return min(int(v) for v in out) * 2 ** 20
        except Exception:
            return 0
    DEVC = DEVMODE != "off" and IC_MODE == "fftfree" and plane
    DEVFULL = DEVC and DEVMODE == "full"
    if DI.RANK == 0:
        print(f"[build] device-resident mode: {DEVMODE if DEVC else 'off'} (GPU {_dev_mem() / 2 ** 30:.0f} GiB); "
              f"serial paint levels {SERIAL}, prefix recompute {PV_CKPRE}", flush=True)
    unparts_p = jax.pmap(lambda gp: jnp.moveaxis(gp.reshape(L, L, L, 3), -1, 0), devices=devs, axis_name="gpu")
    add_p = jax.pmap(lambda a, b: a + b, devices=devs, axis_name="gpu")
    core_p = jax.pmap(lambda d: d[B:B + C, B:B + C, B:B + C], devices=devs, axis_name="gpu")
    _sh0 = sh

    def sh(a):
        # already one window per GPU (a pmap output). NOT an isinstance(PmapSharding) test: under jax.distributed
        # a pmap output carries another sharding type, and re-sharding it crashed the 4-node smoke (59055796)
        if isinstance(a, jax.Array) and len(a.sharding.device_set) == NDEV:
            return a
        return _sh0(a)

    # this rank's chunk groups (all of them unless LH_DIST): every loop below runs over these, and the host
    # sums over groups are completed by DI.allreduce
    fl_L, pw_L, OBS_L, lpc_L, lp_L, grp_L = fl_H, pw_grp, OBS, lpc_grp, lp_H, groups    # already this rank's
    ar_dev = lambda a: to0(jnp.asarray(DI.allreduce(onp.asarray(a)))) if DI.NPROC > 1 else a
    # fine outputs: sharded -> fold the halo back onto the owners; round-robin -> sum over ranks
    fold = (lambda a: toH(jnp.asarray(frame.post(onp.asarray(a))))) if SHARD else \
        ((lambda a: toH(jnp.asarray(DI.allreduce(onp.asarray(a))))) if DI.NPROC > 1 else (lambda a: a))
    unfold = (lambda a: toH(jnp.asarray(frame.pre(onp.asarray(a))))) if SHARD else (lambda a: toH(a))
    last = {}

    def own_dL(pairs):
        """delta_L on the cells this rank owns (sharded: its x-slab; else the global box, summed over ranks),
        assembled from the chunk cores of the IC windows -- the diagnostics' copy, no extra IC synthesis."""
        out = onp.zeros((frame.nx,) + shape[1:] if SHARD else shape, onp.float32)
        for grp, DLw in pairs:
            if DLw.shape[-1] == C:                          # already the cores (device mode's forward)
                DLc = onp.asarray(DLw)
            else:
                DLc = onp.asarray(core_p(DLw)) if DEVC else onp.asarray(DLw)[:, B:B + C, B:B + C, B:B + C]
            for i, c in enumerate(grp):
                x = c[0] * C - (frame.x0 if SHARD else 0)
                out[x:x + C, c[1] * C:(c[1] + 1) * C, c[2] * C:(c[2] + 1) * C] = DLc[i]
        return out if SHARD else DI.allreduce(out)

    def ic_groups(eps):
        """(per LOCAL group (P1 (4, L^3, 3), P2, DLw (4, L, L, L)), cache for the adjoint)."""
        if IC_MODE == "fftfree":
            assert plane, "the chunked FFT-free ICs are wired for the periodic plane only (so far)"
            if "m" not in icf:
                from hyppm.ic import fftfree_ic_chunked as FIC
                icf["m"] = FIC.make(C, B, frame, chunks, DX, mk_io=make_io, sh=sh, to0=to0, toH=toH,
                                    round_robin=not SHARD)
            if DEVC:
                return icf["m"]["forward"](eps, keep_windows=DEVFULL, device=True)
            outs, icc = icf["m"]["forward"](eps, keep_windows=not RECOMP)
            return ([(tp(p1), tp(p2), dl) for dl, p1, p2 in outs] if outs is not None else None), icc
        dL, p1, p2 = (toH(v) for v in ics_j(to0(eps)))
        return (None if RECOMP else [(parts(p1, fl), parts(p2, fl), ext(dL, fl)) for fl in fl_L]), (dL, p1, p2)

    def ic_window(eps, i, icc):
        """local group i's IC windows, regenerated (LH_RECOMPUTE)."""
        if IC_MODE == "fftfree" and DEVC:
            return icf["m"]["group_windows_dev"](eps, i, icc)
        if IC_MODE == "fftfree":
            dl, p1, p2 = icf["m"]["group_windows"](eps, i, icc)
            return tp(p1), tp(p2), dl
        dL, p1, p2 = icc
        return parts(p1, fl_L[i]), parts(p2, fl_L[i]), ext(dL, fl_L[i])

    def forward(eps, keep=False):
        PF.reset()
        eps = unfold(eps)                                  # sharded: the halo-extended noise
        PF.mark("f.unfold", eps)
        Wg, icc = ic_groups(eps)
        PF.mark("f.ic_coarse", icc)
        win = (lambda i: Wg[i]) if Wg is not None else (lambda i: ic_window(eps, i, icc))
        acc = to0(jnp.zeros((NP,) + cshape, DT))
        if plane:                                           # the source windows ARE the chunk windows
            for i, flc in enumerate(lpc_L):
                P1, P2, _ = win(i)
                PF.mark("f.icwin", P1, P2)
                acc = plc_lc(acc, to0(LP["fwd"](sh(P1), sh(P2), LP["q"], LP["own"])), flc)
                PF.mark("f.lp", acc)
        else:
            _, p1g, p2g = icc
            for fl, flc in zip(lp_L, lpc_L):
                acc = plc_lc(acc, to0(LP["fwd"](sh(parts_t(p1g, fl)), sh(parts_t(p2g, fl)), LP["q"], LP["own"])), flc)
        PHI = solve_all(ar_dev(acc))
        PF.mark("f.solve", PHI)
        del acc
        g = toH(jnp.zeros(lshape, DT))
        m = toH(jnp.zeros(lshape, DT))
        cache, nmiss, dls = [], 0, []
        for i, (fl, pw, ob) in enumerate(zip(fl_L, pw_L, OBS_L)):
            P1, P2, DLw = win(i)
            PF.mark("f.icwin", P1, P2, DLw)
            dls.append((grp_L[i], core_p(DLw) if DEVC else DLw))
            out = LC["fwd"](sh(P1), sh(P2), sh(DLw), sh(ext_pw(PHI, pw)), *QO, sh(ob), key)
            PF.mark("f.lc", out)
            g = plc(g, toH(out[0]), fl)
            m = plc(m, toH(out[1]), fl)
            PF.mark("f.plc", g, m)
            nmiss += int(onp.asarray(out[9]).sum())
            if keep and (DEVC or not RECOMP):
                cache.append(tuple(out[2:9]) if DEVC else park(out[2:9]))     # x, pi, xl, pl, Dl, tt, bb
            del out
            PF.mark("f.misc")
        nmiss = int(DI.allreduce_scalar(nmiss))
        assert nmiss == 0, f"{nmiss} particles never crossed the light shell"
        g, m = fold(g), fold(m)
        PF.mark("f.fold", g, m)
        last["dL"] = own_dL(dls)
        del dls
        PF.mark("f.own_dL")
        if not host_mode:
            g, m = to0(g), to0(m)
        return (g, m, (PHI, cache, Wg, icc, eps)) if keep else (g, m)

    def grad_through(eps, gct_global, cache):
        PHI, cc, Wg, icc, eps = cache                      # eps: the (halo-extended) noise of the forward
        win = (lambda i: Wg[i]) if Wg is not None else (lambda i: ic_window(eps, i, icc))
        PF.reset()
        gct_global = unfold(gct_global)
        PF.mark("b.unfold", gct_global)
        gPHI = to0(jnp.zeros((NP,) + cshape, DT))
        gW = []
        for i, (fl, pw, ob) in enumerate(zip(fl_L, pw_L, OBS_L)):
            P1, P2, DLw = win(i)
            PF.mark("b.icwin", P1, P2, DLw)
            if RECOMP and not DEVC:                         # regenerate this group's lightcone cache
                st = LC["fwd"](sh(P1), sh(P2), sh(DLw), sh(ext_pw(PHI, pw)), *QO, sh(ob), key)[2:9]
            else:
                st = tuple(sh(v) for v in cc[i])
                cc[i] = None                                # frees the GPU-resident cache as the adjoint goes
            PF.mark("b.lc_fwd", st)
            gx = sh(ext(gct_global, fl))
            PF.mark("b.ext", gx)
            gp1, gp2, gdL, gpw = LC["bwd"](sh(P1), sh(P2), sh(DLw), sh(ext_pw(PHI, pw)),
                                           *st, gx, *QO, sh(ob), key)
            PF.mark("b.lc_bwd", gp1, gp2, gdL, gpw)
            del st, gx
            # window form straight away (the IC adjoint's layout): one copy per group, not three
            gW.append([unparts_p(gp1), unparts_p(gp2), gdL] if DEVC else [toH(unparts(toH(gp1))), toH(unparts(toH(gp2))), toH(gdL)])
            gPHI = plc_pw(gPHI, to0(gpw), pw)
            PF.mark("b.toH", gW[-1], gPHI)
            del gp1, gp2, gdL, gpw
        gacc = solve_all(ar_dev(gPHI))                      # symmetric solve: its own adjoint
        PF.mark("b.solve", gacc)
        del gPHI
        extra1 = extra2 = None
        if plane:
            for i, flc in enumerate(lpc_L):
                P1, P2, _ = win(i)
                PF.mark("b.icwin", P1, P2)
                a1, a2 = LP["bwd"](sh(P1), sh(P2), sh(ext_lc(gacc, flc)), LP["q"], LP["own"])
                PF.mark("b.lp", a1, a2)
                if DEVC:
                    gW[i][0], gW[i][1] = add_p(gW[i][0], unparts_p(a1)), add_p(gW[i][1], unparts_p(a2))
                else:
                    gW[i][0] = gW[i][0] + toH(unparts(toH(a1)))
                    gW[i][1] = gW[i][1] + toH(unparts(toH(a2)))
                PF.mark("b.lp_add", gW[i][0], gW[i][1])
        else:
            _, p1g, p2g = icc
            extra1 = toH(jnp.zeros((3,) + lshape, DT))
            extra2 = toH(jnp.zeros((3,) + lshape, DT))
            for fl, flc in zip(lp_L, lpc_L):
                a1, a2 = LP["bwd"](sh(parts_t(p1g, fl)), sh(parts_t(p2g, fl)), sh(ext_lc(gacc, flc)), LP["q"], LP["own"])
                extra1 = plc_t(extra1, unparts_t(toH(a1)), fl)
                extra2 = plc_t(extra2, unparts_t(toH(a2)), fl)
        if IC_MODE == "fftfree":
            gouts = [(gd, g1, g2) for g1, g2, gd in gW]
            del gW
            ge = icf["m"]["adjoint"](eps, gouts, icc, device=DEVC)     # consumes gouts in place
            PF.mark("b.ic_adjoint", ge)
            ge = fold(ge)
            PF.mark("b.fold", ge)
            return ge
        gp1g = toH(jnp.zeros((3,) + lshape, DT)) if extra1 is None else extra1
        gp2g = toH(jnp.zeros((3,) + lshape, DT)) if extra2 is None else extra2
        gdLg = toH(jnp.zeros(lshape, DT))
        for (g1, g2, gd), fl in zip(gW, fl_L):
            gp1g = plc(gp1g, unparts(g1), fl)
            gp2g = plc(gp2g, unparts(g2), fl)
            gdLg = plc(gdLg, gd, fl)
        gdLg, gp1g, gp2g = fold(gdLg), fold(gp1g), fold(gp2g)
        return toH(ics_vjp(to0(eps), to0(gdLg), to0(gp1g), to0(gp2g)))

    def ics_global(e):
        """(delta_L global, None, None) for diagnostics; FFT-free: assembled from the chunk cores."""
        if IC_MODE != "fftfree":
            return tuple(toH(v) for v in ics_j(to0(e)))
        e = unfold(e)
        Wg, icc = ic_groups(e)
        return own_dL([(grp, Wg[gi][2] if Wg is not None else ic_window(e, gi, icc)[2]) for gi, grp in enumerate(grp_L)]), None, None

    return dict(G=G, T=T, forward=forward, grad_through=grad_through, shape=shape, r=r_glob, obs=obs_g,
                frame=frame, chunks=chunks, last_dL=lambda: last.get("dL"),
                ics=ics_global, slab=slab, active=active, ic_groups=ic_groups,
                ic_adjoint=lambda e, gW, icc: icf["m"]["adjoint"](e, [(gd, unparts(g1), unparts(g2)) for g1, g2, gd in gW], icc))


def check(C, B):
    Mdl = build(C, B)
    shape = Mdl["shape"]
    eps = jax.random.normal(jax.random.PRNGKey(0), shape, DT)
    tgt = jax.random.normal(jax.random.PRNGKey(1), shape, DT)
    loss = lambda e: float(jnp.sum(Mdl["forward"](e)[0] * tgt))
    t0 = time.time()
    g, m, cache = Mdl["forward"](eps, keep=True)
    t1 = time.time()
    ge = Mdl["grad_through"](eps, tgt, cache)
    t2 = time.time()
    print(f"forward {t1 - t0:.1f}s  gradient {t2 - t1:.1f}s (with compile); galaxy mean {float(g.mean()):.4f} "
          f"std {float(g.std()):.4f}; lightcone mass {float(m.sum()):.6e} expected {onp.prod(shape):.6e}", flush=True)
    v = jax.random.normal(jax.random.PRNGKey(2), shape, DT)
    an = float(jnp.vdot(ge, v))
    for h in tuple(float(x) for x in os.environ.get("LH_CHECK_H", "3e-2,1e-2,3e-3").split(",")):
        fd = (loss(eps + h * v) - loss(eps - h * v)) / (2 * h)
        print(f"C {C} B {B} NCH {NCH} N_P {NP}: directional FD (h={h}) {fd:.6e}  adjoint {an:.6e}  "
              f"rel {abs(fd - an) / abs(fd):.2e}", flush=True)


def smoke(C, B):
    Mdl = build(C, B)
    shape = Mdl["shape"]
    e = jax.random.normal(jax.random.PRNGKey(0), shape, DT)
    for rep in range(2):
        t1 = time.time()
        g, m, cache = Mdl["forward"](e, keep=True)
        t2 = time.time()
        ge = Mdl["grad_through"](e, jnp.ones_like(g) / g.size, cache)
        jax.block_until_ready(ge)
        print(f"rep {rep}: forward {t2 - t1:.1f}s  gradient {time.time() - t2:.1f}s  finite {bool(jnp.all(jnp.isfinite(ge)))}",
              flush=True)
        del cache
    peaks = [(d.memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30 for d in jax.local_devices()[:NDEV]]
    print(f"peak GiB per GPU {['%.1f' % p for p in peaks]}", flush=True)


if __name__ == "__main__" and sys.argv[1] in ("check", "smoke"):
    {"check": check, "smoke": smoke}[sys.argv[1]](int(sys.argv[2]), int(sys.argv[3]))


# ============================================================================= HMC
RUNS = M.RUNS


def radial_profile(g, r, edges):
    idx = onp.clip(onp.digitize(r, edges) - 1, 0, len(edges) - 2)
    s = onp.bincount(idx.ravel(), onp.asarray(g, dtype=onp.float64).ravel(), len(edges) - 1)
    c = onp.bincount(idx.ravel(), None, len(edges) - 1)
    return s / onp.maximum(c, 1), idx


LH_MASS = os.environ.get("LH_MASS", "sandwich" if PAD or PADZ else "diag")   # sandwich | diag
# PCG counts: with the probe-measured mass the residual is 1.5e-4 at n = 10, 1.5e-6 at n = 20, 1.5e-7 at n = 50
# (C = 64 super-box); the velocity residual sets the energy error quadratically (PHASE_RESULTS sec 31)
CG_V, CG_K = int(os.environ.get("LH_CG_V", 20)), int(os.environ.get("LH_CG_K", 50))
BLOCK_EVERY = int(os.environ.get("LH_BLOCK_EVERY", 2 if PAD or PADZ else 0))  # every k-th iteration: unobserved block
BLOCK_NLEAP = int(os.environ.get("LH_BLOCK_NLEAP", 10))
BLOCK_EPS0 = float(os.environ.get("LH_BLOCK_EPS0", 0.02))


def tukey(n, alpha=0.25):
    x = (onp.arange(n) + 0.5) / n
    w = onp.ones(n)
    e = alpha / 2
    lo, hi = x < e, x > 1 - e
    w[lo] = 0.5 * (1 - onp.cos(onp.pi * x[lo] / e))
    w[hi] = 0.5 * (1 - onp.cos(onp.pi * (1 - x[hi]) / e))
    return w


def run(C, B, n_iter, n_leap, eps_step, n_scale, tag, seed=0):
    from hyppm.inference import ms_blur as MB
    Mdl = build(C, B, seed)
    if os.environ.get("LH_HOST", "1") == "1":
        # everything above the model (likelihood FFTs, noise weights, data, optimizer/sampler vectors,
        # diagnostics) on the CPU backend: GPU 0 must keep ~20 GiB free for its chunk's adjoint
        jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
    if not MAIN:                                     # multi-node: ranks > 0 compute in lockstep, write nothing
        sys.stdout = open(os.devnull, "w")
    shape, K = Mdl["shape"], onp.asarray(Mdl["G"]["K"], onp.float32)
    N = int(onp.prod(shape))
    KX, KY, KZ = Mdl["G"]["kvb"]
    wH = onp.full(K.shape, 2.0, onp.float32)
    wH[..., 0] = 1.0
    if shape[2] % 2 == 0:
        wH[..., -1] = 1.0
    wHj = jnp.asarray(wH, DT)
    if os.environ.get("LH_FFT_GPU", "0") == "1":
        # the run-level FFTs on GPU 0, transiently (the model's chunk work is not running then): at
        # 2048^2 x 512 a CPU FFT costs ~a minute and an iteration needs ~8 of them
        _d0, _cpu = jax.local_devices()[0], jax.local_devices(backend="cpu")[0]
        rf = lambda x: jax.device_put(jnp.fft.rfftn(jax.device_put(x, _d0)), _cpu)
        irf = lambda X: jax.device_put(jnp.fft.irfftn(jax.device_put(X, _d0), s=shape).astype(DT), _cpu)
    else:
        rf = jnp.fft.rfftn
        irf = lambda X: jnp.fft.irfftn(X, s=shape).astype(DT)
    r = Mdl["r"]
    R_obs = float(os.environ.get("LH_ROBS", 0)) or 0.5 * NCH * C * DX
    mask = (r <= R_obs) & Mdl["slab"]
    f_obs = float(mask.mean())
    Wj = jnp.asarray(mask, DT)
    act = Mdl["active"]
    t0 = time.time()
    out_dir = RUNS / f"lightcone_hmc_mosaic_{tag}" / ("" if MAIN else f"rank{DI.RANK}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- calibration draws (data-independent): the lightcone's expected abundance gbar(r) over the
    # ACTIVE region, then the whitened response R_h(k) through the window (noise, start and mass)
    n_cal = int(os.environ.get("LH_NCAL", 3))
    edges = onp.linspace(0.0, r[act].max() * 1.0001, 81)
    cal = []
    prof = 0.0
    for i in range(n_cal):
        e = jax.random.normal(jax.random.PRNGKey(4242 + i), shape, DT)
        g = onp.asarray(Mdl["forward"](e)[0])
        p_, _ = radial_profile(g[act], r[act], edges)
        prof = prof + p_ / n_cal
        cal.append((g, onp.asarray(rf(e))))
    idx = onp.clip(onp.digitize(r, edges) - 1, 0, len(edges) - 2)
    floor = 0.05 * float(prof[edges[1:] <= R_obs].max())
    sig2 = (onp.maximum(prof[idx], floor) / (M.N_BAR * DX ** 3)).astype(onp.float32)
    winv = jnp.asarray(onp.where(mask, 1.0 / onp.sqrt(sig2), 0.0), DT)
    del idx
    print(f"[lc] R_obs {R_obs:.0f} Mpc/h (f_obs {f_obs:.4f}); gbar(r) at r = 0.1/0.5/0.9 R_obs: "
          + " ".join(f"{float(onp.interp(fr * R_obs, 0.5 * (edges[1:] + edges[:-1]), prof)):.3f}" for fr in (0.1, 0.5, 0.9))
          + f"  ({time.time() - t0:.0f}s)", flush=True)

    # ---- truth, mock, ABSOLUTE checks (CLAUDE.md READ FIRST)
    eps_true = jax.random.normal(jax.random.PRNGKey(seed), shape, DT)
    g_true, m_true = Mdl["forward"](eps_true)
    dL_true = Mdl["ics"](eps_true)[0]
    pk = M.gf.load_pk()
    x8 = K * 8.0
    W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0)
    Pk = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0).astype(onp.float32)
    s8_exp = float(onp.sqrt((wH * Pk * W8 ** 2).sum() / (N * DX ** 3)))
    s8 = float(onp.sqrt((wH * onp.abs(onp.asarray(rf(dL_true))) ** 2 * W8 ** 2).sum()) / N)
    dm = onp.asarray(m_true)[mask] - 1.0
    skew = float(((dm - dm.mean()) ** 3).mean() / dm.std() ** 3)
    print(f"[calib] truth sigma_8 {s8:.4f} (expected {s8_exp:.4f}); lightcone matter in the observed region: "
          f"sigma {dm.std():.3f} skew {skew:+.2f} max {dm.max():.0f}", flush=True)
    assert 0.9 < s8 / s8_exp < 1.1 and skew > 1.0, "miscalibrated or linear mock"
    noise = onp.random.default_rng(12345).standard_normal(size=shape, dtype=onp.float32) * onp.sqrt(sig2)
    del sig2
    d = jnp.asarray(onp.asarray(g_true) + noise, DT)
    del noise
    Dh = rf(winv * d)                                             # whitened data
    d_host = onp.asarray(d)                                       # raw data, for the movie panels
    del d
    g_true, m_true, dL_true = onp.asarray(g_true), onp.asarray(m_true), onp.asarray(dL_true)   # host

    # ---- whitened response per |k| shell (window absorbed): the Wiener CR start and the Fisher
    n_bins = 30
    kb = onp.geomspace(K[K > 0].min() * 0.999, K.max() * 1.001, n_bins + 1)
    ki = onp.clip(onp.digitize(K, kb) - 1, 0, n_bins - 1).astype(onp.int16)
    num = onp.zeros(n_bins); den = onp.zeros(n_bins)
    hh = []
    for g, eh in cal:
        gh = onp.asarray(rf(winv * jnp.asarray(g)))
        hh.append((gh, eh))
        num += onp.bincount(ki.ravel(), (wH * (gh * eh.conj()).real).ravel(), n_bins)
        den += onp.bincount(ki.ravel(), (wH * abs(eh) ** 2).ravel(), n_bins)
    Rk = num / onp.maximum(den, 1e-30)
    res = onp.zeros(n_bins); cnt = onp.zeros(n_bins)
    for gh, eh in hh:
        res += onp.bincount(ki.ravel(), (wH * abs(gh - Rk[ki] * eh) ** 2).ravel(), n_bins)
        cnt += onp.bincount(ki.ravel(), wH.ravel(), n_bins)
    Nres = res / onp.maximum(cnt, 1)
    del cal, hh
    Rg, Ng = Rk.astype(onp.float32)[ki], (Nres + N * f_obs).astype(onp.float32)[ki]
    den_g = N * Rg ** 2 + Ng
    wf_mean = onp.where(K > 0, (N * Rg / den_g) * onp.asarray(Dh), 0.0).astype(onp.complex64)
    wf_var = onp.where(K > 0, Ng / den_g, 1.0).astype(onp.float32)
    xi = onp.asarray(rf(jax.random.normal(jax.random.PRNGKey(4242 + 99), shape, DT)))
    e = irf(jnp.asarray((wf_mean + onp.sqrt(wf_var) * xi).astype(onp.complex64)))
    del wf_mean, wf_var, xi, den_g, Ng
    # F_obs: per-mode curvature of a footprint-localized probe (the calibrated response is the TRUE
    # one attenuated by f_obs); its k-diagonal average over the whole prior domain is f_obs F_obs
    F_obs = jnp.asarray(onp.where(K > 0, Rg ** 2 / f_obs ** 2, 0.0), DT)
    del Rg
    print("[lc] whitened response R_h(k) " + " ".join(f"{v:.2e}" for v in Rk[::5]) + " | footprint Fisher "
          + " ".join(f"{v:.2e}" for v in (Rk ** 2 / f_obs ** 2)[::5]) + f" | S/N {' '.join(f'{v:.2f}' for v in (N * Rk ** 2 / (Nres + N * f_obs))[::5])}",
          flush=True)

    # ---- multiscale taper (user defaults: Gaussian kernel, taper-matched mass)
    kernel = os.environ.get("CH_KERNEL", "gauss")
    if os.environ.get("LH_MODE", "hmc") == "anneal" and kernel == "gauss":
        # computed on the fly from |k| (six stored k-grids are 26 GB at 2048^2 x 512)
        class _LazyTapers:
            def __len__(self):
                return M.MSL.L_LEVELS

            def __getitem__(self, l):
                return onp.ones(K.shape, onp.float32) if l == 0 else MB.gauss_taper(K, 2 ** l * DX / onp.sqrt(12.0)).astype(onp.float32)
        W2 = _LazyTapers()
    else:
        W2 = [onp.asarray(a, onp.float32) for a in MB.level_tapers(kernel, (KX, KY, KZ), DX)]   # host: 6 k-grids
    sched = M.MSL.WeightSchedule(n_scale=n_scale)
    n_final = float(sched.n[-1])
    weights = lambda na: (onp.eye(M.MSL.L_LEVELS)[0] if na >= n_final else M.MSL.check_weights(sched(na)))
    taper = lambda w: jnp.asarray(sum(float(w[l]) * W2[l] for l in range(M.MSL.L_LEVELS) if float(w[l]) != 0.0), DT)
    _FT = {}
    FT_ = lambda: _FT.setdefault("v", MB.load_fisher_taper(onp.asarray(K)))        # lazily: 7 float64 k-grids
    # LH_FISHER=probe (default): this model's own level Fishers by Gauss-Newton shell probes at the start
    # (probe_fisher.py; whole-box probes through the whitening, so the window is included: the box-mean
    # curvature is f_obs F_obs). "calib": the old 3-draw response estimate x the RES=128 file ratio --
    # noisy, and the ratio does not transfer (it stalled the super-box chain and blew up the 2 Gpc anneal).
    probeF = None
    if os.environ.get("LH_FISHER", "probe") == "probe" and os.environ.get("LH_MODE", "hmc") != "anneal":
        from hyppm.lightcone import probe_fisher as PF
        fpath = out_dir / "probe_fisher.json"
        if fpath.exists():
            dd = json.load(open(fpath))
            cenF, FLv = onp.asarray(dd["centers"]), onp.asarray(dd["F"])
        else:
            Kh = onp.asarray(K)
            edgesF = [float(Kh[Kh > 0].min()) * 0.999, 0.025, 0.058, 0.133, 0.305, 0.701, float(Kh.max()) * 1.001]
            cenF, FLv = PF.level_fisher(lambda x: Mdl["forward"](x)[0], e, winv, W2, wH, Kh, edgesF, shape,
                                        log=lambda m_: print(m_, flush=True))
            json.dump(dict(centers=cenF.tolist(), F=FLv.tolist()), open(fpath, "w"))
        probeF = lambda w: jnp.asarray(PF.fisher_grid(cenF, FLv, onp.asarray(K), w), DT)
    ratio = lambda w: jnp.asarray(onp.clip(MB.fisher_of(FT_(), kernel, w) / onp.maximum(FT_()["exact"], 1e-12), 0.0, 1.0), DT)
    kmul = lambda v, a: irf(rf(v) * a)

    def make_mass(w):
        """(draw, velocity, kinetic) for the full update. diag: M(k) = 1 + f_obs F_obs(k) ratio.
        sandwich (PHASE_RESULTS sec 31): M = I + T W T, T = sqrt(F_obs ratio); exact draws, M^-1 by PCG
        with P^-1 = W (1 + F)^-1 W + (1 - W) and FIXED iteration counts (odd, deterministic velocity)."""
        Fw = probeF(w) / f_obs if probeF is not None else F_obs * ratio(w)   # footprint curvature
        if LH_MASS == "diag":
            Mk = 1.0 + f_obs * Fw
            draw = jax.jit(lambda k_: irf(jnp.sqrt(Mk) * rf(jax.random.normal(k_, shape, DT))))
            vel = jax.jit(lambda p: irf(rf(p) / Mk))
            return draw, vel, jax.jit(lambda p: 0.5 * jnp.sum(p * vel(p), dtype=jnp.float64)), None
        Th, Di = jnp.sqrt(Fw), 1.0 / (1.0 + Fw)
        apply_M = lambda v: v + kmul(Wj * kmul(v, Th), Th)
        Pinv = lambda r_: Wj * kmul(Wj * r_, Di) + (1.0 - Wj) * r_

        def pcg(b, n_it):
            z = Pinv(b)

            def body(i, c):
                x, r_, q, rz = c
                Mq = apply_M(q)
                dn = jnp.sum(q * Mq)
                al = jnp.where(dn > 0, rz / dn, 0.0)
                x, r_ = x + al * q, r_ - al * Mq
                z = Pinv(r_)
                rz2 = jnp.sum(r_ * z)
                return x, r_, z + jnp.where(rz > 0, rz2 / rz, 0.0) * q, rz2
            return jax.lax.fori_loop(0, n_it, body, (jnp.zeros_like(b), b, z, jnp.sum(b * z)))[0]

        def draw(k_):
            k1, k2 = jax.random.split(k_)
            return jax.random.normal(k1, shape, DT) + kmul(Wj * jax.random.normal(k2, shape, DT), Th)
        return (jax.jit(draw), jax.jit(lambda p: pcg(p, CG_V)), jax.jit(lambda p: 0.5 * jnp.sum(p * pcg(p, CG_K), dtype=jnp.float64)),
                (apply_M, pcg))

    def validate(ops):
        apply_M, pcg = ops
        u, v = (jax.random.normal(jax.random.PRNGKey(k_), shape, DT) for k_ in (1, 2))
        sym = abs(float(jnp.sum(u * apply_M(v)) - jnp.sum(apply_M(u) * v))) / abs(float(jnp.sum(u * apply_M(v))))
        p = draw(jax.random.PRNGKey(3))
        resid = {n_: float(jnp.linalg.norm(apply_M(jax.jit(lambda b: pcg(b, n_))(p)) - p) / jnp.linalg.norm(p))
                 for n_ in sorted({2, 5, 10, 20, 50, CG_V, CG_K})}
        chi2 = 2 * float(kinetic(p)) / N
        tv = time.time()
        jax.block_until_ready(velocity(p))
        tv = time.time() - tv
        print(f"[mass] sandwich: symmetry {sym:.1e}; PCG residual " + ", ".join(f"n={k_}: {v_:.1e}" for k_, v_ in resid.items())
              + f"; 2K/N {chi2:.4f} (expect 1 +- {onp.sqrt(2 / N):.4f}); velocity solve {tv:.2f}s", flush=True)

    def lik_and_ct(g, W):
        def lik(gg):
            rr = rf(winv * gg) - Dh
            return 0.5 / N * jnp.sum(wHj * W * jnp.abs(rr) ** 2, dtype=jnp.float64)
        return jax.value_and_grad(lik)(g)

    # U ~ 1e7: its reductions accumulate in float64, or dH is quantised at ~1 nat (float32 ulp at 1.4e7)
    def U_and_grad(e, W):
        g, m, cache = Mdl["forward"](e, keep=True)
        lk, gct = lik_and_ct(g, W)
        ge = Mdl["grad_through"](e, gct.astype(DT), cache)
        return float(0.5 * jnp.sum(e * e, dtype=jnp.float64) + lk), e + ge, g, m

    # ---- diagnostics: shells over the whole prior domain AND over the active region (Tukey-apodised
    # crop, CLAUDE.md: never an un-apodised crop), each for the state and the running mean
    Kj = jnp.asarray(K, DT)
    b_true = rf(dL_true)
    def shells(a, b, Kg, wg):
        out = []
        for lo, hi in zip(M.K_EDGES[:-1], M.K_EDGES[1:]):
            mk = ((Kg >= lo) & (Kg < hi)).astype(DT) * wg
            Pa, Pb, X = jnp.sum(mk * jnp.abs(a) ** 2), jnp.sum(mk * jnp.abs(b) ** 2), jnp.sum(mk * (a * jnp.conj(b)).real)
            out.append((float(X / jnp.sqrt(Pa * Pb)), float(jnp.sqrt(Pa / Pb))) if Pb > 0 and Pa > 0 else (0.0, 0.0))
        return out

    if os.environ.get("LH_MODE", "hmc") == "anneal":
        return anneal(locals())
    ax_ = [onp.nonzero(act.any(axis=tuple(j for j in range(3) if j != a)))[0] for a in range(3)]
    sl = tuple(slice(int(a[0]), int(a[-1]) + 1) for a in ax_)
    cshape = tuple(s_.stop - s_.start for s_ in sl)
    tk = jnp.asarray(tukey(cshape[0])[:, None, None] * tukey(cshape[1])[None, :, None] * tukey(cshape[2])[None, None, :], DT)
    ck = M.kgrid(cshape, DX)
    Kc = jnp.asarray(onp.sqrt(ck[0] ** 2 + ck[1] ** 2 + ck[2] ** 2), DT)
    wHc = onp.full(Kc.shape, 2.0); wHc[..., 0] = 1.0
    if cshape[2] % 2 == 0:
        wHc[..., -1] = 1.0
    wHc = jnp.asarray(wHc, DT)
    crop = lambda f: jnp.fft.rfftn(f[sl] * tk)
    c_true = crop(dL_true)

    # ---- region x k-band posterior summary (PHASE_RESULTS sec 32's flexibility test): band-passed first and
    # second moments of eps, then per band of distance from the observed region, std/prior and r(mean, truth)
    from scipy.ndimage import distance_transform_edt
    dist = distance_transform_edt(~mask) * DX
    REG = [("obs", dist == 0), ("0-50", (dist > 0) & (dist <= 50)), ("50-100", (dist > 50) & (dist <= 100)),
           ("100-200", (dist > 100) & (dist <= 200)), (">200", dist > 200)]
    REG = [(n_, jnp.asarray(m_)) for n_, m_ in REG if m_.any()]
    del dist
    BANDS = [((Kj >= lo) & (Kj < hi)).astype(DT) for lo, hi in zip(M.K_EDGES[:-1], M.K_EDGES[1:])]
    var_prior = [float(jnp.sum(wHj * bm)) / N for bm in BANDS]
    t_band = [irf(rf(eps_true) * bm) for bm in BANDS]
    mom = dict(n=0, m1=None, m2=None)

    def accumulate(e):
        eh = rf(e)
        eb = jnp.stack([irf(eh * bm) for bm in BANDS])
        mom["m1"] = eb if mom["m1"] is None else mom["m1"] + eb
        mom["m2"] = eb * eb if mom["m2"] is None else mom["m2"] + eb * eb
        mom["n"] += 1

    def region_report():
        n_ = mom["n"]
        rows = {}
        for b, (lo, hi) in enumerate(zip(M.K_EDGES[:-1], M.K_EDGES[1:])):
            mb = mom["m1"][b] / n_
            vb = mom["m2"][b] / n_ - mb * mb
            for name, rm in REG:
                cnt = jnp.sum(rm)
                std = float(jnp.sqrt(jnp.sum(rm * vb) / cnt / var_prior[b]))
                X = jnp.sum(rm * mb * t_band[b]); Pm = jnp.sum(rm * mb * mb); Pt = jnp.sum(rm * t_band[b] ** 2)
                rows[f"{lo:.3f}-{hi:.3f}|{name}"] = dict(std_over_prior=std, r_mean_truth=float(X / jnp.sqrt(Pm * Pt + 1e-30)),
                                                          rms_mean_over_truth=float(jnp.sqrt(Pm / Pt)))
        return dict(n=n_, rows=rows)

    if os.environ.get("LH_FISHER", "probe") == "fd":
        # the anneal's working preconditioner as the HMC mass: M = 1 + F_fd(k) T_w(k) (a box mean: / f_obs for
        # the sandwich's footprint curvature). make_mass reads probeF at call time.
        Fk_fd = fd_fisher(U_and_grad, e, K, irf, taper(onp.eye(len(W2))[0]), out_dir, t0)
        probeF = lambda w: Fk_fd * taper(w)
    rng = onp.random.default_rng(1000 + seed)
    n_acc, n_bacc = 0, 0
    w = weights(0)
    W = taper(w)
    draw, velocity, kinetic, ops = make_mass(w)
    if ops is not None:
        validate(ops)
    u, gU, g, m = U_and_grad(e, W)
    hist = []
    da = M.DualAveraging(eps_step)
    dab = M.DualAveraging(BLOCK_EPS0)
    eps_acc_max, eps_acc_max_b = eps_step, BLOCK_EPS0     # exploration caps: <= 2x the largest accepted step
    Uj = jnp.asarray(1.0 - mask, DT)                         # the unobserved cells (block update)
    w_restart, exact_from, frozen, recent = w, None, False, []
    mean_dL, mean_e, mean_e2, n_mean = None, None, None, 0
    W_ADAPT = M.W_ADAPT
    dL0 = Mdl["ics"](e)[0]
    print(f"[lc] start: U {u:.1f}  box r {' '.join(f'{t[0]:+.2f}' for t in shells(rf(dL0), b_true, Kj, wHj))}"
          f"  active r {' '.join(f'{t[0]:+.2f}' for t in shells(crop(dL0), c_true, Kc, wHc))} ({time.time() - t0:.0f}s)", flush=True)
    for it in range(1, n_iter + 1):
        block = BLOCK_EVERY > 0 and it % BLOCK_EVERY == 0
        if block:
            # HMC restricted to the unobserved cells: identity mass there (prior-level curvature), own step
            step = min(dab.eps_bar if frozen else dab.eps, 2.0 * eps_acc_max_b)
            p = Uj * jnp.asarray(rng.normal(size=shape), DT)
            vel = lambda p: Uj * p
            kin = lambda p: 0.5 * float(jnp.sum(Uj * p * p, dtype=jnp.float64))
            nl, force = BLOCK_NLEAP, (lambda gg: Uj * gg)
        else:
            step = min(da.eps_bar if frozen else da.eps, 2.0 * eps_acc_max)
            p = draw(jax.random.PRNGKey(int(rng.integers(2 ** 31))))
            vel = velocity
            kin = lambda p: float(kinetic(p))
            nl, force = n_leap, (lambda gg: gg)
        H0 = u + kin(p)
        e1, p1 = e, p - 0.5 * step * force(gU)
        for j in range(nl):
            e1 = e1 + step * vel(p1)
            u1, g1U, g1, m1 = U_and_grad(e1, W)
            if j < nl - 1:
                p1 = p1 - step * force(g1U)
        p1 = p1 - 0.5 * step * force(g1U)
        dH = u1 + kin(p1) - H0
        acc = bool(onp.isfinite(dH) and onp.log(rng.uniform()) < -dH)
        if acc:
            e, u, gU, g, m = e1, u1, g1U, g1, m1
            if block:
                n_bacc += 1
                eps_acc_max_b = max(eps_acc_max_b, step)
            else:
                n_acc += 1
                eps_acc_max = max(eps_acc_max, step)
        alpha = float(min(1.0, onp.exp(-dH))) if onp.isfinite(dH) else 0.0
        if block:
            if not frozen:
                dab.update(alpha)
        else:
            recent = (recent + [acc])[-25:]
            if not frozen:
                da.update(alpha)
                if exact_from is not None and it - exact_from >= W_ADAPT:
                    frozen = True
                    print(f"  steps frozen at {da.eps_bar:.4f} (full) / {dab.eps_bar:.4f} (block) after {W_ADAPT} "
                          f"exact-target iterations", flush=True)
            elif len(recent) == 25 and sum(recent) < 0.25 * 25:
                frozen = False
                da.restart(da.eps_bar, explore=2.0)
                exact_from = it
            w_new = weights(n_acc)
            if not onp.allclose(w_new, w):
                switch = (w_new[0] == 1.0 and w[0] != 1.0)
                if switch or float(onp.abs(w_new - w_restart).max()) > 0.2:
                    da.restart(da.eps_bar if da.t > 0 else da.eps, explore=2.0)
                    w_restart, frozen = w_new, False
                if switch:
                    exact_from = it
                    mean_dL, mean_e, mean_e2, n_mean = None, None, None, 0     # the posterior mean starts at the exact target
                    mom.update(n=0, m1=None, m2=None)
                w, W = w_new, taper(w_new)
                draw, velocity, kinetic, _ = make_mass(w)
                u, gU, g, m = U_and_grad(e, W)
        dL = Mdl["ics"](e)[0]
        mean_dL = dL if mean_dL is None else mean_dL + dL
        mean_e = e if mean_e is None else mean_e + e
        mean_e2 = e * e if mean_e2 is None else mean_e2 + e * e
        n_mean += 1
        accumulate(e)
        shb, sha = shells(rf(dL), b_true, Kj, wHj), shells(crop(dL), c_true, Kc, wHc)
        shm = shells(crop(mean_dL / n_mean), c_true, Kc, wHc)
        hist.append(dict(it=it, block=block, acc=acc, dH=float(dH), U=u, eps=step, n_acc=n_acc, n_bacc=n_bacc,
                         w=[float(v) for v in w], r_box=[t[0] for t in shb], A_box=[t[1] for t in shb],
                         r_act=[t[0] for t in sha], A_act=[t[1] for t in sha],
                         r_mean=[t[0] for t in shm], A_mean=[t[1] for t in shm], n_mean=n_mean,
                         exact=exact_from is not None, t=time.time() - t0))
        print(f"it {it}{'b' if block else ' '} acc {int(acc)} dH {float(dH):+.2f} U {u:.1f} eps {step:.4f}{'*' if frozen else ''} "
              f"n_acc {n_acc}/{n_bacc} | active r {' '.join(f'{t[0]:+.2f}' for t in sha)} | mean({n_mean}) sqrt(rA) "
              f"{' '.join(f'{onp.sqrt(max(t[0], 0) * t[1]):.2f}' for t in shm)} ({time.time() - t0:.0f}s)", flush=True)
        json.dump(hist, open(out_dir / "history.json", "w"))
        onp.save(out_dir / "state.npy", onp.asarray(e))
        if it % 10 == 0 or it == n_iter:
            rep_ = region_report()
            json.dump(rep_, open(out_dir / "regions.json", "w"), indent=1)
            print("  [regions] std/prior | r(mean,truth), bands low->high k: " + "; ".join(
                f"{nm}: " + " ".join(f"{rep_['rows'][f'{lo:.3f}-{hi:.3f}|{nm}']['std_over_prior']:.2f}|"
                                     f"{rep_['rows'][f'{lo:.3f}-{hi:.3f}|{nm}']['r_mean_truth']:+.2f}"
                                     for lo, hi in zip(M.K_EDGES[:-1], M.K_EDGES[1:])) for nm, _ in REG), flush=True)
            onp.savez(out_dir / "moments.npz", n=n_mean, mean_e=onp.asarray(mean_e / n_mean),
                      mean_e2=onp.asarray(mean_e2 / n_mean), mean_dL=onp.asarray(mean_dL / n_mean),
                      eps_true=onp.asarray(eps_true), mask=mask, r=r.astype(onp.float32), active=act)


def fd_fisher(U_and_grad, e, K, irf, W_exact, out_dir, t0):
    """Shell Fisher of the EXACT likelihood at e: unit random-phase probes per |k| shell, central
    differences of the likelihood gradient (the sec 27 recipe; cached as fisher_start.json). This is the
    full Hessian -- far from the optimum the nonlinear tracer's second-order term cancels most of the
    Gauss-Newton curvature (GN / this = 250 at k 0.025-0.058, 6e3 above k = 0.7 at the 2 Gpc Wiener start),
    and it is the curvature the working anneal preconditioner is built on. Returns F(k) on the rfft grid."""
    ip = lambda a, b: float(jnp.sum(a * b, dtype=jnp.float64))
    edges = [float(K[K > 0].min()) * 0.999, 0.025, 0.058, 0.133, 0.305, 0.701, float(K.max()) * 1.001]
    fpath = (out_dir if MAIN else out_dir.parent) / "fisher_start.json"      # every rank reads rank 0's cache
    if fpath.exists():
        fis = json.load(open(fpath))
    else:
        prng = onp.random.default_rng(42)
        fis = []
        h = float(os.environ.get("LA_FISHER_H", 1e-2))
        for lo, hi in zip(edges[:-1], edges[1:]):
            mk = onp.asarray((K >= lo) & (K < hi))
            if not mk.any():                            # a shell with no modes (small boxes): 0/0 probe = NaN
                continue
            ph = onp.where(mk, onp.exp(2j * onp.pi * prng.random(K.shape)), 0.0)
            v = irf(jnp.asarray(ph))
            v = v / jnp.sqrt(ip(v, v))
            gp = U_and_grad(e + h * v, W_exact)[1] - (e + h * v)          # likelihood gradient only
            gm = U_and_grad(e - h * v, W_exact)[1] - (e - h * v)
            F = ip(v, gp - gm) / (2 * h)
            fis.append(dict(k_lo=lo, k_hi=hi, F=F))
            print(f"  [fisher] k [{lo:.4f}, {hi:.4f}): F = {F:.4e}  ({time.time() - t0:.0f}s)", flush=True)
        if MAIN:
            json.dump(fis, open(fpath, "w"), indent=1)
    cen = onp.array([onp.sqrt(f["k_lo"] * f["k_hi"]) for f in fis])
    Fv = onp.maximum(onp.array([f["F"] for f in fis]), 1e-8)
    Kc = onp.clip(K, cen[0], cen[-1])
    return jnp.asarray(onp.where(K > 0, onp.exp(onp.interp(onp.log(Kc), onp.log(cen), onp.log(Fv))), 0.0), DT)


def anneal(ctx):
    """MAP by the sec 27 recipe: preconditioned L-BFGS (two-loop, Armijo from lr0 = 1 in preconditioned
    units, history carried across stops) from the Wiener CR start, the multiscale Gaussian taper walked
    from coarse to exact in N_STOPS stops over RAMP_FRAC of the iterations. Preconditioner: the shell-wise
    likelihood Fisher measured with Rademacher probes AT THE START (truth-free), M = 1 + F(k) x taper ratio.
    Env: LA_ITERS (90), LA_STOPS (12), LA_RAMP (0.6), LA_MHIST (6), LA_RESUME (state .npy), LA_IT0."""
    c = ctx
    shape, N, K, wHj, rf, irf = c["shape"], c["N"], c["K"], c["wHj"], c["rf"], c["irf"]
    U_and_grad, weights, taper, ratio, t0 = c["U_and_grad"], c["weights"], c["taper"], c["ratio"], c["t0"]
    out_dir, tag = c["out_dir"], c["tag"]
    n_it = int(os.environ.get("LA_ITERS", 90))
    n_stops = int(os.environ.get("LA_STOPS", 12))
    ramp = float(os.environ.get("LA_RAMP", 0.6))
    m_hist = int(os.environ.get("LA_MHIST", 6))
    n_final = float(c["sched"].n[-1])
    stop_of = lambda it: min(n_stops, int(n_stops * it / max(1, ramp * n_it)))
    w_of = lambda st: weights(n_final * st / n_stops)
    ip = lambda a, b: float(jnp.sum(a * b, dtype=jnp.float64))
    e = c["e"]
    it0 = int(os.environ.get("LA_IT0", 0))
    if os.environ.get("LA_RESUME"):
        e = jnp.asarray(onp.load(os.environ["LA_RESUME"]), DT)
        print(f"[anneal] resumed from {os.environ['LA_RESUME']} at iteration {it0}", flush=True)

    if os.environ.get("LA_SMOKE", "0") == "1":        # infrastructure smoke test: timing / memory only
        Fk = jnp.zeros(K.shape, DT)
        json.dump([], open(out_dir / "fisher_start.json", "w")) if MAIN and not (out_dir / "fisher_start.json").exists() else None
    else:
        Fk = fd_fisher(U_and_grad, e, K, irf, taper(onp.eye(len(c["W2"]))[0]), out_dir, t0)
    fis = json.load(open((out_dir if MAIN else out_dir.parent) / "fisher_start.json")) if MAIN else []
    # the taper factor of the preconditioner. "taper" (default here): M = 1 + F(k) T_w(k) -- the tapered
    # likelihood keeps a mode's LINEAR information in proportion to T_w, and on a Gpc lightcone the large
    # scales are linearly constrained (probe F = 734 at k < 0.025). "file": the RES=128 box's measured
    # F_T/F_exact (fisher_taper.json), which is ~5e-4 at EVERY k at the coarsest stop because in a 250 Mpc/h
    # box the large scales' information is nonlinear, from the small scales the taper removes -- carried
    # here it under-masses k < 0.05 by ~10^3 (first step: A = 7.9 in the lowest shell, r = 0.01).
    if os.environ.get("LA_PRECOND", "taper") == "file":
        precond = lambda w: 1.0 + Fk * ratio(w)
    else:
        precond = lambda w: 1.0 + Fk * taper(w)

    # ---- six-panel movie frames (anneal_six_panel_render.py format): slabs through the observer plane (x-y,
    # radial LOS), 5 cells thick, downsampled 2x; IC / lightcone matter / model, data and truth galaxies
    # smoothed with the display taper x the current likelihood taper
    from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper
    mdir = M.RUNS / f"ms_msl_movie_{tag}" / ("" if MAIN else f"rank{DI.RANK}")
    mdir.mkdir(parents=True, exist_ok=True)
    iz = shape[2] // 2
    def slab(a):
        a = onp.asarray(a, onp.float32)[:, :, iz - 2:iz + 3].mean(-1)
        return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))
    disp = jnp.asarray(smoothstep_taper(K, 0.6, 6.0), DT)
    six = dict(ic=[], dm=[], gsm=[], dsm=[], tsm=[])
    six_meta = []
    d_hat, t_hat = rf(jnp.asarray(c["d_host"])), rf(jnp.asarray(c["g_true"]))

    def snap(it, x, g, m, w, st, sh_, write):
        filt = disp * jnp.sqrt(taper(w))
        six["ic"].append(slab(c["Mdl"]["ics"](x)[0]))
        six["dm"].append(slab(m))
        six["gsm"].append(slab(irf(rf(g) * filt)))
        six["dsm"].append(slab(irf(d_hat * filt)))
        six["tsm"].append(slab(irf(t_hat * filt)))
        six_meta.append({"it": int(it), "s": 8.0, "k_max": 0.6, "cos": [t_[0] for t_ in sh_],
                         "headline": f"lightcone MAP anneal, 2x2x0.5 Gpc/h, FFT-free ICs   iteration {it}  (stop {st}/{n_stops})",
                         "kernel_text": ("likelihood: exact, every mode to Nyquist" if w[0] == 1.0 else
                                         r"multiscale likelihood;  weights $w_0\ldots w_5$ = " + " ".join(f"{v:.3f}" for v in w))})
        if write:
            onp.savez_compressed(mdir / "frames.npz", six_truth_ic=slab(c["dL_true"]), six_truth_dm=slab(c["m_true"]),
                                 **{f"six_{k}{i}": a for k in six for i, a in enumerate(six[k])})
            (mdir / "meta.json").write_text(json.dumps(
                {"boxsize": shape[0] * DX, "extent": [shape[0] * DX, shape[1] * DX], "dx": 2 * DX,
                 "slab": "x-y through the observer, radial LOS", "ylabel": r"$y \quad [h^{-1}\,\mathrm{Mpc}]$",
                 "k_edges": M.K_EDGES.tolist(), "param": "eps", "run_label": "lightcone MAP anneal, FFT-free ICs",
                 "meta": six_meta}))

    st = stop_of(it0)
    w = w_of(st)
    W, Mk = taper(w), precond(w)
    u, gU, g, m = U_and_grad(e, W)
    S, Y, RHO = [], [], []
    hist = []
    b_true = rf(c["dL_true"])
    Kj = c["Kj"]
    shells = lambda x: c["shells"](rf(c["Mdl"]["ics"](x)[0]), b_true, Kj, wHj)
    sh0 = shells(e)
    snap(it0 - 1, e, g, m, w, st, sh0, True)
    print(f"[anneal] start: stop {st}/{n_stops} U {u:.1f} r {' '.join(f'{t[0]:+.2f}' for t in sh0)} "
          f"({time.time() - t0:.0f}s)", flush=True)
    for it in range(it0, n_it):
        t_it = time.time()
        st_new = stop_of(it)
        if st_new != st:                                    # next stop: new objective, re-anchor (history kept)
            st, w = st_new, w_of(st_new)
            W, Mk = taper(w), precond(w)
            u, gU, g, m = U_and_grad(e, W)
        q = gU
        al = []
        for s_v, y_v, r_v in zip(reversed(S), reversed(Y), reversed(RHO)):
            a_ = r_v * ip(s_v, q); q = q - a_ * y_v; al.append(a_)
        z = irf(rf(q) / Mk)
        if Y:
            den = ip(Y[-1], irf(rf(Y[-1]) / Mk))
            gam = ip(S[-1], Y[-1]) / den if den > 0 else 1.0
            if gam > 0:
                z = z * gam
        for (s_v, y_v, r_v), a_ in zip(zip(S, Y, RHO), reversed(al)):
            b_ = r_v * ip(y_v, z); z = z + s_v * (a_ - b_)
        slope = -ip(gU, z)
        if slope >= 0:
            S, Y, RHO = [], [], []
            z = irf(rf(gU) / Mk); slope = -ip(gU, z)
        lr, ok = 1.0, False
        for _ in range(8):                                  # Armijo; the trial evaluates value AND gradient
            x_new = e - lr * z
            u_new, g_new, g1, m1 = U_and_grad(x_new, W)
            if onp.isfinite(u_new) and u_new <= u + 1e-4 * lr * slope:
                ok = True
                break
            lr *= 0.5
        if not ok:
            print(f"  it {it}: line search failed; history reset", flush=True)
            S, Y, RHO = [], [], []
            continue
        sv, yv = x_new - e, g_new - gU
        sy = ip(sv, yv)
        if sy > 1e-12 * onp.sqrt(max(ip(sv, sv) * ip(yv, yv), 1e-300)):
            S.append(sv); Y.append(yv); RHO.append(1.0 / sy)
            if len(S) > m_hist:
                S.pop(0); Y.pop(0); RHO.pop(0)
        e, u, gU, g, m = x_new, u_new, g_new, g1, m1
        sh_ = shells(e)
        hist.append(dict(it=it, stop=st, w=[float(v) for v in w], U=u, lr=lr, r=[t[0] for t in sh_], A=[t[1] for t in sh_],
                         t=time.time() - t0, t_it=time.time() - t_it))
        print(f"it {it} stop {st}/{n_stops} U {u:.1f} lr {lr:.3g} |hist| {len(S)} r {' '.join(f'{t[0]:+.2f}' for t in sh_)} "
              f"A {' '.join(f'{t[1]:.2f}' for t in sh_)} ({time.time() - t_it:.0f}s, total {time.time() - t0:.0f}s)", flush=True)
        json.dump(dict(fisher=fis, history=hist), open(out_dir / "anneal.json", "w"))
        snap(it, e, g, m, w, st, sh_, it % 5 == 0 or it == n_it - 1)
        onp.save(out_dir / "anneal_state.npy", onp.asarray(e))
        if it % 10 == 0 or it == n_it - 1:
            onp.save(out_dir / "anneal_dL.npy", onp.asarray(c["Mdl"]["ics"](e)[0]).astype(onp.float32))
            onp.save(out_dir / "anneal_g.npy", onp.asarray(g).astype(onp.float32))


if __name__ == "__main__" and sys.argv[1] == "run":
    run(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]),
        float(sys.argv[7]), sys.argv[8])
