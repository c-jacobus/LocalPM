"""Differentiable, CHUNKED FFT-free initial conditions for the mosaic inference (`lightcone_hmc_mosaic.py`,
LH_IC=fftfree): white noise eps -> per-chunk windows of (delta_L, psi_1, psi_2) with no global fine
field and no FFT anywhere -- the production two-level split of `lightcone_big.py` (FFT_FREE_IC_RESULTS),
rebuilt as a function of eps with an adjoint.

Forward (all per-chunk stages pmapped over groups of 4 GPUs; the global stages act on the L0 (F = 4)
coarse grid only):
  pass1   restrict(eps window, RH halo) -> the chunk's core block of the coarse noise
  coarse1 cd = A_d(eps_lo), cp = A_p(eps_lo)                        (global coarse, one GPU)
  pass2   fine synthesis of the Psi1 region + prolonged coarse (delta, grad of phi) -> S2 (the only
          nonlinear step) -> restricted S2 core block, the fine Psi2 Poisson part on the chunk window
  coarse2 c2 = A_2(S2_lo - mean)                                    (global coarse)
  finish  psi2 = -(fine part + D prolong(c2 window)); the box means of delta and psi1 removed (N3).
Adjoint: the same chain reversed stage by stage with jax.vjp (S2's linearisation inside pass2's VJP);
the mean removals' transposes are explicit. Every windowed operator is the periodic one applied to a
window with halo >= its reach and a 4-aligned origin, so windows reproduce the periodic result
(lightcone_big.verify: 3.5e-7 / 9e-5 / 7e-4).
"""
import os
import pickle
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.lightcone import dist as DI
from hyppm.lightcone import prof as PF

FC, RH, HC, E1, HF, HP = 4, 64, 16, 76, 29, 24
FITS = Path(os.environ.get("IC_FITS", "/pscratch/sd/c/cjacobus/hyppm_runs/lightcone_plane10/ic_fits.pkl"))
NDEV = int(os.environ.get("LH_NDEV", 4))          # GPUs per chunk group (= per rank); 4 on Perlmutter
DT = jnp.float32


def load_fits(dx):
    F = pickle.load(open(FITS, "rb"))
    assert F["spec"].halo == HF and F["pspec"].halo == HP
    assert abs(dx - 1000.0 / 512) < 1e-9, "the cached fits are for dx = 1.953125"
    return F


def slab_valid(fn, x, h, nslab):
    n = x.shape[-3] - 2 * h
    e = onp.linspace(0, n, nslab + 1).astype(int)
    outs = [fn(x[..., e[i]:e[i + 1] + 2 * h, :, :]) for i in range(nslab)]
    if isinstance(outs[0], dict):
        return {k: jnp.concatenate([o[k] for o in outs], axis=-3) for k in outs[0]}
    return jnp.concatenate(outs, axis=-3)


def slab_periodic(fn, x, h, nslab):
    n = x.shape[-3]
    e = onp.linspace(0, n, nslab + 1).astype(int)
    outs = []
    for i in range(nslab):
        a, b = max(0, e[i] - h), min(n, e[i + 1] + h)
        outs.append(fn(x[..., a:b, :, :])[..., e[i] - a:e[i] - a + e[i + 1] - e[i], :, :])
    return jnp.concatenate(outs, axis=-3)


def _pad_axis(x, lo, hi, axis):
    pad = [(0, 0)] * x.ndim
    pad[axis] = (lo, hi)
    return jnp.pad(x, pad)


def _padto(x, shape):
    """transpose of sepconv._crop_to: centred zero padding back to `shape`."""
    for a, (n, m) in enumerate(zip(shape, x.shape)):
        o = (n - m) // 2
        x = _pad_axis(x, o, n - m - o, a)
    return x


def fine_linear(spec, halo, fields=("delta", "psi")):
    """sepconv.synthesize_fine with an EXPLICIT adjoint (custom_vjp). The synthesis is linear, and the
    transpose of a VALID convolution with taps t is a VALID convolution of the cotangent zero-padded by 2J
    with the reversed taps; the crop's transpose is a zero pad. The autodiff transpose of the tuned
    forward (block-banded gather + matmul along axis 0, optimization-barrier transposes) needed 19-34 GiB
    of temporaries for one C = 256 chunk; this costs what the forward costs."""
    from hyppm.ic import sepconv as sc
    conv = sc.conv1d_valid

    def convT(x, taps, axis):
        J = (len(taps) - 1) // 2
        return conv(_pad_axis(x, 2 * J, 2 * J, axis), tuple(taps[::-1]), axis)

    @jax.custom_vjp
    def f(eps):
        return sc.synthesize_fine(eps, spec, halo, fields)

    def f_fwd(eps):
        return f(eps), eps.shape

    def f_bwd(shape, ct):
        n = shape
        out_shape = tuple(m - 2 * halo for m in n)
        want_d, want_p = "delta" in fields, "psi" in fields
        gd = ct["delta"] if want_d else None
        gp = ct["psi"] if want_p else None
        geps = jnp.zeros(n, (gd if want_d else gp).dtype)
        for g, d, cd, cp in zip(spec.g_taps, spec.d_taps, spec.c_delta, spec.c_phi):
            cd = cd if want_d else 0.0
            cp = cp if want_p else 0.0
            if not cd and not cp:
                continue
            Jg = (len(g) - 1) // 2
            Jd = (len(d) - 1) // 2 if d else 0
            sA = (n[0], n[1], n[2] - 2 * Jg)                 # A = conv(eps, g, 2)
            sB = (sA[0], sA[1] - 2 * Jg, sA[2])              # B = conv(A, g, 1)
            gB = 0.0
            gA = 0.0
            if cd:
                gB = gB + convT(cd * _padto(gd, (sB[0] - 2 * Jg,) + sB[1:]), g, 0)
            if cp:
                gB = gB + convT(cp * _padto(gp[0], (sB[0] - 2 * Jd,) + sB[1:]), d, 0)
                sC = (sA[0], sA[1] - 2 * Jd, sA[2])          # C = conv(A, d, 1); psi1 = conv(C, g, 0)
                gA = gA + convT(convT(cp * _padto(gp[1], (sC[0] - 2 * Jg,) + sC[1:]), g, 0), d, 1)
                sE = (n[0], n[1] - 2 * Jg, n[2] - 2 * Jd)    # E = conv(conv(eps, d, 2), g, 1); psi2 = conv(E, g, 0)
                geps = geps + convT(convT(convT(cp * _padto(gp[2], (sE[0] - 2 * Jg,) + sE[1:]), g, 0), g, 1), d, 2)
            gA = gA + convT(gB, g, 1)
            geps = geps + convT(gA, g, 2)
        return (geps,)

    f.defvjp(f_fwd, f_bwd)
    return f


def make(C, B, frame, chunks, dx, nslab=None, coarse_batched=True, mk_io=None, sh=None, to0=None, toH=None,
         round_robin=True):
    """frame: the caller's fine-grid frame (shard.GlobalFrame / SlabFrame): the fine windows are cut from, and
    the noise gradient accumulated on, frame.lshape (the whole box, or this rank's halo-extended x-slab).
    chunks: THIS rank's chunks (groups of 4 in order, already selected by the caller); windows of L = C + 2B
    cells at (c C - B). mk_io(Lw, gshape) -> (ext, plc, parts, unparts) of the caller. The coarse grids are
    global and replicated: their per-rank contributions are summed by DI.allreduce. The fine noise gradient is
    NOT reduced here -- the caller folds it (halo post, or the round-robin allreduce)."""
    shape, lshape = frame.shape, frame.lshape
    from hyppm.ic import sepconv as sc, restriction as rs, synthesis as sy, lpt2, multilevel as ml
    F = load_fits(dx)
    L = C + 2 * B
    Cc = C // FC
    nR = C + 2 * E1
    ncw = nR // FC + 2 * HC + 4
    off = 8 + FC * HC
    ncw2 = L // FC + 2 * HC + 4
    NX, NY, NZ = shape
    cshape = (NX // FC, NY // FC, NZ // FC)
    Ntot = float(NX * NY * NZ)
    assert all(n % C == 0 for n in shape) and C % FC == 0 and B % FC == 0 and E1 % FC == 0
    assert E1 >= B + HP and E1 - RH >= 0
    # slabs along axis 0; each slab's synthesis is CHECKPOINTED: a plain VJP keeps every separable term's
    # intermediates of every slab (~20 terms x 4 arrays x all slabs: one 28 GiB allocation at C = 256)
    nslab = nslab or int(os.environ.get("IC_NSLAB", max(1, (nR + 2 * HF) // 48)))

    # ---- per-chunk stages (traced inside pmap)
    def s_pass1(e1):
        q = RH // FC
        return rs.restrict(e1, "coif3", 2)[q:q + Cc, q:q + Cc, q:q + Cc].astype(DT)

    fine = fine_linear(F["spec"], HF)
    _fine2 = fine_linear(F["pspec"], HP, fields=("psi",))
    fine2 = lambda s: _fine2(s)["psi"]
    P = lambda c: rs.prolong_dual(c, "coif3", 2, tuple(FC * s for s in c.shape))
    D = lambda phi: jnp.stack([sy.periodic_deriv(phi, F["dtaps"], a) for a in range(3)])
    S2f = jax.checkpoint(lambda psi: lpt2.s2_from_tidal(lpt2.tidal_from_psi(psi, F["ttaps"])))

    def s_pass2(e2, cdw, cpw):
        """-> (dL window (L^3), psi1 window (3, L^3), psi2 fine part (3, L^3), S2 core block (Cc^3))."""
        r = slab_valid(fine, e2, HF, nslab)
        dlt, psi = r["delta"], r["psi"]
        dlt = dlt + P(cdw)[off:off + nR, off:off + nR, off:off + nR]
        ph = P(cpw)[off - 8:off + nR + 8, off - 8:off + nR + 8, off - 8:off + nR + 8]
        psi = psi + D(ph)[:, 8:-8, 8:-8, 8:-8]
        S2 = slab_periodic(S2f, psi, 12, nslab)
        a = E1 - RH
        q = RH // FC
        s_lo = rs.restrict(S2[a:a + C + 2 * RH, a:a + C + 2 * RH, a:a + C + 2 * RH], "coif3", 2)[q:q + Cc, q:q + Cc, q:q + Cc]
        a = E1 - B - HP
        p2f = slab_valid(fine2, S2[a:a + L + 2 * HP, a:a + L + 2 * HP, a:a + L + 2 * HP], HP, nslab)
        b0 = E1 - B
        # every output float32: the coif3 restriction promotes to float64 and the VJP needs matching types
        return (dlt[b0:b0 + L, b0:b0 + L, b0:b0 + L].astype(DT), psi[:, b0:b0 + L, b0:b0 + L, b0:b0 + L].astype(DT),
                p2f.astype(DT), s_lo.astype(DT))

    def s_finish(c2w):
        phi = P(c2w)[off - 8:off + L + 8, off - 8:off + L + 8, off - 8:off + L + 8]
        return D(phi)[:, 8:-8, 8:-8, 8:-8].astype(DT)       # psi2 = -(p2f + this)

    # a NAMED axis: an unnamed pmap axis is written into the module by its memory address, so the persistent
    # compile cache missed on every launch (GRAVITY_SPLIT_RESULTS, 4-hour chunks)
    pm = lambda f: jax.pmap(f, devices=DI.local_devices(NDEV), axis_name="gpu")
    p1_f = pm(s_pass1)
    p1_b = pm(lambda e1, g: jax.vjp(s_pass1, e1)[1](g)[0])
    p2_f = pm(s_pass2)
    p2_b = pm(lambda e2, cdw, cpw, g: jax.vjp(s_pass2, e2, cdw, cpw)[1](g))
    fin_f = pm(s_finish)
    fin_b = pm(lambda c2w, g: jax.vjp(s_finish, c2w)[1](g)[0])

    # ---- device-resident mode (the caller's windows never leave the GPUs): the per-window arithmetic of
    # the finish / mean removal and its transpose, and the core sums, as pmaps over the group's 4 GPUs
    coreD = jnp.asarray(onp.pad(onp.ones((C,) * 3, onp.float32), B))              # (L, L, L) core mask
    core_sums = pm(lambda dl, p1: (jnp.sum(dl[B:B + C, B:B + C, B:B + C], dtype=jnp.float64),
                                   jnp.sum(p1[:, B:B + C, B:B + C, B:B + C], axis=(1, 2, 3), dtype=jnp.float64)))
    post_f = jax.pmap(lambda dl, p1, p2f, dc2, md, mp: (
        jnp.moveaxis(p1 - mp[:, None, None, None], 0, -1).reshape(-1, 3),
        jnp.moveaxis(-(p2f + dc2), 0, -1).reshape(-1, 3), dl - md),
        in_axes=(0, 0, 0, 0, None, None), devices=DI.local_devices(NDEV), axis_name="gpu")
    gsums = pm(lambda gd, gp: (jnp.sum(gd, dtype=jnp.float64), jnp.sum(gp, axis=(1, 2, 3), dtype=jnp.float64)))
    gcorr = jax.pmap(lambda gd, gp, g2o, cd_, cp_, cm: (gd - cd_ * cm, gp - cp_[:, None, None, None] * cm[None], -g2o),
                     in_axes=(0, 0, 0, None, None, None), devices=DI.local_devices(NDEV), axis_name="gpu")
    neg = pm(lambda a: -a)

    # ---- global coarse stages (one GPU)
    A = lambda spec, n: (lambda x: ml.apply_coarse(x, spec, n, batched=coarse_batched, kernel_rank=12).astype(DT))
    cd_f = jax.jit(lambda g: (A(F["cd"], 12)(g), A(F["cp"], 12)(g)))
    cd_b = jax.jit(lambda g, a, b: jax.vjp(lambda x: (A(F["cd"], 12)(x), A(F["cp"], 12)(x)), g)[1]((a, b))[0])
    c2_f = jax.jit(lambda g: A(F["c2"], 16)(g - jnp.mean(g)))
    c2_b = jax.jit(lambda g, ct: jax.vjp(lambda x: A(F["c2"], 16)(x - jnp.mean(x)), g)[1](ct)[0])

    # ---- window index sets (flat indices into the fine / coarse global grids, per group)
    fidx = onp.int32 if onp.prod(lshape) < 2 ** 31 else onp.int64

    def ravel(lo, n, shp):
        if shp == shape:                                   # fine: through the frame (host)
            return frame.ravel(tuple(int(v) for v in lo), n).astype(fidx)
        idx = [(lo[a] + onp.arange(n)) % shp[a] for a in range(3)]
        return jnp.asarray(onp.ravel_multi_index(onp.meshgrid(*idx, indexing="ij"), shp).reshape(-1), jnp.int32)
    stack = lambda xs: toH(jnp.asarray(onp.stack(xs))) if isinstance(xs[0], onp.ndarray) else jnp.stack(xs)
    groups = [chunks[i:i + NDEV] for i in range(0, len(chunks), NDEV)]
    orig = lambda c: onp.array([c[0] * C, c[1] * C, c[2] * C])
    W1 = [stack([ravel(orig(c) - RH, C + 2 * RH, shape) for c in g]) for g in groups]
    W2 = [stack([ravel(orig(c) - E1 - HF, nR + 2 * HF, shape) for c in g]) for g in groups]
    WC = [stack([ravel((orig(c) - E1 - 8) // FC - HC, ncw, cshape) for c in g]) for g in groups]
    WC2 = [stack([ravel((orig(c) - B - 8) // FC - HC, ncw2, cshape) for c in g]) for g in groups]
    WB = [stack([ravel(orig(c) // FC, Cc, cshape) for c in g]) for g in groups]        # core blocks
    ar_dev = lambda a: to0(jnp.asarray(DI.allreduce(onp.asarray(a)))) if DI.NPROC > 1 else a
    io1, io2 = mk_io(C + 2 * RH, lshape), mk_io(nR + 2 * HF, lshape)
    ioc, ioc2, iob = mk_io(ncw, cshape), mk_io(ncw2, cshape), mk_io(Cc, cshape)
    core = onp.zeros((L,) * 3, onp.float32)
    core[B:B + C, B:B + C, B:B + C] = 1.0

    def forward(eps, keep_windows=True, device=False):
        """eps: the global noise (host / CPU backend). Returns (per LOCAL group (dL, psi1, psi2) windows, or None
        if not keep_windows) and the cache for the adjoint / group_windows. device=True: the windows stay on
        the group's GPUs, already in the caller's layout (P1 (4, L^3, 3), P2 (4, L^3, 3), dL (4, L, L, L))."""
        if device:
            return forward_dev(eps, keep_windows)
        glo = to0(jnp.zeros(cshape, DT))
        for w1, wb in zip(W1, WB):
            glo = iob[1](glo, to0(p1_f(sh(io1[0](eps, w1)))), wb)
        glo = ar_dev(glo)
        PF.mark("ic.pass1", glo)
        cd, cp = cd_f(glo)
        PF.mark("ic.coarse1", cd, cp)
        g2 = to0(jnp.zeros(cshape, DT))
        raw = []
        s_d, s_p = 0.0, onp.zeros(3)
        for w2, wc, wb in zip(W2, WC, WB):
            dl, p1, p2f, slo = p2_f(sh(io2[0](eps, w2)), sh(ioc[0](cd, wc)), sh(ioc[0](cp, wc)))
            PF.mark("ic.pass2", dl, p1, p2f, slo)
            g2 = iob[1](g2, to0(slo), wb)
            dl, p1, p2f = toH(dl), toH(p1), toH(p2f)
            PF.mark("ic.pass2_toH", dl, p1, p2f)
            s_d = s_d + float(jnp.sum(dl * core, dtype=jnp.float64))
            s_p = s_p + onp.asarray([float(jnp.sum(p1[:, a] * core, dtype=jnp.float64)) for a in range(3)])
            PF.mark("ic.pass2_means")
            raw.append((dl, p1, p2f) if keep_windows else None)
            del dl, p1, p2f, slo
        g2 = ar_dev(g2)
        c2 = c2_f(g2)
        PF.mark("ic.coarse2", c2)
        s_d = DI.allreduce_scalar(s_d)
        s_p = onp.asarray([DI.allreduce_scalar(v) for v in s_p])
        m_d, m_p = s_d / Ntot, onp.asarray(s_p) / Ntot
        cache = dict(glo=glo, cd=cd, cp=cp, g2=g2, c2=c2, m_d=m_d, m_p=m_p)
        if not keep_windows:
            return None, cache
        out = []
        for (dl, p1, p2f), wc2 in zip(raw, WC2):
            dc2 = toH(fin_f(sh(ioc2[0](c2, wc2))))
            out.append((dl - m_d, p1 - jnp.asarray(m_p, DT)[None, :, None, None, None], -(p2f + dc2)))
        return out, cache

    def forward_dev(eps, keep_windows=True):
        glo = to0(jnp.zeros(cshape, DT))
        for w1, wb in zip(W1, WB):
            glo = iob[1](glo, to0(p1_f(sh(io1[0](eps, w1)))), wb)
        glo = ar_dev(glo)
        PF.mark("ic.pass1", glo)
        cd, cp = cd_f(glo)
        PF.mark("ic.coarse1", cd, cp)
        g2 = to0(jnp.zeros(cshape, DT))
        raw = []
        s_d, s_p = 0.0, onp.zeros(3)
        for w2, wc, wb in zip(W2, WC, WB):
            dl, p1, p2f, slo = p2_f(sh(io2[0](eps, w2)), sh(ioc[0](cd, wc)), sh(ioc[0](cp, wc)))
            g2 = iob[1](g2, to0(slo), wb)
            a, b = core_sums(dl, p1)
            s_d = s_d + float(onp.asarray(a).sum())
            s_p = s_p + onp.asarray(b).sum(0)
            raw.append((dl, p1, p2f) if keep_windows else None)
            del dl, p1, p2f, slo
            PF.mark("ic.pass2", g2)
        g2 = ar_dev(g2)
        c2 = c2_f(g2)
        PF.mark("ic.coarse2", c2)
        s_d = DI.allreduce_scalar(s_d)
        s_p = onp.asarray([DI.allreduce_scalar(v) for v in s_p])
        m_d, m_p = s_d / Ntot, onp.asarray(s_p) / Ntot
        cache = dict(glo=glo, cd=cd, cp=cp, g2=g2, c2=c2, m_d=m_d, m_p=m_p)
        if not keep_windows:
            return None, cache
        out = []
        for i, wc2 in enumerate(WC2):
            dl, p1, p2f = raw[i]
            raw[i] = None
            out.append(post_f(dl, p1, p2f, fin_f(sh(ioc2[0](c2, wc2))), jnp.asarray(m_d, DT), jnp.asarray(m_p, DT)))
            del dl, p1, p2f
        PF.mark("ic.finish", out[-1])
        return out, cache

    def group_windows_dev(eps, i, cache):
        """local group i's windows regenerated ON THE GPUs, in the caller's layout (P1, P2, dL)."""
        dl, p1, p2f, _ = p2_f(sh(io2[0](eps, W2[i])), sh(ioc[0](cache["cd"], WC[i])), sh(ioc[0](cache["cp"], WC[i])))
        out = post_f(dl, p1, p2f, fin_f(sh(ioc2[0](cache["c2"], WC2[i]))),
                     jnp.asarray(cache["m_d"], DT), jnp.asarray(cache["m_p"], DT))
        PF.mark("icw.dev", out)
        return out

    def group_windows(eps, i, cache):
        """local group i's (dL, psi1, psi2) windows, regenerated from the cached coarse fields."""
        x2 = sh(io2[0](eps, W2[i]))
        PF.mark("icw.ext", x2)
        dl, p1, p2f, _ = p2_f(x2, sh(ioc[0](cache["cd"], WC[i])), sh(ioc[0](cache["cp"], WC[i])))
        PF.mark("icw.pass2", dl, p1, p2f)
        dc2 = toH(fin_f(sh(ioc2[0](cache["c2"], WC2[i]))))
        PF.mark("icw.finish", dc2)
        return (toH(dl) - cache["m_d"], toH(p1) - jnp.asarray(cache["m_p"], DT)[None, :, None, None, None],
                -(toH(p2f) + dc2))

    def adjoint(eps, gouts, cache, device=False):
        """gouts: per group (g_dL (4, L^3), g_psi1 (4, 3, L^3), g_psi2 (4, 3, L^3)) -> d/d eps (global, host).
        device=True: the cotangents are GPU-resident pmap outputs (layout (4, L, L, L), (4, 3, L, L, L) x 2)."""
        if device:
            return adjoint_dev(eps, gouts, cache)
        # mean removals: out = raw - (sum over cores of raw) / Ntot
        PF.mark("b.pre_ic_adjoint")
        tot_d = DI.allreduce_scalar(sum(float(jnp.sum(gd, dtype=jnp.float64)) for gd, _, _ in gouts))
        tot_p = [DI.allreduce_scalar(sum(float(jnp.sum(gp[:, a], dtype=jnp.float64)) for _, gp, _ in gouts)) for a in range(3)]
        gc2 = to0(jnp.zeros(cshape, DT))
        # gouts is consumed IN PLACE: each group's cotangents are replaced by their mean-corrected form, so a
        # rank holds one copy of its groups' window cotangents (~4 GB per group at C = 256), not three
        for i, wc2 in enumerate(WC2):
            gd, gp, g2o = gouts[i]
            gouts[i] = None
            gc2 = ioc2[1](gc2, to0(fin_b(sh(ioc2[0](cache["c2"], wc2)), sh(-g2o))), wc2)
            gouts[i] = (gd - (tot_d / Ntot) * core, gp - (jnp.asarray(tot_p, DT) / Ntot)[None, :, None, None, None] * core, -g2o)
            del gd, gp, g2o
        PF.mark("ica.finish_b", gc2)
        gg2 = c2_b(cache["g2"], ar_dev(gc2))
        PF.mark("ica.coarse2_b", gg2)
        geps = toH(jnp.zeros(lshape, DT))
        gcd = to0(jnp.zeros(cshape, DT))
        gcp = to0(jnp.zeros(cshape, DT))
        for i, (w2, wc, wb) in enumerate(zip(W2, WC, WB)):
            gdr, gpr, gp2f = gouts[i]
            gouts[i] = None
            x2 = sh(io2[0](eps, w2))
            PF.mark("ica.ext", x2)
            ge2, gcdw, gcpw = p2_b(x2, sh(ioc[0](cache["cd"], wc)), sh(ioc[0](cache["cp"], wc)),
                                   (sh(gdr), sh(gpr), sh(gp2f), sh(iob[0](gg2, wb))))
            PF.mark("ica.pass2_b", ge2, gcdw, gcpw)
            del gdr, gpr, gp2f, x2
            geps = io2[1](geps, toH(ge2), w2)
            PF.mark("ica.plc", geps)
            gcd = ioc[1](gcd, to0(gcdw), wc)
            gcp = ioc[1](gcp, to0(gcpw), wc)
        gglo = cd_b(cache["glo"], ar_dev(gcd), ar_dev(gcp))
        PF.mark("ica.coarse1_b", gglo)
        for w1, wb in zip(W1, WB):
            geps = io1[1](geps, toH(p1_b(sh(io1[0](eps, w1)), sh(iob[0](gglo, wb)))), w1)
        PF.mark("ica.pass1_b", geps)
        return geps                                        # on frame.lshape: the caller folds it

    def adjoint_dev(eps, gouts, cache):
        PF.mark("b.pre_ic_adjoint")
        tot_d, tot_p = 0.0, onp.zeros(3)
        for gd, gp, _ in gouts:
            a, b = gsums(gd, gp)
            tot_d, tot_p = tot_d + float(onp.asarray(a).sum()), tot_p + onp.asarray(b).sum(0)
        tot_d = DI.allreduce_scalar(tot_d)
        tot_p = onp.asarray([DI.allreduce_scalar(v) for v in tot_p])
        gc2 = to0(jnp.zeros(cshape, DT))
        cdv, cpv = jnp.asarray(tot_d / Ntot, DT), jnp.asarray(tot_p / Ntot, DT)
        for i, wc2 in enumerate(WC2):
            gd, gp, g2o = gouts[i]
            gouts[i] = None
            gc2 = ioc2[1](gc2, to0(fin_b(sh(ioc2[0](cache["c2"], wc2)), neg(g2o))), wc2)
            gouts[i] = gcorr(gd, gp, g2o, cdv, cpv, coreD)
            del gd, gp, g2o
        PF.mark("ica.finish_b", gc2)
        gg2 = c2_b(cache["g2"], ar_dev(gc2))
        PF.mark("ica.coarse2_b", gg2)
        geps = toH(jnp.zeros(lshape, DT))
        gcd = to0(jnp.zeros(cshape, DT))
        gcp = to0(jnp.zeros(cshape, DT))
        for i, (w2, wc, wb) in enumerate(zip(W2, WC, WB)):
            gdr, gpr, gp2f = gouts[i]
            gouts[i] = None
            ge2, gcdw, gcpw = p2_b(sh(io2[0](eps, w2)), sh(ioc[0](cache["cd"], wc)), sh(ioc[0](cache["cp"], wc)),
                                   (gdr, gpr, gp2f, sh(iob[0](gg2, wb))))
            del gdr, gpr, gp2f
            PF.mark("ica.pass2_b", ge2, gcdw, gcpw)
            geps = io2[1](geps, toH(ge2), w2)
            gcd = ioc[1](gcd, to0(gcdw), wc)
            gcp = ioc[1](gcp, to0(gcpw), wc)
            PF.mark("ica.plc", geps)
        gglo = cd_b(cache["glo"], ar_dev(gcd), ar_dev(gcp))
        PF.mark("ica.coarse1_b", gglo)
        for w1, wb in zip(W1, WB):
            geps = io1[1](geps, toH(p1_b(sh(io1[0](eps, w1)), sh(iob[0](gglo, wb)))), w1)
        PF.mark("ica.pass1_b", geps)
        return geps

    return dict(forward=forward, adjoint=adjoint, group_windows=group_windows, group_windows_dev=group_windows_dev,
                L=L, groups=groups)
