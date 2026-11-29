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
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import os
import pickle
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.lightcone import dist as DI
from hyppm.lightcone import prof as PF

# Halos (2026-10-08, GRAVITY_SPLIT_RESULTS "IC generation"): RH = 32 is the exact reach of the two-level coif3 restriction
# (the restricted core block is bit-identical for RH >= 32; 28 already differs at roundoff), was 64. E1 = 68 = B + HP + 12 is
# the smallest psi-window halo for which S2 (its tidal derivative wraps 12 cells at the window edge) is exact wherever the
# psi_2 fine synthesis (halo HP) and the restriction (E1 - RH = 36 >= 12) read it, for the production buffer B = 32; was 76.
FC, RH, HC, E1, HF, HP = 4, 32, 16, 68, 29, 24
# LH_IC_E1 (2026-10-15, buffer-width sweep): a smaller chunk buffer B allows E1 = max(B + HP + 12, RH + 12) = B + 36
# (>= 44): the same exactness bound as the default, a smaller IC halo window. Default unchanged (68, for B = 32).
E1 = int(ENV.get("LH_IC_E1", E1))


def e1_for(B, G=0):
    """the psi-window halo a chunk of buffer B with a G-cell ghost layer (the open tile) needs: E1 (the env / default base) or
    B + G + HP + 12, whichever is larger (a multiple of 4 when B and G are). Used by make() and by the drivers' frame halos."""
    return max(E1, B + G + HP + 12)
# LH_IC_PARK=1 (default): in the device mode WITHOUT kept windows ("lite"), the pass-2 outputs of each group are copied to
# HOST memory during the forward and re-uploaded when the chunk forward / backward need the windows, instead of
# regenerating pass 2 twice more (GRAVITY_SPLIT_RESULTS, "IC generation"): 28 L^3 B per chunk of host RAM.
PARK = ENV.get("LH_IC_PARK", "1") == "1"
# LH_IC_PSIPARK=1 (OPT-IN, default off; device modes): pass 2 also parks psi on its own window (pinned host, 12 nR^3 B per chunk) so
# the adjoint linearises S2 there and applies every linear stage's TRANSPOSE directly (s_pass2_T), instead of jax.vjp of
# the whole pass re-running its forward (GRAVITY_SPLIT_RESULTS, "pass-2 adjoint").
PSIPARK = ENV.get("LH_IC_PSIPARK", "0") == "1"
# LH_IC_PSIDEV=1 (2026-10-19): PSIPARK's transpose adjoint with psi kept on the GPU (no pinned-host copy, the 0.56 s that
# made PSIPARK net-neutral at C = 512): + 12 nR^3 B of GPU memory per chunk (3.3 GB at C = 512) between forward and adjoint.
# MEASURED WORSE (2026-10-19, HEFT C = 512, after LH_IC_EPSDEV): pass-2 adjoint 2.92 -> 3.28 s (platform), OOM under BFC.
# Kept opt-in for the record; do not enable.
PSIDEV = ENV.get("LH_IC_PSIDEV", "0") == "1"
# LH_IC_GDEV=1 (default): the device-mode adjoint accumulates the noise gradient on GPU 0 (one transfer at the end) instead
# of moving every pass-1 / pass-2 window cotangent to the host and overlap-adding it there (`ica.plc`).
GDEV = ENV.get("LH_IC_GDEV", "1") == "1"
# LH_IC_EPSDEV (2026-10-19; auto = on when the rank's noise is <= 6 GB): in the device modes, put the (rank's) global noise
# on GPU 0 ONCE per call and cut the pass-1 / pass-2 windows there. The caller hands eps over in HOST memory, so every
# window was cut on the CPU and crossed to the GPU as pageable memory on its first use: ~0.8 s per 706^3 pass-2 window at
# C = 512 (the in-place kernel is 0.98 s, the first call 1.78 s), paid in the forward AND in the adjoint. A window cut
# is a gather -- the kernels' inputs are bit-identical.
EPSDEV = ENV.get("LH_IC_EPSDEV", "auto")


def _pin(v):
    """park a (pmap-sharded) device array in PINNED host memory, keeping its sharding: ~6 GiB/s down, ~25 GiB/s back up.
    Plain numpy parking measured 4 s per re-upload of a C = 512 window set -- slower than regenerating it."""
    try:
        return jax.device_put(v, v.sharding.with_memory_kind("pinned_host"))
    except Exception:                                    # a backend without pinned_host: plain host memory
        return onp.asarray(v)


def _unpin(v, sh):
    if isinstance(v, onp.ndarray):
        return sh(v)
    return jax.device_put(v, v.sharding.with_memory_kind("device"))
from hyppm import _data  # noqa: E402
FITS = Path(ENV.get("IC_FITS", str(_data.scratch() / "hyppm_runs" / "lightcone_plane10" / "ic_fits.pkl")))   # legacy physics only
NDEV = int(ENV.get("LH_NDEV", 4))          # GPUs per chunk group (= per rank); 4 on Perlmutter
DT = jnp.float32


# HYPPM_IC_IR_EXT=1 (2026-11-21, DIFFPM_DESIGN.md 14.2; needs HYPPM_IC_IR=1): the IR level's contribution is an INPUT -- the fields
# (delta, phi) on this model's F = 4 coarse grid, set by the caller in IR_EXT["fields"] before a forward (the tree's root computes them
# on the OUTER box and sends each tier its part) -- instead of an FFT of this model's own coarse noise. The adjoint leaves their cotangent
# in IR_EXT["ct"] (the caller applies the root's transpose). 512 per Gpc/h (LB = 2) and the two-level IC only, so far.
IR_EXT = {"on": ENV.get("HYPPM_IC_IR_EXT", "0") == "1", "fields": None, "ct": None, "fields2": None, "ct2": None}


# EXTRA (2026-11-22, hyppm/lightcone/nested.py): extra cotangents on this model's coarse-grid IC inputs -- "g2_ct" on g2 (S2 restricted to
# the F = 4 grid) and "glo_ct" on glo (the noise restricted to the W grid) -- the paths by which a FINER nested tier, whose long band is
# computed from this tier's coarse noise and 2LPT source, sends its gradient back. COMPLETE global arrays (not per-rank parts). Set before
# the adjoint, cleared by the caller.
# ZEXT (2026-11-23, the seamless zoom with IC on the zoom + ring tiles only; DIFFPM_DESIGN.md 19.2): coarse contributions of the tiles NOT in
# this model's list, added to the IC's global coarse stages -- "glo" (cshapeW: the pass-1 restricted noise), "g2" (cshape: the pass-2 coarse
# 2LPT source), "s_d" / "s_p" (the box sums behind the mean removal) -- and, after an adjoint, their cotangents "ct_glo", "ct_g2",
# "ct_sd", "ct_sp" (the caller applies the transpose of whatever made them: a parent tier, or the outside tiles' own passes).
ZEXT = dict(on=False, glo=None, g2=None, s_d=0.0, s_p=None, ct_glo=None, ct_g2=None, ct_sd=None, ct_sp=None)
EXTRA = {"g2_ct": None, "glo_ct": None}


def load_fits(dx):
    """the IC kernel fits of this grid spacing. HYPPM_PHYSICS=diffpm (hyppm/physics.py): refitted to the CAMB spectrum at ANY dx,
    built once and cached (hyppm/ic/fits_build.py); legacy: the Eisenstein-Hu pickle, dx = 1.953125 only."""
    from hyppm import physics as _ph
    if _ph.diffpm_on() and "IC_FITS" not in ENV:
        from hyppm.ic import fits_build as FB, gauss_fit as gf
        F = FB.cached(dx, _ph.spectrum_tag(dx), gf.load_pk)
    else:
        F = pickle.load(open(FITS, "rb"))
        assert abs(dx - 1000.0 / 512) < 1e-9, "the legacy cached fits are for dx = 1.953125"
    # the windows are sized for halos HF / HP (the Quijote fits' own); a spectrum whose fit needs LESS reach runs inside them unchanged
    # (the synthesis takes the window halo, not the fit's: 2026-11-17, a w0-wa table fitted with halo 24). MORE reach would need bigger
    # windows: refused, with the numbers.
    assert F["spec"].halo <= HF and F["pspec"].halo <= HP, (
        f"the IC kernel fit of this spectrum needs halos {F['spec'].halo} / {F['pspec'].halo} cells; the engine's windows hold {HF} / {HP}")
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
    conv = sc.conv1d_fast                                # SEPCONV_PALLAS=1: the Pallas passes on the major axes (opt-in)
    if sc.CASCADE != "0":                                # IC_CASCADE (sepconv.CASCADE): the cascade form + its explicit transpose
        from hyppm.ic import sepconv_cascade as SCC       # (sepconv_cascade.py; gate investigations/gate_ic_cascade.py)
        prog = SCC.program(spec, halo, tuple(fields), exact=(sc.CASCADE != "zf"))

        @jax.custom_vjp
        def fc(eps):
            return SCC.forward(eps, prog)
        fc.defvjp(lambda eps: (fc(eps), eps.shape), lambda shape, ct: (SCC.transpose(shape, ct, prog).astype(DT),))
        fc.T = lambda shape, ct: SCC.transpose(shape, ct, prog)
        return fc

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
    f.T = lambda shape, ct: f_bwd(shape, ct)[0]          # the transpose alone (no forward), for s_pass2_T
    return f


def slab_valid_T(fT, xshape, ct, h, nslab):
    """transpose of slab_valid(f, x, h, nslab) for a LINEAR f with transpose fT(in_shape, ct_dict): each slab's
    cotangent goes through fT and is added back onto that slab's (overlapping) input rows."""
    n = xshape[-3] - 2 * h
    e = onp.linspace(0, n, nslab + 1).astype(int)
    gx = None
    for i in range(nslab):
        a, b = int(e[i]), int(e[i + 1])
        shp = tuple(xshape[:-3]) + (b - a + 2 * h,) + tuple(xshape[-2:])
        g = fT(shp, {k: v[..., a:b, :, :] for k, v in ct.items()})
        if gx is None:
            gx = jnp.zeros(xshape, g.dtype)
        gx = gx.at[..., a:b + 2 * h, :, :].add(g)
    return gx


def make(C, B, frame, chunks, dx, nslab=None, coarse_batched=True, mk_io=None, sh=None, to0=None, toH=None,
         round_robin=True, G=0):
    """frame: the caller's fine-grid frame (shard.GlobalFrame / SlabFrame): the fine windows are cut from, and
    the noise gradient accumulated on, frame.lshape (the whole box, or this rank's halo-extended x-slab).
    chunks: THIS rank's chunks (groups of 4 in order, already selected by the caller); windows of L = C + 2B
    cells at (c C - B). mk_io(Lw, gshape) -> (ext, plc, parts, unparts) of the caller. The coarse grids are
    global and replicated: their per-rank contributions are summed by DI.allreduce. The fine noise gradient is
    NOT reduced here -- the caller folds it (halo post, or the round-robin allreduce)."""
    shape, lshape = frame.shape, frame.lshape
    from hyppm.ic import sepconv as sc, restriction as rs, synthesis as sy, lpt2, multilevel as ml
    F = load_fits(dx)
    E1 = e1_for(B, G)                                                      # shadows the module base inside make()
    assert not frame.sharded or frame.H >= E1 + HF, ("the sharded frame's halo must cover the IC windows: build the frame with "
                                                      "fftfree_ic_chunked.e1_for(B, G) + HF", frame.H, E1, HF)
    L = C + 2 * B
    # G (2026-10-22, the open tile): the psi windows are cut G cells WIDER than the chunk window on every side (Lp = L + 2G,
    # the ghost layer's 2LPT trajectories); delta_L stays L. Costs nothing in synthesis (psi exists on the nR window) but needs
    # E1 >= B + G + HP + 12 for psi_2's fine part to be exact on the wider cut.
    Lp, Bp = L + 2 * G, B + G
    Cc = C // FC
    nR = C + 2 * E1
    # the BAO level (hyppm/ic/baolevel.py, 2026-11-16; F["bao"] present = the three-level fits): the oscillation's kernels act on the
    # noise restricted to 7.8125 Mpc/h. LB = coif3 levels from the fine grid to that grid. LB = 2 (512 per Gpc/h): it IS the coarse
    # grid -- the kernels' outputs are added to (cd, cp) there. LB = 1 (256 per Gpc/h): it is one level FINER than the coarse grid, so
    # the fields the pass-2 windows are cut from live on that intermediate grid ("W": md = P1(cd) + K_d e2, mp = P1(cp) + K_p e2) and
    # pass 2 prolongs ONE level; pass 1 restricts one level and the second restriction is done globally.
    BAO = F.get("bao")
    LB = int(BAO["levels"]) if BAO is not None else None
    # LB = 0 (128 per Gpc/h, 2026-11-17): the fine grid IS the BAO grid -- the W grid is the fine grid (no prolongation in pass 2,
    # no restriction in pass 1), the kernels act on the noise itself and the coarse level sits two levels below.
    assert BAO is None or LB in (0, 1, 2), ("the BAO level is built for 512, 256 and 128 per Gpc/h (LB = 2, 1, 0)", LB)
    LW = 0 if LB == 0 else (1 if LB == 1 else 2)          # coif3 levels between the fine grid and the pass-2 windows' grid
    FCW = 2 ** LW
    CcW = C // FCW
    ncw = nR // FCW + 2 * HC + 4
    off = 8 + FCW * HC
    off4 = 8 + FC * HC                                    # the psi_2 coarse part stays on the F = 4 grid
    ncw2 = Lp // FC + 2 * HC + 4
    NX, NY, NZ = shape
    cshape = (NX // FC, NY // FC, NZ // FC)
    cshapeW = (NX // FCW, NY // FCW, NZ // FCW)
    Ntot = float(NX * NY * NZ)
    assert all(n % C == 0 for n in shape) and C % FC == 0 and B % FC == 0 and E1 % FC == 0
    assert E1 >= Bp + HP + 12 and E1 - RH >= 12, ("S2's 12-cell wrap must stay outside what is read: raise E1 (LH_IC_E1) for "
                                                   "B + G > 32", B, G, E1, RH)
    # slabs along axis 0. Every slab carries the synthesis halo (2 HF = 58 rows) through ALL its separable passes, so
    # ~48-row slabs (the old default, from before the hand-written adjoint, when a plain VJP kept every term's
    # intermediates) did ~2.2x the synthesis work. ~350-row slabs (2026-10-08, GRAVITY_SPLIT_RESULTS "IC generation"):
    # 2 slabs at C = 512 (pass-2 adjoint 6.1 -> 3.8 s; 1 slab is no faster and peaks 3.5 GB higher), 1 for C <= 256.
    # Slabbing never changes a value (each slab is a valid convolution of the same inputs).
    nslab = nslab or int(ENV.get("IC_NSLAB", max(1, (nR + 2 * HF) // 352)))
    # IC_NSLAB_ADJ: the pass-2 VJP's slab count (auto: the forward's, and twice that if the VJP runs out of memory). Its temp at
    # C = 512 is 39.8 GiB with 2 slabs, 31.9 with 4 (compiled, 2026-10-20), but 4 slabs cost 3.35 vs 2.07 s per window: the
    # 2 x 2 x 1 Gpc/h 4-chunk gradient ran out of GPU 0 with 2 (BFC; GPU 0 holds the global fields). Exact either way.
    _na = ENV.get("IC_NSLAB_ADJ", "auto")
    # LH_IC_VJP_SLABS=1 (DEFAULT since 2026-10-23, user; built 2026-10-22): the VJP's slab count by its own rule,
    # ceil(window / 400) -- XLA transposes ONE 450^3 synthesis convolution badly: the fine-synthesis VJP is 1133 ms with 1 slab and
    # 207 ms with 2 at C = 256, the whole pass-2 VJP 1330 -> 440 ms; measured optima 1 / 2 / 2 slabs at C = 128 / 256 / 512 (windows
    # 322 / 450 / 706). Exact up to the summation order of the overlapping slab halos.
    _vr = max(nslab, -(-(nR + 2 * HF) // 400)) if ENV.get("LH_IC_VJP_SLABS", "1") == "1" else nslab
    nslab_b = _vr if _na == "auto" else int(_na)

    # ---- per-chunk stages (traced inside pmap)
    def s_pass1(e1):
        q = RH // FCW
        return rs.restrict(e1, "coif3", LW)[q:q + CcW, q:q + CcW, q:q + CcW].astype(DT)

    fine = fine_linear(F["spec"], HF)
    _fine2 = fine_linear(F["pspec"], HP, fields=("psi",))
    fine2 = lambda s: _fine2(s)["psi"]
    P = lambda c: rs.prolong_dual(c, "coif3", LW, tuple(FCW * s for s in c.shape))      # the pass-2 windows' prolongation
    P4 = lambda c: rs.prolong_dual(c, "coif3", 2, tuple(FC * s for s in c.shape))        # the F = 4 grid's (psi_2 coarse part)
    D = lambda phi: jnp.stack([sy.periodic_deriv(phi, F["dtaps"], a) for a in range(3)])
    S2f = jax.checkpoint(lambda psi: lpt2.s2_from_tidal(lpt2.tidal_from_psi(psi, F["ttaps"])))

    def s_pass2(e2, cdw, cpw):
        """-> (dL window (L^3), psi1 window (3, L^3), psi2 fine part (3, L^3), S2 core block (Cc^3))."""
        return s_pass2_full(e2, cdw, cpw)[:4]

    def s_pass2_full(e2, cdw, cpw, nslab=nslab):
        """s_pass2's outputs + psi on its whole window (3, nR^3): the only primal the adjoint needs (S2's linearisation)."""
        r = slab_valid(fine, e2, HF, nslab)
        pd = P(cdw)[off:off + nR, off:off + nR, off:off + nR]
        pp = D(P(cpw)[off - 8:off + nR + 8, off - 8:off + nR + 8, off - 8:off + nR + 8])[:, 8:-8, 8:-8, 8:-8]
        # the barrier keeps XLA from fusing the prolongation's roll chain into the synthesis's consumers, where it was
        # recomputed per use: 1.72 -> 0.62 s for this stage at C = 512 (GRAVITY_SPLIT_RESULTS, "pass-2 adjoint")
        r, pd, pp = jax.lax.optimization_barrier((r, pd, pp))
        dlt, psi = r["delta"] + pd, r["psi"] + pp
        S2 = slab_periodic(S2f, psi, 12, nslab)
        a = E1 - RH
        q = RH // FC
        s_lo = rs.restrict(S2[a:a + C + 2 * RH, a:a + C + 2 * RH, a:a + C + 2 * RH], "coif3", 2)[q:q + Cc, q:q + Cc, q:q + Cc]
        a = E1 - Bp - HP
        p2f = slab_valid(fine2, S2[a:a + Lp + 2 * HP, a:a + Lp + 2 * HP, a:a + Lp + 2 * HP], HP, nslab)
        b0, b0p = E1 - B, E1 - Bp
        # every output float32: the coif3 restriction promotes to float64 and the VJP needs matching types
        return (dlt[b0:b0 + L, b0:b0 + L, b0:b0 + L].astype(DT), psi[:, b0p:b0p + Lp, b0p:b0p + Lp, b0p:b0p + Lp].astype(DT),
                p2f.astype(DT), s_lo.astype(DT), psi.astype(DT))

    rs_T = jax.linear_transpose(lambda s_: rs.restrict(s_, "coif3", 2), jax.ShapeDtypeStruct((C + 2 * RH,) * 3, DT))
    Pd_T = jax.linear_transpose(lambda c: P(c)[off:off + nR, off:off + nR, off:off + nR], jax.ShapeDtypeStruct((ncw,) * 3, DT))
    Pp_T = jax.linear_transpose(lambda c: D(P(c)[off - 8:off + nR + 8, off - 8:off + nR + 8, off - 8:off + nR + 8])[:, 8:-8, 8:-8, 8:-8],
                                jax.ShapeDtypeStruct((ncw,) * 3, DT))

    def s_pass2_T(psi, cts):
        """the adjoint of s_pass2 at the parked psi: (g dL, g psi1, g psi2-fine, g S2-core) -> (g e2, g cdw, g cpw). Only S2
        is nonlinear (re-linearised from psi); every other stage is applied as its transpose, with no forward."""
        gdl, gp1, gp2f, gslo = cts
        q = RH // FC
        a1, a2, b0, b0p = E1 - RH, E1 - Bp - HP, E1 - B, E1 - Bp
        gS2 = jnp.zeros((nR,) * 3, DT)
        gS2 = gS2.at[a2:a2 + Lp + 2 * HP, a2:a2 + Lp + 2 * HP, a2:a2 + Lp + 2 * HP].add(
            slab_valid_T(_fine2.T, (Lp + 2 * HP,) * 3, {"psi": gp2f}, HP, nslab))
        gr = jnp.zeros(((C + 2 * RH) // FC,) * 3, DT).at[q:q + Cc, q:q + Cc, q:q + Cc].set(gslo)
        gS2 = gS2.at[a1:a1 + C + 2 * RH, a1:a1 + C + 2 * RH, a1:a1 + C + 2 * RH].add(rs_T(gr)[0])
        gpsi = jax.vjp(lambda p: slab_periodic(S2f, p, 12, nslab), psi)[1](gS2)[0]
        gpsi = gpsi.at[:, b0p:b0p + Lp, b0p:b0p + Lp, b0p:b0p + Lp].add(gp1)
        gdlt = jnp.zeros((nR,) * 3, DT).at[b0:b0 + L, b0:b0 + L, b0:b0 + L].set(gdl)
        ge2 = slab_valid_T(fine.T, (nR + 2 * HF,) * 3, {"delta": gdlt, "psi": gpsi}, HF, nslab)
        return ge2.astype(DT), Pd_T(gdlt)[0].astype(DT), Pp_T(gpsi)[0].astype(DT)

    def s_finish(c2w):
        phi = P4(c2w)[off4 - 8:off4 + Lp + 8, off4 - 8:off4 + Lp + 8, off4 - 8:off4 + Lp + 8]
        return D(phi)[:, 8:-8, 8:-8, 8:-8].astype(DT)       # psi2 = -(p2f + this)

    # a NAMED axis: an unnamed pmap axis is written into the module by its memory address, so the persistent
    # compile cache missed on every launch (GRAVITY_SPLIT_RESULTS, 4-hour chunks)
    pm = lambda f: jax.pmap(f, devices=DI.local_devices(NDEV), axis_name="gpu")
    p1_f = pm(s_pass1)
    p1_b = pm(lambda e1, g: jax.vjp(s_pass1, e1)[1](g)[0])
    p2_f = pm(s_pass2)
    p2_f5 = pm(s_pass2_full)
    p2_T = pm(s_pass2_T)
    _p2_b = {}

    def p2_b(*a):
        """the pass-2 VJP; on RESOURCE_EXHAUSTED retried (and kept) with twice the slabs (auto only)."""
        ns = _p2_b.get("ns", nslab_b)
        if ns not in _p2_b:
            _p2_b[ns] = pm(lambda e2, cdw, cpw, g: jax.vjp(lambda x, y, z: s_pass2_full(x, y, z, ns)[:4], e2, cdw, cpw)[1](g))
        try:
            return _p2_b[ns](*a)
        except jax.errors.JaxRuntimeError as e_:
            if "RESOURCE_EXHAUSTED" not in str(e_) or _na != "auto" or ns != nslab_b:
                raise
            print(f"[ic] pass-2 VJP out of memory with {ns} slabs: {2 * ns} from now on", flush=True)
            _p2_b["ns"] = 2 * ns
            return p2_b(*a)
    fin_f = pm(s_finish)
    fin_b = pm(lambda c2w, g: jax.vjp(s_finish, c2w)[1](g)[0])

    # ---- device-resident mode (the caller's windows never leave the GPUs): the per-window arithmetic of
    # the finish / mean removal and its transpose, and the core sums, as pmaps over the group's 4 GPUs
    # the core masks (delta_L window (C + 2B)^3, psi window (C + 2Bp)^3) are built IN-GRAPH inside gcorr (2026-11-04 memory audit: as
    # device constants they were 0.71 + 0.77 GiB resident for the model's lifetime at C = 512)
    def _core(n_, b_):
        i = jnp.arange(n_)
        c = ((i >= b_) & (i < n_ - b_)).astype(DT)
        return c[:, None, None] * c[None, :, None] * c[None, None, :]
    core_sums = pm(lambda dl, p1: (jnp.sum(dl[B:B + C, B:B + C, B:B + C], dtype=jnp.float64),
                                   jnp.sum(p1[:, Bp:Bp + C, Bp:Bp + C, Bp:Bp + C], axis=(1, 2, 3), dtype=jnp.float64)))
    post_f = jax.pmap(lambda dl, p1, p2f, dc2, md, mp: (
        jnp.moveaxis(p1 - mp[:, None, None, None], 0, -1).reshape(-1, 3),
        jnp.moveaxis(-(p2f + dc2), 0, -1).reshape(-1, 3), dl - md),
        in_axes=(0, 0, 0, 0, None, None), devices=DI.local_devices(NDEV), axis_name="gpu")
    gsums = pm(lambda gd, gp: (jnp.sum(gd, dtype=jnp.float64), jnp.sum(gp, axis=(1, 2, 3), dtype=jnp.float64)))
    gcorr = jax.pmap(lambda gd, gp, g2o, cd_, cp_: (gd - cd_ * _core(C + 2 * B, B),
                                                     gp - cp_[:, None, None, None] * _core(C + 2 * Bp, Bp)[None], -g2o),
                     in_axes=(0, 0, 0, None, None), devices=DI.local_devices(NDEV), axis_name="gpu")
    neg = pm(lambda a: -a)

    # ---- global coarse stages (one GPU)
    A = lambda spec, n: (lambda x: ml.apply_coarse(x, spec, n, batched=coarse_batched, kernel_rank=12).astype(DT))
    # cd and cp share their poles: their multigrid solves are done once (ml.apply_coarse_shared; LH_IC_SHARED=1, default since
    # 2026-10-20): the forward is bit-identical (XLA already merged them), the adjoint runs 20 transposed solves instead of 40
    # (2.61 -> 1.59 s at 2 x 2 x 1 Gpc/h; 1.6e-6 rms from the old VJP, summation order)
    if coarse_batched and ENV.get("LH_IC_SHARED", "1") == "1":
        cdcp = lambda x: tuple(o.astype(DT) for o in ml.apply_coarse_shared(x, (F["cd"], F["cp"]), 12, kernel_rank=12))
    else:
        cdcp = lambda x: (A(F["cd"], 12)(x), A(F["cp"], 12)(x))
    # the IR level (hyppm/ic/irlevel.py; F["ir"] present = fits tagged "..._ir", HYPPM_IC_IR=1; 2026-11-20): cd / cp above are then the
    # BAND operator (poles screened to 3 / k_s) and the long band T S is added here from ONE FFT of the coarse noise restricted two
    # more levels. Stage 1a of DIFFPM_DESIGN.md sec 14: still on the global coarse grid (periodic), on this rank's first device.
    IR = F.get("ir")
    # with EXTERNAL IR fields (a box nested in an outer one, DIFFPM_DESIGN.md 14.2) the box means of delta_L and psi_1 are NOT removed:
    # they are the outer box's long modes over this box, physical here (the first nesting gate, job 61724016, showed the removal as a
    # non-decaying 2e-3 plateau in delta_L)
    _NOMEAN = IR is not None and IR_EXT["on"]
    _add2 = lambda u, v: tuple(a_ + b_ for a_, b_ in zip(u, v))
    if IR is not None:
        from hyppm.ic import irlevel as _il
        _irf0, _irshape = _il.make_on_coarse(cshape, IR, DT)
        _irf = jax.jit(_irf0)
        _irb = jax.jit(lambda a, b: jax.vjp(_irf0, jnp.zeros(cshape, DT))[1]((a, b))[0])
        _cdcp_band = cdcp
        if IR_EXT["on"]:

            def _irf(x):                                  # the caller's fields (constants of this model's noise)
                assert IR_EXT["fields"] is not None, "HYPPM_IC_IR_EXT=1: set fftfree_ic_chunked.IR_EXT['fields'] = (delta, phi) first"
                return tuple(to0(jnp.asarray(v, DT)) for v in IR_EXT["fields"])

            def _irb(a, b):                               # their cotangent goes back to the caller; nothing to this model's noise
                IR_EXT["ct"] = (a, b)
                return 0.0
            print(f"[ic] IR level: EXTERNAL fields on the coarse grid {cshape} (k_s {IR['k_s']:.4f})", flush=True)
        else:
            cdcp = lambda x: _add2(_cdcp_band(x), _irf0(x))
            print(f"[ic] IR level: k_s {IR['k_s']:.4f}, one FFT on {_irshape} at {IR['h_fine'] * 16:.2f} Mpc/h", flush=True)
    cd_f = jax.jit(cdcp)
    cd_b = jax.jit(lambda g, a, b: jax.vjp(cdcp, g)[1]((a, b))[0])
    if IR is not None and IR_EXT["on"]:                   # external IR fields: added outside the compiled band operator
        _cdf0, _cdb0 = cd_f, cd_b
        cd_f = lambda g: _add2(_cdf0(g), _irf(g))
        cd_b = lambda g, a, b: _cdb0(g, a, b) + _irb(a, b)
    c2_f = jax.jit(lambda g: A(F["c2"], 16)(g - jnp.mean(g)))
    c2_b = jax.jit(lambda g, ct: jax.vjp(lambda x: A(F["c2"], 16)(x - jnp.mean(x)), g)[1](ct)[0])
    # LH_IC_SPLIT=1 (default; 2026-10-20): with a group of > 1 GPU, every global coarse stage splits its 20 per-pole multigrid
    # solves over the group's GPUs (ml.make_coarse_split; they ran on GPU 0 alone while the others idled). Exact up to the
    # summation order (float64: 1e-15 forward, 1e-13 adjoint).
    if NDEV > 1 and coarse_batched and ENV.get("LH_IC_SPLIT", "1") == "1":
        _devs = DI.local_devices(NDEV)
        _cdw, _cdb = ml.make_coarse_split((F["cd"], F["cp"]), 12, 12, _devs)
        _c2w, _c2b = ml.make_coarse_split((F["c2"],), 16, 12, _devs)
        _ctr = jax.jit(lambda g: g - jnp.mean(g))
        cd_f = (lambda g: _cdw(g)) if IR is None else (lambda g: _add2(_cdw(g), _irf(g)))
        cd_b = (lambda g, a, b: _cdb(g, (a, b))) if IR is None else (lambda g, a, b: _cdb(g, (a, b)) + _irb(a, b))
        c2_f = lambda g: _c2w(_ctr(g))[0]
        c2_b = lambda g, ct: _ctr(_c2b(_ctr(g), (ct,)))

    # ---- the coarse-1 stage as (noise on the W grid) -> (cd, cp on the W grid, cp for the long range on the F = 4 grid or None)
    if BAO is None:
        coarse1_f = lambda g: tuple(cd_f(g)) + (None,)
        coarse1_b = lambda g, a, b, x: cd_b(g, a, b if x is None else b + x)
    else:
        from hyppm.ic import baolevel as _bl
        _rk = int(BAO.get("rank", 12))
        _bao = lambda x: (_bl.apply(x, BAO["d"], _rk).astype(DT), _bl.apply(x, BAO["p"], _rk).astype(DT))
        if LB == 2:                                       # same grid as the coarse level: add the kernels' outputs
            _bao_f = jax.jit(_bao)
            _bao_b = jax.jit(lambda x, a, b: jax.vjp(_bao, x)[1]((a, b))[0])
            coarse1_f = lambda g: tuple(u + v for u, v in zip(cd_f(g), _bao_f(g))) + (None,)

            def coarse1_b(g, a, b, x):
                b = b if x is None else b + x
                return cd_b(g, a, b) + _bao_b(g, a, b)
        elif LB == 0:                                     # the W grid is the FINE grid = the BAO grid, the coarse level TWO levels below
            _P2 = lambda c: rs.prolong_dual(c, "coif3", 2, tuple(4 * n_ for n_ in c.shape))
            _S2 = lambda f: rs.restrict(f, "coif3", 2)

            def _glob0(e0):
                cd_, cp_ = cdcp(_S2(e0).astype(DT))
                kd_, kp_ = _bao(e0)
                # as LB = 1 with two levels: the long range's potential on the F = 4 grid = the coarse level's + the BAO level's
                # restricted as a field (2^-3/2 per level -> 2^-3)
                return ((_P2(cd_) + kd_).astype(DT), (_P2(cp_) + kp_).astype(DT), (cp_ + 2.0 ** -3.0 * _S2(kp_)).astype(DT))
            coarse1_f = jax.jit(_glob0)
            #   g_e0 = S2^T A^T (8 S2 a, 8 S2 b + x) + K_d a + K_p (b + 2^-3 S2^T x),   S2^T = 2^-3 P2   (the LB = 1 transpose, two levels)
            _A_T0 = lambda cts: jax.vjp(cdcp, jnp.zeros(cshape, DT))[1](cts)

            def _glob0_T(a, b, x):
                (g4,) = _A_T0(((8.0 * _S2(a)).astype(DT), (8.0 * _S2(b) + x).astype(DT)))
                return (_P2(g4) / 8.0 + _bl.apply(a, BAO["d"], _rk) + _bl.apply(b + _P2(x) / 64.0, BAO["p"], _rk)).astype(DT)
            if ENV.get("IC_BAO_T", "hand") == "vjp":
                _glob0_b = jax.jit(lambda g, a, b, x: jax.vjp(_glob0, g)[1]((a, b, x))[0])
            else:
                _glob0_Tj = jax.jit(_glob0_T)
                _glob0_b = lambda g, a, b, x: _glob0_Tj(a, b, x)
            coarse1_b = lambda g, a, b, x: _glob0_b(g, a, b, to0(jnp.zeros(cshape, DT)) if x is None else x)
        else:                                             # LB = 1: the W grid is the BAO grid, the coarse level one level below it
            _P1 = lambda c: rs.prolong_dual(c, "coif3", 1, tuple(2 * n_ for n_ in c.shape))

            def _glob(e2):
                cd_, cp_ = cdcp(rs.restrict(e2, "coif3", 1).astype(DT))
                kd_, kp_ = _bao(e2)
                # the long range (lptbc) reads the displacement potential on the F = 4 grid: the coarse level's plus the BAO
                # level's restricted as a FIELD (2^-3/2 S per level: the inverse scaling of prolong_dual)
                return ((_P1(cd_) + kd_).astype(DT), (_P1(cp_) + kp_).astype(DT),
                        (cp_ + 2.0 ** -1.5 * rs.restrict(kp_, "coif3", 1)).astype(DT))
            coarse1_f = jax.jit(_glob)
            # the transpose, HAND-WRITTEN (2026-11-16; IC_BAO_T=vjp restores jax.vjp of _glob: 0.19 s of a 1.19 s gradient at C = 256):
            #   md = P1 cd + K_d e2,  mp = P1 cp + K_p e2,  cp_lr = cp + c S K_p e2,  (cd, cp) = A (S e2),   c = 2^-3/2,  P1 = 2^3/2 S^T
            #   g_e2 = S^T A^T (2^3/2 S a,  2^3/2 S b + x)  +  K_d a  +  K_p (b + c S^T x)
            # with S^T = 2^-3/2 P1, A^T as the VJP of the linear pole-solve + K_B stage, and
            # K^T = K: the kernels are radial, and their Tucker truncation projects onto a reflection-invariant subspace, so the
            # applied operator is even in every axis (checked by the IC adjoint gate, investigations/gate_ic_adjoint.py).
            _S1 = lambda f: rs.restrict(f, "coif3", 1)
            # (jax.linear_transpose of cdcp fails in JAX 0.9 -- "ValAccum is not a valid JAX type" inside the batched pole solves; the VJP at
            # a zero primal is the same linear map, and XLA drops the unused primal)
            _A_T = lambda cts: jax.vjp(cdcp, jnp.zeros(cshape, DT))[1](cts)
            _c15 = 2.0 ** 1.5

            def _glob_T(a, b, x):
                (g4,) = _A_T(((_c15 * _S1(a)).astype(DT), (_c15 * _S1(b) + x).astype(DT)))
                return (_P1(g4) / _c15 + _bl.apply(a, BAO["d"], _rk) + _bl.apply(b + _P1(x) / 8.0, BAO["p"], _rk)).astype(DT)
            if ENV.get("IC_BAO_T", "hand") == "vjp":
                _glob_b = jax.jit(lambda g, a, b, x: jax.vjp(_glob, g)[1]((a, b, x))[0])
            else:
                _glob_Tj = jax.jit(_glob_T)
                _glob_b = lambda g, a, b, x: _glob_Tj(a, b, x)
            coarse1_b = lambda g, a, b, x: _glob_b(g, a, b, to0(jnp.zeros(cshape, DT)) if x is None else x)

    # LH_IC_GSPLIT (2026-11-18, multi-node production): the global coarse stages split over EVERY GPU of the job (hyppm/ic/coarse_dist.py:
    # pole solves and kernel slabs dealt out, one device psum) instead of each rank evaluating the whole global operator on its own GPUs.
    # auto = on with more than one process; 1 forces it (one process: over the local devices), 0 = the per-rank operators above. Same values
    # up to the summation order (gate tests/diffpm/coarse_dist_check.py: 1e-13 float64). The cotangent inputs of the adjoints are already
    # allreduced (ar_dev), so every rank passes the same data, as the forward does.
    _gs = ENV.get("LH_IC_GSPLIT", "auto")
    if coarse_batched and (_gs == "1" or (_gs == "auto" and DI.NPROC > 1)):
        from hyppm.ic import coarse_dist as _CD
        _gdev = None if DI.NPROC > 1 else DI.local_devices(NDEV)
        _ctr = jax.jit(lambda g: g - jnp.mean(g))
        _c2w, _c2b = _CD.from_specs((F["c2"],), 16, 12, devices=_gdev)
        c2_f = lambda g: _c2w(_ctr(g))[0].astype(DT)
        c2_b = lambda g, ct: _ctr(_c2b(_ctr(g), (ct,))).astype(DT)
        _kd = lambda s_: s_["kernel"] if isinstance(s_, dict) else s_.kernel
        if BAO is None or LB == 2:
            _x = None if BAO is None else [[_kd(BAO["d"])], [_kd(BAO["p"])]]
            _cw0, _cb0 = _CD.from_specs((F["cd"], F["cp"]), 12, 12, extra_kernels=_x, devices=_gdev)
            _cw = _cw0 if IR is None else (lambda g: _add2(_cw0(g), _irf(g)))
            _cb = _cb0 if IR is None else (lambda g, cts: _cb0(g, cts) + _irb(*cts))
            coarse1_f = lambda g: tuple(o.astype(DT) for o in _cw(g)) + (None,)
            coarse1_b = lambda g, a, b, x: _cb(g, (a, b if x is None else b + x)).astype(DT)
        else:                                             # LB = 1 / 0: the coarse level one / two coif3 levels below the BAO (W) grid
            _cw0, _cb0 = _CD.from_specs((F["cd"], F["cp"]), 12, 12, devices=_gdev)
            _cw = _cw0 if IR is None else (lambda g: _add2(_cw0(g), _irf(g)))
            _cb = _cb0 if IR is None else (lambda g, cts: _cb0(g, cts) + _irb(*cts))
            _kw, _kb = _CD.kernels_only([[_kd(BAO["d"])], [_kd(BAO["p"])]], devices=_gdev)
            _nl = 1 if LB == 1 else 2
            _cf, _cx, _pt = (2.0 ** 1.5, 2.0 ** -1.5, 1.0 / 8.0) if LB == 1 else (8.0, 2.0 ** -3.0, 1.0 / 64.0)
            _S = jax.jit(lambda f: rs.restrict(f, "coif3", _nl).astype(DT))
            _Pr = jax.jit(lambda c: rs.prolong_dual(c, "coif3", _nl, tuple((2 ** _nl) * n_ for n_ in c.shape)).astype(DT))
            _comb = jax.jit(lambda pcd, pcp, kd_, kp_, cp_, skp: ((pcd + kd_).astype(DT), (pcp + kp_).astype(DT), (cp_ + _cx * skp).astype(DT)))

            def coarse1_f(e):
                cd_, cp_ = _cw(_S(e))
                kd_, kp_ = _kw(e)
                return _comb(_Pr(cd_), _Pr(cp_), kd_, kp_, cp_, _S(kp_))
            _zc = {}

            def coarse1_b(g, a, b, x):
                # md = P cd + K_d e, mp = P cp + K_p e, cp_lr = cp + c S K_p e, (cd, cp) = A (S e):
                #   g_e = S^T A^T (cf S a, cf S b + x) + K_d^T a + K_p^T (b + c S^T x),  S^T = P / cf  (as the hand-written transposes above)
                if "c" not in _zc:
                    _zc["c"] = to0(jnp.zeros(cshape, DT))
                    _zc["w"] = jnp.zeros_like(a)
                g4 = _cb(_zc["c"], (_cf * _S(a), _cf * _S(b) + (0.0 if x is None else x)))
                gk = _kb(_zc["w"], (a, b if x is None else b + _pt * _Pr(x)))
                return (_Pr(g4) / _cf + gk).astype(DT)
        print(f"[ic] global coarse stages split over {(DI.NPROC * jax.local_device_count() if DI.MPI_ON else jax.device_count()) if _gdev is None else len(_gdev)} GPU(s) (LH_IC_GSPLIT={_gs})",
              flush=True)

    # external IR fields at the 256 / 128 per Gpc/h tiers (LB = 1 / 0; 2026-11-22): there (cd, cp) live one / two coif3 levels below the
    # W grid inside the compiled coarse stage, so the caller's fields x = (x_d, x_p) on the F = 4 grid are added AFTER it:
    # md += P x_d, mp += P x_p, cp_lr += x_p (P = prolong_dual, n levels), and their cotangents are P^T a = cf S a and cf S b + x_lr --
    # exactly what the stage's own transpose feeds the pole solves.
    if IR is not None and IR_EXT["on"] and BAO is not None and LB in (0, 1):
        _nx = 1 if LB == 1 else 2
        _cfx = 2.0 ** (1.5 * _nx)
        _Px = jax.jit(lambda c: rs.prolong_dual(c, "coif3", _nx, tuple((2 ** _nx) * n_ for n_ in c.shape)).astype(DT))
        _Sx = jax.jit(lambda f_: rs.restrict(f_, "coif3", _nx).astype(DT))
        _c1f0, _c1b0 = coarse1_f, coarse1_b

        def coarse1_f(g):
            md, mp, clr = _c1f0(g)
            xd, xp = _irf(g)
            return md + _Px(xd), mp + _Px(xp), clr + xp

        def coarse1_b(g, a, b, x):
            IR_EXT["ct"] = (_cfx * _Sx(a), _cfx * _Sx(b) + (0.0 if x is None else x))
            return _c1b0(g, a, b, x)

    # psi_2's coarse Poisson level with the IR split (fits with F["ir"]["c2_band"]; 2026-11-21): F["c2"] is then the BAND 1 / k^2 (1 - S)
    # and the long band is added here, whichever of the three c2 paths above is active -- from one FFT of the restricted S2
    # (irlevel.make_on_coarse2), or, with HYPPM_IC_IR_EXT=1, from the caller's field IR_EXT["fields2"] (phi_2's long band on this
    # model's coarse grid; its cotangent is left in IR_EXT["ct2"]).
    if IR is not None and IR.get("c2_band"):
        _c2f0, _c2b0 = c2_f, c2_b
        if IR_EXT["on"]:
            def _ir2f(g):
                assert IR_EXT.get("fields2") is not None, "HYPPM_IC_IR_EXT=1: set fftfree_ic_chunked.IR_EXT['fields2'] (phi_2's long band) first"
                return to0(jnp.asarray(IR_EXT["fields2"], DT))

            def _ir2b(ct):
                IR_EXT["ct2"] = ct
                return 0.0
        else:
            _ir2f0, _ = _il.make_on_coarse2(cshape, IR, DT)
            _ir2f = jax.jit(_ir2f0)
            _ir2b = jax.jit(lambda ct: jax.vjp(_ir2f0, jnp.zeros(cshape, DT))[1](ct)[0])
        c2_f = lambda g: _c2f0(g) + _ir2f(g)
        c2_b = lambda g, ct: _c2b0(g, ct) + _ir2b(ct)

    # ---- window index sets: PER-AXIS (3, n) int32 indices into the fine (through the frame) / coarse grids, per group
    # (a window is a periodic box: 3 n ints replace n^3 flat indices -- these were ~16 GB of host int32 on the DESI slab)
    def ravel(lo, n, shp, fine=None):
        # fine=None: decided by the shape; at 128 per Gpc/h (LB = 0) the W grid HAS the fine grid's shape but its fields are the global
        # coarse-stage fields on the device, so its windows are indexed like every other coarse window (fine=False)
        if (shp == shape) if fine is None else fine:      # fine: through the frame (host)
            return frame.axes(tuple(int(v) for v in lo), n)
        return jnp.asarray(onp.stack([(lo[a] + onp.arange(n)) % shp[a] for a in range(3)]).astype(onp.int32))
    stack = lambda xs: toH(jnp.asarray(onp.stack(xs))) if isinstance(xs[0], onp.ndarray) else jnp.stack(xs)
    groups = [chunks[i:i + NDEV] for i in range(0, len(chunks), NDEV)]
    orig = lambda c: onp.array([c[0] * C, c[1] * C, c[2] * C])
    W1 = [stack([ravel(orig(c) - RH, C + 2 * RH, shape) for c in g]) for g in groups]
    W2 = [stack([ravel(orig(c) - E1 - HF, nR + 2 * HF, shape) for c in g]) for g in groups]
    WC = [stack([ravel((orig(c) - E1 - 8) // FCW - HC, ncw, cshapeW, fine=False) for c in g]) for g in groups]
    WC2 = [stack([ravel((orig(c) - Bp - 8) // FC - HC, ncw2, cshape) for c in g]) for g in groups]
    WB = [stack([ravel(orig(c) // FC, Cc, cshape) for c in g]) for g in groups]        # core blocks (F = 4 grid: the S2 blocks)
    WBW = [stack([ravel(orig(c) // FCW, CcW, cshapeW, fine=False) for c in g]) for g in groups]    # core blocks on the W grid (the pass-1 noise)
    ar_dev = lambda a: to0(jnp.asarray(DI.allreduce(onp.asarray(a)))) if DI.NPROC > 1 else a
    io1, io2 = mk_io(C + 2 * RH, lshape), mk_io(nR + 2 * HF, lshape)
    ioc, ioc2, iob = mk_io(ncw, cshapeW), mk_io(ncw2, cshape), mk_io(Cc, cshape)
    iobW = mk_io(CcW, cshapeW)
    core = onp.zeros((L,) * 3, onp.float32)
    core[B:B + C, B:B + C, B:B + C] = 1.0
    corep = onp.zeros((Lp,) * 3, onp.float32)                                       # the psi windows' core (host path)
    corep[Bp:Bp + C, Bp:Bp + C, Bp:Bp + C] = 1.0

    def forward(eps, keep_windows=True, device=False):
        """eps: the global noise (host / CPU backend). Returns (per LOCAL group (dL, psi1, psi2) windows, or None
        if not keep_windows) and the cache for the adjoint / group_windows. device=True: the windows stay on
        the group's GPUs, already in the caller's layout (P1 (4, L^3, 3), P2 (4, L^3, 3), dL (4, L, L, L))."""
        if device:
            return forward_dev(eps, keep_windows)
        glo = to0(jnp.zeros(cshapeW, DT))
        for w1, wb in zip(W1, WBW):
            glo = iobW[1](glo, to0(p1_f(sh(nwin(io1, eps, w1)))), wb)
        glo = ar_dev(glo)
        if ZEXT["on"] and ZEXT["glo"] is not None:
            glo = glo + to0(jnp.asarray(ZEXT["glo"], DT))
        PF.mark("ic.pass1", glo)
        cd, cp, cplr = coarse1_f(glo)
        PF.mark("ic.coarse1", cd, cp)
        g2 = to0(jnp.zeros(cshape, DT))
        raw = []
        s_d, s_p = 0.0, onp.zeros(3)
        for w2, wc, wb in zip(W2, WC, WB):
            dl, p1, p2f, slo = p2_f(sh(nwin(io2, eps, w2)), sh(ioc[0](cd, wc)), sh(ioc[0](cp, wc)))
            PF.mark("ic.pass2", dl, p1, p2f, slo)
            g2 = iob[1](g2, to0(slo), wb)
            dl, p1, p2f = toH(dl), toH(p1), toH(p2f)
            PF.mark("ic.pass2_toH", dl, p1, p2f)
            s_d = s_d + float(jnp.sum(dl * core, dtype=jnp.float64))
            s_p = s_p + onp.asarray([float(jnp.sum(p1[:, a] * corep, dtype=jnp.float64)) for a in range(3)])
            PF.mark("ic.pass2_means")
            raw.append((dl, p1, p2f) if keep_windows else None)
            del dl, p1, p2f, slo
        g2 = ar_dev(g2)
        if ZEXT["on"] and ZEXT["g2"] is not None:
            g2 = g2 + to0(jnp.asarray(ZEXT["g2"], DT))
        c2 = c2_f(g2)
        PF.mark("ic.coarse2", c2)
        s_d = DI.allreduce_scalar(s_d)
        s_p = onp.asarray([DI.allreduce_scalar(v) for v in s_p])
        if ZEXT["on"]:
            s_d = s_d + float(ZEXT["s_d"] or 0.0)
            s_p = s_p + (onp.zeros(3) if ZEXT["s_p"] is None else onp.asarray(ZEXT["s_p"], onp.float64))
        m_d, m_p = s_d / Ntot, onp.asarray(s_p) / Ntot
        if _NOMEAN:                                        # a nested box: its mean is physical (the outer box's long modes), not removed
            m_d, m_p = 0.0, onp.zeros(3)
        cache = dict(glo=glo, cd=cd, cp=cp, cp_lr=cplr, g2=g2, c2=c2, m_d=m_d, m_p=m_p)
        if not keep_windows:
            return None, cache
        out = []
        for (dl, p1, p2f), wc2 in zip(raw, WC2):
            dc2 = toH(fin_f(sh(ioc2[0](c2, wc2))))
            out.append((dl - m_d, p1 - jnp.asarray(m_p, DT)[None, :, None, None, None], -(p2f + dc2)))
        return out, cache

    _ixc = {}

    def ix(e, w):
        """the window's index arrays on e's device: a cached GPU copy when e (the noise) is on the GPU, else w itself."""
        if isinstance(e, jax.Array) and next(iter(e.devices())).platform != "cpu":
            k = id(w)
            if k not in _ixc:
                _ixc[k] = (w, to0(w))
            return _ixc[k][1]
        return w

    def nwin(io, e, w):
        """the noise windows of one group: io[0](e, ix(e, w)) for a noise ARRAY; for a block-owned on-demand noise (hyppm/ic/block_noise.py,
        DIFFPM_DESIGN.md 21.1) each device's window is generated on that device from the windows' periodic lower corners -- no whole-box
        noise exists anywhere. Same cells either way."""
        if hasattr(e, "window") and hasattr(e, "block"):
            wa = onp.asarray(w)
            lw = wa.shape[-1]
            devs_ = DI.local_devices(NDEV)
            parts = []
            for d in range(wa.shape[0]):
                with jax.default_device(devs_[d % len(devs_)]):
                    parts.append(e.window(tuple(int(wa[d, a][0]) for a in range(3)), (lw, lw, lw)))
            return jax.device_put_sharded(parts, devs_[:len(parts)]) if len(parts) == len(devs_) else jnp.stack(parts)
        return io[0](e, ix(e, w))

    def _isbn(e):
        return hasattr(e, "window") and hasattr(e, "block")

    def gacc_add(geps, io, cot, w, place):
        """accumulate one group's noise-window cotangents: scatter-add into the whole-box array (io[1]), or -- block-owned noise -- into
        the owning blocks (BlockGrad.add_window, the transpose of nwin; DIFFPM_DESIGN.md 21.1)."""
        if hasattr(geps, "add_window"):
            wa, ca = onp.asarray(w), onp.asarray(cot)
            for d in range(wa.shape[0]):
                geps.add_window(tuple(int(wa[d, a][0]) for a in range(3)), ca[d])
            return geps
        return io[1](geps, place(cot), place(w) if place is not toH else w)

    def eps_on(e):
        """the device modes' noise placement (LH_IC_EPSDEV): on GPU 0 when small enough, else as given (host)."""
        if hasattr(e, "window") and hasattr(e, "block"):          # block-owned noise: produced per window on demand (nwin)
            return e
        if EPSDEV == "1" or (EPSDEV == "auto" and int(onp.prod(e.shape)) * 4 <= 6e9):
            return to0(e)
        return e

    def _memprobe(tag):
        """per-device bytes in use and the largest live arrays (host-side metadata only, no device allocation)."""
        for d in jax.local_devices():
            st = d.memory_stats() or {}
            print(f"[memprobe] {tag}: {d} in use {st.get('bytes_in_use', 0) / 2 ** 30:.2f} GiB", flush=True)
        big = {}
        for a in jax.live_arrays():
            for sd in a.addressable_shards:
                k = (str(sd.device), tuple(a.shape), str(a.dtype))
                big[k] = big.get(k, 0) + sd.data.nbytes
        for (dv, shp, dt), b in sorted(big.items(), key=lambda kv: -kv[1])[:25]:
            print(f"[memprobe]   {dv} {shp} {dt}: {b / 2 ** 30:.2f} GiB", flush=True)
        import gc
        import types
        for a in jax.live_arrays():                          # who holds the largest arrays on GPU 0
            if a.nbytes < 2 ** 30 or str(next(iter(a.devices()))) != str(jax.local_devices()[0]):
                continue
            refs = []
            for r in gc.get_referrers(a):
                if isinstance(r, types.FrameType):
                    refs.append(f"frame {r.f_code.co_name}:{[k for k, v in r.f_locals.items() if v is a][:3]}")
                elif isinstance(r, dict):
                    refs.append(f"dict keys {[k for k, v in r.items() if v is a][:3]}")
                elif isinstance(r, (list, tuple)):
                    refs.append(f"{type(r).__name__}[{len(r)}]")
                elif isinstance(r, types.CellType):
                    refs.append("closure cell")
                else:
                    refs.append(type(r).__name__)
            print(f"[memprobe]   holder of {tuple(a.shape)} {a.nbytes / 2 ** 30:.2f} GiB: {refs[:6]}", flush=True)

    def forward_dev(eps, keep_windows=True):
        eps = eps_on(eps)
        glo = to0(jnp.zeros(cshapeW, DT))
        for w1, wb in zip(W1, WBW):
            glo = iobW[1](glo, to0(p1_f(sh(nwin(io1, eps, w1)))), wb)
        glo = ar_dev(glo)
        if ZEXT["on"] and ZEXT["glo"] is not None:
            glo = glo + to0(jnp.asarray(ZEXT["glo"], DT))
        PF.mark("ic.pass1", glo)
        cd, cp, cplr = coarse1_f(glo)
        PF.mark("ic.coarse1", cd, cp)
        g2 = to0(jnp.zeros(cshape, DT))
        raw = []
        s_d, s_p = 0.0, onp.zeros(3)
        psis = []
        for w2, wc, wb in zip(W2, WC, WB):
            e2w, cdw_, cpw_ = sh(nwin(io2, eps, w2)), sh(ioc[0](cd, wc)), sh(ioc[0](cp, wc))
            PF.mark("ic.p2win", e2w, cdw_, cpw_)                  # profiling only (LH_PROF): the window extraction
            if ENV.get("LH_IC_MEMPROBE") == "1":         # diagnostics: what is resident before the pass-2 kernel
                _memprobe("before pass 2")
            if PSIPARK or PSIDEV:
                dl, p1, p2f, slo, psi_ = p2_f5(e2w, cdw_, cpw_)
                psis.append(psi_ if PSIDEV else _pin(psi_))
                del psi_
            else:
                if ENV.get("LH_P2_REPEAT") == "1":        # diagnostics: time the kernel alone, in place
                    import time as _tm
                    jax.block_until_ready((e2w, cdw_, cpw_))
                    _t0 = _tm.time(); _pr = p2_f(e2w, cdw_, cpw_); jax.block_until_ready(_pr)
                    print(f"[p2-repeat] PROBE call (before the original): {_tm.time() - _t0:.3f} s", flush=True)
                    del _pr
                    _t0 = _tm.time()
                dl, p1, p2f, slo = p2_f(e2w, cdw_, cpw_)
                if ENV.get("LH_P2_REPEAT") == "1":
                    jax.block_until_ready((dl, p1, p2f, slo))
                    print(f"[p2-repeat] ORIGINAL call: {_tm.time() - _t0:.3f} s", flush=True)
                    _keep = []
                    for _r in range(3):
                        _t0 = _tm.time(); _o = p2_f(e2w, cdw_, cpw_); jax.block_until_ready(_o)
                        print(f"[p2-repeat] repeat {_r} (outputs kept): {_tm.time() - _t0:.3f} s", flush=True)
                        _keep.append(_o)
                    del _keep
            del e2w, cdw_, cpw_
            PF.mark("ic.p2kern", dl, p1, p2f, slo)
            g2 = iob[1](g2, to0(slo), wb)
            a, b = core_sums(dl, p1)
            s_d = s_d + float(onp.asarray(a).sum())
            s_p = s_p + onp.asarray(b).sum(0)
            if keep_windows:
                raw.append((dl, p1, p2f))
            elif PARK:                                     # park on the (pinned) host: re-uploaded, never regenerated
                raw.append(tuple(_pin(v) for v in (dl, p1, p2f)))
                PF.mark("ic.park", *raw[-1])                # LH_PROF only: the (asynchronous) copy down to pinned host memory
            else:
                raw.append(None)
            del dl, p1, p2f, slo
            PF.mark("ic.pass2", g2)
        g2 = ar_dev(g2)
        if ZEXT["on"] and ZEXT["g2"] is not None:
            g2 = g2 + to0(jnp.asarray(ZEXT["g2"], DT))
        c2 = c2_f(g2)
        PF.mark("ic.coarse2", c2)
        s_d = DI.allreduce_scalar(s_d)
        s_p = onp.asarray([DI.allreduce_scalar(v) for v in s_p])
        if ZEXT["on"]:
            s_d = s_d + float(ZEXT["s_d"] or 0.0)
            s_p = s_p + (onp.zeros(3) if ZEXT["s_p"] is None else onp.asarray(ZEXT["s_p"], onp.float64))
        m_d, m_p = s_d / Ntot, onp.asarray(s_p) / Ntot
        if _NOMEAN:                                        # a nested box: its mean is physical (the outer box's long modes), not removed
            m_d, m_p = 0.0, onp.zeros(3)
        cache = dict(glo=glo, cd=cd, cp=cp, cp_lr=cplr, g2=g2, c2=c2, m_d=m_d, m_p=m_p, psi=psis if (PSIPARK or PSIDEV) else None)
        if not keep_windows:
            if PARK:
                cache["park"] = raw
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
        """local group i's windows ON THE GPUs, in the caller's layout (P1, P2, dL): re-uploaded from the host copy the
        forward parked (LH_IC_PARK), else regenerated (pass 2 again). With parked windows the noise is not read (the caller may pass
        eps=None while it keeps the noise parked on the host: 2026-11-04 memory audit)."""
        if cache.get("park") is None:
            eps = eps_on(eps)
        if cache.get("park") is not None:
            dl, p1, p2f = (_unpin(v, sh) for v in cache["park"][i])
            PF.mark("icw.up", dl, p1, p2f)                  # LH_PROF only: the re-upload alone (icw.dev is then the finish arithmetic)
        else:
            dl, p1, p2f, _ = p2_f(sh(nwin(io2, eps, W2[i])), sh(ioc[0](cache["cd"], WC[i])), sh(ioc[0](cache["cp"], WC[i])))
        out = post_f(dl, p1, p2f, fin_f(sh(ioc2[0](cache["c2"], WC2[i]))),
                     jnp.asarray(cache["m_d"], DT), jnp.asarray(cache["m_p"], DT))
        PF.mark("icw.dev", out)
        return out

    def group_windows(eps, i, cache):
        """local group i's (dL, psi1, psi2) windows, regenerated from the cached coarse fields."""
        x2 = sh(nwin(io2, eps, W2[i]))
        PF.mark("icw.ext", x2)
        dl, p1, p2f, _ = p2_f(x2, sh(ioc[0](cache["cd"], WC[i])), sh(ioc[0](cache["cp"], WC[i])))
        PF.mark("icw.pass2", dl, p1, p2f)
        dc2 = toH(fin_f(sh(ioc2[0](cache["c2"], WC2[i]))))
        PF.mark("icw.finish", dc2)
        return (toH(dl) - cache["m_d"], toH(p1) - jnp.asarray(cache["m_p"], DT)[None, :, None, None, None],
                -(toH(p2f) + dc2))

    def adjoint(eps, gouts, cache, device=False, extra=None):
        """gouts: per group (g_dL (4, L^3), g_psi1 (4, 3, L^3), g_psi2 (4, 3, L^3)) -> d/d eps (global, host).
        device=True: the cotangents are GPU-resident pmap outputs (layout (4, L, L, L), (4, 3, L, L, L) x 2)."""
        # extra: optional cotangents w.r.t. the global coarse fields cache["cp"] / cache["c2"] from OTHER consumers of
        # them (the LPT boundary conditions of the chunk-local long range, hyppm.gravity.split.lpt_bc), already summed
        # over ranks; added after this adjoint's own rank sums
        xc_p = None if extra is None else extra.get("cp")
        xc_2 = None if extra is None else extra.get("c2")
        if device:
            return adjoint_dev(eps, gouts, cache, xc_p, xc_2)
        # mean removals: out = raw - (sum over cores of raw) / Ntot
        PF.mark("b.pre_ic_adjoint")
        tot_d = DI.allreduce_scalar(sum(float(jnp.sum(gd, dtype=jnp.float64)) for gd, _, _ in gouts))
        tot_p = [DI.allreduce_scalar(sum(float(jnp.sum(gp[:, a], dtype=jnp.float64)) for _, gp, _ in gouts)) for a in range(3)]
        if ZEXT["on"]:                                     # d out / d s_ext = -(sum of the cores' cotangents) / Ntot
            ZEXT["ct_sd"], ZEXT["ct_sp"] = ((0.0, onp.zeros(3)) if _NOMEAN else (-tot_d / Ntot, -onp.asarray(tot_p) / Ntot))
        gc2 = to0(jnp.zeros(cshape, DT))
        # gouts is consumed IN PLACE: each group's cotangents are replaced by their mean-corrected form, so a
        # rank holds one copy of its groups' window cotangents (~4 GB per group at C = 256), not three
        for i, wc2 in enumerate(WC2):
            gd, gp, g2o = gouts[i]
            gouts[i] = None
            gc2 = ioc2[1](gc2, to0(fin_b(sh(ioc2[0](cache["c2"], wc2)), sh(-g2o))), wc2)
            if _NOMEAN:
                tot_d, tot_p = 0.0, onp.zeros(3)
            gouts[i] = (gd - (tot_d / Ntot) * core, gp - (jnp.asarray(tot_p, DT) / Ntot)[None, :, None, None, None] * corep, -g2o)
            del gd, gp, g2o
        PF.mark("ica.finish_b", gc2)
        gg2 = c2_b(cache["g2"], ar_dev(gc2) if xc_2 is None else ar_dev(gc2) + to0(xc_2))
        if EXTRA.get("g2_ct") is not None:                  # a finer tier's cotangent on this model's coarse 2LPT source (nested.py)
            gg2 = gg2 + to0(jnp.asarray(EXTRA["g2_ct"], DT))
        if ZEXT["on"]:
            ZEXT["ct_g2"] = onp.asarray(gg2)
        PF.mark("ica.coarse2_b", gg2)
        if _isbn(eps):
            from hyppm.ic.block_noise import BlockGrad
            geps = eps.make_grad() if hasattr(eps, "make_grad") else BlockGrad(eps)
        else:
            geps = toH(jnp.zeros(lshape, DT))
        gcd = to0(jnp.zeros(cshapeW, DT))
        gcp = to0(jnp.zeros(cshapeW, DT))
        for i, (w2, wc, wb) in enumerate(zip(W2, WC, WB)):
            gdr, gpr, gp2f = gouts[i]
            gouts[i] = None
            x2 = sh(nwin(io2, eps, w2))
            PF.mark("ica.ext", x2)
            ge2, gcdw, gcpw = p2_b(x2, sh(ioc[0](cache["cd"], wc)), sh(ioc[0](cache["cp"], wc)),
                                   (sh(gdr), sh(gpr), sh(gp2f), sh(iob[0](gg2, wb))))
            PF.mark("ica.pass2_b", ge2, gcdw, gcpw)
            del gdr, gpr, gp2f, x2
            geps = gacc_add(geps, io2, toH(ge2), w2, toH)
            PF.mark("ica.plc")
            gcd = ioc[1](gcd, to0(gcdw), wc)
            gcp = ioc[1](gcp, to0(gcpw), wc)
        gglo = coarse1_b(cache["glo"], ar_dev(gcd), ar_dev(gcp), None if xc_p is None else to0(xc_p))
        if EXTRA.get("glo_ct") is not None:                 # a finer tier's cotangent on this model's coarse noise (nested.py)
            gglo = gglo + to0(jnp.asarray(EXTRA["glo_ct"], DT))
        if ZEXT["on"]:
            ZEXT["ct_glo"] = onp.asarray(gglo)
        PF.mark("ica.coarse1_b", gglo)
        for w1, wb in zip(W1, WBW):
            geps = gacc_add(geps, io1, toH(p1_b(sh(nwin(io1, eps, w1)), sh(iobW[0](gglo, wb)))), w1, toH)
        PF.mark("ica.pass1_b")
        return geps                                        # on frame.lshape (or a BlockGrad): the caller folds it

    def adjoint_dev(eps, gouts, cache, xc_p=None, xc_2=None):
        eps = eps_on(eps)
        PF.mark("b.pre_ic_adjoint")
        tot_d, tot_p = 0.0, onp.zeros(3)
        for gd, gp, _ in gouts:
            a, b = gsums(gd, gp)
            tot_d, tot_p = tot_d + float(onp.asarray(a).sum()), tot_p + onp.asarray(b).sum(0)
        tot_d = DI.allreduce_scalar(tot_d)
        tot_p = onp.asarray([DI.allreduce_scalar(v) for v in tot_p])
        gc2 = to0(jnp.zeros(cshape, DT))
        if _NOMEAN:
            tot_d, tot_p = 0.0, onp.zeros(3)
        if ZEXT["on"]:
            ZEXT["ct_sd"], ZEXT["ct_sp"] = -tot_d / Ntot, -onp.asarray(tot_p) / Ntot
        cdv, cpv = jnp.asarray(tot_d / Ntot, DT), jnp.asarray(tot_p / Ntot, DT)
        for i, wc2 in enumerate(WC2):
            gd, gp, g2o = gouts[i]
            gouts[i] = None
            gc2 = ioc2[1](gc2, to0(fin_b(sh(ioc2[0](cache["c2"], wc2)), neg(g2o))), wc2)
            gouts[i] = gcorr(gd, gp, g2o, cdv, cpv)
            del gd, gp, g2o
        PF.mark("ica.finish_b", gc2)
        gg2 = c2_b(cache["g2"], ar_dev(gc2) if xc_2 is None else ar_dev(gc2) + to0(xc_2))
        if EXTRA.get("g2_ct") is not None:                  # a finer tier's cotangent on this model's coarse 2LPT source (nested.py)
            gg2 = gg2 + to0(jnp.asarray(EXTRA["g2_ct"], DT))
        if ZEXT["on"]:
            ZEXT["ct_g2"] = onp.asarray(gg2)
        PF.mark("ica.coarse2_b", gg2)
        acc_on = to0 if GDEV else toH                       # where the noise gradient is accumulated
        if _isbn(eps):
            from hyppm.ic.block_noise import BlockGrad
            geps = eps.make_grad() if hasattr(eps, "make_grad") else BlockGrad(eps)
        else:
            geps = acc_on(jnp.zeros(lshape, DT))
        gcd = to0(jnp.zeros(cshapeW, DT))
        gcp = to0(jnp.zeros(cshapeW, DT))
        for i, (w2, wc, wb) in enumerate(zip(W2, WC, WB)):
            gdr, gpr, gp2f = gouts[i]
            gouts[i] = None
            if ENV.get("LH_IC_MEMPROBE") == "1":
                _memprobe(f"before adjoint pass 2, group {i}")
            if cache.get("psi") is not None:              # the transpose at the parked psi: no forward re-run
                ge2, gcdw, gcpw = p2_T(_unpin(cache["psi"][i], sh), (gdr, gpr, gp2f, sh(iob[0](gg2, wb))))
            else:
                ge2, gcdw, gcpw = p2_b(sh(nwin(io2, eps, w2)), sh(ioc[0](cache["cd"], wc)), sh(ioc[0](cache["cp"], wc)),
                                       (gdr, gpr, gp2f, sh(iob[0](gg2, wb))))
            del gdr, gpr, gp2f
            PF.mark("ica.pass2_b", ge2, gcdw, gcpw)
            geps = gacc_add(geps, io2, ge2, w2, acc_on)
            gcd = ioc[1](gcd, to0(gcdw), wc)
            gcp = ioc[1](gcp, to0(gcpw), wc)
            PF.mark("ica.plc", gcd)
        gglo = coarse1_b(cache["glo"], ar_dev(gcd), ar_dev(gcp), None if xc_p is None else to0(xc_p))
        if EXTRA.get("glo_ct") is not None:                 # a finer tier's cotangent on this model's coarse noise (nested.py)
            gglo = gglo + to0(jnp.asarray(EXTRA["glo_ct"], DT))
        if ZEXT["on"]:
            ZEXT["ct_glo"] = onp.asarray(gglo)
        PF.mark("ica.coarse1_b", gglo)
        for w1, wb in zip(W1, WBW):
            geps = gacc_add(geps, io1, p1_b(sh(nwin(io1, eps, w1)), sh(iobW[0](gglo, wb))), w1, acc_on)
        PF.mark("ica.pass1_b")
        if ENV.get("LH_OUT_GPU") == "1" and (frame.sharded or DI.NPROC == 1) and GDEV:   # several processes: sharded frames only (folded per rank)
            return geps                                    # the driver's arithmetic is on GPU 0 (LA_DRIVER_DEV=gpu)
        return geps if hasattr(geps, "add_window") else toH(geps)

    return dict(forward=forward, adjoint=adjoint, group_windows=group_windows, group_windows_dev=group_windows_dev,
                L=L, Lp=Lp, groups=groups,
                _dbg=dict(p2_f=p2_f, p2_b=p2_b, io2=io2, ioc=ioc, W2=W2, WC=WC, sh=sh))   # diagnostics only
