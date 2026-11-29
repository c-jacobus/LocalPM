"""The IR level: survey-scale modes k <~ k_s, by one FFT on a coarse grid (user plan step A;
FFT_FREE_IC_RESULTS.md, IR0-IR2).

Why it exists. N4a found the displacement cannot be synthesised to 1e-3 by any per-region operator
at a useful margin: Psi's variance lives at k ~ 0.01-0.05. IR1 showed the fix is a band split of the
target, with the long band moved to a grid where a very large domain is cheap:

    T  =  R                  fine, separable Gaussians, exactly local (sepconv)
        + [T (1 - S) - R]    coarse multigrid at h_lo, refit to this band (short range: every pole
                             screened beyond ~3/k_s drops out of the fit)
        + T S                IR level at h_ir, this module:   S(k) = exp(-(k/k_s)^2)

At k = 0 the IR symbol is 0 and the coarse level carries -R(0) (`CoarseSpec.dc`), so the total
response there is exactly T(0) = 0 (IR0).

The IR noise is the fine noise restricted by `levels_ir` further coif3 levels below the coarse grid
(whiteness preserved), so all three levels see ONE white-noise field. The IR field is prolonged back
onto the coarse grid and added to the coarse field before the existing prolongation/derivative. The
full restriction + prolongation chain multiplies a smooth mode by the cascaded passband
|S_hat(k)|^2 over all (levels_lo + levels_ir) levels, which is divided out of the IR symbol; the
symbol must stay well inside the IR grid's Nyquist for that to be accurate (IR1: k_s <= ~0.03 at
h_ir = 31.25 Mpc/h, where the floor is 7e-4 in Psi; 7e-5 at k_s = 0.02).

The domain is periodic here. For an aperiodic survey the IR box is simply made large (IR2 sizes it)
and, optionally, zero-padded (`pad=2`: open boundaries); cells at h_ir are ~4000x cheaper than fine
ones, so the margin costs nothing. This is the one FFT in the IC path -- a deliberate, scoped
exception, applied once per pass at survey scale, like the Wiener solve.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as onp
import jax
import jax.numpy as jnp

from . import gauss_fit as gf
from . import multilevel as ml
from . import restriction as rs


def split_S(k, k_s, order=1):
    """the IR share of the target: S = exp(-(k / k_s)^2) (order 1), or 1 - (1 - S)^order -- the band 1 - S_order = (1 - S)^order then has a
    zero of order 2 * order at k = 0 (order 2, 2026-11-21: the band's low-k leak falls from (k / k_s)^2 to (k / k_s)^4, which is what a
    per-tile window needs: DIFFPM_DESIGN.md 14.1 "the band level per tile")."""
    g = onp.exp(-(onp.asarray(k, float) / k_s) ** 2)
    return 1.0 - (1.0 - g) ** int(order)


def fit_coarse_band(kind, fit_d, fit_p, pk, k_s, s_min_factor=3.0, order=1, **co):
    """The coarse multigrid refit to T (1 - S) - R (the fine operator R is complemented as before).
    Poles start at screening ~ s_min_factor / k_s instead of the survey scale."""
    h = fit_d.h

    def full(k):
        td, tp = gf.targets(onp.maximum(k, 1e-12), h, pk)
        return td if kind == "delta" else tp

    def tfn(k):
        return full(k) * (1.0 - split_S(k, k_s, order))
    # errors (and LS weights) relative to the FULL target: the band target vanishes at k -> 0
    return ml.fit_coarse(kind, fit_d, fit_p, pk, target_fn=tfn, norm_fn=full,
                         s_min=(k_s / s_min_factor) ** 2, **co)


@dataclass
class IRSpec:
    h_fine: float
    k_s: float
    levels_lo: int = 2          # fine -> coarse (h_lo = 4 h)
    levels_ir: int = 2          # coarse -> IR   (h_ir = 16 h)
    filt: str = "coif3"
    pb_floor: float = 1e-3
    order: int = 1              # split_S's order

    @property
    def h_lo(self):
        return self.h_fine * 2 ** self.levels_lo

    @property
    def h_ir(self):
        return self.h_lo * 2 ** self.levels_ir


def ir_symbols(n, spec: IRSpec, pk):
    """(delta, phi) symbols on the rfft lattice of an n^3 IR grid: T S (h_fine/h_ir)^{3/2} divided by
    the cascaded passband of the whole restriction/prolongation chain."""
    h = spec.h_ir
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d=h)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d=h)
    KX, KY, KZ = k1[:, None, None], k1[None, :, None], kz[None, None, :]
    K = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    Ks = onp.where(K > 0, K, 1.0)
    td, tp = gf.targets(Ks, spec.h_fine, pk)
    L = spec.levels_lo + spec.levels_ir
    pb = lambda k: rs.passband_1d(onp.abs(k), spec.h_fine, spec.filt, L)
    PB = onp.maximum(pb(KX) * pb(KY) * pb(KZ), spec.pb_floor)
    fac = split_S(Ks, spec.k_s, spec.order) * (spec.h_fine / h) ** 1.5 / PB
    sd = onp.where(K > 0, td * fac, 0.0)
    sp = onp.where(K > 0, tp * fac, 0.0)
    return sd, sp


def apply_ir(eps_ir, sym, pad=1):
    """sym * eps_ir by one real FFT; pad = 2 zero-pads (open boundaries). Returns eps_ir's shape."""
    n = eps_ir.shape[0]
    if pad > 1:
        eps_ir = jnp.zeros((pad * n,) * 3, eps_ir.dtype).at[:n, :n, :n].set(eps_ir)
    f = jnp.fft.rfftn(eps_ir)
    out = jnp.fft.irfftn(f * jnp.asarray(sym, f.real.dtype), s=eps_ir.shape)
    return out[:n, :n, :n].astype(eps_ir.dtype)


def ir_on_coarse(eps_lo, spec: IRSpec, syms):
    """IR contribution (delta, phi) on the coarse grid from the coarse-grid noise eps_lo."""
    n_lo = eps_lo.shape[0]
    e_ir = rs.restrict(eps_lo, spec.filt, spec.levels_ir)
    P = lambda c: rs.prolong_dual(c, spec.filt, spec.levels_ir, (n_lo,) * 3)
    return P(apply_ir(e_ir, syms[0])), P(apply_ir(e_ir, syms[1]))


# ----------------------------------------------------------------------------- production form (2026-11-20, DIFFPM_DESIGN.md sec 14)
# The gate functions above take the spectrum callable and a cubic grid. The engine needs neither: the fits pickle carries a radial
# table of the targets (so no spectrum object at model build), and the coarse grid is a box of any shape.
def tabulate(spec: IRSpec, pk, k_lo=1e-6, n=8192):
    """F["ir"]: the IR level's recipe + radial tables of the (delta, phi) targets. phi is stored as tp k^2 (smooth; tp itself is a
    steep power law at low k and would interpolate badly)."""
    k = onp.geomspace(k_lo, 1.05 * onp.sqrt(3.0) * onp.pi / spec.h_ir, n)
    td, tp = gf.targets(k, spec.h_fine, pk)
    return dict(k_s=float(spec.k_s), h_fine=float(spec.h_fine), levels_lo=int(spec.levels_lo), levels_ir=int(spec.levels_ir),
                filt=spec.filt, pb_floor=float(spec.pb_floor), order=int(spec.order), k=k, td=onp.asarray(td, float), tpk2=onp.asarray(tp, float) * k ** 2)


def symbols_box(shape_ir, ir):
    """ir_symbols on the rfft lattice of an IR grid of ANY shape, from the tabulated targets (periodic box)."""
    h = ir["h_fine"] * 2 ** (ir["levels_lo"] + ir["levels_ir"])
    ks = [2 * onp.pi * onp.fft.fftfreq(shape_ir[0], d=h), 2 * onp.pi * onp.fft.fftfreq(shape_ir[1], d=h),
          2 * onp.pi * onp.fft.rfftfreq(shape_ir[2], d=h)]
    KX, KY, KZ = ks[0][:, None, None], ks[1][None, :, None], ks[2][None, None, :]
    K = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    Ks = onp.where(K > 0, K, 1.0)
    lk = onp.log(Ks)
    td = onp.interp(lk, onp.log(ir["k"]), ir["td"])
    tp = onp.interp(lk, onp.log(ir["k"]), ir["tpk2"]) / Ks ** 2
    L = ir["levels_lo"] + ir["levels_ir"]
    pb = lambda k: rs.passband_1d(onp.abs(k), ir["h_fine"], ir["filt"], L)
    PB = onp.maximum(pb(KX) * pb(KY) * pb(KZ), ir["pb_floor"])
    fac = split_S(Ks, ir["k_s"], ir.get("order", 1)) * (ir["h_fine"] / h) ** 1.5 / PB
    return onp.where(K > 0, td * fac, 0.0), onp.where(K > 0, tp * fac, 0.0)


def make_on_coarse(cshape, ir, dtype=jnp.float32):
    """x (the noise on the coarse F = 4 grid, periodic box `cshape`) -> the IR level's (delta, phi) on that grid: restrict
    `levels_ir` coif3 levels, ONE real FFT with the tabulated symbols, prolong back. Linear; its transpose is jax.vjp of it."""
    f = 2 ** ir["levels_ir"]
    assert all(n % f == 0 for n in cshape), ("the IR level needs the coarse grid divisible by %d" % f, cshape)
    shape_ir = tuple(n // f for n in cshape)
    sd, sp = symbols_box(shape_ir, ir)
    cdt = jnp.complex128 if dtype == jnp.float64 else jnp.complex64
    # the symbols enter as ARGUMENTS of the jitted function (a closed-over array is constant-folded on the host)
    sd, sp = jnp.asarray(sd, dtype), jnp.asarray(sp, dtype)

    def on_coarse(x, sd_, sp_):
        e = rs.restrict(x, ir["filt"], ir["levels_ir"]).astype(dtype)
        fe = jnp.fft.rfftn(e).astype(cdt)
        P = lambda c: rs.prolong_dual(c, ir["filt"], ir["levels_ir"], tuple(cshape))
        return (P(jnp.fft.irfftn(fe * sd_, s=shape_ir).astype(dtype)).astype(dtype),
                P(jnp.fft.irfftn(fe * sp_, s=shape_ir).astype(dtype)).astype(dtype))
    return (lambda x: on_coarse(x, sd, sp)), shape_ir


def taper_box(f, n):
    """an EXTERNAL IR field cut to a nested box is not periodic, but the box's own operators wrap: across the wrap seam the field jumps by
    O(its rms) in one cell and the derivative of phi there is a displacement of hundreds of Mpc/h (the first full-forward nesting run
    crashed on particles thrown out of their tile, job 61724177). Multiply by a smoothstep that falls to 0 over the outermost n cells of
    every face: the field is then periodic (0 at the faces) and its gradient bounded (~ rms / (n h)). Only cells inside the discarded
    apron are changed; choose n well inside it."""
    f = onp.asarray(f)
    w = onp.ones(f.shape[-1])
    t = (onp.arange(n) + 0.5) / n
    w[:n] = t * t * (3 - 2 * t)
    w[-n:] = w[:n][::-1]
    assert f.shape[-1] == f.shape[-2] == f.shape[-3]
    return f * w[:, None, None] * w[None, :, None] * w[None, None, :]


def make_on_coarse2(cshape, ir, dtype=jnp.float32):
    """the IR level of psi_2's Poisson: g (S2 restricted to the coarse F = 4 grid, as the noise is) -> the long band of phi_2 on that
    grid, -> 1 / k^2 S(k) by one FFT two coif3 levels down (the same scaling and passband compensation as the linear phi symbol; no
    spectrum). Linear; transpose = its VJP."""
    f = 2 ** ir["levels_ir"]
    assert all(n % f == 0 for n in cshape), cshape
    shape_ir = tuple(n // f for n in cshape)
    sym = symbol2_box(shape_ir, ir)
    cdt = jnp.complex128 if dtype == jnp.float64 else jnp.complex64
    sym = jnp.asarray(sym, dtype)

    def on_coarse(g, s_):
        e = rs.restrict(g, ir["filt"], ir["levels_ir"]).astype(dtype)
        o = jnp.fft.irfftn(jnp.fft.rfftn(e).astype(cdt) * s_, s=shape_ir).astype(dtype)
        return rs.prolong_dual(o, ir["filt"], ir["levels_ir"], tuple(cshape)).astype(dtype)
    return (lambda g: on_coarse(g, sym)), shape_ir


def symbol2_box(shape_ir, ir):
    """phi_2's IR symbol on the rfft lattice of the IR grid: 1 / k^2 S(k), with the scaling and passband of make_on_coarse2."""
    h = ir["h_fine"] * 2 ** (ir["levels_lo"] + ir["levels_ir"])
    ks = [2 * onp.pi * onp.fft.fftfreq(shape_ir[0], d=h), 2 * onp.pi * onp.fft.fftfreq(shape_ir[1], d=h),
          2 * onp.pi * onp.fft.rfftfreq(shape_ir[2], d=h)]
    KX, KY, KZ = ks[0][:, None, None], ks[1][None, :, None], ks[2][None, None, :]
    K = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    Ks = onp.where(K > 0, K, 1.0)
    L = ir["levels_lo"] + ir["levels_ir"]
    pb = lambda k: rs.passband_1d(onp.abs(k), ir["h_fine"], ir["filt"], L)
    PB = onp.maximum(pb(KX) * pb(KY) * pb(KZ), ir["pb_floor"])
    return onp.where(K > 0, split_S(Ks, ir["k_s"], ir.get("order", 1)) / Ks ** 2 * (ir["h_fine"] / h) ** 1.5 / PB, 0.0)


def from_ir_lattice(e_ir, e2_ir, cshape, ir):
    """the ROOT's job for one finer tier (DIFFPM_DESIGN.md 14.2): from the noise e_ir and the restricted 2LPT source e2_ir ON THE IR LATTICE
    (however they got there -- the tier's own restriction chain, or a COARSER tier's noise / source restricted to the same lattice with
    the orthonormal filter and the factor 2^(3/2) per level of grid-spacing difference for a FIELD) -> the three IR fields (delta, phi,
    phi_2's long band) on the tier's coarse grid `cshape`. numpy / host."""
    shape_ir = tuple(e_ir.shape)
    sd, sp = symbols_box(shape_ir, ir)
    s2 = symbol2_box(shape_ir, ir)
    fe = onp.fft.rfftn(onp.asarray(e_ir, onp.float64))
    up = lambda o: onp.asarray(rs.prolong_dual(jnp.asarray(o, jnp.float32), ir["filt"], ir["levels_ir"], tuple(cshape)))
    out = [up(onp.fft.irfftn(fe * sd, s=shape_ir)), up(onp.fft.irfftn(fe * sp, s=shape_ir))]
    out.append(None if e2_ir is None else up(onp.fft.irfftn(onp.fft.rfftn(onp.asarray(e2_ir, onp.float64)) * s2, s=shape_ir)))
    return out
