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


def split_S(k, k_s):
    return onp.exp(-(onp.asarray(k, float) / k_s) ** 2)


def fit_coarse_band(kind, fit_d, fit_p, pk, k_s, s_min_factor=3.0, **co):
    """The coarse multigrid refit to T (1 - S) - R (the fine operator R is complemented as before).
    Poles start at screening ~ s_min_factor / k_s instead of the survey scale."""
    h = fit_d.h

    def full(k):
        td, tp = gf.targets(onp.maximum(k, 1e-12), h, pk)
        return td if kind == "delta" else tp

    def tfn(k):
        return full(k) * (1.0 - split_S(k, k_s))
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
    fac = split_S(Ks, spec.k_s) * (spec.h_fine / h) ** 1.5 / PB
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
