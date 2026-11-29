"""FFT-free second-order LPT (FFT_FREE_IC_LPT.md sec 5, gate G10 -- made mandatory by G0).

DISCO-DJ conventions (as `investigations/local_2lpt.fft_2lpt`, which matches
`dj.with_lpt(n_order=2, exact_growth=True)` to roundoff):

    phi1 = -delta/k^2,  psi_1 = -grad phi1,
    S2   = sum_{i<j} [phi1_,ii phi1_,jj - phi1_,ij^2],
    phi2 = -S2/k^2,     psi_2_ex = +grad phi2.

Construction, every step local except one global coarse Poisson level:

  1. Tidal tensor from the synthesised displacement: phi1_,ij = -(D_j Psi_i + D_i Psi_j)/2 with
     D a band-optimised 1D derivative stencil (symbol i k to fit accuracy on the band). This
     replaces the plan's second-derivative-of-Gaussian kernels: within the band it is isotropic to
     the stencil's 1e-6-level fit error, it costs 6 short passes instead of ~13 per Gaussian, and
     it differentiates the COMPLETE Psi (fine + prolonged coarse), so the tidal field inherits the
     two-level synthesis' G6-validated accuracy rather than needing its own coarse channel.
  2. S2 by the pointwise (same-resolution, i.e. `aliased=True`) product -- the only
     nonlinearity; recomputed, not stored, in a backward pass (plan sec 5).
  3. phi2 = inverse Laplacian by the same two-level split as the linear field (plan's Route A):
     fine R2 = sum of Gaussians fitted to 1/k^2 (DoG-applied, so the fine level returns
     grad phi2 directly); coarse C2 = F^{-3/2} (1/k^2 - R2) on the coif3-restricted S2, applied by
     `multilevel` (poles + compact kernel), prolonged and differentiated by D on the fine grid.
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp

from . import gauss_fit as gf
from . import multilevel as ml
from . import restriction as rs
from . import sepconv as sc
from . import synthesis as sy


def inv_lap_target(k):
    return 1.0 / k ** 2


def fit_poisson(h, k_a=0.25, k_tight=0.45, w_low=0.1, tol=5e-4, trunc=5.0, sigma_min_h=0.6):
    """Fine R2 ~ 1/k^2 (DoG kind) on [k_a, 0.65 k_Nyq] with the G1_profile tolerance profile."""
    kb = 0.65 * onp.pi / h
    return gf.fit_operator("phi", k_a, kb, h, gf.load_pk(), nonneg=True, sigma_min_h=sigma_min_h,
                           sigma_max=4 / k_a, kband=kb, trunc=trunc, k_tight=k_tight,
                           w_low=w_low, tol=tol, prune=True, n_dir=48, target_fn=inv_lap_target)


def poisson_spec(fit2):
    """FineSpec applying only the DoG channel of R2 (returns grad of the fine phi2 part)."""
    zero = gf.FitResult("delta", fit2.k_lo, fit2.k_hi, fit2.h, fit2.trunc, True,
                        fit2.sigmas[:1], onp.zeros(1), 0.0, 0.0, fit2.kband)
    return sc.make_spec(zero, fit2)


def fit_poisson_coarse(fit2, pk, F=4, **kw):
    kw = dict(dict(rmax=200.0, dr=6.0, screen_min=5.0, poles_per_decade=3, corner_weight=0.3,
                   k_max=onp.pi / (4 * fit2.h)), **kw)
    tf = kw.pop("target_fn", inv_lap_target)               # a BAND target (irlevel: 1 / k^2 (1 - S)) passes its own, with norm_fn
    return ml.fit_coarse("phi", fit2, fit2, pk, F=F, target_fn=tf, fit=fit2, **kw)


def tidal_taps(h, J=10):
    """Derivative stencil for the tidal tensor: band to the fine fit's own k_band = 0.65 k_Nyq."""
    return sy.deriv_taps(h, 0.65 * onp.pi / h, J)


def tidal_from_psi(psi, dtaps):
    """phi1_,ij (6 components xx, yy, zz, xy, xz, yz) = -sym(D_j Psi_i), periodic."""
    D = lambda u, a: sy.periodic_deriv(u, dtaps, a)
    xx, yy, zz = -D(psi[0], 0), -D(psi[1], 1), -D(psi[2], 2)
    xy = -0.5 * (D(psi[0], 1) + D(psi[1], 0))
    xz = -0.5 * (D(psi[0], 2) + D(psi[2], 0))
    yz = -0.5 * (D(psi[1], 2) + D(psi[2], 1))
    return xx, yy, zz, xy, xz, yz


def s2_from_tidal(t):
    xx, yy, zz, xy, xz, yz = t
    return xx * yy + xx * zz + yy * zz - xy ** 2 - xz ** 2 - yz ** 2


def psi2_periodic(S2, pspec, c2spec, dtaps, filt="coif3", levels=2, n_cycles=16, kernel_rank=None):
    # dtaps: derivative for the prolonged coarse potential (band <= k_Nyq/2 suffices)
    """psi_2_ex = grad(-S2/k^2) on a periodic box: fine DoG part + coarse part."""
    n = S2.shape[0]
    S2 = S2 - jnp.mean(S2)
    fine = sc.synthesize_periodic(S2, pspec, fields=("psi",))["psi"]      # ~ +grad(S2/k^2)
    s_lo = rs.restrict(S2, filt, levels)
    c = ml.apply_coarse(s_lo, c2spec, n_cycles, kernel_rank=kernel_rank)   # ~ (1/k^2 - R2) S2
    cf = rs.prolong_dual(c, filt, levels, (n,) * 3)
    coarse = jnp.stack([sy.periodic_deriv(cf, dtaps, a) for a in range(3)])
    return -(fine + coarse)


def lpt2_periodic(psi1, pspec, c2spec, ttaps, dtaps, **kw):
    """(S2, psi_2_ex) from a synthesised Psi^(1) (3, n, n, n) on a periodic box. ttaps: tidal
    derivative stencil (`tidal_taps`); dtaps: coarse-potential derivative (`synthesis.deriv_taps`)."""
    S2 = s2_from_tidal(tidal_from_psi(psi1, ttaps))
    return S2, psi2_periodic(S2, pspec, c2spec, dtaps, **kw)
