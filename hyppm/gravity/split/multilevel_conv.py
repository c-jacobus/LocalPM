"""Multilevel separable Gaussian-sum convolution: the Poisson Green's function (or its tail beyond a split scale) as OPEN
(zero-padded, free-space) real-space convolutions, each Gaussian on the coarsest grid that still resolves it (2026-10-23;
documentation/PM_CONVOLUTION_DESIGN.md).

    phi_hat = - K(k) rho_hat,     K(k) = exp(-k^2 s0^2 / 2) / k^2  =  int_{s0}^{inf} exp(-k^2 s^2 / 2) s ds
            ~ sum_j w_j exp(-k^2 s_j^2 / 2)                                    (Gauss-Legendre in ln s, truncated at s_max)

Quadrature: 2 panels per octave x 2 Gauss-Legendre nodes = 4 Gaussians per octave; max error 6.7e-5 of the full 1/k^2 kernel
(measured, any k). Gaussian j lives on level l = floor(log2(s_j / (2.5 h0))): grid spacing h0 2^l, s_j / h_l in [2.5, 5) (level 0: [1.5, 5)),
so every 1D pass is a sampled normalised Gaussian of at most 41 taps; its discrete symbol equals the continuous one to
e^{-2 pi^2 1.5^2} ~ 1e-19. Levels are linked by the quintic Lagrange restriction (mass-weighted P^T / 8) and
prolongation of `long_range.py` (F = 2 per level). Each level is its own zero-padded array (P cells beyond the source support,
P >= the 12-cell tap reach), so nothing wraps: the result is the free-space convolution of the source in the window, the
property a Dirichlet window does not have (no image charges). Every map is linear and every kernel symmetric: the VJP is the
same operator (jax.vjp through it is exact; a custom VJP is an optimisation, not needed for correctness).
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp

from . import long_range as lr
from ...ic import sepconv as sc


def tail_gaussians(s0, s_max, panels_per_octave=2, nodes=2):
    """(s_j, w_j): sum_j w_j exp(-k^2 s_j^2 / 2) ~ exp(-k^2 s0^2 / 2) / k^2 truncated at s_max (rounded up to whole panels)."""
    D = onp.log(2.0) / panels_per_octave
    n = int(onp.ceil(onp.log(s_max / s0) / D))
    x, w = onp.polynomial.legendre.leggauss(nodes)
    S, W = [], []
    for p in range(n):
        u = onp.log(s0) + p * D + (x + 1) / 2 * D
        s = onp.exp(u)
        S += list(s)
        W += list(w / 2 * D * s ** 2)
    return onp.asarray(S), onp.asarray(W)


def _gauss_taps(sig_cells):
    R = int(onp.ceil(4 * sig_cells))
    x = onp.arange(-R, R + 1)
    g = onp.exp(-0.5 * (x / sig_cells) ** 2)
    return tuple(float(v) for v in g / g.sum())


def make(n, h0, sigmas, weights, P=24, s_ratio_lo=2.5):
    """Operator on an n^3 window of level-0 nodes (spacing h0): r (n, n, n) -> phi (n, n, n), phi = -sum_j w_j N_{s_j} (*) r with
    the source taken as zero outside the window. Returns (apply, info).
    s_ratio_lo: a Gaussian goes to level l >= 1 only if it is >= s_ratio_lo cells wide there; level 0 (no transfer operator) takes
    anything >= 1.5 cells. Gate (gate_multilevel_conv.py, n = 88, s0 = 1.73 h0, s_max = n h0, vs an exact no-wrap FFT of the same
    Gaussian sum): force rms error 3.4e-3 at s_ratio_lo = 1.5, 5.1e-4 at 2.0, 2.1e-4 at 2.5 -- the quintic transfers' error on
    Gaussians narrow in their level's cells."""
    assert P % 2 == 0 and P >= 14
    sig = onp.asarray(sigmas, float)
    wts = onp.asarray(weights, float)
    lev = onp.maximum(0, onp.floor(onp.log2(sig / (s_ratio_lo * h0)))).astype(int)
    assert (sig / h0 >= 1.5 - 1e-9).all(), "a Gaussian narrower than 1.5 cells of level 0"
    L = int(lev.max()) + 1
    N = []
    for l in range(L):
        m = -(-n // 2 ** l) + 2 * P
        N.append(m + (m % 2))
    per = []
    for l in range(L):
        sel = onp.nonzero(lev == l)[0]
        per.append([(_gauss_taps(sig[j] / (h0 * 2 ** l)), float(wts[j])) for j in sel])
    reach = max((len(t) - 1) // 2 for lv in per for t, _ in lv) if any(per) else 0
    assert reach <= P - 2, (reach, P)

    def conv_level(A, l):
        out = jnp.zeros_like(A)
        for taps, w in per[l]:
            R = (len(taps) - 1) // 2
            u = A
            for ax in range(3):
                pad = [(0, 0)] * 3
                pad[ax] = (R, R)
                u = sc.conv1d_valid(jnp.pad(u, pad), taps, ax)
            out = out - w * u
        return out

    def apply(r):
        A = [jnp.pad(r, ((P, N[0] - n - P),) * 3)]
        for l in range(L - 1):
            Rr = lr.restrict_lagrange(A[-1], 2, 5)
            lo = P // 2
            hi = N[l + 1] - N[l] // 2 - lo
            A.append(jnp.pad(Rr, ((lo, hi),) * 3))
        U = None
        for l in reversed(range(L)):
            u = conv_level(A[l], l)
            if U is not None:
                Pr = lr.prolong_lagrange(U, 2, 5)
                u = u + Pr[P:P + N[l], P:P + N[l], P:P + N[l]]
            U = u
        return U[P:P + n, P:P + n, P:P + n]

    info = dict(n=n, h0=h0, levels=L, sizes=N, n_gauss=len(sig), per_level=[len(p) for p in per],
                taps_per_level=[sum(len(t) for t, _ in p) for p in per], P=P)
    return apply, info
