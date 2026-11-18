"""Whiteness-preserving restriction of the fine white noise to the coarse grid, and prolongation of
coarse fields back to the fine grid (FFT_FREE_IC_LPT.md secs 2.5, 2.7, gate G4).

Restriction S: per axis, per level (factor 2), y[i] = sum_j f_j x[(2 i + j - s) mod n] with f an
orthonormal scaling filter (sum f = sqrt 2, sum_j f_j f_{j+2m} = delta_m), so the rows of S are
orthonormal on a periodic domain and S S^T = I: eps_lo = S eps is exactly unit white noise.
L levels give factor F = 2^L per axis. The shift s places coarse sample i at fine coordinate
~ 2 i + 1/2 (cell centred, as Haar), using the filter's energy centroid.

Prolongation of a coarse FIELD: the dual, P = F^{3/2} S^T (for Haar, piecewise-constant copy).
Linear throughout; transposes by `jax.linear_transpose`.

The chunked (non-periodic) form is the same stencils with a halo; the periodic form here is what
the G4/G6 gates test.
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp

FILTERS = ("haar", "db2", "db4", "coif3")


def scaling_filter(name):
    """Orthonormal scaling (low-pass) filter, sum = sqrt(2). From PyWavelets' dec_lo reversed
    (the reconstruction low-pass), which is the convention y[i] = sum_j f_j x[2i + j]."""
    import pywt
    f = onp.asarray(pywt.Wavelet(name).rec_lo, float)
    assert abs(f.sum() - onp.sqrt(2)) < 1e-12
    for m in range(1, len(f) // 2):
        assert abs(onp.dot(f[:-2 * m], f[2 * m:])) < 1e-10
    return f


def filter_shift(f):
    """Integer shift s so the energy centroid of f sits at offset 1/2 (cell centred)."""
    c = onp.sum(onp.arange(len(f)) * f ** 2) / onp.sum(f ** 2)
    return int(round(c - 0.5))


def _restrict_axis(x, f, s, axis):
    n = x.shape[axis]
    xm = jnp.moveaxis(x, axis, 0)
    acc = 0.0
    for j, fj in enumerate(f):
        # y[i] = sum_j f_j x[(2i + j - s) mod n]
        # float(fj): a numpy float64 tap promoted the whole restriction to float64 under x64 (memory audit item 7)
        acc = acc + float(fj) * jnp.roll(xm, -(j - s), axis=0)[0:n:2]
    return jnp.moveaxis(acc, 0, axis)


def restrict(x, name, levels):
    """S^L applied separably to a periodic 3D field (n divisible by 2^levels)."""
    f = scaling_filter(name)
    s = filter_shift(f)
    for _ in range(levels):
        for ax in range(3):
            x = _restrict_axis(x, f, s, ax)
    return x


def _prolong_axis(y, f, s, axis):
    """Exact transpose of `_restrict_axis`: zero-stuff by 2, then x[m] = sum_j f_j z[m - j + s]."""
    ym = jnp.moveaxis(y, axis, 0)
    z = jnp.stack([ym, jnp.zeros_like(ym)], axis=1).reshape((2 * ym.shape[0],) + ym.shape[1:])
    acc = 0.0
    for j, fj in enumerate(f):
        acc = acc + float(fj) * jnp.roll(z, j - s, axis=0)
    return jnp.moveaxis(acc, 0, axis)


def prolong_dual(c, name, levels, fine_shape):
    """P = F^{3/2} S^T (exact transpose of `restrict`, scaled to interpolate a field), written
    out explicitly: `jax.linear_transpose` of the roll/stride restriction needed 8.75 GiB of
    temporaries for one 512^3 field (production benchmark); this is identical to roundoff."""
    f = scaling_filter(name)
    s = filter_shift(f)
    y = c
    for _ in range(levels):
        for ax in reversed(range(3)):
            y = _prolong_axis(y, f, s, ax)
    assert y.shape == tuple(fine_shape), (y.shape, fine_shape)
    return y * (2.0 ** (1.5 * levels))


def prolong_dual_transpose(c, name, levels, fine_shape):
    """The original definition, kept as the reference for the explicit form's check."""
    zero = jnp.zeros(fine_shape, c.dtype)
    (y,) = jax.linear_transpose(lambda x: restrict(x, name, levels), zero)(c)
    return y * (2.0 ** (1.5 * levels))


# ----------------------------------------------------------------------------- transfer functions
def m0(xi, f, s):
    """Filter frequency response sum_j f_j e^{i xi (j - s)} at fine-level phase xi = k h_level."""
    j = onp.arange(len(f)) - s
    return onp.exp(1j * onp.multiply.outer(xi, j)) @ f


def passband_1d(k, h, name, levels):
    """|S_hat(k)|^2 per axis for L cascaded levels, normalised to 1 at k = 0:
    prod_l |m0(2^l k h)|^2 / 2."""
    f = scaling_filter(name)
    s = filter_shift(f)
    out = onp.ones_like(k, dtype=float)
    for l in range(levels):
        out = out * abs(m0(k * h * 2 ** l, f, s)) ** 2 / 2
    return out
