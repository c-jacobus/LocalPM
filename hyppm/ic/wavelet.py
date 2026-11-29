"""The orthonormal 3D wavelet transform of the white-noise parameters (DIFFPM_DESIGN.md section 14, step 2; user 2026-11-20:
"Wavelets are preferred if we can get them fast and light").

The engine already restricts the fine noise with the coif3 scaling filter (hyppm/ic/restriction.py: rows orthonormal, so the coarse
noise is white). That is the low-pass HALF of an orthonormal wavelet transform; this module adds the high-pass half, so

    eps (n^3)  <->  c_L ((n / 2^L)^3 scaling coefficients)  +  d_l (7 detail sub-bands on (n / 2^l)^3, l = 1 .. L)

is an orthogonal rotation W (W W^T = W^T W = I): unit white noise in either basis, the prior 0.5 |x|^2 and the draw-centred prior
0.5 |x - xi|^2 are unchanged, and c_L IS restriction.restrict(eps, "coif3", L). A region carried at a coarser tier simply has no
detail coefficients below its level.

Per axis, per level (same convention and shift s as restriction.py):
    lo[i] = sum_j f_j x[(2 i + j - s) mod n],   hi[i] = sum_j g_j x[(2 i + j - s) mod n],   g_j = (-1)^j f_{J-1-j}
Both sub-bands of an axis come from ONE strided convolution with a two-channel kernel; the inverse is one convolution of the
zero-stuffed pair with the flipped kernels (the exact transpose). Periodic here; a tile's window form is the same two convolutions
without the wrap padding, valid 9 coarse cells inside the window per level.
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp

from . import restriction as rs


def filters(name="coif3"):
    """(f, g, s): orthonormal scaling filter (restriction.py's), its quadrature mirror, and the shared shift."""
    f = rs.scaling_filter(name)
    J = len(f)
    g = onp.array([(-1) ** j * f[J - 1 - j] for j in range(J)])
    assert abs(g.sum()) < 1e-10 and abs(onp.dot(g, g) - 1) < 1e-10
    for m in range(-(J // 2) + 1, J // 2):
        a, b = (f[2 * m:], g[:J - 2 * m]) if m >= 0 else (f[:J + 2 * m], g[-2 * m:])
        assert abs(onp.dot(a, b)) < 1e-10, "scaling and wavelet filters must be orthogonal at even shifts"
    return f, g, rs.filter_shift(f)


def _conv1(x, k, stride):
    """cross-correlation along the LAST axis: x (..., n), k (out, in, J) with x's channel axis at -2."""
    sh = x.shape
    y = jax.lax.conv_general_dilated(x.reshape((-1,) + sh[-2:]), k, (stride,), "VALID", dimension_numbers=("NCH", "OIH", "NCH"))
    return y.reshape(sh[:-2] + y.shape[-2:])


def _ana_axis(x, axis, f, g, s):
    """x (..., n along `axis`) -> (2, ..., n / 2): [lo, hi], periodic."""
    J = len(f)
    xm = jnp.moveaxis(x, axis, -1)
    xp = jnp.concatenate([xm[..., xm.shape[-1] - s:], xm, xm[..., :J - 2 - s]], axis=-1) if s else jnp.concatenate([xm, xm[..., :J - 2]], axis=-1)
    k = jnp.asarray(onp.stack([f, g])[:, None, :], x.dtype)                 # (2, 1, J)
    y = _conv1(xp[..., None, :], k, 2)                                      # (..., 2, n / 2)
    return _to_front(y, x.ndim, axis)


def _to_front(y, ndim, axis):
    # y: the spatial axis moved to the end, with the sub-band axis just before it: (rest..., 2, n / 2)
    axis = axis % ndim
    y = jnp.moveaxis(y, -1, axis)                                           # (rest with n / 2 back at `axis`..., 2 at the end)
    return jnp.moveaxis(y, -1, 0)


def _polyphase(f, g, s):
    """the synthesis x[m] = sum_j f_j z_lo[m - j + s] + g_j z_hi[m - j + s] (z = y zero-stuffed) split by the parity of m:
    x[2 t + p] = sum_d K[p, c, d] y_c[t - d]. Returns (K (2 parities, 2 bands, nd) ordered for a cross-correlation, dmax, dmin)."""
    J = len(f)
    taps = {(p, c): {} for p in (0, 1) for c in (0, 1)}
    for p in (0, 1):
        for j in range(J):
            if (p - j + s) % 2 == 0:
                d = (j - s - p) // 2                         # m - j + s = 2 (t - d)
                taps[(p, 0)][d], taps[(p, 1)][d] = f[j], g[j]
    ds = [d for v in taps.values() for d in v]
    dmax, dmin = max(ds), min(ds)
    K = onp.zeros((2, 2, dmax - dmin + 1))
    for (p, c), v in taps.items():
        for d, val in v.items():
            K[p, c, dmax - d] = val
    return K, dmax, dmin


def _syn_axis(y, axis, f, g, s):
    """the exact transpose (= inverse) of _ana_axis: y (2, ..., n / 2 along `axis` of y[0]) -> (..., n). Polyphase form: the even and
    the odd outputs are two short convolutions of (lo, hi) -- one convolution with a (2, 2, ~9) kernel, then interleaved -- instead of
    one long convolution of the zero-stuffed array (half of whose products are zeros: 0.108 -> see DIFFPM_DESIGN.md 14.1)."""
    K, dmax, dmin = _polyphase(f, g, s)
    assert dmax >= 0 and dmin <= 0, (dmax, dmin)
    ym = jnp.moveaxis(jnp.moveaxis(y, 0, -1), axis % (y.ndim - 1), -1)      # (rest..., 2, n / 2)
    h = ym.shape[-1]
    yp = jnp.concatenate(([ym[..., h - dmax:]] if dmax else []) + [ym] + ([ym[..., :-dmin]] if dmin else []), axis=-1)
    eo = _conv1(yp, jnp.asarray(K, y.dtype), 1)                             # (rest..., 2 parities, n / 2)
    x = jnp.moveaxis(eo, -2, -1).reshape(eo.shape[:-2] + (2 * h,))          # interleave: x[2 t + p]
    return jnp.moveaxis(x, -1, axis % (y.ndim - 1))


def dwt3(x, name="coif3"):
    """one level: x (n0, n1, n2) -> (8, n0 / 2, n1 / 2, n2 / 2), sub-band index b = 4 b_x + 2 b_y + b_z (0 = scaling coefficients)."""
    f, g, s = filters(name)
    y = x
    for ax in (2, 1, 0):                                                    # each pass prepends its sub-band axis
        y = _ana_axis(y, ax - 3, f, g, s)
    return y.reshape((8,) + y.shape[3:])


def idwt3(y, name="coif3"):
    """the inverse (= transpose) of dwt3."""
    f, g, s = filters(name)
    x = y.reshape((2, 2, 2) + y.shape[1:])
    for ax in (0, 1, 2):
        x = _syn_axis(x, ax - 3, f, g, s)
    return x


def analyze(x, levels, name="coif3"):
    """eps -> (c_L, [d_1 (finest, (7, n / 2, ...)), ..., d_L])."""
    det = []
    for _ in range(levels):
        y = dwt3(x, name)
        x, d = y[0], y[1:]
        det.append(d)
    return x, det


def synthesize(c, det, name="coif3"):
    """(c_L, [d_1, ..., d_L]) -> eps. A missing level (None) is a zero detail block: the field carried at a coarser tier."""
    x = c
    for d in reversed(det):
        d = jnp.zeros((7,) + x.shape, x.dtype) if d is None else d
        x = idwt3(jnp.concatenate([x[None], d], axis=0), name)
    return x


# ----------------------------------------------------------------------------- the tile-window (valid, non-periodic) form
def reach(name="coif3"):
    """(dmax, dmin) of the synthesis: fine sample 2 t + p reads coarse samples t - dmax .. t - dmin (per axis, per level)."""
    f, g, s = filters(name)
    _, dmax, dmin = _polyphase(f, g, s)
    return dmax, dmin


def coarse_range(m0, m1, name="coif3"):
    """the coarse index range [a, b) one level needs to synthesise the fine range [m0, m1) exactly."""
    dmax, dmin = reach(name)
    return m0 // 2 - dmax, (m1 - 1) // 2 - dmin + 1


def idwt3_window(y, name="coif3"):
    """one level on a WINDOW: y (8, h0, h1, h2) = the 8 sub-bands on the coarse index box starting at a (any a, per axis) ->
    the fine field on [2 (a + dmax), 2 (a + h + dmin)) per axis: every fine sample whose stencil lies inside the window, exactly the
    periodic transform's values there. No wrap, no padding: a valid convolution."""
    f, g, s = filters(name)
    K, dmax, dmin = _polyphase(f, g, s)
    x = y.reshape((2, 2, 2) + y.shape[1:])
    for ax in (0, 1, 2):
        axis = (ax - 3) % (x.ndim - 1)
        ym = jnp.moveaxis(jnp.moveaxis(x, 0, -1), axis, -1)
        eo = _conv1(ym, jnp.asarray(K, y.dtype), 1)
        x = jnp.moveaxis(jnp.moveaxis(eo, -2, -1).reshape(eo.shape[:-2] + (2 * eo.shape[-1],)), -1, axis)
    return x


def synthesize_window(c, det, lo, n, name="coif3"):
    """eps on the fine box [lo, lo + n) (per axis; lo, n: 3 ints each) from coefficient WINDOWS: `det[l]` (finest first) and `c` are
    cut by the caller on the boxes `window_boxes(lo, n, levels)` returns. Each level synthesises the box the next finer one needs."""
    boxes = window_boxes(lo, n, len(det), name)
    dmax, _ = reach(name)
    x = c
    for l in reversed(range(len(det))):
        a, _b = boxes[l]                                               # this level's coarse box (per axis starts a)
        d = jnp.zeros((7,) + x.shape, x.dtype) if det[l] is None else det[l]
        fine = idwt3_window(jnp.concatenate([x[None], d], axis=0), name)   # starts at 2 (a + dmax)
        want = boxes[l - 1] if l > 0 else (tuple(lo), tuple(v + m for v, m in zip(lo, n)))
        o = [want[0][i] - 2 * (a[i] + dmax) for i in range(3)]
        w = [want[1][i] - want[0][i] for i in range(3)]
        assert all(v >= 0 for v in o) and all(o[i] + w[i] <= fine.shape[i] for i in range(3)), (o, w, fine.shape)
        x = fine[o[0]:o[0] + w[0], o[1]:o[1] + w[1], o[2]:o[2] + w[2]]
    return x


def window_boxes(lo, n, levels, name="coif3"):
    """[(starts, ends)] per level (index 0 = the level-1 coefficients, one level below the fine grid): the coefficient boxes that
    synthesize_window needs for the fine box [lo, lo + n). Indices are GLOBAL lattice indices of each level (may be negative /
    beyond the grid: the caller wraps or reads its neighbours)."""
    out, (m0, m1) = [], (tuple(lo), tuple(v + m for v, m in zip(lo, n)))
    for _ in range(levels):
        r = [coarse_range(m0[i], m1[i], name) for i in range(3)]
        m0, m1 = tuple(v[0] for v in r), tuple(v[1] for v in r)
        out.append((m0, m1))
    return out
