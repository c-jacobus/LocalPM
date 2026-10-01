"""The RSD deposit as ONE fused primitive: `(pos, weight, sigma) -> one mesh`.

WHY THIS BOUNDARY, from a measurement. An HLO buffer probe of the six-channel SVD deposit's
backward at BOXSIZE=1000 / RES=512 (134.2M particles, float64) found the peak is not the
`(m, 27)` stencil that `chunk` and `jax.checkpoint` were built to bound. It is the primitive's
own interface:

    f64[134217728, 6]      6.00 GiB   the M+1 channel weight vectors
    f64[6, 134217728]      6.00 GiB   their gradient
    f64[6, 512, 512, 512]  6.00 GiB   the M+1 channel meshes
    f64[134217728, 3]      3.00 GiB   the positions

-- about 30 GiB of arguments, outputs and cotangents before a single temporary, none of which
`chunk` can reach. `paint_deposit.deposit_los_svd_multi` hands back M+1 meshes and takes M+1
full-length weight vectors, but the MODEL wants one mesh and supplies one weight and one sigma:
the channels and the meshes are both internal detail that autodiff is forced to materialise
because they cross a function boundary.

WHAT THIS DOES. Push the boundary out to where the model actually is. The channels are built per
chunk from `(weight, sigma)` and never exist at full length; the M+1 meshes are consumed by the
LOS convolution inside the primitive and never leave it; the custom VJP's saved residual is
`(pos, weight, sigma)` -- three arrays the caller already owns. Accounting at RES=512:

    forward   pos 3 + w 1 + sigma 1 + M+1 meshes 6 + chunk temps ~0.5   ~= 12 GiB
    backward  the same three inputs, one output cotangent (1), one per-channel mesh
              cotangent at a time (1), and the three gradients (3 + 1 + 1)          ~= 12 GiB

against ~30 GiB of interface alone for the unfused version.

THE TRADE, stated. The backward runs channel-outer / chunk-inner, so each channel needs its own
`conv^T` of the output cotangent (one mesh-sized pass, freed immediately) and the per-chunk TSC
stencil is rebuilt once per channel -- `M+1` stencil recomputes instead of one. That is the
same recompute-for-residency trade `jax.checkpoint` makes, taken one level further, and it is
the right side of the trade when the alternative does not run at all.

DERIVATIVES. With `chans[:, c] = w * f_c(sigma)` (`f_0 = 1`, `f_c = interp(sigma, sg, coeff_c)`),
and `A` the TSC deposit, `total = sum_c K_c * A[chans[:, c]]`:

    d/dw       = sum_c f_c(sigma) * (A^T K_c^T ct)
    d/dsigma   = sum_c w * f_c'(sigma) * (A^T K_c^T ct)
    d/dpos     = sum_c chans[:, c] * (dA^T/dpos K_c^T ct)

`A^T` is the ordinary gather at the same 27 taps; `dA^T/dpos` is the same gather with one axis's
B-spline replaced by its derivative. `f_c'` is the derivative of a piecewise-linear interpolant,
i.e. the slope of the bracketing segment.

Gated by `tests/test_r_paint_fused.py` against `paint.deposit_los_svd_multi` -- forward and all
three VJPs.
"""
from functools import partial

import numpy as onp
import jax
import jax.numpy as jnp

_OFF = onp.array([-1, 0, 1])


def _tsc_1d(d):
    return jnp.stack([0.5 * (0.5 - d) ** 2, 0.75 - d ** 2, 0.5 * (0.5 + d) ** 2], axis=-1)


def _dtsc_1d(d):
    return jnp.stack([-(0.5 - d), -2.0 * d, (0.5 + d)], axis=-1)


def _stencil(pos, res, boxsize):
    g = pos * (res / boxsize)
    ic = jnp.round(g)
    d = g - ic
    W = _tsc_1d(d)
    base = ic.astype(jnp.int32)
    ix = jnp.mod(base[:, 0, None] + _OFF[None, :], res)
    iy = jnp.mod(base[:, 1, None] + _OFF[None, :], res)
    iz = jnp.mod(base[:, 2, None] + _OFF[None, :], res)
    flat = ((ix[:, :, None, None] * res + iy[:, None, :, None]) * res
            + iz[:, None, None, :]).reshape(pos.shape[0], 27)
    return d, W, flat


def _outer27(W):
    return (W[:, 0, :, None, None] * W[:, 1, None, :, None]
            * W[:, 2, None, None, :]).reshape(W.shape[0], 27)


def _circulant(offsets, taps, res):
    """The `res x res` periodic-convolution matrix for a 1-D stencil, as plain numpy.

    `conv(mesh)[.., k] = sum_t tap_t mesh[.., (k - off_t) mod res]`, so `M[k, k'] = sum_t tap_t`
    over the `t` with `k' == (k - off_t) mod res`.
    """
    M = onp.zeros((res, res))
    k = onp.arange(res)
    for j, w in zip(offsets, taps):
        M[k, (k - int(j)) % res] += float(w)
    return M


_CIRC_CACHE = {}


def _circ(offsets, taps, res, dtype):
    """Cached circulant, as NUMPY.

    Caching the `jnp` array instead leaks a tracer: the first call may happen inside a trace, and
    the device array it creates then escapes into every later trace
    (`UnexpectedTracerError`). Only the host-side `res x res` construction is worth caching; the
    `jnp.asarray` is a constant materialisation that each trace should do for itself.
    """
    t = onp.asarray(taps, dtype=onp.float64)
    key = (tuple(int(o) for o in offsets), t.tobytes(), res)
    hit = _CIRC_CACHE.get(key)
    if hit is None:
        hit = _circulant(offsets, t, res)
        _CIRC_CACHE[key] = hit
    return jnp.asarray(hit, dtype=dtype)


def _conv_axis(mesh, offsets, taps, axis=2, transpose=False):
    """Periodic 1-D convolution along one axis, as ONE matmul. Local; no FFT.

    The obvious implementation -- `sum_t tap_t * jnp.roll(mesh, off_t, axis)` -- is what this
    replaces, and at RES=512 it is the single largest memory consumer in the whole deposit
    gradient. An HLO probe found `f64[512,512,511]`, `f64[512,512,510]`, `f64[512,512,509]`, ...
    in the buffer list: XLA lowers each `jnp.roll` to a pair of slices and a concatenate, so a
    41-tap stencil across `M+1 = 6` channels asks for a few hundred near-mesh-sized temporaries
    and rematerialization reported it "can't reduce memory use below 25.51GiB".

    A periodic 1-D convolution IS a circulant matrix product, so the whole stencil is a single
    `(res^2, res) @ (res, res)` GEMM: a 2 MiB matrix, one mesh-sized output, no intermediates.
    That also plays to the hardware -- this project already found dense GEMM beating both
    `conv_general_dilated` and FFT for its restriction filters at these sizes.

    `transpose=True` gives the adjoint (used by the hand-derived backward).
    """
    res = mesh.shape[axis]
    M = _circ(offsets, taps, res, mesh.dtype)
    m = jnp.moveaxis(mesh, axis, -1)
    shp = m.shape
    out = (m.reshape(-1, res) @ (M.T if not transpose else M)).reshape(shp)
    return jnp.moveaxis(out, -1, axis)


def _conv_axis_T(mesh, offsets, taps, axis=2):
    """Adjoint of `_conv_axis`."""
    return _conv_axis(mesh, offsets, taps, axis=axis, transpose=True)


def _interp_and_slope(x, xp, fp):
    """`jnp.interp(x, xp, fp)` and its derivative w.r.t. `x` (the bracketing segment's slope).

    `jnp.interp` CLAMPS outside `[xp[0], xp[-1]]`, so the slope is zero there -- reproduced
    exactly here rather than approximated, because `build_los_svd_basis` deliberately builds its
    sigma grid over the FULL population range and a mismatch at the ends would be a silent
    gradient error precisely where the SVD basis is least constrained.
    """
    i = jnp.clip(jnp.searchsorted(xp, x, side="right") - 1, 0, xp.shape[0] - 2)
    x0, x1 = xp[i], xp[i + 1]
    f0, f1 = fp[i], fp[i + 1]
    slope = (f1 - f0) / (x1 - x0)
    inside = (x >= xp[0]) & (x <= xp[-1])
    val = jnp.where(x < xp[0], fp[0], jnp.where(x > xp[-1], fp[-1], f0 + slope * (x - x0)))
    return val, jnp.where(inside, slope, 0.0)


def _one_channel(w_c, s_c, sgj, cj, c):
    """Channel `c` ALONE: `(chan_c, f_c(sigma), w f_c'(sigma))`, three `(m,)` arrays.

    The backward runs channel-outer, and calling `_channels` there instead -- which builds all
    `M+1` columns -- makes it `O(C^2)` in both work and residency: `3 (m, C)` arrays constructed
    once per channel per chunk, i.e. `C` times more than needed. At RES=512 with `C = 6`,
    `chunk = 2M` and 67 chunks that is 402 constructions of a 96 MiB triple instead of 402
    constructions of a 16 MiB pair, and it is a large part of why the first version of the fused
    backward asked for MORE memory (74.05 GiB) than the unfused path it replaces (62.18 GiB).
    """
    if c == 0:
        return w_c, jnp.ones_like(w_c), jnp.zeros_like(w_c)
    f, fp = _interp_and_slope(s_c, sgj, cj[c - 1])
    return w_c * f, f, w_c * fp


def _channels(w_c, s_c, sgj, cj):
    """This chunk's channel quantities: the weights themselves, and the two partials.

    Returns `(chans, f, dchan_dsigma)` with `chans[:, c] = w f_c(sigma)`,
    `f[:, c] = f_c(sigma)` and `dchan_dsigma[:, c] = w f_c'(sigma)`.

    `f` is returned explicitly rather than recovered as `chans[:, c] / w`: the weight is a bias
    -weighted HEFT field and passes through zero, so that division is not merely inaccurate, it
    is undefined on a set of particles that is never empty.
    """
    fv = [jnp.ones_like(w_c)]
    dsig = [jnp.zeros_like(w_c)]
    for c in cj:
        f, fp = _interp_and_slope(s_c, sgj, c)
        fv.append(f)
        dsig.append(w_c * fp)
    fmat = jnp.stack(fv, axis=-1)
    return w_c[:, None] * fmat, fmat, jnp.stack(dsig, axis=-1)


def _basis_arrays(basis):
    """Split the SVD basis into (LOS taps, sigma grid, per-mode coefficient tables).

    The TAPS stay as plain numpy: they define the circulant convolution matrix, which is built
    host-side and cached on its own values, and `jnp` taps make that cache key a traced array
    under `jit`.
    """
    j0, K0, jm, modes, sg, coeff, _S = basis
    taps = [(tuple(int(v) for v in j0), onp.asarray(K0, dtype=onp.float64))]
    for m in range(modes.shape[1]):
        taps.append((tuple(int(v) for v in jm), onp.asarray(modes[:, m], dtype=onp.float64)))
    return taps, jnp.asarray(sg), [jnp.asarray(coeff[m]) for m in range(modes.shape[1])]


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7))
def deposit_los_fused(pos, weight, sigma, res, boxsize, basis, axis=2, chunk=None):
    """One mesh out, three arrays in. Numerically identical to
    `paint.deposit_los_svd_multi(pos, weight, sigma, res, boxsize, basis, axis=axis)`."""
    taps, sgj, cj = _basis_arrays(basis)
    C = len(taps)
    n = pos.shape[0]
    step = n if chunk is None else int(chunk)
    w0 = jnp.reshape(weight, (-1,))
    sx = jnp.reshape(sigma, (-1,))
    meshes = jnp.zeros((C, res ** 3), dtype=w0.dtype)
    for lo in range(0, n, step):
        hi = min(lo + step, n)
        _d, W, flat = _stencil(pos[lo:hi], res, boxsize)
        wt = _outer27(W)
        f = flat.reshape(-1)
        ch, _f, _ds = _channels(w0[lo:hi], sx[lo:hi], sgj, cj)
        for c in range(C):
            meshes = meshes.at[c, f].add((wt * ch[:, c:c + 1]).reshape(-1))
    total = jnp.zeros((res,) * 3, dtype=w0.dtype)
    for c in range(C):
        offs, tp = taps[c]
        total = total + _conv_axis(meshes[c].reshape((res,) * 3), offs, tp, axis=axis)
    return total


def _fwd(pos, weight, sigma, res, boxsize, basis, axis, chunk):
    return (deposit_los_fused(pos, weight, sigma, res, boxsize, basis, axis, chunk),
            (pos, weight, sigma))


def _bwd(res, boxsize, basis, axis, chunk, residuals, ct):
    pos, weight, sigma = residuals
    taps, sgj, cj = _basis_arrays(basis)
    C = len(taps)
    n = pos.shape[0]
    step = n if chunk is None else int(chunk)
    scale = res / boxsize
    w0 = jnp.reshape(weight, (-1,))
    sx = jnp.reshape(sigma, (-1,))

    g_pos = jnp.zeros_like(pos)
    g_w = jnp.zeros_like(w0)
    g_s = jnp.zeros_like(sx)
    # channel-outer: one mesh-sized cotangent live at a time, never (C, res^3)
    for c in range(C):
        offs, tp = taps[c]
        ct_c = _conv_axis_T(ct, offs, tp, axis=axis).reshape(-1)
        gp_parts, gw_parts, gs_parts = [], [], []
        for lo in range(0, n, step):
            hi = min(lo + step, n)
            m = hi - lo
            d, W, flat = _stencil(pos[lo:hi], res, boxsize)
            wt = _outer27(W)
            f = flat.reshape(-1)
            g = ct_c[f].reshape(m, 27)
            # d(loss)/d(chan[:, c]) -- the ordinary gather at the same 27 taps
            gchan = jnp.sum(wt * g, axis=1)
            chan_c, f_c, dchan_c = _one_channel(w0[lo:hi], sx[lo:hi], sgj, cj, c)
            gw_parts.append(gchan * f_c)              # d chan_c / d w      = f_c(sigma)
            gs_parts.append(gchan * dchan_c)          # d chan_c / d sigma  = w f_c'(sigma)
            # position: the same gather with one axis's B-spline differentiated
            dW = _dtsc_1d(d)
            gw27 = (g * chan_c[:, None]).reshape(m, 3, 3, 3)
            gp_parts.append(jnp.stack([
                jnp.einsum("mabc,ma,mb,mc->m", gw27, dW[:, 0], W[:, 1], W[:, 2]) * scale,
                jnp.einsum("mabc,ma,mb,mc->m", gw27, W[:, 0], dW[:, 1], W[:, 2]) * scale,
                jnp.einsum("mabc,ma,mb,mc->m", gw27, W[:, 0], W[:, 1], dW[:, 2]) * scale,
            ], axis=-1))
        cat = (lambda parts: jnp.concatenate(parts, 0) if len(parts) > 1 else parts[0])
        g_pos = g_pos + cat(gp_parts)
        g_w = g_w + cat(gw_parts)
        g_s = g_s + cat(gs_parts)
    return g_pos, jnp.reshape(g_w, weight.shape), jnp.reshape(g_s, sigma.shape)


deposit_los_fused.defvjp(_fwd, _bwd)
