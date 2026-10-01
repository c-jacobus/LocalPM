"""Hand-derived `custom_vjp` for the shared-stencil multi-channel TSC scatter.

WHY, in one measurement. At BOXSIZE=1000 / RES=512 (134.2M particles, float64) DISCO-DJ's own
`scatter` VJP materialises `f64[n, 27, 3]` -- 87 GiB -- and does not run at any `chunk_size`,
because that array is built in the unchunked position-conversion preprocessing that happens
BEFORE any chunked loop. `paint_scatter.scatter_multi_flat` + `jax.checkpoint` on the stencil
fixed that, but only by making the backward recompute the stencil through generic autodiff,
which does not know two things a hand derivation does:

  1. the deposit is LINEAR in the weights, so the weight-VJP needs NO primal residual at all;
  2. `d(round(g))/dg = 0`, so `dd/dg = 1` exactly, and the position-VJP is the same 27-tap
     stencil with one axis's B-spline replaced by its derivative -- reusing the SAME 27 mesh
     reads the weight-VJP already needs.

So the whole backward is one gather of the cotangent per chunk, and its residual is nothing but
that chunk's own inputs.

STRUCTURE. The rule wraps the WHOLE chunked scatter, with the chunk loop inside both the
forward and the backward. Two narrower placements were built and measured first, and both lose
for the same reason -- a `(C, res^3)` array that gets duplicated once per chunk:

  * per-chunk, RETURNING a contribution to be summed: destroys the in-place `.at[].add()`
    accumulation, 40.6 GiB at RES=512 with C=6, worse than not chunking at all;
  * per-chunk, with the accumulator as an ARGUMENT (so `d out_new / d out = I` and the forward
    stays in place): the forward is then fine, but the backward threads ONE 6.4 GiB cotangent
    through 268 separate custom-VJP nodes as an identity, and XLA does not alias them -- the
    requirement barely responds to `chunk` at all (39.2 GiB at chunk=2M, still 32.7 GiB at
    0.5M, while the plain `jax.checkpoint` path drops to fitting over the same range). That
    insensitivity to `chunk` is the tell: the peak was never the per-chunk work.

With the rule on the whole loop there is exactly one `out` and exactly one `ct`, the residual is
`(positions, weights)` -- the caller's own arrays -- and the backward's live set really is one
chunk's worth.

TSC (quadratic B-spline) per axis, offsets (-1, 0, +1), `d = g - round(g)` in [-1/2, 1/2]:

    W_-1 = (1/2 - d)^2 / 2      dW_-1/dd = -(1/2 - d)
    W_0  = 3/4 - d^2            dW_0/dd  = -2 d
    W_+1 = (1/2 + d)^2 / 2      dW_+1/dd = +(1/2 + d)

Verified against DISCO-DJ's own `scatter` (forward and both VJPs) by Gate P1 and against the
autodiff path by Gate Q7/Q8; a hand-derived gradient is exactly the situation those gates exist
for.
"""
from functools import partial

import numpy as onp
import jax
import jax.numpy as jnp

_OFF = onp.array([-1, 0, 1])


def _tsc_1d(d):
    return jnp.stack([0.5 * (0.5 - d) ** 2, 0.75 - d ** 2, 0.5 * (0.5 + d) ** 2], axis=-1)


def _dtsc_1d(d):
    """d/dd of `_tsc_1d`, same (..., 3) layout."""
    return jnp.stack([-(0.5 - d), -2.0 * d, (0.5 + d)], axis=-1)


def _stencil(pos, res, boxsize):
    """Return `(d, W, flat)` for one chunk: offsets in cell units, TSC weights, flat indices."""
    g = pos * (res / boxsize)
    ic = jnp.round(g)
    d = g - ic
    W = _tsc_1d(d)                                    # (m, 3 axes, 3 offsets)
    base = ic.astype(jnp.int32)
    ix = jnp.mod(base[:, 0, None] + _OFF[None, :], res)
    iy = jnp.mod(base[:, 1, None] + _OFF[None, :], res)
    iz = jnp.mod(base[:, 2, None] + _OFF[None, :], res)
    flat = ((ix[:, :, None, None] * res + iy[:, None, :, None]) * res
            + iz[:, None, None, :]).reshape(pos.shape[0], 27)
    return d, W, flat


def _outer27(W):
    """(m, 3, 3) per-axis weights -> (m, 27) their outer product, offsets ordered x,y,z."""
    return (W[:, 0, :, None, None] * W[:, 1, None, :, None]
            * W[:, 2, None, None, :]).reshape(W.shape[0], 27)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def scatter_multi_vjp(positions, weights, res, boxsize, chunk=None):
    """TSC-deposit `weights` (n, C) at `positions` (n, 3) onto C meshes, sharing the stencil.

    Same result as `paint_scatter.scatter_multi_flat`, on a hand-derived VJP. Returns
    `(C, res, res, res)`.
    """
    n, C = weights.shape
    step = n if chunk is None else int(chunk)
    out = jnp.zeros((C, res ** 3), dtype=weights.dtype)
    for lo in range(0, n, step):
        hi = min(lo + step, n)
        _d, W, flat = _stencil(positions[lo:hi], res, boxsize)
        wt = _outer27(W)
        f = flat.reshape(-1)
        wc = weights[lo:hi]
        for c in range(C):
            out = out.at[c, f].add((wt * wc[:, c:c + 1]).reshape(-1))
    return out.reshape(C, res, res, res)


def _fwd(positions, weights, res, boxsize, chunk):
    return scatter_multi_vjp(positions, weights, res, boxsize, chunk), (positions, weights)


def _bwd(res, boxsize, chunk, residuals, ct):
    positions, weights = residuals
    n, C = weights.shape
    step = n if chunk is None else int(chunk)
    ctf = ct.reshape(C, res ** 3)
    scale = res / boxsize
    gpos_parts, gw_parts = [], []
    for lo in range(0, n, step):
        hi = min(lo + step, n)
        m = hi - lo
        d, W, flat = _stencil(positions[lo:hi], res, boxsize)
        dW = _dtsc_1d(d)
        wt = _outer27(W)
        f = flat.reshape(-1)
        w_c = weights[lo:hi]
        # Gather the cotangent ONE CHANNEL AT A TIME: a (C, m, 27) gather is 2.6 GiB at C=6,
        # m=2M and buys nothing, since both VJPs contract the channel axis immediately.
        gw_cols = []
        wsum = jnp.zeros((m, 27), dtype=wt.dtype)
        for c in range(C):
            ctg_c = ctf[c][f].reshape(m, 27)
            gw_cols.append(jnp.sum(wt * ctg_c, axis=1))      # linear in w: no primal residual
            wsum = wsum + ctg_c * w_c[:, c:c + 1]
        gw_parts.append(jnp.stack(gw_cols, axis=-1))
        wsum = wsum.reshape(m, 3, 3, 3)
        gpos_parts.append(jnp.stack([
            jnp.einsum("mabc,ma,mb,mc->m", wsum, dW[:, 0], W[:, 1], W[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", wsum, W[:, 0], dW[:, 1], W[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", wsum, W[:, 0], W[:, 1], dW[:, 2]) * scale,
        ], axis=-1))
    return (jnp.concatenate(gpos_parts, axis=0) if len(gpos_parts) > 1 else gpos_parts[0],
            jnp.concatenate(gw_parts, axis=0) if len(gw_parts) > 1 else gw_parts[0])


scatter_multi_vjp.defvjp(_fwd, _bwd)
