"""The fused RSD deposit with `jax.lax.scan` chunking instead of a Python loop.

WHY, and it is one cause behind two symptoms. A Python `for` over chunks UNROLLS into the graph:
at RES=512 with `chunk=2M` that is 67 bodies in the forward and, because the hand-derived
backward runs channel-outer, `6 x 67 = 402` in the backward. Two consequences, both observed:

  * **compile time** grows with the chunk COUNT -- RES=512 compiles were running past ten
    minutes, and XLA printed its own "Very slow compile?" warning;
  * **`chunk` never bounded the peak**, which is the thing that made no sense for three
    successive placements of the `custom_vjp`. Unrolled bodies are independent as far as the
    scheduler is concerned, so their buffers' live ranges may overlap; halving the chunk doubles
    the body count and the peak barely moves. Measured: the per-chunk-accumulator rule wanted
    `39.2 GiB` at `chunk=2M` and still `32.7` at `0.5M`, while every accounting said one chunk's
    working set was under a gigabyte.

`jax.lax.scan` emits ONE body and executes it sequentially: compile time stops scaling with the
chunk count, and exactly one iteration's buffers are live. A `custom_vjp` is what makes this
usable here -- both directions are hand-written, so neither relies on scan's own reverse mode
(which would stack per-iteration residuals and give the memory back).

PADDING. `scan` needs a rectangular leading axis, so the particle list is padded up to a whole
number of chunks with entries carrying ZERO WEIGHT. That is exactly safe rather than approximately
so: the deposit is linear in the weight, and every position derivative carries a factor
`chan_c = w f_c(sigma)`, so a zero-weight particle contributes nothing to the mesh and nothing to
any gradient. The padded rows are dropped from the returned gradients by a reshape and a slice.
"""
from functools import partial

import numpy as onp
import jax
import jax.numpy as jnp

from .paint_fused import (_basis_arrays, _conv_axis, _conv_axis_T, _dtsc_1d, _one_channel,
                          _outer27, _stencil)


def _pad_to_chunks(x, n, step):
    """Pad the leading axis up to a whole number of chunks and reshape to (n_chunks, step, ...)."""
    n_chunks = -(-n // step)
    pad = n_chunks * step - n
    if pad:
        x = jnp.concatenate([x, jnp.zeros((pad,) + x.shape[1:], dtype=x.dtype)], axis=0)
    return x.reshape((n_chunks, step) + x.shape[1:]), n_chunks, pad


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7, 8))
def deposit_los_fused_scan(pos, weight, sigma, res, boxsize, basis, axis=2, chunk=None,
                           chan_outer=False):
    """Numerically identical to `paint_fused.deposit_los_fused`, chunked by `lax.scan`.

    `chan_outer` picks how the forward is ordered, a pure memory/time trade:

    * `False` (default) -- CHANNEL-INNER: one scan over chunks depositing all `M+1` channels,
      so the 27-tap stencil is built once per chunk and shared. Holds `(C, res^3)` = 3 GiB at
      RES=512 in float32.
    * `True` -- CHANNEL-OUTER: `M+1` scans, each depositing one channel into a single mesh which
      is convolved and accumulated immediately. Holds two meshes (1 GiB) instead of `C`, at the
      cost of rebuilding the stencil once per channel -- exactly the sharing `paint_scatter`
      exists to exploit, given back for residency.
    """
    taps, sgj, cj = _basis_arrays(basis)
    C = len(taps)
    n = pos.shape[0]
    step = n if chunk is None else int(chunk)
    w0 = jnp.reshape(weight, (-1,))
    sx = jnp.reshape(sigma, (-1,))
    P, _nc, _pad = _pad_to_chunks(pos, n, step)
    W_, _, _ = _pad_to_chunks(w0, n, step)
    S_, _, _ = _pad_to_chunks(sx, n, step)

    if chan_outer:
        total = jnp.zeros((res,) * 3, dtype=w0.dtype)
        for c in range(C):
            def body_c(mesh, xs, _c=c):
                p_c, w_c, s_c = xs
                _d, Wt, flat = _stencil(p_c, res, boxsize)
                wt = _outer27(Wt)
                chan_c, _fc, _dc = _one_channel(w_c, s_c, sgj, cj, _c)
                return mesh.at[flat.reshape(-1)].add((wt * chan_c[:, None]).reshape(-1)), None

            mesh_c, _ = jax.lax.scan(body_c, jnp.zeros((res ** 3,), dtype=w0.dtype),
                                     (P, W_, S_))
            offs, tp = taps[c]
            total = total + _conv_axis(mesh_c.reshape((res,) * 3), offs, tp, axis=axis)
        return total

    def body(meshes, xs):
        p_c, w_c, s_c = xs
        _d, Wt, flat = _stencil(p_c, res, boxsize)
        wt = _outer27(Wt)
        f = flat.reshape(-1)
        for c in range(C):
            chan_c, _fc, _dc = _one_channel(w_c, s_c, sgj, cj, c)
            meshes = meshes.at[c, f].add((wt * chan_c[:, None]).reshape(-1))
        return meshes, None

    meshes, _ = jax.lax.scan(body, jnp.zeros((C, res ** 3), dtype=w0.dtype), (P, W_, S_))
    total = jnp.zeros((res,) * 3, dtype=w0.dtype)
    for c in range(C):
        offs, tp = taps[c]
        total = total + _conv_axis(meshes[c].reshape((res,) * 3), offs, tp, axis=axis)
    return total


def _fwd(pos, weight, sigma, res, boxsize, basis, axis, chunk, chan_outer):
    return (deposit_los_fused_scan(pos, weight, sigma, res, boxsize, basis, axis, chunk,
                                   chan_outer),
            (pos, weight, sigma))


def _bwd(res, boxsize, basis, axis, chunk, chan_outer, residuals, ct):
    pos, weight, sigma = residuals
    taps, sgj, cj = _basis_arrays(basis)
    C = len(taps)
    n = pos.shape[0]
    step = n if chunk is None else int(chunk)
    scale = res / boxsize
    w0 = jnp.reshape(weight, (-1,))
    sx = jnp.reshape(sigma, (-1,))
    P, n_chunks, pad = _pad_to_chunks(pos, n, step)
    W_, _, _ = _pad_to_chunks(w0, n, step)
    S_, _, _ = _pad_to_chunks(sx, n, step)

    # All C adjoint-convolved cotangent meshes ONCE, outside the scan. They are read-only and
    # `C` mesh-sized (6 GiB at RES=512, C=6) -- the price of putting the channel loop inside the
    # scan body, and much the cheaper side of that trade: with the channel loop OUTSIDE, each
    # channel emits its own full stacked scan output of `(n,3) + (n) + (n)` = 5 GiB, and six of
    # those plus the accumulators is what left the gradient at 39.86 GiB even after scanning.
    ct_all = jnp.stack([_conv_axis_T(ct, taps[c][0], taps[c][1], axis=axis).reshape(-1)
                        for c in range(C)], axis=0)

    def body(carry, xs):
        p_c, w_c, s_c = xs
        d, Wt, flat = _stencil(p_c, res, boxsize)
        wt = _outer27(Wt)
        dWt = _dtsc_1d(d)
        m = p_c.shape[0]
        f = flat.reshape(-1)
        gw_acc = jnp.zeros((m,), dtype=w0.dtype)
        gs_acc = jnp.zeros((m,), dtype=w0.dtype)
        a_acc = jnp.zeros((m, 27), dtype=w0.dtype)
        for c in range(C):
            g = ct_all[c][f].reshape(m, 27)
            gchan = jnp.sum(wt * g, axis=1)
            chan_c, f_c, dchan_c = _one_channel(w_c, s_c, sgj, cj, c)
            gw_acc = gw_acc + gchan * f_c
            gs_acc = gs_acc + gchan * dchan_c
            a_acc = a_acc + g * chan_c[:, None]
        a = a_acc.reshape(m, 3, 3, 3)
        gp = jnp.stack([
            jnp.einsum("mabc,ma,mb,mc->m", a, dWt[:, 0], Wt[:, 1], Wt[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", a, Wt[:, 0], dWt[:, 1], Wt[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", a, Wt[:, 0], Wt[:, 1], dWt[:, 2]) * scale,
        ], axis=-1)
        return carry, (gp, gw_acc, gs_acc)

    _, (g_pos, g_w, g_s) = jax.lax.scan(body, None, (P, W_, S_))
    cut = (lambda x: x.reshape((-1,) + x.shape[2:])[:n])
    return (cut(g_pos), jnp.reshape(cut(g_w), weight.shape),
            jnp.reshape(cut(g_s), sigma.shape))


deposit_los_fused_scan.defvjp(_fwd, _bwd)
