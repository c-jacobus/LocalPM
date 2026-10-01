"""Shared-stencil multi-channel TSC gather with a hand-derived VJP -- the adjoint partner of
`paint_scatter` / `paint_fused`, and the second of the three things that stop RES=512 running.

WHY. `profile_gpc_res512.py` found `kernelsplit.short_range_acceleration` -- three DISCO-DJ
`gather` calls, one per acceleration component -- fails at BOXSIZE=1000 / RES=512 in its
FORWARD, needing 51.25 GiB. Not its gradient: the forward. DISCO-DJ's gather builds an
`f64[n, 27, 3]` intermediate (87 GiB at 134.2M particles) in unchunked position-conversion
preprocessing that runs before any chunked loop, so `chunk_size` structurally cannot reach it,
exactly as this project already documented for the lightcone RES_SUB_CORE=512 work.

Three separate calls also rebuild the same 27-tap stencil three times, and their VJPs rebuild it
three more -- the same waste `paint_scatter` removed on the deposit side, here on the force side.

WHAT THIS DOES. One stencil, C channels, a Python chunk loop bounding the `(m, 27)`
intermediates, and a `custom_vjp` whose saved residual is `(mesh, pos)` -- the caller's own
arrays. With `A` the TSC gather, `out[:, c] = A mesh_c`:

    d/dmesh_c  = A^T ct[:, c]                 -- the ordinary scatter at the same 27 taps
    d/dpos     = sum_c ct[:, c] * (dA/dpos mesh_c)

`dA/dpos` reuses the SAME 27 mesh reads the forward already needs, with one axis's B-spline
replaced by its derivative -- `d(round(g))/dg = 0`, so `dd/dg = 1` exactly.

Gated by `tests/test_r_paint_fused.py` against DISCO-DJ's own `gather`, forward and both VJPs.
"""
from functools import partial

import numpy as onp
import jax
import jax.numpy as jnp

from .paint_fused import _dtsc_1d, _outer27, _stencil, _tsc_1d  # noqa: F401


def _pad_to_chunks(x, n, step):
    n_chunks = -(-n // step)
    pad = n_chunks * step - n
    if pad:
        x = jnp.concatenate([x, jnp.zeros((pad,) + x.shape[1:], dtype=x.dtype)], axis=0)
    return x.reshape((n_chunks, step) + x.shape[1:])


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def gather_multi(mesh, pos, res, boxsize, chunk=None):
    """Gather a `(C, res, res, res)` mesh at `pos` `(n, 3)`; returns `(n, C)`.

    Chunked with `jax.lax.scan`, not a Python loop, for the reason `paint_fused_scan` documents
    at length: a Python loop UNROLLS, so its bodies' live ranges may overlap and `chunk` stops
    bounding the peak, while compile time grows with the chunk count. Padded rows carry position
    zero and are dropped on return; they cannot affect the mesh gradient because their cotangent
    is likewise sliced away, and they cannot affect the position gradient because it is an
    output, not an accumulation.
    """
    C = mesh.shape[0]
    flatmesh = mesh.reshape(C, res ** 3)
    n = pos.shape[0]
    step = n if chunk is None else int(chunk)
    P = _pad_to_chunks(pos, n, step)

    def body(carry, p_c):
        m = p_c.shape[0]
        _d, W, flat = _stencil(p_c, res, boxsize)
        wt = _outer27(W)
        f = flat.reshape(-1)
        return carry, jnp.stack([jnp.sum(wt * flatmesh[c][f].reshape(m, 27), axis=1)
                                 for c in range(C)], axis=-1)

    _, out = jax.lax.scan(body, None, P)
    return out.reshape(-1, C)[:n]


def _g_fwd(mesh, pos, res, boxsize, chunk):
    return gather_multi(mesh, pos, res, boxsize, chunk), (mesh, pos)


def _g_bwd(res, boxsize, chunk, residuals, ct):
    mesh, pos = residuals
    C = mesh.shape[0]
    flatmesh = mesh.reshape(C, res ** 3)
    n = pos.shape[0]
    step = n if chunk is None else int(chunk)
    scale = res / boxsize
    P = _pad_to_chunks(pos, n, step)
    CT = _pad_to_chunks(ct, n, step)

    def body(g_mesh, xs):
        p_c, ct_c = xs
        m = p_c.shape[0]
        d, W, flat = _stencil(p_c, res, boxsize)
        wt = _outer27(W)
        dW = _dtsc_1d(d)
        f = flat.reshape(-1)
        acc = jnp.zeros((m, 27), dtype=mesh.dtype)
        for c in range(C):
            # d/dmesh_c: scatter this chunk's cotangent back at the same taps (an ACCUMULATION
            # over chunks, hence the scan carry)
            g_mesh = g_mesh.at[c, f].add((wt * ct_c[:, c:c + 1]).reshape(-1))
            # sum_c ct_c * mesh_c over the SAME 27 reads, for the position VJP
            acc = acc + flatmesh[c][f].reshape(m, 27) * ct_c[:, c:c + 1]
        a = acc.reshape(m, 3, 3, 3)
        gp = jnp.stack([
            jnp.einsum("mabc,ma,mb,mc->m", a, dW[:, 0], W[:, 1], W[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", a, W[:, 0], dW[:, 1], W[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", a, W[:, 0], W[:, 1], dW[:, 2]) * scale,
        ], axis=-1)
        return g_mesh, gp

    g_mesh, gp = jax.lax.scan(body, jnp.zeros((C, res ** 3), dtype=mesh.dtype), (P, CT))
    return g_mesh.reshape(mesh.shape), gp.reshape(-1, 3)[:n]


gather_multi.defvjp(_g_fwd, _g_bwd)


def short_range_acceleration_lowmem(phi, pos, dx, boxsize, res, chunk=None):
    """`kernelsplit.short_range_acceleration`'s result, via ONE shared-stencil gather.

    `-gradient(phi)` on the three axes is built as a `(3, res, res, res)` mesh and gathered in a
    single pass, so the stencil is computed once instead of three times and the `(n, 27, 3)`
    intermediate that makes the DISCO-DJ version fail at RES=512 never exists.
    """
    from .operators import gradient
    acc = jnp.stack([-gradient(phi, dx, axis=ax) for ax in range(3)], axis=0)
    return gather_multi(acc, pos, res, boxsize, chunk)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def scatter_multi_scan(pos, weights, res, boxsize, chunk=None):
    """The adjoint partner: TSC-deposit `weights` `(n, C)` at `pos`, returning `(C, res^3)`.

    Same `lax.scan` chunking and hand-derived rule as `gather_multi`, and the same motivation --
    `paint_scatter.scatter_multi_flat`'s Python loop plus `jax.checkpoint` gets the RES=512
    single-channel gradient down to 24.99 GiB, which runs but leaves no room for the rest of the
    model. Scanned, the mesh accumulator is the carry and the per-particle gradient the stacked
    output, so exactly one chunk's `(m, 27)` intermediates are ever live.
    """
    n, C = weights.shape
    step = n if chunk is None else int(chunk)
    P = _pad_to_chunks(pos, n, step)
    W_ = _pad_to_chunks(weights, n, step)

    def body(out, xs):
        p_c, w_c = xs
        _d, Wt, flat = _stencil(p_c, res, boxsize)
        wt = _outer27(Wt)
        f = flat.reshape(-1)
        for c in range(C):
            out = out.at[c, f].add((wt * w_c[:, c:c + 1]).reshape(-1))
        return out, None

    out, _ = jax.lax.scan(body, jnp.zeros((C, res ** 3), dtype=weights.dtype), (P, W_))
    return out.reshape(C, res, res, res)


def _s_fwd(pos, weights, res, boxsize, chunk):
    return scatter_multi_scan(pos, weights, res, boxsize, chunk), (pos, weights)


def _s_bwd(res, boxsize, chunk, residuals, ct):
    pos, weights = residuals
    n, C = weights.shape
    step = n if chunk is None else int(chunk)
    scale = res / boxsize
    ctf = ct.reshape(C, res ** 3)
    P = _pad_to_chunks(pos, n, step)
    W_ = _pad_to_chunks(weights, n, step)

    def body(carry, xs):
        p_c, w_c = xs
        m = p_c.shape[0]
        d, Wt, flat = _stencil(p_c, res, boxsize)
        wt = _outer27(Wt)
        dW = _dtsc_1d(d)
        f = flat.reshape(-1)
        gw_cols, acc = [], jnp.zeros((m, 27), dtype=weights.dtype)
        for c in range(C):
            g = ctf[c][f].reshape(m, 27)
            gw_cols.append(jnp.sum(wt * g, axis=1))     # linear in w: no primal residual
            acc = acc + g * w_c[:, c:c + 1]
        a = acc.reshape(m, 3, 3, 3)
        gp = jnp.stack([
            jnp.einsum("mabc,ma,mb,mc->m", a, dW[:, 0], Wt[:, 1], Wt[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", a, Wt[:, 0], dW[:, 1], Wt[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", a, Wt[:, 0], Wt[:, 1], dW[:, 2]) * scale,
        ], axis=-1)
        return carry, (gp, jnp.stack(gw_cols, axis=-1))

    _, (gp, gw) = jax.lax.scan(body, None, (P, W_))
    return gp.reshape(-1, 3)[:n], gw.reshape(-1, C)[:n]


scatter_multi_scan.defvjp(_s_fwd, _s_bwd)
