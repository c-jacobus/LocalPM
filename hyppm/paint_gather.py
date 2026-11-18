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
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
from functools import partial

import numpy as onp
import jax
import jax.numpy as jnp

from .paint_fused import _dtsc_1d, _outer27, _stencil, _tsc_1d  # noqa: F401


# ---- the mass-assignment order (2026-10-08): 3 = TSC (27 taps; the default and unchanged production path), 2 = CIC
# (8 taps). Same chunking, layout and hand-written VJPs; only the 1-D weights and their derivative change.
_OFF2 = onp.array([0, 1])


def _stencil_o(pos, res, boxsize, order):
    if order == 3:
        return _stencil(pos, res, boxsize)
    assert order == 2, order
    g = pos * (res / boxsize)
    i0 = jnp.floor(g)
    d = g - i0
    W = jnp.stack([1.0 - d, d], axis=-1)
    base = i0.astype(jnp.int32)
    ix, iy, iz = (jnp.mod(base[:, a, None] + _OFF2[None, :], res) for a in range(3))
    flat = ((ix[:, :, None, None] * res + iy[:, None, :, None]) * res + iz[:, None, None, :]).reshape(pos.shape[0], 8)
    return d, W, flat


def _outer(W):
    return (W[:, 0, :, None, None] * W[:, 1, None, :, None] * W[:, 2, None, None, :]).reshape(W.shape[0], -1)


def _dW(d, order):
    if order == 3:
        return _dtsc_1d(d)
    return jnp.stack([-jnp.ones_like(d), jnp.ones_like(d)], axis=-1)



def _chunk_step(n, chunk):
    """Rows per scan chunk: at most `chunk`, split as evenly as possible. Padding rows sit at position zero, so
    rounding n UP to a multiple of a fixed `chunk` piled every padded row's 27 atomic adds onto the same cells:
    min(n, 2**21) padded a 192^3 chunk window by 18.5% and made the deposit 3.6x slower (10.3 -> 2.9 ms;
    GRAVITY_SPLIT_RESULTS, "Speed changes applied"). This leaves fewer padded rows than chunks."""
    if chunk is None:
        return n
    k = -(-n // int(chunk))
    # 2026-10-16: prefer an EXACT divisor (k .. 2k chunks): with no padding rows, _pad_to_chunks is a free reshape and the
    # stacked outputs need no [:n] slice -- otherwise every scanned (n, C) operand and output is copied (n = 560^3 split
    # 84 x 2090667 padded 28 rows and cost ~5 full (n, 3) copies, 10.5 GB, at the S3 chunk backward's peak)
    for kk in range(k, 2 * k + 1):
        if n % kk == 0:
            return n // kk
    return -(-n // k)


def _pad_to_chunks(x, n, step):
    n_chunks = -(-n // step)
    pad = n_chunks * step - n
    if pad:
        x = jnp.concatenate([x, jnp.zeros((pad,) + x.shape[1:], dtype=x.dtype)], axis=0)
    return x.reshape((n_chunks, step) + x.shape[1:])


# ---- TSC BLOCK GATHERS (2026-10-19; PG_TSC_BLOCK=1, default): for order 3 the 27 taps of a particle are a 3 x 3 x 3 block of
# the mesh, so instead of 27 wrapped element gathers it fetches the whole (3, 3, 3, C) block with ONE slice gather from a
# periodically padded (res + 2)^3 interleaved copy (taps ic-1..ic+1 of the unpadded mesh = padded ic..ic+2, ic = round(g) mod
# res; the same values in the same tap order). Measured at L = 576 (C = 512 chunk, z = 0 positions; GRAVITY_SPLIT_RESULTS
# "TSC kernels"): the 3-channel force gather 193 -> 90 ms, the deposit VJP's cotangent gather 169 -> 83 ms; positions
# bit-identical, weights / values at float32 summation order. The atomic SCATTERS keep the element form (a block scatter-add
# measured no faster: 95 vs 92 ms deposit, 292 vs 293 ms gather VJP). Costs one padded copy of the gathered mesh per call
# ((res + 2)^3 C floats: 2.3 GB for the force at L = 576).
import os as _os
TSC_BLOCK = ENV.get("PG_TSC_BLOCK", "1") == "1"
_GDN = jax.lax.GatherDimensionNumbers(offset_dims=(1, 2, 3, 4), collapsed_slice_dims=(), start_index_map=(0, 1, 2))


def _pad_il(il, res):
    """(res^3, C) interleaved -> (res + 2, res + 2, res + 2, C) with one periodic ghost layer per side."""
    return jnp.pad(il.reshape(res, res, res, -1), ((1, 1), (1, 1), (1, 1), (0, 0)), mode="wrap")


def _block27(padded, p_c, res, boxsize):
    """the TSC 1-D weights W (m, 3, 3), offsets d and the (m, 3, 3, 3, C) mesh block of each particle."""
    g = p_c * (res / boxsize)
    ic = jnp.round(g)
    d = g - ic
    i0 = jnp.mod(ic.astype(jnp.int32), res)
    blk = jax.lax.gather(padded, i0, _GDN, (3, 3, 3, padded.shape[-1]), mode="promise_in_bounds")
    return d, _tsc_1d(d), blk


# ---- CIC BLOCK GATHERS (2026-10-23; PG_CIC_BLOCK=1, default): the TSC block idea for order 2 -- the 8 taps of a particle are the
# 2 x 2 x 2 block starting at floor(g), fetched with ONE slice gather from the same periodically padded interleaved copy (padded
# index = unpadded + 1). Same values in the same tap order as _stencil_o (float64 and float32: differences exactly 0). Measured at
# 320^3 (C = 256 open mesh, 32.8M particles): 3-channel force gather 9.6 -> 8.6 ms, the deposit VJP's cotangent gather 7.6 -> 5.0 ms.
CIC_BLOCK = ENV.get("PG_CIC_BLOCK", "1") == "1"


def _block8(padded, p_c, res, boxsize):
    """the CIC 1-D weights W (m, 3, 2), offsets d and the (m, 2, 2, 2, C) mesh block of each particle."""
    g = p_c * (res / boxsize)
    i0f = jnp.floor(g)
    d = g - i0f
    i0 = jnp.mod(i0f.astype(jnp.int32), res) + 1
    blk = jax.lax.gather(padded, i0, _GDN, (2, 2, 2, padded.shape[-1]), mode="promise_in_bounds")
    return d, jnp.stack([1.0 - d, d], axis=-1), blk


# ---- PG_PALLAS=1 (OPT-IN draft, 2026-11-15; hyppm/pm_pallas.py): hand-written Triton kernels for the CIC (order 2), float32 cases
# that are pure READS -- the 3-channel force gather (2.5-3.3x the block gather) and the 1-channel deposit's VJP (3.7-4.2x) -- and,
# with PG_PALLAS_DEP=1 (default on under PG_PALLAS), the 1-channel deposit itself (1.0-1.3x: atomics-bound). The gather VJP's atomic
# 3-channel scatter stays XLA's (a fused Pallas version measured 1.2x-2.8x SLOWER). Values: float32 summation order.
# DEFAULT "auto" since 2026-11-16 (user: "Make the 6 switches above default"): on when the default backend is a GPU (the kernels are
# Triton; a CPU run keeps the XLA paths), PG_PALLAS=0 / PG_PALLAS_PAINT=0 turn them off, =1 forces them. Resolved at first use, not at
# import (asking for the backend initialises it, and lightcone_hmc_mosaic sets the allocator before that).
_PALLAS_ENV = ENV.get("PG_PALLAS", "auto")
_PALLAS_STATE = {}


def _on(env):
    if env not in _PALLAS_STATE:
        _PALLAS_STATE[env] = (env == "1") or (env == "auto" and jax.default_backend() == "gpu")
    return _PALLAS_STATE[env]


_PALLAS_DEP = ENV.get("PG_PALLAS_DEP", "1") == "1"
_PALLAS_BLOCK = int(ENV.get("PG_PALLAS_BLOCK", 256))


def _pallas_ok(order, chan_ok, dt_a, dt_b, res):
    return (order == 2 and chan_ok and dt_a == jnp.float32 and dt_b == jnp.float32 and 3 * res ** 3 < 2 ** 31 and _on(_PALLAS_ENV))


# PG_PALLAS_PAINT=1 (OPT-IN draft, 2026-11-15): the order-generic READ kernels -- the 1-channel gather (CIC / TSC) and the 1-channel
# deposit's VJP for TSC (the painting's deposits; CIC is PG_PALLAS's) -- pm_pallas.gather1_o / scatter_vjp_o.
_PALLAS_PAINT_ENV = ENV.get("PG_PALLAS_PAINT", "auto")


def _pallas_paint_ok(order, chan_ok, dt_a, dt_b, res):
    return (order in (2, 3) and chan_ok and dt_a == jnp.float32 and dt_b == jnp.float32 and res ** 3 < 2 ** 31 and _on(_PALLAS_PAINT_ENV))


def _use_block(order):
    return (order == 3 and TSC_BLOCK) or (order == 2 and CIC_BLOCK)


def _blockN(padded, p_c, res, boxsize, order):
    return _block27(padded, p_c, res, boxsize) if order == 3 else _block8(padded, p_c, res, boxsize)


# ---- ANCHORED buffers (2026-10-20): the zero accumulators and the stacked per-chunk outputs of these scans are CONSTANTS, so a
# caller that unrolls many calls (run_chunk's Python step loop: 25 deposits, 12 force gathers) let XLA create them all up
# front -- 25 x 0.76 + 12 x 2.3 GB at a 576^3 chunk, the run_chunk forward's peak. Adding 0 * (first position) makes each
# buffer depend on its own call's data (XLA does not fold float x * 0), so it can only exist from that call on; and the
# outputs are written into such a buffer carried through the scan instead of the scan's own (zero-initialised) stacking.
def _anchor(P):
    return 0.0 * P.reshape(-1)[0]


def _zeros_at(shape, dtype, anchor):
    return jnp.zeros(shape, dtype) + anchor.astype(dtype)


def _scan_into(body, carry0, xs, y_like, anchor):
    """lax.scan(body, carry0, xs) with the stacked outputs written into anchored buffers. y_like: a pytree of
    jax.ShapeDtypeStruct for ONE iteration's y; returns (carry, ys) as lax.scan would."""
    n_it = jax.tree_util.tree_leaves(xs)[0].shape[0]
    bufs = jax.tree_util.tree_map(lambda t: _zeros_at((n_it,) + tuple(t.shape), t.dtype, anchor), y_like)

    def wrap(c, xi):
        (cc, b), (i, x_) = c, xi
        cc, y = body(cc, x_)
        b = jax.tree_util.tree_map(lambda bb, yy: jax.lax.dynamic_update_index_in_dim(bb, yy.astype(bb.dtype), i, 0), b, y)
        return (cc, b), None
    (carry, ys), _ = jax.lax.scan(wrap, (carry0, bufs), (jnp.arange(n_it), xs))
    return carry, ys


# A 3-channel gather (the force) reads and, in its VJP, scatter-adds an INTERLEAVED (res^3, 3) copy of the mesh: one
# memory transaction per tap for all channels. Measured at 192^3 (GRAVITY_SPLIT_RESULTS, "Speed changes applied"):
# gather 8.8 -> 5.2 ms, VJP mesh scatter 22.4 -> 10.1 ms. Other channel counts keep the planar loop: an interleaved
# (res^3, 4) scatter measured 29.9 ms, WORSE than four planar ones.
IL_CHANNELS = 3


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5))
def gather_multi(mesh, pos, res, boxsize, chunk=None, order=3):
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
    if _pallas_paint_ok(order, C == 1, mesh.dtype, pos.dtype, res):   # PG_PALLAS_PAINT=1: the 1-channel gather (CIC / TSC)
        from . import pm_pallas as _pp
        return _pp.gather1_o(flatmesh[0], pos.T, res, res / boxsize, order, _PALLAS_BLOCK)[:, None]
    if _pallas_ok(order, C == 3, mesh.dtype, pos.dtype, res):     # PG_PALLAS=1: the hand-written 3-channel CIC gather (no chunking needed)
        from . import pm_pallas as _pp
        return _pp.gather(flatmesh.T.reshape(-1), pos.T, res, res / boxsize, _PALLAS_BLOCK).T
    step = _chunk_step(n, chunk)
    P = _pad_to_chunks(pos, n, step)

    if _use_block(order):
        padded = _pad_il(flatmesh.T, res)

        def body(carry, p_c):
            _d, W, blk = _blockN(padded, p_c, res, boxsize, order)
            w = W[:, 0, :, None, None] * W[:, 1, None, :, None] * W[:, 2, None, None, :]
            return carry, jnp.einsum("mabc,mabcC->mC", w, blk)
    elif C == IL_CHANNELS:
        ilmesh = flatmesh.T                                  # (res^3, C): one read per tap for all channels

        def body(carry, p_c):
            m = p_c.shape[0]
            _d, W, flat = _stencil_o(p_c, res, boxsize, order)
            wt = _outer(W)
            return carry, jnp.sum(wt[:, :, None] * ilmesh[flat.reshape(-1)].reshape(m, -1, C), axis=1)
    else:
        def body(carry, p_c):
            m = p_c.shape[0]
            _d, W, flat = _stencil_o(p_c, res, boxsize, order)
            wt = _outer(W)
            f = flat.reshape(-1)
            return carry, jnp.stack([jnp.sum(wt * flatmesh[c][f].reshape(m, -1), axis=1)
                                     for c in range(C)], axis=-1)

    _, out = _scan_into(body, None, P, jax.ShapeDtypeStruct((step, C), mesh.dtype), _anchor(P))
    return out.reshape(-1, C)[:n]


def _g_fwd(mesh, pos, res, boxsize, chunk, order):
    return gather_multi(mesh, pos, res, boxsize, chunk, order), (mesh, pos)


def _g_bwd(res, boxsize, chunk, order, residuals, ct):
    mesh, pos = residuals
    C = mesh.shape[0]
    flatmesh = mesh.reshape(C, res ** 3)
    n = pos.shape[0]
    step = _chunk_step(n, chunk)
    scale = res / boxsize
    P = _pad_to_chunks(pos, n, step)
    CT = _pad_to_chunks(ct, n, step)

    if _pallas_ok(order, C == IL_CHANNELS, mesh.dtype, pos.dtype, res) and ENV.get("PG_PALLAS_GBWD", "0") == "1":
        # PG_PALLAS_GBWD=1 (OPT-IN since 2026-11-16; was on under PG_PALLAS for a day): the atomic interleaved scatter alone in XLA + the
        # position term as a Pallas read kernel. -0.2 s of a C = 512 gradient, but +10 GiB of peak there (62.9 vs 52.8 GiB): off by default.
        from . import pm_pallas as _pp

        def body_s(g_mesh, xs):
            p_c, ct_c = xs
            _d, W, flat = _stencil_o(p_c, res, boxsize, order)
            return g_mesh.at[flat.reshape(-1)].add((_outer(W)[:, :, None] * ct_c[:, None, :]).reshape(-1, C)), None
        g_mesh, _ = jax.lax.scan(body_s, _zeros_at((res ** 3, C), mesh.dtype, _anchor(P)), (P, CT))
        gp = _pp.gather_pos_vjp3(flatmesh.T.reshape(-1), pos.T, ct.T, res, scale, _PALLAS_BLOCK).T
        return g_mesh.T.reshape(mesh.shape), gp

    il = C == IL_CHANNELS
    ilmesh = flatmesh.T if il else None
    # PG_GBWD_BLOCK=1 (opt-in; 2026-10-23): the position term's mesh reads as ONE block gather. Measured no faster (CIC, 320^3: 17.7 vs
    # 17.9 ms -- the VJP is the atomic 3-channel scatter) and it holds one more padded mesh copy (2.3 GB at L = 576): off.
    blockm = _pad_il(flatmesh.T, res) if (_use_block(order) and ENV.get("PG_GBWD_BLOCK", "0") == "1") else None

    def body(g_mesh, xs):
        p_c, ct_c = xs
        m = p_c.shape[0]
        d, W, flat = _stencil_o(p_c, res, boxsize, order)
        wt = _outer(W)
        dW = _dW(d, order)
        f = flat.reshape(-1)
        if blockm is not None:
            _db, _Wb, blk = _blockN(blockm, p_c, res, boxsize, order)
            if il:
                g_mesh = g_mesh.at[f].add((wt[:, :, None] * ct_c[:, None, :]).reshape(-1, C))
            else:
                for c in range(C):
                    g_mesh = g_mesh.at[c, f].add((wt * ct_c[:, c:c + 1]).reshape(-1))
            acc = jnp.einsum("mabcC,mC->mabc", blk, ct_c).reshape(m, -1)
        elif il:
            # interleaved (res^3, C): ONE atomic scatter of all channels (22.4 -> 10.1 ms for 3 channels at 192^3)
            g_mesh = g_mesh.at[f].add((wt[:, :, None] * ct_c[:, None, :]).reshape(-1, C))
            acc = jnp.sum(ilmesh[f].reshape(m, -1, C) * ct_c[:, None, :], axis=-1)
        else:
            acc = jnp.zeros((m, order ** 3), dtype=mesh.dtype)
            for c in range(C):
                # d/dmesh_c: scatter this chunk's cotangent back at the same taps (an ACCUMULATION
                # over chunks, hence the scan carry)
                g_mesh = g_mesh.at[c, f].add((wt * ct_c[:, c:c + 1]).reshape(-1))
                # sum_c ct_c * mesh_c over the SAME 27 reads, for the position VJP
                acc = acc + flatmesh[c][f].reshape(m, -1) * ct_c[:, c:c + 1]
        a = acc.reshape(m, order, order, order)
        gp = jnp.stack([
            jnp.einsum("mabc,ma,mb,mc->m", a, dW[:, 0], W[:, 1], W[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", a, W[:, 0], dW[:, 1], W[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", a, W[:, 0], W[:, 1], dW[:, 2]) * scale,
        ], axis=-1)
        return g_mesh, gp

    g0 = _zeros_at((res ** 3, C) if il else (C, res ** 3), mesh.dtype, _anchor(P))
    g_mesh, gp = _scan_into(body, g0, (P, CT), jax.ShapeDtypeStruct((step, 3), mesh.dtype), _anchor(P))
    if il:
        g_mesh = g_mesh.T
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


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5))
def scatter_multi_scan(pos, weights, res, boxsize, chunk=None, order=3):
    """The adjoint partner: TSC-deposit `weights` `(n, C)` at `pos`, returning `(C, res^3)`.

    Same `lax.scan` chunking and hand-derived rule as `gather_multi`, and the same motivation --
    `paint_scatter.scatter_multi_flat`'s Python loop plus `jax.checkpoint` gets the RES=512
    single-channel gradient down to 24.99 GiB, which runs but leaves no room for the rest of the
    model. Scanned, the mesh accumulator is the carry and the per-particle gradient the stacked
    output, so exactly one chunk's `(m, 27)` intermediates are ever live.
    """
    n, C = weights.shape
    if _pallas_ok(order, C == 1, weights.dtype, pos.dtype, res) and _PALLAS_DEP:   # PG_PALLAS=1: the 1-channel CIC deposit (atomic adds)
        from . import pm_pallas as _pp
        return _pp.scatter(pos.T, weights[:, 0], res, res / boxsize, _PALLAS_BLOCK).reshape(1, res, res, res)
    step = _chunk_step(n, chunk)
    P = _pad_to_chunks(pos, n, step)
    W_ = _pad_to_chunks(weights, n, step)

    def body(out, xs):
        p_c, w_c = xs
        _d, Wt, flat = _stencil_o(p_c, res, boxsize, order)
        wt = _outer(Wt)
        f = flat.reshape(-1)
        for c in range(C):
            out = out.at[c, f].add((wt * w_c[:, c:c + 1]).reshape(-1))
        return out, None

    out, _ = jax.lax.scan(body, _zeros_at((C, res ** 3), weights.dtype, _anchor(P)), (P, W_))
    return out.reshape(C, res, res, res)


def _s_fwd(pos, weights, res, boxsize, chunk, order):
    return scatter_multi_scan(pos, weights, res, boxsize, chunk, order), (pos, weights)


def _s_bwd(res, boxsize, chunk, order, residuals, ct):
    pos, weights = residuals
    n, C = weights.shape
    if order == 3 and _pallas_paint_ok(order, C == 1, weights.dtype, pos.dtype, res):   # PG_PALLAS_PAINT=1: the TSC deposit's VJP
        from . import pm_pallas as _pp
        gp_, gw_ = _pp.scatter_vjp_o(ct.reshape(-1), pos.T, weights[:, 0], res, res / boxsize, 3, _PALLAS_BLOCK)
        return gp_.T, gw_[:, None]
    if _pallas_ok(order, C == 1, weights.dtype, pos.dtype, res):  # PG_PALLAS=1: both cotangents of the 1-channel deposit in one pass
        from . import pm_pallas as _pp
        gp_, gw_ = _pp.scatter_vjp(ct.reshape(-1), pos.T, weights[:, 0], res, res / boxsize, _PALLAS_BLOCK)
        return gp_.T, gw_[:, None]
    step = _chunk_step(n, chunk)
    scale = res / boxsize
    ctf = ct.reshape(C, res ** 3)
    P = _pad_to_chunks(pos, n, step)
    W_ = _pad_to_chunks(weights, n, step)

    blockct = _pad_il(ctf.T, res) if _use_block(order) else None

    def body(carry, xs):
        p_c, w_c = xs
        m = p_c.shape[0]
        if blockct is not None:                        # one (3, 3, 3, C) block of the cotangent per particle
            d, Wt, blk = _blockN(blockct, p_c, res, boxsize, order)
            dW = _dW(d, order)
            wt = (Wt[:, 0, :, None, None] * Wt[:, 1, None, :, None] * Wt[:, 2, None, None, :])
            gw = jnp.einsum("mabc,mabcC->mC", wt, blk)  # linear in w: no primal residual
            a = jnp.einsum("mabcC,mC->mabc", blk, w_c)
        else:
            d, Wt, flat = _stencil_o(p_c, res, boxsize, order)
            wt = _outer(Wt)
            dW = _dW(d, order)
            f = flat.reshape(-1)
            gw_cols, acc = [], jnp.zeros((m, order ** 3), dtype=weights.dtype)
            for c in range(C):
                g = ctf[c][f].reshape(m, -1)
                gw_cols.append(jnp.sum(wt * g, axis=1))     # linear in w: no primal residual
                acc = acc + g * w_c[:, c:c + 1]
            a = acc.reshape(m, order, order, order)
            gw = jnp.stack(gw_cols, axis=-1)
        gp = jnp.stack([
            jnp.einsum("mabc,ma,mb,mc->m", a, dW[:, 0], Wt[:, 1], Wt[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", a, Wt[:, 0], dW[:, 1], Wt[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", a, Wt[:, 0], Wt[:, 1], dW[:, 2]) * scale,
        ], axis=-1)
        return carry, (gp, gw)

    _, (gp, gw) = _scan_into(body, None, (P, W_), (jax.ShapeDtypeStruct((step, 3), weights.dtype),
                                                    jax.ShapeDtypeStruct((step, C), weights.dtype)), _anchor(P))
    return gp.reshape(-1, 3)[:n], gw.reshape(-1, C)[:n]


scatter_multi_scan.defvjp(_s_fwd, _s_bwd)


def gather_pos_vjp(mesh, pos, ct, res, boxsize, chunk=None, order=2):
    """The POSITION cotangent of gather_multi(mesh, pos) for cotangent ct (n, C) -- _g_bwd's position term alone, with no mesh-cotangent
    scatter (2026-11-04, memory audit (a): pyramid_sr's derivative + gather VJP takes the position term while the force component exists,
    drops it, and builds the field term afterwards as a plain deposit of the cotangent, so the two fine fields are never alive at once).
    Not differentiable (used inside a custom VJP)."""
    C = mesh.shape[0]
    flatmesh = mesh.reshape(C, res ** 3)
    n = pos.shape[0]
    step = _chunk_step(n, chunk)
    scale = res / boxsize
    P = _pad_to_chunks(pos, n, step)
    CT = _pad_to_chunks(ct, n, step)

    def body(carry, xs):
        p_c, ct_c = xs
        m = p_c.shape[0]
        d, W, flat = _stencil_o(p_c, res, boxsize, order)
        dW = _dW(d, order)
        f = flat.reshape(-1)
        acc = sum(flatmesh[c][f].reshape(m, -1) * ct_c[:, c:c + 1] for c in range(C))
        a = acc.reshape(m, order, order, order)
        gp = jnp.stack([
            jnp.einsum("mabc,ma,mb,mc->m", a, dW[:, 0], W[:, 1], W[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", a, W[:, 0], dW[:, 1], W[:, 2]) * scale,
            jnp.einsum("mabc,ma,mb,mc->m", a, W[:, 0], W[:, 1], dW[:, 2]) * scale,
        ], axis=-1)
        return carry, gp
    _, gp = _scan_into(body, None, (P, CT), jax.ShapeDtypeStruct((step, 3), mesh.dtype), _anchor(P))
    return gp.reshape(-1, 3)[:n]
