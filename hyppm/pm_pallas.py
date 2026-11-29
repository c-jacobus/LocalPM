"""Hand-written CIC particle <-> mesh kernels (Pallas, Triton backend: A100 = sm_80), 2026-11-15 (user: "the hand-written fused
deposit / gather kernel"). DRAFT, opt-in; the XLA kernels of paint_gather.py stay the production path.

After the per-step field cache (LH_BWD_FCACHE) the particle <-> mesh operations are ~60% of a reverse N-body step: the gather VJP
(an atomic 3-channel scatter of the cotangent + the position term's 24 mesh reads) alone is 107 of ~300 ms at C = 512. XLA runs
each as chunked gather / scatter HLOs over materialised (m, 8) index and weight arrays. Here ONE program owns a run of `block`
consecutive particles (lattice order: spatially coherent, so its 8 taps share cache lines), computes the cell index and the CIC
weights in registers, and

    gather(mesh_il, pos)           -> (3, n)                 the 3-channel force gather
    gather_vjp(mesh_il, pos, ct)   -> (g_mesh_il, g_pos)     BOTH halves of gather's VJP in one pass: the atomic scatter of ct and
                                                             the position term from the same 24 reads
    scatter(pos, w, res)           -> (res^3,)               the 1-channel deposit (atomic adds)
    scatter_vjp_pos(ctmesh, pos, w)-> (3, n)                 the deposit's position cotangent (8 reads, derivative weights)

Layouts: positions and per-particle vectors PLANAR (3, n) (coalesced loads), the 3-channel mesh INTERLEAVED and flat (res^3 * 3,)
(one cache line per tap for all channels, as paint_gather's IL path). Positions in mesh units of [0, res) are the caller's job
(periodic wrap of the +1 neighbour is done here). Values equal the XLA kernels up to float32 summation order (atomics: run-to-run
roundoff, as XLA's scatter). Gate / timing: investigations/bench_pm_pallas.py.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt

BLOCK = 128
_NUM_WARPS = 8
_OFFS = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]


def _stencil(pos_ref, i0, b, n, res, scale):
    """registers: mask, base indices (3 x (b,)), fractional offsets d (3 x (b,))."""
    r = i0 + jnp.arange(b)
    m = r < n
    sl = pl.ds(i0, b)
    g = [_finite(plt.load(pos_ref.at[a, sl], mask=m, other=0.0) * scale) for a in range(3)]
    f = [jnp.floor(v) for v in g]
    d = [g[a] - f[a] for a in range(3)]
    i = [_wrap(f[a].astype(jnp.int32), res) for a in range(3)]
    ip = [jnp.where(v + 1 >= res, v + 1 - res, v + 1) for v in i]
    return m, sl, i, ip, d


def _flat(i, ip, o, res):
    ix, iy, iz = (ip[a] if o[a] else i[a] for a in range(3))
    return (ix * res + iy) * res + iz


def _w1(d, o):
    return [(d[a] if o[a] else 1.0 - d[a]) for a in range(3)]


def _call(kernel, ins, outs, n, block, aliases=None):
    return pl.pallas_call(kernel, out_shape=outs, grid=(-(-n // block),), in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * len(ins),
                          out_specs=(tuple(pl.BlockSpec(memory_space=pl.ANY) for _ in outs) if isinstance(outs, tuple)
                                     else pl.BlockSpec(memory_space=pl.ANY)),
                          input_output_aliases=aliases or {}, backend="triton",
                          compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1))(*ins)


def gather(mesh_il, pos, res, scale, block=BLOCK):
    """mesh_il (res^3 * 3,), pos (3, n) -> (3, n)."""
    n = int(pos.shape[1])

    def kernel(m_ref, p_ref, o_ref):
        i0 = pl.program_id(0) * block
        m, sl, i, ip, d = _stencil(p_ref, i0, block, n, res, scale)
        acc = [jnp.zeros(block, jnp.float32) for _ in range(3)]
        for o in _OFFS:
            w = _w1(d, o)
            wt = w[0] * w[1] * w[2]
            f3 = _flat(i, ip, o, res) * 3
            for c in range(3):
                acc[c] = acc[c] + wt * plt.load(m_ref.at[f3 + c], mask=m, other=0.0)
        for c in range(3):
            plt.store(o_ref.at[c, sl], acc[c], mask=m)
    return _call(kernel, (mesh_il, pos), jax.ShapeDtypeStruct((3, n), jnp.float32), n, block)


def gather_vjp(mesh_il, pos, ct, res, scale, block=BLOCK, zeros=None):
    """-> (g_mesh_il (res^3 * 3,), g_pos (3, n)) for the cotangent ct (3, n) of gather(mesh_il, pos); g_pos is per MESH UNIT * scale
    (i.e. already the cotangent of the unscaled position)."""
    n = int(pos.shape[1])
    z = jnp.zeros(res ** 3 * 3, jnp.float32) if zeros is None else zeros

    def kernel(m_ref, p_ref, c_ref, z_ref, gm_ref, gp_ref):
        i0 = pl.program_id(0) * block
        m, sl, i, ip, d = _stencil(p_ref, i0, block, n, res, scale)
        ct_ = [plt.load(c_ref.at[c, sl], mask=m, other=0.0) for c in range(3)]
        gp = [jnp.zeros(block, jnp.float32) for _ in range(3)]
        for o in _OFFS:
            w = _w1(d, o)
            wt = w[0] * w[1] * w[2]
            f3 = _flat(i, ip, o, res) * 3
            a = jnp.zeros(block, jnp.float32)
            for c in range(3):
                a = a + ct_[c] * plt.load(m_ref.at[f3 + c], mask=m, other=0.0)
                plt.atomic_add(gm_ref, (f3 + c,), wt * ct_[c], mask=m)
            sg = [(1.0 if o[k] else -1.0) for k in range(3)]
            gp[0] = gp[0] + a * sg[0] * w[1] * w[2]
            gp[1] = gp[1] + a * w[0] * sg[1] * w[2]
            gp[2] = gp[2] + a * w[0] * w[1] * sg[2]
        for c in range(3):
            plt.store(gp_ref.at[c, sl], gp[c] * scale, mask=m)
    outs = (jax.ShapeDtypeStruct((res ** 3 * 3,), jnp.float32), jax.ShapeDtypeStruct((3, n), jnp.float32))
    return _call(kernel, (mesh_il, pos, ct, z), outs, n, block, aliases={3: 0})


def scatter(pos, w, res, scale, block=BLOCK, zeros=None):
    """pos (3, n), w (n,) -> (res^3,) CIC deposit."""
    n = int(pos.shape[1])
    z = jnp.zeros(res ** 3, jnp.float32) if zeros is None else zeros

    def kernel(p_ref, w_ref, z_ref, o_ref):
        i0 = pl.program_id(0) * block
        m, sl, i, ip, d = _stencil(p_ref, i0, block, n, res, scale)
        wp = plt.load(w_ref.at[sl], mask=m, other=0.0)
        for o in _OFFS:
            w1 = _w1(d, o)
            plt.atomic_add(o_ref, (_flat(i, ip, o, res),), w1[0] * w1[1] * w1[2] * wp, mask=m)
    return _call(kernel, (pos, w, z), jax.ShapeDtypeStruct((res ** 3,), jnp.float32), n, block, aliases={2: 0})


def scatter_vjp(ctmesh, pos, w, res, scale, block=BLOCK):
    """(position cotangent (3, n), weight cotangent (n,)) of scatter(pos, w) for the mesh cotangent ctmesh (res^3,): one pass, 8 reads."""
    n = int(pos.shape[1])

    def kernel(m_ref, p_ref, w_ref, o_ref, ow_ref):
        i0 = pl.program_id(0) * block
        m, sl, i, ip, d = _stencil(p_ref, i0, block, n, res, scale)
        wp = plt.load(w_ref.at[sl], mask=m, other=0.0)
        gp = [jnp.zeros(block, jnp.float32) for _ in range(3)]
        gw = jnp.zeros(block, jnp.float32)
        for o in _OFFS:
            w1 = _w1(d, o)
            a = plt.load(m_ref.at[_flat(i, ip, o, res)], mask=m, other=0.0)
            sg = [(1.0 if o[k] else -1.0) for k in range(3)]
            gw = gw + a * w1[0] * w1[1] * w1[2]
            gp[0] = gp[0] + a * sg[0] * w1[1] * w1[2]
            gp[1] = gp[1] + a * w1[0] * sg[1] * w1[2]
            gp[2] = gp[2] + a * w1[0] * w1[1] * sg[2]
        for c in range(3):
            plt.store(o_ref.at[c, sl], gp[c] * wp * scale, mask=m)
        plt.store(ow_ref.at[sl], gw, mask=m)
    outs = (jax.ShapeDtypeStruct((3, n), jnp.float32), jax.ShapeDtypeStruct((n,), jnp.float32))
    return _call(kernel, (ctmesh, pos, w), outs, n, block)


def scatter_vjp_pos(ctmesh, pos, w, res, scale, block=BLOCK):
    """the position cotangent (3, n) of scatter(pos, w) for the mesh cotangent ctmesh (res^3,)."""
    n = int(pos.shape[1])

    def kernel(m_ref, p_ref, w_ref, o_ref):
        i0 = pl.program_id(0) * block
        m, sl, i, ip, d = _stencil(p_ref, i0, block, n, res, scale)
        wp = plt.load(w_ref.at[sl], mask=m, other=0.0)
        gp = [jnp.zeros(block, jnp.float32) for _ in range(3)]
        for o in _OFFS:
            w1 = _w1(d, o)
            a = plt.load(m_ref.at[_flat(i, ip, o, res)], mask=m, other=0.0)
            sg = [(1.0 if o[k] else -1.0) for k in range(3)]
            gp[0] = gp[0] + a * sg[0] * w1[1] * w1[2]
            gp[1] = gp[1] + a * w1[0] * sg[1] * w1[2]
            gp[2] = gp[2] + a * w1[0] * w1[1] * sg[2]
        for c in range(3):
            plt.store(o_ref.at[c, sl], gp[c] * wp * scale, mask=m)
    return _call(kernel, (ctmesh, pos, w), jax.ShapeDtypeStruct((3, n), jnp.float32), n, block)


# ---- order-generic (CIC = 2, TSC = 3) READ kernels (2026-11-15): the painting's deposits are TSC (27 taps); their VJPs and the
# 1-channel gathers are pure reads. TSC convention = paint_fused._stencil: centre cell round(g), offsets -1, 0, 1, weights
# (0.5 (0.5 - d)^2, 0.75 - d^2, 0.5 (0.5 + d)^2); floor(g + 0.5) here (differs from round-half-even only where the weights agree).
def _wrap(v, res):
    # a FULL modulo (2026-11-21): the one-period wrap this replaced was valid only for v in [-res, 2 res); a state whose particles end
    # further out (an HMC proposal at a large step, a garbage input) addressed memory outside the mesh -> CUDA_ERROR_ILLEGAL_ADDRESS,
    # which kills the process (XLA's gathers clamp instead). Gate: investigations/gate_kernel_robust.py.
    r = jax.lax.rem(v, jnp.int32(res))
    return jnp.where(r < 0, r + res, r)


def _finite(g):
    """mesh-unit positions with non-finite / absurd values (|g| >= 2^24, where float32 has no fractional part left) mapped to 0: a
    finite index whatever the input; such a state's value is garbage the sampler rejects, and the process survives."""
    return jnp.where(jnp.abs(g) < 16777216.0, g, 0.0)


def _stencil_o(pos_ref, i0, b, n, res, scale, order):
    """-> mask, slice, idx[a][t] (wrapped int32), w[a][t], dw[a][t] (d weight / d mesh-unit position) for t over the 1-D taps."""
    r = i0 + jnp.arange(b)
    m = r < n
    sl = pl.ds(i0, b)
    g = [_finite(plt.load(pos_ref.at[a, sl], mask=m, other=0.0) * scale) for a in range(3)]
    if order == 2:
        f = [jnp.floor(v) for v in g]
        d = [g[a] - f[a] for a in range(3)]
        i = [_wrap(f[a].astype(jnp.int32), res) for a in range(3)]
        idx = [[i[a], _wrap(i[a] + 1, res)] for a in range(3)]
        w = [[1.0 - d[a], d[a]] for a in range(3)]
        dw = [[-jnp.ones_like(d[a]), jnp.ones_like(d[a])] for a in range(3)]
    else:
        f = [jnp.floor(v + 0.5) for v in g]
        d = [g[a] - f[a] for a in range(3)]
        i = [f[a].astype(jnp.int32) for a in range(3)]
        idx = [[_wrap(i[a] - 1, res), _wrap(i[a], res), _wrap(i[a] + 1, res)] for a in range(3)]
        w = [[0.5 * (0.5 - d[a]) ** 2, 0.75 - d[a] * d[a], 0.5 * (0.5 + d[a]) ** 2] for a in range(3)]
        dw = [[-(0.5 - d[a]), -2.0 * d[a], 0.5 + d[a]] for a in range(3)]
    return m, sl, idx, w, dw


def scatter_vjp_o(ctmesh, pos, w, res, scale, order, block=BLOCK):
    """(position cotangent (3, n), weight cotangent (n,)) of the 1-channel order-`order` deposit for the mesh cotangent ctmesh (res^3,)."""
    n = int(pos.shape[1])
    T = range(order)

    def kernel(m_ref, p_ref, w_ref, o_ref, ow_ref):
        i0 = pl.program_id(0) * block
        m, sl, idx, w1, dw = _stencil_o(p_ref, i0, block, n, res, scale, order)
        wp = plt.load(w_ref.at[sl], mask=m, other=0.0)
        gp = [jnp.zeros(block, jnp.float32) for _ in range(3)]
        gw = jnp.zeros(block, jnp.float32)
        for a in T:
            for b_ in T:
                row = (idx[0][a] * res + idx[1][b_]) * res
                wab, dab_x, dab_y = w1[0][a] * w1[1][b_], dw[0][a] * w1[1][b_], w1[0][a] * dw[1][b_]
                for c in T:
                    v = plt.load(m_ref.at[row + idx[2][c]], mask=m, other=0.0)
                    gw = gw + v * wab * w1[2][c]
                    gp[0] = gp[0] + v * dab_x * w1[2][c]
                    gp[1] = gp[1] + v * dab_y * w1[2][c]
                    gp[2] = gp[2] + v * wab * dw[2][c]
        for c in range(3):
            plt.store(o_ref.at[c, sl], gp[c] * wp * scale, mask=m)
        plt.store(ow_ref.at[sl], gw, mask=m)
    outs = (jax.ShapeDtypeStruct((3, n), jnp.float32), jax.ShapeDtypeStruct((n,), jnp.float32))
    return _call(kernel, (ctmesh, pos, w), outs, n, block)


def gather1_o(mesh, pos, res, scale, order, block=BLOCK):
    """mesh (res^3,), pos (3, n) -> (n,): the 1-channel order-`order` gather."""
    n = int(pos.shape[1])
    T = range(order)

    def kernel(m_ref, p_ref, o_ref):
        i0 = pl.program_id(0) * block
        m, sl, idx, w1, dw = _stencil_o(p_ref, i0, block, n, res, scale, order)
        acc = jnp.zeros(block, jnp.float32)
        for a in T:
            for b_ in T:
                row = (idx[0][a] * res + idx[1][b_]) * res
                wab = w1[0][a] * w1[1][b_]
                for c in T:
                    acc = acc + wab * w1[2][c] * plt.load(m_ref.at[row + idx[2][c]], mask=m, other=0.0)
        plt.store(o_ref.at[sl], acc, mask=m)
    return _call(kernel, (mesh, pos), jax.ShapeDtypeStruct((n,), jnp.float32), n, block)


def gather_pos_vjp3(mesh_il, pos, ct, res, scale, block=BLOCK):
    """the POSITION cotangent (3, n) of the 3-channel CIC gather for the cotangent ct (3, n): 24 reads per particle, no scatter
    (2026-11-15: the gather VJP's atomic scatter stays XLA's -- 58.6 of its 98.9 ms at C = 512 -- and this replaces the other 40)."""
    n = int(pos.shape[1])

    def kernel(m_ref, p_ref, c_ref, gp_ref):
        i0 = pl.program_id(0) * block
        m, sl, i, ip, d = _stencil(p_ref, i0, block, n, res, scale)
        ct_ = [plt.load(c_ref.at[c, sl], mask=m, other=0.0) for c in range(3)]
        gp = [jnp.zeros(block, jnp.float32) for _ in range(3)]
        for o in _OFFS:
            w = _w1(d, o)
            f3 = _flat(i, ip, o, res) * 3
            a = jnp.zeros(block, jnp.float32)
            for c in range(3):
                a = a + ct_[c] * plt.load(m_ref.at[f3 + c], mask=m, other=0.0)
            sg = [(1.0 if o[k] else -1.0) for k in range(3)]
            gp[0] = gp[0] + a * sg[0] * w[1] * w[2]
            gp[1] = gp[1] + a * w[0] * sg[1] * w[2]
            gp[2] = gp[2] + a * w[0] * w[1] * sg[2]
        for c in range(3):
            plt.store(gp_ref.at[c, sl], gp[c] * scale, mask=m)
    return _call(kernel, (mesh_il, pos, ct), jax.ShapeDtypeStruct((3, n), jnp.float32), n, block)
