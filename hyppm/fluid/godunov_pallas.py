"""Pallas (Triton, A100) kernels for the Godunov sweep: hand-written forward and hand-written reverse pass. 2026-11-21.
FLUID_RESULTS sec 10.

All kernels work on the state flattened variable-major, U (6 * ncell,), float32, periodic, any axis: a program owns BLOCK
consecutive cells (flat index f), computes its cells' coordinate along the sweep axis, and loads neighbours at f + s * stride
(wrapped). The pointwise mathematics is godunov_adj's block functions (B1 primitives, B2 limiter + predictor, B3 HLLC, B4 update
+ entropy re-sync), so values equal sweep_lean to float32 roundoff.

  forward   one kernel: U(i-2 .. i+2) -> both face fluxes in registers -> U'(i).
  reverse   four kernels, each a fused pointwise pass with its stencil loads (the block VJPs are jax.vjp of the block functions,
            traced INSIDE the kernel, i.e. elementwise code in registers; nothing from the forward pass is stored):
     K1 (cell i)  recompute F(i -+ 1/2), VJP of B4            -> g_dF(i), gU_direct(i)
     K2 (face i+1/2, owned by cell i)  g_F = g_dF(i) - g_dF(i+1); recompute L(i), R(i+1); VJP of B3 -> g_L(i), g_Rm(i+1)
     K3 (cell i)  VJP of B2 at cell i                          -> g_W(i), g_dl(i), g_dr(i)
     K4 (cell i)  g_W(i) + g_dl(i) - g_dl(i+1) + g_dr(i-1) - g_dr(i); VJP of B1 -> gU(i) = that + gU_direct(i)
"""
from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt

from . import godunov as gd
from . import godunov_adj as ga

BLOCK = 256
NUM_WARPS = 4


def _kpow(x, g):
    return jnp.exp(g * jnp.log(x))


def _call(kernel, ins, n_out, ncell, dtype=jnp.float32):
    outs = tuple(jax.ShapeDtypeStruct((n_out * ncell,), dtype) for _ in range(1)) if n_out else ()
    return pl.pallas_call(kernel, out_shape=outs[0], grid=(-(-ncell // BLOCK),),
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * len(ins),
                          out_specs=pl.BlockSpec(memory_space=pl.ANY), backend="triton",
                          compiler_params=plt.CompilerParams(num_warps=NUM_WARPS, num_stages=1))(*ins)


def _geom(shape, a):
    n0, n1, n2 = shape
    stride = (n1 * n2, n2, 1)[a]
    return math.prod(shape), stride, shape[a]


def _lanes(ncell, stride, na):
    i0 = pl.program_id(0) * BLOCK
    f = i0 + jnp.arange(BLOCK, dtype=jnp.int32)
    m = f < ncell
    ca = (f // stride) % na

    def nb(s):
        c = ca + s
        c = jnp.where(c >= na, c - na, jnp.where(c < 0, c + na, c))
        return f + (c - ca) * stride
    return f, m, nb


def _ld(ref, base, idx, m, other=1.0):
    return plt.load(ref.at[base + idx], mask=m, other=other)


def _ldU(ref, ncell, idx, m):
    return tuple(_ld(ref, v * ncell, idx, m) for v in range(6))


def _st(ref, base, idx, val, m):
    plt.store(ref.at[base + idx], val, mask=m)


def _flux_pair(S, lam, a, hp):
    """S = states of cells i-2 .. i+2 -> (F(i-1/2), F(i+1/2))."""
    W = [ga._b1(u, a, hp) for u in S]

    def faces(j):
        dl = tuple(W[j][v] - W[j - 1][v] for v in range(6))
        dr = tuple(W[j + 1][v] - W[j][v] for v in range(6))
        return ga._b2(W[j], dl, dr, lam, hp)
    Lm1, _ = faces(1)
    L0, Rm0 = faces(2)
    _, Rmp1 = faces(3)
    return ga._b3(Lm1, Rm0, hp), ga._b3(L0, Rmp1, hp)


def sweep_fwd_flat(Uf, lam, shape, a, hp):
    ncell, stride, na = _geom(shape, a)
    lamv = jnp.reshape(lam, (1,)).astype(jnp.float32)

    def kernel(u_ref, l_ref, o_ref):
        ga._POW[0] = _kpow
        try:
            f, m, nb = _lanes(ncell, stride, na)
            lm = plt.load(l_ref.at[f * 0], mask=m, other=0.0)
            S = [_ldU(u_ref, ncell, nb(s), m) for s in (-2, -1, 0, 1, 2)]
            Fm, Fp = _flux_pair(S, lm, a, hp)
            new = ga._b4_list(S[2], tuple(Fp[v] - Fm[v] for v in range(6)), lm, a, hp)
            for v in range(6):
                _st(o_ref, v * ncell, f, new[v], m)
        finally:
            ga._POW[0] = lambda x, g: x ** g
    return _call(kernel, (Uf, lamv), 6, ncell)


def _with_kpow(body):
    def k(*refs):
        ga._POW[0] = _kpow
        try:
            body(*refs)
        finally:
            ga._POW[0] = lambda x, g: x ** g
    return k


def sweep_bwd_flat(Uf, gf, lam, shape, a, hp):
    """reverse pass of sweep_fwd_flat: cotangent gf (6 ncell,) of U' -> cotangent of U."""
    ncell, stride, na = _geom(shape, a)
    lamv = jnp.reshape(lam, (1,)).astype(jnp.float32)

    @_with_kpow
    def k1(u_ref, g_ref, l_ref, o_ref):                          # -> [g_dF (6) | gU_direct (6)]
        f, m, nb = _lanes(ncell, stride, na)
        lm = plt.load(l_ref.at[f * 0], mask=m, other=0.0)
        S = [_ldU(u_ref, ncell, nb(s), m) for s in (-2, -1, 0, 1, 2)]
        Fm, Fp = _flux_pair(S, lm, a, hp)
        dF = tuple(Fp[v] - Fm[v] for v in range(6))
        _, vjp = jax.vjp(lambda U_, dF_: ga._b4_list(U_, dF_, lm, a, hp), S[2], dF)
        gU, gdF = vjp(tuple(_ld(g_ref, v * ncell, f, m, 0.0) for v in range(6)))
        for v in range(6):
            _st(o_ref, v * ncell, f, gdF[v], m)
            _st(o_ref, (6 + v) * ncell, f, gU[v], m)

    @_with_kpow
    def k2(u_ref, d_ref, l_ref, o_ref):                          # face i+1/2 -> [g_L at i (6) | g_Rm at i+1 (6)]
        f, m, nb = _lanes(ncell, stride, na)
        lm = plt.load(l_ref.at[f * 0], mask=m, other=0.0)
        fp = nb(1)
        gF = tuple(_ld(d_ref, v * ncell, f, m, 0.0) - _ld(d_ref, v * ncell, fp, m, 0.0) for v in range(6))
        S = [_ldU(u_ref, ncell, nb(s), m) for s in (-1, 0, 1, 2)]
        W = [ga._b1(u, a, hp) for u in S]                        # cells i-1 .. i+2

        def b2(j):
            dl = tuple(W[j][v] - W[j - 1][v] for v in range(6))
            dr = tuple(W[j + 1][v] - W[j][v] for v in range(6))
            return ga._b2(W[j], dl, dr, lm, hp)
        L0, _ = b2(1)
        _, Rmp1 = b2(2)
        _, vjp = jax.vjp(lambda L_, R_: ga._b3(L_, R_, hp), L0, Rmp1)
        gL, gR = vjp(gF)
        for v in range(6):
            _st(o_ref, v * ncell, f, gL[v], m)
            _st(o_ref, (6 + v) * ncell, fp, gR[v], m)

    @_with_kpow
    def k3(u_ref, e_ref, l_ref, o_ref):                          # cell i -> [g_W (6) | g_dl (6) | g_dr (6)]
        f, m, nb = _lanes(ncell, stride, na)
        lm = plt.load(l_ref.at[f * 0], mask=m, other=0.0)
        S = [_ldU(u_ref, ncell, nb(s), m) for s in (-1, 0, 1)]
        W = [ga._b1(u, a, hp) for u in S]
        dl = tuple(W[1][v] - W[0][v] for v in range(6))
        dr = tuple(W[2][v] - W[1][v] for v in range(6))
        _, vjp = jax.vjp(lambda W_, dl_, dr_: ga._b2(W_, dl_, dr_, lm, hp), W[1], dl, dr)
        gW, gdl, gdr = vjp((tuple(_ld(e_ref, v * ncell, f, m, 0.0) for v in range(6)),
                            tuple(_ld(e_ref, (6 + v) * ncell, f, m, 0.0) for v in range(6))))
        for v in range(6):
            _st(o_ref, v * ncell, f, gW[v], m)
            _st(o_ref, (6 + v) * ncell, f, gdl[v], m)
            _st(o_ref, (12 + v) * ncell, f, gdr[v], m)

    @_with_kpow
    def k4(u_ref, w_ref, d_ref, o_ref):                          # cell i -> gU
        f, m, nb = _lanes(ncell, stride, na)
        fp, fm = nb(1), nb(-1)
        gW = tuple(_ld(w_ref, v * ncell, f, m, 0.0) + _ld(w_ref, (6 + v) * ncell, f, m, 0.0)
                   - _ld(w_ref, (6 + v) * ncell, fp, m, 0.0) + _ld(w_ref, (12 + v) * ncell, fm, m, 0.0)
                   - _ld(w_ref, (12 + v) * ncell, f, m, 0.0) for v in range(6))
        _, vjp = jax.vjp(lambda U_: ga._b1(U_, a, hp), _ldU(u_ref, ncell, f, m))
        (gU,) = vjp(gW)
        for v in range(6):
            _st(o_ref, v * ncell, f, gU[v] + _ld(d_ref, (6 + v) * ncell, f, m, 0.0), m)

    r1 = _call(k1, (Uf, gf, lamv), 12, ncell)
    r2 = _call(k2, (Uf, r1, lamv), 12, ncell)
    r3 = _call(k3, (Uf, r2, lamv), 18, ncell)
    return _call(k4, (Uf, r3, r1), 6, ncell)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def sweep_pallas(U, dt, a, hp):
    """= godunov.sweep_lean(U, dt, a, hp) (float32), Pallas forward + Pallas reverse pass."""
    shape = U.shape[1:]
    return sweep_fwd_flat(U.reshape(-1), dt / hp.dx, shape, a, hp).reshape(U.shape)


def _pf(U, dt, a, hp):
    return sweep_pallas(U, dt, a, hp), (U, dt)


def _pb(a, hp, res, g):
    U, dt = res
    shape = U.shape[1:]
    gU = sweep_bwd_flat(U.reshape(-1), g.reshape(-1).astype(jnp.float32), dt / hp.dx, shape, a, hp).reshape(U.shape)
    return gU, jnp.zeros_like(dt)


sweep_pallas.defvjp(_pf, _pb)
