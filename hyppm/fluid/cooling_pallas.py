"""Fused bisection of the implicit cooling solve (FLUID_RESULTS sec 19.5): one Pallas/Triton kernel runs all n_bisect iterations with each
cell's bracket, interpolation corners and inputs in registers.

The XLA loop of cooling._implicit re-read ~14 per-cell arrays (4 corner indices, 4 weights, the bracket, the inputs) from memory in every
iteration -- bandwidth bound, 0.67 ms per iteration at 256^3, 14% of the full-model gradient. Same arithmetic as cooling._net_from /
_prep_gn on the same stacked table; the root is gradient-stopped (the IFT Newton step on the live inputs stays in XLA), so no adjoint.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as onp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt

from . import cooling as cl

BLOCK = 256
NUM_WARPS = 4
_LN10 = math.log(10.0)


def _p10(x):
    return jnp.exp(x * _LN10)


def _l10(x):
    return jnp.log(x) * (1.0 / _LN10)


def root(rho, g12, T0, cc, n_bisect, newton=0):
    """log10 T of the implicit-Euler root (float32). newton = 0: the bracket midpoint after n_bisect bisections = cooling._implicit's
    lt_r. newton = K > 0: K safeguarded Newton iterations from log10 T0 inside the same bracket (bisect whenever the Newton step leaves
    the bracket or the slope is not positive); the slope comes from the same table loads (sec 19.5)."""
    shape = T0.shape
    ncell = int(onp.prod(shape))
    G, N, T = cl.LOG_G, cl.LOG_N, cl.LOG_T
    assert onp.allclose(onp.diff(G[1:]), G[2] - G[1]) and onp.allclose(onp.diff(N), N[1] - N[0]) and onp.allclose(onp.diff(T), T[1] - T[0])
    g0, g1, dg = float(G[0]), float(G[1]), float(G[2] - G[1])
    n0, dn = float(N[0]), float(N[1] - N[0])
    t0, dtt = float(T[0]), float(T[1] - T[0])
    NG, NN, NT = len(G), len(N), len(T)
    f32 = jnp.float32
    comp = 5.41e-36 * (cl.X_H / cl.MP) * (1.0 + jnp.asarray(cc.z, f32)) ** 4
    par = jnp.stack([jnp.asarray(v, f32) for v in (cc.u_per_T, cc.dt_s, cc.T_cmb, comp, cc.nH_mean)])
    tab = jnp.asarray(cl.table_stacked(), f32).reshape(-1)
    lpm_off = math.log10(cl.X_H / cl.MP)

    def kernel(r_ref, g_ref, t_ref, p_ref, tab_ref, o_ref):
        f = pl.program_id(0) * BLOCK + jnp.arange(BLOCK, dtype=jnp.int32)
        m = f < ncell
        z0 = f * 0
        upt = plt.load(p_ref.at[z0], mask=m, other=1.0)
        dts = plt.load(p_ref.at[z0 + 1], mask=m, other=0.0)
        tcmb = plt.load(p_ref.at[z0 + 2], mask=m, other=0.0)
        cmp_ = plt.load(p_ref.at[z0 + 3], mask=m, other=0.0)
        nhm = plt.load(p_ref.at[z0 + 4], mask=m, other=1.0)
        rho = plt.load(r_ref.at[f], mask=m, other=1.0)
        g12 = plt.load(g_ref.at[f], mask=m, other=1.0)
        Ti = plt.load(t_ref.at[f], mask=m, other=1e4)
        # Gamma axis: [-6, -4] then uniform
        lg = jnp.clip(_l10(jnp.maximum(g12, 1e-6)), g0, float(G[-1]))
        sg = (lg - g1) / dg
        ig_u = jnp.clip(jnp.floor(sg), 0.0, NG - 3.0)
        lowg = lg < g1
        ig = jnp.where(lowg, 0.0, 1.0 + ig_u).astype(jnp.int32)
        fg = jnp.where(lowg, (lg - g0) / (g1 - g0), sg - ig_u)
        ln = _l10(nhm * rho)
        sn = (jnp.clip(ln, n0, float(N[-1])) - n0) / dn
        i_nf = jnp.clip(jnp.floor(sn), 0.0, NN - 2.0)
        fn = sn - i_nf
        i_n = i_nf.astype(jnp.int32)
        bases = [((ig + a) * NN + (i_n + b)) * NT for a in (0, 1) for b in (0, 1)]
        ws = [(1 - fg) * (1 - fn), (1 - fg) * fn, fg * (1 - fn), fg * fn]
        lpm = ln + lpm_off
        u0 = upt * Ti

        def gs(lt, slope=False):
            inr = (lt > t0) & (lt < float(T[-1]))
            st = (jnp.clip(lt, t0, float(T[-1])) - t0) / dtt
            itf = jnp.clip(jnp.floor(st), 0.0, NT - 2.0)
            ft = st - itf
            it = itf.astype(jnp.int32)
            z = jnp.zeros_like(lt)
            lh, lc, ne, dh, dc, dn_ = z, z, z, z, z, z
            for b, w in zip(bases, ws):
                j = (b + it) * 3
                h0, h1 = plt.load(tab_ref.at[j], mask=m, other=0.0), plt.load(tab_ref.at[j + 3], mask=m, other=0.0)
                c0, c1 = plt.load(tab_ref.at[j + 1], mask=m, other=0.0), plt.load(tab_ref.at[j + 4], mask=m, other=0.0)
                e0, e1 = plt.load(tab_ref.at[j + 2], mask=m, other=0.0), plt.load(tab_ref.at[j + 5], mask=m, other=0.0)
                wa, wb = w * (1 - ft), w * ft
                lh = lh + wa * h0 + wb * h1
                lc = lc + wa * c0 + wb * c1
                ne = ne + wa * e0 + wb * e1
                if slope:
                    dh = dh + w * (h1 - h0); dc = dc + w * (c1 - c0); dn_ = dn_ + w * (e1 - e0)
            Tm = _p10(lt)
            H, C = _p10(lh + lpm), _p10(lc + lpm)
            gv = upt * Tm - u0 - dts * (H - C - cmp_ * ne * (Tm - tcmb))
            if not slope:
                return gv
            s_ = jnp.where(inr, 1.0 / dtt, 0.0)
            dnet = _LN10 * (H * dh - C * dc) * s_ - cmp_ * (dn_ * s_ * (Tm - tcmb) + ne * _LN10 * Tm)
            return gv, upt * _LN10 * Tm - dts * dnet

        lo = jnp.full_like(Ti, 1.0)
        hi = jnp.maximum(_l10(jnp.maximum(Ti, 10.0)) + 0.5, 9.0)

        def body(_, lh_):
            l, h_ = lh_
            mid = 0.5 * (l + h_)
            pos = gs(mid) > 0
            return jnp.where(pos, l, mid), jnp.where(pos, mid, h_)
        if newton:
            def nbody(_, st_):
                l, h_, x = st_
                gv, dg_ = gs(x, slope=True)
                pos = gv > 0
                l, h_ = jnp.where(pos, l, x), jnp.where(pos, x, h_)
                xn = x - gv / jnp.where(dg_ > 0, dg_, 1.0)
                ok = (dg_ > 0) & (xn > l) & (xn < h_)
                return l, h_, jnp.where(ok, xn, 0.5 * (l + h_))
            x0 = jnp.clip(_l10(jnp.maximum(Ti, 10.0)), 1.0 + 1e-3, hi - 1e-3)
            _, _, x = jax.lax.fori_loop(0, newton, nbody, (lo, hi, x0))
            plt.store(o_ref.at[f], x, mask=m)
        else:
            lo, hi = jax.lax.fori_loop(0, n_bisect, body, (lo, hi))
            plt.store(o_ref.at[f], 0.5 * (lo + hi), mask=m)

    out = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((ncell,), f32), grid=(-(-ncell // BLOCK),),
                         in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 5, out_specs=pl.BlockSpec(memory_space=pl.ANY),
                         backend="triton", compiler_params=plt.CompilerParams(num_warps=NUM_WARPS, num_stages=1))(
        rho.reshape(-1).astype(f32), g12.reshape(-1).astype(f32), T0.reshape(-1).astype(f32), par, tab)
    return out.reshape(shape)
