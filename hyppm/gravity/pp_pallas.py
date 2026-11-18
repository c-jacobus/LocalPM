"""Fused Lagrangian-stencil pair correction (P3M-in-halos, documentation/P3M_HALO_CORRECTION_DESIGN.md secs 2, 4, 10.4) as a Pallas
kernel on the Triton backend (A100 = sm_80; Mosaic GPU does not compile there -- pallas_conv.py's note), 2026-11-02.

    dA_i = -w_i sum_s w_{i+s} (f(r_s) / r_s) d_s,     d_s = x_{i+s} - x_i,  r_s = sqrt(|d_s|^2 + floor^2),  f = Delta_F (tapered table)

The pure-JAX stencil (pp.stencil_force) materialises a rolled copy of the (L, L, L, 3) array per offset: 342 x 2.1 GB of HBM traffic
per evaluation at L = 560 (12.3 s). Here one program owns a (bx, by, bz) tile of the lattice; every offset is one masked tile load of
x (3 channels) and w at that offset -- the (2w + b)^3 halo neighbourhood stays in L1 / L2 -- and the pair arithmetic runs in registers.
Delta_F is a UNIFORM table on [0, r_cut] (resampled from pp.load_table's output; linear interpolation, zero beyond r_cut), read as a
gather; the VJP uses the segment slope, so it is the exact derivative of the forward's interpolant.

Open frame: lattice indices outside [0, L) are masked (w_s = 0, no contribution), the exact equivalent of the pure-JAX wrap (a wrapped
pair is ~L dx apart and reads Delta_F = 0). Momentum: the offset set is symmetric, so sum_i dA_i = 0 to float32 summation order.

The explicit VJP (design sec 4), with J = d phi / d d for phi(d) = (f / r) d:
    g_x,k = w_k sum_s w_{k+s} [ (f / r) e + ((f' r - f) / r^3) d (d . e) ],  e = gbar_k - gbar_{k+s}
    g_w,k = -sum_s w_{k+s} (f / r) (d . e)
(both from the symmetry of the offset set and phi odd / J even). `make_stencil` returns a custom_vjp function of (xg (L, L, L, 3),
wg (L, L, L)) -> dA (L, L, L, 3); the window's own dependence on x is the caller's (the harness differentiates its deposit / gather).
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt

from .pp import NUMERICAL_FLOOR

BLOCK = (2, 8, 64)      # tile: best of the 2026-11-02 sweep (pp_pallas_block_sweep.py, L = 560): 0.30 s at w = 3 vs 0.39 for (4, 8, 32) / 4 warps
_NUM_WARPS = 8          # pp_pallas_block_sweep.py reads / patches this


def uniform_table(r_ext, dF_ext, r_cut, n_tab=512):
    """Delta_F resampled on r_k = k dr, k = 0..n_tab - 1, dr = r_cut / (n_tab - 1), plus two zero pads (index n_tab, n_tab + 1), so
    an index clamped to n_tab - 1 and its +1 neighbour read 0 beyond r_cut."""
    dr = float(r_cut) / (n_tab - 1)
    r = onp.arange(n_tab) * dr
    tab = onp.interp(r, onp.asarray(r_ext, float), onp.asarray(dF_ext, float))
    tab[-1] = 0.0
    return onp.concatenate([tab, [0.0, 0.0]]).astype(onp.float32), dr


def _grid(L, b):
    return tuple(-(-L // v) for v in b)


def tile_flags(w, b, halo):
    """(g0, g1, g2) bool: does the tile's own region hold any w > 0? A tile with no active particle of its own receives no force
    (dA_i carries w_i), so it can be skipped outright; neighbours' activity does not matter for the OUTPUT of this tile."""
    L = int(w.shape[0]); g = _grid(L, b)
    pad = [(0, g[a] * b[a] - L) for a in range(3)]
    wp = jnp.pad(w > 0, pad)
    return wp.reshape(g[0], b[0], g[1], b[1], g[2], b[2]).any(axis=(1, 3, 5))


def _fwd_call(x3, w, offs, tab, L, n_off, inv_dr, n_tab, fl2, b, flags=None):
    """x3 (3, L, L, L), w (L, L, L), offs (n_off, 3) int32, tab (n_tab + 2,) -> dA (3, L, L, L). flags (grid) bool: skip tiles."""
    Lf = int(L)
    g = _grid(L, b)

    def kernel(*refs):
        if flags is None:
            x_ref, w_ref, off_ref, tab_ref, o_ref = refs
        else:
            x_ref, w_ref, off_ref, tab_ref, f_ref, o_ref = refs
        i = [pl.program_id(a) * b[a] for a in range(3)]
        r_ = [i[a] + jnp.arange(b[a]) for a in range(3)]
        m0 = (r_[0][:, None, None] < Lf) & (r_[1][None, :, None] < Lf) & (r_[2][None, None, :] < Lf)
        own = tuple(pl.ds(i[a], b[a]) for a in range(3))
        if flags is not None:
            active = f_ref[pl.program_id(0), pl.program_id(1), pl.program_id(2)]

            @pl.when(jnp.logical_not(active))
            def _():
                for c in range(3):
                    plt.store(o_ref.at[(c,) + own], jnp.zeros(b, jnp.float32), mask=m0)

        def work():
            _work(x_ref, w_ref, off_ref, tab_ref, o_ref, i, r_, m0, own)
        if flags is not None:
            pl.when(active)(work)
        else:
            work()

    def _work(x_ref, w_ref, off_ref, tab_ref, o_ref, i, r_, m0, own):
        wc = plt.load(w_ref.at[own], mask=m0, other=0.0)
        xc = [plt.load(x_ref.at[(c,) + own], mask=m0, other=0.0) for c in range(3)]

        def body(k, acc):
            s = [off_ref[k, a] for a in range(3)]
            rs = [r_[a] + s[a] for a in range(3)]
            ms = m0 & (rs[0][:, None, None] >= 0) & (rs[0][:, None, None] < Lf) & (rs[1][None, :, None] >= 0) & (rs[1][None, :, None] < Lf) \
                & (rs[2][None, None, :] >= 0) & (rs[2][None, None, :] < Lf)
            sl = tuple(pl.ds(i[a] + s[a], b[a]) for a in range(3))
            ws = plt.load(w_ref.at[sl], mask=ms, other=0.0)
            d = [plt.load(x_ref.at[(c,) + sl], mask=ms, other=0.0) - xc[c] for c in range(3)]
            r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + fl2
            r = jnp.sqrt(r2)
            u = r * inv_dr
            i0 = jnp.minimum(u.astype(jnp.int32), n_tab - 1)
            t = u - i0.astype(jnp.float32)
            f0 = plt.load(tab_ref.at[i0])
            f1 = plt.load(tab_ref.at[i0 + 1])
            f = f0 + t * (f1 - f0)
            coef = jnp.where(ms, wc * ws * f / r, 0.0)
            return [acc[c] - coef * d[c] for c in range(3)]
        acc = jax.lax.fori_loop(0, n_off, body, [jnp.zeros(b, jnp.float32) for _ in range(3)])
        for c in range(3):
            plt.store(o_ref.at[(c,) + own], acc[c], mask=m0)

    ins = (x3, w, offs, tab) if flags is None else (x3, w, offs, tab, flags)
    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((3, L, L, L), jnp.float32), grid=g,
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * len(ins), out_specs=pl.BlockSpec(memory_space=pl.ANY),
                          backend="triton", compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1))(*ins)


def _vjp_call(x3, w, g3, offs, tab, L, n_off, inv_dr, n_tab, fl2, b):
    """-> (g_x (3, L, L, L), g_w (L, L, L)) for the cotangent g3 of dA; the table slope is the derivative of the interpolant."""
    Lf = int(L)
    dr = 1.0 / inv_dr

    def kernel(x_ref, w_ref, g_ref, off_ref, tab_ref, ox_ref, ow_ref):
        i = [pl.program_id(a) * b[a] for a in range(3)]
        r_ = [i[a] + jnp.arange(b[a]) for a in range(3)]
        m0 = (r_[0][:, None, None] < Lf) & (r_[1][None, :, None] < Lf) & (r_[2][None, None, :] < Lf)
        own = tuple(pl.ds(i[a], b[a]) for a in range(3))
        wc = plt.load(w_ref.at[own], mask=m0, other=0.0)
        xc = [plt.load(x_ref.at[(c,) + own], mask=m0, other=0.0) for c in range(3)]
        gc = [plt.load(g_ref.at[(c,) + own], mask=m0, other=0.0) for c in range(3)]

        def body(k, acc):
            s = [off_ref[k, a] for a in range(3)]
            rs = [r_[a] + s[a] for a in range(3)]
            ms = m0 & (rs[0][:, None, None] >= 0) & (rs[0][:, None, None] < Lf) & (rs[1][None, :, None] >= 0) & (rs[1][None, :, None] < Lf) \
                & (rs[2][None, None, :] >= 0) & (rs[2][None, None, :] < Lf)
            sl = tuple(pl.ds(i[a] + s[a], b[a]) for a in range(3))
            ws = plt.load(w_ref.at[sl], mask=ms, other=0.0)
            d = [plt.load(x_ref.at[(c,) + sl], mask=ms, other=0.0) - xc[c] for c in range(3)]
            e = [gc[c] - plt.load(g_ref.at[(c,) + sl], mask=ms, other=0.0) for c in range(3)]
            r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + fl2
            r = jnp.sqrt(r2)
            u = r * inv_dr
            i0 = jnp.minimum(u.astype(jnp.int32), n_tab - 1)
            t = u - i0.astype(jnp.float32)
            f0 = plt.load(tab_ref.at[i0])
            f1 = plt.load(tab_ref.at[i0 + 1])
            f = f0 + t * (f1 - f0)
            fp = (f1 - f0) * inv_dr
            de = d[0] * e[0] + d[1] * e[1] + d[2] * e[2]
            fr = f / r
            ca = jnp.where(ms, wc * ws * fr, 0.0)
            cb = jnp.where(ms, wc * ws * (fp - fr) / r2, 0.0)          # (f' r - f) / r^3
            gx = [acc[c] + ca * e[c] + cb * d[c] * de for c in range(3)]
            gw = acc[3] - jnp.where(ms, ws * fr * de, 0.0)
            return gx + [gw]
        acc = jax.lax.fori_loop(0, n_off, body, [jnp.zeros(b, jnp.float32) for _ in range(4)])
        for c in range(3):
            plt.store(ox_ref.at[(c,) + own], acc[c], mask=m0)
        plt.store(ow_ref.at[own], acc[3], mask=m0)

    return pl.pallas_call(kernel, out_shape=(jax.ShapeDtypeStruct((3, L, L, L), jnp.float32), jax.ShapeDtypeStruct((L, L, L), jnp.float32)),
                          grid=_grid(L, b), in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 5,
                          out_specs=(pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)),
                          backend="triton", compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1))(x3, w, g3, offs, tab)


def make_stencil(offsets, r_ext, dF_ext, r_cut, n_tab=512, floor=NUMERICAL_FLOOR, block=BLOCK, sparse=False):
    """-> f(xg (L, L, L, 3) float32, wg (L, L, L) float32) -> dA (L, L, L, 3), with the explicit VJP wrt (xg, wg).
    sparse=True: tiles with no active particle (w > 0) of their own are skipped in the forward (their output is exactly 0 anyway);
    the VJP kernel is unchanged (its outputs on inactive sites are not zero: g_w carries the neighbours')."""
    offs = jnp.asarray(onp.asarray(offsets, onp.int32))
    assert offs.shape[1] == 3
    n_off = int(offs.shape[0])
    tab_np, dr = uniform_table(r_ext, dF_ext, r_cut, n_tab)
    tab = jnp.asarray(tab_np)
    inv_dr, fl2, b = float(1.0 / dr), float(floor * floor), tuple(int(v) for v in block)

    def fwd3(x3, w):
        L = int(x3.shape[1])
        fl = tile_flags(w, b, max(int(abs(v)) for v in onp.asarray(offsets).ravel())) if sparse else None
        return _fwd_call(x3, w, offs, tab, L, n_off, inv_dr, n_tab, fl2, b, flags=fl)

    def vjp3(x3, w, g3):
        L = int(x3.shape[1])
        return _vjp_call(x3, w, g3, offs, tab, L, n_off, inv_dr, n_tab, fl2, b)

    @jax.custom_vjp
    def f(xg, wg):
        x3 = jnp.moveaxis(xg.astype(jnp.float32), -1, 0)
        return jnp.moveaxis(fwd3(x3, wg.astype(jnp.float32)), 0, -1).astype(xg.dtype)

    def f_fwd(xg, wg):
        return f(xg, wg), (xg, wg)

    def f_bwd(res, gbar):
        xg, wg = res
        x3 = jnp.moveaxis(xg.astype(jnp.float32), -1, 0)
        g3 = jnp.moveaxis(gbar.astype(jnp.float32), -1, 0)
        gx3, gw = vjp3(x3, wg.astype(jnp.float32), g3)
        return jnp.moveaxis(gx3, 0, -1).astype(xg.dtype), gw.astype(wg.dtype)

    f.defvjp(f_fwd, f_bwd)
    f.table, f.dr, f.n_off, f.block = tab_np, dr, n_off, b
    return f
