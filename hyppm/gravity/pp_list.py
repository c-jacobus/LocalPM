"""Eulerian cell-list pair correction (P3M-in-halos, documentation/P3M_HALO_CORRECTION_DESIGN.md sec 2.1 "Neighbour set S(i)"):
ALL pairs within r_cut, not only the Lagrangian stencil's (which captures 54% / 69% of the |Delta_F|-weighted pairs at w = 3 / 4,
sec 10.2). Pallas kernel on the Triton backend (A100), 2026-11-02.

    dA_i = -w_i sum_{j : |x_j - x_i| < r_cut} w_j (f(r_ij) / r_ij) (x_j - x_i)           f = Delta_F (tapered uniform table, pp_pallas)

Build (per BullFrog step, outside the kernel): cell id of every particle on a cubic grid of spacing `cell` (>= r_cut, plus a skin so the
list can be reused through the sub-cycle), inactive particles (w = 0) keyed to the end, one argsort, cell starts by searchsorted.
Kernel: one program per cell; its own particles in tiles of TI, each of the 27 neighbour cells' particles in tiles of TJ (dynamic trip
counts), the (TI, TJ) pair tile in registers, the table as a gather; the self pair has d = 0 and contributes exactly 0. Every pair is
visited from both sides with antisymmetric terms, so sum_i dA_i = 0 to float32 summation order. Positions outside the frame are clamped
to the edge cells (open frame: no minimum image). Differentiable: the forward is a custom_vjp whose backward is the same pair loop with
the cotangent (design sec 4), plus jnp.take / scatter for the permutation (piecewise constant in x: no gradient through the sort).
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt

from .pp import NUMERICAL_FLOOR
from .pp_pallas import uniform_table

TI, TJ = 32, 32
_NUM_WARPS = 4
NB = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]


def build(x, w, box, cell):
    """x (N, 3) chunk-frame positions, w (N,), box = frame side, cell = spacing -> dict(perm, xs (3, N), ws (N,), start (nc^3 + 1,), nc)."""
    nc = int(onp.ceil(box / cell))
    ci = jnp.clip(jnp.floor(x / cell).astype(jnp.int32), 0, nc - 1)
    cid = (ci[:, 0] * nc + ci[:, 1]) * nc + ci[:, 2]
    key = jnp.where(w > 0, cid, nc ** 3)                           # inactive particles sort last and get no program
    perm = jnp.argsort(key)
    ks = key[perm]
    start = jnp.searchsorted(ks, jnp.arange(nc ** 3 + 1, dtype=jnp.int32), side="left").astype(jnp.int32)
    return dict(perm=perm, xs=jnp.moveaxis(x[perm].astype(jnp.float32), -1, 0), ws=w[perm].astype(jnp.float32), start=start, nc=nc)


def _fwd_call(xs, ws, start, tab, nc, inv_dr, n_tab, fl2):
    N = int(xs.shape[1]); n_tab_i = int(n_tab)

    def kernel(x_ref, w_ref, st_ref, tab_ref, o_ref):
        c = pl.program_id(0)
        ck = c % nc; cj = (c // nc) % nc; ci = c // (nc * nc)
        s0 = st_ref[c]; s1 = st_ref[c + 1]
        n_ti = (s1 - s0 + TI - 1) // TI

        @pl.when(s1 > s0)
        def _():
            def own_tile(it, carry):
                i0 = s0 + it * TI
                ri = i0 + jnp.arange(TI)
                mi = ri < s1
                wi = plt.load(w_ref.at[pl.ds(i0, TI)], mask=mi, other=0.0)
                xi = [plt.load(x_ref.at[cc, pl.ds(i0, TI)], mask=mi, other=0.0) for cc in range(3)]
                acc = [jnp.zeros((TI,), jnp.float32) for _ in range(3)]
                for (da, db, dc) in NB:
                    ni, nj, nk = ci + da, cj + db, ck + dc
                    ok = (ni >= 0) & (ni < nc) & (nj >= 0) & (nj < nc) & (nk >= 0) & (nk < nc)
                    nb = (jnp.clip(ni, 0, nc - 1) * nc + jnp.clip(nj, 0, nc - 1)) * nc + jnp.clip(nk, 0, nc - 1)
                    t0 = st_ref[nb]; t1 = jnp.where(ok, st_ref[nb + 1], t0)
                    n_tj = (t1 - t0 + TJ - 1) // TJ

                    def nb_tile(jt, acc):
                        j0 = t0 + jt * TJ
                        rj = j0 + jnp.arange(TJ)
                        mj = rj < t1
                        wj = plt.load(w_ref.at[pl.ds(j0, TJ)], mask=mj, other=0.0)
                        xj = [plt.load(x_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
                        d = [xj[cc][None, :] - xi[cc][:, None] for cc in range(3)]
                        r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + fl2
                        r = jnp.sqrt(r2)
                        u = r * inv_dr
                        k0 = jnp.minimum(u.astype(jnp.int32), n_tab_i - 1)
                        t = u - k0.astype(jnp.float32)
                        f0 = plt.load(tab_ref.at[k0]); f1 = plt.load(tab_ref.at[k0 + 1])
                        f = f0 + t * (f1 - f0)
                        coef = jnp.where(mj[None, :], (wi[:, None] * wj[None, :]) * f / r, 0.0)
                        return [acc[cc] - jnp.sum(coef * d[cc], axis=1) for cc in range(3)]
                    acc = jax.lax.fori_loop(0, n_tj, nb_tile, acc)
                for cc in range(3):
                    plt.store(o_ref.at[cc, pl.ds(i0, TI)], acc[cc], mask=mi)
                return carry
            jax.lax.fori_loop(0, n_ti, own_tile, 0)

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((3, N), jnp.float32), grid=(nc ** 3,),
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 4, out_specs=pl.BlockSpec(memory_space=pl.ANY),
                          backend="triton", compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1))(xs, ws, start, tab)


def _vjp_call(xs, ws, gs, start, tab, nc, inv_dr, n_tab, fl2):
    """-> (g_x (3, N), g_w (N,)) in sorted order for the cotangent gs (3, N): the same pair loop (design sec 4)."""
    N = int(xs.shape[1]); n_tab_i = int(n_tab)

    def kernel(x_ref, w_ref, g_ref, st_ref, tab_ref, ox_ref, ow_ref):
        c = pl.program_id(0)
        ck = c % nc; cj = (c // nc) % nc; ci = c // (nc * nc)
        s0 = st_ref[c]; s1 = st_ref[c + 1]
        n_ti = (s1 - s0 + TI - 1) // TI

        @pl.when(s1 > s0)
        def _():
            def own_tile(it, carry):
                i0 = s0 + it * TI
                ri = i0 + jnp.arange(TI)
                mi = ri < s1
                wi = plt.load(w_ref.at[pl.ds(i0, TI)], mask=mi, other=0.0)
                xi = [plt.load(x_ref.at[cc, pl.ds(i0, TI)], mask=mi, other=0.0) for cc in range(3)]
                gi = [plt.load(g_ref.at[cc, pl.ds(i0, TI)], mask=mi, other=0.0) for cc in range(3)]
                acc = [jnp.zeros((TI,), jnp.float32) for _ in range(4)]
                for (da, db, dc) in NB:
                    ni, nj, nk = ci + da, cj + db, ck + dc
                    ok = (ni >= 0) & (ni < nc) & (nj >= 0) & (nj < nc) & (nk >= 0) & (nk < nc)
                    nb = (jnp.clip(ni, 0, nc - 1) * nc + jnp.clip(nj, 0, nc - 1)) * nc + jnp.clip(nk, 0, nc - 1)
                    t0 = st_ref[nb]; t1 = jnp.where(ok, st_ref[nb + 1], t0)
                    n_tj = (t1 - t0 + TJ - 1) // TJ

                    def nb_tile(jt, acc):
                        j0 = t0 + jt * TJ
                        rj = j0 + jnp.arange(TJ)
                        mj = rj < t1
                        wj = plt.load(w_ref.at[pl.ds(j0, TJ)], mask=mj, other=0.0)
                        xj = [plt.load(x_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
                        gj = [plt.load(g_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
                        d = [xj[cc][None, :] - xi[cc][:, None] for cc in range(3)]
                        e = [gi[cc][:, None] - gj[cc][None, :] for cc in range(3)]
                        r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + fl2
                        r = jnp.sqrt(r2)
                        u = r * inv_dr
                        k0 = jnp.minimum(u.astype(jnp.int32), n_tab_i - 1)
                        t = u - k0.astype(jnp.float32)
                        f0 = plt.load(tab_ref.at[k0]); f1 = plt.load(tab_ref.at[k0 + 1])
                        f = f0 + t * (f1 - f0)
                        fp = (f1 - f0) * inv_dr
                        de = d[0] * e[0] + d[1] * e[1] + d[2] * e[2]
                        fr = f / r
                        ww = wi[:, None] * wj[None, :]
                        ca = jnp.where(mj[None, :], ww * fr, 0.0)
                        cb = jnp.where(mj[None, :], ww * (fp - fr) / r2, 0.0)
                        gx = [acc[cc] + jnp.sum(ca * e[cc] + cb * d[cc] * de, axis=1) for cc in range(3)]
                        gw = acc[3] - jnp.sum(jnp.where(mj[None, :], wj[None, :] * fr * de, 0.0), axis=1)
                        return gx + [gw]
                    acc = jax.lax.fori_loop(0, n_tj, nb_tile, acc)
                for cc in range(3):
                    plt.store(ox_ref.at[cc, pl.ds(i0, TI)], acc[cc], mask=mi)
                plt.store(ow_ref.at[pl.ds(i0, TI)], acc[3], mask=mi)
                return carry
            jax.lax.fori_loop(0, n_ti, own_tile, 0)

    return pl.pallas_call(kernel, out_shape=(jax.ShapeDtypeStruct((3, N), jnp.float32), jax.ShapeDtypeStruct((N,), jnp.float32)),
                          grid=(nc ** 3,), in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 5,
                          out_specs=(pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)),
                          backend="triton", compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1))(xs, ws, gs, start, tab)


def make_list_force(r_ext, dF_ext, r_cut, box, cell=None, n_tab=512, floor=NUMERICAL_FLOOR):
    """-> f(x (N, 3), w (N,)) -> dA (N, 3) over ALL pairs within r_cut (custom_vjp wrt x and w; the list is rebuilt per call).
    `cell` defaults to r_cut (no skin: the list is exact for the positions it is built from)."""
    tab_np, dr = uniform_table(r_ext, dF_ext, r_cut, n_tab)
    tab = jnp.asarray(tab_np)
    cell = float(r_cut if cell is None else cell)
    assert cell >= r_cut - 1e-9, (cell, r_cut)
    inv_dr, fl2 = float(1.0 / dr), float(floor * floor)

    def _forward(x, w):
        P = build(x, w, box, cell)
        o = _fwd_call(P["xs"], P["ws"], P["start"], tab, P["nc"], inv_dr, n_tab, fl2)
        # the inactive tail (w = 0, no program) of a pallas_call output is UNINITIALISED memory: zero it explicitly (gate caught this)
        o = jnp.where(P["ws"][None, :] > 0, o, 0.0)
        out = jnp.zeros((x.shape[0], 3), jnp.float32).at[P["perm"]].set(jnp.moveaxis(o, 0, -1))
        return out, P

    @jax.custom_vjp
    def f(x, w):
        return _forward(x, w)[0].astype(x.dtype)

    def f_fwd(x, w):
        out, P = _forward(x, w)
        return out.astype(x.dtype), (x, w, P)

    def f_bwd(res, gbar):
        x, w, P = res
        gs = jnp.moveaxis(gbar.astype(jnp.float32)[P["perm"]], -1, 0)
        gx, gw = _vjp_call(P["xs"], P["ws"], gs, P["start"], tab, P["nc"], inv_dr, n_tab, fl2)
        act = P["ws"] > 0
        # inactive particles: g_x is exactly 0 (every term carries w_k = 0); g_w is NOT (the forward is linear in w_k) but it multiplies
        # dw/d(state) = 0 wherever the window is a clipped smoothstep, so it is returned as 0 -- exact for the windows in use, and
        # it is what keeps the inactive particles out of every program (gate_pp_list.py compares on the active set)
        gx = jnp.where(act[None, :], gx, 0.0); gw = jnp.where(act, gw, 0.0)
        gx_full = jnp.zeros((x.shape[0], 3), jnp.float32).at[P["perm"]].set(jnp.moveaxis(gx, 0, -1))
        gw_full = jnp.zeros((x.shape[0],), jnp.float32).at[P["perm"]].set(gw)
        return gx_full.astype(x.dtype), gw_full.astype(w.dtype)

    f.defvjp(f_fwd, f_bwd)
    f.table, f.dr, f.cell = tab_np, dr, cell
    return f
