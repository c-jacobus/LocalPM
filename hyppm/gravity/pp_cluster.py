"""Pair correction over ALL pairs within r_cut, the faster kernel (2026-11-19; P3M_HALO_CORRECTION_DESIGN.md sec 11.6 item 1,
sec 12 for the measurements). Same physics and interface as `pp_list.make_list_force`:

    dA_i = -w_i sum_{j : |x_j - x_i| < r_cut} w_j (f(r_ij) / r_ij) (x_j - x_i)           f = Delta_F (tapered uniform table, pp_pallas)

Why pp_list was slow (sec 11.5): one program per cell of side r_cut, its particles in tiles of 32 that are mostly masked in half-empty
cells, against each of the 27 neighbour cells' particles -- a search volume 6.4x the r_cut sphere, and many idle lanes. Here:

* i-side: the ACTIVE particles (w > 0) sorted in Morton order of cells of side r_cut / 2, cut into consecutive tiles of TI -- every
  tile is full (except the last) and spatially compact. One program per tile.
* j-side: the active particles sorted by COLUMN (ix, iy on a grid of side s = r_cut / CS) and, within a column, by z. A program loops
  over the columns within r_cut of its tile's bounding box (in x-y, corner columns culled by distance) and finds the z range
  [z_min - r_cut, z_max + r_cut] of each column by binary search: one contiguous run per column, read in tiles of TJ. The z extent is
  exact (no cell granularity), the x-y extent is rounded to s.
* the pair arithmetic, the table, the floor, the antisymmetry (every pair visited from both sides, sum_i dA_i = 0 to float32 order) and
  the custom VJP (the same loop with the cotangent; no gradient through the sorts, piecewise constant in x) are pp_list's.
Inactive particles (w = 0) are in neither list: their outputs and gradients are exactly 0, as in pp_list.
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt

from .pp import NUMERICAL_FLOOR
from .pp_pallas import uniform_table

TI, TJ = 32, 64
CS = 2                       # column side = r_cut / CS
_NUM_WARPS = 4
_NBS = 26                    # binary-search iterations (columns up to 2^26 particles)


def _morton3(i, j, k):
    def spread(v):
        v = v.astype(jnp.uint32) & 0x3FF
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        v = (v | (v << 2)) & 0x09249249
        return v
    return spread(i) | (spread(j) << 1) | (spread(k) << 2)


def build(x, w, box, r_cut, cs=CS):
    """-> dict: i-order (Morton tiles) and j-order (columns, z-sorted) copies of the active particles, column starts, counts."""
    N = x.shape[0]
    act = w > 0
    s = r_cut / cs
    nc = int(onp.ceil(box / s))
    assert nc <= 1024 * cs and nc ** 3 < 2 ** 31, nc
    ci = jnp.clip(jnp.floor(x / s).astype(jnp.int32), 0, nc - 1)
    # i-order: Morton order of the r_cut / 2 cells, inactive last
    hi = jnp.clip(jnp.floor(x / (0.5 * r_cut)).astype(jnp.int32), 0, 1023)
    mk = _morton3(hi[:, 0], hi[:, 1], hi[:, 2])
    perm_i = jnp.lexsort((mk, ~act))                                   # active first (False < True on ~act), then Morton
    # j-order: by 3-D cell of side s, row-major with z fastest (a column's z cells are contiguous); inactive last. Starts by
    # bincount + cumsum: a run of cells (ix, iy, iz0..iz1) is [start[c(ix, iy, iz0)], start[c(ix, iy, iz1) + 1]) -- O(1) in the kernel
    cell = jnp.where(act, (ci[:, 0] * nc + ci[:, 1]) * nc + ci[:, 2], nc ** 3)
    perm_j = jnp.argsort(cell)
    cnt = jnp.bincount(cell, length=nc ** 3 + 1)[: nc ** 3]
    colstart = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(cnt).astype(jnp.int32)])
    n_act = jnp.sum(act).astype(jnp.int32)
    xf = x.astype(jnp.float32); wf = w.astype(jnp.float32)
    return dict(perm_i=perm_i, perm_j=perm_j, nc=nc, s=float(s), colstart=colstart, n_act=n_act.reshape(1),
                xi=jnp.moveaxis(xf[perm_i], -1, 0), wi=wf[perm_i], xj=jnp.moveaxis(xf[perm_j], -1, 0), zj=xf[perm_j, 2], wj=wf[perm_j])


def _loops(nc, s, rc, tile_body, x_i, mi, acc0, cs_ref, zj_ref, N):
    """the column / z-run / TJ-tile loops of one i-tile; tile_body(j0, mj, acc) -> acc."""
    lo = [jnp.min(jnp.where(mi, x_i[c], 3.0e38)) for c in range(3)]
    hi = [jnp.max(jnp.where(mi, x_i[c], -3.0e38)) for c in range(3)]
    ix0 = jnp.clip(jnp.floor((lo[0] - rc) / s).astype(jnp.int32), 0, nc - 1)
    ix1 = jnp.clip(jnp.floor((hi[0] + rc) / s).astype(jnp.int32), 0, nc - 1)
    iy0 = jnp.clip(jnp.floor((lo[1] - rc) / s).astype(jnp.int32), 0, nc - 1)
    iy1 = jnp.clip(jnp.floor((hi[1] + rc) / s).astype(jnp.int32), 0, nc - 1)
    iz0 = jnp.clip(jnp.floor((lo[2] - rc) / s).astype(jnp.int32), 0, nc - 1)
    iz1 = jnp.clip(jnp.floor((hi[2] + rc) / s).astype(jnp.int32), 0, nc - 1)
    rc2 = rc * rc

    def col_x(ix, acc):
        gx = jnp.maximum(jnp.maximum(ix.astype(jnp.float32) * s - hi[0], lo[0] - (ix + 1).astype(jnp.float32) * s), 0.0)

        def col_y(iy, acc):
            gy = jnp.maximum(jnp.maximum(iy.astype(jnp.float32) * s - hi[1], lo[1] - (iy + 1).astype(jnp.float32) * s), 0.0)
            near = gx * gx + gy * gy < rc2
            cb = (ix * nc + iy) * nc
            j0 = cs_ref[cb + iz0]
            j1 = jnp.where(near, cs_ref[cb + iz1 + 1], j0)
            n_tj = (j1 - j0 + TJ - 1) // TJ

            def tj(t, acc):
                a0 = j0 + t * TJ
                mj = (a0 + jnp.arange(TJ)) < j1
                return tile_body(a0, mj, acc)
            return jax.lax.fori_loop(0, n_tj, tj, acc)
        return jax.lax.fori_loop(iy0, iy1 + 1, col_y, acc)
    return jax.lax.fori_loop(ix0, ix1 + 1, col_x, acc0)


def _fwd_call(B, tab, inv_dr, n_tab, fl2, rc):
    N = int(B["xi"].shape[1]); n_tab_i = int(n_tab); nc, s = B["nc"], B["s"]
    n_prog = (N + TI - 1) // TI

    def kernel(xi_ref, wi_ref, xj_ref, zj_ref, wj_ref, cs_ref, na_ref, tab_ref, o_ref):
        t = pl.program_id(0)
        i0 = t * TI
        na = na_ref[0]

        @pl.when(i0 < na)
        def _():
            mi = (i0 + jnp.arange(TI)) < na
            wi = plt.load(wi_ref.at[pl.ds(i0, TI)], mask=mi, other=0.0)
            x_i = [plt.load(xi_ref.at[c, pl.ds(i0, TI)], mask=mi, other=0.0) for c in range(3)]

            def body(j0, mj, acc):
                wj = plt.load(wj_ref.at[pl.ds(j0, TJ)], mask=mj, other=0.0)
                x_j = [plt.load(xj_ref.at[c, pl.ds(j0, TJ)], mask=mj, other=0.0) for c in range(3)]
                d = [x_j[c][None, :] - x_i[c][:, None] for c in range(3)]
                r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + fl2
                r = jnp.sqrt(r2)
                u = r * inv_dr
                k0 = jnp.minimum(u.astype(jnp.int32), n_tab_i - 1)
                tt = u - k0.astype(jnp.float32)
                f0 = plt.load(tab_ref.at[k0]); f1 = plt.load(tab_ref.at[k0 + 1])
                f = f0 + tt * (f1 - f0)
                coef = jnp.where(mj[None, :], (wi[:, None] * wj[None, :]) * f / r, 0.0)
                return [acc[c] - jnp.sum(coef * d[c], axis=1) for c in range(3)]
            acc = _loops(nc, s, rc, body, x_i, mi, [jnp.zeros((TI,), jnp.float32) for _ in range(3)], cs_ref, zj_ref, N)
            for c in range(3):
                plt.store(o_ref.at[c, pl.ds(i0, TI)], acc[c], mask=mi)

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((3, N), jnp.float32), grid=(n_prog,),
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 8, out_specs=pl.BlockSpec(memory_space=pl.ANY),
                          backend="triton", compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1))(
        B["xi"], B["wi"], B["xj"], B["zj"], B["wj"], B["colstart"], B["n_act"], tab)


def _vjp_call(B, gi, gj, tab, inv_dr, n_tab, fl2, rc):
    """cotangent gi (3, N) in i-order, gj (3, N) the same in j-order -> (g_x (3, N), g_w (N,)) in i-order."""
    N = int(B["xi"].shape[1]); n_tab_i = int(n_tab); nc, s = B["nc"], B["s"]
    n_prog = (N + TI - 1) // TI

    def kernel(xi_ref, wi_ref, gi_ref, xj_ref, zj_ref, wj_ref, gj_ref, cs_ref, na_ref, tab_ref, ox_ref, ow_ref):
        t = pl.program_id(0)
        i0 = t * TI
        na = na_ref[0]

        @pl.when(i0 < na)
        def _():
            mi = (i0 + jnp.arange(TI)) < na
            wi = plt.load(wi_ref.at[pl.ds(i0, TI)], mask=mi, other=0.0)
            x_i = [plt.load(xi_ref.at[c, pl.ds(i0, TI)], mask=mi, other=0.0) for c in range(3)]
            g_i = [plt.load(gi_ref.at[c, pl.ds(i0, TI)], mask=mi, other=0.0) for c in range(3)]

            def body(j0, mj, acc):
                wj = plt.load(wj_ref.at[pl.ds(j0, TJ)], mask=mj, other=0.0)
                x_j = [plt.load(xj_ref.at[c, pl.ds(j0, TJ)], mask=mj, other=0.0) for c in range(3)]
                g_j = [plt.load(gj_ref.at[c, pl.ds(j0, TJ)], mask=mj, other=0.0) for c in range(3)]
                d = [x_j[c][None, :] - x_i[c][:, None] for c in range(3)]
                e = [g_i[c][:, None] - g_j[c][None, :] for c in range(3)]
                r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + fl2
                r = jnp.sqrt(r2)
                u = r * inv_dr
                k0 = jnp.minimum(u.astype(jnp.int32), n_tab_i - 1)
                tt = u - k0.astype(jnp.float32)
                f0 = plt.load(tab_ref.at[k0]); f1 = plt.load(tab_ref.at[k0 + 1])
                f = f0 + tt * (f1 - f0)
                fp = (f1 - f0) * inv_dr
                de = d[0] * e[0] + d[1] * e[1] + d[2] * e[2]
                fr = f / r
                ww = wi[:, None] * wj[None, :]
                ca = jnp.where(mj[None, :], ww * fr, 0.0)
                cb = jnp.where(mj[None, :], ww * (fp - fr) / r2, 0.0)
                gx = [acc[c] + jnp.sum(ca * e[c] + cb * d[c] * de, axis=1) for c in range(3)]
                gw = acc[3] - jnp.sum(jnp.where(mj[None, :], wj[None, :] * fr * de, 0.0), axis=1)
                return gx + [gw]
            acc = _loops(nc, s, rc, body, x_i, mi, [jnp.zeros((TI,), jnp.float32) for _ in range(4)], cs_ref, zj_ref, N)
            for c in range(3):
                plt.store(ox_ref.at[c, pl.ds(i0, TI)], acc[c], mask=mi)
            plt.store(ow_ref.at[pl.ds(i0, TI)], acc[3], mask=mi)

    return pl.pallas_call(kernel, out_shape=(jax.ShapeDtypeStruct((3, N), jnp.float32), jax.ShapeDtypeStruct((N,), jnp.float32)),
                          grid=(n_prog,), in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 10,
                          out_specs=(pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)),
                          backend="triton", compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1))(
        B["xi"], B["wi"], gi, B["xj"], B["zj"], B["wj"], gj, B["colstart"], B["n_act"], tab)


def make_list_force(r_ext, dF_ext, r_cut, box, cell=None, n_tab=512, floor=NUMERICAL_FLOOR, cs=CS):
    """-> f(x (N, 3), w (N,)) -> dA (N, 3) over ALL pairs within r_cut (custom_vjp wrt x and w); drop-in for pp_list.make_list_force
    (`cell` is accepted and ignored: the column side is r_cut / cs)."""
    tab_np, dr = uniform_table(r_ext, dF_ext, r_cut, n_tab)
    tab = jnp.asarray(tab_np)
    rc = float(r_cut)
    inv_dr, fl2 = float(1.0 / dr), float(floor * floor)

    def scatter_i(o, B, n):                                            # i-order (3, N) -> original order (N, 3), inactive rows 0
        act = B["wi"] > 0
        o = jnp.where(act[None, :], o, 0.0)                            # unwritten tail of a pallas output is uninitialised: zero it
        return jnp.zeros((n, 3), jnp.float32).at[B["perm_i"]].set(jnp.moveaxis(o, 0, -1))

    def _forward(x, w):
        B = build(x, w, box, rc, cs)
        o = _fwd_call(B, tab, inv_dr, n_tab, fl2, rc)
        return scatter_i(o, B, x.shape[0]), B

    @jax.custom_vjp
    def f(x, w):
        return _forward(x, w)[0].astype(x.dtype)

    def f_fwd(x, w):
        out, B = _forward(x, w)
        return out.astype(x.dtype), (x, w, B)

    def f_bwd(res, gbar):
        x, w, B = res
        g32 = gbar.astype(jnp.float32)
        gi = jnp.moveaxis(g32[B["perm_i"]], -1, 0)
        gj = jnp.moveaxis(g32[B["perm_j"]], -1, 0)
        gx, gw = _vjp_call(B, gi, gj, tab, inv_dr, n_tab, fl2, rc)
        act = B["wi"] > 0
        gx = jnp.where(act[None, :], gx, 0.0); gw = jnp.where(act, gw, 0.0)
        gx_full = jnp.zeros((x.shape[0], 3), jnp.float32).at[B["perm_i"]].set(jnp.moveaxis(gx, 0, -1))
        gw_full = jnp.zeros((x.shape[0],), jnp.float32).at[B["perm_i"]].set(gw)
        return gx_full.astype(x.dtype), gw_full.astype(w.dtype)

    f.defvjp(f_fwd, f_bwd)
    f.table, f.dr, f.cell = tab_np, dr, rc / cs
    return f
