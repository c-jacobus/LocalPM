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

# 2026-11-19 (P3M_HALO_CORRECTION_DESIGN.md sec 12): (16, 16) tiles, 4 warps = 0.76 s per forward on the fid512 z = 0 state, against
# 2.22 s for the (32, 32) / 4-warp original -- same pairs, same arithmetic (tile / warp sweep: 32x32/8 warps 1.01, 16x8/2 0.81,
# 8x8/2 0.86, 64x64 >= 2.7 s). The table gather is not the bottleneck (an arithmetic f(r) in its place was 20% slower).
# 2026-11-20 (sec 13.5): with ALL pairs on (the pp16 option) most programs are field cells of ~8 particles, and (8, 4) tiles / 1 warp are
# fastest: forward 1.205 -> 0.795 s, VJP 1.857 -> 1.295 s on the pp16 fid512 z = 0 state (134M particles, r_cut 2 dx); same pairs (2.5e-7 =
# summation order). Sweep (forward): 16x8/2 0.93, 8x8/1 0.82, 16x4/1 0.81, 4x8/1 0.91, 4x4/1 1.48, 32x16/4 1.72, 64x16/4 3.14. The windowed
# runs of sec 12 preferred (16, 16) / 4.
TI, TJ = 8, 4
_NUM_WARPS = 1


def neighbours(cell, r_cut):
    """the cell offsets whose cells can hold a partner within r_cut: |offset| <= ceil(r_cut / cell) per axis, culled by the
    minimum distance between the two cells' boxes"""
    nn = int(onp.ceil(r_cut / cell - 1e-9))
    out = []
    for a in range(-nn, nn + 1):
        for b in range(-nn, nn + 1):
            for c in range(-nn, nn + 1):
                gap = [max(abs(v) - 1, 0) * cell for v in (a, b, c)]
                if sum(g * g for g in gap) < r_cut * r_cut:
                    out.append((a, b, c))
    return out


NB = neighbours(1.0, 1.0)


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


def _fwd_call(xs, ws, start, tab, nc, inv_dr, n_tab, fl2, NB=NB, ROWS=0):
    N = int(xs.shape[1]); n_tab_i = int(n_tab)

    nbo = jnp.asarray(onp.asarray(NB, onp.int32).reshape(-1))
    n_nb = len(NB)

    def kernel(x_ref, w_ref, st_ref, tab_ref, nb_ref, o_ref):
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
                def nb_loop(q, acc):
                    da = nb_ref[3 * q]; db = nb_ref[3 * q + 1]; dc = nb_ref[3 * q + 2]
                    ni, nj, nk = ci + da, cj + db, ck + dc
                    if ROWS:
                        # one contiguous run of z-cells ck - R .. ck + R in the (ni, nj) row (lexicographic cell order), dc unused
                        okr = (ni >= 0) & (ni < nc) & (nj >= 0) & (nj < nc)
                        row = (jnp.clip(ni, 0, nc - 1) * nc + jnp.clip(nj, 0, nc - 1)) * nc
                        t0 = st_ref[row + jnp.maximum(ck - ROWS, 0)]
                        t1 = jnp.where(okr, st_ref[row + jnp.minimum(ck + ROWS, nc - 1) + 1], t0)
                    else:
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
                    return jax.lax.fori_loop(0, n_tj, nb_tile, acc)
                acc = jax.lax.fori_loop(0, n_nb, nb_loop, acc)
                for cc in range(3):
                    plt.store(o_ref.at[cc, pl.ds(i0, TI)], acc[cc], mask=mi)
                return carry
            jax.lax.fori_loop(0, n_ti, own_tile, 0)

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((3, N), jnp.float32), grid=(nc ** 3,),
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 5, out_specs=pl.BlockSpec(memory_space=pl.ANY),
                          backend="triton", compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1))(xs, ws, start, tab, nbo)


def _vjp_call(xs, ws, gs, start, tab, nc, inv_dr, n_tab, fl2, NB=NB, ROWS=0):
    """-> (g_x (3, N), g_w (N,)) in sorted order for the cotangent gs (3, N): the same pair loop (design sec 4)."""
    N = int(xs.shape[1]); n_tab_i = int(n_tab)

    nbo = jnp.asarray(onp.asarray(NB, onp.int32).reshape(-1))
    n_nb = len(NB)

    def kernel(x_ref, w_ref, g_ref, st_ref, tab_ref, nb_ref, ox_ref, ow_ref):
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
                def nb_loop(q, acc):
                    da = nb_ref[3 * q]; db = nb_ref[3 * q + 1]; dc = nb_ref[3 * q + 2]
                    ni, nj, nk = ci + da, cj + db, ck + dc
                    if ROWS:
                        # one contiguous run of z-cells ck - R .. ck + R in the (ni, nj) row (lexicographic cell order), dc unused
                        okr = (ni >= 0) & (ni < nc) & (nj >= 0) & (nj < nc)
                        row = (jnp.clip(ni, 0, nc - 1) * nc + jnp.clip(nj, 0, nc - 1)) * nc
                        t0 = st_ref[row + jnp.maximum(ck - ROWS, 0)]
                        t1 = jnp.where(okr, st_ref[row + jnp.minimum(ck + ROWS, nc - 1) + 1], t0)
                    else:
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
                    return jax.lax.fori_loop(0, n_tj, nb_tile, acc)
                acc = jax.lax.fori_loop(0, n_nb, nb_loop, acc)
                for cc in range(3):
                    plt.store(ox_ref.at[cc, pl.ds(i0, TI)], acc[cc], mask=mi)
                plt.store(ow_ref.at[pl.ds(i0, TI)], acc[3], mask=mi)
                return carry
            jax.lax.fori_loop(0, n_ti, own_tile, 0)

    return pl.pallas_call(kernel, out_shape=(jax.ShapeDtypeStruct((3, N), jnp.float32), jax.ShapeDtypeStruct((N,), jnp.float32)),
                          grid=(nc ** 3,), in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 6,
                          out_specs=(pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)),
                          backend="triton", compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1))(xs, ws, gs, start, tab, nbo)


# ---------------------------------------------------------------------------------------------------------------------------------
# Half-shell kernels (2026-11-20, P3M_HALO_CORRECTION_DESIGN.md sec 13.5; user: "try the half-pair kernel, 3rd law, neighbor list
# reuse, overhead"): every pair is evaluated ONCE -- the self cell with j > i, and the 13 lexicographically positive neighbour
# offsets -- and the reaction is added to j by atomics (Newton's third law). The output is zero-initialised and every write is an
# atomic add, so the summation order is not deterministic (float32 roundoff, like XLA's scatter-add). 1 / r by rsqrt.

def half_offsets(NB):
    """(0, 0, 0) first, then the offsets of NB that are lexicographically positive (one of every +-pair)"""
    pos = [o for o in NB if o > (0, 0, 0)]
    assert len(pos) * 2 + 1 == len(NB), "neighbour set must be symmetric"
    return [(0, 0, 0)] + pos


def _pair_coef_half(xi, xj, tab_ref, inv_dr, n_tab_i, fl2):
    d = [xj[cc][None, :] - xi[cc][:, None] for cc in range(3)]
    r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + fl2
    rinv = jax.lax.rsqrt(r2)
    r = r2 * rinv
    u = r * inv_dr
    k0 = jnp.minimum(u.astype(jnp.int32), n_tab_i - 1)
    t = u - k0.astype(jnp.float32)
    f0 = plt.load(tab_ref.at[k0]); f1 = plt.load(tab_ref.at[k0 + 1])
    return d, r2, rinv, f0 + t * (f1 - f0), (f1 - f0) * inv_dr


def _half_tiles(nc, st_ref, nb_ref, n_nb, load_i, body, n_out):
    """the loop structure shared by the half forward / VJP kernels; I = load_i(i0, mi) once per own tile, body(I, j0, mj, pm, acc) -> acc
    (it adds the reaction to j itself)"""
    def kernel_loops(c):
        ck = c % nc; cj = (c // nc) % nc; ci = c // (nc * nc)
        s0 = st_ref[c]; s1 = st_ref[c + 1]
        n_ti = (s1 - s0 + TI - 1) // TI

        def own_tile(it, carry):
            i0 = s0 + it * TI
            ri = i0 + jnp.arange(TI)
            mi = ri < s1
            acc0 = [jnp.zeros((TI,), jnp.float32) for _ in range(n_out)]
            I = load_i(i0, mi)

            def nb_loop(q, acc):
                da = nb_ref[3 * q]; db = nb_ref[3 * q + 1]; dc = nb_ref[3 * q + 2]
                ni, nj, nk = ci + da, cj + db, ck + dc
                ok = (ni >= 0) & (ni < nc) & (nj >= 0) & (nj < nc) & (nk >= 0) & (nk < nc)
                nb = (jnp.clip(ni, 0, nc - 1) * nc + jnp.clip(nj, 0, nc - 1)) * nc + jnp.clip(nk, 0, nc - 1)
                self_ = q == 0
                t0 = jnp.where(self_, i0, st_ref[nb])                  # self cell: from this own tile on (TI == TJ)
                t1 = jnp.where(self_, s1, jnp.where(ok, st_ref[nb + 1], st_ref[nb]))
                n_tj = (t1 - t0 + TJ - 1) // TJ

                def nb_tile(jt, acc):
                    j0 = t0 + jt * TJ
                    rj = j0 + jnp.arange(TJ)
                    mj = rj < t1
                    pm = mj[None, :] & mi[:, None] & ((rj[None, :] > ri[:, None]) | jnp.logical_not(self_))
                    return body(I, j0, mj, pm, acc)
                return jax.lax.fori_loop(0, n_tj, nb_tile, acc)
            acc = jax.lax.fori_loop(0, n_nb, nb_loop, acc0)
            return carry, i0, mi, acc
        return s0, s1, n_ti, own_tile
    return kernel_loops


def _fwd_call_half(xs, ws, start, tab, nc, inv_dr, n_tab, fl2, NB=NB):
    N = int(xs.shape[1]); n_tab_i = int(n_tab)
    H = half_offsets(NB)
    nbo = jnp.asarray(onp.asarray(H, onp.int32).reshape(-1))
    n_nb = len(H)

    def kernel(x_ref, w_ref, st_ref, tab_ref, nb_ref, z_ref, o_ref):
        del z_ref
        c = pl.program_id(0)

        def load_i(i0, mi):
            return (plt.load(w_ref.at[pl.ds(i0, TI)], mask=mi, other=0.0),
                    [plt.load(x_ref.at[cc, pl.ds(i0, TI)], mask=mi, other=0.0) for cc in range(3)])

        def body(I, j0, mj, pm, acc):
            wi, xi = I
            wj = plt.load(w_ref.at[pl.ds(j0, TJ)], mask=mj, other=0.0)
            xj = [plt.load(x_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
            d, r2, rinv, f, _ = _pair_coef_half(xi, xj, tab_ref, inv_dr, n_tab_i, fl2)
            coef = jnp.where(pm, (wi[:, None] * wj[None, :]) * f * rinv, 0.0)
            out = []
            for cc in range(3):
                cd = coef * d[cc]
                plt.atomic_add(o_ref, (cc, pl.ds(j0, TJ)), jnp.sum(cd, axis=0), mask=mj)
                out.append(acc[cc] - jnp.sum(cd, axis=1))
            return out
        loops = _half_tiles(nc, st_ref, nb_ref, n_nb, load_i, body, 3)
        s0, s1, n_ti, own_tile = loops(c)

        @pl.when(s1 > s0)
        def _():
            def tile(it, carry):
                carry, i0, mi, acc = own_tile(it, carry)
                for cc in range(3):
                    plt.atomic_add(o_ref, (cc, pl.ds(i0, TI)), acc[cc], mask=mi)
                return carry
            jax.lax.fori_loop(0, n_ti, tile, 0)

    z = jnp.zeros((3, N), jnp.float32)
    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((3, N), jnp.float32), grid=(nc ** 3,),
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 6, out_specs=pl.BlockSpec(memory_space=pl.ANY),
                          input_output_aliases={5: 0}, backend="triton",
                          compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1))(xs, ws, start, tab, nbo, z)


def _vjp_call_half(xs, ws, gs, start, tab, nc, inv_dr, n_tab, fl2, NB=NB):
    N = int(xs.shape[1]); n_tab_i = int(n_tab)
    H = half_offsets(NB)
    nbo = jnp.asarray(onp.asarray(H, onp.int32).reshape(-1))
    n_nb = len(H)

    def kernel(x_ref, w_ref, g_ref, st_ref, tab_ref, nb_ref, zx_ref, zw_ref, ox_ref, ow_ref):
        del zx_ref, zw_ref
        c = pl.program_id(0)

        def load_i(i0, mi):
            return (plt.load(w_ref.at[pl.ds(i0, TI)], mask=mi, other=0.0),
                    [plt.load(x_ref.at[cc, pl.ds(i0, TI)], mask=mi, other=0.0) for cc in range(3)],
                    [plt.load(g_ref.at[cc, pl.ds(i0, TI)], mask=mi, other=0.0) for cc in range(3)])

        def body(I, j0, mj, pm, acc):
            wi, xi, gi = I
            wj = plt.load(w_ref.at[pl.ds(j0, TJ)], mask=mj, other=0.0)
            xj = [plt.load(x_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
            gj = [plt.load(g_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
            d, r2, rinv, f, fp = _pair_coef_half(xi, xj, tab_ref, inv_dr, n_tab_i, fl2)
            e = [gi[cc][:, None] - gj[cc][None, :] for cc in range(3)]
            de = d[0] * e[0] + d[1] * e[1] + d[2] * e[2]
            fr = f * rinv
            ww = wi[:, None] * wj[None, :]
            ca = jnp.where(pm, ww * fr, 0.0)
            cb = jnp.where(pm, ww * (fp - fr) * rinv * rinv, 0.0)
            frde = jnp.where(pm, fr * de, 0.0)
            out = []
            for cc in range(3):
                t = ca * e[cc] + cb * d[cc] * de                   # i's term; j's is its negative (d, e both flip)
                plt.atomic_add(ox_ref, (cc, pl.ds(j0, TJ)), -jnp.sum(t, axis=0), mask=mj)
                out.append(acc[cc] + jnp.sum(t, axis=1))
            plt.atomic_add(ow_ref, (pl.ds(j0, TJ),), -jnp.sum(wi[:, None] * frde, axis=0), mask=mj)
            out.append(acc[3] - jnp.sum(wj[None, :] * frde, axis=1))
            return out
        loops = _half_tiles(nc, st_ref, nb_ref, n_nb, load_i, body, 4)
        s0, s1, n_ti, own_tile = loops(c)

        @pl.when(s1 > s0)
        def _():
            def tile(it, carry):
                carry, i0, mi, acc = own_tile(it, carry)
                for cc in range(3):
                    plt.atomic_add(ox_ref, (cc, pl.ds(i0, TI)), acc[cc], mask=mi)
                plt.atomic_add(ow_ref, (pl.ds(i0, TI),), acc[3], mask=mi)
                return carry
            jax.lax.fori_loop(0, n_ti, tile, 0)

    zx = jnp.zeros((3, N), jnp.float32); zw = jnp.zeros((N,), jnp.float32)
    return pl.pallas_call(kernel, out_shape=(jax.ShapeDtypeStruct((3, N), jnp.float32), jax.ShapeDtypeStruct((N,), jnp.float32)),
                          grid=(nc ** 3,), in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 8,
                          out_specs=(pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)),
                          input_output_aliases={6: 0, 7: 1}, backend="triton",
                          compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1))(xs, ws, gs, start, tab, nbo, zx, zw)


# ---------------------------------------------------------------------------------------------------------------------------------
# Tile culling (2026-11-20, sec 13.5): particles inside each cell sorted by a Morton sub-cell key (8^3 sub-cells), so a TI-tile is spatially
# compact, and a (TI, TJ) pair tile is skipped when the two tiles' bounding boxes are farther apart than r_cut. The cell search box is 6.4x
# the r_cut sphere; the skipped tiles are exactly those with no pair inside r_cut (same pairs, same arithmetic per pair).

def _morton3(v):
    v = v & 7
    return (v & 1) | ((v & 2) << 2) | ((v & 4) << 4)


def build_sub(x, w, box, cell):
    """build() with the Morton sub-cell order inside each cell (two stable sorts: int32 keys)"""
    nc = int(onp.ceil(box / cell))
    u = jnp.clip(x / cell, 0.0, nc - 1e-4)
    ci = u.astype(jnp.int32)
    si = jnp.clip(((u - ci) * 8.0).astype(jnp.int32), 0, 7)
    sub = (_morton3(si[:, 0]) << 2) | (_morton3(si[:, 1]) << 1) | _morton3(si[:, 2])
    cid = (ci[:, 0] * nc + ci[:, 1]) * nc + ci[:, 2]
    key = jnp.where(w > 0, cid, nc ** 3)
    if (nc ** 3 + 1) * 512 < 2 ** 31:                        # (2026-11-22) one sort on the combined key (cell, Morton sub-cell): same order
        k2 = key * 512 + sub
        perm = jnp.argsort(k2, stable=True)
        ks = k2[perm] >> 9
    else:
        p1 = jnp.argsort(sub, stable=True)
        perm = p1[jnp.argsort(key[p1], stable=True)]
        ks = key[perm]
    start = jnp.searchsorted(ks, jnp.arange(nc ** 3 + 1, dtype=jnp.int32), side="left").astype(jnp.int32)
    return dict(perm=perm, xs=jnp.moveaxis(x[perm].astype(jnp.float32), -1, 0), ws=w[perm].astype(jnp.float32), start=start, nc=nc)


def _bbox(xv, m):
    big = 1e30
    return [jnp.min(jnp.where(m, xv[cc], big)) for cc in range(3)], [jnp.max(jnp.where(m, xv[cc], -big)) for cc in range(3)]


def _far(lo_i, hi_i, lo_j, hi_j, rc2):
    g2 = 0.0
    for cc in range(3):
        g = jnp.maximum(jnp.maximum(lo_j[cc] - hi_i[cc], lo_i[cc] - hi_j[cc]), 0.0)
        g2 = g2 + g * g
    return g2 >= rc2


def _fwd_call_cull(xs, ws, start, tab, nc, inv_dr, n_tab, fl2, NB=NB, rc2=0.0, ROWS=0):
    N = int(xs.shape[1]); n_tab_i = int(n_tab)
    nbo = jnp.asarray(onp.asarray(NB, onp.int32).reshape(-1))
    n_nb = len(NB)

    def kernel(x_ref, w_ref, st_ref, tab_ref, nb_ref, o_ref):
        c = pl.program_id(0)
        ck = c % nc; cj = (c // nc) % nc; ci = c // (nc * nc)
        s0 = st_ref[c]; s1 = st_ref[c + 1]
        n_ti = (s1 - s0 + TI - 1) // TI

        @pl.when(s1 > s0)
        def _():
            def own_tile(it, carry):
                i0 = s0 + it * TI
                mi = (i0 + jnp.arange(TI)) < s1
                wi = plt.load(w_ref.at[pl.ds(i0, TI)], mask=mi, other=0.0)
                xi = [plt.load(x_ref.at[cc, pl.ds(i0, TI)], mask=mi, other=0.0) for cc in range(3)]
                lo_i, hi_i = _bbox(xi, mi)
                acc = [jnp.zeros((TI,), jnp.float32) for _ in range(3)]

                def nb_loop(q, acc):
                    da = nb_ref[3 * q]; db = nb_ref[3 * q + 1]; dc = nb_ref[3 * q + 2]
                    ni, nj, nk = ci + da, cj + db, ck + dc
                    if ROWS:
                        # one contiguous run of z-cells ck - R .. ck + R in the (ni, nj) row (lexicographic cell order), dc unused
                        okr = (ni >= 0) & (ni < nc) & (nj >= 0) & (nj < nc)
                        row = (jnp.clip(ni, 0, nc - 1) * nc + jnp.clip(nj, 0, nc - 1)) * nc
                        t0 = st_ref[row + jnp.maximum(ck - ROWS, 0)]
                        t1 = jnp.where(okr, st_ref[row + jnp.minimum(ck + ROWS, nc - 1) + 1], t0)
                    else:
                        ok = (ni >= 0) & (ni < nc) & (nj >= 0) & (nj < nc) & (nk >= 0) & (nk < nc)
                        nb = (jnp.clip(ni, 0, nc - 1) * nc + jnp.clip(nj, 0, nc - 1)) * nc + jnp.clip(nk, 0, nc - 1)
                        t0 = st_ref[nb]; t1 = jnp.where(ok, st_ref[nb + 1], t0)
                    n_tj = (t1 - t0 + TJ - 1) // TJ

                    def nb_tile(jt, acc):
                        j0 = t0 + jt * TJ
                        mj = (j0 + jnp.arange(TJ)) < t1
                        xj = [plt.load(x_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
                        lo_j, hi_j = _bbox(xj, mj)

                        def compute(acc):
                            wj = plt.load(w_ref.at[pl.ds(j0, TJ)], mask=mj, other=0.0)
                            d, r2, rinv, f, _ = _pair_coef_half(xi, xj, tab_ref, inv_dr, n_tab_i, fl2)
                            coef = jnp.where(mj[None, :], (wi[:, None] * wj[None, :]) * f * rinv, 0.0)
                            return [acc[cc] - jnp.sum(coef * d[cc], axis=1) for cc in range(3)]
                        return jax.lax.cond(_far(lo_i, hi_i, lo_j, hi_j, rc2), lambda a: a, compute, acc)
                    return jax.lax.fori_loop(0, n_tj, nb_tile, acc)
                acc = jax.lax.fori_loop(0, n_nb, nb_loop, acc)
                for cc in range(3):
                    plt.store(o_ref.at[cc, pl.ds(i0, TI)], acc[cc], mask=mi)
                return carry
            jax.lax.fori_loop(0, n_ti, own_tile, 0)

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((3, N), jnp.float32), grid=(nc ** 3,),
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 5, out_specs=pl.BlockSpec(memory_space=pl.ANY),
                          backend="triton", compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1))(xs, ws, start, tab, nbo)


def _vjp_call_cull(xs, ws, gs, start, tab, nc, inv_dr, n_tab, fl2, NB=NB, rc2=0.0, ROWS=0):
    N = int(xs.shape[1]); n_tab_i = int(n_tab)
    nbo = jnp.asarray(onp.asarray(NB, onp.int32).reshape(-1))
    n_nb = len(NB)

    def kernel(x_ref, w_ref, g_ref, st_ref, tab_ref, nb_ref, ox_ref, ow_ref):
        c = pl.program_id(0)
        ck = c % nc; cj = (c // nc) % nc; ci = c // (nc * nc)
        s0 = st_ref[c]; s1 = st_ref[c + 1]
        n_ti = (s1 - s0 + TI - 1) // TI

        @pl.when(s1 > s0)
        def _():
            def own_tile(it, carry):
                i0 = s0 + it * TI
                mi = (i0 + jnp.arange(TI)) < s1
                wi = plt.load(w_ref.at[pl.ds(i0, TI)], mask=mi, other=0.0)
                xi = [plt.load(x_ref.at[cc, pl.ds(i0, TI)], mask=mi, other=0.0) for cc in range(3)]
                gi = [plt.load(g_ref.at[cc, pl.ds(i0, TI)], mask=mi, other=0.0) for cc in range(3)]
                lo_i, hi_i = _bbox(xi, mi)
                acc = [jnp.zeros((TI,), jnp.float32) for _ in range(4)]

                def nb_loop(q, acc):
                    da = nb_ref[3 * q]; db = nb_ref[3 * q + 1]; dc = nb_ref[3 * q + 2]
                    ni, nj, nk = ci + da, cj + db, ck + dc
                    if ROWS:
                        # one contiguous run of z-cells ck - R .. ck + R in the (ni, nj) row (lexicographic cell order), dc unused
                        okr = (ni >= 0) & (ni < nc) & (nj >= 0) & (nj < nc)
                        row = (jnp.clip(ni, 0, nc - 1) * nc + jnp.clip(nj, 0, nc - 1)) * nc
                        t0 = st_ref[row + jnp.maximum(ck - ROWS, 0)]
                        t1 = jnp.where(okr, st_ref[row + jnp.minimum(ck + ROWS, nc - 1) + 1], t0)
                    else:
                        ok = (ni >= 0) & (ni < nc) & (nj >= 0) & (nj < nc) & (nk >= 0) & (nk < nc)
                        nb = (jnp.clip(ni, 0, nc - 1) * nc + jnp.clip(nj, 0, nc - 1)) * nc + jnp.clip(nk, 0, nc - 1)
                        t0 = st_ref[nb]; t1 = jnp.where(ok, st_ref[nb + 1], t0)
                    n_tj = (t1 - t0 + TJ - 1) // TJ

                    def nb_tile(jt, acc):
                        j0 = t0 + jt * TJ
                        mj = (j0 + jnp.arange(TJ)) < t1
                        xj = [plt.load(x_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
                        lo_j, hi_j = _bbox(xj, mj)

                        def compute(acc):
                            wj = plt.load(w_ref.at[pl.ds(j0, TJ)], mask=mj, other=0.0)
                            gj = [plt.load(g_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
                            d, r2, rinv, f, fp = _pair_coef_half(xi, xj, tab_ref, inv_dr, n_tab_i, fl2)
                            e = [gi[cc][:, None] - gj[cc][None, :] for cc in range(3)]
                            de = d[0] * e[0] + d[1] * e[1] + d[2] * e[2]
                            fr = f * rinv
                            ww = wi[:, None] * wj[None, :]
                            ca = jnp.where(mj[None, :], ww * fr, 0.0)
                            cb = jnp.where(mj[None, :], ww * (fp - fr) * rinv * rinv, 0.0)
                            gx = [acc[cc] + jnp.sum(ca * e[cc] + cb * d[cc] * de, axis=1) for cc in range(3)]
                            gw = acc[3] - jnp.sum(jnp.where(mj[None, :], wj[None, :] * fr * de, 0.0), axis=1)
                            return gx + [gw]
                        return jax.lax.cond(_far(lo_i, hi_i, lo_j, hi_j, rc2), lambda a: a, compute, acc)
                    return jax.lax.fori_loop(0, n_tj, nb_tile, acc)
                acc = jax.lax.fori_loop(0, n_nb, nb_loop, acc)
                for cc in range(3):
                    plt.store(ox_ref.at[cc, pl.ds(i0, TI)], acc[cc], mask=mi)
                plt.store(ow_ref.at[pl.ds(i0, TI)], acc[3], mask=mi)
                return carry
            jax.lax.fori_loop(0, n_ti, own_tile, 0)

    return pl.pallas_call(kernel, out_shape=(jax.ShapeDtypeStruct((3, N), jnp.float32), jax.ShapeDtypeStruct((N,), jnp.float32)),
                          grid=(nc ** 3,), in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 6,
                          out_specs=(pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)),
                          backend="triton", compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1))(xs, ws, gs, start, tab, nbo)


# ---------------------------------------------------------------------------------------------------------------------------------
# TILE TREE (2026-11-20, user: "Consider and experiment with a TreePM-like alternative to P3M, can this be faster and still return the
# halos?"; P3M_HALO_CORRECTION_DESIGN.md sec 13.10). A one-level tree on the cell list: particles Morton-ordered inside each cell
# (build_sub), so a j-tile of TJ consecutive particles is spatially compact; for each (own tile, j tile) pair
#   gap >= r_cut                        -> skip (no pair within reach)
#   max(diag_I, diag_J) < theta * gap  -> MONOPOLE: every own particle feels the j tile's mass at its centre of mass (TI evaluations)
#   otherwise                           -> direct (TI x TJ evaluations)
# The opening criterion is symmetric in the two tiles; the monopole is not exactly momentum-conserving (as in any tree code).
# Forward only (the experiment); the VJP would follow the same branch structure.
TT_I, TT_J = 8, 16
_TT_WARPS = 1


def _fwd_call_tree(xs, ws, start, tab, nc, inv_dr, n_tab, fl2, NB=NB, rc2=0.0, ROWS=0, theta=0.5):
    N = int(xs.shape[1]); n_tab_i = int(n_tab)
    nbo = jnp.asarray(onp.asarray(NB, onp.int32).reshape(-1))
    n_nb = len(NB)
    th2 = float(theta) ** 2
    TIl, TJl = TT_I, TT_J

    def kernel(x_ref, w_ref, st_ref, tab_ref, nb_ref, o_ref):
        c = pl.program_id(0)
        ck = c % nc; cj = (c // nc) % nc; ci = c // (nc * nc)
        s0 = st_ref[c]; s1 = st_ref[c + 1]
        n_ti = (s1 - s0 + TIl - 1) // TIl

        @pl.when(s1 > s0)
        def _():
            def own_tile(it, carry):
                i0 = s0 + it * TIl
                mi = (i0 + jnp.arange(TIl)) < s1
                wi = plt.load(w_ref.at[pl.ds(i0, TIl)], mask=mi, other=0.0)
                xi = [plt.load(x_ref.at[cc, pl.ds(i0, TIl)], mask=mi, other=0.0) for cc in range(3)]
                lo_i, hi_i = _bbox(xi, mi)
                dg_i = sum((hi_i[cc] - lo_i[cc]) ** 2 for cc in range(3))
                acc = [jnp.zeros((TIl,), jnp.float32) for _ in range(3)]

                def nb_loop(q, acc):
                    da = nb_ref[3 * q]; db = nb_ref[3 * q + 1]; dc = nb_ref[3 * q + 2]
                    ni, nj, nk = ci + da, cj + db, ck + dc
                    if ROWS:
                        okr = (ni >= 0) & (ni < nc) & (nj >= 0) & (nj < nc)
                        row = (jnp.clip(ni, 0, nc - 1) * nc + jnp.clip(nj, 0, nc - 1)) * nc
                        t0 = st_ref[row + jnp.maximum(ck - ROWS, 0)]
                        t1 = jnp.where(okr, st_ref[row + jnp.minimum(ck + ROWS, nc - 1) + 1], t0)
                    else:
                        ok = (ni >= 0) & (ni < nc) & (nj >= 0) & (nj < nc) & (nk >= 0) & (nk < nc)
                        nb = (jnp.clip(ni, 0, nc - 1) * nc + jnp.clip(nj, 0, nc - 1)) * nc + jnp.clip(nk, 0, nc - 1)
                        t0 = st_ref[nb]; t1 = jnp.where(ok, st_ref[nb + 1], t0)
                    n_tj = (t1 - t0 + TJl - 1) // TJl

                    def nb_tile(jt, acc):
                        j0 = t0 + jt * TJl
                        mj = (j0 + jnp.arange(TJl)) < t1
                        xj = [plt.load(x_ref.at[cc, pl.ds(j0, TJl)], mask=mj, other=0.0) for cc in range(3)]
                        wj = plt.load(w_ref.at[pl.ds(j0, TJl)], mask=mj, other=0.0)
                        lo_j, hi_j = _bbox(xj, mj)
                        g2 = 0.0
                        for cc in range(3):
                            g = jnp.maximum(jnp.maximum(lo_j[cc] - hi_i[cc], lo_i[cc] - hi_j[cc]), 0.0)
                            g2 = g2 + g * g
                        dg_j = sum((hi_j[cc] - lo_j[cc]) ** 2 for cc in range(3))
                        Mj = jnp.sum(wj)

                        def direct(acc):
                            d, r2, rinv, f, _ = _pair_coef_half(xi, xj, tab_ref, inv_dr, n_tab_i, fl2)
                            coef = jnp.where(mj[None, :], (wi[:, None] * wj[None, :]) * f * rinv, 0.0)
                            return [acc[cc] - jnp.sum(coef * d[cc], axis=1) for cc in range(3)]

                        def mono(acc):
                            cm = [jnp.sum(wj * xj[cc]) / Mj for cc in range(3)]
                            d = [cm[cc] - xi[cc] for cc in range(3)]
                            r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + fl2
                            rinv = jax.lax.rsqrt(r2)
                            u = r2 * rinv * inv_dr
                            k0 = jnp.minimum(u.astype(jnp.int32), n_tab_i - 1)
                            t = u - k0.astype(jnp.float32)
                            f0 = plt.load(tab_ref.at[k0]); f1 = plt.load(tab_ref.at[k0 + 1])
                            coef = wi * Mj * (f0 + t * (f1 - f0)) * rinv
                            return [acc[cc] - coef * d[cc] for cc in range(3)]

                        use_mono = (jnp.maximum(dg_i, dg_j) < th2 * g2) & (Mj > 0)
                        return jax.lax.cond(g2 >= rc2, lambda a: a,
                                            lambda a: jax.lax.cond(use_mono, mono, direct, a), acc)
                    return jax.lax.fori_loop(0, n_tj, nb_tile, acc)
                acc = jax.lax.fori_loop(0, n_nb, nb_loop, acc)
                for cc in range(3):
                    plt.store(o_ref.at[cc, pl.ds(i0, TIl)], acc[cc], mask=mi)
                return carry
            jax.lax.fori_loop(0, n_ti, own_tile, 0)

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((3, N), jnp.float32), grid=(nc ** 3,),
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 5, out_specs=pl.BlockSpec(memory_space=pl.ANY),
                          backend="triton", compiler_params=plt.CompilerParams(num_warps=_TT_WARPS, num_stages=1))(xs, ws, start, tab, nbo)


def tile_summaries(P, TJ):
    """per-tile (lo xyz, hi xyz, centre of mass xyz, mass) stored at each tile's START index (tiles = TJ consecutive particles from each cell
    start, as the kernel walks them without ROWS): (10, N) float32"""
    xs, ws, st = P["xs"], P["ws"], P["start"]
    N = xs.shape[1]
    i = jnp.arange(N, dtype=jnp.int32)
    cell = jnp.searchsorted(st, i, side="right").astype(jnp.int32) - 1
    c0 = st[jnp.clip(cell, 0, st.shape[0] - 1)]
    ts = c0 + ((i - c0) // TJ) * TJ
    act = ws > 0
    big = jnp.float32(1e30)
    lo = [jax.ops.segment_min(jnp.where(act, xs[a], big), ts, num_segments=N) for a in range(3)]
    hi = [jax.ops.segment_max(jnp.where(act, xs[a], -big), ts, num_segments=N) for a in range(3)]
    M = jax.ops.segment_sum(ws, ts, num_segments=N)
    cm = [jax.ops.segment_sum(ws * xs[a], ts, num_segments=N) / jnp.where(M > 0, M, 1.0) for a in range(3)]
    return jnp.stack(lo + hi + cm + [M]).astype(jnp.float32)


def _fwd_call_tree_s(xs, ws, start, tab, sm, nc, inv_dr, n_tab, fl2, NB=NB, rc2=0.0, theta=0.5):
    """the tile tree with PRECOMPUTED tile summaries: a skipped or monopole j tile costs 10 scalar reads, no particle loads"""
    N = int(xs.shape[1]); n_tab_i = int(n_tab)
    nbo = jnp.asarray(onp.asarray(NB, onp.int32).reshape(-1))
    n_nb = len(NB)
    th2 = float(theta) ** 2
    TIl, TJl = TT_I, TT_J

    def kernel(x_ref, w_ref, st_ref, tab_ref, sm_ref, nb_ref, o_ref):
        c = pl.program_id(0)
        ck = c % nc; cj = (c // nc) % nc; ci = c // (nc * nc)
        s0 = st_ref[c]; s1 = st_ref[c + 1]
        n_ti = (s1 - s0 + TIl - 1) // TIl

        @pl.when(s1 > s0)
        def _():
            def own_tile(it, carry):
                i0 = s0 + it * TIl
                mi = (i0 + jnp.arange(TIl)) < s1
                wi = plt.load(w_ref.at[pl.ds(i0, TIl)], mask=mi, other=0.0)
                xi = [plt.load(x_ref.at[cc, pl.ds(i0, TIl)], mask=mi, other=0.0) for cc in range(3)]
                lo_i, hi_i = _bbox(xi, mi)
                dg_i = sum((hi_i[cc] - lo_i[cc]) ** 2 for cc in range(3))
                acc = [jnp.zeros((TIl,), jnp.float32) for _ in range(3)]

                def nb_loop(q, acc):
                    da = nb_ref[3 * q]; db = nb_ref[3 * q + 1]; dc = nb_ref[3 * q + 2]
                    ni, nj, nk = ci + da, cj + db, ck + dc
                    ok = (ni >= 0) & (ni < nc) & (nj >= 0) & (nj < nc) & (nk >= 0) & (nk < nc)
                    nb = (jnp.clip(ni, 0, nc - 1) * nc + jnp.clip(nj, 0, nc - 1)) * nc + jnp.clip(nk, 0, nc - 1)
                    t0 = st_ref[nb]; t1 = jnp.where(ok, st_ref[nb + 1], t0)
                    n_tj = (t1 - t0 + TJl - 1) // TJl

                    def nb_tile(jt, acc):
                        j0 = t0 + jt * TJl
                        lo_j = [sm_ref[cc, j0] for cc in range(3)]
                        hi_j = [sm_ref[3 + cc, j0] for cc in range(3)]
                        g2 = 0.0
                        for cc in range(3):
                            g = jnp.maximum(jnp.maximum(lo_j[cc] - hi_i[cc], lo_i[cc] - hi_j[cc]), 0.0)
                            g2 = g2 + g * g
                        dg_j = sum((hi_j[cc] - lo_j[cc]) ** 2 for cc in range(3))

                        def direct(acc):
                            mj = (j0 + jnp.arange(TJl)) < t1
                            xj = [plt.load(x_ref.at[cc, pl.ds(j0, TJl)], mask=mj, other=0.0) for cc in range(3)]
                            wj = plt.load(w_ref.at[pl.ds(j0, TJl)], mask=mj, other=0.0)
                            d, r2, rinv, f, _ = _pair_coef_half(xi, xj, tab_ref, inv_dr, n_tab_i, fl2)
                            coef = jnp.where(mj[None, :], (wi[:, None] * wj[None, :]) * f * rinv, 0.0)
                            return [acc[cc] - jnp.sum(coef * d[cc], axis=1) for cc in range(3)]

                        def mono(acc):
                            Mj = sm_ref[9, j0]
                            d = [sm_ref[6 + cc, j0] - xi[cc] for cc in range(3)]
                            r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + fl2
                            rinv = jax.lax.rsqrt(r2)
                            u = r2 * rinv * inv_dr
                            k0 = jnp.minimum(u.astype(jnp.int32), n_tab_i - 1)
                            t = u - k0.astype(jnp.float32)
                            f0 = plt.load(tab_ref.at[k0]); f1 = plt.load(tab_ref.at[k0 + 1])
                            coef = wi * Mj * (f0 + t * (f1 - f0)) * rinv
                            return [acc[cc] - coef * d[cc] for cc in range(3)]

                        use_mono = jnp.maximum(dg_i, dg_j) < th2 * g2
                        return jax.lax.cond(g2 >= rc2, lambda a: a,
                                            lambda a: jax.lax.cond(use_mono, mono, direct, a), acc)
                    return jax.lax.fori_loop(0, n_tj, nb_tile, acc)
                acc = jax.lax.fori_loop(0, n_nb, nb_loop, acc)
                for cc in range(3):
                    plt.store(o_ref.at[cc, pl.ds(i0, TIl)], acc[cc], mask=mi)
                return carry
            jax.lax.fori_loop(0, n_ti, own_tile, 0)

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((3, N), jnp.float32), grid=(nc ** 3,),
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 6, out_specs=pl.BlockSpec(memory_space=pl.ANY),
                          backend="triton", compiler_params=plt.CompilerParams(num_warps=_TT_WARPS, num_stages=1))(xs, ws, start, tab, sm, nbo)


def make_tree_force(r_ext, dF_ext, r_cut, box, theta=0.5, n_tab=512, floor=NUMERICAL_FLOOR, rows=True, summaries=False):
    """forward-only tile-tree pair correction (sec 13.10); same interface as make_list_force's forward"""
    import functools
    tab_np, dr = uniform_table(r_ext, dF_ext, r_cut, n_tab)
    tab = jnp.asarray(tab_np)
    cell = float(r_cut)
    nb = neighbours(cell, float(r_cut))
    R = 0
    if rows:
        R = 1
        nb = [(a, b, 0) for (a, b, c) in nb if c == 0]
    call = functools.partial(_fwd_call_tree, rc2=float(r_cut) ** 2, ROWS=R, theta=theta)

    if summaries:
        nb = neighbours(cell, float(r_cut))                         # per-cell tiles (summaries are indexed by tile start within a cell)
        call_s = functools.partial(_fwd_call_tree_s, rc2=float(r_cut) ** 2, theta=theta)

    def f(x, w):
        P = build_sub(x, w, box, cell)
        if summaries:
            sm = tile_summaries(P, TT_J)
            o = call_s(P["xs"], P["ws"], P["start"], tab, sm, P["nc"], float(1.0 / dr), n_tab, float(floor * floor), nb)
        else:
            o = call(P["xs"], P["ws"], P["start"], tab, P["nc"], float(1.0 / dr), n_tab, float(floor * floor), nb)
        o = jnp.where(P["ws"][None, :] > 0, o, 0.0)
        return jnp.zeros((x.shape[0], 3), jnp.float32).at[P["perm"]].set(jnp.moveaxis(o, 0, -1)).astype(x.dtype)
    return f


def make_list_force(r_ext, dF_ext, r_cut, box, cell=None, n_tab=512, floor=NUMERICAL_FLOOR, half=None, cull=None, rows=None):
    """-> f(x (N, 3), w (N,)) -> dA (N, 3) over ALL pairs within r_cut (custom_vjp wrt x and w; the list is rebuilt per call).
    `cell` defaults to r_cut (no skin: the list is exact for the positions it is built from); a cell below r_cut visits the
    (2 ceil(r_cut / cell) + 1)^3 neighbourhood culled by box distance (`neighbours`)."""
    tab_np, dr = uniform_table(r_ext, dF_ext, r_cut, n_tab)
    tab = jnp.asarray(tab_np)
    cell = float(r_cut if cell is None else cell)
    nb = neighbours(cell, float(r_cut))
    inv_dr, fl2 = float(1.0 / dr), float(floor * floor)
    if half is None:
        from hyppm.settings import ENV
        half = ENV.get("PP_HALF", "0") == "1"
    if cull is None:
        from hyppm.settings import ENV
        cull = ENV.get("PP_CULL", "0") == "1"
    fwd_call, vjp_call = (_fwd_call_half, _vjp_call_half) if half else (_fwd_call, _vjp_call)
    _build = build
    if rows is None:
        from hyppm.settings import ENV
        rows = ENV.get("PP_ROWS", "1") == "1"            # default since 2026-11-20 (sec 13.8 item 4: exact, -8% fwd / -7% VJP all pairs)
    if rows:
        # 2026-11-20 (sec 13.8): the neighbourhood as contiguous z-runs -- (a, b) offsets culled by their xy gap, each read as the
        # cells ck - R .. ck + R of row (ci + a, cj + b) in one range (cell order is lexicographic): same pairs, a third of the loop trips
        assert not half, "PP_ROWS is for the full kernels"
        import functools
        R = int(onp.ceil(float(r_cut) / cell - 1e-9))
        nb = [(a, b, 0) for (a, b, c) in nb if c == 0]
        fwd_call = functools.partial(fwd_call, ROWS=R); vjp_call = functools.partial(vjp_call, ROWS=R)
    if cull:
        assert not half, "PP_CULL is for the full kernel"
        import functools
        rc2 = float(r_cut) ** 2
        fwd_call = functools.partial(_fwd_call_cull, rc2=rc2); vjp_call = functools.partial(_vjp_call_cull, rc2=rc2)
        _build = build_sub

    def _forward(x, w):
        P = _build(x, w, box, cell)
        o = fwd_call(P["xs"], P["ws"], P["start"], tab, P["nc"], inv_dr, n_tab, fl2, nb)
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
        gx, gw = vjp_call(P["xs"], P["ws"], gs, P["start"], tab, P["nc"], inv_dr, n_tab, fl2, nb)
        act = P["ws"] > 0
        # inactive particles: g_x is exactly 0 (every term carries w_k = 0); g_w is NOT (the forward is linear in w_k) but it multiplies
        # dw/d(state) = 0 wherever the window is a clipped smoothstep, so it is returned as 0 -- exact for the windows in use, and
        # it is what keeps the inactive particles out of every program (gate_pp_list.py compares on the active set)
        gx = jnp.where(act[None, :], gx, 0.0); gw = jnp.where(act, gw, 0.0)
        gx_full = jnp.zeros((x.shape[0], 3), jnp.float32).at[P["perm"]].set(jnp.moveaxis(gx, 0, -1))
        gw_full = jnp.zeros((x.shape[0],), jnp.float32).at[P["perm"]].set(gw)
        return gx_full.astype(x.dtype), gw_full.astype(w.dtype)

    f.defvjp(f_fwd, f_bwd)
    f.table, f.dr, f.cell, f.n_nb, f.half, f.cull, f.rows = tab_np, dr, cell, len(nb), half, cull, rows
    return f
