"""P3M pair correction for the production force (2026-11-21, user: "Build out a full P3M addition for the code, as an option, and
hyperoptimize the gradient flow and matrix algebra such that it is as efficient and fast as possible and such that gradients flow smoothly
without mixing scales"; documentation/P3M_HALO_CORRECTION_DESIGN.md sec 14).

    A_i += -sum_{j : |x_j - x_i| < r_cut} (Delta_F(r_ij) / r_ij) (x_j - x_i),     Delta_F = F_Newton,eps - F_mesh pair (measured, tapered)

What this module adds over the experimental `pp_list` path (same cell list, same pairs):
  * SMOOTH GRADIENTS: Delta_F is evaluated as a C^1 cubic-Hermite spline (values AND slopes tabulated from one cubic spline of the measured
    table), so the force is C^1 in the positions and the adjoint uses the spline's own derivative: the VJP is the EXACT derivative of the
    forward (the linear table's derivative was piecewise constant and inconsistent with its value), continuous across table nodes, and
    goes to zero smoothly at r_cut (the taper is a C^1 smoothstep, the end slope is 0).
  * NO SCALE MIXING: the correction is a compact pair kernel (zero beyond r_cut = 2 dx, C^1 there) that is antisymmetric (momentum
    exact to float32 summation), so its adjoint is a compact kernel too: the gradient it adds to the ICs lives at k >~ 1 / r_cut and the
    large-scale gradient is the mesh's (gated: gate_p3m.py "scale" test).
  * SPEED: rsqrt instead of sqrt + division; neighbour rows read as contiguous z-runs (9 loop trips, pp_list.PP_ROWS); (8, 4) tiles,
    1 warp; the VJP kernel returns only d/dx (the weights are constants in the tile: no d/dw reduction, one output stream).
  * The reversible reverse scan reuses the forward's cell list inside each step (custom_vjp residuals): one build per reverse step.

    f = make_p3m(r_ext, dF_ext, r_cut, box)         f(x (N, 3), w (N,)) -> dA (N, 3); custom_vjp in x (w: zero cotangent)
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt

from .pp import NUMERICAL_FLOOR
from ..settings import ENV
from .pp_list import build, build_sub, neighbours

TI, TJ = 8, 4                 # pp_list sec 13.5 sweep: all-pairs optimum on the A100
NUM_WARPS = 1
NUM_STAGES = 1               # Triton software pipelining of the j-loop's loads (swept 2026-11-21, sec 16.4)


def hermite_table(r_ext, dF_ext, r_cut, n_tab=512):
    """(tab (4 (n_tab + 2),) float32, dr): per interval k the cubic-Hermite coefficients (c0, c1, c2, c3) of G(r) = Delta_F(r) / r in
    t = r / dr - k, G = c0 + t (c1 + t (c2 + t c3)), so the kernel needs one Horner evaluation (no division, no 1 / r multiply) and the
    VJP's radial term is G' / r (since (F' - F / r) / r^2 = G' / r). Values and slopes come from ONE cubic spline of the tapered
    table (C^1 in r); G(r_cut) = G'(r_cut) = 0 (the taper's end) and the pad intervals are zero, so beyond r_cut the force and its
    derivative are exactly 0. G is finite at r = 0 (softened pair force ~ r)."""
    from scipy.interpolate import CubicSpline
    r_ext, dF_ext = onp.asarray(r_ext, float), onp.asarray(dF_ext, float)
    pos = r_ext > 0
    rr, gg = r_ext[pos], dF_ext[pos] / r_ext[pos]
    keep = onp.r_[True, onp.diff(rr) > 0]
    sp = CubicSpline(rr[keep], gg[keep], bc_type="natural")
    dr = float(r_cut) / (n_tab - 1)
    r = onp.arange(n_tab) * dr
    rq = onp.maximum(r, rr[keep][0])                                  # below the first measured r: hold the value (G ~ const there)
    G = sp(rq); S = onp.where(r >= rr[keep][0], sp(rq, 1), 0.0) * dr
    G[-1], S[-1] = 0.0, 0.0
    Gn, Sn = onp.r_[G, 0.0, 0.0], onp.r_[S, 0.0, 0.0]
    c = onp.zeros((n_tab + 2, 4))
    k = onp.arange(n_tab - 1)
    g0, g1, m0, m1 = Gn[k], Gn[k + 1], Sn[k], Sn[k + 1]
    c[k, 0], c[k, 1] = g0, m0
    c[k, 2], c[k, 3] = 3 * (g1 - g0) - 2 * m0 - m1, 2 * (g0 - g1) + m0 + m1
    return c.reshape(-1).astype(onp.float32), dr


def _herm(tab_ref, u, n_tab_i, inv_dr, want_fp):
    """G(r) = Delta_F / r and (optionally) dG/dr from the interval's cubic: 4 table reads, 3 (+2) FMAs."""
    k0 = jnp.minimum(u.astype(jnp.int32), n_tab_i - 1)
    t = u - k0.astype(jnp.float32)
    i0 = 4 * k0
    c0 = plt.load(tab_ref.at[i0]); c1 = plt.load(tab_ref.at[i0 + 1])
    c2 = plt.load(tab_ref.at[i0 + 2]); c3 = plt.load(tab_ref.at[i0 + 3])
    G = c0 + t * (c1 + t * (c2 + t * c3))
    if not want_fp:
        return G, None
    return G, (c1 + t * (2.0 * c2 + t * (3.0 * c3))) * inv_dr


def _rows(st_ref, nc, ci, cj, ck, da, db, R):
    ni, nj = ci + da, cj + db
    okr = (ni >= 0) & (ni < nc) & (nj >= 0) & (nj < nc)
    row = (jnp.clip(ni, 0, nc - 1) * nc + jnp.clip(nj, 0, nc - 1)) * nc
    t0 = st_ref[row + jnp.maximum(ck - R, 0)]
    t1 = jnp.where(okr, st_ref[row + jnp.minimum(ck + R, nc - 1) + 1], t0)
    return t0, t1


TILEGRID = ENV.get("PP_TILEGRID", "1") == "1"
# DEFAULTS since 2026-11-22 (user: "make this the default"): ACC2D 1, DENSE_N 16 (16x8), MORTON 1, PRUNE 2 -- same pairs, float32 order;
# opt out (the original kernel): PP_ACC2D=0 PP_DENSE_N=0 PP_MORTON=0 PP_PRUNE=0
# PP_ACC2D (2026-11-22, sec 18): accumulate the (TI, TJ) pair block in registers and reduce over j ONCE per tile, not 3 cross-lane
# reductions per loop iteration
ACC2D = ENV.get("PP_ACC2D", "1") == "1"
# PP_DENSE_N (2026-11-22, sec 18): cells with >= this many particles get their own tile class (PP_DENSE_TILE = TIxTJ, default 16x8): more
# pairs per thread where cells are full; the other cells keep TI x TJ. 0 = one class (the original).
DENSE_N = int(ENV.get("PP_DENSE_N", "16"))
DENSE_TILE = tuple(int(v) for v in ENV.get("PP_DENSE_TILE", "16x8").split("x"))
# PP_MORTON (2026-11-22, sec 18): Morton sub-cell order inside each cell (pp_list.build_sub), so that a tile is a compact sub-volume;
# PP_PRUNE: skip a (i-tile, j-tile) block whose bounding boxes are >= r_cut apart (exact: every skipped pair has r >= r_cut, G = 0)
MORTON = ENV.get("PP_MORTON", "1") == "1"
# PP_PRUNE=2: the same skip on PRECOMPUTED boxes of aligned TJ-blocks and of super-blocks of PRUNE_SB blocks (block_boxes): a far
# super-block costs 6 scalar loads, a far block 6 more, instead of loading the tile's positions
PRUNE = int(ENV.get("PP_PRUNE", "2"))
PRUNE_SB = int(ENV.get("PP_PRUNE_SB", "8"))


def block_boxes(xs, ws, TJ, SB):
    """(bb (6, NB), bbs (6, NS)): lo / hi of the sorted positions over aligned blocks of TJ (and of SB blocks); weight-0 (tail) entries
    excluded; empty blocks get an inverted box (never near)."""
    N = int(xs.shape[1]); NB = -(-N // TJ) + 1; NS = -(-NB // SB) + 1
    pad = NB * TJ - N
    m = jnp.pad(ws > 0, (0, pad)).reshape(NB, TJ)
    x = jnp.pad(xs, ((0, 0), (0, pad))).reshape(3, NB, TJ)
    lo = jnp.min(jnp.where(m[None], x, 1e30), -1); hi = jnp.max(jnp.where(m[None], x, -1e30), -1)
    pb = NS * SB - NB
    los = jnp.min(jnp.pad(lo, ((0, 0), (0, pb)), constant_values=1e30).reshape(3, NS, SB), -1)
    his = jnp.max(jnp.pad(hi, ((0, 0), (0, pb)), constant_values=-1e30).reshape(3, NS, SB), -1)
    return jnp.concatenate([lo, hi], 0), jnp.concatenate([los, his], 0)


def tile_list(start, nc, N, ti=None, mask=None):
    """(2026-11-21, PP_TILEGRID) the i-tiles of every cell as a flat list: tile t = (its cell, first sorted particle, the cell's end), so the
    kernel's grid runs over TILES -- a dense cell's tiles spread over the whole GPU instead of looping serially in ONE program (the per-cell
    grid's tail: at dx = 0.195 Mpc/h, z = 0, one 0.39 Mpc/h cell held 36,597 particles). Static length N // TI + 1 + min(N, nc^3) (each
    non-empty cell adds at most one partial tile); unused entries are empty tiles (i0 = end) that exit at once."""
    TI_ = TI if ti is None else int(ti)
    nc3 = nc ** 3
    T = N // TI_ + 1 + min(N, nc3)
    n = start[1:] - start[:-1]
    nt = (n + TI_ - 1) // TI_
    if mask is not None:                                    # (2026-11-22) only the cells of this tile class
        nt = jnp.where(mask, nt, 0)
    ex = jnp.cumsum(nt) - nt
    tot = jnp.sum(nt)
    t = jnp.arange(T, dtype=jnp.int32)
    tc = jnp.repeat(jnp.arange(nc3, dtype=jnp.int32), nt, total_repeat_length=T)
    ok = t < tot
    tc = jnp.where(ok, tc, 0)
    i0 = jnp.where(ok, start[tc] + (t - ex[tc]) * TI_, 0).astype(jnp.int32)
    te = jnp.where(ok, start[tc + 1], 0).astype(jnp.int32)
    return tc, i0, te


def _call(xs, ws, gs, start, tab, nc, inv_dr, n_tab, fl2, nbo, R, vjp, tiles=None, ti=None, tj=None, nw=None, out_init=None, prune=None, bbox=None):
    """forward (gs None): dA (3, N); VJP: d/dx (3, N) for the cotangent gs (3, N). Sorted order. tiles = tile_list(...): the tile grid."""
    N = int(xs.shape[1]); n_tab_i = int(n_tab)
    n_nb = int(nbo.shape[0]) // 3
    TG = tiles is not None
    TI = int(ti or globals()["TI"]); TJ = int(tj or globals()["TJ"]); NW = int(nw or NUM_WARPS)   # (2026-11-22) per-launch tile shape
    INIT = out_init is not None                         # write this launch's tiles INTO out_init (the other tile class's output)
    PRUNE_ = PRUNE if prune is None else int(prune)
    BB = PRUNE_ == 2
    SB = PRUNE_SB
    rc2 = float(((n_tab_i - 1) / inv_dr) ** 2) * (1.0 + 1e-5)    # r_cut^2 (+ roundoff margin: only certainly-empty blocks are skipped)

    def kernel(*refs):
        if INIT:
            refs = refs[:-2] + (refs[-1],)                  # the aliased input buffer is the output buffer
        if TG:
            tc_ref, ti_ref, te_ref, *refs = refs
        if BB:
            *refs, bb_ref, bs_ref, o_ref = refs
            refs = refs + [o_ref]
        if vjp:
            x_ref, w_ref, g_ref, st_ref, tab_ref, nb_ref, o_ref = refs
        else:
            x_ref, w_ref, st_ref, tab_ref, nb_ref, o_ref = refs
        if TG:
            t_ = pl.program_id(0)
            c = tc_ref[t_]
            s0 = ti_ref[t_]; s1 = te_ref[t_]
            n_ti = jnp.minimum((s1 - s0 + TI - 1) // TI, 1)
        else:
            c = pl.program_id(0)
            s0 = st_ref[c]; s1 = st_ref[c + 1]
            n_ti = (s1 - s0 + TI - 1) // TI
        ck = c % nc; cj = (c // nc) % nc; ci = c // (nc * nc)

        @pl.when(s1 > s0)
        def _():
            def own_tile(it, carry):
                i0 = s0 + it * TI
                mi = (i0 + jnp.arange(TI)) < s1
                wi = plt.load(w_ref.at[pl.ds(i0, TI)], mask=mi, other=0.0)
                xi = [plt.load(x_ref.at[cc, pl.ds(i0, TI)], mask=mi, other=0.0) for cc in range(3)]
                if vjp:
                    gi = [plt.load(g_ref.at[cc, pl.ds(i0, TI)], mask=mi, other=0.0) for cc in range(3)]
                acc = [jnp.zeros((TI, TJ) if ACC2D else (TI,), jnp.float32) for _ in range(3)]
                red = (lambda a: a) if ACC2D else (lambda a: jnp.sum(a, axis=1))   # ACC2D: no per-iteration cross-lane reduction
                if PRUNE_:
                    ilo = [jnp.min(jnp.where(mi, xi[cc], 1e30)) for cc in range(3)]
                    ihi = [jnp.max(jnp.where(mi, xi[cc], -1e30)) for cc in range(3)]

                def nb_loop(q, acc):
                    t0, t1 = _rows(st_ref, nc, ci, cj, ck, nb_ref[3 * q], nb_ref[3 * q + 1], nb_ref[3 * q + 2])   # per-row z half-width
                    n_tj = (t1 - t0 + TJ - 1) // TJ

                    def gap_of(ref, b):
                        g2 = 0.0
                        for cc in range(3):
                            gg = jnp.maximum(jnp.maximum(plt.load(ref.at[cc, b]) - ihi[cc], ilo[cc] - plt.load(ref.at[3 + cc, b])), 0.0)
                            g2 = g2 + gg * gg
                        return g2

                    def blk(b, acc):                                     # aligned block b, masked to the row [t0, t1)
                        j0 = b * TJ
                        jr = j0 + jnp.arange(TJ)
                        mj = (jr >= t0) & (jr < t1)

                        def near(a):
                            wj = plt.load(w_ref.at[pl.ds(j0, TJ)], mask=mj, other=0.0)
                            xj = [plt.load(x_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
                            return pair_block(a, wj, xj, mj, j0)
                        return jax.lax.cond(gap_of(bb_ref, b) >= rc2, lambda a: a, near, acc)

                    def sblk(sb, acc, b0, b1):
                        def near(a):
                            return jax.lax.fori_loop(jnp.maximum(b0, sb * SB), jnp.minimum(b1, sb * SB + SB), blk, a)
                        return jax.lax.cond(gap_of(bs_ref, sb) >= rc2, lambda a: a, near, acc)

                    def nb_tile(jt, acc):
                        j0 = t0 + jt * TJ
                        mj = (j0 + jnp.arange(TJ)) < t1
                        wj = plt.load(w_ref.at[pl.ds(j0, TJ)], mask=mj, other=0.0)
                        xj = [plt.load(x_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
                        if PRUNE_:
                            gap2 = 0.0
                            for cc in range(3):
                                jlo = jnp.min(jnp.where(mj, xj[cc], 1e30)); jhi = jnp.max(jnp.where(mj, xj[cc], -1e30))
                                gg = jnp.maximum(jnp.maximum(jlo - ihi[cc], ilo[cc] - jhi), 0.0)
                                gap2 = gap2 + gg * gg
                            return jax.lax.cond(gap2 >= rc2, lambda a: a, lambda a: pair_block(a, wj, xj, mj, j0), acc)
                        return pair_block(acc, wj, xj, mj, j0)

                    def pair_block(acc, wj, xj, mj, j0):
                        d = [xj[cc][None, :] - xi[cc][:, None] for cc in range(3)]
                        r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + fl2
                        rinv = jax.lax.rsqrt(r2)
                        G, Gp = _herm(tab_ref, r2 * rinv * inv_dr, n_tab_i, inv_dr, vjp)
                        ww = jnp.where(mj[None, :], wi[:, None] * wj[None, :], 0.0)
                        ca = ww * G                                    # Delta_F / r
                        if not vjp:
                            return [acc[cc] - red(ca * d[cc]) for cc in range(3)]
                        # d/dx_i of sum_i g_i . A_i = sum_j [ G e + (G' / r) (d . e) d ], e = g_i - g_j
                        gj = [plt.load(g_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
                        e = [gi[cc][:, None] - gj[cc][None, :] for cc in range(3)]
                        de = d[0] * e[0] + d[1] * e[1] + d[2] * e[2]
                        cbde = ww * Gp * rinv * de
                        return [acc[cc] + red(ca * e[cc] + cbde * d[cc]) for cc in range(3)]
                    if BB:
                        b0 = t0 // TJ
                        b1 = jnp.where(t1 > t0, (t1 + TJ - 1) // TJ, b0)
                        s1_ = jnp.where(b1 > b0, (b1 - 1) // SB + 1, b0 // SB)
                        return jax.lax.fori_loop(b0 // SB, s1_, lambda sb, a: sblk(sb, a, b0, b1), acc)
                    return jax.lax.fori_loop(0, n_tj, nb_tile, acc)
                acc = jax.lax.fori_loop(0, n_nb, nb_loop, acc)
                if ACC2D:
                    acc = [jnp.sum(a, axis=1) for a in acc]
                for cc in range(3):
                    plt.store(o_ref.at[cc, pl.ds(i0, TI)], acc[cc], mask=mi)
                return carry
            jax.lax.fori_loop(0, n_ti, own_tile, 0)

    args = (xs, ws, gs, start, tab, nbo) if vjp else (xs, ws, start, tab, nbo)
    if TG:
        args = tuple(tiles) + args
    if BB:
        args = args + tuple(bbox if bbox is not None else block_boxes(xs, ws, TJ, SB))
    if INIT:
        args = args + (out_init,)
    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((3, N), jnp.float32), grid=((int(tiles[0].shape[0]),) if TG else (nc ** 3,)),
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * len(args), out_specs=pl.BlockSpec(memory_space=pl.ANY),
                          input_output_aliases=({len(args) - 1: 0} if INIT else {}),
                          backend="triton", compiler_params=plt.CompilerParams(num_warps=NW, num_stages=NUM_STAGES))(*args)


HALF = ENV.get("PP_P3M_HALF", "0") == "1"
TI_H = int(ENV.get("PP_P3M_HALF_TI", 32))     # i-tile of the half kernel: the j reaction is one atomic per column per tile (3 / TI_H per pair)
_HALF_ROWS = ((0, 1), (1, -1), (1, 0), (1, 1))   # the (a, b) rows lexicographically above (0, 0); row (0, 0) is the own cell + the next z-cell


def _call_half(xs, ws, gs, start, tab, nc, inv_dr, n_tab, fl2, vjp, tiles):
    """(2026-11-21, PP_P3M_HALF) Newton's third law on the pair GRAPH: every unordered pair is evaluated ONCE, by the tile that owns it
    (half shell: own cell from the tile on with j > i, the next z-cell, and the four rows above (0, 0)); the i side accumulates in registers,
    the j side gets the reaction by one atomic add per column block. Same pairs and pair function as _call (m = 1 cells, tile grid);
    sums in another order (atomics). tiles = tile_list(start, nc, N) built with TI = TI_H."""
    N = int(xs.shape[1]); n_tab_i = int(n_tab)
    TIh = TI_H
    rows = jnp.asarray(onp.asarray(_HALF_ROWS, onp.int32).reshape(-1))

    def kernel(*refs):
        tc_ref, ti_ref, te_ref, *refs = refs
        if vjp:
            x_ref, w_ref, g_ref, st_ref, tab_ref, rw_ref, z_ref, o_ref = refs
        else:
            x_ref, w_ref, st_ref, tab_ref, rw_ref, z_ref, o_ref = refs
        del z_ref
        t_ = pl.program_id(0)
        c = tc_ref[t_]
        i0 = ti_ref[t_]; s1 = te_ref[t_]
        ck = c % nc; cj = (c // nc) % nc; ci = c // (nc * nc)

        @pl.when(s1 > i0)
        def _():
            ri = i0 + jnp.arange(TIh)
            mi = ri < s1
            wi = plt.load(w_ref.at[pl.ds(i0, TIh)], mask=mi, other=0.0)
            xi = [plt.load(x_ref.at[cc, pl.ds(i0, TIh)], mask=mi, other=0.0) for cc in range(3)]
            gi = [plt.load(g_ref.at[cc, pl.ds(i0, TIh)], mask=mi, other=0.0) for cc in range(3)] if vjp else None

            def run(t0, t1, self_, acc):
                n_tj = (t1 - t0 + TJ - 1) // TJ

                def nb_tile(jt, acc):
                    j0 = t0 + jt * TJ
                    rj = j0 + jnp.arange(TJ)
                    mj = rj < t1
                    pm = mj[None, :] & mi[:, None]
                    if self_:                                          # static: the own-cell run counts each pair once (j > i)
                        pm = pm & (rj[None, :] > ri[:, None])
                    wj = plt.load(w_ref.at[pl.ds(j0, TJ)], mask=mj, other=0.0)
                    xj = [plt.load(x_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
                    d = [xj[cc][None, :] - xi[cc][:, None] for cc in range(3)]
                    r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + fl2
                    rinv = jax.lax.rsqrt(r2)
                    G, Gp = _herm(tab_ref, r2 * rinv * inv_dr, n_tab_i, inv_dr, vjp)
                    ca = jnp.where(pm, wi[:, None] * wj[None, :] * G, 0.0)
                    if not vjp:
                        term = [ca * d[cc] for cc in range(3)]                 # A_i -= sum_j term, A_j += sum_i term
                        for cc in range(3):
                            plt.atomic_add(o_ref, (cc, pl.ds(j0, TJ)), jnp.sum(term[cc], axis=0), mask=mj)
                        return [acc[cc] - jnp.sum(term[cc], axis=1) for cc in range(3)]
                    gj = [plt.load(g_ref.at[cc, pl.ds(j0, TJ)], mask=mj, other=0.0) for cc in range(3)]
                    e = [gi[cc][:, None] - gj[cc][None, :] for cc in range(3)]
                    de = d[0] * e[0] + d[1] * e[1] + d[2] * e[2]
                    cbde = jnp.where(pm, wi[:, None] * wj[None, :] * Gp, 0.0) * rinv * de
                    term = [ca * e[cc] + cbde * d[cc] for cc in range(3)]       # gx_i += sum_j term, gx_j -= sum_i term
                    for cc in range(3):
                        plt.atomic_add(o_ref, (cc, pl.ds(j0, TJ)), -jnp.sum(term[cc], axis=0), mask=mj)
                    return [acc[cc] + jnp.sum(term[cc], axis=1) for cc in range(3)]
                return jax.lax.fori_loop(0, n_tj, nb_tile, acc)

            acc = [jnp.zeros((TIh,), jnp.float32) for _ in range(3)]
            row0 = (ci * nc + cj) * nc
            acc = run(i0, st_ref[row0 + jnp.minimum(ck + 1, nc - 1) + 1], True, acc)     # own cell (j > i) + the next z-cell
            for q in range(len(_HALF_ROWS)):
                t0, t1 = _rows(st_ref, nc, ci, cj, ck, rw_ref[2 * q], rw_ref[2 * q + 1], 1)
                acc = run(t0, t1, False, acc)
            for cc in range(3):
                plt.atomic_add(o_ref, (cc, pl.ds(i0, TIh)), acc[cc], mask=mi)

    z = jnp.zeros((3, N), jnp.float32)
    args = tuple(tiles) + ((xs, ws, gs) if vjp else (xs, ws)) + (start, tab, rows, z)
    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((3, N), jnp.float32), grid=(int(tiles[0].shape[0]),),
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * len(args), out_specs=pl.BlockSpec(memory_space=pl.ANY),
                          input_output_aliases={len(args) - 1: 0}, backend="triton",
                          compiler_params=plt.CompilerParams(num_warps=NUM_WARPS, num_stages=NUM_STAGES))(*args)


def make_p3m(r_ext, dF_ext, r_cut, box, n_tab=512, floor=NUMERICAL_FLOOR, grad_table=None, cell=None):
    """-> f(x (N, 3), w (N,)) -> dA (N, 3), all pairs within r_cut, C^1 Hermite Delta_F; custom_vjp in x (w gets a zero cotangent:
    in the tile it is the fixed inside-the-frame mask).
    grad_table = (r_ext_b, dF_ext_b) (sec 14.3, the SMOOTHED-ADJOINT option): the VJP uses the pair kernel of a SOFTER force (larger eps)
    while the forward keeps its own -- the forward's tightly bound halo cores make the exact adjoint chaotic (high-k gradient growth
    11-200x at eps = 0.1 dx); the softened adjoint is a surrogate gradient (HMC stays exact through the Metropolis step on the true H)."""
    tab_np, dr = hermite_table(r_ext, dF_ext, r_cut, n_tab)
    tab = jnp.asarray(tab_np)
    tab_b = tab if grad_table is None else jnp.asarray(hermite_table(grad_table[0], grad_table[1], r_cut, n_tab)[0])
    # PP_SUBCELL=m (2026-11-21): cells of side r_cut / m; each (a, b) row of the neighbour block reads a contiguous z-run of half-width Rz(a, b)
    # cells, trimmed to where a partner within r_cut can lie (the minimum box-box distance). m = 1 is the original 3 x 3 rows of 3 cells
    # (27 r_cut^3 searched for a 4.19 r_cut^3 sphere); m = 2 searches <= 15.6 r_cut^3, m = 3 <= 12.7 before trimming. Same pairs, same sums.
    # cell (2026-11-22, the TreePM near field): visit the 27-cell block of cells of THIS side while the table extends to r_cut (> cell);
    # pairs beyond the block are the far tree's (hyppm/gravity/treepm.py)
    m_ = 1 if cell is not None else int(ENV.get("PP_SUBCELL", "1"))
    half = HALF
    assert not (half and m_ != 1), "PP_P3M_HALF is built for m = 1 cells"
    cell_given = cell
    cell = float(r_cut) / m_ if cell_given is None else float(cell_given)
    R = m_
    rows = []
    for a in range(-m_, m_ + 1):
        for b in range(-m_, m_ + 1):
            s_ = max(abs(a) - 1, 0) ** 2 + max(abs(b) - 1, 0) ** 2
            if s_ >= m_ * m_:
                continue
            rz = 0
            while s_ + max(rz, 0) ** 2 < m_ * m_:                # cell offset c = rz + 1 still has gap rz < sqrt(m^2 - s)
                rz += 1
            rows.append((a, b, rz))
    nbo = jnp.asarray(onp.asarray(rows, onp.int32).reshape(-1))
    inv_dr, fl2 = float(1.0 / dr), float(floor * floor)

    def _sorted(P):
        return P["xs"], P["ws"], P["start"], P["nc"]

    dense_n, dense_tile = DENSE_N, DENSE_TILE                  # read at make time

    def _tiles(st, nc, N):
        if not TILEGRID:
            return None
        if dense_n <= 0:
            return tile_list(st, nc, N)
        md = (st[1:] - st[:-1]) >= dense_n
        return (tile_list(st, nc, N, TI, jnp.logical_not(md)), tile_list(st, nc, N, dense_tile[0], md))

    def _run(xs, ws, gs, st, tb, nc, vjp, tiles):
        if not (TILEGRID and dense_n > 0):
            return _call(xs, ws, gs, st, tb, nc, inv_dr, n_tab, fl2, nbo, R, vjp, tiles)
        o = _call(xs, ws, gs, st, tb, nc, inv_dr, n_tab, fl2, nbo, R, vjp, tiles[0], prune=False)   # light cells: the check costs more than it saves
        return _call(xs, ws, gs, st, tb, nc, inv_dr, n_tab, fl2, nbo, R, vjp, tiles[1], ti=dense_tile[0], tj=dense_tile[1], nw=1, out_init=o)

    def _unsort(o, P, n, dtype):
        o = jnp.where(P["ws"][None, :] > 0, o, 0.0)                # inactive tail: no program wrote it
        return jnp.zeros((n, 3), jnp.float32).at[P["perm"]].set(jnp.moveaxis(o, 0, -1)).astype(dtype)

    def _fwd(x, w):
        P = (build_sub if MORTON else build)(x, w, box, cell)
        xs, ws, st, nc = _sorted(P)
        if half:
            P["tiles"] = tile_list(st, nc, int(xs.shape[1]), TI_H)
            return _unsort(_call_half(xs, ws, None, st, tab, nc, inv_dr, n_tab, fl2, False, P["tiles"]), P, x.shape[0], x.dtype), P
        P["tiles"] = _tiles(st, nc, int(xs.shape[1]))
        return _unsort(_run(xs, ws, None, st, tab, nc, False, P["tiles"]), P, x.shape[0], x.dtype), P

    @jax.custom_vjp
    def f(x, w):
        return _fwd(x, w)[0]

    def f_fwd(x, w):
        out, P = _fwd(x, w)
        return out, (P, w)

    def f_bwd(res, gbar):
        P, w = res
        xs, ws, st, nc = _sorted(P)
        gs = jnp.moveaxis(gbar.astype(jnp.float32)[P["perm"]], -1, 0)
        gx = (_call_half(xs, ws, gs, st, tab_b, nc, inv_dr, n_tab, fl2, True, P["tiles"]) if half else
              _run(xs, ws, gs, st, tab_b, nc, True, P.get("tiles")))
        return _unsort(gx, P, gbar.shape[0], gbar.dtype), jnp.zeros_like(w)

    f.defvjp(f_fwd, f_bwd)

    def vjp_only(x, w, gbar):
        """d<gbar, f(x, w)>/dx WITHOUT the forward pair kernel (LH_PP_CACHE: the reverse scan has the forward's value cached)."""
        P = (build_sub if MORTON else build)(x, w, box, cell)
        P["tiles"] = (tile_list(P["start"], P["nc"], int(P["xs"].shape[1]), TI_H) if half else _tiles(P["start"], P["nc"], int(P["xs"].shape[1])))
        return f_bwd((P, w), gbar)[0]
    f.vjp_only = vjp_only
    f.table, f.dr, f.r_cut, f.cell = tab_np, dr, float(r_cut), cell
    return f
