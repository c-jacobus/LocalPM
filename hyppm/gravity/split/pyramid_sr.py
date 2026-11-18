"""Gaussian-pyramid (U-Net-shaped) evaluation of the open short-range potential on a fine force mesh, with the long-range
potential merged in at the lattice level (2026-11-04, user: "restructure the algorithm more like a CNN" for the 2x force mesh;
documentation/PM_CONVOLUTION_DESIGN.md "Pyramid short range on the 2x mesh").

The short-range kernel is the fitted positive Gaussian mixture of `short_range_gsum.fit_kernel_potential`,
    K_S rho = sum_k c_k G_{sigma_k} (*) rho,      sigma_1 < sigma_2 < ...
`short_range_gsum.make_open_multilevel` evaluates every term INDEPENDENTLY from the raw density: G_k on the fine mesh for the narrow
ones (5 terms, 107 taps per axis on the 2x mesh), P G_k R rho on coarser levels for those >= 2.5 level cells wide (narrower ones
there lose accuracy to the quintic transfers acting on the raw, unsmoothed density). This module evaluates them as a CASCADE:

    v_1 = G_{sigma_1} rho,   v_k = G_{Delta_k} (*) v_{k-1},   Delta_k = sqrt(sigma_k^2 - sigma_{k-1}^2)

(Gaussians compose: each increment is narrower than the term it produces, so the fine level costs fewer taps), and the state v is
restricted to the next level as soon as it is >= s_r cells of THAT level wide -- restricting a field already smoothed on the scale of
the coarse cell aliases almost nothing, which is what lets terms move off the fine mesh at 1.2 level cells instead of 2.5. On the way
back up each level's potential U_l = sum_{k on l} c_k v_k + P U_{l+1}; at level 1 (spacing 2 h_0 = the lattice mesh for MF = 2) an
EXTRA potential is added before the last prolongation -- the long-range potential, so the whole force is ONE fine potential, ONE
fine derivative and ONE gather. Stacked short convolutions, strided down-sampling, per-level skip sums: a fixed linear U-Net.

Translation invariance: exact on the fine level; on level l >= 1 only under shifts by 2^l cells (as for make_open_multilevel and
every multigrid operator). The residual non-invariance is the transfer error, gated (gate_pyramid_sr.py) against the all-fine kernel.
Every map is linear; the transpose is the same pipeline reversed (jax.vjp through it is exact).
"""
from __future__ import annotations

from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import numpy as onp
import jax.numpy as jnp

from . import long_range as lr
from ...ic import sepconv as sc


def _gtaps(s):
    R = int(onp.ceil(4.0 * s))
    x = onp.arange(-R, R + 1)
    g = onp.exp(-0.5 * (x / s) ** 2)
    return tuple(float(v) for v in g / g.sum())


def transfer_gain(nk=400):
    """Exact shift-averaged 1-D gain tau(k) of P R (quintic, F = 2: R = restrict_lagrange, P = prolong_lagrange) for e^{ikx}, at
    k h_coarse in [0, pi). The 3-D gain is the product over axes (tensor-product transfers)."""
    from .long_range import lagrange_weights
    nodes, W = lagrange_weights(2, 5)
    N = 2048
    xs = onp.arange(N)
    kh = onp.linspace(0.0, onp.pi * 0.999, nk)
    tau = []
    for khc in kh:
        kq = 2 * onp.pi * round(khc / 2 * N / (2 * onp.pi)) / N
        f = onp.exp(1j * kq * xs)
        r = sum(W[t, m] * onp.roll(f[t::2], o) for t in range(2) for m, o in enumerate(nodes)) / 2
        o_ = onp.zeros(N, complex)
        for t in range(2):
            o_[t::2] = sum(W[t, m] * onp.roll(r, -o) for m, o in enumerate(nodes))
        tau.append((o_ * onp.conj(f)).mean().real)
    return kh, onp.asarray(tau)


def comp_taps(sig_first, Rs=4):
    """Symmetric (2 Rs + 1)-tap stencil on the coarse level with symbol ~ 1 / tau(k), least squares weighted by the spectrum of the
    narrowest term that level produces (exp(-(k sigma_first)^2), sigma in coarse cells): removes the transfers' coherent deficit
    (0.996 at k h = 1, 0.961 at 1.5); what remains is prolongation imaging above the coarse Nyquist."""
    kh, tau = transfer_gain()
    A = onp.stack([onp.ones_like(kh)] + [2 * onp.cos(j * kh) for j in range(1, Rs + 1)], 1)
    w = onp.sqrt(onp.exp(-(kh * sig_first) ** 2))
    s = onp.linalg.lstsq(A * (w * tau)[:, None], w, rcond=None)[0]
    return tuple(float(v) for v in onp.concatenate([s[:0:-1], s]))


def _conv3_same(A, taps, pallas=False):
    """Separable zero-padded 'same' convolution of A with the 1-D taps along every axis."""
    R = (len(taps) - 1) // 2
    for ax in (2, 1, 0):
        pad = [(0, 0)] * 3
        pad[ax] = (R, R)
        A = _pass(jnp.pad(A, pad), taps, ax, pallas)
    return A


def _pass(x, taps, ax, pallas):
    """conv1d_valid along ax; the two major axes by the hand-written Pallas/Triton pass (pallas_conv) when pallas (float32 only;
    no autodiff rule: a caller that differentiates must use pallas=False or supply the transpose)."""
    if pallas and ax in (0, 1) and x.dtype == jnp.float32:
        from . import pallas_conv as PC
        J = (len(taps) - 1) // 2
        out = tuple(m - 2 * J if a == ax else m for a, m in enumerate(x.shape))
        return PC.conv_pass(x, tuple(taps[::-1]), ax, out, (0, 0, 0))
    return sc.conv1d_valid(x, taps, ax)


def plan(sd, s_r=1.2, n_levels_max=4):
    """Level assignment and cascade increments. Returns a list of levels, each [(taps, c_k, sigma_k / h0)], level 0 first.
    Term k joins level l + 1 once the state (the previous term) is >= s_r cells of level l + 1 wide."""
    spec, _ = sd
    h = spec.h
    sig = onp.asarray(spec.sigmas, float) / h            # in fine cells
    cd = onp.asarray(spec.c_delta, float)
    o = onp.argsort(sig)
    sig, cd, gt = sig[o], cd[o], [spec.g_taps[i] for i in o]
    levels, lev, prev = [[]], 0, None
    for k in range(len(sig)):
        while prev is not None and lev + 1 < n_levels_max and prev / 2 ** (lev + 1) >= s_r:
            lev += 1
            levels.append([])
        if prev is None:
            taps = tuple(gt[k])                          # the fitted band-limited stencil of the narrowest term, as fitted
        else:
            d = onp.sqrt(sig[k] ** 2 - prev ** 2) / 2 ** lev
            assert d >= 0.5, ("cascade increment narrower than half a cell", k, d)
            taps = _gtaps(d)
        levels[lev].append((taps, float(cd[k]), float(sig[k])))
        prev = sig[k]
    return levels


def make(sd, n0, s_r=1.2, halos=None, extra_level=1, pallas_fine=False, comp=True, comp_R=4, n_levels_max=2):
    """Pyramid operator on an n0^3 fine core (open: rho = 0 outside). Returns (potential, info):
        potential(rho, extra=None) -> U on the fine core plus a halo of `info['out_halo']` cells, U = K_S rho (+ prolonged extra)
    `extra`: an array on level `extra_level` covering its core plus info['halos'][extra_level] cells each side (e.g. the long-range
    potential with the sign of K_S, i.e. -w), added to that level's potential before it is prolonged."""
    levels = plan(sd, s_r, n_levels_max)
    L = len(levels)
    assert n0 % 2 ** (L - 1) == 0
    if halos is None:
        halos = [24] + [16] * (L - 1)
    H = list(halos)[:L]
    for l in range(L - 1):
        assert H[l] % 2 == 0 and 2 * H[l + 1] >= H[l] + 6, (l, H)
    n = [n0 // 2 ** l for l in range(L)]
    # per level l >= 1: the transfer compensation stencil, fitted to that level's narrowest term (sigma in its own cells)
    CT = [None] + [comp_taps(levels[l][0][2] / 2 ** l, comp_R) if (comp and levels[l]) else None for l in range(1, L)]

    def level_conv(v, l):
        u = None
        for taps, c, _ in levels[l]:
            v = _conv3_same(v, taps, pallas_fine and l == 0)
            u = c * v if u is None else u + c * v
        return v, u

    def potential(rho, extra=None):
        v = jnp.pad(rho, H[0])
        U = []
        for l in range(L):
            v, u = level_conv(v, l)
            U.append(u)
            if l + 1 < L:
                r = lr.restrict_lagrange(v, 2, 5)            # index j <-> level-(l+1) core j - H[l] / 2
                d = H[l + 1] - H[l] // 2
                v = jnp.pad(r, d) if d >= 0 else r[-d:d, -d:d, -d:d]
                if CT[l + 1] is not None:
                    v = _conv3_same(v, CT[l + 1])
        acc = None
        for l in reversed(range(L)):
            u = U[l] if U[l] is not None else 0.0
            if extra is not None and l == extra_level:
                u = u + extra
            if acc is not None:
                p = lr.prolong_lagrange(acc, 2, 5)
                s = 2 * H[l + 1] - H[l]
                u = u + p[s:s + n[l] + 2 * H[l], s:s + n[l] + 2 * H[l], s:s + n[l] + 2 * H[l]]
            acc = u
        return acc

    info = dict(levels=L, halos=H, sizes=[n[l] + 2 * H[l] for l in range(L)], out_halo=H[0],
                per_level=[[(round(s, 2), len(t)) for t, _, s in lv] for lv in levels],
                fine_taps=sum(len(t) for t, _, _ in levels[0]), s_r=s_r, comp=comp, pallas_fine=pallas_fine)
    return potential, info


def force_from(U, dtaps, halo, pallas=False):
    """F_a = D_a U on the core of a halo-padded potential (the real halo values, not zero padding); halo >= J."""
    J = (len(dtaps) - 1) // 2
    assert halo >= J
    c = halo - J
    out = []
    for a in range(3):
        sl = [slice(halo, -halo)] * 3
        sl[a] = slice(c, U.shape[a] - c)
        out.append(_pass(U[tuple(sl)], dtaps, a, pallas))
    return jnp.stack(out)


# ----------------------------------------------------------------------------- fast path: Pallas forward + hand-coded adjoint
# (2026-11-04, user: "write the Pallas VJP, using hand-coded adjoints and speed boosts wherever possible")
# * every same-size Gaussian pass is pallas_conv.conv_same (masked loads: no padded copy per pass);
# * the last pass of each cascade term is DUAL: it writes the new state v_k AND accumulates c_k v_k into the level potential;
# * the force derivative reads the potential at an offset (pallas_conv.conv_pass, no crop copy);
# * the adjoint is written out, not taped: the transpose of each level's cascade in Horner form
#       u = sum_k c_k v_k, v_k = G_k v_{k-1}   ==>   v0_bar = G_1 (c_1 u_bar + G_2 (c_2 u_bar + ... + G_K (c_K u_bar + vK_bar)))
#   with the addend fused into each term's last pass, so the backward pass costs the forward's passes; transfers transpose exactly
#   (restrict_lagrange = prolong_lagrange^T / 8, both periodic over their arrays), the compensation stencil and the Gaussians are
#   symmetric, pads <-> crops.
def make_fast(sd, n0, s_r=1.2, halos=None, extra_level=1, comp=True, comp_R=4, n_levels_max=2, stream=None):
    """Returns (force, info): force(rho, extra) -> F (3, n0, n0, n0) = D_a [K_S rho + P extra] on the fine core, float32, with a
    custom VJP (the hand-coded transpose, both cotangents). extra on level `extra_level` incl. its halo (info['halos'])."""
    import jax
    from . import pallas_conv as PC
    spec, dtaps = sd
    levels = plan(sd, s_r, n_levels_max)
    L = len(levels)
    H = list(halos or ([24] + [16] * (L - 1)))[:L]
    for l in range(L - 1):
        assert H[l] % 2 == 0 and 2 * H[l + 1] >= H[l] + 6, (l, H)
    n = [n0 // 2 ** l for l in range(L)]
    CT = [None] + [comp_taps(levels[l][0][2] / 2 ** l, comp_R) if (comp and levels[l]) else None for l in range(1, L)]
    dt = tuple(float(v) for v in dtaps)
    J = (len(dt) - 1) // 2
    H0 = H[0]
    assert H0 >= J

    def g3(v, taps, y=None, beta=0.0, dual=False):
        v = PC.conv_same(v, taps, 2)
        v = PC.conv_same(v, taps, 1)
        return PC.conv_same(v, taps, 0, y=y, beta=beta, dual=dual)

    def down_pad(r, l):                          # restricted array (halo H[l] / 2) -> level l + 1 array (halo H[l + 1])
        d = H[l + 1] - H[l] // 2
        return jnp.pad(r, d) if d >= 0 else r[-d:d, -d:d, -d:d]

    def down_pad_T(a, l):
        d = H[l + 1] - H[l] // 2
        return a[d:-d, d:-d, d:-d] if d > 0 else (jnp.pad(a, -d) if d < 0 else a)

    def up_crop(p, l):                           # prolonged level-(l+1) array -> level-l array
        s = 2 * H[l + 1] - H[l]
        m = n[l] + 2 * H[l]
        return p[s:s + m, s:s + m, s:s + m]

    def up_crop_T(a, l):
        s = 2 * H[l + 1] - H[l]
        tot = 2 * (n[l + 1] + 2 * H[l + 1])
        return jnp.pad(a, ((s, tot - s - a.shape[0]),) * 3)

    def potential(rho, extra):
        v = jnp.pad(rho, H0)
        U = []
        for l in range(L):
            u = None
            for taps, c, _ in levels[l]:
                if u is None:
                    v = g3(v, taps)
                    u = c * v
                else:
                    v, u = g3(v, taps, y=u, beta=c, dual=True)
            U.append(u)
            if l + 1 < L:
                v = down_pad(lr.restrict_lagrange(v, 2, 5), l)
                if CT[l + 1] is not None:
                    v = g3(v, CT[l + 1])
        acc = None
        for l in reversed(range(L)):
            u = U[l] if U[l] is not None else jnp.zeros((n[l] + 2 * H[l],) * 3, rho.dtype)
            if l == extra_level and extra is not None:
                u = u + extra
            if acc is not None:
                u = u + up_crop(lr.prolong_lagrange(acc, 2, 5), l)
            acc = u
        return acc

    def potential_T(Ub):
        """(rho_bar, extra_bar) for U_bar on level 0 incl. its halo."""
        ub = [Ub]
        for l in range(L - 1):                   # up-sweep transpose: acc_{l+1}_bar = P^T(embed(acc_l_bar)) = 8 R(embed)
            ub.append(8.0 * lr.restrict_lagrange(up_crop_T(ub[-1], l), 2, 5))
        extra_bar = ub[extra_level] if extra_level < L else None
        sbar = None                              # cotangent of the state entering level l + 1 (from above)
        for l in reversed(range(L)):
            terms = levels[l]
            K = len(terms)
            if sbar is not None:                 # state v_K of level l feeds level l + 1: R, pad, CT, transposed
                if CT[l + 1] is not None:
                    sbar = g3(sbar, CT[l + 1])
                vK_bar = lr.prolong_lagrange(down_pad_T(sbar, l), 2, 5) / 8.0
            else:
                vK_bar = None
            if K == 0:
                sbar = vK_bar
                continue
            cK = terms[-1][1]
            b = cK * ub[l] if vK_bar is None else vK_bar + cK * ub[l]
            for k in range(K - 1, 0, -1):        # b <- c_{k-1} u_bar + G_k b
                b = g3(b, terms[k][0], y=ub[l], beta=terms[k - 1][1])
            sbar = g3(b, terms[0][0])
        return sbar[H0:-H0, H0:-H0, H0:-H0], extra_bar

    # ---- (c) memory audit 2026-11-04: the level-0 cascade STREAMED over x-slabs (2-level pyramid). The pass-by-pass cascade holds
    # three full fine fields (input, output, accumulator: 21 GiB at 1232^3); streamed, only the output buffer (and the caller's input)
    # is full size: each slab of S rows runs the whole level-0 cascade on its rows + an h-row halo, writes its potential rows in place,
    # and restricts its state rows to the coarse level; the prolong-add of the coarse potential is a second slab pass. The transpose
    # is streamed the same way (Horner per slab). Rows outside the level-0 array are forced to 0 after every x-pass (the unstreamed
    # passes zero-pad there); the transfer operators' periodic wrap is reproduced by modular row indices.
    import os as _os
    _st = stream if stream is not None else (int(ENV.get("PYR_STREAM", "-1")))
    P0 = n0 + 2 * H0
    STREAM = (_st > 0 or (_st < 0 and n0 >= 768)) and L == 2
    lev0 = levels[0]
    Rt = sum((len(t_) - 1) // 2 for t_, _, _ in lev0)
    hh = Rt + 6 + ((Rt + 6) % 2)

    def _div(N, target):
        best = None
        for d_ in range(2, N + 1, 2):
            if N % d_ == 0 and d_ <= max(target, 2):
                best = d_
        return best or N

    rows_t = abs(_st) if _st > 0 else 64
    S_f = _div(P0, rows_t)                            # forward slab rows (level-0 frame)
    S_t = _div(n0, rows_t)                            # transpose slab rows (core frame)
    P1 = n[1] + 2 * H[1] if L == 2 else None
    s0 = 2 * H[1] - H0 if L == 2 else None
    dd = H[1] - H0 // 2 if L == 2 else None
    S_c = _div(P1, max(rows_t // 2, 2)) if L == 2 else None

    def _rows(arr, start, length, mod=None):
        """rows [start, start + length) along axis 0: modular (periodic) if mod, else zero outside [0, n)."""
        idx = start + jnp.arange(length)
        if mod is not None:
            return jnp.take(arr, idx % mod, axis=0)
        ok = (idx >= 0) & (idx < arr.shape[0])
        return jnp.take(arr, jnp.clip(idx, 0, arr.shape[0] - 1), axis=0) * ok.astype(arr.dtype)[:, None, None]

    def _g3m(v, taps, rmask, y=None, beta=0.0, dual=False):
        v = PC.conv_same(v, taps, 2)
        v = PC.conv_same(v, taps, 1)
        r = PC.conv_same(v, taps, 0, y=y, beta=beta, dual=dual)
        if dual:
            return r[0] * rmask, r[1]
        return r * rmask

    def potential_stream(rho, extra):
        nS = P0 // S_f

        def body1(carry, k):
            Ub, rf = carry
            a = k * S_f
            prow = a - hh + jnp.arange(S_f + 2 * hh)                     # level-0-frame rows of the slab
            rmask = ((prow >= 0) & (prow < P0)).astype(rho.dtype)[:, None, None]
            X = jnp.pad(_rows(rho, a - hh - H0, S_f + 2 * hh), ((0, 0), (H0, H0), (H0, H0)))
            v, u = X, None
            for taps, c, _ in lev0:
                if u is None:
                    v = _g3m(v, taps, rmask); u = c * v
                else:
                    v, u = _g3m(v, taps, rmask, y=u, beta=c, dual=True)
            Ub = jax.lax.dynamic_update_slice_in_dim(Ub, u[hh:hh + S_f], a, 0)
            r = lr.restrict_lagrange(v[hh - 6:hh + S_f + 6], 2, 5)[3:3 + S_f // 2]
            rf = jax.lax.dynamic_update_slice_in_dim(rf, r, a // 2, 0)
            return (Ub, rf), None
        (Ub, rf), _ = jax.lax.scan(body1, (jnp.zeros((P0,) * 3, rho.dtype), jnp.zeros((P0 // 2, P0 // 2, P0 // 2), rho.dtype)),
                                   jnp.arange(nS))
        v1 = down_pad(rf, 0)
        if CT[1] is not None:
            v1 = g3(v1, CT[1])
        u1 = None
        for taps, c, _ in levels[1]:
            if u1 is None:
                v1 = g3(v1, taps); u1 = c * v1
            else:
                v1, u1 = g3(v1, taps, y=u1, beta=c, dual=True)
        acc = (u1 if u1 is not None else jnp.zeros((P1,) * 3, rho.dtype)) + (extra if extra is not None else 0.0)
        del v1

        def body2(Ub, k):
            a = k * S_f
            g0 = (a + s0) // 2 - 3
            cs = _rows(acc, g0, S_f // 2 + 6, mod=P1)
            pf = lr.prolong_lagrange(cs, 2, 5)[6:6 + S_f, s0:s0 + P0, s0:s0 + P0]
            cur = jax.lax.dynamic_slice_in_dim(Ub, a, S_f, 0)
            return jax.lax.dynamic_update_slice_in_dim(Ub, cur + pf, a, 0), None
        Ub, _ = jax.lax.scan(body2, Ub, jnp.arange(nS))
        return Ub

    def potential_T_stream(Ub):
        nC = P1 // S_c

        def bodyc(u1, k):                                    # ub1 = 8 R(embed_s0(Ub)), coarse rows [c, c + S_c)
            c = k * S_c
            f = _rows(Ub, 2 * c - 6 - s0, 2 * S_c + 12)
            f = jnp.pad(f, ((0, 0), (s0, 2 * P1 - P0 - s0), (s0, 2 * P1 - P0 - s0)))
            r = 8.0 * lr.restrict_lagrange(f, 2, 5)[3:3 + S_c]
            return jax.lax.dynamic_update_slice_in_dim(u1, r, c, 0), None
        ub1, _ = jax.lax.scan(bodyc, jnp.zeros((P1,) * 3, Ub.dtype), jnp.arange(nC))
        extra_bar = ub1
        terms = levels[1]
        K = len(terms)
        b = terms[-1][1] * ub1
        for k in range(K - 1, 0, -1):
            b = g3(b, terms[k][0], y=ub1, beta=terms[k - 1][1])
        sb = g3(b, terms[0][0])
        if CT[1] is not None:
            sb = g3(sb, CT[1])
        q = down_pad_T(sb, 0)                                # (P0 / 2)^3: vK_bar = P(q) / 8
        del sb, b
        nS = n0 // S_t
        K0 = len(lev0)

        def body0(rb, k):
            a = k * S_t
            f0 = a + H0 - Rt                                 # level-0-frame first row of the slab (even)
            prow = f0 + jnp.arange(S_t + 2 * Rt)
            rmask = ((prow >= 0) & (prow < P0)).astype(Ub.dtype)[:, None, None]
            ubs = _rows(Ub, f0, S_t + 2 * Rt)
            cs = _rows(q, f0 // 2 - 3, (S_t + 2 * Rt) // 2 + 6, mod=P0 // 2)
            vkb = lr.prolong_lagrange(cs, 2, 5)[6:6 + S_t + 2 * Rt] / 8.0 * rmask
            bb_ = vkb + lev0[-1][1] * ubs
            for kk in range(K0 - 1, 0, -1):
                bb_ = _g3m(bb_, lev0[kk][0], rmask, y=ubs, beta=lev0[kk - 1][1])
            sbar = _g3m(bb_, lev0[0][0], rmask)
            return jax.lax.dynamic_update_slice_in_dim(rb, sbar[Rt:Rt + S_t, H0:H0 + n0, H0:H0 + n0], a, 0), None
        rb, _ = jax.lax.scan(body0, jnp.zeros((n0,) * 3, Ub.dtype), jnp.arange(nS))
        return rb, extra_bar

    def deriv(U):
        out = []
        for a in range(3):
            off = tuple(H0 - J if b_ == a else H0 for b_ in range(3))
            out.append(PC.conv_pass(U, dt[::-1], a, (n0,) * 3, off))     # = conv1d_valid(U, dtaps) (a convolution), as force_from
        return jnp.stack(out)

    def deriv_T(Fb):
        """U_bar (level 0 incl. halo) for F_bar: F_a[i] = sum_t w[t] U[off_a + i + t e_a] (w = dt reversed)  =>
        U_bar[off_a + I] = sum_t w[t] Fb[I - t] = the correlation of Fb (zero-padded by J) with dt itself."""
        Ub = jnp.zeros((n0 + 2 * H0,) * 3, Fb.dtype)
        for a in range(3):
            pad = [(0, 0)] * 3
            pad[a] = (J, J)
            g = PC.conv_same(jnp.pad(Fb[a], pad), dt, a)    # length n0 + 2J along a
            sl = [slice(H0, H0 + n0)] * 3
            sl[a] = slice(H0 - J, H0 + n0 + J)
            Ub = Ub.at[tuple(sl)].add(g)
        return Ub

    @jax.custom_vjp
    def force(rho, extra):
        return deriv(potential(rho, extra))

    def f_fwd(rho, extra):
        return force(rho, extra), None

    def f_bwd(_, Fb):
        rb, eb = potential_T(deriv_T(Fb.astype(jnp.float32)))
        return rb, eb

    force.defvjp(f_fwd, f_bwd)

    # 2026-11-04 (memory audit, item 1): the same operator in PIECES, so a caller can take the force ONE COMPONENT AT A TIME
    # (derivative a -> one-channel gather -> next a) and never hold the 3-component fine force: potential(rho, extra) -> U with the
    # hand adjoint potential_T, and per-axis derivatives D_a(U) -> F_a with the per-axis transpose of deriv_T.
    _pot = potential_stream if STREAM else potential
    _potT = potential_T_stream if STREAM else potential_T

    @jax.custom_vjp
    def potential_cv(rho, extra):
        return _pot(rho, extra)

    potential_cv.defvjp(lambda rho, extra: (_pot(rho, extra), None),
                        lambda _, Ub: _potT(Ub.astype(jnp.float32)))

    def _deriv_a(U, a):
        off = tuple(H0 - J if b_ == a else H0 for b_ in range(3))
        return PC.conv_pass(U, dt[::-1], a, (n0,) * 3, off)

    def _deriv_a_T(Fa, a):
        pad = [(0, 0)] * 3
        pad[a] = (J, J)
        g = PC.conv_same(jnp.pad(Fa, pad), dt, a)
        sl = [slice(H0, H0 + n0)] * 3
        sl[a] = slice(H0 - J, H0 + n0 + J)
        return jnp.zeros((n0 + 2 * H0,) * 3, Fa.dtype).at[tuple(sl)].set(g)

    deriv_cv = []
    for a_ in range(3):
        def _mk(a):
            @jax.custom_vjp
            def d(U):
                return _deriv_a(U, a)
            d.defvjp(lambda U: (_deriv_a(U, a), None), lambda _, Fb: (_deriv_a_T(Fb.astype(jnp.float32), a),))
            return d
        deriv_cv.append(_mk(a_))
    def make_deriv_gather(gather1, gather1_pos_vjp=None, scatter1=None):
        """(memory audit (a), 2026-11-04) dg(U, pos) -> (n, 3): F_a = gather1(D_a U, pos) one axis at a time, with ONE custom VJP that
        never holds more than one fine force component: the backward, per axis, recomputes D_a U, takes the position cotangent from it,
        drops it, scatters the force cotangent (the transpose of the gather, linear in the field) and ADDS its transposed derivative into
        a single U-cotangent buffer in place (pallas_conv.conv_acc_into) -- autodiff of the per-axis pieces materialised one full-size
        U-cotangent per axis and summed them (27 GiB at 1184^3). gather1(F (n0^3), pos) -> (n,)."""
        def fwd_cols(U, pos):
            cols = []
            for a in range(3):
                ca = gather1(_deriv_a(U, a), pos)
                if a < 2:
                    U, ca = jax.lax.optimization_barrier((U, ca))
                cols.append(ca)
            return jnp.stack(cols, -1)

        @jax.custom_vjp
        def dg(U, pos):
            return fwd_cols(U, pos)

        def dg_fwd(U, pos):
            return fwd_cols(U, pos), (U, pos)

        def dg_bwd(res, ct):
            U, pos = res
            ct = ct.astype(jnp.float32)
            Ub = jnp.zeros(U.shape, jnp.float32)
            pb = jnp.zeros(pos.shape, pos.dtype)
            rev = dt                                             # deriv_T's correlation taps (see _deriv_a_T)
            for a in range(3):
                Fa = _deriv_a(U, a)
                if gather1_pos_vjp is not None:
                    # the position term while F_a exists; F_a dropped; then the field term as a deposit of the cotangent
                    pb = pb + gather1_pos_vjp(Fa, pos, ct[:, a])
                    del Fa
                    pb, U = jax.lax.optimization_barrier((pb, U))     # (routing ct through it too measured WORSE: 14.6 -> 25.2 GiB)
                    Fb = scatter1(pos, ct[:, a])
                else:
                    Fb, pba = jax.vjp(gather1, Fa, pos)[1](ct[:, a])   # the gather's own VJP: field and position cotangents
                    del Fa
                    pb = pb + pba
                off = tuple(H0 - J if b_ == a else H0 for b_ in range(3))
                Ub = PC.conv_acc_into(Fb.astype(jnp.float32), rev[::-1], a, Ub, off)
                if a < 2:
                    _bm = ENV.get("PYR_DG_BARRIER", "pbU")   # which values the inter-axis barrier carries (memory audit)
                    if _bm == "all":
                        Ub, pb, U = jax.lax.optimization_barrier((Ub, pb, U))
                    elif _bm == "pbU":
                        pb, U = jax.lax.optimization_barrier((pb, U))
            return Ub, pb

        dg.defvjp(dg_fwd, dg_bwd)
        return dg

    info = dict(levels=L, halos=H, sizes=[n[l] + 2 * H[l] for l in range(L)], out_halo=H0, extra_shape=(n[extra_level] + 2 * H[extra_level],) * 3,
                potential_cv=potential_cv, deriv_cv=deriv_cv, make_deriv_gather=make_deriv_gather, stream=STREAM,
                stream_rows=(S_f, S_t, S_c), potential_stream=potential_stream, potential_T_stream=potential_T_stream,
                per_level=[[(round(s, 2), len(t)) for t, _, s in lv] for lv in levels], fine_taps=sum(len(t) for t, _, _ in levels[0]),
                s_r=s_r, comp=comp, potential=potential, potential_T=potential_T, deriv=deriv, deriv_T=deriv_T)
    return force, info
