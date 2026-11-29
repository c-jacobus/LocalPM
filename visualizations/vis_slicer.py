"""The 3-D phase-sheet slicer of the visualizations (visualizations/Visualizations.ipynb), as a factory: the code of
make_data_lightcone_cube.py's slicer (2026-11-20/21), unchanged in substance, so new data scripts can use it without copying it.

    S = make_slicer(SURF, C, B, n_r, T, slack=2.0, outer_cut=())
    sel, n = S.preselect(X)                       X: (L, L, L, 3) crossing positions in the slicing frame (L = C + 2 B)
    idx = S.nonzero_cap(sel, jnp.zeros(cap, jnp.int8))
    maps = S.deposit(X, idx[s0:s0 + S.NB], maps)  one batch of S.NB core cells; maps = tuple of (nv, nu) arrays, one per surface

SURF: [(name, normal axis, plane value, (v axis, v0, v1), (u axis, u0, u1), (nv, nu))], map[v, u]. Each Lagrangian core cell is filled
with n_r^3 sub-points by Catmull-Rom interpolation of its 4^3 neighbours (relative to the cell's node, at full float32 precision:
TF32 einsum snapped positions to 4 h^-1 Mpc at 5 h^-1 Gpc); each sub-point (mass 1 / n_r^3 particle) is deposited with CIC on a map,
weighted by a cubic B-spline of its distance to the plane (half-width T / 2, unit integral: rho / rho_bar = sum w dx^3 / pixel area).
Only cells whose 8 corner particles reach a surface (within T + slack) are interpolated. outer_cut: names of surfaces that exclude the
octant x > 0, y < 0, z > 0 (the cut-open cube's outer faces).
"""
from types import SimpleNamespace

import numpy as np
import jax
import jax.numpy as jnp


def make_slicer(SURF, C, B, NR, T, slack=2.0, outer_cut=()):
    u = (np.arange(NR) + 0.5) / NR
    WCR = jnp.asarray(np.stack([(-u ** 3 + 2 * u ** 2 - u) / 2, (3 * u ** 3 - 5 * u ** 2 + 2) / 2, (-3 * u ** 3 + 4 * u ** 2 + u) / 2,
                                (u ** 3 - u ** 2) / 2], -1), jnp.float32)
    # cells per batch: ~16 M sub-points, a power of two (the batches tile the power-of-two index cap)
    NB = 1 << max(0, int(np.log2(max(1, (1 << 24) // NR ** 3))))
    W1 = 1.0 / NR ** 3

    def kern(d):
        h = T / 2
        s = jnp.abs(d) / h
        return jnp.where(s < 1, 2 / 3 - s * s + 0.5 * s ** 3, jnp.where(s < 2, (2 - s) ** 3 / 6, 0.0)) / h

    def octant(x, y, z_):
        return (x > 0) & (y < 0) & (z_ > 0)

    @jax.jit
    def preselect(X):
        def corners(f):
            return jnp.stack([f[B + a:B + a + C, B + b:B + b + C, B + c:B + c + C] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
        mn, mx = [], []
        for d in range(3):
            cs = corners(X[..., d])
            mn.append(jnp.min(cs, 0)); mx.append(jnp.max(cs, 0))
        h = T + slack
        sel = jnp.zeros((C, C, C), bool)
        for name, ax, val, (va, v0, v1), (ua, u0, u1), _ in SURF:
            s = (mn[ax] <= val + h) & (mx[ax] >= val - h) & (mn[va] <= v1 + h) & (mx[va] >= v0 - h) & (mn[ua] <= u1 + h) & (mx[ua] >= u0 - h)
            if name in outer_cut:
                s &= ~((mn[0] > h) & (mx[1] < -h) & (mn[2] > h))
            sel |= s
        return sel, jnp.sum(sel)

    @jax.jit
    def nonzero_cap(sel, cap_dummy):
        return jnp.nonzero(sel.ravel(), size=cap_dummy.shape[0], fill_value=-1)[0]

    def cic_add(mp, fu, fv, w):
        nv, nu = mp.shape
        iu, iv = jnp.floor(fu).astype(jnp.int32), jnp.floor(fv).astype(jnp.int32)
        tu, tv = fu - iu, fv - iv
        flat = mp.ravel()
        for du, wu in ((0, 1 - tu), (1, tu)):
            for dv, wv in ((0, 1 - tv), (1, tv)):
                ju, jv = iu + du, iv + dv
                okk = (ju >= 0) & (ju < nu) & (jv >= 0) & (jv < nv)
                flat = flat.at[jnp.where(okk, jv * nu + ju, 0)].add(jnp.where(okk, w * wu * wv, 0.0))
        return flat.reshape(nv, nu)

    @jax.jit
    def deposit(X, idx, maps):
        good = idx >= 0
        ii = jnp.where(good, idx, 0)
        i, j, k = ii // (C * C) + B, (ii // C) % C + B, ii % C + B
        a = jnp.arange(-1, 3)
        G = X[(i[:, None] + a)[:, :, None, None], (j[:, None] + a)[:, None, :, None], (k[:, None] + a)[:, None, None, :]]
        G0 = G[:, 1, 1, 1][:, None, None, None]
        P = (jnp.einsum("ua,vb,wc,nabcd->nuvwd", WCR, WCR, WCR, G - G0, precision=jax.lax.Precision.HIGHEST)
             + G0[:, :, :, :, None, :].reshape(-1, 1, 1, 1, 3)).reshape(-1, 3)
        g = jnp.repeat(good, NR ** 3)
        cut = octant(P[:, 0], P[:, 1], P[:, 2])
        out = []
        for mp, (name, ax, val, (va, v0, v1), (ua, u0, u1), (nv, nu)) in zip(maps, SURF):
            w = jnp.where(g & ((~cut) if name in outer_cut else True), W1 * kern(P[:, ax] - val), 0.0)
            out.append(cic_add(mp, (P[:, ua] - u0) / (u1 - u0) * nu - 0.5, (P[:, va] - v0) / (v1 - v0) * nv - 0.5, w))
        return tuple(out)

    def slice_all(X, maps):
        """every selected cell of X, in batches: -> (maps, number of cells)"""
        sel, n = preselect(X)
        n = int(n)
        if n:
            cap = max(NB, 1 << int(np.ceil(np.log2(n))))
            idx = nonzero_cap(sel, jnp.zeros(cap, jnp.int8))
            for s0 in range(0, n, NB):
                maps = deposit(X, jax.lax.dynamic_slice(idx, (s0,), (NB,)), maps)
        return maps, n

    return SimpleNamespace(preselect=preselect, nonzero_cap=nonzero_cap, deposit=deposit, slice_all=slice_all, NB=NB, kern=kern)
