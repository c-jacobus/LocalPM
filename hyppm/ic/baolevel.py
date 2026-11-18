"""The BAO level of the FFT-free ICs (2026-11-16, user: "build this as outlined and gate against FFT-based CAMB").

A sum of centred Gaussians cannot follow the baryon acoustic oscillation of a Boltzmann-code spectrum, and the coarse level (4x the
grid spacing) only carries it below its own Nyquist frequency (0.40 / 0.20 / 0.10 h/Mpc at 512 / 256 / 128 per Gpc/h). The
oscillation has a FIXED physical size, so it gets its own level at a fixed physical spacing (7.8125 Mpc/h whatever the tier):

    T(k) = T_bb(k) + T_bao(k)
    T_bao   = the oscillation: in real space a shell-like kernel K_bao(r) at 60-150 Mpc/h. DEFINED in real space: the transform of
              sqrt(P) - sqrt(P_dewiggled), windowed to r <= r_out (cos^2 taper from r_in) with its monopole removed. So K_bao is
              exactly compact, T_bao(0) = 0, and its potential kernel (T_bao / k^2) is compact too (Newton's theorem).
    T_bb    = T - T_bao: the broadband, smooth by construction -- what the fine Gaussians and the coarse level are fitted to.

The level: restrict the noise to the 7.8125 Mpc/h grid (coif3, log2(F_b) levels; none at 128 per Gpc/h), convolve with the tabulated
radial kernel (density) and with its potential kernel, prolong; Psi's part is the band-optimised derivative of the prolonged potential
(as the coarse level's). Kernels are fitted on the lattice's exact discrete symbol over its whole Brillouin zone, like the coarse
level's K_B (multilevel.fit_coarse), with no pole part. Applied in Tucker form (rank 12 reproduces the full kernel: measured).
"""
from __future__ import annotations

import numpy as onp

H_BAO = 1000.0 / 128           # 7.8125 Mpc/h: Nyquist 0.402 h/Mpc, above which the oscillation is < 0.3% of T


def _j0(x):
    return onp.sinc(x / onp.pi)


def split(pk, pk_smooth, r_in=150.0, r_out=200.0, k_max=1.2, n_k=6000, dr=0.5):
    """-> dict(t_bao(k), pk_bb(k), r, K): the oscillation's transfer function (in sqrt(P) units, i.e. times h^-3/2 for a grid) and
    the broadband spectrum P_bb = (sqrt(P) - t_bao)^2. pk: the true spectrum; pk_smooth: a de-wiggled version of it (only its
    oscillation-free shape matters: whatever smooth difference it has from pk outside the window stays in the broadband)."""
    k = onp.linspace(1e-4, k_max, n_k)
    t = onp.sqrt(pk(k)) - onp.sqrt(pk_smooth(k))
    t = t * onp.clip((k_max - k) / (0.3 * k_max), 0.0, 1.0) ** 2            # the oscillation is ~0 well before k_max: close it smoothly
    r = onp.arange(0.0, r_out + dr, dr)
    tr = getattr(onp, "trapezoid", None) or onp.trapz
    K = tr(k[None, :] ** 2 * t[None, :] * _j0(r[:, None] * k[None, :]), k, axis=1) / (2.0 * onp.pi ** 2)
    w = onp.where(r <= r_in, 1.0, onp.cos(0.5 * onp.pi * onp.clip((r - r_in) / (r_out - r_in), 0.0, 1.0)) ** 2)
    Kw = K * w
    Kw = Kw - w * tr(r ** 2 * Kw, r) / tr(r ** 2 * w, r)                     # zero monopole: T_bao(0) = 0, compact potential
    kq = onp.r_[0.0, onp.geomspace(1e-5, 3.0, 4000)]
    tb = 4.0 * onp.pi * tr(r[None, :] ** 2 * Kw[None, :] * _j0(kq[:, None] * r[None, :]), r, axis=1)
    # T_bao / k^2, finite at k -> 0: -(4 pi / 6) int r^4 K dr (second moment)
    tb_k2 = onp.r_[-4.0 * onp.pi / 6.0 * tr(r ** 4 * Kw, r), tb[1:] / kq[1:] ** 2]

    def t_bao(kk):
        return onp.interp(onp.asarray(kk, float), kq, tb, right=0.0)

    def t_bao_over_k2(kk):
        return onp.interp(onp.asarray(kk, float), kq, tb_k2, right=0.0)

    def pk_bb(kk):
        kk = onp.asarray(kk, float)
        return (onp.sqrt(pk(kk)) - t_bao(kk)) ** 2
    return dict(t_bao=t_bao, t_bao_over_k2=t_bao_over_k2, pk_bb=pk_bb, r=r, K=Kw)


def fit_kernel(kind, sp, pk, h, F_b, rmax=200.0, dr=6.0, n_k=260, n_dir=40, n_corner=4000, corner_weight=0.3, passband=True,
               pb_floor=0.5):
    """the BAO level's tabulated kernel on the lattice of spacing F_b h (kind "delta": T_bao; "phi": T_bao / k^2), least squares on
    the lattice's exact discrete symbol over its Brillouin zone, relative to the FULL target (weights 1 / T). -> multilevel.CoarseSpec
    with an empty pole part (apply with `apply`)."""
    from . import gauss_fit as gf, multilevel as ml
    h_lo = F_b * h
    kNc = onp.pi / h_lo
    kmag = onp.geomspace(2 * onp.pi / 6000.0, kNc, n_k)
    dirs = onp.abs(gf.fibonacci_dirs(n_dir))
    kv = (kmag[:, None, None] * dirs[None]).reshape(-1, 3)
    wrow = onp.ones(len(kv))
    rng = onp.random.default_rng(0)
    pts_c = rng.uniform(0, kNc, (4 * n_corner, 3))
    pts_c = pts_c[onp.linalg.norm(pts_c, axis=1) > kmag[-1]][:n_corner]
    kv = onp.r_[kv, pts_c]
    wrow = onp.r_[wrow, corner_weight * onp.ones(len(pts_c))]
    kmg = onp.linalg.norm(kv, axis=1)
    td, tp = gf.targets(kmg, h, pk)
    Tn = td if kind == "delta" else tp
    tgt = (sp["t_bao"](kmg) if kind == "delta" else sp["t_bao_over_k2"](kmg)) / h ** 1.5 * F_b ** -1.5
    # passband compensation (2026-11-16, ic_bao_isolation.py: the level reproduced only 93% of the oscillation at k = 0.3-0.4, BELOW
    # its Nyquist): the noise reaches this lattice through the coif3 restriction and the result leaves through its transpose, so a
    # mode k is multiplied by |S(k)|^2 per axis on the way. The kernel is fitted to the target DIVIDED by that passband (floored at
    # pb_floor: no more than 1 / pb_floor amplification where the filter has nearly closed, i.e. at the lattice's Nyquist).
    pbv = onp.ones(len(kv))
    if passband and F_b > 1:
        from . import restriction as rs_
        L_ = int(round(onp.log2(F_b)))
        for a_ in range(3):
            pbv = pbv * onp.asarray(rs_.passband_1d(kv[:, a_], h, "coif3", L_), float)
        tgt = tgt / onp.maximum(pbv, pb_floor)
    pts, rr, Rc = ml.lattice_ball(rmax, h_lo)
    fns = ml._bspline_basis(rmax, dr)
    phase = onp.cos(kv @ pts.T)
    A = onp.stack([phase @ onp.nan_to_num(f(rr)) for f in fns], -1)
    W = wrow / (Tn * F_b ** -1.5)
    c, *_ = onp.linalg.lstsq(A * W[:, None], tgt * W, rcond=None)
    rel = (A @ c - tgt) / (Tn * F_b ** -1.5)
    nsh = n_k * n_dir
    res_sh = rel[:nsh].reshape(n_k, n_dir)
    kern = onp.zeros((2 * Rc + 1,) * 3)
    idx = onp.round(pts / h_lo).astype(int) + Rc
    kern[idx[:, 0], idx[:, 1], idx[:, 2]] = sum(bj * onp.nan_to_num(f(rr)) for bj, f in zip(c, fns))
    return ml.CoarseSpec(kind, h_lo, F_b, onp.zeros(0), onp.zeros(0), kern, None, float(onp.abs(res_sh.mean(1)).max()),
                         float(max(onp.abs(res_sh).max(), onp.abs(rel[nsh:]).max())), rmax, 0.0)


_TUCKER = {}


def apply(x, spec, rank=12):
    """the kernel on a periodic lattice field (Tucker form by 1-D passes; rank None = the dense 3-D convolution)."""
    from . import multilevel as ml
    if not rank:
        return ml.conv_kernel_periodic(x, spec.kernel)
    key = (id(spec), rank)
    if key not in _TUCKER:
        _TUCKER[key] = ml.tucker_factors(spec.kernel, rank)
    return ml.conv_kernel_tucker(x, _TUCKER[key])


def levels_for(h):
    """coif3 levels between the fine grid and the BAO grid: 2 / 1 / 0 at 512 / 256 / 128 per Gpc/h."""
    F_b = H_BAO / h
    L = int(round(onp.log2(F_b)))
    assert L >= 0 and abs(2 ** L - F_b) < 1e-9, f"grid spacing {h} is not 7.8125 / 2^L"
    return L
