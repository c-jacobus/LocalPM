"""Potential Gradient Descent (Dai, Feng & Seljak 2018, arXiv:1804.00671) as a PRODUCTION step of the forward model (2026-11-02,
user: "make the PGD a stated default in production forward, with a free alpha"; measurements: REALISTIC_HALO_MODEL 7.57,
P3M_HALO_CORRECTION_DESIGN 11.7, documentation/P3M_VS_PGD_2026-11-02.md).

    x' = x + alpha S(x),     S = grad[ K (*) delta ],     K(k) = O_l(k) O_s(k) / k^2,   O_l = exp(-k_l^2 / k^2),  O_s = exp(-k^4 / k_s^4)

(the paper's S = -alpha grad[O_l O_s phi] with grad^2 phi = delta, DISCO-DJ normalisation; alpha multiplies grad phi in Mpc/h, so the
paper's alpha_PM = alpha / (1.5 Omega_m)). delta is the CIC deposit of the particles being displaced, on the chunk's own open mesh.
FFT-free, chunk-local (CLAUDE.md: no spectral derivatives, no FFTs in the chunk): K is fitted ONCE as a Gaussian sum (gauss_fit.fit_operator,
the convf short-range machinery) and applied with short_range_gsum.force_open_potential -- the separable zero-padded Gaussian passes
plus the band-limited derivative taps, with its explicit adjoint -- then CIC-gathered at the particles. Every piece is linear in delta
and differentiable in the positions through the deposit and the gather (plain jax.vjp composes them; the Gaussian passes carry no tape).
alpha is a TRACED scalar (free nuisance: fit, profile or sample it); the band (k_l, k_s) is fixed per run and pinned.

Calibration (same spacing dx = 1.95, k_l 0.35, k_s 1.6): alpha 0.015 flattens the z = 0 matter power to k = 1 within 1% on Quijote fid512
for a 3-14% loss in 1 - r; the Abacus z = 0.2 state of REALISTIC_HALO_MODEL 7.57 needs 0.1 (its deficit is larger and PGD's response
saturates) -- alpha is state-dependent, which is why it is free. Default alpha0 = 0.015: under-displacing costs nothing, over-displacing
costs phases.
"""
from __future__ import annotations

import numpy as onp
import jax.numpy as jnp

from ..ic import gauss_fit as gf
from ..ic import sepconv as sc
from .split import short_range_gsum as SR

K_L, K_S, ALPHA0 = 0.35, 1.6, 0.015


def kernel_k(k, k_l=K_L, k_s=K_S):
    """K(k) = O_l O_s / k^2 (k > 0)."""
    k = onp.asarray(k, float)
    return onp.where(k > 0, onp.exp(-k_l ** 2 / onp.where(k > 0, k, 1.0) ** 2) * onp.exp(-(k ** 4) / k_s ** 4) / onp.where(k > 0, k, 1.0) ** 2, 0.0)


def fit_kernel(h, k_l=K_L, k_s=K_S, band_frac=0.65, k_lo=None, tol=1e-3, J=10, sigma_max_over_kl=6.0, k_tight=None, w_low=0.1):
    """-> (sd, info): sd = (FineSpec, derivative taps) for short_range_gsum.force_{open,periodic}_potential; the Gaussian sum fits
    K(k) over [k_lo, band_frac pi / h] with mixed-sign coefficients (K vanishes at k -> 0 and peaks near k_l, which no non-negative
    sum of Gaussians can do). gauss_fit's error is RELATIVE, so the band must stop where K is still finite in float: k_lo defaults to
    k_l / 3 (K = 1.2e-4 of its peak there; at the box scale K underflows to 0 and the fit's matrix is inf); below k_tight (= k_l / 1.75)
    the relative tolerance is loosened by 1 / w_low (the kernel is < 1% of its peak there: absolute errors stay negligible). What the
    sum does below k_lo is measured by gate_pgd_kernel.py (fit vs the exact FFT kernel per band), not assumed."""
    from ..ic import synthesis as sy
    kb = band_frac * onp.pi / h
    k_lo = k_lo or k_l / 3.0
    k_tight = k_tight or k_l / 1.75
    fit = gf.fit_operator("delta", k_lo, kb, h, gf.load_pk(), sigma_min_h=0.6, sigma_max=sigma_max_over_kl / k_l, nonneg=False,
                          tol=tol, kband=kb, k_tight=k_tight, w_low=w_low, target_fn=lambda k: kernel_k(k, k_l, k_s))
    dummy = gf.FitResult("phi", fit.k_lo, fit.k_hi, fit.h, fit.trunc, fit.nonneg, onp.asarray(fit.sigmas[:1]), onp.zeros(1), 0.0, 0.0, fit.kband)
    spec = sc.make_spec(fit, dummy)
    dtaps = sy.deriv_taps(h, kb, J)
    c = onp.asarray(fit.coeffs)
    info = dict(k_l=k_l, k_s=k_s, h=h, k_lo=k_lo, k_hi=kb, n_terms=int(len(c)), sigmas=[float(s) for s in fit.sigmas], coeffs=[float(v) for v in c],
                err_avg=float(fit.err_avg), err_all=float(fit.err_all), halo=int(spec.halo), kappa=float(onp.abs(c).sum() / max(abs(c.sum()), 1e-30)))
    return (spec, dtaps), info


def displacement_field_open(delta, sd):
    """(3, L, L, L) = grad[K (*) delta] on an OPEN mesh (delta = 0 beyond it); explicit adjoint inside."""
    return SR.force_open_potential(delta, sd)


def displacement_field_periodic(delta, sd):
    return SR.force_periodic_potential(delta, sd)


def shift(x, alpha, delta_fn, gather_fn, sd, periodic=False):
    """x' = x + alpha gather(grad[K (*) delta(x)], x). delta_fn(x) -> (L, L, L) overdensity of the particles; gather_fn(F3, x) -> (n, 3)."""
    F = displacement_field_periodic(delta_fn(x), sd) if periodic else displacement_field_open(delta_fn(x), sd)
    return x + jnp.asarray(alpha, x.dtype) * gather_fn(F, x)


# ============================================================================== multi-band bank (2026-11-05)
# User (2026-11-05): "calibrating the likelihood and sampler so we can use in the loop PGD instead of T(k), allow for the same spectral
# flexibility without actually passing the field through T(k), use no FFTs". The in-loop force becomes a k-SHAPED extra gravity:
#     S_g(x) = grad[ K_g (*) delta ],   K_g(k) = sum_j g_j K_j(k),   K_j(k) = b_j(k) O_s(k) / k^2,
# with b_j a smooth partition of unity in ln k (so g_j = the fractional extra gravity in band j, g_j = g for all j = one broad band).
# Every K_j is fitted on ONE shared set of Gaussian widths, so K_g = sum_i (sum_j g_j C_ji) G_sigma_i: the whole k-shaped gain costs
# exactly one Gaussian-sum synthesis per evaluation -- the same as single-band PGD -- with the gains a TRACED vector (free nuisance).
# FFT-free (separable Gaussian passes + band-limited derivative taps); plain autodiff through the passes gives d/d(gains) and d/d(delta).

def band_weights(k, edges, k_lo, width=0.35):
    """b_j(k): smoothstep partition of unity in ln k (transition half-width `width` in ln k around each edge), times a low cut
    exp(-(k_lo/k)^2) on the whole set (the bank does nothing at the box scale)."""
    k = onp.asarray(k, float)
    lk = onp.log(onp.maximum(k, 1e-12))

    def up(e):                                            # 0 below e, 1 above, smoothstep over [ln e - w, ln e + w]
        t = onp.clip((lk - onp.log(e) + width) / (2 * width), 0.0, 1.0)
        return t * t * (3 - 2 * t)
    s = [up(e) for e in edges]
    b = [1.0 - s[0]] + [s[i] - s[i + 1] for i in range(len(edges) - 1)] + [s[-1]]
    low = onp.where(k > 0, onp.exp(-(k_lo / onp.where(k > 0, k, 1.0)) ** 2), 0.0)
    return onp.stack(b) * low


def fit_band_bank(h, edges=(0.08, 0.15, 0.25, 0.4, 0.65), k_lo=0.03, k_s=K_S, band_frac=0.65, width=0.35, sigma_max=40.0,
                  ratio=2 ** 0.25, trunc=4.0, ridge=1e-4, J=10, n_k=240, n_dir=24, k_fit_hi=1.0):
    """-> bank dict: sigmas, g_taps (shared), dtaps, C (n_band, n_sigma) with K_j ~ sum_i C_ji G_i, halo, and fit diagnostics.
    Least squares on the exact discrete 3-D symbols (gauss_fit.basis_3d, n_dir directions) in the 'fraction of gravity' metric:
    min sum_k |k^2 (B c)(k) - b_j(k) O_s(k)|^2 over k in [k_lo / 2, k_fit_hi pi / h], ridge-regularised (scaled columns)."""
    kb = band_frac * onp.pi / h
    sig = 0.6 * h * ratio ** onp.arange(int(onp.floor(onp.log(sigma_max / (0.6 * h)) / onp.log(ratio))) + 1)
    kk = onp.geomspace(k_lo / 2, k_fit_hi * onp.pi / h, n_k)   # to the axis Nyquist (1.6: the separable sum cannot also hold the cube corners)
    Bd, _ = gf.basis_3d(kk, sig, h, gf.fibonacci_dirs(n_dir), trunc, kb)        # (nk, nd, M)
    A = (kk[:, None, None] ** 2 * Bd).reshape(-1, len(sig))
    sc_ = onp.sqrt((A ** 2).sum(0)); An = A / sc_
    bw = band_weights(kk, edges, k_lo, width) * onp.exp(-(kk / k_s) ** 4)[None]
    C, err = [], []
    for j in range(len(bw)):
        y = onp.repeat(bw[j], len(gf.fibonacci_dirs(n_dir)))
        c = onp.linalg.solve(An.T @ An + ridge * onp.eye(len(sig)), An.T @ y) / sc_
        C.append(c); err.append(float(onp.abs(A @ c - y).max()))
    C = onp.array(C)
    g_taps = tuple(tuple(gf.gauss_stencil(s, h, trunc, kb)[1].tolist()) for s in sig)
    from ..ic import synthesis as sy
    dtaps = sy.deriv_taps(h, kb, J)
    halo = max((len(t) - 1) // 2 for t in g_taps)
    tot = A @ C.sum(0) - onp.repeat(bw.sum(0), n_dir)
    return dict(h=h, edges=tuple(edges), k_lo=k_lo, k_s=k_s, width=width, sigmas=tuple(float(s) for s in sig), g_taps=g_taps,
                dtaps=dtaps, C=C, halo=int(halo), kb=kb, max_err=err, max_err_sum=float(onp.abs(tot).max()),
                kappa=float(onp.abs(C.sum(0)).sum() / max(abs(C.sum()), 1e-30)))


def _bank_potential(rho_p, bank, coef, halo, out_shape):
    u = jnp.zeros(out_shape, rho_p.dtype)
    for i, g in enumerate(bank["g_taps"]):
        A = sc.conv1d_fast_pgd(rho_p, g, 2)
        B = sc.conv1d_fast_pgd(A, g, 1)
        u = u + coef[i] * sc._crop_to(sc.conv1d_fast_pgd(B, g, 0), out_shape)
    return u


def bank_displacement_periodic(delta, bank, gains):
    """(3, n, n, n) = grad[K_g (*) delta], periodic; gains (n_band,) traced."""
    from .split.short_range_gsum import _deriv_periodic
    coef = jnp.asarray(gains, delta.dtype) @ jnp.asarray(bank["C"], delta.dtype)
    u = _bank_potential(jnp.pad(delta, bank["halo"], mode="wrap"), bank, coef, bank["halo"], delta.shape)
    return jnp.stack([_deriv_periodic(u, bank["dtaps"], a) for a in range(3)])


def bank_displacement_open(delta, bank, gains):
    """(3, n, n, n) = grad[K_g (*) delta] on an OPEN mesh (delta = 0 beyond it)."""
    from .split.short_range_gsum import _deriv_open
    coef = jnp.asarray(gains, delta.dtype) @ jnp.asarray(bank["C"], delta.dtype)
    u = _bank_potential(jnp.pad(delta, bank["halo"]), bank, coef, bank["halo"], delta.shape)
    return jnp.stack([_deriv_open(u, bank["dtaps"], a) for a in range(3)])


def fit_filter_bank(h, edges=(0.08, 0.15, 0.25, 0.4), k_lo=0.03, k_s=K_S, band_frac=0.65, width=0.35, sigma_max=40.0,
                    ratio=2 ** 0.25, trunc=4.0, ridge=1e-4, n_k=240, n_dir=24, k_fit_hi=1.0):
    """The same shared-width Gaussian-sum bank, but each member a plain band FILTER B_j(k) = b_j(k) O_s(k) (no 1/k^2, no gradient):
    for a displacement / velocity counterterm on the Lagrangian lattice, Psi -> Psi + sum_j h_j B_j (*) Psi (2026-11-05)."""
    kb = band_frac * onp.pi / h
    sig = 0.6 * h * ratio ** onp.arange(int(onp.floor(onp.log(sigma_max / (0.6 * h)) / onp.log(ratio))) + 1)
    kk = onp.geomspace(k_lo / 2, k_fit_hi * onp.pi / h, n_k)
    Bd, _ = gf.basis_3d(kk, sig, h, gf.fibonacci_dirs(n_dir), trunc, kb)
    A = Bd.reshape(-1, len(sig)); sc_ = onp.sqrt((A ** 2).sum(0)); An = A / sc_
    bw = band_weights(kk, edges, k_lo, width) * onp.exp(-(kk / k_s) ** 4)[None]
    C, err = [], []
    for j in range(len(bw)):
        y = onp.repeat(bw[j], n_dir)
        c = onp.linalg.solve(An.T @ An + ridge * onp.eye(len(sig)), An.T @ y) / sc_
        C.append(c); err.append(float(onp.abs(A @ c - y).max()))
    g_taps = tuple(tuple(gf.gauss_stencil(s, h, trunc, kb)[1].tolist()) for s in sig)
    return dict(h=h, edges=tuple(edges), k_lo=k_lo, sigmas=tuple(float(s) for s in sig), g_taps=g_taps, C=onp.array(C),
                halo=int(max((len(t) - 1) // 2 for t in g_taps)), kb=kb, max_err=err)


def bank_filter_periodic(f, bank, gains):
    """(n, n, n) = (sum_j g_j B_j) (*) f, periodic, FFT-free."""
    coef = jnp.asarray(gains, f.dtype) @ jnp.asarray(bank["C"], f.dtype)
    return _bank_potential(jnp.pad(f, bank["halo"], mode="wrap"), bank, coef, bank["halo"], f.shape)


def make_bank_open(bank):
    """(2026-11-06, lightcone port) the bank force grad[K_g (*) delta] on an OPEN mesh as a custom_vjp of (delta, gains) with the EXPLICIT
    adjoint (no tape through the 2 x n_sigma separable passes, which plain autodiff would store per step of the reverse N-body scan):
        d delta = -S_g (div g)                 (S_g symmetric with zero padding, D antisymmetric: short_range_gsum._pot_adjoint_open's form)
        d gains = C <v, G_i delta>_i,  v = -div g   (one more synthesis pass, accumulated per Gaussian as scalars)."""
    import jax
    from .split.short_range_gsum import _deriv_open
    halo, Cm = bank["halo"], onp.asarray(bank["C"])

    def lin(delta, gains):
        return bank_displacement_open(delta, bank, gains)

    @jax.custom_vjp
    def op(delta, gains):
        return lin(delta, gains)

    def fwd(delta, gains):
        return lin(delta, gains), (delta, gains)

    def bwd(res, g):
        delta, gains = res
        v = -sum(_deriv_open(g[a], bank["dtaps"], a) for a in range(3))
        coef = gains.astype(delta.dtype) @ jnp.asarray(Cm, delta.dtype)
        dd = _bank_potential(jnp.pad(v, halo), bank, coef, halo, delta.shape)
        dp = jnp.pad(delta, halo); dc = []
        for gt in bank["g_taps"]:
            A = sc.conv1d_fast_pgd(dp, gt, 2); B = sc.conv1d_fast_pgd(A, gt, 1)
            dc.append(jnp.sum(v * sc._crop_to(sc.conv1d_fast_pgd(B, gt, 0), delta.shape), dtype=jnp.float64))
        dg = (jnp.asarray(Cm, jnp.float64) @ jnp.stack(dc)).astype(gains.dtype)
        return dd, dg
    op.defvjp(fwd, bwd)
    return op
