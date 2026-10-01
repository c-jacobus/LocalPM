"""Short-range channel, arms S-G / S-G0 (GRAVITY_SPLIT_SOLVER.md sec 2.3): a Gaussian sum, no solve.

    K_S(k) = T(k) - <R_L(k)>/k^2  ~  sum_m c_m exp(-k^2 sigma_m^2 / 2)
    F_S    = -grad phi_S,  phi_hat_S = -K_S rho_hat   =>   F_hat_S = i k K_S rho_hat

The force is a sum of separable derivative-of-Gaussian passes: exactly the FFT-free IC fine
operator's Psi channel (`hyppm.ic.sepconv`, Psi_hat = i k T_phi eps_hat) with T_phi -> K_S and eps ->
rho. The kernels are fitted by the IC harness unchanged (`gauss_fit.fit_operator`, discrete symbols
over the fine Brillouin zone up to the band edge 0.65 k_Nyq, sigma_min = 0.6 h).

S-G0 (uncompensated, <R_L> -> G_sigma, eps = 0):
    K_S = (1 - G_sigma(k)) / k^2 = int_0^{sigma^2/2} exp(-t k^2) dt
is completely monotone: a positive Gaussian mixture. Measured (G2): all c_m >= 0, kappa_c = 1, 7 terms
for 1e-3 at alpha = 1.8. eps = 0 is PROVISIONAL (production has no eps_soft to inherit; the
effective softening is the fine-grid floor, i.e. the fit's band edge), pending the user's choice.

S-G (compensated): pass `R_L` (a callable |k| -> the measured coherent long-chain response, relative
to 1/k^2) and the fit absorbs the chain's coherent error.
"""
from __future__ import annotations

from functools import partial

import numpy as onp
import jax
import jax.numpy as jnp

from ...ic import gauss_fit as gf
from ...ic import sepconv as sc


def fit_kernel(alpha, h_fine, F=4, eps=0.0, R_L=None, tol=1e-3, k_lo=None, band_frac=0.65,
               nonneg=None):
    """Fit K_S on the IC harness. Returns a FineSpec whose Psi channel is the short-range force."""
    sigma = alpha * F * h_fine
    kb = band_frac * onp.pi / h_fine
    k_lo = k_lo or 2 * onp.pi / 1000.0

    if R_L is None:
        def KS(k):
            return (onp.exp(-0.5 * (k * eps) ** 2) - onp.exp(-0.5 * (k * sigma) ** 2)) / k ** 2
        nonneg = True if nonneg is None else nonneg
    else:
        def KS(k):
            return (onp.exp(-0.5 * (k * eps) ** 2) - R_L(k)) / k ** 2
        nonneg = False if nonneg is None else nonneg
    fit = gf.fit_operator("phi", k_lo, kb, h_fine, gf.load_pk(), sigma_min_h=0.6,
                          sigma_max=2 * sigma, nonneg=nonneg, tol=tol, kband=kb, target_fn=KS)
    dummy = gf.FitResult("delta", fit.k_lo, fit.k_hi, fit.h, fit.trunc, fit.nonneg,
                         onp.asarray(fit.sigmas[:1]), onp.zeros(1), 0.0, 0.0, fit.kband)
    c = onp.asarray(fit.coeffs)
    info = dict(sigma=sigma, n_terms=len(c), sigmas=[float(s) for s in fit.sigmas],
                coeffs=[float(v) for v in c], err_avg=fit.err_avg, err_all=fit.err_all,
                kappa_c=float(onp.abs(c).sum() / c.sum()))
    return sc.make_spec(dummy, fit), info


def _forward(rho, spec):
    return sc.synthesize_periodic(rho, spec, fields=("psi",))["psi"]


def _divergence(g, spec):
    """Adjoint of `_forward`. Under the convolution convention (w * f)(x) = sum_j w_j f(x - j h) the
    transpose flips the taps: Gaussians are symmetric, DoG stencils odd, so (D_i G G)^T = -D_i G G and
    rho_bar = -sum_m c_m sum_i (D_i G_m G_m) g_i. About the forward's cost; no tape."""
    H = spec.halo
    n = g.shape[1:]
    out = jnp.zeros(n, g.dtype)
    gp = [sc.periodic_pad(g[i], H) for i in range(3)]
    for gt, dt, cp in zip(spec.g_taps, spec.d_taps, spec.c_phi):
        if not cp:
            continue
        cv = sc.conv1d_valid
        t0 = cv(cv(cv(gp[0], dt, 0), gt, 1), gt, 2)
        t1 = cv(cv(cv(gp[1], gt, 0), dt, 1), gt, 2)
        t2 = cv(cv(cv(gp[2], gt, 0), gt, 1), dt, 2)
        out = out - cp * sc._crop_to(t0 + t1 + t2, n)
    return out


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def force_periodic(rho, spec):
    """F_S (3, n, n, n) on a periodic fine grid; VJP by the explicit adjoint (divergence form)."""
    return _forward(rho, spec)


def _fp_fwd(rho, spec):
    return _forward(rho, spec), None


def _fp_bwd(spec, _r, g):
    return (_divergence(g, spec),)


force_periodic.defvjp(_fp_fwd, _fp_bwd)


# ----------------------------------------------------------------------------- potential form
# phi-form: fit K_S as a scalar Gaussian sum (the IC harness's "delta" basis, 3 passes per term),
# then ONE band-optimised derivative per component: 3 M + 3 passes instead of 8 M.
def fit_kernel_potential(alpha, h_fine, F=4, eps=0.0, tol=1e-3, k_lo=None, band_frac=0.65, J=10):
    from ...ic import synthesis as sy
    sigma = alpha * F * h_fine
    kb = band_frac * onp.pi / h_fine
    k_lo = k_lo or 2 * onp.pi / 1000.0

    def KS(k):
        return (onp.exp(-0.5 * (k * eps) ** 2) - onp.exp(-0.5 * (k * sigma) ** 2)) / k ** 2
    fit = gf.fit_operator("delta", k_lo, kb, h_fine, gf.load_pk(), sigma_min_h=0.6,
                          sigma_max=2 * sigma, nonneg=True, tol=tol, kband=kb, target_fn=KS)
    dummy = gf.FitResult("phi", fit.k_lo, fit.k_hi, fit.h, fit.trunc, fit.nonneg,
                         onp.asarray(fit.sigmas[:1]), onp.zeros(1), 0.0, 0.0, fit.kband)
    c = onp.asarray(fit.coeffs)
    dtaps = sy.deriv_taps(h_fine, kb, J)
    info = dict(form="potential", sigma=sigma, n_terms=len(c), sigmas=[float(s) for s in fit.sigmas],
                coeffs=[float(v) for v in c], err_avg=fit.err_avg, err_all=fit.err_all,
                kappa_c=float(onp.abs(c).sum() / c.sum()), deriv_J=J)
    return (sc.make_spec(fit, dummy), dtaps), info


def _deriv_periodic(u, taps, axis):
    J = (len(taps) - 1) // 2
    pad = [(0, 0)] * 3
    pad[axis] = (J, J)
    return sc.conv1d_valid(jnp.pad(u, pad, mode="wrap"), taps, axis)


def _pot_forward(rho, sd):
    spec, dtaps = sd
    u = sc.synthesize_periodic(rho, spec, fields=("delta",))["delta"]        # K_S rho
    return jnp.stack([_deriv_periodic(u, dtaps, a) for a in range(3)])       # i k K_S rho


def _pot_adjoint(g, sd):
    """(D_i S)^T = S^T D_i^T = -S D_i  (S symmetric, D odd)."""
    spec, dtaps = sd
    div = sum(_deriv_periodic(g[a], dtaps, a) for a in range(3))
    return -sc.synthesize_periodic(div, spec, fields=("delta",))["delta"]


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def force_periodic_potential(rho, sd):
    return _pot_forward(rho, sd)


force_periodic_potential.defvjp(lambda rho, sd: (_pot_forward(rho, sd), None),
                                lambda sd, _r, g: (_pot_adjoint(g, sd),))
