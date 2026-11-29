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

from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
from functools import partial

import os as _os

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
# CIC-window compensation of the short-range kernel (2026-11-19; DIFFPM_DESIGN.md section 14, PM_CONVOLUTION_DESIGN.md "CIC-window
# compensation"): "p[:cap]" -- the Gaussian sum is fitted to K_S(k) x < W(k n)^-p >_directions, W = prod_i sinc^2(k n_i h / 2), with
# SIGNED coefficients; "0" = the uncompensated positive fit (production before this date). An operator change, so PINNED per run
# (pm_order.json `sr_cicc`, lightcone_hmc_mosaic.pin_run sets this module variable before the force is built).
SR_CICC = ENV.get("SR_CICC", "0")


def tapered_deriv_taps(h, taps0, spec):
    """EXPERIMENT (2026-11-19, user: remove the Gibbs ringing of the short-range force at 1.5-3 cells; PM_CONVOLUTION_DESIGN.md "Force
    law"): the band-optimised derivative is exact to ~0.75 k_Nyq and then falls to 0 at k_Nyq -- a sharp edge that rings in real space.
    SR_DTAPER = "cos:F" -> the same J, least-squares fitted to i k T(k), T = 1 below F k_Nyq and a cos^2 ramp to 0 at k_Nyq;
    "fd4" -> the 4th-order central difference (5 taps, DISCO-DJ / JaxPM's gradient). Same sign convention as taps0."""
    t0 = onp.asarray(taps0, float)
    J = (len(t0) - 1) // 2
    if spec == "fd4":
        t = onp.zeros_like(t0)
        c = onp.array([1.0, -8.0, 0.0, 8.0, -1.0]) / (12.0 * h)          # f'(0) ~ (f(-2) - 8 f(-1) + 8 f(1) - f(2)) / 12 h
        # match the orientation of taps0: its j > 0 half carries the sign of the +k derivative
        sgn = onp.sign(t0[J + 1])
        t[J - 2:J + 3] = c * sgn * onp.sign(c[3])
        return tuple(t.tolist())
    kind, f = spec.split(":")
    assert kind == "cos", spec
    f = float(f)
    kN = onp.pi / h
    k = onp.linspace(kN / 2000, kN, 2000)
    T = onp.where(k < f * kN, 1.0, onp.cos(0.5 * onp.pi * onp.clip((k - f * kN) / ((1 - f) * kN), 0, 1)) ** 2)
    j = onp.arange(1, J + 1)
    A = 2.0 * onp.sin(k[:, None] * j[None, :] * h)                     # odd stencil: symbol = i sum_j>0 a_j 2 sin(k j h)
    # RELATIVE error (rows / k), plus the exact low-k slope as a hard constraint (sum_j 2 j a_j h = 1): an absolute-error fit left the
    # derivative 0.8% too strong at k -> 0 (first attempt, 2026-11-19), which moved the large-scale power by +0.5%
    Ar, br = A / k[:, None], T
    C_ = (2.0 * j * h)[None, :]
    K = onp.block([[2 * Ar.T @ Ar, C_.T], [C_, onp.zeros((1, 1))]])
    a = onp.linalg.solve(K, onp.concatenate([2 * Ar.T @ br, [1.0]]))[:J]
    sgn = onp.sign(t0[J + 1])
    t = onp.zeros(2 * J + 1)
    t[J + 1:] = sgn * a
    t[:J] = -sgn * a[::-1]
    return tuple(t.tolist())


def soft_widths(S, h_mesh):
    """the soft split applied to the LONG range too (2026-11-20): every far-field Gaussian width S -> sqrt(S^2 + r_s^2), r_s = SR_SOFT cells
    of the force mesh, so the total mesh force is Newton convolved with one Gaussian of r_s (smoothing only the short range left a
    5e-3 force error at 10-25 cells, the split scale)."""
    soft = float(ENV.get("SR_SOFT", "0") or 0)
    S = onp.asarray(S, float)
    return S if soft <= 0 else onp.sqrt(S ** 2 + (soft * h_mesh) ** 2)


def fit_kernel_potential(alpha, h_fine, F=4, eps=0.0, tol=1e-3, k_lo=None, band_frac=0.65, J=10, sig_coef=None):
    from ...ic import synthesis as sy
    sigma = alpha * F * h_fine
    kb = band_frac * onp.pi / h_fine
    k_lo = k_lo or 2 * onp.pi / 1000.0

    def KS0(k):
        return (onp.exp(-0.5 * (k * eps) ** 2) - onp.exp(-0.5 * (k * sigma) ** 2)) / k ** 2
    # EXPERIMENTS (2026-11-19, user: "build and test 1+2"; PM_CONVOLUTION_DESIGN.md "Force law"), defaults = production:
    #  SR_BAND=F    -- fit the short-range Gaussian sum to F k_Nyq instead of band_frac (0.65); the derivative stays band-optimised to 0.65
    #  SR_CICC=p[:c] -- compensate the CIC window inside the short-range kernel: target K_S(k) x < W(k n)^-p >_directions, W = prod_i
    #                  sinc^2(k n_i h / 2) (p = 1: one CIC, the deposit; p = 2: deposit + gather), the factor capped at c (default 3)
    kbf = float(ENV.get("SR_BAND", band_frac)) * onp.pi / h_fine
    _cc = "" if str(SR_CICC) in ("", "0") else str(SR_CICC)
    if _cc:
        _p, _cap = (float(v) for v in (_cc.split(":") + ["3"])[:2])
        _dirs = gf.fibonacci_dirs(96)

        def KS(k):
            k = onp.atleast_1d(k)
            x = 0.5 * h_fine * k[:, None, None] * _dirs[None, :, :]       # (n_k, n_dir, 3)
            W = onp.prod(onp.sinc(x / onp.pi) ** 2, axis=-1)            # numpy sinc(x) = sin(pi x) / (pi x)
            return KS0(k) * onp.minimum(W ** (-_p), _cap).mean(1)
    else:
        KS = KS0
    fit = gf.fit_operator("delta", k_lo, kbf, h_fine, gf.load_pk(), sigma_min_h=0.6,
                          sigma_max=2 * sigma, nonneg=ENV.get("SR_NONNEG", "0" if _cc else "1") == "1", tol=tol, kband=kbf, target_fn=KS)
    # SR_SOFT=r (2026-11-20, P3M_HALO_CORRECTION_DESIGN.md sec 13): the SOFT split -- the short-range mesh kernel times exp(-k^2 r_s^2 / 2),
    # r_s = r cells of this mesh, exactly (each Gaussian's width sigma_j -> sqrt(sigma_j^2 + r_s^2)): the mesh pair force becomes smooth (and
    # nearly independent of the particles' sub-cell positions) below ~3 r_s, where the pair correction then carries the force
    _soft = float(ENV.get("SR_SOFT", "0") or 0)
    if _soft > 0:
        import dataclasses
        fit = dataclasses.replace(fit, sigmas=onp.sqrt(onp.asarray(fit.sigmas, float) ** 2 + (_soft * h_fine) ** 2))
    if sig_coef is not None:           # experiment (2026-11-18): an externally fitted (sigmas, coefficients) set in place of the dictionary fit
        import dataclasses
        fit = dataclasses.replace(fit, sigmas=onp.asarray(sig_coef[0], float), coeffs=onp.asarray(sig_coef[1], float))
    dummy = gf.FitResult("phi", fit.k_lo, fit.k_hi, fit.h, fit.trunc, fit.nonneg,
                         onp.asarray(fit.sigmas[:1]), onp.zeros(1), 0.0, 0.0, fit.kband)
    c = onp.asarray(fit.coeffs)
    #  SR_DBAND=F -- band-optimise the derivative stencil to F k_Nyq (production: band_frac 0.65; same J)
    dtaps = sy.deriv_taps(h_fine, float(ENV.get("SR_DBAND", band_frac)) * onp.pi / h_fine, J)
    if ENV.get("SR_DTAPER", ""):
        dtaps = tapered_deriv_taps(h_fine, dtaps, ENV["SR_DTAPER"])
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


# ----------------------------------------------------------------------------- open (non-periodic) potential form
# The open tile (chunk_hmc_mosaic.make_chunk, G > 0; 2026-10-22, GRAVITY_SPLIT_RESULTS "Is the chunk a periodic sub-box?"):
# the same Gaussian-sum kernel and derivative taps, applied with ZERO padding beyond the mesh (rho = 0 there: the mean
# density with no fluctuation) instead of the periodic wrap. On the mesh the padded Gaussian passes are a symmetric
# operator and the padded derivative an antisymmetric one, so the adjoint keeps _pot_adjoint's form, -S (sum_a D_a g_a),
# with the same zero padding (dot-product test: tests in investigations/lptbc_open_tile_smoke.py).
def _deriv_open(u, taps, axis):
    J = (len(taps) - 1) // 2
    pad = [(0, 0)] * 3
    pad[axis] = (J, J)
    return sc.conv1d_valid(jnp.pad(u, pad), taps, axis)


def _pot_forward_open(rho, sd):
    spec, dtaps = sd
    u = sc.synthesize_fine(jnp.pad(rho, spec.halo), spec, spec.halo, fields=("delta",))["delta"]      # K_S rho, open
    return jnp.stack([_deriv_open(u, dtaps, a) for a in range(3)])


def _pot_adjoint_open(g, sd):
    spec, dtaps = sd
    div = sum(_deriv_open(g[a], dtaps, a) for a in range(3))
    return -sc.synthesize_fine(jnp.pad(div, spec.halo), spec, spec.halo, fields=("delta",))["delta"]


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def force_open_potential(rho, sd):
    """F_S (3, n, n, n) on an OPEN mesh (zero beyond it); VJP by the explicit adjoint, no tape."""
    return _pot_forward_open(rho, sd)


force_open_potential.defvjp(lambda rho, sd: (_pot_forward_open(rho, sd), None),
                            lambda sd, _r, g: (_pot_adjoint_open(g, sd),))


# ----------------------------------------------------------------------------- multilevel open form (2026-10-23)
# PM_CONVOLUTION_DESIGN.md Phase 2: the same fitted kernel, with every Gaussian at least 2 s_ratio_lo cells wide moved off the
# fine mesh onto the coarser levels of hyppm.gravity.split.multilevel_conv (open, zero-padded, quintic transfers); the narrow
# ones keep their fitted band-limited stencils on the fine mesh. One derivative of the summed potential, as before. Plain
# autodiff for now (every piece linear; the explicit adjoint is -S_total (sum_a D_a g_a), as _pot_adjoint_open).
def make_open_multilevel(sd, n, s_ratio_lo=2.5):
    from . import multilevel_conv as MLC
    spec, dtaps = sd
    h = spec.h
    sig = onp.asarray(spec.sigmas, float)
    cd = onp.asarray(spec.c_delta, float)
    wide = (sig >= 2 * s_ratio_lo * h) & (cd != 0.0)
    keep = (~wide) & (cd != 0.0)
    ix = onp.nonzero(keep)[0]
    narrow = sc.FineSpec(h, tuple(spec.sigmas[i] for i in ix), tuple(spec.c_delta[i] for i in ix), tuple(0.0 for _ in ix),
                         tuple(spec.g_taps[i] for i in ix), tuple(() for _ in ix))
    mlc = None
    if wide.any():
        mlc, info = MLC.make(n, h, sig[wide], cd[wide], s_ratio_lo=s_ratio_lo)
    else:
        info = dict(levels=1, per_level=[0])
    info = dict(info, fine_sigmas_h=[float(s / h) for s in sig[keep]], moved_sigmas_h=[float(s / h) for s in sig[wide]],
                fine_taps=int(sum(len(spec.g_taps[i]) for i in ix)), fine_halo=int(narrow.halo))

    # HYPPM_SR_PALLAS=1: the fine-level Gaussian sum by the hand-written kernels (pallas_conv; 2026-10-24); 0 = sepconv's XLA passes
    _gs = list(zip(narrow.g_taps, narrow.c_delta))

    def potential(rho):
        if ENV.get("HYPPM_SR_PALLAS", "0") == "1":
            from . import pallas_conv as PC
            u = PC.potential(jnp.pad(rho, narrow.halo), narrow.halo, _gs)
        else:
            u = sc.synthesize_fine(jnp.pad(rho, narrow.halo), narrow, narrow.halo, fields=("delta",))["delta"]
        if mlc is not None:
            u = u - mlc(rho)                                    # mlc returns -sum_j w_j N_j (*) rho
        return u

    def force(rho):
        u = potential(rho)
        return jnp.stack([_deriv_open(u, dtaps, a) for a in range(3)])
    info["potential"] = potential                               # u = K_S rho; force component a = _deriv_open(u, dtaps, a)
    info["deriv"] = lambda u, a: _deriv_open(u, dtaps, a)
    return force, info
