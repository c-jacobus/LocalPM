"""DESIGN_ladder_and_painting.md sec 7: the one-halo term as NOISE, not signal.

    P_stoch(k, mu) = (1/n_bar) [ 1 + A_1h |u(k; r_s)|^2 D(k mu sigma_1h) ]
    u(k; r_s) = 1 / (1 + (k r_s)^2)          # exponential-profile FT
    D(x)      = 1 / (1 + x^2 / 2)            # Lorentzian FoG damping of the 1h term

sec 7.3 names two things that are easy to get wrong, and both are handled here explicitly:

  1. `A_1h` is NOT conjugate -- it enters the per-mode VARIANCE nonlinearly, so it cannot be
     marginalized in closed form. What is true is that it needs no forward-model re-evaluation,
     so it is cheap to sample or Gibbs-update. Nothing here pretends otherwise.
  2. **The log-determinant term is not constant.** With `N` depending on parameters, the Gaussian
     normalization `-0.5 sum_k log N(k, mu)` must be carried; dropping it (the usual shortcut when
     `N` is fixed) biases `A_1h`, `r_s`, `sigma_1h`, and through them sigma_8.

`paint_gate_g4_logdet.py` is the unit test sec 7.3 demands for (2): fit on simulated data with
the term and without it, and show the omission is visibly biased.

CONVENTION. The likelihood is written on the unnormalized rfft of the residual, matching
`heft_p3_1_map_improve.make_loglik_tapered`:

    -2 lnL = sum_k w_H(k) [ |resid_k|^2 / (N_vox P_stoch(k,mu)) + log P_stoch(k,mu) ]

`w_H` is the Hermitian multiplicity (2 for interior rfft modes, 1 on the `kz in {0, Nyq}`
planes), so each REAL degree of freedom contributes one log-det unit -- the same weight that
multiplies the quadratic term, which is what makes the two consistent. The `1/N_vox` on the
quadratic term is Parseval for numpy's unnormalized `rfftn`; the log-det carries no `N_vox`
because it counts modes, not field power.
"""
import numpy as onp
import jax.numpy as jnp


def p_stoch(kmag, mu, n_bar, a_1h, r_s, sigma_1h_mpch):
    """Compound-Poisson stochastic power, sec 7.2. Positive for any non-negative `a_1h`.

    UNITS, and this cost a real bug: `D(k mu sigma_1h)` forms a DIMENSIONLESS product, so
    `sigma_1h` must be a LENGTH in the same units as `1/k` -- comoving Mpc/h -- not the km/s the
    design's config block quotes it in. Passing 400 (km/s) where 4.0 (Mpc/h, its z=0 equivalent)
    belongs makes `D` run down to `2e-5` instead of `0.16`, i.e. it suppresses the one-halo term
    almost everywhere and leaves `sigma_1h` unidentifiable by construction. The parameter is now
    named for its units; use `paint_dispersion.kms_to_mpch` at the call site.
    """
    u2 = 1.0 / (1.0 + (kmag * r_s) ** 2) ** 2
    damp = 1.0 / (1.0 + (kmag * mu * sigma_1h_mpch) ** 2 / 2.0)
    return (1.0 + a_1h * u2 * damp) / n_bar


def draw_stoch_noise(rng, kmag, mu, n_bar, a_1h, r_s, sigma_1h_mpch, res, n_vox_norm=True):
    """A real-space noise field whose rfft power matches `p_stoch`.

    Generated in REAL space via a white draw shaped in Fourier space, then transformed back --
    the construction that cannot produce a non-Hermitian array (this project's own
    `heft_prior.draw_prior_s_hat` lesson: zeroing the imaginary part on the `kz in {0, Nyq}`
    planes is NOT the right constraint and silently halves their power)."""
    g = rng.normal(size=(res, res, res))
    gk = onp.fft.rfftn(g)
    # E|gk|^2 = res^3 for unit-variance real white noise; target E|n_k|^2 = P * res^3 (so that
    # the real-space variance is P summed over modes / res^3 = P * norm). Scale amplitudes.
    amp = onp.sqrt(p_stoch(kmag, mu, n_bar, a_1h, r_s, sigma_1h_mpch))
    return onp.fft.irfftn(gk * amp, s=(res,) * 3, axes=(0, 1, 2))


def neg_loglik_stoch(resid_hat, kmag, mu, w_H, n_vox, n_bar, a_1h, r_s, sigma_1h_mpch,
                     include_logdet=True, taper=None):
    """-lnL for a fixed residual, as a function of the three stochastic parameters."""
    P = p_stoch(kmag, mu, n_bar, a_1h, r_s, sigma_1h_mpch)
    w = w_H if taper is None else w_H * taper ** 2
    quad = jnp.sum(w * jnp.abs(resid_hat) ** 2 / P) / n_vox
    if not include_logdet:
        return 0.5 * quad
    return 0.5 * (quad + jnp.sum(w * jnp.log(P)))


def fit_stoch_params(resid_hat, kmag, mu, w_H, n_vox, n_bar, include_logdet=True,
                     x0=(1.0, 0.2, 4.0), taper=None, fixed=None):
    """Fit `(A_1h, r_s, sigma_1h)` by Nelder-Mead on the log-parameters.

    Log-parameterization keeps all three positive without a clamp (the same reason sec 6.3 uses
    softplus rather than `max()`), and Nelder-Mead because the objective is cheap, 3-dimensional,
    and needs no gradient -- there is no forward model inside it."""
    from scipy.optimize import minimize
    rh = onp.asarray(resid_hat)
    kk, mm, ww = onp.asarray(kmag), onp.asarray(mu), onp.asarray(w_H)
    if taper is not None:
        ww = ww * onp.asarray(taper) ** 2
    r2 = onp.abs(rh) ** 2

    free = [k for k in ("a_1h", "r_s", "sigma_1h_mpch") if not (fixed or {}).get(k)]
    full = dict(a_1h=x0[0], r_s=x0[1], sigma_1h_mpch=x0[2])
    full.update({k: v for k, v in (fixed or {}).items() if v})

    def unpack(lp):
        d = dict(full)
        d.update({k: float(onp.exp(v)) for k, v in zip(free, lp)})
        return d["a_1h"], d["r_s"], d["sigma_1h_mpch"]

    def obj(lp):
        a, rs, sg = unpack(lp)
        P = p_stoch(kk, mm, n_bar, a, rs, sg)
        v = onp.sum(ww * r2 / P) / n_vox
        if include_logdet:
            v = v + onp.sum(ww * onp.log(P))
        return 0.5 * v

    res = minimize(obj, onp.log(onp.asarray([full[k] for k in free], dtype=float)),
                   method="Nelder-Mead",
                   options=dict(xatol=1e-5, fatol=1e-8, maxiter=4000, maxfev=6000))
    a, rs, sg = unpack(res.x)
    return dict(a_1h=float(a), r_s=float(rs), sigma_1h_mpch=float(sg), fun=float(res.fun),
                nit=int(res.nit), success=bool(res.success))
