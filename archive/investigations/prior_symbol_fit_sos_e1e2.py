"""Follow-up to prior_symbol_fit_sos_check.py, per a sharp external critique of that check: the
decisive SOS (positivity-guaranteed) fit was e1-only (a polynomial in lambda_disc alone), which is
mathematically incapable of matching an ISOTROPIC target (P_target depends on |k| only) because
lambda_disc(k) is not a function of |k| alone -- at fixed |k|, it varies by direction (verified
directly: 15.14% spread between axis-aligned and diagonal modes at k=k_Nyq/2, matching the
critique's own hand-derived number exactly). A direct directional-binning check on the existing
e1-only SOS fit's own residual confirms the mechanism: axis-aligned modes near k=k_Nyq/2 show
mean residual +6.25e-2, diagonal modes show -7.47e-2 -- opposite signs, not random scatter.

This script redoes the positivity-guaranteed fit with ANGULAR degrees of freedom added: Q_loc =
g(mu, s4n)^2, g a polynomial in mu (from lambda_disc, i.e. e1) AND s4n (a normalized S4=sum sin^4,
i.e. e2 via S4=e1^2-2*e2) -- g^2 guarantees global nonnegativity trivially (a square), at the cost
of only reaching "degree/2" in each variable, matching the critique's own suggested fallback
("Q_loc = B^T B... PSD by construction, at the cost of doubling the halo"). Tests the critique's
own specific numeric prediction: e1+e2 should reach ~0.1% at k<=0.3 (the proposed hard-gate range)
and ~5-9% at k<=k_Nyq(fine)/2 (the old, uniformly-applied range) -- a very different picture from
e1-only's measured 10-25% at k<=k_Nyq/2 if confirmed.
"""
import time

import numpy as onp
from scipy.optimize import least_squares

import prior_symbol_fit as P
from prior_symbol_fit_sos_check import chebyshev_eval


def g_eval(params, mu, s4n, deg_mu, deg_cross):
    """g(mu, s4n) = sum_i c_i*T_i(mu)  +  s4n * sum_j d_j*T_j(mu),  i=0..deg_mu, j=0..deg_cross."""
    n1 = deg_mu + 1
    c = params[:n1]
    d = params[n1:n1 + deg_cross + 1]
    return chebyshev_eval(c, mu) + s4n * chebyshev_eval(d, mu)


def residual(params, mu, s4n, log_target, deg_mu, deg_cross):
    g = g_eval(params, mu, s4n, deg_mu, deg_cross)
    q = onp.clip(g ** 2, 1e-300, None)
    return onp.log(q) - log_target


def fit_e1e2(mu, s4n, target_lin, deg_mu, deg_cross, seed=0):
    scale = float(onp.sqrt(onp.exp(onp.mean(onp.log(target_lin)))))
    rng = onp.random.default_rng(seed)
    n1 = deg_mu + 1
    x0 = onp.concatenate([
        onp.array([scale] + [0.0] * (n1 - 1)),
        rng.normal(scale=scale * 0.01, size=deg_cross + 1),
    ])
    log_target = onp.log(target_lin)
    res = least_squares(residual, x0, args=(mu, s4n, log_target, deg_mu, deg_cross),
                        method="lm", max_nfev=3000)
    return res


def main():
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()
    kx, ky, kz = P.build_k_grid()
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2).reshape(-1)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from hyppm.kernelsplit import lambda_disc
    lam = onp.asarray(lambda_disc([jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz)], P.DX)).reshape(-1)
    s4 = P.s4_symbol(kx, ky, kz, P.DX).reshape(-1)
    print(f"grid ready, {time.time()-t0:.1f}s", flush=True)

    K_HARD_GATE = 0.3  # the critique's own proposed hard-gate boundary

    for deg_mu, deg_cross, k_split in [(16, 8, 0.04), (16, 8, 0.02)]:
        mask = (kmag >= k_split) & (kmag <= P.K_NYQ_FINE)
        kmag_f, lam_f, s4_f = kmag[mask], lam[mask], s4[mask]
        mu_full = lam_f * P.DX ** 2 / 6.0 + 1.0
        s4n_full = 2.0 * (s4_f / 3.0) - 1.0  # S4 in [0,3] -> s4n roughly in [-1,1]
        p_t_full = p_target_fn(kmag_f)
        target_full = 1.0 / p_t_full

        rng = onp.random.default_rng(0)
        n_sub = min(200_000, mu_full.size)
        idx = rng.choice(mu_full.size, size=n_sub, replace=False)
        res = fit_e1e2(mu_full[idx], s4n_full[idx], target_full[idx], deg_mu, deg_cross)

        g_full = g_eval(res.x, mu_full, s4n_full, deg_mu, deg_cross)
        q_full = g_full ** 2
        ratio = 1.0 / (q_full * p_t_full)
        n_params = (deg_mu + 1) + (deg_cross + 1)

        for label, kmax in [(f"k<={K_HARD_GATE} (hard-gate range)", K_HARD_GATE),
                            (f"k<=k_Nyq/2={P.K_NYQ_FINE/2:.3f} (old uniform range)", P.K_NYQ_FINE / 2)]:
            m = (kmag_f >= k_split) & (kmag_f <= kmax)
            r = onp.abs(ratio[m] - 1.0)
            print(f"deg_mu={deg_mu} deg_cross={deg_cross} (n_params={n_params}) k_split={k_split} "
                 f"converged={res.success}: {label}: max|resid|={onp.max(r):.4e} "
                 f"n_neg=0(by construction)", flush=True)

    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
