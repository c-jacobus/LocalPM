"""Follow-up robustness check on prior_symbol_fit.py's Phase-0 negative result: the unconstrained
IRLS fit never actually ENFORCED constraint (1) (Q_loc_symbol(k) > 0 for every representable k) --
it only checked it post-hoc and found it badly violated, non-monotonically vs degree. Before
concluding the bare-polynomial design itself can't reach T1's threshold, check whether a
POSITIVITY-GUARANTEED-BY-CONSTRUCTION parametrization (Markov-Lukacs: any polynomial p(mu) >= 0 on
[-1,1] can be written as p(mu) = A(mu)^2 + (1-mu^2)*B(mu)^2 for polynomials A, B) fits meaningfully
better -- i.e. is the unconstrained fit's own instability the cause of the negative result, or is
2 the target genuinely not representable at this degree regardless of parametrization?

NOTE: this SOS form, if it turns out to be NECESSARY, is a different operator than the doc's own
literal "Q_loc_symbol(k) = sum a_j*lambda_disc(k)^j" (a bare polynomial evaluated via Horner form,
sec 3.4) -- A(mu)^2 + (1-mu^2)*B(mu)^2 is STILL a plain polynomial in mu (hence in lambda_disc) of
the same total degree, so it remains exactly representable via the same p successive stencil
applications (Horner form) once expanded back to a monomial-in-lambda / Chebyshev-in-mu sum -- SOS
is a CONSTRAINT-SATISFYING PARAMETRIZATION of the same object, not a different real-space operator
(unlike an exp(polynomial) form, which would need a matrix exponential, not Horner form, and was
NOT tried for exactly that reason).
"""
import time

import numpy as onp
from scipy.optimize import least_squares

import prior_symbol_fit as P


def chebyshev_eval(coeffs, mu):
    """Evaluate sum_i coeffs[i]*T_i(mu) via the same recurrence as prior_symbol_fit.py."""
    if len(coeffs) == 1:
        return coeffs[0] * onp.ones_like(mu)
    t0, t1 = onp.ones_like(mu), mu
    total = coeffs[0] * t0 + coeffs[1] * t1
    for i in range(2, len(coeffs)):
        t0, t1 = t1, 2 * mu * t1 - t0
        total = total + coeffs[i] * t1
    return total


def sos_residual(params, mu, log_target, m_a, m_b):
    alpha = params[:m_a]
    beta = params[m_a:m_a + m_b]
    A = chebyshev_eval(alpha, mu)
    B = chebyshev_eval(beta, mu) if m_b > 0 else onp.zeros_like(mu)
    p = A ** 2 + (1.0 - mu ** 2) * B ** 2
    p = onp.clip(p, 1e-300, None)
    return onp.log(p) - log_target


def fit_sos(mu, target_lin, degree, seed=0):
    """degree must be even: p(mu) = A(mu)^2 + (1-mu^2)*B(mu)^2, deg(A)<=degree/2, deg(B)<=degree/2-1."""
    assert degree % 2 == 0
    m = degree // 2
    m_a, m_b = m + 1, m  # number of Chebyshev coefficients for A (deg m), B (deg m-1)

    scale = float(onp.sqrt(onp.exp(onp.mean(onp.log(target_lin)))))
    rng = onp.random.default_rng(seed)
    x0 = onp.concatenate([
        onp.array([scale] + [0.0] * (m_a - 1)),
        rng.normal(scale=scale * 0.01, size=m_b),
    ])
    log_target = onp.log(target_lin)
    res = least_squares(sos_residual, x0, args=(mu, log_target, m_a, m_b),
                        method="lm", max_nfev=2000)
    return res


def main():
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()
    kx, ky, kz = P.build_k_grid()
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from hyppm.kernelsplit import lambda_disc
    lam = onp.asarray(lambda_disc([jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz)], P.DX))
    print(f"grid ready, {time.time()-t0:.1f}s", flush=True)

    for degree, k_split in [(24, 0.04), (12, 0.04), (24, 0.02)]:
        mask = (kmag.reshape(-1) >= k_split) & (kmag.reshape(-1) <= P.K_NYQ_FINE)
        kmag_f, lam_f = kmag.reshape(-1)[mask], lam.reshape(-1)[mask]
        mu_full = lam_f * P.DX ** 2 / 6.0 + 1.0
        p_t_full = p_target_fn(kmag_f)
        target_full = 1.0 / p_t_full

        # subsample for the nonlinear solve (LM Jacobian is O(N*params) -- keep N manageable)
        rng = onp.random.default_rng(0)
        n_sub = min(200_000, mu_full.size)
        idx = rng.choice(mu_full.size, size=n_sub, replace=False)
        mu_sub, target_sub = mu_full[idx], target_full[idx]

        res = fit_sos(mu_sub, target_sub, degree)
        m = degree // 2
        alpha, beta = res.x[:m + 1], res.x[m + 1:]

        # evaluate on the FULL masked grid (not just the subsample) for an honest residual report
        A_full = chebyshev_eval(alpha, mu_full)
        B_full = chebyshev_eval(beta, mu_full) if m > 0 else onp.zeros_like(mu_full)
        q_full = A_full ** 2 + (1.0 - mu_full ** 2) * B_full ** 2
        ratio = 1.0 / (q_full * p_t_full)
        max_resid = float(onp.max(onp.abs(ratio - 1.0)))
        n_neg = int(onp.sum(q_full <= 0))  # should be EXACTLY 0 by construction -- verify, not assume

        m_half = kmag_f <= P.K_NYQ_FINE / 2
        max_resid_half = float(onp.max(onp.abs(ratio[m_half] - 1.0)))

        print(f"degree={degree} k_split={k_split}: SOS fit converged={res.success} "
             f"cost={res.cost:.4e} nfev={res.nfev}", flush=True)
        print(f"  max|resid|(k<=Nyq/2)={max_resid_half:.4e}  max|resid|(k<=Nyq)={max_resid:.4e}  "
             f"n_positivity_violations={n_neg} (should be 0 by construction)", flush=True)

    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
