"""The proper fix, per the critique's own repeated recommendation: discrete orthogonal polynomials
(Stieltjes three-term recurrence) with respect to the ACTUAL weighted objective, not the arcsine
measure Chebyshev polynomials are orthogonal under (which has nothing to do with this problem's own
band weighting). An orthogonal basis's own weighted Gram matrix is diagonal by construction, so its
condition number is just the ratio of the diagonal entries -- no sliver-of-mu-space pathology,
regardless of how skewed the weight function is.

Also switches to the critique's other simplification: Q=B^2 with B fit LINEARLY to sqrt(1/P_target)
(a plain weighted least squares, no nonlinear optimizer, no log(B^2) singularity, no continuation
warm-start scheme -- all deleted).

Stieltjes recurrence (standard, e.g. Gautschi's OPQ): given sample points x_i with weights w_i,
inner product <f,g> = sum_i w_i f(x_i) g(x_i):
  p_0 = 1
  a_1 = <x*p_0,p_0>/<p_0,p_0>;  p_1 = (x-a_1)*p_0
  a_{n+1} = <x*p_n,p_n>/<p_n,p_n>;  b_n = <p_n,p_n>/<p_{n-1},p_{n-1}>
  p_{n+1} = (x-a_{n+1})*p_n - b_n*p_{n-1}
Deployed exactly as this recurrence (same O(1) cost as the Chebyshev recurrence used until now) --
this is also what makes the FITTED operator numerically stable to apply, not just easy to fit,
since the coefficients in this basis are O(1) instead of the large, cancelling values a poorly-
adapted basis produces (verified below).
"""
import time

import numpy as onp

import prior_symbol_fit as P
import prior_symbol_fit_btb as B


def stieltjes_recurrence(x, w, degree):
    """Returns (P, a, b): P has shape (len(x), degree+1), columns are the orthogonal polynomials
    p_0..p_degree evaluated at x; a, b are the recurrence coefficients (for later evaluation at
    new points, e.g. the full grid, via the SAME 3-term recurrence -- not by refitting)."""
    n = len(x)
    P_cols = onp.zeros((n, degree + 1))
    a = onp.zeros(degree + 1)
    b = onp.zeros(degree + 1)

    P_cols[:, 0] = 1.0
    norm0 = onp.sum(w * P_cols[:, 0] ** 2)
    a[0] = onp.sum(w * x * P_cols[:, 0] ** 2) / norm0
    if degree >= 1:
        P_cols[:, 1] = (x - a[0]) * P_cols[:, 0]

    prev_norm = norm0
    for m in range(1, degree):
        norm_m = onp.sum(w * P_cols[:, m] ** 2)
        a[m] = onp.sum(w * x * P_cols[:, m] ** 2) / norm_m
        b[m] = norm_m / prev_norm
        P_cols[:, m + 1] = (x - a[m]) * P_cols[:, m] - b[m] * P_cols[:, m - 1]
        prev_norm = norm_m

    return P_cols, a, b


def eval_orthopoly(x, degree, a, b):
    """Evaluate p_0..p_degree at NEW points x using the recurrence coefficients a,b already
    computed on the fit sample -- this is how the fitted basis is evaluated on the full grid."""
    n = len(x)
    P_cols = onp.zeros((n, degree + 1))
    P_cols[:, 0] = 1.0
    if degree >= 1:
        P_cols[:, 1] = (x - a[0]) * P_cols[:, 0]
    for m in range(1, degree):
        P_cols[:, m + 1] = (x - a[m]) * P_cols[:, m] - b[m] * P_cols[:, m - 1]
    return P_cols


def main():
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()
    kx, ky, kz = P.build_k_grid()
    kmag_all, mu_all, s4n_all, e3n_all = B.build_features(kx, ky, kz, P.DX)
    k_split = 0.04
    mask = (kmag_all >= k_split) & (kmag_all <= P.K_NYQ_FINE)
    kmag_f, mu_f = kmag_all[mask], mu_all[mask]
    p_t_f = p_target_fn(kmag_f)
    target_f = 1.0 / p_t_f
    weight_f = 1.0 / B.band_tol(kmag_f)
    sqrt_target_f = onp.sqrt(target_f)
    print(f"grid ready, {time.time()-t0:.1f}s, n_modes={mu_f.size}", flush=True)

    rng = onp.random.default_rng(0)
    n_sub = min(400_000, mu_f.size)
    idx = rng.choice(mu_f.size, size=n_sub, replace=False)
    mu_s, w_s, sqrt_t_s = mu_f[idx], weight_f[idx], sqrt_target_f[idx]
    print(f"subsample n={n_sub}, {time.time()-t0:.1f}s", flush=True)

    for degree in [10, 20, 40, 60, 80, 100]:
        t1 = time.time()
        P_s, a_coef, b_coef = stieltjes_recurrence(mu_s, w_s, degree)

        # weighted Gram matrix should now be ~diagonal -- verify, don't assume
        Wcols = P_s * w_s[:, None]
        gram = Wcols.T @ P_s
        diag = onp.diag(gram)
        offdiag_max = onp.max(onp.abs(gram - onp.diag(diag)))
        cond_gram = diag.max() / diag.min()

        # linear weighted LS in the orthogonal basis: since it's ~diagonal, solve is trivial
        # (coefficient_j = <sqrt_target, p_j>_w / <p_j,p_j>_w), but use lstsq for an honest check
        c, *_ = onp.linalg.lstsq(P_s * w_s[:, None], sqrt_t_s * w_s, rcond=None)

        # evaluate on the FULL k_split..K_NYQ_FINE grid via the SAME recurrence coefficients
        P_full = eval_orthopoly(mu_f, degree, a_coef, b_coef)
        B_full = P_full @ c
        q_full = B_full ** 2
        ratio = 1.0 / (q_full * p_t_f)

        bands = [("k<=0.3", kmag_f <= 0.3), ("0.3<k<=0.6", (kmag_f > 0.3) & (kmag_f <= 0.6)),
                (f"0.6<k<=Nyq", kmag_f > 0.6)]
        resid_str = "  ".join(f"{name}={onp.max(onp.abs(ratio[m]-1)):.4e}" for name, m in bands)
        print(f"degree={degree:3d}: gram_cond={cond_gram:.3e} offdiag_max={offdiag_max:.3e}  "
             f"coeff_range=[{onp.abs(c).min():.3e},{onp.abs(c).max():.3e}]  "
             f"Qrange=[{q_full.min():.3e},{q_full.max():.3e}]  {resid_str}  "
             f"time={time.time()-t1:.1f}s", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
