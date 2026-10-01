"""Coarse-level operator, route as registered in FFT_FREE_IC_LPT.md sec 2.6 / gate G5: a rational
function of the coarse Laplacian, sum_j r_j (beta_j - L)^{-1}, with real screening poles for the
smooth IR part and complex-conjugate pairs for BAO, each solve by a FIXED number of multigrid
V-cycles (never a tolerance -- hazard H6).

    fit_rational(...)     -- variable-projection fit: fixed log-spaced real poles, optimised
                             complex pairs, residues by 1/T-weighted linear least squares.
    mg_solve(...)         -- geometric multigrid on a periodic grid for (beta - L) u = f, 7-point L,
                             weighted-Jacobi smoothing, full weighting / trilinear transfers.
                             Complex beta is solved in complex arithmetic (equivalent to the 2x2
                             real block system of the plan). Linear in f for a fixed cycle count.

G5 measured (FFT_FREE_IC_RESULTS.md) that BAO cannot be carried this way: the fitted pairs land at
Re(beta) < 0 (indefinite Helmholtz), which is structural -- a wiggle in k of frequency q needs a
pole near k = q, i.e. beta ~ -q^2 -- and multigrid on those shifts does not contract. See
`multilevel.py` for the coarse operator actually used.
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp
from scipy.optimize import least_squares


# ----------------------------------------------------------------------------- rational fit
def _design(s, breal, bcx):
    cols = [1.0 / (s[:, None] + breal[None, :])]
    for b in bcx:
        z = 1.0 / (s + b)
        cols += [(2 * z.real)[:, None], (-2 * z.imag)[:, None]]
    return onp.hstack(cols)


def fit_rational(k, f, T, per_decade=4, n_pairs=0, n_starts=6, s_pad=100.0, seed=0):
    """Fit f(k) ~ sum_j a_j/(k^2 + b_j) + sum_p 2 Re[c_p/(k^2 + beta_p)] minimising
    max_k |err|/T(k) approximately (least squares on err/T, reported as max). Returns dict with
    real poles b, complex poles beta, residues, max_rel_err, and whether every beta has Re > 0."""
    s = k ** 2
    w = 1.0 / T
    lo, hi = s.min() / s_pad, s.max() * s_pad
    breal = onp.geomspace(lo, hi, int(round(onp.log10(hi / lo) * per_decade)))

    def solve(bcx):
        A = _design(s, breal, bcx) * w[:, None]
        c, *_ = onp.linalg.lstsq(A, f * w, rcond=None)
        return c, A @ c - f * w

    best = dict(max_rel_err=onp.inf)
    if n_pairs == 0:
        c, r = solve([])
        best = dict(max_rel_err=float(abs(r).max()), beta=onp.array([]), coef=c)
    else:
        for t in range(n_starts):
            rng = onp.random.default_rng(seed + t)
            x0 = onp.r_[onp.log(rng.uniform(0.005, 0.05, n_pairs)), rng.uniform(0.02, 0.3, n_pairs)]

            def resid(x):
                return solve((onp.exp(x[:n_pairs]) - 1j * x[n_pairs:]) ** 2)[1]
            o = least_squares(resid, x0, max_nfev=400)
            m = float(abs(o.fun).max())
            if m < best["max_rel_err"]:
                beta = (onp.exp(o.x[:n_pairs]) - 1j * o.x[n_pairs:]) ** 2
                best = dict(max_rel_err=m, beta=beta, coef=solve(beta)[0])
    best.update(b_real=breal, n_real=len(breal), n_pairs=n_pairs,
                all_definite=bool(onp.all(onp.real(best["beta"]) > 0)) if n_pairs else True)
    return best


# ----------------------------------------------------------------------------- multigrid
def _lap7(u, h):
    return (sum(jnp.roll(u, 1, a) + jnp.roll(u, -1, a) for a in range(3)) - 6 * u) / h ** 2


def _restrict_fw(r):
    """Full weighting (tensor [1,2,1]/4 per axis), periodic, factor 2."""
    for a in range(3):
        r = 0.25 * jnp.roll(r, 1, a) + 0.5 * r + 0.25 * jnp.roll(r, -1, a)
        r = jax.lax.slice_in_dim(r, 0, r.shape[a], 2, axis=a)
    return r


def _prolong_tl(e):
    """Trilinear interpolation, periodic, factor 2 (adjoint of full weighting up to 8)."""
    for a in range(3):
        n = e.shape[a]
        odd = 0.5 * (e + jnp.roll(e, -1, a))
        e = jnp.stack([e, odd], axis=a + 1).reshape(e.shape[:a] + (2 * n,) + e.shape[a + 1:])
    return e


def _vcycle(u, f, beta, h, nu=2, omega=0.8, n_coarsest=4):
    D = beta + 6 / h ** 2
    A = lambda v: beta * v - _lap7(v, h)
    for _ in range(nu):
        u = u + omega * (f - A(u)) / D
    if u.shape[0] > n_coarsest:
        rc = _restrict_fw(f - A(u))
        ec = _vcycle(jnp.zeros_like(rc), rc, beta, 2 * h, nu, omega, n_coarsest)
        u = u + _prolong_tl(ec)
    else:
        for _ in range(50):
            u = u + omega * (f - A(u)) / D
    for _ in range(nu):
        u = u + omega * (f - A(u)) / D
    return u


def mg_solve(f, beta, h, n_cycles, nu=2):
    """Fixed-count V-cycles from zero for (beta - L_7) u = f on a periodic cube. Linear in f."""
    dt = jnp.complex128 if jnp.iscomplexobj(beta) or isinstance(beta, complex) else f.dtype
    u = jnp.zeros(f.shape, dt)
    f = f.astype(dt)
    for _ in range(n_cycles):
        u = _vcycle(u, f, beta, h, nu)
    return u


def mg_contraction(n, h, beta, n_cycles=12, nu=2, seed=0):
    """Residual norm after each V-cycle, from a random right-hand side (mean removed)."""
    f = jax.random.normal(jax.random.PRNGKey(seed), (n,) * 3)
    f = f - f.mean()
    dt = jnp.complex128 if isinstance(beta, complex) else f.dtype
    u = jnp.zeros(f.shape, dt)
    fc = f.astype(dt)
    A = lambda v: beta * v - _lap7(v, h)
    cyc = jax.jit(lambda u: _vcycle(u, fc, beta, h, nu))
    norms = [float(jnp.linalg.norm(fc))]
    for _ in range(n_cycles):
        u = cyc(u)
        norms.append(float(jnp.linalg.norm(fc - A(u))))
    return onp.array(norms)
