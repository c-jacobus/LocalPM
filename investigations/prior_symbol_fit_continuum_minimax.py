"""Round-8 fix: fit the CONTINUUM, not the grid, and solve the actual L-infinity objective as a
linear program instead of a multiplicity-weighted least squares.

Two problems the round-7 staged fit hit (prior_symbol_fit_threelevel_staged.py) are both artifacts
of sampling design-matrix rows from GRID MODES rather than the continuum function being fit:
1. Runge phenomenon / the "20-distinct-axis-point wall": the axis ray has few DISTINCT grid points
   in a narrow band at any practical box size (confirmed: 20/41/83 distinct mu at RES=256/512/1024
   -- grows only linearly with box size, never enough for a degree-40 fit without massive
   over-parameterization).
2. A latent correctness bug: fitting to grid modes (k=n*k_F) makes the fitted coefficients depend
   on BOX SIZE (k_F=2*pi/L), but the true symbol relation depends only on k*dx -- a fitted operator
   whose own coefficients change with L is wrong on its face, box size is not a real degree of
   freedom of Q_loc.

Fix: both 1/P_target(k) and the polynomial symbol Q_loc(k) are smooth functions defined at ANY k,
not just grid modes -- sample the FIT DOMAIN directly, at Chebyshev nodes (the optimal minimax
abscissas), independent of any box's own k_F. This kills the Runge problem, the data-scarcity wall,
the box-size dependence bug, and (an incidental win) the O(n_modes) cost of the grid-based normal-
equations sweep -- a few thousand well-chosen rows replace millions of grid points.

Second fix: the L2/L-infinity mismatch (round 7's own diagnosis) is fixed at the objective level,
not by reweighting. B is LINEAR in its own coefficients (Q=B^2, not B, is what carries the
positivity-for-free property) -- minimizing max|B(k)/B_target(k)-1| over a finite sample set is
therefore an honest linear program (one scalar epigraph variable t, two linear inequalities per
row), solved exactly via `scipy.optimize.linprog` (HiGHS), no Markov-Lukacs, no IRLS patch.
max|B/B_target-1| is NOT identical to T1's own max|Q^-1/P_target-1|, but for small deviations
Q^-1/P-1 = (B_target/B)^2-1 ~= -2*(B/B_target-1) -- a linear relationship for the residual sizes
this project cares about, so minimizing the former is an honest, nearly-exact proxy for the latter.

Same three-stage block-triangular structure as prior_symbol_fit_threelevel_staged.py (exact,
Newton-identity-guaranteed): axis ray (e2=e3=0, pure e1) -> face plane (e3=0, +e1^a*e2^b) ->
generic (+e1^a*e2^b*e3^c, c>=1) -- each stage's own continuum sample is drawn ONLY from that
stage's own locus, in the CONTINUUM sense (e.g. "face plane" = s3 EXACTLY 0 by construction of the
sample, not a grid-mode subset), so there is no ambiguity or data starvation in defining it.

Per the round-8 critique's own reversal: NO band-limiting for the fine level (P_eff=P_target
everywhere, unchanged prior spec) -- the fine level's own branch point at s=1 is genuine and
convergence there is algebraic, but the graduated tolerance (1e-1 for the fine level) already
budgets for it; continuum sampling + minimax should bring the measured residual comfortably under
that looser bar without changing what the prior represents.
"""
import time

import numpy as onp
from scipy.optimize import linprog

import prior_symbol_fit as P
from prior_symbol_fit_invariants import angular_monomials

K_SPLIT = 0.04
MONOS = angular_monomials(max_weighted_degree=6, min_weighted_degree=2)
MONOS_FACE = [m for m in MONOS if m[2] == 0]
MONOS_GENERIC = [m for m in MONOS if m[2] >= 1]


def cheb_nodes(a, b, n):
    """n standard Chebyshev (2nd-kind-of-argument, "Chebyshev points of the 1st kind") nodes,
    affinely mapped from [-1,1] to [a,b] -- cluster near BOTH endpoints, the optimal minimax
    abscissa distribution for polynomial approximation on an interval."""
    j = onp.arange(1, n + 1)
    x = onp.cos((2 * j - 1) * onp.pi / (2 * n))
    return 0.5 * (a + b) + 0.5 * (b - a) * x


def k_of_s(s, dx):
    """Inverse of s=sin^2(k*dx/2): k=(2/dx)*arcsin(sqrt(s))."""
    return (2.0 / dx) * onp.arcsin(onp.sqrt(onp.clip(s, 0.0, 1.0)))


def features_from_s(s1, s2, s3, dx):
    e1, e2, e3 = s1 + s2 + s3, s1 * s2 + s1 * s3 + s2 * s3, s1 * s2 * s3
    mu = -(4.0 / dx ** 2) * e1 * dx ** 2 / 6.0 + 1.0
    return e1, e2, e3, mu


def sample_axis(dx, k_lo, k_hi, n_nodes=300):
    s_lo, s_hi = onp.sin(k_lo * dx / 2.0) ** 2, onp.sin(k_hi * dx / 2.0) ** 2
    s1 = cheb_nodes(s_lo, s_hi, n_nodes)
    s2 = onp.zeros_like(s1)
    s3 = onp.zeros_like(s1)
    kmag = k_of_s(s1, dx)  # exact, axis-aligned: k = k1 alone
    return s1, s2, s3, kmag


def sample_face(dx, k_lo, k_hi, n_nodes=60):
    s_hi_full = onp.sin(k_hi * dx / 2.0) ** 2
    nodes = cheb_nodes(0.0, s_hi_full, n_nodes)
    s1g, s2g = onp.meshgrid(nodes, nodes, indexing="ij")
    s1f, s2f = s1g.reshape(-1), s2g.reshape(-1)
    keep_order = s1f >= s2f  # symmetry: (s1,s2) and (s2,s1) give identical invariants
    s1f, s2f = s1f[keep_order], s2f[keep_order]
    k1, k2 = k_of_s(s1f, dx), k_of_s(s2f, dx)
    kmag = onp.sqrt(k1 ** 2 + k2 ** 2)
    inband = (kmag > k_lo) & (kmag <= k_hi)
    s1f, s2f, kmag = s1f[inband], s2f[inband], kmag[inband]
    return s1f, s2f, onp.zeros_like(s1f), kmag


def sample_generic(dx, k_lo, k_hi, n_nodes=28):
    s_hi_full = onp.sin(k_hi * dx / 2.0) ** 2
    nodes = cheb_nodes(0.0, s_hi_full, n_nodes)
    s1g, s2g, s3g = onp.meshgrid(nodes, nodes, nodes, indexing="ij")
    s1f, s2f, s3f = s1g.reshape(-1), s2g.reshape(-1), s3g.reshape(-1)
    keep_order = (s1f >= s2f) & (s2f >= s3f)
    s1f, s2f, s3f = s1f[keep_order], s2f[keep_order], s3f[keep_order]
    k1, k2, k3 = k_of_s(s1f, dx), k_of_s(s2f, dx), k_of_s(s3f, dx)
    kmag = onp.sqrt(k1 ** 2 + k2 ** 2 + k3 ** 2)
    inband = (kmag > k_lo) & (kmag <= k_hi) & (s3f > 0)  # s3f>0 strictly: face plane is stage 2's
    s1f, s2f, s3f, kmag = s1f[inband], s2f[inband], s3f[inband], kmag[inband]
    return s1f, s2f, s3f, kmag


def solve_minimax_lp(design, rhs):
    """min_c,t  t  s.t.  |design@c - rhs| <= t  elementwise -- an honest LP for the L-infinity
    objective (design is linear in c; positivity of Q=B^2 is free regardless of B's own sign, so
    no positivity constraint is needed here for correctness, only for the accuracy objective
    itself). Columns equilibrated first purely for LP numerical conditioning, un-scaled after."""
    col_scale = onp.sqrt(onp.mean(design ** 2, axis=0))
    col_scale = onp.where(col_scale > 0, col_scale, 1.0)
    D = design / col_scale[None, :]
    n, p = D.shape

    # variables: [c_1..c_p, t]; objective: minimize t
    c_obj = onp.zeros(p + 1)
    c_obj[-1] = 1.0
    A_ub = onp.zeros((2 * n, p + 1))
    A_ub[:n, :p] = D
    A_ub[:n, -1] = -1.0
    b_ub = rhs.copy()
    A_ub[n:, :p] = -D
    A_ub[n:, -1] = -1.0
    b_ub = onp.concatenate([rhs, -rhs])

    bounds = [(None, None)] * p + [(0, None)]
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")
    c_eq = res.x[:p]
    t = res.x[-1]
    c = c_eq / col_scale
    return c, t


def fit_level_continuum(dx_lvl, k_lo, k_hi, tol, d_radial, d_face, d_generic, label,
                        n_axis=300, n_face=60, n_generic=28):
    p_target_fn = P.build_p_target_fn()
    t0 = time.time()

    # --- Stage 1: axis ray, continuum Chebyshev sample ---
    s1a, s2a, s3a, ka = sample_axis(dx_lvl, k_lo, k_hi, n_axis)
    e1a, e2a, e3a, mua = features_from_s(s1a, s2a, s3a, dx_lvl)
    Bt_a = onp.sqrt(1.0 / p_target_fn(ka))
    design1 = P.chebyshev_design(mua, d_radial)
    c1, t1 = solve_minimax_lp(design1 / Bt_a[:, None], onp.ones_like(Bt_a))
    print(f"{label} stage1 (axis, continuum n={ka.size}): d_radial={d_radial} minimax_t={t1:.4e} "
         f"t={time.time() - t0:.1f}s", flush=True)

    def eval_stage1(mu):
        return P.chebyshev_design(mu, d_radial) @ c1

    # --- Stage 2: face plane, continuum Chebyshev tensor sample ---
    s1f, s2f, s3f, kf = sample_face(dx_lvl, k_lo, k_hi, n_face)
    e1f, e2f, e3f, muf = features_from_s(s1f, s2f, s3f, dx_lvl)
    Bt_f = onp.sqrt(1.0 / p_target_fn(kf))
    stage1_f = eval_stage1(muf)
    cross2 = P.chebyshev_design(muf, d_face)
    cols2 = []
    for a, b, c in MONOS_FACE:
        m = onp.ones_like(e1f)
        if a: m = m * e1f ** a
        if b: m = m * e2f ** b
        cols2.append(cross2 * m[:, None])
    design2 = onp.concatenate(cols2, axis=1)
    rhs2 = 1.0 - stage1_f / Bt_f
    c2, t2 = solve_minimax_lp(design2 / Bt_f[:, None], rhs2)
    print(f"{label} stage2 (face, continuum n={kf.size}): n_params={design2.shape[1]} "
         f"minimax_t={t2:.4e} t={time.time() - t0:.1f}s", flush=True)

    def eval_stage2(mu, e1, e2):
        cross = P.chebyshev_design(mu, d_face)
        cols = []
        for a, b, c in MONOS_FACE:
            m = onp.ones_like(e1)
            if a: m = m * e1 ** a
            if b: m = m * e2 ** b
            cols.append(cross * m[:, None])
        return onp.concatenate(cols, axis=1) @ c2

    # --- Stage 3: generic, continuum Chebyshev tensor sample ---
    s1g, s2g, s3g, kg = sample_generic(dx_lvl, k_lo, k_hi, n_generic)
    e1g, e2g, e3g, mug = features_from_s(s1g, s2g, s3g, dx_lvl)
    Bt_g = onp.sqrt(1.0 / p_target_fn(kg))
    stage1_g = eval_stage1(mug)
    stage2_g = eval_stage2(mug, e1g, e2g)
    cross3 = P.chebyshev_design(mug, d_generic)
    cols3 = []
    for a, b, c in MONOS_GENERIC:
        m = onp.ones_like(e1g)
        if a: m = m * e1g ** a
        if b: m = m * e2g ** b
        if c: m = m * e3g ** c
        cols3.append(cross3 * m[:, None])
    design3 = onp.concatenate(cols3, axis=1)
    rhs3 = 1.0 - (stage1_g + stage2_g) / Bt_g
    c3, t3 = solve_minimax_lp(design3 / Bt_g[:, None], rhs3)
    print(f"{label} stage3 (generic, continuum n={kg.size}): n_params={design3.shape[1]} "
         f"minimax_t={t3:.4e} t={time.time() - t0:.1f}s", flush=True)

    def eval_stage3(mu, e1, e2, e3):
        cross = P.chebyshev_design(mu, d_generic)
        cols = []
        for a, b, c in MONOS_GENERIC:
            m = onp.ones_like(e1)
            if a: m = m * e1 ** a
            if b: m = m * e2 ** b
            if c: m = m * e3 ** c
            cols.append(cross * m[:, None])
        return onp.concatenate(cols, axis=1) @ c3

    # --- Validate on a FRESH, denser continuum sample (never used for fitting) ---
    s1v, s2v, s3v, kv = sample_generic(dx_lvl, k_lo, k_hi, n_generic + 6)
    s1va, s2va, s3va, kva = sample_axis(dx_lvl, k_lo, k_hi, n_axis + 50)
    s1vf, s2vf, s3vf, kvf = sample_face(dx_lvl, k_lo, k_hi, n_face + 10)
    all_s1 = onp.concatenate([s1v, s1va, s1vf])
    all_s2 = onp.concatenate([s2v, s2va, s2vf])
    all_s3 = onp.concatenate([s3v, s3va, s3vf])
    all_k = onp.concatenate([kv, kva, kvf])
    e1v, e2v, e3v, muv = features_from_s(all_s1, all_s2, all_s3, dx_lvl)
    B_full = eval_stage1(muv) + eval_stage2(muv, e1v, e2v) + eval_stage3(muv, e1v, e2v, e3v)
    q_full = B_full ** 2
    p_t_v = p_target_fn(all_k)
    ratio = 1.0 / (q_full * p_t_v)
    max_resid = float(onp.max(onp.abs(ratio - 1.0)))
    idx = int(onp.argmax(onp.abs(ratio - 1.0)))
    print(f"{label}: VALIDATION (fresh continuum, n={all_k.size}) max|resid|={max_resid:.4e} "
         f"tol={tol:.1e} pass={max_resid < tol}  worst k={all_k[idx]:.4f} e1={e1v[idx]:.4f} "
         f"e2={e2v[idx]:.4e} e3={e3v[idx]:.4e}  q_range=[{q_full.min():.3e},{q_full.max():.3e}]",
         flush=True)
    return {"max_resid": max_resid, "pass": max_resid < tol, "minimax_t": [t1, t2, t3],
           "d_radial": d_radial, "d_face": d_face, "d_generic": d_generic}


def main():
    print("=== coarse (F=4), band=(0.04,0.3], tol=1e-3 ===", flush=True)
    fit_level_continuum(4 * P.DX, K_SPLIT, 0.3, 1e-3, 40, 20, 12, "coarse")

    print("\n=== medium (F=2), band=(0.3,0.6], tol=1e-2 ===", flush=True)
    fit_level_continuum(2 * P.DX, 0.3, 0.6, 1e-2, 20, 15, 10, "medium")

    print("\n=== fine (F=1), FULL band=(0.6,k_Nyq], tol=1e-1, no band-limiting ===", flush=True)
    fit_level_continuum(1 * P.DX, 0.6, P.K_NYQ_FINE, 1e-1, 30, 15, 10, "fine")

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
