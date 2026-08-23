"""Combines the three per-level angular-enriched fits (prior_symbol_fit_threelevel_angular.py)
into ONE operator and evaluates it against the LITERAL T1 gate criterion from
LOCAL_PRIOR_IMPLEMENTATION.md sec 5 -- a UNIFORM 1e-3 for k_split<=k<=k_Nyq(fine)/2, NOT the
graduated per-band tolerances (1e-1/1e-2/1e-3) used as FITTING WEIGHTS in the sweep script. That
graduated convention was borrowed from the force-correction precedent (prior_symbol_fit_btb.py's
own band_tol) as a fitting-weight convenience, mirroring this project's established practice of
weighting a fit by how much each region matters -- but it is NOT literally T1's own pass bar, which
is uniform. Since k_Nyq(fine)/2=0.804 sits INSIDE the "fine" level's own band (0.6, Nyq], part of
that level's own domain is actually gated at 1e-3, not the 1e-1 it was fit/reported against. This
script reports the honest, literal T1 number for the assembled three-level operator, exactly
mirroring prior_symbol_fit.py's own report_metrics (m_half = k_split<=k<=K_NYQ_FINE/2) so the result
is directly comparable to the original single-level Phase-0 table.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import prior_symbol_fit as P
from prior_symbol_fit_invariants import angular_monomials

K_SPLIT = 0.04
MONOS = angular_monomials(max_weighted_degree=6, min_weighted_degree=2)

# Chosen per-level config from the sweep (prior_symbol_fit_threelevel_angular.py):
#   fine:   best PASSING-attempt was none within budget; use best tried (d_radial=80,d_cross=20)
#   medium: best PASSING at lowest cost: d_radial=20,d_cross=20
#   coarse: best tried (not fully passing 1e-3, but closest): d_radial=120,d_cross=40
LEVEL_CONFIGS = [
    ("fine (F=1)", 1, 0.6, P.K_NYQ_FINE, 80, 20),
    ("medium (F=2)", 2, 0.3, 0.6, 20, 20),
    ("coarse (F=4)", 4, K_SPLIT, 0.3, 120, 40),
]


def build_design_np(mu, e1, e2, e3, d_radial, d_cross, monos):
    cols = [P.chebyshev_design(mu, d_radial)]
    cross_cheb = P.chebyshev_design(mu, d_cross)
    for a, b, c in monos:
        m = onp.ones_like(e1)
        if a: m = m * e1 ** a
        if b: m = m * e2 ** b
        if c: m = m * e3 ** c
        cols.append(cross_cheb * m[:, None])
    return onp.concatenate(cols, axis=1)


def solve_normal_equations_gpu(design, rhs, weight, rtol=1e-10, batch=500_000):
    col_scale = onp.sqrt(onp.mean(design ** 2, axis=0))
    col_scale = onp.where(col_scale > 0, col_scale, 1.0)
    design_eq = design / col_scale[None, :]
    n_params = design_eq.shape[1]

    AtA = jnp.zeros((n_params, n_params), dtype=jnp.float64)
    Atb = jnp.zeros((n_params,), dtype=jnp.float64)
    n_rows = design_eq.shape[0]
    for start in range(0, n_rows, batch):
        end = min(start + batch, n_rows)
        d_gpu = jnp.asarray(design_eq[start:end])
        w_gpu = jnp.asarray(weight[start:end])[:, None]
        rhs_gpu = jnp.asarray(rhs[start:end])
        dw = d_gpu * w_gpu
        AtA = AtA + dw.T @ d_gpu
        Atb = Atb + dw.T @ rhs_gpu
    AtA = onp.asarray(AtA)
    Atb = onp.asarray(Atb)

    eigval, eigvec = onp.linalg.eigh(AtA)
    order = onp.argsort(eigval)[::-1]
    eigval, eigvec = eigval[order], eigvec[:, order]
    rank = int(onp.sum(eigval / eigval[0] > rtol))
    inv_eigval = onp.zeros_like(eigval)
    inv_eigval[:rank] = 1.0 / eigval[:rank]
    c_eq = eigvec @ (inv_eigval * (eigvec.T @ Atb))
    c = c_eq / col_scale
    return c, eigval, rank


def fit_level(kx, ky, kz, kmag_all, p_target_fn, dx_lvl, k_lo, k_hi, tol, d_radial, d_cross):
    mask = (kmag_all > k_lo) & (kmag_all <= k_hi)
    kmag_f = kmag_all[mask]
    ux = onp.abs(kx[mask]) * dx_lvl / 2.0
    uy = onp.abs(ky[mask]) * dx_lvl / 2.0
    uz = onp.abs(kz[mask]) * dx_lvl / 2.0
    s1, s2, s3 = onp.sin(ux) ** 2, onp.sin(uy) ** 2, onp.sin(uz) ** 2
    e1, e2, e3 = s1 + s2 + s3, s1 * s2 + s1 * s3 + s2 * s3, s1 * s2 * s3
    mu_f = -(4.0 / dx_lvl ** 2) * e1 * dx_lvl ** 2 / 6.0 + 1.0

    p_t_f = p_target_fn(kmag_f)
    target_f = 1.0 / p_t_f
    B_target_f = onp.sqrt(target_f)
    weight_f = onp.ones_like(kmag_f) / tol

    design = build_design_np(mu_f, e1, e2, e3, d_radial, d_cross, MONOS)
    design_scaled = design / B_target_f[:, None]
    rhs_scaled = onp.ones_like(B_target_f)
    c, eigval, rank = solve_normal_equations_gpu(design_scaled, rhs_scaled, weight_f)
    return c


def eval_level(kx, ky, kz, dx_lvl, d_radial, d_cross, c):
    ux = onp.abs(kx) * dx_lvl / 2.0
    uy = onp.abs(ky) * dx_lvl / 2.0
    uz = onp.abs(kz) * dx_lvl / 2.0
    s1, s2, s3 = onp.sin(ux) ** 2, onp.sin(uy) ** 2, onp.sin(uz) ** 2
    e1, e2, e3 = s1 + s2 + s3, s1 * s2 + s1 * s3 + s2 * s3, s1 * s2 * s3
    mu = -(4.0 / dx_lvl ** 2) * e1 * dx_lvl ** 2 / 6.0 + 1.0
    design = build_design_np(mu, e1, e2, e3, d_radial, d_cross, MONOS)
    B_val = design @ c
    return B_val ** 2  # Q_level(k)


def main():
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()
    kx, ky, kz = P.build_k_grid()
    kx, ky, kz = kx.reshape(-1), ky.reshape(-1), kz.reshape(-1)
    kmag_all = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    print(f"grid ready, {time.time() - t0:.1f}s, n_modes={kmag_all.size}", flush=True)

    tols = {"fine (F=1)": 1e-1, "medium (F=2)": 1e-2, "coarse (F=4)": 1e-3}
    fitted = {}
    for name, F, k_lo, k_hi, d_radial, d_cross in LEVEL_CONFIGS:
        dx_lvl = F * P.DX
        c = fit_level(kx, ky, kz, kmag_all, p_target_fn, dx_lvl, k_lo, k_hi, tols[name],
                     d_radial, d_cross)
        fitted[name] = (c, F, dx_lvl, k_lo, k_hi, d_radial, d_cross)
        print(f"fit {name}: d_radial={d_radial} d_cross={d_cross} n_coef={c.size}, "
             f"{time.time() - t0:.1f}s", flush=True)

    # Assemble: for every mode in (K_SPLIT, K_NYQ_FINE], evaluate using whichever level OWNS
    # that mode's own k (hard partition, matching the fitting bands exactly -- no taper applied
    # here, consistent with Phase 0's own "measurement, not operator code" scope).
    q_full = onp.full_like(kmag_all, onp.nan)
    for name, F, k_lo, k_hi, d_radial, d_cross in LEVEL_CONFIGS:
        c, F2, dx_lvl, k_lo2, k_hi2, dr2, dc2 = fitted[name]
        mask = (kmag_all > k_lo) & (kmag_all <= k_hi)
        q_full[mask] = eval_level(kx[mask], ky[mask], kz[mask], dx_lvl, d_radial, d_cross, c)

    in_range = (kmag_all > K_SPLIT) & (kmag_all <= P.K_NYQ_FINE)
    assert onp.all(onp.isfinite(q_full[in_range])), "gap in level partition -- some mode unassigned"

    p_t_all = p_target_fn(kmag_all)
    with onp.errstate(divide="ignore", invalid="ignore"):
        ratio = onp.where(q_full > 0, 1.0 / (q_full * p_t_all), onp.inf)

    def worst(mask):
        r = ratio[mask]
        r = r[onp.isfinite(r)]
        return float(onp.max(onp.abs(r - 1.0))) if r.size else float("nan")

    m_half = (kmag_all >= K_SPLIT) & (kmag_all <= P.K_NYQ_FINE / 2)
    m_full = (kmag_all >= K_SPLIT) & (kmag_all <= P.K_NYQ_FINE)
    print(f"\n=== LITERAL T1 gate, assembled three-level operator (hard partition, no taper) ===",
         flush=True)
    print(f"max|Q^-1/P_target - 1|  (k_split={K_SPLIT} <= k <= k_Nyq(fine)/2="
         f"{P.K_NYQ_FINE / 2:.4f}): {worst(m_half):.4e}   [T1 pass bar: 1e-3]", flush=True)
    print(f"max|Q^-1/P_target - 1|  (k_split <= k <= k_Nyq(fine)={P.K_NYQ_FINE:.4f}, "
         f"report only): {worst(m_full):.4e}", flush=True)

    # Also report per-level, and specifically the (0.6, k_Nyq/2] sub-range that sits INSIDE the
    # fine level's own fitted band but is subject to the tighter literal-T1 bar, not the 1e-1
    # fitting weight it was tuned against.
    print(f"\nPer-level (as fit/reported in the sweep, graduated tolerances):", flush=True)
    for name, F, k_lo, k_hi, d_radial, d_cross in LEVEL_CONFIGS:
        mask = (kmag_all > k_lo) & (kmag_all <= k_hi)
        print(f"  {name} ({k_lo},{k_hi}]: max|resid|={worst(mask):.4e}  (fit tol={tols[name]:.1e})",
             flush=True)
    sub = (kmag_all > 0.6) & (kmag_all <= P.K_NYQ_FINE / 2)
    print(f"\nSub-range (0.6, k_Nyq/2={P.K_NYQ_FINE / 2:.4f}] -- inside 'fine' level's fitted band "
         f"but under the STRICT 1e-3 T1 bar, not the 1e-1 it was fit against:", flush=True)
    print(f"  max|resid|={worst(sub):.4e}", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
