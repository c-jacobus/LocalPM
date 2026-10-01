"""Refinement of prior_symbol_fit_invariants.py's mixed result (angular monomials helped 0.3-0.6
and 0.6-Nyq by 5-7x, but made k<=0.3 WORSE, 1.13%->5.59%). Diagnosis: crossing 16 angular monomials
with only a degree-8 radial sub-basis is far too crude specifically for the tightest band (which
needs degree ~120 even for the PURE radial part) -- and with everything fit jointly under one
79-slot rank-truncation budget, the eigendecomposition likely reallocated some resolving power away
from the pure-radial directions that were already working well, toward many new but radially-crude
angular directions.

Fix: STAGE the fit instead of doing it jointly, so the two parts never compete for a shared rank
budget:
  1. Fit B_radial(mu) via the ALREADY-VALIDATED recipe (prior_symbol_fit_svd_recipe.py, degree 60
     for B -> Q effective degree 120, the exact config that gave the clean 1.13% floor).
  2. Compute the MULTIPLICATIVE residual needed: corr(k) = B_target(k)/B_radial(mu(k)) - 1 --
     small wherever the radial fit already does well, larger specifically where anisotropy
     matters (which is exactly the signal the angular monomials should fit).
  3. Fit corr(k) ~= sum_monomials d_m * m(e1,e2,e3) [x radial cross terms] via weighted LS on
     this SMALLER, better-behaved target -- its own dedicated rank budget, not shared with the
     (already-tuned) radial part.
  4. B_full = B_radial * (1 + corr_fit); Q = B_full^2 (still manifestly derived from a squared
     quantity; positivity holds as long as 1+corr_fit > 0, checked explicitly, not assumed).
Same two binning-avoidance rules as before: no mu/|k|-shell binning for the angular fit (would
average out the very structure being fit); full-grid direct summation for the normal equations.
"""
import time

import numpy as onp

import prior_symbol_fit as P
import prior_symbol_fit_btb as B
from prior_symbol_fit_svd_recipe import bin_to_shells, solve_truncated_svd
from prior_symbol_fit_invariants import angular_monomials, eval_monomial


def main():
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()
    kx, ky, kz = P.build_k_grid()
    kmag_all, mu_all, s4n_all, e3n_all = B.build_features(kx, ky, kz, P.DX)
    k_split = 0.04
    mask = (kmag_all >= k_split) & (kmag_all <= P.K_NYQ_FINE)
    kmag_f, mu_f = kmag_all[mask], mu_all[mask]

    ux = onp.abs(kx.reshape(-1)[mask]) * P.DX / 2.0
    uy = onp.abs(ky.reshape(-1)[mask]) * P.DX / 2.0
    uz = onp.abs(kz.reshape(-1)[mask]) * P.DX / 2.0
    s1, s2, s3 = onp.sin(ux) ** 2, onp.sin(uy) ** 2, onp.sin(uz) ** 2
    e1, e2, e3 = s1 + s2 + s3, s1 * s2 + s1 * s3 + s2 * s3, s1 * s2 * s3

    p_t_f = p_target_fn(kmag_f)
    target_f = 1.0 / p_t_f
    weight_f = 1.0 / B.band_tol(kmag_f)
    B_target_f = onp.sqrt(target_f)
    print(f"grid+invariants ready, {time.time()-t0:.1f}s, n_modes={kmag_f.size}", flush=True)

    # === Stage 1: radial-only pre-fit, EXACT same recipe/degree that gave the clean 1.13% floor ===
    n_bins = 4000
    bin_mu, bin_s4n, bin_e3n, bin_kmag, bin_Btarget, bin_w = bin_to_shells(
        mu_f, s4n_all[mask], e3n_all[mask], kmag_f, target_f, weight_f, n_bins)
    # NOTE, a real bug caught here: prior_symbol_fit_svd_recipe.py's own "degree" loop variable is
    # B's degree DIRECTLY (chebyshev_design(bin_mu, degree) builds B's basis at that degree, with
    # NO halving) -- so the "1.13% at degree=120" result reported earlier means B degree=120 (Q
    # effective degree 240), not B degree=60 as this script originally (wrongly) assumed. Fixed.
    d_radial = 120
    design_radial_bins = P.chebyshev_design(bin_mu, d_radial)
    sw = onp.sqrt(bin_w)
    design_scaled = (design_radial_bins / bin_Btarget[:, None]) * sw[:, None]
    rhs_scaled = onp.ones_like(bin_Btarget) * sw
    c_radial, sv, rank = solve_truncated_svd(design_scaled, rhs_scaled)
    print(f"stage 1 (radial): retained_rank={rank}/{d_radial+1}, {time.time()-t0:.1f}s", flush=True)

    B_radial_full = P.chebyshev_design(mu_f, d_radial) @ c_radial
    ratio_needed = B_target_f / B_radial_full
    corr_target = ratio_needed - 1.0
    print(f"corr_target stats: mean={corr_target.mean():.4e} std={corr_target.std():.4e} "
         f"range=[{corr_target.min():.4e},{corr_target.max():.4e}]", flush=True)

    # sanity: reproduce the pure-radial (no correction) residual, should match ~1.13% at k<=0.3
    q0 = B_radial_full ** 2
    ratio0 = 1.0 / (q0 * p_t_f)
    m03 = kmag_f <= 0.3
    print(f"stage 1 alone, k<=0.3 max|resid|={onp.max(onp.abs(ratio0[m03]-1)):.4e} "
         f"(sanity check vs the known 1.13% at degree 120)", flush=True)

    # === Stage 2: fit corr_target with angular monomials, full-grid direct summation (no binning) ===
    monos = angular_monomials(max_weighted_degree=6, min_weighted_degree=2)
    d_cross = 40  # MUCH richer radial-crossing than the joint attempt's degree=8, now affordable
                  # since this is a smaller, dedicated fit with its own rank budget
    cross_cheb = P.chebyshev_design(mu_f, d_cross)
    cols = [cross_cheb * eval_monomial(e1, e2, e3, m)[:, None] for m in monos]
    design_corr = onp.concatenate(cols, axis=1)
    n_params_corr = design_corr.shape[1]
    print(f"stage 2 design: n_params={n_params_corr} ({len(monos)} monomials x {d_cross+1} "
         f"radial cross terms), {time.time()-t0:.1f}s", flush=True)

    # row-scale for a relative objective on corr itself (corr can be near zero, so scale by a
    # FLOOR-protected reference instead of dividing by corr_target directly)
    w_row = weight_f
    col_scale = onp.sqrt(onp.mean(design_corr ** 2, axis=0))
    col_scale = onp.where(col_scale > 0, col_scale, 1.0)
    design_corr_eq = design_corr / col_scale[None, :]

    AtA = (design_corr_eq * w_row[:, None]).T @ design_corr_eq
    Atb = (design_corr_eq * w_row[:, None]).T @ corr_target
    eigval, eigvec = onp.linalg.eigh(AtA)
    order = onp.argsort(eigval)[::-1]
    eigval, eigvec = eigval[order], eigvec[:, order]
    rank2 = int(onp.sum(eigval / eigval[0] > 1e-10))
    inv_eigval = onp.zeros_like(eigval)
    inv_eigval[:rank2] = 1.0 / eigval[:rank2]
    d_eq = eigvec @ (inv_eigval * (eigvec.T @ Atb))
    d_coef = d_eq / col_scale
    cond2 = eigval[0] / eigval[rank2 - 1] if rank2 > 0 else float("inf")
    print(f"stage 2 solved: retained_rank={rank2}/{n_params_corr} cond={cond2:.3e} "
         f"implied_err={cond2*2.2e-16:.3e}  {time.time()-t0:.1f}s", flush=True)

    corr_fit = design_corr @ d_coef
    n_neg_1plus = onp.sum(1.0 + corr_fit <= 0)
    print(f"1+corr_fit: range=[{(1+corr_fit).min():.4e},{(1+corr_fit).max():.4e}]  "
         f"n_negative={n_neg_1plus} (should be 0 for a valid B)", flush=True)

    B_full = B_radial_full * (1.0 + corr_fit)
    q_full = B_full ** 2
    ratio = 1.0 / (q_full * p_t_f)

    bands = [("k<=0.3", kmag_f <= 0.3), ("0.3<k<=0.6", (kmag_f > 0.3) & (kmag_f <= 0.6)),
            ("0.6<k<=Nyq", kmag_f > 0.6)]
    for name, m in bands:
        print(f"  {name}: max|resid|={onp.max(onp.abs(ratio[m]-1)):.4e}", flush=True)
    print(f"  Q_loc_symbol full-grid range: [{q_full.min():.4e}, {q_full.max():.4e}]  "
         f"(safeguard 1)", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
