"""The canonical recipe, round 5, per the critique's own complete spec -- intended as the
DEFINITIVE single-level measurement before moving to the three-level architecture regardless of
outcome.

Fixes two of my own bugs from the last two rounds, both confirmed directly before writing this:
1. The "linear B fit" that gave 45%/63% was an ABSOLUTE-residual objective (design@c ~= target),
   silently discarding the RELATIVE-error structure the earlier nonlinear log(B^2) objective had
   automatically. Fix: row-scale by 1/B_target(k) so the objective is sum_k w_k*(B(k)/B_target(k)
   -1)^2 -- still linear, now genuinely relative.
2. Subsampling (4000-400000 points) leaves near-degenerate basis directions under-determined by
   whichever specific points happen to be drawn -- exact arithmetic then fits sampling idiosyncrasy
   in those directions (confirmed: mpmath's own "exact" 4000-point answer disagreed with float64's
   by ~100% and generalized WORSE). Fix: bin into ~few-hundred mu-shells with multiplicity+tolerance
   weights (lossless for the normal-equations sufficient statistics, not a lossy subsample) --
   collapses the ~8.45M-point problem to a few hundred well-determined rows.

Recipe, exactly as specified:
  1. Bin to shells (in mu, the fitting variable, not literal |k| -- mu is what the polynomial
     basis needs well-determined marginal statistics for); weight = sum of 1/tol(k)^2 over the
     shell's own points (generalizes "N_modes(k)/tol(k)^2" to a directly-summed statistic, exact
     for any tol(k) shape, not just piecewise-constant bands).
  2. Design matrix in the UNSCALED, correct full-BZ mu (the mistake from round 2 is not repeated).
  3. Row-scale by 1/B_target(shell) (relative objective) and by sqrt(shell_weight).
  4. Column-equilibrate to unit norm.
  5. SVD, truncate at sigma_i/sigma_0 < 1e-10.
  6. Report residual vs retained rank, per band, plus full-grid Q_loc_symbol min/max (the two
     permanent safeguards, still in force).
"""
import time

import numpy as onp

import prior_symbol_fit as P
import prior_symbol_fit_btb as B


def bin_to_shells(mu, s4n, e3n, kmag, target_lin, weight, n_bins):
    """Bin by mu into n_bins equal-width bins; each occupied bin -> one row, with bin_weight =
    sum of per-point weight (lossless sufficient statistic for the normal equations), and
    bin_target = weighted mean of sqrt(target_lin) (the B-space target)."""
    mu_min, mu_max = mu.min(), mu.max()
    edges = onp.linspace(mu_min, mu_max, n_bins + 1)
    bin_idx = onp.clip(onp.digitize(mu, edges) - 1, 0, n_bins - 1)

    sqrt_target = onp.sqrt(target_lin)
    sum_w = onp.bincount(bin_idx, weights=weight, minlength=n_bins)
    occupied = sum_w > 0

    def wmean(x):
        s = onp.bincount(bin_idx, weights=weight * x, minlength=n_bins)
        return onp.where(occupied, s / onp.where(occupied, sum_w, 1.0), 0.0)

    bin_mu = wmean(mu)[occupied]
    bin_s4n = wmean(s4n)[occupied]
    bin_e3n = wmean(e3n)[occupied]
    bin_kmag = wmean(kmag)[occupied]
    bin_Btarget = wmean(sqrt_target)[occupied]
    bin_weight = sum_w[occupied]
    return bin_mu, bin_s4n, bin_e3n, bin_kmag, bin_Btarget, bin_weight


def solve_truncated_svd(design, rhs, rtol=1e-10):
    """Column-equilibrate, SVD, truncate at sigma_i/sigma_0 < rtol -- backward-stable, no
    normal-equations squaring of the condition number."""
    col_scale = onp.sqrt(onp.mean(design ** 2, axis=0))
    col_scale = onp.where(col_scale > 0, col_scale, 1.0)
    design_eq = design / col_scale[None, :]

    U, s, Vt = onp.linalg.svd(design_eq, full_matrices=False)
    rank = int(onp.sum(s / s[0] > rtol))
    s_inv = onp.zeros_like(s)
    s_inv[:rank] = 1.0 / s[:rank]
    c_eq = Vt.T @ (s_inv * (U.T @ rhs))
    c = c_eq / col_scale
    return c, s, rank


def main():
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()
    kx, ky, kz = P.build_k_grid()
    kmag_all, mu_all, s4n_all, e3n_all = B.build_features(kx, ky, kz, P.DX)
    k_split = 0.04
    mask = (kmag_all >= k_split) & (kmag_all <= P.K_NYQ_FINE)
    kmag_f, mu_f, s4n_f, e3n_f = kmag_all[mask], mu_all[mask], s4n_all[mask], e3n_all[mask]
    p_t_f = p_target_fn(kmag_f)
    target_f = 1.0 / p_t_f
    weight_f = 1.0 / B.band_tol(kmag_f)
    print(f"grid ready, {time.time()-t0:.1f}s, n_modes={kmag_f.size}", flush=True)

    # 400 equal-width bins across the FULL mu range gave only ~18 bins actually falling within
    # the k<=0.3 region (which occupies just 4.5% of the full mu range) -- far too few to resolve
    # even a degree-20 polynomial's own behavior there, reintroducing a row-count-starved version
    # of the same "narrow sliver" problem one level up. 4000 bins gives ~180 bins in that region.
    n_bins = 4000
    bin_mu, bin_s4n, bin_e3n, bin_kmag, bin_Btarget, bin_w = bin_to_shells(
        mu_f, s4n_f, e3n_f, kmag_f, target_f, weight_f, n_bins)
    print(f"binned to {bin_mu.size} occupied shells (of {n_bins} requested), {time.time()-t0:.1f}s",
         flush=True)

    sw = onp.sqrt(bin_w)
    for degree in [20, 40, 80, 120, 160, 200]:
        t1 = time.time()
        design = P.chebyshev_design(bin_mu, degree)
        # row-scale: relative objective (divide by B_target), THEN weight by sqrt(bin_weight)
        design_scaled = (design / bin_Btarget[:, None]) * sw[:, None]
        rhs_scaled = onp.ones_like(bin_Btarget) * sw   # target is exactly 1 in relative units

        c, sv, rank = solve_truncated_svd(design_scaled, rhs_scaled)
        cond_retained = sv[0] / sv[rank - 1] if rank > 0 else float("inf")

        # evaluate on the FULL (unbinned) grid
        design_full = P.chebyshev_design(mu_f, degree)
        B_full = design_full @ c
        q_full = B_full ** 2
        ratio = 1.0 / (q_full * p_t_f)

        bands = [("k<=0.3", kmag_f <= 0.3), ("0.3<k<=0.6", (kmag_f > 0.3) & (kmag_f <= 0.6)),
                ("0.6<k<=Nyq", kmag_f > 0.6)]
        resid_str = "  ".join(f"{name}={onp.max(onp.abs(ratio[m]-1)):.4e}" for name, m in bands)
        print(f"degree={degree:3d}: n_rows={bin_mu.size} n_params={degree+1} "
             f"retained_rank={rank}/{degree+1} cond(retained)={cond_retained:.3e}", flush=True)
        print(f"    {resid_str}", flush=True)
        print(f"    Q_loc_symbol full-grid range: [{q_full.min():.4e}, {q_full.max():.4e}]  "
             f"(safeguard 1)  time={time.time()-t1:.1f}s", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
