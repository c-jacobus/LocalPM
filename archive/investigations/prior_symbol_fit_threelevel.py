"""Three-level architecture (per explicit user instruction, "move to three-level now" --
recommended repeatedly across rounds 3-6 of the Phase-0 critique regardless of the single-level
outcome). Supersedes the single-level Q_loc design once Phase 0 established that a single fine-mesh
fit needs B-degree ~120-160 (prior_symbol_fit_svd_recipe.py's own "degree" column IS B's raw
Chebyshev degree already -- NOT a doubled "Q effective degree" as mis-stated to the user in rounds
5-6; corrected here) to reach 1.13% at k<=0.3, an expensive p~120-160-cell halo that STILL does not
pass the 1e-3 gate (an e1-only structural plateau, prior_symbol_fit_invariants.py).

Mechanism (the arc-fraction and branch-point degree arguments both confirmed this session): the
degree needed to resolve a band [k_lo,k_hi] to a given relative tolerance depends on that band's
OWN fractional occupancy of the FITTING MESH's Nyquist range, not on the absolute k values. A
single fine-mesh fit covering k<=0.3 must resolve a target confined to the narrowest 18.7% of the
fine mesh's own Nyquist (0.3/1.6085) -- a sliver hugging mu=+1, where 1/P's own BAO wiggles must be
resolved at a much finer mu-scale than a low-degree Chebyshev basis affords. Coarsening the MESH
(not the target) so the SAME physical band occupies a LARGE fraction of the coarser mesh's own
(proportionally smaller) Nyquist collapses the required degree -- exactly the mechanism already
exploited by this project's own kernelsplit.py telescoped long-range channel and the
LOCAL_PRIOR_IMPLEMENTATION.md sec 2.6/2.7 restriction cascade. This script applies the SAME
telescoping idea to Q_loc's own polynomial fit, not just to the restriction operator R.

Self-consistent band/mesh split (F = mesh coarsening factor relative to the fine dx; each band's
own upper edge is kept comfortably at or below that level's own Nyquist, never above it -- an
operator sourced from an under-resolved mode would be aliased, not merely approximate):
  level 1 (fine,   F=1, dx=DX):   k in (0.6, k_Nyq_fine]   tol=1e-1   (own Nyquist=1.609)
  level 2 (medium, F=2, dx=2*DX): k in (0.3, 0.6]          tol=1e-2   (own Nyquist=0.804)
  level 3 (coarse, F=4, dx=4*DX): k in (k_split=0.04, 0.3] tol=1e-3   (own Nyquist=0.402)
Below k_split=0.04: UNCHANGED -- the original tiny global replicated-FFT coarse block
(LOCAL_PRIOR_IMPLEMENTATION.md sec 1.1/3.1), out of scope here. This script only replaces the
single expensive local-fit degree with a telescoped set of cheap ones, not that block.

Each level is fit/measured EXCLUSIVELY within its own band -- a hard partition for this
measurement. Phase 1's real combination rule is a raised-cosine taper straddling each boundary,
exactly LOCAL_PRIOR_IMPLEMENTATION.md sec 2.2 point 3's own prescription for the single k_split
boundary, generalized to two boundaries -- flagged here as the adopted next step, not implemented
numerically (Phase 0's own scope is the degree/cost measurement, not operator code).

Reuses, unmodified: prior_symbol_fit.py (P_target, chebyshev_design, K_NYQ_FINE, k-grid),
prior_symbol_fit_btb.build_features (already dx-parameterized -- this is exactly what makes
per-level fitting a small extension, not a rewrite), prior_symbol_fit_svd_recipe.py's
bin_to_shells/solve_truncated_svd (the canonical, already-validated recipe).
"""
import time

import numpy as onp

import prior_symbol_fit as P
import prior_symbol_fit_btb as B
from prior_symbol_fit_svd_recipe import bin_to_shells, solve_truncated_svd

K_SPLIT = 0.04

LEVELS = [
    # name, coarsening factor F, k_lo, k_hi, tol
    ("fine (F=1)", 1, 0.6, P.K_NYQ_FINE, 1e-1),
    ("medium (F=2)", 2, 0.3, 0.6, 1e-2),
    ("coarse (F=4)", 4, K_SPLIT, 0.3, 1e-3),
]

DEGREES_TO_TRY = [3, 5, 8, 12, 16, 20, 30, 40, 60, 80, 120]


def main():
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()
    kx, ky, kz = P.build_k_grid()

    print(f"{'level':16s} {'F':>3s} {'dx':>9s} {'k_Nyq_lvl':>10s} {'band':>16s} {'tol':>7s}",
         flush=True)
    for name, F, k_lo, k_hi, tol in LEVELS:
        dx_lvl = F * P.DX
        k_nyq_lvl = onp.pi / dx_lvl
        assert k_hi <= k_nyq_lvl + 1e-9, \
            f"{name}: band upper edge {k_hi} exceeds level Nyquist {k_nyq_lvl}"
        print(f"{name:16s} {F:3d} {dx_lvl:9.4f} {k_nyq_lvl:10.4f} "
             f"{k_lo:6.3f}-{k_hi:<8.3f} {tol:7.1e}", flush=True)

    results = []
    for name, F, k_lo, k_hi, tol in LEVELS:
        dx_lvl = F * P.DX
        kmag_all, mu_all, s4n_all, e3n_all = B.build_features(kx, ky, kz, dx_lvl)
        mask = (kmag_all > k_lo) & (kmag_all <= k_hi)
        kmag_f, mu_f = kmag_all[mask], mu_all[mask]
        p_t_f = p_target_fn(kmag_f)
        target_f = 1.0 / p_t_f
        weight_f = onp.ones_like(kmag_f) / tol  # this level's own single tol, uniform in-band
        n_modes = kmag_f.size
        print(f"\n=== {name}: dx={dx_lvl:.4f}, band=({k_lo},{k_hi}], tol={tol:.1e}, "
             f"n_modes={n_modes} ===", flush=True)

        n_bins = min(2000, max(50, n_modes // 20))
        bin_mu, bin_s4n, bin_e3n, bin_kmag, bin_Btarget, bin_w = bin_to_shells(
            mu_f, s4n_all[mask], e3n_all[mask], kmag_f, target_f, weight_f, n_bins)
        sw = onp.sqrt(bin_w)
        print(f"  binned to {bin_mu.size} occupied shells (of {n_bins} requested)", flush=True)

        chosen = None
        for degree in DEGREES_TO_TRY:
            if degree + 1 > bin_mu.size:
                break
            design = P.chebyshev_design(bin_mu, degree)
            design_scaled = (design / bin_Btarget[:, None]) * sw[:, None]
            rhs_scaled = onp.ones_like(bin_Btarget) * sw
            c, sv, rank = solve_truncated_svd(design_scaled, rhs_scaled)
            cond_retained = sv[0] / sv[rank - 1] if rank > 0 else float("inf")

            design_full = P.chebyshev_design(mu_f, degree)
            B_full = design_full @ c
            q_full = B_full ** 2
            ratio = 1.0 / (q_full * p_t_f)
            max_resid = float(onp.max(onp.abs(ratio - 1.0)))
            implied_err = cond_retained * 2.2e-16
            trustworthy = implied_err < 0.1 * max_resid if max_resid > 0 else True
            passed = max_resid < tol
            print(f"  degree={degree:3d} retained_rank={rank:3d}/{degree+1:<3d} "
                 f"cond={cond_retained:.3e} max|resid|={max_resid:.4e} "
                 f"implied_err={implied_err:.3e} {'OK' if trustworthy else 'SUSPECT'} "
                 f"pass={passed}", flush=True)
            if passed and trustworthy and chosen is None:
                chosen = {"degree": degree, "rank": rank, "cond": cond_retained,
                         "max_resid": max_resid, "q_min": float(q_full.min()),
                         "q_max": float(q_full.max())}

        if chosen is None:
            print(f"  {name}: NO degree in {DEGREES_TO_TRY} met tol={tol:.1e} -- "
                 f"using largest degree tried as the reported (non-passing) cost point", flush=True)

        # Halo cost: a degree-p Chebyshev-in-lambda_disc(dx_lvl) polynomial needs p cells of
        # support AT THAT LEVEL'S OWN dx (LOCAL_PRIOR_IMPLEMENTATION.md sec 0/2.7) -- expressed in
        # FINE-mesh-equivalent cells (F*p) for a fair cross-level cost comparison, and in bytes/
        # chunk at that level's own coarsened mesh resolution (sec 2.7's own per-stage convention:
        # 6 * A^2 * halo * 4B, A = chunk core side length AT THIS LEVEL's resolution).
        deg = chosen["degree"] if chosen else DEGREES_TO_TRY[-1]
        fine_cell_halo = F * deg
        chunk_res_lvl = 512 // F
        bytes_per_chunk = 6 * chunk_res_lvl ** 2 * deg * 4
        print(f"  --> chosen degree={deg} ({'PASSED' if chosen else 'DID NOT PASS'} tol), "
             f"level-native halo={deg} cells @ dx={dx_lvl:.3f}, "
             f"fine-mesh-equivalent halo={fine_cell_halo} cells, "
             f"halo bytes/chunk={bytes_per_chunk / 1e6:.3f} MB", flush=True)

        results.append({"name": name, "F": F, "dx": dx_lvl, "k_lo": k_lo, "k_hi": k_hi, "tol": tol,
                        "chosen": chosen, "degree_used": deg, "fine_cell_halo": fine_cell_halo,
                        "bytes_per_chunk": bytes_per_chunk})

    total_bytes = sum(r["bytes_per_chunk"] for r in results)
    all_passed = all(r["chosen"] is not None for r in results)
    print(f"\n=== Three-level total: {total_bytes / 1e6:.2f} MB/chunk "
         f"(sum of per-level halo exchanges, sec 2.7 per-stage convention); "
         f"all levels passed their own tol: {all_passed} ===", flush=True)

    # Honest single-level reference point, using TODAY's VERIFIED degree (120, B's own raw
    # Chebyshev degree, from prior_symbol_fit_svd_recipe.py -- corrected; NOT 60/"Q-label-120" as
    # previously mis-stated to the user). IMPORTANT CAVEAT printed explicitly: this reference point
    # itself never passed the 1e-3 gate at k<=0.3 (best measured: 1.13%) -- it is the best-known
    # single-level COST, not a passing baseline. That gap is the whole reason three-level exists.
    single_level_degree = 120
    single_level_bytes = 6 * 512 ** 2 * single_level_degree * 4
    print(f"Single-level reference (degree={single_level_degree}, fine mesh only, e1-only basis): "
         f"{single_level_bytes / 1e6:.2f} MB/chunk -- NOTE: this configuration measured 1.13% at "
         f"k<=0.3, i.e. it did NOT pass the 1e-3 gate either; quoted as a cost floor for the "
         f"single-level approach, not a passing comparator.", flush=True)
    if total_bytes > 0:
        print(f"Three-level halo-cost ratio vs single-level reference: "
             f"{single_level_bytes / total_bytes:.2f}x", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
