"""Session-2, third follow-up critique, priorities #1-2 (the two that "may show there is no 89%
to explain"):

(1) The mu-calibration slope was always compared against 1.0, never against a measured CEILING --
    but OLS(ln mu_model ~ ln mu_true) is attenuated by regression dilution whenever mu_true itself
    carries noise (`slope_true = sigma_s^2/(sigma_s^2+sigma_n^2) < 1`), and mu_true is a finite-
    difference Jacobian of Quijote's own displacement field, badly under-resolved inside the
    M>=1e13 population this test and the HMF both use (R_200 at or below one force-mesh cell).
    Measures the ceiling the CHEAP way (no second sim needed): recompute mu_true with a 4th-order
    (5-point) central-difference stencil instead of the production 2nd-order one, and regress the
    two AGAINST EACH OTHER with the exact same calibration-curve machinery `mu_calibration_test.py`
    already uses for model-vs-truth. This bounds the FD-noise contribution directly.
(2) Stratify the SAME calibration slope by host halo mass (same cached FoF group sizes, one extra
    binning, no new dynamics) -- the critique's own prediction: slope should rise toward the
    ceiling as M grows (R_200/dx_mesh grows), if the deficit really is a resolution floor.

Reuses `mu_calibration_test.py`'s own `build_q_flat`/`compute_mu_field` and `collapse_roc.py`'s own
`build_fof_catalog`/`group_sizes_and_labels` unmodified; `deformation.deformation_tensor_4pt` is
the one new (additive, ceiling-measurement-only) function this needed.
"""
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

from collapse_roc import build_fof_catalog, group_sizes_and_labels, M_P
from deformation import wrap_pm, deformation_tensor_4pt, softened_mu
from mu_calibration_test import build_q_flat, compute_mu_field, CACHE_DIR, QUIJOTE_DIR
from quijote_realphase_wholebox_compare import BOXSIZE_SUPER, RES_PM as RES_PARTICLE

DX_PART = BOXSIZE_SUPER / RES_PARTICLE

# Mass bin edges matching the critique's own table (Msun/h), plus an open top bin.
MASS_EDGES = [1e13, 3e13, 7e13, 1e14, 3e14, 1e15, onp.inf]
N_MIN_EDGES = [round(m / M_P) for m in MASS_EDGES[:-1]] + [int(1e12)]  # particle-count edges


def compute_mu_field_4pt(x_flat, q_flat, eJ=1e-3):
    res = RES_PARTICLE
    x_grid = onp.asarray(x_flat).reshape(res, res, res, 3)
    q_grid = onp.asarray(q_flat).reshape(res, res, res, 3)
    import jax.numpy as jnp
    psi = wrap_pm(jnp.asarray(x_grid) - jnp.asarray(q_grid), BOXSIZE_SUPER)
    F = deformation_tensor_4pt(psi, DX_PART, BOXSIZE_SUPER)
    from deformation import invariants_from_F
    _, _, _, J = invariants_from_F(F)
    mu = softened_mu(J, eJ)
    return onp.asarray(mu).reshape(-1)


def calibration_slope(x_true_log, y_other_log, n_bins=10, min_per_bin=10):
    """Same binning convention as `mu_calibration_test.report`: bin by x (ln of the 'reference'
    side), report mean y per bin, fit a line through the bin MEANS (not the raw scatter -- this is
    what every slope number in this document to date has actually measured)."""
    if len(x_true_log) < 200:
        return None, 0
    lo, hi = onp.percentile(x_true_log, 1), onp.percentile(x_true_log, 99)
    if not onp.isfinite(lo) or not onp.isfinite(hi) or hi <= lo:
        return None, len(x_true_log)
    bins = onp.linspace(lo, hi, n_bins + 1)
    centers, means = [], []
    for i in range(n_bins):
        sel = (x_true_log >= bins[i]) & (x_true_log < bins[i + 1])
        if onp.sum(sel) < min_per_bin:
            continue
        centers.append(0.5 * (bins[i] + bins[i + 1]))
        means.append(float(onp.mean(y_other_log[sel])))
    if len(centers) < 2:
        return None, len(x_true_log)
    slope, _ = onp.polyfit(centers, means, 1)
    return float(slope), len(x_true_log)


def main():
    group_id = build_fof_catalog()
    group_size, _ = group_sizes_and_labels(group_id)
    del group_id
    host_mass = group_size.astype(onp.float64) * M_P

    q_flat = build_q_flat()

    print("Computing mu_true (2-point, production stencil) and mu_true_4pt (ceiling probe) from "
         "Quijote's own real z=0 field...", flush=True)
    disp_true = onp.load(QUIJOTE_DIR / "disp_z0.0.npy")
    x_true = ((q_flat.reshape(RES_PARTICLE, RES_PARTICLE, RES_PARTICLE, 3) + disp_true)
             % BOXSIZE_SUPER).reshape(-1, 3).astype(onp.float32)
    mu_true_2pt = compute_mu_field(x_true, q_flat)
    mu_true_4pt = compute_mu_field_4pt(x_true, q_flat)
    del disp_true, x_true

    model_files = {
        "baseline": "model_pos_respm1024.npy",
        "A3 (f=0.25,eps=0.4)": "a3_pos_respm1024_w3_f0.25_K1_eps0.4.npy",
    }
    mu_models = {}
    for label, fname in model_files.items():
        p = CACHE_DIR / fname
        if not p.exists():
            print(f"[skip] {label}: {fname} not found", flush=True)
            continue
        print(f"Computing mu_model for {label} ({fname})...", flush=True)
        x_model = onp.load(p)
        mu_models[label] = compute_mu_field(x_model, q_flat)
        del x_model

    halo_mask_all = host_mass >= MASS_EDGES[0]
    print(f"\nTotal M>=1e13 particles: {onp.sum(halo_mask_all)} "
         f"({100 * onp.mean(halo_mask_all):.2f}%)", flush=True)

    lt2_all = onp.log(mu_true_2pt[halo_mask_all])
    lt4_all = onp.log(mu_true_4pt[halo_mask_all])
    ceiling_all, n_all = calibration_slope(lt2_all, lt4_all)
    print(f"\n=== OVERALL (M>=1e13) ===")
    print(f"  CEILING (4pt vs 2pt, both truth): slope={ceiling_all}, n={n_all}")
    for label, mu_model in mu_models.items():
        lm_all = onp.log(mu_model[halo_mask_all])
        slope_all, _ = calibration_slope(lt2_all, lm_all)
        ratio = slope_all / ceiling_all if (slope_all is not None and ceiling_all) else None
        print(f"  {label}: slope={slope_all}, slope/ceiling={ratio}")

    print(f"\n=== STRATIFIED BY HOST HALO MASS ===")
    print(f"{'M range':>22} {'N_part':>12} {'ceiling':>10}", end="")
    for label in mu_models:
        print(f" {label + ' slope':>22} {label + ' /ceil':>12}", end="")
    print()
    results = {"mass_edges": onp.asarray(MASS_EDGES[:-1] + [MASS_EDGES[-2]])}
    for lo_m, hi_m in zip(MASS_EDGES[:-1], MASS_EDGES[1:]):
        sel = (host_mass >= lo_m) & (host_mass < hi_m)
        n = int(onp.sum(sel))
        label_range = f"[{lo_m:.0e},{hi_m:.0e})"
        if n < 200:
            print(f"{label_range:>22} {n:>12} {'(n<200)':>10}")
            continue
        lt2 = onp.log(mu_true_2pt[sel])
        lt4 = onp.log(mu_true_4pt[sel])
        ceiling, _ = calibration_slope(lt2, lt4)
        row = f"{label_range:>22} {n:>12} "
        row += f"{ceiling:>10.4f}" if ceiling is not None else f"{'--':>10}"
        for label, mu_model in mu_models.items():
            lm = onp.log(mu_model[sel])
            slope, _ = calibration_slope(lt2, lm)
            ratio = (slope / ceiling) if (slope is not None and ceiling) else None
            row += f" {slope if slope is not None else float('nan'):>22.4f}"
            row += f" {ratio if ratio is not None else float('nan'):>12.4f}"
        print(row, flush=True)
        results[f"n_{label_range}"] = n
        results[f"ceiling_{label_range}"] = ceiling if ceiling is not None else onp.nan

    onp.savez(CACHE_DIR / "mu_ceiling_and_mass_stratified_results.npz", **results)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
