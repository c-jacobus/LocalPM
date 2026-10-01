"""Session-2 priority #7 completion: compare S_theta(k) between the baseline model and A3
(gated stencil), on the SAME 12 LH sims, same reduced config (RES_PM=RES_PART=512, N_P=6).
This is the direct test of sec 0's own thesis: does a local nonlinear correction reduce
cosmology-sensitivity, or is it a disguised transfer function?
"""
from pathlib import Path

import numpy as onp

BASE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/s_theta_lh")
A3_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/s_theta_lh_a3")


def load_all(cache_dir, sim_ids):
    results = []
    for sid in sim_ids:
        p = cache_dir / f"sim{sid}_Tk.npz"
        if not p.exists():
            continue
        d = onp.load(p)
        results.append({k: d[k] for k in d.files})
    return results


def regress_at_k(results, k_target, k_tol_frac=0.15):
    rows = []
    for r in results:
        k = r["k"]
        idx = onp.argmin(onp.abs(k - k_target))
        if abs(k[idx] - k_target) / k_target > k_tol_frac:
            continue
        T = r["T"][idx]
        if not onp.isfinite(T) or T <= 0:
            continue
        rows.append((onp.log(float(r["sigma_8"])), onp.log(float(r["Omega_m"])),
                    onp.log(float(r["h"])), onp.log(float(r["n_s"])), onp.log(T)))
    if len(rows) < 6:
        return None, len(rows)
    rows = onp.array(rows)
    X = onp.column_stack([onp.ones(len(rows)), rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]])
    y = rows[:, 4]
    coef, res, rank, sv = onp.linalg.lstsq(X, y, rcond=None)
    # condition number of the design matrix (per the critique's own request: with 4 regressors +
    # intercept and small n, LH multicollinearity could be inflating S_sigma8 on its own)
    cond = onp.linalg.cond(X)
    return coef, len(rows), cond


if __name__ == "__main__":
    sim_ids = list(range(12))
    base_results = load_all(BASE_DIR, sim_ids)
    a3_results = load_all(A3_DIR, sim_ids)
    print(f"baseline: {len(base_results)} sims, A3: {len(a3_results)} sims (same sim_ids={sim_ids})")

    print(f"\n{'k':>6} | {'S_sigma8 (base)':>16} | {'S_sigma8 (A3)':>14} | {'cond# (base)':>12} | {'cond# (A3)':>10}")
    for k_target in (0.05, 0.1, 0.2, 0.3, 0.5):
        coef_b, n_b, cond_b = regress_at_k(base_results, k_target)
        coef_a, n_a, cond_a = regress_at_k(a3_results, k_target)
        sb = coef_b[1] if coef_b is not None else float("nan")
        sa = coef_a[1] if coef_a is not None else float("nan")
        print(f"{k_target:>6} | {sb:>16.4f} | {sa:>14.4f} | {cond_b:>12.1f} | {cond_a:>10.1f}")

    print("\nDONE")
