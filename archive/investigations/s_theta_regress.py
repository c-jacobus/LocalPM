"""Regress ln(T_i(k)) against each LH sim's own ln(sigma_8)/ln(Omega_m)/ln(h)/ln(n_s) to get an
APPROXIMATE `S_theta(k) = d ln T / d ln theta` from the Latin Hypercube ensemble (see
`s_theta_lh_sweep.py`'s own docstring for why this is a substitute for, not the literal spec of,
sec 5's paired-derivative-sim finite difference). Multivariate OLS controls for the other 3
parameters varying simultaneously -- the best available approximation to a partial derivative
given the LH design, not a true holding-everything-else-fixed measurement.
"""
import json
from pathlib import Path

import numpy as onp

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/s_theta_lh")


def load_all():
    results = []
    for p in sorted(CACHE_DIR.glob("sim*_Tk.npz")):
        d = onp.load(p)
        results.append({k: d[k] for k in d.files})
    return results


def regress_at_k(results, k_target, k_tol_frac=0.15):
    """For each sim, take the T(k) value at the bin nearest k_target (within k_tol_frac
    relative), then OLS-regress ln(T) on [1, ln(sigma_8), ln(Omega_m), ln(h), ln(n_s)]."""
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
    return coef, len(rows)  # coef = [intercept, S_sigma8, S_Omega_m, S_h, S_ns]


if __name__ == "__main__":
    results = load_all()
    print(f"Loaded {len(results)} LH sim results")
    if len(results) < 6:
        print("Too few sims for a meaningful regression yet -- rerun once more sims complete.")
    else:
        sigma_8s = [float(r["sigma_8"]) for r in results]
        Omega_ms = [float(r["Omega_m"]) for r in results]
        print(f"sigma_8 range: [{min(sigma_8s):.3f}, {max(sigma_8s):.3f}]")
        print(f"Omega_m range: [{min(Omega_ms):.3f}, {max(Omega_ms):.3f}]")
        for k_target in (0.05, 0.1, 0.2, 0.3, 0.5):
            coef, n = regress_at_k(results, k_target)
            if coef is None:
                print(f"k~{k_target}: too few valid sims ({n})")
                continue
            print(f"k~{k_target} (n={n}): S_sigma8={coef[1]:.4f}, S_Omega_m={coef[2]:.4f}, "
                 f"S_h={coef[3]:.4f}, S_ns={coef[4]:.4f}")
    print("DONE")
