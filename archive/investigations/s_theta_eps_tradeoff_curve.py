"""Session-2, fourth follow-up critique, priority #3: the full accuracy/robustness tradeoff curve
across eps_soft_frac in {0.15, 0.2, 0.3, 0.4}, all on the SAME 12-sim LH ensemble."""
from pathlib import Path

import numpy as onp

BASE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
DIRS = {
    0.15: BASE / "s_theta_lh_a3_eps0.15",
    0.2: BASE / "s_theta_lh_a3_eps0.2",
    0.3: BASE / "s_theta_lh_a3",
    0.4: BASE / "s_theta_lh_a3_eps04",
}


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
    return coef, len(rows)


if __name__ == "__main__":
    sim_ids = list(range(12))
    all_r = {eps: load_all(d, sim_ids) for eps, d in DIRS.items()}
    for eps, r in all_r.items():
        print(f"eps={eps}: {len(r)} sims", flush=True)

    print(f"\n{'k':>6} | " + " | ".join(f"eps={eps:>5}" for eps in DIRS))
    for k_target in (0.05, 0.1, 0.2, 0.3, 0.5):
        row = f"{k_target:>6} | "
        for eps, r in all_r.items():
            c, n = regress_at_k(r, k_target)
            s = c[1] if c is not None else float("nan")
            row += f"{s:>9.4f} | "
        print(row)

    print("\nDONE")
