"""Session-2, third follow-up critique, priority #5: compare S_sigma8 between the ORIGINAL A3
S_theta sweep (fixed eps_soft=0.3*dx_mesh across all 12 LH sims) and this new one (fixed
eps_soft=0.4*dx_mesh across the SAME 12 sims) -- both use a SINGLE, non-per-cosmology-tuned value,
so this is a clean "which fixed choice generalizes better" comparison."""
from pathlib import Path

import numpy as onp

DIR_03 = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/s_theta_lh_a3")
DIR_04 = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/s_theta_lh_a3_eps04")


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
    r03 = load_all(DIR_03, sim_ids)
    r04 = load_all(DIR_04, sim_ids)
    print(f"eps=0.3: {len(r03)} sims, eps=0.4: {len(r04)} sims", flush=True)

    print(f"\n{'k':>6} | {'S_sigma8 (eps=0.3)':>18} | {'S_sigma8 (eps=0.4)':>18} | {'|eps0.4|/|eps0.3|':>18}")
    for k_target in (0.05, 0.1, 0.2, 0.3, 0.5):
        c03, n03 = regress_at_k(r03, k_target)
        c04, n04 = regress_at_k(r04, k_target)
        s03 = c03[1] if c03 is not None else float("nan")
        s04 = c04[1] if c04 is not None else float("nan")
        ratio = abs(s04) / abs(s03) if (c03 is not None and c04 is not None) else float("nan")
        print(f"{k_target:>6} | {s03:>18.4f} | {s04:>18.4f} | {ratio:>18.4f}")

    print("\nDONE")
