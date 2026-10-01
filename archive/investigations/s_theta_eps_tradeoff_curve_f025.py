"""Session-2, fifth follow-up critique, priority #1 (highest priority): 'the S_sigma8-negative
conclusion was only measured at f=0.1 -- run (f=0.25, eps_soft=0.15) and (f=0.25, eps_soft=0.2),
both P_ratio and S_sigma8, and settle whether f=0.25 can pass the S_theta gate while also beating
baseline P(k), which the f=0.1 tradeoff curve could not.' Same 12-sim LH ensemble/regression
machinery as `s_theta_eps_tradeoff_curve.py`, just pointed at the new f=0.25 cache dirs."""
from pathlib import Path

import numpy as onp

from s_theta_eps_tradeoff_curve import load_all, regress_at_k

BASE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
DIRS = {
    0.15: BASE / "s_theta_lh_a3_f0.25_eps0.15",
    0.2: BASE / "s_theta_lh_a3_f0.25_eps0.2",
}

# already-measured max|P_ratio-1| at k<=1.0, f=0.25 (this session + the earlier 2D grid)
P_RATIO_F025 = {0.15: 0.1441, 0.2: 0.1275, 0.3: 0.1187, 0.4: 0.1185, 0.6: 0.1246}
BASELINE_P_RATIO = 0.1324
S_THETA_GATE = 0.05

if __name__ == "__main__":
    sim_ids = list(range(12))
    all_r = {eps: load_all(d, sim_ids) for eps, d in DIRS.items()}
    for eps, r in all_r.items():
        print(f"eps={eps}: {len(r)} sims", flush=True)

    print(f"\n{'k':>6} | " + " | ".join(f"eps={eps:>5}" for eps in DIRS))
    s_at_05 = {}
    for k_target in (0.05, 0.1, 0.2, 0.3, 0.5):
        row = f"{k_target:>6} | "
        for eps, r in all_r.items():
            c, n = regress_at_k(r, k_target)
            s = c[1] if c is not None else float("nan")
            if abs(k_target - 0.5) < 1e-9:
                s_at_05[eps] = s
            row += f"{s:>9.4f} | "
        print(row)

    print(f"\n=== f=0.25 gate check (|S_sigma8(k=0.5)| < {S_THETA_GATE}) ===")
    print(f"{'eps':>6} {'S_sigma8(k=0.5)':>16} {'passes gate':>12} {'P_ratio(k<=1.0)':>16} "
         f"{'beats baseline':>15}")
    for eps in DIRS:
        s = s_at_05.get(eps, float("nan"))
        passes = abs(s) < S_THETA_GATE if onp.isfinite(s) else False
        p = P_RATIO_F025[eps]
        beats = p < BASELINE_P_RATIO
        print(f"{eps:>6} {s:>16.4f} {str(passes):>12} {p:>16.4f} {str(beats):>15}")

    print("\nDONE")
