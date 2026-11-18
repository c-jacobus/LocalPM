"""SAMPLING_RESULTS 9.107: convergence of the finite-difference MUSE H in the warm iterations given to the perturbed MAPs (cosmo3_muse.py fdconv).
For each run/tag/seed: H_.j(its) = -(g_j(its) - g_base(its)) / delta_j, all chains warm from the same base MAP; whitened by the run's J (sqrt diag),
next to the run's recorded FD H for that seed (30 warm iterations, base not re-run) and the frozen-phase value (its 0).
    python cosmo3_muse_fdconv_report.py RUN:TAG[:SEED] ...   e.g. lik_k04_conv:a:0 lik_k03:a:0
"""
import json, sys
from pathlib import Path
import numpy as np
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); DEL = np.array([0.006, 0.1, 0.013, 0.045]); NM = ["omega_m", "lnA", "h", "c_delta"]
for a in sys.argv[1:]:
    run, tag, *sd = a.split(":"); i = int(sd[0]) if sd else 0; D = R / f"cosmo3_muse_{run}"; O = D / f"fdconv_{tag}"
    J = np.array(json.loads((D / "round0.json").read_text())["J"]); sJ = np.sqrt(np.diag(J))
    if not (O / f"seed{i:03d}_base.npz").exists():
        print(a, "base not finished"); continue
    b = np.load(O / f"seed{i:03d}_base.npz"); print(f"== {run} seed {i}: H_jj / J_jj (column j = perturbed parameter); U base {b['U'][0]:.1f} -> {b['U'][-1]:.1f}")
    g0 = np.load(D / f"r0_sim{i:03d}.npz")["g"][:4]; fdrec = [(-(np.load(D / f"r0_fd{j}_{i:03d}.npz")["g"][:4] - g0) / DEL[j])[j] / J[j, j] if (D / f"r0_fd{j}_{i:03d}.npz").exists() else np.nan for j in range(4)]
    print(f"   {'its':>5s} " + " ".join(f"{n:>9s}" for n in NM))
    cols = {j: np.load(O / f"seed{i:03d}_d{j}.npz") for j in range(4) if (O / f"seed{i:03d}_d{j}.npz").exists()}
    for k, it in enumerate(b["its"]):
        print(f"   {it:5d} " + " ".join(f"{(-(cols[j]['g'][k][j] - b['g'][k][j]) / DEL[j] / J[j, j]) if j in cols else np.nan:9.3f}" for j in range(4)))
    print(f"   {'rec30':>5s} " + " ".join(f"{v:9.3f}" for v in fdrec) + "   (the run's recorded FD H, base not re-run)")
    if cols:
        print(f"   U along the perturbed chains (its 0 -> end): " + "; ".join(f"{NM[j]} {c['U'][0]:.1f} -> {c['U'][-1]:.1f}" for j, c in cols.items()))
