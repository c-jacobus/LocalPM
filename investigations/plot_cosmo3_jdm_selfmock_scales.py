"""DM-only self-mock posteriors at different pyramid smoothing scales (SAMPLING_RESULTS 9.154): corner plots + per-chain drift.
    python plot_cosmo3_jdm_selfmock_scales.py [--from T0=60] -> figures/cosmo3_jdm_self_scales_{1x,1x_seeds,2x}.png"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); a = sys.argv[1:]; T0 = int(a[a.index("--from") + 1]) if "--from" in a else 60; sys.argv = sys.argv[:1]
from hyppm.plotting.corner import corner             # noqa: E402
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = [0.3152, 0.8079, 0.6736]


def load(run):
    X = [np.array([[q["Om"], q["s8"], q["h"]] for q in json.loads(f.read_text())["rec"] if q["t"] >= T0]) for f in sorted((R / f"cosmo3_muse_{run}/jhmc").glob("chain_c*.json"))]; X = [x for x in X if len(x) >= 20]
    n = min(len(x) for x in X); A = np.stack([x[-n:] for x in X]); nh = n // 2; H = np.concatenate([A[:, :nh], A[:, nh:2 * nh]]); Wv = H.var(1, ddof=1).mean(0); Bv = nh * H.mean(1).var(0, ddof=1); rh = np.sqrt(((nh - 1) / nh * Wv + Bv / nh) / Wv)
    print(f"{run:18s} {len(A)} x {n}: mean {np.round(A.reshape(-1, 3).mean(0), 4)} sd {np.round(A.reshape(-1, 3).std(0), 4)} R-hat {np.round(rh, 2)} | per-chain sigma_8 first half -> second half: " + "  ".join(f"{x[:nh, 1].mean():.4f}->{x[nh:, 1].mean():.4f}" for x in A))
    return A.reshape(-1, 3), len(A), n, rh.max()


def fig(sets, title, name):
    S = {}
    for run, lab in sets:
        P, m, n, rh = load(run); S[f"{lab}: {m} x {n}, R-hat {rh:.2f}"] = P
    f_, _ = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR, title=title); f_.savefig(ROOT / "figures" / name, dpi=170); print("->", f"figures/{name}\n")


fig([("jdm_self_L2", "pyramid L2: 15.6 Mpc/$h$ cells"), ("jdm_self_L3", "pyramid L3: 31 Mpc/$h$ cells")], "DM-only SELF-MOCK (seed 1000), 1x force mesh, unknown phases:\njoint HMC at two smoothing scales", "cosmo3_jdm_self_scales_1x.png")
fig([("jdm_self_L2", "seed 1000"), ("jdm_self_L2_s1001", "seed 1001"), ("jdm_self_L2_s1002", "seed 1002"), ("jdm_self_L2_s1003", "seed 1003")], "DM-only SELF-MOCKS, 1x force mesh, pyramid L2 (15.6 Mpc/$h$):\nfour data seeds", "cosmo3_jdm_self_scales_1x_seeds.png")
fig([("jdm2_self_L2", "2x mesh, pyramid L2: 15.6 Mpc/$h$"), ("jdm2_self_L3", "2x mesh, pyramid L3: 31 Mpc/$h$")], "DM-only SELF-MOCK (seed 1000), 2x force mesh: NOT CONVERGED\n(chains have not left their burn-in positions)", "cosmo3_jdm_self_scales_2x.png")
