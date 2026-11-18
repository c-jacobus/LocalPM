"""DM-only pyramid joint HMC (SAMPLING_RESULTS 9.152): per-run pooled theta with pulls and split-R-hat, and the self-mock vs Abacus corner.
    python cosmo3_jdm_summary.py [--from T0=60] -> results/cosmo3_jdm_summary.json, figures/cosmo3_jdm_corner.png"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); a = sys.argv[1:]; T0 = int(a[a.index("--from") + 1]) if "--from" in a else 60; sys.argv = sys.argv[:1]
from hyppm.plotting.corner import corner             # noqa: E402
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = np.array([0.3152, 0.8079, 0.6736, 0.14303, 3.0366]); NM = ["Omega_m", "sigma_8", "h", "omega_m", "lnA"]; S, out = {}, {}
for run, lab in [("jdm_aba_L2", "Abacus, 1x force mesh, pyramid L2 (15.6 Mpc/h)"), ("jdm2_aba_L2", "Abacus, 2x force mesh, L2"), ("jdm2_aba_L3", "Abacus, 2x force mesh, L3 (31 Mpc/h)"), ("jdm_self_L2", "self-mock (1x), L2"), ("jdm_aba_L3", "Abacus, 1x, L3"), ("jdm_self_L3", "self-mock (1x), L3"), ("jdm_self_L2_s1001", "self-mock seed 1001 (1x), L2"), ("jdm_self_L2_s1002", "self-mock seed 1002 (1x), L2"), ("jdm_self_L2_s1003", "self-mock seed 1003 (1x), L2"), ("jdm2_self_L2", "self-mock (2x), L2"), ("jdm2_self_L3", "self-mock (2x), L3")]:
    X = []; info = []
    for f in sorted((R / f"cosmo3_muse_{run}/jhmc").glob("chain_c*.json")):
        rec = json.loads(f.read_text())["rec"]; use = [q for q in rec if q["t"] >= T0]; info.append((len(rec), float(np.mean([q["acc"] for q in use])) if use else 0, float(np.mean([q["dH"] is None for q in use])) if use else 0, float(np.median([q["eps"] for q in use])) if use else 0))
        if len(use) >= 10:
            X.append(np.array([[q["Om"], q["s8"], q["h"], q["p"][0], q["p"][1]] for q in use]))
    print(f"\n== {run} ({lab}): chains (n, acc, box exits, eps) " + " ".join(f"({n}, {a_:.2f}, {e:.2f}, {s_:.4f})" for n, a_, e, s_ in info))
    if len(X) < 2:
        print("   too short"); continue
    n = min(len(x) for x in X); A = np.stack([x[-n:] for x in X]); P = A.reshape(-1, 5); nh = n // 2; H = np.concatenate([A[:, :nh], A[:, nh:2 * nh]]); Wv = H.var(1, ddof=1).mean(0); Bv = nh * H.mean(1).var(0, ddof=1)
    rh = np.sqrt(((nh - 1) / nh * Wv + Bv / nh) / np.maximum(Wv, 1e-300)); m, s = P.mean(0), P.std(0); sw = np.sqrt(A.var(1, ddof=1).mean(0))
    print(f"   {len(A)} x {n}:  " + "  ".join(f"{NM[i]} {m[i]:.4f} +- {s[i]:.4f} ({(m[i] - TR[i]) / s[i]:+.1f})" for i in range(5)) + f"\n   offset from truth in %: " + " ".join(f"{NM[i]} {100 * (m[i] / TR[i] - 1):+.2f}" for i in range(5)) + f" | within-chain sd {np.round(sw[:3], 4)} | split-R-hat {np.round(rh, 2)}")
    S[f"{lab}: {len(A)} x {n}, R-hat {rh[:3].max():.2f}"] = P[:, :3]; out[run] = dict(chains=len(A), n=n, mean=m.tolist(), sd=s.tolist(), sd_within=sw.tolist(), rhat=rh.tolist())
(ROOT / "results" / "cosmo3_jdm_summary.json").write_text(json.dumps(out, indent=1))
if S:
    S = {k_: v_ for k_, v_ in list(S.items())[:4]}                      # the corner's palette: the seed-1000 self-mocks and Abacus at both levels
    fig, _ = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=list(TR[:3]), title="DM-only (real-space matter, no galaxies), unknown phases, pyramid likelihood:\njoint HMC on a self-mock and on Abacus ph3001 (128$^3$, 500 Mpc/$h$)")
    fig.savefig(ROOT / "figures" / "cosmo3_jdm_corner.png", dpi=170); print("\n-> figures/cosmo3_jdm_corner.png")
