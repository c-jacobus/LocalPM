"""Unknown-phase chains per FoG method on Abacus ph3001 (SAMPLING_RESULTS 9.149): corner of (Omega_m, sigma_8, h) + per-run summary incl. b1.
    python plot_cosmo3_jpo_corner.py [--from T0=70]  -> figures/cosmo3_jpo_corner_methods.png, results/cosmo3_jpo_methods.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); a = sys.argv[1:]; T0 = int(a[a.index("--from") + 1]) if "--from" in a else 70; sys.argv = sys.argv[:1]
from hyppm.plotting.corner import corner             # noqa: E402
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = np.array([0.3152, 0.8079, 0.6736]); S, out = {}, {}
RUNS = [("jpo_kick_k03", "HEFT, production kick ($\\alpha$ 0.6)", T0), ("jpo_lap_k03", "HEFT, exponential profile ($\\alpha$ 0.9)", T0), ("jpo_bm_k03", "HEFT, bimodal ($\\alpha$ 1.1)", T0), ("jpo_bm_mock_k03", "self-mock of the bimodal model (validation)", T0), ("jpo_s3_k03", "S3 collapse tracer (256$^3$, $\\theta$ only)", 30)]
for run, lab, t0 in RUNS:
    X = []
    for f in sorted((R / f"cosmo3_muse_{run}/jhmc").glob("chain_c*.json")):
        rec = [q for q in json.loads(f.read_text())["rec"] if q["t"] >= t0]
        if len(rec) >= 10:
            X.append(np.array([[q["Om"], q["s8"], q["h"], q["p"][3]] for q in rec]))
    if len(X) < 2:
        print(f"{run}: fewer than 2 chains past trajectory {t0} -- skipped"); continue
    n = min(len(x) for x in X); A = np.stack([x[-n:] for x in X]); P = A.reshape(-1, 4); nh = n // 2; H = np.concatenate([A[:, :nh], A[:, nh:2 * nh]]); Wv = H.var(1, ddof=1).mean(0); Bv = nh * H.mean(1).var(0, ddof=1)
    rh = np.sqrt(((nh - 1) / nh * Wv + Bv / nh) / np.maximum(Wv, 1e-300)); m, s = P.mean(0), P.std(0); sw = np.sqrt(A.var(1, ddof=1).mean(0))
    print(f"{run:14s} {len(A)} x {n}:  " + "  ".join(f"{nm} {m[i]:.4f} +- {s[i]:.4f} ({(m[i] - TR[i]) / s[i]:+.1f})" for i, nm in enumerate(["Omega_m", "sigma_8", "h"])) + f"  b1/c1 {m[3]:.3f} +- {s[3]:.3f} | within-chain sd {np.round(sw[:3], 4)} | split-R-hat {np.round(rh, 2)}")
    S[f"{lab}: {len(A)} x {n}, R-hat {rh[:3].max():.1f}"] = P[:, :3]; out[run] = dict(chains=len(A), n=n, mean=m.tolist(), sd=s.tolist(), sd_within=sw.tolist(), rhat=rh.tolist())
(ROOT / "results" / "cosmo3_jpo_methods.json").write_text(json.dumps(out, indent=1))
if S:
    fig, _ = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=list(TR), title="Abacus ph3001, unknown phases, $k \\leq 0.3$: joint HMC per FoG method\n(FoG strength fixed at its known-phase value; marginalised banded noise)")
    fig.savefig(ROOT / "figures" / "cosmo3_jpo_corner_methods.png", dpi=170); print("-> figures/cosmo3_jpo_corner_methods.png")
