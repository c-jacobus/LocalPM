"""Per-chain and pooled summary of jhmc runs that sample the FoG strength (p[7]) -- SAMPLING_RESULTS 9.144.   python cosmo3_jh_alpha_summary.py RUN [RUN ...] [--from T0=70]"""
import json, sys
from pathlib import Path
import numpy as np
a = sys.argv[1:]; T0 = int(a[a.index("--from") + 1]) if "--from" in a else 70; RUNS = [r for i, r in enumerate(a) if not r.startswith("--") and (i == 0 or a[i - 1] != "--from")]
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); NM = ["Omega_m", "sigma_8", "h", "b1", "alpha"]; TR = np.array([0.3152, 0.8079, 0.6736, np.nan, np.nan]); out = {}
for run in RUNS:
    X = []; print(f"\n== {run}")
    for f in sorted((R / f"cosmo3_muse_{run}/jhmc").glob("chain_c*.json")):
        rec = json.loads(f.read_text())["rec"]; use = [q for q in rec if q["t"] >= T0]
        if len(use) < 10:
            print(f"  {f.stem[6:]}: {len(rec)} trajectories, {len(use)} after {T0} -- too short"); continue
        x = np.array([[q["Om"], q["s8"], q["h"], q["p"][3], q["p"][7] if len(q["p"]) > 7 else np.nan] for q in use]); X.append(x); ex = np.mean([q["dH"] is None or not np.isfinite(q["dH"]) for q in use])
        print(f"  {f.stem[6:]}: n {len(rec)} ({len(use)} used) acc {np.mean([q['acc'] for q in use]):.2f} box exits {ex:.2f} eps {np.median([q['eps'] for q in use]):.4f} | mean " + " ".join(f"{v:.4f}" for v in x.mean(0)) + " | sd " + " ".join(f"{v:.4f}" for v in x.std(0)))
    if len(X) >= 2:
        n = min(len(x) for x in X); A = np.stack([x[-n:] for x in X]); P = A.reshape(-1, 5); nh = n // 2; S = np.concatenate([A[:, :nh], A[:, nh:2 * nh]]); Wv = S.var(1, ddof=1).mean(0); Bv = nh * S.mean(1).var(0, ddof=1)
        rhat = np.sqrt(((nh - 1) / nh * Wv + Bv / nh) / np.maximum(Wv, 1e-300)); pm, ps = P.mean(0), P.std(0)
        print(f"  pooled {len(A)} x {n}:   " + "  ".join(f"{n_} {m:.4f} +- {s:.4f} ({(m - t) / s:+.1f})" if np.isfinite(t) else f"{n_} {m:.4f} +- {s:.4f}" for n_, m, s, t in zip(NM, pm, ps, TR)) + f"\n  split-R-hat " + " ".join(f"{v:.2f}" for v in rhat))
        out[run] = dict(n=n, chains=len(A), mean=pm.tolist(), sd=ps.tolist(), rhat=rhat.tolist())
(Path(__file__).resolve().parents[1] / "results" / "cosmo3_jh_alpha_summary.json").write_text(json.dumps(out, indent=1))
