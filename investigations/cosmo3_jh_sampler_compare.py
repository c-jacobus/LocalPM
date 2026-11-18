"""Sampler comparison on one target (SAMPLING_RESULTS 9.136): per chain, means / sd / autocorrelation time / gradients per effective sample.
    python cosmo3_jh_sampler_compare.py RUN  tag[:from[:to]] ...     # RUN = cosmo3_muse_<RUN>; records with from <= t < to"""
import json, sys
from pathlib import Path
import numpy as np
RUN = sys.argv[1]; J = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_{RUN}/jhmc"); NM = ["omega_m", "lnA", "h", "b1", "Omega_m", "sigma_8"]


def tau_of(x):                                         # integrated autocorrelation time (trajectories), Geyer-style truncation at the first negative pair
    z = x - x.mean(); v = (z * z).mean(); s = 0.0
    for k in range(1, len(x) // 3, 2):
        pair = ((z[:-k] * z[k:]).mean() + (z[:-k - 1] * z[k + 1:]).mean()) / v
        if pair < 0:
            break
        s += pair
    return 1 + 2 * s


print(f"{'chain':8s} {'sampler':6s} {'n':>4s} {'acc':>5s} {'eps':>6s} {'L':>4s} | mean (" + ", ".join(NM) + ") | sd | tau [trajectories] | gradients per effective sample (worst parameter)")
out = {}
for a in sys.argv[2:]:
    q = a.split(":"); t = q[0]; f0 = int(q[1]) if len(q) > 1 else 0; f1 = int(q[2]) if len(q) > 2 else 10 ** 9
    rec = [r for r in json.loads((J / f"chain_{t}.json").read_text())["rec"] if f0 <= r["t"] < f1]
    if len(rec) < 12:
        print(f"{t}: {len(rec)} records"); continue
    X = np.array([[r["p"][0], r["p"][1], r["h"], r["p"][3], r["Om"], r["s8"]] for r in rec]); Lm = float(np.mean([r.get("L", 24) for r in rec])); tau = np.array([tau_of(X[:, j]) for j in range(6)])
    smp = rec[-1].get("sampler", "hmc"); acc = float(np.mean([r["acc"] for r in rec])); out[t] = dict(n=len(rec), mean=X.mean(0).tolist(), sd=X.std(0).tolist(), tau=tau.tolist(), grad_per_ess=float(Lm * tau.max()))
    print(f"{t:8s} {smp:6s} {len(rec):4d} {acc:5.2f} {np.median([r['eps'] for r in rec]):6.3f} {Lm:4.0f} | " + " ".join(f"{v:.4f}" for v in X.mean(0)) + " | " + " ".join(f"{v:.4f}" for v in X.std(0)) + " | " + " ".join(f"{v:5.1f}" for v in tau) + f" | {Lm * tau.max():6.0f}")
