"""SAMPLING_RESULTS 9.112 check 1: the HMC energy identity. For a reversible, volume-preserving integrator and an equilibrium state,
E[exp(-dH)] = 1 at ANY step size; a wrong force or a non-symplectic map breaks it. Chains at FIXED eps (no adaptation) from the self-mock's
exact truth draw (cosmo3_muse.py jhmc, tags eid_*), dH per trajectory; block bootstrap (blocks of 5) for the error of the mean. Also the
second-order integrator's scaling sd(dH) ~ eps^2 and the acceptance.
    python cosmo3_jhmc_identity.py [TAG ...]   -> results/cosmo3_jhmc_identity.json
"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_jhmc_k03/jhmc"); ROOT = Path(__file__).resolve().parents[1]
tags = sys.argv[1:] or ["eid_003", "eid_006", "eid_006b", "eid_009"]; rng = np.random.default_rng(0); out = {}
print(f"{'tag':10s} {'eps':>6s} {'n':>4s} {'<exp(-dH)>':>18s} {'sd(dH)':>8s} {'mean dH':>8s} {'acc':>5s}  sd(dH)/eps^2")
for t in tags:
    f = D / f"chain_{t}.json"
    if not f.exists():
        print(f"{t:10s} (no record yet)"); continue
    R = json.loads(f.read_text())["rec"]; dH = np.array([r["dH"] if r["dH"] is not None else np.inf for r in R]); eps = np.median([r["eps"] for r in R])
    w = np.exp(-np.clip(dH, -50, 50)); n = len(w); nb = max(n // 5, 1)
    blocks = [w[i * 5:(i + 1) * 5] for i in range(nb)] if n >= 10 else [w[i:i + 1] for i in range(n)]
    bs = [np.mean(np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])) for _ in range(2000)]
    m, e = float(w.mean()), float(np.std(bs)); sd = float(np.std(dH[np.isfinite(dH)]))
    out[t] = dict(eps=float(eps), n=n, mean_exp_minus_dH=m, err=e, sd_dH=sd, mean_dH=float(np.mean(dH[np.isfinite(dH)])), acc=float(np.mean([r["acc"] for r in R])))
    print(f"{t:10s} {eps:6.4f} {n:4d} {m:8.3f} +- {e:6.3f}   {sd:8.3f} {out[t]['mean_dH']:+8.3f} {out[t]['acc']:5.2f}  {sd / eps ** 2:8.1f}")
(ROOT / "results" / "cosmo3_jhmc_identity.json").write_text(json.dumps(out, indent=1))
