"""Invariance test of the joint sampler on self-mocks (SAMPLING_RESULTS 9.163).

    python cosmo3_jdm_invariance.py [PREFIX=jdm2w_inv] [--bin 20]

For a self-mock, (theta_true, s_true) is an exact draw of the joint posterior. A chain STARTED there is in equilibrium from trajectory 0, and if the
sampler's kernel leaves the posterior invariant, theta_t - theta_true has mean zero over mocks at EVERY t (no burn-in, no convergence needed). A biased
kernel (wrong Jacobian, energy errors, a likelihood / prior mismatch) makes the seed-averaged theta_t - theta_true drift with t.
Reads $PSCRATCH/hyppm_runs/cosmo3_muse_<PREFIX>_s<seed>/jhmc/chain_c0.json; prints, per block of trajectories, the mean over seeds of (theta_t - truth) for
(Omega_m, sigma_8, h, omega_m, ln A), its standard error over seeds and the ratio; then the second half in units of each chain's own sd.
-> results/cosmo3_jdm_invariance_<PREFIX>.json
"""
import json, sys
from pathlib import Path
import numpy as np
a = sys.argv[1:]; PRE = a[0] if a and not a[0].startswith("--") else "jdm2w_inv"; BIN = int(a[a.index("--bin") + 1]) if "--bin" in a else 20
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); ROOT = Path(__file__).resolve().parents[1]; NM = ["Omega_m", "sigma_8", "h", "omega_m", "lnA"]; ch = {}
for d in sorted(R.glob(f"cosmo3_muse_{PRE}_s*")):
    f = d / "jhmc/chain_c0.json"
    if f.exists():
        rec = json.loads(f.read_text())["rec"]; x = np.array([[q["Om"], q["s8"], q["h"], q["p"][0], q["p"][1]] for q in rec]); tm = np.array([q["tm"] for q in rec if q.get("tm")], float)
        if len(x) >= BIN:
            ch[int(d.name.split("_s")[-1])] = (x, float(np.mean([q["acc"] for q in rec])), float(tm[:, :2].sum() / max(tm[:, 2:].sum(), 1)) if len(tm) else float("nan"))
seeds = sorted(ch); n = min(len(ch[s][0]) for s in seeds)
print(f"{PRE}: {len(seeds)} seeds {seeds}; trajectories per seed {[len(ch[s][0]) for s in seeds]}; HMC acceptance {np.round([ch[s][1] for s in seeds], 2)}; move acceptance {np.round([ch[s][2] for s in seeds], 2)}")
TRUTH = np.array([0.3152, 0.8079, 0.6736, 0.14302696453119998, 3.0366466285505247]); X = np.array([ch[s][0][:n] for s in seeds]) - TRUTH
print(f"start offsets (trajectory 0 minus the truth; nonzero = first trajectory's move), mean over seeds: {np.round(X[:, 0].mean(0), 5)}")
sd_late = X[:, n // 2:].std(1); print(f"within-chain sd over the second half, mean over seeds: {dict(zip(NM, np.round(sd_late.mean(0), 5).tolist()))}")
out = dict(prefix=PRE, seeds=seeds, n=int(n), blocks=[])
print(f"{'trajectories':>14s} | " + " | ".join(f"{m:>28s}" for m in NM) + "      (mean over seeds +- standard error [ratio])")
for b0 in range(0, n - BIN + 1, BIN):
    blk = X[:, b0:b0 + BIN].mean(1); m = blk.mean(0); se = blk.std(0, ddof=1) / np.sqrt(len(seeds)); out["blocks"].append(dict(t0=b0, mean=m.tolist(), se=se.tolist()))
    print(f"{b0:6d}-{b0 + BIN - 1:<6d} | " + " | ".join(f"{m[j]:+.5f} +- {se[j]:.5f} [{m[j] / se[j]:+5.1f}]" for j in range(5)))
late = X[:, n // 2:].mean(1); m = late.mean(0); se = late.std(0, ddof=1) / np.sqrt(len(seeds)); z = late / sd_late
print(f"second half ({n // 2}-{n}): mean offset {np.round(m, 5)}; standard error {np.round(se, 5)}; ratio {np.round(m / se, 1)}   ({NM})")
print("per seed, (second-half mean - truth) / that chain's sd (Omega_m, sigma_8, h): " + "; ".join(f"{s}: {np.round(z[i][:3], 1)}" for i, s in enumerate(seeds)))
print(f"mean over seeds of that pull: {np.round(z.mean(0)[:3], 2)}, rms {np.round(np.sqrt((z ** 2).mean(0))[:3], 2)}")
out.update(late_mean=m.tolist(), late_se=se.tolist(), pull_mean=z.mean(0).tolist(), pull_rms=np.sqrt((z ** 2).mean(0)).tolist())
(ROOT / "results" / f"cosmo3_jdm_invariance_{PRE}.json").write_text(json.dumps(out, indent=1))
