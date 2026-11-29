"""Truth-started chains of the noise-calibration study (SAMPLING_RESULTS 9.173): drift from the truth per arm.

    python cosmo3_jdm_noise_chains.py [--skip 10]   -> results/cosmo3_jdm_noise_chains.json

Self-mocks (seeds 1000-1003): `jdm2w_inv` (white noise, matched likelihood: the control of 9.163), `jdm2w_invP` (3% particle-subsample noise, old white
likelihood), `jdm2w_invM1` (Abacus-like noise n0 (1 + c L), OLD over-estimated white likelihood), `jdm2w_invM2` (the same noise, MATCHED likelihood and masses).
Abacus boxes 3000-3003, level 2: `T0` (old white level), `Clap-lap2-fixed` (old level + kernel), `K2` (recalibrated noise), `K2-lap-lap2` (recalibrated + kernel).
Per arm: common length n, mean over chains of theta - truth over the second half (+- standard error over chains), the rms offset, and the HMC acceptance."""
import json, sys
from pathlib import Path
import numpy as np
a = sys.argv[1:]; SK = int(a[a.index("--skip") + 1]) if "--skip" in a else 10; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = np.array([0.3152, 0.8079, 0.6736]); out = {}
ARMS = [("mock: white noise, matched likelihood", "jdm2w_inv_s{}", (1000, 1001, 1002, 1003)), ("mock: subsample noise, old white likelihood", "jdm2w_invP_s{}", (1000, 1001, 1002, 1003)),
        ("mock: Abacus-like noise, OLD white likelihood", "jdm2w_invM1_s{}", (1000, 1001, 1002, 1003)), ("mock: Abacus-like noise, MATCHED likelihood", "jdm2w_invM2_s{}", (1000, 1001, 1002, 1003)),
        ("Abacus: old white level", "jdm2w_ainv_L2_T0_b{}", (3000, 3001, 3002, 3003)), ("Abacus: old level + kernel", "jdm2w_ainv_L2_Clap-lap2-fixed_b{}", (3000, 3001, 3002, 3003)),
        ("Abacus: RECALIBRATED noise", "jdm2w_ainv_L2_K2_b{}", (3000, 3001, 3002, 3003)), ("Abacus: recalibrated noise + kernel", "jdm2w_ainv_L2_K2-lap-lap2_b{}", (3000, 3001, 3002, 3003))]
print(f"{'arm':48s} chains  n   acc | mean theta - truth, second half (Omega_m, sigma_8, h) +- se over chains            | rms offset")
for name, pat, ids in ARMS:
    C = []
    for i in ids:
        f = R / f"cosmo3_muse_{pat.format(i)}/jhmc/chain_c0.json"
        if f.exists():
            rec = json.loads(f.read_text())["rec"]
            if len(rec) >= SK + 10:
                C.append((np.array([[q["Om"], q["s8"], q["h"]] for q in rec]) - TR, float(np.mean([q["acc"] for q in rec]))))
    if len(C) < 2:
        print(f"{name:48s} {len(C)} chains with >= {SK + 10} trajectories"); continue
    n = min(len(c[0]) for c in C); h = max(SK, n // 2); X = np.array([c[0][h:n].mean(0) for c in C]); m, se = X.mean(0), X.std(0, ddof=1) / np.sqrt(len(C)); rms = np.sqrt(np.mean([(c[0][h:n] ** 2).mean(0) for c in C], 0))
    out[name] = dict(chains=len(C), n=int(n), window=[int(h), int(n)], mean=m.tolist(), se=se.tolist(), rms=rms.tolist(), acc=float(np.mean([c[1] for c in C])), per_chain=X.tolist())
    print(f"{name:48s} {len(C)}   {n:4d} {out[name]['acc']:.2f} | " + "  ".join(f"{m[j]:+.4f} +- {se[j]:.4f}" for j in range(3)) + f" | {np.round(rms, 4)}  (trajectories {h}-{n - 1})")
(Path(__file__).resolve().parents[1] / "results" / "cosmo3_jdm_noise_chains.json").write_text(json.dumps(out, indent=1))
