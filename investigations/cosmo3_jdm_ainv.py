"""Invariance test on Abacus (SAMPLING_RESULTS 9.164): chains started at (theta_true, each box's own true phases), per arm = pyramid level x model transfer.

    python cosmo3_jdm_ainv.py [--bin 10]      reads $PSCRATCH/hyppm_runs/cosmo3_muse_jdm2w_ainv_L<l>_T<t>_b<box>/jhmc/chain_c0.json -> results/cosmo3_jdm_ainv.json

Unlike a self-mock the truth is NOT guaranteed to be a posterior draw here: a drift of theta_t - truth common to the boxes is the model error's bias (the sampler's
own kernel passed 9.163). Per arm and block of trajectories: mean over boxes of theta_t - truth +- standard error over boxes; then the paired difference
T1 - T0 per box (same box, same seed) at each level, and each chain's own within-chain sd over its second half as the scale.
"""
import json, sys
from pathlib import Path
import numpy as np
a = sys.argv[1:]; BIN = int(a[a.index("--bin") + 1]) if "--bin" in a else 10; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = np.array([0.3152, 0.8079, 0.6736]); NM = ["Omega_m", "sigma_8", "h"]; C = {}
for d in sorted(R.glob("cosmo3_muse_jdm2w_ainv_L*_T*_b*")):
    f = d / "jhmc/chain_c0.json"
    if f.exists():
        _, _, lv, t, b = d.name[12:].split("_"); rec = json.loads(f.read_text())["rec"]
        if len(rec) >= BIN:
            C[(lv, t, b[1:])] = (np.array([[q["Om"], q["s8"], q["h"]] for q in rec]) - TR, float(np.mean([q["acc"] for q in rec])))
arms = sorted({k[:2] for k in C}); out = {}; n = min(len(v[0]) for v in C.values())
print(f"{len(C)} chains, {n} trajectories in common; lengths {sorted(len(v[0]) for v in C.values())}; HMC acceptance {np.round([v[1] for v in C.values()], 2)}")
for arm in arms:
    bx = sorted(k[2] for k in C if k[:2] == arm); X = np.array([C[arm + (b,)][0][:n] for b in bx]); sd = X[:, n // 2:].std(1).mean(0); out["_".join(arm)] = dict(boxes=bx, blocks=[])
    print(f"== {arm[0]} {dict(T0='no correction', T1='FFT transfer').get(arm[1], arm[1][1:])}: boxes {bx}; within-chain sd (second half, mean over boxes) {np.round(sd, 4)}")
    for b0 in list(range(0, n - BIN + 1, BIN)):
        blk = X[:, b0:b0 + BIN].mean(1); m = blk.mean(0); se = blk.std(0, ddof=1) / np.sqrt(len(bx)); out["_".join(arm)]["blocks"].append(dict(t0=b0, mean=m.tolist(), se=se.tolist(), per_box=blk.tolist()))
        print(f"   {b0:4d}-{b0 + BIN - 1:<4d} " + "  ".join(f"{NM[j]} {m[j]:+.4f} +- {se[j]:.4f} [{m[j] / se[j]:+5.1f}]" for j in range(3)) + "   per box Omega_m " + " ".join(f"{v:+.4f}" for v in blk[:, 0]) + " sigma_8 " + " ".join(f"{v:+.4f}" for v in blk[:, 1]))
for lv in sorted({k[0] for k in C}):
    bx = sorted(set(k[2] for k in C if k[:2] == (lv, "T0")) & set(k[2] for k in C if k[:2] == (lv, "T1")))
    if bx:
        D = np.array([C[(lv, "T1", b)][0][n // 2:n].mean(0) - C[(lv, "T0", b)][0][n // 2:n].mean(0) for b in bx]); m = D.mean(0); se = D.std(0, ddof=1) / np.sqrt(len(bx)); out[f"{lv}_paired_T1_minus_T0"] = dict(mean=m.tolist(), se=se.tolist())
        print(f"== {lv} paired (with T) - (no T), second half, mean over boxes: " + "  ".join(f"{NM[j]} {m[j]:+.4f} +- {se[j]:.4f}" for j in range(3)))
(Path(__file__).resolve().parents[1] / "results" / "cosmo3_jdm_ainv.json").write_text(json.dumps(out, indent=1))
