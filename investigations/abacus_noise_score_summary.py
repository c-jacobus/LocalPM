"""Score at the truth under the recalibrated noise models (SAMPLING_RESULTS 9.173): results/cosmo3_jscore_jscore_L<l>_N<noise>_K<kernel>_<set>.json next to the
old over-estimated white level (jscore_L<l>_T0). Per arm: chi^2 per coarse cell, the mean fixed-phase Newton shift over the boxes (+- se), and the
fixed-phase sd of sigma_8 from the arm's own Hessian."""
import json, sys
from pathlib import Path
import numpy as np
RES = Path(__file__).resolve().parents[1] / "results"; out = {}
for l in (sys.argv[1:] or ["2"]):
    arms = [("old white level (noise over-estimated)", RES / f"cosmo3_jscore_jscore_L{l}_T0.json", "aba")]
    for f in sorted(RES.glob(f"cosmo3_jscore_jscore_L{l}_N*.json")):
        nz, kn, st = f.stem.split(f"_L{l}_N")[1].split("_K")[0], f.stem.split("_K")[1].rsplit("_", 1)[0], f.stem.rsplit("_", 1)[1]
        arms.append((f"{'white, recalibrated' if nz == 'white' else 'n0 (1 + c L)'}{'' if kn == 'none' else ' + kernel ' + kn}{' [self-mocks]' if st == 'mock' else ''}", f, "mock" if st == "mock" else "aba"))
    print(f"level {l}\n{'arm':52s} n  chi2/cell | Newton shift Omega_m, sigma_8, h (+- se)                                 | sigma_8 fixed-phase sd | shift / sd of one box (omega_m, lnA, h)")
    for name, f, pre in arms:
        if not f.exists():
            continue
        z = json.loads(f.read_text()); k = [b for b in z if b.startswith(pre)]; dd = np.array([z[b]["d_derived"] for b in k]); m, se = dd.mean(0), dd.std(0, ddof=1) / np.sqrt(len(k)); dp = np.array([z[b]["dp"] for b in k]); sd = np.array(z[k[0]]["sd_fixed"])
        s8sd = float(np.abs(np.linalg.lstsq(dp, dd[:, 1], rcond=None)[0]) @ sd) if len(k) > 3 else float("nan"); c2 = float(np.mean([z[b]["chi2_per_cell"] for b in k]))
        out[f"L{l} {name}"] = dict(n=len(k), chi2_per_cell=c2, shift=m.tolist(), se=se.tolist(), theta_shift_over_sd=(dp.mean(0) / sd).tolist(), sd_fixed_theta=sd.tolist())
        print(f"{name:52s} {len(k):2d} {c2:8.3f}  | " + "  ".join(f"{m[i]:+.5f} +- {se[i]:.5f}" for i in range(3)) + f" | theta sd {np.round(sd, 5)} | {np.round(dp.mean(0) / sd, 1)}")
(RES / "abacus_noise_score_summary.json").write_text(json.dumps(out, indent=1))
