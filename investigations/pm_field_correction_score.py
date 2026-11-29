"""Score-at-truth summary for the coarse-grid field corrections (SAMPLING_RESULTS 9.167 c): results/cosmo3_jscore_jscore_L<l>_C<option>_<mode>_i<infl>_z<mean0>.json
(jh128_logs/jscore_corr.sh) next to the no-correction and FFT-transfer arms of 9.164. Per arm over the 19 Abacus boxes: the fixed-phase Newton shift of
(Omega_m, sigma_8, h) (mean +- se), the fixed-phase sd from the arm's own Hessian (what marginalising the correction costs), and chi^2 per coarse cell."""
import json, sys
from pathlib import Path
import numpy as np
RES = Path(__file__).resolve().parents[1] / "results"; L = sys.argv[1] if len(sys.argv) > 1 else "2"; out = {}
arms = [("none", RES / f"cosmo3_jscore_jscore_L{L}_T0.json"), ("FFT T(k), held", RES / f"cosmo3_jscore_jscore_L{L}_T1.json"), ("coarse cubic stencil, held (9.164 b)", RES / f"cosmo3_jscore_jscore_L{L}_T2.json")]
for f in sorted(RES.glob(f"cosmo3_jscore_jscore_L{L}_C*.json")):
    o, mode, infl, z0 = f.stem.split(f"_L{L}_C")[1].rsplit("_", 3); arms.append((f"{o}, {'held' if mode == 'fixed' else 'marginalised'}" + (f", prior x{infl[1:]}" if infl != "i1" else "") + (", centred on 0" if z0 == "z1" else ""), f))
print(f"pyramid level {L}; 19 Abacus boxes\n{'arm':52s} chi2/cell | Newton shift Omega_m, sigma_8, h (+- se over boxes)                         | fixed-phase sd (Omega_m, sigma_8, h)      | sigma_8 shift / sd")
for name, f in arms:
    if not f.exists():
        continue
    z = json.loads(f.read_text()); k = [b for b in z if b.startswith("aba")]; dd = np.array([z[b]["d_derived"] for b in k]); m, se = dd.mean(0), dd.std(0, ddof=1) / np.sqrt(len(k)); H = np.array(z[k[0]]["H"])
    Jq = np.array([[1 / 0.6736 ** 2, 0, -2 * 0.14302696 / 0.6736 ** 3], [0, 0, 0], [0, 0, 1]])   # sigma_8 row from the boxes themselves: regress d_derived on dp
    dp = np.array([z[b]["dp"] for b in k]); Jq[1] = np.linalg.lstsq(dp, dd[:, 1], rcond=None)[0]; sdq = np.sqrt(np.diag(Jq @ np.linalg.inv(H) @ Jq.T)); c2 = np.mean([z[b]["chi2_per_cell"] for b in k])
    out[name] = dict(shift=m.tolist(), se=se.tolist(), sd_fixed=sdq.tolist(), chi2_per_cell=float(c2))
    print(f"{name:52s} {c2:8.3f}  | " + "  ".join(f"{m[i]:+.5f} +- {se[i]:.5f}" for i in range(3)) + " | " + " ".join(f"{v:.5f}" for v in sdq) + f" | {m[1] / sdq[1]:+.1f}")
(RES / f"pm_field_correction_score_L{L}.json").write_text(json.dumps(out, indent=1))
