"""Validation gate of the recalibrated-noise pipeline (SAMPLING_RESULTS 9.174), run by slurm/cosmo3_k2_validate.sbatch BEFORE the posterior chains start.
Reads the score-at-truth records made through the chains' own environment file (cosmo3_jh_dm_mf2w5_L2_k2_env.sh) and asserts:
  mocks (noise drawn from the model): chi^2 per coarse cell within 3% of 1; mean fixed-phase Newton shift within 3 standard errors of 0 in every parameter;
  Abacus + held kernel: chi^2 per cell in [0.8, 1.05]; |sigma_8 shift| < 0.0015 (9.173 b: +0.0006);
  Abacus + cosmology-scaled kernel: the same likelihood value at the calibration cosmology (chi^2 per cell equal to the held kernel's to 1e-6).
-> results/gate_cosmo3_k2_validate.json; exit code 1 on failure."""
import json, sys
from pathlib import Path
import numpy as np
RES = Path(__file__).resolve().parents[1] / "results"; ld = lambda n: json.loads((RES / f"cosmo3_jscore_{n}.json").read_text()); out = {}; ok = True
m = ld("k2val_mock"); dd = np.array([v["d_derived"] for v in m.values()]); c2 = np.mean([v["chi2_per_cell"] for v in m.values()]); z = dd.mean(0) / (dd.std(0, ddof=1) / np.sqrt(len(dd)))
out["mock"] = dict(n=len(dd), chi2_per_cell=float(c2), shift=dd.mean(0).tolist(), shift_over_se=z.tolist(), passed=bool(abs(c2 - 1) < 0.03 and np.all(np.abs(z) < 3)))
a = ld("k2val_aba_kh"); da = np.array([v["d_derived"] for v in a.values()]); ca = np.mean([v["chi2_per_cell"] for v in a.values()])
out["abacus_kernel_held"] = dict(n=len(da), chi2_per_cell=float(ca), shift=da.mean(0).tolist(), passed=bool(0.8 < ca < 1.05 and abs(da.mean(0)[1]) < 0.0015))
s = ld("k2val_aba_ks"); cs = np.mean([v["chi2_per_cell"] for v in s.values()]); ds = np.array([v["d_derived"] for v in s.values()])
out["abacus_kernel_s8"] = dict(n=len(ds), chi2_per_cell=float(cs), shift=ds.mean(0).tolist(), passed=bool(abs(cs - ca) < 1e-6 and np.all(np.isfinite(ds))))
ok = all(v["passed"] for v in out.values()); out["passed"] = ok
for k, v in out.items():
    print(k, v)
(RES / "gate_cosmo3_k2_validate.json").write_text(json.dumps(out, indent=1)); sys.exit(0 if ok else 1)
