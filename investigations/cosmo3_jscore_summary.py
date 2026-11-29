"""Summary of the score-at-truth test (SAMPLING_RESULTS 9.164): results/cosmo3_jscore_jscore_L<l>_T<t>.json -> a table per arm.
For data drawn from the model, E[dU/dtheta] at (theta_true, s_true) is 0. Per arm (pyramid level, model transfer or not): the likelihood's chi^2 per coarse cell at
the truth (1 = the noise level is calibrated), the mean over boxes of the fixed-phase Newton shift -H^-1 dU/dtheta in (Omega_m, sigma_8, h) (independent of the
noise level) with its standard error over boxes, and that mean in units of the fixed-phase sd (which scales as sqrt(noise level))."""
import json
from pathlib import Path
import numpy as np
RES = Path(__file__).resolve().parents[1] / "results"; TEST = ["aba3000", "aba3001", "aba3002", "aba3003"]; out = {}
J = np.array  # noqa
print(f"{'arm':10s} {'set':14s} {'n':>3s} {'chi2/cell':>9s} | mean Newton shift at fixed phases (Omega_m, sigma_8, h) +- se over boxes [mean / se] | mean shift / fixed-phase sd (omega_m, lnA, h)")
for l in (1, 2, 3):
    for t in (0, 1, 2):                                # 0 no transfer, 1 T(k) by FFT on the model field, 2 the coarse-grid stencil (no FFT)
        f = RES / f"cosmo3_jscore_jscore_L{l}_T{t}.json"
        if not f.exists():
            continue
        z = json.loads(f.read_text())
        for name, keys in (("mocks", [k for k in z if k.startswith("mock")]), ("Abacus all", [k for k in z if k.startswith("aba")]), ("Abacus test", [k for k in z if k in TEST])):
            if not keys:
                continue
            dd = np.array([z[k]["d_derived"] for k in keys]); zz = np.array([np.array(z[k]["dp"]) / np.array(z[k]["sd_fixed"]) for k in keys]); c2 = np.mean([z[k]["chi2_per_cell"] for k in keys])
            m, se = dd.mean(0), dd.std(0, ddof=1) / np.sqrt(len(keys)); out[f"L{l}_T{t}_{name}"] = dict(n=len(keys), chi2_per_cell=c2, shift=m.tolist(), se=se.tolist(), shift_sd=zz.mean(0).tolist(), shift_sd_scatter=zz.std(0, ddof=1).tolist())
            print(f"L{l} T{t}     {name:14s} {len(keys):3d} {c2:9.3f} | " + "  ".join(f"{m[i]:+.5f} +- {se[i]:.5f} [{m[i] / se[i]:+5.1f}]" for i in range(3)) + " | " + " ".join(f"{v:+.2f}" for v in zz.mean(0)) + "  (scatter " + " ".join(f"{v:.2f}" for v in zz.std(0, ddof=1)) + ")")
(RES / "cosmo3_jscore_summary.json").write_text(json.dumps(out, indent=1))
