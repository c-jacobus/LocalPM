"""SAMPLING_RESULTS 9.66: summarise the fixed-phase Metropolis chains (cosmo3_pk.py fixedchain): theta = (omega_m, ln 10^10 A_s, h) -> (Omega_m, sigma_8, h),
sigma_8 from the CAMB table (sigma_8 scales as sqrt(A_s)); burn-in = the first third; means, sds, thirds for stationarity, acceptance.
    python cosmo3_pk_fixedchain_report.py chain.npz [chain.npz ...]      (env C3P_CAMB: the table)
"""
import os, sys
import numpy as np
from scipy.interpolate import make_interp_spline
CT = np.load(os.environ.get("C3P_CAMB", "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat/camb_table.npz")); AS_REF = 2.083e-9
sp8 = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8_of = lambda wm, h, lnA: float(np.exp(make_interp_spline(CT["H"], sp8(wm), axis=0, k=3)(h))) * np.exp(0.5 * (lnA - np.log(AS_REF * 1e10)))
T = dict(Om=0.31522, s8=0.8079, h=0.6736)
for f in sys.argv[1:]:
    z = np.load(f, allow_pickle=True); th = z["th"]; q = z["q"]; n = len(th); b = n // 3
    Om = th[:, 0] / th[:, 2] ** 2; s8 = np.array([s8_of(t[0], t[2], t[1]) for t in th]); h = th[:, 2]; a = q[:, -1]
    print(f"{f.split('/')[-1]}: {n} states, acceptance {float(z['acc']) / max(1, n - 1):.2f}, k_max {float(z['kcut'])}, boxes {len(z['boxes'])}")
    for lab, sl in (("post burn-in", slice(b, n)), ("third 2", slice(b, 2 * b)), ("third 3", slice(2 * b, n))):
        print(f"  {lab:12s} Omega_m {Om[sl].mean():.4f} +- {Om[sl].std():.4f} ({(Om[sl].mean() - T['Om']) / max(Om[sl].std(), 1e-9):+.1f})  sigma_8 {s8[sl].mean():.4f} +- {s8[sl].std():.4f} ({(s8[sl].mean() - T['s8']) / max(s8[sl].std(), 1e-9):+.1f})  h {h[sl].mean():.4f} +- {h[sl].std():.4f} ({(h[sl].mean() - T['h']) / max(h[sl].std(), 1e-9):+.1f})  a {a[sl].mean():.3f}  omega_m {th[sl, 0].mean():.4f}")
