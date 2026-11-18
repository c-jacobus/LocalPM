"""Pulls (mean - truth) / sigma of cosmo3_dm_fixed chains (second halves), for omega_m, ln A_s, h, Omega_m, sigma_8.
    python cosmo3_dm_pulls.py TAG ...   (TAG = the chain_<TAG>.npz name)"""
import sys, numpy as np
from scipy.interpolate import make_interp_spline
R = "/pscratch/sd/c/cjacobus/hyppm_runs/"; CT = np.load(R + "cosmo3_pk_sat/camb_table_cb.npz"); sp = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8 = lambda t: float(np.exp(make_interp_spline(CT["H"], sp(t[0]), axis=0, k=3)(t[2]))) * np.exp(0.5 * (t[1] - np.log(2.083e-9 * 1e10)))
tru = np.array([0.14303, 3.03665, 0.6736]); T = np.r_[tru, tru[0] / tru[2] ** 2, s8(tru)]
for tag in sys.argv[1:]:
    z = np.load(R + f"cosmo3_dm/chain_{tag}.npz"); th = z["th"]; n = len(th); th = th[n // 2:]
    X = np.c_[th, th[:, 0] / th[:, 2] ** 2, [s8(t) for t in th]]; m, s = X.mean(0), X.std(0)
    print(f"{tag:34s} steps {n}: " + "  ".join(f"{nm} {(m[i] - T[i]) / s[i]:+5.1f}σ" for i, nm in enumerate(("ω_m", "lnA", "h", "Ωm", "σ8"))) + f"   σ8 {m[4]:.5f}±{s[4]:.5f}")
