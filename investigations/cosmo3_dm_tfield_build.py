"""SAMPLING_RESULTS 9.76: the FIELD-level transfer function and its error from the c000 TRAIN boxes (every data_ph*_cbmf2.npz but DM_TEST):
per box and shell, the least-squares field transfer T_b = P_x / P_fwd = r sqrt(P_aba / P_fwd) (what minimises |d - T m|^2 at fixed phases);
T = mean_b T_b; the post-T noise N = mean_b <|d - T m|^2> = P_aba - 2 T P_x + T^2 P_fwd; S_T = cov_b(T_b) (contains the noise's own
contribution to T_b, removed per run with the run's Fisher). -> $R/cosmo3_dm/tfield_c000_mf2_n{N}.npz"""
import glob, os, re
import numpy as np
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"; TEST = os.environ.get("DM_TEST", "3001"); EXCL = TEST.split(",")   # 9.78: a comma list = leave-one-out builds
SETT = os.environ.get("DM_TSET", "_cbmf2"); fs = sorted(f for f in glob.glob(R + f"data_ph*{SETT}.npz") if not any(e in f for e in EXCL)); boxes = [re.search(r"ph(\d+)_", f).group(1) for f in fs]
Z = [np.load(f) for f in fs]; k = Z[0]["k"]; n = len(fs)
Px = np.array([z["r"] * np.sqrt(z["P_aba"] * z["P_fwd"]) for z in Z]); Pf = np.array([z["P_fwd"] for z in Z]); Pa = np.array([z["P_aba"] for z in Z])
Tb = Px / Pf; T = Tb.mean(0); N = (Pa - 2 * T * Px + T ** 2 * Pf).mean(0); S = np.cov(Tb.T)
np.savez(R + os.environ.get("DM_TOUT", f"tfield_c000_mf2_n{n}.npz"), k=k, T=T, N=N, S=S, n_train=n, boxes=boxes)
z1 = np.load(R + f"data_ph{EXCL[0]}{SETT}.npz"); T1 = z1["r"] * np.sqrt(z1["P_aba"] / z1["P_fwd"]); sd = np.sqrt(np.diag(S))
print(f"{n} train boxes -> tfield_c000_mf2_n{n}.npz\n k      T       sd(T_b)   held-out (T - T)/sd   N/P_aba   P_err(no T)/P_aba")
for i in range(len(k)):
    if k[i] <= 0.62 and (i < 14 or i % 3 == 0): print(f"{k[i]:.3f}  {T[i]:.5f}  {sd[i]:.5f}    {(T1[i] - T[i]) / sd[i]:+.2f}                {N[i] / Pa.mean(0)[i]:.2e}   {Z[0]['P_err'][i] / Pa[0][i]:.2e}")
