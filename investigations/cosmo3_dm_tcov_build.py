"""SAMPLING_RESULTS 9.75: T0^2(k) and the covariance of ln T over c000 TRAIN boxes (every data_ph*_cbmf2.npz except the held-out
DM_TEST, default 3001): per box ln(P_aba / P_fwd) at fixed phases, MF 2, cb normalisation. -> $R/cosmo3_dm/tk_c000_mf2_n{N}.npz
(k, lnT2_0) and tcov_c000_mf2_n{N}.npz (k, S, n_train, boxes)."""
import glob, os, re
import numpy as np
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"; TEST = os.environ.get("DM_TEST", "3001")
fs = sorted(f for f in glob.glob(R + "data_ph*_cbmf2.npz") if TEST not in f); boxes = [re.search(r"ph(\d+)_", f).group(1) for f in fs]
L = np.array([np.log(np.load(f)["P_aba"] / np.load(f)["P_fwd"]) for f in fs]); k = np.load(fs[0])["k"]; n = len(fs)
T0 = L.mean(0); S = np.cov(L.T); np.savez(R + f"tk_c000_mf2_n{n}.npz", k=k, lnT2_0=T0); np.savez(R + f"tcov_c000_mf2_n{n}.npz", k=k, S=S, n_train=n, boxes=boxes)
z = np.load(R + f"data_ph{TEST}_cbmf2.npz"); lt = np.log(z["P_aba"] / z["P_fwd"]); sd = np.sqrt(np.diag(S)); C = S / np.outer(sd, sd)
print(f"{n} train boxes: {' '.join(boxes)}")
print(" k      T0^2     sd(lnT) per box   held-out (lnT - T0)/sd   corr with next bin")
for i in range(len(k)):
    if k[i] <= 0.32: print(f"{k[i]:.3f}  {np.exp(T0[i]):.4f}   {sd[i]:.5f}          {(lt[i] - T0[i]) / sd[i]:+.2f}               {C[i, i + 1]:+.2f}")
m = k <= 0.3; ev = np.linalg.eigvalsh(C[np.ix_(m, m)]); print("correlation-matrix eigenvalues (k <= 0.3):", np.round(ev[::-1], 2))
