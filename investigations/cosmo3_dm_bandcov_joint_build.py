"""SAMPLING_RESULTS 9.80: the debiased band covariance from the JOINT calibration (bandcalj*): mu = mean beta over train boxes, Sdeb = [cov(beta) -
mean noise covariance]_+ + cov / n, plus the full-second-moment Sfull. Usage: python cosmo3_dm_bandcov_joint_build.py SUF K  (DM_TEST excluded, comma list)
-> bandcovj{SUF}_k{K}_n{N}.npz (or DM_BOUT)"""
import glob, os, re, sys
import numpy as np
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"; SUF, K = sys.argv[1], sys.argv[2]; EXC = os.environ.get("DM_TEST", "3001").split(",")
fs = sorted(f for f in glob.glob(R + f"bandcalj{SUF}_k{K}_ph*.npz") if not any(f"_ph{e}." in f for e in EXC)); Z = [np.load(f) for f in fs]; n = len(Z)
B = np.array([z["beta"].ravel() for z in Z]); D = np.mean([z["Nfull"] for z in Z], 0); mu = B.mean(0); C1 = np.cov(B.T); lam = float(os.environ.get("DM_BSHRINK", 0)); C1 = (1 - lam) * C1 + lam * np.diag(np.diag(C1))   # 9.81: shrinkage toward the diagonal (n ~ p)
w, V = np.linalg.eigh(C1 - D); Ssc = (V * np.maximum(w, 0)) @ V.T; Sdeb = Ssc + C1 / n
w2, V2 = np.linalg.eigh(B.T @ B / n - D); Sf = (V2 * np.maximum(w2, 0)) @ V2.T
sd = np.sqrt(np.diag(D)); print(f"{SUF or '2x'} k<={K}: {n} boxes; mean / noise sd (omega_m per band) " + " ".join(f"{v:+.2f}" for v in (mu / sd)[0::3]) + "; scatter / noise " + " ".join(f"{v:.2f}" for v in (np.sqrt(np.diag(C1)) / sd)[0::3]))
out = os.environ.get("DM_BOUT", f"bandcovj{SUF}_k{K}_n{n}.npz"); np.savez(R + out, bands=Z[0]["bands"], Sigma=np.zeros((len(Z[0]["bands"]) - 1, 3, 3)), Sfull=Sf, mu=mu, Sdeb=Sdeb, n_train=n); print("->", out)
