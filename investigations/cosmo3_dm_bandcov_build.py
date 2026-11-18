"""SAMPLING_RESULTS 9.79: per-band parameter-direction model-error covariance from the train boxes' bandcal files (all but DM_TEST):
Sigma_b = E[beta_b beta_b'] - E[G_b^-1] (second moment incl. the systematic mean, minus the noise-only part), clipped PSD.
    python cosmo3_dm_bandcov_build.py [SUFFIX]  -> $R/cosmo3_dm/bandcov{SUFFIX}_n{N}.npz"""
import glob, os, re, sys
import numpy as np
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"; SUF = sys.argv[1] if len(sys.argv) > 1 else ""; TEST = os.environ.get("DM_TEST", "3001")
EXC = TEST.split(","); fs = sorted(f for f in glob.glob(R + f"bandcal{SUF}_ph*.npz") if not any(f"ph{e}" in f for e in EXC)); Z = [np.load(f) for f in fs]; n = len(Z); bands = Z[0]["bands"]
B = np.array([z["beta"] for z in Z]); Gi = np.array([z["Ginv"] for z in Z]); out = []
print(f"{n} train boxes; per band: mean beta / sqrt(G^-1) (systematic), sd ratio (scatter / noise), model-error sd / stat sd")
for b in range(len(bands) - 1):
    M2 = np.einsum("ni,nj->ij", B[:, b], B[:, b]) / n; S = M2 - Gi[:, b].mean(0); w, V = np.linalg.eigh(S); S = (V * np.maximum(w, 0)) @ V.T; out.append(S)
    sd0 = np.sqrt(np.diag(Gi[:, b].mean(0)))
    print(f"  {bands[b]:.2f}-{bands[b + 1]:.2f}: mean " + " ".join(f"{v:+.2f}" for v in B[:, b].mean(0) / sd0) + "  | scatter/noise " + " ".join(f"{v:.2f}" for v in B[:, b].std(0) / sd0)
          + "  | model-error sd / stat " + " ".join(f"{v:.2f}" for v in np.sqrt(np.diag(S)) / sd0))
nb_ = len(bands) - 1; Bf = B.reshape(n, -1); M2 = Bf.T @ Bf / n; D = np.zeros_like(M2)
for b in range(nb_):
    D[3 * b:3 * b + 3, 3 * b:3 * b + 3] = Gi[:, b].mean(0)
w, V = np.linalg.eigh(M2 - D); Sf = (V * np.maximum(w, 0)) @ V.T; c = Sf / np.sqrt(np.outer(np.diag(Sf), np.diag(Sf)) + 1e-300)
print("full cross-band covariance (9.79 fix): correlation of the omega_m errors between bands:"); print(np.round(c[0::3, 0::3], 2))
mu = Bf.mean(0); C1 = np.cov(Bf.T); w, V = np.linalg.eigh(C1 - D); Ssc = (V * np.maximum(w, 0)) @ V.T
Sdeb = Ssc + C1 / n                                    # 9.80: the debiased form: scatter (noise removed) + the mean's estimation error
print("debiased form: mean shift per band (omega_m, stat units) " + " ".join(f"{v:+.2f}" for v in mu[0::3] / np.sqrt(np.array([Gi[:, b].mean(0)[0, 0] for b in range(nb_)])))
      + "; scatter sd / stat " + " ".join(f"{v:.2f}" for v in np.sqrt(np.diag(Ssc)[0::3] / np.array([Gi[:, b].mean(0)[0, 0] for b in range(nb_)]))))
np.savez(R + os.environ.get("DM_BOUT", f"bandcov{SUF}_n{n}.npz"), bands=bands, Sigma=np.array(out), Sfull=Sf, n_train=n, mu=mu, Sdeb=Sdeb); print("->", R + f"bandcov{SUF}_n{n}.npz")
