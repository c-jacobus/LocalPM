"""SAMPLING_RESULTS 9.83: the P(k)-only model-error covariance from train boxes' post-fit P0/P2 residuals (galpk_{T}_k{K}_ph*.npz),
excluding DM_TEST (comma list): mu = mean residual (the systematic incl. shot noise, subtracted from the data), C = [(1-lam) S + lam diag S]
(1 + 1/n), lam = DM_PKSHRINK (0.2). -> galpkcov_{T}_k{K}{_loo_<box>}.npz.     python cosmo3_gal_pkcov_build.py T K"""
import glob, os, re, sys
import numpy as np
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"; T, K = sys.argv[1], sys.argv[2]; EXC = os.environ.get("DM_TEST", "3001").split(","); lam = float(os.environ.get("DM_PKSHRINK", 0.2))
fs = sorted(f for f in glob.glob(R + f"galpk_{T}_k{K}_ph*.npz") if not any(f"_ph{e}." in f for e in EXC)); Rr = np.array([np.load(f)["r"] for f in fs]); n = len(fs)
mu = Rr.mean(0); S = np.cov(Rr.T); C = ((1 - lam) * S + lam * np.diag(np.diag(S))) * (1 + 1.0 / n)
out = os.environ.get("DM_PKOUT", f"galpkcov_{T}_k{K}.npz"); np.savez(R + out, mu=mu, C=C, n=n)
Pd = np.load(fs[0])["Pd"].ravel(); print(f"{T} k<={K}: {n} train boxes; mean residual / P (P0 shells): " + " ".join(f"{v:+.3f}" for v in (mu / Pd)[:11]) + f"; sd/P0 at 0.05 {np.sqrt(C[1, 1]) / Pd[1]:.4f} -> {out}")
