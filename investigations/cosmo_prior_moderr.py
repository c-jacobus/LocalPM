"""SAMPLING_RESULTS 9.53: the model-error covariance, measured on the real-HOD boxes at their TRUE cosmologies, c000 left out.
Each box's residual r at its fit's posterior mean obeys E[r r^T] = Pi (N + M) Pi^T, Pi the projection off the fit's parameters, N its known noise (data + the sim mean's).
So S = mean_i (r_i r_i^T - Pi_i N_i Pi_i^T) estimates M in the directions the bias and kernel cannot absorb; whatever they can absorb is in the prior's scatter instead.
Only eigenmodes above their bootstrap noise (over boxes) are kept, so an insignificant matrix gives M = 0 rather than the positive part of noise. M is added to C / N_eff: it does not shrink with volume.
    python cosmo_prior_moderr.py KMAX  ->  results/cosmo_prior_moderr_k<KMAX>.json"""
import glob, json, os, sys
import numpy as np
K = sys.argv[1]; RES = "/global/u1/c/cjacobus/LocalPM/results"; EX = "c000"; NSIG = float(os.environ.get("CP_MERR_NSIG", 2.0)); LAM = float(os.environ.get("CP_MERR_LAMBDA", 1.0)); TAG = os.environ.get("CP_MERR_TAG", ""); SUBM = os.environ.get("CP_MERR_SHIFT", "0") == "1"; SCALE = float(os.environ.get("CP_MERR_SCALE", 1.0))      # 9.54: LAM scales the noise subtracted; SHIFT = 1 moves the mean residual into a shift of the model and measures M about it
A = [json.load(open(f)) for f in sorted(glob.glob(f"{RES}/cosmo_prior_fit2_*_k{K}.json"))]; A = [r for r in A if EX not in r["name"]]; n = len(A); p = len(A[0]["r"])


def term(r):
    R = np.array(r["r"]); J = np.array(r["J"]); Cs = np.array(r["C0"]) * (1.0 / 64 + r["lev"]); Ci = np.linalg.inv(Cs); Pi = np.eye(p) - J @ np.linalg.pinv(J.T @ Ci @ J, rcond=1e-10) @ J.T @ Ci     # the noise at this fit's own leverage, not the average nT / N (too large by ~3)
    return (lambda R_: np.outer(R_, R_))(R - RM) - LAM * Pi @ Cs @ Pi.T, R


RM = np.mean([r["r"] for r in A], 0) if SUBM else 0.0; T, Rs = zip(*[term(r) for r in A]); T = np.array(T); Rs = np.array(Rs); S = T.mean(0); S = 0.5 * (S + S.T)
C64 = np.array(A[0]["C0"]) / 64.0; Ld = np.linalg.cholesky(C64); Sw = np.linalg.solve(Ld, np.linalg.solve(Ld, S).T)        # whitened by the data's own noise at N_eff 64
w, V = np.linalg.eigh(0.5 * (Sw + Sw.T)); rng = np.random.default_rng(1); B = np.zeros((400, p))
for b in range(400):
    i = rng.integers(0, n, n); Sb = T[i].mean(0); Swb = np.linalg.solve(Ld, np.linalg.solve(Ld, 0.5 * (Sb + Sb.T)).T); B[b] = np.einsum("ij,jk,ki->i", V.T, Swb, V)    # the same modes, resampled boxes
sd = B.std(0); keep = (w > 0) & (w > NSIG * sd); M_w = (V[:, keep] * w[keep]) @ V[:, keep].T; M = SCALE * Ld @ M_w @ Ld.T
mz = Rs.mean(0) / np.sqrt(np.diag(C64)); me = Rs.std(0, ddof=1) / np.sqrt(n) / np.sqrt(np.diag(C64)); nb = p // 2; kc = np.array(A[0]["kc"]); kuse = kc[(kc >= 0.06) & (kc <= float(K))]
print(f"k_max {K}: {n} boxes, {p} bins. Eigenvalues of M in units of the data's variance at N_eff 64, largest 6: {np.round(w[::-1][:6], 3)}; their bootstrap sd {np.round(sd[::-1][:6], 3)}; kept {keep.sum()} modes")
print(f"mean residual in data sigma at N_eff 64, P0: {np.round(mz[:nb], 2)}\n  its error {np.round(me[:nb], 2)}\nP2: {np.round(mz[nb:], 2)}\n  its error {np.round(me[nb:], 2)}; k {np.round(kuse, 3)}")
print(f"sqrt(diag M) / data sigma at N_eff 64, P0: {np.round(np.sqrt(np.diag(M) / np.diag(C64))[:nb], 2)}, P2: {np.round(np.sqrt(np.diag(M) / np.diag(C64))[nb:], 2)}; extra chi^2-units over 20 bins at N_eff 256: {np.trace(np.linalg.solve(C64 / 4, M)):.1f}")
print(f"leverage median {np.median([r['lev'] for r in A]):.4f} vs 1 / 64 = {1 / 64:.4f}; whitened residual chi^2 at the best fit, median over boxes {np.median([np.array(r['r']) @ np.linalg.solve(np.array(r['C0']) * (1.0 / 64 + r['lev']), np.array(r['r'])) for r in A]):.1f} / {p} bins, 9 parameters; e over boxes: {np.round(np.mean([r['mean'][8] for r in A]), 3)} +- {np.round(np.std([r['mean'][8] for r in A]) / np.sqrt(n), 3)}")
out = dict(M=M.tolist(), eig=w.tolist(), eig_sd=sd.tolist(), kept=int(keep.sum()), n=n, kmax=K)
if SUBM:
    out["shift"] = (RM if isinstance(RM, np.ndarray) else np.asarray(RM)).tolist()
json.dump(out, open(f"{RES}/cosmo_prior_moderr{TAG}_k{K}.json", "w"), indent=1)
