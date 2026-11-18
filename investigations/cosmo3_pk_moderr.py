"""SAMPLING_RESULTS 9.64: a model-error covariance for the c000 stack chains, built the 9.53 way (cosmo_prior_moderr.py) but from
sub-stacks of Abacus boxes OUTSIDE stack A (stackB<N>_<i>, the boxes beyond the first 216 non-train ones) fit at the TRUE cosmology
with (x, a) profiled (the C3P_PULLS records). Each sub-stack's residual obeys E[r r^T] = Pi (N + M) Pi^T with N = C / N_sub its noise
and Pi the projection off the profiled parameters; S = mean_i (r_i r_i^T - Pi_i N_i Pi_i^T) estimates M, whitened by stack A's
noise C / 216; eigenmodes above NSIG bootstrap sd (over sub-stacks) are kept. M is added to C / N_stack and does not shrink with volume.

    python cosmo3_pk_moderr.py TAG KCUT  pulls_json [pulls_json ...]   -> results/cosmo3_pk_moderr_{TAG}_k{KCUT}.json
Env: CP_MERR_NSIG (2), CP_MERR_LAMBDA (1: the noise subtracted), CP_MERR_SCALE (1).
"""
import json
import os
import sys

import numpy as np

tag, kcut = sys.argv[1], sys.argv[2]
NSIG = float(os.environ.get("CP_MERR_NSIG", 2.0)); LAM = float(os.environ.get("CP_MERR_LAMBDA", 1.0)); SCALE = float(os.environ.get("CP_MERR_SCALE", 1.0))
A = [json.load(open(f)) for f in sys.argv[3:]]; n = len(A); p = len(A[0]["r0"]) + len(A[0]["r2"])
NA = 216


def term(d):
    r = np.r_[d["r0"], d["r2"]]; J = np.array(d["J"]); Cs = np.array(d["C"]); Ci = np.linalg.inv(Cs)
    Pi = np.eye(p) - J @ np.linalg.pinv(J.T @ Ci @ J, rcond=1e-10) @ J.T @ Ci
    return np.outer(r, r) - LAM * Pi @ Cs @ Pi.T, r


T, Rs = zip(*[term(d) for d in A]); T = np.array(T); Rs = np.array(Rs); S = 0.5 * (T.mean(0) + T.mean(0).T)
CA = np.array(A[0]["C1"]) / NA; Ld = np.linalg.cholesky(CA); Sw = np.linalg.solve(Ld, np.linalg.solve(Ld, S).T); Sw = 0.5 * (Sw + Sw.T)
w, V = np.linalg.eigh(Sw); rng = np.random.default_rng(1); B = np.zeros((400, p))
for b in range(400):
    i = rng.integers(0, n, n); Sb = 0.5 * (T[i].mean(0) + T[i].mean(0).T); Swb = np.linalg.solve(Ld, np.linalg.solve(Ld, Sb).T); B[b] = np.einsum("ij,jk,ki->i", V.T, Swb, V)
sd = B.std(0); keep = (w > 0) & (w > NSIG * sd); M_w = (V[:, keep] * w[keep]) @ V[:, keep].T; M = SCALE * Ld @ M_w @ Ld.T
nb = p // 2; k = np.array(A[0]["k"])
print(f"{tag} k_max {kcut}: {n} sub-stacks of {A[0]['nstack']} boxes, {p} bins. Eigenvalues of S in units of stack A's variance, largest 6: {np.round(w[::-1][:6], 2)}; bootstrap sd {np.round(sd[::-1][:6], 2)}; kept {keep.sum()} modes")
mz = Rs.mean(0) / np.sqrt(np.diag(CA)); me = Rs.std(0, ddof=1) / np.sqrt(n) / np.sqrt(np.diag(CA))
print(f"mean sub-stack residual in stack-A sigma, ln P0: {np.round(mz[:nb], 1)} +- {np.round(me[:nb], 1)}\n                                    P2: {np.round(mz[nb:], 1)} +- {np.round(me[nb:], 1)}; k {np.round(k, 3)}")
print(f"sqrt(diag M) / stack-A sigma, ln P0: {np.round(np.sqrt(np.maximum(np.diag(M), 0) / np.diag(CA))[:nb], 2)}; P2: {np.round(np.sqrt(np.maximum(np.diag(M), 0) / np.diag(CA))[nb:], 2)}; extra chi^2 units at N 216: {np.trace(np.linalg.solve(CA, M)):.1f}")
out = dict(M=M.tolist(), eig=w.tolist(), eig_sd=sd.tolist(), kept=int(keep.sum()), n=n, nsub=int(A[0]["nstack"]), kmax=kcut, tag=tag, files=sys.argv[3:])
fo = f"/global/u1/c/cjacobus/LocalPM/results/cosmo3_pk_moderr_{tag}_k{kcut}.json"; json.dump(out, open(fo, "w"), indent=1); print(f"-> {fo}")
