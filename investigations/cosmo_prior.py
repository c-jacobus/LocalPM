"""SAMPLING_RESULTS 9.52: the prior p(eta | phi), eta = (ln sigma_p, beta, f_s, c_delta, c_d2, c_s2, c_lap, a), phi = (Omega_m, ln sigma_8, h), from the per-cosmology fits, excluding c000 and anything named in CP_EXCLUDE: least squares eta = mean + B (phi - phi0) with each cosmology weighted by its fit's covariance; prior covariance = the scatter about that relation (fit noise included: conservative) + the mean's. Reports c000 as a leave-out test.
    python cosmo_prior.py [KMAX]  ->  results/cosmo_prior_k<KMAX>.json"""
import glob, json, os, sys
import numpy as onp
KMAX = sys.argv[1] if len(sys.argv) > 1 else "0.3"; RES = "/global/u1/c/cjacobus/LocalPM/results"; EX = os.environ.get("CP_EXCLUDE", "c000").split(",")
FT = os.environ.get("CP_FITTAG", ""); FS = sorted(glob.glob(f"{RES}/cosmo_prior_fit{FT}_*_k{KMAX}.json")); A = [json.load(open(f)) for f in FS]; A_in = [r for r in A if not any(e in r["name"] for e in EX)]; names = A[0]["names"]; phi0 = onp.array([0.31522, onp.log(0.8079), 0.6736])
Phi = onp.array([[r["ctrl"]["Om"], onp.log(r["ctrl"]["s8"]), r["ctrl"]["h"]] for r in A_in]); E = onp.array([r["mean"] for r in A_in]); n = len(A_in); print(f"{n} cosmologies (of {len(A)}), k_max {KMAX}; Omega_m {Phi[:, 0].min():.3f}-{Phi[:, 0].max():.3f}, sigma_8 {onp.exp(Phi[:, 1]).min():.3f}-{onp.exp(Phi[:, 1]).max():.3f}, h {Phi[:, 2].min():.3f}-{Phi[:, 2].max():.3f}")
D = onp.c_[onp.ones(n), Phi - phi0]; W = onp.array([1.0 / onp.array(r["cov"]).diagonal() for r in A_in]); NP_ = E.shape[1]; mean = onp.zeros(NP_); B = onp.zeros((NP_, 3)); Res = onp.zeros_like(E); sdb = onp.zeros((NP_, 4))
for j in range(NP_):                                     # weighted by the fit's own variance + an intrinsic floor (one pass)
    w = W[:, j]; b = onp.linalg.solve((D * w[:, None]).T @ D, (D * w[:, None]).T @ E[:, j]); r_ = E[:, j] - D @ b; v0 = max(r_.var() - onp.mean(1 / w), 0.0); w = 1.0 / (1 / w + v0); XtX = (D * w[:, None]).T @ D; b = onp.linalg.solve(XtX, (D * w[:, None]).T @ E[:, j]); mean[j] = b[0]; B[j] = b[1:]; Res[:, j] = E[:, j] - D @ b; sdb[j] = onp.sqrt(onp.diag(onp.linalg.inv(XtX)))
C = onp.cov(Res.T) * (n - 1) / max(n - 4, 1)
print(f"{'':11s} {'at c000 cosmology':>18s} {'d/dOm':>9s} {'d/dlns8':>9s} {'d/dh':>9s} {'scatter':>8s} {'median fit sd':>13s}")
for j in range(NP_):
    print(f"{names[j]:11s} {mean[j]:9.3f} +- {sdb[j, 0]:.3f} {B[j, 0]:9.2f} {B[j, 1]:9.2f} {B[j, 2]:9.2f} {onp.sqrt(C[j, j]):8.3f} {onp.median(onp.sqrt(1 / W[:, j])):13.3f}")
print("corr of the scatter:\n", onp.round(onp.corrcoef(Res.T), 2))
for r in A:
    if any(e in r["name"] for e in EX):
        p = onp.array([r["ctrl"]["Om"], onp.log(r["ctrl"]["s8"]), r["ctrl"]["h"]]); pr = mean + B @ (p - phi0); e = onp.array(r["mean"]); tot = onp.sqrt(onp.diag(C) + onp.diag(onp.array(r["cov"]))); print(f"LEFT OUT {r['name']}: fit {onp.round(e, 3)}\n   predicted {onp.round(pr, 3)}\n   pull {onp.round((e - pr) / tot, 1)}")
json.dump(dict(mean=mean.tolist(), B=B.tolist(), cov=C.tolist(), phi0=phi0.tolist(), n_cosmo=n, names=names, kmax=KMAX, excluded=EX), open(f"{RES}/cosmo_prior{FT}_k{KMAX}.json", "w"), indent=1)
