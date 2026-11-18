"""SAMPLING_RESULTS 9.65: evaluate the fixed-phase scan (cosmo3_pk.py fixedscan): per box, chi^2 of the box's (ln P0, P2) against the model at each
theta point with a stochastic-only covariance, coefficients and noise amplitude held at the design's (x0, 1) or profiled under the chain's priors;
summed over boxes. Which theta the data prefer WITHOUT an emulator and WITHOUT sample variance. K galaxy channels: HEFT 5 (O_1 first, determined by
the mean-1 constraint) or the S3 ladder 7 (O_1 last), as cosmo3_pk.chan_setup.
    python cosmo3_pk_fixedscan_eval.py KCUT [held|profiled] [json_out]     (env C3P_OUT: the design dir with fixedscan/ and boxes/)
Covariance per bin (diagonal): the variance over the NREP noise draws at the truth, times C3P_FS_VARFAC (default 2: the data's own stochastic
realisation is as large as the model's and independent of it; the model draw is common to every theta point, so the PROFILE is noise-free up to it).
"""
import json, os, sys
from pathlib import Path
import numpy as onp
from scipy.optimize import minimize
D = Path(os.environ.get("C3P_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6")); Z = onp.load(D / "data.npz"); x0, kc = onp.asarray(Z["x0"]), Z["kc"]
kcut = float(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else "held"; jout = sys.argv[3] if len(sys.argv) > 3 else None; VF = float(os.environ.get("C3P_FS_VARFAC", 2.0))
# 9.68 (user: physical priors): C3P_POS=1 forbids negative coefficients (every channel incl. the mean-1-determined one; the optimiser works in x = exp(y) for the
# free ones and walls the determined one); C3P_PRIOR_SD="s1,s2,..." overrides the per-coefficient Gaussian prior widths (the field chains' 9.38 widths for S3).
POS = os.environ.get("C3P_POS", "0") == "1"; PSD = [float(v) for v in os.environ.get("C3P_PRIOR_SD", "").split(",") if v]
u = kc <= kcut; KK = onp.r_[u, u]; nu = int(u.sum()); tot = {}; per = {}; prof = {}
files = [f for f in sorted((D / "fixedscan").glob("ph*.npz")) if "_rep" not in f.name]      # 9.68: ph{PH}_rep64.npz hold only the truth draws
for f in files:
    z = onp.load(f, allow_pickle=True); ph = str(z["ph"]); y = onp.load(D / "boxes" / f"ph{ph}.npz")["y"]; yd = onp.concatenate([onp.log(y[0]), y[1]])[KK]
    K = int(z["X_rep"].shape[-1]) - 1; NX = K - 1; IDET = 0 if K == 5 else K - 1; free = [i for i in range(K) if i != IDET]
    SD = onp.array(PSD) if PSD else (onp.array([0.2, 0.1, 0.1, 0.5]) if K == 5 else onp.full(NX, 0.5)); SDa = 0.15

    def ctil(mm, x, a):
        lead = mm.shape[:-1]; c = onp.zeros(lead + (K + 1,)); c[..., free] = onp.broadcast_to(x, lead + (NX,)); c[..., IDET] = (1.0 - mm[..., free] @ x) / mm[..., IDET]; c[..., K] = a; return c
    c_ = ctil(z["m_rep"], x0, 1.0); P = onp.einsum("rlbij,ri,rj->rlb", z["X_rep"], c_, c_); W = onp.concatenate([onp.log(P[:, 0]), P[:, 1]], -1)[:, KK]
    var = VF * W.var(0, ddof=1) + 1e-14; Ci = onp.diag(1.0 / var)
    for nk in z["points"]:
        X, m = z[f"X_{nk}"], z[f"m_{nk}"]
        def chi(q):
            q = onp.r_[onp.exp(q[:NX]), q[NX]] if POS else q
            cc = ctil(m, q[:NX], q[NX]); Pm = onp.einsum("lbij,i,j->lb", X, cc, cc)
            if onp.any(Pm[0][u] <= 0) or (POS and cc[IDET] < 0):
                return 1e9
            mu = onp.concatenate([onp.log(Pm[0]), Pm[1]])[KK]; r = yd - mu; return r @ Ci @ r + ((((q[:NX] - x0) / SD) ** 2).sum() + ((q[NX] - 1) / SDa) ** 2 if mode == "profiled" else 0.0)
        if mode == "profiled":
            best = None
            for st in (onp.r_[x0, 1.0], onp.r_[x0, 1.15]):
                st = onp.r_[onp.log(onp.maximum(st[:NX], 0.02)), st[NX]] if POS else st
                r_ = minimize(chi, st, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-6, fatol=1e-8))
                if best is None or r_.fun < best.fun:
                    best = r_
            c2 = float(best.fun); prof.setdefault(nk, []).append((onp.r_[onp.exp(best.x[:NX]), best.x[NX]] if POS else best.x).tolist())
        else:
            c2 = float(chi(onp.r_[x0, 1.0]))
        tot.setdefault(nk, []).append(c2)
    per.setdefault("boxes", []).append(ph)
if mode == "joint":                                   # one (x, a) for all boxes per point, as the stack chain does: re-profile jointly
    tot = {}; prof = {}
    BX = []
    for f in files:
        z = onp.load(f, allow_pickle=True); ph = str(z["ph"]); y = onp.load(D / "boxes" / f"ph{ph}.npz")["y"]; yd = onp.concatenate([onp.log(y[0]), y[1]])[KK]
        c_ = ctil(z["m_rep"], x0, 1.0); P = onp.einsum("rlbij,ri,rj->rlb", z["X_rep"], c_, c_); W = onp.concatenate([onp.log(P[:, 0]), P[:, 1]], -1)[:, KK]
        BX.append((z, yd, 1.0 / (VF * W.var(0, ddof=1) + 1e-14)))
    for nk in onp.load(files[0], allow_pickle=True)["points"]:
        def chi_all(q):
            q = onp.r_[onp.exp(q[:NX]), q[NX]] if POS else q
            tot_ = 0.0
            for z, yd, iv in BX:
                cc = ctil(z[f"m_{nk}"], q[:NX], q[NX]); Pm = onp.einsum("lbij,i,j->lb", z[f"X_{nk}"], cc, cc)
                if onp.any(Pm[0][u] <= 0) or (POS and cc[IDET] < 0):
                    return 1e9
                mu = onp.concatenate([onp.log(Pm[0]), Pm[1]])[KK]; r = yd - mu; tot_ += float((r * r * iv).sum())
            return tot_ + (((q[:NX] - x0) / SD) ** 2).sum() + ((q[NX] - 1) / SDa) ** 2
        best = None
        for st in (onp.r_[x0, 1.0], onp.r_[x0, 1.15]):
            st = onp.r_[onp.log(onp.maximum(st[:NX], 0.02)), st[NX]] if POS else st
            r_ = minimize(chi_all, st, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-6, fatol=1e-8))
            if best is None or r_.fun < best.fun:
                best = r_
        bx_ = onp.r_[onp.exp(best.x[:NX]), best.x[NX]] if POS else best.x; bf_ = float(best.fun)
        if POS:                                       # polish on x with bounds x >= 0 (L-BFGS-B, numerical gradient), from the Nelder-Mead point
            chi_x = lambda q: chi_all(onp.r_[onp.log(onp.maximum(q[:NX], 1e-12)), q[NX]])
            r2 = minimize(chi_x, bx_, method="L-BFGS-B", bounds=[(0.0, None)] * NX + [(1e-3, None)], options=dict(maxiter=5000))
            if r2.fun < bf_:
                bx_, bf_ = r2.x, float(r2.fun)
        tot[nk] = [bf_]; prof[nk] = [onp.asarray(bx_).tolist()]
names = list(tot.keys()); th = onp.load(files[0], allow_pickle=True)["theta"]
print(f"fixed phases, k_max {kcut}, {mode}, var x {VF}: {len(files)} boxes, {int(KK.sum())} bins per box, K {K}, prior sd {SD.tolist()}{', POSITIVE coefficients' if POS else ''}")
print(f"  {'point':12s} {'omega_m':>8s} {'lnA':>7s} {'h':>7s}  chi2 total   per box")
ref = sum(tot["truth"])
for nk, v in tot.items():
    i = names.index(nk); print(f"  {nk:12s} {th[i][0]:8.4f} {th[i][1]:7.3f} {th[i][2]:7.4f}  {sum(v):10.1f} ({sum(v) - ref:+7.1f})  " + " ".join(f"{q:6.1f}" for q in v))
if jout:
    json.dump(dict(kcut=kcut, mode=mode, varfac=VF, boxes=per["boxes"], points=names, theta=th.tolist(), chi2=tot, prof=prof), open(jout, "w"), indent=1); print(f"-> {jout}")
