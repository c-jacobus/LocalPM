"""SAMPLING_RESULTS 9.48: what fails on the stacked Abacus P(k). Real-box vs simulated covariance; (x, a) profiled at the TRUE theta and at the best theta; the residuals per k band, on N real or self-mock boxes.
    python cosmo3_pk_resid.py N  ->  results/cosmo3_pk_resid_N<N>.json"""
import json, sys
from pathlib import Path
import numpy as onp
from scipy.optimize import minimize
import os
D = Path(os.environ.get("C3P_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat")); RES = Path("/global/u1/c/cjacobus/LocalPM/results"); NS = int(sys.argv[1]); TRAIN = ["3000", "3002", "3004", "3007", "3011"]
LO = onp.array([0.15, onp.log(0.68), 0.55]); HI = onp.array([0.50, onp.log(0.95), 0.85]); E = onp.load(D / "emu.npz"); bX, bm = E["bX"], E["bm"]; sh = tuple(E["sh"]); DEG = int(E["deg"]); Z = onp.load(D / "data.npz"); x0, kc = Z["x0"], Z["kc"]
SD = onp.array([0.2, 0.1, 0.1, 0.5]); SDa = 0.15
def features(phi):
    z = 2 * (onp.atleast_2d(phi) - LO) / (HI - LO) - 1; t = [onp.ones(len(z))]
    for a in range(DEG + 1):
        for b in range(DEG + 1 - a):
            for c in range(DEG + 1 - a - b):
                if a + b + c > 0:
                    t.append(z[:, 0] ** a * z[:, 1] ** b * z[:, 2] ** c)
    return onp.stack(t, -1)
ctil = lambda mm, x, a: onp.concatenate([(1.0 - (mm[..., 1:5] / mm[..., :1]) @ x)[..., None], onp.broadcast_to(x, mm.shape[:-1] + (4,)), onp.full(mm.shape[:-1] + (1,), a)], -1)
fs = sorted(D.glob("w*_b*.npz")); zs = [onp.load(f) for f in fs]; phi = onp.concatenate([q["phi"] for q in zs]); X = onp.concatenate([q["X"] for q in zs]); m = onp.concatenate([q["m"] for q in zs])
near = (onp.abs(phi[:, 0] - 0.325) < 0.075) & (onp.abs(phi[:, 1] - onp.log(0.81)) < 0.07) & (onp.abs(phi[:, 2] - 0.70) < 0.09); Xn, mn = X[near][:3000], m[near][:3000]; Xne = (features(phi[near][:3000]) @ bX).reshape((len(Xn),) + sh)
def simcov(x, a, K):
    c_ = ctil(mn, x, a); P = onp.einsum("rlbij,ri,rj->rlb", Xn, c_, c_); Pm = onp.einsum("rlbij,ri,rj->rlb", Xne, c_, c_); W = onp.concatenate([onp.log(P[:, 0]) - onp.log(Pm[:, 0]), P[:, 1] - Pm[:, 1]], -1)[:, K]
    return onp.cov(W, rowvar=False), W.var(0)
Y = onp.array([onp.load(p)["y"] for p in sorted(D.glob("boxes/ph*.npz")) if p.stem[2:] not in TRAIN]); Ym = []
for k in range(216):
    q = onp.load(D / "mocks" / f"m{k}.npz"); c_ = ctil(q["m"], x0, 1.0); Ym.append(onp.einsum("lbij,i,j->lb", q["X"], c_, c_))
Ym = onp.array(Ym); out = {"n_real": len(Y)}; TRU = onp.array([0.31522, onp.log(0.8079), 0.6736])
ALL = onp.ones(2 * len(kc), bool); C_, V_ = simcov(x0, 1.0, ALL); Cd = onp.cov(onp.concatenate([onp.log(Y[:, 0]), Y[:, 1]], -1), rowvar=False)
print("box-to-box sd / simulated sd, log P0, k", onp.round(kc[::2], 3)); print("   ", onp.round(onp.sqrt(onp.diag(Cd)[:15] / V_[:15])[::2], 2)); print("  P2", onp.round(onp.sqrt(onp.diag(Cd)[15:] / V_[15:])[::2], 2))
out["sd_ratio_P0"] = onp.sqrt(onp.diag(Cd)[:15] / V_[:15]).tolist(); out["sd_ratio_P2"] = onp.sqrt(onp.diag(Cd)[15:] / V_[15:]).tolist()
for lab, YY in (("Abacus", Y[:NS]), ("mocks", Ym[:NS])):
    n_ = len(YY); yd_all = onp.concatenate([onp.log(YY[:, 0]).mean(0), YY[:, 1].mean(0)])
    for kcut in (0.2, 0.3, 0.4):
        use = kc <= kcut; K = onp.r_[use, use]; yd = yd_all[K]; nu = int(use.sum())
        for covk in ("sims", "boxes"):
            def model(ph, x, a):
                F = features(ph)[0]; c_ = ctil(F @ bm, x, a); P = onp.einsum("lbij,i,j->lb", (F @ bX).reshape(sh), c_, c_); return onp.concatenate([onp.log(P[0]), P[1]])[K]
            def f(p, ph, C, v):
                x, a = p[:4], p[4]; mu = model(ph, x, a); mu[:nu] -= 0.5 * v[:nu]; r = yd - mu
                return n_ * r @ onp.linalg.solve(C, r) + (((x - x0) / SD) ** 2).sum() + ((a - 1) / SDa) ** 2
            C, v = simcov(x0, 1.0, K)
            if covk == "boxes":
                C = onp.cov(onp.concatenate([onp.log(Y[:, 0]), Y[:, 1]], -1)[:, K], rowvar=False)
            rT = minimize(f, onp.r_[x0, 1.0], args=(TRU, C, v), method="Powell", options=dict(maxiter=4000, xtol=1e-3, ftol=1e-4))
            def g(q):
                ph = q[:3]
                if onp.any(ph <= LO) or onp.any(ph >= HI): return 1e12
                return f(q[3:], ph, C, v)
            rB = minimize(g, onp.r_[TRU, rT.x], method="Powell", options=dict(maxiter=8000, xtol=1e-3, ftol=1e-4))
            pb = rB.x; rec = dict(chi2_at_truth=float(rT.fun), chi2_best=float(rB.fun), dof=int(K.sum()), best=dict(Om=float(pb[0]), s8=float(onp.exp(pb[1])), h=float(pb[2])), x_truth=rT.x[:4].tolist(), a_truth=float(rT.x[4]))
            mu = model(TRU, rT.x[:4], rT.x[4]); mu[:nu] -= 0.5 * v[:nu]; r = yd - mu; sg = onp.sqrt(onp.diag(C) / n_); rec["resid_logP0_truth"] = r[:nu].tolist(); rec["z_logP0_truth"] = (r[:nu] / sg[:nu]).tolist(); rec["kc"] = kc[use].tolist()
            out[f"{lab}_k{kcut}_{covk}"] = rec
            print(f"{lab} N {n_} k_max {kcut} cov {covk}: chi2 at TRUE theta {rT.fun:.1f}, at best theta {rB.fun:.1f} / {K.sum()}; Delta chi2 {rT.fun - rB.fun:.1f}; best Om {pb[0]:.4f} s8 {onp.exp(pb[1]):.4f} h {pb[2]:.4f}; at truth x {onp.round(rT.x[:4], 3)} a {rT.x[4]:.3f}")
            print("     log P0 data - model at truth, per cent:", onp.round(100 * r[:nu], 2))
(RES / f"cosmo3_pk{D.name[len('cosmo3_pk_sat'):]}_resid_N{NS}.json").write_text(json.dumps(out, indent=1, default=float))
