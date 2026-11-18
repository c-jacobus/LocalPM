"""SAMPLING_RESULTS 9.53: cosmo_prior_fit.py + the k^2 noise term, P0 += a^2 e (k / 0.2)^2 X_nn (the residual form 1 + b0 + b2 k^2 of REALISTIC_HALO_MODEL 7.52), and saves the residual at the posterior mean, its Jacobian and the noise for cosmo_prior_moderr.py. 9.52: per cosmology, fit (x, a, ln sigma_p, beta, f_s) to that box's real-HOD P0, P2 at its true cosmology: the channel cross-multipoles as a polynomial in the kernel (degree CP_DEG, 4), the summary's covariance from the sims' residuals / (box volume / 0.125 Gpc^3), k in [0.06, k_max]. Adaptive Metropolis, flat priors on the box.
    python cosmo_prior_fit.py NAME [KMAX]  ->  results/cosmo_prior_fit_<NAME>_k<KMAX>.json"""
import json, sys
from itertools import combinations_with_replacement as cwr
from pathlib import Path
import numpy as onp
NAME = sys.argv[1]; KMAX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior"); RES = Path("/global/u1/c/cjacobus/LocalPM/results"); DEG = 4
LO = onp.array([onp.log(1.5), 0.0, 0.2]); HI = onp.array([onp.log(9.0), 2.2, 1.0]); Zs = [onp.load(R / "sims" / f"{NAME}_w{w}.npz", allow_pickle=True) for w in range(4)]; ctrl = json.loads(str(Zs[0]["ctrl"])); X = onp.concatenate([z["X"] for z in Zs]); m = onp.concatenate([z["m"] for z in Zs]); fk = onp.concatenate([z["fk"] for z in Zs]); kc = Zs[0]["kc"]; sh = X.shape[1:]
def feat(p):
    z = 2 * (onp.atleast_2d(p) - LO) / (HI - LO) - 1; t = [onp.ones(len(z))]
    for d in range(1, DEG + 1):
        for i in cwr(range(3), d):
            t.append(onp.prod(z[:, list(i)], axis=1))
    return onp.stack(t, -1)
F = feat(fk); bX = onp.linalg.lstsq(F, X.reshape(len(X), -1), rcond=None)[0]; bm = onp.linalg.lstsq(F, m, rcond=None)[0]
B = onp.load(R / "boxes" / f"{NAME}.npz", allow_pickle=True); yb = B["y"]; NV = (float(onp.round((B["cnt"][-1] / Zs[0]["cnt"][-1]) ** (1 / 3) * 500)) / 500) ** 3 if False else 64.0; use = (kc >= 0.06) & (kc <= KMAX); KK = onp.r_[use, use]; nu = int(use.sum()); yd = onp.concatenate([onp.log(yb[0]), yb[1]])[KK]
ctil = lambda mm, x, a: onp.concatenate([(1.0 - (mm[..., 1:5] / mm[..., :1]) @ x)[..., None], onp.broadcast_to(x, mm.shape[:-1] + (4,)), onp.full(mm.shape[:-1] + (1,), a)], -1)
x0 = onp.array([1.231, 0.471, -0.102, -2.03]); Xe = (F @ bX).reshape(X.shape); c0 = ctil(m, x0, 1.0); ce = ctil(F @ bm, x0, 1.0); Pa = onp.einsum("rlbij,ri,rj->rlb", X, c0, c0); Pb = onp.einsum("rlbij,ri,rj->rlb", Xe, ce, ce); W = onp.concatenate([onp.log(Pa[:, 0]) - onp.log(Pb[:, 0]), Pa[:, 1] - Pb[:, 1]], -1)[:, KK]; C0 = onp.cov(W, rowvar=False); v = W.var(0); nT = F.shape[1]; Cs = C0 * (1.0 / NV + nT / len(X)); Ci = onp.linalg.inv(Cs)    # the data's noise + the sim mean's
def chi2(p):
    return float((lambda r_: r_ @ Ci @ r_)(resid(p)))
def resid(p):
    fk_, x, a, e_ = p[:3], p[3:7], p[7], p[8]
    if onp.any(fk_ <= LO) or onp.any(fk_ >= HI) or a <= 0 or abs(e_) > 10:
        return onp.full(int(KK.sum()), 1e6)
    Fq = feat(fk_)[0]; c_ = ctil(Fq @ bm, x, a); Xq = (Fq @ bX).reshape(sh); P = onp.einsum("lbij,i,j->lb", Xq, c_, c_); P[0] += a ** 2 * e_ * (kc / 0.2) ** 2 * Xq[0, :, 5, 5]
    if onp.any(P[0][use] <= 0):
        return onp.full(int(KK.sum()), 1e6)
    mu = onp.concatenate([onp.log(P[0]), P[1]])[KK]; mu[:nu] -= 0.5 * v[:nu] / NV; return yd - mu
starts = [(onp.log(4.0), 1.0, 0.62), (onp.log(7.5), 0.1, 0.3), (onp.log(2.5), 1.6, 0.9)]; NS = 40000; chains = []
for k, st in enumerate(starts):
    rng = onp.random.default_rng(k + sum(map(ord, NAME))); x = onp.r_[st, x0, 1.0, 0.0]; f = 0.5 * chi2(x); C = onp.diag(onp.r_[0.05, 0.05, 0.03, 0.02, 0.02, 0.03, 0.1, 0.03, 0.1] ** 2); out = onp.empty((NS, 9)); ff = onp.empty(NS)
    for t in range(NS):
        if t > 2000 and t % 400 == 0:
            C = onp.cov(out[t // 2:t].T) * 2.38 ** 2 / 9 + 1e-10 * onp.eye(9)
        y = x + rng.multivariate_normal(onp.zeros(9), C); fy = 0.5 * chi2(y)
        if onp.log(rng.uniform()) < f - fy:
            x, f = y, fy
        out[t] = x; ff[t] = f
    chains.append((out[NS // 3:], ff[NS // 3:]))
best = int(onp.argmin([c[1].mean() for c in chains])); fm = [float(c[1].mean()) for c in chains]; keep = [c[0] for c, v_ in zip(chains, fm) if v_ < min(fm) + 3]; P = onp.concatenate(keep)
res = dict(name=NAME, kmax=KMAX, ctrl=ctrl, fsat=float(B["fsat"]), mean=P.mean(0).tolist(), cov=onp.cov(P.T).tolist(), chi2_mean=2 * min(fm), dof=int(KK.sum()), chains_mean_nll=fm, n_kept=len(keep), names=["ln_sigma_p", "beta", "f_s", "c_delta", "c_d2", "c_s2", "c_lap", "a", "e"])
from scipy.optimize import least_squares
LCi = onp.linalg.cholesky(Ci); ib = int(onp.argmin([c[1].min() for c in chains])); xb_ = chains[ib][0][int(onp.argmin(chains[ib][1]))]; sol = least_squares(lambda q_: LCi.T @ resid(q_), xb_, x_scale=P.std(0), max_nfev=400); pm = sol.x if chi2(sol.x) <= chi2(xb_) else xb_; r0 = resid(pm); sdp = P.std(0); res["best"] = pm.tolist(); Fb_ = feat(pm[:3])[0]; res["lev"] = float(Fb_ @ onp.linalg.solve(F.T @ F, Fb_))        # the BEST FIT, not the posterior mean: (a, e) is a curved ridge and its mean is far off it (chi^2 77 at the mean vs 12 along the chain)
J = onp.stack([(resid(pm + 0.25 * sdp[i] * onp.eye(9)[i]) - resid(pm - 0.25 * sdp[i] * onp.eye(9)[i])) / (0.5 * sdp[i]) for i in range(9)], -1); res.update(r=r0.tolist(), J=J.tolist(), Cs=Cs.tolist(), C0=C0.tolist(), kc=kc.tolist(), chi2_at_mean=float(r0 @ Ci @ r0))
(RES / f"cosmo_prior_fit2_{NAME}_k{KMAX:g}.json").write_text(json.dumps(res, indent=1)); print(NAME, f"Om {ctrl['Om']:.3f} s8 {ctrl['s8']:.3f} h {ctrl['h']:.3f} ns {ctrl['n_s']:.3f} fsat {res['fsat']:.3f} | sp {onp.exp(P[:, 0]).mean():.2f} beta {P[:, 1].mean():.2f}+-{P[:, 1].std():.2f} fs {P[:, 2].mean():.2f}+-{P[:, 2].std():.2f} cd {P[:, 3].mean():.3f}+-{P[:, 3].std():.3f} cd2 {P[:, 4].mean():.3f} cs2 {P[:, 5].mean():.3f} clap {P[:, 6].mean():.2f}+-{P[:, 6].std():.2f} a {P[:, 7].mean():.2f} e {P[:, 8].mean():.2f}+-{P[:, 8].std():.2f} chi2 {2 * min(fm):.1f}/{res['dof']} kept {len(keep)} nll {onp.round(fm, 1)}", flush=True)
