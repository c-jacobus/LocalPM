"""SAMPLING_RESULTS 9.51: is the free-kernel posterior's beta believable? On the self-mocks (truth beta = 0, sigma_p 7.5, f_s 0.28): the emulator near that corner of the box against sims there; chi^2 of the mocks at the true phi and of a beta ~ 1 kernel; the same on Abacus."""
import numpy as onp
from itertools import combinations_with_replacement as cwr
from pathlib import Path
from scipy.optimize import minimize
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6"); E = onp.load(D / "emu.npz"); bX, bm = E["bX"], E["bm"]; sh = tuple(E["sh"]); DEG = int(E["deg"]); Z = onp.load(D / "data.npz"); x0, kc = Z["x0"], Z["kc"]; TR = ["3000", "3002", "3004", "3007", "3011"]
LO = onp.array([.15, onp.log(.68), .55, onp.log(1.5), 0., .2]); HI = onp.array([.5, onp.log(.95), .85, onp.log(9.), 2.2, 1.]); SD = onp.array([.2, .1, .1, .5])
def feat(p):
    z = 2 * (onp.atleast_2d(p) - LO) / (HI - LO) - 1; t = [onp.ones(len(z))]
    for d in range(1, DEG + 1):
        for i in cwr(range(6), d):
            t.append(onp.prod(z[:, list(i)], axis=1))
    return onp.stack(t, -1)
ctil = lambda mm, x, a: onp.concatenate([(1.0 - (mm[..., 1:5] / mm[..., :1]) @ x)[..., None], onp.broadcast_to(x, mm.shape[:-1] + (4,)), onp.full(mm.shape[:-1] + (1,), a)], -1)
Zs = [onp.load(f) for f in sorted(D.glob("w*_b*.npz"))]; phi = onp.concatenate([q["phi"] for q in Zs]); X = onp.concatenate([q["X"] for q in Zs]); m = onp.concatenate([q["m"] for q in Zs])
print("(1) emulator near the mock's kernel, sims with theta near the truth loosened, at the calibrated x:")
for lab, s_ in (("beta < 0.25", phi[:, 4] < 0.25), ("beta < 0.25, f_s < 0.45", (phi[:, 4] < 0.25) & (phi[:, 5] < 0.45)), ("beta < 0.25, f_s < 0.45, sigma_p > 5", (phi[:, 4] < 0.25) & (phi[:, 5] < 0.45) & (phi[:, 3] > onp.log(5))), ("beta ~ 1", abs(phi[:, 4] - 1) < 0.25)):
    c = ctil(m[s_], x0, 1.0); P = onp.einsum("rlbij,ri,rj->rlb", X[s_], c, c); Xe = (feat(phi[s_]) @ bX).reshape((s_.sum(),) + sh); ce = ctil(feat(phi[s_]) @ bm, x0, 1.0); Pe = onp.einsum("rlbij,ri,rj->rlb", Xe, ce, ce); d0 = onp.log(P[:, 0]) - onp.log(Pe[:, 0]); d0 = d0 + .5 * d0.var(0); d2 = (P[:, 1] - Pe[:, 1]) / Pe[:, 0]; n = s_.sum()
    print(f"  {lab}: {n} sims; log P0 sim - emulator % (bins 1, 3, 5, 7, 9, 11) {onp.round(100 * d0.mean(0)[[1, 3, 5, 7, 9, 11]], 2)} +- {onp.round(100 * d0.std(0)[[1, 3, 5, 7, 9, 11]] / n ** .5, 2)}; P2 / P0 % {onp.round(100 * d2.mean(0)[[3, 5, 7, 9, 11]], 2)} +- {onp.round(100 * d2.std(0)[[3, 5, 7, 9, 11]] / n ** .5, 2)}")
near = (abs(phi[:, 0] - .325) < .075) & (abs(phi[:, 1] - onp.log(.81)) < .07) & (abs(phi[:, 2] - .7) < .09); Xn, mn = X[near][:1500], m[near][:1500]; Xne = (feat(phi[near][:1500]) @ bX).reshape((len(Xn),) + sh)
Ya = onp.array([onp.load(f)["y"] for f in sorted((D / "boxes").glob("ph*.npz")) if f.stem[2:] not in TR])[:216]; Ym = []
for k in range(216):
    q = onp.load(D / "mocks" / f"m{k}.npz"); c = ctil(q["m"], x0, 1.0); Ym.append(onp.einsum("lbij,i,j->lb", q["X"], c, c))
Ym = onp.array(Ym); TH = onp.array([.31522, onp.log(.8079), .6736])
print("(2) chi^2 with theta at the truth, (x, a) profiled under the prior, kernels fixed:")
for lab, Y in (("mocks", Ym), ("Abacus", Ya)):
    for kcut in (0.2, 0.3):
        u = kc <= kcut; KK = onp.r_[u, u]; nu = int(u.sum()); yd = onp.concatenate([onp.log(Y[:, 0]).mean(0), Y[:, 1].mean(0)])[KK]; c = ctil(mn, x0, 1.0); Pa = onp.einsum("rlbij,ri,rj->rlb", Xn, c, c); Pb = onp.einsum("rlbij,ri,rj->rlb", Xne, c, c); W = onp.concatenate([onp.log(Pa[:, 0]) - onp.log(Pb[:, 0]), Pa[:, 1] - Pb[:, 1]], -1)[:, KK]; Ci = onp.linalg.inv(onp.cov(W, rowvar=False)); v = W.var(0)
        def chi(q, ph):
            x, a = q[:4], q[4]; F = feat(ph)[0]; cc = ctil(F @ bm, x, a); P = onp.einsum("lbij,i,j->lb", (F @ bX).reshape(sh), cc, cc)
            if onp.any(P[0][u] <= 0):
                return 1e9
            mu = onp.concatenate([onp.log(P[0]), P[1]])[KK]; mu[:nu] -= .5 * v[:nu]; r = yd - mu; return 216 * r @ Ci @ r + (((x - x0) / SD) ** 2).sum() + ((a - 1) / .15) ** 2
        out = []
        for nm, fg in (("mixture beta 0, sp 7.5, fs .28", (onp.log(7.5), 0.001, .28)), ("beta .5, sp 5, fs .5", (onp.log(5), .5, .5)), ("beta 1, sp 4, fs .62", (onp.log(4), 1., .62)), ("beta 1.75, sp 2, fs .98", (onp.log(2), 1.75, .98))):
            ph = onp.r_[TH, fg]; r_ = minimize(chi, onp.r_[x0, 1.], args=(ph,), method="Powell", options=dict(maxiter=3000, xtol=1e-3, ftol=1e-4)); out.append(f"{nm}: {r_.fun:.1f}")
        print(f"  {lab} k_max {kcut} (dof {int(KK.sum())}): " + "; ".join(out), flush=True)
