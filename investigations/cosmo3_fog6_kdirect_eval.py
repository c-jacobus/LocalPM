"""SAMPLING_RESULTS 9.51: emulator-free kernel comparison at the TRUE theta: chi^2 of the 216-box self-mock stack (truth = mixture) and the 216-box Abacus stack against the mean of 864 fresh sims per fixed kernel, (x, a) profiled under the physical prior. Noise of the sims' mean: covariance x (1 + 216 / 864)."""
import numpy as onp
from pathlib import Path
from scipy.optimize import minimize
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6"); Z = onp.load(D / "data.npz"); x0, kc = Z["x0"], Z["kc"]; TR = ["3000", "3002", "3004", "3007", "3011"]; SD = onp.array([.2, .1, .1, .5])
ctil = lambda mm, x, a: onp.concatenate([(1.0 - (mm[..., 1:5] / mm[..., :1]) @ x)[..., None], onp.broadcast_to(x, mm.shape[:-1] + (4,)), onp.full(mm.shape[:-1] + (1,), a)], -1)
Ya = onp.array([onp.load(f)["y"] for f in sorted((D / "boxes").glob("ph*.npz")) if f.stem[2:] not in TR])[:216]; Ym = []
for k in range(216):
    q = onp.load(D / "mocks" / f"m{k}.npz"); c = ctil(q["m"], x0, 1.0); Ym.append(onp.einsum("lbij,i,j->lb", q["X"], c, c))
Ym = onp.array(Ym); KN = dict(mix="mixture (beta 0, sp 7.5, fs .28)", b05="beta .5, sp 5, fs .5", b10="beta 1, sp 4, fs .62", b13="beta 1.36, sp 3.3, fs .59", b175="beta 1.75, sp 2, fs .98"); S = {}
import sys
if len(sys.argv) > 1:
    KN = {k: k for k in sys.argv[1:]}
for k in KN:
    Zs = [onp.load(f) for f in sorted((D / "kdirect").glob(f"{k}_w*.npz"))]; S[k] = (onp.concatenate([q["X"] for q in Zs]), onp.concatenate([q["m"] for q in Zs]))
print("sims per kernel", {k: len(v[0]) for k, v in S.items()})
for lab, Y in (("self-mocks", Ym), ("Abacus", Ya)):
    for kcut in (0.2, 0.3, 0.4):
        u = kc <= kcut; KK = onp.r_[u, u]; nu = int(u.sum()); yd = onp.concatenate([onp.log(Y[:, 0]).mean(0), Y[:, 1].mean(0)])[KK]; out = []
        for k, nm in KN.items():
            Xs, ms = S[k]; Xb, mb = Xs.mean(0), ms.mean(0); c = ctil(ms, x0, 1.0); P = onp.einsum("rlbij,ri,rj->rlb", Xs, c, c); W = onp.concatenate([onp.log(P[:, 0]), P[:, 1]], -1)[:, KK]; Ci = onp.linalg.inv(onp.cov(W, rowvar=False)); v = W.var(0)
            def chi(q):
                x, a = q[:4], q[4]; cc = ctil(mb, x, a); Pm = onp.einsum("lbij,i,j->lb", Xb, cc, cc)
                if onp.any(Pm[0][u] <= 0):
                    return 1e9
                mu = onp.concatenate([onp.log(Pm[0]), Pm[1]])[KK]; mu[:nu] -= .5 * v[:nu]; r = yd - mu; return 216 / (1 + 216 / len(Xs)) * r @ Ci @ r + (((x - x0) / SD) ** 2).sum() + ((a - 1) / .15) ** 2
            r_ = minimize(chi, onp.r_[x0, 1.], method="Powell", options=dict(maxiter=4000, xtol=1e-3, ftol=1e-4)); out.append(f"{k} {r_.fun:.1f} (a {r_.x[4]:.2f}, c_d {r_.x[0]:.2f}, c_lap {r_.x[3]:.2f})")
        print(f"{lab} k_max {kcut} dof {int(KK.sum())}: " + "; ".join(out), flush=True)
