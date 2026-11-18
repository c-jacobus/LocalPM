"""Posterior fit + coverage test for cosmo3_sbi_score.py (score compression + simulation-based inference). CPU, numpy only.

    python cosmo3_sbi_score_fit.py RUN [RUN2 ...]          # runs under $PSCRATCH/hyppm_runs/cosmo3_sbi_<RUN>; several = pooled (same model)

Per compression (the MAP score at each recorded L-BFGS checkpoint; the P0 + P2 band powers of the same field; both):
  1. theta_hat(summary): least-squares regression of the 4 parameters on the summary over the simulations (quadratic for the 4 scores, linear
     for the band powers), cross-fitted in 5 folds so no simulation's own theta enters its theta_hat.
  2. posterior of each simulation taken as DATA (its theta is a prior draw, so this is simulation-based calibration): rejection ABC in
     theta_hat space with the local-linear regression adjustment (Beaumont+ 2002) on the other simulations -- the k nearest in the metric of
     the theta_hat residual covariance, Epanechnikov weights.
  3. report: posterior sd (median over data sets), pulls (mean, sd), rank-histogram chi^2 of the truth's rank (uniform if calibrated), and
     the 68 / 95 % coverage; the same for derived (Omega_m, sigma_8).
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RUNS = sys.argv[1:]
NAMES = ["omega_m", "lnA", "h", "c_delta", "Omega_m", "sigma_8"]


def load(run):
    # summary per checkpoint: 4 scores + U + |s_hat|^2 / N (free by-products of the same MAP)
    # "runA+runB@80": pool runs made by the SAME procedure, keeping only the checkpoint recorded at iteration 80 of each
    if "+" in run or "@" in run:
        names, ck = run.split("@")[0].split("+"), int(run.split("@")[1]); D = [load(r) for r in names]; J = [list(d[0]).index(ck) for d in D]
        cat = lambda q: np.concatenate([d[q] for d in D])
        return np.array([ck]), cat(1), cat(2), np.concatenate([d[3][:, [j]] for d, j in zip(D, J)]), np.concatenate([d[4][:, [j]] for d, j in zip(D, J)]), cat(5), cat(6)
    fs = sorted((R / f"cosmo3_sbi_{run}").glob("t_*.npz")); zs = [np.load(f) for f in fs]
    its = zs[0]["its"]; P = np.stack([z["p"][:4] for z in zs]); s8 = np.array([float(z["s8"]) for z in zs])
    T = np.stack([np.c_[z["t"], z["U"], z["s2"]] for z in zs]); U = np.stack([z["U"] for z in zs]); pk = np.stack([z["pk"] for z in zs]); sec = np.array([float(z["sec"]) for z in zs])
    return its, P, s8, T, U, pk, sec


def design(X, quad):
    Z = (X - X.mean(0)) / X.std(0); cols = [np.ones(len(Z))] + [Z[:, i] for i in range(Z.shape[1])]
    if quad:
        cols += [Z[:, i] * Z[:, j] for i in range(Z.shape[1]) for j in range(i, Z.shape[1])]
    return np.stack(cols, 1)


def crossfit(X, Y, quad, nfold=5):
    A = design(X, quad); out = np.zeros_like(Y); idx = np.arange(len(Y)) % nfold
    for f in range(nfold):
        tr = idx != f; beta = np.linalg.lstsq(A[tr], Y[tr], rcond=None)[0]; out[~tr] = A[~tr] @ beta
    return out


def abc_loo(Th, Y, frac=0.15, kmin=40):
    """Leave-one-out local-linear ABC: for each i, the adjusted posterior sample of Y given theta_hat_i from the other simulations."""
    n, d = Y.shape; res = Th - Y[:, :Th.shape[1]]; Ci = np.linalg.inv(np.cov(res.T)); k = max(kmin, int(frac * n)); rank = np.zeros((n, d)); mean = np.zeros((n, d)); sd = np.zeros((n, d))
    for i in range(n):
        dl = Th - Th[i]; r2 = np.einsum("ij,jk,ik->i", dl, Ci, dl); r2[i] = np.inf; o = np.argsort(r2)[:k]; h2 = r2[o[-1]]; w = 1 - r2[o] / h2
        A = np.c_[np.ones(k), dl[o]]; W = w[:, None]; beta = np.linalg.lstsq(A * np.sqrt(W), Y[o] * np.sqrt(W), rcond=None)[0]
        adj = Y[o] - dl[o] @ beta[1:]; ws = w / w.sum(); m = ws @ adj; mean[i] = m; sd[i] = np.sqrt(ws @ (adj - m) ** 2 * k / max(k - 1 - Th.shape[1], 1))
        rank[i] = (ws[:, None] * (adj < Y[i])).sum(0)
    return rank, mean, sd


def report(lab, Th, Y, out):
    rank, mean, sd = abc_loo(Th, Y); pull = (mean - Y) / sd; nb = 10; n = len(Y)
    chi2 = [float((((np.histogram(rank[:, j], nb, (0, 1))[0] - n / nb) ** 2) / (n / nb)).sum()) for j in range(Y.shape[1])]
    c68 = (np.abs(rank - 0.5) < 0.34).mean(0); c95 = (np.abs(rank - 0.5) < 0.475).mean(0)
    print(f"\n{lab}  ({n} simulations as data, leave-one-out)")
    print("  " + " ".join(f"{v:>10s}" for v in ["", *NAMES]))
    for name, v, fmt in [("post sd", np.median(sd, 0), "{:10.4f}"), ("pull mean", pull.mean(0), "{:+10.2f}"), ("pull sd", pull.std(0), "{:10.2f}"), ("rank chi2/9", np.array(chi2) / (nb - 1), "{:10.2f}"),
                         ("cover 68%", c68, "{:10.2f}"), ("cover 95%", c95, "{:10.2f}")]:
        print(f"  {name:>10s} " + " ".join(fmt.format(x) for x in v))
    out[lab] = dict(n=n, post_sd=np.median(sd, 0).tolist(), pull_mean=pull.mean(0).tolist(), pull_sd=pull.std(0).tolist(), rank_chi2=chi2, cover68=c68.tolist(), cover95=c95.tolist())
    return np.median(sd, 0)


def abc_one(Th, Y, i, frac=0.15, kmin=40):
    """The weighted, regression-adjusted posterior sample of Y for simulation i taken as data (the other simulations as the reference set)."""
    n = len(Y); res = Th - Y[:, :Th.shape[1]]; Ci = np.linalg.inv(np.cov(res.T)); k = max(kmin, int(frac * n))
    dl = Th - Th[i]; r2 = np.einsum("ij,jk,ik->i", dl, Ci, dl); r2[i] = np.inf; o = np.argsort(r2)[:k]; w = 1 - r2[o] / r2[o[-1]]
    A = np.c_[np.ones(k), dl[o]]; W = w[:, None]; beta = np.linalg.lstsq(A * np.sqrt(W), Y[o] * np.sqrt(W), rcond=None)[0]
    return Y[o] - dl[o] @ beta[1:], w / w.sum()


if __name__ == "__main__":
    D = [load(r) for r in RUNS]; its = D[0][0]
    P, s8, T, U, pk, sec = (np.concatenate([d[j] for d in D]) for j in range(1, 7))
    Y = np.c_[P, P[:, 0] / P[:, 2] ** 2, s8]; n = len(Y); out = dict(runs=RUNS, n=n, its=its.tolist(), names=NAMES, prior_sd=Y.std(0).tolist())
    print(f"runs {RUNS}: {n} simulations; checkpoints {its.tolist()}; compression time per simulation median {np.median(sec):.0f} s; prior sd " + " ".join(f"{v:.4f}" for v in Y.std(0)))
    print("U at the checkpoints (median): " + " ".join(f"{k}: {np.median(U[:, j]):.1f}" for j, k in enumerate(its)))
    lpk = np.log(np.abs(pk[:, 0::2])); q = pk[:, 1::2] / pk[:, 0::2]; Xpk = np.c_[lpk, q]
    Th_pk = crossfit(Xpk, P, quad=False); sd_pk = report(f"P0+P2 band powers ({Xpk.shape[1]} numbers, linear)", Th_pk, Y, out)
    for j, k in enumerate(its):
        Th = crossfit(T[:, j], P, quad=True); sd_f = report(f"field score, MAP of {k} L-BFGS iterations (4 scores + U + |s|^2, quadratic)", Th, Y, out)
        print("  P(k) sd / field sd: " + " ".join(f"{a / b:.2f}" for a, b in zip(sd_pk, sd_f)))
    Th = crossfit(np.c_[T[:, -1], Th_pk], P, quad=True); report(f"field summary ({its[-1]} its) + P(k) theta_hat (10 numbers, quadratic)", Th, Y, out)
    f = Path(__file__).resolve().parents[1] / "results" / f"cosmo3_sbi_score_fit_{'_'.join(RUNS)}.json"; f.write_text(json.dumps(out, indent=1)); print(f"\n-> {f}")
