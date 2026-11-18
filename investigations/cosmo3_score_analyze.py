"""SAMPLING_RESULTS 9.70 (job 1c): the marginal SCORE of theta = (omega_m, ln 10^10 A_s, h) at fixed nodes, by the Fisher identity
    d/dtheta ln p(theta | d) = -E_{u | theta, d}[dU/dtheta]   (exact in the partial coordinates: the Jacobian is inside U; 9.33 in 1-D).
Each node is a cosmo3.py chain with theta HELD (C3_HOLD >= 1e6, C3_THETA_SHIFT) whose hist records gt = dU/dtheta per trajectory.
Burn-in per node: the first trajectory >= SA_BURN after which the k < 0.1 Stein band's running mean over SA_WIN trajectories is within
1 +- SA_STEIN_TOL (the cold-state gate of 9.20 B); a node that never passes is reported NOT EQUILIBRATED and its score is not used in the fit.
Fit: score_i = -K (theta_i - theta_0) over the nodes (K symmetric, weighted by the batch-means errors) -> theta_0 (the marginal's mode in the
Gaussian approximation), sigma = sqrt(diag K^-1), z of the truth. Nodes at ONE theta (the seeds job) are pooled: the mean score at the truth
over independent mocks must be 0 (the score identity over data) -- a sampler / target calibration test that needs no mixing in theta.
    python cosmo3_score_analyze.py OUT.json TAG[:CHAIN] ...        (env SA_BURN 100, SA_WIN 50, SA_STEIN_TOL 0.15, SA_BATCH 50, SA_TRUTH "om,lnA,h")"""
import json, os, sys, glob
import numpy as np

out = sys.argv[1]; tags = sys.argv[2:]
BURN, WIN, TOL, BATCH = int(os.environ.get("SA_BURN", 100)), int(os.environ.get("SA_WIN", 50)), float(os.environ.get("SA_STEIN_TOL", 0.15)), int(os.environ.get("SA_BATCH", 50))
truth = np.array([float(v) for v in os.environ["SA_TRUTH"].split(",")]) if os.environ.get("SA_TRUTH") else None
R = "/pscratch/sd/c/cjacobus/hyppm_runs"; nodes = []


def bm_err(x, b):
    """batch-means standard error of the mean of x with batches of b (also returns the implied tau)."""
    nb = len(x) // b
    if nb < 2:
        return float(np.std(x, ddof=1) / np.sqrt(max(len(x), 2))), float("nan")
    m = x[:nb * b].reshape(nb, b).mean(1); e = float(m.std(ddof=1) / np.sqrt(nb)); v = float(np.var(x, ddof=1))
    return e, float(e ** 2 * len(x) / v) if v > 0 else float("nan")


for spec in tags:
    tag, _, ch = spec.partition(":"); files = sorted(glob.glob(f"{R}/cosmo3_{tag}/chain{ch or '*'}/state.npz"))
    for f in files:
        z = np.load(f, allow_pickle=True); h = json.loads(str(z["hist"])); h = [x for x in h if "gt" in x]
        if len(h) < BURN + WIN:
            print(f"{f}: {len(h)} trajectories with a score record (< BURN + WIN = {BURN + WIN}): skipped"); continue
        th = np.array(h[-1]["th"]); assert all(np.allclose(x["th"], th) for x in h), f"{f}: theta moved -- not a fixed-theta chain"
        G = np.array([x["gt"] for x in h]); S0 = np.array([x["stein"][0] for x in h]); U = np.array([x["U"] for x in h]); acc = np.array([x["acc"] for x in h])
        run = np.convolve(S0, np.ones(WIN) / WIN, mode="valid")           # run[j] = mean S0[j : j + WIN]
        ok = np.where(np.abs(run - 1.0) < TOL)[0]; ok = ok[ok + WIN >= BURN]
        burn = int(ok[0] + WIN) if len(ok) else None
        rec = dict(file=f, tag=tag, theta=th.tolist(), n=len(h), burn=burn, acc=float(acc.mean()), U_last100=float(U[-100:].mean()))
        if burn is None or len(h) - burn < 2 * BATCH:
            rec.update(status="NOT EQUILIBRATED", stein_last=float(S0[-WIN:].mean()), U_slope=float(U[-100:].mean() - U[-200:-100].mean()) if len(U) >= 200 else None)
            print(f"{f}: NOT EQUILIBRATED (k<0.1 Stein last {WIN}: {S0[-WIN:].mean():.2f}; U last 100 {U[-100:].mean():.1f}, previous 100 {U[-200:-100].mean() if len(U) >= 200 else float('nan'):.1f}); score not used")
        else:
            g = G[burn:]; m = g.mean(0); e = np.array([bm_err(g[:, i], BATCH)[0] for i in range(3)]); tau = [bm_err(g[:, i], BATCH)[1] for i in range(3)]
            rec.update(status="ok", n_used=len(g), score=m.tolist(), err=e.tolist(), tau=tau, sd=g.std(0).tolist(), stein_bands=np.mean([x["stein"] for x in h[burn:]], 0).tolist(),
                       halves=[g[:len(g) // 2].mean(0).tolist(), g[len(g) // 2:].mean(0).tolist()])
            print(f"{f}: theta {np.round(th, 5)} (Om {th[0] / th[2] ** 2:.4f}); burn {burn}, used {len(g)}, acc {acc[burn:].mean():.2f}; "
                  f"score E[dU/dtheta] {np.round(m, 1)} +- {np.round(e, 1)} (per-sample sd {np.round(g.std(0), 0)}, tau {np.round(tau, 1)}); halves {np.round(g[:len(g) // 2].mean(0), 1)} / {np.round(g[len(g) // 2:].mean(0), 1)}; Stein bands {np.round(rec['stein_bands'], 2)}")
        nodes.append(rec)

good = [r for r in nodes if r["status"] == "ok"]; result = dict(nodes=nodes, burn=BURN, win=WIN, stein_tol=TOL, batch=BATCH, truth=None if truth is None else truth.tolist())
TH = np.array([r["theta"] for r in good]); distinct = len({tuple(np.round(t, 6)) for t in TH}) if len(good) else 0
if len(good) >= 2 and distinct == 1:
    # the seeds test: one node, several mocks -> the mean score over mocks is 0 if the target and sampler are right (the score identity over data)
    S = np.array([r["score"] for r in good]); E = np.array([r["err"] for r in good]); m = S.mean(0); e = np.sqrt((E ** 2).sum(0)) / len(good); es = S.std(0, ddof=1) / np.sqrt(len(good))
    result["seeds"] = dict(n=len(good), mean_score=m.tolist(), err_chain=e.tolist(), err_scatter=es.tolist(), z=(m / np.maximum(e, es)).tolist())
    print(f"\nSEEDS TEST at theta {np.round(TH[0], 5)}: mean score over {len(good)} mocks {np.round(m, 1)} +- {np.round(np.maximum(e, es), 1)} -> z {np.round(m / np.maximum(e, es), 2)} (expected 0 +- 1 per component; |z| > 3 = a biased target or sampler)")
elif len(good) >= 4:
    # the node fit: score_i = -K theta_i + b, unknowns (K11 K12 K13 K22 K23 K33, b1 b2 b3), weighted least squares
    idx = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]; rows, rhs, wts = [], [], []
    for r in good:
        t = np.array(r["theta"]); s = np.array(r["score"]); e = np.array(r["err"])
        for a in range(3):
            row = np.zeros(9)
            for j, (p, q) in enumerate(idx):
                if p == a: row[j] -= t[q]
                if q == a and p != q: row[j] -= t[p]
            row[6 + a] = 1.0; rows.append(row); rhs.append(s[a]); wts.append(1.0 / e[a])
    X, y, w = np.array(rows), np.array(rhs), np.array(wts); Xw, yw = X * w[:, None], y * w
    p, *_ = np.linalg.lstsq(Xw, yw, rcond=None); cov_p = np.linalg.pinv(Xw.T @ Xw)
    def unpack(p_):
        K = np.zeros((3, 3))
        for j, (a, b) in enumerate(idx): K[a, b] = K[b, a] = p_[j]
        return K, p_[6:]
    K, b = unpack(p); ev = np.linalg.eigvalsh(K); th0 = np.linalg.solve(K, b) if ev.min() > 0 else None
    chi2 = float(((Xw @ p - yw) ** 2).sum()); dof = len(y) - 9
    res_fit = dict(K=K.tolist(), K_eigenvalues=ev.tolist(), chi2=chi2, dof=dof)
    if th0 is not None:
        draws = np.random.default_rng(1).multivariate_normal(p, cov_p, 2000); T0 = []
        for d in draws:
            Kd, bd = unpack(d)
            if np.linalg.eigvalsh(Kd).min() > 0: T0.append(np.linalg.solve(Kd, bd))
        T0 = np.array(T0); sig_fit = T0.std(0) if len(T0) > 10 else np.full(3, np.nan); sig_marg = np.sqrt(np.diag(np.linalg.inv(K)))
        res_fit.update(theta0=th0.tolist(), theta0_err=sig_fit.tolist(), sigma_marginal=sig_marg.tolist(), Omega_m0=float(th0[0] / th0[2] ** 2))
        print(f"\nNODE FIT ({len(good)} nodes, chi^2 {chi2:.1f} / {dof}): marginal mode theta_0 = {np.round(th0, 5)} +- {np.round(sig_fit, 5)} (fit error); marginal sigma (Gaussian) {np.round(sig_marg, 5)}; Omega_m0 {th0[0] / th0[2] ** 2:.4f}; K eigenvalues {np.round(ev, 0)}")
        if truth is not None:
            z = (th0 - truth) / sig_marg; result["z_truth"] = z.tolist()
            print(f"  truth {np.round(truth, 5)} (Omega_m {truth[0] / truth[2] ** 2:.4f}): theta_0 - truth = {np.round(th0 - truth, 5)} = {np.round(z, 2)} marginal sigma; fit error in sigma units {np.round(sig_fit / sig_marg, 2)}")
            print("  read: |z| <~ 1 on a single mock is consistent (a 1-sigma realisation offset is expected); the SEEDS test decides a bias. chi^2/dof >> 1 = the score is not linear over these nodes (non-Gaussian marginal) or a node is unequilibrated.")
    else:
        print(f"\nNODE FIT: K not positive definite (eigenvalues {np.round(ev, 0)}): the nodes do not bracket a maximum, or the scores are not equilibrated")
    result["fit"] = res_fit
else:
    print(f"\n{len(good)} equilibrated node(s): need >= 4 distinct nodes for the fit or >= 2 at one theta for the seeds test")
json.dump(result, open(out, "w"), indent=1); print(f"-> {out}")
