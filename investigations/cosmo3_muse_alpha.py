"""One-step MUSE on the Abacus 1 Gpc/h box as a function of the FoG strength (SAMPLING_RESULTS 9.143): how the phase MAP's score, and so theta, moves.

    python cosmo3_muse_alpha.py 0.6 0.9 1.2        # runs $R/cosmo3_sbi_aba256_a<alpha>: t_00100 (Abacus), t_0000i (fiducial self-mocks at that alpha)

MUSE, one step from the fiducial p0 (Millea & Seljak 2112.09354; the construction of plot_cosmo3_sbi_vs_muse.py / cosmo3_jh128_report.py):
    theta = p0 + H^-1 (s_data - m),   Sigma = H^-1 J H^-T (1 + 1 / N_sims)
    s_data = dU/dp at the phase MAP of the data (cold start, 120 L-BFGS iterations, k <= 0.3: the bank g256_k03's recipe) WITH THIS alpha
    m      = the mean of the same score over fiducial self-mocks simulated AND compressed with this alpha  (alpha 0.6: also the bank's fit at p0)
    H, J   = from the bank g256_k03 (1200 prior draws at alpha 0.6): the response of the mean score to theta and the score covariance.
APPROXIMATION: H and J are the alpha = 0.6 ones at every alpha (they describe the information content, which FoG at k <= 0.3 changes little; the
mean score m, which carries the model, is re-measured). One linear step: indicative when the step is many sigma. NO prior box applied.
Derived Omega_m = omega_m / h^2, sigma_8 from the bank's quadratic fit. -> figures/cosmo3_muse_alpha_aba1g.png, results/cosmo3_muse_alpha_aba1g.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ALPHAS = sys.argv[1:] or ["0.6", "0.9", "1.2"]; sys.argv = sys.argv[:1]; ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
import cosmo3_sbi_score_fit as F                      # noqa: E402
from hyppm.plotting.corner import corner             # noqa: E402

P0 = np.array([0.14302696453119998, 3.0366466285505247, 0.6736, 1.24808]); LO = np.array([0.115, 2.6, 0.56, 1.0]); HI = np.array([0.175, 3.5, 0.80, 1.45]); W = HI - LO
qd = lambda Z: np.stack([np.ones(len(Z))] + [Z[:, i] for i in range(4)] + [Z[:, i] * Z[:, k] for i in range(4) for k in range(i, 4)], 1)
its, Pb, s8b, T, U, pk, _ = F.load("g256_k03"); Sb = T[:, -1, :4]; Zb = (Pb - P0) / W; r = np.sqrt((Zb ** 2).sum(1)); o = np.argsort(r)[:int(0.6 * len(Pb))]; oj = np.argsort(r)[:int(0.3 * len(Pb))]
beta = np.linalg.lstsq(qd(Zb[o]), Sb[o], rcond=None)[0]; H = (beta[1:5] / W[:, None]).T; J = np.cov((Sb[oj] - qd(Zb[oj]) @ beta).T); Hi = np.linalg.inv(H); sdJ = np.sqrt(np.diag(J)); bs8 = np.linalg.lstsq(qd(Zb), s8b, rcond=None)[0]
truth = np.r_[P0[0] / P0[2] ** 2, float((qd(np.zeros((1, 4))) @ bs8)[0]), P0[2], P0[3]]; NM = ["Omega_m", "sigma_8", "h", "b1"]
print(f"bank g256_k03: {len(Pb)} sims, MAPs of {its[-1]} its; score sd (omega_m, lnA, h, b1) {np.round(sdJ, 1)}; truth {np.round(truth, 4)} (b1: the self-mock fiducial, not an Abacus truth)\n")
rng = np.random.default_rng(0); Sm, out = {}, dict(truth=truth.tolist(), names=NM, alphas={})


def score(f):
    z = np.load(f); return z["t"][list(z["its"]).index(its[-1])][:4], float(z["U"][-1])


for a in ALPHAS:
    D = R / f"cosmo3_sbi_aba256_a{a}"
    if not (D / "t_00100.npz").exists():
        print(f"alpha {a}: data not compressed yet"); continue
    sc, Ud = score(D / "t_00100.npz"); sims = [score(f) for f in sorted(D.glob("t_000[0-9][0-9].npz"))]; ns = len(sims)
    if ns >= 2:
        m = np.mean([s_[0] for s_ in sims], 0); em = np.std([s_[0] for s_ in sims], 0, ddof=1) / np.sqrt(ns); Us = np.array([s_[1] for s_ in sims]); infl = 1 + 1 / ns
        ulab = f"U at the MAP: data {Ud:.0f}, self-mocks {Us.mean():.0f} +- {Us.std(ddof=1):.0f} ({(Ud - Us.mean()) / Us.std(ddof=1):+.1f} sd)"
    else:
        m, em, infl, ulab = beta[0], np.zeros(4), 1.0, f"U at the MAP: data {Ud:.0f}"
    th = P0 + Hi @ (sc - m); Sig = Hi @ J @ Hi.T * infl; G = rng.multivariate_normal(th, Sig, 40000); Y = np.c_[G[:, 0] / G[:, 2] ** 2, qd((G - P0) / W) @ bs8, G[:, 2], G[:, 3]]; mm, sd = Y.mean(0), Y.std(0)
    inbox = bool(np.all((th > LO) & (th < HI)))
    print(f"alpha {a}: {ns} fiducial self-mocks{'' if ns >= 2 else ' (mean score = the bank fit at p0)'}; mean score - bank fit at p0, in score sd: {np.round((m - beta[0]) / sdJ, 1)} (+- {np.round(em / sdJ, 1)})"
          f"\n   data score - mean, in score sd: {np.round((sc - m) / sdJ, 1)};  {ulab}\n   theta (omega_m, lnA, h, b1) {np.round(th, 4)}  {'inside' if inbox else 'OUTSIDE'} the prior box"
          f"\n   " + "  ".join(f"{n_} {x:.4f} +- {y:.4f} ({(x - t) / y:+.1f})" for n_, x, y, t in zip(NM, mm, sd, truth)) + "\n")
    Sm[f"MUSE, FoG strength $\\alpha$ = {a}" + ("" if inbox else " (outside prior box)")] = Y; out["alphas"][a] = dict(nsims=ns, theta=th.tolist(), cov=Sig.tolist(), mean=mm.tolist(), sd=sd.tolist(), score_offset_sd=((sc - m) / sdJ).tolist(), mean_shift_sd=((m - beta[0]) / sdJ).tolist(), U_data=Ud, inbox=inbox)
(ROOT / "results" / "cosmo3_muse_alpha_aba1g.json").write_text(json.dumps(out, indent=1))
if Sm:
    fig, _ = corner(Sm, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$b_1$"], truth=list(truth[:3]) + [None], title="Abacus 1 Gpc/$h$ (highbase c000 ph100), unknown phases, $k \\leq 0.3$:\none-step MUSE vs the finger-of-god strength")
    fig.savefig(ROOT / "figures" / "cosmo3_muse_alpha_aba1g.png", dpi=170); print("-> figures/cosmo3_muse_alpha_aba1g.png")
