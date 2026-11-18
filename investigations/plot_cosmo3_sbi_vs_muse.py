"""The SBI field-level posterior (cosmo3_sbi_score_fit.py) against the MUSE estimate (MAP score + sandwich covariance) on the SAME data and MAPs.

    python plot_cosmo3_sbi_vs_muse.py RUN [INDEX [ITS0 [pk]]]   # pk: plot the band-power posterior against MUSE instead of the SBI field one
    python plot_cosmo3_sbi_vs_muse.py RUN [INDEX [ITS0]]    # INDEX default (or -1): the simulation closest to the fiducial point of the compression

MUSE (Millea & Seljak 2112.09354), one step from the fiducial p0, built from the run's own simulation bank -- every simulation's 4 MAP scores
s(p0; data) are already recorded, and the simulations' true theta vary:
    m(theta) = E[s(p0) | data ~ theta]   quadratic fit in theta on the simulations nearest p0 (FRAC_H of them)
    H        = dm/dtheta at p0           (the paper's H: the response of the mean MAP score to the simulations' parameters)
    J        = Cov[s(p0) - m(theta)]     on the nearest FRAC_J
    theta_MUSE = p0 - H^-1 (s_data - m(p0)) ... written as p0 + H^-1 (s_data - m(p0)) with H the derivative wrt the DATA's theta;  Sigma = H^-1 J H^-T
The data's own simulation is left out of the fit. Derived Omega_m, sigma_8 by pushing Gaussian samples through (sigma_8: quadratic fit to the
simulations' own values). Also printed: MUSE pulls over the simulations near p0 and over the whole prior box (one step from p0 is only valid near
it). -> figures/cosmo3_sbi_vs_muse_<RUN>_<i>.png, results/cosmo3_sbi_vs_muse_<RUN>.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
RUN = sys.argv[1]; IDX = int(sys.argv[2]) if len(sys.argv) > 2 and int(sys.argv[2]) >= 0 else None; ITS0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0; PKMODE = len(sys.argv) > 4 and sys.argv[4] == "pk"; sys.argv = sys.argv[:1]
import cosmo3_sbi_score_fit as F                      # noqa: E402
from hyppm.plotting.corner import corner             # noqa: E402

P0 = np.array([0.14302696453119998, 3.0366466285505247, 0.6736, 1.24808]); LO = np.array([0.115, 2.6, 0.56, 1.0]); HI = np.array([0.175, 3.5, 0.80, 1.45]); W = HI - LO
FRAC_H, FRAC_J = 0.6, 0.3


def quad(Z):
    return np.stack([np.ones(len(Z))] + [Z[:, i] for i in range(4)] + [Z[:, i] * Z[:, j] for i in range(4) for j in range(i, 4)], 1)


its, P, s8, T, U, pk, sec = F.load(RUN); Y = np.c_[P, P[:, 0] / P[:, 2] ** 2, s8]; n = len(P); S = T[:, -1, :4]; Z = (P - P0) / W; r = np.sqrt((Z ** 2).sum(1))
if IDX is None:
    IDX = int(np.argmin(r))
bs8 = np.linalg.lstsq(quad(Z), s8, rcond=None)[0]


def muse(i):
    """(theta_MUSE, Sigma) for simulation i as data, H / J / m(p0) fitted without it."""
    ok = np.arange(n) != i; o = np.argsort(np.where(ok, r, np.inf)); oh = o[:int(FRAC_H * n)]; oj = o[:int(FRAC_J * n)]
    beta = np.linalg.lstsq(quad(Z[oh]), S[oh], rcond=None)[0]; H = (beta[1:5] / W[:, None]).T           # H[a, b] = d m_a / d theta_b at p0
    J = np.cov((S[oj] - quad(Z[oj]) @ beta).T) * (len(oj) - 1) / (len(oj) - 15); Hi = np.linalg.inv(H)
    return P0 + Hi @ (S[i] - beta[0]), Hi @ J @ Hi.T, H, J


th, Sig, H, J = muse(IDX); sd = np.sqrt(np.diag(Sig))
print(f"{RUN}: {n} simulations, MAPs of {its[-1] + ITS0} its; data = simulation {IDX} (|offset from p0| / box width {r[IDX]:.3f})")
print("MUSE sd (omega_m, lnA, h, c_delta): " + " ".join(f"{v:.4f}" for v in sd) + "   correlation matrix:\n" + np.array2string(Sig / np.outer(sd, sd), precision=2))
# MUSE calibration over data sets: nearest 150 to p0, and all
order = np.argsort(r); pulls = {}
for lab, sel in [("nearest 150 to p0", order[:150]), ("next 150", order[150:300]), ("all", order)]:
    q = np.array([(lambda a, b: (a - P[i]) / np.sqrt(np.diag(b)))(*muse(i)[:2]) for i in sel]); pulls[lab] = dict(mean=q.mean(0).tolist(), sd=q.std(0).tolist())
    print(f"MUSE pulls, {lab:18s}: mean " + " ".join(f"{v:+.2f}" for v in q.mean(0)) + "   sd " + " ".join(f"{v:.2f}" for v in q.std(0)))

rng = np.random.default_rng(0); cols = [4, 5, 2, 3]; Sm = {}; res = dict(run=RUN, index=IDX, truth=Y[IDX].tolist(), names=F.NAMES, muse_theta=th.tolist(), muse_cov=Sig.tolist(), H=H.tolist(), J=J.tolist(), pulls=pulls)
Xpk = np.c_[np.log(np.abs(pk[:, 0::2])), pk[:, 1::2] / pk[:, 0::2]]; Th_pk = F.crossfit(Xpk, P, quad=False)
for lab, Th, keep in [(r"$P_0+P_2$ band powers, unknown phases (SBI)", Th_pk, PKMODE), ("SBI, the 4 scores only", F.crossfit(S, P, quad=True), False),
                      (f"SBI posterior: scores + $U$ + $|\\hat s|^2$ ({its[-1] + ITS0} its MAP)", F.crossfit(T[:, -1], P, quad=True), not PKMODE)]:
    adj, w = F.abc_one(Th, Y, IDX); m = w @ adj
    if keep:
        Sm[lab] = adj[rng.choice(len(w), 6000, p=w)][:, cols]
    s = np.sqrt(w @ (adj - m) ** 2); res[lab] = dict(mean=m.tolist(), sd=s.tolist())
    print(f"{lab:62s} " + " ".join(f"{a:.4f}+-{b:.4f} ({(a - t) / b:+.1f})" for a, b, t in zip(m[cols], s[cols], Y[IDX, cols])))
G = rng.multivariate_normal(th, Sig, 20000); YG = np.c_[G, G[:, 0] / G[:, 2] ** 2, quad((G - P0) / W) @ bs8]; lab = "MUSE: MAP score, $H^{-1}JH^{-T}$ (same MAP, no prior)"; Sm[lab] = YG[:, cols]
m, s = YG.mean(0), YG.std(0); res["muse"] = dict(mean=m.tolist(), sd=s.tolist())
print(f"{lab:52s} " + " ".join(f"{a:.4f}+-{b:.4f} ({(a - t) / b:+.1f})" for a, b, t in zip(m[cols], s[cols], Y[IDX, cols])))
inb = ((G > LO) & (G < HI)).all(1); lab = "MUSE x the flat prior box"; Sm[lab] = YG[inb][:, cols]; m, s = YG[inb].mean(0), YG[inb].std(0); res["muse_box"] = dict(mean=m.tolist(), sd=s.tolist(), frac_in_box=float(inb.mean()))
print(f"{lab:52s} " + " ".join(f"{a:.4f}+-{b:.4f} ({(a - t) / b:+.1f})" for a, b, t in zip(m[cols], s[cols], Y[IDX, cols])) + f"   ({inb.mean():.2f} of the Gaussian inside the box)")
print(f"{'truth':52s} " + " ".join(f"{v:.4f}" for v in Y[IDX, cols]))
fig, _ = corner(Sm, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$b_1$"], truth=list(Y[IDX, cols]),
                title=("Unknown phases: $P_0+P_2$ only vs the MUSE estimate" if PKMODE else "Unknown phases: SBI posterior vs MUSE") + f"\n{RUN}, simulation {IDX} as data, {n} simulations")
root = Path(__file__).resolve().parents[1]; out = root / "figures" / f"cosmo3_sbi_{'pk_' if PKMODE else ''}vs_muse_{RUN}_{IDX}.png"; fig.savefig(out, dpi=170)
(root / "results" / f"cosmo3_sbi_vs_muse_{RUN}.json").write_text(json.dumps(res, indent=1)); print("->", out)
