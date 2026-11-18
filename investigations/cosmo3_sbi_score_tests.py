"""Tests of the score-compression SBI (cosmo3_sbi_score.py), CPU / numpy. python cosmo3_sbi_score_tests.py RUN [RUN_MATCHED]

T1  Is the field summary's information the power spectrum's? Correlation of the two estimators' ERRORS (theta_hat - theta) per parameter: 1 = the
    same information (the Gaussian-field limit), < 1 = the field summary sees something the band powers do not.
T2  (if b_*.npz exist, mode `band`) band-resolved field summary (score, chi^2, MAP power per k band at the saved MAP) vs the 6-number one.
T3  Likelihood direction, no summary -> theta regression in the posterior: theta_hat | theta ~ N(m(theta), Sigma) fitted on the other folds
    (m quadratic in theta), posterior = uniform prior x that likelihood by importance sampling over 40,000 prior draws; coverage as in the fit.
T4  (RUN_MATCHED) the same simulations compressed with the matched model vs the cheap one, common indices, each checkpoint.
T5  Posterior width against the data's distance from the fiducial point of the compression (terciles).
"""
import json
import sys
from pathlib import Path

import numpy as np

RUN = sys.argv[1]; RUN2 = sys.argv[2] if len(sys.argv) > 2 else None; sys.argv = sys.argv[:1]
import cosmo3_sbi_score_fit as F                      # noqa: E402

R = F.R; NAMES = F.NAMES; out = dict(run=RUN)
LO = np.array([0.115, 2.6, 0.56, 1.0]); HI = np.array([0.175, 3.5, 0.80, 1.45])


def load_idx(run, pat="t"):
    fs = sorted((R / f"cosmo3_sbi_{run}").glob(f"{pat}_*.npz")); return {int(f.stem.split("_")[1]): np.load(f) for f in fs}


def quad(P):
    Z = (P - LO) / (HI - LO) - 0.5; return np.stack([np.ones(len(Z))] + [Z[:, i] for i in range(4)] + [Z[:, i] * Z[:, j] for i in range(4) for j in range(i, 4)], 1)


def stats(rank, mean, sd, Y):
    pull = (mean - Y) / sd
    return dict(sd=np.median(sd, 0), pm=pull.mean(0), ps=pull.std(0), c68=(np.abs(rank - 0.5) < 0.34).mean(0), c95=(np.abs(rank - 0.5) < 0.475).mean(0))


def show(lab, st):
    print(f"  {lab:46s} sd " + " ".join(f"{v:.4f}" for v in st["sd"]) + " | pull sd " + " ".join(f"{v:.2f}" for v in st["ps"]) + " | 68% " + " ".join(f"{v:.2f}" for v in st["c68"]))
    out[lab] = {k: np.asarray(v).tolist() for k, v in st.items()}


def lik_post(Th, P, s8, nfold=5, M=40000):
    """T3: importance-sampled posterior under the fitted Gaussian likelihood of theta_hat given theta (cross-fitted)."""
    n = len(P); idx = np.arange(n) % nfold; rng = np.random.default_rng(1); Q = LO + (HI - LO) * rng.uniform(size=(M, 4)); AQ = quad(Q)
    bs = np.linalg.lstsq(quad(P), s8, rcond=None)[0]; YQ = np.c_[Q, Q[:, 0] / Q[:, 2] ** 2, AQ @ bs]; Y = np.c_[P, P[:, 0] / P[:, 2] ** 2, s8]
    rank = np.zeros((n, 6)); mean = np.zeros((n, 6)); sd = np.zeros((n, 6)); ess = np.zeros(n)
    for f in range(nfold):
        tr = idx != f; beta = np.linalg.lstsq(quad(P[tr]), Th[tr], rcond=None)[0]; res = Th[tr] - quad(P[tr]) @ beta; Si = np.linalg.inv(np.cov(res.T)); mQ = AQ @ beta
        for i in np.where(~tr)[0]:
            dl = Th[i] - mQ; lw = -0.5 * np.einsum("ij,jk,ik->i", dl, Si, dl); w = np.exp(lw - lw.max()); w /= w.sum(); ess[i] = 1 / (w ** 2).sum()
            m = w @ YQ; mean[i] = m; sd[i] = np.sqrt(w @ (YQ - m) ** 2); rank[i] = (w[:, None] * (YQ < Y[i])).sum(0)
    return rank, mean, sd, ess, Y


its, P, s8, T, U, pk, sec = F.load(RUN); Y = np.c_[P, P[:, 0] / P[:, 2] ** 2, s8]; n = len(P)
Xpk = np.c_[np.log(np.abs(pk[:, 0::2])), pk[:, 1::2] / pk[:, 0::2]]; Th_pk = F.crossfit(Xpk, P, quad=False); Th_f = F.crossfit(T[:, -1], P, quad=True)
Th_c = F.crossfit(np.c_[T[:, -1], Th_pk], P, quad=True)
print(f"{RUN}: {n} simulations, last checkpoint {its[-1]} its.   columns: " + " ".join(NAMES))

print("\nT1  correlation of the estimators' errors, field summary vs band powers (omega_m, lnA, h, c_delta):")
c = [float(np.corrcoef(Th_f[:, j] - P[:, j], Th_pk[:, j] - P[:, j])[0, 1]) for j in range(4)]; e_f = (Th_f - P).std(0); e_p = (Th_pk - P).std(0)
print("  corr " + " ".join(f"{v:.3f}" for v in c) + "   error sd field " + " ".join(f"{v:.4f}" for v in e_f) + "   band powers " + " ".join(f"{v:.4f}" for v in e_p)); out["T1_corr"] = c

B = load_idx(RUN, "b")
if len(B) > 200:
    Tall = load_idx(RUN, "t"); ii = sorted(set(B) & set(Tall)); Pb = np.stack([B[i]["p"][:4] for i in ii]); s8b = np.array([float(B[i]["s8"]) for i in ii]); Yb = np.c_[Pb, Pb[:, 0] / Pb[:, 2] ** 2, s8b]
    Xb = np.stack([np.r_[B[i]["t"].ravel(), B[i]["U"], B[i]["s2"]] for i in ii]); X6 = np.stack([np.r_[Tall[i]["t"][-1], Tall[i]["U"][-1], Tall[i]["s2"][-1]] for i in ii])
    pkb = np.stack([Tall[i]["pk"] for i in ii]); Xpb = np.c_[np.log(np.abs(pkb[:, 0::2])), pkb[:, 1::2] / pkb[:, 0::2]]
    print(f"\nT2  band-resolved field summary ({Xb.shape[1]} numbers: score, chi^2, MAP power in k bands {B[ii[0]]['edges'].tolist()}), {len(ii)} simulations, ABC leave-one-out:")
    Tp = F.crossfit(Xpb, Pb, quad=False)
    for lab, Th in [("band powers", Tp), ("field, 6 numbers (quadratic)", F.crossfit(X6, Pb, quad=True)), ("field, band-resolved (linear)", F.crossfit(Xb, Pb, quad=False)),
                    ("field band-resolved theta_hat, quadratic", F.crossfit(F.crossfit(Xb, Pb, quad=False), Pb, quad=True)),
                    ("field band-resolved + band powers", F.crossfit(np.c_[F.crossfit(Xb, Pb, quad=False), Tp], Pb, quad=True))]:
        show("T2 " + lab, stats(*F.abc_loo(Th, Yb), Yb))

print("\nT3  likelihood direction (theta_hat | theta Gaussian, importance-sampled posterior) vs the ABC posterior:")
for lab, Th in [("band powers", Th_pk), ("field summary", Th_f), ("field + band powers", Th_c)]:
    rank, mean, sd, ess, Yq = lik_post(Th, P, s8); show(f"T3 likelihood, {lab}", stats(rank, mean, sd, Yq)); print(f"      importance ESS median {np.median(ess):.0f}, min {ess.min():.0f}")
    r2, m2, s2 = F.abc_loo(Th, Y); show(f"T3 ABC, {lab}", stats(r2, m2, s2, Y))
    if lab == "field + band powers":
        z = np.abs((P - 0.5 * (LO + HI)) / (HI - LO)).max(1); q = np.quantile(z, [1 / 3, 2 / 3]); g = np.digitize(z, q)
        print("\nT5  posterior sd (likelihood form, field + band powers) by distance of the data's theta from the fiducial (terciles of max |offset| / box width):")
        for k_, nm in enumerate(["near", "mid", "far"]):
            print(f"  {nm:5s} (n {int((g == k_).sum())}) " + " ".join(f"{v:.4f}" for v in np.median(sd[g == k_], 0)) + "   pull sd " + " ".join(f"{v:.2f}" for v in ((mean - Yq) / sd)[g == k_].std(0)))
        out["T5"] = {nm: np.median(sd[g == k_], 0).tolist() for k_, nm in enumerate(["near", "mid", "far"])}

if RUN2:
    A, Bm = load_idx(RUN), load_idx(RUN2); ii = sorted(set(A) & set(Bm)); Pc = np.stack([A[i]["p"][:4] for i in ii]); s8c = np.array([float(A[i]["s8"]) for i in ii]); Yc = np.c_[Pc, Pc[:, 0] / Pc[:, 2] ** 2, s8c]
    print(f"\nT4  cheap ({RUN}) vs matched ({RUN2}) compression model, {len(ii)} common simulations, ABC leave-one-out:")
    for run, Dd in [(RUN, A), (RUN2, Bm)]:
        for j, k_ in enumerate(Dd[ii[0]]["its"]):
            X = np.stack([np.r_[Dd[i]["t"][j], Dd[i]["U"][j], Dd[i]["s2"][j]] for i in ii]); show(f"T4 {run} {k_} its", stats(*F.abc_loo(F.crossfit(X, Pc, quad=True), Yc), Yc))
    c2 = [float(np.corrcoef(np.stack([A[i]["t"][-1][j] for i in ii]), np.stack([Bm[i]["t"][list(Bm[ii[0]]["its"]).index(A[ii[0]]["its"][-1])][j] for i in ii]))[0, 1]) for j in range(4)]
    print(f"  correlation of the raw scores, cheap vs matched model at {A[ii[0]]['its'][-1]} its: " + " ".join(f"{v:.4f}" for v in c2)); out["T4_score_corr"] = c2
f = Path(__file__).resolve().parents[1] / "results" / f"cosmo3_sbi_score_tests_{RUN}.json"; f.write_text(json.dumps(out, indent=1)); print(f"\n-> {f}")
