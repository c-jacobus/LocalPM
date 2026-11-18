"""Two-round (targeted) score-compression SBI for single data sets (SAMPLING_RESULTS 9.120). CPU / numpy.

    python cosmo3_sbi_round2.py prep BANK TAG N_OBS      # round 1 from the wide bank -> $R/cosmo3_sbi_<TAG>_<k>/prop.npz + env lines (stdout)
    python cosmo3_sbi_round2.py fit  BANK TAG N_OBS [REF]  # round-2 posteriors, against round 1 and (REF) the matched wide-bank posterior

Round 1: the wide bank BANK (e.g. x128_np2 = cheap 2-step compressor, 40-iteration MAPs) + P0/P2 band powers -> local-linear ABC posterior of
the observation (a bank simulation, left out). Round 2: simulations drawn from a Gaussian proposal = that posterior's mean and INFL^2 x its
covariance, truncated to the prior box (cosmo3_sbi_score.py SB_PROP), compressed at a fiducial RE-CENTRED on the round-1 mean (SB_P0); the
observation is recompressed at the same fiducial (run <TAG>_<k>_obs). Fit: theta_hat regression on the round-2 simulations (6 numbers + band-power
theta_hat, quadratic, cross-fitted), ABC with local-linear adjustment in which every simulation carries the importance weight prior / proposal
= 1 / q(theta) on top of the kernel weight.
"""
import json
import sys
from pathlib import Path

import numpy as np

MODE, BANK, TAG, NOBS = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); REF = sys.argv[5] if len(sys.argv) > 5 else None; sys.argv = sys.argv[:1]
import cosmo3_sbi_score_fit as F                      # noqa: E402

import os
DTAG = os.environ.get("R2_DATA_TAG", TAG); RAD = float(os.environ.get("R2_RAD", 0))   # R2_RAD > 0 (prep): uniform proposal in the round-1 ellipsoid of that many sigma
R = F.R; LO = np.array([0.115, 2.6, 0.56, 1.0]); HI = np.array([0.175, 3.5, 0.80, 1.45]); HELD = [0.47837, -0.10194, -2.00395]; INFL = 1.5; COLS = [4, 5, 2, 3]
NM = ["Omega_m", "sigma_8", "h", "b1"]


def idx_of(run):
    return [int(f.stem.split("_")[1]) for f in sorted((R / f"cosmo3_sbi_{run}").glob("t_*.npz"))]


def pkx(pk):
    return np.c_[np.log(np.abs(pk[:, 0::2])), pk[:, 1::2] / pk[:, 0::2]]


def fmt(m, s, t):
    return " ".join(f"{a:.4f}+-{b:.4f} ({(a - c) / b:+.1f})" for a, b, c in zip(m, s, t))


its, P, s8, T, U, pk, sec = F.load(BANK); Y = np.c_[P, P[:, 0] / P[:, 2] ** 2, s8]; ids = idx_of(BANK); n = len(P)
if MODE == "prep":                                     # observations: random bank simulations (that REF also holds, if given); fixed at prep time
    ok = set(idx_of(REF.split("@")[0].split("+")[0])) | set(idx_of(REF.split("@")[0].split("+")[-1])) if REF else set(ids)
    obs = [p for p in np.random.default_rng(7).permutation(n) if ids[p] in ok][:NOBS]
    if os.environ.get("R2_OBS_FROM"):                  # the same observations as an earlier tag
        obs = [ids.index(int(np.load(R / f"cosmo3_sbi_{os.environ['R2_OBS_FROM']}_{k}" / "prop.npz")["sim"])) for k in range(NOBS)]
else:
    obs = [ids.index(int(np.load(R / f"cosmo3_sbi_{TAG}_{k}" / "prop.npz")["sim"])) for k in range(NOBS)]
Th_pk = F.crossfit(pkx(pk), P, quad=False); Th1 = F.crossfit(np.c_[T[:, -1], Th_pk], P, quad=True)
Z = (P - 0.5 * (LO + HI)) / (HI - LO); bs8 = np.linalg.lstsq(np.stack([np.ones(n)] + [Z[:, i] for i in range(4)] + [Z[:, i] * Z[:, j] for i in range(4) for j in range(i, 4)], 1), s8, rcond=None)[0]


def s8_of(th):
    z = (th - 0.5 * (LO + HI)) / (HI - LO); return np.stack([np.ones(len(z))] + [z[:, i] for i in range(4)] + [z[:, i] * z[:, j] for i in range(4) for j in range(i, 4)], 1) @ bs8


if REF:
    IDR = sum([idx_of(r) for r in REF.split('@')[0].split('+')], [])
    itr, Pr, s8r, Tr, Ur, pkr, _ = F.load(REF); Yr = np.c_[Pr, Pr[:, 0] / Pr[:, 2] ** 2, s8r]; Thr = F.crossfit(np.c_[Tr[:, -1], F.crossfit(pkx(pkr), Pr, quad=False)], Pr, quad=True)
out = dict(bank=BANK, tag=TAG, infl=INFL, obs=[]); pulls1, pulls2, rat = [], [], []
for k, pos in enumerate(obs):
    adj, w = F.abc_one(Th1, Y, pos); m1 = w @ adj; c1 = (w[:, None] * (adj - m1)).T @ (adj - m1); s1 = np.sqrt(np.diag(c1)); d = R / f"cosmo3_sbi_{TAG}_{k}"
    if MODE == "prep":
        d.mkdir(parents=True, exist_ok=True); mean = np.clip(m1[:4], LO + 0.02 * (HI - LO), HI - 0.02 * (HI - LO)); np.savez(d / "prop.npz", mean=mean, sim=ids[pos], truth=P[pos], **(dict(cov=c1[:4, :4], rad=RAD) if RAD else dict(cov=INFL ** 2 * c1[:4, :4])))
        print(f"{k} {ids[pos]} {','.join(repr(float(v)) for v in list(mean) + HELD)}   # round 1: " + fmt(m1[COLS], s1[COLS], Y[pos, COLS]))
        continue
    dd = R / f"cosmo3_sbi_{DTAG}_{k}"; fs = sorted(dd.glob("t_*.npz")); fo = R / f"cosmo3_sbi_{DTAG}_{k}_obs" / f"t_{ids[pos]:05d}.npz"   # R2_DATA_TAG: another compression of the same round-2 sims
    if len(fs) < 60 or not fo.exists():
        print(f"obs {k} (sim {ids[pos]}): {len(fs)} round-2 simulations, observation compressed: {fo.exists()} -- skipped"); continue
    zs = [np.load(f) for f in fs]; zo = np.load(fo); pr = np.load(d / "prop.npz"); P2 = np.stack([z["p"][:4] for z in zs]); s82 = np.array([float(z["s8"]) for z in zs]); Y2 = np.c_[P2, P2[:, 0] / P2[:, 2] ** 2, s82]
    dq = P2 - pr["mean"]; lq = -0.5 * np.einsum("ij,jk,ik->i", dq, np.linalg.inv(pr["cov"]), dq); iw = np.exp(-(lq - lq.max())); iw /= iw.mean()      # prior / proposal
    if "rad" in pr.files:
        iw = np.ones(len(P2))                           # uniform proposal inside the ellipsoid = the truncated prior
    row = dict(k=k, sim=ids[pos], truth=Y[pos, COLS].tolist(), n2=len(fs), round1=dict(mean=m1[COLS].tolist(), sd=s1[COLS].tolist()), ess_importance=float(iw.sum() ** 2 / (iw ** 2).sum()))
    print(f"\nobs {k} (sim {ids[pos]}), truth {np.round(Y[pos, COLS], 4)}; {len(fs)} round-2 simulations, importance ESS {row['ess_importance']:.0f}")
    print(f"  round 1 ({BANK} + band powers)            " + fmt(m1[COLS], s1[COLS], Y[pos, COLS]))
    if REF:
        ar, wr = F.abc_one(Thr, Yr, IDR.index(ids[pos])) if ids[pos] in IDR else (None, None)
        if ar is not None:
            mr = wr @ ar; sr = np.sqrt(wr @ (ar - mr) ** 2); print(f"  wide bank, matched 120 its + band powers   " + fmt(mr[COLS], sr[COLS], Y[pos, COLS])); row["ref"] = dict(mean=mr[COLS].tolist(), sd=sr[COLS].tolist())
    Xp = pkx(np.stack([z["pk"] for z in zs] + [zo["pk"]])); nn = len(fs)
    for j, kk in enumerate(zs[0]["its"]):
        X6 = np.stack([np.r_[z["t"][j], z["U"][j], z["s2"][j]] for z in zs] + [np.r_[zo["t"][j], zo["U"][j], zo["s2"][j]]])
        A = F.design(Xp, False); tp = A @ np.linalg.lstsq(A[:nn] * np.sqrt(iw)[:, None] ** 0, P2, rcond=None)[0]; tpc = np.r_[F.crossfit(Xp[:nn], P2, quad=False), tp[nn:]]
        for lab, XX, q in [("field", X6, True), ("field + band powers", np.c_[X6, tpc], True)]:
            A = F.design(XX, q); th_all = A @ np.linalg.lstsq(A[:nn], P2, rcond=None)[0]; Th = np.r_[F.crossfit(XX[:nn], P2, quad=q), th_all[nn:]]   # sims cross-fitted, the observation from the full fit
            res = Th[:nn] - P2; Ci = np.linalg.inv(np.cov(res.T)); dl = Th[:nn] - Th[nn]; r2 = np.einsum("ij,jk,ik->i", dl, Ci, dl); kq = max(60, int(0.5 * nn)); o = np.argsort(r2)[:kq]
            wk = (1 - r2[o] / r2[o[-1]]) * iw[o]; Aa = np.c_[np.ones(kq), dl[o]]; beta = np.linalg.lstsq(Aa * np.sqrt(wk)[:, None], Y2[o] * np.sqrt(wk)[:, None], rcond=None)[0]
            adj2 = Y2[o] - dl[o] @ beta[1:]; ws = wk / wk.sum(); m2 = ws @ adj2; s2 = np.sqrt(ws @ (adj2 - m2) ** 2 * kq / (kq - 5))
            print(f"  round 2, {kk:3d} its, {lab:20s}        " + fmt(m2[COLS], s2[COLS], Y[pos, COLS]) + f"   (kernel+importance ESS {1 / (ws ** 2).sum():.0f})")
            row[f"round2_{kk}_{lab}"] = dict(mean=m2[COLS].tolist(), sd=s2[COLS].tolist())
            if j == len(zs[0]["its"]) - 1 and lab == "field + band powers":
                pulls1.append((m1[COLS] - Y[pos, COLS]) / s1[COLS]); pulls2.append((m2[COLS] - Y[pos, COLS]) / s2[COLS]); rat.append(s2[COLS] / s1[COLS])
                np.savez(dd / "post2.npz", samples=adj2[:, COLS], w=ws, truth=Y[pos, COLS])
    out["obs"].append(row)
if MODE == "fit" and pulls2:
    p1, p2, rt = np.array(pulls1), np.array(pulls2), np.array(rat)
    print(f"\n{len(p2)} observations ({' '.join(NM)}):\n  round 1 pulls: mean " + " ".join(f"{v:+.2f}" for v in p1.mean(0)) + "  rms " + " ".join(f"{v:.2f}" for v in np.sqrt((p1 ** 2).mean(0))))
    print("  round 2 pulls: mean " + " ".join(f"{v:+.2f}" for v in p2.mean(0)) + "  rms " + " ".join(f"{v:.2f}" for v in np.sqrt((p2 ** 2).mean(0))) + "\n  sd round 2 / round 1 (median): " + " ".join(f"{v:.2f}" for v in np.median(rt, 0)))
    out["summary"] = dict(pull1_rms=np.sqrt((p1 ** 2).mean(0)).tolist(), pull2_rms=np.sqrt((p2 ** 2).mean(0)).tolist(), pull2_mean=p2.mean(0).tolist(), sd_ratio=np.median(rt, 0).tolist())
    f = Path(__file__).resolve().parents[1] / "results" / f"cosmo3_sbi_round2_{DTAG}.json"; f.write_text(json.dumps(out, indent=1)); print("->", f)
