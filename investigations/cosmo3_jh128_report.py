"""The 128^3 joint HMC (cosmo3_muse.py jhmc, cosmo3_jh128_env.sh) against the other unknown-phase methods ON THE SAME DATA (SAMPLING_RESULTS 9.132).

    python cosmo3_jh128_report.py [--burn N] [--from T0] TAG ...      # chains $R/cosmo3_muse_jh128_k03/jhmc/chain_<TAG>.json

Data: the self-mock of seed 1000 at the SBI fiducial (128^3, 500 Mpc/h, k <= 0.3), identical in the chain and in `cosmo3_sbi_jh128/sim_00000.npz`.
Per chain (after --burn trajectories): acceptance, mean dH, band temperatures, means; pooled: split-R-hat, ESS (Geyer initial positive sequence
on the chain-averaged autocorrelation, in trajectories), mean, sd, pull. Compared with
  * the SBI posteriors of this data (cosmo3_sbi_abacus.py fit with ABA_TAG=jh128: band powers; field summary + band powers),
  * MUSE: one step from the fiducial with H, J and the mean score from the SBI bank (plot_cosmo3_sbi_vs_muse.py's construction), x the prior box.
All use the same flat prior box (MU_J_BOX = the bank's). -> results/cosmo3_jh128_report.json, figures/cosmo3_jh128_corner.png
"""
import json
import sys
from pathlib import Path

import numpy as np

a = sys.argv[1:]; BURN = int(a[a.index("--burn") + 1]) if "--burn" in a else 30; T0 = int(a[a.index("--from") + 1]) if "--from" in a else None
TAGS = [t for i, t in enumerate(a) if not t.startswith("--") and (i == 0 or a[i - 1] not in ("--burn", "--from"))]; sys.argv = sys.argv[:1]
import os
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
# other runs (9.134): JH_RUN (cosmo3_muse_<JH_RUN>), JH_OBS (cosmo3_sbi_<JH_OBS>: the same data in SBI format), JH_OBSID (its index / box), JH_BANK (SBI bank), JH_ITS0
JRUN = os.environ.get("JH_RUN", "jh128_k03"); OBS = os.environ.get("JH_OBS", "jh128"); OID = int(os.environ.get("JH_OBSID", 0)); BANK = os.environ.get("JH_BANK", "g128_k03_d+g128_k03_e@80"); JD = R / f"cosmo3_muse_{JRUN}/jhmc"
import cosmo3_sbi_score_fit as F                      # noqa: E402
from hyppm.plotting.corner import corner             # noqa: E402

NM = ["Omega_m", "sigma_8", "h", "b1", "omega_m", "lnA"]; LO = np.array([0.115, 2.6, 0.56, 1.0]); HI = np.array([0.175, 3.5, 0.80, 1.45]); W = HI - LO
X, info = {}, {}
for t in TAGS:
    rec = json.loads((JD / f"chain_{t}.json").read_text())["rec"]; rec = [r for r in rec if T0 is None or r["t"] >= T0][(BURN if T0 is None else 0):]
    if len(rec) < 8:
        print(f"{t}: {len(rec)} trajectories after burn-in -- skipped"); continue
    X[t] = np.array([[r["Om"], r["s8"], r["h"], r["p"][3], r["p"][0], r["p"][1]] for r in rec]); Tt = np.array([r["T"] for r in rec if r.get("T")])
    info[t] = dict(n=len(rec), acc=float(np.mean([r["acc"] for r in rec])), dH=float(np.mean([abs(r["dH"]) for r in rec if r["dH"] is not None])), L=float(np.mean([r.get("L", 0) for r in rec])),
                   eps=float(np.median([r["eps"] for r in rec])), T=Tt.mean(0).round(3).tolist() if len(Tt) else None, U=float(np.mean([r["U"] for r in rec])))
p0 = np.array(json.loads((JD / f"chain_{TAGS[0]}.json").read_text())["p0"]); zs = np.load(R / f"cosmo3_sbi_{OBS}/sim_{OID:05d}.npz"); truth = np.r_[p0[0] / p0[2] ** 2, float(zs["s8"]), p0[2], p0[3], p0[0], p0[1]]
print(f"truth {np.round(truth, 4)}   ({' '.join(NM)})\n")
for t in X:
    i_ = info[t]; print(f"{t:8s} n {i_['n']:4d} L {i_['L']:5.0f} eps {i_['eps']:.3f} acc {i_['acc']:.2f} <|dH|> {i_['dH']:.2f} T {i_['T']} U {i_['U']:.0f} | mean " + " ".join(f"{v:.4f}" for v in X[t].mean(0)) + " | sd " + " ".join(f"{v:.4f}" for v in X[t].std(0)))
n = min(len(x) for x in X.values()); A = np.stack([x[-n:] for x in X.values()]); m, nh = len(A), n // 2; S = np.concatenate([A[:, :nh], A[:, nh:2 * nh]])
Wv = S.var(1, ddof=1).mean(0); Bv = nh * S.mean(1).var(0, ddof=1); rhat = np.sqrt(((nh - 1) / nh * Wv + Bv / nh) / Wv)


def ess(Ac):                                           # Ac [chains, n]
    z = Ac - Ac.mean(1, keepdims=True); v = (z ** 2).mean(); rho = [1.0]
    for lag in range(1, Ac.shape[1] - 1):
        rho.append(float((z[:, :-lag] * z[:, lag:]).mean() / v))
    s_ = 0.0
    for k_ in range(0, len(rho) - 1, 2):
        pair = rho[k_] + rho[k_ + 1]
        if pair < 0:
            break
        s_ += pair
    tau = max(2 * s_ - 1, 1.0); return Ac.size / tau, tau


E_ = [ess(A[:, :, j]) for j in range(6)]; P = A.reshape(-1, 6); pm, ps = P.mean(0), P.std(0)
print(f"\npooled {m} chains x {n} trajectories:\n   " + " ".join(f"{v:>9s}" for v in NM))
for lab, v, f in [("mean", pm, "{:9.4f}"), ("sd", ps, "{:9.4f}"), ("pull", (pm - truth) / ps, "{:+9.2f}"), ("R-hat", rhat, "{:9.3f}"), ("ESS", [e[0] for e in E_], "{:9.1f}"), ("tau", [e[1] for e in E_], "{:9.1f}")]:
    print(f"{lab:6s}" + " ".join(f.format(x) for x in v))
out = dict(tags=list(X), burn=BURN, truth=truth.tolist(), names=NM, chains=info, mean=pm.tolist(), sd=ps.tolist(), rhat=rhat.tolist(), ess=[e[0] for e in E_], tau=[e[1] for e in E_])

# ---- the other methods on the same data
z = np.load(R / f"cosmo3_sbi_{OBS}/posterior_{BANK.replace('+', '_').replace('@', '_')}.npz"); rng = np.random.default_rng(0); Sm = {f"joint HMC ({m} chains x {n}, R-hat {rhat[:4].max():.2f})": P[:, :4]}; print()
for lab, key in [(r"SBI: $P_0+P_2$ band powers", "P0+P2 band powers"), ("SBI: field summary + band powers", "field + band powers")]:
    s_, w = z[f"{key}|{OID}|samples"], z[f"{key}|{OID}|w"]; mm = w @ s_; sd = np.sqrt(w @ (s_ - mm) ** 2); Sm[lab] = s_[rng.choice(len(w), 6000, p=w)]; out[lab] = dict(mean=mm.tolist(), sd=sd.tolist())
    print(f"{lab:36s} " + " ".join(f"{x:.4f}+-{y:.4f} ({(x - t) / y:+.1f})" for x, y, t in zip(mm, sd, truth[:4])))
its, Pb, s8b, T, U, pk, _ = F.load(BANK); Sb = T[:, -1, :4]; Zb = (Pb - p0[:4]) / W; r = np.sqrt((Zb ** 2).sum(1))
qd = lambda Z: np.stack([np.ones(len(Z))] + [Z[:, i] for i in range(4)] + [Z[:, i] * Z[:, k] for i in range(4) for k in range(i, 4)], 1)
o = np.argsort(r)[:int(0.6 * len(Pb))]; oj = np.argsort(r)[:int(0.3 * len(Pb))]; beta = np.linalg.lstsq(qd(Zb[o]), Sb[o], rcond=None)[0]; H = (beta[1:5] / W[:, None]).T; J = np.cov((Sb[oj] - qd(Zb[oj]) @ beta).T)
to = np.load(R / f"cosmo3_sbi_{OBS}/t_{OID:05d}.npz"); sc = to["t"][list(to["its"]).index(its[-1])]; Hi = np.linalg.inv(H); th = p0[:4] + Hi @ (sc - beta[0]); Sig = Hi @ J @ Hi.T
G = rng.multivariate_normal(th, Sig, 40000); G = G[((G > LO) & (G < HI)).all(1)]; bs8 = np.linalg.lstsq(qd((Pb - 0.5 * (LO + HI)) / W), s8b, rcond=None)[0]
YG = np.c_[G[:, 0] / G[:, 2] ** 2, qd((G - 0.5 * (LO + HI)) / W) @ bs8, G[:, 2], G[:, 3]]; Sm["MUSE (one step, bank H, J) x prior box"] = YG; out["muse"] = dict(mean=YG.mean(0).tolist(), sd=YG.std(0).tolist())
print(f"{'MUSE x prior box':36s} " + " ".join(f"{x:.4f}+-{y:.4f} ({(x - t) / y:+.1f})" for x, y, t in zip(YG.mean(0), YG.std(0), truth[:4])))
print(f"{'joint HMC':36s} " + " ".join(f"{x:.4f}+-{y:.4f} ({(x - t) / y:+.1f})" for x, y, t in zip(pm[:4], ps[:4], truth[:4])))
(ROOT / "results" / f"cosmo3_jh_report_{JRUN}.json").write_text(json.dumps(out, indent=1))
fig, _ = corner(Sm, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$b_1$"], truth=list(truth[:4]), title=f"Unknown phases, same data ({JRUN}):\njoint HMC over phases + parameters vs SBI vs MUSE")
fig.savefig(ROOT / "figures" / f"cosmo3_jh_corner_{JRUN}.png", dpi=170); print(f"-> figures/cosmo3_jh_corner_{JRUN}.png")
