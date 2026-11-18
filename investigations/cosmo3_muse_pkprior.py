"""SAMPLING_RESULTS 9.101 (user, 2026-11-08: "try using the P(k) posterior as a prior on the cosmology during MUSE sampling").

MUSE with a Gaussian prior on theta per box, N(mu_b, C_b * INFL), from that box's 9.94 P(k)-only posterior (b1 recipe, all 31 Abacus boxes:
results/cosmo3_gal_pkinfer_coverage_94_rd_b1.json -> mean = truth + shift_theta, C = cov_theta). The MUSE equation with a prior adds its gradient,
so per box (theta block of the free parameters; c_delta keeps its coefficient prior):
    p_b = p - (H + P_c + P_b)^-1 (z_b + P_b (theta - mu_b)),    Sigma_b = ((H^-1 J H^-T)^-1 + P_c + P_b)^-1
with z_b = g_b - <g_sim> + P_c (p - mu_c) from the round file (no new MAPs). Reported for INFL = inf (no P(k) prior), 1, and others: per-box estimates,
raw pulls, leave-one-out calibration (9.85 matrix form) and its CV pulls, widths. CAVEAT: the P(k) posterior comes from the SAME galaxy field, so
the field-level score already contains that information; INFL = 1 double-counts it (an over-tight posterior); larger INFL softens that.
    python cosmo3_muse_pkprior.py RUN [ROUND] [INFL,INFL,...]   -> results/cosmo3_muse_pkprior_{RUN}_r{R}.json
"""
import json
import sys
from pathlib import Path

import numpy as np

RUN = sys.argv[1]; D = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_{RUN}")
rounds = sorted(D.glob("round*.json"), key=lambda f: int(f.stem[5:])); R = int(sys.argv[2]) if len(sys.argv) > 2 else int(rounds[-1].stem[5:])
INFLS = [float(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "inf,1,2,4").split(",")]
rec = json.loads((D / f"round{R}.json").read_text()); FREE = rec["free"]; nf = len(FREE)
J, HF = np.asarray(rec["J"]), np.asarray(rec["H"]); p = np.asarray(rec["p"])[FREE]
PK = json.load(open(Path(__file__).resolve().parents[1] / "results/cosmo3_gal_pkinfer_coverage_94_rd_b1.json"))
tru = np.array([0.14303, 3.03665, 0.6736]); BSD = {3: 0.2, 4: 0.1, 5: 0.1, 6: 0.5}
Pc = np.diag([0.0 if f < 3 else 1 / BSD[f] ** 2 for f in FREE]); Hi = np.linalg.inv(HF); Fl = np.linalg.inv(Hi @ J @ Hi.T)
th = [i for i, f in enumerate(FREE) if f < 3]; boxes = [b for b in rec["est"] if b.startswith("aba")]
print(f"{RUN} round {R}: centre {np.round(p, 4)}; centre step / sd {np.round(rec['step_over_sd'], 2)}")
out = {}; REC4 = {}
for infl in INFLS:
    E, S, T = {}, {}, {}
    for b in boxes:
        e = rec["est"][b]; zb = np.asarray(e["z_over_sd"]) * np.sqrt(np.diag(J)); Pb = np.zeros((nf, nf)); mb = np.zeros(nf)
        if np.isfinite(infl):
            pk = PK[b[3:]]["hmc"]; Pb[np.ix_(th, th)] = np.linalg.inv(np.asarray(pk["cov_theta"]) * infl); mb[th] = tru + np.asarray(pk["shift_theta"])
        E[b] = p - np.linalg.solve(HF + Pc + Pb, zb + Pb @ (p - mb)); S[b] = np.linalg.inv(Fl + Pc + Pb); T[b] = np.r_[tru, np.asarray(e["truth_free"])[3:]]
    sh = np.array([E[b][th] - tru for b in boxes]); sd = np.array([np.sqrt(np.diag(S[b]))[th] for b in boxes])
    raw = sh / sd; cv = []
    for i, b in enumerate(boxes):
        o = np.delete(sh, i, 0); dl = o.mean(0); St = np.mean([S[x][np.ix_(th, th)] for x in boxes if x != b], 0)
        C = np.cov(o.T) - St; w, V = np.linalg.eigh(C); C = (V * np.maximum(w, 0)) @ V.T + np.cov(o.T) / len(o)
        cv.append((sh[i] - dl) / np.sqrt(np.diag(S[b][np.ix_(th, th)] + C)))
    cv = np.array(cv); dl = sh.mean(0); St = np.mean([S[x][np.ix_(th, th)] for x in boxes], 0); C = np.cov(sh.T) - St; w, V = np.linalg.eigh(C); C = (V * np.maximum(w, 0)) @ V.T + np.cov(sh.T) / len(sh)
    lab = "no P(k) prior" if not np.isfinite(infl) else f"P(k) prior x{infl:g}"
    print(f"{lab:18s}: raw pull mean {np.round(raw.mean(0), 2)} sd {np.round(raw.std(0, ddof=1), 2)} | MUSE sd {np.round(sd.mean(0), 4)} | calibrated width {np.round(np.sqrt(np.diag(St + C)), 4)} "
          f"| LOO pulls mean {np.round(cv.mean(0), 2)} sd {np.round(cv.std(0, ddof=1), 2)} | ph3001 LOO {np.round(cv[boxes.index('aba3001')], 2) if 'aba3001' in boxes else '-'}")
    # 4D posterior record per box (theta + b1): MUSE mean / covariance, and the theta-calibrated version (b1 left uncalibrated: its truth is unknown)
    th4 = np.zeros(nf); th4[th] = dl
    for i, b in enumerate(boxes):
        o = np.delete(sh, i, 0); dli = o.mean(0); Sti = np.mean([S[x][np.ix_(th, th)] for x in boxes if x != b], 0)
        Ci = np.cov(o.T) - Sti; w, V = np.linalg.eigh(Ci); Ci = (V * np.maximum(w, 0)) @ V.T + np.cov(o.T) / len(o)
        m_cal = E[b].copy(); m_cal[th] -= dli; C_cal = S[b].copy(); C_cal[np.ix_(th, th)] += Ci
        REC4[(lab, b)] = (E[b], S[b], m_cal, C_cal)
    out[lab] = dict(raw_mean=raw.mean(0).tolist(), raw_sd=raw.std(0, ddof=1).tolist(), muse_sd=sd.mean(0).tolist(), calibrated_width=np.sqrt(np.diag(St + C)).tolist(),
                    shift=dl.tolist(), C_extra=C.tolist(), cv_mean=cv.mean(0).tolist(), cv_sd=cv.std(0, ddof=1).tolist(),
                    est={b: dict(p=E[b].tolist(), Sigma=S[b].tolist(), cv_pull=cv[i].tolist()) for i, b in enumerate(boxes)})
(Path(__file__).resolve().parents[1] / "results" / f"cosmo3_muse_pkprior_{RUN}_r{R}.json").write_text(json.dumps(out, indent=1))

# 9.101 (user: "record the posterior in 4D along with b1"): per variant and box, 4D (omega_m, ln A_s, h, c_delta) mean + covariance, raw and theta-calibrated
# (leave-one-out), plus derived Omega_m, sigma_8 by first-order propagation -> results/cosmo3_muse_post4d_{RUN}_r{R}.{json,npz}
from scipy.interpolate import make_interp_spline
CT = np.load("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat/camb_table_cb.npz"); sp_ = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8f = lambda t: float(np.exp(make_interp_spline(CT["H"], sp_(t[0]), axis=0, k=3)(t[2]))) * np.exp(0.5 * (t[1] - np.log(2.083e-9 * 1e10)))
def derived(m, C):
    n_ = len(m); f = lambda t: np.r_[t[0] / t[2] ** 2, s8f(t), t[2], t[3:]]; J_ = np.zeros((n_, n_)); e = np.r_[1e-5, 1e-4, 1e-4, [1e-4] * (n_ - 3)]
    for k in range(n_):
        d = np.zeros(n_); d[k] = e[k]; J_[:, k] = (f(m + d) - f(m - d)) / (2 * e[k])
    return f(m), J_ @ C @ J_.T
rec4 = {}; arrs = {}
for (lab, b), (m, C, mc, Cc) in REC4.items():
    dm, dC = derived(m, C); dmc, dCc = derived(mc, Cc)
    rec4.setdefault(lab, {})[b] = dict(params=["omega_m", "ln1e10As", "h", "c_delta", "c_delta2", "c_s2", "c_lap"][:len(m)], mean=m.tolist(), cov=C.tolist(), mean_cal=mc.tolist(), cov_cal=Cc.tolist(),
                                       derived_params=["Omega_m", "sigma_8", "h", "c_delta", "c_delta2", "c_s2", "c_lap"][:len(m)], derived_mean=dm.tolist(), derived_cov=dC.tolist(), derived_mean_cal=dmc.tolist(), derived_cov_cal=dCc.tolist(),
                                       note="c_delta not calibrated (truth unknown for Abacus); theta calibrated leave-one-out over the other boxes")
    key = lab.replace(" ", "_").replace("(", "").replace(")", ""); arrs.setdefault(f"{key}_mean", []).append(m); arrs.setdefault(f"{key}_cov", []).append(C)
    arrs.setdefault(f"{key}_mean_cal", []).append(mc); arrs.setdefault(f"{key}_cov_cal", []).append(Cc)
ROOT_ = Path(__file__).resolve().parents[1] / "results"
(ROOT_ / f"cosmo3_muse_post4d_{RUN}_r{R}.json").write_text(json.dumps(dict(run=RUN, round=R, centre=p.tolist(), truth_theta=tru.tolist(), boxes=boxes, posteriors=rec4), indent=1))
np.savez(ROOT_ / f"cosmo3_muse_post4d_{RUN}_r{R}.npz", boxes=np.array(boxes), params=np.array(["omega_m", "ln1e10As", "h", "c_delta"]), **{k: np.array(v) for k, v in arrs.items()})
b0 = "aba3001" if "aba3001" in boxes else boxes[0]
for lab in rec4:
    r_ = rec4[lab][b0]; sd_ = np.sqrt(np.diag(r_["cov_cal"])); cr = np.array(r_["cov_cal"]) / np.outer(sd_, sd_)
    print(f"4D {lab:16s} {b0}: calibrated mean {np.round(r_['mean_cal'], 4)} sd {np.round(sd_, 4)}; corr(b1, omega_m / lnA / h) {np.round(cr[3, :3], 2)}")
print(f"-> results/cosmo3_muse_post4d_{RUN}_r{R}.json / .npz")
