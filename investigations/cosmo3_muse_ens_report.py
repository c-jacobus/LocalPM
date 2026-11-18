"""SAMPLING_RESULTS 9.98: report of a `cosmo3_muse.py rune` ensemble run.

    python cosmo3_muse_ens_report.py RUN [ROUND]      (RUN = the MU_RUN name; ROUND default = the last round file)

Per data set: the MUSE estimate at that round's centre (one-step from the shared simulations), its offset from the centre in sigma (the
linearisation is trustworthy when |offset| <~ 2), raw pulls (estimate - truth) / sigma with sigma from (H^-1 J H^-T)^-1 + P^-1 inverted.
For Abacus boxes (truth theta = c000 for every box) also the 9.85 matrix calibration, leave-one-out over the boxes:
theta -> theta - delta, covariance Sigma + C_extra, C_extra = [cov(shifts) - <Sigma>]_+ + cov(shifts) / n, from the other boxes.
-> results/cosmo3_muse_ens_{RUN}_r{ROUND}.json
"""
import json
import sys
from pathlib import Path

import numpy as np

RUN = sys.argv[1]
D = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_{RUN}")
rounds = sorted(D.glob("round*.json"), key=lambda f: int(f.stem[5:]))
R = int(sys.argv[2]) if len(sys.argv) > 2 else int(rounds[-1].stem[5:])
rec = json.loads((D / f"round{R}.json").read_text())
FREE = rec["free"]; NAMES = ["omega_m", "lnA", "h", "c_delta", "c_delta2", "c_s2", "c_lap"]; FN = [NAMES[i] for i in FREE]
Sig = np.asarray(rec["Sigma"]); sd = np.sqrt(np.diag(Sig)); est = rec["est"]
print(f"{RUN} round {R}: centre {np.round(np.asarray(rec['p'])[FREE], 4)}; sigma {np.round(sd, 4)}; next-centre step / sd {np.round(rec['step_over_sd'], 2)}")
print(f"{'data':10s} " + " ".join(f"{n:>9s}" for n in FN) + "   | pulls " + " ".join(f"{n:>7s}" for n in FN) + " | offset from centre (sd, max) | Omega_m sigma_8")
P, T, OFF = {}, {}, {}
for b, e in est.items():
    pb, tb = np.asarray(e["p_free"]), np.asarray(e["truth_free"]); P[b], T[b] = pb, tb; OFF[b] = float(np.abs(e["offset_from_centre_sd"]).max())
    print(f"{b:10s} " + " ".join(f"{v:9.4f}" for v in pb) + "   |       " + " ".join(f"{v:+7.2f}" for v in (pb - tb) / sd)
          + f" | {OFF[b]:5.2f} | {e['derived'][0]:.4f} {e['derived'][1]:.4f}")
pulls = np.array([(P[b] - T[b]) / sd for b in est])
print(f"raw pulls over {len(est)}: mean " + " ".join(f"{v:+.2f}" for v in pulls.mean(0)) + "  sd " + " ".join(f"{v:.2f}" for v in pulls.std(0, ddof=1) if len(est) > 1))
out = dict(run=RUN, round=R, free=FREE, sigma=sd.tolist(), est={b: dict(p=P[b].tolist(), truth=T[b].tolist(), offset_max_sd=OFF[b]) for b in est},
           raw_pull_mean=pulls.mean(0).tolist(), raw_pull_sd=(pulls.std(0, ddof=1).tolist() if len(est) > 1 else None))
aba = [b for b in est if b.startswith("aba")]
if len(aba) >= 5:
    th = [i for i, f in enumerate(FREE) if f < 3]                 # calibrate theta only (the coefficients' truth is unknown for Abacus)
    S = np.array([P[b][th] - T[b][th] for b in aba]); St = Sig[np.ix_(th, th)]; cv = []
    for i, b in enumerate(aba):
        o = np.delete(S, i, 0); dl = o.mean(0); C = np.cov(o.T) - St; w, V = np.linalg.eigh(C); C = (V * np.maximum(w, 0)) @ V.T + np.cov(o.T) / len(o)
        cv.append((S[i] - dl) / np.sqrt(np.diag(St + C)))
    cv = np.array(cv); dl = S.mean(0); C = np.cov(S.T) - St; w, V = np.linalg.eigh(C); C = (V * np.maximum(w, 0)) @ V.T + np.cov(S.T) / len(S)
    print(f"Abacus ({len(aba)} boxes) theta shift (mean est - truth) " + " ".join(f"{v:+.4f}" for v in dl) + " = " + " ".join(f"{v:+.2f}" for v in dl / sd[th]) + " sigma")
    print(f"  calibrated width " + " ".join(f"{v:.4f}" for v in np.sqrt(np.diag(St + C))) + f" (MUSE alone {' '.join(f'{v:.4f}' for v in sd[th])})")
    print(f"  leave-one-out calibrated pulls: mean " + " ".join(f"{v:+.2f}" for v in cv.mean(0)) + "  sd " + " ".join(f"{v:.2f}" for v in cv.std(0, ddof=1)))
    for i, b in enumerate(aba):
        if b[3:] in ("3001", "3005", "3013", "3020", "3031"):
            print(f"  held-out {b}: calibrated pulls " + " ".join(f"{v:+.2f}" for v in cv[i]))
    out.update(aba_shift=dl.tolist(), aba_C_extra=C.tolist(), aba_calibrated_width=np.sqrt(np.diag(St + C)).tolist(), aba_cv_pulls={b: cv[i].tolist() for i, b in enumerate(aba)},
               aba_cv_mean=cv.mean(0).tolist(), aba_cv_sd=cv.std(0, ddof=1).tolist())
(Path(__file__).resolve().parents[1] / "results" / f"cosmo3_muse_ens_{RUN}_r{R}.json").write_text(json.dumps(out, indent=1))
