"""SAMPLING_RESULTS 9.107: MUSE sandwich widths with the finite-difference H corrected for the perturbed MAPs' incomplete re-convergence.
fdconv seeds give H at 30 and at CONV iterations (base re-run alongside); the run's 12-seed H (30 warm iterations) is corrected by the mean
per-seed shift H(CONV) - H(30) over the fdconv seeds, and the width is recomputed; also the width from the fdconv seeds' H(CONV) alone.
    python cosmo3_muse_fdconv_widths.py RUN TAG:SEED[,TAG:SEED...] [CONV]
"""
import json, sys
from pathlib import Path
import numpy as np
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); DEL = np.array([0.006, 0.1, 0.013, 0.045]); Pc = np.diag([0, 0, 0, 1 / 0.2 ** 2])
run = sys.argv[1]; TS = [(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[2].split(",")]; CONV = int(sys.argv[3]) if len(sys.argv) > 3 else 350
D = R / f"cosmo3_muse_{run}"; rd = json.loads((D / "round0.json").read_text()); J, H12 = np.array(rd["J"]), np.array(rd["H"])
def width(H):
    Hi = np.linalg.inv(H); return np.sqrt(np.diag(np.linalg.inv(np.linalg.inv(Hi @ J @ Hi.T) + Pc)))
def Hat(tag, i, it):
    O = D / f"fdconv_{tag}"; b = np.load(O / f"seed{i:03d}_base.npz"); k = list(b["its"]).index(it)
    return np.stack([-(np.load(O / f"seed{i:03d}_d{j}.npz")["g"][k] - b["g"][k])[:4] / DEL[j] for j in range(4)], 1)
H30 = np.array([Hat(t, i, 30) for t, i in TS]); HC = np.array([Hat(t, i, CONV) for t, i in TS])
w, V = np.linalg.eigh(J); Jm = V @ np.diag(w ** -0.5) @ V.T
for lab, H in (("recorded 12-seed H (30 its)", H12), (f"12-seed H + mean shift H({CONV}) - H(30)", H12 + (HC - H30).mean(0)),
               (f"fdconv seeds' H(30)", H30.mean(0)), (f"fdconv seeds' H({CONV})", HC.mean(0))):
    sv = np.linalg.svd(Jm @ H @ Jm, compute_uv=False)
    print(f"{lab:42s} sd {np.round(width(H), 4)}   whitened-H singular values {np.round(sv, 3)}  asym {np.abs(Jm @ H @ Jm - (Jm @ H @ Jm).T).max() / sv[0]:.2f}")
pk = json.loads((Path(__file__).resolve().parents[1] / "results/cosmo3_muse_pkfisher_pkfisher_truth.json").read_text())
for k in ("P0+P2_k0.2", "P0+P2_k0.3"):
    print(f"{'P(k) ' + k:42s} sd {np.round(pk[k]['sigma'], 4)}")
