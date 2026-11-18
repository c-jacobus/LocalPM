"""SAMPLING_RESULTS 9.105: MUSE information under different likelihood definitions, at the truth on the self-mock model (theta + b1 free).
For each run `lik_<variant>` (one round at the true p: 31 simulations, finite-difference H with 12 seeds): the MUSE width from the sandwich H^-1 J H^-T (+ the
c_delta prior), the J-only width, and the simulations-as-data scatter of the one-step estimate; next to the honest P(k) Fisher widths (pkfisher_truth).
    python cosmo3_muse_likcompare.py [variant ...]   (default k02 k03 pyr3 pyr2) -> results/cosmo3_muse_likcompare.json
"""
import json, sys
from pathlib import Path
import numpy as np
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); ROOT = Path(__file__).resolve().parents[1]
V = sys.argv[1:] or ["k02", "k03", "pyr3", "pyr2"]; NM = ["omega_m", "lnA", "h", "c_delta"]; Pc = np.diag([0, 0, 0, 1 / 0.2 ** 2]); out = {}
print(f"{'likelihood':22s} " + " ".join(f"{n:>9s}" for n in NM) + "   (sandwich sd | J-only sd | sims-as-data scatter)")
for v in V:
    f = R / f"cosmo3_muse_lik_{v}/round0.json"
    if not f.exists():
        print(f"{v:22s} (not finished)"); continue
    d = json.loads(f.read_text()); J, H = np.asarray(d["J"]), np.asarray(d["H"]); Hi = np.linalg.inv(H)
    S = np.linalg.inv(np.linalg.inv(Hi @ J @ Hi.T) + Pc); sJ = np.sqrt(np.diag(np.linalg.inv(J + Pc)))
    G = np.array([np.load(R / f"cosmo3_muse_lik_{v}/r0_sim{i:03d}.npz")["g"][:4] for i in range(31)]); Ht = H + Pc
    ps = np.array([-np.linalg.solve(Ht, G[i] - np.delete(G, i, 0).mean(0)) for i in range(31)]); sc = ps.std(0, ddof=1)
    out[v] = dict(sandwich=np.sqrt(np.diag(S)).tolist(), J_only=sJ.tolist(), sims_as_data=sc.tolist(), H_over_J=(np.diag(H) / np.diag(J)).tolist())
    for lab, x in (("sandwich", np.sqrt(np.diag(S))), ("J-only", sJ), ("sims-as-data", sc)):
        print(f"{v + ' ' + lab:22s} " + " ".join(f"{t:9.4f}" for t in x))
pk = json.loads((ROOT / "results/cosmo3_muse_pkfisher_pkfisher_truth.json").read_text())
for k in ("P0+P2_k0.2", "P0+P2_k0.3"):
    print(f"{'P(k) ' + k:22s} " + " ".join(f"{t:9.4f}" for t in pk[k]["sigma"]))
out["pk"] = pk
(ROOT / "results/cosmo3_muse_likcompare.json").write_text(json.dumps(out, indent=1))
