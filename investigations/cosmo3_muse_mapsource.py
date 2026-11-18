"""SAMPLING_RESULTS 9.99: where does the self-mock MUSE pull come from? Same 31 simulations (seeds 0-30) and 16 fixed mocks (1000-1015), centre at
the truth, theta + b1 free, three choices of the latent point at which the score is taken:
  truth : the score AT the true phases (no MAP)          run b1_k0.2_truthscore
  zero  : the MAP from s = 0 (converged)                 runs b1_k0.2_mockfix_attruth (sims, mocks 1000-1007) + b1_k0.2_zeroext (mocks 1008-1015)
  tstart: the MAP started at the true phases             run b1_k0.2_truthmap
For each: the mocks' mean score offset from the simulations, whitened by the simulations' own covariance (expected 0 +- sqrt(1/16 + 1/31)), and the
MUSE one-step estimate p_b = -(H + P)^-1 (g_b - <g_sim>) for every mock and, leave-one-out, every simulation; offsets in units of the
simulations-as-data scatter. Plus, per seed, tstart vs zero (U and whitened score difference): do the two MAPs agree?
-> results/cosmo3_muse_mapsource.json
"""
import json
from pathlib import Path

import numpy as np

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); F = [0, 1, 2, 3]; NAMES = ["omega_m", "lnA", "h", "c_delta"]
H = np.load(R / "cosmo3_muse_b1_k0.2_mockfix_attruth/H_fd.npy"); Ht = H + np.diag([0, 0, 0, 1 / 0.2 ** 2]); Hi = np.linalg.inv(Ht)
SIMS = range(31); MOCKS = range(1000, 1016)


def load(run, job):
    f = R / f"cosmo3_muse_{run}/r0_{job}.npz"
    return (np.load(f)["g"][F], float(np.load(f)["U"])) if f.exists() else (None, None)


sets = {"truth": lambda j: load("b1_k0.2_truthscore", j),
        "zero": lambda j: load("b1_k0.2_mockfix_attruth", j) if load("b1_k0.2_mockfix_attruth", j)[0] is not None else load("b1_k0.2_zeroext", j),
        "tstart": lambda j: load("b1_k0.2_truthmap", j)}
out = {}
for name, fn in sets.items():
    G = [fn(f"sim{i:03d}") for i in SIMS]; Gd = [fn(f"mock{m}") for m in MOCKS]
    G = np.array([g for g, _ in G if g is not None]); Gd = np.array([g for g, _ in Gd if g is not None])
    if len(G) < 10 or len(Gd) < 4:
        print(f"{name}: not enough results ({len(G)} sims, {len(Gd)} mocks)"); continue
    w, V = np.linalg.eigh(np.cov(G.T)); W = V / np.sqrt(w); Z = (Gd - G.mean(0)) @ W
    ps = np.array([-Hi @ (G[i] - np.delete(G, i, 0).mean(0)) for i in range(len(G))]); pm = np.array([-Hi @ (g - G.mean(0)) for g in Gd]); sd = ps.std(0, ddof=1)
    err = np.sqrt(1 / len(Gd) + 1 / len(G)); chi2 = float((Z.mean(0) ** 2).sum() / err ** 2)
    print(f"{name:6s} ({len(G)} sims, {len(Gd)} mocks): mocks' whitened mean score offset {np.round(Z.mean(0), 2)} (error {err:.2f}, chi2 {chi2:.1f} / 4), sd {np.round(Z.std(0, ddof=1), 2)}")
    print(f"        estimate offset of the mocks (units of the sims-as-data scatter): mean {np.round(pm.mean(0) / sd, 2)}, sd {np.round(pm.std(0, ddof=1) / sd, 2)}; scatter {np.round(sd, 4)} for {NAMES}")
    out[name] = dict(n_sims=len(G), n_mocks=len(Gd), z_mean=Z.mean(0).tolist(), z_sd=Z.std(0, ddof=1).tolist(), err=err, chi2=chi2,
                     est_mean_over_scatter=(pm.mean(0) / sd).tolist(), est_sd_over_scatter=(pm.std(0, ddof=1) / sd).tolist(), scatter=sd.tolist())
G0 = np.array([sets["zero"](f"sim{i:03d}")[0] for i in SIMS]); W0 = (lambda w, V: V / np.sqrt(w))(*np.linalg.eigh(np.cov(G0.T)))
rows = []
for j in [f"sim{i:03d}" for i in SIMS] + [f"mock{m}" for m in MOCKS]:
    (gz, uz), (gt, ut) = sets["zero"](j), sets["tstart"](j)
    if gz is None or gt is None:
        continue
    rows.append((j, ut - uz, (gt - gz) @ W0))
if rows:
    print(f"per seed, MAP from the truth minus MAP from zero ({len(rows)} fields): dU median {np.median([r[1] for r in rows]):+.2f}, range {min(r[1] for r in rows):+.1f} .. {max(r[1] for r in rows):+.1f}; "
          f"whitened score difference rms {np.round(np.sqrt(np.mean([r[2] ** 2 for r in rows], 0)), 2)}")
    for j, du, dz in rows:
        if abs(du) > 1 or np.abs(dz).max() > 0.5:
            print(f"   {j}: dU {du:+.2f}, dz {np.round(dz, 2)}")
    out["tstart_vs_zero"] = [dict(job=j, dU=du, dz=dz.tolist()) for j, du, dz in rows]
(Path(__file__).resolve().parents[1] / "results" / "cosmo3_muse_mapsource.json").write_text(json.dumps(out, indent=1))
