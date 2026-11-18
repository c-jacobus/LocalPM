"""SAMPLING_RESULTS.md 9.8 item 1 (CPU, numpy only): WHICH phase modes are slow, and which co-move with Omega_m?
From a chain's snapshots (every OM_SNAP_EVERY trajectories, physical whitened s) after release + SKIP trajectories,
re-expressed in the chain's sheared coordinates s' = s - C (Om - theta_ref) (the coordinates HMC moves), split into
INSIDE (footprint cube grown by BUF_IN cells, the region the likelihood sees plus the forward's reach) and OUTSIDE, each
windowed and Fourier transformed; per log-k bin (12 bins as omega_power_diag.py), modes with k < KMAX only:
  * rho1   -- lag-1 (one snapshot) autocorrelation of the modes' fluctuations about their chain mean,
              sum Re(da_t da*_{t+1}) / sum |da_t|^2 (1 = frozen, 0 = independent between snapshots);
  * r2_om  -- fraction of the bin's fluctuation variance along Omega_m's fluctuation, sum_k |cov(a_k, Om)|^2 /
              (var Om sum_k var a_k), and its null level 1/(n-1) for independent noise;
  * c_pow  -- Pearson correlation between the bin's power and Omega_m along the chain.
    python omega_mode_mixing.py TAG:CHAIN[,TAG:CHAIN...] [SKIP=40] [BUF_IN=8] [KMAX=0.6]  -> results/omega_mode_mixing.json"""
import json, sys
from pathlib import Path
import numpy as np

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
kw = dict(a.split("=") for a in sys.argv[2:])
SKIP, BUF_IN, KMAX = int(kw.get("SKIP", 40)), int(kw.get("BUF_IN", 8)), float(kw.get("KMAX", 0.6))
N, BOX, NC = 128, 250.0, 64
O = (N - NC) // 2
k1 = 2 * np.pi * np.fft.fftfreq(N, BOX / N); kz = 2 * np.pi * np.fft.rfftfreq(N, BOX / N)
km = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
sel = (km > 0) & (km < KMAX)
kb = np.geomspace(km[km > 0].min() * 0.999, km.max() * 1.001, 13); kc = np.sqrt(kb[1:] * kb[:-1])
bi = np.clip(np.digitize(km[sel], kb) - 1, 0, 11)
win_in = np.zeros((N, N, N)); a, b = O - BUF_IN, O + NC + BUF_IN; win_in[a:b, a:b, a:b] = 1.0
regions = dict(inside=win_in, outside=1.0 - win_in)

out = dict(k=kc.tolist(), skip=SKIP, buf_in=BUF_IN, kmax=KMAX, chains={})
for spec in sys.argv[1].split(","):
    tag, c = spec.split(":")
    d = R / f"omega_hmc_{tag}" / f"chain{c}"
    z = np.load(d / "state.npz", allow_pickle=True); da = json.loads(str(z["da"]))
    C = np.load(d / "shear_C_current.npy"); th = float(da["theta_ref"])
    first = da["hold_until"] + SKIP
    snaps = [f for f in sorted(d.glob("snap_*.npz")) if int(f.stem[5:]) >= first]
    om = np.array([float(np.load(f)["om"]) for f in snaps])
    rec = dict(n=len(snaps), om=om.tolist())
    for name, w in regions.items():
        A = np.stack([np.fft.rfftn((np.load(f)["s"].astype(np.float64) - C * (o - th)) * w)[sel] for f, o in zip(snaps, om)])
        dA = A - A.mean(0); dO = om - om.mean(); n = len(om)
        rho = np.bincount(bi, (dA[:-1] * dA[1:].conj()).real.sum(0), 12) / np.maximum(np.bincount(bi, (np.abs(dA[:-1]) ** 2).sum(0), 12), 1e-30)
        cov = (dA * dO[:, None]).sum(0) / (n - 1)
        r2 = np.bincount(bi, np.abs(cov) ** 2, 12) / (dO.var(ddof=1) * np.maximum(np.bincount(bi, (np.abs(dA) ** 2).sum(0) / (n - 1), 12), 1e-30))
        pw = np.stack([np.bincount(bi, np.abs(A[t]) ** 2, 12) for t in range(n)])
        cp = [float(np.corrcoef(pw[:, j], om)[0, 1]) if pw[:, j].std() > 0 else np.nan for j in range(12)]
        rec[name] = dict(rho1=rho.tolist(), r2_om=r2.tolist(), c_pow=cp, nmodes=np.bincount(bi, minlength=12).tolist())
    rec["om_rho1"] = float(np.corrcoef(om[:-1], om[1:])[0, 1])
    rec["null_r2"] = 1.0 / (len(om) - 1)
    out["chains"][spec] = rec
    print(f"== {spec}: {len(om)} snapshots from trajectory {first} (every 10); Om lag-1 autocorrelation {rec['om_rho1']:+.2f}; "
          f"r2 null ~{rec['null_r2']:.3f}")
    use = [j for j in range(12) if kc[j] < KMAX and rec["inside"]["nmodes"][j] > 0]
    print("   k      " + " ".join(f"{kc[j]:6.3f}" for j in use))
    for name in regions:
        for q in ("rho1", "r2_om", "c_pow"):
            print(f"   {name[:3]} {q:6s}" + " ".join(f"{rec[name][q][j]:+6.2f}" for j in use))
(RES / kw.get("OUT", "omega_mode_mixing.json")).write_text(json.dumps(out, indent=1))
print("->", RES / kw.get("OUT", "omega_mode_mixing.json"))
