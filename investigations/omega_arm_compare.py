"""SAMPLING_RESULTS.md 9.8: compare mixing arms continued from the same whitened chains (numpy only). Per chain, from
da["adapt_until"] (each arm's own adaptation end): trajectories, Omega_m mean / sd, mean |dOm| per trajectory, the
integrated autocorrelation time of Omega_m (Sokal window), acceptance, and wall seconds per trajectory (from the log),
hence trajectories and SECONDS per effective Omega_m sample. Baseline: the wh_w chains themselves.
    python omega_arm_compare.py TAG:CHAIN[,...]  -> printed table"""
import json, re, sys
from pathlib import Path
import numpy as np
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); L = Path(__file__).resolve().parents[1] / "results"


def iat(x):
    x = x - x.mean(); n = len(x)
    if n < 10 or x.std() == 0:
        return np.nan
    f = np.fft.rfft(x, 2 * n); a = np.fft.irfft(f * np.conj(f))[:n]; a /= a[0]; t = 1.0
    for k in range(1, n):
        t += 2 * a[k]
        if k >= 5 * t:
            break
    return t


for spec in sys.argv[1].split(","):
    tag, c = spec.split(":")
    z = np.load(R / f"omega_hmc_{tag}" / f"chain{c}" / "state.npz", allow_pickle=True)
    h = json.loads(str(z["hist"])); da = json.loads(str(z["da"]))
    w0 = max(da.get("adapt_until", 0), da["hold_until"] + 40)
    o = np.array([e["om"] for e in h[w0:]]); acc = np.mean([e["acc"] for e in h[w0:]]) if len(o) else np.nan
    ts = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"\[run\] it +(\d+) .*\((\d+)s\)",
                                                                       (L / f"omega-hmc-{tag}-chain{c}-node.out").read_text())]
    ts = [t for t in ts if t[0] >= w0]
    spt = (ts[-1][1] - ts[0][1]) / (ts[-1][0] - ts[0][0]) if len(ts) > 2 else np.nan
    tau = iat(o) if len(o) else np.nan
    nsl = np.mean([len(e.get("slices", [])) for e in h[w0:]]) if len(o) else 0
    print(f"{spec:12s} n {len(o):4d} Om {o.mean() if len(o) else np.nan:.3f} sd {o.std() if len(o) else np.nan:.3f} "
          f"|dOm| {np.abs(np.diff(o)).mean() if len(o) > 1 else np.nan:.4f} tau {tau:5.1f} acc {acc:.2f} "
          f"s/traj {spt:5.1f} s/ESS {tau * spt:6.0f}" + (f" slices/traj {nsl:.0f}" if nsl else ""))
