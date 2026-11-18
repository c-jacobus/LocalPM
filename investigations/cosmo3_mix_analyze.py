"""SAMPLING_RESULTS 9.91: theta mixing of the free-phase chain per arm (cosmo3_mix_arms.sh; warm-started from the burned-in ph3000 state, trajectory
625 on). Per arm: trajectories, wall seconds per trajectory (log timestamps), acceptance, and the theta mean squared jump distance per trajectory
and per HOUR, in units of a common reference width (the calibrated known-phase widths 0.0016 / 0.025 / 0.010 of omega_m / ln A_s / h), plus
the U drift. Higher MSJD per hour at a stable U = faster theta exploration for the same GPU time.
    python cosmo3_mix_analyze.py   -> results/cosmo3_mix_arms.json"""
import json, re
from pathlib import Path
import numpy as np
RR = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); L = Path(__file__).resolve().parents[1] / "results"; REF = np.array([0.0016, 0.025, 0.010]); START = 625
out = {}
for a in ("ctl", "L30", "m01", "m003"):
    f = RR / f"cosmo3_mix_ph3000_{a}/chain0/state.npz"
    if not f.exists():
        continue
    h = json.loads(str(np.load(f, allow_pickle=True)["hist"]))[START:]
    if len(h) < 5:
        print(f"{a}: {len(h)} new trajectories"); continue
    ts = [float(m.group(1)) for m in re.finditer(r"^\[c3\] it +\d+ .*\((\d+)s\)$", (L / f"cosmo3-mix-ph3000-{a}.out").read_text(), re.M)]
    dt = float(np.median(np.diff(ts[-len(h):]))) if len(ts) > 2 else np.nan
    th = np.array([x["th"] for x in h]); d = np.diff(th, axis=0) / REF; msjd = (d ** 2).mean(0); acc = np.mean([x["acc"] for x in h])
    rec = dict(n=len(h), sec_per_traj=dt, acc=float(acc), L_mean=float(np.mean([x["L"] for x in h])), msjd_per_traj=msjd.tolist(),
               msjd_per_hour=(msjd * 3600 / dt).tolist(), theta_mean=th.mean(0).tolist(), theta_sd=th.std(0).tolist(), U_first_last=[h[0]["U"], h[-1]["U"]])
    out[a] = rec
    print(f"{a:5s} n {len(h):3d} | {dt:5.1f} s/traj, acc {acc:.2f}, L {rec['L_mean']:.0f} | MSJD per traj (ref units) " + " ".join(f"{v:.3f}" for v in msjd)
          + " | per hour " + " ".join(f"{v:6.2f}" for v in rec["msjd_per_hour"]) + f" | U {h[0]['U']:.0f} -> {h[-1]['U']:.0f}")
json.dump(out, open(L / "cosmo3_mix_arms.json", "w"), indent=1)
