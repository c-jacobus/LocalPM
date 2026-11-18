"""Mixing per gradient of joint (Omega_m, phases) chains (2026-10-27, the trajectory-length test): from omega_hmc_open.py run logs, the
post-release Omega_m series, its integrated autocorrelation time (Sokal window, c = 5) in trajectories, the gradients spent (sum of L),
and the effective samples per 1000 gradients; acceptance, step size, step x L.
    python omega_leap_analyze.py LOG [LOG ...] [--skip N]   -> results/omega_leap_analyze.json"""
import json
import re
import sys
from pathlib import Path

import numpy as onp

args = [a for a in sys.argv[1:] if not a.startswith("--")]
skip = int(sys.argv[sys.argv.index("--skip") + 1]) if "--skip" in sys.argv else 0
if skip:
    args = [a for a in args if a != str(skip)]
pat = re.compile(r"^\[run\] it\s+(\d+) Om ([0-9.]+) U [-0-9.e+]+ dH ([-+0-9.einf]+) acc ([0-9.]+) [YNn] eps ([0-9.e-]+) L (\d+)")


def tau_int(x, c=5.0):
    x = onp.asarray(x, float) - onp.mean(x)
    n = len(x)
    if n < 10 or x.var() == 0:
        return float("nan")
    f = onp.fft.rfft(x, 2 * n)
    acf = onp.fft.irfft(f * onp.conj(f))[:n] / (onp.arange(n, 0, -1) * x.var())
    t = 1.0
    for m in range(1, n):
        t = 1.0 + 2.0 * acf[1:m + 1].sum()
        if m >= c * t:
            break
    return float(t)


out = {}
for lg in args:
    rows, rel = [], None
    for line in open(lg):
        if "RELEASE" in line and rel is None:
            rel = len(rows)
        m = pat.match(line)
        if m:
            rows.append(tuple(float(v) for v in m.groups()))
    if not rows:
        print(f"{lg}: no trajectories")
        continue
    R = onp.asarray(rows)
    rel = rel if rel is not None else 0
    P = R[rel + skip:]
    om, L, acc, eps = P[:, 1], P[:, 5], P[:, 3], P[:, 4]
    tau = tau_int(om)
    grads = float(L.sum())
    ess = len(om) / tau if tau == tau else float("nan")
    rec = dict(n_traj=len(R), released_at=rel, n_post=len(om), om_mean=float(om.mean()) if len(om) else None,
               om_sd=float(om.std()) if len(om) else None, tau_traj=tau, grads_post=grads, ess=ess,
               ess_per_1000_grads=1000 * ess / grads if grads else float("nan"), acc_mean=float(acc.mean()) if len(om) else None,
               eps_median=float(onp.median(eps)) if len(om) else None, L_mean=float(L.mean()) if len(om) else None,
               step_x_L=float(onp.median(eps) * L.mean()) if len(om) else None)
    out[lg] = rec
    print(f"{Path(lg).name}: {len(R)} traj, release at {rel}, {len(om)} post-release; Om {rec['om_mean']:.4f} +- {rec['om_sd']:.4f}; "
          f"tau {tau:.1f} traj; eps {rec['eps_median']:.4f} x L {rec['L_mean']:.1f} = {rec['step_x_L']:.2f}; acc {rec['acc_mean']:.2f}; "
          f"ESS {ess:.1f} over {grads:.0f} gradients = {rec['ess_per_1000_grads']:.2f} per 1000 gradients", flush=True)
Path(__file__).resolve().parents[1].joinpath("results", "omega_leap_analyze.json").write_text(json.dumps(out, indent=1))
