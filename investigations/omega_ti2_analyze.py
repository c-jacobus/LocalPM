"""SAMPLING_RESULTS 9.33: summarise `omega_hmc_open.py tiscore2` runs -- the Omega_m marginal score -E[dU/dOm | Om] per node.

    python omega_ti2_analyze.py OUT.json TAG [TAG ...]
Burn-in: the first OM_TI2_BURN trajectories (default 100: the phases' relaxation from the WF-CR start, which the U trace shows),
then the mean of a = dU/dOm with a standard error from the integrated autocorrelation time. Sign: mean(a) < 0 => the marginal
posterior RISES toward higher Omega_m at that node; the score -mean(a) in units of 1/Omega_m.
"""
import glob
import json
import os
import sys

import numpy as onp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omega_chain_diag import tau_int  # noqa: E402

BURN = int(os.environ.get("OM_TI2_BURN", 100))
RUNS = "/pscratch/sd/c/cjacobus/hyppm_runs"
res = {}
for tag in sys.argv[2:]:
    for f in sorted(glob.glob(f"{RUNS}/omega_hmc_{tag}/chain0/tiscore2_*.npz")):
        if "_snap" in f:
            continue
        z = onp.load(f)
        a, U = z["a"], z["U"]
        n = len(a)
        if n <= BURN + 20:
            print(f"{tag} Om {float(z['om']):.4f}: only {n} trajectories"); continue
        x = a[BURN:]; t = tau_int(x); se = x.std() / onp.sqrt(len(x) / t)
        halves = (x[:len(x) // 2].mean(), x[len(x) // 2:].mean())
        r = dict(om=float(z["om"]), n=int(n), burn=BURN, mean_a=float(x.mean()), se=float(se), tau=float(t), halves=[float(v) for v in halves],
                 U_first_last=[float(U[:20].mean()), float(U[-50:].mean())], acc=float(z["acc"][BURN:].mean()), z=float(x.mean() / se))
        res.setdefault(tag, []).append(r)
        print(f"{tag:10s} Om {r['om']:.4f}: n {n} (burn {BURN}) mean dU/dOm {r['mean_a']:+8.1f} +- {se:6.1f} (z {r['z']:+.1f}, tau {t:.0f}); "
              f"halves {halves[0]:+.1f} / {halves[1]:+.1f}; U {U[:20].mean():.0f} -> {U[-50:].mean():.0f}; acc {r['acc']:.2f}  "
              f"=> marginal {'RISES' if r['mean_a'] < -2 * se else ('FALLS' if r['mean_a'] > 2 * se else 'flat')} toward higher Om")
json.dump(res, open(sys.argv[1], "w"), indent=1)
