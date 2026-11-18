"""REALISTIC_HALO_MODEL.md 7.49: does a painted redshift-space galaxy field carry DISCRETE LOS IMAGES (the 3-node Gauss-Hermite
FoG kernel: copies at +-sqrt(3) sigma) or a continuous blur? A moment / P(k) statistic cannot tell (GH matches the Gaussian's
moments: LADDER_RESULTS sec 11); the real-space LOS autocorrelation can. Per field, inside the footprint:
    xi_par(d) = <delta(x) delta(x + d los)> / <delta^2>,  d = 0 .. DMAX cells, and the same transverse (xi_perp).
A continuous kernel gives a monotone xi_par; an image kernel a secondary peak at the node offset. Reported: the largest
rise of xi_par between consecutive lags (> 0: non-monotone) and its lag.
    SN_OUTP=<prefix> python fog_imaging_check.py LABEL:NPZ[:KEY] ...  [DMAX=10]  -> printed table + results/fog_imaging_check.json"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

OUTP = os.environ["SN_OUTP"]
LOS = int(os.environ.get("SN_LOS", 1))
DMAX = int(os.environ.get("FIC_DMAX", 10))
nb = onp.load(OUTP + "_nbar.npy") > 0
rec = {}
for spec in sys.argv[1:]:
    lab, path, *key = spec.split(":")
    g = onp.load(path)[key[0] if key else "g"].astype(onp.float64)
    d = onp.where(nb, g / g[nb].mean() - 1.0, 0.0)
    v0 = float((d[nb] ** 2).mean())
    out = {}
    for name, ax in (("par", LOS), ("perp", (LOS + 1) % 3)):
        xi = []
        for k in range(DMAX + 1):
            sh = onp.roll(d, -k, axis=ax); m = nb & onp.roll(nb, -k, axis=ax)
            xi.append(float((d[m] * sh[m]).mean()) / v0)
        out[name] = xi
    rise = onp.diff(out["par"])
    out["max_rise_par"], out["lag_of_max_rise"] = float(rise.max()), int(rise.argmax()) + 1
    rec[lab] = out
    print(f"{lab:28s} xi_par  " + " ".join(f"{x:+.3f}" for x in out["par"]) +
          f"   max rise {out['max_rise_par']:+.4f} at lag {out['lag_of_max_rise']}")
    print(f"{'':28s} xi_perp " + " ".join(f"{x:+.3f}" for x in out["perp"]))
p = Path(__file__).resolve().parents[1] / "results" / "fog_imaging_check.json"
old = json.loads(p.read_text()) if p.exists() else {}
old.update(rec); p.write_text(json.dumps(old, indent=1))
print("->", p)
