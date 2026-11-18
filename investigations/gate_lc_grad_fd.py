"""Finite-difference check of the lightcone mosaic gradient (forward + reversible adjoint, galaxy field) for the N-body
mass assignment in CH_PM_ORDER -- run once per order to compare: TSC was the gradient-gated production force, CIC the
2026-10-08 default. Directional derivative of L = <ct, g(eps)> along random unit directions v:
(L(eps + h v) - L(eps - h v)) / 2h against <grad L, v>, at several h (float32 model: too small h is roundoff, too large
h is curvature; CIC's piecewise-linear weights add kinks, which an O(h^2) central difference sees as O(h)).

    CH_PM_ORDER=2 python gate_lc_grad_fd.py   -> results/gate_lc_grad_fd_pm2.json
"""
import json
import os
from pathlib import Path

import numpy as onp

os.environ.setdefault("LH_NCH", "2")
os.environ.setdefault("LH_IC", "fftfree")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
from hyppm.lightcone import chunk_hmc_mosaic as M  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

C, B = 128, 32
Mdl = LH.build(C, B)
shape = Mdl["shape"]
eps = jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT)
ct = jax.random.normal(jax.random.PRNGKey(1), shape, LH.DT)
L = lambda e: float(jnp.sum(Mdl["forward"](e)[0].astype(jnp.float64) * ct))
g, m, cache = Mdl["forward"](eps, keep=True)
ge = onp.asarray(Mdl["grad_through"](eps, ct, cache), onp.float64)
del cache
rows = []
for j in range(3):
    v = onp.asarray(jax.random.normal(jax.random.PRNGKey(10 + j), shape, jnp.float32), onp.float64)
    v /= onp.sqrt((v ** 2).sum())
    an = float((ge * v).sum())
    for h in (3e-1, 1e-1, 3e-2):
        vj = jnp.asarray(v, LH.DT)
        fd = (L(eps + h * vj) - L(eps - h * vj)) / (2 * h)
        rows.append(dict(dir=j, h=h, analytic=an, fd=fd, rel=abs(fd - an) / abs(an)))
        print(f"dir {j} h {h:.0e}: analytic {an:+.6e} fd {fd:+.6e} rel {rows[-1]['rel']:.2e}", flush=True)
best = [min(r["rel"] for r in rows if r["dir"] == j) for j in range(3)]
rec = dict(pm_order=M.PM_ORDER, C=C, B=B, NCH=LH.NCH, tracer=LH.TRACER_KIND, rows=rows, best_rel_per_dir=best)
p = Path(__file__).resolve().parents[1] / "results" / f"gate_lc_grad_fd_pm{M.PM_ORDER}.json"
p.write_text(json.dumps(rec, indent=1))
print("order", M.PM_ORDER, "best rel per direction", ["%.1e" % b for b in best], flush=True)
