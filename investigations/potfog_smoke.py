"""Smoke + gradient check of the mosaic's potential-width HEFT FoG (2026-11-09, LH_HEFT_FOG_KIND=potential): on a small open-tile build, the galaxy
field's change from alpha = 0 (no dispersion) to the default alpha, and dU/dalpha (last["g_fog"][1], the adjoint) against central finite
differences of U = <ct, g>.
    LH_HEFT_FOG_KIND=potential LH_TRACER=heft CH_GHOST=8 python potfog_smoke.py -> results/potfog_smoke.json"""
import json
import os
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

os.environ.setdefault("LH_NCH", "2"); os.environ.setdefault("LH_NDEV", "1"); os.environ.setdefault("LH_TRACER", "heft")
os.environ.setdefault("CH_GHOST", "8"); os.environ.setdefault("LH_HEFT_FOG_KIND", "potential")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
C, B = int(os.environ.get("BENCH_C", 128)), int(os.environ.get("BENCH_B", 24))
Mdl = LH.build(C, B)
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
ct = jax.random.normal(jax.random.PRNGKey(1), Mdl["shape"], LH.DT) * 1e-3
sm = lambda a: float(onp.sqrt((onp.asarray(a, onp.float64) ** 2).mean()))
a0 = float(LH.HEFT_FOG[1])


def U(alpha):
    LH.HEFT_FOG[1] = alpha
    g, _m = Mdl["forward"](eps)
    return float(jnp.sum(jnp.asarray(ct, jnp.float64) * jnp.asarray(g, jnp.float64))), onp.asarray(g)


u0, g0 = U(0.0)
ua, ga = U(a0)
rec = dict(alpha=a0, D0=LH.FOG_D0, w=LH.FOG_W, galaxy_change_vs_noFoG=sm(ga - g0) / sm(g0))
print(f"[potfog] galaxy field rel rms change alpha 0 -> {a0}: {rec['galaxy_change_vs_noFoG']:.3e}", flush=True)
LH.HEFT_FOG[1] = a0
g, m, cache = Mdl["forward"](eps, keep=True)
ge = Mdl["grad_through"](eps, ct, cache)
jax.block_until_ready(ge)
gA = float(onp.asarray(Mdl["last"]["g_fog"])[1])
fdiff = {}
for h in (0.05, 0.02):
    fdiff[str(h)] = (U(a0 + h)[0] - U(a0 - h)[0]) / (2 * h)
LH.HEFT_FOG[1] = a0
rec["dU_dalpha"] = dict(analytic=gA, finite_diff=fdiff, best_rel=min(abs(v - gA) / max(abs(gA), 1e-30) for v in fdiff.values()))
print(f"[potfog] dU/dalpha analytic {gA:+.6e}, finite differences {fdiff}, best rel {rec['dU_dalpha']['best_rel']:.2e}", flush=True)
(REPO / "results" / "potfog_smoke.json").write_text(json.dumps(rec, indent=1))
print("[potfog] wrote")
