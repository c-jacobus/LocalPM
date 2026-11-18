"""Gate of the stage options of the lightcone model (2026-11-16: "options to run with/without galaxies and ICs"):
  (a) forward(ic=ic_stage(eps)) returns the same fields as forward(eps) (the IC stage hoisted out of the call);
  (b) grad_through(ic_adjoint=False) returns window cotangents (shapes reported);
  (c) the gradient at the configured tracer (LH_TRACER=none: the matter field) against a central finite difference along a SMOOTH
      direction with a SMOOTH cotangent (a white pair probes the chaotic small scales: CODE_AUDIT addendum 2026-11-15).
    LH_NCH=1 LH_NDEV=1 LH_TRACER=none GATE_C=128 GATE_B=16 python gate_lc_stage_options.py -> results/gate_lc_stage_options_<tag>.json"""
import json
import os
from pathlib import Path

import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
import jax
import jax.numpy as jnp

C, B = int(os.environ.get("GATE_C", 128)), int(os.environ.get("GATE_B", 16))
Mdl = LH.build(C, B)
shape = Mdl["shape"]
k = jax.random.split(jax.random.PRNGKey(0), 3)
eps = jax.random.normal(k[0], shape, LH.DT)
sm = lambda f: sum(jnp.roll(f, s, a) for a in range(3) for s in (-2, -1, 0, 1, 2)) / 15.0
v = sm(sm(sm(jax.random.normal(k[1], shape, LH.DT))))
v = v / jnp.std(v)
ct = sm(sm(sm(jax.random.normal(k[2], shape, LH.DT))))
ct = ct / jnp.std(ct)
f64 = lambda a: onp.asarray(a, onp.float64)
rel = lambda a, b: float(onp.linalg.norm(f64(a) - f64(b)) / onp.linalg.norm(f64(b)))
rec = dict(C=C, B=B, tracer=LH.TRACER_KIND, dx=LH.DX, mf=LH.MF)
first = lambda g: g if g.ndim == 3 else sum(float(c_) * g[i_] for i_, c_ in enumerate(LH.TRACER_C0) if c_ != 0.0)
g0, m0, cache = Mdl["forward"](eps, keep=True)
ge = onp.asarray(Mdl["grad_through"](eps, ct, cache))
del cache
ic = Mdl["ic_stage"](eps)
g1, m1, cache1 = Mdl["forward"](eps, keep=True, ic=ic)
rec["a_fields_with_given_ic_rel"] = [rel(first(g1), first(g0)), rel(m1, m0)]
w = Mdl["grad_through"](eps, ct, cache1, ic_adjoint=False)
rec["b_window_cotangents"] = dict(groups=len(w["windows"]), shapes=[list(onp.shape(a)) for a in w["windows"][0]])
del cache1, w, ic
ana = float(onp.sum(ge.astype(onp.float64) * f64(v)))
checks = []
for h in (3e-2, 1e-2, 3e-3):
    gp = f64(first(Mdl["forward"](eps + h * v)[0]))
    gm = f64(first(Mdl["forward"](eps - h * v)[0]))
    d = float(onp.sum(f64(ct) * (gp - gm)) / (2 * h))
    checks.append(dict(h=h, finite_difference=d, analytic=ana, rel=abs(d - ana) / abs(ana)))
    print(f"[stage] finite difference h {h:g}: {d:.6e} vs gradient {ana:.6e} (rel {checks[-1]['rel']:.1e})", flush=True)
rec["c_finite_difference"] = checks
d0 = f64(first(g0))
s = d0.std()
rec["field_abs"] = dict(mean=float(d0.mean()), sigma_over_mean=float(s / d0.mean()), skew=float(((d0 - d0.mean()) ** 3).mean() / s ** 3),
                        max_over_mean=float(d0.max() / d0.mean()))
rec["passed"] = bool(max(rec["a_fields_with_given_ic_rel"]) < 1e-4 and min(c_["rel"] for c_ in checks) < 5e-3)
print(json.dumps(rec), flush=True)
tag = os.environ.get("GATE_TAG", f"{LH.TRACER_KIND}_c{C}")
(Path(__file__).resolve().parents[1] / "results" / f"gate_lc_stage_options_{tag}.json").write_text(json.dumps(rec, indent=1))
