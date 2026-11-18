"""The PRODUCTION chunked IC stage's adjoint, on its own (2026-11-16: the three-level IC's new coarse / BAO adjoint path; the
end-to-end finite-difference checks through the N-body are noise-limited in float32 at the few-per-cent level).

The IC stage maps the noise eps to per-tile windows (psi_1, psi_2, delta_L). delta_L and psi_1 are LINEAR in eps, psi_2 is QUADRATIC:
  (a) dot-product test of the linear outputs:      <g_d, delta_L(eps)> + <g_1, psi_1(eps)>  ==  <IC^T(g_d, g_1, 0), eps>
  (b) psi_2 by a central difference along v, which is EXACT for a quadratic map (no truncation error, any step):
          <g_2, (psi_2(eps + h v) - psi_2(eps - h v)) / 2h>  ==  <IC^T(0, 0, g_2) at eps, v>
Both are limited by float32 summation only (sums accumulated in float64 on the host).
    HYPPM_IC_LEVELS=3 CH_DX=3.90625 LH_NCH=1 LH_NDEV=1 LH_TRACER=none CH_GHOST=4 GATE_C=128 GATE_B=8 python gate_ic_adjoint.py
    -> results/gate_ic_adjoint_<tag>.json"""
import json
import os
from pathlib import Path

import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm import physics as PH
import jax
import jax.numpy as jnp

C, B = int(os.environ.get("GATE_C", 128)), int(os.environ.get("GATE_B", 16))
Mdl = LH.build(C, B)
shape = Mdl["shape"]
k = jax.random.split(jax.random.PRNGKey(3), 6)
eps = jax.random.normal(k[0], shape, LH.DT)
v = jax.random.normal(k[1], shape, LH.DT)
f64 = lambda a: onp.asarray(a, onp.float64)
dot = lambda a, b: float(onp.sum(f64(a) * f64(b)))
DEV = bool(Mdl["devc"])


def windows(e):
    Wg, icc = Mdl["ic_stage"](e)
    assert Wg is not None, "run with LH_DEVCACHE=full (the windows must be kept)"
    return Wg, icc


Wg, icc = windows(eps)
P1, P2, dL = Wg[0]
g1 = jax.random.normal(k[2], P1.shape, LH.DT)
g2 = jax.random.normal(k[3], P2.shape, LH.DT)
gd = jax.random.normal(k[4], dL.shape, LH.DT)
z1, z2, zd = jnp.zeros_like(g1), jnp.zeros_like(g2), jnp.zeros_like(gd)
rec = dict(C=C, B=B, dx=LH.DX, physics=PH.MODE, ic_levels=PH.ic_levels(LH.DX), window_shapes=[list(P1.shape), list(P2.shape), list(dL.shape)])
# (a) the linear outputs
lhs = dot(gd, dL) + dot(g1, P1)
ga = onp.asarray(Mdl["ic_adjoint"](eps, [(g1, z2, gd)], icc, device=DEV))
rhs = dot(ga, eps)
rec["a_linear_dot"] = dict(lhs=lhs, rhs=rhs, rel=abs(lhs - rhs) / abs(lhs))
print(f"[icadj] linear outputs (delta_L, psi_1): <g, IC eps> {lhs:.8e} vs <IC^T g, eps> {rhs:.8e} (rel {rec['a_linear_dot']['rel']:.1e})", flush=True)
# each linear output alone
for name, gg in (("delta_L", (z1, z2, gd)), ("psi_1", (g1, z2, zd))):
    Wg, icc = windows(eps)
    l_ = dot(gg[2], Wg[0][2]) + dot(gg[0], Wg[0][0])
    r_ = dot(onp.asarray(Mdl["ic_adjoint"](eps, [gg], icc, device=DEV)), eps)
    rec[f"a_{name}"] = dict(lhs=l_, rhs=r_, rel=abs(l_ - r_) / abs(l_))
    print(f"[icadj]   {name} alone: {l_:.8e} vs {r_:.8e} (rel {rec[f'a_{name}']['rel']:.1e})", flush=True)
# (b) psi_2
Wg, icc = windows(eps)
gb = onp.asarray(Mdl["ic_adjoint"](eps, [(z1, g2, zd)], icc, device=DEV))
ana = dot(gb, v)
rec["b_psi2"] = []
for h in (0.3, 0.1):
    Wp, _ = windows(eps + h * v)
    pp = f64(Wp[0][1])
    del Wp
    Wm, _ = windows(eps - h * v)
    d = float(onp.sum(f64(g2) * (pp - f64(Wm[0][1]))) / (2 * h))
    del Wm
    rec["b_psi2"].append(dict(h=h, central_difference=d, analytic=ana, rel=abs(d - ana) / abs(ana)))
    print(f"[icadj] psi_2 (quadratic), central difference h {h:g}: {d:.8e} vs <IC^T g_2, v> {ana:.8e} (rel {rec['b_psi2'][-1]['rel']:.1e})", flush=True)
rec["passed"] = bool(rec["a_linear_dot"]["rel"] < 1e-4 and min(r_["rel"] for r_ in rec["b_psi2"]) < 1e-3)
print(json.dumps(rec), flush=True)
tag = os.environ.get("GATE_TAG", f"n{int(round(1000 / LH.DX))}_c{C}_lev{PH.ic_levels(LH.DX)}")
(Path(__file__).resolve().parents[1] / "results" / f"gate_ic_adjoint_{tag}.json").write_text(json.dumps(rec, indent=1))
