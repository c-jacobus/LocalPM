"""REALISTIC_HALO_MODEL.md 7.35: DERIVATIVE CLEANLINESS of a likelihood variant (set by env: OM_LIK_POOL = Haar level,
OM_LIK_GPYR = Gaussian-pyramid level, neither = the full cell-level likelihood), at the truth state:
  (a) directional FD of U vs the adjoint along a fixed random v, steps 1e-2 .. 1e-6;
  (b) leapfrog energy error |dH| (L = 10, one fixed momentum, mass 1 + F) at steps 0.04, 0.02, 0.01, 0.005 -- smooth: |dH|
      ~ eps^2 (slope 2); kinks: a floor;
  (c) seconds per (U, gradient).
    python omega_deriv_clean.py NAME  -> results/omega_deriv_clean_NAME.json"""
import json, os, sys, time
from pathlib import Path
import numpy as onp
import jax, jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_hmc_open as OH
name = sys.argv[1]
PO = OH.Posterior(); om = OH.OM_TRUE; p = OH.pack(om); s0 = PO.s_true; SH = OH.SHAPE
vg = lambda x: PO.vg_(x, p["sqrt_var"], p["vfac"], p["tab"], PO.data)
U = lambda x: float(PO.U_(x, p["sqrt_var"], p["vfac"], p["tab"], PO.data))
rec = dict(name=name, pool=OH.POOL, gpyr=OH.GPYR)
u0, g0 = vg(s0); vg(s0)
t = time.time(); [vg(s0)[0].block_until_ready() for _ in range(3)]; rec["sec_per_grad"] = (time.time() - t) / 3
v = jnp.asarray(onp.random.default_rng(7).standard_normal(SH)); an = float(jnp.vdot(g0, v))
rec["fd"] = []
for h in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
    fd = (U(s0 + h * v) - U(s0 - h * v)) / (2 * h)
    rec["fd"].append(dict(h=h, fd=fd, adj=an, rel=abs(fd - an) / abs(an)))
Mk = jnp.asarray(1.0 + onp.load(os.environ.get("OM_FISHER_FULL", "/pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_128.npy")))
Kf = lambda x, f: jnp.fft.irfftn(jnp.fft.rfftn(x) * f, s=SH)
pm = Kf(jnp.asarray(onp.random.default_rng(11).standard_normal(SH)), jnp.sqrt(Mk))
rec["dH"] = []
for eps in (0.04, 0.02, 0.01, 0.005):
    x, pp = s0, pm; u, g = u0, g0; K0 = 0.5 * float(jnp.vdot(pp, Kf(pp, 1.0 / Mk)))
    for _ in range(10):
        pp = pp - 0.5 * eps * g; x = x + eps * Kf(pp, 1.0 / Mk); u, g = vg(x); pp = pp - 0.5 * eps * g
    dH = float(u) + 0.5 * float(jnp.vdot(pp, Kf(pp, 1.0 / Mk))) - (float(u0) + K0)
    rec["dH"].append(dict(eps=eps, dH=dH))
e = onp.array([r["eps"] for r in rec["dH"]]); d = onp.abs([r["dH"] for r in rec["dH"]])
rec["dH_slope"] = float(onp.polyfit(onp.log(e), onp.log(d), 1)[0])
print(f"[{name}] {rec['sec_per_grad']:.2f} s/grad | FD rel err (h 1e-2..1e-6): " + " ".join(f"{r['rel']:.1e}" for r in rec["fd"])
      + " | |dH| at eps 0.04/0.02/0.01/0.005: " + " ".join(f"{abs(r['dH']):.2e}" for r in rec["dH"]) + f" | slope {rec['dH_slope']:.2f}")
(Path(__file__).resolve().parents[1] / "results" / f"omega_deriv_clean_{name}.json").write_text(json.dumps(rec, indent=1))
