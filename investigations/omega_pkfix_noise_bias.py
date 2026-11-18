"""SAMPLING_RESULTS.md 9.16: is the fixed-phase P(k) likelihood UNBIASED? The truth's phases and Omega_m, the mock's galaxy field,
N_NOISE independent noise realisations (the mock's own recipe, other seeds): the conditional U(Omega_m) minimum and its
curvature per realisation. Unbiased -> minima scatter about OM_TRUE with sd ~ the conditional sigma.
    OM_... (the pkchain env) python omega_pkfix_noise_bias.py [N_NOISE=8]   -> results/omega_pkfix_noise_bias.json"""
import json, os, sys, time
from pathlib import Path
import numpy as onp
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parent))
nn = int(sys.argv[1]) if len(sys.argv) > 1 else 8
off = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sys.argv = sys.argv[:1]
import omega_hmc_open as OH
t0 = time.time()
PO = OH.Posterior(); p = PO.p0
g = PO.galaxy(PO.s_true, p["sqrt_var"], p["vfac"], p["tab"])
sig = 1.0 / onp.sqrt(OH.N_BAR * OH.DX ** 3)
oms = OH.OM_TRUE + onp.linspace(-0.03, 0.03, 9)
rows = []
for i in range(nn):
    PO.data = g + jnp.asarray(onp.random.default_rng(30_000 + off + i).standard_normal(g.shape)) * sig
    U = onp.array([PO.U(PO.s_true, o) for o in oms])
    cf = onp.polyfit(oms - OH.OM_TRUE, U - U.min(), 2)
    m, s = OH.OM_TRUE - cf[1] / (2 * cf[0]), 1 / onp.sqrt(2 * cf[0])
    rows.append(dict(seed=30_000 + off + i, om_min=float(m), sigma=float(s)))
    print(f"[bias] noise {i}: min {m:.4f} sigma {s:.4f}  ({time.time() - t0:.0f}s)", flush=True)
mm = onp.array([r["om_min"] for r in rows])
print(f"[bias] {nn} noise realisations: mean of minima {mm.mean():.4f} +- {mm.std(ddof=1) / onp.sqrt(nn):.4f} (sd {mm.std(ddof=1):.4f}); truth {OH.OM_TRUE}", flush=True)
(Path(__file__).resolve().parents[1] / "results" / f"omega_pkfix_noise_bias_{os.environ.get('OM_TRACER', 'heft')}_{off}.json").write_text(json.dumps(dict(rows=rows, oms=oms.tolist()), indent=1))
