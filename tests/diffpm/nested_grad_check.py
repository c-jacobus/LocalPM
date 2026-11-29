"""Gate of hyppm/lightcone/nested.py (DIFFPM_DESIGN.md 14.2): the nested-tier model's gradient against finite differences, float64, CPU.

Two tiers, tiny boxes (the gradient's exactness does not depend on the geometry): tier 0 = 256 per Gpc/h, tier 1 = 512 per Gpc/h inside
it. Loss L(P) = <w_0, field_0> + <w_1, field_1> with fixed smooth weights. Checked along random directions of
  P[0] (the outer tier's noise): reaches field_1 through the wavelet synthesis, through the long band (delta / phi) and through the outer
       tier's coarse 2LPT source (phi_2's long band) -- every cross-tier path;
  P[1] (the inner tier's detail coefficients).
Also each cross-tier path's share: the same derivative with w_0 = 0 (only field_1), so a missing path cannot hide behind tier 0's own term.
    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python tests/diffpm/nested_grad_check.py     -> results/gate_nested_grad.json
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("LH_ALLOC", "platform")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "investigations"))
import numpy as onp
import jax
import jax.numpy as jnp
from hyppm.lightcone import nested as NS

C = int(os.environ.get("NG_C", 32))
_off = (C // 2,) * 3 if (C // 2) % 16 == 0 else (0, 0, 0)
specs = [NS.TierSpec(256, C, 1, buffer=8, ghost=8), NS.TierSpec(512, C, 1, buffer=16, ghost=16, offset=_off)]
if os.environ.get("NG_TIERS", "2") == "3":                 # 128 -> 256 -> 512: external IR fields at the 256 tier too, and a chain of cotangents
    specs = [NS.TierSpec(128, C, 1, buffer=8, ghost=8), NS.TierSpec(256, C, 1, buffer=8, ghost=8, offset=_off),
             NS.TierSpec(512, C, 1, buffer=16, ghost=16, offset=_off)]
t0 = time.time()
TR = os.environ.get("NG_TRACER", "none")                  # "heft": the galaxy field (HEFT + potential FoG, redshift space) of every tier
SNAP = os.environ.get("NG_SNAPSHOT")                      # e.g. "1.0": the snapshot (flat-sky, single-epoch) forward of every tier
M = NS.Nested(specs, taper=int(os.environ.get("NG_TAPER", 2)), tracer=TR, snapshot=None if SNAP is None else float(SNAP))
print(f"[ng] built in {time.time() - t0:.0f} s; parameter shapes {M.param_shapes()}", flush=True)
rng = onp.random.default_rng(3)
P = [rng.standard_normal(s) for s in M.param_shapes()]


def smooth(x, R=3.0):
    k = [2 * onp.pi * onp.fft.fftfreq(n) for n in x.shape]
    K2 = k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2
    return onp.fft.ifftn(onp.fft.fftn(x) * onp.exp(-0.5 * K2 * R ** 2)).real


out = M.forward(P)
W = [smooth(rng.standard_normal(o[0].shape)) * 1e-2 for o in out]
rec = dict(C=C, shapes=[list(s) for s in M.param_shapes()], dtype=str(out[0][0].dtype),
           absolute=[dict(tier=i, matter_sigma_over_mean=float(onp.std(onp.asarray(o[1])) / onp.mean(onp.asarray(o[1]))),
                          matter_max_over_mean=float(onp.max(onp.asarray(o[1])) / onp.mean(onp.asarray(o[1])))) for i, o in enumerate(out)], rows=[])
print("[ng] absolute: " + "; ".join(f"tier {a['tier']} sigma/mean {a['matter_sigma_over_mean']:.3f} max/mean {a['matter_max_over_mean']:.1f}" for a in rec["absolute"]), flush=True)


def loss(Pq, w):
    o = M.forward(Pq)
    return sum(float(jnp.sum(o[i][0] * w[i])) for i in range(len(o)))


best = {}
for label, w in (("all fields", W), ("innermost field only", [onp.zeros_like(x) for x in W[:-1]] + [W[-1]])):
    M.forward(P)
    G = [onp.asarray(g, onp.float64) for g in M.vjp(w)]
    for ip in range(len(P)):
        v = rng.standard_normal(P[ip].shape)
        ana = float(onp.sum(G[ip] * v))
        for h in (1e-5, 1e-6, 1e-7):
            Pp = [p.copy() for p in P]; Pm = [p.copy() for p in P]
            Pp[ip] = P[ip] + h * v; Pm[ip] = P[ip] - h * v
            fd = (loss(Pp, w) - loss(Pm, w)) / (2 * h)
            rel = abs(fd - ana) / abs(ana)
            rec["rows"].append(dict(loss=label, param=ip, h=h, analytic=ana, fd=fd, rel=rel))
            key = (label, ip)
            best[key] = min(best.get(key, 1.0), rel)
            print(f"[ng] {label:20s} d/dP[{ip}] h {h:g}: analytic {ana:.10e} fd {fd:.10e} rel {rel:.2e}", flush=True)
rec["best_rel"] = {f"{k[0]} / P[{k[1]}]": v for k, v in best.items()}
rec["passed"] = bool(max(best.values()) < 1e-5)
print(f"[ng] best rel: {rec['best_rel']} -> {'PASS' if rec['passed'] else 'FAIL'} (bound 1e-5)", flush=True)
(REPO / "results" / f"gate_nested_grad{'' if len(specs) == 2 else '_3tier'}{'' if TR == 'none' else '_' + TR}{'' if SNAP is None else '_snapshot'}.json").write_text(json.dumps(rec, indent=1))
