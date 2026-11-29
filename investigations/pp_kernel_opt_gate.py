"""Gate + timing of the P3M kernel optimisations (2026-11-22; DIFFPM_DESIGN.md sec 18): the full forward call and the VJP-only call (what the
reverse scan runs with LH_PP_CACHE) under configurations of the module switches, on saved states, against the original kernel's values.
    python pp_kernel_opt_gate.py a1_np32 [dx]   -> results/pp_kernel_opt_gate.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.gravity import p3m as P3, pp as PPM

name = sys.argv[1]
DX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1953125
REPO = Path(__file__).resolve().parents[1]
tabname = {0.1953125: "pp_pairforce_dx0.1953.json", 1.953125: "pp_pairforce_dx1.9531.json"}[DX]
r_ext, dF_ext, rc_, _ = PPM.load_table(REPO / "results" / tabname, 0.15 * DX, r_cut=2 * DX)
if name.startswith("lattice"):                               # lattice<sigma in dx>: a near-uniform early-time state, 288^3 particles
    q = (onp.stack(onp.meshgrid(*[onp.arange(288)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * DX
    x = q + onp.random.default_rng(0).normal(0, float(name[7:] or 0.3) * DX, q.shape)
else:
    x = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/hires_box/x_{name}.npy").astype(onp.float64)
xs_ = x - (x.min(0) - 1e-3); box = float(xs_.max() + 1e-3)
xj = jnp.asarray(xs_, jnp.float32); w = jnp.ones(xs_.shape[0], jnp.float32)
g = jax.random.normal(jax.random.PRNGKey(2), xj.shape, jnp.float32)
CONFIGS = [("original", dict(ACC2D=False, DENSE_N=0, MORTON=False, PRUNE=False)),
           ("acc2d+dense16", dict(ACC2D=True, DENSE_N=16, MORTON=False, PRUNE=False)),
           ("+morton", dict(ACC2D=True, DENSE_N=16, MORTON=True, PRUNE=False)),
           ("+prune", dict(ACC2D=True, DENSE_N=16, MORTON=False, PRUNE=True)),
           ("+morton+prune", dict(ACC2D=True, DENSE_N=16, MORTON=True, PRUNE=True))]
if len(sys.argv) > 3:
    CONFIGS = [CONFIGS[0]] + [(nm_, dict(ACC2D=a2, DENSE_N=dn, MORTON=mo, PRUNE=pr, DENSE_TILE=(16, 8), PRUNE_SB=8)) for nm_, a2, dn, mo, pr in (
        ("acc2d", True, 0, False, 0), ("acc2d+dense16", True, 16, False, 0), ("full dense16", True, 16, True, 2),
        ("full dense64", True, 64, True, 2), ("full dense256", True, 256, True, 2), ("dense256 noprune", True, 256, False, 0))]


def tm(f, *a, n=3):
    r = f(*a); jax.block_until_ready(r); ts = []
    for _ in range(n):
        t0 = time.time(); r = f(*a); jax.block_until_ready(r); ts.append(time.time() - t0)
    return min(ts), onp.asarray(r, onp.float64)


ref = None
rec = {}
for nm, cfg in CONFIGS:
    for k_, v_ in cfg.items():
        setattr(P3, k_, v_)
    f = P3.make_p3m(r_ext, dF_ext, rc_, box)
    tf, a = tm(jax.jit(f), xj, w)
    tv, b = tm(jax.jit(lambda p, q: f.vjp_only(p, w, q)), xj, g)
    if ref is None:
        ref = (a, b, tf, tv)
    rel = lambda u, v: float(onp.sqrt(((u - v) ** 2).sum() / (v ** 2).sum()))
    rec[nm] = dict(t_fwd=tf, t_vjp=tv, rel_fwd=rel(a, ref[0]), rel_vjp=rel(b, ref[1]))
    print(f"[ppo] {name} {nm:15s}: forward {tf:.3f} s (x{ref[2] / tf:.2f}), VJP {tv:.3f} s (x{ref[3] / tv:.2f}); rel vs original "
          f"{rec[nm]['rel_fwd']:.1e} / {rec[nm]['rel_vjp']:.1e}", flush=True)
p = REPO / "results" / "pp_kernel_opt_gate.json"
allr = json.loads(p.read_text()) if p.exists() else {}
allr[name] = rec
p.write_text(json.dumps(allr, indent=1))
