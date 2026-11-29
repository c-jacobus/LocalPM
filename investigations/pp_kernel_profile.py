"""Where the P3M pair call's time goes (2026-11-22, user: "Work on the 2-3x speed up of the pair kernel, speed forward and grad is the
priority"; DIFFPM_DESIGN.md sec 18). On a saved evolved state (hires_pair_profile.py positions; or a perturbed lattice at production
density), each stage timed alone: the cell-list build (sort + searchsorted), the tile list, the forward kernel, the VJP kernel, the
unsort scatter, and the full forward / VJP-only calls.
    python pp_kernel_profile.py a1_np32 [dx]   -> results/pp_kernel_profile.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.gravity import p3m as P3, pp as PPM
from hyppm.gravity.pp_list import build

name = sys.argv[1]
DX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1953125
REPO = Path(__file__).resolve().parents[1]
RC = 2 * DX
tabname = {0.1953125: "pp_pairforce_dx0.1953.json", 1.953125: "pp_pairforce_dx1.9531.json"}[DX]
r_ext, dF_ext, rc_, _ = PPM.load_table(REPO / "results" / tabname, 0.15 * DX, r_cut=RC)
if name == "lattice":
    n = 320
    q = (onp.stack(onp.meshgrid(*[onp.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * DX
    x = q + onp.random.default_rng(0).normal(0, 0.6 * DX, q.shape)
else:
    x = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/hires_box/x_{name}.npy").astype(onp.float64)
xs_ = x - (x.min(0) - 1e-3); box = float(xs_.max() + 1e-3)
xj = jnp.asarray(xs_, jnp.float32); w = jnp.ones(xs_.shape[0], jnp.float32)
g = jax.random.normal(jax.random.PRNGKey(2), xj.shape, jnp.float32)


def tm(f, *a, n=3):
    r = f(*a); jax.block_until_ready(r)
    ts = []
    for _ in range(n):
        t = time.time(); r = f(*a); jax.block_until_ready(r); ts.append(time.time() - t)
    return min(ts), r


tab_np, dr = P3.hermite_table(r_ext, dF_ext, rc_, 512)
tab = jnp.asarray(tab_np)
nbo = jnp.asarray(onp.asarray([(a, b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1)], onp.int32).reshape(-1))
inv_dr, fl2 = float(1 / dr), float(P3.NUMERICAL_FLOOR ** 2)
cell = rc_
t_build, P = tm(jax.jit(lambda a, b: build(a, b, box, cell)), xj, w)
nc = int(P["nc"])
t_tiles, tiles = tm(jax.jit(lambda st: P3.tile_list(st, nc, int(P["xs"].shape[1]))), P["start"])
K = jax.jit(lambda xs, ws, st, tl: P3._call(xs, ws, None, st, tab, nc, inv_dr, 512, fl2, nbo, 1, False, tl))
t_fk, out = tm(K, P["xs"], P["ws"], P["start"], tiles)
gs = jnp.moveaxis(g[P["perm"]], -1, 0)
V = jax.jit(lambda xs, ws, gs_, st, tl: P3._call(xs, ws, gs_, st, tab, nc, inv_dr, 512, fl2, nbo, 1, True, tl))
t_vk, _ = tm(V, P["xs"], P["ws"], gs, P["start"], tiles)
t_un, _ = tm(jax.jit(lambda o, perm: jnp.zeros((o.shape[1], 3), jnp.float32).at[perm].set(jnp.moveaxis(o, 0, -1))), out, P["perm"])
f = P3.make_p3m(r_ext, dF_ext, rc_, box)
t_f, _ = tm(jax.jit(f), xj, w)
t_v, _ = tm(jax.jit(lambda a, b: f.vjp_only(a, w, b)), xj, g)
rec = dict(name=name, dx=DX, n=int(x.shape[0]), nc=int(nc), t_build=t_build, t_tiles=t_tiles, t_fwd_kernel=t_fk, t_vjp_kernel=t_vk, t_unsort=t_un,
           t_forward_call=t_f, t_vjp_only_call=t_v)
print("[ppk] " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
p = REPO / "results" / "pp_kernel_profile.json"
allr = json.loads(p.read_text()) if p.exists() else {}
allr[name] = rec
p.write_text(json.dumps(allr, indent=1))
