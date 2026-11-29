"""Half-shell (Newton's third law) pair-list kernel vs the full one (2026-11-20, user: "try the half-pair kernel, 3rd law, neighbor list
reuse, overhead, etc"; P3M_HALO_CORRECTION_DESIGN.md sec 13.5).
  1. clustered random set (brute-force-gated full kernel as reference): forward + VJP (x, w) relative differences, momentum;
  2. the pp16 fid512 z = 0 positions, all pairs (w = 1), r_cut 2 dx, eps 0.2 dx: forward / VJP time of each kernel, list build time,
     and half - full on the state.
    python bench_pp_half.py  -> results/bench_pp_half.json
"""
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.gravity import pp as PPM, pp_list as PL

REPO = Path(__file__).resolve().parents[1]
DX = 1000.0 / 512
r_ext, dF_ext, rc, _ = PPM.load_table(str(REPO / "results" / "pp_pairforce_dx1.9531.json"), 0.2, r_cut=2 * DX)
rec = dict(r_cut=rc)


def rel(a, b):
    a, b = onp.asarray(a, onp.float64), onp.asarray(b, onp.float64)
    return float(onp.sqrt(((a - b) ** 2).sum() / max((b ** 2).sum(), 1e-300)))


def warm(f, *a, rep=3):
    o = f(*a); jax.block_until_ready(o); best = 1e9
    for _ in range(rep):
        t0 = time.time(); o = f(*a); jax.block_until_ready(o); best = min(best, time.time() - t0)
    return best, o


# 1. clustered random set: 20 Plummer-ish clumps + background in a 60 Mpc/h box
rng = onp.random.default_rng(0)
box = 60.0
cen = rng.uniform(5, 55, (20, 3))
x = onp.concatenate([cen[rng.integers(0, 20, 30000)] + rng.normal(0, 1.0, (30000, 3)), rng.uniform(0, box, (20000, 3))])
x = onp.clip(x, 0, box - 1e-3).astype(onp.float32)
w = onp.where(rng.uniform(size=len(x)) < 0.9, rng.uniform(0.2, 1.0, len(x)), 0.0).astype(onp.float32)
X, W = jnp.asarray(x), jnp.asarray(w)
Ff = PL.make_list_force(r_ext, dF_ext, rc, box, half=False)
Fh = PL.make_list_force(r_ext, dF_ext, rc, box, half=os.environ.get("BV", "half") == "half", cull=os.environ.get("BV", "half") == "cull", rows=os.environ.get("BV", "half") == "rows")
of, oh = onp.asarray(jax.jit(Ff)(X, W)), onp.asarray(jax.jit(Fh)(X, W))
g = jnp.asarray(rng.normal(0, 1e-3, x.shape).astype(onp.float32))
gxf, gwf = jax.jit(lambda a, b: jax.vjp(Ff, a, b)[1](g))(X, W)
gxh, gwh = jax.jit(lambda a, b: jax.vjp(Fh, a, b)[1](g))(X, W)
rec["random"] = dict(n=len(x), fwd_rel=rel(oh, of), vjp_x_rel=rel(gxh, gxf), vjp_w_rel=rel(gwh, gwf),
                     momentum_half=[float(abs(oh[:, c].sum()) / onp.abs(oh[:, c]).sum()) for c in range(3)],
                     inactive_zero=bool((oh[w == 0] == 0).all()))
print("random set:", rec["random"], flush=True)

# 2. the z = 0 state
P = Path("/pscratch/sd/c/cjacobus/hyppm_runs/pp_fast/pos_1x_np16_all.npy")
xs = onp.load(P, mmap_mode="r")
xs = onp.mod(onp.asarray(xs[..., :3], onp.float32).reshape(-1, 3), 1000.0)
box = 1001.0
X, W = jnp.asarray(xs), jnp.ones(xs.shape[0], jnp.float32)
del xs
Ff = PL.make_list_force(r_ext, dF_ext, rc, box, half=False)
Fh = PL.make_list_force(r_ext, dF_ext, rc, box, half=os.environ.get("BV", "half") == "half", cull=os.environ.get("BV", "half") == "cull", rows=os.environ.get("BV", "half") == "rows")
tb, _ = warm(jax.jit(lambda a, b: PL.build(a, b, box, rc)["start"]), X, W)
tf, of = warm(jax.jit(Ff), X, W)
th, oh = warm(jax.jit(Fh), X, W)
d = rel(oh, of); del of, oh
g = jax.random.normal(jax.random.PRNGKey(1), X.shape, jnp.float32) * 1e-3
tfv, (gxf, gwf) = warm(jax.jit(lambda a, b, c: jax.vjp(Ff, a, b)[1](c)), X, W, g, rep=2)
thv, (gxh, gwh) = warm(jax.jit(lambda a, b, c: jax.vjp(Fh, a, b)[1](c)), X, W, g, rep=2)
rec["state"] = dict(particles=int(X.shape[0]), t_build=tb, t_fwd_full=tf, t_fwd_half=th, t_vjp_full=tfv, t_vjp_half=thv,
                    fwd_rel=d, vjp_x_rel=rel(gxh, gxf), vjp_w_rel=rel(gwh, gwf))
print("state:", rec["state"], flush=True)
(REPO / "results" / f"bench_pp_{os.environ.get('BV', 'half')}.json").write_text(json.dumps(rec, indent=1))
print("wrote results/bench_pp_half.json")
