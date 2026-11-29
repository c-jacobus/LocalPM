"""Cell-list build cost, plain vs Morton (2026-11-22, sec 18), on a saved state: build (one sort) vs build_sub (two stable sorts) vs a
single two-key lax.sort.   python pp_build_cost.py a1_np32"""
import sys, time
import numpy as onp
import jax, jax.numpy as jnp
from hyppm.gravity.pp_list import build, build_sub, _morton3
name = sys.argv[1]; DX = 0.1953125; rc = 2 * DX
x = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/hires_box/x_{name}.npy").astype(onp.float64)
n = int(sys.argv[2]) if len(sys.argv) > 2 else x.shape[0]
x = x[:n]; xs = x - (x.min(0) - 1e-3); box = float(xs.max() + 1e-3)
xj = jnp.asarray(xs, jnp.float32); w = jnp.ones(n, jnp.float32)


def build2(x, w):
    nc = int(onp.ceil(box / rc)); u = jnp.clip(x / rc, 0.0, nc - 1e-4); ci = u.astype(jnp.int32)
    si = jnp.clip(((u - ci) * 8.0).astype(jnp.int32), 0, 7)
    sub = (_morton3(si[:, 0]) << 2) | (_morton3(si[:, 1]) << 1) | _morton3(si[:, 2])
    key = jnp.where(w > 0, (ci[:, 0] * nc + ci[:, 1]) * nc + ci[:, 2], nc ** 3)
    ks, _, perm = jax.lax.sort((key, sub, jnp.arange(n, dtype=jnp.int32)), num_keys=2)
    start = jnp.searchsorted(ks, jnp.arange(nc ** 3 + 1, dtype=jnp.int32), side="left").astype(jnp.int32)
    return dict(perm=perm, xs=jnp.moveaxis(x[perm], -1, 0), start=start)


def tm(f):
    r = f(xj, w); jax.block_until_ready(r); ts = []
    for _ in range(5):
        t = time.time(); r = f(xj, w); jax.block_until_ready(r); ts.append(time.time() - t)
    return min(ts), r
tb, a = tm(jax.jit(lambda p, q: build(p, q, box, rc)))
ts_, b = tm(jax.jit(lambda p, q: build_sub(p, q, box, rc)))
t2, c = tm(jax.jit(build2))
print(f"[pbc] {name} n {n}: build {tb * 1e3:.1f} ms, build_sub {ts_ * 1e3:.1f} ms, two-key sort {t2 * 1e3:.1f} ms; "
      f"two-key perm == build_sub perm: {bool(jnp.all(b['perm'] == c['perm']))}", flush=True)
