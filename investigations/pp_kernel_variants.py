"""What bounds the P3M forward / VJP kernels? (2026-11-22; DIFFPM_DESIGN.md sec 18). The pair function is swapped for cheaper stand-ins on
a saved dense state; only the TIME matters here (the values of the stand-ins are wrong on purpose):
  herm4   : production (4 scalar table gathers + Horner)
  herm1   : 1 table gather (c0 only)
  notab   : no table at all (an arithmetic stand-in of the same op count)
    python pp_kernel_variants.py a0.5_np16   -> prints timings
"""
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as onp
from jax.experimental.pallas import triton as plt

from hyppm.gravity import p3m as P3, pp as PPM
from hyppm.gravity.pp_list import build

name = sys.argv[1]
DX = 0.1953125
REPO = Path(__file__).resolve().parents[1]
r_ext, dF_ext, rc_, _ = PPM.load_table(REPO / "results" / "pp_pairforce_dx0.1953.json", 0.15 * DX, r_cut=2 * DX)
x = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/hires_box/x_{name}.npy").astype(onp.float64)
xs_ = x - (x.min(0) - 1e-3); box = float(xs_.max() + 1e-3)
xj = jnp.asarray(xs_, jnp.float32); w = jnp.ones(xs_.shape[0], jnp.float32)
P = jax.jit(lambda a, b: build(a, b, box, rc_))(xj, w)
nc = int(P["nc"])
tiles = jax.jit(lambda st: P3.tile_list(st, nc, int(P["xs"].shape[1])))(P["start"])
tab_np, dr = P3.hermite_table(r_ext, dF_ext, rc_, 512)
tab = jnp.asarray(tab_np)
nbo = jnp.asarray(onp.asarray([(a, b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1)], onp.int32).reshape(-1))
gs = jnp.moveaxis(jax.random.normal(jax.random.PRNGKey(2), xj.shape, jnp.float32)[P["perm"]], -1, 0)
orig = P3._herm


def herm1(tab_ref, u, n_tab_i, inv_dr, want_fp):
    k0 = jnp.minimum(u.astype(jnp.int32), n_tab_i - 1)
    t = u - k0.astype(jnp.float32)
    c0 = plt.load(tab_ref.at[4 * k0])
    G = c0 + t * (0.1 + t * (0.01 + t * 0.001))
    return (G, None) if not want_fp else (G, (0.1 + t * 0.02) * inv_dr)


def notab(tab_ref, u, n_tab_i, inv_dr, want_fp):
    t = u - jnp.floor(u)
    G = jnp.where(u < n_tab_i, 1.0 + t * (0.1 + t * (0.01 + t * 0.001)), 0.0)
    return (G, None) if not want_fp else (G, (0.1 + t * 0.02) * inv_dr)


def tm(f, *a, n=3):
    r = f(*a); jax.block_until_ready(r); ts = []
    for _ in range(n):
        t0 = time.time(); r = f(*a); jax.block_until_ready(r); ts.append(time.time() - t0)
    return min(ts)


import os
for nm, h, a2, ti, tj, nw in [tuple(v) for v in [("acc2d 8x4 w1", orig, True, 8, 4, 1), ("acc2d 16x8 w1", orig, True, 16, 8, 1), ("acc2d 16x16 w1", orig, True, 16, 16, 1), ("acc2d 32x16 w1", orig, True, 32, 16, 1), ("acc2d 32x32 w2", orig, True, 32, 32, 2), ("acc2d 16x16 w2", orig, True, 16, 16, 2), ("acc2d 32x8 w1", orig, True, 32, 8, 1)]]:
    P3._herm = h; P3.ACC2D = a2; P3.TI, P3.TJ, P3.NUM_WARPS = ti, tj, nw
    tiles = jax.jit(lambda st: P3.tile_list(st, nc, int(P["xs"].shape[1])))(P["start"])
    K = jax.jit(lambda xs, ws, st, tl: P3._call(xs, ws, None, st, tab, nc, float(1 / dr), 512, float(P3.NUMERICAL_FLOOR ** 2), nbo, 1, False, tl))
    V = jax.jit(lambda xs, ws, g_, st, tl: P3._call(xs, ws, g_, st, tab, nc, float(1 / dr), 512, float(P3.NUMERICAL_FLOOR ** 2), nbo, 1, True, tl))
    print(f"[ppv] {name} {nm:6s}: forward kernel {tm(K, P['xs'], P['ws'], P['start'], tiles):.3f} s, VJP kernel "
          f"{tm(V, P['xs'], P['ws'], gs, P['start'], tiles):.3f} s", flush=True)
P3._herm = orig
