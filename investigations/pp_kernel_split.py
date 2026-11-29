"""Where the remaining P3M kernel time is after the sec-18 optimisations (2026-11-22): the light-cell and dense-cell launches timed alone,
and the pair efficiency of the pruned dense launch (pairs with r < r_cut / pairs evaluated in near blocks), on a saved state.
    python pp_kernel_split.py a1_np32
"""
import sys, time
from pathlib import Path
import numpy as onp
import jax, jax.numpy as jnp
from hyppm.gravity import p3m as P3, pp as PPM
from hyppm.gravity.pp_list import build_sub

name = sys.argv[1]; DX = 0.1953125
REPO = Path(__file__).resolve().parents[1]
r_ext, dF_ext, rc_, _ = PPM.load_table(REPO / "results" / "pp_pairforce_dx0.1953.json", 0.15 * DX, r_cut=2 * DX)
x = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/hires_box/x_{name}.npy").astype(onp.float64)
xs_ = x - (x.min(0) - 1e-3); box = float(xs_.max() + 1e-3)
xj = jnp.asarray(xs_, jnp.float32); w = jnp.ones(xs_.shape[0], jnp.float32)
P3.ACC2D, P3.MORTON, P3.PRUNE, P3.DENSE_N, P3.DENSE_TILE, P3.PRUNE_SB = True, True, 2, 16, (16, 8), 8
P = jax.jit(lambda a, b: build_sub(a, b, box, rc_))(xj, w)
nc = int(P["nc"]); N = int(P["xs"].shape[1])
tab_np, dr = P3.hermite_table(r_ext, dF_ext, rc_, 512); tab = jnp.asarray(tab_np)
nbo = jnp.asarray(onp.asarray([(a, b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1)], onp.int32).reshape(-1))
st = P["start"]; occ = onp.asarray(st[1:] - st[:-1])
md = (st[1:] - st[:-1]) >= 16
tl = jax.jit(lambda s: P3.tile_list(s, nc, N, 8, jnp.logical_not(md)))(st)
td = jax.jit(lambda s: P3.tile_list(s, nc, N, 16, md))(st)
a = dict(inv_dr=float(1 / dr), n_tab=512, fl2=float(P3.NUMERICAL_FLOOR ** 2), nbo=nbo, R=1)


def tm(f, n=3):
    r = f(); jax.block_until_ready(r); ts = []
    for _ in range(n):
        t0 = time.time(); r = f(); jax.block_until_ready(r); ts.append(time.time() - t0)
    return min(ts)


L_ = jax.jit(lambda: P3._call(P["xs"], P["ws"], None, st, tab, nc, a["inv_dr"], 512, a["fl2"], nbo, 1, False, tl, prune=0))
D_ = jax.jit(lambda: P3._call(P["xs"], P["ws"], None, st, tab, nc, a["inv_dr"], 512, a["fl2"], nbo, 1, False, td, ti=16, tj=8, nw=1))
n_dense_part = int(occ[occ >= 16].sum())
pairs_cand_light = float((occ[occ < 16].astype(float)).sum())  # placeholder
print(f"[pks] {name}: particles in dense cells (>= 16) {n_dense_part / N:.3f}; light launch {tm(L_):.3f} s, dense launch {tm(D_):.3f} s", flush=True)
# pair efficiency in the densest cells (sample): true neighbours / candidates in the 27 block, host side
ci = (xs_ / rc_).astype(onp.int64); flat = (ci[:, 0] * nc + ci[:, 1]) * nc + ci[:, 2]
cnt = onp.bincount(flat, minlength=nc ** 3)
from scipy.spatial import cKDTree
kd = cKDTree(xs_)
for rank in (0, 100, 3000):
    c = int(onp.argsort(cnt)[::-1][rank])
    own = onp.nonzero(flat == c)[0][:400]
    nb = kd.query_ball_point(xs_[own], rc_, return_length=True).sum()
    cz = c % nc; cy = (c // nc) % nc; cx = c // (nc * nc)
    cand = sum(cnt[((cx + i) * nc + cy + j) * nc + cz + k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)) * len(own)
    print(f"[pks]  cell rank {rank} (occupancy {cnt[c]}): true neighbours / 27-block candidates {nb / cand:.3f}", flush=True)
