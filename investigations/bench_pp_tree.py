"""Tile-tree (TreePM-like) pair correction vs the exact cell-list kernel (2026-11-21, user: "Consider and experiment with a TreePM-like
alternative to P3M, can this be faster and still return the halos? Use this full node to decide"; P3M_HALO_CORRECTION_DESIGN.md sec 13.10).
On the pp16 fid512 z = 0 positions (134M particles, all pairs, r_cut 2 dx, eps 0.2 dx): forward time and the force error of
pp_list.make_tree_force(theta) for tile shapes (TT_I, TT_J), against the exact pp_list.make_list_force (rows), overall and for particles
in dense regions (NGP cell count >= 30 / >= 300), plus net momentum.   -> results/bench_pp_tree.json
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


def warm(f, *a, rep=3):
    o = f(*a); jax.block_until_ready(o); best = 1e9
    for _ in range(rep):
        t0 = time.time(); o = f(*a); jax.block_until_ready(o); best = min(best, time.time() - t0)
    return best, o


xs = onp.load(os.environ.get("PT_POS", "/pscratch/sd/c/cjacobus/hyppm_runs/pp_fast/pos_1x_np16_all.npy"), mmap_mode="r")
xs = onp.mod(onp.asarray(xs[..., :3], onp.float32).reshape(-1, 3), 1000.0)
ic = (xs // DX).astype(onp.int64) % 512
cid = (ic[:, 0] * 512 + ic[:, 1]) * 512 + ic[:, 2]
dens = onp.bincount(cid, minlength=512 ** 3)[cid]
del ic, cid
box = 1001.0
X, W = jnp.asarray(xs), jnp.ones(xs.shape[0], jnp.float32)
del xs
Fe = PL.make_list_force(r_ext, dF_ext, rc, box)
te, oe = warm(jax.jit(Fe), X, W)
oe = onp.asarray(oe, onp.float64)
masks = {"all": onp.ones(len(dens), bool), "n>=30": dens >= 30, "n>=300": dens >= 300}
rec = dict(t_exact=te, r_cut=rc, n=int(len(dens)), frac={k: float(m.mean()) for k, m in masks.items()}, runs=[])
print(f"exact list kernel: {te:.3f} s; particle fractions {rec['frac']}", flush=True)
SUMM = os.environ.get("PT_SUMM", "0") == "1"
grid = [tuple(float(v) if i == 2 else int(v) for i, v in enumerate(g.split(","))) for g in os.environ["PT_GRID"].split()] if os.environ.get("PT_GRID") else \
    [(8, 16, 0.0), (8, 16, 0.3), (8, 16, 0.5), (8, 16, 0.7), (8, 32, 0.5), (8, 32, 0.7), (8, 8, 0.5), (16, 16, 0.5), (8, 4, 0.5)]
for ti, tj, th in grid:
    PL.TT_I, PL.TT_J = ti, tj
    Ft = PL.make_tree_force(r_ext, dF_ext, rc, box, theta=th, summaries=SUMM)
    tt, ot = warm(jax.jit(Ft), X, W)
    ot = onp.asarray(ot, onp.float64)
    err = {}
    for k, m in masks.items():
        d = ot[m] - oe[m]
        err[k] = float(onp.sqrt((d ** 2).sum() / (oe[m] ** 2).sum()))
    p = [float(abs(ot[:, c].sum()) / onp.abs(ot[:, c]).sum()) for c in range(3)]
    r = dict(TI=ti, TJ=tj, theta=th, summaries=SUMM, t=tt, rel_err=err, momentum=p)
    rec["runs"].append(r)
    print(f"tree{'+summ' if SUMM else ''} TI {ti} TJ {tj} theta {th}: {tt:.3f} s ({tt / te:.2f}x exact); rms rel err all {err['all']:.2e} / n>=30 {err['n>=30']:.2e} / "
          f"n>=300 {err['n>=300']:.2e}; momentum {max(p):.1e}", flush=True)
(REPO / "results" / f"bench_pp_tree{'_summ' if SUMM else ''}.json").write_text(json.dumps(rec, indent=1))
print("wrote results/bench_pp_tree.json")
