"""Smoothness of the dense-core sub-cell tree (DIFFPM_DESIGN.md 17.4 open item; 2026-11-22). A target particle is moved continuously along a
line through a dense core of the saved z = 0 state; the correction force on it is evaluated (a) exactly, (b) with the hard switch (adjacent
sub-cells direct, others monopole) and (c) with a C^1 BLEND: a sub-cell at separation d (target -> its centre of mass, in units of the
sub-cell side s) is treated as b(d) direct + (1 - b(d)) monopole, b = 1 below d0 and 0 above d1 (smoothstep). Reports the force error, the
largest step-to-step jump of |dF| along the path relative to |F| (a discontinuity shows as a spike at sub-cell crossings), and the work.
    python dense_core_tree_smooth.py a1_np32   -> results/dense_core_tree_smooth.json
"""
import json
import sys
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.gravity import pp as PPM, treepm as TP

name = sys.argv[1] if len(sys.argv) > 1 else "a1_np32"
DX = 0.1953125
RC = 2 * DX
S_ = 8
HS = RC / S_
REPO = Path(__file__).resolve().parents[1]
r_ext, dF_ext, rc_, _ = PPM.load_table(REPO / "results" / "pp_pairforce_dx0.1953.json", 0.15 * DX, r_cut=RC)
G = TP.make_herm_jax(r_ext, dF_ext, rc_)
x = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/hires_box/x_{name}.npy").astype(onp.float64)
x = x - (x.min(0) - 1e-3)
nc = int(onp.ceil(x.max() / RC)) + 1
ci = (x / RC).astype(onp.int64)
flat = (ci[:, 0] * nc + ci[:, 1]) * nc + ci[:, 2]
cnt = onp.bincount(flat, minlength=nc ** 3)
c = int(onp.argsort(cnt)[::-1][50])                          # a dense core (rank 50)
cz = c % nc; cy = (c // nc) % nc; cx = c // (nc * nc)
cc = onp.array([cx, cy, cz])
sel = onp.all(onp.abs(ci - cc) <= 1, axis=1)
P = x[sel]
o = (cc - 1) * RC
sub = onp.clip(((P - o) / HS).astype(int), 0, 3 * S_ - 1)
sid = (sub[:, 0] * 3 * S_ + sub[:, 1]) * 3 * S_ + sub[:, 2]
n3 = (3 * S_) ** 3
M = onp.bincount(sid, minlength=n3).astype(float)
com = onp.stack([onp.bincount(sid, weights=P[:, a], minlength=n3) for a in range(3)], -1) / onp.maximum(M, 1)[:, None]
nz = onp.nonzero(M)[0]
order = onp.argsort(sid, kind="stable"); ss = sid[order]
st = onp.searchsorted(ss, onp.arange(n3 + 1))


@jax.jit
def direct_sum(t, s, wts):
    d = s - t[None, :]
    r = jnp.sqrt(jnp.sum(d * d, -1) + 1e-12)
    return -jnp.sum(jnp.where(r[:, None] > 1e-9, (wts * G(r))[:, None] * d, 0.0), 0)


def force(t, mode, d0=1.0, d1=2.0):
    """mode: exact | hard | blend; returns (F, work)."""
    if mode == "exact":
        return onp.asarray(direct_sum(jnp.asarray(t), jnp.asarray(P), jnp.ones(len(P)))), len(P)
    tsub = onp.clip(((t - o) / HS).astype(int), 0, 3 * S_ - 1)
    scs = onp.stack(onp.unravel_index(nz, (3 * S_,) * 3), -1)
    if mode == "hard":
        bdir = (onp.max(onp.abs(scs - tsub), 1) <= 1).astype(float)
    else:
        dd = onp.linalg.norm(com[nz] - t, axis=1) / HS
        u = onp.clip((dd - d0) / (d1 - d0), 0, 1)
        bdir = 1.0 - u * u * (3 - 2 * u)
    F = onp.zeros(3); work = 0
    wpart = onp.zeros(len(P))
    for k, s in enumerate(nz):
        if bdir[k] > 0:
            idx = order[st[s]:st[s + 1]]
            wpart[idx] = bdir[k]
            work += len(idx)
    F += onp.asarray(direct_sum(jnp.asarray(t), jnp.asarray(P), jnp.asarray(wpart)))
    mw = 1.0 - bdir
    D = com[nz] - t
    r = onp.linalg.norm(D, axis=1)
    g = onp.asarray(G(jnp.asarray(r)))
    F += -((mw * M[nz] * g)[:, None] * D).sum(0)
    work += int((mw > 0).sum())
    return F, work


rng = onp.random.default_rng(3)
start = (cc + 0.3) * RC
direc = rng.normal(size=3); direc /= onp.linalg.norm(direc)
path = [start + direc * s for s in onp.linspace(0, 0.4 * RC, 160)]       # crosses ~2.5 sub-cells per axis
res = {}
ex = onp.array([force(t, "exact")[0] for t in path])
for mode, d0, d1 in (("hard", 0, 0), ("blend", 1.0, 2.0), ("blend", 1.5, 3.0), ("blend", 2.0, 4.0)):
    out = [force(t, mode, d0, d1) for t in path]
    Fm = onp.array([a for a, _ in out]); work = onp.mean([b for _, b in out]) / len(P)
    err = onp.sqrt(((Fm - ex) ** 2).sum(1) / (ex ** 2).sum(1)).mean()
    jump = onp.max(onp.linalg.norm(onp.diff(Fm - ex, axis=0), axis=1) / onp.linalg.norm(ex[1:], axis=1))
    jump_ex = onp.max(onp.linalg.norm(onp.diff(ex, axis=0), axis=1) / onp.linalg.norm(ex[1:], axis=1))
    tag = mode if mode == "hard" else f"blend {d0:g}-{d1:g}"
    res[tag] = dict(err=float(err), max_jump_of_error=float(jump), work=float(work))
    print(f"[dcs] {tag:12s}: force error {err:.2e}; largest step-to-step jump of the ERROR along the path {jump:.2e} of |F| "
          f"(exact force's own step change {jump_ex:.2e}); work vs direct {work:.3f}", flush=True)
res["meta"] = dict(occupancy=int(cnt[c]), sub_cell_dx=HS / DX, n_path=len(path))
(REPO / "results" / "dense_core_tree_smooth.json").write_text(json.dumps(res, indent=1))
