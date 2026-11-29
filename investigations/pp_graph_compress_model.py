"""How compressible is the P3M pair graph in dense regions? (2026-11-21, user: "consider if we can improve further on the performance of P3M
or TreePM by being strategic about how the connectivity matrixes of the particle pairs are defined so dense information does not have to
flow redundantly ... prune redundancies for speed at scale"; DIFFPM_DESIGN.md section 16.6).

Cost model on a real evolved state (hires_pair_profile.py positions): for a sample of the densest r_cut cells (which carry ~90-96% of the
pair work), the cell's 3 x 3 x 3 neighbourhood is binned into sub-cells of side h = r_cut / K. For every (target sub-cell A in the centre
cell, source sub-cell B) pair whose boxes come within r_cut:
  * direct (today):   n_A n_B pair evaluations;
  * compressed:       if B is WELL SEPARATED from A (centre distance D > sqrt(3) h / theta) the n_B sources act through ONE multipole
                      expansion of order p on each target particle (cost ~ c_p pair-equivalents, c_p = 1 / 4 / 10 for p = 0 / 1 / 2), else
                      n_A n_B direct.
Reports the work ratio compressed / direct per theta and K. Ignores the tree's build cost and the M2L / L2L reuse an FMM adds on top
(both make it cheaper still), and the smoothing a differentiable version needs (sec 16.6).
    python pp_graph_compress_model.py a1_np32   -> results/pp_graph_compress_model.json
"""
import json
import sys
from pathlib import Path

import numpy as onp

name = sys.argv[1] if len(sys.argv) > 1 else "a1_np32"
dx = 0.1953125
rc = 2 * dx
x = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/hires_box/x_{name}.npy").astype(onp.float64)
x = x - (x.min(0) - 1e-3)
nc = int(onp.ceil(x.max() / rc)) + 1
ci = (x / rc).astype(onp.int64)
flat = (ci[:, 0] * nc + ci[:, 1]) * nc + ci[:, 2]
cnt = onp.bincount(flat, minlength=nc ** 3)
order = onp.argsort(flat, kind="stable")
fs = flat[order]
starts = onp.searchsorted(fs, onp.arange(nc ** 3 + 1))
occ = cnt[cnt > 0]
top = onp.argsort(cnt)[::-1][:int(onp.sum(cnt >= onp.percentile(occ, 99)))]
rng = onp.random.default_rng(0)
sample = rng.choice(top, size=min(40, len(top)), replace=False)
res = {}
for K in (4, 8, 16):
    h = rc / K
    g = 3 * K
    # sub-cell centre offsets (in h) of the block, target sub-cells = the centre cell's K^3
    idx = onp.arange(g)
    tgt = onp.stack(onp.meshgrid(*[onp.arange(K, 2 * K)] * 3, indexing="ij"), -1).reshape(-1, 3)
    src = onp.stack(onp.meshgrid(idx, idx, idx, indexing="ij"), -1).reshape(-1, 3)
    dd = tgt[:, None, :] - src[None, :, :]                                   # (K^3, g^3, 3) in sub-cells
    gap = onp.maximum(onp.abs(dd) - 1, 0) * h
    inrange = (gap ** 2).sum(-1) < rc * rc
    D = onp.sqrt((dd.astype(float) ** 2).sum(-1)) * h
    for theta in (0.3, 0.5, 0.7):
        far = inrange & (D > onp.sqrt(3) * h / theta)
        near = inrange & ~far
        tot_dir = tot_c = {0: 0.0, 1: 0.0, 2: 0.0}
        tot_dir = 0.0
        tot_c = {0: 0.0, 1: 0.0, 2: 0.0}
        for c in sample:
            cz = c % nc; cy = (c // nc) % nc; cx = c // (nc * nc)
            pts = []
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    for e in (-1, 0, 1):
                        q = ((cx + a) * nc + (cy + b)) * nc + (cz + e)
                        if 0 <= q < nc ** 3:
                            pts.append(x[order[starts[q]:starts[q + 1]]])
            P = onp.concatenate(pts)
            sub = onp.floor((P - (onp.array([cx, cy, cz]) - 1) * rc) / h).astype(int).clip(0, g - 1)
            nsub = onp.zeros((g, g, g)); onp.add.at(nsub, (sub[:, 0], sub[:, 1], sub[:, 2]), 1)
            nt = nsub[tgt[:, 0], tgt[:, 1], tgt[:, 2]]                      # (K^3,)
            ns = nsub.reshape(-1)                                            # (g^3,)
            tot_dir += float((nt[:, None] * ns[None, :] * inrange).sum())
            dir_near = float((nt[:, None] * ns[None, :] * near).sum())
            n_far = float((nt[:, None] * (ns[None, :] > 0) * far).sum())     # (target particle, non-empty far sub-cell) interactions
            for p, cp in ((0, 1.0), (1, 4.0), (2, 10.0)):
                tot_c[p] += dir_near + cp * n_far
            # group-group (FMM-like): one M2L per far pair of NON-EMPTY sub-cells (50 pair-eq at p = 2), + L2P per target particle and
            # P2M per source particle (10 each): the far information flows once per group pair instead of once per target particle
            n_m2l = float(((nt[:, None] > 0) * (ns[None, :] > 0) * far).sum())
            tot_c["m2l"] = tot_c.get("m2l", 0.0) + dir_near + 50.0 * n_m2l + 10.0 * float(nt.sum()) + 10.0 * float(ns.sum())
        r = {f"p{p}" if isinstance(p, int) else p: tot_c[p] / tot_dir for p in tot_c}
        res[f"K{K}_theta{theta}"] = r
        print(f"[graph] {name} K {K} (h = {h * 1000:.0f} kpc/h) theta {theta}: compressed / direct work  p0 {r['p0']:.3f}  p1 {r['p1']:.3f}  "
              f"p2 {r['p2']:.3f}  group-group(p2) {r['m2l']:.3f}", flush=True)
res["meta"] = dict(name=name, n_sample=int(len(sample)), occ_sample_mean=float(cnt[sample].mean()))
p = Path(__file__).resolve().parents[1] / "results" / "pp_graph_compress_model.json"
rec = json.loads(p.read_text()) if p.exists() else {}
rec[name] = res
p.write_text(json.dumps(rec, indent=1))
