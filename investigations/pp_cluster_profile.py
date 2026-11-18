"""Stacked density profiles around the Quijote truth's most massive FoF haloes, from the harness's CIC density grids (dx = 1.95), for
the truth and every fid512 model run given: tells whether a run concentrates or puffs the clusters at cell scale (sec 10.9 diagnostic).
Usage: python pp_cluster_profile.py <tag> [<tag> ...]   (tags of delta_model_b24_g8_<tag>_512.npy in the harness fid512 output dir)
Prints mean delta in shells of 1 cell out to 8 cells for haloes above 1e15 and in 3e14-1e15; writes results/pp_cluster_profile_fid512.json.
"""
import json
import sys
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
QDIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
HDIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/fid512")
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
RES, BOX = 512, 1000.0
DX = BOX / RES
R_MAX = 8


def centres(n_lo, n_hi):
    gid = onp.load(CACHE / "fof_group_id_quijote_true_res512_blink0.2.npy")
    cnt = onp.bincount(gid)
    sel_g = onp.nonzero((cnt >= n_lo) & (cnt < n_hi))[0]
    disp = onp.load(QDIR / "disp_z0.0.npy")
    q = onp.arange(RES) * DX
    pos = (onp.stack(onp.meshgrid(q, q, q, indexing="ij"), -1) + disp).reshape(-1, 3)
    del disp
    order = onp.argsort(gid, kind="stable")                      # group members contiguous: one sort, then slices (not a scan per halo)
    start = onp.searchsorted(gid[order], sel_g)
    out = []
    for g, s0 in zip(sel_g, start):
        p = pos[order[s0:s0 + cnt[g]]]
        p = p[0] + (p - p[0] + BOX / 2) % BOX - BOX / 2            # unwrap about the first member
        out.append(onp.mod(p.mean(0), BOX))
    return onp.asarray(out)


def profile(delta, cen):
    """mean delta in shells [r, r + 1) cells, r = 0 .. R_MAX - 1, stacked over centres (periodic)."""
    r = onp.arange(-R_MAX, R_MAX + 1)
    ox, oy, oz = onp.meshgrid(r, r, r, indexing="ij")
    rr = onp.sqrt(ox ** 2 + oy ** 2 + oz ** 2).ravel()
    shell = onp.floor(rr).astype(int)
    ok = shell < R_MAX
    ox, oy, oz, shell = ox.ravel()[ok], oy.ravel()[ok], oz.ravel()[ok], shell[ok]
    acc = onp.zeros(R_MAX); n = onp.bincount(shell, minlength=R_MAX)
    for c in cen:
        i = onp.floor(c / DX).astype(int)
        v = delta[(i[0] + ox) % RES, (i[1] + oy) % RES, (i[2] + oz) % RES]
        acc += onp.bincount(shell, weights=v, minlength=R_MAX)
    return acc / (n * len(cen))


if __name__ == "__main__":
    tags = sys.argv[1:]
    res = {}
    for name, (lo, hi) in [("gt1e15", (1520, 10 ** 9)), ("3e14-1e15", (456, 1520))]:
        cen = centres(lo, hi)
        print(f"{name}: {len(cen)} truth haloes")
        grids = {"truth": onp.load(HDIR / "delta_true_512.npy")}
        for t in tags:
            grids[t] = onp.load(HDIR / f"delta_model_b24_g8_{t}_512.npy")
        res[name] = {k: profile(g, cen).tolist() for k, g in grids.items()}
        print("  shell [cells]: " + " ".join(f"{r:8d}" for r in range(R_MAX)))
        for k, v in res[name].items():
            print(f"  {k:48s} " + " ".join(f"{x:8.2f}" for x in v))
        for k, v in res[name].items():
            if k != "truth":
                print(f"  {k:48s} " + " ".join(f"{x / y:8.3f}" for x, y in zip(v, res[name]['truth'])) + "   (ratio to truth)")
    json.dump(dict(r_max=R_MAX, dx=DX, profiles=res), open(REPO / "results" / "pp_cluster_profile_fid512.json", "w"), indent=1)
