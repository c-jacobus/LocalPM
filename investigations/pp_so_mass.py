"""Spherical-overdensity check of the cluster end (sec 10.9): the mass inside R_200m (from the Quijote FoF mass) around the truth haloes'
centres of mass, in the truth and in every fid512 model position file given, as a particle count. FoF at b = 0.2 is sensitive to
sub-cell structure; this is not. Usage: python pp_so_mass.py <tag>=<positions.npy> ...  (lattice-indexed (512,512,512,3|6) files)
Writes results/pp_so_mass_fid512.json; prints the median M_model(< R_200m) / M_truth(< R_200m) per truth-mass bin.
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pp_cluster_profile import centres, CACHE, QDIR, RES, BOX, DX  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RHO_M = 2.7754e11 * 0.3175
M_P = RHO_M * DX ** 3
BINS = [("1e14-3e14", 152, 456), ("3e14-1e15", 456, 1520), ("gt1e15", 1520, 10 ** 9)]


def r200(n):
    return (3 * n * M_P / (4 * onp.pi * 200 * RHO_M)) ** (1 / 3)


def counts(pos, cen, rad):
    pos = onp.clip(onp.mod(onp.asarray(pos, onp.float32), onp.float32(BOX)), 0, onp.float32(BOX) * onp.float32(1 - 1e-7))
    t = time.time()
    tree = cKDTree(pos, boxsize=BOX)
    out = onp.asarray([tree.query_ball_point(c, r, return_length=True) for c, r in zip(cen, rad)], float)
    print(f"   tree + {len(cen)} balls: {time.time() - t:.0f} s", flush=True)
    return out


if __name__ == "__main__":
    gid = onp.load(CACHE / "fof_group_id_quijote_true_res512_blink0.2.npy")
    cnt = onp.bincount(gid)
    cen, nfof, lab = [], [], []
    for name, lo, hi in BINS:
        c = centres(lo, hi)
        g = onp.nonzero((cnt >= lo) & (cnt < hi))[0]
        cen.append(c); nfof.append(cnt[g]); lab += [name] * len(c)
    cen, nfof, lab = onp.concatenate(cen), onp.concatenate(nfof), onp.asarray(lab)
    rad = r200(nfof)
    print(f"{len(cen)} truth haloes >= 1e14; R_200m {rad.min():.2f}-{rad.max():.2f} Mpc/h", flush=True)
    disp = onp.load(QDIR / "disp_z0.0.npy")
    q = onp.arange(RES) * DX
    pos_t = (onp.stack(onp.meshgrid(q, q, q, indexing="ij"), -1) + disp).reshape(-1, 3)
    del disp
    print("truth", flush=True)
    n_t = counts(pos_t, cen, rad)
    del pos_t
    out = dict(m_p=M_P, bins=BINS, truth=dict(median_so_over_fof=[float(onp.median((n_t / nfof)[lab == b])) for b, _, _ in BINS]), models={})
    print("   truth M_SO(<R_200m) / M_FoF per bin:", out["truth"]["median_so_over_fof"])
    for spec in sys.argv[1:]:
        tag, path = spec.split("=")
        x = onp.load(path, mmap_mode="r")
        print(tag, flush=True)
        n_m = counts(onp.ascontiguousarray(x[..., :3]).reshape(-1, 3), cen, rad)
        del x
        r = n_m / n_t
        rec = {b: dict(n=int((lab == b).sum()), median=float(onp.median(r[lab == b])), mean=float(onp.mean(r[lab == b])),
                       p10=float(onp.percentile(r[lab == b], 10)), p90=float(onp.percentile(r[lab == b], 90))) for b, _, _ in BINS}
        out["models"][tag] = rec
        print("   median M_model(<R_200m) / M_truth(<R_200m): " + "  ".join(f"{b}: {rec[b]['median']:.3f} (mean {rec[b]['mean']:.3f})" for b, _, _ in BINS), flush=True)
        json.dump(out, open(REPO / "results" / "pp_so_mass_fid512.json", "w"), indent=1)
    print("wrote", REPO / "results" / "pp_so_mass_fid512.json")
