"""Haloes for the cube figure's second zoom (visualizations/Visualizations.ipynb, lightcone_cube), and zoom 2 re-centred on one.

    python visualizations/make_data_lightcone_halos.py      (after make_data_lightcone_hr.py VIS_HR_MODE=nested VIS_BLOCK_HALF=104; one GPU
                                                             or CPU; ~minutes)

Input: the crossing positions of a (208)^3 Lagrangian block of the nested 1024-per-Gpc/h box around the zoom (lightcone_zoom2hr_nested_block.npz,
relative to the old zoom centre CZ = (0, 0, 237.5) h^-1 Mpc from the observer). Steps:
  1. friends-of-friends on the block's particles, linking length b = 0.2 particle spacings (0.195 h^-1 Mpc); haloes of >= N_MIN particles
     (particle mass 8.2e10 h^-1 Msun); centre by shrinking spheres; R_200m from the FoF mass (M = 200 rho_m 4/3 pi R^3).
     Only haloes whose centre lies >= 25 h^-1 Mpc inside the block's Eulerian reach are kept (a halo at the block's edge is cut).
  2. the zoom's new centre: the MOST MASSIVE halo whose centre lies within Z_TOL of zoom 1's top face (z = 250 h^-1 Mpc from the
     observer) and within XY_MAX of the old zoom centre (so the zoom stays deep inside the nested box, >= 190 h^-1 Mpc from its faces);
     zoom 2 = the 25 h^-1 Mpc cube with that halo at the centre of its top face (its top face still flush with zoom 1's).
  3. zoom 2's three outer faces re-sliced at the new centre (visualizations/vis_slicer.py, as make_data_lightcone_hr.py: n_r = 48, 0.4
     h^-1 Mpc slice, 0.05 h^-1 Mpc pixels); the haloes whose R_200m sphere cuts a visible face, for the figure's circles.
Writes lightcone_zoom2hr_nested_maps.npz (the previous one kept as ..._prev) and data/lightcone_zoom2_halos.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "visualizations"))
OUT = REPO / "visualizations" / "data"
BULK = Path(os.environ.get("VIS_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/visualizations"))
TAG = "lightcone_zoom2hr_nested"
N_MIN = int(os.environ.get("VIS_HALO_NMIN", 20))
Z_TOL, XY_MAX = float(os.environ.get("VIS_HALO_ZTOL", 0.3)), float(os.environ.get("VIS_HALO_XYMAX", 60.0))
H2, NO, NR, T = 12.5, 500, 48, 0.4
TOP = 250.0                                                   # zoom 1's top face, observer-relative z
RHO_M = 2.775e11 * 0.3175                                     # h^2 Msun / Mpc^3 = (h^-1 Msun) / (h^-1 Mpc)^3

B = np.load(BULK / f"{TAG}_block.npz")
X = B["X"].astype(np.float64)                                 # (n, n, n, 3), relative to CZ
CZ, DX = np.asarray(B["centre"], np.float64), float(B["dx"])
M_P = RHO_M * DX ** 3
n = X.shape[0]
pos = X.reshape(-1, 3)
t0 = time.time()

# ---- 1. friends-of-friends -----------------------------------------------------------------------------------------------
tree = cKDTree(pos)
pairs = tree.query_pairs(0.2 * DX, output_type="ndarray")
g = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(len(pos), len(pos)))
ncomp, lab = connected_components(g, directed=False)
cnt = np.bincount(lab)
big = np.nonzero(cnt >= N_MIN)[0]
print(f"[halos] FoF b = 0.2 on {len(pos)} particles: {len(pairs)} pairs, {len(big)} groups of >= {N_MIN}; {time.time() - t0:.0f} s", flush=True)
# the block's reliable Eulerian reach: its Lagrangian half-width less 25 h^-1 Mpc
q_half = n / 2 * DX
reach = q_half - 25.0
order = np.argsort(lab)
starts = np.r_[0, np.cumsum(np.bincount(lab, minlength=ncomp))]
halos = []
for gi in big:
    p = pos[order[starts[gi]:starts[gi + 1]]]
    c = p.mean(0)
    r = np.sqrt(((p - c) ** 2).sum(1)).max()
    while True:                                               # shrinking spheres
        m = np.sqrt(((p - c) ** 2).sum(1)) < r
        if m.sum() < max(10, N_MIN // 2):
            break
        c = p[m].mean(0)
        r *= 0.85
    if np.any(np.abs(c) > reach):
        continue
    M = len(p) * M_P
    halos.append(dict(c=(c + CZ).tolist(), M=float(M), N=int(len(p)), R200=float((3 * M / (4 * np.pi * 200 * RHO_M)) ** (1 / 3))))
halos.sort(key=lambda h: -h["M"])
print(f"[halos] {len(halos)} haloes inside the reach (|d| < {reach:.0f} h^-1 Mpc of the block centre); most massive "
      f"{halos[0]['M']:.3e} h^-1 Msun", flush=True)

# ---- 2. the new zoom centre ----------------------------------------------------------------------------------------------
cand = [h for h in halos if abs(h["c"][2] - TOP) < Z_TOL and abs(h["c"][0] - CZ[0]) < XY_MAX and abs(h["c"][1] - CZ[1]) < XY_MAX]
assert cand, "no halo on zoom 1's top face near the zoom"
hc = cand[0]
C2 = np.array([hc["c"][0], hc["c"][1], TOP - H2])
print(f"[halos] {len(cand)} candidates on the top face; chosen M = {hc['M']:.3e} h^-1 Msun (N {hc['N']}), R_200m {hc['R200']:.3f} h^-1 Mpc, "
      f"at {np.round(hc['c'], 3).tolist()} -> zoom 2 centre {np.round(C2, 3).tolist()}", flush=True)

# ---- 3. zoom 2 re-sliced at the new centre ---------------------------------------------------------------------------------
import jax
import jax.numpy as jnp
from vis_slicer import make_slicer

SURF = [("xo", 0, H2, (2, -H2, H2), (1, -H2, H2), (NO, NO)),
        ("yo", 1, -H2, (2, -H2, H2), (0, -H2, H2), (NO, NO)),
        ("zo", 2, H2, (1, -H2, H2), (0, -H2, H2), (NO, NO))]
S = make_slicer(SURF, n - 4, 2, NR, T)                         # the block as a "tile": core n - 4, 2 neighbours each side
Xs = jnp.asarray((X - (C2 - CZ)).astype(np.float32))           # slicing frame: relative to the new centre
MAPS = tuple(jnp.zeros(s_[5], jnp.float32) for s_ in SURF)
t0 = time.time()
MAPS, ncell = S.slice_all(Xs, MAPS)
maps = {}
for (name, ax, val, (va, v0, v1), (ua, u0, u1), (nv, nu)), mp in zip(SURF, MAPS):
    maps[name] = np.asarray(mp, np.float64) * DX ** 3 / ((v1 - v0) / nv * (u1 - u0) / nu)
print(f"[halos] zoom 2 re-sliced: {ncell} cells, {time.time() - t0:.0f} s; face means "
      f"{[round(float(v.mean()), 3) for v in maps.values()]}", flush=True)
allp = np.concatenate([v.ravel() for v in maps.values()]) - 1.0
lc = allp - allp.mean()
skew = float((lc ** 3).mean() / (lc ** 2).mean() ** 1.5)
assert skew > 5, "the zoom's slices are not non-linear"
# the haloes whose R_200m sphere cuts a visible face (+x, -y, +z of the zoom), with the face: for the circles
vis = []
for h in halos:
    d = np.array(h["c"]) - C2
    for ax, sgn, name in ((0, 1, "xo"), (1, -1, "yo"), (2, 1, "zo")):
        o = [a for a in range(3) if a != ax]
        if abs(d[ax] - sgn * H2) < h["R200"] and all(abs(d[a]) < H2 for a in o):
            vis.append(dict(h, face=name, centre_of_zoom=False))
for v in vis:
    v["centre_of_zoom"] = v["c"] == hc["c"]
pre = BULK / f"{TAG}_maps.npz"
if pre.exists():
    os.replace(pre, BULK / f"{TAG}_maps_prev.npz")
np.savez(pre, **{k: v.astype(np.float32) for k, v in maps.items()}, H=H2, T=T, dx=DX, centre=C2,
         surf=json.dumps([(s_[0], s_[1], s_[2], s_[3], s_[4]) for s_ in SURF]))
info = dict(chosen=hc, zoom2_centre=C2.tolist(), n_min=N_MIN, b=0.2, particle_mass=M_P, z_tol=Z_TOL, xy_max=XY_MAX, skew_slices=skew,
            n_halos_block=len(halos), on_faces=vis, top10=halos[:10])
(OUT / "lightcone_zoom2_halos.json").write_text(json.dumps(info, indent=1))
print(f"[halos] {len(vis)} haloes cut the visible faces (>= {N_MIN * M_P:.2e} h^-1 Msun); wrote {pre} and data/lightcone_zoom2_halos.json",
      flush=True)
