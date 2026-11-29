"""Data for the U-Net diagram: the multilevel Gaussian-sum potential actually evaluated on a CIC density, level by level.

    python diagrams/make_data_unet.py          (after make_data_toy.py; numpy / scipy, CPU, ~1 min)

Source: the illustration PM's a = 1 particles (make_data_toy.py, 128^3 in 250 h^-1 Mpc: dx = 1.953 = the production h), CIC
deposit -> delta on the h mesh. The production kernel (data/force_levels.json, from the engine) is applied as in
lc_convf / make_open_multilevel, with the first four levels only:
    h   : the five narrow short-range Gaussians on delta_h
    2h  : the two widest short-range Gaussians on R2 delta_h
    4h  : the long-range tail Gaussians of that level on R4 (G_A delta_h)   (G_A the anti-alias Gaussian, sigma_A = 2h)
    8h  : the tail Gaussians of that level on R2 delta_4h
    up  : phi_4h += P2 phi_8h;  phi_h = conv_h + P2 phi_2h + P4 phi_4h
Each Gaussian is a real-space separable convolution on its level's cells (scipy.ndimage.gaussian_filter, periodic). Picture-only
simplifications, stated: restriction = 2x2x2 block mean and prolongation = cubic spline (production: quintic Lagrange pair);
the coarser levels (16h ... 128h, the smoothest part) and B_k (no tile boundary in a periodic box) are omitted.

Also the same network on an OPEN sub-volume (the central 96^3 cells: what a production tile evaluates -- its own deposit, zero outside,
constant-padded convolutions, clamped prolongation), whose potential is the window's own and falls off toward its faces: po_*.
Writes diagrams/data/unet_fields.npz: mid-plane slices of delta at h / 2h / 4h / 8h and of the potential assembled at each level,
and sheet_h: the phase-sheet density (visualizations/phase_sheet.py) of the mid-plane Lagrangian sheet at a = 1, 512^2, for the
h level's picture (rendering only).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

HERE = Path(__file__).resolve().parent
BULK = Path(os.environ.get("DIAG_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/diagrams"))
T = np.load(BULK / "toy_pm.npz")
N, Lb, dx = int(T["N"]), float(T["box"]), float(T["dx"])
FL = json.loads((HERE / "data" / "force_levels.json").read_text())
h = FL["dx"]
assert abs(h - dx) < 1e-6, (h, dx)


def cic(x):
    g = (x % Lb) / dx
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    rho = np.zeros(N ** 3)
    for o in np.ndindex(2, 2, 2):
        w = np.prod([f[a] if o[a] else 1 - f[a] for a in range(3)], axis=0)
        ii = [(i0[a] + o[a]) % N for a in range(3)]
        rho += np.bincount((ii[0] * N + ii[1]) * N + ii[2], w, N ** 3)
    return rho.reshape((N,) * 3) - 1.0


R2 = lambda f: f.reshape(f.shape[0] // 2, 2, f.shape[1] // 2, 2, f.shape[2] // 2, 2).mean((1, 3, 5))
P = lambda f, n: zoom(f, n, order=3, mode="grid-wrap")


def conv(f, terms, cell):
    return sum(w * gaussian_filter(f, s / cell, mode="wrap", truncate=4.0) for s, w in terms)


short = list(zip(FL["short"]["sigmas"], FL["short"]["coeffs"]))
t_h = [(s, c) for s, c in short if s / h < 5.0]
t_2h = [(s, c) for s, c in short if s / h >= 5.0]
tl = np.concatenate([np.full(n, 2 + i) for i, n in enumerate(FL["tail_levels"]["per_level"])])
tail = list(zip(FL["tail"]["sigmas"], FL["tail"]["weights"], tl))
t_4h = [(s, w) for s, w, L in tail if L == 2]
t_8h = [(s, w) for s, w, L in tail if L == 3]

d_h = cic(T["x_end"].astype(np.float64))
d_2h = R2(d_h)
d_4h = R2(R2(gaussian_filter(d_h, FL["sigma_aa"] / h, mode="wrap")))
d_8h = R2(d_4h)
p_8h = -conv(d_8h, t_8h, 8 * h)
p_4h = -conv(d_4h, t_4h, 4 * h) + P(p_8h, 2)
p_2h = -conv(d_2h, t_2h, 2 * h)
p_h = -conv(d_h, t_h, h) + P(p_2h, 2) + P(p_4h, 4)
sl = lambda f, thick=1: f[:, :, f.shape[2] // 2 - thick // 2: f.shape[2] // 2 + (thick + 1) // 2].mean(-1)
# the SAME network on an OPEN (aperiodic) sub-volume -- what a production tile evaluates: the central WIN^3 cells of the box (core +
# buffer), its own deposit only, ZERO outside (every convolution with constant zero padding, prolongation clamped at the faces), so
# the potential is the window's own and falls off toward its faces; the long range from outside (B_k) is not drawn
WIN0, WIN = 16, 96                                     # h cells: the window [16, 112)^3 of the 128^3 box (divides by 8: 12 cells at 8h)
conv_o = lambda f, terms, cell: sum(w * gaussian_filter(f, s / cell, mode="constant", cval=0.0, truncate=4.0) for s, w in terms)
P_o = lambda f, n: zoom(f, n, order=3, mode="nearest", grid_mode=True)
w_h = d_h[WIN0:WIN0 + WIN, WIN0:WIN0 + WIN, WIN0:WIN0 + WIN]
w_2h = R2(w_h)
w_4h = R2(R2(gaussian_filter(w_h, FL["sigma_aa"] / h, mode="constant", cval=0.0)))
w_8h = R2(w_4h)
q_8h = -conv_o(w_8h, t_8h, 8 * h)
q_4h = -conv_o(w_4h, t_4h, 4 * h) + P_o(q_8h, 2)
q_2h = -conv_o(w_2h, t_2h, 2 * h)
q_h = -conv_o(w_h, t_h, h) + P_o(q_2h, 2) + P_o(q_4h, 4)
assert w_h.shape[2] // 2 + WIN0 == N // 2               # the window's mid-plane is the box's mid-plane slice
# the h level's picture: the PHASE-SHEET density (visualizations/phase_sheet.py) of the mid-plane Lagrangian sheet (iz = N/2, the
# toy PM's stored sheet, traj[-1] = a = 1) at 4x the mesh (512^2 pixels, 10 x 10 sub-particles per lattice cell: below a pixel even in
# 2-3x stretched voids); the sheet is periodic: padded by PADS cells from the far sides (positions shifted by the box) so the box
# edges are filled exactly. Rendering only -- the U-Net itself runs on the CIC deposit above.
sys.path.insert(0, str(HERE.parent / "visualizations"))
from phase_sheet import sheet_density
NPIX, NR, PADS = 4 * N, 10, 6
Xs = np.moveaxis(T["traj"][-1][:2].astype(np.float64).reshape(2, N, N), 0, -1)        # (ix, iy, 2), lattice order of the slab
ie = np.arange(-PADS, N + PADS)
Xe = Xs[np.ix_(ie % N, ie % N)] + Lb * np.stack(np.meshgrid(ie // N, ie // N, indexing="ij"), -1)
sheet_h = sheet_density(Xe, np.ones(Xe.shape[:2], bool), (0.0, Lb, 0.0, Lb), (NPIX, NPIX), n_r=NR, dx=dx)
print("[unet] phase sheet: mean rho %.4f (1 = mass conserved), max %.0f, frac rho > 10: %.3f" % (sheet_h.mean(), sheet_h.max(),
      (sheet_h > 10).mean()))
assert abs(sheet_h.mean() - 1.0) < 0.02 and sheet_h.max() > 50, "phase-sheet density not a z = 0 sheet / mass not conserved"
out = dict(h=h, sheet_h=sheet_h, d_h=sl(d_h, 2), d_2h=sl(d_2h), d_4h=sl(d_4h), d_8h=sl(d_8h), p_h=sl(p_h), p_2h=sl(p_2h), p_4h=sl(p_4h), p_8h=sl(p_8h))
out.update(win0=WIN0, win=WIN, n=N, po_h=sl(q_h), po_2h=sl(q_2h), po_4h=sl(q_4h), po_8h=sl(q_8h))   # open-window potentials (window cells)
edge_drop = float(np.abs(out["po_h"][[0, -1], :]).mean() / np.abs(out["po_h"]).mean())
print(f"[unet] open window {WIN}^3 at offset {WIN0}: |phi| at its faces / mean |phi| = {edge_drop:.2f} (open boundary: < 1)")
print("[unet] std delta_h %.2f, skew %.1f; potential std per level" % (d_h.std(), ((d_h - d_h.mean()) ** 3).mean() / d_h.std() ** 3),
      {k: float(np.std(v)) for k, v in out.items() if k.startswith("p_")})
np.savez_compressed(HERE / "data" / "unet_fields.npz", **{k: np.asarray(v, np.float32) for k, v in out.items()})
