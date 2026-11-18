"""Data for diagram 2 (where LPT carries the model), reduced from the illustration PM of make_data_toy.py.

    python diagrams/make_data_lpt.py           (after make_data_toy.py; numpy, ~20 s)

Writes diagrams/data/lpt_fig.npz (small): the paths of one collapsing Lagrangian column (2LPT at any D, BullFrog at its nodes),
the particles of a 4 h^-1 Mpc slab around the densest cell at a = 1 for 2LPT and for BullFrog, and r(k) between the two
a = 1 densities.
"""
import os
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
HERE = Path(__file__).resolve().parent
BULK = Path(os.environ.get("DIAG_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/diagrams"))
T = np.load(BULK / "toy_pm.npz")
N, L, dx = int(T["N"]), float(T["box"]), float(T["dx"])
traj, q2, p1, p2 = T["traj"], T["q_slab"], T["psi1_slab"], T["psi2_slab"]

# ---- (a) the column / window that collapses most: smallest final extent per Lagrangian extent (slab index = ix * N + iy)
W = 24
best = None
for ix in range(0, N, 2):
    for j0 in range(W, N - W, 4):
        idx = ix * N + np.arange(j0 - W // 2, j0 + W // 2)
        sp = np.ptp(traj[-1, 1, idx]) / (W * dx)
        if best is None or sp < best[0]:
            best = (sp, ix, j0)
_, ix, j0 = best
idx = ix * N + np.arange(j0 - W // 2, j0 + W // 2, 2)
col = dict(col_q=q2[1, idx], col_p1=p1[1, idx], col_p2=p2[1, idx], col_traj=traj[:, 1, idx])


# ---- (b) the densest region at a = 1
def cic(x):
    g = (x % L) / dx
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    rho = np.zeros(N ** 3)
    for o in np.ndindex(2, 2, 2):
        w = np.prod([f[a] if o[a] else 1 - f[a] for a in range(3)], axis=0)
        ii = [(i0[a] + o[a]) % N for a in range(3)]
        rho += np.bincount((ii[0] * N + ii[1]) * N + ii[2], w, N ** 3)
    return rho.reshape((N,) * 3) - 1.0


xe, xl = T["x_end"].astype(np.float64), T["x_lpt_end"].astype(np.float64)
de, dl = cic(xe), cic(xl)
cen = (np.array(np.unravel_index(np.argmax(de), de.shape)) + 0.5) * dx
half, thick = 20.0, 2.0
zoom = {}
for name, pos in (("lpt", xl), ("nbody", xe)):
    d = (pos - cen[:, None] + 0.5 * L) % L - 0.5 * L
    m = (np.abs(d[2]) < thick) & (np.abs(d[0]) < half) & (np.abs(d[1]) < half)
    zoom[f"zoom_{name}"] = d[:2, m].astype(np.float32)

# ---- (c) r(k), aggregated per bin before the ratio
kf = 2 * np.pi * np.fft.fftfreq(N, d=dx)
kz = 2 * np.pi * np.fft.rfftfreq(N, d=dx)
Km = np.sqrt(sum(a ** 2 for a in np.meshgrid(kf, kf, kz, indexing="ij")))
Fe, Fl = np.fft.rfftn(de), np.fft.rfftn(dl)
kb = np.geomspace(2 * np.pi / L, np.pi / dx, 22)
ib = np.digitize(Km.ravel(), kb)
num = np.bincount(ib, (Fe * np.conj(Fl)).real.ravel(), len(kb) + 1)
pe = np.bincount(ib, (np.abs(Fe) ** 2).ravel(), len(kb) + 1)
pl = np.bincount(ib, (np.abs(Fl) ** 2).ravel(), len(kb) + 1)
cnt = np.bincount(ib, minlength=len(kb) + 1)
ok = cnt[1:-1] > 0
kc = np.sqrt(kb[1:] * kb[:-1])[ok]
r = (num / np.sqrt(pe * pl))[1:-1][ok]
s_split = 1.8 * 4 * dx
print(f"[lpt] column {ix}, rows around {j0}; r(k = 1/s = {1 / s_split:.3f}) = {np.interp(1 / s_split, kc, r):.4f}; "
      f"zoom particles {zoom['zoom_lpt'].shape[1]} / {zoom['zoom_nbody'].shape[1]}")
np.savez_compressed(HERE / "data" / "lpt_fig.npz", dx=dx, D=T["D"], D_t=T["D_t"], D2_t=T["D2_t"], half=half, k=kc, r=r,
                    s_split=s_split, **col, **zoom)
