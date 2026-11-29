"""Data for the light-cone diagram (lightcone: world lines in 3-D over a small volume), reduced from the illustration PM of make_data_toy.py.

    python diagrams/make_data_lc3d.py          (after make_data_toy.py and make_data_lpt.py; numpy, seconds)

A 21 x 21 block of the toy's Lagrangian sheet (every 2nd lattice point: 11 x 11 particles, ~40 h^-1 Mpc across) centred on the
column that collapses most (the one the earlier light-cone version used). For each particle: its Lagrangian position, psi_1 /
psi_2 (in-plane), and its BullFrog positions at the 9 step nodes (a = 0.1 ... 1). The 1LPT (Zel'dovich) path q + D psi_1 and
the 2LPT path q + D psi_1 + D2 psi_2 are evaluated in the figure from these.

Writes diagrams/data/lc3d.npz (small).
"""
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BULK = Path(os.environ.get("DIAG_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/diagrams"))
T = np.load(BULK / "toy_pm.npz")
N, dx = int(T["N"]), float(T["dx"])
traj, q2, p1, p2 = T["traj"], T["q_slab"], T["psi1_slab"], T["psi2_slab"]

# the collapsing column (same search as make_data_lpt.py)
W = 24
best = None
for ix in range(0, N, 2):
    for j0 in range(W, N - W, 4):
        idx = ix * N + np.arange(j0 - W // 2, j0 + W // 2)
        sp = np.ptp(traj[-1, 1, idx]) / (W * dx)
        if best is None or sp < best[0]:
            best = (sp, ix, j0)
_, ic, jc = best
# the particle that ends deepest in the halo: the one whose final position is closest to the column's final mean
cand = [(i, j) for i in range(ic - 4, ic + 5) for j in range(jc - 4, jc + 5)]
fin = np.array([traj[-1, :2, i * N + j] for i, j in cand])
centre = np.median(fin, axis=0)
i0, j0_ = cand[int(np.argmin(np.hypot(*(fin - centre).T)))]
I = np.arange(i0 - 10, i0 + 11, 2) % N
J = np.arange(j0_ - 10, j0_ + 11, 2) % N
k = (I[:, None] * N + J[None, :]).ravel()
k0 = i0 * N + j0_
qo = q2[:2, k0]
np.savez_compressed(HERE / "data" / "lc3d.npz", D=T["D"], a=T["a"], D_t=T["D_t"], D2_t=T["D2_t"], q=q2[:2, k] - qo[:, None],
                    p1=p1[:2, k], p2=p2[:2, k], traj=traj[:, :2, k] - qo[None, :, None], origin=int(np.nonzero(k == k0)[0][0]))
print(f"[lc3d] origin particle (i, j) = ({i0}, {j0_}); {len(k)} world lines; final spread of the origin's neighbours:"
      f" {np.ptp(traj[-1, 0, k]):.1f} x {np.ptp(traj[-1, 1, k]):.1f} h^-1 Mpc")
