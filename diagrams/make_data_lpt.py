"""Data for the light-cone diagram (lightcone_gpc: particle world lines on the light cone), reduced from the illustration PM of make_data_toy.py.

    python diagrams/make_data_lpt.py           (after make_data_toy.py; numpy, ~10 s)

Writes diagrams/data/lpt_fig.npz (small): the paths of one collapsing Lagrangian column (2LPT at any D, BullFrog at its nodes) and
the comoving distance chi(a) of the DiffPM cosmology, for the observer's past light cone.
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL

BULK = Path(os.environ.get("DIAG_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/diagrams"))
T = np.load(BULK / "toy_pm.npz")
N, L, dx = int(T["N"]), float(T["box"]), float(T["dx"])
traj, q2, p1, p2 = T["traj"], T["q_slab"], T["psi1_slab"], T["psi2_slab"]

# the column / window that collapses most: smallest final extent per Lagrangian extent (slab index = ix * N + iy)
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

cosmo = Cosmology(QUIJOTE_FIDUCIAL)
a_t = np.linspace(0.02, 1.0, 500)
chi_t = cosmo.comoving_distance(a_t)                 # h^-1 Mpc
print(f"[lpt] column {ix}, rows around {j0}; chi(a = 0.7) = {np.interp(0.7, a_t, chi_t):.1f} h^-1 Mpc")
np.savez_compressed(HERE / "data" / "lpt_fig.npz", dx=dx, D=T["D"], a=T["a"], D_t=T["D_t"], D2_t=T["D2_t"],
                    col_q=q2[1, idx], col_p1=p1[1, idx], col_p2=p2[1, idx], col_traj=traj[:, 1, idx],
                    a_t=a_t, chi_t=chi_t, D_of_a=cosmo.Dplus(a_t))
