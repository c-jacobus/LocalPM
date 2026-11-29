"""Data for the boundary diagram (the mosaic at production proportions): a 2LPT displacement sheet over a 3 h^-1 Gpc box.

    python diagrams/make_data_sheet.py          (numpy, CPU, ~2 min, ~10 GB RAM)

384^3 lattice of 3000 h^-1 Mpc (spacing 7.8125 h^-1 Mpc, so a 1 h^-1 Gpc core is 128 cells and a 31.25 h^-1 Mpc buffer / ghost
shell is 4 cells -- the production C = 512, B = G = 16 at dx = 1.95 in physical units), CAMB cb spectrum of the DiffPM cosmology,
FFT 2LPT. Only the mid-plane sheet is kept: (psi_1, psi_2) x / y components, plus D and D2 at a = 0.1 and 1. FFTs here are an
illustration tool (the model's ICs are FFT-free).

Writes diagrams/data/sheet_3gpc.npz (small). Absolute check: sigma_8 of the table and the rms displacement are printed.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
from diffpm.power import PowerSpectrum

N, L = 384, 3000.0
dx = L / N
cosmo = Cosmology(QUIJOTE_FIDUCIAL)
pk = PowerSpectrum.load(str(HERE.parent / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz"))
rng = np.random.default_rng(11)
kf = 2 * np.pi * np.fft.fftfreq(N, d=dx)
kz = 2 * np.pi * np.fft.rfftfreq(N, d=dx)
KX, KY, KZ = np.meshgrid(kf, kf, kz, indexing="ij", sparse=True)
K2 = KX ** 2 + KY ** 2 + KZ ** 2
K2[0, 0, 0] = 1.0
dk = np.fft.rfftn(rng.standard_normal((N, N, N))) * np.sqrt(pk(np.sqrt(K2)) / dx ** 3)
dk[0, 0, 0] = 0.0
phi1 = -dk / K2
del dk
Ks = (KX, KY, KZ)
ax_ = (0, 1, 2)
irf = lambda f: np.fft.irfftn(f, s=(N,) * 3, axes=ax_)
mid = N // 2
psi1 = np.stack([irf(-1j * Ki * phi1)[:, :, mid] for Ki in Ks[:2]])
pii = {}
for i in range(3):
    for j in range(i, 3):
        pii[i, j] = irf(-Ks[i] * Ks[j] * phi1)
src = pii[0, 0] * pii[1, 1] + pii[0, 0] * pii[2, 2] + pii[1, 1] * pii[2, 2] - pii[0, 1] ** 2 - pii[0, 2] ** 2 - pii[1, 2] ** 2
del pii
phi2 = np.fft.rfftn(src) / (-K2)
phi2[0, 0, 0] = 0.0
psi2 = np.stack([irf(1j * Ki * phi2)[:, :, mid] for Ki in Ks[:2]])
a01, a1 = np.array([0.1]), np.array([1.0])
rec = dict(sigma8=float(pk.sigma_R(8.0)), rms_psi1_inplane=float(np.sqrt((psi1 ** 2).sum(0).mean())),
           rms_psi2_inplane=float(np.sqrt((psi2 ** 2).sum(0).mean())))
print("[sheet]", json.dumps(rec))
assert 0.80 < rec["sigma8"] < 0.87 and 5.0 < rec["rms_psi1_inplane"] < 15.0
np.savez_compressed(HERE / "data" / "sheet_3gpc.npz", N=N, L=L, dx=dx, psi1=psi1.astype(np.float32), psi2=psi2.astype(np.float32),
                    D=np.array([cosmo.Dplus(a01)[0], 1.0]), D2=np.array([cosmo.D2plus(a01)[0], cosmo.D2plus(a1)[0]]))
