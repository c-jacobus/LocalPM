"""Data for the boundary diagram's production-resolution version: the zoomed tile corner at the PRODUCTION particle spacing.

    python diagrams/make_data_sheet_fine.py     (numpy, CPU, ~1 min; needs data/sheet_3gpc.npz from make_data_sheet.py)

The 3 h^-1 Gpc sheet of make_data_sheet.py has a 7.8125 h^-1 Mpc lattice, so its 31.25 h^-1 Mpc buffer / ghost shell is 4 cells. The
production lattice is 1000 / 512 = 1.953125 h^-1 Mpc (exactly 4x finer, so the two lattices nest), where the same shells are
B = G = 16 cells. This script builds the zoomed corner at that spacing:
  * large scales: the 3 Gpc sheet's psi_1 / psi_2, cubic-interpolated onto the fine lattice (so the zoom's boundaries are the same
    Lagrangian lines as the main panel's);
  * small scales: an independent Gaussian realisation (CAMB cb spectrum, same cosmology) in a 250 h^-1 Mpc periodic box at the
    production spacing, keeping ONLY the modes the coarse grid cannot hold (any |k_i| > pi / 7.8125). Those modes are uncorrelated
    with the coarse ones, so adding them is exact for psi_1. psi_2 adds the small box's own second order; the 2LPT cross terms
    between the coarse and the fine modes are omitted (an illustration approximation, stated).
FFTs are an illustration tool here (the model's ICs are FFT-free).

Writes diagrams/data/sheet_fine.npz: fine-lattice start index i0 (both axes), psi1 / psi2 (2, n, n), D, D2 at a = 0.1 and 1.
Absolute checks printed and asserted: sigma_8 of the table; the small-scale residual's rms displacement against its linear-theory
value from P(k); the total in-plane rms displacement.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

warnings.filterwarnings("ignore", category=DeprecationWarning)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diffpm.power import PowerSpectrum

SH = np.load(HERE / "data" / "sheet_3gpc.npz")
Nc, dxc = int(SH["N"]), float(SH["dx"])
R = 4                                                 # coarse : fine spacing
dxf = dxc / R                                         # 1.953125 = the production spacing
c0, C3 = 128, 128                                     # the boundary figure's core (coarse lattice lines c0 .. c0 + C3)
zc_f = R * (c0 + C3)                                  # the tile's (+x, +y) corner on the fine lattice
HALF = 56                                             # +-56 fine cells (the zoom shows +-40 plus margin)
i0 = zc_f - HALF
n = 2 * HALF + 1
idx = i0 + np.arange(n)

# large scales: the coarse sheet, cubic-interpolated (periodic) onto the fine lattice
cg = idx / R                                          # fine index -> coarse index
CI, CJ = np.meshgrid(cg, cg, indexing="ij")
interp = lambda f: map_coordinates(f, [CI, CJ], order=3, mode="grid-wrap")
p1c = np.stack([interp(SH["psi1"][a]) for a in range(2)])
p2c = np.stack([interp(SH["psi2"][a]) for a in range(2)])

# small scales: modes beyond the coarse grid's band, in a periodic box at the production spacing
pk = PowerSpectrum.load(str(HERE.parent / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz"))
Nb = 128                                              # 250 h^-1 Mpc box
rng = np.random.default_rng(23)
kf = 2 * np.pi * np.fft.fftfreq(Nb, d=dxf)
kz = 2 * np.pi * np.fft.rfftfreq(Nb, d=dxf)
KX, KY, KZ = np.meshgrid(kf, kf, kz, indexing="ij", sparse=True)
K2 = KX ** 2 + KY ** 2 + KZ ** 2
K2[0, 0, 0] = 1.0
kc = np.pi / dxc                                      # the coarse grid's per-axis Nyquist
hi = (np.abs(KX) > kc) | (np.abs(KY) > kc) | (np.abs(KZ) > kc)
dk = np.fft.rfftn(rng.standard_normal((Nb,) * 3)) * np.sqrt(pk(np.sqrt(K2)) / dxf ** 3) * hi
dk[0, 0, 0] = 0.0
phi1 = -dk / K2
Ks = (KX, KY, KZ)
irf = lambda f: np.fft.irfftn(f, s=(Nb,) * 3)
mid = Nb // 2
p1r3 = [irf(-1j * Ki * phi1) for Ki in Ks]
pii = {(i, j): irf(-Ks[i] * Ks[j] * phi1) for i in range(3) for j in range(i, 3)}
src = pii[0, 0] * pii[1, 1] + pii[0, 0] * pii[2, 2] + pii[1, 1] * pii[2, 2] - pii[0, 1] ** 2 - pii[0, 2] ** 2 - pii[1, 2] ** 2
phi2 = np.fft.rfftn(src) / (-K2)
phi2[0, 0, 0] = 0.0
p2r = np.stack([irf(1j * Ki * phi2)[:, :, mid] for Ki in Ks[:2]])
p1r = np.stack([p1r3[a][:, :, mid] for a in range(2)])
o = (Nb - n) // 2
p1r, p2r = p1r[:, o:o + n, o:o + n], p2r[:, o:o + n, o:o + n]

psi1, psi2 = p1c + p1r, p2c + p2r

# absolute checks: the residual's rms (one component, 3-D box) against linear theory  sigma^2 = (1/3) int P(k) / k^2 d^3k / (2 pi)^3
#   over the same mode set; the total in-plane displacement
rms_res = float(np.sqrt(np.mean(p1r3[0] ** 2)))
kk = np.sqrt(K2)
w = np.where(KZ == 0, 1.0, 2.0) * np.ones_like(kk)    # rfft half-space weights
th = float(np.sqrt((w * hi * pk(kk) / kk ** 2).sum() / (Nb * dxf) ** 3 / 3.0))
rec = dict(sigma8=float(pk.sigma_R(8.0)), rms_psi1_residual_component=rms_res, rms_residual_linear_theory=th,
           rms_psi1_coarse_inplane=float(np.sqrt((p1c ** 2).sum(0).mean())), rms_psi1_total_inplane=float(np.sqrt((psi1 ** 2).sum(0).mean())))
print("[sheet_fine]", json.dumps(rec))
assert 0.80 < rec["sigma8"] < 0.87 and abs(rms_res / th - 1) < 0.1
np.savez_compressed(HERE / "data" / "sheet_fine.npz", i0=i0, n=n, dx=dxf, R=R, psi1=psi1.astype(np.float32),
                    psi2=psi2.astype(np.float32), D=SH["D"], D2=SH["D2"])
print("[sheet_fine] saved diagrams/data/sheet_fine.npz", psi1.shape)
