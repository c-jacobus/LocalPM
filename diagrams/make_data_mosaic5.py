"""Data for the light-cone mosaic panel of the boundary figure: a 2LPT displacement sheet over a 5 h^-1 Gpc box, the step schedule and
the light-cone distance table.

    python diagrams/make_data_mosaic5.py        (numpy, CPU, ~1 min, ~6 GB RAM)

320^3 lattice of 5000 h^-1 Mpc (spacing 15.625 h^-1 Mpc: a 1 h^-1 Gpc tile is 64 cells, so the 5 x 5 mosaic's tile boundaries are
lattice lines 0, 64, ..., 320), CAMB cb spectrum of the DiffPM cosmology, FFT 2LPT (an illustration tool; the model's ICs are
FFT-free). Only the mid-plane sheet is kept: (psi_1, psi_2) x / y components. Plus the production schedule (8 BullFrog steps uniform in
D from 2LPT at a = 0.1: diffpm.bullfrog.schedule) and chi(a), D(a), D2(a) tables of the DiffPM cosmology, for the observer's past
light cone. Per tile, the number of BullFrog steps the chunk-wise stop takes (LH_LC_STOP, hyppm/lightcone/lightcone_hmc_mosaic.py:
step k runs while k <= k_geo = #{k : chi(a_k) >= d_min - margin} - 1 AND some particle has not crossed; the tile's nearest particle,
at d_min, crosses in the bracket where chi passes d_min, so steps = #{k < 8 : chi(a_k) >= d_min}, d_min the tile's nearest distance to
the observer).

Writes diagrams/data/mosaic5.npz (small). Absolute check: sigma_8 of the table and the rms in-plane displacement are printed and
asserted (CLAUDE.md READ FIRST).
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diffpm import bullfrog as bf
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
from diffpm.power import PowerSpectrum

N, L = 320, 5000.0
dx = L / N
NT, TILE, MARGIN, A_INI, NSTEP = 5, 1000.0, 80.0, 0.1, 8
cosmo = Cosmology(QUIJOTE_FIDUCIAL)
pk = PowerSpectrum.load(str(HERE.parent / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz"))
rng = np.random.default_rng(5)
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
irf = lambda f: np.fft.irfftn(f, s=(N,) * 3, axes=(0, 1, 2))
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

S = bf.schedule(cosmo, A_INI, 1.0, NSTEP)
a_n = np.asarray(S["all_a"], float)
chi_n = cosmo.comoving_distance(a_n)
I, J = np.meshgrid(np.arange(NT), np.arange(NT), indexing="ij")
dmin = np.hypot(I, J) * TILE                          # observer at the mosaic's corner (0, 0)
# step k (bracket D_k .. D_k+1, k = 0 .. 7) runs while some particle of the tile has not crossed and k <= k_geo (the margin cap):
# the tile's nearest particle crosses in the bracket where chi passes d_min, so it takes #{k < 8 : chi(a_k) >= d_min} steps
steps = (chi_n[None, None, :NSTEP] >= dmin[..., None]).sum(-1)
a_t = np.linspace(A_INI, 1.0, 400)
# light-travel (lookback) distance d_lt = c (t_0 - t) = (c / H_0) int_a^1 da' / (a' E(a')), tabulated against the comoving distance chi
# = (c / H_0) int_a^1 da' / (a'^2 E(a')), from a = 0.03 (past the mosaic's far corner, chi 7.07 h^-1 Gpc) to 1; both h^-1 Mpc.
a_x = np.geomspace(0.03, 1.0, 4000)
E_x = np.asarray(cosmo.E(a_x), float)
CH0 = 2997.92458
cum = lambda f: np.concatenate([np.cumsum((0.5 * (f[1:] + f[:-1]) * np.diff(a_x))[::-1])[::-1], [0.0]])   # int_a^1, trapezoid
chi_x = CH0 * cum(1.0 / (a_x ** 2 * E_x))
dlt_x = CH0 * cum(1.0 / (a_x * E_x))
assert abs(np.interp(0.1, a_x, chi_x) / cosmo.comoving_distance(np.array([0.1]))[0] - 1) < 1e-3   # our chi = the cosmology's
rec = dict(sigma8=float(pk.sigma_R(8.0)), rms_psi1_inplane=float(np.sqrt((psi1 ** 2).sum(0).mean())),
           rms_psi2_inplane=float(np.sqrt((psi2 ** 2).sum(0).mean())), chi_a_ini=float(chi_n[0]),
           steps=steps.tolist())
print("[mosaic5]", json.dumps(rec))
assert 0.80 < rec["sigma8"] < 0.87 and 5.0 < rec["rms_psi1_inplane"] < 15.0
assert steps[0, 0] == NSTEP and steps.min() >= 1
np.savez_compressed(HERE / "data" / "mosaic5.npz", N=N, L=L, dx=dx, NT=NT, TILE=TILE, psi1=psi1.astype(np.float32),
                    psi2=psi2.astype(np.float32), a_n=a_n, chi_n=chi_n, steps=steps, a_t=a_t, chi_t=cosmo.comoving_distance(a_t),
                    D_t=cosmo.Dplus(a_t), D2_t=cosmo.D2plus(a_t), a_x=a_x, chi_x=chi_x, dlt_x=dlt_x, calib=json.dumps(rec))
print(f"[mosaic5] saved {HERE / 'data' / 'mosaic5.npz'}")
