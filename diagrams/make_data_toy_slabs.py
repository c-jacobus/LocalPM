"""Bulk data for the light-cone candidate searches: the toy PM of make_data_toy.py rerun identically, keeping 16 Lagrangian sheets.

    python diagrams/make_data_toy_slabs.py      (CPU, numpy only, ~2 min; writes only BULK/toy_slabs.npz)

Same illustration PM as make_data_toy.py (128^3 periodic box of 250 h^-1 Mpc, dx 1.953, CAMB cb spectrum, DiffPM cosmology, seed 3,
FFT 2LPT at a = 0.1, 8 BullFrog steps uniform in D with diffpm.bullfrog's coefficients, CIC / FFT Poisson force), but the
trajectories (positions at the 9 step nodes), q, psi_1 and psi_2 are kept for 16 Lagrangian sheets iz = 64 + 8 k (mod 128) instead of
the single mid-plane sheet, so the searches have 16x the area. The iz = 64 sheet must reproduce toy_pm.npz exactly (asserted), and
the evolved field's absolute calibration is printed and asserted (CLAUDE.md READ FIRST). Does not touch bullfrog.json / toy_pm.npz.
"""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
BULK = Path(os.environ.get("DIAG_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/diagrams"))

from diffpm import bullfrog as bf
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
from diffpm.power import PowerSpectrum

cosmo = Cosmology(QUIJOTE_FIDUCIAL)
A_INI, NSTEP = 0.1, 8
S = bf.schedule(cosmo, A_INI, 1.0, NSTEP)
D = S["all_D"]

N, BOX = 128, 250.0
dx = BOX / N
pk = PowerSpectrum.load(str(REPO / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz"))
rng = np.random.default_rng(3)
eps = rng.standard_normal((N, N, N))
kf = 2 * np.pi * np.fft.fftfreq(N, d=dx)
kz = 2 * np.pi * np.fft.rfftfreq(N, d=dx)
KX, KY, KZ = np.meshgrid(kf, kf, kz, indexing="ij")
K2 = KX ** 2 + KY ** 2 + KZ ** 2
K2[0, 0, 0] = 1.0
dk = np.fft.rfftn(eps) * np.sqrt(pk(np.sqrt(K2)) / dx ** 3)
dk[0, 0, 0] = 0.0
Ks = (KX, KY, KZ)
phi1 = -dk / K2
psi1 = np.stack([np.fft.irfftn(-1j * Ki * phi1, s=(N,) * 3) for Ki in Ks])
pij = {(i, j): np.fft.irfftn(-Ks[i] * Ks[j] * phi1, s=(N,) * 3) for i in range(3) for j in range(i, 3)}
src2 = pij[0, 0] * pij[1, 1] + pij[0, 0] * pij[2, 2] + pij[1, 1] * pij[2, 2] - pij[0, 1] ** 2 - pij[0, 2] ** 2 - pij[1, 2] ** 2
phi2 = np.fft.rfftn(src2) / (-K2)
phi2[0, 0, 0] = 0.0
psi2 = np.stack([np.fft.irfftn(1j * Ki * phi2, s=(N,) * 3) for Ki in Ks])
del pij, src2, eps
q = np.stack(np.meshgrid(*(np.arange(N) * dx,) * 3, indexing="ij")).reshape(3, -1)
P1, P2 = psi1.reshape(3, -1), psi2.reshape(3, -1)


def cic(x):
    g = x / dx
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    rho = np.zeros(N ** 3)
    for o in np.ndindex(2, 2, 2):
        w = np.prod([f[a] if o[a] else 1 - f[a] for a in range(3)], axis=0)
        idx = [(i0[a] + o[a]) % N for a in range(3)]
        rho += np.bincount((idx[0] * N + idx[1]) * N + idx[2], w, N ** 3)
    return rho.reshape((N,) * 3)


def accel(x):
    delta = cic(x) - 1.0
    ph = np.fft.rfftn(delta) / (-K2)
    ph[0, 0, 0] = 0.0
    F = np.stack([np.fft.irfftn(-1j * Ki * ph, s=(N,) * 3) for Ki in Ks])
    g = x / dx
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    out = np.zeros_like(x)
    for o in np.ndindex(2, 2, 2):
        w = np.prod([f[a] if o[a] else 1 - f[a] for a in range(3)], axis=0)
        idx = tuple((i0[a] + o[a]) % N for a in range(3))
        out += w * F[(slice(None),) + idx]
    return out


IZ = (N // 2 + 8 * np.arange(16)) % N
iz_all = np.arange(N ** 3) % N
sel = [np.nonzero(iz_all == z)[0] for z in IZ]
a0 = np.array([A_INI])
x = q + D[0] * P1 + cosmo.D2plus(a0)[0] * P2
p = P1 + cosmo.dD2_dD(a0)[0] * P2
traj = [np.stack([x[:, s_] for s_ in sel], axis=1)]
for n in range(NSTEP):
    h = D[n + 1] - D[n]
    x = x + 0.5 * h * p
    p = S["alpha"][n] * p + S["beta"][n] * accel(x % BOX)
    x = x + 0.5 * h * p
    traj.append(np.stack([x[:, s_] for s_ in sel], axis=1))
    print(f"  step {n + 1}/{NSTEP}", flush=True)
traj = np.array(traj, np.float32)                                    # (node, xyz, sheet, particle)
delta = cic(x % BOX) - 1.0
xx = delta - delta.mean()
calib = dict(sigma8_table=float(pk.sigma_R(8.0)), sigma_delta=float(delta.std()),
             skew_delta=float((xx ** 3).mean() / (xx ** 2).mean() ** 1.5), max_delta=float(delta.max()))
print("[toy_slabs calib]", json.dumps(calib))
assert 0.80 < calib["sigma8_table"] < 0.87 and calib["skew_delta"] > 2 and calib["max_delta"] > 50
T = np.load(BULK / "toy_pm.npz")
err = float(np.abs(traj[:, :, 0] - T["traj"]).max())
print(f"[toy_slabs] sheet iz = {IZ[0]} vs toy_pm.npz: max |traj difference| {err:.2e} h^-1 Mpc")
assert err < 1e-3
np.savez_compressed(BULK / "toy_slabs.npz", N=N, dx=dx, iz=IZ, D=D, a=S["all_a"], D_t=T["D_t"], D2_t=T["D2_t"],
                    traj=traj, q=np.stack([q[:, s_] for s_ in sel], axis=1).astype(np.float32),
                    psi1=np.stack([P1[:, s_] for s_ in sel], axis=1).astype(np.float32),
                    psi2=np.stack([P2[:, s_] for s_ in sel], axis=1).astype(np.float32), calib=json.dumps(calib))
print(f"[toy_slabs] saved {BULK / 'toy_slabs.npz'}: {len(IZ)} sheets")
