"""Data for diagrams 2-4: BullFrog coefficients, a single-particle step demo, and particle trajectories from a small BullFrog PM.

    python diagrams/make_data_toy.py           (CPU, numpy only, ~1 min)

The trajectories come from an ILLUSTRATION PM, not the production force: a 128^3 periodic box of 250 Mpc/h (dx 1.953, the production
spacing), CAMB cb spectrum and the DiffPM cosmology, FFT 2LPT at a = 0.1, then 8 BullFrog steps uniform in D with diffpm.bullfrog's
coefficients and a CIC / FFT Poisson force. It is used only for pictures of particle paths and of a tile's particle roles, where the
force solver does not show. Absolute calibration is printed and asserted (CLAUDE.md READ FIRST).

Writes diagrams/data/bullfrog.json and the bulk particle file BULK/toy_pm.npz (scratch, ~50 MB:
/pscratch/sd/c/cjacobus/hyppm_runs/diagrams; DIAG_BULK overrides). make_data_lpt.py / make_data_bc.py reduce it to small files in data/.
"""
import json
import sys
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = REPO / "diagrams" / "data"
OUT.mkdir(parents=True, exist_ok=True)
import os
BULK = Path(os.environ.get("DIAG_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/diagrams"))
BULK.mkdir(parents=True, exist_ok=True)

from diffpm import bullfrog as bf
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
from diffpm.power import PowerSpectrum

cosmo = Cosmology(QUIJOTE_FIDUCIAL)
A_INI, NSTEP = 0.1, 8
S = bf.schedule(cosmo, A_INI, 1.0, NSTEP)

# ---------------------------------------------------------------- BullFrog coefficients and the leapfrog in D it replaces
D = S["all_D"]
Dm = 0.5 * (D[1:] + D[:-1])
am = cosmo.a_of_D(Dm)
f_m = cosmo.growth_rate(am)
g_m = 1.5 * cosmo.Omega_m_of_a(am) / f_m ** 2
dD = np.diff(D)
beta_lf = dD * g_m / Dm ** 2              # naive DKD in D on pi' = -(g / D)(pi - A / D), damping and source at the midpoint
alpha_lf = 1.0 - dD * g_m / Dm
afine = np.linspace(0.02, 1.0, 600)
Dfine_a = cosmo.Dplus(afine)                 # the D(a) table for axis conversions (from a = 0.02)
Dfine = np.linspace(D[0], D[-1], 400)


def lpt_path(psi1, psi2, Dq):
    a = cosmo.a_of_D(Dq)
    return Dq * psi1 + cosmo.D2plus(a) * psi2, psi1 + cosmo.dD2_dD(a) * psi2


def step_path(psi1, psi2, alpha, beta, nodes):
    """DKD in D from the exact 2LPT state at nodes[0]; the force on the particle is its own 2LPT acceleration
    A = D psi1 + (E - D^2) psi2 at its drifted position x = q + D psi1 + E psi2 (the field BullFrog is built to be exact on). Returns the polyline (drift, kick, drift)."""
    x, p = lpt_path(psi1, psi2, nodes[0])
    pts = [(nodes[0], x, p)]
    for n in range(len(nodes) - 1):
        h = nodes[n + 1] - nodes[n]
        dm_ = nodes[n] + 0.5 * h
        x = x + 0.5 * h * p
        pts.append((dm_, x, p))
        A = x - dm_ ** 2 * psi2              # 2LPT force at the DRIFTED position x = D psi1 + E psi2 (q = 0): A = D psi1 + (E - D^2) psi2
        p = alpha[n] * p + beta[n] * A
        pts.append((dm_, x, p))
        x = x + 0.5 * h * p
        pts.append((nodes[n + 1], x, p))
    return np.array(pts)


# one illustrative particle (psi in Mpc/h; psi2 / psi1 of a typical clustered particle), two steps so the kink is visible
psi1, psi2 = 8.0, 6.0
S2 = bf.schedule(cosmo, A_INI, 1.0, 2)
Dm2 = 0.5 * (S2["all_D"][1:] + S2["all_D"][:-1])
am2 = cosmo.a_of_D(Dm2)
g2 = 1.5 * cosmo.Omega_m_of_a(am2) / cosmo.growth_rate(am2) ** 2
dD2 = np.diff(S2["all_D"])
demo_bf = step_path(psi1, psi2, S2["alpha"], S2["beta"], S2["all_D"])
demo_lf = step_path(psi1, psi2, 1.0 - dD2 * g2 / Dm2, dD2 * g2 / Dm2 ** 2, S2["all_D"])
xl, pl = lpt_path(psi1, psi2, Dfine)

rec = dict(a_ini=A_INI, n_steps=NSTEP, D=list(D), a=list(S["all_a"]), alpha=list(S["alpha"]), beta=list(S["beta"]),
           alpha_lf=list(alpha_lf), beta_lf=list(beta_lf), D_of_a_fine=dict(a=list(afine), D=list(Dfine_a)),
           demo=dict(psi1=psi1, psi2=psi2, D=list(Dfine), x=list(xl), p=list(pl), bullfrog=demo_bf.tolist(), leapfrog=demo_lf.tolist(),
                     nodes=list(S2["all_D"])))
(OUT / "bullfrog.json").write_text(json.dumps(rec, indent=1, default=float))
print("[bullfrog] alpha", np.round(S["alpha"], 4), "beta", np.round(S["beta"], 4))
print("[bullfrog] demo end: 2LPT (x, p) = (%.4f, %.4f); BullFrog (%.4f, %.4f); leapfrog (%.4f, %.4f)"
      % (xl[-1], pl[-1], demo_bf[-1, 1], demo_bf[-1, 2], demo_lf[-1, 1], demo_lf[-1, 2]))

# ---------------------------------------------------------------- the illustration PM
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
Kmag = np.sqrt(K2)
dk = np.fft.rfftn(eps) * np.sqrt(pk(Kmag) / dx ** 3)
dk[0, 0, 0] = 0.0
dL = np.fft.irfftn(dk, s=(N,) * 3)
Ks = (KX, KY, KZ)
phi1 = -dk / K2                                            # grad^2 phi1 = delta_L
psi1 = np.stack([np.fft.irfftn(-1j * Ki * phi1, s=(N,) * 3) for Ki in Ks])     # psi1 = -grad phi1
pij = {}
for i in range(3):
    for j in range(i, 3):
        pij[i, j] = np.fft.irfftn(-Ks[i] * Ks[j] * phi1, s=(N,) * 3)
src2 = pij[0, 0] * pij[1, 1] + pij[0, 0] * pij[2, 2] + pij[1, 1] * pij[2, 2] - pij[0, 1] ** 2 - pij[0, 2] ** 2 - pij[1, 2] ** 2
phi2 = np.fft.rfftn(src2) / (-K2)
phi2[0, 0, 0] = 0.0
psi2 = np.stack([np.fft.irfftn(1j * Ki * phi2, s=(N,) * 3) for Ki in Ks])      # psi2 = grad phi2, paired with D2 ~ -3/7 D^2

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
    F = np.stack([np.fft.irfftn(-1j * Ki * ph, s=(N,) * 3) for Ki in Ks])      # A = -grad phi, grad^2 phi = delta
    g = x / dx
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    out = np.zeros_like(x)
    for o in np.ndindex(2, 2, 2):
        w = np.prod([f[a] if o[a] else 1 - f[a] for a in range(3)], axis=0)
        idx = tuple((i0[a] + o[a]) % N for a in range(3))
        out += w * F[(slice(None),) + idx]
    return out


# slab of particles kept at every node: one Lagrangian layer, iz = N / 2
slab = (np.arange(N ** 3) % N) == N // 2
a0 = np.array([A_INI])
x = q + D[0] * P1 + cosmo.D2plus(a0)[0] * P2
p = P1 + cosmo.dD2_dD(a0)[0] * P2
traj = [x[:, slab].copy()]
for n in range(NSTEP):
    h = D[n + 1] - D[n]
    x = x + 0.5 * h * p
    p = S["alpha"][n] * p + S["beta"][n] * accel(x % BOX)
    x = x + 0.5 * h * p
    traj.append(x[:, slab].copy())
lpt_traj = [(q + Dn * P1 + cosmo.D2plus(np.array([an]))[0] * P2)[:, slab] for Dn, an in zip(D, S["all_a"])]
x_end = x % BOX
x_lpt_end = (q + P1 + cosmo.D2plus(np.array([1.0]))[0] * P2) % BOX
delta = cic(x_end) - 1.0

# absolute checks: the linear field against the CAMB sigma_8, the evolved field's non-Gaussianity
sig8 = float(pk.sigma_R(8.0))
xx = delta - delta.mean()
calib = dict(std_deltaL_cell=float(dL.std()), sigma8_table=sig8, sigma_delta=float(delta.std()),
             skew_delta=float((xx ** 3).mean() / (xx ** 2).mean() ** 1.5), max_delta=float(delta.max()), frac_gt10=float((delta > 10).mean()),
             rms_psi1=float(np.sqrt((P1 ** 2).sum(0).mean())))
print("[toy calib]", json.dumps(calib))
assert 0.80 < sig8 < 0.87 and calib["skew_delta"] > 2 and calib["max_delta"] > 50

Dt = np.linspace(0.0, 1.0, 201)
D2t = np.concatenate([[0.0], cosmo.D2plus(cosmo.a_of_D(Dt[1:]))])
np.savez_compressed(BULK / "toy_pm.npz", N=N, box=BOX, dx=dx, D=D, a=S["all_a"], q_slab=q[:, slab].astype(np.float32),
                    psi1_slab=P1[:, slab].astype(np.float32), psi2_slab=P2[:, slab].astype(np.float32), D_t=Dt, D2_t=D2t,
                    traj=np.array(traj, np.float32), lpt_traj=np.array(lpt_traj, np.float32), x_end=x_end.astype(np.float32),
                    x_lpt_end=x_lpt_end.astype(np.float32), q=q.astype(np.float32), deltaL_slice=dL[:, :, N // 2].astype(np.float32),
                    delta_slab=delta[:, :, N // 2 - 2:N // 2 + 2].mean(-1).astype(np.float32), calib=json.dumps(calib))
print("[toy] saved")
