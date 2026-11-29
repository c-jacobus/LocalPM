"""Data for the BullFrog diagram: one REAL particle of the illustration PM, where its N-body path departs from 2LPT.

    python diagrams/make_data_bfdemo.py          (CPU, numpy only, ~5 min)

Same illustration PM as make_data_toy.py (128^3 periodic box of 250 Mpc/h, dx 1.953, CAMB cb spectrum, DiffPM cosmology, seed 3,
FFT 2LPT at a = 0.1, CIC / FFT Poisson force) -- the IC code is repeated here so this script runs on its own. From the same 2LPT state:
  * the N-body REFERENCE: 64 BullFrog steps uniform in D (convergence checked against 32 steps, printed and asserted for the
    chosen particle);
  * NSTEP (default 3; env BF_NSTEP) BullFrog steps (diffpm.bullfrog coefficients) and NSTEP plain leapfrog steps in D on
    pi' = -(g / D)(pi - A / D), each recording
    every particle's (x, pi) at the nodes and either side of the kicks;
  * each particle's 2LPT path.
The particle is chosen, along one axis, for a SMALL N-body - 2LPT departure at a = 1 (1 - 2.5 Mpc/h) with a smooth (single-stream-
looking) reference path, where the BullFrog steps track the N-body path in position and momentum (at every node) and the leapfrog steps miss it by
the most: the panels show that the step coefficients, not the force, are what the leapfrog gets wrong. Absolute calibration printed and asserted
(CLAUDE.md READ FIRST). Writes diagrams/data/bullfrog_nbody.json (NSTEP = 3; the earlier 2-step record is kept as
bullfrog_nbody_2step.json; another NSTEP writes bullfrog_nbody_<NSTEP>step.json).
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = REPO / "diagrams" / "data"

from diffpm import bullfrog as bf
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
from diffpm.power import PowerSpectrum

cosmo = Cosmology(QUIJOTE_FIDUCIAL)
A_INI = 0.1
import os
NSTEP = int(os.environ.get("BF_NSTEP", 3))

# ---------------------------------------------------------------- the illustration PM's ICs (as make_data_toy.py)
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
dL = np.fft.irfftn(dk, s=(N,) * 3)
Ks = (KX, KY, KZ)
phi1 = -dk / K2
psi1 = np.stack([np.fft.irfftn(-1j * Ki * phi1, s=(N,) * 3) for Ki in Ks])
pij = {(i, j): np.fft.irfftn(-Ks[i] * Ks[j] * phi1, s=(N,) * 3) for i in range(3) for j in range(i, 3)}
src2 = (pij[0, 0] * pij[1, 1] + pij[0, 0] * pij[2, 2] + pij[1, 1] * pij[2, 2] - pij[0, 1] ** 2 - pij[0, 2] ** 2 - pij[1, 2] ** 2)
phi2 = np.fft.rfftn(src2) / (-K2)
phi2[0, 0, 0] = 0.0
psi2 = np.stack([np.fft.irfftn(1j * Ki * phi2, s=(N,) * 3) for Ki in Ks])
q = np.stack(np.meshgrid(*(np.arange(N) * dx,) * 3, indexing="ij")).reshape(3, -1)
P1, P2 = psi1.reshape(3, -1), psi2.reshape(3, -1)
del eps, pij, src2, psi1, psi2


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
    x = x % BOX
    ph = np.fft.rfftn(cic(x) - 1.0) / (-K2)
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


def lpt_state(Dv):
    a = cosmo.a_of_D(np.array([Dv]))
    return q + Dv * P1 + cosmo.D2plus(a)[0] * P2, P1 + cosmo.dD2_dD(a)[0] * P2


def leapfrog_coeffs(nodes):
    Dm = 0.5 * (nodes[1:] + nodes[:-1])
    am = cosmo.a_of_D(Dm)
    g = 1.5 * cosmo.Omega_m_of_a(am) / cosmo.growth_rate(am) ** 2
    h = np.diff(nodes)
    return 1.0 - h * g / Dm, h * g / Dm ** 2


def run(nodes, alpha, beta, keep_all=False):
    """DKD from the 2LPT state at nodes[0]. keep_all: every particle's (D, x, pi) at node / pre-kick / post-kick / node.
    Otherwise the node states only."""
    x, p = lpt_state(nodes[0])
    pts = [(nodes[0], x.copy(), p.copy())]
    for n in range(len(nodes) - 1):
        h = nodes[n + 1] - nodes[n]
        dm = nodes[n] + 0.5 * h
        x = x + 0.5 * h * p
        if keep_all:
            pts.append((dm, x.copy(), p.copy()))
        p = alpha[n] * p + beta[n] * accel(x)
        if keep_all:
            pts.append((dm, x.copy(), p.copy()))
        x = x + 0.5 * h * p
        pts.append((nodes[n + 1], x.copy(), p.copy()))
        print(f"  step {n + 1}/{len(nodes) - 1}", flush=True)
    return pts


S2 = bf.schedule(cosmo, A_INI, 1.0, NSTEP)
nodes2 = np.asarray(S2["all_D"])
print(f"[bfdemo] {NSTEP} BullFrog steps")
bf2 = run(nodes2, S2["alpha"], S2["beta"], keep_all=True)
print(f"[bfdemo] {NSTEP} leapfrog steps")
lf2 = run(nodes2, *leapfrog_coeffs(nodes2), keep_all=True)
ref = {}
for n_ref in (32, 64):
    Sr = bf.schedule(cosmo, A_INI, 1.0, n_ref)
    print(f"[bfdemo] reference, {n_ref} BullFrog steps")
    ref[n_ref] = (np.asarray(Sr["all_D"]), run(np.asarray(Sr["all_D"]), Sr["alpha"], Sr["beta"]))

# absolute calibration of the evolved reference field (CLAUDE.md READ FIRST)
x_end = ref[64][1][-1][1]
delta = cic(x_end % BOX) - 1.0
xx = delta - delta.mean()
calib = dict(sigma8_table=float(pk.sigma_R(8.0)), std_deltaL_cell=float(dL.std()), sigma_delta=float(delta.std()),
             skew_delta=float((xx ** 3).mean() / (xx ** 2).mean() ** 1.5), max_delta=float(delta.max()),
             frac_gt10=float((delta > 10).mean()))
print("[bfdemo calib]", json.dumps(calib))
assert 0.80 < calib["sigma8_table"] < 0.87 and calib["skew_delta"] > 2 and calib["max_delta"] > 50

# ---------------------------------------------------------------- choose the particle (one axis)
Dr, R = ref[64]
Xr = np.array([s[1] for s in R])                  # (n+1, 3, Np)
Pr = np.array([s[2] for s in R])
x_l1, _ = lpt_state(1.0)
dev = Xr[-1] - x_l1                               # N-body - 2LPT at a = 1
err_bf = np.abs(bf2[-1][1] - Xr[-1])
err_lf = np.abs(lf2[-1][1] - Xr[-1])
conv = np.abs(ref[32][1][-1][1] - Xr[-1])
# smooth reference momentum: no sign change of its D-derivative (single-stream-looking) along that axis
dP = np.diff(Pr, axis=0)
mono = (np.all(dP <= 0, axis=0) | np.all(dP >= 0, axis=0))
disp = np.abs(Xr[-1] - q)
# BullFrog must track the N-body MOMENTUM too, at every node (the reference's state at the nearest node), relative to the
# momentum gap 2LPT opens at a = 1; the leapfrog must miss it
_, p_l1 = lpt_state(1.0)
gap_p = np.abs(Pr[-1] - p_l1)
err_bf_p = np.abs(bf2[-1][2] - Pr[-1])
err_bf_x1 = np.zeros_like(err_bf_p)
for n_ in range(1, NSTEP):                                         # the interior nodes: bf2 rows 3, 6, ...
    k1 = int(np.argmin(np.abs(Dr - nodes2[n_])))
    err_bf_p = np.maximum(err_bf_p, np.abs(bf2[3 * n_][2] - Pr[k1]))
    err_bf_x1 = np.maximum(err_bf_x1, np.abs(bf2[3 * n_][1] - Xr[k1]))
err_lf_p = np.abs(lf2[-1][2] - Pr[-1])
score = err_lf * mono * (np.abs(dev) > 1.0) * (np.abs(dev) < 2.5) * (np.maximum(err_bf, err_bf_x1) < 0.3 * np.abs(dev)) \
    * (err_bf_p < 0.25 * err_lf_p) * (conv < 0.05 * np.abs(dev)) * (disp < 25.0)
print(f"[bfdemo] candidates passing every cut: {int((score > 0).sum())}")
flat = int(np.argmax(score))
ax_, i_ = np.unravel_index(flat, score.shape)
print(f"[bfdemo] particle {i_} axis {ax_}: N-body - 2LPT at a = 1 = {dev[ax_, i_]:+.2f} Mpc/h, BullFrog err {err_bf[ax_, i_]:.2f}, "
      f"leapfrog err {err_lf[ax_, i_]:.2f}; pi: 2LPT gap {gap_p[ax_, i_]:.2f}, BullFrog err {err_bf_p[ax_, i_]:.2f}, "
      f"leapfrog err {err_lf_p[ax_, i_]:.2f}; 32-vs-64 {conv[ax_, i_]:.3f}, displacement {Xr[-1, ax_, i_] - q[ax_, i_]:+.2f}")
assert conv[ax_, i_] < 0.05 * abs(dev[ax_, i_])

q0 = float(q[ax_, i_])
Dfine = np.linspace(nodes2[0], 1.0, 400)
af = cosmo.a_of_D(Dfine)
xl = Dfine * P1[ax_, i_] + cosmo.D2plus(af) * P2[ax_, i_]
pl = P1[ax_, i_] + cosmo.dD2_dD(af) * P2[ax_, i_]
pick = lambda pts: [[float(d), float(x[ax_, i_] - q0), float(p[ax_, i_])] for d, x, p in pts]
rec = dict(particle=int(i_), axis=int(ax_), calib=calib, nodes=list(map(float, nodes2)),
           lpt=dict(D=list(Dfine), x=list(xl), p=list(pl)),
           nbody=dict(D=list(map(float, Dr)), x=list(map(float, Xr[:, ax_, i_] - q0)), p=list(map(float, Pr[:, ax_, i_]))),
           bullfrog=pick(bf2), leapfrog=pick(lf2))
fn = "bullfrog_nbody.json" if NSTEP == 3 else f"bullfrog_nbody_{NSTEP}step.json"
(OUT / fn).write_text(json.dumps(rec, indent=1))
print(f"[bfdemo] saved diagrams/data/{fn}")
