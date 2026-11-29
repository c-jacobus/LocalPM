"""Data for the light-cone crossing panel: one REAL particle's path between two production BullFrog nodes, the exact path, the linear
chord and the Hermite cubic the production crossing uses (LH_LC_CROSS=hermite).

    python diagrams/make_data_lccross.py        (CPU, numpy only, ~6 min)

Same illustration PM as make_data_toy_slabs.py (128^3 periodic box of 250 h^-1 Mpc, dx 1.953, CAMB cb spectrum, DiffPM cosmology, seed 3,
FFT 2LPT at a = 0.1, CIC / FFT Poisson force). Two runs from the same 2LPT state:
  * PRODUCTION: 8 BullFrog steps uniform in D (diffpm.bullfrog.schedule), every particle's (x, dx/dD) at the 9 nodes;
  * REFERENCE ("exact"): 64 steps uniform in D (8 per production bracket), candidates' x at all 65 nodes (convergence checked
    against 32 steps for the chosen particle, printed and asserted).
Interpolants inside a bracket [D_k, D_k+1] of the production run, in s = (D - D_k) / h: chord x0 + s (x1 - x0); Hermite cubic with
endpoint slopes h p0, h p1 (dx/dD at the nodes), the production form (lightcone_hmc_mosaic.cross_weights). The particle is chosen,
along one axis, for a LARGE chord error at mid-bracket (the error the diagram shows) with SMALL production-vs-reference node errors (so
the nodes sit on the exact path and the difference is the interpolation alone). Absolute calibration of the evolved field printed and
asserted (CLAUDE.md READ FIRST). Writes diagrams/data/lccross.json (small).
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from diffpm import bullfrog as bf
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
from diffpm.power import PowerSpectrum

cosmo = Cosmology(QUIJOTE_FIDUCIAL)
A_INI = 0.1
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


def run(nstep, keep=None, every=1):
    """BullFrog, nstep steps uniform in D from 2LPT at a = 0.1; returns D nodes and (x, p) at every `every`-th node (all particles, or
    the indices `keep`)."""
    S = bf.schedule(cosmo, A_INI, 1.0, nstep)
    D = np.asarray(S["all_D"])
    a0 = np.array([A_INI])
    x = q + D[0] * P1 + cosmo.D2plus(a0)[0] * P2
    p = P1 + cosmo.dD2_dD(a0)[0] * P2
    sel = (lambda v: v) if keep is None else (lambda v: v[:, keep].copy())
    X, Pp = [sel(x)], [sel(p)]
    for n in range(nstep):
        h = D[n + 1] - D[n]
        x = x + 0.5 * h * p
        p = S["alpha"][n] * p + S["beta"][n] * accel(x % BOX)
        x = x + 0.5 * h * p
        if (n + 1) % every == 0:
            X.append(sel(x)); Pp.append(sel(p))
        print(f"  {nstep}-step run: step {n + 1}/{nstep}", flush=True)
    return D, np.array(X), np.array(Pp), x


D8, X8, P8, x_end = run(8)
delta = cic(x_end % BOX) - 1.0
xx = delta - delta.mean()
calib = dict(sigma8_table=float(pk.sigma_R(8.0)), sigma_delta=float(delta.std()),
             skew_delta=float((xx ** 3).mean() / (xx ** 2).mean() ** 1.5), max_delta=float(delta.max()))
print("[lccross calib]", json.dumps(calib))
assert 0.80 < calib["sigma8_table"] < 0.87 and calib["skew_delta"] > 2 and calib["max_delta"] > 50

# candidates: the chord - Hermite difference at mid-bracket, per particle, axis and bracket (k >= 3: the late, curved part of the path)
h8 = np.diff(D8)
best = []
for k in range(3, 8):
    x0, x1, p0, p1 = X8[k], X8[k + 1], P8[k], P8[k + 1]
    herm_mid = 0.5 * (x0 + x1) + 0.125 * h8[k] * (p0 - p1)          # Hermite at s = 1/2
    err = np.abs(herm_mid - 0.5 * (x0 + x1))                          # (axis, particle)
    flat = np.argsort(err.ravel())[-400:]
    for f in flat:
        best.append((float(err.ravel()[f]), k, int(f // err.shape[1]), int(f % err.shape[1])))
best.sort(reverse=True)
keep = np.unique(np.array([b[3] for b in best]))
print(f"[lccross] {len(keep)} candidate particles; reference runs")
D64, X64, _, _ = run(64, keep=keep)
D32, X32, _, _ = run(32, keep=keep)
pos = {int(i): j for j, i in enumerate(keep)}
score = []
for e, k, ax_, i in best:
    j = pos[i]
    node_err = max(abs(X8[k, ax_, i] - X64[8 * k, ax_, j]), abs(X8[k + 1, ax_, i] - X64[8 * (k + 1), ax_, j]))
    conv = float(np.abs(X64[::2, ax_, j] - X32[:, ax_, j]).max())
    ref_mid = X64[8 * k + 4, ax_, j]
    chord_mid = 0.5 * (X8[k, ax_, i] + X8[k + 1, ax_, i])
    herm_mid = chord_mid + 0.125 * h8[k] * (P8[k, ax_, i] - P8[k + 1, ax_, i])
    chord_err, herm_err = abs(chord_mid - ref_mid), abs(herm_mid - ref_mid)
    if node_err < 0.1 * chord_err and conv < 0.1 * chord_err:
        score.append((chord_err / max(herm_err, 1e-4), chord_err, k, ax_, i, j, node_err, herm_err, conv))
score.sort(key=lambda t: (t[1] > 0.3, t[0]), reverse=True)
r_, chord_err, k, ax_, i, j, node_err, herm_err, conv = score[0]
print(f"[lccross] particle {i}, axis {ax_}, bracket {k} (a {cosmo.a_of_D(np.array([D8[k]]))[0]:.3f} .. "
      f"{cosmo.a_of_D(np.array([D8[k + 1]]))[0]:.3f}): mid-bracket chord error {chord_err:.3f}, Hermite {herm_err:.4f} h^-1 Mpc; "
      f"node error {node_err:.4f}; 64 vs 32 steps {conv:.4f}")
assert chord_err > 10 * herm_err and conv < 0.1 * chord_err
out = dict(particle=i, axis=ax_, bracket=k, calib=calib, D8=D8.tolist(), x8=X8[:, ax_, i].tolist(), p8=P8[:, ax_, i].tolist(),
           D64=D64.tolist(), x64=X64[:, ax_, j].tolist(), chord_err_mid=chord_err, herm_err_mid=herm_err, node_err=node_err,
           conv_64_32=conv)
(REPO / "diagrams" / "data" / "lccross.json").write_text(json.dumps(out))
print("[lccross] saved diagrams/data/lccross.json")
