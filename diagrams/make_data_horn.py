"""Data for the forward horn (forward_horn): the evolution stages that follow the IC tree -- 2LPT, PM, P3M -- on ONE illustration box.

    python diagrams/make_data_horn.py          (numpy / scipy, CPU, ~10 min, ~40 GB RAM)

The same illustration PM as make_data_toy.py (128^3 periodic box of 250 h^-1 Mpc, dx 1.953 = the production spacing, CAMB cb spectrum,
DiffPM cosmology, seed 3, FFT 2LPT; CIC deposit, FFT Poisson, spectral derivative, CIC gather), here run with the P3M option's
schedule (LH_PP: 16 BullFrog steps from 2LPT at a = 0.05) three ways from identical initial conditions:
  * 2LPT   the 2LPT positions at a = 1 (no N-body);
  * PM     the mesh force only;
  * P3M    the mesh force + the pair correction Delta_F(r) = F_Plummer(r; eps) - <F_PM,pair>(r) for pairs closer than r_cut, the
           production construction (hyppm/gravity/pp.load_table: eps 0.15 dx, r_cut 2 dx, smoothstep taper from 0.6 r_cut), with
           <F_PM,pair> MEASURED on THIS toy's mesh force (a unit particle at 8 sub-cell offsets, radial force averaged over directions),
           so the correction is consistent with the force it corrects. Pairs from a periodic k-d tree (scipy), forces exact in pairs
           (momentum conserved).
It is an illustration of the stages, not the production force (the production mesh is the convf multilevel operator). Absolute checks
printed and asserted (CLAUDE.md READ FIRST): sigma_8 of the table; the toy's mesh pair force against Newton at 3-6 dx; the evolved fields
strongly non-Gaussian at z = 0; P3M adding small-scale power over PM.
Writes diagrams/data/horn.npz: 2-D CIC densities rho / rho_bar of a 4-cell Eulerian slab at the box's mid-plane, at 2x the mesh (256^2),
for each stage.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore", category=DeprecationWarning)
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from diffpm import bullfrog as bf
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
from diffpm.power import PowerSpectrum

cosmo = Cosmology(QUIJOTE_FIDUCIAL)
A_INI, NSTEP = 0.05, 16                               # the P3M option's dynamics (LH_NP=16 CH_A_INI=0.05)
EPS_F, RCUT_F, TAPER = 0.15, 2.0, 0.6                 # production LH_PP: eps 0.15 dx, r_cut 2 dx, taper from 0.6 r_cut
S = bf.schedule(cosmo, A_INI, 1.0, NSTEP)
D = S["all_D"]

# ---------------------------------------------------------------- the toy's initial conditions (make_data_toy.py, seed 3)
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
Ks = (KX, KY, KZ)
phi1 = -dk / K2
psi1 = np.stack([np.fft.irfftn(-1j * Ki * phi1, s=(N,) * 3) for Ki in Ks])
pij = {}
for i in range(3):
    for j in range(i, 3):
        pij[i, j] = np.fft.irfftn(-Ks[i] * Ks[j] * phi1, s=(N,) * 3)
src2 = pij[0, 0] * pij[1, 1] + pij[0, 0] * pij[2, 2] + pij[1, 1] * pij[2, 2] - pij[0, 1] ** 2 - pij[0, 2] ** 2 - pij[1, 2] ** 2
phi2 = np.fft.rfftn(src2) / (-K2)
phi2[0, 0, 0] = 0.0
psi2 = np.stack([np.fft.irfftn(1j * Ki * phi2, s=(N,) * 3) for Ki in Ks])
del pij, src2, eps
q = np.stack(np.meshgrid(*(np.arange(N) * dx,) * 3, indexing="ij")).reshape(3, -1)
P1, P2 = psi1.reshape(3, -1), psi2.reshape(3, -1)


def cic(x, n=N, w=None):
    g = (x % BOX) / (BOX / n)
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    rho = np.zeros(n ** 3)
    for o in np.ndindex(2, 2, 2):
        ww = np.prod([f[a] if o[a] else 1 - f[a] for a in range(3)], axis=0)
        if w is not None:
            ww = ww * w
        idx = [(i0[a] + o[a]) % n for a in range(3)]
        rho += np.bincount((idx[0] * n + idx[1]) * n + idx[2], ww, n ** 3)
    return rho.reshape((n,) * 3)


def force_grid(delta):
    ph = np.fft.rfftn(delta) / (-K2)
    ph[0, 0, 0] = 0.0
    return np.stack([np.fft.irfftn(-1j * Ki * ph, s=(N,) * 3) for Ki in Ks])     # A = -grad phi, grad^2 phi = delta


def gather(F, x):
    g = (x % BOX) / dx
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    out = np.zeros_like(x)
    for o in np.ndindex(2, 2, 2):
        w = np.prod([f[a] if o[a] else 1 - f[a] for a in range(3)], axis=0)
        idx = tuple((i0[a] + o[a]) % N for a in range(3))
        out += w * F[(slice(None),) + idx]
    return out


def accel_mesh(x):
    return gather(force_grid(cic(x) - 1.0), x)


# ---------------------------------------------------------------- the toy mesh's pair force, measured (as pp_phase0_pairforce does)
gm = dx ** 3 / (4 * np.pi)                            # a unit particle: delta = dx^3 delta_D -> A = -gm / r^2 toward it
rb = np.linspace(0.02, 6.0, 300) * dx
rng2 = np.random.default_rng(11)
nd = 400
acc_r = np.zeros_like(rb)
for o in np.ndindex(2, 2, 2):
    p0 = np.array([N // 2 + 0.25 + 0.5 * o[0], N // 2 + 0.25 + 0.5 * o[1], N // 2 + 0.25 + 0.5 * o[2]]) * dx
    dlt = cic(p0[:, None])
    F = force_grid(dlt - dlt.mean())
    nh = rng2.standard_normal((3, nd)); nh /= np.linalg.norm(nh, axis=0)
    pts = p0[:, None, None] + rb[None, :, None] * nh[:, None, :]
    A = gather(F, pts.reshape(3, -1)).reshape(3, len(rb), nd)
    acc_r += (A * nh[:, None, :]).sum(0).mean(-1) / 8.0          # radial component (negative = toward the particle)
f_exact = lambda r: -gm * r / (r ** 2 + (EPS_F * dx) ** 2) ** 1.5
newt = acc_r / (-gm / rb ** 2)
far = (rb > 3 * dx) & (rb < 6 * dx)
print(f"[horn] toy mesh pair force / Newton at 3-6 dx: {newt[far].min():.3f} .. {newt[far].max():.3f}")
assert np.all(np.abs(newt[far] - 1) < 0.08), "the toy mesh pair force is not Newtonian at 3-6 dx: units / normalisation wrong"
r_cut = RCUT_F * dx
t_ = np.clip((rb - TAPER * r_cut) / ((1 - TAPER) * r_cut), 0, 1)
dF_tab = (f_exact(rb) - acc_r) * (1 - t_ * t_ * (3 - 2 * t_))
i_c = np.searchsorted(rb, r_cut)
print(f"[horn] untapered Delta_F / F_N at r_cut = 2 dx: {(f_exact(rb[i_c]) - acc_r[i_c]) / f_exact(rb[i_c]):+.3f}")


def accel_pp(x):
    xs = (x % BOX).T
    tr = cKDTree(xs, boxsize=BOX)
    pr = tr.query_pairs(r_cut, output_type="ndarray")
    i, j = pr[:, 0], pr[:, 1]
    d = xs[i] - xs[j]
    d -= BOX * np.round(d / BOX)
    r = np.sqrt((d ** 2).sum(1))
    s = np.interp(r, rb, dF_tab) / np.maximum(r, 1e-12)            # force on i along d = x_i - x_j (negative: toward j)
    out = np.zeros_like(x)
    for a in range(3):
        fa = s * d[:, a]
        out[a] = np.bincount(i, fa, N ** 3) - np.bincount(j, fa, N ** 3)
    return out, len(pr)


def run(pp):
    a0 = np.array([A_INI])
    x = q + D[0] * P1 + cosmo.D2plus(a0)[0] * P2
    p = P1 + cosmo.dD2_dD(a0)[0] * P2
    for n in range(NSTEP):
        t0 = time.time()
        h = D[n + 1] - D[n]
        x = x + 0.5 * h * p
        A = accel_mesh(x)
        npair = 0
        if pp:
            Ap, npair = accel_pp(x)
            A = A + Ap
        p = S["alpha"][n] * p + S["beta"][n] * A
        x = x + 0.5 * h * p
        print(f"[horn] {'P3M' if pp else 'PM '} step {n + 1:2d}/{NSTEP}  pairs {npair:11d}  {time.time() - t0:5.1f} s", flush=True)
    return x % BOX


x_lpt = (q + P1 + cosmo.D2plus(np.array([1.0]))[0] * P2) % BOX
x_pm = run(False)
x_p3m = run(True)
# momentum: the pair force is antisymmetric, so it adds nothing to the total
print("[horn] |sum A_pp| / sum |A_pp| at z = 0: %.1e" % (lambda A: np.abs(A.sum(1)).max() / np.abs(A).sum())(accel_pp(x_p3m)[0]))

# ---------------------------------------------------------------- absolute checks + the slab pictures
sig8 = float(pk.sigma_R(8.0))
calib = dict(sigma8_table=sig8)
for nm, x in (("lpt", x_lpt), ("pm", x_pm), ("p3m", x_p3m)):
    dl = cic(x) - 1.0
    xx = dl - dl.mean()
    calib[nm] = dict(sigma=float(dl.std()), skew=float((xx ** 3).mean() / (xx ** 2).mean() ** 1.5), max=float(dl.max()),
                     frac_gt10=float((dl > 10).mean()))
    if nm != "lpt":
        dkk = np.fft.rfftn(dl)
        Pk = np.abs(dkk) ** 2
        hi = (Kmag > 0.5 * np.pi / dx) & (Kmag < np.pi / dx)
        calib[nm]["P_hi"] = float(Pk[hi].mean())
print("[horn calib]", json.dumps(calib))
assert 0.80 < sig8 < 0.87
assert calib["pm"]["skew"] > 2 and calib["pm"]["max"] > 50 and calib["p3m"]["skew"] > 2, "evolved fields not a z = 0 field"
assert calib["p3m"]["P_hi"] > calib["pm"]["P_hi"], "P3M should add small-scale power over PM"
print("[horn] P3M / PM power at 0.5-1 k_Nyq: %.3f" % (calib["p3m"]["P_hi"] / calib["pm"]["P_hi"]))

NS, TH = 2 * N, 4                                     # the picture grid; slab thickness in mesh cells


def slab(x):
    z0 = BOX / 2 - TH / 2 * dx
    m = (x[2] >= z0) & (x[2] < z0 + TH * dx)
    xs = x[:, m]
    g = xs[:2] / (BOX / NS)
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    rho = np.zeros(NS * NS)
    for o in np.ndindex(2, 2):
        w = np.prod([f[a] if o[a] else 1 - f[a] for a in range(2)], axis=0)
        idx = [(i0[a] + o[a]) % NS for a in range(2)]
        rho += np.bincount(idx[0] * NS + idx[1], w, NS * NS)
    return (rho / (m.sum() / NS ** 2)).reshape(NS, NS)


import os
BULK = Path(os.environ.get("DIAG_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/diagrams"))
np.savez_compressed(BULK / "horn_particles.npz", x_pm=x_pm.astype(np.float32), x_p3m=x_p3m.astype(np.float32))   # re-renders: no rerun

# ---------------------------------------------------------------- the zoom stages: Psi of the box, then a section in PM, then a section
# of that in P3M, all ONE realisation. Psi: the toy's 2LPT displacement on its Lagrangian mid-plane (iz = N / 2), psi_1 + D2(1) psi_2,
# with delta_L there. The zooms: the phase-sheet density (visualizations/phase_sheet.py) of that same Lagrangian sheet, evolved, around
# the most massive halo of the P3M sheet: PM over half the box, P3M over a third of the PM section.
sys.path.insert(0, str(REPO / "visualizations"))
from phase_sheet import sheet_density
from scipy.ndimage import gaussian_filter as _gf
PM_FRAC, P3M_FRAC, NPIX, PADS = 0.5, 1.0 / 3.0, 512, 64
iz = N // 2
sheet_of = lambda x: np.moveaxis(x.reshape(3, N, N, N)[:2, :, :, iz], 0, -1)          # (ix, iy, 2): lattice order
D2_1 = float(cosmo.D2plus(np.array([1.0]))[0])
psi_mid = np.stack([psi1[c][:, :, iz] + D2_1 * psi2[c][:, :, iz] for c in (0, 1)])    # Mpc/h
dL_mid = np.fft.irfftn(dk, s=(N,) * 3)[:, :, iz]


def padded(Xs):
    ie = np.arange(-PADS, N + PADS)
    return Xs[np.ix_(ie % N, ie % N)] + BOX * np.stack(np.meshgrid(ie // N, ie // N, indexing="ij"), -1)


def render(Xs, c, side, n_r):
    ext = (c[0] - side / 2, c[0] + side / 2, c[1] - side / 2, c[1] + side / 2)
    Xe = padded(Xs)
    return sheet_density(Xe, np.ones(Xe.shape[:2], bool), ext, (NPIX, NPIX), n_r=n_r, dx=dx)


S_pm, S_p3m = sheet_of(x_pm), sheet_of(x_p3m)
coarse = render(S_p3m, (BOX / 2, BOX / 2), BOX, 4)                                     # the whole P3M sheet, to find its biggest halo
im = np.unravel_index(np.argmax(_gf(coarse, 3.0, mode="wrap")), coarse.shape)
halo = (np.array(im) + 0.5) * BOX / NPIX
side_pm, side_p3m = PM_FRAC * BOX, PM_FRAC * P3M_FRAC * BOX
c_pm = np.clip(halo, side_pm / 2, BOX - side_pm / 2)                                     # the PM section inside the Psi panel
c_p3m = np.clip(halo, c_pm - side_pm / 2 + side_p3m / 2, c_pm + side_pm / 2 - side_p3m / 2)   # the P3M section inside the PM one
pm_zoom = render(S_pm, c_pm, side_pm, 24)
p3m_zoom = render(S_p3m, c_p3m, side_p3m, 48)
print(f"[horn] halo at {halo.round(1)} h^-1 Mpc; PM section {side_pm:.1f} at {c_pm.round(1)}, P3M section {side_p3m:.1f} at {c_p3m.round(1)}")
print(f"[horn] zoom peaks rho / rho_bar: PM {pm_zoom.max():.0f}, P3M {p3m_zoom.max():.0f}; "
      f"the P3M section in PM {render(S_pm, c_p3m, side_p3m, 48).max():.0f}")
assert pm_zoom.max() > 50 and p3m_zoom.max() > 50, "the zooms hold no halo"

np.savez_compressed(REPO / "diagrams" / "data" / "horn.npz", lpt=slab(x_lpt).astype(np.float32), pm=slab(x_pm).astype(np.float32),
                    p3m=slab(x_p3m).astype(np.float32), box=BOX, dx=dx, calib=json.dumps(calib), psi=psi_mid.astype(np.float32),
                    deltaL=dL_mid.astype(np.float32), pm_zoom=pm_zoom.astype(np.float32), p3m_zoom=p3m_zoom.astype(np.float32),
                    c_pm=c_pm, side_pm=side_pm, c_p3m=c_p3m, side_p3m=side_p3m)
print("[horn] saved diagrams/data/horn.npz")
