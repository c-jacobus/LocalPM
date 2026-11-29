"""Data for the P3M diagram (p3m): the pair correction of P3M_HALO_CORRECTION_DESIGN.md sec 2.1, computed on a 2-D toy.

    python diagrams/make_data_p3m.py            (numpy, CPU, ~1 min)

An ILLUSTRATION in 2-D (the production correction is 3-D; its measured force law is drawn from results/pp_pairforce_dx1.9531.json in
the figure's other panel). The construction is the production one, in 2-D and in mesh units (h = 1):
  * A_mesh: a periodic 2-D PM -- CIC deposit on a 64 x 64 mesh of spacing h, FFT Poisson (lap phi = rho), the 4th-order central
    difference, CIC gather (production: CIC, multilevel convolution, 4th-order derivative, CIC);
  * F_PM_pair(r): the mesh's OWN pair force, MEASURED as in production (pp_phase0_pairforce.py): two unit masses, the radial force
    averaged over sub-cell offsets and orientations, the source's self-force removed;
  * Delta_F(r) = F_Plummer,eps(r) - F_PM_pair(r), eps = 0.2 h, tapered by the production smoothstep from 0.6 r_cut to r_cut = 2 h
    (pp.load_table); the 2-D Plummer law is G r / (r^2 + eps^2) with the mesh's own G = 1 / 2 pi (lap phi = rho in 2-D);
  * dA_i = sum_{j : r_ij < r_cut} Delta_F(r_ij) (x_j - x_i) / r_ij (every pair, both sides: sum_i dA_i = 0, checked), A = A_mesh + dA.
The particles: a perturbed lattice of 1 per cell (the background) plus a compact clump of 30 particles (Gaussian, sigma 0.55 h: below
the mesh scale) at the centre and a 6-particle satellite 2.2 h from it. Checks printed and asserted: the measured mesh force's far field
reads Newton (F_PM / F_N within 3% at 3-6 h: the absolute normalisation of the toy's force law), momentum (sum dA = 0), and the
correction moves the clump's accelerations toward an independent reference: the same particles on a 16x finer mesh (h / 16).
The highlighted particle (a clump member near a cell corner with a sizeable correction) is then DISPLACED to twice its offset from
that corner, so its CIC weights differ visibly in the figure, and every force is recomputed (the checks above are run after it).
Writes diagrams/data/p3m.npz (small).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NM = 64                                        # mesh cells per side, h = 1
G = 1.0 / (2 * np.pi)
EPS, R_CUT, TAPER_FRAC = 0.2, 2.0, 0.6         # production pp16: eps 0.2 dx, r_cut 2 dx; taper as pp.load_table
kx = 2 * np.pi * np.fft.fftfreq(NM)
KX, KY = np.meshgrid(kx, kx, indexing="ij")
K2 = KX ** 2 + KY ** 2
K2[0, 0] = 1.0


def cic_w(x, hh=1.0):
    g = x / hh - 0.5                            # cell centres at (i + 0.5) hh
    i0 = np.floor(g).astype(int)
    f = g - i0
    return i0, f


def deposit(x, m, sub=1):
    n, hh = NM * sub, 1.0 / sub
    i0, f = cic_w(x, hh)
    rho = np.zeros((n, n))
    for ox in (0, 1):
        for oy in (0, 1):
            w = (f[0] if ox else 1 - f[0]) * (f[1] if oy else 1 - f[1])
            np.add.at(rho, ((i0[0] + ox) % n, (i0[1] + oy) % n), m * w)
    return rho / hh ** 2                        # mass per unit area


def d4(phi, ax, hh=1.0):                        # 4th-order central difference
    return (8 * (np.roll(phi, -1, ax) - np.roll(phi, 1, ax)) - (np.roll(phi, -2, ax) - np.roll(phi, 2, ax))) / (12.0 * hh)


def accel_mesh(x, m, xs=None, sub=1):
    """the PM acceleration on a mesh of spacing 1 / sub over the same box (sub = 1: the toy's force mesh)"""
    n, hh = NM * sub, 1.0 / sub
    rho = deposit(x, m, sub)
    k = 2 * np.pi * np.fft.fftfreq(n, d=hh)
    k2 = k[:, None] ** 2 + k[None, :] ** 2
    k2[0, 0] = 1.0
    phik = -np.fft.fft2(rho - rho.mean()) / k2
    phik[0, 0] = 0.0
    phi = np.real(np.fft.ifft2(phik))
    F = [-d4(phi, 0, hh), -d4(phi, 1, hh)]
    xs = x if xs is None else xs
    i0, f = cic_w(xs, hh)
    out = np.zeros_like(xs, dtype=float)
    for ox in (0, 1):
        for oy in (0, 1):
            w = (f[0] if ox else 1 - f[0]) * (f[1] if oy else 1 - f[1])
            for a in range(2):
                out[a] += w * F[a][(i0[0] + ox) % n, (i0[1] + oy) % n]
    return out


# ---- F_PM_pair(r): measured on the mesh, as production does (unit source A, probe B, B's self-force removed)
rng = np.random.default_rng(11)
r_tab = np.geomspace(0.05, 8.0, 40)
fpm, fsd = [], []
for r in r_tab:
    vals = []
    for _ in range(48):
        a = np.array([NM / 2, NM / 2]) + rng.random(2)
        th = rng.random() * 2 * np.pi
        u = np.array([np.cos(th), np.sin(th)])
        b = a + r * u
        both = accel_mesh(np.stack([a, b], 1), np.array([1.0, 1.0]), xs=b[:, None])[:, 0]
        self_ = accel_mesh(b[:, None], np.array([1.0]), xs=b[:, None])[:, 0]
        vals.append(-(both - self_) @ u)        # attractive force toward A, positive
    fpm.append(np.mean(vals)); fsd.append(np.std(vals))
fpm, fsd = np.array(fpm), np.array(fsd)
f_newton = G / r_tab
far = (r_tab > 3) & (r_tab < 6)
far_ratio = float(np.mean(fpm[far] / f_newton[far]))
f_pl = lambda r: G * r / (r ** 2 + EPS ** 2)
t = np.clip((r_tab - TAPER_FRAC * R_CUT) / ((1 - TAPER_FRAC) * R_CUT), 0, 1)
dF_tab = (f_pl(r_tab) - fpm) * (1 - t * t * (3 - 2 * t))
dF = lambda r: np.interp(r, r_tab, dF_tab, left=f_pl(r_tab[0]) - fpm[0], right=0.0)

# ---- the particles
c0 = np.array([NM / 2, NM / 2])
q = np.stack(np.meshgrid(np.arange(NM) + 0.5, np.arange(NM) + 0.5, indexing="ij")).reshape(2, -1)
bg = q + 0.22 * rng.standard_normal(q.shape)
clump = c0[:, None] + 0.55 * rng.standard_normal((2, 30))
sat = c0[:, None] + np.array([[1.55], [1.55]]) + 0.35 * rng.standard_normal((2, 6))
near_c = np.hypot(*(bg - c0[:, None])) < 1.3                 # the clump formed from this background: its cells emptied
bg = bg[:, ~near_c]
x = np.concatenate([bg, clump, sat], 1)
n_bg, n_cl = bg.shape[1], clump.shape[1]
m = np.ones(x.shape[1])

def forces(x):
    """A_mesh, the pair mask / tapered pair forces, dA, A = A_mesh + dA, and the independent fine-mesh reference"""
    A_mesh = accel_mesh(x, m)
    d = x[:, None, :] - x[:, :, None]                           # x_j - x_i, (2, i, j)
    r = np.hypot(*d)
    np.fill_diagonal(r, np.inf)
    pair = r < R_CUT
    dFm = np.where(pair, dF(np.where(pair, r, 1.0)), 0.0)
    dA = (dFm / np.where(pair, r, 1.0) * d).sum(2)
    # an INDEPENDENT reference: the same particles on a 16x finer mesh (h / 16; its own CIC softening ~0.1 h, near eps = 0.2 h)
    return A_mesh, pair, dFm, dA, A_mesh + dA, accel_mesh(x, m, sub=16)


A_mesh, pair, dFm, dA, A, A_ref = forces(x)
# the highlighted particle: a clump member near a four-cell corner (all four CIC weights visible: the smallest >= 0.15) with a sizeable
# pair correction that turns the force (|dA| / |A_mesh| >= 0.5); among those, the most balanced weights
def _cicw(k):
    _, f_ = cic_w(x[:, k:k + 1])
    fx, fy = f_[0, 0], f_[1, 0]
    return np.array([(1 - fx) * (1 - fy), (1 - fx) * fy, fx * (1 - fy), fx * fy])
cand = [k for k in range(n_bg, n_bg + n_cl) if _cicw(k).min() >= 0.15 and np.hypot(*dA[:, k]) >= 0.5 * np.hypot(*A_mesh[:, k])]
assert cand, "no clump particle near a corner with a sizeable correction"
hi = max(cand, key=lambda k: _cicw(k).min())
# DISPLACED for legibility (a drawing choice, recorded): the chosen particle moved to TWICE its offset from the nearest cell corner,
# so its four CIC weights differ visibly; every force is then recomputed for the new configuration (the figure stays self-consistent)
corner = np.round(x[:, hi])
x[:, hi] = corner + 2.0 * (x[:, hi] - corner)
A_mesh, pair, dFm, dA, A, A_ref = forces(x)
mom = float(np.abs(dA.sum(1)).max() / np.abs(dA).max())
sel = np.arange(n_bg, x.shape[1])                              # clump + satellite
err = lambda B: float(np.sqrt(np.mean(np.sum((B[:, sel] - A_ref[:, sel]) ** 2, 0)) / np.mean(np.sum(A_ref[:, sel] ** 2, 0))))
rec = dict(far_ratio=far_ratio, momentum=mom, err_mesh=err(A_mesh), err_p3m=err(A),
           dA_over_Amesh_clump=float(np.median(np.hypot(*dA[:, sel]) / np.hypot(*A_mesh[:, sel]))),
           dA_over_Amesh_bg=float(np.median(np.hypot(*dA[:, :n_bg]) / np.hypot(*A_mesh[:, :n_bg]))),
           hi_displaced_from_corner=(x[:, hi] - corner).tolist())
print("[p3m]", json.dumps(rec))
assert abs(far_ratio - 1) < 0.03, "the toy mesh's far field is not Newton"
assert mom < 1e-12 and rec["err_p3m"] < 0.5 * rec["err_mesh"]
# its CIC gather: the 4 surrounding cell centres, their weights, and the mesh force there (sum_c w_c F_c = A_mesh[hi], checked)
rho_ = deposit(x, m)
phik_ = -np.fft.fft2(rho_ - rho_.mean()) / K2
phik_[0, 0] = 0.0
phi_ = np.real(np.fft.ifft2(phik_))
Fg = np.stack([-d4(phi_, 0), -d4(phi_, 1)])
i0_, f_ = cic_w(x[:, hi:hi + 1])
nodes, wts, Fn = [], [], []
for ox in (0, 1):
    for oy in (0, 1):
        w_ = float((f_[0, 0] if ox else 1 - f_[0, 0]) * (f_[1, 0] if oy else 1 - f_[1, 0]))
        ii, jj = (i0_[0, 0] + ox) % NM, (i0_[1, 0] + oy) % NM
        nodes.append([ii + 0.5, jj + 0.5]); wts.append(w_); Fn.append(Fg[:, ii, jj])
nodes, wts, Fn = np.array(nodes).T, np.array(wts), np.array(Fn).T
assert np.allclose((wts * Fn).sum(1), A_mesh[:, hi], atol=1e-12)
np.savez_compressed(HERE / "data" / "p3m.npz", nodes=nodes - c0[:, None], wts=wts, Fn=Fn, x=x - c0[:, None], A_mesh=A_mesh, dA=dA, A=A, A_ref=A_ref, n_bg=n_bg, n_cl=n_cl, hi=hi,
                    pair_j=np.flatnonzero(pair[hi]), pair_dF=dFm[hi, pair[hi]], r_tab=r_tab, fpm=fpm, fsd=fsd, dF_tab=dF_tab,
                    EPS=EPS, R_CUT=R_CUT, TAPER_FRAC=TAPER_FRAC, calib=json.dumps(rec))
print(f"[p3m] highlighted particle {hi}: {pair[hi].sum()} partners within r_cut, |dA| / |A_mesh| = "
      f"{np.hypot(*dA[:, hi]) / np.hypot(*A_mesh[:, hi]):.2f}; saved diagrams/data/p3m.npz")
