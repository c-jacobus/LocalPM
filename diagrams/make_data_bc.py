"""Data for diagram 4 (open-tile boundary conditions), from the illustration PM of make_data_toy.py.

    python diagrams/make_data_bc.py            (after make_data_toy.py; numpy, ~1 min)

A tile is cut from the 250 Mpc/h toy box at the production spacing with the production cell counts in proportion
(core C = 40, evolved buffer B = 16, 2LPT ghost shell G = 16 cells). Particles are labelled by their LAGRANGIAN cell:
core / buffer (evolved: BullFrog positions), ghost shell (2LPT positions, never kicked), outside (enters only through B_k).
The potential decomposition is the convf one (PM_CONVOLUTION_DESIGN.md "The proposed shape"):

    phi = G (*) rho_W  +  B,      B = Phi_LPT,far - G_far (*) rho_LPT|W

rho_W = window particles (evolved) + ghost shell (2LPT) minus the uniform background on the mesh; rho_LPT|W the same particles at
their 2LPT positions; G = 1 / k^2 as an OPEN (zero-padded, 2x box) convolution, G_far = exp(-k^2 s^2 / 2) / k^2 with the production
split s = 1.8 x 4 dx; Phi_LPT,far = G_far (*) (all 2LPT mass), periodic. FFTs here are an illustration of the operator algebra only;
the production force evaluates the same kernels as real-space Gaussian sums (diagram 5).
"""
import json
import os
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
HERE = Path(__file__).resolve().parent
BULK = Path(os.environ.get("DIAG_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/diagrams"))
T = np.load(BULK / "toy_pm.npz")
N, BOX, dx = int(T["N"]), float(T["box"]), float(T["dx"])
q, xe, xl = T["q"].astype(np.float64), T["x_end"].astype(np.float64), T["x_lpt_end"].astype(np.float64)
C, B, G = 40, 16, 16
c0 = (N - C) // 2                                # core [c0, c0 + C)
w0, w1 = c0 - B, c0 + C + B                      # evolved window
g0, g1 = w0 - G, w1 + G                          # open mesh = window + ghost shell
iq = np.round(q / dx).astype(int)


def inside(lo, hi):
    return np.all((iq >= lo) & (iq < hi), axis=0)


core, win, mesh = inside(c0, c0 + C), inside(w0, w1), inside(g0, g1)
role = np.full(q.shape[1], 3, np.int8)           # 0 core, 1 buffer, 2 ghost shell, 3 outside
role[mesh] = 2
role[win] = 1
role[core] = 0
pos = np.where(win[None], xe, xl)                # evolved inside the window, 2LPT elsewhere

# ---- an Eulerian slab through the tile centre, 2 cells thick
zc = 0.5 * N * dx
sl = np.abs(pos[2] - zc) < 1.0 * dx
slab = dict(x=pos[0, sl].astype(np.float32), y=pos[1, sl].astype(np.float32), role=role[sl])


# ---- potentials
def cic(x, n, L, w=None):
    g = (x % L) / (L / n)
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    rho = np.zeros(n ** 3)
    wt = np.ones(x.shape[1]) if w is None else w
    for o in np.ndindex(2, 2, 2):
        ww = wt * np.prod([f[a] if o[a] else 1 - f[a] for a in range(3)], axis=0)
        idx = [(i0[a] + o[a]) % n for a in range(3)]
        rho += np.bincount((idx[0] * n + idx[1]) * n + idx[2], ww, n ** 3)
    return rho.reshape((n,) * 3)


def kernel(n, L, s=None):
    k = 2 * np.pi * np.fft.fftfreq(n, d=L / n)
    kz = 2 * np.pi * np.fft.rfftfreq(n, d=L / n)
    K2 = sum(a ** 2 for a in np.meshgrid(k, k, kz, indexing="ij"))
    K2[0, 0, 0] = 1.0
    Kk = -1.0 / K2 if s is None else -np.exp(-0.5 * K2 * s ** 2) / K2
    Kk[0, 0, 0] = 0.0
    return Kk


def conv(f, Kk):
    return np.fft.irfftn(np.fft.rfftn(f) * Kk, s=f.shape)


s_split = 1.8 * 4 * dx
bg = np.zeros((N,) * 3)
bg[g0:g1, g0:g1, g0:g1] = 1.0                    # the uniform background on the mesh (M1 in lc_convf)
rho_W = cic(pos[:, mesh], N, BOX) - bg
rho_LW = cic(xl[:, mesh], N, BOX) - bg
true = conv(cic(xe, N, BOX) - 1.0, kernel(N, BOX))
Phi_far = conv(cic(xl, N, BOX) - 1.0, kernel(N, BOX, s_split))


def open_conv(f, s=None):
    """zero-padded (2x box) convolution: free-space gravity of the mesh's own mass, no images inside the mesh."""
    P = np.zeros((2 * N,) * 3)
    P[:N, :N, :N] = f
    return conv(P, kernel(2 * N, 2 * BOX, s))[:N, :N, :N]


own = open_conv(rho_W)
Bk = Phi_far - open_conv(rho_LW, s_split)
tot = own + Bk
j = N // 2
avg = lambda f: f[:, j - 1:j + 2, j - 1:j + 2].mean((1, 2))
xs = (np.arange(N) + 0.5) * dx
prof = dict(x=xs, true=avg(true), own=avg(own), Bk=avg(Bk), tot=avg(tot))
cmask = (slice(c0, c0 + C),) * 3
# the potential is defined up to a harmonic gauge (the periodic truth's images vs the open tile's free space): compare FORCES
F = lambda f: np.stack(np.gradient(f, dx))
Ft, Fs = F(true), F(tot)
err = float(np.sqrt(np.mean(((Fs - Ft)[(slice(None),) + cmask]) ** 2) / np.mean(Ft[(slice(None),) + cmask] ** 2)))
err_own = float(np.sqrt(np.mean(((F(own) - Ft)[(slice(None),) + cmask]) ** 2) / np.mean(Ft[(slice(None),) + cmask] ** 2)))
print(f"[bc] core force rms rel error: tile (own + B) {err:.3e}; own mass alone {err_own:.3e}")

np.savez_compressed(HERE / "data" / "bc_tile.npz", dx=dx, box=BOX, N=N, C=C, B=B, G=G, c0=c0, s_split=s_split,
                    slab_x=slab["x"], slab_y=slab["y"], slab_role=slab["role"], **{f"prof_{k}": v for k, v in prof.items()},
                    core_force_err=err, core_force_err_own=err_own)
print("[bc] saved; slab particles by role:", np.bincount(slab["role"], minlength=4))
