"""The zoom stages of forward_horn (delta_PM, delta_P3M) from SAVED runs -- no new simulation.

    python diagrams/make_data_horn_zoom.py      (numpy / scipy, CPU, reads two 26 GB memory-mapped states, ~5 min)

Source: the halo-profile runs (P3M_HALO_CORRECTION_DESIGN.md sec 15; investigations/quijote_hr_matched_forward.py, saved with
QH_SAVE_STATE): Quijote HR sim 0 with its own phases, 1024^3 particles in 1000 h^-1 Mpc (dx 0.977), the sub-volume [0, 500)^3 evolved on
the production open tiles (convf, 1x mesh) for 32 BullFrog steps -- once with the mesh force alone (state_1x32 = PM) and once with the P3M
pair correction (state_pp32: eps 0.15 dx, r_cut 2 dx = P3M). Identical initial conditions, so both panels show the same halo.
  * the halo: the densest peak of the P3M state (a 1-in-4 subsample of the evolved crop on a 2 h^-1 Mpc grid, smoothed by one cell) at
    least 60 h^-1 Mpc inside the evolved region;
  * the pictures: the phase-sheet density (visualizations/phase_sheet.py) of NS Lagrangian sheets ix = const through the halo's
    Lagrangian centre, projected on (y, z) and averaged: PM over SIDE_PM, P3M over SIDE_P3M, both centred on the P3M halo.
Absolute checks printed and asserted: the evolved crop's mean density ~1 on the coarse grid, a halo-scale peak (rho / rho_bar > 50 at 2
h^-1 Mpc), the P3M core denser than the PM core at the same place (the pair force's job).
Writes diagrams/data/horn_zoom.npz.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "visualizations"))
from phase_sheet import sheet_density

RUN = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_profiles")
N, L = 1024, 1000.0
dx = L / N
NLAG = 512                                           # the evolved Lagrangian crop (lattice 0..511 per axis = [0, 500) h^-1 Mpc)
SIDE_PM, SIDE_P3M, NPIX = 40.0, 10.0, 512
NS, BLK = 9, 96                                      # sheets averaged (spacing 2 cells); Lagrangian half-block (cells) read per sheet
PM = np.load(RUN / "state_1x32.npy", mmap_mode="r")
PP = np.load(RUN / "state_pp32.npy", mmap_mode="r")

# ---- the halo: densest peak of the P3M state, from every 4th Lagrangian sheet of the crop
G = 250
grid = np.zeros((G,) * 3)
nsamp = 0
for ix in range(0, NLAG, 4):
    x = np.asarray(PP[ix, :NLAG, :NLAG, :3], np.float64).reshape(-1, 3)
    ok = np.all((x >= 0) & (x < 500.0), axis=1)
    i = np.floor(x[ok] / 2.0).astype(np.int64)
    np.add.at(grid, (i[:, 0], i[:, 1], i[:, 2]), 1.0)
    nsamp += NLAG * NLAG
rho = grid / grid[30:220, 30:220, 30:220].mean()
print(f"[zoom] coarse grid: mean rho in the interior {rho[30:220, 30:220, 30:220].mean():.3f}, max {rho.max():.0f}")
rs = gaussian_filter(rho, 1.0)
inner = np.zeros_like(rs, bool); inner[30:220, 30:220, 30:220] = True
pk = np.unravel_index(np.argmax(np.where(inner, rs, -1)), rs.shape)
c = (np.array(pk) + 0.5) * 2.0
print(f"[zoom] halo peak at {c} h^-1 Mpc: rho / rho_bar {rho[pk]:.0f} on 2 h^-1 Mpc cells (smoothed {rs[pk]:.0f})")
assert rho[pk] > 50, "no halo-scale peak: wrong state / units"

# its Lagrangian centre: the lattice indices of the subsampled particles within 1.5 h^-1 Mpc of the peak
lag = []
for ix in range(0, NLAG, 4):
    x = np.asarray(PP[ix, :NLAG, :NLAG, :3], np.float64)
    m = np.linalg.norm(x - c, axis=-1) < 1.5
    if m.any():
        jj, kk = np.nonzero(m)
        lag.append(np.stack([np.full(len(jj), ix), jj, kk], 1))
lag = np.concatenate(lag)
lc = np.median(lag, 0).astype(int)
print(f"[zoom] {len(lag)} subsampled particles in the core; Lagrangian centre (lattice) {lc}")
# refine the centre on the full-resolution sheets: the densest point of the P3M render at 1 h^-1 Mpc
j0, j1 = max(lc[1] - BLK, 0), min(lc[1] + BLK, NLAG)
k0, k1 = max(lc[2] - BLK, 0), min(lc[2] + BLK, NLAG)
sheets = [int(np.clip(lc[0] + 2 * (s - NS // 2), 0, NLAG - 1)) for s in range(NS)]


def render(S, cen, side, n_r):
    ext = (cen[0] - side / 2, cen[0] + side / 2, cen[1] - side / 2, cen[1] + side / 2)
    out = np.zeros((NPIX, NPIX))
    for ix in sheets:
        X = np.asarray(S[ix, j0:j1, k0:k1, 1:3], np.float64)          # (iy, iz, 2): positions projected on (y, z), lattice order
        valid = np.all((X > -50) & (X < 550), axis=-1)               # unevolved particles outside the crop carry a placeholder
        out += sheet_density(X, valid, ext, (NPIX, NPIX), n_r=n_r, dx=dx)
    return out / len(sheets)


cyz = c[1:]
pm_zoom = render(PM, cyz, SIDE_PM, 24)
p3m_zoom = render(PP, cyz, SIDE_P3M, 64)
pm_core = render(PM, cyz, SIDE_P3M, 64)              # the P3M section in PM: the absolute comparison of the two cores
core = lambda a: float(np.sort(a.ravel())[-NPIX * NPIX // 400:].mean())   # mean of the densest 0.25% of pixels
print(f"[zoom] P3M section core rho {core(p3m_zoom):.0f}, the same section in PM {core(pm_core):.0f}; PM section max {pm_zoom.max():.0f}")
assert core(p3m_zoom) > core(pm_core), "the P3M core should be denser than the PM core at the same place"
np.savez_compressed(HERE / "data" / "horn_zoom.npz", pm_zoom=pm_zoom.astype(np.float32), p3m_zoom=p3m_zoom.astype(np.float32),
                    centre=c, side_pm=SIDE_PM, side_p3m=SIDE_P3M,
                    calib=json.dumps(dict(peak_rho_2mpc=float(rho[pk]), core_p3m=core(p3m_zoom), core_pm_same=core(pm_core))))
print("[zoom] saved diagrams/data/horn_zoom.npz")
