"""Data for the pipeline diagram (thumbnails) and the U-Net diagram (force levels): ONE DiffPM tile, run on the CPU.

    JAX_PLATFORMS=cpu python diagrams/make_data_engine.py          (from the repo root; ~5-10 min on 128 cores)

Writes diagrams/data/engine_tile.npz (incl. matter_sheet: the phase-sheet density of the tile's mid-plane Lagrangian sheet, from
its crossing positions, 4x the mesh -- the pipeline's delta_m picture) and diagrams/data/force_levels.json. The fields are the production model's own stages
(diffpm.Model, 512 per Gpc/h, 1x convf, 8 BullFrog steps from 2LPT at a = 0.1, dark matter only), on a C = 128 tile
(250 Mpc/h) so the run fits a CPU. Absolute calibration (CLAUDE.md READ FIRST) is printed and asserted before anything is saved.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO / "investigations")
OUT = REPO / "diagrams" / "data"
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np
import diffpm
import diffpm.presets

C = int(os.environ.get("DG_CORE", 128))
cfg = diffpm.presets.tile(512, tracer="none", core=C, allocator="platform")      # dark matter only (no galaxy layer in the figure)
m = diffpm.Model(cfg)
import jax

# the tile's Lagrangian mid-plane sheet, for the delta_m picture: the per-tile forward is wrapped from OUTSIDE the engine (as
# visualizations/make_data_lightcone_disk.py does; the engine is not modified) and the 3-D crossing positions x_l of the mid-plane
# particles kept -- the whole open mesh (core + buffer + ghost shell), so particles that moved into the core from outside it are there
M_ = m._m
Bw, Lw = cfg.B, M_["L"]
fwd_fn = M_["forward"]
LC_ = fwd_fn.__closure__[fwd_fn.__code__.co_freevars.index("LC")].cell_contents
orig_fwd = LC_["fwd"]
SHEET = {}


def wrapped(P1, P2, DLw, pw, q, own, ob, key, *rest):
    o_ = orig_fwd(P1, P2, DLw, pw, q, own, ob, key, *rest)
    SHEET["x"] = np.asarray(o_[4], np.float64).reshape(Lw, Lw, Lw, 3)[:, :, Bw + C // 2] - Bw * cfg.dx   # core frame: core = [0, C dx)
    return o_


LC_["fwd"] = wrapped
eps = m.noise(0)
ic = m.ic_stage(eps)
out, mat = m.forward(eps)
LC_["fwd"] = orig_fwd
eps, out, mat = (np.asarray(a, np.float64) for a in (eps, out, mat))

# the IC stage's windows: per tile group (psi_1, psi_2, delta_L), each wider than the core. Found by shape, not by position, so a
# change in the container layout cannot silently swap fields: psi_* are (..., 3, n, n, n), delta_L (..., n, n, n) with n >= C.
leaves = [np.asarray(a) for a in jax.tree_util.tree_leaves(ic[0] if isinstance(ic, tuple) else ic)]
for a in leaves:
    print("[ic] leaf", a.shape, a.dtype, flush=True)
# psi_1, psi_2: per particle (1, n^3, 3) on the open mesh (window + ghost shell) in lattice order; delta_L: (1, n, n, n) on the window
vec = [a for a in leaves if a.ndim == 3 and a.shape[-1] == 3]
sca = [a for a in leaves if a.ndim == 4 and min(a.shape[-3:]) >= C]
nm = round(vec[0].shape[1] ** (1 / 3))
assert nm ** 3 == vec[0].shape[1], vec[0].shape
psi1, psi2 = (np.moveaxis(v[0].reshape(nm, nm, nm, 3), -1, 0).astype(np.float64) for v in vec[:2])
dL = sca[0][0].astype(np.float64) if sca else None
print("[ic] psi1", psi1.shape, "psi2", psi2.shape, "delta_L", None if dL is None else dL.shape, flush=True)


def core(a, n=C):
    """centre crop of the last three axes to the core (the windows are symmetric about it)."""
    a = a.reshape((-1,) + a.shape[-3:])[0] if a.ndim > 4 else a
    sl = tuple(slice((s - n) // 2, (s - n) // 2 + n) for s in a.shape[-3:])
    return a[(Ellipsis,) + sl]


p1c, p2c = core(psi1), core(psi2)
# delta_L of the core: -div psi_1 if the stage does not hand it out on its own (central differences, one cell)
dLc = core(dL) if dL is not None else -sum(onp_grad for onp_grad in (np.gradient(p1c[i], cfg.dx, axis=i) for i in range(3)))
dm = mat / mat.mean() - 1.0


def skew(x):
    x = x - x.mean()
    return float((x ** 3).mean() / (x ** 2).mean() ** 1.5)


# ---- absolute, dimensional checks (never ratios): linear field at the cell scale and the evolved field's non-Gaussianity
calib = dict(std_eps=float(eps.std()), std_deltaL_cell=float(dLc.std()), rms_psi1=float(np.sqrt((p1c ** 2).mean())),
             sigma_delta=float(dm.std()), skew_delta=skew(dm), max_delta=float(dm.max()), frac_gt10=float((dm > 10).mean()))
print("[calib]", json.dumps(calib), flush=True)
assert 0.9 < calib["std_eps"] < 1.1
assert calib["skew_delta"] > 2.0 and calib["max_delta"] > 50, "evolved field is not a z ~ 0 field: amplitude bug?"

k = C // 2
# delta_m's picture: the phase-sheet density (visualizations/phase_sheet.py) of the mid-plane sheet at 4x the mesh (512^2 at C = 128;
# 10 x 10 sub-particles per lattice cell), on the core's extent. Rendering only: the model's matter field is its CIC deposit (`matter`).
sys.path.insert(0, str(REPO / "visualizations"))
from phase_sheet import sheet_density
Xm = SHEET["x"][..., :2]
sheet_m = sheet_density(Xm, np.isfinite(Xm).all(-1), (0.0, C * cfg.dx, 0.0, C * cfg.dx), (4 * C, 4 * C), n_r=10, dx=cfg.dx)
calib.update(sheet_mean=float(sheet_m.mean()), sheet_max=float(sheet_m.max()))
print("[calib] phase sheet: mean rho %.4f (1 = mass conserved), max %.0f" % (sheet_m.mean(), sheet_m.max()), flush=True)
assert abs(sheet_m.mean() - 1.0) < 0.05 and sheet_m.max() > 50, "phase-sheet density not a z ~ 0 sheet / mass not conserved"
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
D2_1 = float(Cosmology(QUIJOTE_FIDUCIAL).D2plus(np.array([1.0]))[0])     # x = q + D psi_1 + D2 psi_2 at a = 1
np.savez_compressed(OUT / "engine_tile.npz", eps=eps[:, :, k], deltaL=dLc[..., k], psi1=p1c[..., k], psi2=p2c[..., k], D2_1=D2_1, matter=dm[:, :, k - 2:k + 2].mean(-1), matter_sheet=sheet_m.astype(np.float32),
                    dx=cfg.dx, C=C, calib=json.dumps(calib))

# ---- the production force layout at C = 512 (the U-Net diagram): the engine's own constants, the same calls lc_convf.build makes
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm.gravity.split import short_range_gsum as sg, multilevel_conv as MLC
DX, FC, HCW = LH.DX, LH.FC, LH.HCW
P = diffpm.presets.tile(512)
Lp = P.core + 2 * P.B + 2 * P.G
nwin = Lp // FC + 2 * HCW
sd, sinfo = sg.fit_kernel_potential(1.8, DX)
_, si = sg.make_open_multilevel(sd, Lp)
SIG_A = 2.0 * DX
Sg, Wg = MLC.tail_gaussians(float(np.sqrt((1.8 * FC * DX) ** 2 - SIG_A ** 2)), nwin * FC * DX)
_, fi = MLC.make(nwin, FC * DX, Sg, Wg)
strip = lambda d: {a: b for a, b in d.items() if not callable(b)}
rec = dict(dx=DX, FC=FC, HCW=HCW, Lp=Lp, nwin=nwin, sigma_split=1.8 * FC * DX, sigma_aa=SIG_A,
           short=dict(sigmas=sinfo["sigmas"], coeffs=sinfo["coeffs"], err_avg=sinfo["err_avg"], err_all=sinfo["err_all"]),
           short_levels=strip(si), tail=dict(sigmas=list(map(float, Sg)), weights=list(map(float, Wg))), tail_levels=strip(fi))
(OUT / "force_levels.json").write_text(json.dumps(rec, indent=1, default=float))
print("[force]", json.dumps(dict(nwin=nwin, short=strip(si), tail=strip(fi)), default=float), flush=True)
