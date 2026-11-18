"""Data for diagram 1 (pipeline thumbnails) and diagram 5 (force levels): ONE DiffPM tile, run on the CPU.

    JAX_PLATFORMS=cpu python diagrams/make_data_engine.py          (from the repo root; ~5-10 min on 128 cores)

Writes diagrams/data/engine_tile.npz and diagrams/data/force_levels.json. The fields are the production model's own stages
(diffpm.Model, 512 per Gpc/h, 1x convf, 8 BullFrog steps from 2LPT at a = 0.1, HEFT + potential FoG), on a C = 128 tile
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
cfg = diffpm.presets.tile(512, tracer="heft", core=C, allocator="platform")
m = diffpm.Model(cfg)
import jax

eps = m.noise(0)
ic = m.ic_stage(eps)
out, mat = m.forward(eps)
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
np.savez_compressed(OUT / "engine_tile.npz", eps=eps[:, :, k], deltaL=dLc[..., k], psi1=p1c[..., k], matter=dm[:, :, k - 2:k + 2].mean(-1),
                    galaxy=out[:, :, k - 2:k + 2].mean(-1) if out.ndim == 3 else out[0][:, :, k - 2:k + 2].mean(-1),
                    dx=cfg.dx, C=C, calib=json.dumps(calib))

# ---- the production force layout at C = 512 (diagram 5): the engine's own constants, the same calls lc_convf.build makes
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
