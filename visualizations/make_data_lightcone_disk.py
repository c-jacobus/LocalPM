"""Data for the radial light-cone disk (visualizations/Visualizations.ipynb): ONE Lagrangian sheet through the production DiffPM
lightcone mosaic, observer at the corner of a 5 x 5 Gpc/h plane.

    python visualizations/make_data_lightcone_disk.py          (from the repo root, ONE A100-80GB; ~10 min incl. compiles)

The model is the production configuration, unchanged: diffpm.presets.tile(512) -- 512 per Gpc/h (dx 1.953 Mpc/h), 1x convf force,
8 BullFrog steps from 2LPT at a = 0.1, FFT-free 3-level ICs, CAMB spectrum, Hermite crossing with the chunk-wise stop -- on a
5 x 5 x 1 mosaic of C = 512 tiles (B = G = 16), i.e. a 5 x 5 x 1 Gpc/h periodic prior domain. Two things are done from OUTSIDE the
engine, by wrapping the per-tile forward (the engine itself is not modified):

  * the observer is moved from the mosaic's centre (the engine's placement) to the corner (x, y) = (0, 0), keeping its z
    (the mid-plane of the slab). The per-tile observer is an ARGUMENT of the tile forward, so shifting it is exact: crossing,
    the chunk-wise stop and its B_k epoch skip all see the moved observer. The ICs and the long-range source do not depend on it.
  * from each tile only the core-owned particles of the Lagrangian mid-plane (q_z = 250 Mpc/h, the observer's plane) are kept:
    their 3-D crossing positions x_l and crossing growth factor D_l. Particles beyond chi(a = 0.1) = 6318 Mpc/h never cross (the
    plane's far corner reaches 7071): the engine's "never crossed" count is zeroed for them, and they are flagged (D_l = 0); the
    figure only shows r <= 5000.

Writes the sheet (2560^2 particles, ~100 MB) to $VIS_BULK (default /pscratch/sd/c/cjacobus/hyppm_runs/visualizations/) and the
calibration record to visualizations/data/lightcone_disk_calib.json. Absolute, dimensional checks (CLAUDE.md READ FIRST) are printed
and asserted BEFORE anything is saved: std(eps), the linear field's cell-scale rms and sigma_8 against this grid's band-limited
prediction from the CAMB table, and the evolved low-z light cone's sigma / skewness / max.
"""
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO / "investigations")
OUT = REPO / "visualizations" / "data"
OUT.mkdir(parents=True, exist_ok=True)
BULK = Path(os.environ.get("VIS_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/visualizations"))
BULK.mkdir(parents=True, exist_ok=True)

import numpy as np
import diffpm
import diffpm.presets
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
from diffpm.power import PowerSpectrum

NT = int(os.environ.get("VIS_TILES", 5))          # tiles per side (C = 512 = 1 Gpc/h each)
SEED = int(os.environ.get("VIS_SEED", 0))
cfg = diffpm.presets.tile(512, tracer="none", core=512, allocator="platform")
# 25 tiles on ONE GPU: the facade's LH_DEVCACHE=full keeps every tile's IC windows resident (~218 GiB here, OOM); "lite" -- the
# engine's mode for memory-bound GPUs -- regenerates each tile's windows on the GPU when it is used. Same arithmetic.
import diffpm.model as _DM
_ee = _DM.engine_env
_DM.engine_env = lambda *a, **k: {**_ee(*a, **k), "LH_DEVCACHE": "lite"}
m = diffpm.Model(cfg, tiles=NT)
import jax
import jax.numpy as jnp

M = m._m
C, B, dx = cfg.core, cfg.B, cfg.dx
L = M["L"]
assert L == C + 2 * B, (L, C, B)
shape = M["shape"]
assert shape == (NT * C, NT * C, C), shape
obs_engine = np.asarray(M["obs"], np.float64)
obs_new = np.array([0.0, 0.0, obs_engine[2]])
shift = jnp.asarray(obs_new - obs_engine, jnp.float32)
k_mid = C // 2                                     # Lagrangian mid-plane (global z index), q_z = 250 Mpc/h = the observer's z
assert abs(k_mid * dx - obs_engine[2]) < 1e-3, (k_mid * dx, obs_engine)
chunks = M["chunks"]
print(f"[vis] {NT} x {NT} tiles of C = {C} (+{B}), prior domain {shape}; observer engine {obs_engine} -> {obs_new}", flush=True)

# ---- the per-tile forward, wrapped: moved observer, mid-plane sheet kept, miss count zeroed (see module doc) ----------------------
fwd_fn = M["forward"]
LC = fwd_fn.__closure__[fwd_fn.__code__.co_freevars.index("LC")].cell_contents
orig = LC["fwd"]
sheet = {}
calls = [0]


def wrapped(P1, P2, DLw, pw, q, own, ob, key, *rest):
    out = orig(P1, P2, DLw, pw, q, own, ob + shift, key, *rest)
    i = calls[0]
    calls[0] += 1
    c = chunks[i]
    kl = B + k_mid - c[2] * C
    xl = out[4].reshape(L, L, L, 3)[B:B + C, B:B + C, kl]
    Dl = out[6].reshape(L, L, L)[B:B + C, B:B + C, kl]
    org = np.array([(c[0] * C - B) * dx, (c[1] * C - B) * dx, (c[2] * C - B) * dx], np.float64)
    sheet[c[:2]] = (np.asarray(xl, np.float64) + org, np.asarray(Dl, np.float64))
    nmiss = int(np.asarray(out[9]).sum())
    print(f"[vis] tile {i + 1}/{len(chunks)} {c}: {nmiss} particles beyond the a = 0.1 shell", flush=True)
    out = list(out)
    out[9] = jnp.zeros_like(out[9])
    return tuple(out)


LC["fwd"] = wrapped
eps = m.noise(SEED)
t0 = time.time()
out, mat = m.forward(eps)
print(f"[vis] forward {time.time() - t0:.1f} s", flush=True)
assert calls[0] == len(chunks)

X = np.zeros((NT * C, NT * C, 3), np.float32)
Dl = np.zeros((NT * C, NT * C), np.float32)
for (cx, cy), (x_, d_) in sheet.items():
    X[cx * C:(cx + 1) * C, cy * C:(cy + 1) * C] = x_
    Dl[cx * C:(cx + 1) * C, cy * C:(cy + 1) * C] = d_

# ---- absolute, dimensional checks (never ratios) ---------------------------------------------------------------------------------
cosmo = Cosmology(QUIJOTE_FIDUCIAL)
pk = PowerSpectrum.load(str(REPO / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz"))
e_h = np.asarray(eps, np.float64)
try:
    dLc = np.asarray(M["last"]["dL_pairs"][0][1], np.float64).reshape(-1, C, C, C)[0]
except Exception as e_:
    print("[vis] no delta_L core for the sigma_8 check:", e_, flush=True)
    dLc = None


def band_sigma(R=None, n=96):
    """this grid's band-limited prediction: sigma^2 = int_{|k_i| < pi / dx} d^3k / (2 pi)^3 P(k) W_R(k)^2 (midpoint rule)."""
    kn = np.pi / dx
    k1 = (np.arange(n) + 0.5) / n * kn
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    W = 1.0 if R is None else 3 * (np.sin(K * R) - K * R * np.cos(K * R)) / (K * R) ** 3
    return float(np.sqrt(8 * (kn / n) ** 3 * np.sum(pk(K) * W ** 2) / (2 * np.pi) ** 3))


def sigma_R_field(d, R=8.0):
    n = d.shape[0]
    k = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    kz = 2 * np.pi * np.fft.rfftfreq(n, d=dx)
    K = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    K[0, 0, 0] = 1e-9
    W = 3 * (np.sin(K * R) - K * R * np.cos(K * R)) / (K * R) ** 3
    return float(np.sqrt(np.mean(np.fft.irfftn(np.fft.rfftn(d) * W, s=d.shape) ** 2)))


calib = dict(std_eps=float(e_h.std()), sigma8_table=float(pk.sigma_R(8.0)))
if dLc is not None:
    calib.update(std_deltaL_cell=float(dLc.std()), std_deltaL_cell_pred=band_sigma(),
                 sigma8_field=sigma_R_field(dLc), sigma8_pred_band=band_sigma(8.0))
# the evolved light cone near the observer (r < 600 Mpc/h, z < 0.21): the engine's own matter deposit around the MOVED observer
mh = np.asarray(mat, np.float32)
nb = int(600 / dx)
iz0 = int(obs_engine[2] / dx)
sub = mh[:nb, :nb, max(iz0 - nb, 0):iz0 + nb]
ii = (np.arange(nb) + 0.5) * dx
zz = (np.arange(max(iz0 - nb, 0), min(iz0 + nb, shape[2])) + 0.5) * dx - obs_engine[2]
rr = np.sqrt(ii[:, None, None] ** 2 + ii[None, :, None] ** 2 + zz[None, None, :sub.shape[2]] ** 2)
inner = sub[(rr > 100) & (rr < 600)]
dm = inner / inner.mean() - 1.0
dm_c = dm - dm.mean()
calib.update(sigma_delta_lowz=float(dm.std()), skew_delta_lowz=float((dm_c ** 3).mean() / (dm_c ** 2).mean() ** 1.5),
             max_delta_lowz=float(dm.max()), frac_gt10_lowz=float((dm > 10).mean()))
r_sheet = np.hypot(X[..., 0], X[..., 1])
found = Dl > 0
calib.update(sheet_found_in_disk=float(found[r_sheet <= 5000].mean()), rms_disp_inplane=float(np.sqrt(np.mean(
    (X[..., :2] - np.stack(np.meshgrid(np.arange(NT * C) * dx, np.arange(NT * C) * dx, indexing="ij"), -1))[found] ** 2) * 2)),
    observer=obs_new.tolist(), tiles=NT, C=C, B=B, dx=dx, seed=SEED, steps=cfg.steps, a_ini=cfg.a_ini)
print("[calib]", json.dumps(calib), flush=True)
assert 0.99 < calib["std_eps"] < 1.01
if dLc is not None:
    assert abs(calib["sigma8_field"] / calib["sigma8_pred_band"] - 1) < 0.05, "sigma_8 off this grid's band-limited prediction"
    assert abs(calib["std_deltaL_cell"] / calib["std_deltaL_cell_pred"] - 1) < 0.15, "cell-scale linear rms off linear theory"
assert calib["skew_delta_lowz"] > 5.0 and calib["max_delta_lowz"] > 100, "low-z light cone is not nonlinear: amplitude bug?"
assert calib["sheet_found_in_disk"] == 1.0, "a particle inside the disk never crossed"

a_of_D = lambda D: np.interp(D, cosmo.Dplus(np.linspace(0.05, 1, 4000)), np.linspace(0.05, 1, 4000))
np.savez(BULK / "lightcone_disk_sheet.npz", x=X, D=Dl, dx=dx, C=C, NT=NT, observer=obs_new,
         a_grid=np.linspace(0.05, 1, 4000), D_grid=cosmo.Dplus(np.linspace(0.05, 1, 4000)))
(OUT / "lightcone_disk_calib.json").write_text(json.dumps(calib, indent=1))
m.write_record(OUT / "lightcone_disk_record.json")
print(f"[vis] wrote {BULK / 'lightcone_disk_sheet.npz'} and {OUT / 'lightcone_disk_calib.json'}", flush=True)
