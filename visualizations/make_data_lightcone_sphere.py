"""Data for the cut-open light-cone sphere (visualizations/Visualizations.ipynb): the production DiffPM light cone of the SAME
5 x 5 x 1 Gpc/h periodic mosaic as the disk (make_data_lightcone_disk.py: same model, same seed), duplicated periodically to fill a
10 x 10 x 10 Gpc/h volume around an observer at its centre, and sliced along three surfaces:

  * the outer shell r = R_SHELL (5000 h^-1 Mpc), on an equirectangular (longitude, latitude) map;
  * the two faces of a cut-away quarter, x > 0, y < 0 removed (camera at front-right = +x, -y): the plane x = 0 for y < 0 and the
    plane y = 0 for x > 0, each a half disk of radius R_SHELL, on (y, z) and (x, z) maps.

    python visualizations/make_data_lightcone_sphere.py            (from the repo root; one GPU per process, see the sbatch)
    VIS_RANK=r VIS_NRANK=n     replicas are split over n processes (one GPU each); each writes a partial map file
    VIS_MERGE=1                sum the partial maps (host only), absolute checks, write the final maps
    VIS_DRY=1                  count the (tile, replica) evaluations and exit (no GPU work)

Duplication. The mosaic is a periodic 5 x 5 x 1 Gpc/h box, so the 10^3 volume is 2 x 2 x 11 copies of it (z: 11 copies of 1 Gpc/h
cover [-5, 5] Gpc/h around an observer at the slab's mid-plane). A copy's light cone differs from another's only through where the
observer sits relative to it, so copy (i, j, k) is the base box with the observer at O_eff = (-5000 i, -5000 j, 500 - 1000 k) in base
coordinates: the SAME evolved tiles, the light-cone crossing redone for each observer. The per-tile observer is an ARGUMENT of the
tile forward (the disk script's trick), so one forward of the model is run and, inside the wrapped tile forward, each tile is called
once per copy whose relative position reaches one of the three surfaces (the ICs, the long-range source and the tile windows are
computed once). Structure repeats every 1 Gpc/h in z and 5 Gpc/h in x, y: it is the same universe seen at other look-back times.

Slicing = a 3-D phase-sheet deposit: the light-cone map q -> x_l(q) of each tile's core is interpolated (Catmull-Rom, 4^3
neighbours) at n_r^3 sub-points per Lagrangian cell, each of mass 1 / n_r^3 particle; sub-points within T_SLICE / 2 of a surface are
CIC-deposited on its map, rho / rho_bar = mass dx^3 / (pixel area x T_SLICE). Only cells whose 8 corner particles straddle a surface
are interpolated (a cheap pre-selection on the GPU).

Absolute, dimensional checks (CLAUDE.md READ FIRST), asserted before the final maps are written: std(eps) and sigma_8 of the linear
field against this grid's band-limited prediction (rank 0, during the run); at the merge, the mean density of every map (the mass
normalisation; ~1) and the low-z face slice's skewness / max (r < 600 h^-1 Mpc: must be strongly non-linear).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = REPO / "visualizations" / "data"
OUT.mkdir(parents=True, exist_ok=True)
BULK = Path(os.environ.get("VIS_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/visualizations"))
BULK.mkdir(parents=True, exist_ok=True)

NT = int(os.environ.get("VIS_TILES", 5))          # tiles per side of the base mosaic (C = 512 = 1 Gpc/h each)
SEED = int(os.environ.get("VIS_SEED", 0))         # 0 = the disk's realisation
R = float(os.environ.get("VIS_R", 5000.0))        # h^-1 Mpc, the shell radius (and the faces' radius)
T = float(os.environ.get("VIS_T", 3.0))           # h^-1 Mpc, slice thickness (the B-spline normal kernel's half-support; see kern)
NR = int(os.environ.get("VIS_NR", 4))             # sub-points per Lagrangian cell per axis
NLON = int(os.environ.get("VIS_NLON", 12288))     # shell map: longitude x latitude pixels (2.56 h^-1 Mpc at the equator, R = 5000)
NLAT = NLON // 2
NF = int(os.environ.get("VIS_NF", 2048))          # face maps: NF (radial, [0, R]) x 2 NF (z, [-R, R]) pixels (2.44 h^-1 Mpc)
RANK, NRANK = int(os.environ.get("VIS_RANK", 0)), int(os.environ.get("VIS_NRANK", 1))
TAG = os.environ.get("VIS_TAG", "lightcone_sphere")
C_GPC = 1000.0
LBOX = NT * C_GPC                                 # the base box's side in x, y (h^-1 Mpc); z: C_GPC
Z0 = C_GPC / 2                                    # the observer's z in the base box (the slab's mid-plane, as for the disk)
PAD = 60.0                                        # h^-1 Mpc, tile-bbox padding for particle displacements (tile selection)
SLACK = 2.0                                       # h^-1 Mpc, cell pre-selection slack (Catmull-Rom overshoot)

# ---- the copies and which (tile, copy) pairs reach a surface ----------------------------------------------------------------
NX = int(np.ceil(R / LBOX))                       # copies per side in x, y
KZ = int(np.ceil((R - Z0) / C_GPC + 1e-9))
# one copy beyond each side as well: the shell slab |r - R| < T / 2 crosses into the next copy where it touches a copy boundary
# (x = -R, y = +R, ...); without them the shell loses mass there (seen: mean density 0.27 at x = -R, 2026-11-20). VIS_COPIES=extra
# runs only the copies the first version (range(-NX, NX)) left out, into parts numbered from 10.
COPIES = [(i, j, k) for i in range(-NX - 1, NX + 1) for j in range(-NX - 1, NX + 1) for k in range(-KZ - 1, KZ + 2)]
if os.environ.get("VIS_COPIES") == "extra":
    COPIES = [cp for cp in COPIES if not (-NX <= cp[0] < NX and -NX <= cp[1] < NX and -KZ <= cp[2] <= KZ)]


def obs_eff(cp):
    i, j, k = cp
    return np.array([-LBOX * i, -LBOX * j, Z0 - C_GPC * k])


def needs(c, cp):
    """(shell, face_x, face_y): does tile c (base-box indices) of copy cp reach the shell / the x = 0 face (y < 0) / the y = 0 face
    (x > 0), with PAD of displacement, inside r <= R?"""
    lo = np.array([c[0] * C_GPC, c[1] * C_GPC, 0.0]) - obs_eff(cp) - PAD
    hi = lo + C_GPC + 2 * PAD
    dmin = np.linalg.norm(np.maximum(0, np.maximum(lo, -hi)))
    dmax = np.linalg.norm(np.maximum(np.abs(lo), np.abs(hi)))
    in_cut = lo[0] > 0 and hi[1] < 0                   # whole bbox inside the removed quarter
    shell = dmin <= R + T and dmax >= R - T and not in_cut
    fx = lo[0] <= T and hi[0] >= -T and lo[1] < 0 and dmin <= R + T
    fy = lo[1] <= T and hi[1] >= -T and hi[0] > 0 and dmin <= R + T
    return shell, fx, fy


def plan(chunks):
    """per tile: the copies this rank evaluates on it. Pairs are dealt to ranks greedily by count, copy by copy."""
    pairs = {cp: [ti for ti, c in enumerate(chunks) if any(needs(c, cp))] for cp in COPIES}
    load = [0] * NRANK
    mine = {ti: [] for ti in range(len(chunks))}
    for cp in sorted(pairs, key=lambda cp: -len(pairs[cp])):
        r = int(np.argmin(load))
        load[r] += len(pairs[cp])
        if r == RANK:
            for ti in pairs[cp]:
                mine[ti].append(cp)
    return mine, load, sum(len(v) for v in pairs.values())


def merge():
    parts = sorted(BULK.glob(f"{TAG}_part*.npz"))
    assert parts, "no partial maps"
    acc = None
    for p in parts:
        d = np.load(p)
        if acc is None:
            acc = {k: d[k].astype(np.float64) for k in ("shell", "fx", "fy")}
            meta = {k: d[k] for k in d.files if k not in ("shell", "fx", "fy")}
        else:
            for k in acc:
                acc[k] += d[k]
    dx = float(meta["dx"])
    nlat, nlon = acc["shell"].shape
    lat = (np.arange(nlat) + 0.5) / nlat * np.pi - np.pi / 2
    area = np.broadcast_to(R * R * np.cos(lat)[:, None] * (2 * np.pi / nlon) * (np.pi / nlat), (nlat, nlon))
    shell = acc["shell"] * dx ** 3 / area             # the normal kernel has unit integral (1 / length)
    nz_, nr_ = acc["fx"].shape                      # axis 0 = z in [-R, R], axis 1 = distance from the z axis in [0, R]
    fa = (R / nr_) * (2 * R / nz_)
    fx, fy = (acc[k] * dx ** 3 / fa for k in ("fx", "fy"))
    # absolute checks
    rr = (np.arange(nr_) + 0.5) / nr_ * R
    zz = (np.arange(nz_) + 0.5) / nz_ * 2 * R - R
    RR = np.hypot(zz[:, None], rr[None, :])
    keep_shell = ~((np.cos((np.arange(nlon) + 0.5) / nlon * 2 * np.pi - np.pi) > 0) & (np.sin((np.arange(nlon) + 0.5) / nlon * 2 * np.pi - np.pi) < 0))
    calib = json.loads(Path(meta["calib_path"].item()).read_text()) if "calib_path" in meta else {}
    calib.update(
        mean_shell=float((shell * area)[:, keep_shell].sum() / area[:, keep_shell].sum()),
        mean_face_x=float(fx[RR < R - 50].mean()), mean_face_y=float(fy[RR < R - 50].mean()))
    low = np.r_[fx[(RR > 100) & (RR < 600)], fy[(RR > 100) & (RR < 600)]] - 1.0
    lc = low - low.mean()
    calib.update(sigma_delta_lowz_slice=float(low.std()), skew_delta_lowz_slice=float((lc ** 3).mean() / (lc ** 2).mean() ** 1.5),
                 max_delta_lowz_slice=float(low.max()), frac_gt10_lowz_slice=float((low > 10).mean()),
                 R=R, T=T, n_r=NR, copies=len(COPIES) if os.environ.get("VIS_COPIES") != "extra" else None, tiles=NT, seed=SEED, dx=dx, parts=len(parts))
    print("[calib]", json.dumps(calib), flush=True)
    for k in ("mean_shell", "mean_face_x", "mean_face_y"):
        assert abs(calib[k] - 1) < 0.05, f"{k} = {calib[k]:.4f}: mass normalisation of the slice is off"
    assert calib["skew_delta_lowz_slice"] > 5 and calib["max_delta_lowz_slice"] > 100, "low-z slice is not non-linear: amplitude bug?"
    np.savez(BULK / f"{TAG}_maps.npz", shell=shell.astype(np.float32), fx=fx.astype(np.float32), fy=fy.astype(np.float32),
             R=R, T=T, dx=dx, a_grid=meta["a_grid"], D_grid=meta["D_grid"])
    (OUT / f"{TAG}_calib.json").write_text(json.dumps(calib, indent=1))
    print(f"[vis] wrote {BULK / f'{TAG}_maps.npz'} and {OUT / f'{TAG}_calib.json'}", flush=True)


if os.environ.get("VIS_MERGE") == "1":
    merge()
    sys.exit(0)

if os.environ.get("VIS_DRY") == "1":
    chunks = [(cx, cy, 0) for cx in range(NT) for cy in range(NT)]
    mine, load, tot = plan(chunks)
    print(f"[dry] {len(COPIES)} copies, {tot} (tile, copy) evaluations; per rank {load}")
    sys.exit(0)

os.chdir(REPO / "investigations")
import diffpm
import diffpm.presets
import diffpm.model as _DM
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
from diffpm.power import PowerSpectrum

cfg = diffpm.presets.tile(512, tracer="none", core=512, allocator="platform")
_ee = _DM.engine_env                               # 25 tiles on one GPU: LH_DEVCACHE=lite (see make_data_lightcone_disk.py)
_DM.engine_env = lambda *a, **k: {**_ee(*a, **k), "LH_DEVCACHE": "lite"}
m = diffpm.Model(cfg, tiles=NT)
import jax
import jax.numpy as jnp

M = m._m
C, B, dx = cfg.core, cfg.B, cfg.dx
L = M["L"]
assert L == C + 2 * B and abs(C * dx - C_GPC) < 1e-6
obs_engine = np.asarray(M["obs"], np.float64)
chunks = [tuple(int(v) for v in c) for c in M["chunks"]]
assert all(c[2] == 0 for c in chunks) and len(chunks) == NT * NT
mine, load, tot = plan(chunks)
print(f"[vis] rank {RANK}/{NRANK}: {sum(len(v) for v in mine.values())} of {tot} (tile, copy) evaluations (loads {load})", flush=True)

# ---- the slicer (GPU) ------------------------------------------------------------------------------------------------------------
u = (np.arange(NR) + 0.5) / NR
WCR = jnp.asarray(np.stack([(-u ** 3 + 2 * u ** 2 - u) / 2, (3 * u ** 3 - 5 * u ** 2 + 2) / 2, (-3 * u ** 3 + 4 * u ** 2 + u) / 2,
                            (u ** 3 - u ** 2) / 2], -1), jnp.float32)          # (NR, 4) Catmull-Rom weights at offsets -1..2
NB = 1 << 18                                                                   # cells per batch
W1 = 1.0 / NR ** 3


def kern(d):
    """the slice's normal profile: a cubic B-spline of half-width h = T / 2 (support |d| < T), unit integral (1 / length).
    NOT a top-hat: the sub-points lie in Lagrangian layers dx / n_r apart that a smooth displacement only shifts and tilts, so a
    top-hat slab counts alternately m and m + 1 layers -- a moire of +-1 / m, rings where a surface runs parallel to the layers
    (seen 2026-11-20 at the sphere's tangent points). The B-spline's response at the layer frequency is ~ sinc^4 ~ 1e-6."""
    h = T / 2
    s = jnp.abs(d) / h
    return jnp.where(s < 1, 2 / 3 - s * s + 0.5 * s ** 3, jnp.where(s < 2, (2 - s) ** 3 / 6, 0.0)) / h


@jax.jit
def preselect(X, V):
    """core cells (C^3) whose 8 corner particles straddle a surface. X: (L, L, L, 3) observer-relative crossing positions."""
    r = jnp.sqrt(jnp.sum(X * X, -1))
    def corners(f):
        s = [f[B + a:B + a + C, B + b:B + b + C, B + c:B + c + C] for a in (0, 1) for b in (0, 1) for c in (0, 1)]
        return s

    ok = jnp.all(jnp.stack(corners(V)), 0)
    rs, xs, ys = corners(r), corners(X[..., 0]), corners(X[..., 1])
    rmin, rmax = jnp.min(jnp.stack(rs), 0), jnp.max(jnp.stack(rs), 0)
    xmin, xmax = jnp.min(jnp.stack(xs), 0), jnp.max(jnp.stack(xs), 0)
    ymin, ymax = jnp.min(jnp.stack(ys), 0), jnp.max(jnp.stack(ys), 0)
    h = T + SLACK                                  # the kernel's support
    sel_s = (rmin <= R + h) & (rmax >= R - h) & ~((xmin > h) & (ymax < -h))
    sel_x = (xmin <= h) & (xmax >= -h) & (ymin < h) & (rmin <= R + h)
    sel_y = (ymin <= h) & (ymax >= -h) & (xmax > -h) & (rmin <= R + h)
    sel = ok & (sel_s | sel_x | sel_y)
    return sel, jnp.sum(sel)


@jax.jit
def nonzero_cap(sel, cap_dummy):
    return jnp.nonzero(sel.ravel(), size=cap_dummy.shape[0], fill_value=-1)[0]


def cic_add(mp, fu, fv, w, wrap_u):
    """CIC deposit of weights w at fractional pixel coords (fu along axis 1, fv along axis 0) into mp (nv, nu)."""
    nv, nu = mp.shape
    iu, iv = jnp.floor(fu).astype(jnp.int32), jnp.floor(fv).astype(jnp.int32)
    tu, tv = fu - iu, fv - iv
    flat = mp.ravel()
    for du, wu in ((0, 1 - tu), (1, tu)):
        for dv, wv in ((0, 1 - tv), (1, tv)):
            ju, jv = iu + du, iv + dv
            if wrap_u:
                ju = jnp.mod(ju, nu)
                okk = (jv >= 0) & (jv < nv)
            else:
                okk = (ju >= 0) & (ju < nu) & (jv >= 0) & (jv < nv)
            idx = jnp.where(okk, jv * nu + ju, 0)
            flat = flat.at[idx].add(jnp.where(okk, w * wu * wv, 0.0))
    return flat.reshape(nv, nu)


@jax.jit
def deposit(X, idx, shell, fx, fy):
    """one batch of NB core cells (flat indices into C^3, -1 = padding): interpolate NR^3 sub-points, deposit near the surfaces."""
    good = idx >= 0
    ii = jnp.where(good, idx, 0)
    i, j, k = ii // (C * C) + B, (ii // C) % C + B, ii % C + B
    a = jnp.arange(-1, 3)
    G = X[(i[:, None] + a)[:, :, None, None], (j[:, None] + a)[:, None, :, None], (k[:, None] + a)[:, None, None, :]]  # (NB,4,4,4,3)
    # interpolate RELATIVE to the cell's own node, at full float32 precision: jnp.einsum on an A100 defaults to TF32 (10-bit mantissa),
    # which snapped positions ~5000 h^-1 Mpc to 4 h^-1 Mpc steps -- empty rings where a surface runs parallel to them (2026-11-20)
    G0 = G[:, 1, 1, 1][:, None, None, None]
    P = (jnp.einsum("ua,vb,wc,nabcd->nuvwd", WCR, WCR, WCR, G - G0, precision=jax.lax.Precision.HIGHEST)
         + G0[:, :, :, :, None, :].reshape(-1, 1, 1, 1, 3)).reshape(-1, 3)                     # (NB NR^3, 3)
    g = jnp.repeat(good, NR ** 3)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    r = jnp.sqrt(x * x + y * y + z * z)
    w = jnp.where(g, W1 * kern(r - R), 0.0)
    lon = jnp.arctan2(y, x)
    lat = jnp.arcsin(jnp.clip(z / jnp.maximum(r, 1e-6), -1, 1))
    shell = cic_add(shell, (lon + jnp.pi) / (2 * jnp.pi) * NLON - 0.5, (lat + jnp.pi / 2) / jnp.pi * NLAT - 0.5, w, True)
    zf = (z + R) / (2 * R) * (2 * NF) - 0.5
    wx = jnp.where(g & (y < 0), W1 * kern(x), 0.0)                # face x = 0 (y < 0): map axes (z, -y)
    fx = cic_add(fx, -y / R * NF - 0.5, zf, wx, False)
    wy = jnp.where(g & (x > 0), W1 * kern(y), 0.0)                # face y = 0 (x > 0): map axes (z, x)
    fy = cic_add(fy, x / R * NF - 0.5, zf, wy, False)
    return shell, fx, fy


SHELL = jnp.zeros((NLAT, NLON), jnp.float32)
FX = jnp.zeros((2 * NF, NF), jnp.float32)
FY = jnp.zeros((2 * NF, NF), jnp.float32)
stats = {"evals": 0, "cells": 0, "t_fwd": 0.0, "t_slice": 0.0}

# ---- the wrapped tile forward ---------------------------------------------------------------------------------------------------
fwd_fn = M["forward"]
LC = fwd_fn.__closure__[fwd_fn.__code__.co_freevars.index("LC")].cell_contents
orig = LC["fwd"]
calls = [0]
template = [None]


def shell_of(out):
    """what the engine reads from a tile forward here (painted fields 0, 1 and the miss count 9), as zeros; the rest None. Fields 0, 1
    are HOST (numpy) zeros, made once and returned for every tile: device zeros went through the engine's pinned device-to-host copy
    per tile, whose memory was not given back (+2.4 GB of host RSS per tile; OOM at 221 GB, job 61675226)."""
    return tuple(np.zeros(v.shape, v.dtype) if n in (0, 1) else jnp.zeros_like(v) if n == 9 else None for n, v in enumerate(out))


def wrapped(P1, P2, DLw, pw, q, own, ob, key, *rest):
    global SHELL, FX, FY
    ti = calls[0]
    calls[0] += 1
    c = chunks[ti]
    org = jnp.asarray([(c[0] * C - B) * dx, (c[1] * C - B) * dx, (c[2] * C - B) * dx], jnp.float32)
    for cp in mine[ti]:
        oe = obs_eff(cp)
        t0 = time.time()
        out = orig(P1, P2, DLw, pw, q, own, ob + jnp.asarray(oe - obs_engine, jnp.float32), key, *rest)
        if template[0] is None:
            template[0] = shell_of(out)
        X = out[4].reshape(L, L, L, 3) + (org - jnp.asarray(oe, jnp.float32))
        V = out[6].reshape(L, L, L) > 0
        del out
        X.block_until_ready()
        t1 = time.time()
        sel, n = preselect(X, V)
        n = int(n)
        if n:
            cap = max(NB, 1 << int(np.ceil(np.log2(n))))
            idx = nonzero_cap(sel, jnp.zeros(cap, jnp.int8))
            del sel
            for s0 in range(0, n, NB):
                SHELL, FX, FY = deposit(X, jax.lax.dynamic_slice(idx, (s0,), (NB,)) if s0 + NB <= cap else
                                        jnp.pad(idx[s0:], (0, NB - (cap - s0)), constant_values=-1), SHELL, FX, FY)
        else:
            del sel
        del X, V
        SHELL.block_until_ready()
        stats["evals"] += 1
        stats["cells"] += n
        stats["t_fwd"] += t1 - t0
        stats["t_slice"] += time.time() - t1
        print(f"[vis] tile {ti + 1}/{len(chunks)} {c} copy {cp}: {n} cells sliced; fwd {t1 - t0:.1f} s, slice {time.time() - t1:.1f} s",
              flush=True)
    if template[0] is None:                         # no copy needs this tile and no template yet: one real call for the shapes
        out = orig(P1, P2, DLw, pw, q, own, ob, key, *rest)
        template[0] = shell_of(out)
        del out
    return template[0]                              # the engine's own painting / miss count: zeros (unused here)


LC["fwd"] = wrapped
eps = m.noise(SEED)
t0 = time.time()
m.forward(eps)
print(f"[vis] forward {time.time() - t0:.1f} s; {stats}", flush=True)
assert calls[0] == len(chunks)

calib = {}
calib_path = OUT / f"{TAG}_calib_rank0.json"
if RANK == 0 and os.environ.get("VIS_COPIES") != "extra":   # linear-field checks (the disk script's): absolute, dimensional
    pk = PowerSpectrum.load(str(REPO / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz"))
    dLc = np.asarray(M["last"]["dL_pairs"][0][1], np.float64).reshape(-1, C, C, C)[0]

    def band_sigma(Rs=None, n=96):
        kn = np.pi / dx
        k1 = (np.arange(n) + 0.5) / n * kn
        KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
        K = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
        Wk = 1.0 if Rs is None else 3 * (np.sin(K * Rs) - K * Rs * np.cos(K * Rs)) / (K * Rs) ** 3
        return float(np.sqrt(8 * (kn / n) ** 3 * np.sum(pk(K) * Wk ** 2) / (2 * np.pi) ** 3))

    k_ = 2 * np.pi * np.fft.fftfreq(C, d=dx)
    kz_ = 2 * np.pi * np.fft.rfftfreq(C, d=dx)
    K = np.sqrt(k_[:, None, None] ** 2 + k_[None, :, None] ** 2 + kz_[None, None, :] ** 2)
    K[0, 0, 0] = 1e-9
    Wk = 3 * (np.sin(K * 8) - K * 8 * np.cos(K * 8)) / (K * 8) ** 3
    calib = dict(std_eps=float(np.asarray(eps, np.float64).std()), sigma8_table=float(pk.sigma_R(8.0)),
                 std_deltaL_cell=float(dLc.std()), std_deltaL_cell_pred=band_sigma(),
                 sigma8_field=float(np.sqrt(np.mean(np.fft.irfftn(np.fft.rfftn(dLc) * Wk, s=dLc.shape) ** 2))),
                 sigma8_pred_band=band_sigma(8.0), observer_base=[0.0, 0.0, Z0])
    print("[calib rank 0]", json.dumps(calib), flush=True)
    assert 0.99 < calib["std_eps"] < 1.01
    assert abs(calib["sigma8_field"] / calib["sigma8_pred_band"] - 1) < 0.05, "sigma_8 off this grid's band-limited prediction"
    assert abs(calib["std_deltaL_cell"] / calib["std_deltaL_cell_pred"] - 1) < 0.15, "cell-scale linear rms off linear theory"
    calib_path.write_text(json.dumps(calib, indent=1))
    m.write_record(OUT / f"{TAG}_record.json")

cosmo = Cosmology(QUIJOTE_FIDUCIAL)
ag = np.linspace(0.05, 1, 4000)
np.savez(BULK / f"{TAG}_part{RANK + (10 if os.environ.get('VIS_COPIES') == 'extra' else 0):02d}.npz", shell=np.asarray(SHELL), fx=np.asarray(FX), fy=np.asarray(FY), dx=dx,
         a_grid=ag, D_grid=cosmo.Dplus(ag), calib_path=str(calib_path), stats=json.dumps(stats))
print(f"[vis] rank {RANK} wrote its part", flush=True)
