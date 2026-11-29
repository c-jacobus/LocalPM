"""Data for the cut-open light-cone CUBE (visualizations/Visualizations.ipynb): the disk's light cone (same model, same seed, the
5 x 5 x 1 Gpc/h periodic mosaic of make_data_lightcone_disk.py) duplicated periodically to fill the cube [-H, H]^3 (H = 5 h^-1 Gpc)
around an observer at its centre, with the top-front-right octant (x > 0, y < 0, z > 0; camera at +x, -y, +z) cut away. Six
surfaces are sliced:

  * the three outer faces the camera sees, minus the octant: x = +H (map axes z, y), y = -H (z, x), z = +H (y, x), each 2H x 2H;
  * the three faces of the cut, quadrants through the observer: x = 0 (z in [0, H], y in [-H, 0]), y = 0 (z in [0, H], x in [0, H]),
    z = 0 (y in [-H, 0], x in [0, H]).

    python visualizations/make_data_lightcone_cube.py              (from the repo root; one GPU per process, see the sbatch)
    VIS_RANK=r VIS_NRANK=n / VIS_MERGE=1 / VIS_DRY=1               as make_data_lightcone_sphere.py
    VIS_H=250 VIS_NO=1000 VIS_NR=8 VIS_T=2 VIS_TAG=lightcone_cube_zoom VIS_MEAN_TOL=0.25
                                                                   the first zoom (cut): a 500 h^-1 Mpc cube around the observer (0.5 h^-1 Mpc pixels)
    VIS_GEOM=plane VIS_H=8650 VIS_NO=8858 VIS_TAG=lightcone_plane
                                                                   the round slice z = 0 to r = 8650 h^-1 Mpc (z ~ 100), 1.95 h^-1 Mpc pixels
    VIS_NOCUT=1 VIS_H=250 VIS_NO=1000 VIS_NR=8 VIS_T=2 VIS_TAG=lightcone_zoom1
                                                                   zoom 1: the uncut 500 h^-1 Mpc cube around the observer
    VIS_NOCUT=1 VIS_CENTER=0,0,237.5 VIS_H=12.5 VIS_NO=500 VIS_NR=96 VIS_T=0.4 VIS_TAG=lightcone_zoom2 VIS_MEAN_TOL=10
                                                                   zoom 2: 25 h^-1 Mpc under the centre of zoom 1's top face (0.05 h^-1 Mpc pixels)

Duplication and slicing are those of make_data_lightcone_sphere.py (read its docstring): copy (i, j, k) of the periodic base box is
the same evolved tiles with the light-cone crossing redone for an observer at O_eff = (-5000 i, -5000 j, 500 - 1000 k) in base
coordinates (the tile forward is wrapped; the observer is its argument), and each surface is a T_SLICE-thick 3-D phase-sheet slice
of the light-cone map (Catmull-Rom, n_r^3 sub-points per particle, CIC on the surface's map).

BEYOND THE SIMULATED LIGHT CONE. The cube's corners are 8.66 h^-1 Gpc from the observer; the N-body starts from 2LPT at a = 0.1,
whose light shell is chi(0.1) = 6.32 h^-1 Gpc (z = 9): particles farther out never cross during the run (decided by geometry: their 2LPT
crossing lies beyond chi(a_ini)). For them the crossing is solved on the 2LPT trajectory itself -- the solution the N-body starts from, exact at z > 9 to
the 2LPT order: x(a) = q + r(a) s_1 + r(a)^2 s_2, r = D(a) / D(0.1), with s_1, s_2 the first- and second-order displacements at
a = 0.1 from the engine's own initial-state function (LC["raw"]["growth_is"]) applied to the tile's own psi windows, and
|x(a) - O| = chi(a) iterated to convergence. Continuous with the N-body at a = 0.1 by construction. Tiles wholly beyond chi(0.1) are
not stepped at all (pure 2LPT).

Absolute checks as in the sphere script (rank 0: std(eps), sigma_8 vs the band-limited prediction; merge: every map's mean density
~1, the low-z cut-face slice strongly non-linear).
"""
import gc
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

NT = int(os.environ.get("VIS_TILES", 5))
SEED = int(os.environ.get("VIS_SEED", 0))
H = float(os.environ.get("VIS_H", 5000.0))        # h^-1 Mpc, cube half-side
T = float(os.environ.get("VIS_T", 3.0))           # slice thickness (the B-spline normal kernel's half-support; see kern)
NR = int(os.environ.get("VIS_NR", 4))
NO = int(os.environ.get("VIS_NO", 4096))          # outer face maps NO x NO over 2H (2.44 h^-1 Mpc); cut faces NO/2 x NO/2 over H
RANK, NRANK = int(os.environ.get("VIS_RANK", 0)), int(os.environ.get("VIS_NRANK", 1))
TAG = os.environ.get("VIS_TAG", "lightcone_cube")
# a slice's mean density is ~1 up to cosmic variance: 5% for the 10 h^-1 Gpc faces; the 500 h^-1 Mpc zoom's thin faces at z ~ 0 vary
# more (VIS_MEAN_TOL=0.25 there: its y = 0 / z = 0 quadrants read 0.79 / 0.80, and the independently validated main-cube maps read
# 0.82 / 0.91 over the same quadrants -- a real under-density next to the observer, job 61679704)
# zoom 2 (25 h^-1 Mpc faces 0.4 h^-1 Mpc thick) can sit in a void or a halo: VIS_MEAN_TOL=10 there, i.e. not a check -- the
# normalisation itself is validated on the large faces
MEAN_TOL = float(os.environ.get("VIS_MEAN_TOL", 0.05))
C_GPC = 1000.0
LBOX = NT * C_GPC
Z0 = C_GPC / 2
PAD = 60.0
SLACK = 2.0
A_INI = 0.1
CHI_INI = 6318.19                                 # chi(a = 0.1), h^-1 Mpc (diffpm Cosmology, Quijote fiducial); checked below

# surfaces: (name, normal axis, plane value, (v axis, v0, v1), (u axis, u0, u1), pixels (nv, nu)); map[v, u]
SURF = [("xo", 0, H, (2, -H, H), (1, -H, H), (NO, NO)),
        ("yo", 1, -H, (2, -H, H), (0, -H, H), (NO, NO)),
        ("zo", 2, H, (1, -H, H), (0, -H, H), (NO, NO)),
        ("xc", 0, 0.0, (2, 0.0, H), (1, -H, 0.0), (NO // 2, NO // 2)),
        ("yc", 1, 0.0, (2, 0.0, H), (0, 0.0, H), (NO // 2, NO // 2)),
        ("zc", 2, 0.0, (1, -H, 0.0), (0, 0.0, H), (NO // 2, NO // 2))]
OUTER = ("xo", "yo", "zo")
# VIS_GEOM=plane: ONE full horizontal slice through the observer, z = 0, x and y in [-H, H], kept to r < H (a round slice; the
# corners are beyond it) -- for the light-travel-distance disk (visualizations/Visualizations.ipynb)
GEOM = os.environ.get("VIS_GEOM", "cube")
RMAX = H if GEOM == "plane" else np.inf
if GEOM == "plane":
    SURF = [("zc", 2, 0.0, (1, -H, H), (0, -H, H), (NO, NO))]
    OUTER = ()
# VIS_NOCUT=1: the whole cube, no octant removed -- only the three outer faces the camera sees, deposited everywhere (the zoom insets)
# VIS_CENTER=cx,cy,cz: the cube centred there (observer-relative, h^-1 Mpc) instead of on the observer; the light cone is unchanged
NOCUT = os.environ.get("VIS_NOCUT") == "1"
CENTER = np.array([float(v) for v in os.environ.get("VIS_CENTER", "0,0,0").split(",")])
if NOCUT:
    SURF = [s_ for s_ in SURF if s_[0] in OUTER]
OUTER_CUT = () if NOCUT else OUTER                  # outer faces that exclude the cut octant

NXc = int(np.ceil(H / LBOX))
COPIES = [(i, j, k) for i in range(-NXc - 1, NXc + 1) for j in range(-NXc - 1, NXc + 1)
          for k in range(int(np.floor((-H - Z0) / C_GPC)) - 1, int(np.ceil((H + Z0) / C_GPC)) + 1)]


def obs_eff(cp):
    i, j, k = cp
    return np.array([-LBOX * i, -LBOX * j, Z0 - C_GPC * k])


def in_octant_box(lo, hi):
    return lo[0] > 0 and hi[1] < 0 and lo[2] > 0


def needs(c, cp):
    """does tile c of copy cp reach a surface (with PAD of displacement)? -> list of surface indices"""
    lo = np.array([c[0] * C_GPC, c[1] * C_GPC, 0.0]) - obs_eff(cp) - CENTER - PAD
    hi = lo + C_GPC + 2 * PAD
    out = []
    if np.linalg.norm(np.maximum(0, np.maximum(lo, -hi))) > RMAX + T:      # wholly beyond a round slice's radius
        return out
    for n_, (name, ax, val, (va, v0, v1), (ua, u0, u1), _) in enumerate(SURF):
        if not (lo[ax] <= val + T and hi[ax] >= val - T):
            continue
        if not (lo[va] <= v1 and hi[va] >= v0 and lo[ua] <= u1 and hi[ua] >= u0):
            continue
        if name in OUTER_CUT and in_octant_box(lo, hi):
            continue
        out.append(n_)
    return out


def beyond(c, cp):
    """tile c of copy cp wholly beyond the simulated light cone (nothing crosses during the run)"""
    lo = np.array([c[0] * C_GPC, c[1] * C_GPC, 0.0]) - obs_eff(cp) - PAD
    hi = lo + C_GPC + 2 * PAD
    return np.linalg.norm(np.maximum(0, np.maximum(lo, -hi))) > CHI_INI + 100.0


def plan(chunks):
    pairs = {cp: [ti for ti, c in enumerate(chunks) if needs(c, cp)] for cp in COPIES}
    pairs = {cp: v for cp, v in pairs.items() if v}
    load = [0] * NRANK
    mine = {ti: [] for ti in range(len(chunks))}
    for cp in sorted(pairs, key=lambda cp: -len(pairs[cp])):
        r = int(np.argmin(load))
        load[r] += len(pairs[cp])
        if r == RANK:
            for ti in pairs[cp]:
                mine[ti].append(cp)
    nb = sum(beyond(chunks[ti], cp) for cp, v in pairs.items() for ti in v)
    return mine, load, sum(len(v) for v in pairs.values()), len(pairs), nb


def merge():
    parts = sorted(BULK.glob(f"{TAG}_part*.npz"))
    assert parts, "no partial maps"
    acc, meta = None, None
    for p in parts:
        d = np.load(p)
        if acc is None:
            acc = {s[0]: d[s[0]].astype(np.float64) for s in SURF}
            meta = {k: d[k] for k in d.files if k not in acc}
        else:
            for k in acc:
                acc[k] += d[k]
    dx = float(meta["dx"])
    maps, means = {}, {}
    for name, ax, val, (va, v0, v1), (ua, u0, u1), (nv, nu) in SURF:
        pa = (v1 - v0) / nv * (u1 - u0) / nu
        maps[name] = acc[name] * dx ** 3 / pa          # the normal kernel has unit integral (1 / length)
        vv = v0 + (np.arange(nv) + 0.5) / nv * (v1 - v0)
        uu = u0 + (np.arange(nu) + 0.5) / nu * (u1 - u0)
        V, U = np.meshgrid(vv, uu, indexing="ij")
        P = np.zeros(V.shape + (3,))
        P[..., ax], P[..., va], P[..., ua] = val, V, U
        keep = ~((P[..., 0] > 0) & (P[..., 1] < 0) & (P[..., 2] > 0)) if name in OUTER_CUT else np.ones(V.shape, bool)
        trim = min(30.0, 0.1 * (v1 - v0))                 # edge margin (30 h^-1 Mpc; less on a small zoom)
        keep &= (np.abs(V - 0.5 * (v0 + v1)) < 0.5 * (v1 - v0) - trim) & (np.abs(U - 0.5 * (u0 + u1)) < 0.5 * (u1 - u0) - trim)
        keep &= np.linalg.norm(P, axis=-1) < RMAX - min(50.0, 0.5 * RMAX)   # a small re-centred plane (VIS_H ~ 25) keeps its inner half
        means[f"mean_{name}"] = float(maps[name][keep].mean())
        if name.endswith("c") or NOCUT:                    # the low-z non-linearity check (a no-cut zoom: its own faces)
            rr = np.linalg.norm(P + CENTER, axis=-1)          # from the observer
            low = maps[name][(rr > 100) & (rr < 600)] - 1.0
            means[f"_low_{name}"] = low
    low = np.concatenate([means.pop(k) for k in [k for k in means if k.startswith("_low_")]])
    lc = low - low.mean()
    calib = json.loads(Path(meta["calib_path"].item()).read_text())
    calib.update(means)
    calib.update(sigma_delta_lowz_slice=float(low.std()), skew_delta_lowz_slice=float((lc ** 3).mean() / (lc ** 2).mean() ** 1.5),
                 max_delta_lowz_slice=float(low.max()), frac_gt10_lowz_slice=float((low > 10).mean()),
                 H=H, T=T, n_r=NR, tiles=NT, seed=SEED, dx=dx, parts=len(parts),
                 stats=[json.loads(np.load(p)["stats"].item()) for p in parts])
    print("[calib]", json.dumps({k: v for k, v in calib.items() if k != "stats"}), flush=True)
    for k in means:
        assert abs(calib[k] - 1) < MEAN_TOL, f"{k} = {calib[k]:.4f}: mass normalisation of the slice is off"
    assert calib["skew_delta_lowz_slice"] > 5 and calib["max_delta_lowz_slice"] > 100, "low-z slice is not non-linear: amplitude bug?"
    np.savez(BULK / f"{TAG}_maps.npz", **{k: v.astype(np.float32) for k, v in maps.items()}, H=H, T=T, dx=dx,
             surf=json.dumps([(s[0], s[1], s[2], s[3], s[4]) for s in SURF]))
    (OUT / f"{TAG}_calib.json").write_text(json.dumps(calib, indent=1))
    print(f"[vis] wrote {BULK / f'{TAG}_maps.npz'} and {OUT / f'{TAG}_calib.json'}", flush=True)


if os.environ.get("VIS_MERGE") == "1":
    merge()
    sys.exit(0)

if os.environ.get("VIS_DRY") == "1":
    chunks = [(cx, cy, 0) for cx in range(NT) for cy in range(NT)]
    mine, load, tot, ncp, nb = plan(chunks)
    print(f"[dry] {ncp} copies used, {tot} (tile, copy) evaluations ({nb} pure 2LPT); per rank {load}")
    sys.exit(0)

os.chdir(REPO / "investigations")
if os.environ.get("VIS_RSS_LOG"):                   # diagnostics: host RSS every few seconds (the jobs run near the node's memory)
    import threading

    def _rss_loop(dt=float(os.environ["VIS_RSS_LOG"])):
        while True:
            print(f"[rss] {time.strftime('%H:%M:%S')} {int(open('/proc/self/statm').read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2**30:.1f} GiB",
                  flush=True)
            time.sleep(dt)
    threading.Thread(target=_rss_loop, daemon=True).start()
import diffpm
import diffpm.presets
import diffpm.model as _DM
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
from diffpm.power import PowerSpectrum

cosmo = Cosmology(QUIJOTE_FIDUCIAL)
assert abs(float(cosmo.comoving_distance(np.array([A_INI]))[0]) - CHI_INI) < 0.1
cfg = diffpm.presets.tile(512, tracer="none", core=512, allocator="platform")
assert abs(cfg.a_ini - A_INI) < 1e-12
_ee = _DM.engine_env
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
mine, load, tot, ncp, nb = plan(chunks)
if os.environ.get("VIS_FORCE_OBS"):                 # test: one copy, observer at this base-box position, tile 0 only
    _fo = np.array([float(v) for v in os.environ["VIS_FORCE_OBS"].split(",")])
    obs_eff = lambda cp: _fo
    beyond = lambda c, cp: False
    mine = {ti: ([(9, 9, 9)] if ti == 0 else []) for ti in range(len(chunks))}
print(f"[vis] rank {RANK}/{NRANK}: {sum(len(v) for v in mine.values())} of {tot} (tile, copy) evaluations over {ncp} copies "
      f"({nb} pure 2LPT; loads {load})", flush=True)

fwd_fn = M["forward"]
LC = fwd_fn.__closure__[fwd_fn.__code__.co_freevars.index("LC")].cell_contents
orig = LC["fwd"]
growth_is = LC["raw"]["growth_is"]
CENTER_J = jnp.asarray(CENTER, jnp.float32)

# 2LPT crossing beyond chi(a_ini): tables of chi(a) and r(a) = D(a) / D(a_ini) for a in [a_min, a_ini]
_a = np.geomspace(cosmo.a_min * 1.001, A_INI, 4000)
CHI_T = jnp.asarray(cosmo.comoving_distance(_a)[::-1], jnp.float32)      # increasing
RD_T = jnp.asarray((cosmo.Dplus(_a) / cosmo.Dplus(np.array([A_INI]))[0])[::-1], jnp.float32)
_ax = jnp.arange(L, dtype=jnp.float32) * dx
QL = jnp.stack(jnp.meshgrid(_ax, _ax, _ax, indexing="ij"), -1).reshape(-1, 3)   # the engine's lattice (lattice_q_own): q_i = i dx


# QL, CHI_T, RD_T are passed as ARGUMENTS: closed over, XLA embeds the 1.9 GiB lattice as a constant and folds it on the host
# (minutes and tens of GiB of host memory)
@jax.jit
def lpt_displacements(p1, p2, QL):
    """interior psi windows -> (s_1, s_2): the first- / second-order displacements at a_ini, (L^3, 3) each."""
    def interior(p):
        p = p.reshape(-1, 3)
        Lp = int(round(p.shape[0] ** (1 / 3)))
        G = (Lp - L) // 2
        return p.reshape(Lp, Lp, Lp, 3)[G:G + L, G:G + L, G:G + L].reshape(-1, 3)
    p1i, p2i = interior(p1), interior(p2)
    z = jnp.zeros_like(p1i)
    s1 = growth_is(QL, p1i, z)[0] - QL
    s2 = growth_is(QL, z, p2i)[0] - QL
    return s1, s2


@jax.jit
def lpt_cross(s1, s2, shift, QL, CHI_T, RD_T):
    """2LPT crossing positions (observer-relative) for every particle: |q + r s1 + r^2 s2 - O| = chi(a), fixed point in r."""
    q = QL + shift
    r = jnp.ones(q.shape[0], jnp.float32)
    for _ in range(4):
        x = q + r[:, None] * s1 + (r * r)[:, None] * s2
        r = jnp.interp(jnp.sqrt(jnp.sum(x * x, -1)), CHI_T, RD_T)
    return q + r[:, None] * s1 + (r * r)[:, None] * s2


# ---- the slicer -------------------------------------------------------------------------------------------------------------------
u = (np.arange(NR) + 0.5) / NR
WCR = jnp.asarray(np.stack([(-u ** 3 + 2 * u ** 2 - u) / 2, (3 * u ** 3 - 5 * u ** 2 + 2) / 2, (-3 * u ** 3 + 4 * u ** 2 + u) / 2,
                            (u ** 3 - u ** 2) / 2], -1), jnp.float32)
# cells per batch: ~16 M sub-points (2^18 cells at n_r = 4, 16 at 96), a power of two (the batches tile the power-of-two index cap);
# no floor -- a 4096-cell floor asked for 202 GB at n_r = 96 (job 61743922)
NB = 1 << max(0, int(np.log2(max(1, (1 << 24) // NR ** 3))))
W1 = 1.0 / NR ** 3


def kern(d):
    """the slice's normal profile: a cubic B-spline of half-width h = T / 2 (support |d| < T), unit integral (1 / length).
    NOT a top-hat: the sub-points lie in Lagrangian layers dx / n_r apart that a smooth displacement only shifts and tilts, so a
    top-hat slab counts alternately m and m + 1 layers -- a moire of +-1 / m, rings where a surface runs parallel to the layers
    (seen 2026-11-20 at the sphere's tangent points). The B-spline's response at the layer frequency is ~ sinc^4 ~ 1e-6."""
    h = T / 2
    s = jnp.abs(d) / h
    return jnp.where(s < 1, 2 / 3 - s * s + 0.5 * s ** 3, jnp.where(s < 2, (2 - s) ** 3 / 6, 0.0)) / h


def octant(x, y, z_):
    return (x > 0) & (y < 0) & (z_ > 0)


@jax.jit
def preselect(X):
    def corners(f):
        return jnp.stack([f[B + a:B + a + C, B + b:B + b + C, B + c:B + c + C] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    mn, mx = [], []
    for d in range(3):
        cs = corners(X[..., d])
        mn.append(jnp.min(cs, 0)); mx.append(jnp.max(cs, 0))
    h = T + SLACK                                  # the kernel's support
    sel = jnp.zeros((C, C, C), bool)
    for name, ax, val, (va, v0, v1), (ua, u0, u1), _ in SURF:
        s = (mn[ax] <= val + h) & (mx[ax] >= val - h) & (mn[va] <= v1 + h) & (mx[va] >= v0 - h) & (mn[ua] <= u1 + h) & (mx[ua] >= u0 - h)
        if name in OUTER_CUT:
            s &= ~((mn[0] > h) & (mx[1] < -h) & (mn[2] > h))
        sel |= s
    return sel, jnp.sum(sel)


@jax.jit
def nonzero_cap(sel, cap_dummy):
    return jnp.nonzero(sel.ravel(), size=cap_dummy.shape[0], fill_value=-1)[0]


def cic_add(mp, fu, fv, w):
    nv, nu = mp.shape
    iu, iv = jnp.floor(fu).astype(jnp.int32), jnp.floor(fv).astype(jnp.int32)
    tu, tv = fu - iu, fv - iv
    flat = mp.ravel()
    for du, wu in ((0, 1 - tu), (1, tu)):
        for dv, wv in ((0, 1 - tv), (1, tv)):
            ju, jv = iu + du, iv + dv
            okk = (ju >= 0) & (ju < nu) & (jv >= 0) & (jv < nv)
            flat = flat.at[jnp.where(okk, jv * nu + ju, 0)].add(jnp.where(okk, w * wu * wv, 0.0))
    return flat.reshape(nv, nu)


def tsc_add(mp, fu, fv, w):
    """as cic_add with the triangular-shaped-cloud weights (3 x 3 cells; VIS_DEPOSIT=tsc, smoother in dense cores)"""
    nv, nu = mp.shape
    iu, iv = jnp.round(fu).astype(jnp.int32), jnp.round(fv).astype(jnp.int32)
    tu, tv = fu - iu, fv - iv

    def wts(t):
        return ((-1, 0.5 * (0.5 - t) ** 2), (0, 0.75 - t * t), (1, 0.5 * (0.5 + t) ** 2))
    flat = mp.ravel()
    for du, wu in wts(tu):
        for dv, wv in wts(tv):
            ju, jv = iu + du, iv + dv
            okk = (ju >= 0) & (ju < nu) & (jv >= 0) & (jv < nv)
            flat = flat.at[jnp.where(okk, jv * nu + ju, 0)].add(jnp.where(okk, w * wu * wv, 0.0))
    return flat.reshape(nv, nu)


DEPOSIT_ADD = tsc_add if os.environ.get("VIS_DEPOSIT", "cic") == "tsc" else cic_add


@jax.jit
def deposit(X, idx, maps):
    good = idx >= 0
    ii = jnp.where(good, idx, 0)
    i, j, k = ii // (C * C) + B, (ii // C) % C + B, ii % C + B
    a = jnp.arange(-1, 3)
    G = X[(i[:, None] + a)[:, :, None, None], (j[:, None] + a)[:, None, :, None], (k[:, None] + a)[:, None, None, :]]
    # interpolate RELATIVE to the cell's own node, at full float32 precision: jnp.einsum on an A100 defaults to TF32 (10-bit mantissa),
    # which snapped positions ~5000 h^-1 Mpc to 4 h^-1 Mpc steps -- empty rings where a surface runs parallel to them (2026-11-20)
    G0 = G[:, 1, 1, 1][:, None, None, None]
    P = (jnp.einsum("ua,vb,wc,nabcd->nuvwd", WCR, WCR, WCR, G - G0, precision=jax.lax.Precision.HIGHEST)
         + G0[:, :, :, :, None, :].reshape(-1, 1, 1, 1, 3)).reshape(-1, 3)
    g = jnp.repeat(good, NR ** 3)
    cut = octant(P[:, 0], P[:, 1], P[:, 2])
    out = []
    for mp, (name, ax, val, (va, v0, v1), (ua, u0, u1), (nv, nu)) in zip(maps, SURF):
        w = jnp.where(g & ((~cut) if name in OUTER_CUT else True), W1 * kern(P[:, ax] - val), 0.0)
        out.append(DEPOSIT_ADD(mp, (P[:, ua] - u0) / (u1 - u0) * nu - 0.5, (P[:, va] - v0) / (v1 - v0) * nv - 0.5, w))
    return tuple(out)


MAPS = tuple(jnp.zeros(s[5], jnp.float32) for s in SURF)
stats = {"evals": 0, "pure_lpt": 0, "cells": 0, "t_fwd": 0.0, "t_slice": 0.0, "frac_lpt": []}
calls = [0]
template = [None]


def shell_of(out):
    """what the engine reads from a tile forward here (painted fields 0, 1 and the miss count 9), as zeros; the rest None. Fields 0, 1
    are HOST (numpy) zeros, made once and returned for every tile: device zeros went through the engine's pinned device-to-host copy
    per tile, whose memory was not given back (+2.4 GB of host RSS per tile; OOM at 221 GB, job 61675226)."""
    return tuple(np.zeros(v.shape, v.dtype) if n in (0, 1) else jnp.zeros_like(v) if n == 9 else None for n, v in enumerate(out))


def rss(tag):
    if os.environ.get("VIS_PROBE") == "1":
        print(f"[probe] {tag}: host RSS {int(open('/proc/self/statm').read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2**30:.1f} GiB; "
              f"P1 {getattr(P1_, 'shape', None)} {getattr(getattr(P1_, 'sharding', None), 'memory_kind', None)}", flush=True)


P1_ = None


def wrapped(P1, P2, DLw, pw, q, own, ob, key, *rest):
    global MAPS, P1_
    P1_ = P1
    # one tile at a time: tiles skipped here pass in ~1 s, and with JAX's asynchronous dispatch the engine then queued many tiles' window
    # syntheses and device-to-host copies at once (host RSS +3 GB per tile, OOM at 222 GB in the zoom, job 61675784)
    jax.block_until_ready((P1, P2, DLw))
    gc.collect()
    rss("tile start")
    ti = calls[0]
    calls[0] += 1
    c = chunks[ti]
    org = jnp.asarray([(c[0] * C - B) * dx, (c[1] * C - B) * dx, (c[2] * C - B) * dx], jnp.float32)
    s12 = lpt_displacements(P1, P2, QL) if mine[ti] else None
    if s12 is not None:
        s12[0].block_until_ready()
        rss("lpt displacements")
    for cp in mine[ti]:
        oe = obs_eff(cp)
        shift = org - jnp.asarray(oe, jnp.float32)
        t0 = time.time()
        Xl = lpt_cross(*s12, shift, QL, CHI_T, RD_T)                            # 2LPT crossing for every particle
        Xl.block_until_ready()
        rss("lpt cross")
        if beyond(c, cp):
            X = Xl
            stats["pure_lpt"] += 1
            fl = 1.0
        else:
            out = orig(P1, P2, DLw, pw, q, own, ob + jnp.asarray(oe - obs_engine, jnp.float32), key, *rest)
            if template[0] is None:
                template[0] = shell_of(out)
            rss("orig")
            # which particles the N-body crossed: decided by GEOMETRY, not by the engine's D_l (it is > 0 for uncrossed particles
            # too): a particle whose 2LPT crossing lies beyond chi(a_ini) crossed before the run started. Exact at the seam: there
            # both trajectories are the same 2LPT state at a_ini.
            V = jnp.sum(Xl * Xl, -1) <= CHI_INI ** 2
            X = jnp.where(V[:, None], out[4].reshape(-1, 3) + shift, Xl)
            fl = float(1.0 - jnp.mean(V))
            print(f"[vis]   engine miss count {int(jnp.sum(out[9]))}, uncrossed by geometry {int(jnp.sum(~V))}", flush=True)
            # continuity at the start epoch: particles the N-body crossed just inside chi(a_ini) vs their 2LPT crossing
            Xn = out[4].reshape(-1, 3) + shift
            nrm = jnp.sqrt(jnp.sum(Xn * Xn, -1))
            mb = V & (jnp.sqrt(jnp.sum(Xl * Xl, -1)) > CHI_INI - 150.0)
            nmb = int(jnp.sum(mb))
            if nmb:
                d2 = jnp.sum((Xn - Xl) ** 2, -1)
                rb = float(jnp.sqrt(jnp.sum(jnp.where(mb, d2, 0.0)) / nmb))
                stats.setdefault("boundary_rms", []).append((nmb, rb))
                print(f"[vis]   boundary: {nmb} particles crossed within 150 h^-1 Mpc inside chi(a_ini); N-body vs 2LPT crossing rms "
                      f"{rb:.4f} Mpc/h",
                      flush=True)
                assert rb < 0.5, "N-body and 2LPT crossings disagree at the start epoch"
            del out, V, Xn, nrm, mb
        del Xl
        X = (X - CENTER_J).reshape(L, L, L, 3)                # slicing coordinates: relative to the cube's centre
        X.block_until_ready()
        if os.environ.get("VIS_PROBE_X") == "1":           # diagnostics: crossing x positions near the tile's low-x core edge
            xc = np.asarray(X[B:B + 8, B:B + C, B:B + C, 0])                # first 8 Lagrangian x-planes of the core
            qx = (np.arange(8) * dx + (c[0] * C) * dx - np.asarray(obs_eff(cp))[0])
            for a_ in range(8):
                d_ = xc[a_] - qx[a_]
                print(f"[probe-x] plane {a_}: q_x {qx[a_]:.2f}, x - q mean {d_.mean():+.3f} rms {d_.std():.3f} min {d_.min():+.2f} max {d_.max():+.2f}", flush=True)
            e0 = qx[0] - 10
            h_, _ = np.histogram(np.asarray(X[B:B + C, B:B + C, B:B + C, 0]).ravel(), bins=np.arange(e0, e0 + 30, 0.5))
            print("[probe-x] counts per 0.5 Mpc from q_x(plane 0) - 10:", h_.tolist(), flush=True)
            _p0 = int(os.environ.get("VIS_PROBE_X0", 0))
            np.save(BULK / "probe_X_block.npy", np.asarray(X[B + _p0 - 2:B + _p0 + 48, B + 184:B + 328, B + 184:B + 328]))   # x-planes p0-2.., y/z around the tangent
        t1 = time.time()
        sel, n = preselect(X)
        n = int(n)
        if n:
            cap = max(NB, 1 << int(np.ceil(np.log2(n))))
            idx = nonzero_cap(sel, jnp.zeros(cap, jnp.int8))
            del sel
            for s0 in range(0, n, NB):
                MAPS = deposit(X, jax.lax.dynamic_slice(idx, (s0,), (NB,)), MAPS)
            del idx
        else:
            del sel
        del X
        MAPS[0].block_until_ready()
        stats["evals"] += 1
        stats["cells"] += n
        stats["t_fwd"] += t1 - t0
        stats["t_slice"] += time.time() - t1
        stats["frac_lpt"].append(fl)
        print(f"[vis] tile {ti + 1}/{len(chunks)} {c} copy {cp}: {n} cells sliced, {fl:.3f} of particles on 2LPT; "
              f"fwd {t1 - t0:.1f} s, slice {time.time() - t1:.1f} s", flush=True)
    if template[0] is None:
        out = orig(P1, P2, DLw, pw, q, own, ob, key, *rest)
        template[0] = shell_of(out)
        del out
    return template[0]


LC["fwd"] = wrapped
# the engine's overlap-add of each tile's painted fields into the global host fields is not used here (the wrapper returns zeros):
# make it a no-op. It held ~2.6 GB of host memory per tile (the zoom, 25 tiles of which 4 are evaluated: OOM at 222-235 GB, jobs
# 61675784 / 61678613; production runs at 214-233 GB of the node's 251)
_cell = fwd_fn.__closure__[fwd_fn.__code__.co_freevars.index("plc_out")]
_cell.cell_contents = lambda out, loc, i: out
eps = m.noise(SEED)
t0 = time.time()
m.forward(eps)
print(f"[vis] forward {time.time() - t0:.1f} s; " + json.dumps({k: v for k, v in stats.items() if k != "frac_lpt"}), flush=True)
assert calls[0] == len(chunks)

calib_path = OUT / f"{TAG}_calib_rank0.json"
if RANK == 0:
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
                 sigma8_pred_band=band_sigma(8.0), observer_base=[0.0, 0.0, Z0], chi_ini=CHI_INI, a_ini=A_INI)
    print("[calib rank 0]", json.dumps(calib), flush=True)
    assert 0.99 < calib["std_eps"] < 1.01
    assert abs(calib["sigma8_field"] / calib["sigma8_pred_band"] - 1) < 0.05, "sigma_8 off this grid's band-limited prediction"
    assert abs(calib["std_deltaL_cell"] / calib["std_deltaL_cell_pred"] - 1) < 0.15, "cell-scale linear rms off linear theory"
    calib_path.write_text(json.dumps(calib, indent=1))
    m.write_record(OUT / f"{TAG}_record.json")

np.savez(BULK / f"{TAG}_part{RANK:02d}.npz", **{s[0]: np.asarray(mp) for s, mp in zip(SURF, MAPS)}, dx=dx,
         calib_path=str(calib_path), stats=json.dumps(stats))
print(f"[vis] rank {RANK} wrote {BULK / f'{TAG}_part{RANK:02d}.npz'}", flush=True)
