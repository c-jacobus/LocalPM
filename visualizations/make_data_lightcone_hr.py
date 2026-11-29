"""High-resolution resimulation of the cube figure's second zoom (visualizations/Visualizations.ipynb, lightcone_cube): the 25 h^-1 Mpc
cube centred 237.5 h^-1 Mpc above the observer, at 1024 per Gpc/h (0.977 h^-1 Mpc particles, 8x the mass resolution of the 512-tier
universe it sits in).

    python visualizations/make_data_lightcone_hr.py          (from the repo root; ONE A100-80GB; see slurm/vis_lightcone_hr.sbatch)
    VIS_HR_MODE=standalone | nested

The inner box: 0.5 h^-1 Gpc on a side, one C = 512 tile at 1024 per Gpc/h (dx 0.977; buffer 16 cells, ghost 32 = 31.25 h^-1 Mpc), centred
on the zoom (its faces ~237 h^-1 Mpc from the zoom's), 2LPT from a = 0.05 and 16 BullFrog steps (CLAUDE.md: dx <= 1 starts at a = 0.05).
**Its noise is the universe's noise refined**: the 512-tier noise of the base mosaic (make_data_lightcone_disk.py's realisation,
jax.random.normal(PRNGKey(SEED)) on its 2560 x 2560 x 512 lattice) on the window around the box, plus one level of coif3 detail
coefficients (seeded), synthesised on the fine box with hyppm.ic.wavelet.synthesize_window -- exact, no periodic seam: the fine
noise's restriction IS the universe's noise there (DIFFPM_DESIGN.md 14.2).
  standalone : the box's long-wavelength (IR) fields from its OWN (periodic) noise -- fast, but beyond the box the universe differs, so
               the large-scale displacement around the zoom is off by ~10% of its rms (gate_nested_ic.py's "own IR level" row).
Both: a two-level IC with the IR split at k_s 0.06 (HYPPM_IC_LEVELS=2 HYPPM_IC_IR=1; fits cached for dx 0.977).
  root_noise : (run first; no engine, CPU) the universe's noise restricted 3 coif3 levels to the 1024 tier's IR lattice (15.6 h^-1 Mpc),
               and the universe's delta_L on the box by ONE FFT with the CAMB spectrum (the FFT-free IC matches it to 3.6e-4).
  root_g2    : (run first) the 512-tier universe's IC stage (diffpm.Model(tile(512), tiles=5), the same noise): its 2LPT source on its
               7.8 h^-1 Mpc coarse grid restricted 1 level x 2^(3/2) to the IR lattice (gate_nested_xtier.py's convention). Separate
               processes: the 512-tier model holds most of a node's host memory (root in one step: OOM at 235 GB, job 61745810).
  nested     : the long-wavelength (IR) fields from the 512-tier universe: irlevel.from_ir_lattice on the root's lattices -> (delta, phi,
               phi_2's long band) on the 1024 tier's coarse grid of the universe, cut to the box and tapered over its outer 24 coarse
               cells (94 h^-1 Mpc; irlevel.taper_box), fed with HYPPM_IC_IR=1 HYPPM_IC_IR_EXT=1 on a TWO-level IC (external IR fields are
               wired for no BAO level below the coarse grid; at 1024 the coarse grid, 3.9 h^-1 Mpc, carries the oscillation itself).
               DIFFPM_DESIGN.md 14.2: the zoom is then the same universe, magnified; its faces are ~237 h^-1 Mpc from the box's, where
               the 512-in-512 full-forward gate measured cell-level 1 - r ~ 3e-5.
Both HR modes save the box's delta_L; the root saves the universe's on the box -- compared after smoothing (the nested box must
reproduce the universe's large scales, the standalone one does not).
The observer is moved to its true place relative to the box with the disk script's wrapper of the tile forward; the zoom's three outer
faces are sliced with visualizations/vis_slicer.py (n_r^3 sub-points per particle, a T-thick B-spline slice). Absolute checks before
saving: std of the fine noise, sigma_8 of the fine linear field against the band-limited prediction at dx 0.977, the slices' skewness.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "visualizations"))
OUT = REPO / "visualizations" / "data"
BULK = Path(os.environ.get("VIS_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/visualizations"))
MODE = os.environ.get("VIS_HR_MODE", "standalone")
TAG = os.environ.get("VIS_TAG", f"lightcone_zoom2hr_{MODE}")
SEED = int(os.environ.get("VIS_SEED", 0))
SEED_D = int(os.environ.get("VIS_SEED_D", 1000))          # the detail coefficients
TIER, CORE, BUF, GHOST = 1024, 512, 16, 32
A_INI, NSTEPS = 0.05, 16
DX_C = 1000.0 / 512
BASE_SHAPE = (2560, 2560, 512)                           # the 512-tier universe (5 x 5 x 1 h^-1 Gpc periodic mosaic)
OBS_BASE = np.array([0.0, 0.0, 500.0])                   # the observer in the base box (the disk / cube scripts')
CZ = np.array([float(v) for v in os.environ.get("VIS_CENTER", "0,0,237.5").split(",")])   # the zoom's centre, observer-relative
H2, NO, NR, T = 12.5, int(os.environ.get("VIS_NO", 500)), int(os.environ.get("VIS_NR", 48)), float(os.environ.get("VIS_T", 0.4))
BLOCK_HALF = int(os.environ.get("VIS_BLOCK_HALF", 0))      # > 0: also save the crossing positions of a (2 BLOCK_HALF)^3 Lagrangian block
SURF = [("xo", 0, H2, (2, -H2, H2), (1, -H2, H2), (NO, NO)),
        ("yo", 1, -H2, (2, -H2, H2), (0, -H2, H2), (NO, NO)),
        ("zo", 2, H2, (1, -H2, H2), (0, -H2, H2), (NO, NO))]
assert MODE in ("standalone", "nested", "root_noise", "root_g2")
CENTRE_BASE = OBS_BASE + CZ
I0 = np.array([int(round(c / DX_C - CORE / 4)) for c in CENTRE_BASE])
I0 += I0 % 2                                                    # even: the 1024 box's coarse grid (4 fine cells) on the universe's lattices

os.chdir(REPO / "investigations")
import diffpm
import diffpm.config as _DC
import diffpm.model as _DM

if MODE == "root_noise":                                        # no engine: the universe's noise -> the IR lattice and delta_L on the box
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    import jax.numpy as jnp
    import scipy.fft as sfft
    from hyppm.ic import restriction as RS
    from diffpm.power import PowerSpectrum
    t0 = time.time()
    eb = np.asarray(jax.random.normal(jax.random.PRNGKey(SEED), BASE_SHAPE, jnp.float32))   # = diffpm.Model(...).noise(SEED), bitwise
    e_ir = np.asarray(RS.restrict(jnp.asarray(eb), "coif3", 3))                            # 1.95 -> 15.6 h^-1 Mpc (CPU: 3.4e9 elements)
    # the universe's linear delta (z = 0 normalisation, as the engine's delta_L): delta_k = sqrt(P(k) / dx^3) eps_k, one FFT
    pk = PowerSpectrum.load(str(REPO / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz"))
    fk = sfft.rfftn(eb, workers=-1)
    del eb
    kx = 2 * np.pi * np.fft.fftfreq(BASE_SHAPE[0], d=DX_C)
    ky = 2 * np.pi * np.fft.fftfreq(BASE_SHAPE[1], d=DX_C)
    kz = 2 * np.pi * np.fft.rfftfreq(BASE_SHAPE[2], d=DX_C)
    for i in range(BASE_SHAPE[0]):
        K = np.sqrt(kx[i] ** 2 + ky[:, None] ** 2 + kz[None, :] ** 2)
        fk[i] *= np.where(K > 0, np.sqrt(pk(np.maximum(K, 1e-6)) / DX_C ** 3), 0.0).astype(np.float32)
    dLb = sfft.irfftn(fk, s=BASE_SHAPE, workers=-1)
    del fk
    win = dLb[np.ix_(*[np.arange(I0[ax], I0[ax] + CORE // 2) % BASE_SHAPE[ax] for ax in range(3)])]
    np.savez(BULK / "lightcone_hr_root_noise.npz", e_ir=e_ir, dL_box=win.astype(np.float32), i0=I0, seed=SEED)
    print(f"[root] noise: e_ir {e_ir.shape} std {e_ir.std():.4f}; universe delta_L std {dLb.std():.4f} (box {win.std():.4f}); "
          f"{time.time() - t0:.0f} s", flush=True)
    raise SystemExit(0)

if MODE == "root_g2":                                           # the engine's IC stage of the universe: its 2LPT source on the IR lattice
    import diffpm.presets
    import jax
    import jax.numpy as jnp
    from hyppm.ic import restriction as RS
    _ee = _DM.engine_env
    _DM.engine_env = lambda *a, **k: {**_ee(*a, **k), "LH_DEVCACHE": "lite"}
    mb = diffpm.Model(diffpm.presets.tile(512, tracer="none", core=512, allocator="platform"), tiles=5)
    assert tuple(mb.shape) == BASE_SHAPE, mb.shape
    t0 = time.time()
    _, icc = mb._m["ic_stage"](mb.noise(SEED))
    g2 = np.asarray(icc["g2"])
    del icc
    assert g2.shape == tuple(n // 4 for n in BASE_SHAPE), g2.shape
    e2_ir = 2.0 ** 1.5 * np.asarray(RS.restrict(jnp.asarray(g2), "coif3", 1))   # 7.8 -> 15.6, a field one tier coarser
    np.savez(BULK / "lightcone_hr_root_g2.npz", e2_ir=e2_ir, i0=I0, seed=SEED)
    print(f"[root] g2: IC stage {time.time() - t0:.1f} s; g2 {g2.shape} std {g2.std():.4e} -> e2_ir {e2_ir.shape} std {e2_ir.std():.4e}", flush=True)
    raise SystemExit(0)

# both HR modes: a TWO-level IC with the IR split (the engine's BAO level is built for 128-512 per Gpc/h only -- at 1024 it sits three
# coif3 levels down and the build refuses it, job 61746419; at 1024 the 3.9 h^-1 Mpc coarse grid carries the oscillation itself). The
# two modes then share every operator and differ ONLY in where the IR fields come from: the box's own periodic noise (standalone) or
# the universe (nested, external fields).
_ee = _DM.engine_env
_DM.engine_env = lambda *a, **k: {**_ee(*a, **k), "HYPPM_IC_LEVELS": "2", "HYPPM_IC_IR": "1",
                                  "HYPPM_IC_IR_EXT": "1" if MODE == "nested" else "0"}

_DC.N_PER_GPC = tuple(sorted(set(_DC.N_PER_GPC) | {TIER}))             # the 1024 tier: not a production tier (no TIERS entry)
cfg = diffpm.Config(n_per_gpc=TIER, core=CORE, buffer=BUF, ghost=GHOST, a_ini=A_INI, n_steps=NSTEPS, tracer="none", allocator="platform")
DX = cfg.dx
m = diffpm.Model(cfg, tiles=1)
import jax
import jax.numpy as jnp
from hyppm.ic import wavelet as wv
from vis_slicer import make_slicer

M = m._m
L = M["L"]
assert L == CORE + 2 * BUF and tuple(m.shape) == (CORE,) * 3, (L, m.shape)
BOX = CORE * DX
obs_engine = np.asarray(M["obs"], np.float64)

# ---- the inner box on the universe's lattice: fine index lo_f = 2 i0, i0 the base cell where it starts (centred on the zoom) ----
i0 = I0
lo_f = tuple(int(v) for v in 2 * i0)
box_origin_base = i0 * DX_C                                     # the inner box's lattice origin in base coordinates
obs_new = OBS_BASE - box_origin_base                            # the observer in the inner box's frame
print(f"[hr] {MODE}: tier {TIER} (dx {DX:.4f}), box {BOX:.0f} h^-1 Mpc at base cells {i0.tolist()} (origin {box_origin_base.round(2).tolist()}); "
      f"observer in the box {obs_new.round(2).tolist()} (engine {obs_engine.tolist()}); zoom centre in the box {(obs_new + CZ).round(2).tolist()}",
      flush=True)

# ---- the fine noise: the universe's noise on the coefficient window (periodic wrap), + seeded details, synthesised on the box ----------
t0 = time.time()
(a_, b_), = wv.window_boxes(lo_f, (CORE,) * 3, 1)
base = jax.random.normal(jax.random.PRNGKey(SEED), BASE_SHAPE, jnp.float32)   # = diffpm.Model(...).noise(SEED) of the base mosaic
# the window is cut on the HOST: the universe's noise has 3.4e9 > 2^31 elements, and a device gather over it overflows 32-bit offsets
# (CUDA_ERROR_ILLEGAL_ADDRESS, job 61745772)
base_h = np.asarray(base)
del base
# the synthesis and its check run on the CPU backend (small arrays): on the GPU the coif3 window synthesis hit CUDA_ERROR_ILLEGAL_ADDRESS
# (job 61746071, inputs 266^3)
CPU = jax.devices("cpu")[0]
with jax.default_device(CPU):
    cw = jnp.asarray(base_h[np.ix_(*[np.arange(a_[ax], b_[ax]) % BASE_SHAPE[ax] for ax in range(3)])])
    del base_h
    dshape = (7,) + tuple(b - a for a, b in zip(a_, b_))
    det = jax.random.normal(jax.random.PRNGKey(SEED_D), dshape, jnp.float32)
    eps = jax.block_until_ready(jax.jit(lambda c_, d_: wv.synthesize_window(c_, [d_], lo_f, (CORE,) * 3))(cw, det))
    # the restriction of the fine noise must return the universe's noise (the wavelet identity; interior, away from the window's edge)
    rest = wv.analyze(eps, 1)[0]                                    # periodic analysis of the box: exact away from its faces
    k0 = 16
    cw_in = cw[tuple(slice(i0[ax] - a_[ax] + k0, i0[ax] - a_[ax] + CORE // 2 - k0) for ax in range(3))]
    r_err = float(jnp.max(jnp.abs(rest[k0:CORE // 2 - k0, k0:CORE // 2 - k0, k0:CORE // 2 - k0] - cw_in)))
    calib = dict(std_eps=float(eps.std()), restrict_vs_universe_max=r_err, i0=i0.tolist(), box=BOX, tier=TIER, mode=MODE, seed=SEED, seed_d=SEED_D)
    print(f"[hr] fine noise {eps.shape} std {calib['std_eps']:.5f}; restriction vs the universe's noise (interior) max |diff| {r_err:.2e}; "
          f"{time.time() - t0:.1f} s", flush=True)
    assert 0.99 < calib["std_eps"] < 1.01 and r_err < 1e-4
    del cw, det, rest, cw_in

# ---- nested: the IR fields from the 512-tier universe (the root's lattices), on the box's coarse grid, tapered at its faces ----------
if MODE == "nested":
    from hyppm.ic import fftfree_ic_chunked as FIC, irlevel as IL
    R = {**np.load(BULK / "lightcone_hr_root_noise.npz"), **np.load(BULK / "lightcone_hr_root_g2.npz")}
    assert int(R["seed"]) == SEED and np.array_equal(R["i0"], I0), "the root was made for another seed / box"
    ir = FIC.load_fits(DX)["ir"]
    cshape_u = tuple(n * 2 // 4 for n in BASE_SHAPE)                  # the 1024 tier's coarse grid of the universe (3.9 h^-1 Mpc)
    assert tuple(n * 2 ** ir["levels_ir"] for n in R["e_ir"].shape) == cshape_u, (R["e_ir"].shape, ir["levels_ir"], cshape_u)
    t0 = time.time()
    with jax.default_device(CPU):                               # the prolongation's convolutions: CPU, as the noise synthesis
        flds = IL.from_ir_lattice(R["e_ir"], R["e2_ir"], cshape_u, ir)
    c0 = [int(v) for v in np.array(lo_f) // 4]                         # the box's coarse grid start on the universe's
    nc = CORE // 4
    cut = []
    for f in flds:
        for ax in range(3):
            f = np.take(f, np.arange(c0[ax], c0[ax] + nc) % cshape_u[ax], axis=ax)
        cut.append(IL.taper_box(f, 24).astype(np.float32))
    FIC.IR_EXT["fields"], FIC.IR_EXT["fields2"] = (cut[0], cut[1]), cut[2]
    calib.update(ir_k_s=float(ir["k_s"]), ir_std=[float(v.std()) for v in cut])
    print(f"[hr] external IR fields on {cut[0].shape} (coarse start {c0}), std {[round(float(v.std()), 5) for v in cut]}, "
          f"k_s {ir['k_s']:.4f}; {time.time() - t0:.1f} s", flush=True)
    del flds

# ---- the wrapped tile forward: the observer moved, the zoom's faces sliced; the engine's own painting made a no-op -------------------
S = make_slicer(SURF, CORE, BUF, NR, T)
MAPS = tuple(jnp.zeros(s[5], jnp.float32) for s in SURF)
fwd_fn = M["forward"]
LC = fwd_fn.__closure__[fwd_fn.__code__.co_freevars.index("LC")].cell_contents
orig = LC["fwd"]
stats = {}


def wrapped(P1, P2, DLw, pw, q, own, ob, key, *rest_):
    global MAPS
    c = tuple(int(v) for v in M["chunks"][0])
    t1 = time.time()
    out = orig(P1, P2, DLw, pw, q, own, ob + jnp.asarray(obs_new - obs_engine, jnp.float32), key, *rest_)
    org = jnp.asarray([(c[0] * CORE - BUF) * DX, (c[1] * CORE - BUF) * DX, (c[2] * CORE - BUF) * DX], jnp.float32)
    X = (out[4].reshape(-1, 3) + org - jnp.asarray(obs_new + CZ, jnp.float32)).reshape(L, L, L, 3)
    stats["engine_miss"] = int(jnp.sum(out[9]))
    tpl = tuple(np.zeros(v.shape, v.dtype) if n in (0, 1) else jnp.zeros_like(v) if n == 9 else None for n, v in enumerate(out))
    del out
    X.block_until_ready()
    t2 = time.time()
    if BLOCK_HALF:                                              # the crossing positions of a Lagrangian block around the zoom (halo finding,
        cz_l = np.round((obs_new + CZ) / DX).astype(int) + BUF  # re-slicing offline): CZ-relative, float32
        blk = tuple(slice(int(c_) - BLOCK_HALF, int(c_) + BLOCK_HALF) for c_ in cz_l)
        assert all(s_.start >= 2 and s_.stop <= L - 2 for s_ in blk), (blk, L)
        np.savez(BULK / f"{TAG}_block.npz", X=np.asarray(X[blk], np.float32), start=np.array([s_.start - BUF for s_ in blk]), dx=DX,
                 centre=CZ, obs_box=obs_new)
        print(f"[hr] saved the Lagrangian block {np.asarray(X[blk]).shape[:3]} at box cells {[s_.start - BUF for s_ in blk]}", flush=True)
    MAPS, n = S.slice_all(X, MAPS)
    MAPS[0].block_until_ready()
    stats.update(cells=n, t_fwd=t2 - t1, t_slice=time.time() - t2)
    print(f"[hr] tile forward {t2 - t1:.1f} s, {n} cells sliced in {time.time() - t2:.1f} s", flush=True)
    return tpl


LC["fwd"] = wrapped
_cell = fwd_fn.__closure__[fwd_fn.__code__.co_freevars.index("plc_out")]
_cell.cell_contents = lambda out_, loc, i: out_
t0 = time.time()
m.forward(eps)
stats["forward"] = time.time() - t0
print(f"[hr] forward {stats['forward']:.1f} s; " + json.dumps(stats), flush=True)

# ---- absolute checks and the maps ----------------------------------------------------------------------------------------------
from diffpm.power import PowerSpectrum

pk = PowerSpectrum.load(str(REPO / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz"))
dLc = np.asarray(M["last"]["dL_pairs"][0][1], np.float64).reshape(-1, CORE, CORE, CORE)[0]


def band_sigma(Rs=None, n=96):
    kn = np.pi / DX
    k1 = (np.arange(n) + 0.5) / n * kn
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    Wk = 1.0 if Rs is None else 3 * (np.sin(K * Rs) - K * Rs * np.cos(K * Rs)) / (K * Rs) ** 3
    return float(np.sqrt(8 * (kn / n) ** 3 * np.sum(pk(K) * Wk ** 2) / (2 * np.pi) ** 3))


k_ = 2 * np.pi * np.fft.fftfreq(CORE, d=DX)
kz_ = 2 * np.pi * np.fft.rfftfreq(CORE, d=DX)
K = np.sqrt(k_[:, None, None] ** 2 + k_[None, :, None] ** 2 + kz_[None, None, :] ** 2)
K[0, 0, 0] = 1e-9
Wk = 3 * (np.sin(K * 8) - K * 8 * np.cos(K * 8)) / (K * 8) ** 3
calib.update(std_deltaL_cell=float(dLc.std()), std_deltaL_cell_pred=band_sigma(),
             sigma8_field=float(np.sqrt(np.mean(np.fft.irfftn(np.fft.rfftn(dLc) * Wk, s=dLc.shape) ** 2))), sigma8_pred_band=band_sigma(8.0))
np.save(BULK / f"{TAG}_dL.npy", dLc.astype(np.float32))         # the box's delta_L


def _smooth(f, h, R):
    k = [2 * np.pi * np.fft.fftfreq(n, d=h) for n in f.shape[:2]] + [2 * np.pi * np.fft.rfftfreq(f.shape[2], d=h)]
    K2 = k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2
    return np.fft.irfftn(np.fft.rfftn(f) * np.exp(-0.5 * K2 * R * R), s=f.shape)


_rn = BULK / "lightcone_hr_root_noise.npz"
if _rn.exists():                                                # the box's large scales vs the universe's (its delta_L on the same cells)
    _U = np.load(_rn)
    assert np.array_equal(_U["i0"], I0)
    U = _U["dL_box"].astype(np.float64)
    q = CORE // 8                                               # interior: >= 125 h^-1 Mpc from the box's faces (its own FFT wraps)
    sl = (slice(q, CORE // 2 - q),) * 3
    cmp_ = {}
    for Rs in (4.0, 8.0, 16.0):
        a_s = _smooth(dLc, DX, Rs)[::2, ::2, ::2][sl]           # fine sample 2 i = base cell i0 + i
        b_s = _smooth(U, DX_C, Rs)[sl]
        cmp_[f"R{Rs:g}"] = dict(rel_rms=float(np.sqrt(((a_s - b_s) ** 2).mean() / (b_s ** 2).mean())), corr=float(np.corrcoef(a_s.ravel(), b_s.ravel())[0, 1]))
    calib["vs_universe_deltaL"] = cmp_
    print(f"[hr] delta_L of the box vs the universe's (interior, Gaussian-smoothed): {json.dumps(cmp_)}", flush=True)
maps = {}
for (name, ax, val, (va, v0, v1), (ua, u0, u1), (nv, nu)), mp in zip(SURF, MAPS):
    maps[name] = np.asarray(mp, np.float64) * DX ** 3 / ((v1 - v0) / nv * (u1 - u0) / nu)
    calib[f"mean_{name}"] = float(maps[name].mean())
allp = np.concatenate([v.ravel() for v in maps.values()]) - 1.0
lc = allp - allp.mean()
calib.update(sigma_delta_slice=float(allp.std()), skew_delta_slice=float((lc ** 3).mean() / (lc ** 2).mean() ** 1.5),
             max_delta_slice=float(allp.max()), H=H2, T=T, n_r=NR, centre=CZ.tolist(), stats=stats)
print("[calib]", json.dumps({k: v for k, v in calib.items() if k != "stats"}), flush=True)
assert abs(calib["sigma8_field"] / calib["sigma8_pred_band"] - 1) < 0.05, "sigma_8 off this grid's band-limited prediction"
assert abs(calib["std_deltaL_cell"] / calib["std_deltaL_cell_pred"] - 1) < 0.15, "cell-scale linear rms off linear theory"
assert calib["skew_delta_slice"] > 5, "the zoom's slices are not non-linear: amplitude bug?"
np.savez(BULK / f"{TAG}_maps.npz", **{k: v.astype(np.float32) for k, v in maps.items()}, H=H2, T=T, dx=DX,
         surf=json.dumps([(s[0], s[1], s[2], s[3], s[4]) for s in SURF]))
(OUT / f"{TAG}_calib.json").write_text(json.dumps(calib, indent=1))
print(f"[hr] wrote {BULK / f'{TAG}_maps.npz'} and {OUT / f'{TAG}_calib.json'}", flush=True)
