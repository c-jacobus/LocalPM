"""512-per-Gpc/h boxes along the light-cone horn's cylinder (visualizations/make_fig_lightcone_horn.py; user 2026-11-25: "run the earlier
section at full resolution so we don't need the transitions"): the cylinder (radius 500 h^-1 Mpc, axis the body diagonal (1,1,1)/sqrt(3) from
the observer to chi(a = 0.1)) covered by a CHAIN of nested 512 tier boxes, each a child of the multiscale onion's root (256 tier, 10 h^-1 Gpc,
translated so the cluster sits at the observer; investigations/onion_forward.py ON_LAYOUT=multiscale), so the horn's whole surface is one
resolution.

Each box: 2 h^-1 Gpc (1024^3 cells, 4^3 tiles of 256 + 16 + 16), its origin at root cell o = 1024 + 128 k on every axis (k = 0 .. 7: centres
on the axis every 866 h^-1 Mpc from the observer to 6062); used where its cube minus a 250 h^-1 Mpc apron holds the cylinder (+-592 h^-1 Mpc
along the axis around its centre: neighbours overlap). Per box, exactly as a nested tier (hyppm/lightcone/nested.py, one Nested([root, child])
built once, the child's offset changed per box and its glue rebuilt):
  * noise = the root's noise on the box (scaling coefficients; the root's noise regenerated and rolled as the onion's) + detail
    coefficients from ONE global field on the root lattice, generated in 64^3 blocks seeded by (SEED_D, block index) -- overlapping boxes
    carry the same small scales;
  * long band = the root's coarse noise and 2LPT source (state_tier0.npz) through the nested glue (chained / de-meaned defaults);
  * the observer moved to its true place (outside most boxes) by the forward wrapper of make_data_lightcone_hr.py; LH_LC_STOP=0 and
    LH_PREP_SKIP=0 (their tile / epoch selection assumes the engine's own, central observer).
Dynamics = the onion's 512 tier (8 BullFrog steps from 2LPT at a = 0.1). Checks per box: the noise is unit white; the box's field smoothed
over 12 coarse cells (47 h^-1 Mpc) against the root's on the same box (correlation, mean ratio) inside the usable region.

    python investigations/onion_cylinder_boxes.py      (one node, 4 GPUs; ~5 min per box)
Writes OUT/box{k}_matter.npy (1024^3 float32) + OUT/boxes.json.
"""
import dataclasses
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as onp

ONION = Path(os.environ.get("CB_ONION", "/pscratch/sd/c/cjacobus/hyppm_runs/onion/multiscale"))
OUT = Path(os.environ.get("CB_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/onion/cylinder_boxes"))
OUT.mkdir(parents=True, exist_ok=True)
KS = [int(v) for v in os.environ.get("CB_BOXES", "0,1,2,3,4,5,6,7").split(",")]
SEED = 20261123                                            # the onion's root seed
SHIFT = (-11, -49, -1)                                     # the multiscale run's translation (root cells)
SEED_D = int(os.environ.get("CB_SEED_D", 20261125))
NROOT, TILES, BLK = 2560, 4, 64
NC = TILES * 256                                           # child cells (1024)
T0 = time.time()
log = lambda *a: print(f"[cyl {time.time() - T0:7.0f} s]", *a, flush=True)

import jax
import jax.numpy as jnp
from hyppm.lightcone import nested as NS
from hyppm.ic import wavelet as wv

rec0 = json.load(open(ONION / "onion_record.json"))["tiers"][0]
specs = [NS.TierSpec(256, 256, 10, buffer=8, ghost=8, offset=(0, 0, 0),
                     env=dict(LH_FWD_LEAN="1", LH_IC_GSPLIT="1", LH_IC_PARK="0", HYPPM_IC_LEVELS="2", LH_ACTIVE_R="6420")),
         NS.TierSpec(512, 256, TILES, buffer=16, ghost=16, offset=(1024, 1024, 1024),
                     env=dict(LH_FWD_LEAN="1", LH_IC_GSPLIT="1", LH_IC_PARK="0", HYPPM_IC_IR_KS="0.05", HYPPM_IC_IR_LEV="1",
                              LH_LC_STOP="0", LH_PREP_SKIP="0"))]
M = NS.Nested(specs, devices=4, warm=False, crop_ir=16)
log("tiers built")
st0 = onp.load(ONION / "state_tier0.npz")
M.tiers[0]["lw"] = int(st0["lw"])
GLO, G2 = st0["glo"], st0["g2"]


def gen_normal(shape, seed, lead=()):                      # as onion_forward.gen_normal (same slab seeding -> the same root noise)
    out = onp.empty(tuple(lead) + tuple(shape), onp.float32)
    nx = shape[0]
    step = max(1, nx // 64)

    def one(i0):
        rng = onp.random.default_rng([seed, i0])
        v = out[(Ellipsis, slice(i0, min(i0 + step, nx))) + (slice(None),) * (len(shape) - 1)]
        rng.standard_normal(v.shape, dtype=onp.float32, out=v) if v.flags.c_contiguous else v.__setitem__(Ellipsis, rng.standard_normal(v.shape, dtype=onp.float32))
    with ThreadPoolExecutor(32) as ex:
        list(ex.map(one, range(0, nx, step)))
    return out


def take3(a, r):
    ix = [onp.arange(lo, hi) % a.shape[-3 + k] for k, (lo, hi) in enumerate(r)]
    return a[..., ix[0][:, None, None], ix[1][None, :, None], ix[2][None, None, :]]


def synth_blocked(cpar, d, block=256):                      # as onion_forward.synth_blocked
    h = cpar.shape[0]
    n = 2 * h
    (a0, b0), = [wv.window_boxes((0, 0, 0), (block,) * 3, 1)[0]]
    f = jax.jit(lambda cw, dw: wv.synthesize_window(cw, [dw], (0, 0, 0), (block,) * 3))
    out = onp.empty((n, n, n), onp.float32)
    for x in range(0, n, block):
        for y in range(0, n, block):
            for z in range(0, n, block):
                r = [(v // 2 + a0[k], v // 2 + b0[k]) for k, v in enumerate((x, y, z))]
                out[x:x + block, y:y + block, z:z + block] = onp.asarray(f(jnp.asarray(take3(cpar, r)), jnp.asarray(take3(d, r))))
    return out


def details(o):
    """the global detail field (7, h, h, h) on root cells [o, o + h) per axis, from 64^3 blocks seeded by (SEED_D, block index)"""
    h = NC // 2
    assert o % BLK == 0
    d = onp.empty((7, h, h, h), onp.float32)
    nb = h // BLK
    def one(ijk):
        i, j, k = ijk
        b = ((o // BLK + i) % (NROOT // BLK), (o // BLK + j) % (NROOT // BLK), (o // BLK + k) % (NROOT // BLK))
        d[:, i * BLK:(i + 1) * BLK, j * BLK:(j + 1) * BLK, k * BLK:(k + 1) * BLK] = \
            onp.random.default_rng([SEED_D, *b]).standard_normal((7, BLK, BLK, BLK), dtype=onp.float32)
    with ThreadPoolExecutor(32) as ex:
        list(ex.map(one, [(i, j, k) for i in range(nb) for j in range(nb) for k in range(nb)]))
    return d


# the root noise (the onion's: generated, checked against its record, rolled by the translation)
eps0 = gen_normal((NROOT,) * 3, SEED)
st = max(1, NROOT // 256)
s_ = eps0[::st, ::st, ::st].astype(onp.float64)
ref = json.load(open("/pscratch/sd/c/cjacobus/hyppm_runs/onion/full/onion_record.json"))["tiers"][0]["noise"]
assert abs(s_.mean() - ref["mean"]) < 1e-9 and abs(s_.std() - ref["std"]) < 1e-9, "not the onion's root noise"
eps0 = onp.roll(eps0, [-v for v in SHIFT], axis=(0, 1, 2))
log("root noise regenerated (moments = the onion's record) and rolled")
# the root's field (main run's tier0 + the full-activity re-run): the reference for the per-box check
root_m = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/onion/multiscale_root64/tier0_matter.npy", mmap_mode="r")

t1 = M.tiers[1]
M._enter(1)
fwd_fn = t1["M"]["forward"]
LCc = fwd_fn.__closure__[fwd_fn.__code__.co_freevars.index("LC")].cell_contents
orig = LCc["fwd"]
obs_engine = onp.asarray(t1["M"]["obs"], onp.float64)
DX1 = 1000.0 / 512
SHIFT_OBS = [None]


def wrapped(P1, P2, DLw, pw, q, own, ob, key, *rest_):
    return orig(P1, P2, DLw, pw, q, own, ob + jnp.asarray(SHIFT_OBS[0], jnp.float32), key, *rest_)


LCc["fwd"] = wrapped
info = json.load(open(OUT / "boxes.json")) if (OUT / "boxes.json").exists() else {}
for k in KS:
    tb = time.time()
    o = 1024 + 128 * k
    M.tiers[1]["spec"] = dataclasses.replace(M.tiers[1]["spec"], offset=(o, o, o))
    M._glue.pop(1, None)
    # observer in the child's frame: the root's observer is at 0.5 NROOT dx0 = 5000; the child's lattice origin is root cell o
    obs_true = onp.full(3, 0.5 * NROOT * (1000.0 / 256) - o * (1000.0 / 256))
    SHIFT_OBS[0] = (obs_true - obs_engine).astype(onp.float32)
    centre_d = ((o + 256) * (1000.0 / 256) - 5000.0) * onp.sqrt(3.0)
    log(f"=== box {k}: root cells [{o}, {o + 512}) per axis, centre on the axis at d = {centre_d:.0f} h^-1 Mpc; observer in its frame "
        f"{obs_true.round(1).tolist()} (engine {obs_engine.tolist()})")
    cpar = onp.ascontiguousarray(eps0[o:o + NC // 2, o:o + NC // 2, o:o + NC // 2])
    eps = synth_blocked(cpar, details(o))
    mo = (float(eps[::4, ::4, ::4].mean()), float(eps[::4, ::4, ::4].std()))
    assert abs(mo[1] - 1) < 2e-3, mo
    _, _, rt, _ = M._glue_fns(1)
    f = rt(jnp.asarray(GLO, t1["DT"]), jnp.asarray(G2, t1["DT"]), None)
    t1["FIC"].IR_EXT["fields"] = (onp.asarray(f[0]), onp.asarray(f[1]))
    t1["FIC"].IR_EXT["fields2"] = onp.asarray(f[2])
    del f, cpar
    e_ = jax.device_put(eps, jax.devices("cpu")[0])                    # one host (CPU-backend) array, as the onion hands it over
    del eps
    ic = t1["M"]["ic_stage"](e_)
    _, m = t1["M"]["forward"](e_, keep=False, ic=ic)
    m = onp.asarray(m)
    del ic, e_
    # check: smoothed over 47 h^-1 Mpc against the root on the box's usable region (apron 250)
    from scipy import ndimage as ndi
    cm = m.reshape(512, 2, 512, 2, 512, 2).mean(axis=(1, 3, 5))
    rt_ = onp.asarray(root_m[o:o + 512, o:o + 512, o:o + 512], onp.float32)
    a_, b_ = ndi.gaussian_filter(cm, 12, mode="wrap"), ndi.gaussian_filter(rt_, 12, mode="wrap")
    s_in = (slice(64, 448),) * 3
    x_, y_ = a_[s_in].ravel().astype(onp.float64), b_[s_in].ravel().astype(onp.float64)
    chk = dict(one_minus_r=float(1 - onp.corrcoef(x_, y_)[0, 1]), mean_ratio_minus_1=float(x_.mean() / y_.mean() - 1), var_ratio=float(x_.var() / y_.var()),
               box_mean=float(m.mean(dtype=onp.float64)), sigma=float(m.std(dtype=onp.float64)), max=float(m.max()))
    onp.save(OUT / f"box{k}_matter.npy", m)
    info[str(k)] = dict(offset_root_cells=o, centre_d=centre_d, obs_in_box=obs_true.tolist(), noise=mo, check_vs_root_47mpc=chk,
                        t_s=time.time() - tb)
    (OUT / "boxes.json").write_text(json.dumps(info, indent=1))
    log(f"box {k} done in {time.time() - tb:.0f} s: vs root (47 h^-1 Mpc, usable region) 1 - r {chk['one_minus_r']:.1e}, mean ratio "
        f"{chk['mean_ratio_minus_1']:+.1e}, var ratio {chk['var_ratio']:.3f}; sigma {chk['sigma']:.2f}, max {chk['max']:.0f}")
    del m, cm, rt_
log("DONE")
