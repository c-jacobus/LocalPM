"""The graded full-sky lightcone "onion", FORWARD only (DIFFPM_DESIGN.md sec 20; user 2026-11-23: "a multi-stage job in the forward direction
on a R = 5 Gpc sphere where up to R = .25 is 2048 / Gpc, then dropping in factors of 2 per chunk to be 256 / Gpc on the outside").

Nested tier boxes (hyppm/lightcone/nested.py), all concentric on the observer, run as a STREAM: one tier at a time, coarse to fine, each
tier's fields written to scratch and freed; a child gets from its parent only (1) the parent's noise on the child's box (the scaling
coefficients of the child's noise: wavelet identity), (2) the parent's coarse noise and coarse 2LPT source (the child's long band).

Layouts (ON_LAYOUT; tiers coarse to fine, each box concentric on the observer):
  graded      PRODUCTION (2026-11-26, DIFFPM_DESIGN.md 20.3): 256 tier 10 Gpc/h (2560^3, R <= 5 Gpc/h active) > 512 and 1024 tiers RIGHT-SIZED
              to 1280^3 (2.5 / 1.25 Gpc/h) > 2048 tier 1536^3 (0.75 Gpc/h); default tile cores 256, 320, 320, 384
  full        the first layout: every fine tier 1536^3;  slim  every fine tier 1280^3 (the 2048 tier fails its gate there, 20.3)
  multiscale  cluster-centred 5-tier variant (to 4096 per Gpc/h);  uni512 / uni512big  one 512 tier on a 3 / 4 Gpc/h box (timing only)
  pilot / mid small machinery checks

Options (environment):
  geometry    ON_TIERS (first k tiers), ON_C (tile core per tier), ON_CELLS (a tier's box in cells), ON_NDEV (GPUs, one process),
              ON_ACTIVE_FINE (slim: no N-body beyond a fine tier's science radius), ON_ENV<i> (JSON engine settings for tier i)
  engine      ON_LP_COARSE (2 = the coarse long-range source, the DEFAULT here; 0 = fine), ON_IC_PARK, ON_CROP_IR, ON_KS1024 / ON_KS2048 /
              ON_LEV2048 (IR split), ON_NP_FINE / ON_AINI_FINE (steps / start of the 1024 + tiers); recommended with them:
              LH_ALLOC=bfc and LH_FWD_ICW_CACHE_GIB=30 (45 at the root) on 80 GB cards (DIFFPM_DESIGN.md 20.2-20.4)
  noise       ON_SEED; ON_BLOCK_NOISE=1 (EVERY tier's noise on demand on the GPUs, DIFFPM_DESIGN.md 21.1: the root block-owned, each finer
              tier composed from its parent's provider + its own block-owned details; no noise on the host or in the hand-over; ON_BLOCK_IMPL,
              ON_BLOCK_CACHE / ON_BLOCK_DCACHE / ON_BLOCK_CCACHE = blocks kept per device for root / details / composed; ON_BLOCK_OWNER=1
              (default): the running tier's composed blocks made once on an owner GPU and kept, copied over NVLink to the consumers;
              ON_BLOCK_OWNER_GIB = auto (default: kept on the GPUs up to ON_BLOCK_OWNER_DEV_GIB = 2.5 GiB per GPU, else in pinned host) | GiB); ON_DETAIL_N (draw a tier's wavelet details for a larger centred box and crop: same small scales across box sizes),
              ON_EPS_CHILD_N (hand over a larger centred noise crop, for children of several sizes), ON_SHIFT_ROOT / ON_SHIFT_REF (move the nest)
  staging     ON_START=k (tiers < k: noise + IC stage only), ON_LOAD_STATE=1 (load tier k-1's hand-over instead), ON_START=<tiers> (the IC chain
              alone: every hand-over written), ON_STOP=k (end the stream after tier k), ON_STOP_AFTER=k (exit right after tier k -- one tier
              per process; a finished tier's BFC pool is not returned, so the next tier in the same process can run out of memory)
  output      ON_OUT, ON_SAVE (whole-box field; default only up to ON_SAVE_MAXN = 1536 cells), ON_REPS (passes), ON_CHECK (pilot checks)
  timing      ON_TIMING=1 (passes only, nothing written to the run directory, one tier per process -> results/onion_timing_<layout>_tier<i>
              <ON_TIMING_TAG>.json), ON_TIMING_SAVE (the field, for equivalence gates); with LH_PROF=1 each pass records the engine's sections
  Launchers: slurm/onion_bench_protocol.sbatch (timing protocol, 20.4), slurm/onion_multinode.sbatch (tier-parallel on 4 nodes),
  slurm/onion_tier_timing_80gb.sbatch, slurm/onion_uni512_c512_class.sbatch.

Checks made here, on the host, while the arrays are in memory:
  * wavelet: an INDEPENDENT numpy analysis of each child's noise must return the parent's noise on its box (scaling coefficients) and the
    detail coefficients that were put in; each tier's noise is unit white (variance, kurtosis);
  * absolute: sigma / skewness / max of each tier's lightcone matter field in radial shells;
  * seams: a child's field block-averaged to its parent's cells against the parent's own field on the child's box, by distance to the
    child's faces (raw and smoothed); thin slabs through the observer are saved for the composite figure (plot_onion.py).
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as onp

LAYOUT = os.environ.get("ON_LAYOUT", "pilot")
NDEV = int(os.environ.get("ON_NDEV", 4))
OUT = Path(os.environ.get("ON_OUT", f"/pscratch/sd/c/cjacobus/hyppm_runs/onion/{LAYOUT}"))
OUT.mkdir(parents=True, exist_ok=True)
CHECK = os.environ.get("ON_CHECK", "1" if LAYOUT == "pilot" else "0") == "1"
NPF = os.environ.get("ON_NP_FINE", "")                    # steps of the 1024 / 2048 tiers (default: the engine's)
T0 = time.time()
log = lambda *a: print(f"[onion {time.time() - T0:7.0f} s]", *a, flush=True)

import jax
import jax.numpy as jnp
from hyppm.lightcone import nested as NS
from hyppm.ic import wavelet as wv

# ---------------------------------------------------------------- the layout: (tier per Gpc/h, tiles per axis of C = 256, buffer, ghost)
C = 256
if LAYOUT == "full":
    LAY = [(256, 10, 8, 8), (512, 6, 16, 16), (1024, 6, 32, 32), (2048, 6, 64, 64)]
    RSCI = [5000.0, 1000.0, 500.0, 250.0]                  # each tier's science radius (Mpc/h): the tier is used inside it, down to the child's
elif LAYOUT == "multiscale":                               # 2026-11-24 (user, visualizations/onion_zoom_b): square science regions of
    # half-width 1500 / 500 / 125 / 50 Mpc/h for the 512 / 1024 / 2048 / 4096 tiers, each box >= 125 Mpc/h beyond its region (measured
    # aprons: <= 94 Mpc/h at 1024 / 2048, sec 20.1), except the 4096 tier (75 Mpc/h). The 4096 tier's buffer / ghost are 96 / 32 cells
    # (23 / 7.8 Mpc/h, not 31 / 31: a 768^3 tile window does not fit a GPU) -- a tile window of 512^3 as at the 2048 tier.
    LAY = [(256, 10, 8, 8), (512, 8, 16, 16), (1024, 6, 32, 32), (2048, 4, 64, 64), (4096, 4, 96, 32)]   # tiles per axis even: the tile
    # count must divide over the GPUs (7^3 / 5^3 failed the build assert on 4 GPUs); margins 500 / 250 / 125 / 75 h^-1 Mpc
    RSCI = [5000.0, 1500.0, 500.0, 125.0, 50.0]
elif LAYOUT == "slim":                                    # 2026-11-26 (forward-cost item 1): the full layout with the fine tiers RIGHT-SIZED to their science
    # radius + apron: 1280 cells (2 x 512 + 2 x 128) instead of 1536 at 512 / 1024 / 2048 per Gpc/h; margin 128 cells = 250 / 125 / 62.5 Mpc/h
    # beyond the science radius (gated aprons 150 Mpc/h at the 512 tier for matter, scaling with dx). Use ON_C=256,320,320,320 (4^3 tiles).
    LAY = [(256, 10, 8, 8), (512, 5, 16, 16), (1024, 5, 32, 32), (2048, 5, 64, 64)]
    RSCI = [5000.0, 1000.0, 500.0, 250.0]
elif LAYOUT == "graded":                                  # 2026-11-26 (user: "right-size 512-1024"): the 512 / 1024 tiers right-sized (1280^3, gated: <= 1e-5 /
    # <= 7e-5 inside the science radius, DIFFPM_DESIGN.md 20.3), the 2048 tier keeps a wider margin (1536^3 default; ON_CELLS overrides).
    LAY = [(256, 10, 8, 8), (512, 5, 16, 16), (1024, 5, 32, 32), (2048, 6, 64, 64)]
    RSCI = [5000.0, 1000.0, 500.0, 250.0]
elif LAYOUT == "uni512":                                  # ONE uniform tier, 512 per Gpc/h, 3 Gpc/h box (the code-comparison's "ours at uniform 512":
    LAY = [(512, 6, 16, 16)]                               # distance classes via ON_ENV0 LH_OBSZ, timing only)
    RSCI = [1e9]
elif LAYOUT == "uni512big":                               # the same at 4 Gpc/h (2048^3): with ON_C=512 it is 4^3 = 64 tiles of 512 + 16 + 16
    LAY = [(512, 8, 16, 16)]
    RSCI = [1e9]
elif LAYOUT == "mid":                                      # the full layout's tiers on half-size boxes (a faster end-to-end run)
    LAY = [(256, 6, 8, 8), (512, 4, 16, 16), (1024, 4, 32, 32), (2048, 4, 64, 64)]
    RSCI = [3000.0, 600.0, 300.0, 150.0]
else:
    LAY = [(256, 4, 8, 8), (512, 2, 16, 16), (1024, 2, 32, 32), (2048, 2, 64, 64)]
    RSCI = [2000.0, 250.0, 125.0, 62.5]
NT = int(os.environ.get("ON_TIERS", len(LAY)))
LAY, RSCI = LAY[:NT], RSCI[:NT]
# ON_C = "c0,c1,..." (2026-11-24): the tile core PER TIER (default 256 everywhere; the layouts above count tiles of 256). A fine tier's
# buffer + ghost are a fixed PHYSICAL width (64 + 64 cells at 2048 per Gpc/h): with C = 256 its window is 512^3 = 8x the core, with
# C = 384 4.6x -- fewer, bigger tiles do less padding work. Tiles per axis must stay even (groups of 4 per plane).
# ON_CELLS = "n0,n1,..." (2026-11-26): the tier BOX in cells (overrides the layout's tiles x 256; 0 / missing = the layout's).
_cells = [int(v) for v in os.environ.get("ON_CELLS", "").split(",") if v]
LAY = [(npg, (_cells[i] / C if i < len(_cells) and _cells[i] else tl), b, g) for i, (npg, tl, b, g) in enumerate(LAY)]
_cs_def = {"graded": [256, 320, 320, 384], "slim": [256, 320, 320, 320]}.get(LAYOUT, [])
_cs = [int(v) for v in os.environ.get("ON_C", "").split(",") if v] or _cs_def or [C] * len(LAY)
CS = (_cs + [C] * len(LAY))[:len(LAY)]
for _i, (_npg, _tl, _b, _g) in enumerate(LAY):
    assert round(_tl * C) % CS[_i] == 0, f"tier {_i}: {_tl * C} cells are not a multiple of the tile core {CS[_i]}"
LAY = [(npg, int(round(tl * C)) // CS[i], b, g) for i, (npg, tl, b, g) in enumerate(LAY)]
# HYPPM_IC_IR_KS is the split scale AT THE 512 TIER: the engine scales it with the spacing (k_s = KS * 1.953125 / dx), so ONE value is
# self-similar across tiers (k_s x IR lattice = 0.78 everywhere). The first full run passed 0.1 at the 1024 / 2048 tiers = k_s 0.2 / 0.4
# on 7.8 Mpc/h lattices (the 2048 tier at its lattice Nyquist: wrong field beyond ~125 Mpc/h of the centre).
KS = {512: (0.05, 1), 1024: (float(os.environ.get("ON_KS1024", 0.05)), 1), 2048: (float(os.environ.get("ON_KS2048", 0.05)), int(os.environ.get("ON_LEV2048", 1))),
      4096: (0.05, 1)}
specs = []
for i, (npg, tl, b, g) in enumerate(LAY):
    env = dict(LH_FWD_LEAN="1", LH_IC_GSPLIT="1")
    # 2026-11-26 (user: "Make the COARSE=2 the default for these large runs"): the 2LPT long-range source on the 2x coarser grid (DIFFPM_DESIGN.md
    # 20.3: matter power within 1e-4, FD gradient unchanged, tile forward -14%); ON_LP_COARSE=0 for the fine deposit
    env["LH_LP_COARSE"] = os.environ.get("ON_LP_COARSE", "2")
    if LAYOUT != "pilot":                                  # no IC windows parked in pinned host memory (7 window fields per tile: ~11
        env["LH_IC_PARK"] = os.environ.get("ON_IC_PARK", "0")   # whole-box fields; the mid layout was OOM-killed at 212 GiB): regenerate them
    if i == 0 and LAYOUT != "pilot":
        env["LH_ACTIVE_R"] = repr(RSCI[0] + 100.0)
    elif i and LAYOUT == "slim" and os.environ.get("ON_ACTIVE_FINE", "1") == "1":
        env["LH_ACTIVE_R"] = repr(RSCI[i] + 100.0)          # slim: a fine tier's tiles beyond its science radius run no N-body
    if i:
        env.update(HYPPM_IC_IR_KS=repr(KS[npg][0]), HYPPM_IC_IR_LEV=str(KS[npg][1]))
        if NPF and npg >= 1024:
            env.update(LH_NP=NPF, CH_A_INI=os.environ.get("ON_AINI_FINE", "0.05"))
    env.update(json.loads(os.environ.get(f"ON_ENV{i}", "{}")))
    off = (0, 0, 0)
    if i:
        n_par, n_me = LAY[i - 1][1] * CS[i - 1], tl * CS[i]
        o = (n_par - n_me // 2) // 2
        assert o % 16 == 0 and o >= 0, (i, o)
        off = (o, o, o)
    specs.append(NS.TierSpec(npg, CS[i], tl, buffer=b, ghost=g, offset=off, env=env))
log(f"layout {LAYOUT}: " + " > ".join(f"{npg}/Gpc {tl * c_}^3 = {tl * c_ * 1000.0 / npg:.0f} Mpc/h ({tl}^3 tiles of {c_})" for (npg, tl, _, _), c_ in zip(LAY, CS)) + f"; {NDEV} GPUs")
# ON_SNAPSHOT = a_end (2026-11-27): every tier is the flat-sky SNAPSHOT forward at that epoch (Nested(snapshot=)); with SN_MOVIE=1 the tiles
# also deposit the centre slab at SN_MOVIE_NF epochs from SN_MOVIE_AMIN (hyppm/lightcone/movie_overrides.py) -> tier{i}_movie.npy
SNAP = float(os.environ["ON_SNAPSHOT"]) if os.environ.get("ON_SNAPSHOT") else None
MOVIE = os.environ.get("SN_MOVIE", "0") == "1"
assert not MOVIE or SNAP is not None, "SN_MOVIE=1 needs ON_SNAPSHOT"
M = NS.Nested(specs, devices=NDEV, warm=False, crop_ir=int(os.environ.get("ON_CROP_IR", 16)), snapshot=SNAP)
log("tiers built")


def rss():
    """(current, peak) resident host memory of this process, GiB."""
    v = {}
    for l in open("/proc/self/status"):
        if l.startswith(("VmRSS", "VmHWM")):
            v[l.split(":")[0]] = int(l.split()[1]) / 2 ** 20
    return v.get("VmRSS", 0.0), v.get("VmHWM", 0.0)


# ---------------------------------------------------------------- host-side pieces
def gen_normal(shape, seed, lead=()):
    """unit white noise (float32) in parallel slabs along the first spatial axis: slab i from the generator seeded (seed, i)."""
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
    """a[..., r0, r1, r2] with periodic ranges r = [(lo, hi)] * 3 (indices may be negative / beyond the period)."""
    ix = [onp.arange(lo, hi) % a.shape[-3 + k] for k, (lo, hi) in enumerate(r)]
    return a[..., ix[0][:, None, None], ix[1][None, :, None], ix[2][None, None, :]]


def synth_blocked(cpar, d, block=256):
    """the child's noise eps = W^T (cpar, d) (one level, periodic on the child's box) in BLOCKS: each fine block from its coefficient
    windows by the window form of the transform (hyppm/ic/wavelet.py) on GPU 0. cpar (h, h, h), d (7, h, h, h) -> (2h)^3 numpy."""
    h = cpar.shape[0]
    n = 2 * h
    assert n % block == 0 and block % 2 == 0
    (a0, b0), = [wv.window_boxes((0, 0, 0), (block,) * 3, 1)[0]]
    f = jax.jit(lambda cw, dw: wv.synthesize_window(cw, [dw], (0, 0, 0), (block,) * 3))
    out = onp.empty((n, n, n), onp.float32)
    for x in range(0, n, block):
        for y in range(0, n, block):
            for z in range(0, n, block):
                r = [(v // 2 + a0[k], v // 2 + b0[k]) for k, v in enumerate((x, y, z))]
                out[x:x + block, y:y + block, z:z + block] = onp.asarray(f(jnp.asarray(take3(cpar, r)), jnp.asarray(take3(d, r))))
    return out


def np_analyze(x, bands):
    """INDEPENDENT numpy analysis of one level (periodic): sub-band b = 4 bx + 2 by + bz (0 = scaling), from the filter definition
    lo[i] = sum_j f_j x[(2 i + j - s) mod n], hi with g_j = (-1)^j f_{J-1-j}. bands: list of b. -> {b: (n/2)^3}."""
    f, g, s = wv.filters("coif3")
    J = len(f)

    def ax(a, k, filt):
        n = a.shape[k]
        o = onp.zeros(a.shape[:k] + (n // 2,) + a.shape[k + 1:], onp.float64)
        for j in range(J):
            idx = (2 * onp.arange(n // 2) + j - s) % n
            o += filt[j] * onp.take(a, idx, axis=k)
        return o
    out = {}
    for b in bands:
        bx, by, bz = (b >> 2) & 1, (b >> 1) & 1, b & 1
        y = ax(x, 2, g if bz else f)
        y = ax(y, 1, g if by else f)
        out[b] = ax(y, 0, g if bx else f)
    return out


def moments(a):
    a = onp.asarray(a, onp.float64).ravel()
    m = a.mean(); s = a.std()
    return float(m), float(s), float(((a - m) ** 3).mean() / s ** 3), float(((a - m) ** 4).mean() / s ** 4 - 3)


def radial(m, dx, edges):
    """shell statistics of a lightcone field around the box centre: per radial bin (count, mean, variance, third moment, max)."""
    n = m.shape[0]
    c2 = (((onp.arange(n) + 0.5 - n / 2) * dx) ** 2).astype(onp.float32)
    e2 = onp.asarray(edges, onp.float64) ** 2
    nb = len(edges) - 1
    acc = onp.zeros((5, nb))
    acc[4] = -onp.inf

    def one(i):
        r2 = c2[i] + c2[:, None] + c2[None, :]
        ib = onp.searchsorted(e2, r2.ravel(), side="right") - 1
        ok = (ib >= 0) & (ib < nb)
        v = m[i].ravel()[ok].astype(onp.float64); ib = ib[ok]
        o = onp.zeros((5, nb)); o[4] = -onp.inf
        o[0] = onp.bincount(ib, minlength=nb); o[1] = onp.bincount(ib, v, nb); o[2] = onp.bincount(ib, v * v, nb); o[3] = onp.bincount(ib, v ** 3, nb)
        onp.maximum.at(o[4], ib, v)
        return o
    with ThreadPoolExecutor(32) as ex:
        for o in ex.map(one, range(n)):
            acc[:4] += o[:4]; acc[4] = onp.maximum(acc[4], o[4])
    cnt = onp.maximum(acc[0], 1)
    mean = acc[1] / cnt; var = acc[2] / cnt - mean ** 2
    skew = (acc[3] / cnt - 3 * mean * acc[2] / cnt + 2 * mean ** 3) / onp.maximum(var, 1e-30) ** 1.5
    return dict(r_lo=list(map(float, edges[:-1])), r_hi=list(map(float, edges[1:])), count=acc[0].tolist(), mean=mean.tolist(),
                sigma=onp.sqrt(onp.maximum(var, 0)).tolist(), skew=skew.tolist(), max=acc[4].tolist())


def block_mean2(a):
    n = a.shape[0] // 2
    return a.reshape(n, 2, n, 2, n, 2).mean(axis=(1, 3, 5), dtype=onp.float64).astype(onp.float32)


# ---------------------------------------------------------------- the stream
# RESTART (2026-11-23): ON_START = k skips the tile pass and the diagnostics of tiers < k (their records and saved fields are kept); with
# ON_LOAD_STATE=1 tiers < k are not run at all: tier k - 1's hand-over (state_tier{k-1}.npz, written after every tier's IC stage) is
# loaded instead -- one tier per fresh process (the device memory earlier tiers strand on GPU 0 cost the 2048 tier its first run).
START = int(os.environ.get("ON_START", 0))
LOADST = os.environ.get("ON_LOAD_STATE", "0") == "1"
REC = dict(layout=LAYOUT, ndev=NDEV, tiers=[])
if START and (OUT / "onion_record.json").exists():
    REC["tiers"] = json.load(open(OUT / "onion_record.json"))["tiers"][:START]
SEED = int(os.environ.get("ON_SEED", 20261123))
# ---- TRANSLATED REALISATION (2026-11-24, user: "center the entire volume on a dense cluster so the onion zooms can be exactly concentric"):
# ON_SHIFT_ROOT = "sx,sy,sz" (integer cells of the root tier, 3.906 h^-1 Mpc) moves the whole nest so that its centre (the observer) sits
# where a reference run (ON_SHIFT_REF, default the "full" layout: its child boxes of 1536 cells) had the point s * dx_root. The root noise is
# the reference's rolled by -s (exact: it is periodic); a child's detail coefficients are the reference's at index j + (h_ref - h) / 2 +
# s * 2^(i - 1) (one detail cell = the parent's cell) wherever that index exists in the reference's box, fresh unit noise (seed
# SEED + 1000 + i) elsewhere -- a tier finer than the reference's is all fresh. Inside the reference's boxes the ICs are the reference's,
# translated. The root noise's moments are checked against the reference's record before the roll (the same realisation).
SHIFT = [int(v) for v in os.environ["ON_SHIFT_ROOT"].split(",")] if os.environ.get("ON_SHIFT_ROOT") else None
REF_NCHILD = {1: 1536, 2: 1536, 3: 1536}                  # the reference ("full") layout's child boxes, cells
REF_DIR = Path(os.environ.get("ON_SHIFT_REF", "/pscratch/sd/c/cjacobus/hyppm_runs/onion/full"))


def shifted_details(i, h):
    """tier i's detail coefficients (7, h, h, h) for the translated nest (see SHIFT)"""
    out = gen_normal((h,) * 3, SEED + 1000 + i, lead=(7,))
    frac = 0.0
    if i in REF_NCHILD:
        hr = REF_NCHILD[i] // 2
        ref = gen_normal((hr,) * 3, SEED + i, lead=(7,))
        sl_o, sl_r = [], []
        for a in range(3):
            off = (hr - h) // 2 + SHIFT[a] * 2 ** (i - 1)
            j0, j1 = max(0, -off), min(h, hr - off)
            sl_o.append(slice(j0, j1)); sl_r.append(slice(j0 + off, j1 + off))
        out[(slice(None),) + tuple(sl_o)] = ref[(slice(None),) + tuple(sl_r)]
        frac = float(onp.prod([(s_.stop - s_.start) / h for s_ in sl_o]))
        del ref
    return out, frac


keep = {}                                                  # what a tier leaves for its child / for the seam check
for i, t in enumerate(M.tiers):
    M._enter(i)
    n, dx, npg = t["n"], t["dx"], LAY[i][0]
    SKIP = i < START                                       # a completed tier: noise + IC stage only (what its child needs)
    BLOCKN = os.environ.get("ON_BLOCK_NOISE", "0") == "1"
    BLOCKH = os.environ.get("ON_BLOCK_NOISE", "0") == "host"   # the gate's reference: the providers' noise materialised on the host, old path
    if BLOCKN or BLOCKH:
        # ON_BLOCK_NOISE=1 (DIFFPM_DESIGN.md 21.1): every tier's noise is an ON-DEMAND provider -- the root a BlockNoise, each finer tier a
        # ComposedNoise (the coif3 synthesis of its parent's provider window + its own block-owned details, stream = tier index). Building one
        # generates nothing, so the chain is rebuilt in every process from (seed, impl, offsets): no noise in the hand-over, none on the host.
        from hyppm.ic.block_noise import BlockNoise, ComposedNoise
        _impl = os.environ.get("ON_BLOCK_IMPL", "threefry2x32")
        _bl = lambda m: next(b for b in (256, 128, 64, 32) if m % b == 0)
        def _owner_gib(n_):
            """ON_BLOCK_OWNER_GIB: the per-GPU device budget of a tier's owned noise blocks (beyond it: pinned host). auto (default, 2026-11-28):
            the whole store on the GPUs when it is <= ON_BLOCK_OWNER_DEV_GIB (2.5) per GPU -- the 1280^3 tiers, 2.0 GiB -- else all in pinned
            host (0): on the GPU the 1536^3 2048 tier's 3.4 GiB store left the BFC pool unable to place its 22 GiB IC temporary (21.1)."""
            v = os.environ.get("ON_BLOCK_OWNER_GIB", "auto")
            if v != "auto":
                return float(v)
            per = n_ ** 3 * 4 / NDEV / 2 ** 30
            return None if per <= float(os.environ.get("ON_BLOCK_OWNER_DEV_GIB", 2.5)) else 0.0
        if i == 0:
            PROV = [BlockNoise((n,) * 3, block=_bl(n), seed=SEED, stream=0, impl=_impl, cache_blocks=int(os.environ.get("ON_BLOCK_CACHE", 64)))]
        else:
            _dn = [v for v in os.environ.get("ON_DETAIL_N", "").split(",") if v]
            _nd = (int(_dn[min(i - 1, len(_dn) - 1)]) if _dn else n) // 2
            _od = (_nd - n // 2) // 2
            PROV.append(ComposedNoise(PROV[i - 1], (specs[i].offset[0],) * 3, n,
                                      BlockNoise((_nd,) * 3, block=_bl(_nd), seed=SEED, stream=i, lead=(7,), impl=_impl,
                                                 cache_blocks=int(os.environ.get("ON_BLOCK_DCACHE", 32))),
                                      detail_offset=(_od,) * 3, block=_bl(n), cache_blocks=int(os.environ.get("ON_BLOCK_CCACHE", 96)),
                                      owner=(jax.local_devices()[:NDEV] if os.environ.get("ON_BLOCK_OWNER", "1") == "1" else None),
                                      owner_gib=_owner_gib(n)))
            for _p in PROV[1:i]:                          # an ancestor's owned blocks of ITS tile pass: refilled only on this tier's footprint
                _p.drop()
    if SKIP and LOADST:
        if i == START - 1:
            st_ = onp.load(OUT / f"state_tier{i}.npz")
            keep["glo"], keep["g2"] = st_["glo"], st_["g2"]
            if "eps_child" in st_:
                keep["eps_child"] = st_["eps_child"]
            t["lw"] = int(st_["lw"])
            if i:
                t["FIC"].IR_EXT["fields"] = (st_["ext0"], st_["ext1"]); t["FIC"].IR_EXT["fields2"] = st_["ext2"]
            if i + 1 < len(M.tiers) and (OUT / f"tier{i}_matter.npy").exists():
                nc = M.tiers[i + 1]["n"]; o = specs[i + 1].offset[0]
                keep["m_child"] = onp.array(onp.load(OUT / f"tier{i}_matter.npy", mmap_mode="r")[o:o + nc // 2, o:o + nc // 2, o:o + nc // 2])
            log(f"tier {i}: hand-over loaded from state_tier{i}.npz")
        continue
    rec = dict(tier=i, n_per_gpc=npg, n=n, dx=dx, box_mpc=n * dx, tiles=LAY[i][1] ** 3, core=CS[i], buffer=LAY[i][2], ghost=LAY[i][3], r_science=RSCI[i])
    log(f"=== tier {i}: {npg} per Gpc/h, {n}^3 cells = {n * dx:.0f} Mpc/h, {LAY[i][1] ** 3} tiles of {CS[i]} + {LAY[i][2]} + {LAY[i][3]}")
    t1 = time.time()
    if i == 0 and BLOCKN:
        # the root noise is BLOCK-OWNED and generated on demand on the GPU that cuts a window from it -- no whole-box noise in host memory
        # (62.5 GiB at 2560^3). A different realisation from gen_normal's (pin seed + impl).
        assert SHIFT is None, "ON_BLOCK_NOISE with ON_SHIFT_ROOT: not supported"
        eps = PROV[0]
    elif i == 0 and BLOCKH:
        eps = PROV[0].full()
    elif i == 0:
        eps = gen_normal((n,) * 3, SEED)
        if SHIFT is not None:
            st = max(1, n // 256)
            mo = dict(zip(("mean", "std", "skew", "exkurt"), moments(eps[::st, ::st, ::st])))
            ref = json.load(open(REF_DIR / "onion_record.json"))["tiers"][0]["noise"]
            dif = max(abs(mo[k] - ref[k]) for k in mo)
            log(f"translated nest: root noise moments vs the reference's record: max |diff| {dif:.1e}")
            assert dif < 1e-9, ("the root noise is not the reference realisation", mo, ref)
            eps = onp.roll(eps, [-v for v in SHIFT], axis=(0, 1, 2))
            rec["shift_root_cells"] = SHIFT
            rec["shift_mpc"] = [v * dx for v in SHIFT]
            log(f"root noise rolled by {[-v for v in SHIFT]} cells: the nest's centre = the reference's {[round(v * dx, 2) for v in SHIFT]} h^-1 Mpc")
    elif BLOCKN:
        assert SHIFT is None, "ON_BLOCK_NOISE with ON_SHIFT_ROOT: not supported"
        eps = PROV[i]
        keep.pop("eps_child", None)
        rec["t_synth_s"] = 0.0
        # the wavelet check on a slab, every field through the providers' windows: analysis along x of fine planes [2 i0 - s, 2 (i1 - 1) - s + J)
        tw = time.time()
        f_, g_, s_ = wv.filters("coif3")
        i0, i1 = 96, 160
        h_ = n // 2
        sub = onp.asarray(eps.window((2 * i0 - s_, 0, 0), (2 * (i1 - 1) - s_ + len(f_) - (2 * i0 - s_), n, n)))
        cpar_s = onp.asarray(eps.coarse.window((i0, 0, 0), (i1 - i0, h_, h_)))
        d_s = onp.asarray(eps.det.window((i0, 0, 0), (i1 - i0, h_, h_)))
        def ax_p(a, k, filt):
            m_ = a.shape[k]
            o_ = onp.zeros(a.shape[:k] + (m_ // 2,) + a.shape[k + 1:], onp.float64)
            for j in range(len(filt)):
                o_ += filt[j] * onp.take(a, (2 * onp.arange(m_ // 2) + j - s_) % m_, axis=k)
            return o_
        def ax_x(a, filt):
            o_ = onp.zeros((i1 - i0,) + a.shape[1:], onp.float64)
            for j in range(len(filt)):
                o_ += filt[j] * a[2 * onp.arange(i1 - i0) + j]
            return o_
        res = {b: ax_x(ax_p(ax_p(sub, 2, fz), 1, fy), fx) for b, (fz, fy, fx) in {0: (f_, f_, f_), 7: (g_, g_, g_), 1: (g_, f_, f_), 4: (f_, f_, g_)}.items()}
        rec["wavelet"] = dict(scaling_max_abs=float(abs(res[0] - cpar_s).max()), detail7_max_abs=float(abs(res[7] - d_s[6]).max()),
                              detail1_max_abs=float(abs(res[1] - d_s[0]).max()), detail4_max_abs=float(abs(res[4] - d_s[3]).max()),
                              whole_box=False, slab=[i0, i1], provider=True, t_check_s=time.time() - tw)
        del sub, res, cpar_s, d_s
        log(f"wavelet check (provider windows): scaling (parent noise) max |diff| {rec['wavelet']['scaling_max_abs']:.2e}, details "
            f"{rec['wavelet']['detail7_max_abs']:.2e} / {rec['wavelet']['detail1_max_abs']:.2e} / {rec['wavelet']['detail4_max_abs']:.2e} ({time.time() - tw:.0f} s)")
        tr = time.time()
        _, _, rt, _ = M._glue_fns(i)
        f = rt(jnp.asarray(keep["glo"], t["DT"]), jnp.asarray(keep["g2"], t["DT"]), M._parent_ext(i))
        t["FIC"].IR_EXT["fields"] = (onp.asarray(f[0]), onp.asarray(f[1]))
        t["FIC"].IR_EXT["fields2"] = onp.asarray(f[2])
        rec["t_root_s"] = time.time() - tr
        del f
    else:
        cpar = keep.pop("eps_child")                      # the parent's noise on this box: (n / 2)^3
        if cpar.shape[0] != n // 2:                       # a larger centred hand-over (ON_EPS_CHILD_N): this box's part
            _oc = (cpar.shape[0] - n // 2) // 2
            cpar = onp.ascontiguousarray(cpar[_oc:_oc + n // 2, _oc:_oc + n // 2, _oc:_oc + n // 2])
        if SHIFT is None:
            # ON_DETAIL_N=<cells> (2026-11-26, the slim-layout gate): draw the detail coefficients for a CENTRED box of that size and crop this
            # box's part, so a right-sized tier has the same small-scale noise as the full-size tier on their common region
            _dn = [v for v in os.environ.get("ON_DETAIL_N", "").split(",") if v]      # one value for every tier, or one per tier (tier 1 first)
            _nd = (int(_dn[min(i - 1, len(_dn) - 1)]) if _dn else n) // 2
            d = (onp.asarray(PROV[i].det.window((0, 0, 0), (n // 2,) * 3)) if BLOCKH else gen_normal((_nd,) * 3, SEED + i, lead=(7,)))
            if _nd != n // 2 and not BLOCKH:
                _o = (_nd - n // 2) // 2
                d = onp.ascontiguousarray(d[:, _o:_o + n // 2, _o:_o + n // 2, _o:_o + n // 2])
        else:
            d, rec["shift_detail_from_reference"] = shifted_details(i, n // 2)
            log(f"translated details: {rec['shift_detail_from_reference']:.3f} of this tier's coefficients from the reference realisation")
        eps = synth_blocked(cpar, d, block=256 if n % 256 == 0 else 128)
        rec["t_synth_s"] = time.time() - t1
        # ---- the wavelet decomposition, checked by an independent numpy analysis (a 128-coarse-cell slab along x is enough to see
        # every block boundary of the blocked synthesis in y, z; the pilot does the whole box)
        tw = time.time()
        if CHECK:
            an = np_analyze(eps, [0, 7, 1, 4])
            rec["wavelet"] = dict(scaling_max_abs=float(abs(an[0] - cpar).max()), detail7_max_abs=float(abs(an[7] - d[6]).max()),
                                  detail1_max_abs=float(abs(an[1] - d[0]).max()), detail4_max_abs=float(abs(an[4] - d[3]).max()), whole_box=True)
            ref = onp.asarray(jax.jit(lambda c_, d_: wv.synthesize(c_, [d_]))(jnp.asarray(cpar), jnp.asarray(d)))
            rec["wavelet"]["blocked_vs_periodic_max_abs"] = float(abs(eps - ref).max())
            del ref, an
        else:
            # a slab: analysis along x needs fine planes [2 i - s, 2 i - s + J): take coarse planes 96 .. 160 (crosses the block edge at
            # fine 256) from a fine slab with margin
            f_, g_, s_ = wv.filters("coif3")
            i0, i1 = 96, 160
            fl = onp.arange(2 * i0 - s_, 2 * (i1 - 1) - s_ + len(f_)) % n
            sub = eps[fl]                                  # (nfine, n, n)
            # analysis of the slab: x by hand (non-periodic inside the slab), y / z periodic
            def ax_p(a, k, filt):
                m_ = a.shape[k]
                o = onp.zeros(a.shape[:k] + (m_ // 2,) + a.shape[k + 1:], onp.float64)
                for j in range(len(filt)):
                    o += filt[j] * onp.take(a, (2 * onp.arange(m_ // 2) + j - s_) % m_, axis=k)
                return o
            def ax_x(a, filt):
                o = onp.zeros((i1 - i0,) + a.shape[1:], onp.float64)
                for j in range(len(filt)):
                    o += filt[j] * a[2 * onp.arange(i1 - i0) + j]
                return o
            res = {}
            for b, (fz, fy, fx) in {0: (f_, f_, f_), 7: (g_, g_, g_), 1: (g_, f_, f_), 4: (f_, f_, g_)}.items():
                res[b] = ax_x(ax_p(ax_p(sub, 2, fz), 1, fy), fx)
            rec["wavelet"] = dict(scaling_max_abs=float(abs(res[0] - cpar[i0:i1]).max()), detail7_max_abs=float(abs(res[7] - d[6][i0:i1]).max()),
                                  detail1_max_abs=float(abs(res[1] - d[0][i0:i1]).max()), detail4_max_abs=float(abs(res[4] - d[3][i0:i1]).max()),
                                  whole_box=False, slab=[i0, i1])
            del sub, res
        rec["wavelet"]["t_check_s"] = time.time() - tw
        log(f"wavelet check: scaling (parent noise) max |diff| {rec['wavelet']['scaling_max_abs']:.2e}, details {rec['wavelet']['detail7_max_abs']:.2e} / "
            f"{rec['wavelet']['detail1_max_abs']:.2e} / {rec['wavelet']['detail4_max_abs']:.2e}"
            + (f", blocked vs periodic transform {rec['wavelet']['blocked_vs_periodic_max_abs']:.2e}" if CHECK else "") + f" ({time.time() - tw:.0f} s)")
        del cpar, d
        # ---- the long band from the parent's coarse fields
        tr = time.time()
        _, _, rt, _ = M._glue_fns(i)
        f = rt(jnp.asarray(keep["glo"], t["DT"]), jnp.asarray(keep["g2"], t["DT"]), M._parent_ext(i))
        if CHECK and M.crop_ir:                             # the cropped prolongation against the whole-parent-box one
            M2 = M.crop_ir; M.crop_ir = 0; M._glue.pop(i)
            f0 = M._glue_fns(i)[2](jnp.asarray(keep["glo"], t["DT"]), jnp.asarray(keep["g2"], t["DT"]), M._parent_ext(i))
            rec["crop_ir_rel"] = [float(onp.sqrt(((onp.asarray(a) - onp.asarray(b)) ** 2).mean() / (onp.asarray(b) ** 2).mean())) for a, b in zip(f, f0)]
            log(f"long band, cropped vs whole-box prolongation (rel rms of delta / phi / phi_2 fields): {rec['crop_ir_rel']}")
            M.crop_ir = M2; M._glue.pop(i); del f0
        t["FIC"].IR_EXT["fields"] = (onp.asarray(f[0]), onp.asarray(f[1]))
        t["FIC"].IR_EXT["fields2"] = onp.asarray(f[2])
        rec["t_root_s"] = time.time() - tr
        del f
    rec["t_noise_s"] = time.time() - t1
    # sample moments of the noise (a 256^3 corner and a strided sample)
    _smp = (onp.asarray(eps.block_at(1, 2, 3)) if hasattr(eps, "block_at") else eps[::max(1, n // 256), ::max(1, n // 256), ::max(1, n // 256)])
    rec["noise"] = dict(zip(("mean", "std", "skew", "exkurt"), moments(_smp)))
    del _smp
    log(f"host RSS with the noise in memory {rss()[0]:.0f} GiB (one field of this tier = {n ** 3 * 4 / 2 ** 30:.1f} GiB)")
    log(f"noise ready in {rec['t_noise_s']:.0f} s; sample std {rec['noise']['std']:.4f}, excess kurtosis {rec['noise']['exkurt']:+.4f}")
    # ---- what the child needs of the noise, taken now; then the noise is handed to the engine as ONE host (CPU-backend) array and the
    # numpy copy is dropped (two whole-box copies of the noise were the transient that set the host peak)
    if i + 1 < len(M.tiers) and not BLOCKN:
        nc = M.tiers[i + 1]["n"]
        o = specs[i + 1].offset[0]
        _ec = int(os.environ.get("ON_EPS_CHILD_N", nc)) // 2           # ON_EPS_CHILD_N: hand over a LARGER centred crop (several child sizes)
        _o2 = o - (_ec - nc // 2) // 2
        keep["eps_child"] = (onp.asarray(eps.window((_o2,) * 3, (_ec,) * 3)) if hasattr(eps, "window") else
                             onp.array(eps[_o2:_o2 + _ec, _o2:_o2 + _ec, _o2:_o2 + _ec]))
    if os.environ.get("ON_EPS_JAX", "1") == "1" and not hasattr(eps, "window"):
        _e = jax.device_put(eps, jax.devices("cpu")[0])
        del eps
        eps = _e
        del _e
        log(f"noise handed over as a host jax array; host RSS {rss()[0]:.0f} GiB (peak {rss()[1]:.0f})")
    # ---- the engine: IC stage, then N-body + crossing + painting
    reps = int(os.environ.get("ON_REPS", 1))
    # ON_TIMING=1 (2026-11-24, the code-comparison cost panel: "remove IC generation and compilation from our lightcone time"): the passes
    # only, nothing written to the run directory; with LH_PROF=1 each pass records the engine's section timers (f.icwin = the tiles' fine
    # IC windows, regenerated inside the tile pass). Pass >= 1 is warm (no compilation). -> results/onion_timing_<layout>_tier<i>.json
    TIMING = os.environ.get("ON_TIMING", "0") == "1"
    PFm = t["M"]["forward"].__globals__.get("PF")
    for rep in range(reps):
        t2 = time.time()
        ic = t["M"]["ic_stage"](eps)
        t3 = time.time()
        log(f"IC stage done; host RSS {rss()[0]:.0f} GiB (peak {rss()[1]:.0f})")
        if BLOCKN and i:
            for _p in PROV[:i]:                           # ancestors served this tier's blocks (all made by the IC stage): free their stores
                _p.drop()                                 # and every stream's LRU (root 64 x 64 MiB + details: 8-13 GiB per GPU at the 2048 tier)
            for _p in PROV[1:i + 1]:
                _p.det.src.drop()
            PROV[i]._cache.clear()
            log(f"tier {i} owned noise blocks: {len(PROV[i]._own)} of {int(onp.prod(PROV[i].nb))}, spilled to pinned host {PROV[i].spilled}")
        if os.environ.get("ON_MEMSTATS", "0") == "1":
            import gc as _gc
            _gc.collect()
            for _d in jax.local_devices()[:NDEV]:
                _st = _d.memory_stats() or {}
                log(f"memstats {_d}: in use {_st.get('bytes_in_use', 0) / 2 ** 30:.2f} GiB, peak {_st.get('peak_bytes_in_use', 0) / 2 ** 30:.2f}, "
                    f"largest free block {_st.get('largest_free_block_bytes', 0) / 2 ** 30:.2f}, limit {_st.get('bytes_limit', 0) / 2 ** 30:.2f}, "
                    f"live arrays {sum(a.nbytes for a in jax.live_arrays() if _d in a.devices()) / 2 ** 30:.2f} GiB")
        if rep == 0 and not TIMING:                        # the hand-over to the child, on disk (restart point)
            t["lw"] = int(round(onp.log2(n / ic[1]["glo"].shape[0])))
            st_ = dict(glo=onp.asarray(ic[1]["glo"]), g2=onp.asarray(ic[1]["g2"]), lw=t["lw"])
            if "eps_child" in keep:
                st_["eps_child"] = keep["eps_child"]
            if i:
                st_.update(ext0=onp.asarray(t["FIC"].IR_EXT["fields"][0]), ext1=onp.asarray(t["FIC"].IR_EXT["fields"][1]), ext2=onp.asarray(t["FIC"].IR_EXT["fields2"]))
            onp.savez(OUT / f"state_tier{i}.npz", **st_)
        if SKIP:
            break
        if PFm is not None and getattr(PFm, "ON", False):
            PFm.clear()
        t3 = time.time()
        if MOVIE and not TIMING:
            _ST = sys.modules["onion_movie_state"]
            _NFm = int(os.environ.get("SN_MOVIE_NF", 600))
            _ST.ACC = dict(arr=onp.zeros((_NFm, n, n), onp.float32), n=n, seen=set(), dup=0, tiles=0)
            log(f"movie accumulator: {_NFm} frames of {n}^2 ({_NFm * n * n * 4 / 2 ** 30:.1f} GiB)")
        _, m = t["M"]["forward"](eps, keep=False, ic=ic)
        m = onp.asarray(m)
        t4 = time.time()
        rec.setdefault("passes", []).append(dict(ic_coarse_s=t3 - t2, forward_s=t4 - t3, host_rss_gib=rss()[0], host_peak_gib=rss()[1]))
        if PFm is not None and getattr(PFm, "ON", False):
            rec["passes"][-1]["prof"] = {k: float(v) for k, v in PFm.acc.items()}
            log(f"pass {rep} sections: " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(PFm.acc.items(), key=lambda kv: -kv[1])))
        if TIMING:
            rec["absolute"] = dict(mean=float(m.mean(dtype=onp.float64)), max=float(m.max()))
            if os.environ.get("ON_TIMING_SAVE"):           # the field itself (equivalence gates of forward-path changes)
                onp.save(os.environ["ON_TIMING_SAVE"], m)
            import subprocess
            rec["gpus"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().split("\n")
            (REPO / "results" / f"onion_timing_{LAYOUT}_tier{i}{os.environ.get('ON_TIMING_TAG', '')}.json").write_text(json.dumps(rec, indent=1))
        if BLOCKN:
            from hyppm.ic.block_noise import stats as _bst, BlockNoise as _BN
            _provs = []
            for _p in PROV[:i + 1]:
                _provs.append(_p)
                if hasattr(_p, "det"):
                    _provs.append(_p.det.src)
            rec.setdefault("provider_stats", []).append(_bst(_provs))
            log(f"pass {rep} providers (since the last report): " + "; ".join(f"{q['kind']} calls {q['calls']} blocks {q['generated']} t {q['t_window']} s sizes {q['sizes']}"
                                                                       for q in rec["provider_stats"][-1]))
        log(f"pass {rep}: IC stage (global coarse levels) {t3 - t2:.1f} s, tiles (ICs + N-body + crossing + painting) {t4 - t3:.1f} s "
            f"= {(t4 - t3) / LAY[i][1] ** 3:.2f} s per tile on {NDEV} GPUs; never crossed: {t['M']['last'].get('nmiss', 0)}; host RSS {rss()[0]:.0f} GiB (peak {rss()[1]:.0f})")
        if rep < reps - 1:
            del m, ic, _                                   # `_` aliases the field in the lean no-tracer forward: holding it kept a whole-box
            import gc; gc.collect()                        # field alive through the next pass (the 2560^3 tier was OOM-killed in pass 1)
    if TIMING and not SKIP:
        log(f"tier {i}: timing passes done -> results/onion_timing_{LAYOUT}_tier{i}.json")
        sys.stdout.flush()
        os._exit(0)                                        # one tier per process; nothing else is written
    if SKIP:
        if i + 1 < len(M.tiers):
            keep["glo"], keep["g2"] = onp.asarray(ic[1]["glo"]), onp.asarray(ic[1]["g2"])
            if i + 1 == START and (OUT / f"tier{i}_matter.npy").exists():   # the seam check of the first tier that runs: its parent's saved field
                nc = M.tiers[i + 1]["n"]; o = specs[i + 1].offset[0]
                keep["m_child"] = onp.array(onp.load(OUT / f"tier{i}_matter.npy", mmap_mode="r")[o:o + nc // 2, o:o + nc // 2, o:o + nc // 2])
        del eps, ic
        import gc; gc.collect()
        log(f"tier {i}: IC stage only (completed before); host RSS {rss()[0]:.0f} GiB")
        continue
    try:
        import subprocess
        rec["gpu_mem_mib"] = [int(v) for v in subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()]
    except Exception:
        pass
    import resource
    rec["host_peak_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    log(f"device memory in use {rec.get('gpu_mem_mib')} MiB; host peak {rec['host_peak_gib']:.0f} GiB; W grid = 2^{t['lw']} dx")
    # ---- what the child needs
    if i + 1 < len(M.tiers):
        nc = M.tiers[i + 1]["n"]
        o = specs[i + 1].offset[0]
        keep["glo"], keep["g2"] = onp.asarray(ic[1]["glo"]), onp.asarray(ic[1]["g2"])
    del eps, ic
    # ---- diagnostics on the field (units of the mean density)
    td = time.time()
    hb = n * dx / 2
    edges = onp.unique(onp.r_[0.0, [e for e in (31.25, 62.5, 125, 187.5, 250, 375, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 6000) if e <= hb], hb])
    if MOVIE:                                              # the frames: save, gate the last one against this field's own slab, absolute checks
        _A = sys.modules["onion_movie_state"].ACC
        k_ = max(1, int(round(4.0 / dx)))
        sl_ = m[:, :, n // 2 - k_:n // 2 + k_].mean(2, dtype=onp.float64)
        fr_ = _A["arr"][-1].astype(onp.float64)
        _rxy = float(os.environ.get("SN_MOVIE_RXY", 0) or 0)    # frames exist only in the view square: gate + absolute checks on it
        if _rxy > 0:
            _h = int(onp.floor(_rxy / dx))
            _cs = slice(n // 2 - _h, n // 2 + _h)
            sl_, fr_ = sl_[_cs, _cs], fr_[_cs, _cs]
            log(f"MOVIE view |x|,|y| <= {_rxy:g} h^-1 Mpc: checks on the central {2 * _h}^2 cells")
        gate = dict(max_abs=float(abs(fr_ - sl_).max()), rel_rms=float(onp.sqrt(((fr_ - sl_) ** 2).mean() / ((sl_ - sl_.mean()) ** 2).mean())),
                    mean_frame=float(fr_.mean()), mean_slab=float(sl_.mean()), tiles=_A["tiles"], dup=_A["dup"])
        a_f = onp.geomspace(float(os.environ.get("SN_MOVIE_AMIN", 0.01)), SNAP, _A["arr"].shape[0])
        ab = []
        for j in sorted(set([0, len(a_f) // 4, len(a_f) // 2, 3 * len(a_f) // 4, len(a_f) - 1])):
            f_ = _A["arr"][j].astype(onp.float64)
            if _rxy > 0:
                f_ = f_[_cs, _cs]
            d_ = f_ / f_.mean() - 1
            ab.append(dict(a=float(a_f[j]), mean=float(f_.mean()), sigma=float(d_.std()), skew=float(((d_ - d_.mean()) ** 3).mean() / d_.std() ** 3),
                           max=float(d_.max()), frac_gt10=float((d_ > 10).mean())))
        rec["movie"] = dict(gate_last_vs_slab=gate, absolute=ab, nf=len(a_f), a_min=float(a_f[0]), a_max=float(a_f[-1]))
        log(f"MOVIE gate (frame a = {SNAP} vs this field's slab): max |diff| {gate['max_abs']:.2e}, rel rms {gate['rel_rms']:.2e}; tiles {gate['tiles']}, repeats {gate['dup']}")
        log("MOVIE absolute (slab delta: a | mean | sigma | skew | max | frac > 10): " + "  ".join(
            f"{q['a']:.3f}: {q['mean']:.4f} | {q['sigma']:.3f} | {q['skew']:+.2f} | {q['max']:.0f} | {q['frac_gt10']:.4f}" for q in ab))
        onp.save(OUT / f"tier{i}_movie.npy", _A["arr"].astype(onp.float16))
        onp.save(OUT / "movie_a.npy", a_f)
        sys.modules["onion_movie_state"].ACC = None
        del _A, fr_, sl_
    if os.environ.get("ON_RADIAL", "1") == "1":
        rec["radial"] = radial(m, dx, edges)
    else:
        rec["radial"] = dict(r_lo=[], r_hi=[], count=[], mean=[], sigma=[], skew=[], max=[])
    rec["mean_box"] = float(m.mean(dtype=onp.float64))
    lo_s = RSCI[i + 1] if i + 1 < len(RSCI) else 0.0
    log(f"ABSOLUTE (lightcone matter, units of the mean; box mean {rec['mean_box']:.6f}): by radius (Mpc/h: mean | sigma(delta) | skewness | max): " + "  ".join(
        f"{a:g}-{b:g}: {mu:.4f} | {sg:.3f} | {sk:+.1f} | {mx:.0f}" for a, b, mu, sg, sk, mx in zip(rec["radial"]["r_lo"], rec["radial"]["r_hi"], rec["radial"]["mean"],
                                                                                          rec["radial"]["sigma"], rec["radial"]["skew"], rec["radial"]["max"])))
    # the seam check against the parent: this tier block-averaged to the parent's cells vs the parent's own field on this box
    if i and "m_child" in keep:
        from scipy import ndimage as ndi
        par = keep.pop("m_child")
        cm = block_mean2(m)
        h = cm.shape[0]
        d1 = onp.minimum(onp.arange(h), h - 1 - onp.arange(h))
        Dm = onp.minimum.reduce(onp.meshgrid(d1, d1, d1, indexing="ij")) * (2 * dx)          # distance to this box's faces (Mpc/h)
        ed = [e for e in (0, 15.625, 31.25, 62.5, 93.75, 125, 187.5, 250, 375, 500, 750) if e < h * dx] + [h * dx]
        prof = {}
        for sg_c in (0.0, 4.0, 12.0):                      # raw, and both smoothed over 4 / 12 parent cells (the resolution difference removed)
            sg_mpc = sg_c
            a_, b_ = (cm, par) if sg_c == 0 else (ndi.gaussian_filter(cm, sg_c, mode="wrap"), ndi.gaussian_filter(par, sg_c, mode="wrap"))
            row = []
            for lo, hi in zip(ed[:-1], ed[1:]):
                s_ = (Dm >= lo) & (Dm < hi)
                x_, y_ = a_[s_].astype(onp.float64), b_[s_].astype(onp.float64)
                row.append(dict(d_lo=lo, d_hi=hi, rel_rms=float(onp.sqrt(((x_ - y_) ** 2).mean() / y_.var())), one_minus_r=float(1 - onp.corrcoef(x_, y_)[0, 1]),
                                mean_ratio_minus_1=float(x_.mean() / y_.mean() - 1), var_ratio=float(x_.var() / y_.var())))
            prof["raw" if sg_c == 0 else f"smoothed{int(sg_c)}"] = row
            log(f"SEAM vs parent ({'raw, parent cells' if sg_c == 0 else 'both smoothed, sigma = %g parent cells = %.0f Mpc/h' % (sg_c, sg_c * 2 * dx)}), by distance to this box's faces (Mpc/h: 1 - r | mean ratio - 1 | variance ratio): "
                + "  ".join(f"{q['d_lo']:g}-{q['d_hi']:g}: {q['one_minus_r']:.1e} | {q['mean_ratio_minus_1']:+.1e} | {q['var_ratio']:.3f}" for q in row))
        rec["seam_vs_parent"] = prof
        onp.save(OUT / f"tier{i}_coarse_on_parent.npy", cm)
        onp.save(OUT / f"tier{i}_parent_on_box.npy", par)
        del par, cm, Dm
    if i + 1 < len(M.tiers):
        nc = M.tiers[i + 1]["n"]
        o = specs[i + 1].offset[0]
        keep["m_child"] = onp.ascontiguousarray(m[o:o + nc // 2, o:o + nc // 2, o:o + nc // 2])
    # thin slabs through the observer (8 Mpc/h thick, mean) in the three orientations, for the composite figure
    k = max(1, int(round(4.0 / dx)))
    onp.savez(OUT / f"tier{i}_slabs.npz", xy=m[:, :, n // 2 - k:n // 2 + k].mean(2), xz=m[:, n // 2 - k:n // 2 + k, :].mean(1),
              yz=m[n // 2 - k:n // 2 + k].mean(0), dx=dx, n=n, r_science=RSCI[i], thick_mpc=2 * k * dx)
    rec["t_diag_s"] = time.time() - td
    if os.environ.get("ON_SAVE", "1" if n <= int(os.environ.get("ON_SAVE_MAXN", 1536)) else "0") == "1":
        ts = time.time()
        onp.save(OUT / f"tier{i}_matter.npy", m)
        rec["t_save_s"] = time.time() - ts
    del m
    import gc; gc.collect()
    rec["t_total_s"] = time.time() - t1
    REC["tiers"].append(rec)
    (OUT / "onion_record.json").write_text(json.dumps(REC, indent=1))
    log(f"tier {i} done in {rec['t_total_s']:.0f} s (diagnostics {rec['t_diag_s']:.0f} s)")
    if os.environ.get("ON_STOP_AFTER") and i >= int(os.environ["ON_STOP_AFTER"]):   # one tier per process, its child's hand-over written
        log(f"ON_STOP_AFTER={i}: stopping"); sys.stdout.flush(); os._exit(0)
    if os.environ.get("ON_STOP") and i >= int(os.environ["ON_STOP"]):     # one stage per process (2026-11-24): every tier is built (so a tier
        break                                                               # hands its child the noise), the stream ends after ON_STOP
REC["t_total_s"] = time.time() - T0
(OUT / "onion_record.json").write_text(json.dumps(REC, indent=1))
(REPO / "results" / f"onion_forward_{LAYOUT}.json").write_text(json.dumps(REC, indent=1))
log(f"DONE: {LAYOUT} in {REC['t_total_s']:.0f} s; tiles forward (last pass) per tier: " + ", ".join(f"{r['passes'][-1]['forward_s']:.0f} s" for r in REC["tiers"]))
