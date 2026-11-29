"""Seamless zoom = an ACTIVE SUBSET of the fine-tier mosaic (2026-11-22, user: "start building seamless zoom"; DIFFPM_DESIGN.md sec 19).

The fine tier on the parent's WHOLE box (the plane of n_f^3 cells, tiles of C), with `LH_ZOOM=lo:hi` -- only the zoom's tiles run the N-body,
crossing and painting; every tile still gives its IC windows and 2LPT long-range deposit. Universe = zoom_small_gate.py's (ZS_CFG, ZS_SEED).
Runs, in ONE process (the same build, LH_ZOOM read at build time, so two builds): ZA_MODE=zoom | full. Compares (mode cmp):
  (1) zoom vs full at the same C: the zoom's cells, by distance to the zoom's faces (must be equal to the run-to-run floor everywhere);
  (2) the gradient for a cotangent supported INSIDE the zoom (smooth random field x the zoom mask): zoom vs full;
  (3) zoom vs zoom_small_gate.py's C = 256 reference (an independent tiling: the mosaic's seam floor);
  (4) cost: forward / gradient of zoom vs full.
    ZS_CFG=512in256 ZA_C=128 ZA_ZOOM=1:3 ZA_MODE=full python zoom_active_gate.py ; ... ZA_MODE=zoom ... ; ZA_MODE=cmp python zoom_active_gate.py
    -> results/zoom_active_<cfg>_c<C>_z<lo>-<hi>.json
"""
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
CFG = os.environ.get("ZS_CFG", "512in256")
CF = {"512in256": dict(par=256, fine=512, B=16, G=16), "256in128": dict(par=256, fine=256, B=8, G=8)}[CFG]
C = int(os.environ.get("ZA_C", 128))
ZOOM = os.environ.get("ZA_ZOOM", "1:3")
MODE = os.environ.get("ZA_MODE", "zoom")
n_f = 2 * CF["par"]
NCH = n_f // C
D = Path(os.environ.get("ZS_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/zoom_small"))
TAG = f"{CFG}_c{C}_z{ZOOM.replace(':', '-').replace(',', '_')}"
import numpy as onp  # noqa: E402

if MODE == "cmp":
    a, b = onp.load(D / f"za_{TAG}_{os.environ.get('ZA_CMP', 'zoom')}.npz"), onp.load(D / f"za_{TAG}_full.npz")
    lo, hi = (int(v) for v in ZOOM.split(",")[0].split(":"))
    s = slice(lo * C, hi * C)
    mz, mf = a["m"][s, s, s].astype(onp.float64), b["m"][s, s, s].astype(onp.float64)
    ref = onp.load(D / f"ref_{CFG}.npz")["m"][s, s, s].astype(onp.float64)
    N = mz.shape[0]
    i_ = onp.arange(N); d1 = onp.minimum(i_, N - 1 - i_)
    Dm = onp.minimum.reduce(onp.meshgrid(d1, d1, d1, indexing="ij"))
    dx = 1000.0 / CF["fine"]
    edges = [e for e in (0, 4, 8, 16, 32, 64, 128) if e <= N // 2]
    rec = dict(cfg=CFG, C=C, zoom=ZOOM, n_tiles_plane=NCH ** 3, profile=[])
    for e0, e1 in zip(edges[:-1], edges[1:]):
        m_ = (Dm >= e0) & (Dm < e1)
        row = dict(d_lo_mpc=e0 * dx, d_hi_mpc=e1 * dx)
        for nm, A_, B_ in (("zoom_vs_full", mz, mf), ("zoom_vs_ref256", mz, ref), ("full_vs_ref256", mf, ref)):
            x_, y_ = A_[m_], B_[m_]
            row[nm] = dict(rel_rms=float(onp.sqrt(((x_ - y_) ** 2).mean() / ((y_ - y_.mean()) ** 2).mean())), one_minus_r=float(1 - onp.corrcoef(x_, y_)[0, 1]))
        rec["profile"].append(row)
    print(f"[za] {TAG}: by distance to the ZOOM's faces (Mpc/h): zoom vs full (same tiling) rel rms | zoom vs C=256 ref 1 - r | full vs ref 1 - r")
    for r_ in rec["profile"]:
        print(f"[za]   {r_['d_lo_mpc']:5.0f}-{r_['d_hi_mpc']:5.0f}: {r_['zoom_vs_full']['rel_rms']:.2e} | {r_['zoom_vs_ref256']['one_minus_r']:.2e} | "
              f"{r_['full_vs_ref256']['one_minus_r']:.2e}", flush=True)
    ga, gb = a["g"].astype(onp.float64), b["g"].astype(onp.float64)
    rec["grad_rel"] = float(onp.sqrt(((ga - gb) ** 2).sum() / (gb ** 2).sum()))
    rec["grad_cos"] = float((ga * gb).sum() / onp.sqrt((ga * ga).sum() * (gb * gb).sum()))
    rec["timing"] = dict(zoom=json.loads(str(a["t"])), full=json.loads(str(b["t"])))
    print(f"[za] gradient (cotangent inside the zoom): zoom vs full rel {rec['grad_rel']:.2e}, cos {rec['grad_cos']:.8f}; norms "
          f"{onp.sqrt((ga * ga).sum()):.4e} / {onp.sqrt((gb * gb).sum()):.4e}", flush=True)
    print(f"[za] cost: zoom fwd / grad {rec['timing']['zoom']['fwd']:.2f} / {rec['timing']['zoom']['grad']:.2f} s, full "
          f"{rec['timing']['full']['fwd']:.2f} / {rec['timing']['full']['grad']:.2f} s ({NCH ** 3} tiles of C = {C})", flush=True)
    rec["compared"] = os.environ.get("ZA_CMP", "zoom")
    (REPO / "results" / f"zoom_active_{TAG}_{rec['compared']}.json").write_text(json.dumps(rec, indent=1))
    sys.exit(0)

env = dict(HYPPM_PHYSICS="diffpm", CH_DX=repr(1000.0 / CF["fine"]), LH_LR="lptbc", LH_IC="fftfree", LH_NCH=str(NCH), LH_NZ=str(NCH),
           LH_NDEV="1", LH_TRACER="none", CH_GHOST=str(CF["G"]), HYPPM_IC_IR_EXT="0", LH_LCCACHE_PARK="1")
if MODE in ("zoom", "zoomr"):
    env["LH_ZOOM"] = ZOOM
if MODE == "zoomr":
    env["LH_ZOOM_RING"] = os.environ.get("ZA_RING", "1")
env.update(json.loads(os.environ.get("ZA_ENV", "{}")))
for k_, v_ in env.items():
    os.environ[k_] = v_
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from hyppm.ic import wavelet as WV  # noqa: E402
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402

n_p = CF["par"]
k = jax.random.split(jax.random.PRNGKey(int(os.environ.get("ZS_SEED", 5))), 2)
eps_c = jax.random.normal(k[0], (n_p,) * 3, jnp.float32)
d_all = jax.random.normal(k[1], (7,) + (n_p,) * 3, jnp.float32)
e = jnp.asarray(onp.asarray(jax.jit(lambda c_, d_: WV.synthesize(c_, [d_]))(eps_c, d_all)), LH.DT)
t0 = time.time()
M = LH.build(C, CF["B"])
t_build = time.time() - t0
# a smooth cotangent supported inside the zoom's cores (the same for both modes)
lo, hi = (int(v) for v in ZOOM.split(",")[0].split(":"))
r = onp.random.default_rng(3).normal(size=(n_f,) * 3).astype(onp.float32)
PADC = int(os.environ.get("ZA_CTPAD", 24))                 # the cotangent stays this many cells inside the zoom (the buffer's reach)
mask = onp.zeros((n_f,) * 3, onp.float32); mask[lo * C + PADC:hi * C - PADC, lo * C + PADC:hi * C - PADC, lo * C + PADC:hi * C - PADC] = 1.0
ct = jnp.asarray(r * mask * 1e-3, LH.DT)
ts = []
for rep in range(3):
    t1 = time.time(); g_, m_, cache = M["forward"](jnp.array(e, copy=True), keep=True); jax.block_until_ready(m_); t2 = time.time()
    gr = M["grad_through"](jnp.array(e, copy=True), ct, cache); jax.block_until_ready(gr); t3 = time.time()
    del cache
    ts.append((t2 - t1, t3 - t2))
m = onp.asarray(m_, onp.float32)
d_ = m[lo * C:hi * C, lo * C:hi * C, lo * C:hi * C].astype(onp.float64); d_ = d_ / d_.mean() - 1
print(f"[za] {TAG} {MODE}: ABSOLUTE zoom region sigma {d_.std():.3f} skew {(d_ ** 3).mean() / d_.std() ** 3:+.2f} max {d_.max():.0f}; "
      f"build {t_build:.0f} s; warm forward {min(t[0] for t in ts[1:]):.2f} s, gradient {min(t[1] for t in ts[1:]):.2f} s", flush=True)
if os.environ.get("ZA_DUMPIC") == "1":                    # the IC's global coarse cache, for zoom_icext_gate.py
    _w, icc = M["ic_stage"](jnp.array(e, copy=True))
    onp.savez(D / f"za_{TAG}_{MODE}_icc.npz", glo=onp.asarray(icc["glo"]), g2=onp.asarray(icc["g2"]), m_d=float(icc["m_d"]),
              m_p=onp.asarray(icc["m_p"], onp.float64))
    del _w, icc
onp.savez(D / f"za_{TAG}_{MODE}.npz", m=m, g=onp.asarray(gr, onp.float32),
          t=json.dumps(dict(fwd=min(t[0] for t in ts[1:]), grad=min(t[1] for t in ts[1:]), build=t_build)))
