"""LH_ZOOM_ICEXT exactness (2026-11-23; DIFFPM_DESIGN.md 19.2): the zoom with the IC on the zoom + ring tiles ONLY, the outside tiles'
coarse contributions supplied through fftfree_ic_chunked.ZEXT, against the zoom whose IC runs on every tile (zoom_active_gate.py ZA_MODE=zoomr
ZA_DUMPIC=1: its matter, gradient and IC coarse cache). The outside contribution is EXACT here (the all-tile cache minus this model's own
zoom + ring cache), so the forward must agree to the run-to-run floor and the gradient on the zoom's noise must agree; the exported
cotangents are reported (in a nested model they go to the parent).
    ZA_C=64 ZA_ZOOM=3:5 ZA_RING=2 python zoom_icext_gate.py   -> results/zoom_icext_<tag>.json
"""
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
CFG = os.environ.get("ZS_CFG", "512in256")
C, ZOOM, RING = int(os.environ.get("ZA_C", 64)), os.environ.get("ZA_ZOOM", "3:5"), os.environ.get("ZA_RING", "2")
n_f, fine = 512, 512
NCH = n_f // C
TAG = f"{CFG}_c{C}_z{ZOOM.replace(':', '-')}"
OTAG = TAG + ("_parent" if os.environ.get("ZI_EXT") == "parent" else "")
D = Path(os.environ.get("ZS_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/zoom_small"))
env = dict(HYPPM_PHYSICS="diffpm", CH_DX=repr(1000.0 / fine), LH_LR="lptbc", LH_IC="fftfree", LH_NCH=str(NCH), LH_NZ=str(NCH), LH_NDEV="1",
           LH_TRACER="none", CH_GHOST="16", HYPPM_IC_IR_EXT="0", LH_LCCACHE_PARK="1", LH_ZOOM=ZOOM, LH_ZOOM_RING=RING, LH_ZOOM_ICEXT="1")
for k_, v_ in env.items():
    os.environ[k_] = v_
import numpy as onp  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from hyppm.ic import wavelet as WV, fftfree_ic_chunked as FIC  # noqa: E402
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402

k = jax.random.split(jax.random.PRNGKey(int(os.environ.get("ZS_SEED", 5))), 2)
eps_c = jax.random.normal(k[0], (256,) * 3, jnp.float32)
d_all = jax.random.normal(k[1], (7,) + (256,) * 3, jnp.float32)
e = jnp.asarray(onp.asarray(jax.jit(lambda c_, d_: WV.synthesize(c_, [d_]))(eps_c, d_all)), LH.DT)
t0 = time.time()
M = LH.build(C, 16)
t_build = time.time() - t0
A = onp.load(D / f"za_{TAG}_zoomr_icc.npz")
# TWO stages (2026-11-28 fix: the first version took every outside sum from ONE own-only IC stage -- but a tile's pass-2 sums (coarse 2LPT
# source, box sums) depend on the coarse fields made from the COMPLETE pass-1 sum, so own pass-2 sums made with the own-only pass 1 were
# wrong and the "exact" outside contributions with them: 2.1e-2 in the matter)
FIC.ZEXT.update(on=True, glo=None, g2=None, s_d=0.0, s_p=onp.zeros(3))
_w, own = M["ic_stage"](jnp.array(e, copy=True))
ext_glo = A["glo"] - onp.asarray(own["glo"])
del _w, own
# ZI_EXT=parent (2026-11-28, DIFFPM_DESIGN.md 21.5): the outside contributions from the PARENT tier's own IC cache (zoom_parent_icc.py), not
# from the all-tile run: pass 1 = the parent's glo (the same W grid: the wavelet identity, exact) minus own; pass 2 = 2^(3/2) x the one-level
# coif3 synthesis of the parent's g2 (zero details) on the coarse cells owned by OUTSIDE tiles (approximate); box sums = the parent's means x N
SRC = os.environ.get("ZI_EXT", "exact")
if SRC == "parent":
    P = onp.load(D / "parent256_icc.npz")
    FIC.ZEXT.update(on=True, glo=None, g2=None, s_d=0.0, s_p=onp.zeros(3))
    _w, own = M["ic_stage"](jnp.array(e, copy=True))
    ext_glo = P["glo"] - onp.asarray(own["glo"])
    del _w, own
FIC.ZEXT.update(on=True, glo=ext_glo, g2=None, s_d=0.0, s_p=onp.zeros(3))      # stage 2: the own pass-2 sums on the COMPLETE coarse fields
_w, own = M["ic_stage"](jnp.array(e, copy=True))
Ntot = float(n_f ** 3)
if SRC == "parent":
    gp = jnp.asarray(P["g2"])
    appr = 2 ** 1.5 * onp.asarray(WV.idwt3(jnp.concatenate([gp[None], jnp.zeros((7,) + gp.shape, gp.dtype)], 0)))
    lo_, hi_ = (int(v) for v in ZOOM.split(":"))
    nc, cc = appr.shape[0], appr.shape[0] // NCH                  # coarse cells per tile
    tl = onp.arange(nc) // cc                                      # each coarse cell's tile index along an axis
    dist = onp.minimum(onp.minimum((lo_ - tl) % NCH, (tl - hi_ + 1) % NCH), NCH)
    inside1 = ((tl >= lo_) & (tl < hi_)) | (dist <= int(RING))
    outside = ~(inside1[:, None, None] & inside1[None, :, None] & inside1[None, None, :])
    own_d, own_p = float(own["m_d"]) * Ntot, onp.asarray(own["m_p"], onp.float64) * Ntot
    ext = dict(glo=ext_glo, g2=(appr * outside).astype(onp.float32), s_d=float(P["m_d"]) * Ntot - own_d, s_p=onp.asarray(P["m_p"]) * Ntot - own_p)
    exact_g2 = A["g2"] - onp.asarray(own["g2"])
    if os.environ.get("ZI_G2") == "exact":                         # diagnosis: everything from the parent except pass 2 (the exact outside g2)
        ext["g2"] = exact_g2.astype(onp.float32)
        OTAG = OTAG + "_g2exact"
    elif os.environ.get("ZI_G2_W"):                                  # diagnosis (2026-11-29): exact outside g2 within W coarse cells of the
        W_ = int(os.environ["ZI_G2_W"])                              # own (zoom + ring) region, the parent approximation beyond
        cdist1 = onp.where(inside1, 0, onp.minimum.reduce([onp.abs(onp.arange(nc)[:, None] - onp.where(inside1)[0][None, :]).min(1),
                                                            nc - onp.abs(onp.arange(nc)[:, None] - onp.where(inside1)[0][None, :]).min(1)]))
        cd3 = onp.maximum.reduce(onp.meshgrid(cdist1, cdist1, cdist1, indexing="ij"))
        near = outside & (cd3 <= W_)
        ext["g2"] = onp.where(near, exact_g2, appr * outside).astype(onp.float32)
        OTAG = OTAG + f"_g2w{W_}"
        print(f"[zi] g2 exact on {near.mean() / outside.mean():.3f} of the outside cells (W = {W_} coarse cells = {W_ * 4 * 1000.0 / n_f:.0f} Mpc/h)", flush=True)
    print(f"[zi] parent-derived: outside g2 approx vs exact rel {onp.linalg.norm(ext['g2'] - exact_g2) / onp.linalg.norm(exact_g2):.3f}; "
          f"glo vs all-tile rel {onp.linalg.norm(P['glo'] - A['glo']) / onp.linalg.norm(A['glo']):.2e}; outside fraction {outside.mean():.3f}", flush=True)
else:
    ext = dict(glo=ext_glo, g2=A["g2"] - onp.asarray(own["g2"]),
               s_d=(float(A["m_d"]) - float(own["m_d"])) * Ntot, s_p=(A["m_p"] - onp.asarray(own["m_p"], onp.float64)) * Ntot)
del _w, own
print(f"[zi] outside contributions: |glo_ext| / |glo_all| {onp.linalg.norm(ext['glo']) / onp.linalg.norm(A['glo']):.3f}, |g2_ext| / |g2_all| "
      f"{onp.linalg.norm(ext['g2']) / onp.linalg.norm(A['g2']):.3f}, s_d {ext['s_d']:.3e}", flush=True)
FIC.ZEXT.update(on=True, **ext)
lo, hi = (int(v) for v in ZOOM.split(":"))
r = onp.random.default_rng(3).normal(size=(n_f,) * 3).astype(onp.float32)
mask = onp.zeros((n_f,) * 3, onp.float32); P_ = 24
mask[lo * C + P_:hi * C - P_, lo * C + P_:hi * C - P_, lo * C + P_:hi * C - P_] = 1.0
ct = jnp.asarray(r * mask * 1e-3, LH.DT)
ts = []
for rep in range(3):
    t1 = time.time(); g_, m_, cache = M["forward"](jnp.array(e, copy=True), keep=True); jax.block_until_ready(m_); t2 = time.time()
    gr = M["grad_through"](jnp.array(e, copy=True), ct, cache); jax.block_until_ready(gr); t3 = time.time()
    del cache
    ts.append((t2 - t1, t3 - t2))
B = onp.load(D / f"za_{TAG}_zoomr.npz")
s = slice(lo * C, hi * C)
m = onp.asarray(m_, onp.float64)[s, s, s]; mb = B["m"].astype(onp.float64)[s, s, s]
x = (onp.arange(hi * C - lo * C) + 0.5)
dmin = onp.minimum.reduce(onp.meshgrid(*[onp.minimum(x, len(x) - x)] * 3, indexing="ij"))
deep = dmin > 16
rel_m = float(onp.sqrt(((m - mb)[deep] ** 2).mean() / ((mb[deep] - mb[deep].mean()) ** 2).mean()))
ga, gb = onp.asarray(gr, onp.float64)[s, s, s], B["g"].astype(onp.float64)[s, s, s]
rel_g = float(onp.sqrt(((ga - gb) ** 2).sum() / (gb ** 2).sum()))
cos_g = float((ga * gb).sum() / onp.sqrt((ga * ga).sum() * (gb * gb).sum()))
ctn = dict(glo=float(onp.linalg.norm(FIC.ZEXT["ct_glo"])), g2=float(onp.linalg.norm(FIC.ZEXT["ct_g2"])), s_d=float(FIC.ZEXT["ct_sd"]))
rec = dict(tag=TAG, ring=RING, build_s=t_build, forward_s=min(t[0] for t in ts[1:]), gradient_s=min(t[1] for t in ts[1:]),
           rel_matter_vs_allIC=rel_m, grad_rel_on_zoom=rel_g, grad_cos_on_zoom=cos_g, exported_cotangent_norms=ctn)
print(f"[zi] {TAG} ICEXT (IC on zoom + ring {RING} only): matter vs the all-tile-IC zoom, >= 16 cells inside: rel rms {rel_m:.2e}; gradient on the "
      f"zoom's noise rel {rel_g:.2e} cos {cos_g:.8f}; exported cotangent norms {ctn}; warm forward {rec['forward_s']:.2f} s, gradient "
      f"{rec['gradient_s']:.2f} s (all-tile IC: see zoom_active)", flush=True)
(REPO / "results" / f"zoom_icext_{OTAG}.json").write_text(json.dumps(rec, indent=1))
