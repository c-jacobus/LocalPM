"""A seamless zoom as an ACTIVE SUBSET of the fine mosaic (2026-11-22, user: "work on the seamless zoom"; DIFFPM_DESIGN.md sec 19).

The engine's super-box geometry (lightcone_hmc_mosaic LH_PAD): the prior domain and the 2LPT long-range source cover a periodic super-box
of (NCH + 2 PAD) C cells per side, the dynamics only the NCH^3 active tiles in its middle -- whose buffers and ghosts take the REAL
(non-periodic) neighbourhood. Every production tile is already open (2LPT ghosts + the 2LPT long-range source), so an active subset should
reproduce the same tiles of the all-fine run everywhere in its cores: no taper, no periodic seam at the zoom's faces (zoom_small_gate.py:
the periodic child box is uncorrelated within ~94 Mpc/h of its faces).

Universe = zoom_small_gate.py's (seed ZS_SEED, ZS_CFG's parent): eps_f = wavelet.synthesize(eps_c, [d]) on the parent's box at the fine
spacing. Reference = zoom_small_gate.py ref (the whole box active, C = 256 tiles). Here: C = ZP_C tiles, ZP_NCH active per side, PAD to
fill the box; the zoom's active cube against the reference's same cells, by distance to the zoom's faces, plus the windowed k shells.
    ZS_CFG=512in256 ZP_C=128 ZP_NCH=2 python zoom_pad_gate.py        -> results/zoom_pad_<cfg>_c<C>n<NCH><tag>.json
"""
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
CFG = os.environ.get("ZS_CFG", "512in256")
CF = {"512in256": dict(par=(256, 256), fine=512), "256in128": dict(par=(128, 256), fine=256)}[CFG]
C, NCH = int(os.environ.get("ZP_C", 128)), int(os.environ.get("ZP_NCH", 2))
n_f = 2 * CF["par"][1]                                         # the fine cells of the box
assert (n_f // C - NCH) % 2 == 0, (n_f, C, NCH)
PAD = (n_f // C - NCH) // 2
B = int(os.environ.get("ZP_B", 16 if CF["fine"] == 512 else 8))
G = int(os.environ.get("ZP_G", 16 if CF["fine"] == 512 else 8))
env = dict(HYPPM_PHYSICS="diffpm", CH_DX=repr(1000.0 / CF["fine"]), LH_LR="lptbc", LH_IC="fftfree", LH_NCH=str(NCH), LH_NZ=str(NCH),
           LH_PAD=str(PAD), LH_NDEV="1", LH_TRACER="none", CH_GHOST=str(G), HYPPM_IC_IR_EXT="0", LH_LCCACHE_PARK="1")
env.update(json.loads(os.environ.get("ZP_ENV", "{}")))
for k_, v_ in env.items():
    os.environ.setdefault(k_, v_)
import numpy as onp  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from hyppm.ic import wavelet as WV  # noqa: E402
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402

D = Path(os.environ.get("ZS_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/zoom_small"))
n_p = CF["par"][1]
k = jax.random.split(jax.random.PRNGKey(int(os.environ.get("ZS_SEED", 5))), 2)
eps_c = jax.random.normal(k[0], (n_p,) * 3, jnp.float32)
d_all = jax.random.normal(k[1], (7,) + (n_p,) * 3, jnp.float32)
eps_f = onp.asarray(jax.jit(lambda c_, d_: WV.synthesize(c_, [d_]))(eps_c, d_all))
t0 = time.time()
M = LH.build(C, B)
t_build = time.time() - t0
assert tuple(M["shape"]) == (n_f,) * 3, (M["shape"], n_f)
e = jnp.asarray(eps_f, LH.DT)
ts = []
for rep in range(3):
    t1 = time.time(); g_, m_, cache = M["forward"](jnp.array(e, copy=True), keep=True); jax.block_until_ready(m_); t2 = time.time()
    gr = M["grad_through"](jnp.array(e, copy=True), jnp.ones_like(g_) * 1e-3, cache); jax.block_until_ready(gr); t3 = time.time()
    del cache
    ts.append((t2 - t1, t3 - t2))
m = onp.asarray(m_, onp.float64)
lo, hi = PAD * C, (PAD + NCH) * C
mz = m[lo:hi, lo:hi, lo:hi]
ref = onp.load(D / f"ref_{CFG}.npz")["m"].astype(onp.float64)
rz = ref[lo:hi, lo:hi, lo:hi]
dl = mz / mz.mean() - 1
rec = dict(cfg=CFG, C=C, NCH=NCH, PAD=PAD, B=B, G=G, env=env, build_s=t_build, forward_s=min(t[0] for t in ts[1:]),
           gradient_s=min(t[1] for t in ts[1:]), grad_norm=float(jnp.sqrt(jnp.sum(gr ** 2))),
           absolute=dict(sigma=float(dl.std()), skew=float((dl ** 3).mean() / dl.std() ** 3), max=float(dl.max())),
           outside_painted_fraction=float((onp.abs(m) > 0).mean()))
print(f"[zp] {CFG} C {C} NCH {NCH} PAD {PAD}: zoom {(hi - lo) * LH.DX:.0f} Mpc/h in a {n_f * LH.DX:.0f} Mpc/h super-box; ABSOLUTE zoom "
      f"sigma {dl.std():.3f} skew {rec['absolute']['skew']:+.2f} max {dl.max():.0f} (reference same cells: sigma {(rz / rz.mean() - 1).std():.3f}); "
      f"gradient norm {rec['grad_norm']:.3e}", flush=True)
N = hi - lo
dx = LH.DX
i_ = onp.arange(N); d1 = onp.minimum(i_, N - 1 - i_)
Dm = onp.minimum.reduce(onp.meshgrid(d1, d1, d1, indexing="ij"))
edges = [e_ for e_ in (0, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128) if e_ <= N // 2]
rec["profile"] = []
for a0, a1 in zip(edges[:-1], edges[1:]):
    s = (Dm >= a0) & (Dm < a1)
    a, b = mz[s], rz[s]
    rec["profile"].append(dict(d_lo_mpc=a0 * dx, d_hi_mpc=a1 * dx, rel_rms=float(onp.sqrt(((a - b) ** 2).mean() / ((b - b.mean()) ** 2).mean())),
                               one_minus_r=float(1 - onp.corrcoef(a, b)[0, 1])))
print(f"[zp] zoom matter vs the all-fine reference by distance to the ZOOM's faces (Mpc/h: rel rms | 1 - r): " + "  ".join(
    f"{p_['d_lo_mpc']:.0f}-{p_['d_hi_mpc']:.0f}: {p_['rel_rms']:.1e} | {p_['one_minus_r']:.1e}" for p_ in rec["profile"]), flush=True)
kx = 2 * onp.pi * onp.fft.fftfreq(N, dx)
K = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + (2 * onp.pi * onp.fft.rfftfreq(N, dx))[None, None, :] ** 2)
ke = [0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.61]
x_ = (onp.arange(N) + 0.5) * dx
for apron in (0.0, 10.0, 25.0, 50.0):
    t_ = onp.clip((onp.minimum(x_, N * dx - x_) - apron) / 15.0, 0, 1); w1 = t_ * t_ * (3 - 2 * t_)
    w = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]
    fa, fb = onp.fft.rfftn((mz / rz.mean() - 1) * w), onp.fft.rfftn((rz / rz.mean() - 1) * w)
    sh = []
    for a0, a1 in zip(ke[:-1], ke[1:]):
        s_ = (K >= a0) & (K < a1)
        pa, pb = (abs(fa[s_]) ** 2).sum(), (abs(fb[s_]) ** 2).sum(); xc = (fa[s_] * fb[s_].conj()).real.sum()
        sh.append(dict(k_lo=a0, k_hi=a1, P_ratio_minus_1=float(pa / pb - 1), one_minus_r=float(1 - xc / onp.sqrt(pa * pb))))
    rec[f"windowed_apron{int(apron)}"] = dict(science_fraction=float(w.mean()), shells=sh)
    print(f"[zp] WINDOWED apron {apron:.0f} Mpc/h + 15 Mpc/h ramp (science {w.mean():.3f}), per k shell (P - 1 | 1 - r): " + "  ".join(
        f"{q['k_lo']:g}-{q['k_hi']:g}: {q['P_ratio_minus_1']:+.1e} | {q['one_minus_r']:.1e}" for q in sh), flush=True)
print(f"[zp] build {t_build:.0f} s; warm forward {rec['forward_s']:.2f} s, gradient {rec['gradient_s']:.2f} s ({NCH ** 3} active tiles of C = {C}, "
      f"super-box {(n_f // C) ** 3} tiles)", flush=True)
(REPO / "results" / f"zoom_pad_{CFG}_c{C}n{NCH}{os.environ.get('ZP_TAG', '')}.json").write_text(json.dumps(rec, indent=1))
