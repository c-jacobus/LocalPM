"""Small seamless-zoom tests of the nested tier model (2026-11-22, user: "Use this full node to run small zoom in tests and work on the
seamless zoom, distribute between GPUs on the node"; DIFFPM_DESIGN.md sec 19).

A nested zoom (hyppm/lightcone/nested.py: parent tier + one child of half the spacing) and its ALL-FINE reference from ONE universe:
parent white noise eps_c (n_p^3) and detail coefficients d (7, n_p^3) over the whole parent box; the reference runs the fine tier on the
parent's whole box with eps_f = wavelet.synthesize(eps_c, [d]) as a single-tier periodic box (no glue: no external IR fields, no window
synthesis -- the other code path); the zoom gets P = [eps_c, d on the child's box]. Reported: the child's matter against the reference's
same cells by distance to the child's faces (cell-level 1 - r, rel rms), the windowed per-k-shell P and r at several aprons, absolute
checks, cost. One process per (config, mode): runs on its own GPU (CUDA_VISIBLE_DEVICES).

    ZS_CFG=512in256 python zoom_small_gate.py ref     # the all-fine reference -> $ZS_DIR/ref_<cfg>.npz
    ZS_CFG=512in256 python zoom_small_gate.py nest    # the zoom + comparison   -> results/zoom_small_<cfg><ZS_TAG>.json
Configs (n per Gpc/h : core cells : tiles per side; child offset in parent cells):
  512in256  parent 256 tier 1 Gpc/h (256^3, 1 tile)  > child 512 tier 500 Mpc/h (256^3, 1 tile) at parent cells 64 ([250, 750) Mpc/h)
  256in128  parent 128 tier 2 Gpc/h (256^3, 1 tile)  > child 256 tier 1 Gpc/h (256^3, 1 tile) at parent cells 64
  512in256c parent 256 tier 1 Gpc/h > child 512 tier 250 Mpc/h (128^3 core, 1 tile) at parent cells 96 ([375, 625) Mpc/h)
"""
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as onp
import jax
import jax.numpy as jnp

CFGS = {"512in256": dict(par=(256, 256, 1, 8, 8), ch=(512, 256, 1, 16, 16), off=64, ref=(512, 256, 2, 16, 16)),
        "256in128": dict(par=(128, 256, 1, 8, 8), ch=(256, 256, 1, 8, 8), off=64, ref=(256, 256, 2, 8, 8)),
        "512in256c": dict(par=(256, 256, 1, 8, 8), ch=(512, 128, 1, 16, 16), off=96, ref=(512, 256, 2, 16, 16))}
CFG = os.environ.get("ZS_CFG", "512in256")
cf = CFGS[CFG]
MODE = sys.argv[1]
D = Path(os.environ.get("ZS_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/zoom_small"))
D.mkdir(parents=True, exist_ok=True)
ENV = json.loads(os.environ.get("ZS_ENV", "{}"))
from hyppm.lightcone import nested as NS  # noqa: E402
from hyppm.ic import wavelet as WV  # noqa: E402

n_p = cf["par"][1] * cf["par"][2]
k = jax.random.split(jax.random.PRNGKey(int(os.environ.get("ZS_SEED", 5))), 2)
eps_c = onp.asarray(jax.random.normal(k[0], (n_p,) * 3, jnp.float32))
d_all = onp.asarray(jax.random.normal(k[1], (7,) + (n_p,) * 3, jnp.float32))
spec = lambda t, off=(0, 0, 0): NS.TierSpec(t[0], t[1], t[2], buffer=t[3], ghost=t[4], offset=off, env=ENV)
kw = dict(ir_lev=int(os.environ.get("ZS_LEV", 1)), ks=float(os.environ.get("ZS_KS", 0.05)), taper=int(os.environ.get("ZS_TAPER", 12)), park=True)
t0 = time.time()
if MODE == "ref":
    eps_f = onp.asarray(jax.jit(lambda c_, d_: WV.synthesize(c_, [d_]))(eps_c, d_all))
    M = NS.Nested([spec(cf["ref"])], **kw)
    t_build = time.time() - t0
    out = M.forward([eps_f]); jax.block_until_ready(out[0][1])
    t1 = time.time(); out = M.forward([eps_f]); jax.block_until_ready(out[0][1]); tf = time.time() - t1
    m = onp.asarray(out[0][1], onp.float32)
    dl = m / m.mean() - 1
    print(f"[zs] {CFG} reference ({cf['ref'][0]} tier, {m.shape[0]}^3): ABSOLUTE sigma(delta) {dl.std():.3f}, skewness "
          f"{(dl ** 3).mean() / dl.std() ** 3:+.2f}, max {dl.max():.1f}; build {t_build:.0f} s, warm forward {tf:.2f} s", flush=True)
    onp.savez(D / f"ref_{CFG}.npz", m=m)
    sys.exit(0)

o = cf["off"]
n_ch = cf["ch"][1] * cf["ch"][2]
P = [eps_c, d_all[:, o:o + n_ch // 2, o:o + n_ch // 2, o:o + n_ch // 2]]
M = NS.Nested([spec(cf["par"]), spec(cf["ch"], (o, o, o))], **kw)
t_build = time.time() - t0
ts = []
for rep in range(3):
    t1 = time.time(); out = M.forward(P); jax.block_until_ready(out[-1][1]); t2 = time.time()
    g = M.vjp([jnp.ones_like(q[0]) * 1e-3 for q in out]); jax.block_until_ready(g); t3 = time.time()
    ts.append((t2 - t1, t3 - t2))
rec = dict(cfg=CFG, cf={k_: list(v) if isinstance(v, tuple) else v for k_, v in cf.items()}, kw={k_: v for k_, v in kw.items()}, env=ENV,
           build_s=t_build, forward_s=min(t[0] for t in ts[1:]), gradient_s=min(t[1] for t in ts[1:]), absolute=[])
for i, q in enumerate(out):
    m = onp.asarray(q[1], onp.float64); dl = m / m.mean() - 1
    rec["absolute"].append(dict(tier=i, sigma=float(dl.std()), skew=float((dl ** 3).mean() / dl.std() ** 3), max=float(dl.max())))
print(f"[zs] {CFG}: ABSOLUTE " + "; ".join(f"tier {a['tier']} sigma {a['sigma']:.3f} skew {a['skew']:+.2f} max {a['max']:.0f}" for a in rec["absolute"])
      + f"; gradient norms {float(jnp.sqrt(jnp.sum(g[0] ** 2))):.3e} / {float(jnp.sqrt(jnp.sum(g[1] ** 2))):.3e}", flush=True)
dx = 1000.0 / cf["ch"][0]
c0 = 2 * o                                                         # the child's first cell in the reference's (fine) cells
ref = onp.load(D / f"ref_{CFG}.npz")["m"][c0:c0 + n_ch, c0:c0 + n_ch, c0:c0 + n_ch].astype(onp.float64)
m1 = onp.asarray(out[1][1], onp.float64)
N = m1.shape[0]
i_ = onp.arange(N); d1 = onp.minimum(i_, N - 1 - i_)
Dm = onp.minimum.reduce(onp.meshgrid(d1, d1, d1, indexing="ij"))
edges = [e for e in (0, 8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128) if e <= N // 2]
rec["profile"] = []
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (Dm >= lo) & (Dm < hi)
    a, b = m1[s], ref[s]
    rec["profile"].append(dict(d_lo_mpc=lo * dx, d_hi_mpc=hi * dx, rel_rms=float(onp.sqrt(((a - b) ** 2).mean() / ((b - b.mean()) ** 2).mean())),
                               one_minus_r=float(1 - onp.corrcoef(a, b)[0, 1])))
print(f"[zs] {CFG}: child matter vs the all-fine reference by distance to the child's faces (Mpc/h: rel rms | 1 - r): " + "  ".join(
    f"{p_['d_lo_mpc']:.0f}-{p_['d_hi_mpc']:.0f}: {p_['rel_rms']:.1e} | {p_['one_minus_r']:.1e}" for p_ in rec["profile"]), flush=True)
kx = 2 * onp.pi * onp.fft.fftfreq(N, dx)
K = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + (2 * onp.pi * onp.fft.rfftfreq(N, dx))[None, None, :] ** 2)
kny = onp.pi / dx
ke = [v for v in (0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.61, 2.4, 3.2) if v <= kny * 1.0001]
for apron in [float(v) for v in os.environ.get("ZS_APRON", "50,75,100,150").split(",")]:
    if 2 * apron + 60 >= N * dx:
        continue
    w = M.masks(apron_mpc=apron, ramp_mpc=float(os.environ.get("ZS_RAMP", 30.0)))[1].astype(onp.float64)
    fa, fb = onp.fft.rfftn((m1 / ref.mean() - 1.0) * w), onp.fft.rfftn((ref / ref.mean() - 1.0) * w)
    sh = []
    for lo, hi in zip(ke[:-1], ke[1:]):
        s_ = (K >= lo) & (K < hi)
        pa, pb = (abs(fa[s_]) ** 2).sum(), (abs(fb[s_]) ** 2).sum()
        xc = (fa[s_] * fb[s_].conj()).real.sum()
        sh.append(dict(k_lo=lo, k_hi=hi, P_ratio_minus_1=float(pa / pb - 1), one_minus_r=float(1 - xc / onp.sqrt(pa * pb))))
    rec[f"windowed_apron{int(apron)}"] = dict(science_fraction=float(w.mean()), shells=sh)
    print(f"[zs] {CFG} WINDOWED apron {apron:.0f} Mpc/h (science {w.mean():.3f} of the child box), per k shell (P - 1 | 1 - r): " + "  ".join(
        f"{q['k_lo']:g}-{q['k_hi']:g}: {q['P_ratio_minus_1']:+.1e} | {q['one_minus_r']:.1e}" for q in sh), flush=True)
print(f"[zs] {CFG}: build {t_build:.0f} s; warm forward {rec['forward_s']:.2f} s, gradient {rec['gradient_s']:.2f} s", flush=True)
(REPO / "results" / f"zoom_small_{CFG}{os.environ.get('ZS_TAG', '')}.json").write_text(json.dumps(rec, indent=1))
