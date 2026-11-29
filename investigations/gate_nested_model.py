"""hyppm/lightcone/nested.py end to end on the GPU (DIFFPM_DESIGN.md 14.2): two tiers in one process against the ALL-FINE reference made
by a different code path (gate_nested_fwd.py NEST=outer on the 1024^3 512-tier box with the noise of gate_nested_xtier.py XT=noise).

  tier 0: 256 per Gpc/h, the 2 Gpc/h box (8 tiles of C = 256);  tier 1: 512 per Gpc/h, the centred 1 Gpc/h box (8 tiles of C = 256).
  P[0] = the coarse noise of the experiment; P[1] = the experiment's detail coefficients on the inner box.
Reported: tier 1's lightcone matter against the reference by distance to the inner box's faces (the numbers of the file-based gate must
come back), the absolute checks of both tiers, and warm forward / gradient times with their split.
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
from hyppm.lightcone import nested as NS

D = Path(os.environ.get("NEST_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/nested_ic"))
n = 512
t0 = time.time()
TR = os.environ.get("NM_TRACER", "none")
_env = json.loads(os.environ.get("NM_ENV", "{}"))                     # extra engine settings for both tiers (e.g. {"LH_FOG_ALPHA": "0"})
M = NS.Nested([NS.TierSpec(256, 256, 2, buffer=8, ghost=int(os.environ.get("NM_G0", 8)), env=_env),
               NS.TierSpec(512, 256, 2, buffer=16, ghost=16, offset=(128, 128, 128), env=_env)], devices=int(os.environ.get("NM_NDEV", 1)), tracer=TR,
              ir_lev=int(os.environ.get("NM_LEV", 2)), ks=float(os.environ.get("NM_KS", 0.025)), taper=int(os.environ.get("NM_TAPER", 12)))
t_build = time.time() - t0
eps_c = onp.load(D / f"xt_eps_c_n{n}.npy")
k = jax.random.split(jax.random.PRNGKey(11), 2)                       # gate_nested_xtier.py XT=noise: the same detail coefficients
d = onp.asarray(jax.random.normal(k[1], (7, n, n, n), jnp.float32)[:, 128:384, 128:384, 128:384])
P = [eps_c, d]
ts = []
for rep in range(3):
    t0 = time.time(); out = M.forward(P); jax.block_until_ready(out[-1][0]); t1 = time.time()
    cts = [jnp.ones_like(o[0]) * 1e-3 for o in out]
    g = M.vjp(cts); jax.block_until_ready(g); t2 = time.time()
    ts.append((t1 - t0, t2 - t1))
    print(f"[nm] rep {rep}: forward {t1 - t0:.2f} s, gradient {t2 - t1:.2f} s", flush=True)
rec = dict(build_s=t_build, forward_s=min(t[0] for t in ts[1:]), gradient_s=min(t[1] for t in ts[1:]), absolute=[])
for i, o in enumerate(out):
    m = onp.asarray(o[1], onp.float64); dl = m / m.mean() - 1
    rec["absolute"].append(dict(tier=i, sigma=float(dl.std()), skew=float((dl ** 3).mean() / dl.std() ** 3), max=float(dl.max())))
    print(f"[nm] tier {i} ABSOLUTE: sigma(delta) {dl.std():.3f}, skewness {rec['absolute'][-1]['skew']:+.2f}, max delta {dl.max():.1f}", flush=True)
print(f"[nm] gradient norms: P[0] {float(jnp.sqrt(jnp.sum(g[0] ** 2))):.4e}, P[1] {float(jnp.sqrt(jnp.sum(g[1] ** 2))):.4e}", flush=True)
ref = onp.load(D / os.environ.get("NM_REF", "outer_fwd_n1024_xt.npz"))["m"][256:768, 256:768, 256:768].astype(onp.float64)
m1 = onp.asarray(out[1][1], onp.float64)
N = m1.shape[0]
i = onp.arange(N)
d1 = onp.minimum(i, N - 1 - i)
Dm = onp.minimum.reduce(onp.meshgrid(d1, d1, d1, indexing="ij"))
edges = [0, 16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256]
rec["profile"] = []
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (Dm >= lo) & (Dm < hi)
    a, b = m1[s], ref[s]
    rec["profile"].append(dict(d_lo_mpc=lo * 1.953125, d_hi_mpc=hi * 1.953125, rel_rms=float(onp.sqrt(((a - b) ** 2).mean() / ((b - b.mean()) ** 2).mean())),
                               one_minus_r=float(1 - onp.corrcoef(a, b)[0, 1])))
print("[nm] tier 1 matter vs the all-fine reference by distance to the inner face (Mpc/h: rel rms | 1 - r): " + "  ".join(
    f"{p['d_lo_mpc']:.0f}-{p['d_hi_mpc']:.0f}: {p['rel_rms']:.1e} | {p['one_minus_r']:.1e}" for p in rec["profile"]), flush=True)
if os.environ.get("NM_SAVE"):                                         # the nested tier-1 fields, for host-side follow-up analysis
    onp.savez(D / os.environ["NM_SAVE"], m1=m1.astype(onp.float32), g1=onp.asarray(out[1][0], onp.float32))
FIELDS = [("matter", m1, ref)]
if TR != "none":                                                      # the tracer (redshift-space) field against the reference's
    refg = onp.load(D / os.environ.get("NM_REF", "outer_fwd_n1024_xt.npz"))["g"][256:768, 256:768, 256:768].astype(onp.float64)
    g1 = onp.asarray(out[1][0], onp.float64)
    rec["profile_g"] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (Dm >= lo) & (Dm < hi)
        a, b = g1[s], refg[s]
        rec["profile_g"].append(dict(d_lo_mpc=lo * 1.953125, d_hi_mpc=hi * 1.953125, rel_rms=float(onp.sqrt(((a - b) ** 2).mean() / ((b - b.mean()) ** 2).mean())),
                                     one_minus_r=float(1 - onp.corrcoef(a, b)[0, 1])))
    print(f"[nm] tier 1 TRACER ({TR}) ABSOLUTE: mean {g1.mean():.7f} (ref on the same region {refg.mean():.7f}; matter {m1.mean():.7f} / {ref.mean():.7f}), sigma/mean {g1.std() / g1.mean():.3f} (ref {refg.std() / refg.mean():.3f})", flush=True)
    print("[nm] tier 1 tracer vs the all-fine reference by distance to the inner face (Mpc/h: rel rms | 1 - r): " + "  ".join(
        f"{p['d_lo_mpc']:.0f}-{p['d_hi_mpc']:.0f}: {p['rel_rms']:.1e} | {p['one_minus_r']:.1e}" for p in rec["profile_g"]), flush=True)
    FIELDS.append(("tracer", g1 / refg.mean(), refg / refg.mean()))   # one common normalisation: the reference mean
# k-resolved, WINDOWED: the same smooth science window (apron + a 60 Mpc/h ramp) on the nested tier's field and on the reference, power
# and cross-power aggregated per shell first. Not an absolute spectrum (both carry the window's convolution): a difference measure.
kx = 2 * onp.pi * onp.fft.fftfreq(N, 1.953125)
K = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + (2 * onp.pi * onp.fft.rfftfreq(N, 1.953125))[None, None, :] ** 2)
ke = [0.0125, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.61]
for apron in [float(v) for v in os.environ.get("NM_APRON", "300").split(",")]:
    w = M.masks(apron_mpc=apron, ramp_mpc=60.0)[1].astype(onp.float64)
    _h = float(os.environ.get("NM_HOLE", 0))                         # Mpc/h: also cut a smooth hole around the observer (box centre),
    if _h:                                                            # where the line of sight of a redshift-space field is ill-defined
        _c = (onp.arange(N) + 0.5 - N / 2) * 1.953125
        _r = onp.sqrt(_c[:, None, None] ** 2 + _c[None, :, None] ** 2 + _c[None, None, :] ** 2)
        _t = onp.clip((_r - _h) / 60.0, 0, 1)
        w = w * (_t * _t * (3 - 2 * _t))
    for fname, fA, fB in FIELDS:
      fa, fb = onp.fft.rfftn((fA - 1.0) * w), onp.fft.rfftn((fB - 1.0) * w)       # densities in units of the cosmic mean
      sh = []
      for lo, hi in zip(ke[:-1], ke[1:]):
          s_ = (K >= lo) & (K < hi)
          pa, pb = (abs(fa[s_]) ** 2).sum(), (abs(fb[s_]) ** 2).sum()
          xc = (fa[s_] * fb[s_].conj()).real.sum()
          sh.append(dict(k_lo=lo, k_hi=hi, P_ratio_minus_1=float(pa / pb - 1), one_minus_r=float(1 - xc / onp.sqrt(pa * pb))))
      rec[f"windowed_{fname}_apron{int(apron)}"] = sh
      print(f"[nm] WINDOWED {fname}, apron {apron:.0f} Mpc/h (science fraction of the box {w.mean():.3f}), per k shell (P - 1 | 1 - r): " + "  ".join(
          f"{q['k_lo']:g}-{q['k_hi']:g}: {q['P_ratio_minus_1']:+.1e} | {q['one_minus_r']:.1e}" for q in sh), flush=True)
print(f"[nm] build {t_build:.0f} s; warm forward {rec['forward_s']:.2f} s, gradient {rec['gradient_s']:.2f} s (two tiers, 16 tiles of C = 256, one GPU)", flush=True)
(REPO / "results" / f"gate_nested_model{os.environ.get('NM_TAG', '')}.json").write_text(json.dumps(rec, indent=1))
