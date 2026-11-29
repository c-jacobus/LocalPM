"""hyppm/lightcone/nested.py at layout scale on one GPU (DIFFPM_DESIGN.md 14.3).

  NL=256in128 : tier 0 = 128 per Gpc/h on the 4 Gpc/h box (8 tiles C = 256), tier 1 = 256 per Gpc/h on the centred 2 Gpc/h box (8 tiles
                C = 256); the experiment's noise (gate_nested_xtier.py XT=noise) one tier down. Tier 1 against the ALL-256 reference
                (gate_nested_fwd.py NEST=outer at CH_DX=3.90625, NEST_TAG=_xt256): by distance to the inner faces and k-resolved (windowed).
  NL=3tier    : a concentric three-tier lightcone, scaled down: 128 tier 6 Gpc/h (27 tiles C = 256), 256 tier 2 Gpc/h (8 tiles), 512 tier
                1 Gpc/h (8 tiles). Forward + gradient, absolute checks per tier, warm times.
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
NL = os.environ.get("NL", "256in128")
t0 = time.time()
if NL == "256in128":
    M = NS.Nested([NS.TierSpec(128, 256, 2, buffer=8, ghost=8), NS.TierSpec(256, 256, 2, buffer=8, ghost=int(os.environ.get("NL_G1", 8)), offset=(128, 128, 128))],
                  ir_lev=int(os.environ.get("NL_LEV", 2)), ks=float(os.environ.get("NL_KS", 0.025)))
    k = jax.random.split(jax.random.PRNGKey(11), 2)
    P = [onp.load(D / "xt_eps_c_n512.npy"), onp.asarray(jax.random.normal(k[1], (7, 512, 512, 512), jnp.float32)[:, 128:384, 128:384, 128:384])]
elif NL == "c512":
    # the production per-GPU situation: ONE C = 512 tile of each of two tiers on the same device (256 tier 2 Gpc/h, 512 tier 1 Gpc/h)
    pk_ = dict(LH_LCCACHE_PARK=os.environ.get("NL_PARK", "auto"))
    M = NS.Nested([NS.TierSpec(256, 512, 1, buffer=8, ghost=8, env=pk_), NS.TierSpec(512, 512, 1, buffer=16, ghost=16, offset=(128, 128, 128), env=pk_)],
                  ir_lev=int(os.environ.get("NL_LEV", 1)), ks=float(os.environ.get("NL_KS", 0.05)))
    rng = onp.random.default_rng(1)
    P = [rng.standard_normal(s, dtype=onp.float32) for s in M.param_shapes()]
else:
    # 43 tiles' lightcone caches on ONE GPU: parked in pinned host memory between the forward and the gradient (LH_LCCACHE_PARK, exact)
    # LH_IC_GSPLIT=1: the global coarse stage in x-slabs -- the 128 tier applies its BAO kernels on the whole 768^3 fine grid, whose
    # unsplit Tucker form needs 83 GiB in the adjoint (the first run of this layout died there)
    pk_ = dict(LH_LCCACHE_PARK=os.environ.get("NL_PARK", "1"), LH_IC_GSPLIT="1")
    M = NS.Nested([NS.TierSpec(128, 256, 3, buffer=8, ghost=8, env=pk_), NS.TierSpec(256, 256, 2, buffer=8, ghost=8, offset=(256, 256, 256), env=pk_),
                   NS.TierSpec(512, 256, 2, buffer=16, ghost=16, offset=(128, 128, 128), env=pk_)],
                  ir_lev=int(os.environ.get("NL_LEV", 2)), ks=float(os.environ.get("NL_KS", 0.025)))
    rng = onp.random.default_rng(1)
    P = [rng.standard_normal(s, dtype=onp.float32) for s in M.param_shapes()]
t_build = time.time() - t0
ts = []
for rep in range(3):
    t0 = time.time(); out = M.forward(P); jax.block_until_ready(out[-1][0]); t1 = time.time()
    g = M.vjp([jnp.ones_like(o[0]) * 1e-3 for o in out]); jax.block_until_ready(g); t2 = time.time()
    ts.append((t1 - t0, t2 - t1))
    print(f"[nl] rep {rep}: forward {t1 - t0:.2f} s, gradient {t2 - t1:.2f} s", flush=True)
rec = dict(layout=NL, build_s=t_build, forward_s=min(t[0] for t in ts[1:]), gradient_s=min(t[1] for t in ts[1:]), absolute=[],
           tiles=[int(t["spec"].tiles ** 3) for t in M.tiers], grad_finite=bool(all(bool(jnp.all(jnp.isfinite(x))) for x in g)),
           grad_norm=[float(jnp.sqrt(jnp.sum(x.astype(jnp.float64) ** 2))) for x in g])
for i, o in enumerate(out):
    m = onp.asarray(o[1], onp.float64); dl = m / m.mean() - 1
    rec["absolute"].append(dict(tier=i, n_per_gpc=M.tiers[i]["spec"].n_per_gpc, sigma=float(dl.std()), skew=float((dl ** 3).mean() / dl.std() ** 3), max=float(dl.max())))
    print(f"[nl] tier {i} ({M.tiers[i]['spec'].n_per_gpc} per Gpc/h, {M.tiers[i]['n']}^3) ABSOLUTE: sigma(delta) {dl.std():.3f}, skewness "
          f"{rec['absolute'][-1]['skew']:+.2f}, max delta {dl.max():.1f}", flush=True)
try:
    import subprocess
    rec["gpu_mem_used_mib"] = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
                                                 capture_output=True, text=True).stdout.split()[0])
except Exception:
    rec["gpu_mem_used_mib"] = None
print(f"[nl] device memory in use after the passes (platform allocator, this process + others on the GPU): {rec['gpu_mem_used_mib']} MiB", flush=True)
print(f"[nl] {NL}: tiles per tier {rec['tiles']}; build {t_build:.0f} s; warm forward {rec['forward_s']:.2f} s, gradient {rec['gradient_s']:.2f} s; "
      f"gradient finite {rec['grad_finite']}, norms {['%.3e' % v for v in rec['grad_norm']]}", flush=True)
# a slab through the observer of every tier (8 Mpc/h thick, projected along z), with the tier's science mask: for the composite figure
sl = {}
masks = M.masks(apron_mpc=float(os.environ.get("NL_APRON", 300.0)))
for i, o in enumerate(out):
    t = M.tiers[i]
    nz_ = max(1, int(round(8.0 / t["dx"])))
    c0 = t["n"] // 2 - nz_ // 2
    m = onp.asarray(o[1], onp.float32)
    sl[f"m{i}"] = m[:, :, c0:c0 + nz_].mean(2) / m.mean()
    sl[f"w{i}"] = masks[i][:, :, t["n"] // 2]
    sl[f"dx{i}"] = t["dx"]
onp.savez(D / f"layout_{NL}{os.environ.get('NL_TAG', '')}_slices.npz", **sl)
if NL == "256in128":
    ref = onp.load(D / os.environ.get("NL_REF", "outer_fwd_n1024_xt256.npz"))["m"][256:768, 256:768, 256:768].astype(onp.float64)
    m1 = onp.asarray(out[1][1], onp.float64)
    N, dx = m1.shape[0], M.tiers[1]["dx"]
    i = onp.arange(N)
    d1 = onp.minimum(i, N - 1 - i)
    Dm = onp.minimum.reduce(onp.meshgrid(d1, d1, d1, indexing="ij"))
    edges = [0, 16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256]
    rec["profile"] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (Dm >= lo) & (Dm < hi)
        a, b = m1[s], ref[s]
        rec["profile"].append(dict(d_lo_mpc=lo * dx, d_hi_mpc=hi * dx, rel_rms=float(onp.sqrt(((a - b) ** 2).mean() / ((b - b.mean()) ** 2).mean())),
                                   one_minus_r=float(1 - onp.corrcoef(a, b)[0, 1])))
    print("[nl] tier 1 matter vs the all-256 reference by distance to the inner face (Mpc/h: rel rms | 1 - r): " + "  ".join(
        f"{p['d_lo_mpc']:.0f}-{p['d_hi_mpc']:.0f}: {p['rel_rms']:.1e} | {p['one_minus_r']:.1e}" for p in rec["profile"]), flush=True)
    for apron in [float(v) for v in os.environ.get("NL_APRONS", "300,450").split(",")]:
        w = M.masks(apron_mpc=apron, ramp_mpc=60.0)[1].astype(onp.float64)
        fa, fb = onp.fft.rfftn((m1 - 1.0) * w), onp.fft.rfftn((ref - 1.0) * w)     # both are densities in units of the cosmic mean
        kx = 2 * onp.pi * onp.fft.fftfreq(N, dx)
        K = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + (2 * onp.pi * onp.fft.rfftfreq(N, dx))[None, None, :] ** 2)
        ke = [0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
        sh = []
        for lo, hi in zip(ke[:-1], ke[1:]):
            s_ = (K >= lo) & (K < hi)
            pa, pb = (abs(fa[s_]) ** 2).sum(), (abs(fb[s_]) ** 2).sum()
            xc = (fa[s_] * fb[s_].conj()).real.sum()
            sh.append(dict(k_lo=lo, k_hi=hi, P_ratio_minus_1=float(pa / pb - 1), one_minus_r=float(1 - xc / onp.sqrt(pa * pb))))
        rec[f"windowed_apron{int(apron)}"] = sh
        print(f"[nl] WINDOWED, apron {apron:.0f} Mpc/h (volume fraction {w.mean():.3f}), per k shell (P - 1 | 1 - r): " + "  ".join(
            f"{q['k_lo']:g}-{q['k_hi']:g}: {q['P_ratio_minus_1']:+.1e} | {q['one_minus_r']:.1e}" for q in sh), flush=True)
(REPO / "results" / f"gate_nested_layout_{NL}{os.environ.get('NL_TAG', '')}.json").write_text(json.dumps(rec, indent=1))
