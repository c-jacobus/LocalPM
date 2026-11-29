"""Forward speed of a very-high-resolution box with many steps and P3M (2026-11-21, user: "look into speeding up forward for very high res
boxes like 100 Mpc/h at 512^3 particles with many steps and P3M"; DIFFPM_DESIGN.md section 16.4).

One open C = HB_C (512) tile at dx = CH_DX (100 / 512 = 0.1953 Mpc/h: a (100 Mpc/h)^3 core, 512^3 particles), the production 1x convf step
+ LH_PP, evolved to z = 0 in SNAPSHOT mode (hyppm/lightcone/snapshot_overrides.py: every particle at the final state, no light shell;
SN_A=1), forward only, LH_NP steps from 2LPT at CH_A_INI. Prints the section profile (LH_PROF=1) and, BEFORE any timing claim, the
absolute state of the evolved matter field (CLAUDE.md READ FIRST: a z = 0 density at dx ~ 0.2 Mpc/h is violently non-Gaussian).
    CH_DX=0.1953125 LH_PP=1 LH_NP=32 python bench_hires_box.py   -> results/bench_hires_box{HB_TAG}.json
"""
import json
import os
import time
from pathlib import Path

for _k, _v in (("LH_NCH", "1"), ("LH_NDEV", "1"), ("LH_TRACER", "none"), ("CH_DX", "0.1953125"), ("CH_GHOST", "16"),
               ("HYPPM_IC_LEVELS", "2"), ("SN_A", "1.0"), ("CH_A_INI", "0.05"), ("LH_PROF", "1")):
    os.environ.setdefault(_k, _v)
import numpy as onp  # noqa: E402
from hyppm.lightcone import snapshot_overrides  # noqa: E402
snapshot_overrides.apply()
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
from hyppm.lightcone import prof as PF  # noqa: E402
import jax  # noqa: E402

C, B = int(os.environ.get("HB_C", 512)), int(os.environ.get("HB_B", 16))
t0 = time.time()
Mdl = LH.build(C, B)
t_build = time.time() - t0
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
tf = []
for rep in range(1 if os.environ.get("HB_ICONLY") == "1" else int(os.environ.get("HB_REPS", 3))):
    PF.reset() if hasattr(PF, "reset") else None
    t = time.time()
    out, m = Mdl["forward"](eps)[:2]
    jax.block_until_ready(out)
    tf.append(time.time() - t)
    print(f"rep {rep}: forward {tf[-1]:.2f} s", flush=True)
tg = []
if os.environ.get("HB_GRAD") == "1":                       # (2026-11-22, sec 18) forward(keep) + gradient, the HMC-ready path
    import jax.numpy as jnp  # noqa: E402
    ct = jax.random.normal(jax.random.PRNGKey(1), out.shape, out.dtype)
    for rep in range(int(os.environ.get("HB_GREPS", 2))):
        t = time.time()
        _o2, _m2, cache = Mdl["forward"](jnp.array(eps, copy=True), keep=True)
        g = Mdl["grad_through"](jnp.array(eps, copy=True), ct, cache)
        jax.block_until_ready(g)
        tg.append(time.time() - t)
        print(f"rep {rep}: forward(keep) + gradient {tg[-1]:.2f} s; |g| {float(jnp.sqrt(jnp.sum(jnp.square(g)))):.6e}", flush=True)
        del cache, _o2, _m2
# absolute check of the IC field (CLAUDE.md READ FIRST): sigma_8 against the band-limited integral of the target spectrum, and
# P_field / P_target per k-band (aggregated per band; mode-count scatter ~ sqrt(2 / N) in the lowest bands of a 100 Mpc/h box)
dL = onp.asarray(Mdl["last_dL"](), onp.float64)
n_ = dL.shape[0]; dx_ = LH.DX
k1 = 2 * onp.pi * onp.fft.fftfreq(n_, dx_); kz = 2 * onp.pi * onp.fft.rfftfreq(dL.shape[2], dx_)
K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
A_ = onp.fft.rfftn(dL); N_ = dL.size
pk = LH.M.gf.load_pk(); Pk = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0)
Pk = Pk * snapshot_overrides._APPLIED.get("s_amp", 1.0) ** 2       # snapshot mode scales the IC noise to Abacus c000's sigma_8
x8 = K * 8.0; W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0)
s8 = float(onp.sqrt((wH * abs(A_) ** 2 * W8 ** 2).sum()) / N_); s8e = float(onp.sqrt((wH * Pk * W8 ** 2).sum() / (N_ * dx_ ** 3)))
ic_bands = {}
for lo, hi in ((0.06, 0.2), (0.2, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 16.0)):
    m_ = (K > lo) & (K <= hi)
    if m_.any():
        ic_bands[f"{lo}-{hi}"] = dict(ratio=float((wH * abs(A_) ** 2)[m_].sum() * dx_ ** 3 / N_ / (wH * Pk)[m_].sum()),
                                      n_modes=int(wH[m_].sum()))
print(f"[ic] sigma_8 {s8:.4f} vs band-limited {s8e:.4f} (ratio {s8 / s8e:.4f}); P_field / P_target "
      + " ".join(f"[{b}] {v['ratio']:.4f} (N {v['n_modes']})" for b, v in ic_bands.items()), flush=True)
del dL, A_, K, wH, Pk, x8, W8
sec = {k: round(v, 3) for k, v in sorted(PF.acc.items(), key=lambda kv: -kv[1]) if v > 0.02} if PF.ON else {}
if sec:
    print("[sections] " + " ".join(f"{k} {v:.2f}" for k, v in sec.items()), flush=True)
d = onp.asarray(m, onp.float64)
if os.environ.get("HB_SAVE") == "1":                      # the evolved matter field, for step-convergence P(k) comparisons
    _o = Path("/pscratch/sd/c/cjacobus/hyppm_runs/hires_box"); _o.mkdir(parents=True, exist_ok=True)
    onp.save(_o / f"m{os.environ.get('HB_TAG', '')}.npy", d.astype(onp.float32))
d = d / d.mean() - 1.0
sk = float(((d - d.mean()) ** 3).mean() / d.std() ** 3)
rec = dict(ic_sigma8=s8, ic_sigma8_expected=s8e, ic_bands=ic_bands, ic_tag=os.environ.get("HYPPM_IC_IR", "0"), C=C, B=B, dx=LH.DX, np=int(os.environ.get("LH_NP", 8)), a_ini=float(os.environ["CH_A_INI"]), lh_pp=os.environ.get("LH_PP", "0"),
           sigma_delta=float(d.std()), skew=sk, max_delta=float(d.max()), frac_gt10=float((d > 10).mean()),
           t_build=t_build, t_first=tf[0], t_forward_warm=min(tf[1:]) if len(tf) > 1 else tf[0], sections=sec,
           t_fwd_grad=(min(tg[1:]) if len(tg) > 1 else tg[0]) if tg else None, pp_env={k: os.environ.get(k) for k in
           ("PP_ACC2D", "PP_DENSE_N", "PP_DENSE_TILE", "PP_MORTON", "PP_PRUNE", "PP_PRUNE_SB")},
           gpu_peak_gib=(jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30)
print(f"[hires] dx {LH.DX:.4f}: delta sigma {rec['sigma_delta']:.2f} skew {sk:+.1f} max {rec['max_delta']:.0f} frac>10 {rec['frac_gt10']:.4f}", flush=True)
print(json.dumps({k: v for k, v in rec.items() if k != "sections"}), flush=True)
(Path(__file__).resolve().parents[1] / "results" / f"bench_hires_box{os.environ.get('HB_TAG', '')}.json").write_text(json.dumps(rec, indent=1))
