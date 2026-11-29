"""The full production lightcone model on ONE 1 Gpc/h chunk (C = 512 + 32, one A100-80GB, lite device mode, HEFT tracer,
CIC N-body, FFT-free ICs): warm forward and gradient (grad_through), the measured replacement for the per-chunk cost
estimate in GRAVITY_SPLIT_RESULTS "Matched-IC benchmark". Writes nothing to scratch.
    LH_NCH=1 LH_NDEV=1 LH_DEVCACHE=lite LH_TRACER=heft python bench_lc_chunk512_full.py   -> results/bench_lc_chunk512_full.json
"""
import json
import os
import time
from pathlib import Path

from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

C, B = int(os.environ.get("BENCH_C", 512)), int(os.environ.get("BENCH_B", 32))
t0 = time.time()
Mdl = LH.build(C, B)
t_build = time.time() - t0
shape = Mdl["shape"]
eps = jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT)
ct = jax.random.normal(jax.random.PRNGKey(1), shape, LH.DT) * 1e-3
tf, tg = [], []
from hyppm.lightcone import prof as PF  # noqa: E402
# BENCH_NOIC=1 (2026-11-16): the IC stage once, outside the timed calls -- forward(ic=) and grad_through(ic_adjoint=False) time the
# N-body + painting alone; the IC stage's own time is printed. LH_TRACER=none: no galaxy layer (the matter field is the output).
NOIC = os.environ.get("BENCH_NOIC") == "1"
IC = None
if NOIC:
    for _r in range(2):
        _t = time.time(); IC = Mdl["ic_stage"](eps); jax.block_until_ready(IC); t_ic = time.time() - _t
    print(f"IC stage alone: {t_ic:.2f} s", flush=True)
# BENCH_NSYS=1 (2026-11-28): bracket the LAST repetition with cudaProfilerStart / Stop, so `nsys profile --capture-range=cudaProfilerApi`
# records one warm forward + gradient only (kernel summary: nsys stats --report cuda_gpu_kern_sum)
_NSYS = os.environ.get("BENCH_NSYS") == "1"
if _NSYS:
    import ctypes, glob as _glob
    _crt = None
    for _lib in ["libcudart.so", "libcudart.so.12"] + sorted(_glob.glob("/pscratch/sd/c/cjacobus/conda-envs/hyperion/lib/python3*/site-packages/nvidia/cuda_runtime/lib/libcudart.so*")):
        try:
            _crt = ctypes.CDLL(_lib); break
        except OSError:
            pass
for rep in range(3):
    PF.clear()
    if _NSYS and rep == 2:
        jax.block_until_ready(eps); _crt.cudaProfilerStart()
    t1 = time.time()
    # BENCH_COMBINE=1: S3 held-coefficient forward (forward(cvec=c0): one combined field painted per chunk)
    KEEP = os.environ.get("BENCH_FWD_ONLY") != "1"
    _o = (Mdl["forward"](eps, keep=KEEP, cvec=LH.TRACER_C0) if os.environ.get("BENCH_COMBINE") == "1"
          else Mdl["forward"](eps, keep=KEEP, ic=IC))
    g, m, cache = _o if KEEP else (_o[0], _o[1], None)
    del _o                                             # no second reference to the forward's cache
    jax.block_until_ready((g, m))
    t2 = time.time()
    if os.environ.get("BENCH_FWD_ONLY") == "1":        # the forward alone (no gradient, no cache kept for it)
        ge = None; t3 = t2
    else:
        if os.environ.get("BENCH_CPROF") == "1" and rep == 2:      # host-side profile of the gradient call (2026-11-28)
            import cProfile, pstats
            _pr = cProfile.Profile(); _pr.enable()
            ge = Mdl["grad_through"](eps, ct, cache, ic_adjoint=not NOIC); jax.block_until_ready(ge)
            _pr.disable(); pstats.Stats(_pr).sort_stats("tottime").print_stats(18)
        else:
            ge = Mdl["grad_through"](eps, ct, cache, ic_adjoint=not NOIC)
        jax.block_until_ready(ge)
        if NOIC:
            ge = None
        t3 = time.time()
    tf.append(t2 - t1); tg.append(t3 - t2)
    if _NSYS and rep == 2:
        _crt.cudaProfilerStop()
    if rep == 2:                                       # checksums: compare configurations that must agree (e.g. LH_HOST)
        import numpy as _np
        _cs = lambda a: (float(_np.asarray(a, _np.float64).sum()), float((_np.asarray(a, _np.float64) ** 2).sum())) if a is not None else None
        print(f"[checksum] g {_cs(g)} m {_cs(m)} ge {_cs(ge)}", flush=True)
        if os.environ.get("BENCH_SAVE") and ge is not None:      # the gradient + field, for layout equivalence gates (2026-11-28)
            _np.save(os.environ["BENCH_SAVE"] + "_ge.npy", _np.asarray(ge.full() if hasattr(ge, "add_window") else ge, _np.float32))
            _np.save(os.environ["BENCH_SAVE"] + "_m.npy", _np.asarray(m, _np.float32))
    del cache, ge
    print(f"rep {rep}: forward {t2 - t1:.1f} s, gradient {t3 - t2:.1f} s", flush=True)
    if PF.ON and rep == 2:                             # LH_PROF=1: the last repetition's sections (forward + gradient)
        print("[sections] " + " ".join(f"{k} {v:.2f} (n={PF.cnt[k]})" for k, v in sorted(PF.acc.items(), key=lambda kv: -kv[1]) if v > 0.05), flush=True)
        if PF.MEM:                                     # LH_PROFMEM=1: device bytes live at each section's end / the allocator peak so far (GiB), call order
            print("[sections-mem] " + " ".join(f"{k} {PF.live[k]:.1f}/{PF.peak[k]:.1f}" for k in PF.live), flush=True)
# absolute check of the IC field (CLAUDE.md READ FIRST; also verifies the ic_fits.pkl regenerated 2026-10-15): sigma_8 and
# band power of delta_L against the target linear P(k), never a ratio to another run
import numpy as onp  # noqa: E402
dL = onp.asarray(Mdl["last_dL"](), onp.float64)
n = dL.shape[0]; dx = LH.DX                         # (2026-11-16: was 1000 / 512 hard-coded -- a false alarm at any other spacing)
k1 = 2 * onp.pi * onp.fft.fftfreq(n, dx); kz = 2 * onp.pi * onp.fft.rfftfreq(dL.shape[2], dx)
K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
A = onp.fft.rfftn(dL); N = dL.size
pk = LH.M.gf.load_pk(); Pk = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0)
x8 = K * 8.0; W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0)
s8 = float(onp.sqrt((wH * abs(A) ** 2 * W8 ** 2).sum()) / N); s8e = float(onp.sqrt((wH * Pk * W8 ** 2).sum() / (N * dx ** 3)))
bands = {}
for lo, hi in ((0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.2)):
    m_ = (K > lo) & (K <= hi)
    # per mode P_est = |rfftn(delta)|^2 dx^3 / N
    bands[f"{lo}-{hi}"] = float((wH * abs(A) ** 2)[m_].sum() * dx ** 3 / N / (wH * Pk)[m_].sum())
print(f"IC absolute check: sigma_8 {s8:.4f} vs band-limited expected {s8e:.4f} (ratio {s8 / s8e:.4f}); P_field/P_target "
      + " ".join(f"[{k_}] {v:.3f}" for k_, v in bands.items()), flush=True)
assert 0.97 < s8 / s8e < 1.03, "IC field miscalibrated"
del dL, A, K, wH, Pk, x8, W8
peak = [(d.memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30 for d in jax.local_devices()]
rec = dict(ic_sigma8=s8, ic_sigma8_expected=s8e, ic_band_power_ratio=bands, C=C, B=B, tracer=LH.TRACER_KIND, pm_order=LH.M.PM_ORDER, devcache=os.environ.get("LH_DEVCACHE"), t_build=t_build,
           t_forward_warm=min(tf[1:]), t_gradient_warm=min(tg[1:]), t_first=(tf[0], tg[0]), gpu_peak_gib=peak,
           gpu=jax.devices()[0].device_kind)
print(json.dumps(rec), flush=True)
(Path(__file__).resolve().parents[1] / "results" / f"bench_lc_chunk{C}_full{os.environ.get('BENCH_TAG', '')}.json").write_text(json.dumps(rec, indent=1))
