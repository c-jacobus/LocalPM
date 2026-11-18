"""IC generation cost as a function of VOLUME (2026-10-19, user): LH_IC=fft (one global FFT synthesis of delta_L, psi_1,
psi_2 on GPU 0, and its jax.vjp) vs LH_IC=fftfree (the chunked two-level synthesis and its hand-written adjoint, production
device mode), on the SAME box shapes at the same dx = 1.953 Mpc/h, one A100, the same allocator. Only the IC stage is timed
(the N-body is never compiled), so the FFT path's host-mode penalty in the full model does not enter.
    LH_IC=fft|fftfree LH_NCH=n LH_NZ=nz BIV_C=256 python bench_ic_volume.py   -> appends results/bench_ic_volume.json
"""
import json
import os
import time
from pathlib import Path

os.environ.setdefault("LH_TRACER", "heft")                # the HEFT allocator default (BFC); the IC does not use the tracer
os.environ.setdefault("LH_NDEV", "1")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

C, B = int(os.environ.get("BIV_C", 256)), int(os.environ.get("BIV_B", 32))
IC = os.environ.get("LH_IC", "fftfree")
REPO = Path(__file__).resolve().parents[1]
t0 = time.time()
Mdl = LH.build(C, B)
shape = Mdl["shape"]
vol = float(shape[0] * shape[1] * shape[2]) * LH.DX ** 3 / 1e9      # (Gpc/h)^3
eps = jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT)
block = lambda t: jax.block_until_ready(jax.tree_util.tree_leaves(t))
tf, tb = [], []
if IC == "fft":
    G = Mdl["G"]
    f = jax.jit(G["ics"])
    vjp = jax.jit(lambda e, a, b, c: jax.vjp(G["ics"], e)[1]((a, b, c))[0])
    e0 = jax.device_put(eps, jax.local_devices()[0])
    for rep in range(3):
        t1 = time.time(); out = f(e0); block(out); t2 = time.time()
        ge = vjp(e0, *out); block(ge); t3 = time.time()
        tf.append(t2 - t1); tb.append(t3 - t2)
        print(f"rep {rep}: IC forward {t2 - t1:.2f} s, adjoint {t3 - t2:.2f} s", flush=True)
        del out, ge
else:
    for rep in range(3):
        t1 = time.time(); Wg, icc = Mdl["ic_groups"](eps); block((Wg, icc["g2"])); t2 = time.time()
        if Wg is None:                                    # lite mode keeps no windows: cotangents of the window shapes
            nd, L = LH.NDEV, Mdl["L"]
            mk = lambda *s_: jax.device_put_sharded([jnp.ones(s_[1:], LH.DT)] * nd, jax.local_devices()[:nd])
            Wg = [(mk(nd, L ** 3, 3), mk(nd, L ** 3, 3), mk(nd, L, L, L)) for _ in range(len(Mdl["chunks"]) // nd)]
        gW = [tuple(w) for w in Wg]                       # cotangents shaped like the windows (P1, P2, dL)
        ge = Mdl["ic_adjoint"](eps, gW, icc, device=Mdl["devc"]); block(ge); t3 = time.time()
        tf.append(t2 - t1); tb.append(t3 - t2)
        print(f"rep {rep}: IC forward {t2 - t1:.2f} s, adjoint {t3 - t2:.2f} s", flush=True)
        del Wg, icc, gW, ge
peak = max((d.memory_stats() or {}).get("peak_bytes_in_use", 0) for d in jax.local_devices()) / 2 ** 30
rec = dict(ic=IC, shape=list(shape), volume_gpc3=vol, C=C, B=B, n_chunks=len(Mdl["chunks"]),
           t_forward=min(tf[1:]), t_adjoint=min(tb[1:]), t_first=(tf[0], tb[0]), gpu_peak_gib=peak,
           allocator=os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR"))
print(json.dumps(rec), flush=True)
p = REPO / "results" / "bench_ic_volume.json"
allr = json.loads(p.read_text()) if p.exists() else []
allr = [r for r in allr if not (r["ic"] == IC and r["shape"] == rec["shape"] and r["C"] == C)] + [rec]
p.write_text(json.dumps(allr, indent=1))
