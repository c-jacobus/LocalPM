"""Section timers (prof.py, LH_PROF=1) of the whole model around ONE chunk: a 1 x 1 x 1 plane of one C^3 chunk
(LH_NCH=1), FFT-free ICs, so every outer stage (IC synthesis + adjoint, 2LPT long-range deposits + coarse solve,
window gathers / overlap-adds, the chunk kernels themselves) is timed per chunk. Warm: the second of two forward +
gradient passes.  python profile_chunk_outer.py C B   (env: LH_PROF=1, LH_NDEV=1, tracer env)
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LH_NCH", "1")
os.environ.setdefault("LH_IC", "fftfree")
os.environ["LH_PROF"] = "1"
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
from hyppm.lightcone import prof as PF  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

C, B = int(sys.argv[1]), int(sys.argv[2])
REPO = Path(__file__).resolve().parents[1]
Mdl = LH.build(C, B)
shape = Mdl["shape"]
e = jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT)
ct = jax.random.normal(jax.random.PRNGKey(1), shape, LH.DT) * 1e-3
rec = {}
for rep in range(2):
    PF.clear()
    t0 = time.time()
    g, m, cache = Mdl["forward"](e, keep=True)
    jax.block_until_ready((g, m))
    t1 = time.time()
    fwd = dict(PF.acc)
    PF.clear()
    ge = Mdl["grad_through"](e, ct, cache)
    jax.block_until_ready(ge)
    t2 = time.time()
    bwd = dict(PF.acc)
    del g, m, cache, ge
    print(f"rep {rep}: forward {t1 - t0:.1f}s gradient {t2 - t1:.1f}s", flush=True)
rec = dict(C=C, B=B, forward_s=t1 - t0, gradient_s=t2 - t1, forward_sections=fwd, gradient_sections=bwd,
           devmode=os.environ.get("LH_DEVCACHE", "auto"))
for name, d in (("FORWARD", fwd), ("GRADIENT", bwd)):
    tot = sum(d.values())
    print(f"[{name}] total {tot:.1f}s")
    for k, v in sorted(d.items(), key=lambda kv: -kv[1]):
        print(f"   {k:24s} {v:8.2f}s  {100 * v / tot:5.1f}%")
if PF.MEM:                                               # LH_PROFMEM=1 (BFC / async allocators: memory_stats)
    rec["live_GiB"], rec["peak_GiB"] = dict(PF.live), dict(PF.peak)
    print("[MEM] section: live / running peak GiB at its end")
    for k in rec["live_GiB"]:
        print(f"   {k:24s} {rec['live_GiB'][k]:7.2f} {rec['peak_GiB'][k]:7.2f}")
json.dump(rec, open(REPO / "results" / f"profile_chunk_outer_C{C}{os.environ.get('PROF_TAG', '')}.json", "w"), indent=1)
