"""How the joint (Omega_m, phases) sampler's split forward scales to a periodic 512^3 / 1 Gpc/h box (2026-10-27, user: "any way in
particular we could speed up joint sampling chains at the periodic 512^3 size?"). For OM_RES = 256 / 512 (dx 1.953): the compiled memory
of the joint (U, dU/ds, dU/dOm) and, if it fits, its time; float64 vs OM_F32=1. Whitened coordinates (no Fisher file at these sizes),
HEFT + exact FoG, TSC/TSC, level-2 pyramid -- the 9.24 settings otherwise.
    OM_RES=512 OM_F32=1 python omega_scale_probe.py   -> results/omega_scale_probe_r{RES}_f{32|64}.json
"""
import json, os, sys, time
from pathlib import Path
import numpy as onp

RES = int(os.environ.get("OM_RES", 256))
for k, v in dict(OM_FORWARD="split", OM_SEED="0", OM_BOX=str(RES * 1000.0 / 512), OM_NC=str(RES), OM_BUF="16", OM_PARAM="whitened",
                 OM_TRACER="heft", OM_FOG_KERNEL="exact", OM_WORDER_NB="3", OM_WORDER_PAINT="3", OM_PAINT_CHUNK="1048576",
                 OM_LIK_GPYR="2", OM_LO="0.1", OM_HI="0.7", OM_TAG=f"scale{RES}").items():
    os.environ.setdefault(k, v)
sys.argv = [sys.argv[0], "run"]
t0 = time.time()
import omega_hmc_open as OH                                            # noqa: E402
import jax, jax.numpy as jnp                                            # noqa: E402
prec = "32" if os.environ.get("OM_F32") == "1" else "64"
rec = dict(res=RES, box=float(os.environ["OM_BOX"]), precision=prec)
PO = OH.Posterior()                                                    # builds the mock (one forward) and the absolute check
rec["t_setup"] = time.time() - t0
s, om = PO.s_true, OH.OM_TRUE
f = PO.vgo_
try:
    ma = f.lower(s, om, PO.data).compile().memory_analysis()
    rec["grad_compiled_gib"] = dict(temp=ma.temp_size_in_bytes / 2 ** 30, args=ma.argument_size_in_bytes / 2 ** 30,
                                    out=ma.output_size_in_bytes / 2 ** 30)
    print(f"[scale] {RES}^3 float{prec}: joint gradient compiled temp {rec['grad_compiled_gib']['temp']:.1f} GiB, args "
          f"{rec['grad_compiled_gib']['args']:.1f}, out {rec['grad_compiled_gib']['out']:.1f}", flush=True)
except Exception as e:
    print("[scale] memory analysis failed:", repr(e)[:300], flush=True)
try:
    jax.block_until_ready(f(s, om, PO.data))
    b = 1e9
    for _ in range(3):
        t1 = time.time(); jax.block_until_ready(f(s, om, PO.data)); b = min(b, time.time() - t1)
    rec["t_grad"] = b
    rec["gpu_peak_gib"] = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30
    print(f"[scale] {RES}^3 float{prec}: joint gradient {b:.2f} s, GPU peak {rec['gpu_peak_gib']:.1f} GiB", flush=True)
except Exception as e:
    rec["error"] = repr(e)[:300]
    print("[scale] gradient failed:", repr(e)[:300], flush=True)
Path(__file__).resolve().parents[1].joinpath("results", f"omega_scale_probe_r{RES}_f{prec}.json").write_text(json.dumps(rec, indent=1))
