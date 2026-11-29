"""Kernel robustness gate (2026-11-21): an HMC proposal can reach states whose particles end far outside the tile's mesh or at non-finite
positions. The model must then return a (rejectable) value, never crash the process. The hand-written Triton CIC / TSC kernels
(hyppm/pm_pallas.py) wrapped indices one period only, so such a state addressed memory outside the mesh: CUDA_ERROR_ILLEGAL_ADDRESS,
which kills the process (XLA's own gathers clamp). This drives the production tile (C = 128 + 16, 1x convf, DM output) with the noise
scaled by RB_SCALES and with a non-finite entry, forward + gradient each, in ONE process (a crash ends it).
    [PG_PALLAS=0] python gate_kernel_robust.py -> results/gate_kernel_robust.json (one entry per configuration)"""
import json
import os
from pathlib import Path

os.environ.setdefault("LH_NCH", "1"); os.environ.setdefault("LH_NDEV", "1"); os.environ.setdefault("LH_TRACER", "none")
os.environ.setdefault("CH_GHOST", "16")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

Mdl = LH.build(int(os.environ.get("RB_C", 128)), 16)
e0 = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
rows = []
cases = [(f"x{s:g}", lambda s=s: e0 * s) for s in [float(v) for v in os.environ.get("RB_SCALES", "1 30 300 3000 1e5").split()]]
cases += [("inf", lambda: e0.at[(5,) * len(Mdl["shape"])].set(jnp.inf)), ("nan", lambda: e0.at[(5,) * len(Mdl["shape"])].set(jnp.nan))]
for name, mk in cases:
    e = mk()
    try:                                           # a Python exception is a PASS (the caller can reject the state); a crash is not
        out, m, cache = Mdl["forward"](jnp.array(e, copy=True), keep=True)
        jax.block_until_ready(out)
        g = Mdl["grad_through"](jnp.array(e, copy=True), jnp.ones_like(out), cache)
        jax.block_until_ready(g)
        del cache
        r = dict(case=name, out_finite=bool(jnp.isfinite(out).all()), out_sum=float(jnp.nansum(out.astype(jnp.float64))),
                 grad_finite=bool(jnp.isfinite(g).all()))
    except Exception as ex:                        # noqa: BLE001
        if "CUDA" in str(ex) or "INTERNAL" in str(ex):
            raise
        r = dict(case=name, raised=f"{type(ex).__name__}: {str(ex)[:120]}")
    rows.append(r)
    print("[robust]", r, flush=True)
tag = "pallas" + os.environ.get("PG_PALLAS", "auto")
p = Path(__file__).resolve().parents[1] / "results" / "gate_kernel_robust.json"
rec = json.loads(p.read_text()) if p.exists() else {}
rec[tag] = rows
p.write_text(json.dumps(rec, indent=1))
print("[robust] PASS: no crash", tag, flush=True)
