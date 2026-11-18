"""LH_LP_BWD=scan against the autodiff VJP of the long-range source deposit (2026-11-16): the same cotangent through both, on one window.
    JAX_PLATFORMS=cpu LH_NCH=1 LH_NDEV=1 LH_TRACER=none LH_NP=16 python gate_lp_bwd_scan.py   -> results/gate_lp_bwd_scan.json"""
import json
import os
from pathlib import Path

import numpy as onp

out = {}
for mode in ("vjp", "scan"):
    os.environ["LH_LP_BWD"] = mode
    import importlib
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    import jax
    C, B = int(os.environ.get("GATE_C", 64)), int(os.environ.get("GATE_B", 16))
    G = LH.light_global(C, LH.M.hc.build_cosmo(), 1, 1)
    LP = LH.make_lpt_coarse(C, B, G["src"])
    assert LP["bwd_scan"] == (mode == "scan")
    k = jax.random.split(jax.random.PRNGKey(0), 3)
    n = LP["L"] ** 3
    p1 = jax.random.normal(k[0], (n, 3), LH.DT) * 3.0
    p2 = jax.random.normal(k[1], (n, 3), LH.DT) * 0.5
    gd = jax.random.normal(k[2], (len(G["src"]), LP["Lc"], LP["Lc"], LP["Lc"]), LH.DT)
    a1, a2 = jax.jit(LP["bwd_one"])(p1, p2, gd, LP["q"], LP["own"])
    out[mode] = (onp.asarray(a1, onp.float64), onp.asarray(a2, onp.float64))
rel = [float(onp.abs(out["scan"][i] - out["vjp"][i]).max() / onp.abs(out["vjp"][i]).max()) for i in range(2)]
rec = dict(C=C, B=B, n_epochs=len(G["src"]), max_rel_psi1=rel[0], max_rel_psi2=rel[1], passed=bool(max(rel) < 1e-5))
print(json.dumps(rec), flush=True)
(Path(__file__).resolve().parents[1] / "results" / "gate_lp_bwd_scan.json").write_text(json.dumps(rec, indent=1))
