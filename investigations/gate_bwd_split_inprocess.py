"""Split vs fused backward in ONE process on ONE forward cache (2026-11-04): gradients alternating split / fused / split / fused, so
forward nondeterminism is excluded; prints every pairwise rel rms difference of the noise gradient.
    LH_NCH=1 LH_NDEV=1 LH_DEVCACHE=lite LH_TRACER=heft LH_LR=lptbc CH_GHOST=8 LH_MF=2 BENCH_C=128 LH_IC_PARK=1 python gate_bwd_split_inprocess.py"""
import os, itertools, json
from pathlib import Path
import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
import jax
Mdl = LH.build(int(os.environ.get("BENCH_C", 128)), int(os.environ.get("BENCH_B", 24)))
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
ct = jax.random.normal(jax.random.PRNGKey(1), Mdl["shape"], LH.DT) * 1e-3
g, m, cache = Mdl["forward"](eps, keep=True)
G = {}
for lab, flag in (("split1", "1"), ("fused1", "0"), ("split2", "1"), ("fused2", "0")):
    os.environ["LH_BWD_SPLIT_RT"] = flag
    G[lab] = onp.asarray(Mdl["grad_through"](eps, ct, cache))
r = lambda x, y: float(onp.sqrt(((x - y) ** 2).mean() / (y ** 2).mean()))
rec = {f"{a}_vs_{b}": r(G[a], G[b]) for a, b in itertools.combinations(G, 2)}
for k, v in rec.items():
    print(f"{k:18s} {v:.2e}")
(Path(__file__).resolve().parents[1] / "results" / "gate_bwd_split_inprocess.json").write_text(json.dumps(rec, indent=1))
