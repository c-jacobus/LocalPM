"""The engine fed block-owned on-demand noise vs the same noise as a whole-box array (DIFFPM_DESIGN.md 21.1): the forward must be identical.
    LH_NCH=1 LH_NZ=1 LH_NDEV=1 ... python gate_block_noise_engine.py -> results/gate_block_noise_engine.json"""
import json, os, sys, time
from pathlib import Path
import numpy as onp
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
from hyppm.ic.block_noise import BlockNoise  # noqa: E402
import jax, jax.numpy as jnp  # noqa: E402
C, B = int(os.environ.get("BENCH_C", 256)), int(os.environ.get("BENCH_B", 16))
Mdl = LH.build(C, B)
KIND = os.environ.get("BN_KIND", "root")          # root: a BlockNoise; composed: a nested child (ComposedNoise of a 2x larger root, step 1b)
if KIND == "composed":
    from hyppm.ic.block_noise import ComposedNoise
    n = Mdl["shape"][0]
    bn = ComposedNoise(BlockNoise((2 * n,) * 3, block=128, seed=7, stream=0), (n // 2 + 13,) * 3, n,
                       BlockNoise((n // 2,) * 3, block=64, seed=7, stream=1, lead=(7,)), block=int(os.environ.get("BN_BLOCK", 128)))
else:
    bn = BlockNoise(Mdl["shape"], block=int(os.environ.get("BN_BLOCK", 128)), seed=7, stream=0)
arr = jnp.asarray(bn.full())
rec = dict(kind=KIND, C=C, B=B, shape=list(Mdl["shape"]), block=bn.block)
outs = {}
for name, e in (("array", arr), ("blocks", bn)):
    for rep in range(2):
        t = time.time(); g, m = Mdl["forward"](e, keep=False)[:2]; m = onp.asarray(m); rec[f"t_{name}_{rep}"] = time.time() - t
    outs[name] = m
# the gradient: block-owned (BlockGrad) vs the whole-box array path
ct = jax.random.normal(jax.random.PRNGKey(1), Mdl["shape"], LH.DT) * 1e-3
gr = {}
for name, e in (("array", arr), ("blocks", bn)):
    for rep in range(2):
        t = time.time(); g_, m_, cache = Mdl["forward"](e, keep=True); ge = Mdl["grad_through"](e, ct, cache)
        ge = ge.full() if hasattr(ge, "add_window") else onp.asarray(ge); rec[f"tg_{name}_{rep}"] = time.time() - t
    gr[name] = ge
dg = gr["blocks"].astype(onp.float64) - gr["array"]
rec["grad_rel"] = float(onp.sqrt((dg ** 2).sum() / (gr["array"].astype(onp.float64) ** 2).sum()))
d = outs["blocks"].astype(onp.float64) - outs["array"]
rec.update(max_abs=float(abs(d).max()), rel_rms=float(onp.sqrt((d ** 2).mean() / outs["array"].var())),
           sigma=float(outs["array"].std()), max=float(outs["array"].max()))
rec["verdict"] = "PASS" if rec["rel_rms"] < 1e-5 and rec["grad_rel"] < 5e-4 else "FAIL"     # floors: forward ~4e-6, gradient ~1.5e-4
print(json.dumps(rec), flush=True)
(REPO / "results" / ("gate_block_noise_engine.json" if KIND == "root" else f"gate_block_noise_engine_{KIND}.json")).write_text(json.dumps(rec, indent=1))
