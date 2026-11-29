"""LH_PP_CACHE gate (2026-11-21): the reverse scan with the forward's cached pair acceleration (pinned host) must give the SAME gradient as
the default (pair forward kernel re-run in the reverse step) -- to float32 roundoff. Run twice, then compare:
    LH_PP=1 LH_PP_CACHE=0 python gate_pp_cache.py run ; LH_PP=1 LH_PP_CACHE=1 python gate_pp_cache.py run ; python gate_pp_cache.py compare
    -> results/gate_pp_cache.json"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/p3m_gate")
RES = Path(__file__).resolve().parents[1] / "results" / "gate_pp_cache.json"
C = int(os.environ.get("GPC_C", 128))


def run():
    for k, v in (("LH_NCH", "1"), ("LH_NDEV", "1"), ("LH_TRACER", "none"), ("CH_GHOST", "16"), ("LH_NP", "16"), ("CH_A_INI", "0.05")):
        os.environ.setdefault(k, v)
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    import jax
    import jax.numpy as jnp
    Mdl = LH.build(C, 16)
    eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
    ts = []
    for rep in range(3):
        t0 = time.time()
        out, m, cache = Mdl["forward"](jnp.array(eps, copy=True), keep=True)
        jax.block_until_ready(out); t1 = time.time()
        ct = jax.random.normal(jax.random.PRNGKey(1), out.shape, out.dtype)
        g = Mdl["grad_through"](jnp.array(eps, copy=True), ct, cache)
        jax.block_until_ready(g); t2 = time.time()
        del cache
        ts.append((t1 - t0, t2 - t1))
    tag = os.environ.get("GPC_TAG", "ppc" + os.environ.get("LH_PP_CACHE", "0"))
    OUT.mkdir(parents=True, exist_ok=True)
    onp.save(OUT / f"gpc_g_{tag}_c{C}.npy", onp.asarray(g, onp.float32)); onp.save(OUT / f"gpc_out_{tag}_c{C}.npy", onp.asarray(out, onp.float32))
    rec = json.loads(RES.read_text()) if RES.exists() else {}
    rec[f"{tag}_c{C}"] = dict(C=C, t_fwd=min(t[0] for t in ts[1:]), t_grad=min(t[1] for t in ts[1:]),
                              peak_gib=(jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30, ppc=bool(Mdl.get("lc", {}).get("ppc")) if isinstance(Mdl.get("lc"), dict) else None)
    RES.write_text(json.dumps(rec, indent=1))
    print("[gpc]", tag, rec[f"{tag}_c{C}"], flush=True)


def compare():
    a, b = (onp.load(OUT / f"gpc_g_ppc{i}_c{C}.npy").astype(onp.float64) for i in (0, 1))
    oa, ob = (onp.load(OUT / f"gpc_out_ppc{i}_c{C}.npy").astype(onp.float64) for i in (0, 1))
    rel = float(onp.sqrt(((a - b) ** 2).sum() / (a ** 2).sum())); relo = float(onp.sqrt(((oa - ob) ** 2).sum() / (oa ** 2).sum()))
    cos = float((a * b).sum() / onp.sqrt((a * a).sum() * (b * b).sum()))
    rec = json.loads(RES.read_text()) if RES.exists() else {}
    rec[f"compare_c{C}"] = dict(grad_rel=rel, grad_cos=cos, out_rel=relo)
    RES.write_text(json.dumps(rec, indent=1))
    print(f"[gpc] C {C}: output rel diff {relo:.2e}; gradient rel diff {rel:.2e}, cos {cos:.8f}", flush=True)


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else compare()
