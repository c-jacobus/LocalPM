"""Can the IC stage live on OTHER GPUs than the N-body? (user, 2026-11-27: "explore how the IC stage can be shared across GPUs, such that 1 GPU or
node can host the ICs and pass them to the forward nodes and take gradients backward, so memory is distributed"; DIFFPM_DESIGN.md 20.6).

The engine already separates the two roles: `ic_stage(eps)` -> (windows, coarse cache); `forward(eps, ic=...)` + `grad_through(...,
ic_adjoint=False)` -> the cotangents of the IC windows and of the coarse fields; `ic_adjoint(eps, gW, cache)` -> d/d eps. This probe runs the roles
in SEPARATE processes that exchange only host arrays through files (the stand-in for the network), and measures each role's device peak (BFC
peak_bytes_in_use), time and the bytes that would cross the network, against the combined process.

    ROLE=combined | ic_fwd | nbody | ic_bwd   python ic_role_split_probe.py      (same env for every role; one GPU each)
    -> /pscratch/.../ic_role_split/<role>.json (+ the exchanged arrays, *.npz)
"""
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402

ROLE = os.environ["ROLE"]
O = Path(os.environ.get("IRS_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/ic_role_split")); O.mkdir(parents=True, exist_ok=True)
C, B = int(os.environ.get("BENCH_C", 256)), int(os.environ.get("BENCH_B", 16))
peak = lambda: max((d.memory_stats() or {}).get("peak_bytes_in_use", 0) for d in jax.local_devices()) / 2 ** 30
host = lambda t: jax.tree_util.tree_map(lambda a: onp.asarray(a) if hasattr(a, "shape") else a, t)
nbytes = lambda t: sum(onp.asarray(a).nbytes for a in jax.tree_util.tree_leaves(t) if hasattr(a, "shape")) / 2 ** 30
t0 = time.time()
Mdl = LH.build(C, B)
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
ct = jax.random.normal(jax.random.PRNGKey(1), Mdl["shape"], LH.DT) * 1e-3
rec = dict(role=ROLE, C=C, B=B, t_build=time.time() - t0, peak_after_build_gib=peak())


def timed(f, reps=2):
    out = None
    ts = []
    for _ in range(reps):
        t = time.time(); out = f(); jax.block_until_ready(jax.tree_util.tree_leaves(out)); ts.append(time.time() - t)
    return out, ts


if ROLE == "combined":
    def fg():
        g, m, cache = Mdl["forward"](eps, keep=True)
        return Mdl["grad_through"](eps, ct, cache)
    ge, ts = timed(fg)
    rec.update(t_fwd_grad=ts, peak_gib=peak())
    onp.save(O / "ge_combined.npy", onp.asarray(ge))
elif ROLE == "ic_fwd":
    ic, ts = timed(lambda: Mdl["ic_stage"](eps))
    rec.update(t_ic_stage=ts, peak_gib=peak())
    hic = host(ic)
    rec["bytes_to_nbody_gib"] = nbytes(hic)
    pickle.dump(hic, open(O / "ic.pkl", "wb"), protocol=4)
elif ROLE == "nbody":
    ic = pickle.load(open(O / "ic.pkl", "rb"))
    rec["peak_after_load_gib"] = peak()

    def fg():
        g, m, cache = Mdl["forward"](eps, keep=True, ic=ic)
        return Mdl["grad_through"](eps, ct, cache, ic_adjoint=False)
    gw, ts = timed(fg)
    rec.update(t_fwd_grad_noic=ts, peak_gib=peak())
    hgw = host(gw)
    rec["bytes_to_ic_gib"] = nbytes(hgw)
    pickle.dump(hgw, open(O / "gw.pkl", "wb"), protocol=4)
elif ROLE == "ic_bwd":
    ic = pickle.load(open(O / "ic.pkl", "rb"))
    gw = pickle.load(open(O / "gw.pkl", "rb"))
    Wg, icc = ic

    def adj():
        icc_ = dict(icc)                                   # the adjoint consumes its inputs in place
        return Mdl["ic_adjoint"](eps, [tuple(x) for x in gw["windows"]], icc_, device=Mdl["devc"], extra=gw["coarse"], raw=True)
    ge, ts = timed(adj)
    rec.update(t_ic_adjoint=ts, peak_gib=peak())
    gc = onp.load(O / "ge_combined.npy") if (O / "ge_combined.npy").exists() else None
    if gc is not None:
        d = onp.asarray(ge, onp.float64) - gc
        rec["vs_combined_rel"] = float(onp.sqrt((d ** 2).sum() / (gc.astype(onp.float64) ** 2).sum()))
print(json.dumps(rec), flush=True)
(O / f"{ROLE}.json").write_text(json.dumps(rec, indent=1))
