"""Gate + timing of the chunk-wise lightcone stop and the crossing rule (2026-11-10, user: "work now on the exact lightcone crossing and accelerating the
full lightcone mosaic by chunk-wise timing"). One build of the production mosaic forward (env-configured), a forward and a gradient (fixed cotangent),
warm timings, and the per-chunk number of steps actually run (max crossing bracket + 1). Saves the galaxy field and the IC gradient to
results/lc_stop_gate_<tag>.npz so two runs (LH_LC_STOP=0 / 1, or two LH_LC_CROSS rules) can be compared with `compare`.
    LH_OBSZ=-4 LH_LC_STOP=1 TAG=stop1 python lc_stop_gate.py run
    python lc_stop_gate.py compare stop0 stop1"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
if sys.argv[1] == "compare":
    a, b = (onp.load(Path(os.environ.get("GATE_OUT", REPO / "results")) / f"lc_stop_gate_{t}.npz") for t in sys.argv[2:4])
    rel = lambda u, v: float(onp.sqrt(((u - v) ** 2).sum() / max((v ** 2).sum(), 1e-300)))
    rec = dict(a=sys.argv[2], b=sys.argv[3], galaxy_rel=rel(a["g"], b["g"]), galaxy_maxabs=float(abs(a["g"] - b["g"]).max()),
               grad_rel=rel(a["ge"], b["ge"]), grad_maxabs=float(abs(a["ge"] - b["ge"]).max()),
               steps_a=a["steps"].tolist(), steps_b=b["steps"].tolist(), t_a=a["t"].tolist(), t_b=b["t"].tolist())
    print(json.dumps(rec, indent=1))
    (REPO / "results" / f"lc_stop_gate_cmp_{sys.argv[2]}_{sys.argv[3]}.json").write_text(json.dumps(rec, indent=1))
    sys.exit()

import jax
import jax.numpy as jnp
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402

C, B = int(os.environ.get("BENCH_C", 128)), int(os.environ.get("BENCH_B", 24))
TAG = os.environ["TAG"]
CAP = {"bb": []}
_o = LH.make_lc_chunk


def _w(*a, **k):
    LC = _o(*a, **k)
    f = LC["fwd"]

    def fwd(*args):
        out = f(*args)
        CAP["bb"].append(onp.asarray(out[8]))          # the crossing brackets of this group's chunks
        return out
    LC["fwd"] = fwd
    return LC


LH.make_lc_chunk = _w
Mdl = LH.build(C, B)
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
ct = jax.random.normal(jax.random.PRNGKey(1), Mdl["shape"], LH.DT) * 1e-3
t = []
for rep in range(3):                                     # cold, then two warm
    CAP["bb"] = []
    t0 = time.time()
    g, m, cache = Mdl["forward"](eps, keep=True)
    jax.block_until_ready(g)
    t1 = time.time()
    ge = Mdl["grad_through"](eps, ct, cache)
    jax.block_until_ready(ge)
    t.append((t1 - t0, time.time() - t1))
    print(f"[gate {TAG}] pass {rep}: forward {t[-1][0]:.2f} s, gradient {t[-1][1]:.2f} s", flush=True)
bbs = onp.concatenate([b_.reshape(-1, b_.shape[-1]) for b_ in CAP["bb"]])          # (n_chunks, n)
steps = onp.where((bbs >= 0).all(1), bbs.max(1) + 1, LH.NP)
json.dump(dict(tag=TAG, C=C, B=B, NP=LH.NP, crossing=LH.LC_CROSS, stop=LH.LC_STOP, steps=steps.tolist(), t=t, observer=onp.asarray(Mdl["obs"]).tolist()),
          open(REPO / "results" / f"lc_stop_gate_{TAG}.json", "w"), indent=1)
print(f"[gate {TAG}] NP {LH.NP}, crossing {LH.LC_CROSS}, stop {LH.LC_STOP}; steps run per chunk {steps.tolist()} "
      f"(mean {steps.mean():.2f} of {LH.NP}); observer {onp.asarray(Mdl['obs']).round(1).tolist()}", flush=True)
OUTD = Path(os.environ.get("GATE_OUT", REPO / "results"))
onp.savez(OUTD / f"lc_stop_gate_{TAG}.npz", g=onp.asarray(g, onp.float64), ge=onp.asarray(ge, onp.float64), steps=steps,
          t=onp.asarray(t))
