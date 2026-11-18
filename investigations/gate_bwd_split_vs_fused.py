"""The split backward (LH_BWD_SPLIT: bwd_paint / bwd_nbody / bwd_end) against the fused chunk_bwd ON THE SAME INPUTS (2026-11-04): the
inputs of one real fused backward call are captured, copied, and fed to both; every output cotangent is compared separately
(window psi_1 / psi_2, delta_L, the long-range windows, the HEFT FoG pair, the PGD alpha).
    LH_NCH=1 LH_NDEV=1 LH_DEVCACHE=lite LH_TRACER=heft LH_LR=lptbc CH_GHOST=8 LH_MF=2 BENCH_C=128 LH_BWD_SPLIT=0 LH_BWD_DONATE=0 \
        python gate_bwd_split_vs_fused.py   -> results/gate_bwd_split_vs_fused.json"""
import json, os
from pathlib import Path
import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
import jax
import jax.numpy as jnp

CAP = {}
_orig = LH.make_lc_chunk


class _Stop(Exception):
    pass


def _wrap(*a, **k):
    LC = _orig(*a, **k)
    fb = LC["bwd"]

    def bwd(*args):
        CAP["args"] = [jnp.array(x) if isinstance(x, jax.Array) else x for x in args]    # private copies
        raise _Stop()
    LC["bwd"] = bwd
    CAP["LC"], CAP["fused"] = LC, fb
    return LC


LH.make_lc_chunk = _wrap
Mdl = LH.build(int(os.environ.get("BENCH_C", 128)), int(os.environ.get("BENCH_B", 24)))
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
ct = jax.random.normal(jax.random.PRNGKey(1), Mdl["shape"], LH.DT) * 1e-3
g, m, cache = Mdl["forward"](eps, keep=True)
try:
    Mdl["grad_through"](eps, ct, cache)
except _Stop:
    pass
LC, A = CAP["LC"], CAP["args"]
HEFT = LH.TRACER_KIND == "heft"
cp = lambda x: jnp.array(x) if isinstance(x, jax.Array) else x
# fused (no donation in this pmap)
of = CAP["fused"](*[cp(x) for x in A])
# split, on copies: (p1, p2, dL, FL, x, pi, xl, pl, Dl, tt, bb, gct, q, own, obs, key, cv, [fog], pga)
p1, p2, dL, FL, x, pi, xl, pl, Dl, tt, bb, gct, q, own, obs, key, cv = [cp(v) for v in A[:17]]
fog = cp(A[17]) if HEFT else jnp.zeros(2, LH.DT)
pga = A[-1]
o1 = LC["bwd_split"]["paint"](p1, p2, dL, xl, pl, Dl, gct, q, own, obs, key, cv, fog, pga)
gxl, gpl, gDl, gdL, gp1h, gfog, gpga, p1g, p2g = o1
o2 = LC["bwd_split"]["nbody"](cp(FL), cp(x), cp(pi), cp(tt), cp(bb), gxl, gpl, gDl, obs, p1g, p2g)
xb0, pib0, gFL, ga, gb = o2
gp1, gp2, gpw = LC["bwd_split"]["end"](cp(A[0]), cp(A[1]), q, xb0, pib0, gFL, ga, gb, gp1h)
osplit = (gp1, gp2, gdL, gpw) + ((gfog,) if HEFT else ()) + (gpga,)
names = ["g_psi1", "g_psi2", "g_dL", "g_FL"] + (["g_fog"] if HEFT else []) + ["g_pga"]
r = lambda a_, b_: float(jnp.sqrt(jnp.sum((jnp.asarray(a_, jnp.float32) - jnp.asarray(b_, jnp.float32)) ** 2) / jnp.maximum(jnp.sum(jnp.asarray(b_, jnp.float32) ** 2), 1e-30)))
rec = {}
for nm, a_, b_ in zip(names, osplit, of):
    rec[nm] = r(a_, b_)
    print(f"{nm:7s} split vs fused rel {rec[nm]:.2e}", flush=True)
# and the fused call against ITSELF (its own float32 nondeterminism on these inputs)
of2 = CAP["fused"](*[cp(x) for x in A])
for nm, a_, b_ in zip(names, of2, of):
    rec[nm + "_fused_rerun"] = r(a_, b_)
    print(f"{nm:7s} fused rerun rel  {rec[nm + '_fused_rerun']:.2e}", flush=True)
(Path(__file__).resolve().parents[1] / "results" / "gate_bwd_split_vs_fused.json").write_text(json.dumps(rec, indent=1))
