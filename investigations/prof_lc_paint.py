"""Where the chunk PAINTING adjoint's time goes (2026-11-15, user: "then look at the painting adjoint"): on a captured production chunk
(as bench_lc_nbody_only.py; HEFT + potential FoG), warm timings in isolation of the painting forward, its VJP as the backward runs it
(raw bwd_paint), and the pieces: the RSD shift, the FoG width (deposit + band potential + gather), the HEFT operator weights and their
VJP, the one deposit and its VJP.
    LH_NCH=1 LH_NDEV=1 ... BENCH_C=256 python prof_lc_paint.py -> results/prof_lc_paint{BENCH_TAG}.json"""
import json, os, time
from pathlib import Path
import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
import jax
import jax.numpy as jnp

C, B = int(os.environ.get("BENCH_C", 256)), int(os.environ.get("BENCH_B", 32))
CAP = {}
_orig = LH.make_lc_chunk


def _wrap(*a, **k):
    LC = _orig(*a, **k)
    f = LC["fwd"]

    def fwd(*args):
        CAP.setdefault("args", args)
        return f(*args)
    LC["fwd"] = fwd
    CAP["LC"] = LC
    return LC


LH.make_lc_chunk = _wrap
Mdl = LH.build(C, B)
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
jax.block_until_ready(Mdl["forward"](eps)[0])
LC, args = CAP["LC"], CAP["args"]
raw, R = LC["raw"], LC["CH"]["raw"]
one = lambda a: a[0] if hasattr(a, "shape") and a.ndim and a.shape[0] == LH.NDEV else a
p1, p2, dL, FL = (one(a) for a in args[:4])
q, own, obs = args[4], args[5], one(args[6])
if LH.QGRAPH and onp.shape(q)[0] == 1:
    # 2026-11-09 FIX: under LH_QGRAPH=1 (default since the 2026-11-04 memory audit) the forward receives (1, 3) / (1,) PLACEHOLDERS and
    # rebuilds the lattice in-graph; passing them to dynamics_lc directly ran a broadcast (wrong) simulation, 2.6x slower. Rebuild them
    # exactly as chunk_fwd does. Every bench_lc_nbody_only_*.json written between 2026-11-04 17:00 and this fix is invalid.
    q, own = LH.lattice_q_own(LC["L"], B, C, onp.asarray(p1).reshape(-1)[0])
CONVF = LC["convf"]
dyn = raw["dynamics_lc"]
# 2026-11-13: free the production model (its device caches) once this chunk's inputs are captured -- at C = 512 they and two live passes
# OOMed the timing loop (36.9 GiB request); timing unchanged
import gc
args = (p1, p2, dL, FL)
del Mdl, eps
gc.collect()
# 2026-11-09: the in-loop PGD kinds (LH_PGD_KIND=loop / bank) take their amplitude in the dynamics and return dU/dg from back_lc
PGA = jnp.asarray(LH.PGD_ALPHA0, LH.DT) if LC.get("pgd_kind") in ("loop", "bank") else None
fwd = jax.jit(lambda p1, p2, FL, q, obs: dyn(p1, p2, FL, q, obs, PGA))
NP = LH.M.N_P



from hyppm.tracer import heft_local as HLc
o = fwd(p1, p2, FL, q, obs); jax.block_until_ready(o)
xl, pl, Dl, tt, bb, found = o[2]
del o
gc.collect()
L, n = LC["L"], LC["L"] ** 3
p1i = R["psi_split"](p1)[0]
fog = jnp.asarray(LH.HEFT_FOG, LH.DT)
key = jax.random.PRNGKey(0)
gct = jax.random.normal(jax.random.PRNGKey(7), (L,) * 3, LH.DT)
g1 = jax.random.normal(jax.random.PRNGKey(8), (n,), LH.DT)
g3 = jax.random.normal(jax.random.PRNGKey(9), (n, 3), LH.DT)
REC = {}
BOXL, ch = L * LH.DX, min(n, 2 ** 21)


def tm(name, f, *a, rep=3):
    r = f(*a); jax.block_until_ready(r); del r
    best = 1e30
    for _ in range(rep):
        t = time.time(); r = f(*a); jax.block_until_ready(r); best = min(best, time.time() - t); del r
    gc.collect()
    print(f"[prof] {name:44s} {1e3 * best:9.1f} ms", flush=True)
    REC[name] = best


ownf = own.reshape(-1).astype(LH.DT)
tm("paint forward (paint_heft)", jax.jit(lambda *a: raw["paint_heft"](*a)), xl, pl, Dl, dL, p1i, own, obs, fog)
tm("paint VJP (bwd_paint, as the backward)", jax.jit(lambda p1_, p2_, dL_, xl_, pl_, Dl_, g_: raw["bwd_paint"](p1_, p2_, dL_, xl_, pl_, Dl_, g_, q, own, obs, key, None, fog, PGA)[:6]), p1, p2, dL, xl, pl, Dl, gct)
tm("RSD shift pos_rsd", jax.jit(lambda a, b, c: raw["pos_rsd"](a, b, c, obs)), xl, pl, Dl)
tm("RSD shift VJP", jax.jit(lambda a, b, c, g: jax.vjp(lambda a_, b_, c_: raw["pos_rsd"](a_, b_, c_, obs)[0], a, b, c)[1](g)), xl, pl, Dl, g3)
if raw.get("fog_sigma") is not None:
    tm("FoG width fog_sigma", jax.jit(lambda a: raw["fog_sigma"](a, fog[1])), xl)
    tm("FoG width VJP (incl. its recompute)", jax.jit(lambda a, g: jax.vjp(lambda a_: raw["fog_sigma"](a_, fog[1]), a)[1](g)), xl, g1)
hw = lambda dL_, p_, Dl_: (HLc.operators(dL_, p_.reshape((L,) * 3 + (3,)), LH.DX, LH.HEFT_RS, ortho=LH.HEFT_ORTHO).reshape(5, -1) * HLc.growth_weights(Dl_)).sum(0)
tm("HEFT weights (operators x growth)", jax.jit(hw), dL, p1i, Dl)
tm("HEFT weights VJP (incl. its recompute)", jax.jit(lambda a, b, c, g: jax.vjp(hw, a, b, c)[1](g)), dL, p1i, Dl, g1)
dep = lambda s, w: LH.M.scatter_multi_scan(s, w.reshape(-1, 1), L, BOXL, ch)[0]
tm("one deposit (L^3, order as painting)", jax.jit(dep), xl, g1)
tm("one deposit VJP (pos + weight)", jax.jit(lambda s, w, g: jax.vjp(dep, s, w)[1](g)), xl, g1, gct.reshape(dep(xl, g1).shape))
if raw.get("heft_pot_field") is not None:           # where the paint VJP's time goes beyond the pieces above
    coef = raw["heft_pot_coef"](None)
    fld = lambda a, b, c, d, e, al: raw["heft_pot_field"](a, b, c, d, e, own, obs, al, coef)
    tm("combined field forward (heft_pot_field)", jax.jit(lambda a, b, c, d, e: fld(a, b, c, d, e, fog[1])), xl, pl, Dl, dL, p1i)
    tm("its VJP wrt (xl, pl, Dl, dL, p1)", jax.jit(lambda a, b, c, d, e, g: jax.vjp(lambda *t: fld(*t, fog[1]), a, b, c, d, e)[1](g)), xl, pl, Dl, dL, p1i, gct)
    tm("its VJP wrt (xl, pl, Dl) only", jax.jit(lambda a, b, c, d, e, g: jax.vjp(lambda a_, b_, c_: fld(a_, b_, c_, d, e, fog[1]), a, b, c)[1](g)), xl, pl, Dl, dL, p1i, gct)
    tm("its VJP wrt (dL, p1) only", jax.jit(lambda a, b, c, d, e, g: jax.vjp(lambda d_, e_: fld(a, b, c, d_, e_, fog[1]), d, e)[1](g)), xl, pl, Dl, dL, p1i, gct)
    tm("its VJP wrt (xl, pl, Dl), FoG width 0", jax.jit(lambda a, b, c, d, e, g: jax.vjp(lambda a_, b_, c_: fld(a_, b_, c_, d, e, 0.0 * fog[1]), a, b, c)[1](g)), xl, pl, Dl, dL, p1i, gct)
    tm("psi_split x 2 (bwd_paint's window split)", jax.jit(lambda a, b: (R["psi_split"](a), R["psi_split"](b))), p1, p2)
REC.update(C=C, B=B, gpu=jax.devices()[0].device_kind)
print(json.dumps(REC), flush=True)
(Path(__file__).resolve().parents[1] / "results" / f"prof_lc_paint{os.environ.get('BENCH_TAG', '')}.json").write_text(json.dumps(REC, indent=1))
