"""Where the chunk N-body BACKWARD's time goes (2026-11-15, user: "work on speeding up the chunk backward"): on a captured production
chunk (as bench_lc_nbody_only.py), warm timings in isolation of
  the force primal accel(x), its pieces (deposit, field, gather), the per-step VJP jax.vjp(accel) as back_lc runs it, and the pullback
  alone with the force FIELD given (what a per-step cache of the forward's field would leave: gather + gather VJP + field^T + deposit VJP);
  back_lc (the reverse scan), the B_k precompute VJP, the 2LPT-start VJP.
    LH_NCH=1 LH_NDEV=1 ... BENCH_C=256 python prof_lc_backward.py -> results/prof_lc_backward{BENCH_TAG}.json"""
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



assert CONVF
cf = raw["convf"]
accel, field_lin, field_lin_T, dep_nf, M1 = cf["accel"], cf["field_lin"], cf["field_lin_T"], cf["dep_nf"], cf["M1"]
o = fwd(p1, p2, FL, q, obs); jax.block_until_ready(o)
x, pi, st, Bk = o[0], o[1], o[2], o[3]
del o
(p1i, p1g), (p2i, p2g) = R["psi_split"](p1), R["psi_split"](p2)
K = NP // 2
gpos = jax.jit(lambda a, b: R["ghost_pos"](a, b, K))(p1g, p2g)
ct = jax.random.normal(jax.random.PRNGKey(4), x.shape, LH.DT)
Lp, G, DXc = LC["L"] + 2 * LC["G"], LC["G"], LH.DX
ORD, chs = LH.M.PM_ORDER, 2 ** 21


def tm(name, f, *a, rep=3):
    r = f(*a); jax.block_until_ready(r); del r
    best = 1e30
    for _ in range(rep):
        t = time.time(); r = f(*a); jax.block_until_ready(r); best = min(best, time.time() - t); del r
    gc.collect()
    print(f"[prof] {name:34s} {1e3 * best:9.1f} ms", flush=True)
    REC[name] = best
    return best


def gat(F, xm):
    xg = xm + G * DXc
    ins = jnp.all((xg >= 0.0) & (xg < Lp * DXc), axis=-1)
    return LH.M.gather_multi(F, jnp.where(ins[:, None], xg, 0.5 * Lp * DXc), Lp, Lp * DXc, chs, ORD) * ins[:, None].astype(LH.DT)


def step_vjp(xm, w, a, b, c):                            # exactly back_lc's per-step call
    A, vj = jax.vjp(lambda xm_, w_, a_, b_: accel(xm_, R["ghost_pos"](a_, b_, K), w_), xm, w, a, b)
    return (A,) + vj(c)


def step_vjp_cached(F, xm, a, b, c):                     # the same outputs with the force field GIVEN (no deposit, no field_lin)
    A, vg = jax.vjp(gat, F, xm)
    Gc, gx1 = vg(c)
    mb, wb = field_lin_T(Gc)
    _, vd = jax.vjp(lambda xm_, a_, b_: dep_nf(xm_, R["ghost_pos"](a_, b_, K)), xm, a, b)
    gx2, da, db = vd(mb)
    return A, gx1 + gx2, wb, da, db


REC = {}
m = jax.jit(dep_nf)(x, gpos)
F = jax.jit(lambda m_, w: field_lin(m_ - M1(), w))(m, Bk[K])
Gc = jax.random.normal(jax.random.PRNGKey(5), F.shape, LH.DT)
tm("deposit", jax.jit(dep_nf), x, gpos)
tm("field_lin", jax.jit(lambda m_, w: field_lin(m_ - M1(), w)), m, Bk[K])
tm("gather", jax.jit(gat), F, x)
tm("accel (primal)", jax.jit(lambda xm, w: accel(xm, gpos, w)), x, Bk[K])
tm("field_lin_T", jax.jit(field_lin_T), Gc)
tm("gather VJP (scatter + pos term)", jax.jit(lambda F_, xm, c: jax.vjp(gat, F_, xm)[1](c)), F, x, ct)
tm("step VJP (as back_lc)", jax.jit(step_vjp), x, Bk[K], p1g, p2g, ct)
A0 = jax.jit(step_vjp)(x, Bk[K], p1g, p2g, ct)
A1 = jax.jit(step_vjp_cached)(F, x, p1g, p2g, ct)
REC["cached_vs_full_rel"] = [float(jnp.linalg.norm((u - v).astype(jnp.float64)) / jnp.linalg.norm(u.astype(jnp.float64))) for u, v in zip(A0, A1)]
print("[prof] cached-field step vs back_lc's: rel diff (A, gx, gBk, gp1g, gp2g)", REC["cached_vs_full_rel"], flush=True)
del A0, A1, m, Gc
tm("step VJP, field given", jax.jit(step_vjp_cached), F, x, p1g, p2g, ct)
del F
gc.collect()
xl, pl, Dl, tt, bb, found = st
gxl = jax.random.normal(jax.random.PRNGKey(1), xl.shape, LH.DT) * 1e-3
gpl = jax.random.normal(jax.random.PRNGKey(2), pl.shape, LH.DT) * 1e-3
blc = jax.jit(lambda x_, pi_, Bk_, gxl_, gpl_, xl_, Dl_, tt_, bb_, a, b: raw["back_lc"](x_, pi_, Bk_, (gxl_, gpl_, jnp.zeros_like(Dl_), xl_, Dl_, tt_, bb_), obs, a, b, PGA)[:5])
tm("back_lc (reverse scan)", blc, x, pi, Bk, gxl, gpl, xl, Dl, tt, bb, p1g, p2g)
gB = jax.random.normal(jax.random.PRNGKey(6), Bk.shape, LH.DT)
tm("B_k precompute VJP", jax.jit(lambda a, b, c_, d, g: jax.vjp(lambda a_, b_, c__, d_, e: cf["prep"](a_, b_, c__, d_, e, q), a, b, c_, d, jnp.zeros_like(g))[1](g)), p1i, p2i, p1g, p2g, gB)
tm("2LPT-start VJP", jax.jit(lambda a, b, u, v: jax.vjp(lambda a_, b_: raw["growth_is"](q, a_, b_), a, b)[1]((u, v))), p1i, p2i, ct, ct)
tm("forward (dynamics_lc)", fwd, p1, p2, FL, q, obs)
REC.update(C=C, B=B, n_steps=NP, gpu=jax.devices()[0].device_kind)
print(json.dumps(REC), flush=True)
(Path(__file__).resolve().parents[1] / "results" / f"prof_lc_backward{os.environ.get('BENCH_TAG', '')}.json").write_text(json.dumps(REC, indent=1))
