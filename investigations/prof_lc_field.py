"""The pieces of the convf field and of its transpose (2026-11-15, "work on the painting and N-body adjoint"): warm timings on a captured
production chunk of the short-range potential, its three derivatives, the far-field path (restriction, far convolution, prolongation,
4th-order derivative) in both directions, and the gather VJP split into its atomic 3-channel scatter and its position term.
    LH_NCH=1 LH_NDEV=1 ... BENCH_C=512 python prof_lc_field.py -> results/prof_lc_field{BENCH_TAG}.json"""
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



from hyppm import paint_gather as PGm
cf = raw["convf"]
o = fwd(p1, p2, FL, q, obs); jax.block_until_ready(o)
x, Bk = o[0], o[3]
del o
gc.collect()
(p1i, p1g), (p2i, p2g) = R["psi_split"](p1), R["psi_split"](p2)
K = NP // 2
gpos = jax.jit(lambda a, b: R["ghost_pos"](a, b, K))(p1g, p2g)
Lp, G, DXc, NF, PADF, HF4, E4, s0, nwin = LC["L"] + 2 * LC["G"], LC["G"], LH.DX, cf["NF"], cf["PADF"], cf["HF4"], cf["E4"], cf["s0"], cf["nwin"]
FCc = 4
REC = {}


def tm(name, f, *a, rep=3):
    r = f(*a); jax.block_until_ready(r); best = 1e30
    for _ in range(rep):
        del r
        t = time.time(); r = f(*a); jax.block_until_ready(r); best = min(best, time.time() - t)
    gc.collect()
    print(f"[prof] {name:46s} {1e3 * best:9.1f} ms", flush=True)
    REC[name] = best
    return r


m = jax.jit(lambda x_, g_: cf["dep_nf"](x_, g_) - cf["M1"]())(x, gpos)
mc = m[PADF:PADF + Lp, PADF:PADF + Lp, PADF:PADF + Lp]
u = tm("sr_pot (short-range potential)", jax.jit(cf["sr_pot"]), mc)
tm("sr_der x 3 (its derivatives)", jax.jit(lambda u_: jnp.stack([cf["sr_der"](u_, a) for a in range(3)])), u)
w = tm("far(RS(m)) (restrict + far field)", jax.jit(lambda m_: cf["far"](cf["RS_raw"](m_))), m)
tm("field_parts (pot + far)", jax.jit(lambda m_, b: cf["field_parts"](m_, b)), m, Bk[K])
F = tm("field_from (derivs + prolong)", jax.jit(cf["field_from"]), u, w.astype(LH.DT))
tm("field_lin (all)", jax.jit(cf["field_lin"]), m, Bk[K])
Gc = jax.random.normal(jax.random.PRNGKey(5), F.shape, LH.DT)
tm("field_lin_T (all)", jax.jit(cf["field_lin_T"]), Gc)
tm("T: sum_a -sr_der(Gc_a)", jax.jit(lambda g: sum(-cf["sr_der"](g[a], a) for a in range(3))), Gc)
D4 = cf["D4"]
Ge = tm("T: sum_a D4(embed(Gc_a))", jax.jit(lambda g: sum(D4(jnp.zeros((E4,) * 3, LH.DT).at[HF4:-HF4, HF4:-HF4, HF4:-HF4].set(g[a]), a) for a in range(3))), Gc)
wb = tm("T: embed + Lagrange restrict", jax.jit(lambda ge: (FCc ** 3) * LH.M.lr.restrict_lagrange(jnp.zeros((NF,) * 3, LH.DT).at[s0:s0 + E4, s0:s0 + E4, s0:s0 + E4].set(ge), FCc, 5)), Ge)
rb = tm("T: far", jax.jit(lambda w_: cf["far"](w_).astype(LH.DT)), wb)
del u, w, F, Ge, wb, rb, m, mc
gc.collect()
# the gather VJP: full (XLA), its interleaved atomic scatter alone, its position term alone (XLA / Pallas)
Ff = jax.random.normal(jax.random.PRNGKey(6), (3, Lp, Lp, Lp), LH.DT)
ct = jax.random.normal(jax.random.PRNGKey(4), x.shape, LH.DT)
box, chs = Lp * DXc, 2 ** 21
xg = jnp.mod(x + G * DXc, box)
tm("gather VJP (XLA: scatter + position term)", jax.jit(lambda F_, p, c: jax.vjp(lambda a, b: PGm.gather_multi(a, b, Lp, box, chs, 2), F_, p)[1](c)), Ff, xg, ct)


def scat_il(p, c):
    n = p.shape[0]; step = PGm._chunk_step(n, chs)
    P, CT = PGm._pad_to_chunks(p, n, step), PGm._pad_to_chunks(c, n, step)

    def body(gm, xs):
        p_c, ct_c = xs
        _d, W, flat = PGm._stencil_o(p_c, Lp, box, 2)
        wt = PGm._outer(W)
        return gm.at[flat.reshape(-1)].add((wt[:, :, None] * ct_c[:, None, :]).reshape(-1, 3)), None
    return jax.lax.scan(body, PGm._zeros_at((Lp ** 3, 3), LH.DT, PGm._anchor(P)), (P, CT))[0]


tm("  its 3-channel atomic scatter alone (XLA)", jax.jit(scat_il), xg, ct)
tm("  its position term alone (XLA gather_pos_vjp)", jax.jit(lambda F_, p, c: PGm.gather_pos_vjp(F_, p, c, Lp, box, chs, 2)), Ff, xg, ct)
REC.update(C=C, B=B, sr_pallas=os.environ.get("HYPPM_SR_PALLAS", "0"), gpu=jax.devices()[0].device_kind)
print(json.dumps(REC), flush=True)
(Path(__file__).resolve().parents[1] / "results" / f"prof_lc_field{os.environ.get('BENCH_TAG', '')}.json").write_text(json.dumps(REC, indent=1))
