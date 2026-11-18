"""The mosaic chunk's N-BODY ALONE, forward and gradient, warm, one A100-80GB (2026-11-04, user: "time at just the N-body, for fair
comparison" with pmwd, whose timings are LPT + N-body on a periodic box). One production forward is run to capture a chunk's real inputs
(the IC windows, the long-range epoch windows, the lattice, the observer); then, on that chunk:
  forward  = dynamics_lc: the 2LPT initial state, the per-epoch B_k precompute (convf / pyr), the N BullFrog steps, the lightcone crossing;
  gradient = forward + the N-body part of chunk_bwd: back_lc (the reversible adjoint through the steps and crossings), the B_k
             precompute's VJP and the 2LPT-start VJP, from random cotangents on the crossing positions / momenta.
NOT included: the FFT-free IC synthesis, the HEFT painting and its VJP. Per Gpc^3 = (1000 / (C dx))^3 chunks.
    LH_NCH=1 LH_NDEV=1 ... BENCH_C=256 python bench_lc_nbody_only.py  -> results/bench_lc_nbody_only{BENCH_TAG}.json"""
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


def nb_bwd(p1, p2, FL, q, obs, x, pi, st, Bk, gxl, gpl):
    xl, pl, Dl, tt, bb, found = st
    (p1i, p1g), (p2i, p2g) = R["psi_split"](p1), R["psi_split"](p2)
    gDl = jnp.zeros_like(Dl)
    if CONVF:
        _, prep_vjp = jax.vjp(lambda a, b, c_, d, e: raw["convf"]["prep"](a, b, c_, d, e, q), p1i, p2i, p1g, p2g, jnp.zeros_like(Bk))
        FLk = Bk
    else:
        FLk = FL
    xb0, pib0, gFL, ga, gb = raw["back_lc"](x, pi, FLk, (gxl, gpl, gDl, xl, Dl, tt, bb), obs, p1g, p2g, PGA)[:5]
    _, vjp_is = jax.vjp(lambda a, b: raw["growth_is"](q, a, b), p1i, p2i)
    gp1, gp2 = vjp_is((xb0, pib0))
    if CONVF:
        c1, c2, c1g, c2g, gFL = prep_vjp(gFL)
        gp1, gp2, ga, gb = gp1 + c1, gp2 + c2, ga + c1g, gb + c2g
    return R["psi_merge"](gp1, ga), R["psi_merge"](gp2, gb), gFL


bwd = jax.jit(nb_bwd)
o = fwd(p1, p2, FL, q, obs); jax.block_until_ready(o)
x, pi, st = o[0], o[1], o[2]
Bk = o[3] if CONVF else None
gxl = jax.random.normal(jax.random.PRNGKey(1), st[0].shape, LH.DT) * 1e-3
gpl = jax.random.normal(jax.random.PRNGKey(2), st[1].shape, LH.DT) * 1e-3
r = bwd(p1, p2, FL, q, obs, x, pi, st, Bk, gxl, gpl); jax.block_until_ready(r)
tf, tb = [], []
del o, r, x, pi, st, Bk
gc.collect()
for _ in range(3):
    t0 = time.time(); o = fwd(p1, p2, FL, q, obs); jax.block_until_ready(o); t1 = time.time()
    r = bwd(p1, p2, FL, q, obs, o[0], o[1], o[2], o[3] if CONVF else None, gxl, gpl); jax.block_until_ready(r); t2 = time.time()
    tf.append(t1 - t0); tb.append(t2 - t1)
    del o, r
peak = max((d.memory_stats() or {}).get("peak_bytes_in_use", 0) for d in jax.local_devices()) / 2 ** 30
ch_per_gpc = (1000.0 / (C * LH.DX)) ** 3
rec = dict(pgd_kind=LC.get("pgd_kind"), pgd_amplitude=(onp.asarray(LH.PGD_ALPHA0).tolist() if PGA is not None else None), C=C, B=B, MF=LC["CH"]["MF"], force=("pyr" if LC["CH"]["MF"] == 2 else "convf") if CONVF else "split", n_steps=NP,
           a_ini=LH.M.A_INI, t_nbody_forward=min(tf), t_nbody_backward=min(tb), t_nbody_gradient=min(tf) + min(tb),
           chunks_per_gpc3=ch_per_gpc, per_gpc3_forward=ch_per_gpc * min(tf), per_gpc3_gradient=ch_per_gpc * (min(tf) + min(tb)),
           gpu_peak_gib_process=peak, gpu=jax.devices()[0].device_kind,
           note="N-body only: 2LPT start + B_k precompute + steps + lightcone crossing (forward); + back_lc + prep / 2LPT VJPs (gradient). "
                "peak is the whole process's (includes the capturing production forward).")
print(json.dumps(rec), flush=True)
(Path(__file__).resolve().parents[1] / "results" / f"bench_lc_nbody_only{os.environ.get('BENCH_TAG', '')}.json").write_text(json.dumps(rec, indent=1))
