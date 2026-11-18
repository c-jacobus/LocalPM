"""Per-operation time of ONE lightcone chunk, forward and gradient, by physics step (current code, 2026-10-08).

    python profile_chunk_ops.py C B        (env as production: LH_NP=16, the S3 tracer env, platform allocator)

One A100, warm (each piece compiled first, then timed as the best of `rep`), realistic state: a periodic C^3 FFT 2LPT
box windowed to L = C + 2B, evolved by the model's own lightcone dynamics (observer 150 Mpc/h off the window's -x face,
so particles cross in the last brackets, as a chunk at mid distance does). The long-range coarse windows are zeros
(their cost does not depend on the values). Per-step pieces are timed on the EVOLVED (z = 0, most clustered) state and
on the INITIAL state, to bracket the contention-dependent deposits. Prints a table and writes
results/profile_chunk_ops_C{C}.json. Totals (dynamics, paint, chunk forward / backward) are timed whole, so the
pieces can be reconciled with them.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

C, B = int(sys.argv[1]), int(sys.argv[2])
os.environ.setdefault("LH_NP", "16")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
from hyppm.lightcone import chunk_hmc_mosaic as M  # noqa: E402
from hyppm.lightcone import lightcone_mosaic as LM  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DT, DX, NP = M.DT, M.DX, LH.NP
cosmo = M.hc.build_cosmo()
G = M.make_global(C, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
T = LM.tables(cosmo, M)
LC = LH.make_lc_chunk(C, B, cosmo, G["sched"], G["src"], T)
R, CHR = LC["raw"], LC["CH"]["raw"]
L = LC["L"]
n = L ** 3
BOXL = L * DX
ch = min(n, 2 ** 21)
REC = dict(C=C, B=B, L=L, n_particles=n, NP=NP, tracer=LH.TRACER_KIND, split=LH.TRACER_SPLIT, nchan=LH.NCHAN,
           heft=LH.HEFT, gpu=jax.devices()[0].device_kind, pieces={})
print(f"C {C} B {B} L {L} n {n / 1e6:.1f}M, NP {NP}, tracer {LH.TRACER_KIND} split {LH.TRACER_SPLIT} NCHAN {LH.NCHAN}", flush=True)


def bench(name, f, *a, rep=3, store=True, jit=True, keep=True):
    """compile, then the best of `rep` timed calls; ONE output alive at a time (C = 512 outputs are tens of GB); with
    keep, one extra untimed call returns the output."""
    jf = jax.jit(f) if jit else f
    o = jf(*a)
    jax.block_until_ready(o)
    del o
    best = 1e30
    for _ in range(rep):
        t = time.time()
        o = jf(*a)
        jax.block_until_ready(o)
        best = min(best, time.time() - t)
        del o
    if store:
        REC["pieces"][name] = best * 1e3
    print(f"  {name:58s} {1e3 * best:10.1f} ms", flush=True)
    return (jf(*a) if keep else None), best * 1e3


# ---------------------------------------------------------------- inputs: windowed 2LPT ICs
eps = jax.random.normal(jax.random.PRNGKey(0), G["shape"], DT)
dL, p1, p2 = jax.jit(G["ics"])(eps)
del eps
idx = jnp.asarray((onp.arange(L) - B) % C)
win = lambda f: jnp.take(jnp.take(jnp.take(f, idx, -3), idx, -2), idx, -1)
dLw = win(dL)
P1 = jnp.moveaxis(win(p1), 0, -1).reshape(-1, 3)
P2 = jnp.moveaxis(win(p2), 0, -1).reshape(-1, 3)
del dL, p1, p2, G["ics"]
q, own = jnp.asarray(LC["CH"]["q_host"]), jnp.asarray(LC["CH"]["own_host"])
FL = jnp.zeros((NP, LC["nwin"], LC["nwin"], LC["nwin"]), DT)
obs = jnp.asarray([-150.0, L * DX / 2, L * DX / 2], DT)
key = jax.random.PRNGKey(777)
growth_is = lambda q_, a, b: tuple(v.astype(DT) for v in M.driver.initial_state(cosmo, q_, a, b, M.A_INI))
FC, HCW, HF4 = LH.FC, LH.HCW, LH.HF4
s0 = FC * HCW - HF4


def fwin(w):                                              # the production long-range window (make_lc_chunk.fwin)
    fine = M.lr.prolong_lagrange(w, FC, 5)[s0:s0 + L + 2 * HF4, s0:s0 + L + 2 * HF4, s0:s0 + L + 2 * HF4]
    return (-M.lr.grad4_fine(fine, DX)[:, HF4:-HF4, HF4:-HF4, HF4:-HF4]).astype(DT)


ones = jnp.ones((n, 1), DT)
dep1 = lambda x, w: M.scatter_multi_scan(x, w, L, BOXL, ch)[0].reshape((L,) * 3)
spec = M.sg.fit_kernel_potential(1.8, DX)[0]
c_last = tuple(float(v) for v in CHR["consts"][NP - 1])
fl1 = FL[0] + 1.0

print("FORWARD -- dynamics (16 BullFrog steps, lightcone crossing per step)", flush=True)
(x, pi, st), _ = bench("dynamics_lc total", R["dynamics_lc"], P1, P2, FL, q, obs, rep=2)
xl, pl, Dl, tt, bb, found = st
del st
REC["brackets_with_crossings"] = sorted(set(onp.asarray(bb).tolist()))
print(f"    brackets with crossings: {REC['brackets_with_crossings']}; all crossed {bool(jnp.all(found))}", flush=True)
del found


def dyn_nosel(p1_, p2_, FL_, q_):
    x0, pi0 = growth_is(q_, p1_, p2_)

    def body(carry, xs):
        c, FLn = xs
        return CHR["step"](carry[0], carry[1], fwin(FLn), (c[0], c[1], c[2], c[3])), None
    (xx, pp), _ = jax.lax.scan(body, (x0, pi0), (jnp.asarray(CHR["consts"], DT), FL_))
    return xx, pp


bench("dynamics without the lightcone crossing (ablation)", dyn_nosel, P1, P2, FL, q, rep=2)
bench("initial state (2LPT positions + momenta)", growth_is, q, P1, P2)
x0, pi0 = jax.jit(growth_is)(q, P1, P2)
for tag, xs_, ps_ in (("evolved z=0", x, pi), ("initial", x0, pi0)):
    print(f"  per-step pieces on the {tag} state:", flush=True)
    m_, _ = bench(f"[{tag}] TSC scatter (density deposit)", lambda a: dep1(a, ones), xs_)
    F_, _ = bench(f"[{tag}] short-range force (Gaussian-sum convolutions)", lambda m: M.sg.force_periodic_potential(m - 1.0, spec), m_)
    bench(f"[{tag}] TSC gather (force, 3 channels)", lambda F, a: M.gather_multi(F, a, L, BOXL, ch), F_, xs_)
    bench(f"[{tag}] long-range window (prolong + 4th-order gradient)", fwin, fl1)
    bench(f"[{tag}] one full step (fwin + acc + kick/drift)", lambda a, b, w: CHR["step"](a, b, fwin(w), c_last), xs_, ps_, fl1)
    del m_, F_
del x0, pi0
# lightcone crossing f evaluations (the root finder runs only in brackets with crossings)
Dt, rt = jnp.asarray(T["D"], DT), jnp.asarray(T["r"], DT)
t5 = jnp.full(n, 0.5, DT)
bench("[crossing] one f evaluation (norm + r(D) lookup on the full table)",
      lambda a, b, t: jnp.linalg.norm(a + (b - a) * t[:, None] - obs, axis=-1) - jnp.interp(0.9 + 0.06 * t, Dt, rt), x, x, t5)

print("FORWARD -- painting (S3 tracer)" if LH.TRACER_SPLIT else "FORWARD -- painting", flush=True)
painter = lambda *a: (R["paint_heft"](*a) if LH.HEFT else R["paint"](*a))
bench("paint total", painter, *((xl, pl, Dl, dLw, P1, own, obs, jnp.asarray(LH.HEFT_FOG, DT)) if LH.HEFT
                                else (xl, pl, Dl, dLw, own, obs, key)), rep=2, keep=False)
bench("  RSD positions (radial, per particle)", lambda a, b, c: R["pos_rsd"](a, b, c, obs), xl, pl, Dl)
O, SA = jax.jit(lambda d, D: CHR["prefix"](d * (D / float(T["D1"])).reshape((L,) * 3)))(dLw, Dl)
bench("  ladder prefix (smoothing chain + survival sums, 10 levels)", lambda d, D: CHR["prefix"](d * (D / float(T["D1"])).reshape((L,) * 3)), dLw, Dl, rep=2)
lv_full, lv_dec = LH.M.LEVELS[0], LH.M.LEVELS[-1]
for l in (lv_full, lv_dec):
    bench(f"  level {l} weight (barrier x survival x Hessian peak weight{', prolonged' if O[l].shape[0] < L else ''})",
          lambda o, sa, own_, _l=l: CHR["level_weight"](o, sa, own_, _l), O[l], SA[l], own)
w1 = jax.jit(lambda o, sa, own_: CHR["level_weight"](o, sa, own_, lv_full))(O[lv_full], SA[lv_full], own).reshape(-1, 1)
bench("  one deposit (TSC scatter of one weighted channel)", dep1, xl, w1)
del O, SA

print("GRADIENT", flush=True)
gct = jax.random.normal(jax.random.PRNGKey(3), (L,) * 3, DT) * 1e-3
cv = jnp.asarray(LH.TRACER_C0, DT) if LH.NCHAN else None
del w1
# the paint VJP does not need the final (x, pi): park them on the host meanwhile (at C = 512 the S3 paint VJP wants one
# ~47 GiB temporary, and the profiler would otherwise hold ~5 GB more than the real chunk backward does)
x_h, pi_h = onp.asarray(x), onp.asarray(pi)
del x, pi
if not LH.HEFT:                                    # HEFT: its paint VJP is inside chunk_bwd
    bench("paint VJP total", lambda a, b, c, d, own_, o_, g, cv_: R["paint_vjp"](a, b, c, d, own_, o_, key, g, cv_),
          xl, pl, Dl, dLw, own, obs, gct, cv, rep=2)
x, pi = jnp.asarray(x_h), jnp.asarray(pi_h)
del x_h, pi_h
inj = (jnp.ones_like(xl) * 1e-3, jnp.ones_like(pl) * 1e-3, jnp.ones_like(Dl) * 1e-3, xl, Dl, tt, bb)
bench("reversible dynamics adjoint total (back_lc)", R["back_lc"], x, pi, FL, inj, obs, rep=2)
bench("  [evolved] one step's force VJP (fwin + acc recompute + gather/SR/scatter adjoints)",
      lambda a, w, g: jax.vjp(lambda xm, ww: CHR["acc"](xm, fwin(ww)), a, w)[1](g), x, fl1, pi)
bench("  [evolved] force recompute only (fwin + acc forward)", lambda a, w: CHR["acc"](a, fwin(w)), x, fl1)
bench("  initial-state VJP", lambda a, b, g1, g2: jax.vjp(lambda u, v: growth_is(q, u, v), a, b)[1]((g1, g2)), P1, P2, pi, pi)
del inj

print("WHOLE CHUNK", flush=True)
del x, pi, xl, pl, Dl, tt, bb
fog = (jnp.asarray(LH.HEFT_FOG, DT),) if LH.HEFT else ()
out, _ = bench("chunk forward (dynamics + painting + lightcone matter)", R["chunk_fwd"], P1, P2, dLw, FL, q, own, obs, key, *fog, rep=2)
cache = out[2:9]
del out
try:
    bench("chunk backward (paint VJP + reversible dynamics + initial-state VJP)", R["chunk_bwd"], P1, P2, dLw, FL, *cache, gct, q,
          own, obs, key, *((cv,) if cv is not None else (None,)), *fog, rep=2, keep=False)
except Exception as ex:                                  # noqa -- at C = 512 the profiler's own live arrays can tip it over
    REC["chunk_backward_error"] = str(ex)[:200]
    print("  chunk backward: not run whole here (", str(ex)[:120], ") -- see the pieces", flush=True)
json.dump(REC, open(REPO / "results" / f"profile_chunk_ops_C{C}.json", "w"), indent=1)
print("written", REPO / "results" / f"profile_chunk_ops_C{C}.json", flush=True)
