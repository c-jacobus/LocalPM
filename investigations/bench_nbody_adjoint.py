"""Operation timing of ONE reversible-adjoint step of the chunk N-body (make_lc_chunk.back_lc's body), on the evolved
state of one chunk.  python bench_nbody_adjoint.py C B   (one A100, warm, best of 3)

The step's backward: x_mid = x - d2 pi; A = acc(x_mid, FL) and its VJP, where acc = gather(fwin(FL) + short-range
force(deposit(x_mid) - 1), x_mid). Each piece is timed alone, then the whole jax.vjp(acc) as back_lc uses it."""
import sys
import time

import numpy as onp

C, B = int(sys.argv[1]), int(sys.argv[2])
import os
os.environ.setdefault("LH_NP", "16")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
from hyppm.lightcone import chunk_hmc_mosaic as M  # noqa: E402
from hyppm.lightcone import lightcone_mosaic as LM  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

DT, DX, NP = M.DT, M.DX, LH.NP
cosmo = M.hc.build_cosmo()
G = M.make_global(C, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
T = LM.tables(cosmo, M)
LC = LH.make_lc_chunk(C, B, cosmo, G["sched"], G["src"], T)
R, CHR = LC["raw"], LC["CH"]["raw"]
L = LC["L"]; n = L ** 3; BOXL = L * DX; ch = min(n, 2 ** 21)


def bench(name, f, *a, rep=3):
    jf = jax.jit(f)
    o = jf(*a); jax.block_until_ready(o); del o
    best = 1e30
    for _ in range(rep):
        t = time.time(); o = jf(*a); jax.block_until_ready(o); best = min(best, time.time() - t); del o
    print(f"  {name:62s} {1e3 * best:9.1f} ms", flush=True)
    return best


eps = jax.random.normal(jax.random.PRNGKey(0), G["shape"], DT)
dL, p1, p2 = jax.jit(G["ics"])(eps); del eps
idx = jnp.asarray((onp.arange(L) - B) % C)
win = lambda f: jnp.take(jnp.take(jnp.take(f, idx, -3), idx, -2), idx, -1)
P1 = jnp.moveaxis(win(p1), 0, -1).reshape(-1, 3); P2 = jnp.moveaxis(win(p2), 0, -1).reshape(-1, 3)
del dL, p1, p2, G["ics"]
q = jnp.asarray(LC["CH"]["q_host"])
FL = jnp.zeros((NP, LC["nwin"], LC["nwin"], LC["nwin"]), DT)
obs = jnp.asarray([-150.0, L * DX / 2, L * DX / 2], DT)
x, pi, st = jax.jit(R["dynamics_lc"])(P1, P2, FL, q, obs)
del st, P1, P2
FC, HCW, HF4 = LH.FC, LH.HCW, LH.HF4
s0 = FC * HCW - HF4


def fwin(w):
    fine = M.lr.prolong_lagrange(w, FC, 5)[s0:s0 + L + 2 * HF4, s0:s0 + L + 2 * HF4, s0:s0 + L + 2 * HF4]
    return (-M.lr.grad4_fine(fine, DX)[:, HF4:-HF4, HF4:-HF4, HF4:-HF4]).astype(DT)


spec = M.sg.fit_kernel_potential(1.8, DX)[0]
ones = jnp.ones((n, 1), DT)
dep = lambda a: M.scatter_multi_scan(a, ones, L, BOXL, ch)[0].reshape((L,) * 3)
srf = lambda m: M.sg.force_periodic_potential(m - 1.0, spec)
gat = lambda F, a: M.gather_multi(F, a, L, BOXL, ch)
w1 = FL[0] + 1.0
print(f"C {C} L {L} n {n / 1e6:.1f}M -- one adjoint step on the evolved state", flush=True)
m = jax.jit(dep)(x); Fsr = jax.jit(srf)(m); Fl = jax.jit(fwin)(w1)
gA = pi * 1e-3
print("forward pieces (the recompute):", flush=True)
bench("deposit (TSC scatter)", dep, x)
bench("short-range force (Gaussian-sum convolutions)", srf, m)
bench("long-range window", fwin, w1)
bench("gather (3 channels)", gat, Fsr + Fl, x)
bench("acc forward, whole (fwin + deposit + short range + gather)", lambda a, w: CHR["acc"](a, fwin(w)), x, w1)
print("adjoint pieces:", flush=True)
bench("gather VJP: wrt mesh (3-ch atomic scatter) + wrt positions (27 reads)", lambda F, a, g: jax.vjp(gat, F, a)[1](g), Fsr + Fl, x, gA)
bench("gather VJP wrt positions only", lambda F, a, g: jax.vjp(lambda aa: gat(F, aa), a)[1](g), Fsr + Fl, x, gA)
bench("gather VJP wrt mesh only", lambda F, a, g: jax.vjp(lambda FF: gat(FF, a), F)[1](g), Fsr + Fl, x, gA)
gF = jax.jit(lambda F, a, g: jax.vjp(lambda FF: gat(FF, a), F)[1](g)[0])(Fsr + Fl, x, gA)
bench("short-range force adjoint (divergence-form synthesis)", lambda m_, g: jax.vjp(srf, m_)[1](g), m, gF)
gm = jax.jit(lambda m_, g: jax.vjp(srf, m_)[1](g)[0])(m, gF)
bench("deposit VJP wrt positions (gather of the mesh cotangent, 27 reads)", lambda a, g: jax.vjp(dep, a)[1](g), x, gm)
bench("long-range window VJP", lambda w, g: jax.vjp(fwin, w)[1](g), w1, gF)
bench("acc VJP, whole (as back_lc: forward recompute inside jax.vjp + all adjoints)",
      lambda a, w, g: jax.vjp(lambda xm, ww: CHR["acc"](xm, fwin(ww)), a, w)[1](g), x, w1, gA)
