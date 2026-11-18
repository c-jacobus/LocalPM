"""How exact is the lightcone crossing? (2026-11-10, user: "work now on the exact lightcone crossing ...")

The interpolation error of the in-step path ALONE, separated from the dynamics error: one open production chunk run with NF fine steps (LH_NP=64,
PGD off), its state (x, p) kept at every (NF / NC)-th boundary = exactly the boundaries of an NC-step schedule (uniform in D, so the coarse and
fine schedules share them). Each rule of LH_LC_CROSS (linear chord, dkd = drift-kick-drift path, hermite cubic) is applied to those EXACT coarse
bracket ends, and its crossing (position xl, epoch Dl, velocity pl) is compared with the fine run's own crossing (64 brackets, chord rule: error
O((dD / 64)^2), negligible). Reported for core particles, in Mpc/h: |dxl| (position), the line-of-sight RSD shift error |d[(pl . rh) aDp(Dl)]|,
and the radial position error |d(xl . rh)| -- the quantities a galaxy field sees.
    LH_NP=64 LH_PGD=off LH_NCH=1 LH_NDEV=1 LH_TRACER=heft CH_GHOST=8 LH_LR=lptbc LH_OBSZ=-2 python lc_cross_accuracy.py -> results/lc_cross_accuracy.json"""
import json
import os
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
C, B = int(os.environ.get("BENCH_C", 128)), int(os.environ.get("BENCH_B", 24))
NCS = [int(v) for v in os.environ.get("NC_LIST", "8,12,16").split(",")]
CAP = {}
_o = LH.make_lc_chunk


def _w(*a, **k):
    LC = _o(*a, **k); CAP["mk"] = (a, k); CAP["LC"] = LC; f = LC["fwd"]

    def fwd(*args):
        CAP.setdefault("args", args); return f(*args)
    LC["fwd"] = fwd
    return LC


LH.make_lc_chunk = _w
Mdl = LH.build(C, B)
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
jax.block_until_ready(Mdl["forward"](eps)[0])
LC, args = CAP["LC"], CAP["args"]
T = CAP["mk"][0][5]
one = lambda a: a[0] if hasattr(a, "shape") and a.ndim and a.shape[0] == LH.NDEV else a
p1, p2, dL, FL = (one(a) for a in args[:4])
obs = onp.asarray(one(args[6]), onp.float64)
q, own = LH.lattice_q_own(LC["L"], B, C, onp.asarray(p1).reshape(-1)[0])
R = LC["CH"]["raw"]
NF = LH.NP
x_f, pi_f, st, Bk = jax.jit(lambda p1, p2, FL, q, obs: LC["raw"]["dynamics_lc"](p1, p2, FL, q, obs))(p1, p2, FL, q, jnp.asarray(obs, LH.DT))
xl_ref, pl_ref, Dl_ref = (onp.asarray(v, onp.float64) for v in st[:3])
found_ref = onp.asarray(st[5])
# replay the fine steps, keeping every boundary state (the same step function and inputs; checked against dynamics_lc's final state)
(p1i, p1g), (p2i, p2g) = R["psi_split"](p1), R["psi_split"](p2)
acc = jax.jit(LC["raw"]["convf"]["accel"])
x, pi = jax.jit(LC["raw"]["growth_is"])(q, p1i, p2i)
CONSTS = onp.asarray(R["consts"])
states = [(onp.asarray(x, onp.float64), onp.asarray(pi, onp.float64))]
gp = jax.jit(R["ghost_pos"])
for k in range(NF):
    c = CONSTS[k]
    x_mid = x + c[0] * pi
    pi = c[2] * pi + c[3] * acc(x_mid, gp(p1g, p2g, k), Bk[k])
    x = x_mid + c[1] * pi
    states.append((onp.asarray(x, onp.float64), onp.asarray(pi, onp.float64)))
rep = float(onp.abs(states[-1][0] - onp.asarray(x_f)).max())
print(f"[cross] replay vs dynamics_lc final positions: max |dx| {rep:.2e} Mpc/h", flush=True)
allD = onp.asarray(LC["CH"]["raw"].get("all_D", None) if False else None) if False else None
D = onp.asarray(CAP["mk"][0][3]["all_D"], onp.float64)[:NF + 1]
Dt, rt, aDpt = (onp.asarray(T[k_], onp.float64) for k_ in ("D", "r", "aDp"))
core = (onp.asarray(own) > 0) & found_ref


def weights(kind, t, dD):
    one_, z = onp.ones_like(t), onp.zeros_like(t)
    if kind == "linear":
        return (1 - t, z, t, z), (z, 1 - t, z, t)
    if kind == "dkd":
        a = t <= 0.5
        return ((onp.where(a, 1.0, 0.0), onp.where(a, t * dD, 0.0), onp.where(a, 0.0, 1.0), onp.where(a, 0.0, -(1 - t) * dD)),
                (z, onp.where(a, 1.0, 0.0), z, onp.where(a, 0.0, 1.0)))
    t2, t3 = t * t, t ** 3
    h = (2 * t3 - 3 * t2 + 1, (t3 - 2 * t2 + t) * dD, -2 * t3 + 3 * t2, (t3 - t2) * dD)
    h1 = ((6 * t2 - 6 * t) / dD, 3 * t2 - 4 * t + 1, (-6 * t2 + 6 * t) / dD, 3 * t2 - 2 * t)
    return h, h1


comb = lambda W, e: sum(W[j][:, None] * e[j] for j in range(4))
rec = dict(C=C, NF=NF, observer=obs.tolist(), replay_max_dx=rep, n_core=int(core.sum()), rules={})
rh_ref = (xl_ref - obs) / onp.linalg.norm(xl_ref - obs, axis=1, keepdims=True)
s_ref = (pl_ref * rh_ref).sum(1) * onp.interp(Dl_ref, Dt, aDpt)
for NC in NCS:
    if NF % NC:
        continue
    st_ = NF // NC
    Dc = D[::st_]
    for kind in ("linear", "dkd", "hermite"):
        xl = onp.zeros_like(xl_ref); pl = onp.zeros_like(pl_ref); Dl = onp.zeros(len(xl)); fnd = onp.zeros(len(xl), bool)
        for j in range(NC):
            (x0, p0), (x1, p1_) = states[j * st_], states[(j + 1) * st_]
            dD = Dc[j + 1] - Dc[j]
            f1 = onp.linalg.norm(x1 - obs, axis=1) - onp.interp(Dc[j + 1], Dt, rt)
            cr = (~fnd) & (f1 >= 0)
            if not cr.any():
                continue
            e = (x0[cr], p0[cr], x1[cr], p1_[cr])
            lo, hi = onp.zeros(cr.sum()), onp.ones(cr.sum())
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                fm = onp.linalg.norm(comb(weights(kind, mid, dD)[0], e) - obs, axis=1) - onp.interp(Dc[j] + dD * mid, Dt, rt)
                neg = fm < 0
                lo, hi = onp.where(neg, mid, lo), onp.where(neg, hi, mid)
            t = 0.5 * (lo + hi)
            Wx, Wp = weights(kind, t, dD)
            xl[cr], pl[cr], Dl[cr], fnd[cr] = comb(Wx, e), comb(Wp, e), Dc[j] + dD * t, True
        m = core & fnd
        dx = onp.linalg.norm(xl[m] - xl_ref[m], axis=1)
        rh = rh_ref[m]
        drad = ((xl[m] - xl_ref[m]) * rh).sum(1)
        s = (pl[m] * rh).sum(1) * onp.interp(Dl[m], Dt, aDpt)
        ds = s - s_ref[m]
        stat = lambda v: dict(rms=float(onp.sqrt((v ** 2).mean())), p99=float(onp.percentile(abs(v), 99)), max=float(abs(v).max()))
        r_ = dict(pos=stat(dx), radial=stat(drad), rsd_shift=stat(ds), rsd_shift_rms_ref=float(onp.sqrt((s_ref[m] ** 2).mean())))
        rec["rules"][f"{NC}_{kind}"] = r_
        print(f"[cross] {NC:2d} steps, {kind:7s}: |dxl| rms {r_['pos']['rms']:.3f} p99 {r_['pos']['p99']:.3f} max {r_['pos']['max']:.2f}; "
              f"radial rms {r_['radial']['rms']:.3f}; RSD shift err rms {r_['rsd_shift']['rms']:.3f} p99 {r_['rsd_shift']['p99']:.3f} "
              f"(RSD shift rms {r_['rsd_shift_rms_ref']:.2f}) Mpc/h", flush=True)
(REPO / "results" / "lc_cross_accuracy.json").write_text(json.dumps(rec, indent=1))
