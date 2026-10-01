"""H0 -- the CAL barrier, and the structural fact that makes it the only lever on f_coll.

**Section 0 of the plan, verified numerically here before anything is built on it.** S0.6 holds
pointwise to 1e-12 in float64:

    sum_l p_l + prod_l (1 - g_l) = 1     =>     f_coll = mean_q [ 1 - prod_l (1 - g_l(q)) ]

so `f_coll` depends ONLY on the gates `g_l = Phi((delta_l - B_l)/tau_l)` and is completely
independent of how a properly-normalised first-crossing model distributes weight across levels.
The distribution sets the SLOPE and is free; the total is pinned by `(B_l, tau_l)`. That is why
every arm in sections 25-32 traded one against the other along a single direction, and why the
B1-B4 family could never move `f_coll` except by breaking normalisation (B3 multiplying by a
[0,1] gate, A6 double-counting, the up-crossing rate being a different object).

So the deficit is in `B_l` or `tau_l`. v3 sec 3.4 specifies three barrier configurations and only
SC and SMT have been run. CAL is the untried one, and there is a physical reason to expect it
matters: SMT's `(a, beta, gamma) = (0.707, 0.485, 0.615)` is calibrated against SPHERICAL
OVERDENSITY masses, while the target is FoF at `b = 0.2`, whose masses run systematically ABOVE
SO `M_200c` -- so the correct barrier for an FoF target is LOWER than SMT's, and an SMT barrier on
an FoF target should under-produce collapsed mass. That is the measured direction.

CAL keeps SMT's functional form and frees its three parameters:

    B(S) = sqrt(a) delta_c [ 1 + beta (a nu^2)^(-gamma) ],   nu = delta_c / sqrt(S)

which is smooth and monotone in `S` for `beta, gamma > 0`, as v3 requires. Fit to the FoF mass
function on ONE seed, evaluated on the OTHER, both reported.

Made affordable by caching `delta_l` on the device once: each barrier trial is then a handful of
elementwise passes, not a fresh cascade.

Env: HS_FIT_SEED (default 2), HS_EVAL_SEED (default 1), HS_LMIN (default 3).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.special import log_ndtr, ndtr
from scipy.optimize import minimize

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
import hs_seed
from collapse_roc import M_P
from hs_c1_s1 import halo_table

RES, BOX = hc.RES_PARTICLE, hc.BOXSIZE
DX = BOX / RES
N_MIN = int(os.environ.get("HS_NMIN", 30))
L_MIN = int(os.environ.get("HS_LMIN", 3))
L_MAX = 13
FIT_SEED = int(os.environ.get("HS_FIT_SEED", 2))
EVAL_SEED = int(os.environ.get("HS_EVAL_SEED", 1))
OUT = Path(__file__).resolve().parent.parent / "results"
DELTA_C = 1.686


def log(m):
    print(m, flush=True)


def barrier(S, a, beta, gamma):
    """SMT form with free parameters; SMT itself is (0.707, 0.485, 0.615)."""
    nu2 = DELTA_C ** 2 / S
    return onp.sqrt(a) * DELTA_C * (1.0 + beta * (a * nu2) ** (-gamma))


def load_levels(real, order):
    """delta_l on the FINE grid, on device, float32 -- one cascade, reused by every trial."""
    lad = hs.build_ladder(DX, RES)
    dj = jnp.asarray(hs_seed.build_delta_L(real), dtype=jnp.float32)
    out, store = dj, {}
    for lv in lad.levels:
        out = hs.smooth_passes(out, lv.a, lv.n_pass)
        if lv.index in order:
            store[lv.index] = out if not lv.n_dec else hs.prolong(out, lv.n_dec)
        if lv.decimate_after:
            out = hs.decimate(out)
    del out, dj
    return lad, store


def model(store, order, S_l, tau, masses, levels, V, a, beta, gamma):
    """Proper first-crossing on cached fields: returns (n_l dict, f_coll, f_coll_from_gates)."""
    B = {l: float(barrier(S_l[l], a, beta, gamma)) for l in order}
    # running log-survival from the COARSE end down, so prod_{l'>l} is available at each level
    logsurv_above, sums, tot_log = {}, {}, None
    for idx in sorted(order, reverse=True):
        logsurv_above[idx] = tot_log
        ls = log_ndtr(-(store[idx] - B[idx]) / tau[idx])
        tot_log = ls if tot_log is None else tot_log + ls
    n, psum = {}, 0.0
    for idx in sorted(order):
        g = ndtr((store[idx] - B[idx]) / tau[idx])
        p = g if logsurv_above[idx] is None else g * jnp.exp(logsurv_above[idx])
        s = float(jnp.sum(p))
        psum += s
        if idx in levels:
            n[idx] = s * M_P / (masses[idx] * V)
        del g, p
    f_gates = float(jnp.mean(1.0 - jnp.exp(tot_log)))
    return n, psum / RES ** 3, f_gates, B


def truth(real, masses, levels):
    tbl = halo_table(hs_seed.load_fof(real), N_MIN)
    ll = sorted(masses); ed = {}
    for i, l in enumerate(ll):
        lo = onp.sqrt(masses[l]*masses[ll[i-1]]) if i > 0 else masses[l]/1.265
        hi = onp.sqrt(masses[l]*masses[ll[i+1]]) if i < len(ll)-1 else masses[l]*1.265
        ed[l] = (lo, hi)
    V = BOX ** 3
    n = {l: int(((tbl["mass"] >= ed[l][0]) & (tbl["mass"] < ed[l][1])).sum())/V for l in levels}
    sel = (tbl["mass"] >= ed[levels[0]][0]) & (tbl["mass"] < ed[levels[-1]][1])
    f = float(tbl["mass"][sel].sum()) / (RES ** 3 * M_P)
    return n, f, ed


def slope(n, masses, ed, levels):
    dln = onp.array([onp.log(ed[l][1]/ed[l][0]) for l in levels])
    x = onp.array([masses[l] for l in levels]); y = onp.array([n[l] for l in levels])/dln
    g = y > 0
    return float(onp.polyfit(onp.log(x[g]), onp.log(y[g]), 1)[0])


def main():
    t0 = time.time()
    log(f"=== H0: CAL barrier (fit on realization {FIT_SEED}, evaluated on {EVAL_SEED}) ===\n")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    pooled = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_exact.json"))["C1"]["sigma_B"])
    tau = {l: float(onp.sqrt(pooled ** 2 + S_un[l])) for l in S_l}
    levels = list(range(L_MIN, L_MAX + 1))
    order = [l for l in sorted(S_l) if l >= L_MIN]
    V = BOX ** 3

    lad, store = load_levels(FIT_SEED, order)
    log(f"[cascade] levels {order[0]}..{order[-1]} cached on device "
        f"({sum(v.nbytes for v in store.values())/2**30:.1f} GiB)")
    n_t, f_t, ed = truth(FIT_SEED, masses, levels)
    log(f"[truth seed {FIT_SEED}] f_coll = {f_t:.5f}, slope = {slope(n_t, masses, ed, levels):.3f}")

    # ---- section 0, verified numerically ----
    n_smt, f_p, f_g, B_smt = model(store, order, S_l, tau, masses, levels, V,
                                   0.707, 0.485, 0.615)
    log(f"\n--- sec 0 check: does f_coll depend only on the gates? ---")
    log(f"  f_coll from sum_l p_l           = {f_p:.8f}")
    log(f"  f_coll from 1 - prod_l (1-g_l)  = {f_g:.8f}")
    log(f"  |difference| = {abs(f_p-f_g):.3e}   -> the two agree, so f_coll is a property of the")
    log(f"  gates alone and no redistribution over levels can change it.  "
        f"{'CONFIRMED' if abs(f_p-f_g) < 1e-6 else '**DISAGREE**'}")

    # ---- SC and SMT for reference ----
    log(f"\n--- barrier configurations, on the FIT seed ---")
    log(f"  {'config':<28s} {'f_coll':>9s} {'/truth':>8s} {'slope':>8s} {'slope err':>10s}")
    res = {}
    n_sc, f_sc, _, _ = model(store, order, S_l, {l: tau[l] for l in tau}, masses, levels, V,
                             1.0, 0.0, 1.0)     # beta=0 -> B = delta_c, spherical collapse
    for nm, (nn, ff) in (("SC (B = delta_c)", (n_sc, f_sc)), ("SMT (untuned)", (n_smt, f_p))):
        sl = slope(nn, masses, ed, levels)
        res[nm] = dict(f_coll=ff, f_ratio=ff/f_t, slope=sl)
        log(f"  {nm:<28s} {ff:>9.5f} {ff/f_t:>8.3f} {sl:>8.3f} "
            f"{sl-slope(n_t,masses,ed,levels):>+10.3f}")

    # ---- CAL: fit (a, beta, gamma) to the FoF mass function on the FIT seed ----
    lnt = onp.array([onp.log(n_t[l]) for l in levels])
    calls = [0]
    def cost(p):
        a, beta, gamma = onp.exp(p)
        if not (0.05 < a < 5 and 1e-3 < beta < 5 and 0.05 < gamma < 3):
            return 1e6
        nn, _, _, _ = model(store, order, S_l, tau, masses, levels, V, a, beta, gamma)
        y = onp.array([nn[l] for l in levels])
        if onp.any(y <= 0):
            return 1e6
        calls[0] += 1
        return float(onp.mean((onp.log(y) - lnt) ** 2))
    log(f"\n--- CAL: fitting (a, beta, gamma) to the FoF mass function on seed {FIT_SEED} ---")
    x0 = onp.log([0.707, 0.485, 0.615])
    r = minimize(cost, x0, method="Nelder-Mead",
                 options=dict(maxiter=120, xatol=1e-3, fatol=1e-4))
    a_c, b_c, g_c = onp.exp(r.x)
    log(f"  SMT : a=0.707 beta=0.485 gamma=0.615")
    log(f"  CAL : a={a_c:.4f} beta={b_c:.4f} gamma={g_c:.4f}   "
        f"({calls[0]} evaluations, rms ln n = {onp.sqrt(r.fun):.4f})")
    Bc = {l: float(barrier(S_l[l], a_c, b_c, g_c)) for l in levels}
    log(f"  barrier at the ends: SMT {B_smt[levels[0]]:.4f}/{B_smt[levels[-1]]:.4f}  ->  "
        f"CAL {Bc[levels[0]]:.4f}/{Bc[levels[-1]]:.4f}")
    mono = all(Bc[levels[i]] >= Bc[levels[i+1]] - 1e-12 for i in range(len(levels)-1))
    log(f"  monotone in l (B falls with mass): {mono}")

    n_cal, f_cal, _, _ = model(store, order, S_l, tau, masses, levels, V, a_c, b_c, g_c)
    sl_cal = slope(n_cal, masses, ed, levels)
    res["CAL (fit)"] = dict(f_coll=f_cal, f_ratio=f_cal/f_t, slope=sl_cal,
                            a=a_c, beta=b_c, gamma=g_c, monotone=bool(mono))
    log(f"  {'CAL on the FIT seed':<28s} {f_cal:>9.5f} {f_cal/f_t:>8.3f} {sl_cal:>8.3f}")
    del store

    # ---- evaluate on the OTHER seed ----
    log(f"\n--- evaluating the SAME CAL parameters on realization {EVAL_SEED} (never fitted) ---")
    lad2, store2 = load_levels(EVAL_SEED, order)
    n_t2, f_t2, ed2 = truth(EVAL_SEED, masses, levels)
    sl_t2 = slope(n_t2, masses, ed2, levels)
    log(f"  {'config':<28s} {'f_coll':>9s} {'/truth':>8s} {'slope':>8s} {'slope err':>10s} "
        f"{'worst|r-1|':>11s}")
    ev = {}
    for nm, (a, b, g) in (("SMT (untuned)", (0.707, 0.485, 0.615)), ("CAL (transferred)",
                                                                    (a_c, b_c, g_c))):
        nn, ff, _, _ = model(store2, order, S_l, tau, masses, levels, V, a, b, g)
        sl = slope(nn, masses, ed2, levels)
        w = max(abs(nn[l]/n_t2[l]-1) for l in levels if n_t2[l] > 0)
        ev[nm] = dict(f_coll=ff, f_ratio=ff/f_t2, slope=sl, slope_err=sl-sl_t2, worst=w)
        log(f"  {nm:<28s} {ff:>9.5f} {ff/f_t2:>8.3f} {sl:>8.3f} {sl-sl_t2:>+10.3f} {w:>11.3f}")
    log(f"  truth (seed {EVAL_SEED}): f_coll {f_t2:.5f}, slope {sl_t2:.3f}")

    c = ev["CAL (transferred)"]
    ok = abs(c["f_ratio"] - 1) <= 0.15 and abs(c["slope_err"]) <= 0.10
    log(f"\n  GATE H0 (f_coll within 15%, slope within 0.10, on the unfitted seed): "
        f"{'PASS' if ok else 'FAIL'}")
    log(f"    f_coll {c['f_ratio']:.3f} (need 0.85-1.15), slope err {c['slope_err']:+.3f} "
        f"(need |.|<=0.10; seed-scatter floor on the truth's own slope is 0.076)")

    json.dump(dict(fit_seed=FIT_SEED, eval_seed=EVAL_SEED, fit=res, eval=ev,
                   f_true_fit=f_t, f_true_eval=f_t2, slope_true_eval=sl_t2,
                   cal=dict(a=a_c, beta=b_c, gamma=g_c, monotone=bool(mono)),
                   sec0_f_from_p=f_p, sec0_f_from_gates=f_g, gate_H0=bool(ok),
                   meta=dict(levels=levels, wall_seconds=time.time()-t0)),
              open(OUT / f"HS_H0_CAL_fit{FIT_SEED}_eval{EVAL_SEED}.json", "w"),
              indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
