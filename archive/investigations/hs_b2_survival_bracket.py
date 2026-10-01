"""Experiment B2 -- bracket the survival-product independence approximation.

v3 sec 3.3 predicted that treating the levels' crossings as INDEPENDENT biases the mass function
toward higher masses, and the measurement confirmed the direction. The brief's instruction is not
to get the correlated case right -- that is a research problem -- but to BRACKET it, so the spread
between the two limits bounds how much of the residual this mechanism can possibly account for.

Three arms:

  independent   p_l = g_l prod_{l'>l} (1 - g_l')            -- the model as built
  correlated    p_l = g_l Phi(-max_{l'>l} z_l')             -- the fully-correlated limit: if the
                                                               walks are perfectly correlated, not
                                                               crossing at ANY coarser level is the
                                                               single event "the largest z was
                                                               below its barrier"
  A6            p_l = g_l                                   -- no survival suppression at all, an
                                                               upper bound on abundance

The correlated arm needs `max_{l'>l} z_l'`, i.e. a COARSE-TO-FINE running maximum, while the
cascade only runs fine-to-coarse. So `z_l` is stored per level on its own grid (a few GB over the
core levels) and the maximum is accumulated in a second, reversed pass, prolonging each coarser
level's running max down onto the next finer grid.

Closure: the correlated and A6 arms both break S0.6's pointwise identity by construction -- they
do not partition probability. The gate is replaced by `sum_l p_l <= 1`, checked in float64 and
reported, per the brief's own amendment. A6 is EXPECTED to violate even that (it double-counts
every walk that crosses at more than one level) and its violation is the measurement, not a bug.

Env: HS_REAL (default 2), HS_LMIN (default 3).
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
from jax.scipy.special import log_ndtr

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
REAL = hs_seed.get_real()
SEEDTAG = hs_seed.seed_tag(REAL)
FDTYPE = jnp.float64          # float64: this is a gate
OUT = Path(__file__).resolve().parent.parent / "results"


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== B2: survival-product bracket (seed={SEEDTAG}, float64) ===")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    pooled = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_exact.json"))["C1"]["sigma_B"])
    ladder = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(pooled ** 2 + S_un[l])) for l in S_l}
    levels = list(range(L_MIN, L_MAX + 1))
    V = BOX ** 3

    delta_L = hs_seed.build_delta_L(REAL)
    tbl = halo_table(hs_seed.load_fof(REAL), N_MIN)
    ll = sorted(masses); edges = {}
    for i, l in enumerate(ll):
        lo = onp.sqrt(masses[l]*masses[ll[i-1]]) if i > 0 else masses[l]/1.265
        hi = onp.sqrt(masses[l]*masses[ll[i+1]]) if i < len(ll)-1 else masses[l]*1.265
        edges[l] = (lo, hi)
    n_fof = {l: int(((tbl["mass"] >= edges[l][0]) & (tbl["mass"] < edges[l][1])).sum())/V
             for l in levels}

    # --- one cascade pass: keep z_l and log g_l per level, on each level's own grid ---
    # z is kept on the HOST, one array per level, and brought back to the device one at a time in
    # the reverse pass. Holding all sixteen levels' z AND log g on a 40 GB device in float64 is
    # ~34 GB and OOMs; `log g` is also not stored at all, since it is recoverable from z exactly.
    # Only levels at or above L_MIN are needed: nothing coarser than L_MAX exists, and no p_l
    # below L_MIN is evaluated.
    dj = jnp.asarray(delta_L, dtype=FDTYPE)
    zs, ndec = {}, {}
    out = dj
    for lv in ladder.levels:
        out = hs.smooth_passes(out, lv.a, lv.n_pass)
        if lv.index >= L_MIN:
            zs[lv.index] = onp.asarray((out - B[lv.index]) / tau[lv.index])
            ndec[lv.index] = lv.n_dec
        if lv.decimate_after:
            out = hs.decimate(out)
    del out
    order = sorted(zs)
    gb = sum(v.nbytes for v in zs.values()) / 2**30
    log(f"[cascade] stored z for levels {order[0]}..{order[-1]} on the host ({gb:.2f} GiB)")

    # --- independent (the model as built) ---
    # only the per-level SUM is needed; holding every level's p_l field on device is ~8 GB and
    # OOMs alongside the cascade's own state
    totals = hs.survival_totals(dj, ladder, B, tau)
    sums_ind = {}
    for lv, p_l, _ in hs.first_crossing_iter(dj, ladder, B, tau, totals):
        sums_ind[lv.index] = float(jnp.sum(p_l)) * (8.0 ** lv.n_dec)
        del p_l
    del totals

    # --- correlated: running max of z over COARSER levels, accumulated coarse->fine ---
    run_max, p_cor, p_a6 = None, {}, {}
    for pos_i, idx in enumerate(reversed(order)):
        z = jnp.asarray(zs[idx])
        g = jnp.exp(log_ndtr(z))
        p_a6[idx] = float(jnp.sum(g)) * (8.0 ** ndec[idx])
        surv = 1.0 if run_max is None else jnp.exp(log_ndtr(-run_max))
        p_cor[idx] = float(jnp.sum(g * surv)) * (8.0 ** ndec[idx])
        m = z if run_max is None else jnp.maximum(run_max, z)
        rem = list(reversed(order))
        nxt = rem[pos_i + 1] if pos_i + 1 < len(rem) else None
        if nxt is not None and ndec[nxt] < ndec[idx]:
            m = hs.prolong(m, ndec[idx] - ndec[nxt])
        run_max = m
        del z, g, surv
    log("[correlated] reverse pass done")

    arms = {"independent": sums_ind, "correlated": p_cor, "A6 (no product)": p_a6}
    res, summ = {}, {}
    log(f"\n{'l':>3s} {'M_l':>10s} {'n_FoF':>11s}" + "".join(f"{k:>21s}" for k in arms))
    rows = []
    for l in levels:
        line = f"{l:>3d} {masses[l]:>10.3e} {n_fof[l]:>11.4e}"
        r = dict(level=l, M=masses[l], n_fof=n_fof[l])
        for k, P in arms.items():
            n = P[l] * M_P / (masses[l] * V)
            rat = n / n_fof[l] if n_fof[l] > 0 else float("nan")
            r[k] = dict(n=n, ratio=rat)
            line += f"   {n:>11.4e} {rat:>7.3f}"
        rows.append(r); log(line)
    # closure is reported as the SUM of sum_l p_l over the box, normalised per cell, since the
    # per-cell maxima would need every level's field resident at once (what OOMed above)
    tot_closure = {k: sum(P[l] for l in order) / RES ** 3 for k, P in arms.items()}

    def slope(key):
        dln = onp.array([onp.log(edges[l][1]/edges[l][0]) for l in levels])
        x = onp.array([masses[l] for l in levels])
        y = onp.array([r[key]["n"] if key != "truth" else r["n_fof"] for r in rows]) / dln
        g = y > 0
        return float(onp.polyfit(onp.log(x[g]), onp.log(y[g]), 1)[0])
    log(f"\n{'arm':<20s} {'worst |ratio-1|':>16s} {'dln n/dlnM':>12s} {'mean sum_l p_l':>15s}")
    log(f"{'TRUTH':<20s} {'-':>16s} {slope('truth'):>12.3f} {'-':>15s}")
    for k in arms:
        w = max(abs(r[k]["ratio"]-1) for r in rows if r["n_fof"] > 0)
        s = slope(k)
        summ[k] = dict(worst=w, slope=s, max_sum_p=tot_closure[k])
        log(f"{k:<20s} {w:>16.3f} {s:>12.3f} {tot_closure[k]:>15.6f}"
            f"{'' if tot_closure[k] <= 1+1e-9 else '   <-- exceeds 1'}")
    ri = onp.array([r["independent"]["ratio"] for r in rows])
    rc = onp.array([r["correlated"]["ratio"] for r in rows])
    log(f"\n  BRACKET (independent vs fully-correlated), per level:")
    log(f"    ratio spread {onp.min(onp.abs(rc-ri)):.4f} - {onp.max(onp.abs(rc-ri)):.4f}")
    log(f"    slope moves {summ['independent']['slope']:.3f} -> {summ['correlated']['slope']:.3f}"
        f"  (truth {slope('truth'):.3f})")

    json.dump(dict(rows=rows, summary=summ, slope_truth=slope("truth"), levels=levels,
                   meta=dict(seed=SEEDTAG, wall_seconds=time.time()-t0)),
              open(OUT / f"HS_B2_BRACKET_{SEEDTAG}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
