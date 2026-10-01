"""Experiment B3 -- the peak constraint in the PROBABILITY, not just the deposit.

Hahn & Paranjape (2014) is the reference: a correlated-steps excursion set WITHOUT a peak
constraint fails to reproduce the mass function, and adding one gives the right number of haloes
while underpredicting the mass. Our Hessian weight currently multiplies the DEPOSIT weight, so the
abundance prediction never sees it (sections 16.1 and 18 both say so). This moves it into `p_l`.

**One structural point that collapses the brief's three arms to two, and it is worth stating
rather than quietly running a redundant arm.** The mass function reads `n_l ~ sum_q p_l`. Putting
the peak weight in the DEPOSIT changes which operator field each level paints, and changes
nothing about `sum_q p_l`. So for the mass function specifically, "in the deposit" and "in
neither" are the SAME number, and "in both" equals "in the probability". Three arms, two distinct
abundances. The deposit placement is not irrelevant -- it is what S2 measures -- it is simply not
a degree of freedom for THIS gate, and running it as a separate arm would report a difference of
exactly zero as though it were a result.

So the grid actually run is 2 x 2: `{pooled sigma_B, per-level sigma_B(l)} x {peak in p, not}`,
which also gives B1 x B3 jointly without fitting anything.

Closure: with the weight in `p_l`, `sum_l p_l + prod_l (1 - g_l) = 1` no longer holds pointwise,
because `w_peak <= 1` removes probability rather than moving it. S0.6 is therefore replaced here
by the inequality `sum_l p_l <= 1`, checked and reported, per the brief's own amendment.

Env: HS_REAL (default 2), HS_NMIN, HS_LMIN.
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

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
import hs_seed
from collapse_roc import M_P
from hs_c1_s1 import halo_table

RES, BOX = hc.RES_PARTICLE, hc.BOXSIZE
DX = BOX / RES
N_MIN = int(os.environ.get("HS_NMIN", 30))
L_MIN = int(os.environ.get("HS_LMIN", 2))
L_MAX = 13
REAL = hs_seed.get_real()
SEEDTAG = hs_seed.seed_tag(REAL)
FDTYPE = jnp.float32
OUT = Path(__file__).resolve().parent.parent / "results"


def log(m):
    print(m, flush=True)


def run(delta_L, ladder, B, tau, levels, masses, V, peak_in_p):
    dl = jnp.asarray(delta_L, dtype=FDTYPE)
    totals = hs.survival_totals(dl, ladder, B, tau)
    n, psum_grid = {}, None
    for lv, p_l, d_l in hs.first_crossing_iter(dl, ladder, B, tau, totals):
        if peak_in_p:
            p_l = p_l * hs.peak_weight(d_l, ladder.dx_at(lv.n_dec), mode="hessian")
        if lv.index in levels:
            n[lv.index] = float(jnp.sum(p_l)) * (8.0 ** lv.n_dec) * M_P / (masses[lv.index] * V)
        # closure accumulator on the FINE grid (prolong decimated levels)
        pf = p_l if not lv.n_dec else hs.prolong(p_l, lv.n_dec) / (8.0 ** lv.n_dec)
        psum_grid = pf if psum_grid is None else psum_grid + pf
    return n, float(jnp.max(psum_grid))


def main():
    t0 = time.time()
    log(f"=== B3 x B1 grid: peak-in-probability x per-level sigma_B (seed={SEEDTAG}) ===")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    pooled = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_exact.json"))["C1"]["sigma_B"])
    b1 = json.load(open(OUT / f"HS_B1_PERLEVEL_SIGMA_{SEEDTAG}.json"))
    sig_l = {int(k): float(v) for k, v in b1["sigma_of_l"].items()}
    ladder = hs.build_ladder(DX, RES)
    Bsmt = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    levels = list(range(L_MIN, L_MAX + 1))
    V = BOX ** 3
    tau_pool = {l: float(onp.sqrt(pooled ** 2 + S_un[l])) for l in S_l}
    tau_perl = {l: float(onp.sqrt(sig_l[l] ** 2 + S_un[l])) for l in S_l}

    delta_L = hs_seed.build_delta_L(REAL)
    tbl = halo_table(hs_seed.load_fof(REAL), N_MIN)
    ll = sorted(masses); edges = {}
    for i, l in enumerate(ll):
        lo = onp.sqrt(masses[l] * masses[ll[i-1]]) if i > 0 else masses[l] / 1.265
        hi = onp.sqrt(masses[l] * masses[ll[i+1]]) if i < len(ll)-1 else masses[l] * 1.265
        edges[l] = (lo, hi)
    n_fof = {l: int(((tbl["mass"] >= edges[l][0]) & (tbl["mass"] < edges[l][1])).sum()) / V
             for l in levels}

    arms = {}
    for tname, tv in (("pooled", tau_pool), ("per-level", tau_perl)):
        for pk in (False, True):
            key = f"{tname}, peak {'in p' if pk else 'off'}"
            t = time.time()
            n, pmax = run(delta_L, ladder, Bsmt, tv, levels, masses, V, pk)
            arms[key] = dict(n=n, p_max=pmax)
            log(f"  [{key}]  max sum_l p_l = {pmax:.6f}  "
                f"({'OK, <= 1' if pmax <= 1.0 + 1e-9 else '**EXCEEDS 1**'})  {time.time()-t:.0f}s")

    log(f"\n{'l':>3s} {'M_l':>10s} {'n_FoF':>11s}" + "".join(f"{k:>22s}" for k in arms))
    rows = []
    for l in levels:
        r = dict(level=l, M=masses[l], n_fof=n_fof[l])
        line = f"{l:>3d} {masses[l]:>10.3e} {n_fof[l]:>11.4e}"
        for k, a in arms.items():
            rat = a["n"][l] / n_fof[l] if n_fof[l] > 0 else float("nan")
            r[k] = dict(n=a["n"][l], ratio=rat)
            line += f"   {a['n'][l]:>10.3e} {rat:>7.3f}"
        rows.append(r); log(line)

    def slope(y):
        dln = onp.array([onp.log(edges[l][1]/edges[l][0]) for l in levels])
        x = onp.array([masses[l] for l in levels]); yy = onp.asarray(y)/dln
        g = yy > 0
        return float(onp.polyfit(onp.log(x[g]), onp.log(yy[g]), 1)[0])
    sl_t = slope([n_fof[l] for l in levels])
    log(f"\n{'arm':<24s} {'worst |ratio-1|':>16s} {'dln n/dlnM':>12s}  gate B (<=0.10)")
    log(f"{'TRUTH':<24s} {'-':>16s} {sl_t:>12.3f}")
    summ = {}
    for k, a in arms.items():
        w = max(abs(a["n"][l]/n_fof[l] - 1) for l in levels if n_fof[l] > 0)
        s = slope([a["n"][l] for l in levels])
        summ[k] = dict(worst=w, slope=s, p_max=a["p_max"])
        log(f"{k:<24s} {w:>16.3f} {s:>12.3f}  {'PASS' if w <= 0.10 else 'FAIL'}")

    json.dump(dict(rows=rows, summary=summ, slope_truth=sl_t, levels=levels,
                   meta=dict(seed=SEEDTAG, n_min=N_MIN, wall_seconds=time.time()-t0)),
              open(OUT / f"HS_B3_PEAK_IN_P_{SEEDTAG}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
