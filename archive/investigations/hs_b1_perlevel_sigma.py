"""Experiment B1 -- per-level barrier scatter instead of one pooled number.

C1 measures `sigma_B` by pooling the variance of `delta_l*` at FoF halo centres over three coarse
mass bins and hands the model ONE number. `tau_l^2 = sigma_B^2 + S_unres,l`, so at coarse levels
`S_unres -> 0` and `tau_l -> sigma_B`: whatever is wrong with the pooled value acts directly and
undiluted on the massive end, which is where the mass function is worst.

This re-measures the SAME quantity per level -- each FoF halo assigned to the level whose measured
mass label is nearest its own, then the mean and scatter of `delta_l*` taken within each level --
and recomputes the mass function with `sigma_B(l)` in place of the pooled constant. It is a
measurement, not a fit: nothing here sees the mass function it is going to be judged on.

Two things are reported that the brief's registered mechanism turns on, and the answer decides
how the result should be read:

  * `sigma_B(l)` in ABSOLUTE units, against `sigma_B(l)/sqrt(S_l)`. The registered mechanism is
    that the second is roughly constant, which would make the pooled ABSOLUTE choice the defect.
    Whichever of the two is flatter is the one the data says is the natural variable.
  * the measured barrier MEAN per level. B1 does not change it -- the brief assigns "where
    crossings happen" to the barrier and "how many" to `tau_l`, and they are to be tested one at
    a time -- but it is free to measure here and it says whether B (a later arm) has anything to
    find.

`CORE_LEVELS` is extended to `2..13` per section 23: levels 2 and 3 are ordinary undecimated
levels whose measured labels are `1.35e13` and `2.26e13`, so they reach the mass range the
brief asks for without any sub-grid level. They are "marginal" in S0.3 terms and that cost is
recorded in section 23, not hidden here.

Env: HS_REAL (default 2), HS_NMIN (default 30), HS_LMIN (lowest level, default 2).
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
from hs_c1_s1 import halo_table, periodic_mean

RES = hc.RES_PARTICLE
BOX = hc.BOXSIZE
DX = BOX / RES
N_MIN = int(os.environ.get("HS_NMIN", 30))
L_MIN = int(os.environ.get("HS_LMIN", 2))
L_MAX = 13
REAL = hs_seed.get_real()
SEEDTAG = hs_seed.seed_tag(REAL)
FDTYPE = jnp.float32
MIN_HALO_PER_LEVEL = 40
OUT = Path(__file__).resolve().parent.parent / "results"


def log(m):
    print(m, flush=True)


def mass_function(delta_L, ladder, B, tau, levels, masses, edges, V):
    """n_l = sum_q p_l m_p / (M_l V), for whatever (B, tau) is handed in."""
    dl = jnp.asarray(delta_L, dtype=FDTYPE)
    totals = hs.survival_totals(dl, ladder, B, tau)
    out = {}
    for lv, p_l, _ in hs.first_crossing_iter(dl, ladder, B, tau, totals):
        if lv.index not in levels:
            continue
        out[lv.index] = float(jnp.sum(p_l)) * (8.0 ** lv.n_dec) * M_P / (masses[lv.index] * V)
    return out


def main():
    t0 = time.time()
    log(f"=== B1: per-level sigma_B (seed={SEEDTAG}, levels {L_MIN}..{L_MAX}) ===")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    pooled = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_exact.json"))["C1"]["sigma_B"])
    ladder = hs.build_ladder(DX, RES)
    Bsmt = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    levels = list(range(L_MIN, L_MAX + 1))
    V = BOX ** 3

    delta_L = hs_seed.build_delta_L(REAL)
    group_id = hs_seed.load_fof(REAL)
    tbl = halo_table(group_id, N_MIN)
    log(f"[FoF] {tbl['n_halo']} halos with >= {N_MIN} members")

    # assign each halo to the level whose MEASURED label is nearest its own mass
    l_list = sorted(masses)
    m_arr = onp.array([masses[l] for l in l_list])
    l_star = onp.array(l_list)[onp.argmin(
        onp.abs(onp.log(tbl["mass"])[:, None] - onp.log(m_arr)[None, :]), axis=1)]
    # Lagrangian COM, built exactly as C1 builds it (periodic circular mean over members)
    q_mem = onp.stack(onp.unravel_index(tbl["members"], (RES, RES, RES)), axis=-1) * DX
    q_com = periodic_mean(q_mem, onp.ones(tbl["members"].size), tbl["offsets"], BOX)
    del q_mem
    com_idx = onp.clip(onp.round(q_com / DX).astype(onp.int64), 0, RES - 1)

    d_at = {}
    dj = jnp.asarray(delta_L, dtype=FDTYPE)
    want = set(l_star.tolist())
    for lv, dl in hs.cascade_iter(dj, ladder):
        if lv.index not in want:
            continue
        f = 2 ** lv.n_dec
        ci = com_idx // f
        d_at[lv.index] = onp.asarray(dl)[ci[:, 0], ci[:, 1], ci[:, 2]]
    d_star = onp.array([d_at[l][i] for i, l in enumerate(l_star)])

    log(f"\n{'l':>3s} {'M_l':>10s} {'n_halo':>7s} {'mean d*':>8s} {'B_SMT':>7s} {'sigma_B(l)':>11s} "
        f"{'/pooled':>8s} {'sqrt(S_l)':>10s} {'sB/sqrt(S)':>11s}")
    rows, sig = [], {}
    for l in sorted(S_l):
        sel = l_star == l
        n = int(sel.sum())
        if n < MIN_HALO_PER_LEVEL:
            continue
        v = d_star[sel]
        sd = float(v.std(ddof=1))
        sig[l] = sd
        rows.append(dict(level=l, M=masses[l], n_halo=n, mean_delta=float(v.mean()),
                         std_delta=sd, B_smt=Bsmt[l], S=S_l[l],
                         sd_over_sqrtS=sd / onp.sqrt(S_l[l])))
        log(f"{l:>3d} {masses[l]:>10.3e} {n:>7d} {v.mean():>8.4f} {Bsmt[l]:>7.4f} {sd:>11.4f} "
            f"{sd/pooled:>8.3f} {onp.sqrt(S_l[l]):>10.4f} {sd/onp.sqrt(S_l[l]):>11.4f}")

    a = onp.array([r["std_delta"] for r in rows])
    b = onp.array([r["sd_over_sqrtS"] for r in rows])
    log(f"\n  pooled sigma_B = {pooled:.4f}")
    log(f"  sigma_B(l) absolute        : {a.min():.4f} - {a.max():.4f}  (ratio {a.max()/a.min():.2f})")
    log(f"  sigma_B(l)/sqrt(S_l)       : {b.min():.4f} - {b.max():.4f}  (ratio {b.max()/b.min():.2f})")
    flatter = "ABSOLUTE" if (a.max()/a.min()) < (b.max()/b.min()) else "sqrt(S)-SCALED"
    log(f"  --> the flatter variable is {flatter}; the registered mechanism predicted sqrt(S)-SCALED")

    # smooth interpolation in l, clamped at the measured ends (never extrapolated)
    ls = onp.array(sorted(sig)); ss = onp.array([sig[l] for l in ls])
    sigma_of_l = {l: float(onp.interp(l, ls, ss)) for l in sorted(S_l)}
    tau_pool = {l: float(onp.sqrt(pooled ** 2 + S_un[l])) for l in S_l}
    tau_perl = {l: float(onp.sqrt(sigma_of_l[l] ** 2 + S_un[l])) for l in S_l}

    # the mass function under both, against truth
    lev_edges = {}
    ll = sorted(masses)
    for i, l in enumerate(ll):
        lo = onp.sqrt(masses[l] * masses[ll[i - 1]]) if i > 0 else masses[l] / 1.265
        hi = onp.sqrt(masses[l] * masses[ll[i + 1]]) if i < len(ll) - 1 else masses[l] * 1.265
        lev_edges[l] = (lo, hi)
    n_pool = mass_function(delta_L, ladder, Bsmt, tau_pool, levels, masses, lev_edges, V)
    n_perl = mass_function(delta_L, ladder, Bsmt, tau_perl, levels, masses, lev_edges, V)

    log(f"\n{'l':>3s} {'M_l':>10s} {'n_FoF':>11s} {'pooled':>11s} {'ratio':>7s} "
        f"{'per-level':>11s} {'ratio':>7s}")
    mf = []
    for l in levels:
        lo, hi = lev_edges[l]
        nf = int(((tbl["mass"] >= lo) & (tbl["mass"] < hi)).sum()) / V
        rp = n_pool[l] / nf if nf > 0 else float("nan")
        rl = n_perl[l] / nf if nf > 0 else float("nan")
        mf.append(dict(level=l, M=masses[l], n_fof=nf, n_pooled=n_pool[l], ratio_pooled=rp,
                       n_perlevel=n_perl[l], ratio_perlevel=rl))
        log(f"{l:>3d} {masses[l]:>10.3e} {nf:>11.4e} {n_pool[l]:>11.4e} {rp:>7.3f} "
            f"{n_perl[l]:>11.4e} {rl:>7.3f}")

    wp = max(abs(r["ratio_pooled"] - 1) for r in mf)
    wl = max(abs(r["ratio_perlevel"] - 1) for r in mf)
    # logarithmic slope, model and truth, over the gate range
    def slope(x, y):
        x, y = onp.asarray(x), onp.asarray(y)
        g = y > 0
        return float(onp.polyfit(onp.log(x[g]), onp.log(y[g]), 1)[0])
    Ms = [r["M"] for r in mf]
    dlnM = onp.array([onp.log(lev_edges[r["level"]][1] / lev_edges[r["level"]][0]) for r in mf])
    sl_t = slope(Ms, onp.array([r["n_fof"] for r in mf]) / dlnM)
    sl_p = slope(Ms, onp.array([r["n_pooled"] for r in mf]) / dlnM)
    sl_l = slope(Ms, onp.array([r["n_perlevel"] for r in mf]) / dlnM)
    log(f"\n  worst |ratio-1|:  pooled {wp:.3f}   per-level {wl:.3f}   (gate B: <= 0.10)")
    log(f"  dln n/dlnM     :  truth {sl_t:.3f}   pooled {sl_p:.3f}   per-level {sl_l:.3f}")
    log(f"  GATE B: {'PASS' if wl <= 0.10 else 'FAIL'} (per-level)")

    json.dump(dict(sigma_rows=rows, pooled=pooled, sigma_of_l=sigma_of_l,
                   mass_function=mf, worst_pooled=wp, worst_perlevel=wl,
                   slope_truth=sl_t, slope_pooled=sl_p, slope_perlevel=sl_l,
                   flatter_variable=flatter,
                   meta=dict(seed=SEEDTAG, n_min=N_MIN, levels=levels,
                             wall_seconds=time.time() - t0)),
              open(OUT / f"HS_B1_PERLEVEL_SIGMA_{SEEDTAG}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
