"""S0.9 -- the collapsed mass fraction, model against truth. The one number that discriminates
"level-assignment defect" from "genuine weight deficit".

v3 lists S0.9 and it appears never to have been run. It matters now because sections 25 and 28
concluded "the tilt is mostly explained, a near-uniform factor-of-five normalisation remains",
and that phrasing may be double-counting one defect. The arithmetic:

    n_l = sum_q p_l m_p / (M_l V)        abundance = collapsed mass / mass per object

so if the model's collapsed mass FRACTION is about right while its abundance is 5x low, the model
is packaging roughly the right mass into 5x too few, 4-5x too massive objects -- which is a tilt
seen from the other side, not an independent amplitude defect. The two hypotheses:

  f_coll(model) ~ f_coll(truth), abundance 5x low   -> LEVEL ASSIGNMENT. Tilt and amplitude are
                                                       one thing. A correlated-crossing treatment
                                                       (B2's direction) addresses both at once.
  f_coll(model) ~ 0.2 x f_coll(truth)               -> GENUINE WEIGHT DEFICIT. B3's 56% removal
                                                       plus B1's gate narrowing account for it and
                                                       a renormalisation is the honest fix.

Model side: `mean_q sum_l p_l` IS the collapsed mass fraction, because each fine Lagrangian cell
carries exactly `m_p` and `V rho_bar = N_part m_p`. Truth side: the summed FoF mass in the same
mass range over the same total. Both are computed here rather than one being quoted, and the mean
object mass is reported alongside, since that is the quantity the two hypotheses actually differ
about.

Env: HS_REAL (default 2), HS_NMIN (default 30), HS_LMIN (default 3).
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
    log(f"=== S0.9: collapsed mass fraction, model vs truth (seed={SEEDTAG}, float64) ===")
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
    N_TOT = RES ** 3
    M_BOX = N_TOT * M_P                      # = V rho_bar exactly, by construction

    # ---- truth: FoF mass in the same mass range, over the same total ----
    tbl = halo_table(hs_seed.load_fof(REAL), N_MIN)
    ll = sorted(masses); edges = {}
    for i, l in enumerate(ll):
        lo = onp.sqrt(masses[l]*masses[ll[i-1]]) if i > 0 else masses[l]/1.265
        hi = onp.sqrt(masses[l]*masses[ll[i+1]]) if i < len(ll)-1 else masses[l]*1.265
        edges[l] = (lo, hi)
    M_LO, M_HI = edges[L_MIN][0], edges[L_MAX][1]
    sel_t = (tbl["mass"] >= M_LO) & (tbl["mass"] < M_HI)
    M_true = float(tbl["mass"][sel_t].sum())
    n_true = int(sel_t.sum())
    f_true = M_true / M_BOX
    log(f"[truth] gate range {M_LO:.3e} - {M_HI:.3e} Msun/h")
    log(f"[truth] {n_true} halos, total mass {M_true:.4e}, box mass {M_BOX:.4e}")
    log(f"[truth] f_coll = {f_true:.6f}   mean object mass = {M_true/n_true:.4e}")

    # ---- model: mean_q sum_l p_l, for each survival/weight convention ----
    delta_L = hs_seed.build_delta_L(REAL)
    dj = jnp.asarray(delta_L, dtype=FDTYPE)
    tau_pool = {l: float(onp.sqrt(pooled**2 + S_un[l])) for l in S_l}
    tau_perl = {l: float(onp.sqrt(sig_l[l]**2 + S_un[l])) for l in S_l}

    def run(tau, peak_in_p):
        totals = hs.survival_totals(dj, ladder, Bsmt, tau)
        sp, n_l = 0.0, {}
        for lv, p_l, d_l in hs.first_crossing_iter(dj, ladder, Bsmt, tau, totals):
            if lv.index not in levels:
                del p_l
                continue
            if peak_in_p:
                p_l = p_l * hs.peak_weight(d_l, ladder.dx_at(lv.n_dec), mode="hessian")
            s = float(jnp.sum(p_l)) * (8.0 ** lv.n_dec)
            sp += s
            n_l[lv.index] = s * M_P / (masses[lv.index] * V)
            del p_l
        del totals
        return sp / N_TOT, n_l

    log("")
    log(f"{'arm':<26s} {'f_coll':>9s} {'/truth':>8s} {'n_tot':>11s} {'/truth':>8s} "
        f"{'<M> [Msun/h]':>13s} {'/truth':>8s}")
    log(f"{'TRUTH':<26s} {f_true:>9.5f} {1.0:>8.3f} {n_true/V:>11.4e} {1.0:>8.3f} "
        f"{M_true/n_true:>13.4e} {1.0:>8.3f}")
    rows = []
    for name, tau, pk in (("as built", tau_pool, False),
                          ("B3 peak in p", tau_pool, True),
                          ("B1 per-level sigma_B", tau_perl, False),
                          ("B1+B3", tau_perl, True)):
        f, n_l = run(tau, pk)
        ntot = sum(n_l.values())
        Mbar = (f * M_BOX) / (ntot * V) if ntot > 0 else float("nan")
        rows.append(dict(arm=name, f_coll=f, f_ratio=f/f_true, n_tot=ntot,
                         n_ratio=ntot/(n_true/V), M_mean=Mbar, M_ratio=Mbar/(M_true/n_true)))
        log(f"{name:<26s} {f:>9.5f} {f/f_true:>8.3f} {ntot:>11.4e} {ntot/(n_true/V):>8.3f} "
            f"{Mbar:>13.4e} {Mbar/(M_true/n_true):>8.3f}")

    log("\n--- verdict ---")
    r = rows[0]
    log(f"  as built: f_coll is {r['f_ratio']:.2f}x the truth's, abundance {r['n_ratio']:.2f}x, "
        f"mean object mass {r['M_ratio']:.2f}x")
    if r["f_ratio"] > 0.6:
        log("  => f_coll is approximately RIGHT while abundance is low: the defect is LEVEL")
        log("     ASSIGNMENT. The tilt and the 'normalisation' are one thing seen two ways, and a")
        log("     correlated-crossing treatment addresses both at once (supports sec 29.3).")
    elif r["f_ratio"] < 0.4:
        log("  => f_coll is ALSO low: a genuine WEIGHT deficit. B3's removal plus B1's gate")
        log("     narrowing account for it and a renormalisation is the honest fix.")
    else:
        log("  => intermediate; both mechanisms contribute, neither dominates.")

    json.dump(dict(f_true=f_true, n_true_density=n_true/V, M_mean_true=M_true/n_true,
                   M_lo=M_LO, M_hi=M_HI, n_true=n_true, arms=rows,
                   meta=dict(seed=SEEDTAG, n_min=N_MIN, levels=levels, m_p=M_P,
                             wall_seconds=time.time()-t0)),
              open(OUT / f"HS_S09_COLLAPSED_FRACTION_{SEEDTAG}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
