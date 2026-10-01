"""Halo mass function: every method against the true FoF mass function, on one axis.

Answers "what does each method predict for halo abundance?" -- and the answer is not symmetric
between the methods, which is the point:

  * HEFT predicts NOTHING here. Its five operators are fields; there is no mass label anywhere in
    the basis, so it has no mass function to plot. That is not a deficiency being papered over --
    it is the structural difference the collapse surrogate exists to supply, and the figure says
    so explicitly rather than leaving HEFT silently absent.
  * The surrogate predicts `n_l = sum_q p_l(q) m_p / (M_l V)` from the first-crossing probability
    alone -- no fitted parameter, no halo finder, the SMT barrier untuned.
  * The Hessian-peak-weighted variant is plotted too, but it is NOT an abundance prediction and
    is labelled as such: `peak_weight` multiplies the DEPOSIT weight, not the probability, so
    `sum_q p_l w_peak` is a weighted mass, and reading it as a number density is a category
    error. It is shown because the reader will otherwise ask what the recommended configuration
    does to abundance, and the honest answer is "it is not the quantity that carries abundance."

Also emitted, because the mass function alone hides it: the per-level effective weight
`sum p_l w_peak / sum p_l`, which IS the well-posed statement of what the peak weight does.

Env: HS_REAL (realization; unset = legacy seed), HS_RES, HS_DTYPE.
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

RES = int(os.environ.get("HS_RES", 512))
BOX = hc.BOXSIZE
DX = BOX / RES
CORE_LEVELS = tuple(range(4, 14))
FDTYPE = jnp.float32 if os.environ.get("HS_DTYPE", "32") == "32" else jnp.float64
MOMENT = os.environ.get("HS_MOMENT", "exact")
REAL = hs_seed.get_real()
SEEDTAG = hs_seed.seed_tag(REAL)
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== halo mass function comparison (RES={RES}, seed={SEEDTAG}) ===")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_unres = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    sigma_B = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_{MOMENT}.json"))["C1"]["sigma_B"])
    ladder = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_smt([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(sigma_B ** 2 + S_unres[l])) for l in S_l}
    log(f"[barrier] SMT untuned, sigma_B = {sigma_B:.4f}")

    delta_L = jnp.asarray(hs_seed.build_delta_L(REAL), dtype=FDTYPE)
    group_id = hs_seed.load_fof(REAL)
    tbl = halo_table(group_id, 30)
    V = BOX ** 3

    totals = hs.survival_totals(delta_L, ladder, B, tau)
    p_sum, pw_sum = {}, {}
    for lv, p_l, d_l in hs.first_crossing_iter(delta_L, ladder, B, tau, totals):
        if lv.index not in CORE_LEVELS:
            continue
        dxl = ladder.dx_at(lv.n_dec)
        vol = 8.0 ** lv.n_dec
        p_sum[lv.index] = float(jnp.sum(p_l)) * vol
        pw_sum[lv.index] = float(jnp.sum(p_l * hs.peak_weight(d_l, dxl, mode="hessian"))) * vol
        log(f"  level {lv.index:>2d}  M={masses[lv.index]:.3e}  sum p = {p_sum[lv.index]:.4e}  "
            f"sum p*w = {pw_sum[lv.index]:.4e}  (eff. weight "
            f"{pw_sum[lv.index]/max(p_sum[lv.index],1e-300):.4f})")

    # each level's own mass bin: geometric midpoints between neighbouring level masses
    ls = sorted(masses)
    edges = {}
    for i, l in enumerate(ls):
        lo = onp.sqrt(masses[l] * masses[ls[i - 1]]) if i > 0 else masses[l] / 1.265
        hi = onp.sqrt(masses[l] * masses[ls[i + 1]]) if i < len(ls) - 1 else masses[l] * 1.265
        edges[l] = (lo, hi)

    rows = []
    log(f"\n  {'l':>3s} {'M_l':>10s} {'bin':>21s} {'n_surrogate':>12s} {'n_peakw':>11s} "
        f"{'n_FoF':>11s} {'ratio':>7s} {'ratio_pw':>8s}")
    for l in CORE_LEVELS:
        lo, hi = edges[l]
        n_model = p_sum[l] * M_P / (masses[l] * V)
        n_pw = pw_sum[l] * M_P / (masses[l] * V)
        n_fof = int(((tbl["mass"] >= lo) & (tbl["mass"] < hi)).sum()) / V
        rows.append(dict(level=l, M=masses[l], bin_lo=lo, bin_hi=hi, n_model=n_model,
                         n_peakw=n_pw, n_fof=n_fof,
                         ratio=n_model / n_fof if n_fof > 0 else float("nan"),
                         ratio_peakw=n_pw / n_fof if n_fof > 0 else float("nan"),
                         eff_weight=pw_sum[l] / max(p_sum[l], 1e-300)))
        log(f"  {l:>3d} {masses[l]:10.3e} {lo:9.2e}-{hi:9.2e} {n_model:12.4e} {n_pw:11.4e} "
            f"{n_fof:11.4e} {rows[-1]['ratio']:7.3f} {rows[-1]['ratio_peakw']:8.3f}")

    res = dict(rows=rows, meta=dict(res=RES, boxsize=BOX, seed=SEEDTAG, sigma_B=sigma_B,
                                    m_p=M_P, core_levels=list(CORE_LEVELS),
                                    n_fof_total=int(tbl["mass"].size),
                                    wall_seconds=time.time() - t0))
    p = OUT / f"HS_MASSFUNC_res{RES}{'' if REAL is None else '_' + SEEDTAG}.json"
    json.dump(res, open(p, "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.1f}s | wrote {p} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
