"""Experiment N -- is HEFT needed at all? A nested-basis ladder.

v3 sec 8 lists configuration C (collapse only) as "reported, no gate", and the results file never
reported it. This runs the full nested ladder at the production configuration, cross-fit, all
four targets:

    H     the five HEFT operators (the B0 baseline)
    C0    collapse levels only
    C1    collapse + O_1, with b_1 = 1 pinned
    C2    collapse + O_1 + O_s2
    H+C   everything (the current recommendation)

The registered prediction and its mechanism, so the result can disagree with it: a probit gate is
analytic in `delta_l`, so expanding `Phi((delta_l - B_l)/tau_l)` generates linear, quadratic and
higher powers of the smoothed field -- `O_delta` and `O_delta2` are therefore SPANNED by the
collapse ladder. Differences between adjacent levels are a Laplacian-like direction, so
`O_lap` is spanned too. But the barrier is a per-level CONSTANT with no shear term, so the ladder
contains no tidal direction at all. Hence C2 ~ H+C, C1 short of C2 by the tidal gap, C0 ~ C1.

Costs no new deposits: every arm is a subset of the same fifteen operators, and the per-k-bin
Gram summary from `hs_c_sharp_scan` scores any subset with any coefficient vector exactly.

**Do not promote C0 without a replacement assertion.** `O_1` with `b_1 = 1` pinned is the
number-conservation anchor and the source of the `1 + b_delta = b_E in [1.70, 1.85]` runtime
check -- the check that caught this project's four-session `delta_L` sign error. C0 is reported
for completeness only.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
import heft_operators as hops
from hs_c_sharp_scan import summarize, solve, p_err
from hs_s2_headtohead import (kgrid, hermitian_weight, band_balanced_weight,
                              RES, BOX, DX, CORE_LEVELS, LAM_FRAC, K_FIT, MOMENT)

REALS = [int(x) for x in os.environ.get("HS_REALS", "1,2").split(",")]
OUT = Path(__file__).resolve().parent.parent / "results"
LAM_SMOOTH = 1e-3


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== Experiment N: nested basis ladder, realizations {REALS} ===")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    sigma_B = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_{MOMENT}.json"))["C1"]["sigma_B"])
    ladder = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_smt([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(sigma_B ** 2 + S_un[l])) for l in S_l}

    kmag = kgrid(); w_H = hermitian_weight(kmag.shape)
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.pi * RES / BOX * 1.001, 25)
    w_fit = band_balanced_weight(kmag, w_H, edges)
    sel_band = (kmag > 0) & (kmag < K_FIT)
    kc = onp.sqrt(edges[:-1] * edges[1:])
    heft = list(hops.OPERATOR_NAMES)
    coll = [f"C{l}" for l in CORE_LEVELS]
    names = heft + coll
    i1 = names.index("O_1")

    ARMS = {
        "H":   (heft,                       ("O_1",)),
        "C0":  (coll,                       ()),
        "C1":  (["O_1"] + coll,             ("O_1",)),
        "C2":  (["O_1", "O_s2"] + coll,     ("O_1",)),
        "H+C": (names,                      ("O_1",)),
    }

    OF = {}
    for real in REALS:
        f = OUT / f"HS_B0_S2_res{RES}_lam{LAM_FRAC}_{MOMENT}_real{real}_raw_pwhessian.json"
        for tag, d in json.load(open(f))["results"].items():
            e = onp.array(d["configs"]["H"]["P_err"])
            OF[(real, tag)] = onp.abs(onp.array(d["configs"]["H"]["P_err_modesplit"]) - e) \
                / onp.maximum(e, 1e-30)

    store = {}
    for real in REALS:
        t = time.time()
        store[real] = summarize(real, 1.0, ladder, B, tau, edges, kmag, w_H, w_fit, sel_band, names)
        log(f"  [summary] real={real} in {time.time()-t:.0f}s")

    res = {}
    for real in REALS:
        D = store[real]
        log(f"\n===== realization {real} =====")
        for tag in ("T_HEFT", "T_all", "T13", "T14"):
            T = D["targets"][tag]
            log(f"\n--- {tag} (n_halo={T['n_halo']}) ---")
            log(f"  {'arm':<5s} {'n_op':>4s} {'k=0.40':>8s} {'k=0.62':>8s} {'k=0.80':>8s} "
                f"{'S2a':>5s} {'S2b':>5s} {'1-T_cl':>9s} {'cond':>9s} {'d_seed(0.62)':>12s}")
            ref_eH = None
            for arm, (use, pin) in ARMS.items():
                sm = [n for n in use if n.startswith("C")]
                b, cond = solve(D["Afit"], T["Vfit"], names, use, pin, sm, LAM_SMOOTH)
                v = onp.array([b.get(n, 0.0) for n in names])
                e = p_err(v, D["Gk"], T["Vk"], T["Sk"], D["cnt"], D["norm"])
                if arm == "H":
                    ref_eH = e
                # closure transfer through the noiseless O_1 reference, from the same summary
                num = onp.einsum("i,ki->k", v, onp.real(D["Gk"][:, :, i1]))
                den = onp.real(T["Vk"][:, i1])
                T_cl = onp.where(onp.abs(den) > 0, num / onp.where(onp.abs(den) > 0, den, 1.0),
                                 onp.nan)
                ilow = int(onp.argmin(abs(kc - 0.04)))
                ratios = {f"{kk}": float(e[int(onp.argmin(abs(kc - kk)))]
                                         / ref_eH[int(onp.argmin(abs(kc - kk)))])
                          for kk in (0.40, 0.62, 0.80)}
                low = (kc < 0.3) & (kc > 0)
                of = OF[(real, tag)]
                s2a = bool(onp.all(e[low] <= ref_eH[low] * (1 + 2 * onp.maximum(of[low], 0)) + 1e-12))
                s2b = bool(ratios["0.4"] <= 0.90 and ratios["0.62"] <= 0.80
                           and ratios["0.8"] <= 0.80)
                # cross-fit
                dseed = None
                other = [r for r in REALS if r != real]
                if other:
                    Do = store[other[0]]
                    bx, _ = solve(Do["Afit"], Do["targets"][tag]["Vfit"], names, use, pin,
                                  sm, LAM_SMOOTH)
                    vx = onp.array([bx.get(n, 0.0) for n in names])
                    ex = p_err(vx, D["Gk"], T["Vk"], T["Sk"], D["cnt"], D["norm"])
                    i62 = int(onp.argmin(abs(kc - 0.62)))
                    dseed = abs(float(ex[i62] / ref_eH[i62]) - ratios["0.62"])
                res[f"real{real}_{tag}_{arm}"] = dict(
                    arm=arm, real=real, target=tag, n_op=len(use), ratios=ratios,
                    S2a=s2a, S2b=s2b, cond=cond, closure_dev=float(abs(1 - T_cl[ilow])),
                    delta_seed_062=dseed, P_err=e.tolist(),
                    b={k: float(vv) for k, vv in b.items()})
                log(f"  {arm:<5s} {len(use):>4d} {ratios['0.4']:>8.3f} {ratios['0.62']:>8.3f} "
                    f"{ratios['0.8']:>8.3f} {str(s2a):>5s} {str(s2b):>5s} "
                    f"{abs(1-T_cl[ilow]):>9.4f} {cond:>9.2e} "
                    f"{(f'{dseed:.4f}' if dseed is not None else '-'):>12s}")

    json.dump(dict(results=res, meta=dict(reals=REALS, k=kc.tolist(), arms=list(ARMS),
                                          wall_seconds=time.time() - t0)),
              open(OUT / "HS_N_NESTED_BASIS.json", "w"), indent=2, default=float)
    log(f"\n=== wrote {OUT/'HS_N_NESTED_BASIS.json'} in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
