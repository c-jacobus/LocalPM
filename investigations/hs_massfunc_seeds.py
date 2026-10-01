"""The halo mass function, model against FoF truth, for as many realisations as are asked for.

One job: produce `dn/dlog10 M` per ladder level, for the collapse model and for the Quijote FoF
catalogue, on whichever seeds are named. The formulas are lifted UNCHANGED from
`hs_h3_beff_and_cond.py` so the two cannot drift apart --

  model:  n_l = sum(p_l) * 8^n_dec * m_p / (M_l V),  `p_l` the first-crossing probability field
  truth:  n_l = (FoF halos in [sqrt(M_l M_{l-1}), sqrt(M_l M_{l+1}))) / V

and the seed-2 numbers this writes are checked against that script's own cached output, so the
extraction is verified rather than merely believed. The bin is geometric with the ladder's own
ratio, so `dlog10 M = log10(M_{l+1}/M_l)` converts the per-bin density into the differential one a
mass function is usually plotted as.

Env: HS_SEEDS (comma-separated, default "2,1"), HS_BARRIER.
"""
import json
import os
import time
from pathlib import Path

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.tracer import halo_surrogate as hs
import hs_seed
from hs_c1_s1 import halo_table
from collapse_roc import M_P
from hs_s2_headtohead import RES, BOX, CORE_LEVELS, MOMENT

SEEDS = [int(s) for s in os.environ.get("HS_SEEDS", "2,1").split(",")]
BAR = os.environ.get("HS_BARRIER", "sc").lower()
N_MIN_TRUTH = 30
OUT = Path(__file__).resolve().parent.parent / "results"
V = BOX ** 3


def log(m):
    print(m, flush=True)


def main():
    t0 = time.time()
    log(f"=== halo mass function, seeds {SEEDS}, barrier {BAR} ===")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    lv = list(CORE_LEVELS)
    pooled = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_{MOMENT}.json"))["C1"]["sigma_B"])
    tau = {l: float(onp.sqrt(pooled ** 2 + S_un[l])) for l in S_l}
    lad = hs.build_ladder(BOX / RES, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}

    ll = sorted(masses)
    ed = {}
    for i, l in enumerate(ll):
        lo = onp.sqrt(masses[l] * masses[ll[i - 1]]) if i > 0 else masses[l] / 1.265
        hi = onp.sqrt(masses[l] * masses[ll[i + 1]]) if i < len(ll) - 1 else masses[l] * 1.265
        ed[l] = (float(lo), float(hi))
    dlog10 = {l: float(onp.log10(ed[l][1] / ed[l][0])) for l in lv}
    log("  bin widths in dex: " + ", ".join(f"{dlog10[l]:.4f}" for l in lv))

    out = {}
    for seed in SEEDS:
        log(f"\n--- seed {seed} ---")
        dj = jnp.asarray(hs_seed.build_delta_L(seed), dtype=jnp.float32)
        tot = hs.survival_totals(dj, lad, B, tau)
        n_mod = {}
        for L, p_l, _ in hs.first_crossing_iter(dj, lad, B, tau, tot):
            if L.index in lv:
                n_mod[L.index] = float(jnp.sum(p_l)) * (8.0 ** L.n_dec) * M_P \
                    / (masses[L.index] * V)
            del p_l
        del dj, tot

        tbl = halo_table(hs_seed.load_fof(seed), N_MIN_TRUTH)
        M = tbl["mass"]
        cnt = {l: int(((M >= ed[l][0]) & (M < ed[l][1])).sum()) for l in lv}
        n_tru = {l: cnt[l] / V for l in lv}
        log(f"  {'l':>3s} {'M_l':>10s} {'N_FoF':>8s} {'n_model':>11s} {'n_truth':>11s} "
            f"{'ratio':>7s}")
        for l in lv:
            log(f"  {l:>3d} {masses[l]:>10.3e} {cnt[l]:>8d} {n_mod[l]:>11.4e} "
                f"{n_tru[l]:>11.4e} {n_mod[l]/max(n_tru[l], 1e-300):>7.3f}")
        out[seed] = dict(
            level=lv, M=[masses[l] for l in lv], dlog10M=[dlog10[l] for l in lv],
            N_FoF=[cnt[l] for l in lv],
            n_model=[n_mod[l] for l in lv], n_truth=[n_tru[l] for l in lv],
            dndlog10M_model=[n_mod[l] / dlog10[l] for l in lv],
            dndlog10M_truth=[n_tru[l] / dlog10[l] for l in lv])

    # verification: seed 2 must reproduce the cached H3 numbers, which used the same formulas
    ref = OUT / f"HS_H3_BEFF_COND_real2_{BAR}.json"
    if 2 in out and ref.exists():
        h3 = json.load(open(ref))
        dm = max(abs(out[2]["n_model"][i] / h3["n_model"][str(l)] - 1) for i, l in enumerate(lv))
        dt = max(abs(out[2]["n_truth"][i] / h3["n_truth"][str(l)] - 1) for i, l in enumerate(lv))
        log(f"\n[verify] seed 2 vs cached H3: max rel dev  model {dm:.3e}   truth {dt:.3e}")
        out["verify_vs_H3"] = dict(model=dm, truth=dt)

    p = OUT / f"HS_MASSFUNC_SEEDS_{BAR}.json"
    json.dump(dict(results={str(k): v for k, v in out.items()},
                   meta=dict(res=RES, box=BOX, barrier=BAR, seeds=SEEDS,
                             n_min_truth=N_MIN_TRUTH, m_p=M_P,
                             wall_seconds=time.time() - t0)), open(p, "w"), indent=1)
    log(f"\n=== done in {time.time()-t0:.1f}s | wrote {p} ===")


if __name__ == "__main__":
    main()
