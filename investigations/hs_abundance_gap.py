"""Where the remaining abundance gap lives: the truth's halo DEFINITION, or the model's own ID?

The SC barrier is a virialization threshold. The truth it is being scored against is a
friends-of-friends catalogue at `b = 0.2`, which is not the same object: `b = 0.2` over-links
relative to the virial overdensity `delta_c` encodes, so some of the "missing" model abundance is a
mismatch in what a halo IS, not in how many the model makes. Section 34.4 measured that at the
level of the COLLAPSED FRACTION (`f_coll` 0.771 of FoF(0.2), 0.916 of a virial-matched truth). This
measures it at the level of the MASS FUNCTION, which is the quantity the gap was actually reported
in, and which `f_coll` cannot resolve because it integrates over exactly the mass dependence at
issue.

Two axes, both of them things that change the TRUTH's definition rather than the model, and neither
of them fitted:

  * linking length `b` in {0.164, 0.180, 0.200}. `b = 0.164` is not a tuned value -- it is
    `b_vir`, the length whose enclosed overdensity matches Bryan-Norman `Delta_vir = 326` at this
    cosmology, computed in H0C. The catalogues at all three already exist.
  * the Warren et al. (2006) FoF sampling correction `N -> N (1 - N^-0.6)`. FoF masses at finite
    particle number are biased HIGH by discreteness; the correction is standard, published, and
    has no free parameter. At the lowest ladder level (57 particles) it is a 9% mass reduction, at
    the highest (4000) a 1.4% one -- so it is a TILT, which is the shape the residual has.

The model side is held completely fixed: `n_model` is read from `HS_MASSFUNC_SEEDS_sc.json`
unchanged. Nothing here touches the surrogate, by design -- the point is to find out how much of
the gap is a statement about the model at all before anything in the model is altered.
"""
import json
import os
from pathlib import Path

import numpy as onp

from hs_c1_s1 import halo_table
from hs_s2_headtohead import RES, BOX, CORE_LEVELS

SEEDS = [int(s) for s in os.environ.get("HS_SEEDS", "2").split(",")]
BLINKS = [0.164, 0.18, 0.2]
N_MIN_TRUTH = 30
FIT_LEVELS = list(range(4, 12))     # the six-plus levels with >500 halos; 12-13 are count-limited
OUT = Path(__file__).resolve().parent.parent / "results"
FOF = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
V = BOX ** 3


def log(m):
    print(m, flush=True)


def slope(lM, n):
    """d log10 n / d log10 M over the well-populated levels."""
    ok = onp.asarray(n) > 0
    return float(onp.polyfit(onp.asarray(lM)[ok], onp.log10(onp.asarray(n)[ok]), 1)[0])


def main():
    mf = json.load(open(OUT / "HS_MASSFUNC_SEEDS_sc.json"))
    out = {}
    for seed in SEEDS:
        r = mf["results"][str(seed)]
        lv = r["level"]
        M = onp.array(r["M"])
        lM = onp.log10(M)
        n_mod = onp.array(r["n_model"])
        # The same geometric bin edges the mass function is built on -- and they must be built
        # over the FULL ladder, not just the scored levels, or level 4's lower edge silently
        # becomes `M/1.265` instead of `sqrt(M_4 M_3)` and its count changes.
        c2 = json.load(open(OUT / "HS_S0_GATES_res128.json"))["C2b level variances (statistical)"]["rows"]
        masses = {int(q["level"]): float(q["M"]) for q in c2}
        ll = sorted(masses)
        ed = {}
        for i, l in enumerate(ll):
            lo = onp.sqrt(masses[l] * masses[ll[i - 1]]) if i > 0 else masses[l] / 1.265
            hi = onp.sqrt(masses[l] * masses[ll[i + 1]]) if i < len(ll) - 1 else masses[l] * 1.265
            ed[l] = (float(lo), float(hi))
        fit = [i for i, l in enumerate(lv) if l in FIT_LEVELS]
        s_mod = slope(lM[fit], n_mod[fit])
        log(f"\n===== seed {seed} =====")
        log(f"model slope (levels {FIT_LEVELS[0]}-{FIT_LEVELS[-1]}) = {s_mod:+.4f}")
        rows = {}
        for b in BLINKS:
            p = FOF / f"fof_group_id_fiducial_real{seed}_res{RES}_blink{b}.npy"
            if not p.exists():
                log(f"  [b={b}] no cached catalogue ({p.name}) -- skipped")
                continue
            gid = onp.load(p)
            tbl = halo_table(gid, N_MIN_TRUTH)
            del gid
            for corr in (False, True):
                cnt = tbl["counts"].astype(onp.float64)
                m = tbl["mass"].astype(onp.float64)
                if corr:
                    m = m * (1.0 - cnt ** -0.6)
                n_t = onp.array([((m >= ed[l][0]) & (m < ed[l][1])).sum() / V for l in lv])
                N_t = onp.array([int(((m >= ed[l][0]) & (m < ed[l][1])).sum()) for l in lv])
                ratio = n_mod / onp.maximum(n_t, 1e-300)
                s_t = slope(lM[fit], n_t[fit])
                key = f"b{b}" + ("_warren" if corr else "")
                rows[key] = dict(b=b, warren=corr, n_truth=n_t.tolist(), N=N_t.tolist(),
                                 ratio=ratio.tolist(), slope_truth=s_t,
                                 slope_err=float(s_mod - s_t),
                                 mean_ratio_fit=float(ratio[fit].mean()),
                                 f_coll_truth=float((m.sum()) / (V * 2.775e11 * 0.3175)),
                                 spread=float(ratio[fit].max() - ratio[fit].min()))
                log(f"  b={b} {'+Warren' if corr else '       '}  slope_truth={s_t:+.4f}  "
                    f"slope_err={s_mod-s_t:+.4f}  mean(model/truth)={ratio[fit].mean():.3f}  "
                    f"spread={ratio[fit].max()-ratio[fit].min():.3f}")
            del tbl
        log(f"\n  {'level':>5s} {'log10 M':>8s} " +
            " ".join(f"{k:>14s}" for k in rows))
        for i, l in enumerate(lv):
            log(f"  {l:>5d} {lM[i]:>8.3f} " +
                " ".join(f"{rows[k]['ratio'][i]:>14.3f}" for k in rows))
        out[seed] = dict(level=lv, M=M.tolist(), n_model=n_mod.tolist(),
                         slope_model=s_mod, fit_levels=FIT_LEVELS, rows=rows)

    p = OUT / "HS_ABUNDANCE_GAP_sc.json"
    json.dump(dict(results={str(k): v for k, v in out.items()},
                   meta=dict(res=RES, box=BOX, blinks=BLINKS, n_min=N_MIN_TRUTH,
                             fit_levels=FIT_LEVELS)), open(p, "w"), indent=1)
    log(f"\n=== wrote {p} ===")


if __name__ == "__main__":
    main()
