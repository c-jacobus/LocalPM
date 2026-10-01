"""The mass function against the spherical-overdensity catalogue, with the FoF variants alongside.

This is the comparison sec 47.4 asked for: the model's barrier states a virial threshold, and this
scores it against an object defined by that threshold directly, instead of against a percolation
catalogue re-linked and correction-factored to approximate one.

Bins are the ladder's own geometric ones, identical to every other mass function in this programme.
"""
import json
import os
from pathlib import Path

import numpy as onp

from hs_s2_headtohead import RES, BOX, CORE_LEVELS

REAL = int(os.environ.get("HS_REAL", 2))
B_SEED = os.environ.get("HS_SEED_BLINK", "0.164")
FIT_LEVELS = list(range(4, 12))
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
V = BOX ** 3


def slope(lM, n):
    ok = onp.asarray(n) > 0
    return float(onp.polyfit(onp.asarray(lM)[ok], onp.log10(onp.asarray(n)[ok]), 1)[0])


def main():
    mf = json.load(open(OUT / "HS_MASSFUNC_SEEDS_sc.json"))["results"][str(REAL)]
    gap = json.load(open(OUT / "HS_ABUNDANCE_GAP_sc.json"))["results"][str(REAL)]
    lv, M = mf["level"], onp.array(mf["M"])
    lM = onp.log10(M)
    n_mod = onp.array(mf["n_model"])
    c2 = json.load(open(OUT / "HS_S0_GATES_res128.json"))["C2b level variances (statistical)"]["rows"]
    masses = {int(q["level"]): float(q["M"]) for q in c2}
    ll = sorted(masses)
    ed = {}
    for i, l in enumerate(ll):
        lo = onp.sqrt(masses[l] * masses[ll[i - 1]]) if i > 0 else masses[l] / 1.265
        hi = onp.sqrt(masses[l] * masses[ll[i + 1]]) if i < len(ll) - 1 else masses[l] * 1.265
        ed[l] = (float(lo), float(hi))
    fit = [i for i, l in enumerate(lv) if l in FIT_LEVELS]

    z = onp.load(CACHE / f"so_catalog_real{REAL}_b{B_SEED}.npz")
    Mso = onp.asarray(z["mass"], dtype=onp.float64)
    N = onp.array([int(((Mso >= ed[l][0]) & (Mso < ed[l][1])).sum()) for l in lv])
    n_so = N / V
    ratio = n_mod / onp.maximum(n_so, 1e-300)
    s_mod, s_so = mf and slope(lM[fit], n_mod[fit]), slope(lM[fit], n_so[fit])

    print(f"=== SO(Delta_vir={float(z['delta_vir']):.1f}), seeded from FoF b={B_SEED}, "
          f"seed {REAL} ===")
    print(f"  n_halo(SO) = {Mso.size}, f_coll(SO) = {Mso.sum()/(V*(RES**3/V)*float(z['m_p'])):.4f}")
    print(f"  model slope {s_mod:+.4f}   SO slope {s_so:+.4f}   slope_err {s_mod-s_so:+.4f}")
    print(f"  mean(model/SO) over 10^13.6-10^15 = {ratio[fit].mean():.3f}   "
          f"spread {ratio[fit].max()-ratio[fit].min():.3f}")
    print(f"\n  {'lvl':>3s} {'log10M':>7s} {'N_SO':>7s} {'model/SO':>9s} "
          f"{'model/FoF.2':>11s} {'model/FoF.164':>13s}")
    r02 = gap["rows"]["b0.2"]["ratio"]
    r164 = gap["rows"]["b0.164"]["ratio"]
    for i, l in enumerate(lv):
        print(f"  {l:>3d} {lM[i]:>7.3f} {N[i]:>7d} {ratio[i]:>9.3f} {r02[i]:>11.3f} "
              f"{r164[i]:>13.3f}")

    p = OUT / f"HS_SO_MASSFUNC_real{REAL}_b{B_SEED}.json"
    json.dump(dict(level=lv, M=M.tolist(), N_SO=N.tolist(), n_so=n_so.tolist(),
                   n_model=n_mod.tolist(), ratio=ratio.tolist(),
                   slope_model=s_mod, slope_so=s_so, slope_err=float(s_mod - s_so),
                   mean_ratio_fit=float(ratio[fit].mean()),
                   spread=float(ratio[fit].max() - ratio[fit].min()),
                   n_halo_so=int(Mso.size), delta_vir=float(z["delta_vir"]),
                   seed_blink=B_SEED, fit_levels=FIT_LEVELS), open(p, "w"), indent=1)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
