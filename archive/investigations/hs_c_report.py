"""Experiment C -- read the sharpness scan and apply its gate.

The gate is on the SHAPE of the trend, not on finding a better number: an interior optimum, or a
monotone trend that saturates. A monotone trend that has NOT saturated inside the scanned range
means the parameterization is wrong and `sharp` should not be pushed further -- that is a result
about the model, not a licence to extrapolate.

The registered prediction is an interior optimum near `sharp ~ 1-2` whose improvement over
`sharp = 1` is SMALLER than `Delta_seed`. If that holds, the default stays at 1.0 and this is a
sensitivity result, not a retune.
"""
import glob, json
from pathlib import Path
import numpy as onp

OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
TARGETS = ("T_HEFT", "T_all", "T13", "T14")
KS = ("0.4", "0.62", "0.8")


def main():
    res = {}
    for f in sorted(glob.glob(str(OUT / "HS_C_SHARPSCAN_sh*.json"))):
        res.update(json.load(open(f))["results"])
    sharps = sorted({v["sharp"] for v in res.values()})
    reals = sorted({v["real"] for v in res.values()})
    print(f"sharps {sharps} | realizations {reals}\n")

    for tag in TARGETS:
        print(f"===== {tag} =====")
        print(f"{'sharp':>6s} {'real':>5s} {'k=0.40':>8s} {'k=0.62':>8s} {'k=0.80':>8s} "
              f"{'S2a':>6s} {'S2b':>6s} {'d_seed(0.40/0.62/0.80)':>26s}")
        for sh in sharps:
            for r in reals:
                k = f"sharp{sh:g}_real{r}_{tag}"
                if k not in res:
                    continue
                v = res[k]
                ds = v.get("delta_seed") or {}
                print(f"{sh:>6g} {r:>5d} " + " ".join(f"{v['ratios'][x]:>8.4f}" for x in KS) +
                      f" {str(v['S2a']):>6s} {str(v['S2b']):>6s}   " +
                      " / ".join(f"{ds.get(x, float('nan')):.4f}" for x in KS))
        print()

    # the gate: shape of the mean trend, against Delta_seed
    print("===== gate C: trend shape, averaged over targets and realizations =====")
    print(f"{'sharp':>6s} {'mean S2b ratio':>15s} {'vs sharp=1':>12s} {'mean d_seed':>12s} "
          f"{'n S2b pass':>11s}")
    mean_by_sharp, dseed_by_sharp, npass = {}, {}, {}
    for sh in sharps:
        vals, ds, npv = [], [], 0
        for tag in TARGETS:
            for r in reals:
                k = f"sharp{sh:g}_real{r}_{tag}"
                if k not in res:
                    continue
                vals += [res[k]["ratios"][x] for x in KS]
                d = res[k].get("delta_seed") or {}
                ds += [d[x] for x in KS if x in d]
                npv += int(res[k]["S2b"])
        mean_by_sharp[sh] = float(onp.mean(vals)) if vals else onp.nan
        dseed_by_sharp[sh] = float(onp.mean(ds)) if ds else onp.nan
        npass[sh] = npv
    base = mean_by_sharp.get(1.0, onp.nan)
    for sh in sharps:
        print(f"{sh:>6g} {mean_by_sharp[sh]:>15.4f} {mean_by_sharp[sh]-base:>+12.4f} "
              f"{dseed_by_sharp[sh]:>12.4f} {npass[sh]:>7d}/{len(TARGETS)*len(reals)}")

    m = onp.array([mean_by_sharp[s] for s in sharps])
    best = int(onp.argmin(m))
    interior = 0 < best < len(sharps) - 1
    gain = base - m[best]
    dbar = float(onp.nanmean(list(dseed_by_sharp.values())))
    print(f"\n  minimum at sharp = {sharps[best]:g} ({'INTERIOR' if interior else 'AT AN EDGE'})")
    print(f"  improvement over sharp=1: {gain:+.4f}   mean Delta_seed: {dbar:.4f}"
          f"   -> {'smaller than' if abs(gain) < dbar else 'LARGER than'} the error bar")
    if interior and abs(gain) < dbar:
        verdict = ("PASS (interior optimum, improvement within Delta_seed) "
                   "-> keep the default at 1.0; this is a sensitivity result, not a retune")
    elif interior:
        verdict = "PASS (interior optimum) but the gain EXCEEDS Delta_seed -- a retune is indicated"
    else:
        # is the edge trend saturating?
        d_end = abs(m[-1] - m[-2]) if best == len(sharps) - 1 else abs(m[0] - m[1])
        sat = ("saturated" if d_end < dbar else
               "NOT saturated -- the parameterization is wrong, do not extrapolate")
        verdict = (f"EDGE minimum; last step changes the mean by {d_end:.4f} ({sat})")
    print(f"  VERDICT: {verdict}")
    json.dump(dict(mean_by_sharp=mean_by_sharp, dseed_by_sharp=dseed_by_sharp,
                   n_s2b_pass=npass, sharps=sharps, best=sharps[best], interior=interior,
                   gain_vs_1=gain, mean_delta_seed=dbar, verdict=verdict),
              open(OUT / "HS_C_SHARPSCAN_SUMMARY.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT/'HS_C_SHARPSCAN_SUMMARY.json'}")


if __name__ == "__main__":
    main()
