"""Is the mass-function failure a SHAPE error, or a single mass-definition OFFSET?

S3.1 fails with a monotonic tilt: the surrogate predicts ~0.46x the true abundance at
4e13 Msun/h and ~3.5x at 2.6e15. A tilt of that shape is exactly what a constant multiplicative
error in the MASS LABEL looks like once it is read as an abundance, because dn/dlnM is steep --
shifting M by a factor alpha moves the curve sideways, and a sideways move on a steep falling
function reads as a large, mass-dependent vertical ratio.

There is a concrete reason to suspect it here rather than invent it after the fact. Three
different mass conventions meet in this comparison and none of them is the same object:

  * SMT's (a, beta, gamma) = (0.707, 0.485, 0.615) is calibrated against spherical-overdensity
    masses;
  * the level masses come from variance-matching a TOP-HAT sigma^2(M) to each level's own
    Gaussian-cascade variance, a mapping with a well-known effective-radius ambiguity;
  * the target is FoF with b = 0.2, which is neither.

So this fits ONE number, `alpha`, by matching the model's abundance to the true one in log-log,
and reports what is left. If a single alpha collapses the ratio, the failure is a calibration
offset and the shape is right; if it does not, the shape is genuinely wrong and no relabelling
saves it. Deliberately NOT a fix being adopted -- alpha is measured and reported, not folded back
into the model, because a mass offset absorbed silently is exactly how a calibration error
survives a suite that is nominally watching for it.
"""
import json
from pathlib import Path

import numpy as onp
from scipy.optimize import minimize_scalar

from hyppm.inference import heft_common as hc
import hs_seed
from hs_c1_s1 import halo_table

RES, BOX = hc.RES_PARTICLE, hc.BOXSIZE
OUT = Path(__file__).resolve().parent.parent / "results"


def main():
    mf = json.load(open(OUT / "HS_MASSFUNC_res512.json"))
    rows = mf["rows"]
    M = onp.array([r["M"] for r in rows])
    dlnM = onp.log(onp.array([r["bin_hi"] for r in rows]) / onp.array([r["bin_lo"] for r in rows]))
    n_model = onp.array([r["n_model"] for r in rows]) / dlnM

    # a finely binned TRUE mass function, so alpha is fit against a curve, not 10 coarse bins
    group_id = hs_seed.load_fof(None)
    tbl = halo_table(group_id, 30)
    mass = tbl["mass"]
    edges = onp.geomspace(mass.min() * 0.999, mass.max() * 1.001, 60)
    cnt, _ = onp.histogram(mass, bins=edges)
    kc = onp.sqrt(edges[:-1] * edges[1:])
    dn = cnt / (BOX ** 3) / onp.log(edges[1:] / edges[:-1])
    good = cnt >= 8
    ln_true = onp.log(dn[good])
    ln_kc = onp.log(kc[good])
    print(f"[true] {mass.size} haloes, fine mass function on {good.sum()} bins "
          f"({kc[good].min():.2e} - {kc[good].max():.2e})", flush=True)

    def resid(ln_alpha):
        # relabel the model's masses by alpha; abundance per ln M is unchanged by a relabel,
        # so only the ABSCISSA moves -- compare at the shifted masses
        lm = onp.log(M) + ln_alpha
        inside = (lm >= ln_kc.min()) & (lm <= ln_kc.max())
        if inside.sum() < 4:
            return 1e6
        pred = onp.interp(lm[inside], ln_kc, ln_true)
        return float(onp.mean((onp.log(n_model[inside]) - pred) ** 2))

    r = minimize_scalar(resid, bounds=(onp.log(0.2), onp.log(5.0)), method="bounded")
    alpha = float(onp.exp(r.x))
    print(f"\n[fit] best single mass offset alpha = {alpha:.4f}  "
          f"(rms in ln n = {onp.sqrt(r.fun):.4f})", flush=True)
    print(f"      before: rms in ln n at alpha=1 = {onp.sqrt(resid(0.0)):.4f}", flush=True)

    lm = onp.log(M) + r.x
    inside = (lm >= ln_kc.min()) & (lm <= ln_kc.max())
    print(f"\n  {'M_l':>11s} {'alpha*M_l':>11s} {'n_model':>11s} {'n_true(aM)':>11s} {'ratio':>8s}")
    ratios = []
    for i in onp.where(inside)[0]:
        nt = float(onp.exp(onp.interp(lm[i], ln_kc, ln_true)))
        ratios.append(n_model[i] / nt)
        print(f"  {M[i]:11.3e} {onp.exp(lm[i]):11.3e} {n_model[i]:11.4e} {nt:11.4e} "
              f"{ratios[-1]:8.3f}")
    ratios = onp.array(ratios)
    worst = float(onp.max(onp.abs(ratios - 1.0)))
    print(f"\n  worst |ratio-1| after a single mass relabel: {worst:.3f}  "
          f"(gate S3.1 asks <= 0.25)  {'PASS' if worst <= 0.25 else 'STILL FAILS'}")
    print(f"  worst |ratio-1| before:                     "
          f"{max(abs(r['ratio']-1) for r in rows):.3f}")

    res = dict(alpha=alpha, rms_ln_n=float(onp.sqrt(r.fun)),
               rms_ln_n_alpha1=float(onp.sqrt(resid(0.0))),
               worst_after=worst,
               worst_before=float(max(abs(rr["ratio"] - 1) for rr in rows)),
               ratios_after=ratios.tolist(),
               M_used=M[inside].tolist(),
               fine_mass=kc[good].tolist(), fine_dn=dn[good].tolist())
    p = OUT / "HS_MASSFUNC_OFFSET_res512.json"
    json.dump(res, open(p, "w"), indent=2, default=float)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
