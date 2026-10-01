"""Fingers of God, scored: the collapse operators' share of HEFT's residual power, in real space
and in redshift space, plus the ablation that isolates what the MASS LABEL buys.

Three curves, and the third is the one that carries the argument:

  * real space -- the baseline improvement, with no velocities involved at all;
  * redshift space, per-level width -- each collapse level smeared by its own mass's missing
    dispersion, taken from the measured table, no free parameter;
  * redshift space, ONE width -- the identical operators smeared by HEFT's own single best-fit
    global width instead. Same basis, same fit, same everything: the only difference is whether
    the FoG width is allowed to depend on mass.

The gap between the last two is the mass label's contribution to redshift-space accuracy,
separated from the collapse operators' contribution to spatial structure. Without that ablation
the two are confounded, and a reader could reasonably attribute all of the redshift-space gain to
the extra operators rather than to what makes them mass-resolved.

Env: HS_TAG (run suffix).
"""
import json
import os
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12, "axes.labelsize": 14.5, "axes.titlesize": 13,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.edgecolor": "black", "axes.linewidth": 1.2, "savefig.facecolor": "white",
    "axes.facecolor": "white", "text.color": "black", "legend.frameon": False,
    "mathtext.fontset": "cm",
})

TAG = os.environ.get("HS_TAG", "_real2_raw_pwhessian")
OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
FIG = Path("/global/u1/c/cjacobus/LocalPM/results")


def main():
    d = json.load(open(OUT / f"HS_RSD_FOG_res512{TAG}.json"))
    R = d["results"]
    sg = R["rsd"]["sigma_fog_heft"]
    k = onp.array(R["real"]["H"]["k"])
    k_nyq = onp.pi * 512 / 1000.0
    ok = (k > 2 * onp.pi / 1000.0) & (k < k_nyq)

    def ratio(space, key):
        return (onp.array(R[space][key]["P_err"])
                / onp.maximum(onp.array(R[space]["H"]["P_err"]), 1e-300))

    fig, ax = plt.subplots(1, 2, figsize=(13.0, 6.1))
    fig.subplots_adjust(left=0.068, right=0.988, top=0.80, bottom=0.115, wspace=0.185)

    a = ax[0]
    a.axhline(1.0, color="0.55", lw=1.0, ls=(0, (1, 2)))
    a.semilogx(k[ok], ratio("real", "HC")[ok], color="#0072B2", lw=2.4, ls="-",
               label="real space")
    a.semilogx(k[ok], ratio("rsd", "HC")[ok], color="#D55E00", lw=2.6, ls="-",
               label="redshift space, per-level $\\sigma_{\\rm FoG}(M_\\ell)$")
    a.semilogx(k[ok], ratio("rsd", "HC_flat")[ok], color="#E69F00", lw=2.1,
               ls=(0, (5, 2)),
               label="redshift space, ONE global $\\sigma_{\\rm FoG}$")
    a.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
    a.set_ylabel(r"$P_{\rm err}^{\rm HEFT+collapse}\ /\ P_{\rm err}^{\rm HEFT}$")
    a.set_title("(a)  Collapse operators' share of HEFT's residual", loc="left", pad=7)
    a.legend(loc="lower left", fontsize=11)
    a.axvspan(0.4, k_nyq, color="0.93", zorder=0, lw=0)
    a.text(0.62, a.get_ylim()[1], " ", fontsize=1)

    b = ax[1]
    b.axhline(1.0, color="0.55", lw=1.0, ls=(0, (1, 2)))
    for space, col, lab in (("real", "#0072B2", "real space"),
                            ("rsd", "#D55E00", "redshift space")):
        b.semilogx(k[ok], onp.array(R[space]["H"]["r"])[ok], color=col, lw=2.2, ls=(0, (5, 2)),
                   label=f"HEFT, {lab}")
        b.semilogx(k[ok], onp.array(R[space]["HC"]["r"])[ok], color=col, lw=2.6, ls="-",
                   label=f"HEFT $+$ collapse, {lab}")
    b.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
    b.set_ylabel(r"$r(k)$  vs the true halo field")
    b.set_title("(b)  Cross-correlation with the truth", loc="left", pad=7)
    b.legend(loc="lower left", fontsize=10.5)
    b.axvspan(0.4, k_nyq, color="0.93", zorder=0, lw=0)

    for a_ in ax:
        a_.set_xlim(2 * onp.pi / 1000.0 * 0.95, k_nyq * 1.05)
        a_.text(0.75, 0.035, "$k > 0.4$", transform=a_.transAxes, fontsize=10.5, color="0.4")

    fig.suptitle("Fingers of God: what a per-mass velocity dispersion buys at $k > 0.4$",
                 fontsize=14.5, y=0.968)
    fig.text(0.068, 0.908,
             f"Truth is Quijote's own halo members with their own velocities. The PM carries only "
             f"36-68% of the true intra-halo dispersion, so both methods must add the rest:\n"
             f"HEFT with one global width (best fit {sg:.0f} $h^{{-1}}$Mpc), the surrogate with "
             f"each level's own 2.5-8.2 $h^{{-1}}$Mpc and no free parameter.",
             fontsize=10.8, color="0.28", linespacing=1.5, va="top")
    p = FIG / f"hs_rsd_fog{TAG}.png"
    fig.savefig(p, dpi=185)
    plt.close(fig)
    print(f"wrote {p}", flush=True)


if __name__ == "__main__":
    main()
