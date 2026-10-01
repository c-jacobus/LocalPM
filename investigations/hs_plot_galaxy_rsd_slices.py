"""Galaxy slices, real and redshift space, for each basis on its own and together.

Eight panels, one shared colour scale, an asinh stretch (linear through zero so voids render,
logarithmic in the tail so knots do not saturate). The line of sight is VERTICAL and the slab is
thin along a transverse axis, so the Fingers of God stay in the image plane instead of being
averaged out of it.

Down a column: the only change is real space to redshift space.
Across a row: the only change is the basis -- the HOD galaxy target, HEFT's five operators, the
ten collapse operators ALONE, and the two together.

Each model panel carries its own `1 - r(k=0.4)` against the target in that space, which is the
quantity the eye cannot judge from a slice.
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
    "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12.5,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.edgecolor": "black", "axes.linewidth": 1.1, "savefig.facecolor": "white",
    "axes.facecolor": "white", "text.color": "black", "mathtext.fontset": "cm",
})
TAG = os.environ.get("HS_TAG", "_real2_raw_pwhessian_sc")
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
FIG = Path("/global/u1/c/cjacobus/LocalPM/results")
A = 3.0
CROP = 250.0


def stretch(d):
    return onp.arcsinh(d / A)


def main():
    z = onp.load(CACHE / f"galrsd_slabs{TAG}.npz")
    res = json.load(open(OUT / f"HS_GALRSD{TAG}.json"))
    R = res["results"]
    dx = float(z["dx"])
    n = int(round(CROP / dx))
    sl = (slice(0, n), slice(0, n))
    ref = stretch(z["real_target"][sl])
    vmin, vmax = float(onp.percentile(ref, 1.0)), float(onp.percentile(ref, 99.9))

    cols = [("target", "HOD galaxies\n(Quijote phase space)"),
            ("H", "HEFT alone\n(5 operators)"),
            ("C", "Collapse alone\n(10 operators)"),
            ("HC", "HEFT $+$ collapse\n(15 operators)")]
    rows = [("real", "real space"), ("rsd", "redshift space")]

    fig, ax = plt.subplots(2, 4, figsize=(15.0, 8.6))
    fig.subplots_adjust(left=0.068, right=0.905, top=0.760, bottom=0.062, wspace=0.07, hspace=0.09)
    im = None
    for i, (rk, rlab) in enumerate(rows):
        kk = onp.asarray(R[rk]["H"]["k"])
        i4 = int(onp.argmin(abs(kk - 0.4)))
        for j, (ck, clab) in enumerate(cols):
            a = ax[i, j]
            im = a.imshow(stretch(z[f"{rk}_{ck}"][sl]).T, origin="lower", cmap="magma",
                          vmin=vmin, vmax=vmax, interpolation="nearest",
                          extent=[0, CROP, 0, CROP])
            a.set_xticks([0, 50, 100, 150, 200, 250])
            a.set_yticks([0, 50, 100, 150, 200, 250])
            if i == 0:
                a.set_title(clab, pad=7, fontsize=11.8, linespacing=1.4)
            if j == 0:
                a.set_ylabel(f"{rlab}\n" + r"$z\ [h^{-1}{\rm Mpc}]$  (line of sight)")
            else:
                a.set_yticklabels([])
            if i == 1:
                a.set_xlabel(r"$y\ [h^{-1}{\rm Mpc}]$")
            else:
                a.set_xticklabels([])
            if ck != "target":
                a.text(0.035, 0.965, f"$1-r(0.4) = {1-R[rk][ck]['r'][i4]:.3f}$",
                       transform=a.transAxes, color="white", fontsize=10.5, va="top")
        if rk == "rsd":
            ax[i, 1].text(0.035, 0.05,
                          f"one global $\\sigma_{{\\rm FoG}} = {R[rk]['sigma_fog_heft']:.0f}$"
                          " $h^{-1}$Mpc\n(best of a scan)", transform=ax[i, 1].transAxes,
                          color="white", fontsize=10, va="bottom", linespacing=1.35)
            gh0 = R[rk].get("gamma_head", 1.0)
            ax[i, 2].text(0.035, 0.05, "per-level $\\sigma_{\\rm FoG}(M_\\ell)$\n"
                          + (f"$\\times\\sqrt{{f_{{\\rm sat}}}}={gh0:.2f}$, not fitted"
                             if abs(gh0 - 1.0) > 1e-6 else "as measured, not fitted"),
                          transform=ax[i, 2].transAxes,
                          color="white", fontsize=10, va="bottom", linespacing=1.35)
    cax = fig.add_axes([0.917, 0.062, 0.017, 0.698])
    fig.colorbar(im, cax=cax).set_label(r"${\rm asinh}(\delta_g/%.0f)$" % A)

    gb = R["rsd"]["gamma_opt"]
    gh = R["rsd"].get("gamma_head", 1.0)
    fsat = res["meta"].get("f_sat")
    gtxt = (f"$\\gamma = \\sqrt{{f_{{\\rm sat}}}} = {gh:.2f}$"
            if abs(gh - 1.0) > 1e-6 else "the measured table as-is")
    fig.suptitle("The galaxy field in real and redshift space: each basis alone, and together",
                 fontsize=14.5, y=0.972)
    fig.text(0.068, 0.915,
             "A 250 $h^{-1}$Mpc window on a 20 $h^{-1}$Mpc slab taken ACROSS the line of sight, so "
             "the smearing stays in the image plane; one colour scale in all eight panels. The "
             "target is a Zheng HOD on\nQuijote's own halos, each galaxy's velocity taken from "
             "its halo's own members. Collapse-alone says whether the surrogate needs HEFT at "
             f"all; its redshift-space widths are the\nper-level table scaled by {gtxt}, which is "
             f"not fitted -- the sample is {100*(1-fsat):.0f}% centrals, which carry no "
             "intra-halo dispersion, so a halo-member table over-smears it."
             if abs(gh - 1.0) > 1e-6 else
             "A 250 $h^{-1}$Mpc window on a 20 $h^{-1}$Mpc slab taken ACROSS the line of sight, so "
             "the smearing stays in the image plane; one colour scale in all eight panels.\n"
             "The target is a Zheng HOD on Quijote's own halos, with each galaxy's velocity from "
             "its halo's own members. Collapse-alone is the arm that says whether the surrogate "
             "needs HEFT at all;\nits redshift-space widths here are the halo-member table as "
             f"measured, which for a galaxy sample OVER-smears -- the scan's own optimum is "
             f"$\\gamma = {gb:.2f}$.",
             fontsize=10.5, color="0.28", linespacing=1.5, va="top")
    p = FIG / f"hs_galaxy_rsd_slices{TAG}.png"
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print(f"wrote {p}")

    for rk in ("real", "rsd"):
        kk = onp.asarray(R[rk]["H"]["k"])
        print(f"\n  {rk}:  sigma_FoG(HEFT) = {R[rk]['sigma_fog_heft']}, "
              f"gamma_opt = {R[rk]['gamma_opt']}, cond C = {R[rk]['cond']['C']:.3e}")
        print("   k      P_err H     P_err C     P_err HC    r H      r C      r HC")
        for kq in (0.1, 0.2, 0.4, 0.62, 0.8):
            i = int(onp.argmin(abs(kk - kq)))
            print(f"  {kk[i]:.3f} {R[rk]['H']['P_err'][i]:10.2f} {R[rk]['C']['P_err'][i]:11.2f} "
                  f"{R[rk]['HC']['P_err'][i]:11.2f}  {R[rk]['H']['r'][i]:7.4f} "
                  f"{R[rk]['C']['r'][i]:8.4f} {R[rk]['HC']['r'][i]:8.4f}")
        print("   gamma scan:", {float(k): round(v, 1) for k, v in R[rk]["gamma_scan"].items()})


if __name__ == "__main__":
    main()
