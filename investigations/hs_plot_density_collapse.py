"""The halo density field with the collapse correction, and its spectral errors, in the KALEIDO
`Stat_Plots` house style.

Top: the density of FoF halo members in a 250 h^-1 Mpc window of a 20 h^-1 Mpc slab, beside what
HEFT predicts for it, what HEFT predicts once the halo-collapse operators are added, and what the
collapse operators predict on their own -- one shared asinh colour scale, so the four are compared
like for like. Bottom: the same three models' spectral errors against the truth, in that notebook's
combined-spectrum layout -- `Delta P/P` on the left, `r^2` on the right with its axis on the right,
HEFT drawn as the notebook draws its baseline (grey, dashed).
"""
import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import hs_plot_statplots_style as SP     # the shared house style: rcParams, colours, helpers

TAG = os.environ.get("HS_TAG", "_real2_raw_pwhessian_sc")
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
A = 3.0
CROP = 250.0


def stretch(d):
    return np.arcsinh(d / A)


def main():
    z = np.load(CACHE / f"density_collapse_slabs{TAG}.npz")
    R = json.load(open(SP.OUT / f"HS_DENSITY_COLLAPSE{TAG}.json"))["results"]
    n = int(round(CROP / float(z["dx"])))
    sl = (slice(0, n), slice(0, n))
    ref = stretch(z["truth"][sl])
    vmin, vmax = float(np.percentile(ref, 1.0)), float(np.percentile(ref, 99.9))

    arms = [("H", "HEFT", None), ("HC", r"HEFT $+$ Collapse", SP.COL[1]),
            ("C", "Collapse", SP.COL[3])]
    fig = plt.figure(figsize=(12.4, 7.6), dpi=300)
    top = fig.add_gridspec(1, 4, left=0.06, right=0.925, top=0.965, bottom=0.555, wspace=0.05)
    bot = fig.add_gridspec(1, 2, left=0.075, right=0.915, top=0.445, bottom=0.075, wspace=0.03)

    im = None
    for j, (key, lab) in enumerate([("truth", "N-Body (FoF members)"), ("H", "HEFT"),
                                     ("HC", r"HEFT $+$ Collapse"), ("C", "Collapse")]):
        a = fig.add_subplot(top[j])
        im = a.imshow(stretch(z[key][sl]).T, origin="lower", cmap="magma", vmin=vmin, vmax=vmax,
                      interpolation="nearest", extent=[0, CROP, 0, CROP])
        a.set_title(lab, pad=6)
        a.set_xticks([0, 100, 200])
        a.set_yticks([0, 100, 200])
        a.set_xlabel(r"$y \quad [h^{-1}\,\mathrm{Mpc}]$", fontsize=12)
        if j == 0:
            a.set_ylabel(r"$z \quad [h^{-1}\,\mathrm{Mpc}]$", fontsize=12)
        else:
            a.set_yticklabels([])
        a.tick_params(which="both", direction="in", top=True, right=True, colors="white",
                      labelcolor="black")
    cax = fig.add_axes([0.932, 0.555, 0.012, 0.41])
    fig.colorbar(im, cax=cax).set_label(r"${\rm asinh}(\delta_h/%.0f)$" % A)

    ax = [fig.add_subplot(bot[0]), fig.add_subplot(bot[1])]
    for key, lab, c in arms:
        d = R[key if key != "HC" else "H+C"]
        k = np.array(d["k"])
        Pm, Pt, r = np.array(d["P_model"]), np.array(d["P_target"]), np.array(d["r"])
        ok = SP.kok(k, d["n_modes"]) & (Pt > 0) & np.isfinite(r)
        kw = SP.BASE if c is None else dict(color=c, lw=2.4 if key == "C" else 2.0, ls="-")
        ax[0].semilogx(k[ok], 100 * (Pm / Pt - 1)[ok], **kw)
        ax[1].semilogx(k[ok], (r ** 2)[ok], **kw)
    ax[0].axhline(0.0, **SP.REF)
    ax[1].axhline(1.0, **SP.REF)
    for a in ax:
        SP.style_k(a)
    ax[0].set_ylabel(r"$\Delta P(k)\,/\,P_{\rm N\!-\!Body}(k) \quad [\%]$")
    ax[0].set_ylim(-40, 8)
    ax[1].set_ylabel(r"$r^2(k) \equiv P_\times^2(k)\,/\,[P_{\rm N\!-\!Body}(k)\,P_{\rm Model}(k)]$",
                     fontsize=12)
    ax[1].set_ylim(0.7, 1.01)
    SP.right_axis(ax[1])
    ax[0].legend(handles=[Line2D([0], [0], color=SP.COL[3], lw=2.4, label="with Collapse"),
                          Line2D([0], [0], **SP.BASE, label="HEFT alone")],
                 frameon=False, loc="lower left")
    SP.colour_legend(ax[1], [("0.55", "HEFT"), (SP.COL[1], r"HEFT $+$ Collapse"),
                             (SP.COL[3], "Collapse")], "lower left")
    for ext in ("png", "pdf"):
        fig.savefig(SP.FIG / f"hs_density_collapse_prd.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"wrote {SP.FIG / 'hs_density_collapse_prd.png'}")
    for key in ("H", "H+C", "C"):
        d = R[key]
        k = np.array(d["k"])
        for q in (0.1, 0.2, 0.4, 0.8):
            i = int(np.argmin(abs(k - q)))
            print(f"  {key:<4s} k={k[i]:.3f}  dP/P={100*(d['P_model'][i]/d['P_target'][i]-1):+6.1f}%  "
                  f"r2={d['r'][i]**2:.4f}")


if __name__ == "__main__":
    main()
