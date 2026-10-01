"""The halo mass function as raw curves, in the KALEIDO `Stat_Plots` panel's own form, against the
definition-matched truth.

Same grammar as that notebook's mass-function panel -- log `dn/dlog10 M` against `log10 M`, the
N-body target dotted underneath and the model solid on top in the same colour, a colour-square
legend for the series and a line legend for which is which, `figsize = (5, 3)`. The colour axis
carries the realisation, because this model has one output epoch and two realisations.

The N-body curve is the spherical-overdensity catalogue at `Delta_vir = 326` (sec 48) -- the object
the SC barrier `B = delta_c` actually describes. FoF at `b = 0.2`, which every mass function before
sec 48 was scored against, is drawn faint and grey for reference: the gap between it and the SO
curve is the halo-definition mismatch, and it is the gap the model was charged for until sec 48.
Poisson bars on the SO curve.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator

import hs_plot_statplots_style as SP


def main():
    mf = json.load(open(SP.OUT / "HS_MASSFUNC_SEEDS_sc.json"))["results"]
    fig = plt.figure(figsize=(5, 3), dpi=300)
    ax = fig.add_subplot(111)
    seeds = [2, 1]
    for idx, s in enumerate(seeds):
        r = mf[str(s)]
        so = json.load(open(SP.OUT / f"HS_SO_MASSFUNC_real{s}_b0.164.json"))
        c = SP.COL[idx + 2]
        lM = np.log10(np.array(r["M"]))
        dl = np.array(r["dlog10M"])
        wt, wm = (2.6, 2.4) if idx == 0 else (1.4, 1.4)     # both seeds visible where they coincide
        # reference: the FoF b = 0.2 catalogue the model used to be scored against
        ax.semilogy(lM, np.array(r["dndlog10M_truth"]), color="0.72", lw=1.1, ls=":", zorder=0)
        n_so = np.array(so["n_so"]) / dl
        N = np.array(so["N_SO"], dtype=float)
        ax.errorbar(lM, n_so, yerr=n_so / np.sqrt(np.maximum(N, 1.0)), color=c, lw=wt, ls=":",
                    alpha=0.9, zorder=1 + 2 * idx, elinewidth=0.9, capsize=1.6)
        ax.semilogy(lM, np.array(r["dndlog10M_model"]), color=c, lw=wm, ls="-",
                    zorder=2 + 2 * idx)

    ax.set_xlabel(r"$\log_{10}(M \; [h^{-1} M_\odot])$")
    ax.set_ylabel(r"$\mathrm{d}n\,/\,\mathrm{d}\log_{10}M \quad "
                  r"[h^3 \, \mathrm{Mpc}^{-3} \, \mathrm{dex}^{-1}]$")
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.set_yscale("log")
    ax.set_ylim([1e-7, 1e-3])
    ax.set_xlim([13.45, 15.5])
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.set_title("Halo Mass Distribution")

    leg = ax.legend(handles=[Line2D([0], [0], color=SP.COL[i + 2], marker="s", ls="None",
                                    markersize=6, label=f"seed {s}") for i, s in enumerate(seeds)],
                    frameon=False, loc="lower left")
    ax.add_artist(leg)
    ax.legend(handles=[
        Line2D([0], [0], color="k", ls="-", lw=2.0, label="Collapse surrogate"),
        Line2D([0], [0], color="0.4", ls=":", lw=2.0, label=r"N-Body (SO, $\Delta_{\rm vir}$)"),
        Line2D([0], [0], color="0.72", ls=":", lw=1.1, label=r"N-Body (FoF, $b=0.2$)"),
    ], frameon=False, loc="upper right", fontsize=9.5)
    for ext in ("png", "pdf"):
        fig.savefig(SP.FIG / f"hs_hmf_so_prd.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"wrote {SP.FIG / 'hs_hmf_so_prd.png'}")
    for s in seeds:
        so = json.load(open(SP.OUT / f"HS_SO_MASSFUNC_real{s}_b0.164.json"))
        print(f"  seed {s}: mean(model/SO) = {so['mean_ratio_fit']:.3f}, slope err "
              f"{so['slope_err']:+.4f}, N_SO = {so['n_halo_so']}")


if __name__ == "__main__":
    main()
