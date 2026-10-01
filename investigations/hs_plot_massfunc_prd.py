"""Halo mass function, model against FoF truth, in the KALEIDO `Stat_Plots` house style.

Same figure grammar as that notebook's mass-function panel -- log-log `dn/dlog10 M`, one colour per
series, the N-body target dotted underneath and the model solid on top, a marker legend for the
series and a line legend for which is which. What the colour axis carries is different because
this model has one output epoch, not several: it is the REALISATION, so the figure shows the
seed-to-seed scatter of both the truth and the model side by side, which is the thing a
single-seed mass function cannot tell you.

Poisson bars on the FoF curves are the one addition to the borrowed style, and they earn their
place: the top two levels hold a few hundred and a few tens of halos, and without the bars the eye
reads their scatter as a model defect.

Env: HS_BARRIER (default sc).
"""
import json
import os
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator

try:
    import cmocean
    cmap_ph = cmocean.cm.phase
except ImportError:
    cmap_ph = plt.get_cmap("twilight")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.linewidth": 1.2,
})

BAR = os.environ.get("HS_BARRIER", "sc")
OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
FIG = Path("/global/u1/c/cjacobus/LocalPM/results")


def main():
    d = json.load(open(OUT / f"HS_MASSFUNC_SEEDS_{BAR}.json"))
    R = d["results"]
    seeds = [s for s in d["meta"]["seeds"]]
    colors = cmap_ph(onp.linspace(0.1, 0.9, 5))

    fig = plt.figure(figsize=(5, 3), dpi=300)
    ax = fig.add_subplot(111)

    for idx, s in enumerate(seeds):
        r = R[str(s)]
        c = colors[idx + 2]
        lM = onp.log10(onp.array(r["M"]))
        mod = onp.array(r["dndlog10M_model"])
        tru = onp.array(r["dndlog10M_truth"])
        N = onp.array(r["N_FoF"], dtype=float)
        # the two realisations very nearly coincide, which is the point -- draw the first
        # thick and the second thin so both stay visible instead of one hiding the other
        wt, wm = (2.8, 3.0) if idx == 0 else (1.3, 1.4)
        ax.errorbar(lM, tru, yerr=tru / onp.sqrt(onp.maximum(N, 1.0)), color=c, linewidth=wt,
                    linestyle=":", alpha=0.85, zorder=1 + 2 * idx, elinewidth=0.9, capsize=1.6)
        ax.semilogy(lM, mod, color=c, linewidth=wm, linestyle="-", zorder=2 + 2 * idx)

    ax.set_xlabel(r"$\log_{10}(M \; [h^{-1} M_\odot])$")
    ax.set_ylabel(r"$\mathrm{d}n\,/\,\mathrm{d}\log_{10}M \quad "
                  r"[h^3 \, \mathrm{Mpc}^{-3} \, \mathrm{dex}^{-1}]$")
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    s_handles = [Line2D([0], [0], color=colors[i + 2], marker="s", linestyle="None",
                        markersize=6, label=f"seed {s}") for i, s in enumerate(seeds)]
    leg_s = ax.legend(handles=s_handles, frameon=False, loc="lower left")
    ax.add_artist(leg_s)
    ax.legend(handles=[
        Line2D([0], [0], color="k", linestyle="-", linewidth=2.2, label="Collapse surrogate"),
        Line2D([0], [0], color="0.55", linestyle=":", linewidth=2.2, label="N-Body (FoF)"),
    ], frameon=False, loc="upper right")

    ax.set_yscale("log")
    ax.set_ylim([1e-7, 1e-3])
    ax.set_xlim([13.4, 15.5])
    ax.set_title("Halo Mass Distribution")

    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        p = FIG / f"hs_massfunc_prd_{BAR}.{ext}"
        fig.savefig(p, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"wrote {FIG / f'hs_massfunc_prd_{BAR}.png'}")

    print("\n  logM    seed  n_model      n_truth      ratio    N_FoF")
    for s in seeds:
        r = R[str(s)]
        for i, M in enumerate(r["M"]):
            print(f"  {onp.log10(M):.3f}  {s:>4d}  {r['dndlog10M_model'][i]:.4e}  "
                  f"{r['dndlog10M_truth'][i]:.4e}  {r['n_model'][i]/r['n_truth'][i]:6.3f}  "
                  f"{r['N_FoF'][i]:>6d}")
    if len(seeds) == 2:
        a, b = (R[str(seeds[0])], R[str(seeds[1])])
        for key, lab in (("dndlog10M_truth", "truth"), ("dndlog10M_model", "model")):
            u, v = onp.array(a[key]), onp.array(b[key])
            print(f"  seed-to-seed |ratio-1| ({lab}): "
                  + " ".join(f"{abs(x/y-1):.3f}" for x, y in zip(u, v)))
    if "verify_vs_H3" in R:
        print(f"  [verify] vs cached H3: {R['verify_vs_H3']}")


if __name__ == "__main__":
    main()
