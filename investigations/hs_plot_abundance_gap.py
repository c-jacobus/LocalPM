"""The abundance gap, as a function of what the TRUTH's halos are defined to be.

Left: the mass function itself, in the `Stat_Plots` house style -- the model solid, and the same
FoF catalogue re-linked at three lengths dotted. Right: the ratio, which is where the question
actually lives, with the standard Warren et al. (2006) FoF sampling correction shown dashed
alongside each uncorrected curve.

Neither axis touches the model. `b = 0.164` is `b_vir` for Bryan-Norman `Delta_vir = 326` at this
cosmology and the Warren factor `N(1 - N^-0.6)` has no free parameter, so every curve here is a
definition, not a fit.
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
    "mathtext.fontset": "cm", "axes.labelsize": 13, "axes.titlesize": 13,
    "legend.fontsize": 9.5, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.linewidth": 1.2,
})

SEED = int(os.environ.get("HS_REAL", 2))
OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
FIG = Path("/global/u1/c/cjacobus/LocalPM/results")
ORDER = ["b0.2", "b0.18", "b0.164"]
LAB = {"b0.2": r"$b=0.200$", "b0.18": r"$b=0.180$", "b0.164": r"$b=0.164$  ($b_{\rm vir}$)"}


def main():
    d = json.load(open(OUT / "HS_ABUNDANCE_GAP_sc.json"))["results"][str(SEED)]
    lM = onp.log10(onp.array(d["M"]))
    n_mod = onp.array(d["n_model"])
    lv = d["level"]
    dlog = json.load(open(OUT / "HS_MASSFUNC_SEEDS_sc.json"))["results"][str(SEED)]["dlog10M"]
    dlog = onp.array(dlog)
    fitmask = onp.array([l in d["fit_levels"] for l in lv])
    rows = d["rows"]
    keys = [k for k in ORDER if k in rows]
    colors = cmap_ph(onp.linspace(0.1, 0.9, 5))

    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.6), dpi=300)
    fig.subplots_adjust(left=0.078, right=0.985, top=0.855, bottom=0.165, wspace=0.265)

    so = None
    sp = OUT / f"HS_SO_MASSFUNC_real{SEED}_b0.164.json"
    if sp.exists():
        so = json.load(open(sp))

    a = ax[0]
    for i, k in enumerate(keys):
        a.semilogy(lM, onp.array(rows[k]["n_truth"]) / dlog, color=colors[i + 1], lw=1.8,
                   ls=":", alpha=0.9, zorder=1)
    if so is not None:
        a.semilogy(lM, onp.array(so["n_so"]) / dlog, color="#332288", lw=2.0, ls="-.",
                   zorder=2, alpha=0.95)
    a.semilogy(lM, n_mod / dlog, color="k", lw=2.0, ls="-", zorder=3)
    a.set_xlabel(r"$\log_{10}(M \; [h^{-1} M_\odot])$")
    a.set_ylabel(r"$\mathrm{d}n\,/\,\mathrm{d}\log_{10}M$")
    a.set_xlim(13.4, 15.5)
    a.set_ylim(1e-7, 1e-3)
    a.set_title("(a)  Mass function vs halo definition", loc="left", pad=6)
    a.legend(handles=[Line2D([0], [0], color="k", lw=2.0, label="Collapse surrogate")] +
             [Line2D([0], [0], color=colors[i + 1], lw=1.8, ls=":", label="FoF  " + LAB[k])
              for i, k in enumerate(keys)] +
             ([Line2D([0], [0], color="#332288", lw=2.0, ls="-.",
                      label=r"SO  $\Delta_{\rm vir}=326$")] if so is not None else []),
             frameon=False, loc="lower left")

    b = ax[1]
    b.axhline(1.0, color="0.45", lw=1.1, zorder=1)
    b.fill_between([13.3, 15.6], 0.9, 1.1, color="0.90", lw=0, zorder=0)
    for i, k in enumerate(keys):
        b.plot(lM, rows[k]["ratio"], color=colors[i + 1], lw=2.0, ls="-", marker="o", ms=3.5,
               zorder=3)
        kw = k + "_warren"
        if kw in rows:
            b.plot(lM, rows[kw]["ratio"], color=colors[i + 1], lw=1.5, ls=(0, (4, 2)),
                   alpha=0.9, zorder=2)
    if so is not None:
        b.plot(lM, so["ratio"], color="#332288", lw=2.4, ls="-.", marker="D", ms=3.5, zorder=4)
    b.set_xlabel(r"$\log_{10}(M \; [h^{-1} M_\odot])$")
    b.set_ylabel(r"$n_{\rm model}\,/\,n_{\rm truth}$")
    b.set_xlim(13.4, 15.5)
    b.set_ylim(0.4, 3.0)
    b.set_title("(b)  Definition-matched, the gap closes", loc="left", pad=6)
    b.legend(handles=[
        Line2D([0], [0], color="0.35", lw=2.0, ls="-", marker="o", ms=3.5, label="FoF mass"),
        Line2D([0], [0], color="0.35", lw=1.5, ls=(0, (4, 2)), label="$+$ Warren $N(1-N^{-0.6})$"),
    ] + ([Line2D([0], [0], color="#332288", lw=2.4, ls="-.", marker="D", ms=3.5,
                 label=r"SO $\Delta_{\rm vir}$ (definition-matched)")] if so is not None else []),
        frameon=False, loc="upper left")
    if so is not None:
        txt_so = f"SO $\\Delta_{{\\rm vir}}$: {so['mean_ratio_fit']:.3f}\n"
    else:
        txt_so = ""
    txt = "\n".join(
        f"{LAB[k].split('  ')[0]}: {rows[k]['mean_ratio_fit']:.3f}"
        + (f" / {rows[k+'_warren']['mean_ratio_fit']:.3f}" if k + "_warren" in rows else "")
        for k in keys)
    b.text(0.035, 0.62, "mean over $10^{13.6}$-$10^{15}$\n(FoF / $+$Warren):\n" + txt
           + "\n" + txt_so,
           transform=b.transAxes, ha="left", va="top", fontsize=9, color="0.2", linespacing=1.4)

    fig.suptitle("The abundance gap is a halo definition, not a model deficit", fontsize=13.5, y=0.975)
    p = FIG / f"hs_abundance_gap_real{SEED}.png"
    fig.savefig(p, bbox_inches="tight", dpi=300)
    fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
