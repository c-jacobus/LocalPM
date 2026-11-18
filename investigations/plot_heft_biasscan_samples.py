"""REALISTIC_HALO_MODEL.md 7.24: the standard (raw-basis, no priors, no counterterms) HEFT + FoG bias terms vs the
likelihood cutoff k_max at the TRUE ICs, satellite-poor (LRG, centrals only) and satellite-rich samples overlaid.

    python plot_heft_biasscan_samples.py LRG_TAG SAT_TAG   -> results/heft_biasscan_samples.{png,pdf}
"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parents[1] / "results"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main(lrg, sat, out="heft_biasscan_samples"):
    J0 = json.loads((RES / f"heft_biasscan_{lrg}.json").read_text())
    gauss = J0.get("weight") == "gauss"
    S = [(J0["variants"]["plain"],
          "satellite-poor (LRG, centrals only)", "#2a78d6", "o"),
         (json.loads((RES / f"heft_biasscan_{sat}.json").read_text())["variants"]["plain"],
          "satellite-rich (f$_{\\rm sat}$ = 0.26)", "#eb6834", "s")]
    labels = [r"$c_1$", r"$c_\delta$", r"$c_{\delta^2}$", r"$c_{s^2}$", r"$c_{\nabla^2\delta}$ [Mpc$^2/h^2$]",
              r"$f_s$ (FoG satellite fraction)", r"$\sigma_1$ [Mpc/$h$] (FoG width, $a=1$)", r"$\Delta\chi^2$: FoG vs none"]
    fig, axs = plt.subplots(2, 4, figsize=(15.5, 7.0), sharex=True)
    axs = axs.ravel()
    for si, (rows, nm, col, mk) in enumerate(S):
        k = onp.array([r["kmax"] for r in rows]) * (1 + 0.02 * (si - 0.5))
        c = onp.array([r["c"] for r in rows]); ce = onp.array([r["c_err"] for r in rows])
        vals = [(c[:, i], ce[:, i]) for i in range(5)] + [(onp.array([r["f_s"] for r in rows]), None),
                (onp.array([r["sigma_1"] for r in rows]), onp.array([r["sigma_1_err"] for r in rows])),
                (onp.array([r["dchi2_vs_nofog"] for r in rows]), None)]
        for i, (ax, (y, e)) in enumerate(zip(axs, vals)):
            if i == 5:
                f68 = onp.array([r["f_s_68"] for r in rows])
                ax.fill_between(k, f68[:, 0], f68[:, 1], color=col, alpha=0.15, lw=0)
            if e is not None:
                ok = onp.isfinite(e) & (e < 50)
                ax.errorbar(k[ok], y[ok], e[ok], fmt="none", ecolor=col, elinewidth=1.1, alpha=0.6)
            ax.plot(k, y, "-", color=col, lw=2, marker=mk, ms=6, mec="white", mew=0.9, label=nm)
    for i, ax in enumerate(axs):
        ax.set_title(labels[i], fontsize=10.5, color=INK, loc="left")
        ax.set_xscale("log"); ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=9)
        if i >= 4:
            ax.set_xlabel((r"Gaussian coarse-graining $k_\sigma = 1/R$  [$W = e^{-k^2/k_\sigma^2}$]" if gauss else
                           r"likelihood cutoff $k_{\max}$") + r" [$h\,$Mpc$^{-1}$]", fontsize=9.5, color=INK2)
    axs[6].set_ylim(-2, 16)
    axs[7].set_yscale("symlog", linthresh=10); axs[7].axhline(0, color=INK2, lw=1)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=10)
    fig.suptitle("HEFT + FoG bias terms vs " + ("Gaussian likelihood coarse-graining" if gauss else "likelihood cutoff")
                 + " (standard basis)", fontsize=13, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Fit at the TRUE ICs on the production aperiodic snapshot forward (Abacus ph000 cluster cube, 3x3x3, z = 0.5), "
             + ("Gaussian-coarse-grained likelihood" if gauss else "plain band likelihood") + ", same normalisation (gbar = 1.231) for both samples; c and f_s profiled exactly, sigma_1 on a "
             "grid; bars: Fisher 1 sigma at fixed FoG; f_s shading: Delta chi^2 = 1. Where f_s ~ 0 sigma_1 is unconstrained.",
             fontsize=8, color=INK2, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"{out}.{ext}", dpi=160, facecolor="white")
    print(f"-> {RES / (out + '.png')}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
