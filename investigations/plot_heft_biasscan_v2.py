"""REALISTIC_HALO_MODEL.md 7.24: HEFT + FoG bias terms vs the likelihood cutoff k_max at the TRUE ICs (production aperiodic
snapshot forward) -- raw basis vs the Lagrangian-orthogonalised basis, and the two stabilisers evaluated on the
orthogonalised forwards (weak priors on the higher-order terms; k^2, k^4 counterterms on the O_delta channel).

    python plot_heft_biasscan_v2.py LABEL RAW_TAG ORTHO_TAG   -> results/heft_biasscan_v2_LABEL.{png,pdf}

Each panel has its own y-axis. c_1 and c_delta are NOT the same parameter in the two bases (the orthogonalised O_delta2,
O_s2 carry their means and O_lap its projection on delta), so compare their k_max-dependence, not their levels.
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
SER = [("raw basis", "#2a78d6", "o"), ("orthogonalised", "#eb6834", "s"),
       ("orthogonalised + priors", "#1baf7a", "^"), ("orthogonalised + k$^2$, k$^4$ counterterms", "#eda100", "D")]


def load(tag):
    return json.loads((RES / f"heft_biasscan_{tag}.json").read_text())


def main(label, raw_tag, ortho_tag):
    R, O = load(raw_tag), load(ortho_tag)
    series = [(R["variants"]["plain"],) + SER[0][1:] + (SER[0][0],),
              (O["variants"]["plain"],) + SER[1][1:] + (SER[1][0],),
              (O["variants"]["prior"],) + SER[2][1:] + (SER[2][0],),
              (O["variants"]["ct"],) + SER[3][1:] + (SER[3][0],)]
    labels = [r"$c_1$", r"$c_\delta$", r"$c_{\delta^2}$", r"$c_{s^2}$", r"$c_{\nabla^2\delta}$ [Mpc$^2/h^2$]",
              r"$f_s$ (FoG satellite fraction)", r"$\sigma_1$ [Mpc/$h$] (FoG width, $a=1$)", r"$\Delta\chi^2$: FoG vs none"]
    fig, axs = plt.subplots(2, 4, figsize=(15.5, 7.2), sharex=True)
    axs = axs.ravel()
    for si, (rows, col, mk, nm) in enumerate(series):
        k = onp.array([r["kmax"] for r in rows]) * (1 + 0.025 * (si - 1.5))     # small horizontal dodge
        c = onp.array([r["c"] for r in rows]); ce = onp.array([r["c_err"] for r in rows])
        vals = [(c[:, i], ce[:, i]) for i in range(5)] + [(onp.array([r["f_s"] for r in rows]), None),
                (onp.array([r["sigma_1"] for r in rows]), onp.array([r["sigma_1_err"] for r in rows])),
                (onp.array([r["dchi2_vs_nofog"] for r in rows]), None)]
        for ax, (y, e) in zip(axs, vals):
            if e is not None:
                ok = onp.isfinite(e)
                ax.errorbar(k[ok], y[ok], e[ok], fmt="none", ecolor=col, elinewidth=1.1, alpha=0.6)
            ax.plot(k, y, "-", color=col, lw=2, marker=mk, ms=6, mec="white", mew=0.9, label=nm)
    for i, ax in enumerate(axs):
        ax.set_title(labels[i], fontsize=10.5, color=INK, loc="left")
        ax.set_xscale("log"); ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=9)
        if i >= 4:
            ax.set_xlabel(r"likelihood cutoff $k_{\max}$ [$h\,$Mpc$^{-1}$]", fontsize=9.5, color=INK2)
    axs[7].axhline(0, color=INK2, lw=1)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle(f"HEFT + FoG bias terms vs likelihood cutoff -- {label}", fontsize=13, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Fit at the TRUE ICs on the production aperiodic snapshot forward (Abacus cube, z = 0.5), plain band "
             "likelihood; c and f_s profiled exactly, sigma_1 on a grid; bars: Fisher 1 sigma at fixed FoG. c_1, c_delta differ "
             f"in meaning between the bases. Priors: N(0, sd) on c_delta2, c_s2, c_lap, sd = {O.get('prior_sd')}.",
             fontsize=8, color=INK2, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"heft_biasscan_v2_{label}.{ext}", dpi=160, facecolor="white")
    print(f"-> {RES / f'heft_biasscan_v2_{label}.png'}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
