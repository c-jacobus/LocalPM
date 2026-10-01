"""LAGRANGIAN_HALO_SURROGATE v3 -- the configuration ablation in one figure.

The session's result is an ORDERING, not a single number, and the two halves of it are different
in kind. Deleting v3 sec 3.5's mean-shift centroid and sec 3.1's per-level `Psi` cascade -- the
two most expensive pieces of the construction -- buys a modest accuracy gain along with a 3-4x
cost reduction. Adding a peak condition the document does not contain is what actually recovers
the two mass targets that had always failed S2b. This plots both on the gate's own quantity.

Honest about the low-k end rather than cropping it: the three lowest bins hold 6/12/8 modes
(FKP `sigma_P/P` = 0.58/0.41/0.50) and are shaded, because the single S2a violation in the whole
ablation lands in the 6-mode bin and does not reproduce in a second realization.

Colour is assigned per CONFIGURATION in a fixed order (never cycled) from the same CVD-validated
Okabe-Ito subset the other figures in this series use -- worst adjacent deutan `Delta E = 11.0`,
normal-vision `24.2` -- and each carries a distinct dash pattern, so identity never rests on hue
alone. One y-scale per panel; no dual axes.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 15,
    "axes.titlesize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "black",
    "legend.frameon": False,
    "mathtext.fontset": "cm",
})

OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
FIG = Path("/global/u1/c/cjacobus/LocalPM/results")

# fixed order: the ablation as it was actually walked
CONFIGS = [
    ("v3 sec 3.5 as written",        "",               "#0072B2", "-",         1.9),
    (r"$-$ mean-shift centroid",     "_v1",            "#E69F00", (0, (1, 1.6)), 2.0),
    (r"$-$ per-level $\Psi$ cascade","_raw",           "#009E73", (0, (5, 2)), 2.1),
    (r"$+$ Hessian peak weight",     "_raw_pwhessian", "#D55E00", "-",         2.7),
]
TARGETS = [("T_HEFT", r"$M \geq 3.3\times10^{13}\,M_\odot/h$ -- the ladder's own mass range"),
           ("T13",    r"$10^{13}\!-\!10^{14}\,M_\odot/h$ -- extends below the ladder's core")]
REQ = {0.40: 0.90, 0.62: 0.80, 0.80: 0.80}
K_FEW_MODE = 0.01256   # upper edge of the 8-mode bin; below this, FKP sigma_P/P >= 0.40


def main():
    fig, ax = plt.subplots(1, 2, figsize=(13.0, 6.5))
    fig.subplots_adjust(wspace=0.17, left=0.068, right=0.988, top=0.757, bottom=0.205)
    k_nyq = onp.pi * 512 / 1000.0

    handles = labels = None
    for j, (tag, ttl) in enumerate(TARGETS):
        a = ax[j]
        a.axvspan(2 * onp.pi / 1000.0, K_FEW_MODE, color="0.90", zorder=0, lw=0)
        a.axhline(1.0, color="0.5", lw=1.0, ls=(0, (1, 2)), zorder=1)
        for kk, req in REQ.items():
            a.plot([kk], [req], marker="v", ms=9, mfc="none", mec="0.15", mew=1.6, zorder=6,
                   ls="none", label="S2b requirement" if (j == 0 and kk == 0.40) else None)
        for label, suffix, col, dash, lw in CONFIGS:
            f = OUT / f"HS_B0_S2_res512_lam0.5_exact{suffix}.json"
            if not f.exists():
                continue
            c = json.load(open(f))["results"][tag]["configs"]
            k = onp.array(c["H"]["k"])
            ok = (k > 2 * onp.pi / 1000.0) & (k < k_nyq)
            r = onp.array(c["H+C"]["P_err"]) / onp.maximum(onp.array(c["H"]["P_err"]), 1e-30)
            a.semilogx(k[ok], r[ok], color=col, ls=dash, lw=lw, label=label, zorder=4)
        a.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
        a.set_xlim(2 * onp.pi / 1000.0 * 0.95, k_nyq * 1.05)
        a.set_ylim(0.38, 1.25)
        a.set_title(f"({'ab'[j]})  {ttl}", loc="left", pad=7)
        if j == 0:
            a.set_ylabel(r"$P_{\rm err}^{\rm HEFT+collapse}(k)\ /\ P_{\rm err}^{\rm HEFT}(k)$")
            a.text(0.00905, 0.72, "6/12/8 modes", fontsize=9.5, color="0.35",
                   ha="center", va="center", rotation=90, zorder=7,
                   bbox=dict(fc="0.90", ec="none", pad=1.2))
            a.annotate("only S2a violation\nin the ablation;\nabsent in seed 1",
                       xy=(0.00705, 1.183), xytext=(0.028, 1.16), fontsize=9.5, color="0.3",
                       ha="left", va="top", linespacing=1.2,
                       arrowprops=dict(arrowstyle="-", color="0.45", lw=1.0,
                                       shrinkA=2, shrinkB=3))
            handles, labels = a.get_legend_handles_labels()
        else:
            a.text(0.40, 0.868, "S2b requirement", fontsize=10, color="0.15",
                   ha="center", va="top")

    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=10.5,
               bbox_to_anchor=(0.528, 0.012), columnspacing=1.5, handlelength=2.5,
               handletextpad=0.6)
    fig.suptitle("The two most expensive pieces cost no accuracy to delete; a peak condition "
                 "the design lacks is what passes the gate",
                 fontsize=13.5, y=0.975)
    fig.text(0.068, 0.918,
             "Lower is better: the collapse operators' share of HEFT's residual power. The first "
             "two steps REMOVE machinery, and 3-4$\\times$ of the cost with it;\nthe third ADDS a "
             "peak-vs-ridge condition, and only it brings (b) -- a mass range reaching below the "
             "ladder -- inside the requirement at all three gate $k$.",
             fontsize=10.5, color="0.28", linespacing=1.5, va="top")
    p = FIG / "hs_config_ablation.png"
    fig.savefig(p, dpi=190)
    plt.close(fig)
    print(f"wrote {p}", flush=True)


if __name__ == "__main__":
    main()
