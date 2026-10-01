"""Sec 60.1 figure: the anneal endpoint's correlation with the posterior mean, per NARROW shell.

`r(xhat, x) / r(m, x) = r(xhat, m)` by the tower property, so each curve is how close an arm's
point estimate is to the posterior mean itself. Narrow shells never straddle the final freeze
scale, so -- unlike sec 58.8's wide 0.305-0.701 shell -- no held draw is mixed into any point.
"""
import json
from pathlib import Path

import numpy as np

from hs_plot_statplots_style import FIG, plt

RJ = Path(__file__).resolve().parent.parent / "results"
ARMS = [("c=1, 200 its", "c = 1 (band to 0.6)", "#2a78d6", "-"),
        ("c=1.25, 200 its", "c = 1.25", "#eb6834", "--"),
        ("k_pin cap 0.6, band 1.2", "k_pin cap 0.6, band to 1.2", "#1baf7a", "-.")]


def main():
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, seed in zip(axs, (0, 1)):
        d = json.load(open(RJ / f"HS_HELDMODE_RB_seed{seed}.json"))
        ed = np.array(d["narrow_edges"])
        kc = np.sqrt(ed[:, 0] * ed[:, 1])
        ceil = np.array(d["ceiling_narrow"])
        ok = ceil > 0.05                                  # ceiling below 0.05 = no information
        for key, lab, col, ls in ARMS:
            if key not in d["arms"]:
                continue
            r = np.array([v[0] for v in d["arms"][key]["narrow"]])
            ax.plot(kc[ok], (r / ceil)[ok], ls, color=col, lw=2, marker="o", ms=4, label=lab)
        ax.axhline(1.0, color="0.6", lw=1, ls="--")
        ax.axvline(0.6, color="0.75", lw=1, ls=":")
        ax.text(0.47, 0.55, "final $k_{\\rm pin}$ (c = 1, cap) $\\rightarrow$", fontsize=8, color="0.4", ha="right")
        ax.set_xscale("log")
        ax.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
        ax.set_title(f"truth seed {seed}", fontsize=11)
        ax.set_ylim(-0.05, 1.32)
    axs[0].set_ylabel(r"$r(\hat x, x)\,/\,r(m, x)\;=\;r(\hat x, m)$")
    axs[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("anneal endpoints against the posterior-mean ceiling, narrow shells", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "hs_heldmode_rb_narrow.png", dpi=140)
    print(f"wrote {FIG / 'hs_heldmode_rb_narrow.png'}")


if __name__ == "__main__":
    main()
