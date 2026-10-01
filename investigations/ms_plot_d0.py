"""MULTISCALE_RESULTS.md §1 figure: D0 probe paths, both seeds (thin: each location; thick: median)."""
import json
from pathlib import Path

import numpy as np

from hs_plot_statplots_style import FIG, plt

RJ = Path(__file__).resolve().parent.parent / "results"
COL = {0: "#2a78d6", 1: "#eb6834"}          # validated categorical slots 1-2


def main():
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.8), sharex=True)
    keys = [("nll_band", r"$\Delta(-\ln L)$, band 0.6"), ("nlprior", r"$\Delta(-\ln\,{\rm prior})$"),
            ("U_band", r"$\Delta U$"), ("psum", r"$\sum_l p_l$ at the target")]
    for s in (0, 1):
        d = json.load(open(RJ / f"D0_seed{s}.json"))
        a = np.array(d["a_path"])
        for ax, (k, lab) in zip(axs, keys):
            curves = np.array([[p[k] for p in r["path"]] for r in d["rows"]])
            if k != "psum":
                curves = curves - curves[:, :1]
            for c in curves:
                ax.plot(a, c, color=COL[s], lw=0.8, alpha=0.35)
            ax.plot(a, np.median(curves, axis=0), color=COL[s], lw=2.4, label=f"seed {s} (median)")
            ax.set_title(lab, fontsize=11)
    for ax in axs:
        ax.set_xlabel(r"bump amplitude $a$ [$\sigma_{l^*}$]")
        ax.axhline(0.0, color="0.6", lw=0.8, ls="--")
    axs[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("D0: creating the proto-halos the truth has and the fit lacks (10 locations per seed)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "ms_d0_paths.png", dpi=140)
    print(f"wrote {FIG / 'ms_d0_paths.png'}")


if __name__ == "__main__":
    main()
