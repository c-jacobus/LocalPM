"""Sec 56 figure: what the forward model makes along the anneal, per treatment of the modes above
the band. Left: forwarded galaxy power / truth at k ~ 0.1 vs iteration. Right: initial-field
cos(dphi) in the two largest shells vs iteration. From each run's own meta.json snapshots."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from hs_plot_statplots_style import COL, REF, FIG

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RUNS = [("all modes free", "hs_collapse_anneal_tblur_kf0.6", COL[0]),
        ("damped", "hs_collapse_anneal_tblur_damp1_kf0.6", COL[1]),
        ("damped + renormalised barrier", "hs_collapse_anneal_tblur_damp1rn_kf0.6", COL[2]),
        ("sliding freeze, resampled", "hs_collapse_anneal_tblur_freezeslide1rs_kf0.6", COL[4])]


def main():
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for lab, d, c in RUNS:
        p = R / d / "meta.json"
        if not p.exists():
            continue
        M = json.load(open(p))
        kc = np.asarray(M["kb_cen"])
        i1 = int(np.argmin(np.abs(kc - 0.1)))
        it = np.array([m["it"] for m in M["meta"]])
        g = np.array([np.nan if m["pk_late"][i1] is None else m["pk_late"][i1] for m in M["meta"]])
        c0 = np.array([m["cos"][0] for m in M["meta"]])
        c1 = np.array([m["cos"][1] for m in M["meta"]])
        ax[0].plot(it, g, color=c, lw=2, label=lab)
        ax[1].plot(it, c0, color=c, lw=2)
        ax[1].plot(it, c1, color=c, lw=2, ls="--")
    ax[0].axhline(1, **REF)
    ax[0].set_yscale("log")
    ax[0].set_ylim(1e-3, 3)
    ax[0].set_xlabel("iteration")
    ax[0].set_ylabel(r"forwarded galaxy $P/P_{\rm true}$ at $k\approx0.1$")
    ax[0].legend(frameon=False, loc="lower right", fontsize=10)
    ax[1].set_xlabel("iteration")
    ax[1].set_ylabel(r"initial-field $\cos\Delta\phi$")
    ax[1].set_ylim(-0.1, 1.02)
    ax[1].axhline(0, **REF)
    ax[1].legend(handles=[Line2D([], [], color="0.3", lw=2, label=r"$k=0.025$-$0.058$"),
                          Line2D([], [], color="0.3", lw=2, ls="--", label=r"$k=0.058$-$0.133$")],
                 frameon=False, loc="lower right", fontsize=10)
    for a in ax:
        a.tick_params(which="both", direction="in", top=True, right=True)
    fig.suptitle(r"blur-only anneal to $k_{\max}=0.6$, truth seed 0: what happens to the modes above the band",
                 fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"hs_damp_trajectory.{ext}", dpi=150)
    print(f"wrote {FIG / 'hs_damp_trajectory.png'}")


if __name__ == "__main__":
    main()
