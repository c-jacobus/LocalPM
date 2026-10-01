"""Sec 54 figure: MAP vs fixed-amplitude initial fields, in the Stat_Plots house style.

Top row, the INITIAL field: P(k) against the truth and linear theory, and r(k) with the truth.
Bottom row, the forward model at s = 8: galaxy (RSD) P_fit/P_true and r(k) against the NOISELESS
truth galaxy field. Solid = truth seed 0, dotted = seed 1. Reads HS_FIXAMP_EVAL.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from hs_plot_statplots_style import COL, REF, BASE, FIG, OUT

J = json.load(open(OUT / "HS_FIXAMP_EVAL.json"))
# which comparison: "fixamp" (sec 54, default) or "slide" (sec 55: the sliding freeze to k = 0.6)
SET = sys.argv[1] if len(sys.argv) > 1 else "fixamp"
SETS = {
    "fixamp": dict(name="hs_fixamp_ic_and_galaxy", kline=(0.3,),
                   arms=[("MAP (free amplitudes)", COL[0]), ("fixed amplitudes", COL[2]),
                         ("hybrid, pinned above 0.3", COL[4]),
                         ("MAP + Laplace fluctuations", COL[1]), ("frozen above 0.3", COL[3])]),
    "slide": dict(name="hs_slide_ic_and_galaxy", kline=(0.402, 0.6),
                  arms=[("MAP (free amplitudes)", COL[0]), ("frozen above 0.3", COL[3]),
                        ("sliding, held", COL[2]), ("sliding, resampled", COL[4]),
                        ("sliding, resampled + fluctuations", COL[1])]),
    "damp": dict(name="hs_damp_ic_and_galaxy", kline=(0.402, 0.6), legend="upper right",
                 arms=[("all free, blur only", COL[0]), ("damped c=1, blur only", COL[1]),
                       ("damped + renorm barrier, blur only", COL[2]),
                       ("sliding resampled, blur only", COL[4]), ("MAP, band to 0.6", COL[3])]),
}
ARMS = SETS[SET]["arms"]
LS = {0: "-", 1: ":"}
K_NYQ = np.pi * 128 / 250.0
KLO = 2 * np.pi / 250.0 * 0.95


def style(a, ylab):
    a.set_xscale("log")
    a.set_xlim(KLO, K_NYQ)
    a.set_xlabel(r"$k \quad [h\,\mathrm{Mpc}^{-1}]$")
    a.set_ylabel(ylab)
    a.tick_params(which="both", direction="in", top=True, right=True)
    for kk in SETS[SET]["kline"]:
        a.axvline(kk, color="0.8", lw=0.8, zorder=0)


def main():
    fig, ax = plt.subplots(3, 2, figsize=(12.5, 13.0))
    th = J["theory_ic_pk"]
    ax[0, 0].plot(th["k"], th["P_lin"], **BASE)
    for seed in (0, 1):
        for lab, c in ARMS:
            d = J.get(f"seed{seed}|{lab}")
            if not d or "ic_pk" not in d:
                continue
            p = d["ic_pk"]
            if lab == ARMS[0][0]:
                ax[0, 0].plot(p["k"], p["P_true"], color="k", ls=LS[seed], lw=1.4)
            ax[0, 0].plot(p["k"], p["P_fit"], color=c, ls=LS[seed], lw=2)
            ax[0, 1].plot(p["k"], p["r"], color=c, ls=LS[seed], lw=2)
            if "late" in d:
                L = d["late"]
                ax[1, 0].plot(L["k"], L["gal_Pratio"], color=c, ls=LS[seed], lw=2)
                ax[1, 1].plot(L["k"], L["gal_r"], color=c, ls=LS[seed], lw=2)
                ax[2, 0].plot(L["k"], L["mat_Pratio"], color=c, ls=LS[seed], lw=2)
                ax[2, 1].plot(L["k"], L["mat_r"], color=c, ls=LS[seed], lw=2)
    a = ax[0, 0]
    a.set_yscale("log")
    a.set_ylim(1e0, 3e4)
    style(a, r"$P_{\rm IC}(k)\quad[(h^{-1}\mathrm{Mpc})^3]$")
    a.set_title("initial field (unit growth)")
    style(ax[0, 1], r"$r_{\rm IC}(k)$ with the truth")
    ax[0, 1].set_title("initial field: phase correlation")
    for row, name in ((1, "galaxy (RSD)"), (2, "matter")):
        style(ax[row, 0], r"$P_{\rm fit}/P_{\rm true}$")
        ax[row, 0].axhline(1, **REF)
        ax[row, 0].set_ylim(0, 1.6)
        ax[row, 0].set_title(f"{name} field, forwarded at $s=8$: power")
        style(ax[row, 1], r"$r(k)$ with the noiseless truth")
        ax[row, 1].set_title(f"{name} field: phase correlation")
    for a in ax[:, 1]:
        a.axhline(0, **REF)
        a.set_ylim(-0.05, 1.02)
        a.yaxis.set_label_position("right")
    h1 = [Line2D([], [], color="k", lw=1.4, label="truth"),
          Line2D([], [], **BASE, label="linear theory"),
          Line2D([], [], color="0.3", ls="-", lw=2, label="truth seed 0"),
          Line2D([], [], color="0.3", ls=":", lw=2, label="truth seed 1")]
    h2 = [Patch(color=c, label=lab) for lab, c in ARMS]
    ax[0, 0].legend(handles=h1, frameon=False, loc="lower left")
    ax[0, 1].legend(handles=h2, frameon=False, loc=SETS[SET].get("legend", "lower left"))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{SETS[SET]['name']}.{ext}", dpi=150)
    print(f"wrote {FIG / (SETS[SET]['name'] + '.png')}")


if __name__ == "__main__":
    main()
