"""The B programme on one axis: every intervention's mass function against the truth.

The point of the figure is that the interventions are not additive. B1 (per-level barrier
scatter) and B2 (the correlated survival limit) each, on their own, account for most of the same
slope error, and the truth's slope lies inside the survival bracket -- so putting them side by
side on the same axis is the honest way to show that they compete rather than compose.

Panel (b) is the diagnostic the brief names: the logarithmic slope, with the survival bracket
drawn as a band, because a bracket is what B2 measures and a point estimate would misrepresent it.

Colour is fixed per arm, never cycled, from the CVD-validated Okabe-Ito subset used throughout,
each with its own dash pattern.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12, "axes.labelsize": 14, "axes.titlesize": 13,
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.edgecolor": "black", "axes.linewidth": 1.2, "savefig.facecolor": "white",
    "axes.facecolor": "white", "text.color": "black", "legend.frameon": False,
    "mathtext.fontset": "cm",
})
OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
FIG = Path("/global/u1/c/cjacobus/LocalPM/results")


def main():
    b1 = json.load(open(OUT / "HS_B1_PERLEVEL_SIGMA_real2.json"))
    b2 = json.load(open(OUT / "HS_B2_BRACKET_real2.json"))
    b3 = json.load(open(OUT / "HS_B3_PEAK_IN_P_real2.json"))

    lv = [r["level"] for r in b2["rows"]]
    M = onp.array([r["M"] for r in b2["rows"]])
    nf = onp.array([r["n_fof"] for r in b2["rows"]])
    edges_ln = onp.array([onp.log(1.265) * 2] * len(lv))   # bins are ~geometric, equal in ln M

    def series(src, key, rows=None):
        rows = rows or src["rows"]
        return onp.array([r[key]["ratio"] for r in rows if r["level"] in lv])

    ARMS = [
        ("as built", series(b2, "independent"), "#0072B2", "-", 2.4),
        ("B1: per-level $\\sigma_B(\\ell)$", None, "#D55E00", "--", 2.2),
        ("B3: peak in $p_\\ell$", None, "#E69F00", (0, (1, 1.6)), 2.2),
        ("B1 $+$ B3", None, "#CC79A7", (0, (6, 2, 1, 2)), 2.2),
        ("B2: correlated limit", series(b2, "correlated"), "#009E73", (0, (5, 2)), 2.2),
        ("A6: no survival product", series(b2, "A6 (no product)"), "0.45", (0, (2, 2)), 1.8),
    ]
    b3rows = [r for r in b3["rows"] if r["level"] in lv]
    ARMS[1] = (ARMS[1][0], onp.array([r["per-level, peak off"]["ratio"] for r in b3rows]),
               *ARMS[1][2:])
    ARMS[2] = (ARMS[2][0], onp.array([r["pooled, peak in p"]["ratio"] for r in b3rows]),
               *ARMS[2][2:])
    ARMS[3] = (ARMS[3][0], onp.array([r["per-level, peak in p"]["ratio"] for r in b3rows]),
               *ARMS[3][2:])

    fig, ax = plt.subplots(1, 2, figsize=(13.2, 5.9))
    fig.subplots_adjust(left=0.068, right=0.986, top=0.78, bottom=0.135, wspace=0.235)

    a = ax[0]
    a.axhline(1.0, color="0.45", lw=1.2)
    a.fill_between([M.min()*0.7, M.max()*1.4], 0.9, 1.1, color="0.88", zorder=0, lw=0)
    a.text(2.7e13, 1.13, "gate B: within 10%", fontsize=10, color="0.3")
    for lab, y, c, ls, lw in ARMS:
        a.loglog(M, y, color=c, ls=ls, lw=lw, marker="o", ms=3.5, label=lab)
    a.set_xlabel(r"$M\ [h^{-1}M_\odot]$")
    a.set_ylabel(r"$n_{\rm model}\ /\ n_{\rm FoF}$")
    a.set_xlim(M.min()*0.7, M.max()*1.4)
    a.set_ylim(0.1, 4.0)
    a.set_title("(a)  Mass function, every intervention", loc="left", pad=6)
    a.legend(loc="upper left", fontsize=9.8, ncol=2, columnspacing=1.2)

    # ---- slopes ----
    b = ax[1]
    truth = b2["slope_truth"]
    lo, hi = b2["summary"]["correlated"]["slope"], b2["summary"]["A6 (no product)"]["slope"]
    b.axhspan(min(lo, hi), max(lo, hi), color="#009E73", alpha=0.16, lw=0,
              label="B2 survival bracket")
    b.axhline(truth, color="black", lw=2.2, label=f"truth  ({truth:.3f})")
    pts = [("as built", b2["summary"]["independent"]["slope"], "#0072B2"),
           ("B3", b3["summary"]["pooled, peak in p"]["slope"], "#E69F00"),
           ("B2 corr.", lo, "#009E73"),
           ("A6", hi, "0.45"),
           ("B1+B3", b3["summary"]["per-level, peak in p"]["slope"], "#CC79A7"),
           ("B1", b3["summary"]["per-level, peak off"]["slope"], "#D55E00")]
    for i, (nm, v, c) in enumerate(pts):
        b.plot([i], [v], marker="D", ms=10, color=c, ls="none")
        b.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 11),
                   ha="center", fontsize=9.5, color=c)
    b.set_xticks(range(len(pts)))
    b.set_xticklabels([p[0] for p in pts], fontsize=10.5)
    b.set_ylabel(r"$d\ln n\,/\,d\ln M$")
    b.set_ylim(-1.98, -1.17)
    b.set_title("(b)  The diagnostic: logarithmic slope", loc="left", pad=6)
    b.legend(loc="upper right", fontsize=10)

    fig.suptitle("The mass-function interventions are not additive: B1 and B2 explain the same "
                 "tilt, and the truth sits at the far edge of B2's bracket", fontsize=13.6,
                 y=0.965)
    fig.text(0.068, 0.905,
             "(a) Every arm still fails the 10% gate, and after B1+B3 what remains is not a tilt "
             "but a near-uniform factor of about five.  (b) The slope tells the story: the\n"
             "baseline undershoots by $+0.26$, B1 alone overshoots by $-0.27$, and the survival "
             "bracket -- the mechanism v3 flagged in advance -- reaches it.  Realization 2 shown; "
             "on realization 1\nthe truth's own slope is $-1.674$, just past A6, so the bracket "
             "reaches the truth rather than comfortably containing it.",
             fontsize=10.6, color="0.28", linespacing=1.5, va="top")
    p = FIG / "hs_massfunction_interventions.png"
    fig.savefig(p, dpi=185)
    plt.close(fig)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
