"""Continuous-`s` anneal vs flat control, on the open-boundary chunked MAP.

Three panels, because the honest comparison needs all three:

  1. `r(k)` at the END of both runs -- the accuracy question, k-resolved per this project's
     standing rule, never a single real-space scalar.
  2. `min r(k)` over the FULL band vs iteration, with the anneal's own `s(iteration)` overlaid.
     The full band, not the in-band subset: while `s < N_max` the anneal's band is narrower, so
     its in-band number is measured on an easier problem and is not comparable to the control's.
     Comparing on the full final band is the like-for-like choice.
  3. loss vs iteration, on the same axes, with the caveat that the two arms' losses are NOT the
     same functional until `s` reaches `N_max` (the band differs), so only the converged tail is
     a fair comparison -- the early part is plotted faint to say so visually.

Usage: python3 plot_smooth_vs_flat.py [smooth_tag] [flat_tag]
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
SM = sys.argv[1] if len(sys.argv) > 1 else "obc_smooth"
FL = sys.argv[2] if len(sys.argv) > 2 else "obc_flat"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True,
    "ytick.minor.visible": True, "font.size": 9, "axes.labelsize": 10, "legend.frameon": False,
})


def load(tag):
    with open(OUT / f"chunk_infer_{tag}.json") as fh:
        return json.load(fh)


def main():
    sm, fl = load(SM), load(FL)
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=170)

    k = onp.array(sm["history"][-1]["k"])
    for d, c, lab in ((sm, "C3", "continuous $s$ anneal"), (fl, "C0", f"flat $s={fl['n_max']}$")):
        ax[0].plot(k, onp.array(d["history"][-1]["r"]), color=c, lw=1.6, label=lab)
    ax[0].axhline(1.0, color="0.7", lw=0.7, ls=":")
    ax[0].set_xscale("log"); ax[0].set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")
    ax[0].set_ylabel(r"$r(k)$ vs truth, final iteration")
    ax[0].legend(fontsize=8.5); ax[0].set_title("final reconstruction accuracy", fontsize=10)

    for d, c, lab in ((sm, "C3", "continuous"), (fl, "C0", "flat")):
        it = [h["it"] for h in d["history"]]
        mn = [min(h["r"]) for h in d["history"]]
        ax[1].plot(it, mn, color=c, lw=1.5, label=lab)
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel(r"$\min_k r(k)$, FULL band")
    ax[1].set_title("like-for-like: the full final band", fontsize=10)
    a1 = ax[1].twinx()
    a1.plot([h["it"] for h in sm["history"]], [h["s"] for h in sm["history"]],
            color="0.55", lw=1.0, ls="--")
    a1.set_ylabel(r"$s$ (continuous step count)", color="0.45", fontsize=9)
    a1.tick_params(axis="y", colors="0.45")
    ax[1].legend(fontsize=8.5, loc="lower right")

    for d, c, lab in ((sm, "C3", "continuous"), (fl, "C0", "flat")):
        it = onp.array([h["it"] for h in d["history"]])
        ls = onp.array([h["loss"] for h in d["history"]])
        s_arr = onp.array([h.get("s", d["n_max"]) for h in d["history"]])
        conv = s_arr >= d["n_max"] - 1e-9
        ax[2].plot(it[~conv], ls[~conv], color=c, lw=1.0, alpha=0.30)
        ax[2].plot(it[conv], ls[conv], color=c, lw=1.6, label=lab + " (at $s=N$)")
    ax[2].set_yscale("log"); ax[2].set_xlabel("iteration"); ax[2].set_ylabel(r"$-\ln P$")
    ax[2].set_title("loss (faint = different band, not comparable)", fontsize=10)
    ax[2].legend(fontsize=8.5)

    fig.suptitle(f"open-BC chunked MAP, {sm['res']}" + r"$^3$ / 1 $h^{-1}$Gpc   |   "
                 f"continuous-$s$ homotopy vs flat control, {sm['n_iters']} iterations each",
                 fontsize=10.5, y=1.02)
    fig.tight_layout()
    p = OUT / "smooth_vs_flat.png"
    fig.savefig(p, bbox_inches="tight")
    print(f"    wrote {p}", flush=True)

    fr = sm["history"][-1]["r"]; fc = fl["history"][-1]["r"]
    print(f"    final min r(k), full band:  continuous {min(fr):+.4f}   flat {min(fc):+.4f}")
    print(f"    final loss:                 continuous {sm['history'][-1]['loss']:.6e}   "
          f"flat {fl['history'][-1]['loss']:.6e}")


if __name__ == "__main__":
    main()
