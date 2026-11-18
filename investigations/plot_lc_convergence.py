"""Convergence of a sharded lightcone MAP run, from its anneal.json: per narrow k shell, the REALISATION's
correlation with the truth r(k) and amplitude A(k) inside the footprint against iteration, its amplitude outside the
footprint, and the initial field's excess kurtosis (peak planting); the band edge k_max and the mass refreshes marked.

    python plot_lc_convergence.py TAG [OUT.png]
"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "axes.labelsize": 11, "xtick.direction": "in",
                     "ytick.direction": "in", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "0.9", "grid.linewidth": 0.6})


def main(tag, out=None):
    d = json.load(open(RUNS / f"lightcone_map_sharded_{tag}" / "anneal.json"))
    h = [r for r in d["history"] if "real_r" in r]
    it = onp.array([r["it"] for r in h])
    edges = onp.array(h[-1]["obs_edges"])
    rr, ra = onp.array([r["real_r"] for r in h]), onp.array([r["real_A"] for r in h])
    REAL = "data_r" in h[-1]                      # a fit to REAL data: no truth -- plot the fit against the data
    if REAL:
        rr, ra = onp.array([r["data_r"] for r in h]), onp.array([r["data_A"] for r in h])
    ao = onp.array([r.get("real_A_outside", [onp.nan] * len(edges[:-1])) for r in h])
    ku = onp.array([r.get("real_kurt", onp.nan) for r in h])
    km = onp.array([r["stop"] for r in h])
    nsh = 7                                                           # shells to k = 0.40 (the band's reach)
    cols = plt.cm.Blues(onp.linspace(0.38, 1.0, nsh))                 # sequential: one hue, light (large k) -> dark
    cols = cols[::-1]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    lab = [f"{edges[i]:.3f}-{edges[i + 1]:.3f}" for i in range(nsh)]
    for i in range(nsh):
        axs[0, 0].plot(it, rr[:, i], color=cols[i], lw=1.6, label=lab[i])
        axs[0, 1].plot(it, ra[:, i], color=cols[i], lw=1.6)
        axs[1, 0].plot(it, ao[:, i], color=cols[i], lw=1.6)
    axs[0, 0].set_ylabel(r"model galaxies vs DATA, $r(k)$" if REAL else r"realisation $r(k)$ with the truth, inside")
    axs[0, 1].set_ylabel(r"$\sqrt{P_{\rm model}/P_{\rm data}}$, footprint" if REAL else r"realisation $A(k)$, inside the footprint")
    axs[1, 0].set_ylabel(r"IC $A(k)$ vs a prior draw, outside" if REAL else r"realisation $A(k)$, outside the footprint")
    for a in (axs[0, 1], axs[1, 0]):
        a.axhline(1.0, color="0.35", lw=0.8, ls="--")
        a.set_ylim(0.5, 1.3)
    axs[0, 0].set_ylim(-0.05, 1.0)
    axs[1, 1].plot(it, ku, color="0.15", lw=1.6, label="IC excess kurtosis (inside)")
    axs[1, 1].set_ylabel("IC excess kurtosis")
    axs[1, 1].set_ylim(min(-0.1, onp.nanmin(ku) - 0.05), max(0.5, onp.nanmax(ku) * 1.1))
    for kk in (0.1, 0.2, 0.3):                                    # where the band edge passes k (no second axis)
        j = onp.argmax(km >= kk) if (km >= kk).any() else None
        if j:
            axs[1, 1].annotate(rf"$k_{{\max}}$={kk}", (it[j], axs[1, 1].get_ylim()[1]), fontsize=8, color="0.4",
                               ha="center", va="top")
    n_it = max(r["it"] for r in d["history"]) + 1
    # mass refreshes: the iterations recorded in mass_refresh.json (label "it N"; one file per refresh generation) when the
    # run has one, else the default fractions of the iterations done so far (the old hard-coded 0.3 / 0.6 x 99 assumed a
    # 100-iteration schedule)
    _rf = []
    for _f in sorted((RUNS / f"lightcone_map_sharded_{tag}").glob("mass_refresh*.json")):
        try:
            _lab = json.load(open(_f)).get("label", "")
            _rf.append(int(_lab.split()[-1]))
        except (ValueError, IndexError, AttributeError):
            pass
    _rf = sorted(set(_rf)) or [f * (n_it - 1) for f in (0.3, 0.6)]
    for a in axs.flat:
        for f in _rf:
            a.axvline(f, color="0.75", lw=0.8)
    axs[0, 0].legend(title=r"$k$ shell [$h\,$Mpc$^{-1}$]", fontsize=8, title_fontsize=8, ncol=2, frameon=False,
                     loc="lower right")
    for a in axs[1]:
        a.set_xlabel("iteration")
    fig.suptitle(f"{tag}: convergence of the realisation ({n_it} iterations; grey lines: mass refreshes)", fontsize=12)
    fig.tight_layout()
    out = out or f"/global/u1/c/cjacobus/LocalPM/results/lc_convergence_{tag}.png"
    fig.savefig(out, dpi=120)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
