"""Figure of the per-suite sub-grid fits (FLUID_RESULTS sec 16): S(k), gas power and pressure-fluctuation power of IllustrisTNG / SIMBA /
Astrid (symbols) and of our best fit to each (lines), from results/gate_camels_fit.json (ours = target x exp(sigma x residual), the
residuals the fitter stored), plus the best-fit parameters.

usage: python plot_camels_fits.py [JSON] -> code-comp/camels_subgrid_fits.{pdf,png}
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)


def main(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    d = json.load(open(path))
    cols = {"TNG": "#1f4e9c", "SIMBA": "#b2182b", "Astrid": "#2a7f3f"}
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5), layout="constrained")
    sig = 0.05
    for s, c in cols.items():
        if s not in d:
            continue
        r = d[s]
        k = onp.asarray(r["bands"])
        T = r["targets"]
        TN = onp.asarray(r["TN"])
        S_t = onp.asarray(T["P_tot"]) / onp.asarray(T["P_dmo"])
        res = {q: onp.asarray(v) for q, v in r["best_resid"].items()}
        ax[0].semilogx(k, S_t, "o", c=c, ms=3.5, label=s)
        ax[0].semilogx(k, S_t * onp.exp(sig * res["S"]), "-", c=c, lw=1.0)
        # gas / pressure: plot ours relative to the suite after removing our measured N-body deficit -> 1 = perfect
        ax[1].semilogx(k, onp.exp(sig * res["gas"]), "-", c=c, lw=1.0, label=s)
        ax[2].semilogx(k, onp.exp(sig * res["press"]), "-", c=c, lw=1.0, label=s)
    ax[0].set_ylabel(r"$S(k) = P_{\rm tot}/P_{\rm DMO}$")
    ax[0].legend(frameon=False, fontsize=7, title=r"symbols: simulation; lines: our fit", title_fontsize=6)
    ax[1].set_ylabel(r"$P_{\rm gas}^{\rm ours}/(P_{\rm gas}^{\rm sim}\,T_N)$")
    ax[2].set_ylabel(r"$P_{P}^{\rm ours}/(P_{P}^{\rm sim}\,T_N)$")
    from matplotlib.ticker import NullFormatter
    for a in ax:
        a.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
        a.set_xticks([0.6, 1, 2, 3]); a.set_xticklabels([r"$0.6$", r"$1$", r"$2$", r"$3$"])
        a.xaxis.set_minor_formatter(NullFormatter())
    for a in ax[1:]:
        a.axhline(1, c="k", lw=0.5)
        a.axhspan(math.exp(-sig), math.exp(sig), color="0.85", lw=0)
    os.makedirs(os.path.join(ROOT, "code-comp"), exist_ok=True)
    out = os.path.join(ROOT, "code-comp", "camels_subgrid_fits")
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250)
    print("->", out + ".{pdf,png}")
    for s in cols:
        if s in d:
            print(s, "best L", round(d[s]["best_L"], 2), {k: f"{v:.3g}" for k, v in d[s]["best_theta"].items()})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "gate_camels_fit.json"))
