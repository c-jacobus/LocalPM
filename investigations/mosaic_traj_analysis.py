"""Trajectory-length sweep for the chunked-mosaic HMC (`chunk_hmc_mosaic.py`), at equal gradient budget.

Each arm's history (`$RUNS/chunk_hmc_mosaic_{tag}.json`) is put on a common cost axis, cumulative
gradient evaluations = sum over iterations of L (the leapfrog steps; the per-accept target re-derivation
adds ~1 per accepted warm-up sample and is ignored). Plotted per arm: the state's initial-field shell
correlation r with the truth (shells 1-3), the lowest shell's amplitude A, and the potential U.

usage: python mosaic_traj_analysis.py OUT TAG:L:label [TAG:L:label ...]
"""
import json
import sys
from pathlib import Path

import numpy as onp

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
REPO = Path(__file__).resolve().parent.parent
SHELLS = ["0.025-0.058", "0.058-0.133", "0.133-0.305"]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 11, "axes.labelsize": 12, "xtick.direction": "in",
                         "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
    out = sys.argv[1]
    specs = [a.split(":") for a in sys.argv[2:]]
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#7f7f7f", "#000000"]
    fig, axs = plt.subplots(1, 5, figsize=(22, 4.6), constrained_layout=True)
    summary = {}
    for j, (tag, L, label) in enumerate(specs):
        h = json.load(open(RUNS / f"chunk_hmc_mosaic_{tag}.json"))
        L = int(L)
        g = onp.array([e["it"] * L for e in h])
        r = onp.array([e["r"][:3] for e in h])
        A = onp.array([e["A"][0] for e in h])
        U = onp.array([e["U"] for e in h])
        ls = "--" if j >= 3 else "-"
        for i in range(3):
            axs[i].plot(g, r[:, i], color=cols[j], ls=ls, lw=1.8, label=label)
        axs[3].plot(g, A, color=cols[j], ls=ls, lw=1.8)
        exact = [k for k, e in enumerate(h) if e["w"][0] == 1.0]
        if exact:
            axs[4].plot(g[exact], U[exact], color=cols[j], ls=ls, lw=1.8)
        acc = onp.mean([e["acc"] for e in h[len(h) // 2:]])
        summary[tag] = dict(L=L, n_iter=len(h), grads=int(g[-1]), r_end=r[-1].round(3).tolist(),
                            A_end=round(float(A[-1]), 3), U_end=round(float(U[-1]), 1),
                            eps_end=round(float(h[-1]["eps"]), 4), acc_2nd_half=round(float(acc), 2),
                            exact_from_grad=int(g[exact[0]]) if exact else None)
        print(tag, summary[tag], flush=True)
    for i in range(3):
        axs[i].set_ylabel(f"state's $r$ with truth, $k$ {SHELLS[i]}")
    axs[3].set_ylabel(r"lowest-shell amplitude $A$")
    axs[3].axhline(1.0, color="k", lw=0.8)
    axs[4].set_ylabel(r"$U$ (exact target)")
    for a in axs:
        a.set_xlabel("cumulative gradient evaluations")
    axs[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Chunked 2x2x1 mosaic HMC (125 Mpc/h chunks), Wiener start: trajectory length at equal gradient budget")
    fig.savefig(REPO / "results" / f"mosaic_traj_{out}.png", dpi=110, bbox_inches="tight")
    json.dump(summary, open(REPO / "results" / f"mosaic_traj_{out}.json", "w"), indent=1)
    print("wrote", REPO / "results" / f"mosaic_traj_{out}.png")


if __name__ == "__main__":
    main()
