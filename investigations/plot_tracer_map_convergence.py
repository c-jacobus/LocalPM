"""REALISTIC_HALO_MODEL.md 7.47-7.49: how the matched HEFT / S3 snapshot MAPs CONVERGE, side by side, from the driver's
anneal.json (per iteration: U; at each diagnostic stop: the model galaxies vs the DATA per shell -- r and A in the
footprint --, the realisation's IC amplitude vs the prior inside / outside the footprint, its IC kurtosis). No r against
the Abacus truth per iteration exists (only the final state is kept; the driver's own "real r" refers to its internal
mock, meaningless for a snapshot): the final truth-scored r(k) is in snapshot_tracer_diff_*.
    python plot_tracer_map_convergence.py OUT 'ROW_LABEL:S3_TAG:HEFT_TAG' [...]   -> figures/OUT.png"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)   # figures here, data in results/ (user, 2026-10-23)
COL = {"S3 collapse": "#2a78d6", "HEFT": "#eb6834"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SHELLS = (0, 3, 6)                                       # driver shells 0.025-0.058, 0.133-0.18, 0.305-0.40
LS = ("-", "--", ":")


def load(tag):
    h = json.load(open(RUNS / f"lightcone_map_sharded_{tag}" / "anneal.json"))["history"]
    d = [r for r in h if "data_r" in r]
    f = lambda k: onp.array([r[k] for r in d])
    return dict(it=onp.array([r["it"] for r in h]), U=onp.array([r["U"] for r in h]), stop=onp.array([r["stop"] for r in h]),
                dit=f("it"), data_r=f("data_r"), data_A=f("data_A"), A_in=f("real_A"), A_out=f("real_A_outside"),
                kurt=f("real_kurt"), edges=d[-1]["obs_edges"])


def main(out, specs):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlecolor": INK})
    fig, axs = plt.subplots(len(specs), 4, figsize=(17, 3.6 * len(specs) + 0.7), squeeze=False)
    for row, sp in enumerate(specs):
        lab, t3, th = sp.split(":")
        runs = {"S3 collapse": load(t3), "HEFT": load(th)}
        e = runs["HEFT"]["edges"]
        for nm, R in runs.items():
            c = COL[nm]
            axs[row, 0].plot(R["it"], (R["U"] - R["U"][-1]) / abs(R["U"][-1]), color=c, lw=1.8, label=nm)
            for s, ls in zip(SHELLS, LS):
                kl = f"k {e[s]:.2f}-{e[s + 1]:.2f}"
                axs[row, 1].plot(R["dit"], R["data_r"][:, s], color=c, ls=ls, lw=1.8, marker="o", ms=3,
                                 label=f"{nm}, {kl}" if nm == "HEFT" or row == 0 else None)
                axs[row, 2].plot(R["dit"], R["A_in"][:, s], color=c, ls=ls, lw=1.8, marker="o", ms=3)
            axs[row, 3].plot(R["dit"], R["kurt"], color=c, lw=1.8, marker="o", ms=3, label=f"{nm}: IC kurtosis")
            axs[row, 3].plot(R["dit"], R["A_out"][:, 3] - 1.0, color=c, lw=1.2, ls="--", label=f"{nm}: A outside - 1 (k 0.13-0.18)")
        axs[row, 2].axhspan(0.8, 1.0, color=GRID, zorder=0)
        axs[row, 3].axhspan(-0.02, 0.02, color=GRID, zorder=0)
        axs[row, 0].set_yscale("symlog", linthresh=1e-3)
        titles = ["(U - U_end) / |U_end|  (objective grows as the band opens)", "galaxies vs DATA: r, footprint",
                  "IC amplitude A vs prior, footprint (grey: 0.8-1.0)", "IC kurtosis; A outside - 1 (grey: +-0.02)"]
        for j, a in enumerate(axs[row]):
            a.axvline(50, color=MUTED, lw=0.8, ls="-.")
            a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
            for s_ in ("top", "right"):
                a.spines[s_].set_visible(False)
            a.set_title(titles[j], fontsize=9.5)
            if row == len(specs) - 1:
                a.set_xlabel("iteration (dash-dot: schedule end, settle after)")
        axs[row, 0].set_ylabel(lab, fontsize=10, fontweight="bold")
        axs[row, 1].set_ylim(0, 1.02)
        if row == 0:
            axs[row, 0].legend(frameon=False, fontsize=8.5)
            axs[row, 1].legend(frameon=False, fontsize=7, loc="lower right")
            axs[row, 3].legend(frameon=False, fontsize=7)
    fig.suptitle("Matched snapshot MAPs, S3 collapse vs HEFT: convergence (same data, method, seed; colour = tracer, "
                 "line style = k shell)", fontsize=11, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / f"{out}.png", dpi=150)
    print("->", FIG / f"{out}.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
