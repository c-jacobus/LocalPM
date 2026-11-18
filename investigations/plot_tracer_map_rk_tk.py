"""REALISTIC_HALO_MODEL.md 7.47-7.49: r(k) and T(k) = P_x / P_truth of the matched S3 / HEFT MAP matter fields against the
Abacus N-body truth, with the forward of the TRUE ICs (the ceiling), from snapshot_tracer_diff's records (inside the
footprint, band-passed over the whole box; T = r A with A = sqrt(P_MAP / P_truth)).
    python plot_tracer_map_rk_tk.py OUT 'ROW_LABEL:DIFF_JSON' [...]   -> figures/OUT.png"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parents[1] / "results"
FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)   # figures here, data in results/ (user, 2026-10-23)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main(out, specs):
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlecolor": INK})
    fig, axs = plt.subplots(len(specs), 2, figsize=(12, 3.4 * len(specs) + 0.6), squeeze=False)
    for i, sp in enumerate(specs):
        lab, fn = sp.split(":")
        d = json.load(open(RES / fn)); m = d["matter_footprint"]; la, lb = d["labels"]
        k = onp.asarray(m["k"])
        curves = [(f"MAP, {la}", m["r_a"], m["A_a"], "#2a78d6", "o", "-"),
                  (f"MAP, {lb}", m["r_b"], m["A_b"], "#eb6834", "s", "-"),
                  ("forward of the true ICs (ceiling)", m["r_truefwd"], m["A_truefwd"], MUTED, None, ":")]
        for nm, r, A, c, mk, ls in curves:
            r, A = onp.asarray(r), onp.asarray(A)
            axs[i, 0].plot(k, r, color=c, marker=mk, ms=5, mec="white", lw=2, ls=ls, label=nm)
            axs[i, 1].plot(k, r * A, color=c, marker=mk, ms=5, mec="white", lw=2, ls=ls, label=nm)
        axs[i, 0].set_ylim(0, 1.02); axs[i, 1].set_ylim(0, 1.3); axs[i, 1].axhline(1, color=INK, lw=0.7)
        axs[i, 0].set_ylabel(f"{lab}\n" + r"$r(k)$"); axs[i, 1].set_ylabel(r"$T(k) = P_\times / P_{\rm truth}$")
        for a in axs[i]:
            a.set_xscale("log"); a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
            a.axvline(0.4, color=MUTED, lw=0.8, ls="--")
            for s_ in ("top", "right"):
                a.spines[s_].set_visible(False)
            if i == len(specs) - 1:
                a.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
        if i == 0:
            axs[i, 0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle("Matched MAP matter fields vs the Abacus N-body truth, inside the 250 Mpc/h footprint (40 Mpc/h edge strip "
                 "excluded); dashed = the likelihood band cap 0.4", fontsize=10.5, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / f"{out}.png", dpi=150)
    print("->", FIG / f"{out}.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
