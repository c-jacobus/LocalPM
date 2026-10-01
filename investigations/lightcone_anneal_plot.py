"""Sec 60.5 figure: the optimization loop in the lightcone geometry, Wiener start vs endpoint.

Per shell of the OBSERVED cube's own initial field (Tukey-apodised, as `lightcone_anneal_collapse`
measures it): `r` with the truth and the amplitude `A`. A posterior mean has `A = r` (sec 58.8), so
`A > r` in a shell is uncorrelated excess power. Rows are the two tracer densities; colour is the
preconditioner scheme (measured once at the Wiener start / re-measured at 30% and 60% of the run /
re-measured with non-positive shell estimates never allowed to set the mass); line style is where
the band stops (dashed: at the freeze cap 0.6; solid: opened on to 1.2); dotted is the Wiener start. Only SC-barrier runs are drawn (sec 60.3).

usage: python lightcone_anneal_plot.py
"""
import json
from pathlib import Path

import numpy as np

from hs_plot_statplots_style import FIG, plt

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/lightcone_hmc")
SCHEME = {"start": ("#2a78d6", "preconditioner from WF start"),     # validated slots 1-3
          "refresh": ("#eb6834", "re-measured at 30%, 60%"),
          "robust": ("#1baf7a", "re-measured, non-positive shells kept")}
BAND_LS = {"0.6": "--", "1.2": "-"}
ROWS = [(r"$\bar n = 3\times10^{-4}$",
         [("anneal_0_s60sc_mmeas_n3e4_kf06", "0.6", "start"),
          ("anneal_0_s60sc_mmeas_n3e4", "1.2", "start"),
          ("anneal_0_s60sc_n3e4_kf06_refresh", "0.6", "refresh"),
          ("anneal_0_s60sc_n3e4_kf12_refresh", "1.2", "refresh"),
          ("anneal_0_s60sc_n3e4_kf12_robust", "1.2", "robust")]),
        (r"$\bar n = 3\times10^{-3}$",
         [("anneal_0_s60sc_mmeas_kf06", "0.6", "start"),
          ("anneal_0_s60sc_mmeas", "1.2", "start"),
          ("anneal_0_s60sc_n3e3_kf06_refresh", "0.6", "refresh"),
          ("anneal_0_s60sc_n3e3_kf12_refresh", "1.2", "refresh"),
          ("anneal_0_s60sc_n3e3_kf12_robust", "1.2", "robust")])]


def main():
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.6), sharex=True)
    for row, (dens, runs) in enumerate(ROWS):
        drew_start = False
        for tag, band, scheme in runs:
            p = R / f"{tag}.json"
            if not p.exists():
                continue
            m = json.load(open(p))
            e = np.array(m["cube_edges"])
            kc = np.sqrt(e[:-1] * e[1:])
            start, end = m["meta"][0], m["meta"][-1]
            col, what = SCHEME[scheme]
            lab = f"band to {band}, {what}"
            for ax, key in zip(axs[row], ("cube_r", "cube_A")):
                if not drew_start:
                    ax.plot(kc, start[key], ":", color="0.45", lw=1.5, marker=".", ms=4,
                            label="Wiener start")
                ax.plot(kc, end[key], BAND_LS[band], color=col, lw=2,
                        marker="o" if band == "1.2" else None, ms=4, label=lab)
            drew_start = True
            print(f"  {tag:34s} r " + " ".join(f"{v:.2f}" for v in end["cube_r"][:8])
                  + "  A " + " ".join(f"{v:.2f}" for v in end["cube_A"][:8]))
        axs[row, 0].set_ylabel(f"{dens}\n" + r"$r(\hat x, x)$, observed cube")
        axs[row, 1].set_ylabel(r"$A = {\rm rms}(\hat x)/{\rm rms}(x)$")
        axs[row, 0].set_ylim(-0.05, 1.05)
        axs[row, 1].set_ylim(0, 3.0)
        for ax in axs[row]:
            ax.set_xscale("log")
            ax.axhline(1.0, color="0.7", lw=1, ls="--")
    for ax in axs[1]:
        ax.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
    axs[1, 1].legend(*axs[0, 1].get_legend_handles_labels(), frameon=False, fontsize=8,
                     loc="upper left")
    fig.suptitle("optimization loop in the lightcone geometry (SC barrier, corner observer, "
                 "100 iterations)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "lightcone_anneal_loop.png", dpi=140)
    print(f"  wrote {FIG / 'lightcone_anneal_loop.png'}")


if __name__ == "__main__":
    main()
