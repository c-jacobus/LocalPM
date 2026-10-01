"""HMF plot, KALEIDO `Stat_Plots.ipynb`-style (single-panel semilogy, N-body dotted underneath,
model solid on top, per-KALEIDO conventions)."""
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib.lines import Line2D

from plot_style import apply_style, savefig_both

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    d = onp.load(CACHE_DIR / "hmf_results.npz")
    apply_style()
    fig = plt.figure(figsize=(5, 3.5))
    ax = fig.add_subplot(111)

    mc_true, hmf_true = d["quijote_true_mass_ctrs"], d["quijote_true_hmf"]
    n_true = int(d["quijote_true_n_halos"])
    ax.semilogy(mc_true, hmf_true, color="grey", linestyle=":", lw=2, alpha=0.8,
               label=f"Quijote truth ($N_h$={n_true:,})")

    styles = {"baseline": ("C0", "--"), "a3": ("C3", "-")}
    labels = {"baseline": "Baseline (CIC)", "a3": "A3 (gated stencil)"}
    for tag in ("baseline", "a3"):
        if f"{tag}_mass_ctrs" not in d:
            continue
        mc, hmf = d[f"{tag}_mass_ctrs"], d[f"{tag}_hmf"]
        n_h = int(d[f"{tag}_n_halos"])
        color, ls = styles[tag]
        ax.semilogy(mc, hmf, color=color, linestyle=ls, lw=1.8,
                   label=f"{labels[tag]} ($N_h$={n_h:,})")

    ax.set_xlabel(r"$\log_{10}(M\,[h^{-1}M_\odot])$")
    ax.set_ylabel(r"$\mathrm{d}n\,/\,\mathrm{d}\log_{10}M\quad[h^3\,\mathrm{Mpc}^{-3}\,\mathrm{dex}^{-1}]$")
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title(r"Quijote fiducial, $z=0$, $1\,h^{-1}\mathrm{Gpc}$, $M_{\rm min}=1{\times}10^{13}$",
                fontsize=10)

    fig.tight_layout()
    out_path = RESULTS_DIR / "hmf_comparison"
    savefig_both(fig, str(out_path))
    print(f"Saved {out_path}.{{pdf,png}}")
    print("DONE")


if __name__ == "__main__":
    main()
