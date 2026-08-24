"""Figure for the RES_PM=768 whole-box result (RESULTS.md's "RES_PM=768 whole-box rerun,
completed" section, CLAUDE.md's new RES_PM=768-minimum-resolution convention): side-by-side
density-contrast slices (ours vs Abacus's own real z=0.2 field) plus the spectral ratios
(P_ratio(k), r(k)) already computed and cached by
`abacus_realphase_wholebox_vs_abacus_res768.py` -- pure postprocessing on cached data, no rerun of
dynamics or of the Abacus field reduction. Reuses `plot_discodj_pm_baseline_compare.py`'s own PRD-
style rcParams convention.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 16,
    "axes.titlesize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "black",
})

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_realphase_wholebox_vs_abacus_res768")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
RES_PM = 768
BOXSIZE_SUPER = 2000.0
K_NYQ = 1.2063715789784806
Z_FINAL = 0.2
N_P = 16


def main():
    with open(RESULTS_DIR / "abacus_realphase_wholebox_vs_abacus_res768.json") as f:
        res = json.load(f)
    rows = res["rows"]
    k = onp.array([r["k"] for r in rows])
    P_ratio = onp.array([r["P_ratio"] for r in rows])
    r_k = onp.array([r["r"] for r in rows])

    ours = onp.load(CACHE_DIR / "our_wholebox_realphase_delta_deconv768.npy", mmap_mode="r")
    abacus = onp.load(CACHE_DIR / "abacus_real_delta_deconv_res768_z02.npy", mmap_mode="r")

    sl = RES_PM // 2
    slab_thickness = 4  # cells, averaged -- a single cell at this resolution is noisy to view
    ours_slice = onp.asarray(ours[sl:sl + slab_thickness]).mean(axis=0)
    abacus_slice = onp.asarray(abacus[sl:sl + slab_thickness]).mean(axis=0)
    extent = [0, BOXSIZE_SUPER, 0, BOXSIZE_SUPER]

    vmax = onp.percentile(onp.abs(abacus_slice), 99)

    fig, axes = plt.subplots(2, 2, figsize=(11, 10.5), constrained_layout=True)

    ax = axes[0, 0]
    ax.imshow(ours_slice, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", extent=extent)
    ax.set_title("Ours (HYP-PM, real-phase IC, whole box)")
    ax.set_xlabel("x [Mpc/h]"); ax.set_ylabel("y [Mpc/h]")

    ax = axes[0, 1]
    im = ax.imshow(abacus_slice, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower",
                   extent=extent)
    ax.set_title(f"Abacus's own real z={Z_FINAL} field (same phases)")
    ax.set_xlabel("x [Mpc/h]"); ax.set_ylabel("y [Mpc/h]")
    fig.colorbar(im, ax=axes[0, 1], shrink=0.8, label=r"$\delta$")

    ax = axes[1, 0]
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axvline(0.1, color="gray", ls="--", lw=0.8)
    ax.axvline(K_NYQ, color="red", ls=":", lw=1, label="k_Nyquist")
    ax.semilogx(k, P_ratio, "o-", ms=4, color="#1f77b4")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm ours}/P_{\rm Abacus}$")
    ax.set_ylim(0.5, 1.5)
    ax.set_title("P(k) ratio")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1, 1]
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axvline(0.1, color="gray", ls="--", lw=0.8)
    ax.axvline(K_NYQ, color="red", ls=":", lw=1, label="k_Nyquist")
    ax.semilogx(k, r_k, "o-", ms=4, color="#2ca02c")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_ylim(0.9, 1.01)
    ax.set_title("Phase correlation r(k)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    fig.suptitle(f"RES_PM={RES_PM} (dx={BOXSIZE_SUPER/RES_PM:.4f} Mpc/h), whole box, real-phase "
                f"IC, N_P={N_P}, z={Z_FINAL} -- default minimum production resolution",
                fontsize=13)

    outpath = RESULTS_DIR / "abacus_realphase_wholebox_res768_fields_and_ratios.png"
    fig.savefig(outpath, dpi=150)
    print(f"Saved {outpath}")


if __name__ == "__main__":
    main()
