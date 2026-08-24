"""Figure for the Quijote whole-box baseline (`quijote_realphase_wholebox_compare.py`): side-by-
side density-contrast slices (ours vs Quijote's own real N-body z=0 ground truth) plus the
spectral ratios (P_ratio(k), r(k)) already computed and cached -- pure postprocessing on cached
data, no rerun. Mirrors `plot_abacus_realphase_wholebox_res768_fields.py`'s own layout/convention
exactly, so the two "standard" baseline figures read as one system.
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

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_realphase_wholebox_compare")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"


def main():
    with open(RESULTS_DIR / "quijote_realphase_wholebox_compare.json") as f:
        res = json.load(f)
    rows = res["rows"]
    res_pm = res["res_pm"]
    boxsize = res["boxsize"]
    k_nyq = res["k_nyquist"]
    z_init = res["z_init"]
    n_p = res["n_p"]

    k = onp.array([r["k"] for r in rows])
    P_ratio = onp.array([r["P_ratio"] for r in rows])
    r_k = onp.array([r["r"] for r in rows])

    ours = onp.load(CACHE_DIR / f"our_wholebox_realphase_delta_deconv{res_pm}.npy", mmap_mode="r")
    quijote = onp.load(CACHE_DIR / f"quijote_true_delta_deconv_res{res_pm}_z0.npy", mmap_mode="r")

    sl = res_pm // 2
    slab_thickness = 4  # cells, averaged -- a single cell is noisy to view
    ours_slice = onp.asarray(ours[sl:sl + slab_thickness]).mean(axis=0)
    quijote_slice = onp.asarray(quijote[sl:sl + slab_thickness]).mean(axis=0)
    extent = [0, boxsize, 0, boxsize]

    vmax = onp.percentile(onp.abs(quijote_slice), 99)

    fig, axes = plt.subplots(2, 2, figsize=(11, 10.5), constrained_layout=True)

    ax = axes[0, 0]
    ax.imshow(ours_slice, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", extent=extent)
    ax.set_title("Ours (HYP-PM, real-phase Quijote IC, whole box)")
    ax.set_xlabel("x [Mpc/h]"); ax.set_ylabel("y [Mpc/h]")

    ax = axes[0, 1]
    im = ax.imshow(quijote_slice, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower",
                   extent=extent)
    ax.set_title("Quijote's own real N-body z=0 field (same phases)")
    ax.set_xlabel("x [Mpc/h]"); ax.set_ylabel("y [Mpc/h]")
    fig.colorbar(im, ax=axes[0, 1], shrink=0.8, label=r"$\delta$")

    ax = axes[1, 0]
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axvline(0.1, color="gray", ls="--", lw=0.8)
    ax.axvline(k_nyq, color="red", ls=":", lw=1, label="k_Nyquist")
    ax.semilogx(k, P_ratio, "o-", ms=4, color="#1f77b4")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm ours}/P_{\rm Quijote}$")
    ax.set_ylim(0.5, 1.5)
    ax.set_title("P(k) ratio")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1, 1]
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axvline(0.1, color="gray", ls="--", lw=0.8)
    ax.axvline(k_nyq, color="red", ls=":", lw=1, label="k_Nyquist")
    ax.semilogx(k, r_k, "o-", ms=4, color="#2ca02c")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_ylim(0.4, 1.01)
    ax.set_title("Phase correlation r(k)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    fig.suptitle(f"Quijote fiducial baseline: RES_PM={res_pm} (dx={boxsize/res_pm:.4f} Mpc/h), "
                f"whole box, real-phase IC,\nz_ic={z_init:.0f}->z=0, N_P={n_p}, real N-body "
                f"ground truth", fontsize=12)

    outpath = RESULTS_DIR / "quijote_realphase_wholebox_fields_and_ratios.png"
    fig.savefig(outpath, dpi=150)
    print(f"Saved {outpath}")


if __name__ == "__main__":
    main()
