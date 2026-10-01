"""FINAL SR8 w-sweep figure at the corrected softening (eps_soft=0.3*dx_mesh, RES_PM=1024) --
supersedes `stencil_sr8_sweep_compare.py` (which used the buggy eps=0.05 default and showed a
monotonic WORSENING with w; STENCIL_RESULTS.md's domain-expert-critique section has the full
before/after account). With the softening and interpolation-table bugs fixed, increasing w now
gives a clean, monotonic, diminishing-returns IMPROVEMENT -- the trend the original design brief
predicted.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from abacus_realphase_wholebox_vs_abacus_res768 import power_and_cross
from quijote_realphase_wholebox_compare import (
    BOXSIZE_SUPER, RES_PM as RES_ANALYSIS, CACHE_DIR as WHOLEBOX_CACHE_DIR,
)
from stencil_sr8_sweep_run import CACHE_DIR, RES_PM_FIXED

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
K_NYQ = onp.pi * RES_ANALYSIS / BOXSIZE_SUPER

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 15,
    "axes.titlesize": 13,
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


def main():
    delta_truth = onp.load(WHOLEBOX_CACHE_DIR / "quijote_true_delta_deconv_res512_z0.npy")

    levels_spec = [(0, "delta_stencil_w0.npy")] + [
        (w, f"delta_stencil_w{w}_eps0.2930.npy") for w in (1, 2, 3, 4)
    ]
    levels = []
    for w, fname in levels_spec:
        path = CACHE_DIR / fname
        delta = onp.load(path)
        k, Pa, Pb, r, n_modes = power_and_cross(delta.astype(onp.float64),
                                                delta_truth.astype(onp.float64),
                                                BOXSIZE_SUPER, n_bins=RES_ANALYSIS // 2)
        levels.append((w, k, Pa, Pb, r, n_modes))
        print(f"w={w}: loaded", flush=True)

    print(f"\n=== summary (k<=0.1 / 0.3 / 0.5 / 1.0, eps_soft=0.3*dx_mesh) ===", flush=True)
    summary = []
    for w, k, Pa, Pb, r, n_modes in levels:
        ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
        row = {"w": w}
        print(f"w={w}:", flush=True)
        for kmax in (0.1, 0.3, 0.5, 1.0, K_NYQ):
            band = (n_modes > 0) & (k <= kmax)
            dev = onp.abs(ratio[band] - 1)
            i_worst = onp.nanargmax(dev)
            print(f"   k<={kmax:.4f}: mean(P_ratio)={onp.nanmean(ratio[band]):.4f}  "
                 f"max|P_ratio-1|={dev[i_worst]:.4f} at k={k[band][i_worst]:.4f}  "
                 f"max(1-r)={onp.nanmax(1-r[band]):.4e}", flush=True)
            row[f"mean_P_ratio_k_le_{kmax}"] = float(onp.nanmean(ratio[band]))
            row[f"max_abs_P_ratio_minus1_k_le_{kmax}"] = float(dev[i_worst])
            row[f"max_1_minus_r_k_le_{kmax}"] = float(onp.nanmax(1 - r[band]))
        summary.append(row)

    with open(RESULTS_DIR / "stencil_sr8_final_compare.json", "w") as f:
        json.dump({"summary": summary, "res_particle": RES_ANALYSIS, "res_pm": RES_PM_FIXED,
                  "eps_soft_frac_of_dx_mesh": 0.3, "boxsize": BOXSIZE_SUPER,
                  "k_nyquist": float(K_NYQ)}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    n_levels = len(levels)

    ax = axes[0]
    for i, (w, k, Pa, Pb, r, n_modes) in enumerate(levels):
        valid = n_modes > 0
        ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
        ax.semilogx(k[valid], ratio[valid], "-", marker="o", ms=3,
                   color=cmap(i / max(1, n_levels - 1)), label=f"w={w}")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhspan(0.99, 1.01, color="green", alpha=0.08, label="1% target")
    ax.axvline(1.0, color="red", ls=":", lw=0.8)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm ours}/P_{\rm Quijote}$")
    ax.set_title(f"P(k) ratio, stencil-width sweep -- CORRECTED softening\n"
                f"(eps_soft=0.3*dx_mesh), RES_PM={RES_PM_FIXED}, RES_PARTICLE={RES_ANALYSIS}")
    ax.set_xlim(right=K_NYQ)
    ax.set_ylim(0.0, 1.6)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    for i, (w, k, Pa, Pb, r, n_modes) in enumerate(levels):
        valid = n_modes > 0
        ax.semilogx(k[valid], r[valid], "-", marker="o", ms=3,
                   color=cmap(i / max(1, n_levels - 1)), label=f"w={w}")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhspan(0.99, 1.0, color="green", alpha=0.08, label="1% target")
    ax.axvline(1.0, color="red", ls=":", lw=0.8)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_title("Phase correlation, stencil-width sweep -- CORRECTED softening")
    ax.set_xlim(right=K_NYQ)
    ax.set_ylim(0.0, 1.02)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("Stencil-PM CORRECTED result: increasing w now gives a genuine, monotonic, "
                "diminishing-returns improvement\n(vs the earlier eps=0.05 bug's monotonic "
                "WORSENING -- see STENCIL_RESULTS.md)", fontsize=11)

    outpath = RESULTS_DIR / "stencil_sr8_final_compare.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
