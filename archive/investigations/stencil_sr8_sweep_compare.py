"""SR8 -- compresses the stencil-width sweep (w=0..4, M=1, RES_PM=1024/RES_PARTICLE=512/N_P=16,
whole-box, no crop, real-phase Quijote IC) into k-resolved P_ratio/r(k) against the SAME
already-validated real N-body ground truth used throughout this project's Quijote track. Reports
max|P_ratio-1| AND the k where it occurs (not band means alone), per SR8's own reporting spec and
this project's own standing "report the worst k, not just the aggregate" rule.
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

    w_levels = [0, 1, 2, 3, 4]
    levels = []
    for w in w_levels:
        path = CACHE_DIR / f"delta_stencil_w{w}.npy"
        if not path.exists():
            print(f"w={w}: not available, skipping", flush=True)
            continue
        delta = onp.load(path)
        k, Pa, Pb, r, n_modes = power_and_cross(delta.astype(onp.float64),
                                                delta_truth.astype(onp.float64),
                                                BOXSIZE_SUPER, n_bins=RES_ANALYSIS // 2)
        levels.append((w, k, Pa, Pb, r, n_modes))
        print(f"w={w}: loaded, {len(k)} k-bins, k_max={k[n_modes>0].max():.4f}", flush=True)

    print(f"\n=== summary (k<=0.1 / 0.3 / 0.5 / 1.0 / full to k_Nyq={K_NYQ:.4f}) ===", flush=True)
    summary = []
    for w, k, Pa, Pb, r, n_modes in levels:
        ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
        row = {"w": w}
        print(f"w={w}:", flush=True)
        for kmax in (0.1, 0.3, 0.5, 1.0, K_NYQ):
            band = (n_modes > 0) & (k <= kmax)
            if not onp.any(band):
                continue
            dev = onp.abs(ratio[band] - 1)
            i_worst = onp.nanargmax(dev)
            k_band = k[band]
            i_worst_r = onp.nanargmax((1 - r[band]))
            print(f"   k<={kmax:.4f}: mean(P_ratio)={onp.nanmean(ratio[band]):.4f}  "
                 f"max|P_ratio-1|={dev[i_worst]:.4f} at k={k_band[i_worst]:.4f}  "
                 f"max(1-r)={(1-r[band])[i_worst_r]:.4e} at k={k_band[i_worst_r]:.4f}", flush=True)
            row[f"mean_P_ratio_k_le_{kmax}"] = float(onp.nanmean(ratio[band]))
            row[f"max_abs_P_ratio_minus1_k_le_{kmax}"] = float(dev[i_worst])
            row[f"k_at_max_abs_P_ratio_minus1_k_le_{kmax}"] = float(k_band[i_worst])
            row[f"max_1_minus_r_k_le_{kmax}"] = float((1 - r[band])[i_worst_r])
            row[f"k_at_max_1_minus_r_k_le_{kmax}"] = float(k_band[i_worst_r])
        summary.append(row)

    print("\n=== design-brief baselines to beat (RES_PM=1024, no short range, w=0) ===",
         flush=True)
    print("max|P_ratio-1| = 0.0108 (k<=0.1), 0.041 (k<=0.5), 0.132 (k<=1.0); "
         "max(1-r) = 1.40e-4 (k<=0.1), 1.4e-2 (k<=0.5)", flush=True)

    with open(RESULTS_DIR / "stencil_sr8_sweep_compare.json", "w") as f:
        json.dump({"summary": summary, "res_particle": RES_ANALYSIS, "res_pm": RES_PM_FIXED,
                  "boxsize": BOXSIZE_SUPER, "k_nyquist": float(K_NYQ),
                  "levels": [{"w": l[0], "k": l[1].tolist(),
                              "P_ratio": onp.where(l[3] > 0, l[2] / l[3], onp.nan).tolist(),
                              "r": l[4].tolist(), "n_modes": l[5].tolist()} for l in levels]},
                 f, indent=2)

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
    ax.set_title(f"P(k) ratio, WHOLE BOX (no crop) vs stencil width\n"
                f"RES_PM={RES_PM_FIXED}, RES_PARTICLE={RES_ANALYSIS}, M=1")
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
    ax.set_title("Phase correlation, WHOLE BOX (no crop) vs stencil width")
    ax.set_xlim(right=K_NYQ)
    ax.set_ylim(0.0, 1.02)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("Stencil-PM short-range correction: Quijote whole-box stencil-width sweep "
                f"(particles fixed at 512^3, RES_PM=1024, M=1)", fontsize=12)

    outpath = RESULTS_DIR / "stencil_sr8_sweep_compare.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
