"""Plots G2's own decisive sweep -- P(k) ratio and r(k) across (res_pm, n_q), each compared
against the real Quijote ground truth at whichever resolution is common to both sides (this
project's own standing rule, generalized for tessellation's own possibly-finer-than-particle
deposit mesh -- see `tessellation_phase0.g2_decisive_sweep`'s own comments)."""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from abacus_realphase_wholebox_vs_abacus_res768 import power_and_cross, fourier_downsample
from quijote_realphase_wholebox_compare import BOXSIZE_SUPER, RES_PM as RES_PARTICLE
from quijote_meshres_sweep_run import CACHE_DIR as BASE_MESHRES_DIR
from tessellation_phase0 import CACHE_DIR, build_quijote_true_field

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12, "axes.labelsize": 15, "axes.titlesize": 13,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.edgecolor": "black", "axes.linewidth": 1.2,
    "savefig.facecolor": "white", "axes.facecolor": "white", "text.color": "black",
})


def compare_one(delta, res_pm, delta_truth_native):
    res_cmp = min(res_pm, RES_PARTICLE)
    if res_pm > res_cmp:
        delta_cmp = fourier_downsample(delta.astype(onp.float64), res_cmp)
    else:
        delta_cmp = delta.astype(onp.float64)
    if RES_PARTICLE > res_cmp:
        delta_truth = fourier_downsample(delta_truth_native.astype(onp.float64), res_cmp)
    else:
        delta_truth = delta_truth_native.astype(onp.float64)
    return power_and_cross(delta_cmp, delta_truth, BOXSIZE_SUPER, n_bins=res_cmp // 2)


def main():
    delta_truth_native = build_quijote_true_field(RES_PARTICLE)
    delta_cic_1024 = onp.load(BASE_MESHRES_DIR / "delta_meshres1024.npy")
    k0, Pa0, Pb0, r0, n0 = compare_one(delta_cic_1024, 1024, delta_truth_native)

    res_pm_levels = [256, 512, 768, 1024]
    n_q_levels = [1, 4, 8]
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    cmap = plt.get_cmap("plasma")

    for ax_idx, res_pm in enumerate(res_pm_levels):
        ax = axes.flat[ax_idx]
        valid0 = n0 > 0
        ratio0 = onp.where(Pb0 > 0, Pa0 / Pb0, onp.nan)
        ax.semilogx(k0[valid0], ratio0[valid0], "k--", lw=1.5, label="CIC, res_pm=1024 (baseline)")
        for i, n_q in enumerate(n_q_levels):
            path = CACHE_DIR / f"tess_delta_respm{res_pm}_nq{n_q}.npy"
            delta = onp.load(path)
            k, Pa, Pb, r, n_modes = compare_one(delta, res_pm, delta_truth_native)
            valid = n_modes > 0
            ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
            ax.semilogx(k[valid], ratio[valid], "-", marker="o", ms=3,
                       color=cmap(i / max(1, len(n_q_levels) - 1)),
                       label=f"tessellation, n_q={n_q}")
        ax.axhline(1.0, color="gray", ls=":", lw=1)
        ax.axhspan(0.99, 1.01, color="green", alpha=0.08)
        ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm ours}/P_{\rm Quijote}$")
        ax.set_title(f"res_pm={res_pm}")
        ax.set_ylim(0.5, 1.6)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3, which="both")

    fig.suptitle("Tessellation G2: P(k) ratio vs real Quijote ground truth, by res_pm and n_q\n"
                "(black dashed = CIC-at-1024 baseline, max|P_ratio-1| k<=1.0 = 0.1324, in every "
                "panel for reference)", fontsize=12)
    outpath = RESULTS_DIR / "tessellation_g2_pk_ratio.png"
    fig.savefig(outpath, dpi=150)
    print(f"Saved {outpath}", flush=True)

    # Second figure: the single decisive comparison -- best tessellation config vs CIC baseline,
    # both P(k) ratio and r(k).
    fig2, axes2 = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
    delta_best = onp.load(CACHE_DIR / "tess_delta_respm512_nq1.npy")
    k_best, Pa_best, Pb_best, r_best, n_best = compare_one(delta_best, 512, delta_truth_native)
    K_NYQ = onp.pi * RES_PARTICLE / BOXSIZE_SUPER

    ax = axes2[0]
    ax.semilogx(k0[valid0], ratio0[valid0], "k--", lw=1.8, label="CIC, res_pm=1024 (baseline)")
    valid_best = n_best > 0
    ratio_best = onp.where(Pb_best > 0, Pa_best / Pb_best, onp.nan)
    ax.semilogx(k_best[valid_best], ratio_best[valid_best], "-", marker="o", ms=3,
               color="tab:green", lw=2, label="tessellation, res_pm=512, n_q=1")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhspan(0.99, 1.01, color="green", alpha=0.08, label="1% target")
    ax.axvline(1.0, color="red", ls=":", lw=0.8)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm ours}/P_{\rm Quijote}$")
    ax.set_title("P(k) ratio: best tessellation config vs CIC-1024 baseline")
    ax.set_xlim(right=K_NYQ)
    ax.set_ylim(0.7, 1.3)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    ax = axes2[1]
    ax.semilogx(k0[valid0], r0[valid0], "k--", lw=1.8, label="CIC, res_pm=1024 (baseline)")
    ax.semilogx(k_best[valid_best], r_best[valid_best], "-", marker="o", ms=3,
               color="tab:green", lw=2, label="tessellation, res_pm=512, n_q=1")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhspan(0.99, 1.0, color="green", alpha=0.08, label="1% target")
    ax.axvline(1.0, color="red", ls=":", lw=0.8)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_title("Phase correlation: best tessellation config vs CIC-1024 baseline")
    ax.set_xlim(right=K_NYQ)
    ax.set_ylim(0.9, 1.02)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    fig2.suptitle("G2 DECISIVE result: tessellation at res_pm=512 (8x fewer mesh cells) beats "
                "CIC at res_pm=1024", fontsize=12)
    outpath2 = RESULTS_DIR / "tessellation_g2_decisive.png"
    fig2.savefig(outpath2, dpi=150)
    print(f"Saved {outpath2}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
