"""FINAL mesh-resolution comparison: baseline (no stencil) vs the validated best stencil config
(w=4, eps_soft=0.3*dx_mesh, resolution-MATCHED calibration -- STENCIL_RESULTS.md's domain-expert-
critique section has the full derivation of why this config was chosen and why per-resolution
recalibration is required). Supersedes `stencil_meshres_with_best_config.py` (which reflected the
now-retracted "best config = off" finding from before the softening/interpolation bugs were
found and fixed).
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
from quijote_meshres_sweep_run import CACHE_DIR as BASE_MESHRES_DIR
from stencil_meshres_sweep_run import CACHE_DIR as STENCIL_MESHRES_DIR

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
    res_pm_levels = [256, 512, 768, 1024]

    base_levels, stencil_levels = [], []
    for res_pm in res_pm_levels:
        base = onp.load(BASE_MESHRES_DIR / f"delta_meshres{res_pm}.npy")
        stencil = onp.load(STENCIL_MESHRES_DIR /
                           f"delta_stencil_meshres{res_pm}_w4_epsfrac0.3.npy")
        kb, Pab, Pbb, rb, nb = power_and_cross(base.astype(onp.float64),
                                               delta_truth.astype(onp.float64),
                                               BOXSIZE_SUPER, n_bins=RES_ANALYSIS // 2)
        ks, Pas, Pbs, rs, ns = power_and_cross(stencil.astype(onp.float64),
                                               delta_truth.astype(onp.float64),
                                               BOXSIZE_SUPER, n_bins=RES_ANALYSIS // 2)
        base_levels.append((res_pm, kb, Pab, Pbb, rb, nb))
        stencil_levels.append((res_pm, ks, Pas, Pbs, rs, ns))
        print(f"res_pm={res_pm}: loaded both baseline and stencil (w=4, eps=0.3dx, "
             f"resolution-matched calib)", flush=True)

    print(f"\n=== summary (baseline vs w=4/eps=0.3dx, resolution-matched calibration) ===",
         flush=True)
    summary = []
    for (res_pm, kb, Pab, Pbb, rb, nb), (_, ks, Pas, Pbs, rs, ns) in zip(base_levels,
                                                                        stencil_levels):
        row = {"res_pm": res_pm}
        ratio_b = onp.where(Pbb > 0, Pab / Pbb, onp.nan)
        ratio_s = onp.where(Pbs > 0, Pas / Pbs, onp.nan)
        print(f"res_pm={res_pm}:", flush=True)
        for kmax in (0.1, 0.3, 0.5, 1.0):
            band_b = (nb > 0) & (kb <= kmax)
            band_s = (ns > 0) & (ks <= kmax)
            dev_b = onp.abs(ratio_b[band_b] - 1)
            dev_s = onp.abs(ratio_s[band_s] - 1)
            max_b, max_s = float(onp.nanmax(dev_b)), float(onp.nanmax(dev_s))
            pct_improve = 100 * (max_b - max_s) / max_b
            print(f"   k<={kmax:.4f}: baseline max|P_ratio-1|={max_b:.4f}, "
                 f"stencil={max_s:.4f} ({pct_improve:+.1f}%)", flush=True)
            row[f"baseline_max_abs_P_ratio_minus1_k_le_{kmax}"] = max_b
            row[f"stencil_max_abs_P_ratio_minus1_k_le_{kmax}"] = max_s
            row[f"pct_improvement_k_le_{kmax}"] = pct_improve
        summary.append(row)

    with open(RESULTS_DIR / "stencil_meshres_final_compare.json", "w") as f:
        json.dump({"summary": summary, "res_particle": RES_ANALYSIS, "boxsize": BOXSIZE_SUPER,
                  "k_nyquist": float(K_NYQ), "stencil_config": "w=4, eps_soft=0.3*dx_mesh, "
                  "resolution-matched calibration"}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    n_levels = len(res_pm_levels)

    ax = axes[0]
    for i, ((res_pm, kb, Pab, Pbb, rb, nb), (_, ks, Pas, Pbs, rs, ns)) in enumerate(
            zip(base_levels, stencil_levels)):
        color = cmap(i / max(1, n_levels - 1))
        valid_b = nb > 0
        ratio_b = onp.where(Pbb > 0, Pab / Pbb, onp.nan)
        ax.semilogx(kb[valid_b], ratio_b[valid_b], "--", lw=1.3, color=color, alpha=0.6,
                   label=f"res_pm={res_pm}, baseline")
        valid_s = ns > 0
        ratio_s = onp.where(Pbs > 0, Pas / Pbs, onp.nan)
        ax.semilogx(ks[valid_s], ratio_s[valid_s], "-", lw=2.0, color=color,
                   label=f"res_pm={res_pm}, +stencil")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhspan(0.99, 1.01, color="green", alpha=0.08)
    ax.axvline(1.0, color="red", ls=":", lw=0.8)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm ours}/P_{\rm Quijote}$")
    ax.set_title("P(k) ratio: mesh resolution, baseline (dashed) vs\nw=4 stencil at "
                "eps=0.3*dx_mesh, resolution-matched calib (solid)")
    ax.set_xlim(right=K_NYQ)
    ax.set_ylim(0.0, 1.6)
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    for i, ((res_pm, kb, Pab, Pbb, rb, nb), (_, ks, Pas, Pbs, rs, ns)) in enumerate(
            zip(base_levels, stencil_levels)):
        color = cmap(i / max(1, n_levels - 1))
        valid_b = nb > 0
        ax.semilogx(kb[valid_b], rb[valid_b], "--", lw=1.3, color=color, alpha=0.6)
        valid_s = ns > 0
        ax.semilogx(ks[valid_s], rs[valid_s], "-", lw=2.0, color=color)
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhspan(0.99, 1.0, color="green", alpha=0.08)
    ax.axvline(1.0, color="red", ls=":", lw=0.8)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_title("Phase correlation: baseline (dashed) vs +stencil (solid)")
    ax.set_xlim(right=K_NYQ)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("Stencil-PM FINAL result: mesh-resolution sweep, validated best config "
                "(w=4, eps=0.3*dx_mesh)\nlargest relative gain at COARSER mesh resolution, "
                "where the missing short-range force is a bigger share of the deficit",
                fontsize=11)

    outpath = RESULTS_DIR / "stencil_meshres_final_compare.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
