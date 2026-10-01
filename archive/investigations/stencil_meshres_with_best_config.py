"""Per explicit user request: "experiment with mesh resolution once the stencil is added,
remaking the mesh-scale spectra plots using the best stencil config." SR8 (`stencil_sr8_sweep_
compare.py`) and the strength diagnostic (`stencil_strength_diagnostic.py`) together establish,
decisively, that the BEST stencil configuration found in this investigation is OFF (`w=0`, or any
`w>0` at a strength small enough to be statistically indistinguishable from off) -- every tested
`w in {1,2,3,4}` at the calibrated strength, and every tested strength at `w=1`, either does
nothing measurable or makes the k<=0.3-1.0 deficit worse, never better. See STENCIL_RESULTS.md's
"Verdict on Stencil-PM" section for the full diagnosis.

Consequently, this script does not need to rerun any NEW stencil dynamics: the mesh-resolution
sweep "with the best stencil config" is, by the sweep's own finding, IDENTICAL to the existing
no-stencil mesh sweep (`quijote_meshres_sweep_run.py`/`_compare.py`, RES_PM in
{256,512,768,1024}, particles fixed at Quijote's own native 512^3, real-phase IC, whole box, no
crop, real N-body ground truth) -- reused here unmodified, just relabeled and re-plotted under
the stencil investigation's own name with an explicit caption stating why no stencil correction
is included.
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
from quijote_meshres_sweep_run import CACHE_DIR as MESHRES_CACHE_DIR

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
    levels = []
    for res_pm in res_pm_levels:
        path = MESHRES_CACHE_DIR / f"delta_meshres{res_pm}.npy"
        if not path.exists():
            print(f"res_pm={res_pm}: not available, skipping", flush=True)
            continue
        delta = onp.load(path)
        k, Pa, Pb, r, n_modes = power_and_cross(delta.astype(onp.float64),
                                                delta_truth.astype(onp.float64),
                                                BOXSIZE_SUPER, n_bins=RES_ANALYSIS // 2)
        levels.append((res_pm, k, Pa, Pb, r, n_modes))
        print(f"res_pm={res_pm}: loaded (best stencil config = OFF, per SR8's own finding)",
             flush=True)

    print(f"\n=== summary, best stencil config (=OFF) x mesh resolution ===", flush=True)
    summary = []
    for res_pm, k, Pa, Pb, r, n_modes in levels:
        ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
        row = {"res_pm": res_pm}
        for kmax in (0.1, 0.5, 1.0, K_NYQ):
            band = (n_modes > 0) & (k <= kmax)
            if not onp.any(band):
                continue
            dev = onp.abs(ratio[band] - 1)
            i_worst = onp.nanargmax(dev)
            print(f"res_pm={res_pm}, k<={kmax:.4f}: mean(P_ratio)={onp.nanmean(ratio[band]):.4f}  "
                 f"max|P_ratio-1|={dev[i_worst]:.4f} at k={k[band][i_worst]:.4f}  "
                 f"max(1-r)={onp.nanmax(1-r[band]):.4e}", flush=True)
            row[f"mean_P_ratio_k_le_{kmax}"] = float(onp.nanmean(ratio[band]))
            row[f"max_abs_P_ratio_minus1_k_le_{kmax}"] = float(dev[i_worst])
            row[f"max_1_minus_r_k_le_{kmax}"] = float(onp.nanmax(1 - r[band]))
        summary.append(row)

    with open(RESULTS_DIR / "stencil_meshres_with_best_config.json", "w") as f:
        json.dump({"summary": summary, "note": "best stencil config = OFF, per SR8 + the "
                  "strength diagnostic (see STENCIL_RESULTS.md); identical data to "
                  "quijote_meshres_sweep_compare.json, relabeled for this investigation",
                  "res_particle": RES_ANALYSIS, "boxsize": BOXSIZE_SUPER,
                  "k_nyquist": float(K_NYQ)}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    n_levels = len(levels)

    ax = axes[0]
    for i, (res_pm, k, Pa, Pb, r, n_modes) in enumerate(levels):
        valid = n_modes > 0
        ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
        ax.semilogx(k[valid], ratio[valid], "-", marker="o", ms=3,
                   color=cmap(i / max(1, n_levels - 1)), label=f"res_pm={res_pm}")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhspan(0.99, 1.01, color="green", alpha=0.08, label="1% target")
    ax.axvline(1.0, color="red", ls=":", lw=0.8)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm ours}/P_{\rm Quijote}$")
    ax.set_title("P(k) ratio vs mesh resolution -- BEST stencil config found: OFF")
    ax.set_xlim(right=K_NYQ)
    ax.set_ylim(0.0, 1.6)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    for i, (res_pm, k, Pa, Pb, r, n_modes) in enumerate(levels):
        valid = n_modes > 0
        ax.semilogx(k[valid], r[valid], "-", marker="o", ms=3,
                   color=cmap(i / max(1, n_levels - 1)), label=f"res_pm={res_pm}")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhspan(0.99, 1.0, color="green", alpha=0.08, label="1% target")
    ax.axvline(1.0, color="red", ls=":", lw=0.8)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_title("Phase correlation vs mesh resolution -- BEST stencil config found: OFF")
    ax.set_xlim(right=K_NYQ)
    ax.set_ylim(0.0, 1.02)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("Stencil-PM investigation, mesh-resolution sweep at the BEST found stencil\n"
                f"configuration -- decisively OFF (SR8 + strength diagnostic: every tested "
                f"w>0 config either did nothing or worsened the deficit, never improved it)",
                fontsize=11)

    outpath = RESULTS_DIR / "stencil_meshres_with_best_config.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
