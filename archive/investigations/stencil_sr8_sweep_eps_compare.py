"""Domain-expert critique follow-up: SR8's own decisive negative result (the deficit worsening
monotonically with `w`) was traced to a too-small softening (`eps=0.05` Mpc/h, Quijote's own
real value) producing a peak pair force (~92, at `r=eps/sqrt(2)~0.035`) that a single per-
BullFrog-step `beta_n`-weighted kick cannot safely integrate -- `beta_0=32.6` (the FIRST step)
times that peak gives a kick ~300x a typical velocity. This compares the fixed-`w=2` sweep over
`eps_soft in {0.05,0.15,0.3,0.49,0.8}*dx_mesh` against the same real Quijote ground truth used
throughout, to test the critique's own proposed fix directly rather than just accept the
argument.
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
DX_MESH = BOXSIZE_SUPER / RES_PM_FIXED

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
    delta_w0 = onp.load(CACHE_DIR / "delta_stencil_w0.npy")
    k0, Pa0, Pb0, r0, n0 = power_and_cross(delta_w0.astype(onp.float64),
                                           delta_truth.astype(onp.float64),
                                           BOXSIZE_SUPER, n_bins=RES_ANALYSIS // 2)

    fracs = [0.05 / DX_MESH, 0.15, 0.3, 0.49, 0.8]
    levels = [("baseline (w=0)", k0, Pa0, Pb0, r0, n0)]
    for frac in fracs:
        eps = frac * DX_MESH
        tag = f"w2_eps{eps:.4f}"
        path = CACHE_DIR / f"delta_stencil_{tag}.npy"
        if not path.exists():
            print(f"eps_frac={frac:.3f} (eps={eps:.4f}): not available, skipping", flush=True)
            continue
        delta = onp.load(path)
        k, Pa, Pb, r, n_modes = power_and_cross(delta.astype(onp.float64),
                                                delta_truth.astype(onp.float64),
                                                BOXSIZE_SUPER, n_bins=RES_ANALYSIS // 2)
        levels.append((f"w=2, eps={frac:.2f}*dx", k, Pa, Pb, r, n_modes))
        print(f"eps_frac={frac:.3f} (eps={eps:.4f}): loaded", flush=True)

    print(f"\n=== summary (k<=0.1 / 0.3 / 0.5 / 1.0 / full to k_Nyq={K_NYQ:.4f}) ===", flush=True)
    summary = []
    for label, k, Pa, Pb, r, n_modes in levels:
        ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
        row = {"label": label}
        print(f"{label}:", flush=True)
        for kmax in (0.1, 0.3, 0.5, 1.0, K_NYQ):
            band = (n_modes > 0) & (k <= kmax)
            if not onp.any(band):
                continue
            dev = onp.abs(ratio[band] - 1)
            i_worst = onp.nanargmax(dev)
            k_band = k[band]
            print(f"   k<={kmax:.4f}: mean(P_ratio)={onp.nanmean(ratio[band]):.4f}  "
                 f"max|P_ratio-1|={dev[i_worst]:.4f} at k={k_band[i_worst]:.4f}  "
                 f"max(1-r)={onp.nanmax(1-r[band]):.4e}", flush=True)
            row[f"mean_P_ratio_k_le_{kmax}"] = float(onp.nanmean(ratio[band]))
            row[f"max_abs_P_ratio_minus1_k_le_{kmax}"] = float(dev[i_worst])
            row[f"max_1_minus_r_k_le_{kmax}"] = float(onp.nanmax(1 - r[band]))
        summary.append(row)

    with open(RESULTS_DIR / "stencil_sr8_sweep_eps_compare.json", "w") as f:
        json.dump({"summary": summary, "res_particle": RES_ANALYSIS, "res_pm": RES_PM_FIXED,
                  "boxsize": BOXSIZE_SUPER, "k_nyquist": float(K_NYQ),
                  "levels": [{"label": l[0], "k": l[1].tolist(),
                              "P_ratio": onp.where(l[3] > 0, l[2] / l[3], onp.nan).tolist(),
                              "r": l[4].tolist(), "n_modes": l[5].tolist()} for l in levels]},
                 f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
    cmap = plt.get_cmap("plasma")
    n_levels = len(levels)

    ax = axes[0]
    for i, (label, k, Pa, Pb, r, n_modes) in enumerate(levels):
        valid = n_modes > 0
        ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
        color = "black" if i == 0 else cmap((i - 1) / max(1, n_levels - 2))
        style = "--" if i == 0 else "-"
        ax.semilogx(k[valid], ratio[valid], style, marker="o", ms=3, color=color, label=label)
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhspan(0.99, 1.01, color="green", alpha=0.08, label="1% target")
    ax.axvline(1.0, color="red", ls=":", lw=0.8)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm ours}/P_{\rm Quijote}$")
    ax.set_title(f"P(k) ratio vs softening (w=2 fixed)\nRES_PM={RES_PM_FIXED}, RES_PARTICLE="
                f"{RES_ANALYSIS}, M=1")
    ax.set_xlim(right=K_NYQ)
    ax.set_ylim(0.0, 1.6)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    for i, (label, k, Pa, Pb, r, n_modes) in enumerate(levels):
        valid = n_modes > 0
        color = "black" if i == 0 else cmap((i - 1) / max(1, n_levels - 2))
        style = "--" if i == 0 else "-"
        ax.semilogx(k[valid], r[valid], style, marker="o", ms=3, color=color, label=label)
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhspan(0.99, 1.0, color="green", alpha=0.08, label="1% target")
    ax.axvline(1.0, color="red", ls=":", lw=0.8)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_title("Phase correlation vs softening (w=2 fixed)")
    ax.set_xlim(right=K_NYQ)
    ax.set_ylim(0.0, 1.02)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("Stencil-PM softening sweep: does a larger (integratable) eps_soft fix the "
                "SR8 negative result?", fontsize=12)

    outpath = RESULTS_DIR / "stencil_sr8_sweep_eps_compare.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
